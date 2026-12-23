"""Opaque synthetic Win64 critical sections over the cooperative scheduler."""
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from xpider_emu.cpu import CPU
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu
from xpider_emu.sync import (Blocked, EventTable, CRITICAL_SECTION_BYTES,
                             MAX_CRITICAL_SECTIONS, MAX_CRITICAL_RECURSION,
                             WAIT_FAILED, event_services)
from xpider_emu.threads import Scheduler

BASE = 0x140000000
LOCK = 0x3040
RESULT = 0x3100


class CriticalSectionTests(unittest.TestCase):
    def setUp(self):
        self.memory = Memory()
        self.memory.map(0x1000, 0x2000, "rw", b"!" * 0x2000)
        self.memory.map(0x4000, 64, "r")
        self.cpu = CPU(self.memory, rip=0x1000)
        self.scheduler = Scheduler(self.memory, self.cpu)
        self.events = EventTable(self.scheduler)
        self.table = self.events.critical_sections
        self.errors = []
        self.services = event_services(self.events, self.memory,
                                       set_last_error=self.errors.append)

    def call(self, name, *args):
        return self.services["kernel32.dll", name](*args)

    def test_address_validation_capacity_and_reuse(self):
        init = "InitializeCriticalSectionAndSpinCount"
        for pointer in (0, 0x1001, 0x2FE0, 0x4000, 0x8000, 1 << 64):
            self.assertEqual(self.call(init, pointer, 0), 0)
            self.assertEqual(self.errors[-1], 87)
        self.assertEqual(self.table.objects, {})
        self.assertEqual(self.call(init, 0x1000, 123), 1)
        self.assertEqual(self.memory.read(0x1000, 41), bytes(40) + b"!")
        for pointer in (0x1000, 0x1008, 0x1020):
            self.assertEqual(self.call(init, pointer), 0)
            self.assertEqual(self.errors[-1], 87)
        for i in range(1, MAX_CRITICAL_SECTIONS):
            self.assertEqual(self.call(init, 0x1000 + i*48), 1)
        self.assertEqual(self.call(init, 0x1000 + MAX_CRITICAL_SECTIONS*48), 0)
        self.assertEqual(self.errors[-1], 8)
        self.assertEqual(self.memory.read(0x1000 + MAX_CRITICAL_SECTIONS*48, 40), b"!"*40)
        self.assertEqual(self.call("DeleteCriticalSection", 0x1000), 0)
        self.assertEqual(self.call("InitializeCriticalSectionEx", 0x1000, 9, 1), 0)
        self.assertEqual(self.errors[-1], 87)
        self.assertEqual(self.call("InitializeCriticalSectionEx", 0x1000, 9, 1<<32), 1)
        self.assertEqual(len(self.table.objects), MAX_CRITICAL_SECTIONS)
        # No HANDLE was allocated, even after filling the section table.
        self.assertEqual(self.events.create(), 1)
        self.assertEqual(self.events.wait(0x1000), WAIT_FAILED)

    def test_recursive_owner_and_pending_retries(self):
        address = 0x1000
        self.assertEqual(self.call("InitializeCriticalSection", address), 0)
        self.assertEqual(self.call("EnterCriticalSection", address), 0)
        self.assertEqual(self.call("TryEnterCriticalSection", address), 1)
        obj = self.table.objects[address]
        self.assertEqual((obj.owner, obj.recursion), (0, 2))
        self.scheduler.create_thread(0x1000)
        self.scheduler.switch()
        self.assertEqual(self.call("TryEnterCriticalSection", address), 0)
        self.assertFalse(self.scheduler.threads[1].blocked)
        self.assertEqual(obj.waiters, set())
        with self.assertRaisesRegex(ValueError, "not owned"):
            self.call("LeaveCriticalSection", address)
        with self.assertRaises(Blocked):
            self.call("EnterCriticalSection", address)
        self.assertEqual(self.scheduler.index, 0)
        self.assertEqual(obj.waiters, {1})
        self.assertIsNone(self.scheduler.next_deadline())
        self.call("LeaveCriticalSection", address)
        self.assertTrue(self.scheduler.threads[1].blocked)
        self.call("LeaveCriticalSection", address)
        self.assertFalse(self.scheduler.threads[1].blocked)
        with self.assertRaisesRegex(ValueError, "owned or awaited"):
            self.call("DeleteCriticalSection", address)
        # The old owner may re-enter before a woken retry; no FIFO claim.
        self.call("EnterCriticalSection", address)
        self.scheduler.switch()
        with self.assertRaises(Blocked):
            self.call("EnterCriticalSection", address)
        self.assertEqual(self.scheduler.index, 0)
        self.call("LeaveCriticalSection", address)
        self.scheduler.switch()
        self.call("EnterCriticalSection", address)
        self.assertEqual((obj.owner, obj.recursion, obj.waiters), (1, 1, set()))
        self.call("LeaveCriticalSection", address)
        self.call("DeleteCriticalSection", address)
        self.assertEqual(self.table.objects, {})
        self.assertEqual(self.errors, [])

    def test_owner_exit_diagnosed_instead_of_granting_a_lock(self):
        address = 0x1000
        self.call("InitializeCriticalSection", address)
        self.call("EnterCriticalSection", address)
        self.scheduler.create_thread(0x1000)
        self.scheduler.switch()
        with self.assertRaises(Blocked):
            self.call("EnterCriticalSection", address)
        self.assertEqual(self.scheduler.index, 0)
        self.scheduler.exit_current(12)
        self.assertTrue(self.scheduler.switch())
        self.assertEqual(self.scheduler.index, 1)
        self.assertFalse(self.scheduler.threads[1].blocked)
        obj = self.table.objects[address]
        self.assertTrue(obj.poisoned)
        for name in ("EnterCriticalSection", "TryEnterCriticalSection", "DeleteCriticalSection"):
            with self.assertRaisesRegex(ValueError, "owner terminated"):
                self.call(name, address)
        self.assertEqual((obj.owner, obj.recursion), (0, 1))

    def test_invalid_void_calls_and_recursion_limit(self):
        address = 0x1000
        with self.assertRaisesRegex(ValueError, "initialization failed"):
            self.call("InitializeCriticalSection", 0)
        for name in ("EnterCriticalSection", "TryEnterCriticalSection",
                     "LeaveCriticalSection", "DeleteCriticalSection"):
            with self.assertRaisesRegex(ValueError, "uninitialized"):
                self.call(name, address)
        self.call("InitializeCriticalSection", address)
        self.call("EnterCriticalSection", address)
        obj = self.table.objects[address]
        obj.recursion = MAX_CRITICAL_RECURSION
        with self.assertRaisesRegex(ValueError, "recursion limit"):
            self.call("TryEnterCriticalSection", address)
        self.assertEqual(obj.recursion, MAX_CRITICAL_RECURSION)
        self.memory.unmap(0x1000, 0x2000)
        with self.assertRaisesRegex(ValueError, "invalid"):
            self.call("LeaveCriticalSection", address)
        self.assertEqual(obj.recursion, MAX_CRITICAL_RECURSION)

    def test_suspended_waiter_does_not_run_on_release(self):
        address = 0x1000
        self.call("InitializeCriticalSection", address)
        self.call("EnterCriticalSection", address)
        self.scheduler.create_thread(0x1000)
        self.scheduler.switch()
        with self.assertRaises(Blocked):
            self.call("EnterCriticalSection", address)
        self.scheduler.threads[1].suspend_count = 1
        self.call("LeaveCriticalSection", address)
        self.assertFalse(self.scheduler.threads[1].blocked)
        self.assertFalse(self.scheduler.threads[1].runnable)
        with self.assertRaisesRegex(ValueError, "awaited"):
            self.call("DeleteCriticalSection", address)
        self.scheduler.threads[1].suspend_count = 0
        self.scheduler.switch()
        self.call("EnterCriticalSection", address)
        self.call("LeaveCriticalSection", address)
        self.call("DeleteCriticalSection", address)


def make_guest():
    names = ("InitializeCriticalSection", "EnterCriticalSection",
             "TryEnterCriticalSection", "LeaveCriticalSection",
             "DeleteCriticalSection", "CreateThread", "SwitchToThread",
             "WaitForSingleObject")
    iat = {name: 0x20D0+i*8 for i, name in enumerate(names)}
    code = bytearray()

    def emit(hexstr):
        code.extend(bytes.fromhex(hexstr))

    def relative(prefix, target):
        emit(prefix)
        code.extend(struct.pack("<i", target - (0x1000 + len(code) + 4)))

    def call(name):
        relative("ff 15", iat[name])

    def lock_call(name):
        relative("48 8d 0d", LOCK)
        call(name)

    def save(slot):
        relative("89 05", RESULT+slot*4)

    emit("48 83 ec 38")
    lock_call("InitializeCriticalSection")
    lock_call("EnterCriticalSection")
    lock_call("EnterCriticalSection")
    emit("31 c9 31 d2 49 b8")
    code.extend(struct.pack("<Q", BASE + 0x1100))
    emit("45 31 c9 48 c7 44 24 20 00 00 00 00 48 c7 44 24 28 00 00 00 00")
    call("CreateThread")
    emit("48 89 c3")
    call("SwitchToThread")
    # Worker ran TryEnter (false), then blocked in Enter.
    relative("8b 05", RESULT+4)
    save(2)
    lock_call("LeaveCriticalSection")
    call("SwitchToThread")
    save(3)
    lock_call("LeaveCriticalSection")
    emit("48 89 d9 ba ff ff ff ff")
    call("WaitForSingleObject")
    save(4)
    lock_call("TryEnterCriticalSection")
    save(5)
    lock_call("LeaveCriticalSection")
    lock_call("DeleteCriticalSection")
    emit("48 83 c4 38 31 c0 c3")
    assert len(code) <= 0x100
    code.extend(bytes(0x100 - len(code)))
    emit("48 83 ec 28")
    lock_call("TryEnterCriticalSection")
    save(0)
    lock_call("EnterCriticalSection")
    emit("b8 2a 00 00 00")
    save(1)
    lock_call("LeaveCriticalSection")
    emit("48 83 c4 28 31 c0 c3")
    assert len(code) <= 0x200

    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2160, 0x20D0)
    data[0x560:0x56D] = b"kernel32.dll\0"
    at = 0x2180
    for i, name in enumerate(names):
        struct.pack_into("<Q", data, 0x480+i*8, at)
        struct.pack_into("<Q", data, 0x4D0+i*8, at)
        raw = b"\0\0" + name.encode("ascii") + b"\0"
        data[0x400+at-0x2000:0x400+at-0x2000+len(raw)] = raw
        at += len(raw)
    return data


class GuestCriticalSectionTests(unittest.TestCase):
    def test_imports_require_explicit_sync_opt_in(self):
        image = parse_pe(make_guest())
        with self.assertRaisesRegex(PEExecutionError, "InitializeCriticalSection"):
            create_pe_cpu(image, return_from_entry=True, win32_threads=True,
                          win32_clock=True)

    def test_guest_locks_recursively_and_wakes_worker_only_after_final_leave(self):
        cpu = create_pe_cpu(parse_pe(make_guest()), return_from_entry=True,
                            win32_threads=True, win32_sync=True, win32_clock=True)
        self.assertLess(cpu.run(max_steps=1000), 200)
        results = struct.unpack("<6I", cpu.memory.read(BASE+RESULT, 24))
        self.assertEqual(results, (0, 42, 0, 0, 0, 1))
        self.assertEqual(cpu.memory.read(BASE+LOCK, CRITICAL_SECTION_BYTES), bytes(40))
        self.assertTrue(all(thread.halted for thread in cpu.scheduler.threads))


if __name__ == "__main__":
    unittest.main()
