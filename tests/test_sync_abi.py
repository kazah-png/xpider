"""Checked event, mutex and wait arguments at the Win64 service boundary."""
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from xpider_emu.cpu import CPU
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.sync import (EventTable, MAX_OBJECTS, WAIT_FAILED, WAIT_TIMEOUT,
                             Blocked, event_services)
from xpider_emu.threads import Scheduler

BASE = 0x140000000
RESULT = 0x3100


class SyncAbiTests(unittest.TestCase):
    def setUp(self):
        self.memory = Memory()
        self.memory.map(0x1000, 0x100, "rw")
        self.cpu = CPU(self.memory, rip=0x1000)
        self.scheduler = Scheduler(self.memory, self.cpu)
        self.table = EventTable(self.scheduler)
        self.errors = []
        self.services = event_services(self.table, self.memory,
                                       set_last_error=self.errors.append)

    def call(self, name, *args):
        return self.services["kernel32.dll", name](*args)

    def test_creation_checks_full_pointers_and_low_dword_bools(self):
        for name, args in (
            ("CreateEventW", (1, 0, 0, 0)),
            ("CreateEventW", (0, 0, 0, 1 << 32)),
            ("CreateMutexW", (1 << 32, 0, 0)),
            ("CreateMutexW", (0, 0, 1)),
        ):
            self.assertEqual(self.call(name, *args), 0)
            self.assertEqual(self.errors[-1], 87)
        event = self.call("CreateEventW", 0, 1 << 32, 1 << 32, 0)
        self.assertEqual(event, 1)
        self.assertFalse(self.table.get(event).manual_reset)
        self.assertFalse(self.table.get(event).signaled)
        mutex = self.call("CreateMutexW", 0, 1 << 32, 0)
        self.assertIsNone(self.table.get(mutex).owner)
        self.assertEqual(self.call("CreateEventW", 0, (1 << 32)+2, 0xffffffff, 0), 3)
        self.assertTrue(self.table.get(3).manual_reset)
        self.assertTrue(self.table.get(3).signaled)
        for _ in range(MAX_OBJECTS-3):
            self.assertNotEqual(self.call("CreateMutexW", 0, 0, 0), 0)
        for name in ("CreateEventW", "CreateMutexW"):
            self.assertEqual(self.call(name), 0)
            self.assertEqual(self.errors[-1], 8)

    def test_event_and_mutex_errors_preserve_state_and_success_error(self):
        event = self.call("CreateEventW", 0, 1, 0, 0)
        mutex = self.call("CreateMutexW", 0, 1, 0)
        for name, handle in (("SetEvent", mutex), ("ResetEvent", mutex),
                             ("ReleaseMutex", event), ("SetEvent", 0),
                             ("ResetEvent", event+(1<<32))):
            self.assertEqual(self.call(name, handle), 0)
            self.assertEqual(self.errors[-1], 6)
        self.assertEqual(self.table.get(mutex).recursion, 1)
        self.assertFalse(self.table.get(event).signaled)
        self.scheduler.create_thread(0x1000)
        self.scheduler.switch()
        self.assertEqual(self.call("ReleaseMutex", mutex), 0)
        self.assertEqual(self.errors[-1], 288)
        self.assertEqual(self.table.get(mutex).owner, 0)
        self.assertEqual(self.table.get(mutex).recursion, 1)
        before = self.errors[:]
        self.assertEqual(self.call("WaitForSingleObject", mutex, 0), WAIT_TIMEOUT)
        self.assertEqual(self.call("SetEvent", event), 1)
        self.assertEqual(self.call("WaitForSingleObject", event, 0), 0)
        self.assertEqual(self.call("ResetEvent", event), 1)
        self.assertEqual(self.errors, before)
        self.scheduler.switch()
        self.assertEqual(self.call("ReleaseMutex", mutex), 1)
        self.assertEqual(self.errors, before)

    def test_invalid_multiwait_never_acquires_semaphore(self):
        sem = self.table.create_semaphore(1, 1)
        wait = lambda *args: self.call("WaitForMultipleObjects", *args)
        for count, pointer in ((0, 0x1000), (17, 0x1000), (1, 0),
                               (2, 0x10f8)):
            self.assertEqual(wait(count, pointer, 0, 0), WAIT_FAILED)
            self.assertEqual(self.errors[-1], 87)
        self.memory.write(0x1000, struct.pack("<QQ", sem, sem))
        self.assertEqual(wait(2, 0x1000, 1, 0), WAIT_FAILED)
        self.assertEqual(self.errors[-1], 87)
        self.memory.write(0x1000, struct.pack("<QQ", sem, sem+(1 << 32)))
        self.assertEqual(wait(2, 0x1000, 0, 0), WAIT_FAILED)
        self.assertEqual(self.errors[-1], 6)
        self.assertEqual(self.table.get(sem).count, 1)
        self.assertEqual(self.call("WaitForSingleObject", sem+(1<<32), 0), WAIT_FAILED)
        self.assertEqual(self.errors[-1], 6)
        before = self.errors[:]
        self.assertEqual(wait((1<<32)+1, 0x1000, 1<<32, 0), 0)
        self.assertEqual(self.table.get(sem).count, 0)
        self.assertEqual(wait(1, 0x1000, 0, 0), WAIT_TIMEOUT)
        self.assertEqual(self.errors, before)

    def test_invalid_retry_clears_previous_wait_deadline_and_registrations(self):
        event = self.table.create()
        self.scheduler.create_thread(0x1000)
        self.memory.write(0x1000, struct.pack("<Q", event))
        with self.assertRaises(Blocked):
            self.call("WaitForMultipleObjects", 1, 0x1000, 0, 10)
        self.assertEqual(self.errors, [])
        self.assertEqual(self.scheduler.index, 1)
        self.assertEqual(self.table.get(event).waiters, {0})
        self.assertEqual(self.scheduler.threads[0].waiting_until, 10000)
        self.cpu.tsc = 10000
        self.scheduler.wake_sleepers(self.cpu.tsc)
        self.scheduler.switch()
        self.assertEqual(self.call("WaitForMultipleObjects", 1, 0, 0, 10), WAIT_FAILED)
        self.assertEqual(self.errors, [87])
        self.assertIsNone(self.scheduler.threads[0].waiting_until)
        self.assertEqual(self.table.get(event).waiters, set())


def make_guest():
    names = ("CreateEventW", "WaitForSingleObject", "GetLastError",
             "SetLastError", "SetEvent", "CreateMutexW", "ReleaseMutex")
    iat = {name: 0x20C0+i*8 for i, name in enumerate(names)}
    code = bytearray()

    def emit(hexstr):
        code.extend(bytes.fromhex(hexstr))

    def rel(prefix, target):
        emit(prefix)
        code.extend(struct.pack("<i", target - (0x1000+len(code)+4)))

    def call(name):
        rel("ff 15", iat[name])

    def record(slot):
        rel("89 05", RESULT+slot*4)

    emit("48 83 ec 28 b9 63 00 00 00")
    call("SetLastError")
    # Both BOOLs have only high bits set; the event must be auto-reset,
    # initially nonsignaled. Both pointers are genuinely null.
    emit("31 c9 48 ba 00 00 00 00 01 00 00 00 49 89 d0 45 31 c9")
    call("CreateEventW")
    emit("48 89 c3")
    record(0)
    emit("48 89 d9 31 d2")
    call("WaitForSingleObject")
    record(1)
    call("GetLastError")
    record(2)
    emit("48 89 d9")
    call("SetEvent")
    record(3)
    emit("48 89 d9 31 d2")
    call("WaitForSingleObject")
    record(4)
    emit("48 89 d9 31 d2")
    call("WaitForSingleObject")
    record(5)
    emit("31 c9 31 d2")
    call("WaitForSingleObject")
    record(6)
    call("GetLastError")
    record(7)
    emit("31 c9 31 d2 45 31 c0")
    call("CreateMutexW")
    emit("48 89 c1")
    record(8)
    call("ReleaseMutex")
    record(9)
    call("GetLastError")
    record(10)
    emit("48 83 c4 28 31 c0 c3")
    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2100, 0x20C0)
    data[0x500:0x50D] = b"kernel32.dll\0"
    for i, name in enumerate(names):
        rva = 0x2120+0x20*i
        struct.pack_into("<Q", data, 0x480+i*8, rva)
        struct.pack_into("<Q", data, 0x4C0+i*8, rva)
        at = 0x400+rva-0x2000
        record_bytes = bytes(2)+name.encode("ascii")+bytes(1)
        data[at:at+len(record_bytes)] = record_bytes
    return data


class SyncAbiGuestTests(unittest.TestCase):
    def test_guest_observes_last_error_and_clean_bool_semantics(self):
        cpu = create_pe_cpu(parse_pe(make_guest()), return_from_entry=True,
                            win32_sync=True, win32_threads=True)
        cpu.run(max_steps=1000)
        self.assertEqual(struct.unpack("<11I", cpu.memory.read(BASE+RESULT, 44)),
                         (1, WAIT_TIMEOUT, 99, 1, 0, WAIT_TIMEOUT,
                          WAIT_FAILED, 6, 2, 0, 288))


if __name__ == "__main__":
    unittest.main()
