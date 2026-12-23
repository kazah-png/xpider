"""Shared/exclusive opaque Win64 locks on the cooperative scheduler."""
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from xpider_emu.cpu import CPU
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu
from xpider_emu.sync import Blocked, EventTable, event_services, WAIT_FAILED
from xpider_emu.threads import Scheduler

BASE = 0x140000000
LOCK = 0x3040
RESULT = 0x3100


class SRWTests(unittest.TestCase):
    def setUp(self):
        self.memory = Memory()
        self.memory.map(0x1000, 0x2000, "rw")
        self.memory.map(0x4000, 16, "r")
        self.cpu = CPU(self.memory, rip=0x1000)
        self.scheduler = Scheduler(self.memory, self.cpu)
        self.events = EventTable(self.scheduler)
        self.errors = []
        self.services = event_services(self.events, self.memory,
                                       set_last_error=self.errors.append)

    def call(self, name, *args):
        return self.services["kernel32.dll", name](*args)

    def test_multiple_readers_writer_waits_for_last_reader(self):
        address = 0x1000
        self.call("AcquireSRWLockShared", address)  # static zero initialization
        self.scheduler.create_thread(0x1000)
        self.scheduler.create_thread(0x1000)
        self.scheduler.switch()
        self.assertEqual(self.call("TryAcquireSRWLockShared", address), 1)
        self.scheduler.switch()
        self.assertEqual(self.call("TryAcquireSRWLockExclusive", address), 0)
        self.assertFalse(self.scheduler.threads[2].blocked)
        with self.assertRaises(Blocked):
            self.call("AcquireSRWLockExclusive", address)
        self.assertEqual(self.scheduler.index, 0)
        self.call("ReleaseSRWLockShared", address)
        self.assertTrue(self.scheduler.threads[2].blocked)
        self.scheduler.switch()
        self.call("ReleaseSRWLockShared", address)
        self.assertFalse(self.scheduler.threads[2].blocked)
        self.scheduler.switch()
        self.call("AcquireSRWLockExclusive", address)
        self.scheduler.switch()
        self.assertEqual(self.call("TryAcquireSRWLockShared", address), 0)
        with self.assertRaises(Blocked):
            self.call("AcquireSRWLockShared", address)
        self.scheduler.switch()
        self.assertEqual(self.scheduler.index, 2)
        self.call("ReleaseSRWLockExclusive", address)
        self.scheduler.switch()
        self.call("AcquireSRWLockShared", address)
        self.call("ReleaseSRWLockShared", address)
        self.assertEqual(self.events.srw_locks.objects, {})
        self.assertEqual(self.errors, [])

    def test_no_recursive_upgrade_or_wrong_mode_release(self):
        address = 0x1000
        for mode, other in (("Shared", "Exclusive"), ("Exclusive", "Shared")):
            self.call("InitializeSRWLock", address)
            self.call("AcquireSRWLock"+mode, address)
            for request in (mode, other):
                self.assertEqual(self.call("TryAcquireSRWLock"+request, address), 0)
                with self.assertRaisesRegex(ValueError, "recursion or conversion"):
                    self.call("AcquireSRWLock"+request, address)
            with self.assertRaisesRegex(ValueError, "not owned"):
                self.call("ReleaseSRWLock"+other, address)
            with self.assertRaisesRegex(ValueError, "live"):
                self.call("InitializeSRWLock", address)
            self.call("ReleaseSRWLock"+mode, address)
            with self.assertRaisesRegex(ValueError, "not owned"):
                self.call("ReleaseSRWLock"+mode, address)

    def test_storage_and_critical_section_overlap(self):
        for pointer in (0, 0x1001, 0x3000, 0x4000, 1<<64):
            with self.assertRaisesRegex(ValueError, "invalid"):
                self.call("InitializeSRWLock", pointer)
        self.memory.write(0x1000, b"!"*9)
        with self.assertRaisesRegex(ValueError, "not initialized"):
            self.call("AcquireSRWLockShared", 0x1000)
        self.call("InitializeSRWLock", 0x1000)
        self.assertEqual(self.memory.read(0x1000, 9), bytes(8)+b"!")
        self.call("AcquireSRWLockShared", 0x1000)
        self.assertEqual(self.call("InitializeCriticalSectionAndSpinCount", 0x1000), 0)
        self.call("ReleaseSRWLockShared", 0x1000)
        self.call("InitializeCriticalSection", 0x1000)
        for offset in range(0,40,8):
            with self.assertRaisesRegex(ValueError, "invalid"):
                self.call("AcquireSRWLockShared", 0x1000+offset)
        self.call("AcquireSRWLockShared", 0x1028)  # exactly adjacent
        self.call("ReleaseSRWLockShared", 0x1028)
        self.call("DeleteCriticalSection", 0x1000)
        self.assertEqual(self.events.create(), 1)
        self.assertEqual(self.events.wait(0x1000), WAIT_FAILED)

    def test_bounded_live_locks_reclaim_idle_entries(self):
        for i in range(64):
            self.assertEqual(self.call("TryAcquireSRWLockExclusive", 0x1000+i*8), 1)
        self.assertEqual(self.call("TryAcquireSRWLockShared", 0x1200), 0)
        with self.assertRaisesRegex(ValueError, "limit"):
            self.call("AcquireSRWLockShared", 0x1200)
        self.call("ReleaseSRWLockExclusive", 0x1000)
        self.assertEqual(self.call("TryAcquireSRWLockShared", 0x1200), 1)
        self.call("ReleaseSRWLockShared", 0x1200)
        for i in range(1,64):
            self.call("ReleaseSRWLockExclusive", 0x1000+i*8)
        self.assertEqual(self.events.srw_locks.objects, {})
        for i in range(128):
            self.call("AcquireSRWLockShared", 0x1000+i*8)
            self.call("ReleaseSRWLockShared", 0x1000+i*8)

    def test_suspended_retry_and_owner_exit(self):
        address = 0x1000
        self.call("AcquireSRWLockShared", address)
        self.scheduler.create_thread(0x1000)
        self.scheduler.switch()
        with self.assertRaises(Blocked):
            self.call("AcquireSRWLockExclusive", address)
        self.scheduler.threads[1].suspend_count = 1
        self.call("ReleaseSRWLockShared", address)
        self.assertFalse(self.scheduler.threads[1].runnable)
        with self.assertRaisesRegex(ValueError, "live"):
            self.call("InitializeSRWLock", address)
        self.call("AcquireSRWLockShared", address)
        self.scheduler.threads[1].suspend_count = 0
        self.scheduler.switch()
        with self.assertRaises(Blocked):
            self.call("AcquireSRWLockExclusive", address)
        self.scheduler.exit_current(12)
        self.assertTrue(self.scheduler.switch())
        self.assertEqual(self.scheduler.index, 1)
        self.assertFalse(self.scheduler.threads[1].blocked)
        for name in ("TryAcquireSRWLockExclusive", "AcquireSRWLockShared"):
            with self.assertRaisesRegex(ValueError, "owner terminated"):
                self.call(name, address)

    def test_writer_exit_wakes_all_registered_readers(self):
        address = 0x1000
        self.call("AcquireSRWLockExclusive", address)
        self.scheduler.create_thread(0x1000)
        self.scheduler.create_thread(0x1000)
        self.scheduler.switch()
        with self.assertRaises(Blocked):
            self.call("AcquireSRWLockShared", address)
        self.assertEqual(self.scheduler.index, 2)
        with self.assertRaises(Blocked):
            self.call("AcquireSRWLockShared", address)
        self.assertEqual(self.scheduler.index, 0)
        self.scheduler.exit_current(0)
        self.scheduler.switch()
        self.assertTrue(all(not t.blocked for t in self.scheduler.threads[1:]))
        self.assertEqual(self.events.srw_locks.objects[address].waiters, {1, 2})
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "owner terminated"):
                self.call("AcquireSRWLockShared", address)
            self.scheduler.switch()


def make_guest():
    names = ("InitializeSRWLock", "AcquireSRWLockShared", "ReleaseSRWLockShared",
             "TryAcquireSRWLockExclusive", "AcquireSRWLockExclusive",
             "ReleaseSRWLockExclusive", "CreateThread", "SwitchToThread",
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
    lock_call("InitializeSRWLock")
    lock_call("AcquireSRWLockShared")
    emit("31 c9 31 d2 49 b8")
    code.extend(struct.pack("<Q", BASE + 0x1100))
    emit("45 31 c9 48 c7 44 24 20 00 00 00 00 48 c7 44 24 28 00 00 00 00")
    call("CreateThread")
    emit("48 89 c3")
    call("SwitchToThread")
    # Worker read concurrently, then blocked trying to acquire exclusively.
    relative("8b 05", RESULT+4)
    save(2)
    relative("8b 05", RESULT+12)
    save(4)
    lock_call("ReleaseSRWLockShared")
    emit("48 89 d9 ba ff ff ff ff")
    call("WaitForSingleObject")
    save(5)
    emit("48 83 c4 38 31 c0 c3")
    assert len(code) <= 0x100
    code.extend(bytes(0x100 - len(code)))
    emit("48 83 ec 28")
    lock_call("TryAcquireSRWLockExclusive")
    save(0)
    lock_call("AcquireSRWLockShared")
    emit("b8 2a 00 00 00")
    save(1)
    lock_call("ReleaseSRWLockShared")
    lock_call("AcquireSRWLockExclusive")
    emit("b8 63 00 00 00")
    save(3)
    lock_call("ReleaseSRWLockExclusive")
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


class GuestSRWTests(unittest.TestCase):
    def test_imports_require_explicit_sync_opt_in(self):
        with self.assertRaisesRegex(PEExecutionError, "InitializeSRWLock"):
            create_pe_cpu(parse_pe(make_guest()), return_from_entry=True,
                          win32_threads=True, win32_clock=True)

    def test_guest_reader_then_exclusive_writer(self):
        cpu = create_pe_cpu(parse_pe(make_guest()), return_from_entry=True,
                            win32_threads=True, win32_sync=True, win32_clock=True)
        self.assertLess(cpu.run(max_steps=1000), 200)
        results = struct.unpack("<6I", cpu.memory.read(BASE+RESULT, 24))
        self.assertEqual(results, (0, 42, 42, 99, 0, 0))
        self.assertEqual(cpu.memory.read(BASE+LOCK, 8), bytes(8))
        self.assertTrue(all(thread.halted for thread in cpu.scheduler.threads))


if __name__ == "__main__":
    unittest.main()
