"""Win64 LONG counts and transactional semaphore releases."""
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from tests import test_sync
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.sync import Blocked, EventTable, MAX_OBJECTS, WAIT_TIMEOUT, event_services


class SemaphoreAbiTests(unittest.TestCase):
    def make(self):
        scheduler = test_sync.EventTableTests.FakeScheduler()
        table = EventTable(scheduler)
        memory = Memory()
        memory.map(0x1000, 0x100, "rw", b"!" * 0x100)
        memory.map(0x2000, 4, "r", b"stop")
        errors = []
        services = event_services(table, memory, set_last_error=errors.append)
        return scheduler, table, memory, errors, services

    def test_signed_counts_at_service_boundary_and_table_range(self):
        _, table, _, errors, services = self.make()
        create = services[("kernel32.dll", "CreateSemaphoreW")]
        release = services[("kernel32.dll", "ReleaseSemaphore")]
        for initial, maximum in ((0, 0), (0, 0x80000000), (0xFFFFFFFF, 1),
                                 (2, 1), (0, 0xFFFFFFFF)):
            self.assertEqual(create(0, initial, maximum, 0), 0)
            self.assertEqual(errors[-1], 87)
        self.assertEqual(create(0x1000, 0, 1, 0), 0)
        self.assertEqual(create(0, 0, 1, 0x1000), 0)
        self.assertEqual(table.create_semaphore(0, 0x80000000), 0)
        self.assertEqual(table.create_semaphore(0, 0), 0)
        self.assertEqual(table.create_semaphore(True, 1), 0)
        handle = create(0, 0xABCD00000000, 0xABCD7FFFFFFF, 0)
        self.assertEqual(handle, 1)     # invalid creates allocated nothing
        for count in (0, 0xFFFFFFFF, 0x80000000, 1 << 32):
            self.assertEqual(release(handle, count, 0), 0)
            self.assertEqual(errors[-1], 87)
        self.assertIsNone(table.release_semaphore(handle, 0))
        self.assertIsNone(table.release_semaphore(handle, 1 << 31))
        n = len(errors)
        self.assertEqual(release(handle, 0x12347FFFFFFF, 0), 1)
        self.assertEqual(len(errors), n)
        self.assertEqual(table.get(handle).count, 0x7FFFFFFF)
        self.assertEqual(release(handle, 1, 0), 0)
        self.assertEqual(errors[-1], 298)
        self.assertEqual(table.get(handle).count, 0x7FFFFFFF)

    def test_failed_release_does_not_wake_waiters_or_touch_count(self):
        scheduler, table, memory, errors, services = self.make()
        create = services[("kernel32.dll", "CreateSemaphoreW")]
        release = services[("kernel32.dll", "ReleaseSemaphore")]
        handle = create(0, 0, 3, 0)
        with self.assertRaises(Blocked):
            table.wait(handle, 100)
        deadline = scheduler.threads[0].waiting_until
        for pointer in (0x10FD, 0x2000, 0x3000):
            self.assertEqual(release(handle, 1, pointer), 0)
            self.assertEqual(errors[-1], 87)
            self.assertEqual(table.get(handle).count, 0)
            self.assertEqual(table.get(handle).waiters, {0})
            self.assertEqual(scheduler.woken, [])
            self.assertEqual(scheduler.threads[0].waiting_until, deadline)
        self.assertEqual(release(handle, 4, 0x1000), 0)
        self.assertEqual(errors[-1], 298)
        self.assertEqual(memory.read(0x1000, 0x100), b"!" * 0x100)
        self.assertEqual(release(handle, 2, 0x10FC), 1)
        self.assertEqual(memory.read(0x10F8, 8), b"!!!!" + bytes(4))
        self.assertEqual(scheduler.woken, [0])
        self.assertEqual(table.wait(handle, 100), 0)
        self.assertEqual(release(handle, 1, 0x1000), 1)
        self.assertEqual(memory.read(0x1000, 4), b"\x01\0\0\0")
        self.assertEqual(table.wait(handle), 0)
        self.assertEqual(table.wait(handle), 0)
        self.assertEqual(table.wait(handle), WAIT_TIMEOUT)

    def test_wrong_kind_closed_handle_and_capacity(self):
        _, table, memory, errors, services = self.make()
        create = services[("kernel32.dll", "CreateSemaphoreW")]
        release = services[("kernel32.dll", "ReleaseSemaphore")]
        first = table.create()
        handle = create(0, 0, 1, 0)
        self.assertEqual(table.close(handle), 1)
        for wrong in (first, handle, 0, first + (1 << 32)):
            self.assertEqual(release(wrong, 1, 0x1000), 0)
            self.assertEqual(errors[-1], 6)
        for _ in range(MAX_OBJECTS-1):
            self.assertNotEqual(create(0, 0, 1, 0), 0)
        self.assertEqual(create(0, 0, 1, 0), 0)
        self.assertEqual(errors[-1], 8)
        self.assertEqual(memory.read(0x1000, 4), b"!!!!")
        self.assertEqual(event_services(table)[("kernel32.dll", "ReleaseSemaphore")](
            first+2, 1, 0x1000), 0)
        self.assertEqual(table.get(first+2).count, 0)


BASE = 0x140000000
RESULT = 0x3100
PREVIOUS = 0x3170


def make_guest():
    names = ("CreateSemaphoreW", "ReleaseSemaphore", "WaitForSingleObject",
             "GetLastError", "SetLastError")
    iat = {name: 0x20C0 + i*8 for i, name in enumerate(names)}
    code = bytearray()

    def emit(hexstr):
        code.extend(bytes.fromhex(hexstr))

    def rel(prefix, target):
        emit(prefix)
        code.extend(struct.pack("<i", target - (0x1000 + len(code) + 4)))

    def call(name):
        rel("ff 15", iat[name])

    def record(slot):
        rel("89 05", RESULT + slot*4)

    emit("48 83 ec 28 31 c9 48 ba 00 00 00 00 99 00 00 00 "
         "49 b8 02 00 00 00 88 00 00 00 45 31 c9")
    call("CreateSemaphoreW")
    emit("48 89 c3")
    record(0)
    # Invalid output pointer must not transfer a permit.
    emit("48 89 d9 ba 01 00 00 00 41 b8 01 00 00 00")
    call("ReleaseSemaphore")
    record(1)
    call("GetLastError")
    record(2)
    emit("48 89 d9 31 d2")
    call("WaitForSingleObject")
    record(3)
    # Valid post ignores upper LONG bits and returns the previous count.
    emit("48 89 d9 48 ba 02 00 00 00 77 00 00 00")
    rel("4c 8d 05", PREVIOUS)
    call("ReleaseSemaphore")
    record(4)
    call("GetLastError")
    record(5)   # success preserves synthetic last error
    # Excess release leaves both previous count and live count unchanged.
    emit("48 89 d9 ba 01 00 00 00")
    rel("4c 8d 05", PREVIOUS)
    call("ReleaseSemaphore")
    record(6)
    call("GetLastError")
    record(7)
    for slot in (8, 9, 10):
        emit("48 89 d9 31 d2")
        call("WaitForSingleObject")
        record(slot)
    emit("48 83 c4 28 31 c0 c3")
    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2100, 0x20C0)
    data[0x500:0x50D] = b"kernel32.dll\0"
    for i, name in enumerate(names):
        rva = 0x2120 + 0x20*i
        struct.pack_into("<Q", data, 0x480+i*8, rva)
        struct.pack_into("<Q", data, 0x4C0+i*8, rva)
        at = 0x400 + rva - 0x2000
        record_bytes = bytes(2) + name.encode("ascii") + bytes(1)
        data[at:at+len(record_bytes)] = record_bytes
    return data


class SemaphoreGuestTests(unittest.TestCase):
    def test_guest_observes_failure_without_permit_and_correct_last_error(self):
        cpu = create_pe_cpu(parse_pe(make_guest()), return_from_entry=True,
                            win32_sync=True, win32_threads=True)
        cpu.memory.write(BASE+PREVIOUS, b"!!!!")
        cpu.run(max_steps=1000)
        self.assertEqual(struct.unpack("<11I", cpu.memory.read(BASE+RESULT, 44)),
                         (1, 0, 87, WAIT_TIMEOUT, 1, 87, 0, 298, 0, 0, WAIT_TIMEOUT))
        self.assertEqual(cpu.memory.read(BASE+PREVIOUS, 4), bytes(4))


if __name__ == "__main__":
    unittest.main()
