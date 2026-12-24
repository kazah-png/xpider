"""Checked, address-keyed cooperative waits without sticky notifications."""
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from xpider_emu.cpu import CPU
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu
from xpider_emu.sync import Blocked, EventTable, INFINITE, event_services
from xpider_emu.threads import Scheduler

ADDR, COMPARE, OTHER = 0x1000, 0x1010, 0x1020
BASE = 0x140000000


class AddressWaitTests(unittest.TestCase):
    def setUp(self):
        self.memory = Memory()
        self.memory.map(0x1000, 0x100, "rw")
        self.memory.map(0x2000, 8, "r", b"abcdefgh")
        self.cpu = CPU(self.memory, rip=ADDR)
        self.scheduler = Scheduler(self.memory, self.cpu)
        self.table = EventTable(self.scheduler)
        self.errors = []
        self.services = event_services(self.table, self.memory, set_last_error=self.errors.append)

    def call(self, name, *args):
        return self.services["kernel32.dll", name](*args)

    def wait(self, address=ADDR, compare=COMPARE, size=4, timeout=INFINITE):
        return self.call("WaitOnAddress", address, compare, size, timeout)

    def test_exact_sizes_and_full_spans(self):
        for size in (1, 2, 4, 8):
            # Unaligned byte comparisons, with a different byte just outside.
            left, right = ADDR+1, COMPARE+1
            self.memory.write(left, b"x"*size+b"y")
            self.memory.write(right, b"x"*size+b"z")
            self.assertEqual(self.wait(left, right, size, 1<<32), 0)
            self.assertEqual(self.errors[-1], 1460)
            self.memory.write(right+size-1, b"w")
            self.assertEqual(self.wait(left, right, size, 0), 1)
            self.assertEqual(self.errors[-1], 1460)
            self.assertEqual(self.wait(0x2008-size, right, size, 0), 1)
        for size in (0, 3, 5, 16, (1<<32)|4):
            self.assertEqual(self.wait(size=size, timeout=0), 0)
            self.assertEqual(self.errors[-1], 87)
        for address, compare in ((0,COMPARE), (ADDR,0), (0x20ff,COMPARE),
                                 (ADDR,0x2007), (0xffffffffffffffff,COMPARE)):
            self.assertEqual(self.wait(address, compare, 2, 0), 0)
            self.assertEqual(self.errors[-1], 87)
        self.assertEqual(self.cpu.tsc, 0)
        self.assertFalse(self.table.address_waits.pending)

    def test_notification_fifo_not_thread_index_and_address_isolation(self):
        for _ in range(3):
            self.scheduler.create_thread(ADDR)
        # Thread 2 enters before thread 0, even though its index is greater.
        self.scheduler.switch()
        self.scheduler.switch()
        self.assertEqual(self.scheduler.index, 2)
        with self.assertRaises(Blocked):
            self.wait(size=8)
        self.assertEqual(self.scheduler.index, 3)
        with self.assertRaises(Blocked):
            self.wait(address=OTHER, size=1)
        self.assertEqual(self.scheduler.index, 0)
        with self.assertRaises(Blocked):
            self.wait(size=1)
        self.assertEqual(self.scheduler.index, 1)
        self.call("WakeByAddressSingle", ADDR+1)
        self.assertTrue(self.scheduler.threads[2].blocked)
        self.call("WakeByAddressSingle", ADDR)
        self.assertFalse(self.scheduler.threads[2].blocked)
        self.assertTrue(self.scheduler.threads[0].blocked)
        self.call("WakeByAddressAll", ADDR)
        self.assertFalse(self.scheduler.threads[0].blocked)
        self.assertTrue(self.scheduler.threads[3].blocked)
        self.call("WakeByAddressAll", OTHER)
        for index, address, size in ((2,ADDR,8),(3,OTHER,1),(0,ADDR,1)):
            self.scheduler.switch()
            self.assertEqual(self.scheduler.index, index)
            # Even unchanged bytes may be notified. No second registration.
            self.assertEqual(self.wait(address=address,size=size), 1)
        self.assertEqual(self.errors, [])
        self.assertFalse(self.table.address_waits.pending)
        # A notification without a waiter doesn't persist.
        self.call("WakeByAddressSingle", ADDR)
        self.assertEqual(self.wait(timeout=0), 0)
        self.assertEqual(self.errors, [1460])

    def test_write_alone_does_not_notify_and_retry_retains_deadline(self):
        self.scheduler.create_thread(ADDR)
        with self.assertRaises(Blocked):
            self.wait(timeout=3)
        self.assertEqual(self.scheduler.index, 1)
        self.memory.write(ADDR, b"\x2a")
        self.assertTrue(self.scheduler.threads[0].blocked)
        # Simulate an unrelated scheduler wake. It must not extend or
        # complete the wait by rereading the now-different bytes.
        self.cpu.tsc = 2999
        self.scheduler.wake(0)
        self.scheduler.switch()
        with self.assertRaises(Blocked):
            self.wait(timeout=3)
        self.assertEqual(self.scheduler.next_deadline(), 3000)
        self.cpu.tsc = 3000
        self.assertTrue(self.scheduler.wake_sleepers(3000))
        self.scheduler.switch()
        self.assertEqual(self.wait(timeout=3), 0)
        self.assertEqual(self.errors, [1460])
        self.assertIsNone(self.scheduler.threads[0].waiting_until)
        self.assertEqual(self.wait(timeout=3), 1)

    def test_expired_wait_does_not_consume_single_notification(self):
        for _ in range(2):
            self.scheduler.create_thread(ADDR)
        with self.assertRaises(Blocked):
            self.wait(timeout=1)
        with self.assertRaises(Blocked):
            self.wait(timeout=5)
        self.cpu.tsc = 1000
        self.call("WakeByAddressSingle", ADDR)
        self.assertTrue(all(not self.scheduler.threads[i].blocked for i in (0,1)))
        self.scheduler.switch()
        self.assertEqual(self.wait(timeout=1), 0)
        self.scheduler.switch()
        self.assertEqual(self.wait(timeout=5), 1)
        self.assertEqual(self.errors, [1460])

    def test_notification_before_deadline_survives_suspension_and_compare_change(self):
        self.scheduler.create_thread(ADDR)
        with self.assertRaises(Blocked):
            self.wait(timeout=2)
        self.scheduler.threads[0].suspend_count = 1
        self.cpu.tsc = 1999
        self.call("WakeByAddressSingle", ADDR)
        self.assertIsNone(self.scheduler.threads[0].waiting_until)
        self.assertFalse(self.scheduler.threads[0].runnable)
        self.cpu.tsc = 10000
        self.memory.write(COMPARE, b"\xff"*4)
        self.scheduler.threads[0].suspend_count = 0
        self.scheduler.switch()
        self.assertEqual(self.wait(timeout=2), 1)
        self.assertEqual(self.errors, [])
        self.assertFalse(self.table.address_waits.pending)

    def test_invalid_retry_cleans_registration_and_halt_observer(self):
        self.scheduler.create_thread(ADDR)
        with self.assertRaises(Blocked):
            self.wait(timeout=2)
        self.scheduler.wake(0)
        self.scheduler.switch()
        self.assertEqual(self.wait(size=8,timeout=2), 0)
        self.assertEqual(self.errors, [87])
        self.assertIsNone(self.scheduler.next_deadline())
        self.assertFalse(self.table.address_waits.pending)
        with self.assertRaises(Blocked):
            self.wait()
        self.scheduler.wake(0)
        self.scheduler.switch()
        self.scheduler.exit_current(1)
        self.scheduler.switch()
        self.assertFalse(self.table.address_waits.pending)
        for address in (0, ADDR, 0xffffffffffffffff):
            self.assertEqual(self.call("WakeByAddressAll", address), 0)


def make_guest():
    names = ("WaitOnAddress", "WakeByAddressSingle", "CreateThread",
             "WaitForSingleObject", "GetLastError", "SetLastError")
    iat = {name: 0x20F0+i*8 for i, name in enumerate(names)}
    address, compare, result = 0x3040, 0x3048, 0x3100
    code = bytearray()

    def emit(hexstr):
        code.extend(bytes.fromhex(hexstr))

    def rel(prefix, target):
        emit(prefix)
        code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))

    def call(name):
        rel("ff 15", iat[name])

    def wait(ms):
        rel("48 8d 0d", address)
        rel("48 8d 15", compare)
        emit("41 b8 04 00 00 00 41 b9")
        code.extend(struct.pack("<I", ms))
        call("WaitOnAddress")

    def save(slot):
        rel("89 05", result+slot*4)

    emit("48 83 ec 38 b9 63 00 00 00")
    call("SetLastError")
    emit("31 c9 31 d2 49 b8")
    code.extend(struct.pack("<Q", BASE+0x1120))
    emit("45 31 c9 48 c7 44 24 20 00 00 00 00 48 c7 44 24 28 00 00 00 00")
    call("CreateThread")
    emit("48 89 c3")
    wait(INFINITE)
    save(0)
    call("GetLastError")
    save(1)
    rel("8b 05", address)
    save(2)
    emit("48 89 d9 ba ff ff ff ff")
    call("WaitForSingleObject")
    save(3)
    # Different bytes return immediately; then make them equal and expire.
    wait(0)
    save(4)
    rel("8b 05", address)
    rel("89 05", compare)
    wait(3)
    save(5)
    call("GetLastError")
    save(6)
    emit("48 83 c4 38 31 c0 c3")
    assert len(code) <= 0x120
    code.extend(bytes(0x120-len(code)))
    emit("48 83 ec 28 b8 2a 00 00 00")
    rel("89 05", address)
    rel("48 8d 0d", address)
    call("WakeByAddressSingle")
    emit("48 83 c4 28 31 c0 c3")
    data = build_image(code=bytes(code), callbacks=(), directory=(0,0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2180, 0x20F0)
    data[0x580:0x58D] = b"kernel32.dll\0"
    at = 0x21A0
    for i,name in enumerate(names):
        struct.pack_into("<Q", data, 0x480+i*8, at)
        struct.pack_into("<Q", data, 0x4F0+i*8, at)
        raw = b"\0\0"+name.encode("ascii")+b"\0"
        data[0x400+at-0x2000:0x400+at-0x2000+len(raw)] = raw
        at += len(raw)
    return data


class GuestAddressWaitTests(unittest.TestCase):
    def test_guest_value_change_notify_join_and_virtual_timeout(self):
        image = parse_pe(make_guest())
        with self.assertRaisesRegex(PEExecutionError, "WaitOnAddress"):
            create_pe_cpu(image, return_from_entry=True, win32_threads=True)
        for backend in ("interpreter", "jit", "native", "block"):
            with self.subTest(backend=backend):
                cpu = create_pe_cpu(image, return_from_entry=True, win32_threads=True,
                                    win32_sync=True, backend=backend)
                steps = cpu.run(max_steps=1000)
                self.assertLess(steps, 200)
                self.assertGreaterEqual(cpu.tsc-steps, 2900)
                self.assertEqual(struct.unpack("<7I", cpu.memory.read(BASE+0x3100,28)),
                                 (1,99,42,0,1,0,1460))
                self.assertTrue(all(thread.halted for thread in cpu.scheduler.threads))
