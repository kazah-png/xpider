"""Elapsed time and FILETIME ordering in the deterministic working state."""
import random
import struct
import unittest

from tests.test_clock import make_host
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.clock import clock_services
from xpider_emu.memory import MemoryFault
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.sync import Blocked
from xpider_emu.threads import Scheduler

VOID = ("QueryInterruptTime", "QueryInterruptTimePrecise",
        "QueryUnbiasedInterruptTimePrecise")
BOOL = "QueryUnbiasedInterruptTime"
ALL = (*VOID, BOOL)
SRC, OUT = 0x1100, 0x1200
MAX = (1 << 64) - 1


class InterruptClockTests(unittest.TestCase):
    def setUp(self):
        self.cpu, self.mem = make_host()
        self.errors = []
        self.api = clock_services(self.cpu, memory=self.mem,
                                  set_last_error=self.errors.append)

    def call(self, symbol, *args):
        return self.api["kernel32.dll", symbol](*args)

    def test_exact_elapsed_units_and_saturation(self):
        rng = random.Random(2661)
        for t in (0, 1, 999, 1000, 2**32-1, 2**32, MAX//10-1,
                  MAX//10, MAX//10+1, MAX, *(rng.getrandbits(64) for _ in range(4096))):
            self.cpu.tsc = t
            expected = min(MAX, 10*t).to_bytes(8, "little")
            for name in ALL:
                self.mem.write(OUT-1, b"!"*10)
                self.assertEqual(self.call(name, OUT), int(name == BOOL))
                self.assertEqual(self.mem.read(OUT-1, 10), b"!"+expected+b"!")
                self.assertEqual(self.cpu.tsc, t)
            self.call("QueryPerformanceCounter", SRC)
            self.assertEqual(int.from_bytes(self.mem.read(SRC, 8), "little"), t)
        self.assertEqual(self.errors, [])

    def test_thread_sleep_is_not_system_suspend(self):
        self.cpu.tsc = 37
        self.call("Sleep", 50)
        for name in ALL:
            self.call(name, OUT)
            self.assertEqual(int.from_bytes(self.mem.read(OUT, 8), "little"), 500370)
        scheduler = Scheduler(self.mem, self.cpu)
        self.api = clock_services(self.cpu, scheduler, self.mem)
        with self.assertRaises(Blocked):
            self.call("Sleep", 5)
        self.assertTrue(scheduler.all_blocked())
        self.cpu.tsc = scheduler.next_deadline()
        scheduler.wake_sleepers(self.cpu.tsc)
        self.assertTrue(scheduler.switch())
        self.assertEqual(self.call("Sleep", 5), 0)
        for name in ALL:
            self.call(name, OUT)
            self.assertEqual(int.from_bytes(self.mem.read(OUT, 8), "little"), 550370)

    def test_filetime_order_uses_unsigned_full_record(self):
        rng = random.Random(1228)
        boundary = (0, 1, 2**32-1, 2**32, 2**63-1, 2**63, MAX)
        pairs = [(a, b) for a in boundary for b in boundary]
        for _ in range(4096):
            a, b = rng.getrandbits(64), rng.getrandbits(64)
            pairs.extend(((a, b), (a, a), (a, min(MAX, a+1))))
        self.cpu.tsc = 777
        for a, b in pairs:
            raw = struct.pack("<QQ", a, b)
            self.mem.write(SRC, raw)
            # Independent lexicographic high-word, low-word oracle.
            aw, bw = (a >> 32, a & 0xffffffff), (b >> 32, b & 0xffffffff)
            expected = (aw > bw) - (aw < bw)
            self.assertEqual(self.call("CompareFileTime", SRC, SRC+8), expected & 0xffffffff)
            self.assertEqual(self.call("CompareFileTime", SRC+8, SRC), -expected & 0xffffffff)
            self.assertEqual(self.mem.read(SRC, 16), raw)
        self.assertEqual(self.cpu.tsc, 777)
        self.assertEqual(self.errors, [])

    def test_overlapping_and_exact_end_comparison(self):
        raw = bytes.fromhex("ff 12 ab 34 00 01 22 33 44 55 66 77 88 99 aa bb")
        self.mem.write(SRC, raw)
        for offset in range(9):
            a, b = raw[:8][::-1], raw[offset:offset+8][::-1]
            self.assertEqual(self.call("CompareFileTime", SRC, SRC+offset),
                             ((a > b) - (a < b)) & 0xffffffff)
        self.mem.map(MAX-7, 8, "r", b"\xff"*8)
        self.assertEqual(self.call("CompareFileTime", SRC, MAX-7), 0xffffffff)
        self.assertEqual(self.call("CompareFileTime", MAX-7, MAX-7), 0)
        self.assertEqual(self.mem.read(SRC, 16), raw)

    def test_invalid_spans_do_not_publish(self):
        self.mem.map(0, 8, "rw", b"N"*8)
        self.mem.map(0x3000, 8, "r", b"R"*8)
        self.mem.map(0x4000, 7, "rw", b"S"*7)
        self.mem.map(0x4007, 8, "rw", b"T"*8)
        self.mem.map(0x5000, 8, "x", b"X"*8)
        invalid = (0, -1, True, 0x3000, 0x4000, 0x1ff9, MAX)
        for name in ALL:
            for ptr in invalid:
                if name == BOOL:
                    self.assertEqual(self.call(name, ptr), 0)
                else:
                    with self.assertRaises((ValueError, MemoryFault)):
                        self.call(name, ptr)
            self.assertEqual(self.call(name, 0x1ff8), int(name == BOOL))
        for ptr in (0, -1, True, 0x4000, 0x1ff9, 0x5000, MAX):
            for args in ((SRC, ptr), (ptr, SRC), (ptr, ptr)):
                with self.assertRaises((ValueError, MemoryFault)):
                    self.call("CompareFileTime", *args)
        self.assertEqual(self.errors, [87]*len(invalid))
        for ptr, raw in ((0, b"N"*8), (0x3000, b"R"*8),
                         (0x4000, b"S"*7), (0x4007, b"T"*8)):
            self.assertEqual(self.mem.read(ptr, len(raw)), raw)

    def test_repeated_named_imports_all_four_backends(self):
        for name in (*ALL, "CompareFileTime"):
            code = bytearray.fromhex("48 83 ec 28")
            def rel(op, target):
                code.extend(bytes.fromhex(op))
                code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))
            for i in range(2):
                if name == "CompareFileTime":
                    rel("48 8d 0d", 0x31c0+i*8)
                    rel("48 8d 15", 0x31c0+(1-i)*8)
                else:
                    rel("48 8d 0d", 0x3100+i*8)
                rel("ff 15", 0x2200+i*0x40)
                rel("89 05", 0x31e0+i*4)
            code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
            image, _ = fixture("kernel32.dll", (name,), bytes(code))
            with self.assertRaises(PEExecutionError):
                create_pe_cpu(image)
            for backend in backends():
                with self.subTest(name=name, backend=backend):
                    cpu = create_pe_cpu(image, win32_clock=True, backend=backend,
                                        return_from_entry=True)
                    try:
                        base = IMAGE_BASE
                        cpu.memory.write(base+0x31c0, struct.pack("<QQ", 2**32-1, 2**63))
                        cpu.run(1000)
                        returns = struct.unpack("<II", cpu.memory.read(base+0x31e0, 8))
                        if name == "CompareFileTime":
                            self.assertEqual(returns, (0xffffffff, 1))
                        else:
                            self.assertEqual(returns, (int(name == BOOL),)*2)
                            first, second = struct.unpack("<QQ", cpu.memory.read(base+0x3100, 16))
                            self.assertGreater(second, first)
                            self.assertEqual((first % 10, second % 10), (0, 0))
                            self.assertLessEqual(second, cpu.tsc*10)
                    finally:
                        if cpu.native_runner is not None:
                            cpu.native_runner.close()
