"""Fixed UTC local-time facade: records, aliases and independent guest time."""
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

SRC, OUT = 0x1100, 0x1200
CONVERSIONS = ("FileTimeToLocalFileTime", "LocalFileTimeToFileTime")
ZONES = (("GetTimeZoneInformation", 172), ("GetDynamicTimeZoneInformation", 432))
INVALID = 0xffffffff


def zone_record(size):
    raw = bytearray(size)
    raw[4:10] = b"U\0T\0C\0"
    if size == 432:
        raw[428] = 1  # daylight adjustment disabled
    return bytes(raw)


class LocalClockTests(unittest.TestCase):
    def setUp(self):
        self.cpu, self.mem = make_host()
        self.errors = []
        self.api = clock_services(self.cpu, memory=self.mem, set_last_error=self.errors.append)

    def call(self, symbol, *args):
        return self.api["kernel32.dll", symbol](*args)

    def test_calendar_matches_utc_without_host_time(self):
        rng = random.Random(20261228)
        last = ((1 << 64)-1-116444736000000000)//10
        for tick in (0, 1, 999, 1000, 86400000000-1, 86400000000,
                     last, last+1, (1 << 64)-1, *(rng.getrandbits(59) for _ in range(2048))):
            self.cpu.tsc = tick
            self.assertEqual(self.call("GetLocalTime", OUT), 0)
            self.assertEqual(self.call("GetSystemTime", SRC), 0)
            self.assertEqual(self.mem.read(OUT, 16), self.mem.read(SRC, 16))
            self.assertEqual(self.cpu.tsc, tick)
        self.assertEqual(self.errors, [])

    def test_timezone_full_layout(self):
        for tick in (0, 1, 2**32, 2**63, 2**64-1):
            self.cpu.tsc = tick
            for symbol, size in ZONES:
                self.mem.write(OUT, b"!"*(size+2))
                self.assertEqual(self.call(symbol, OUT+1), 0)
                self.assertEqual(self.mem.read(OUT, size+2), b"!"+zone_record(size)+b"!")
                self.assertEqual(self.cpu.tsc, tick)
        self.assertEqual(self.errors, [])

    def test_exact_filetime_roundtrips_and_invalid_domain(self):
        rng = random.Random(513)
        for value in (0, 1, 9999, 10000, 2**32-1, 2**32, 2**63-1,
                      *(rng.getrandbits(63) for _ in range(4096))):
            raw = value.to_bytes(8, "little")
            self.mem.write(SRC, raw)
            self.assertEqual(self.call(CONVERSIONS[0], SRC, OUT), 1)
            self.assertEqual(self.mem.read(OUT, 8), raw)
            self.assertEqual(self.call(CONVERSIONS[1], OUT, SRC), 1)
            self.assertEqual(self.mem.read(SRC, 8), raw)
        self.assertEqual(self.errors, [])
        for symbol in CONVERSIONS:
            for value in (2**63, 2**63+1, 2**64-1):
                self.mem.write(SRC, value.to_bytes(8, "little"))
                self.mem.write(OUT, b"!"*8)
                self.assertEqual(self.call(symbol, SRC, OUT), 0)
                self.assertEqual(self.mem.read(OUT, 8), b"!"*8)
        self.assertEqual(self.errors, [87]*6)
        self.assertEqual(self.cpu.tsc, 0)

    def test_overlapping_but_distinct_conversion_records(self):
        raw = bytes.fromhex("01 23 45 67 89 ab cd 6f")
        for symbol in CONVERSIONS:
            for offset in range(-7, 8):
                self.mem.write(SRC-8, b"!"*24)
                self.mem.write(SRC, raw)
                expected = bytearray(self.mem.read(SRC-8, 24))
                if offset:
                    expected[8+offset:16+offset] = raw
                self.assertEqual(self.call(symbol, SRC, SRC+offset), int(offset != 0))
                self.assertEqual(self.mem.read(SRC-8, 24), expected)
        self.assertEqual(self.errors, [87, 87])

    def test_exact_spans_and_failure_publication(self):
        self.mem.map(0, 512, "rw", b"!"*512)
        self.mem.map(0x3000, 512, "r", b"R"*512)
        self.mem.map(0x4000, 7, "rw", b"S"*7)
        self.mem.map(0x4007, 433, "rw", b"T"*433)
        for symbol, width in (*ZONES, ("GetLocalTime", 16)):
            for ptr in (0, -1, True, 0x3000, 0x4000, 0x2001-width, 2**64-1):
                if symbol == "GetLocalTime":
                    with self.assertRaises((ValueError, MemoryFault)):
                        self.call(symbol, ptr)
                else:
                    self.assertEqual(self.call(symbol, ptr), INVALID)
                self.assertEqual(self.mem.read(0, 512), b"!"*512)
                self.assertEqual(self.mem.read(0x4000, 7), b"S"*7)
                self.assertEqual(self.mem.read(0x4007, 433), b"T"*433)
            self.assertEqual(self.call(symbol, 0x2000-width), 0)
        self.mem.write(SRC, bytes(8))
        for symbol in CONVERSIONS:
            self.mem.write(OUT, b"!"*8)
            for ptr in (0, -1, True, 0x4000, 0x1ff9, 2**64-1):
                self.assertEqual(self.call(symbol, ptr, OUT), 0)
                self.assertEqual(self.mem.read(OUT, 8), b"!"*8)
            for ptr in (0, -1, True, 0x3000, 0x4000, 0x1ff9, 2**64-1):
                self.assertEqual(self.call(symbol, SRC, ptr), 0)
                self.assertEqual(self.mem.read(0x4000, 7), b"S"*7)
        self.assertEqual(self.errors, [87]*(2*7 + 2*13))

    def test_repeated_named_imports_across_all_cpu_selections(self):
        for name in ("GetLocalTime", *CONVERSIONS, *(n for n, _ in ZONES)):
            code = bytearray.fromhex("48 83 ec 28")
            def rel(op, target):
                code.extend(bytes.fromhex(op))
                code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))
            for i in range(2):
                if name in CONVERSIONS:
                    rel("48 8d 0d", 0x31c0)
                    rel("48 8d 15", 0x3100+i*8)
                else:
                    rel("48 8d 0d", 0x3000)
                rel("ff 15", 0x2200+0x40*i)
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
                        raw = bytes.fromhex("87 65 43 21 01 23 45 67")
                        cpu.memory.write(base+0x31c0, raw)
                        cpu.run(1000)
                        result = struct.unpack("<II", cpu.memory.read(base+0x31e0, 8))
                        if name in CONVERSIONS:
                            self.assertEqual(result, (1, 1))
                            self.assertEqual(cpu.memory.read(base+0x3100, 16), raw*2)
                        elif name == "GetLocalTime":
                            self.assertEqual(result, (0, 0))
                            self.assertEqual(struct.unpack("<8H", cpu.memory.read(base+0x3000, 16)),
                                             (1970, 1, 4, 1, 0, 0, 0, 0))
                        else:
                            self.assertEqual(result, (0, 0))
                            width = dict(ZONES)[name]
                            self.assertEqual(cpu.memory.read(base+0x3000, width), zone_record(width))
                    finally:
                        if cpu.native_runner is not None:
                            cpu.native_runner.close()
