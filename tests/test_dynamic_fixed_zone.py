"""Checked dynamic-record fixed-offset calendar and year queries."""
from datetime import datetime, timedelta
import random
import struct
import unittest

from tests import test_fixed_zone_clock as fixed
from tests.test_clock import make_host
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.clock import clock_services, UTC_ZONE, UTC_DYNAMIC_ZONE
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

ZONE, SRC, OUT = 0x1100, 0x1400, 0x1500
CONVERT = ("SystemTimeToTzSpecificLocalTimeEx", "TzSpecificLocalTimeToSystemTimeEx")
YEAR = "GetTimeZoneInformationForYear"


def dynamic(bias):
    # The empty key terminator is significant; its unused tail and
    # alignment pad need not be initialized by the caller.
    return fixed.zone(bias) + b"\0\0" + b"!" * 254 + b"\x01" + b"!!!"


class DynamicFixedZoneTests(unittest.TestCase):
    def setUp(self):
        self.cpu, self.mem = make_host()
        self.errors = [42]
        self.api = clock_services(self.cpu, memory=self.mem, set_last_error=self.errors.append)

    def call(self, name, *args):
        return self.api["kernel32.dll", name](*args)

    def test_all_minute_offsets_and_independent_calendar_reference(self):
        rng = random.Random(7731)
        for bias in range(-1439, 1440):
            value = datetime(2000, 1, 1) + timedelta(
                days=rng.randrange(146097), milliseconds=rng.randrange(86400000))
            offset = 400 * rng.randrange(71)
            self.mem.write(ZONE, dynamic(bias))
            self.mem.write(SRC, fixed.calendar(value, offset, weekday=65535))
            self.cpu.tsc = rng.getrandbits(64)
            before = self.cpu.tsc
            self.assertEqual(self.call(CONVERT[0], ZONE, SRC, OUT), 1)
            self.assertEqual(self.mem.read(OUT, 16), fixed.calendar(value-timedelta(minutes=bias), offset))
            self.assertEqual(self.call(CONVERT[1], ZONE, OUT, SRC), 1)
            self.assertEqual(self.mem.read(SRC, 16), fixed.calendar(value, offset))
            self.assertEqual(self.call(YEAR, value.year+offset, ZONE, OUT), 1)
            self.assertEqual(self.mem.read(OUT, 172), fixed.zone(bias))
            self.assertEqual(self.cpu.tsc, before)
        self.assertEqual(self.errors, [42])

    def test_permanent_zone_roundtrip_year_boundaries_and_word_argument(self):
        self.mem.write(ZONE, b"!" * 432)
        self.assertEqual(self.call("GetDynamicTimeZoneInformation", ZONE), 0)
        self.assertEqual(self.mem.read(ZONE, 432), UTC_DYNAMIC_ZONE)
        for year in (1601, 2000, 30827, 0x1234567800000000 | 2024):
            for pointer in (ZONE, 0):
                self.mem.write(OUT-1, b"!" * 174)
                self.assertEqual(self.call(YEAR, year, pointer, OUT), 1)
                self.assertEqual(self.mem.read(OUT-1, 174), b"!" + UTC_ZONE + b"!")
        for year in (0, 1600, 30828, 65535, -1, True, 1 << 64):
            self.assertEqual(self.call(YEAR, year, ZONE, OUT), 0)
            self.assertEqual(self.mem.read(OUT, 172), UTC_ZONE)
        for source in (fixed.calendar(datetime(1601, 1, 1)),
                       fixed.calendar(datetime(2827, 12, 31, 23, 59, 59, 999000), 28000)):
            self.mem.write(SRC, source)
            for name in CONVERT:
                for pointer in (ZONE, 0):
                    self.assertEqual(self.call(name, pointer, SRC, OUT), 1)
                    self.assertEqual(self.mem.read(OUT, 16), source)
        self.assertEqual(self.errors, [42] + [87] * 7)

    def test_dynamic_record_rejection_without_partial_publication(self):
        self.mem.write(SRC, fixed.calendar(datetime(2024, 2, 29)))
        valid = dynamic(0)
        invalid = []
        for off, data in ((0, struct.pack("<i", 1440)), (70, b"\1\0"),
                          (154, b"\1\0"), (172, b"A\0"), (428, b"\0"), (428, b"\2")):
            record = bytearray(valid)
            record[off:off+len(data)] = data
            invalid.append(bytes(record))
        self.mem.map(0x3000, 431, "r", valid[:-1])
        self.mem.map(0x31af, 1, "r", valid[-1:])
        self.mem.map(0x4000, 432, "x", valid)
        self.mem.map(0x5000, 432, "r", valid)
        self.mem.map(0x6000, 171, "rw", b"!" * 171)
        self.mem.map(0x60ab, 1, "rw", b"!")
        self.mem.write(OUT, b"!" * 172)
        for record in invalid:
            self.mem.write(ZONE, record)
            for name in CONVERT:
                self.assertEqual(self.call(name, ZONE, SRC, OUT), 0)
            self.assertEqual(self.call(YEAR, 2024, ZONE, OUT), 0)
            self.assertEqual(self.mem.read(OUT, 172), b"!" * 172)
        for pointer in (0x3000, 0x4000, 0x1f00, -1, True, (1 << 64)-1):
            for name in CONVERT:
                self.assertEqual(self.call(name, pointer, SRC, OUT), 0)
            self.assertEqual(self.call(YEAR, 2024, pointer, OUT), 0)
            self.assertEqual(self.mem.read(OUT, 172), b"!" * 172)
        for out in (0, 0x5000, 0x6000, 0x1f80):
            self.assertEqual(self.call(YEAR, 2024, 0x5000, out), 0)
            self.assertEqual(self.mem.read(0x6000, 171), b"!" * 171)
            self.assertEqual(self.mem.read(0x60ab, 1), b"!")
        self.assertEqual(self.errors, [42]+[87]*40)

    def test_exact_spans_aliasing_and_range_failures(self):
        self.mem.map(0x3000, 432, "rw", dynamic(-330))
        self.mem.map(0x4000, 172, "w")
        value = datetime(2000, 1, 1, 0, 15, 2, 345000)
        for name, sign in zip(CONVERT, (-1, 1)):
            for out in (SRC, ZONE, ZONE+416, OUT):
                self.mem.write(ZONE, dynamic(-330))
                self.mem.write(SRC, fixed.calendar(value))
                initial = bytearray(self.mem.read(0x1000, 0x1000))
                result = fixed.calendar(value+timedelta(minutes=sign*-330))
                initial[out-0x1000:out-0x1000+16] = result
                self.assertEqual(self.call(name, ZONE, SRC, out), 1)
                self.assertEqual(self.mem.read(0x1000, 0x1000), initial)
        self.assertEqual(self.call(YEAR, 2024, 0x3000, 0x4000), 1)
        # Exact prefix copy into an overlapping slice of the zone record.
        self.mem.write(ZONE, dynamic(123))
        self.assertEqual(self.call(YEAR, 2024, ZONE, ZONE+80), 1)
        self.assertEqual(self.mem.read(ZONE+80, 172), fixed.zone(123))
        self.mem.write(ZONE, dynamic(1))
        self.mem.write(SRC, fixed.calendar(datetime(1601, 1, 1)))
        self.mem.write(OUT, b"!"*16)
        self.assertEqual(self.call(CONVERT[0], ZONE, SRC, OUT), 0)
        self.assertEqual(self.mem.read(OUT, 16), b"!"*16)
        self.mem.write(SRC, fixed.calendar(datetime(2827, 12, 31, 23, 59, 59, 999000), 28000))
        self.assertEqual(self.call(CONVERT[1], ZONE, SRC, OUT), 0)
        self.assertEqual(self.mem.read(OUT, 16), b"!"*16)
        self.assertEqual(self.errors, [42, 87, 87])

    def test_repeated_named_imports_four_engines(self):
        value = datetime(2000, 2, 29, 23, 30, 9, 123000)
        for name in (*CONVERT, YEAR):
            code = bytearray.fromhex("48 83 ec 28")

            def rel(op, target):
                code.extend(bytes.fromhex(op))
                code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))

            for i in range(2):
                if name == YEAR:
                    code.extend(bytes.fromhex("b9 e8 07 00 00"))  # 2024
                    rel("48 8d 15", 0x3000)
                    rel("4c 8d 05", 0x3000)  # prefix aliases itself
                else:
                    rel("48 8d 0d", 0x3000)
                    rel("48 8d 15", 0x31b0)
                    rel("4c 8d 05", 0x31c0+i*16)
                rel("ff 15", 0x2200+0x40*i)
                rel("89 05", 0x31e0+i*4)
            code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
            image, _ = fixture("kernel32.dll", (name,), bytes(code))
            with self.assertRaises(PEExecutionError):
                create_pe_cpu(image)
            for backend in backends():
                with self.subTest(name=name, backend=backend):
                    cpu = create_pe_cpu(image, win32_clock=True, backend=backend, return_from_entry=True)
                    try:
                        base = IMAGE_BASE
                        cpu.memory.write(base+0x3000, dynamic(-330))
                        cpu.memory.write(base+0x31b0, fixed.calendar(value))
                        cpu.run(1000)
                        self.assertEqual(struct.unpack("<2I", cpu.memory.read(base+0x31e0, 8)), (1, 1))
                        if name == YEAR:
                            self.assertEqual(cpu.memory.read(base+0x3000, 432), dynamic(-330))
                        else:
                            sign = -1 if name == CONVERT[0] else 1
                            self.assertEqual(cpu.memory.read(base+0x31c0, 32),
                                             fixed.calendar(value+timedelta(minutes=sign*-330))*2)
                    finally:
                        if cpu.native_runner is not None:
                            cpu.native_runner.close()
