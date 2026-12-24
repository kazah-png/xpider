"""Absolute UTC snapshots use guest time, never the host wall clock."""
from datetime import datetime, timedelta
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_clock import make_host
from tests.test_tls import build_image
from xpider_emu import codegen
from xpider_emu.clock import clock_services
from xpider_emu.memory import MemoryFault
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

EPOCH = 116444736000000000
U64 = (1 << 64)-1
MICROSECONDS_PER_DAY = 86_400_000_000
OUT = 0x1100
SYMBOLS = ("GetSystemTimeAsFileTime", "GetSystemTimePreciseAsFileTime",
           "GetSystemTime")


def tick_of(value):
    delta = value - datetime(1970, 1, 1)
    return (delta.days*86400 + delta.seconds)*1_000_000 + delta.microseconds


def fields_of(value):
    return (value.year, value.month, (value.weekday()+1) % 7, value.day,
            value.hour, value.minute, value.second, value.microsecond//1000)


def guest():
    names = (*SYMBOLS, "Sleep", "QueryPerformanceCounter")
    iat = {name: 0x20D0+i*8 for i, name in enumerate(names)}
    code = bytearray.fromhex("48 83 ec 28")

    def rel(op, target):
        code.extend(bytes.fromhex(op))
        code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))

    def read(name, out):
        rel("48 8d 0d", out)
        rel("ff 15", iat[name])

    read(SYMBOLS[0], 0x3100)
    code.extend(b"\xb9"+struct.pack("<I", 86_400_000))
    rel("ff 15", iat["Sleep"])
    read(SYMBOLS[1], 0x3108)
    read(SYMBOLS[2], 0x3110)
    read("QueryPerformanceCounter", 0x3120)
    code.append(0xf4)
    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2120, 0x20D0)
    data[0x520:0x52d] = b"kernel32.dll\0"
    for i, name in enumerate(names):
        rva = 0x2140+0x40*i
        struct.pack_into("<Q", data, 0x480+i*8, rva)
        struct.pack_into("<Q", data, 0x4d0+i*8, rva)
        offset = 0x400+rva-0x2000
        record = b"\0\0"+name.encode("ascii")+b"\0"
        data[offset:offset+len(record)] = record
    return data


class SystemClockTests(unittest.TestCase):
    def setUp(self):
        self.cpu, self.memory = make_host()
        self.api = clock_services(self.cpu, memory=self.memory)

    def call(self, symbol, pointer=OUT):
        return self.api["kernel32.dll", symbol](pointer)

    def filetime(self, symbol=SYMBOLS[0]):
        self.assertEqual(self.call(symbol), 0)
        return struct.unpack("<Q", self.memory.read(OUT, 8))[0]

    def systemtime(self):
        self.assertEqual(self.call(SYMBOLS[2]), 0)
        return struct.unpack("<8H", self.memory.read(OUT, 16))

    def test_filetime_epoch_precision_and_saturation(self):
        last = (U64-EPOCH)//10
        for tick in (0, 1, 999, 1000, 2**32-1, 2**32, 2**48, last-1,
                     last, last+1, U64):
            self.cpu.tsc = tick
            for symbol in SYMBOLS[:2]:
                self.assertEqual(self.filetime(symbol), min(U64, EPOCH+10*tick))
            self.assertEqual(self.cpu.tsc, tick)

    def test_calendar_boundaries_and_random_dates(self):
        dates = [datetime(1970, 1, 1), datetime(1970, 1, 1, 23, 59, 59, 999999),
                 datetime(1970, 1, 2), datetime(1999, 12, 31, 23, 59, 59, 999999),
                 datetime(2000, 2, 29, 12, 34, 56, 789999),
                 datetime(2100, 2, 28, 23, 59, 59, 999999), datetime(2100, 3, 1),
                 datetime(2400, 2, 29), datetime(9999, 12, 31, 23, 59, 59, 999999)]
        rng = random.Random(20261224)
        for _ in range(4096):
            dates.append(datetime(1970, 1, 1)+timedelta(
                days=rng.randrange(2_900_000), microseconds=rng.randrange(MICROSECONDS_PER_DAY)))
        for value in dates:
            self.cpu.tsc = tick_of(value)
            self.assertEqual(self.systemtime(), fields_of(value))

    def test_beyond_datetime_range_and_saturated_calendar(self):
        # Gregorian weekday and leap sequence repeats every 400 years;
        # use a date within Python's range as the reference for distant years.
        date = datetime(2000, 2, 29, 23, 59, 59, 123456)
        for cycles in (25, 50, 100):
            self.cpu.tsc = tick_of(date)+cycles*146097*MICROSECONDS_PER_DAY
            self.assertEqual(self.systemtime(),
                             (date.year+cycles*400, *fields_of(date)[1:]))
        self.cpu.tsc = U64
        self.assertEqual(self.filetime(), U64)
        # Independent 100-ns FILETIME origin; this fixture was calculated
        # by counting whole Gregorian years and month lengths.
        self.assertEqual(self.systemtime(), (60056, 5, 0, 28, 5, 36, 10, 955))

    def test_void_outputs_fault_without_partial_writes(self):
        self.memory.map(0, 32, "rw", b"!"*32)
        self.memory.map(0x3000, 32, "r", b"R"*32)
        self.memory.map(0x4000, 7, "rw", b"S"*7)
        self.memory.map(0x5000, 15, "rw", b"T"*15)
        for symbol in SYMBOLS:
            for ptr in (0, -1, True, 0x3000, 0x4000, 0x4007, U64):
                with self.subTest(symbol=symbol, pointer=ptr):
                    with self.assertRaises((ValueError, MemoryFault)):
                        self.call(symbol, ptr)
                    self.assertEqual(self.memory.read(0, 32), b"!"*32)
                    self.assertEqual(self.memory.read(0x4000, 7), b"S"*7)
            if symbol == SYMBOLS[2]:
                with self.assertRaises(MemoryFault):
                    self.call(symbol, 0x5000)
                self.assertEqual(self.memory.read(0x5000, 15), b"T"*15)
            self.memory.write(OUT, b"!"*32)
            size = 16 if symbol == SYMBOLS[2] else 8
            self.assertEqual(self.call(symbol, OUT+1), 0)
            self.assertEqual(self.memory.read(OUT, 1), b"!")
            self.assertEqual(self.memory.read(OUT+1+size, 31-size), b"!"*(31-size))

    def test_idle_jump_uses_same_epoch_and_resolution(self):
        self.cpu.tsc = MICROSECONDS_PER_DAY-250
        before = self.filetime()
        self.api["kernel32.dll", "Sleep"](1)
        self.assertEqual(self.filetime(SYMBOLS[1])-before, 10_000)
        self.assertEqual(self.systemtime(), (1970, 1, 5, 2, 0, 0, 0, 0))

    def test_guest_observes_utc_and_qpc_across_all_engines(self):
        image = parse_pe(guest())
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image, return_from_entry=True)
        backends = ["interpreter", "jit"]
        if load_library() is not None:
            backends.append("native")
            if codegen.available():
                backends.append("block")
        for scheduled in (False, True):
            reference = None
            for backend in backends:
                cpu = create_pe_cpu(image, return_from_entry=True, win32_clock=True,
                                    win32_threads=scheduled, backend=backend)
                try:
                    steps = cpu.run(max_steps=100)
                    raw = cpu.memory.read(0x140003100, 40)
                    first, second, *fields, qpc = struct.unpack("<2Q8HQ", raw)
                    self.assertEqual(first, EPOCH+40)
                    self.assertEqual(second, EPOCH+10*(qpc-6))
                    self.assertGreaterEqual(second-first, MICROSECONDS_PER_DAY*10)
                    self.assertEqual(tuple(fields), (1970, 1, 5, 2, 0, 0, 0, 0))
                    self.assertEqual(cpu.tsc, qpc+1)
                    if reference is None:
                        reference = (steps, cpu.tsc, raw)
                    self.assertEqual((steps, cpu.tsc, raw), reference)
                finally:
                    if cpu.native_runner is not None:
                        cpu.native_runner.close()


if __name__ == "__main__":
    unittest.main()
