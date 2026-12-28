"""Checked DOS timestamp word pairs in the fixed UTC virtual clock."""
from datetime import datetime, timedelta
import random
import struct
import unittest

from tests.test_clock import make_host
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.clock import clock_services
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

SRC, OUT, TIME = 0x1100, 0x1200, 0x1210
FORWARD, BACK = "FileTimeToDosDateTime", "DosDateTimeToFileTime"
EPOCH = datetime(1601, 1, 1)
FIRST, LIMIT = datetime(1980, 1, 1), datetime(2108, 1, 1)
TICKS = 10_000_000
HIGH = 0xDEADBEEF12340000


def filetime(value):
    delta = value - EPOCH
    return (delta.days*86400 + delta.seconds)*TICKS + delta.microseconds*10


def pack(value):
    d = (value.year-1980)*512 + value.month*32 + value.day
    t = value.hour*2048 + value.minute*32 + value.second//2
    return d, t


class DosClockTests(unittest.TestCase):
    def setUp(self):
        self.cpu, self.mem = make_host()
        self.errors = [123]
        self.api = clock_services(self.cpu, memory=self.mem, set_last_error=self.errors.append)

    def call(self, symbol, *args):
        return self.api["kernel32.dll", symbol](*args)

    def check_value(self, value, extra=0):
        raw = filetime(value)+extra
        d,t = pack(value)
        self.mem.write(SRC, raw.to_bytes(8, "little"))
        self.mem.write(OUT-1, b"!"*4)
        self.mem.write(TIME-1, b"?"*4)
        self.assertEqual(self.call(FORWARD, SRC, OUT, TIME), 1)
        self.assertEqual(self.mem.read(OUT-1,4), b"!"+struct.pack("<H",d)+b"!")
        self.assertEqual(self.mem.read(TIME-1,4), b"?"+struct.pack("<H",t)+b"?")
        self.assertEqual(self.call(BACK, HIGH|d, HIGH|t, SRC), 1)
        self.assertEqual(int.from_bytes(self.mem.read(SRC,8),"little"),
                         raw-raw%(2*TICKS))

    def test_every_day_of_dos_calendar(self):
        for i in range((LIMIT-FIRST).days):
            value = FIRST + timedelta(days=i, seconds=(i*7919)%86400)
            self.check_value(value, i%10)
        self.assertEqual(self.errors,[123])
        self.assertEqual(self.cpu.tsc,0)

    def test_all_time_words_and_invalid_fields(self):
        rng = random.Random(0xD05)
        for t in range(65536):
            hour,rest = divmod(t,2048)
            minute,twoseconds = divmod(rest,32)
            date = datetime(2000,2,29)
            d,_ = pack(date)
            self.mem.write(OUT,b"!"*8)
            valid = hour<24 and minute<60 and twoseconds<30
            self.assertEqual(self.call(BACK,HIGH|d,HIGH|t,OUT),int(valid))
            if valid:
                expected = filetime(date+timedelta(hours=hour,minutes=minute,seconds=twoseconds*2))
                self.assertEqual(self.mem.read(OUT,8),expected.to_bytes(8,"little"))
            else:
                self.assertEqual(self.mem.read(OUT,8),b"!"*8)
                self.assertEqual(self.errors[-1],87)
        # All date-word patterns, including 2100 and invalid leap days.
        for d in range(65536):
            year,rem = divmod(d,512)
            month,day = divmod(rem,32)
            t = rng.randrange(24)*2048+rng.randrange(60)*32+rng.randrange(30)
            self.mem.write(OUT,b"!"*8)
            try:
                value = datetime(1980+year,month,day,t>>11,(t>>5)&63,(t&31)*2)
            except ValueError:
                self.assertEqual(self.call(BACK,HIGH|d,HIGH|t,OUT),0)
                self.assertEqual(self.mem.read(OUT,8),b"!"*8)
                self.assertEqual(self.errors[-1],87)
            else:
                self.assertEqual(self.call(BACK,HIGH|d,HIGH|t,OUT),1)
                self.assertEqual(self.mem.read(OUT,8),filetime(value).to_bytes(8,"little"))

    def test_precision_and_limits(self):
        rng = random.Random(731)
        for value in (FIRST,FIRST+timedelta(seconds=1),LIMIT-timedelta(microseconds=1),
                      datetime(2000,2,29,23,59,59,999999),
                      datetime(2100,3,1),*(FIRST+timedelta(
                          seconds=rng.randrange((LIMIT-FIRST).days*86400),
                          microseconds=rng.randrange(1_000_000)) for _ in range(2048))):
            self.check_value(value,9)
        self.assertEqual(self.errors,[123])
        for raw in (0,filetime(FIRST)-1,filetime(LIMIT),2**63-1,2**63,2**64-1):
            self.mem.write(SRC,raw.to_bytes(8,"little"))
            self.mem.write(OUT,b"!"*2)
            self.mem.write(TIME,b"?"*2)
            self.assertEqual(self.call(FORWARD,SRC,OUT,TIME),0)
            self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.mem.read(OUT,2),b"!"*2)
            self.assertEqual(self.mem.read(TIME,2),b"?"*2)

    def test_input_aliases_and_atomic_two_word_writes(self):
        value=datetime(2026,12,28,8,30,1)
        raw=filetime(value).to_bytes(8,"little")
        d,t=pack(value)
        for date_offset in range(-2,9):
            for time_offset in range(-2,9):
                self.mem.write(SRC-4,b"!"*20)
                self.mem.write(SRC,raw)
                expected=bytearray(self.mem.read(SRC-4,20))
                success=abs(date_offset-time_offset)>=2
                if success:
                    for offset,word in ((date_offset,d),(time_offset,t)):
                        expected[4+offset:6+offset]=struct.pack("<H",word)
                self.assertEqual(self.call(FORWARD,SRC,SRC+date_offset,SRC+time_offset),int(success))
                self.assertEqual(self.mem.read(SRC-4,20),expected)
                if not success:self.assertEqual(self.errors[-1],87)

    def test_exact_spans_and_bad_second_output(self):
        self.mem.map(0,512,"rw",b"!"*512)
        self.mem.map(0x3000,16,"r",b"R"*16)
        self.mem.map(0x4000,1,"rw",b"L")
        self.mem.map(0x4001,9,"rw",b"R"*9)
        self.mem.map(2**64-8,8,"rw",b"!"*8)
        f=filetime(FIRST)
        self.mem.write(SRC,f.to_bytes(8,"little"))
        for bad in (0,True,-1,0x3000,0x4000,0x1fff,2**64-1):
            self.mem.write(OUT,b"!"*2)
            self.assertEqual(self.call(FORWARD,SRC,OUT,bad),0)
            self.assertEqual(self.call(FORWARD,SRC,bad,OUT),0)
            self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.mem.read(OUT,2),b"!"*2)
            self.assertEqual(self.mem.read(0x4000,1),b"L")
            self.assertEqual(self.mem.read(0x4001,9),b"R"*9)
        for bad in (0,True,-1,0x4000,0x1ff9,2**64-7):
            self.assertEqual(self.call(FORWARD,bad,OUT,TIME),0)
            self.assertEqual(self.errors[-1],87)
        d,t=pack(FIRST)
        for bad in (0,True,-1,0x3000,0x4000,0x1ff9,2**64-7):
            self.assertEqual(self.call(BACK,d,t,bad),0)
            self.assertEqual(self.errors[-1],87)
        self.assertEqual(self.call(BACK,d,t,2**64-8),1)
        self.assertEqual(self.mem.read(2**64-8,8),f.to_bytes(8,"little"))
        self.assertEqual(self.call(FORWARD,2**64-8,2**64-4,2**64-2),1)
        self.assertEqual(self.mem.read(2**64-4,4),struct.pack("<HH",d,t))


class DosClockGuestTests(unittest.TestCase):
    def test_repeated_named_imports_all_four_engines(self):
        for name in (FORWARD,BACK):
            code=bytearray.fromhex("48 83 ec 28")
            def rel(op,target):
                code.extend(bytes.fromhex(op))
                code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
            value=datetime(2000,2,29,23,59,58)
            d,t=pack(value)
            for i in range(2):
                if name==FORWARD:
                    rel("48 8d 0d",0x31c0)
                    rel("48 8d 15",0x3100+i*4)
                    rel("4c 8d 05",0x3102+i*4)
                else:
                    code.extend(bytes.fromhex("48 b9")+struct.pack("<Q",HIGH|d))
                    code.extend(bytes.fromhex("48 ba")+struct.pack("<Q",HIGH|t))
                    rel("4c 8d 05",0x3100+i*8)
                rel("ff 15",0x2200+0x40*i)
                rel("89 05",0x31e0+i*4)
            code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
            image,_=fixture("kernel32.dll",(name,),bytes(code))
            with self.assertRaises(PEExecutionError):create_pe_cpu(image)
            for backend in backends():
                cpu=create_pe_cpu(image,win32_clock=True,backend=backend,
                                  return_from_entry=True)
                try:
                    raw=filetime(value).to_bytes(8,"little")
                    cpu.memory.write(IMAGE_BASE+0x31c0,raw)
                    cpu.run(1000)
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x31e0,8),struct.pack("<II",1,1))
                    expected=struct.pack("<HH",d,t)*2 if name==FORWARD else raw*2
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100,len(expected)),expected)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
