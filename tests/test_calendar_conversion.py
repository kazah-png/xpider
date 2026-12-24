"""Pure UTC guest calendar conversion, independent of the emulated clock."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_clock import make_host
from tests.test_tls import build_image
from xpider_emu import codegen
from xpider_emu.clock import clock_services
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

FORWARD = "FileTimeToSystemTime"
REVERSE = "SystemTimeToFileTime"
SRC, OUT = 0x1100, 0x1200
TICKS_PER_DAY = 864_000_000_000


def calendar_reference(y, m, d, h, minute, s, ms):
    # Independent ordinal formula: number of whole Gregorian years since
    # year 1, plus the preceding month lengths. No cycle reduction or
    # calls to the emulator's date conversion.
    def prior_years(year):
        q = year-1
        return 365*q + q//4 - q//100 + q//400
    leap = y%4 == 0 and (y%100 != 0 or y%400 == 0)
    lengths = (31,28+leap,31,30,31,30,31,31,30,31,30,31)
    days = prior_years(y)-prior_years(1601)+sum(lengths[:m-1])+d-1
    tick = days*TICKS_PER_DAY + (((h*60+minute)*60+s)*1000+ms)*10000
    return tick, (days+1)%7  # Monday, January 1, 1601.


class CalendarConversionTests(unittest.TestCase):
    def setUp(self):
        self.cpu, self.mem = make_host()
        self.errors = []
        self.api = clock_services(self.cpu, memory=self.mem, set_last_error=self.errors.append)

    def call(self, symbol, src=SRC, dst=OUT):
        return self.api["kernel32.dll",symbol](src,dst)

    def test_calendar_boundaries_and_full_year_range(self):
        rng=random.Random(3012)
        cases=[(1601,1,1,0,0,0,0),(1604,2,29,12,34,56,789),
               (1900,2,28,23,59,59,999),(2000,2,29,0,0,0,0),
               (2100,3,1,3,4,5,6),(2400,2,29,23,59,59,999),
               (10000,2,29,1,2,3,4),(30827,12,31,23,59,59,999)]
        for _ in range(4096):
            cases.append((rng.randint(1601,30827),rng.randint(1,12),rng.randint(1,28),
                          rng.randrange(24),rng.randrange(60),rng.randrange(60),rng.randrange(1000)))
        self.cpu.tsc=12345678
        for y,m,d,h,minute,s,ms in cases:
            tick, weekday=calendar_reference(y,m,d,h,minute,s,ms)
            self.mem.write(SRC,struct.pack("<8H",y,m,0xffff,d,h,minute,s,ms))
            self.assertEqual(self.call(REVERSE),1)
            self.assertEqual(self.mem.read(OUT,8),struct.pack("<Q",tick))
            self.assertEqual(self.call(FORWARD,OUT,SRC),1)
            self.assertEqual(struct.unpack("<8H",self.mem.read(SRC,16)),
                             (y,m,weekday,d,h,minute,s,ms))
        self.assertEqual(self.cpu.tsc,12345678)
        self.assertEqual(self.errors,[])

    def test_filetime_precision_and_high_bit_boundary(self):
        for tick in (0,1,9999,10000,2**32-1,2**32,116444736000000000+1234567):
            self.mem.write(SRC,struct.pack("<Q",tick))
            self.assertEqual(self.call(FORWARD),1)
            self.assertEqual(self.call(REVERSE,OUT,SRC),1)
            self.assertEqual(struct.unpack("<Q",self.mem.read(SRC,8))[0],tick//10000*10000)
        self.mem.write(SRC,struct.pack("<Q",(1<<63)-1))
        self.assertEqual(self.call(FORWARD),1)
        self.assertEqual(struct.unpack("<8H",self.mem.read(OUT,16)),(30828,9,4,14,2,48,5,477))
        for tick in (1<<63,(1<<63)+1,(1<<64)-1):
            self.mem.write(SRC,struct.pack("<Q",tick))
            self.mem.write(OUT,b"!"*16)
            self.assertEqual(self.call(FORWARD),0)
            self.assertEqual(self.mem.read(OUT,16),b"!"*16)
        self.assertEqual(self.errors,[87]*3)

    def test_invalid_calendar_fields_and_nonleap_centuries(self):
        good=[2000,2,3,29,23,59,59,999]
        for field,bad in ((0,0),(0,1600),(0,1900),(0,2100),(0,30828),
                          (1,0),(1,13),(3,0),(3,30),(4,24),(5,60),(6,60),(7,1000)):
            values=good.copy()
            values[field]=bad
            self.mem.write(SRC,struct.pack("<8H",*values))
            self.mem.write(OUT,b"!"*16)
            self.assertEqual(self.call(REVERSE),0,values)
            self.assertEqual(self.mem.read(OUT,16),b"!"*16)
        self.assertEqual(self.errors,[87]*13)
        for weekday in (0,6,7,65535):
            values=good.copy()
            values[2]=weekday
            self.mem.write(SRC,struct.pack("<8H",*values))
            self.assertEqual(self.call(REVERSE),1)
            self.assertEqual(struct.unpack("<Q",self.mem.read(OUT,8))[0],
                             calendar_reference(2000,2,29,23,59,59,999)[0])
        self.assertEqual(self.errors,[87]*13)

    def test_checked_full_spans_no_partial_writes(self):
        self.mem.map(0,32,"rw",b"!"*32)
        self.mem.map(0x3000,16,"r",bytes(16))
        self.mem.map(0x4000,7,"rw",b"!"*7)
        self.mem.map(0x5000,15,"rw",b"!"*15)
        valid=struct.pack("<8H",2000,1,0,1,0,0,0,0)
        for symbol,size,width in ((FORWARD,8,16),(REVERSE,16,8)):
            self.mem.write(SRC,bytes(8) if symbol==FORWARD else valid)
            self.mem.write(OUT,b"!"*32)
            for ptr in (0,-1,True,0x6000,0x2001-size):
                self.assertEqual(self.call(symbol,ptr,OUT),0)
                self.assertEqual(self.mem.read(OUT,32),b"!"*32)
            for ptr in (0,-1,True,0x6000,0x3000,0x4000,0x2001-width):
                self.assertEqual(self.call(symbol,SRC,ptr),0)
            self.assertEqual(self.mem.read(0,32),b"!"*32)
            self.assertEqual(self.mem.read(0x4000,7),b"!"*7)
            if symbol==FORWARD:
                self.assertEqual(self.call(symbol,SRC,0x5000),0)
                self.assertEqual(self.mem.read(0x5000,15),b"!"*15)
            self.assertEqual(self.call(symbol,SRC,OUT+1),1)
            self.assertEqual(self.mem.read(OUT,1),b"!")
            self.assertEqual(self.mem.read(OUT+1+width,31-width),b"!"*(31-width))
        self.assertTrue(all(error==87 for error in self.errors))

    def test_overlap_snapshots_and_clock_independence(self):
        for offset in (-4,0,4):
            self.mem.write(SRC-4,b"!"*32)
            self.mem.write(SRC,struct.pack("<Q",116444736000000000))
            dst=SRC+offset
            self.assertEqual(self.call(FORWARD,SRC,dst),1)
            self.assertEqual(struct.unpack("<8H",self.mem.read(dst,16)),(1970,1,4,1,0,0,0,0))
            self.assertEqual(self.call(REVERSE,dst,SRC),1)
            self.assertEqual(struct.unpack("<Q",self.mem.read(SRC,8))[0],116444736000000000)
        self.assertEqual(self.cpu.tsc,0)
        self.assertEqual(self.errors,[])


def guest():
    names=(FORWARD,REVERSE,"SetLastError","GetLastError")
    iat={name:0x20D0+i*8 for i,name in enumerate(names)}
    code=bytearray.fromhex("48 83 ec 28")
    def rel(op,target):
        code.extend(bytes.fromhex(op))
        code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    code.extend(bytes.fromhex("b9 2a 00 00 00"))
    rel("ff 15",iat["SetLastError"])
    for i,(name,src,dst) in enumerate(((FORWARD,0x3100,0x3120),
                                     (REVERSE,0x3120,0x3140),
                                     (FORWARD,0x3110,0x3150))):
        rel("48 8d 0d",src)
        rel("48 8d 15",dst)
        rel("ff 15",iat[name])
        rel("89 05",0x3170+8*i)
        rel("ff 15",iat["GetLastError"])
        rel("89 05",0x3174+8*i)
    code.append(0xf4)
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2120,0x20D0)
    data[0x520:0x52d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x2140+0x40*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4d0+i*8,rva)
        offset=0x400+rva-0x2000
        record=b"\0\0"+name.encode("ascii")+b"\0"
        data[offset:offset+len(record)]=record
    struct.pack_into("<Q",data,0xB00,116444736000000000+1234567)
    struct.pack_into("<Q",data,0xB10,1<<63)
    data[0xB50:0xB60]=b"!"*16
    return data


class CalendarGuestTests(unittest.TestCase):
    def test_thread_error_and_pure_conversion_across_engines(self):
        image=parse_pe(guest())
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,return_from_entry=True,win32_threads=True)
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            with self.subTest(backend=backend):
                cpu=create_pe_cpu(image,return_from_entry=True,win32_clock=True,
                                  win32_threads=True,backend=backend)
                try:
                    cpu.run(max_steps=100)
                    base=image.image_base
                    self.assertEqual(struct.unpack("<8H",cpu.memory.read(base+0x3120,16)),
                                     (1970,1,4,1,0,0,0,123))
                    self.assertEqual(struct.unpack("<Q",cpu.memory.read(base+0x3140,8))[0],
                                     116444736001230000)
                    self.assertEqual(cpu.memory.read(base+0x3150,16),b"!"*16)
                    self.assertEqual(struct.unpack("<6I",cpu.memory.read(base+0x3170,24)),
                                     (1,42,1,42,0,87))
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()
