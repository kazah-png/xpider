"""Pure fixed-offset SYSTEMTIME conversions, with exact guest ABI records."""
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

ZONE,SRC,OUT=0x1100,0x1300,0x1400
NAMES=("SystemTimeToTzSpecificLocalTime","TzSpecificLocalTimeToSystemTime")


def calendar(value,year_delta=0,weekday=None):
    return struct.pack("<8H",value.year+year_delta,value.month,
                       (value.weekday()+1)%7 if weekday is None else weekday,
                       value.day,value.hour,value.minute,value.second,
                       value.microsecond//1000)


def zone(bias,standard=0,daylight=0):
    # Unknown names, disabled transition fields and secondary biases
    # are deliberately dirty; only bias and both months participate.
    raw=bytearray(b"!"*172)
    struct.pack_into("<i",raw,0,bias)
    struct.pack_into("<H",raw,70,standard)
    struct.pack_into("<H",raw,154,daylight)
    struct.pack_into("<i",raw,84,-2147483648)
    struct.pack_into("<i",raw,168,2147483647)
    return bytes(raw)


class FixedZoneTests(unittest.TestCase):
    def setUp(self):
        self.cpu,self.mem=make_host()
        self.errors=[42]
        self.api=clock_services(self.cpu,memory=self.mem,set_last_error=self.errors.append)

    def call(self,name,*args):
        return self.api["kernel32.dll",name](*args)

    def test_every_bounded_minute_bias_in_both_directions(self):
        for bias in range(-1439,1440):
            self.mem.write(ZONE,zone(bias))
            for value in (datetime(2000,2,29,0,15,4,125000),
                          datetime(2100,3,1,23,45,59,999000)):
                for name,sign in zip(NAMES,(-1,1)):
                    self.mem.write(SRC,calendar(value,weekday=65535))
                    self.mem.write(OUT,b"!"*16)
                    self.assertEqual(self.call(name,ZONE,SRC,OUT),1)
                    self.assertEqual(self.mem.read(OUT,16),
                                     calendar(value+timedelta(minutes=sign*bias)))
        self.assertEqual(self.errors,[42])
        self.assertEqual(self.cpu.tsc,0)

    def test_seeded_four_century_cycle_roundtrips_and_weekday_normalization(self):
        rng=random.Random(301230)
        for _ in range(4096):
            representative=datetime(2000,1,1)+timedelta(
                days=rng.randrange(146097),milliseconds=rng.randrange(86400000))
            offset=rng.randrange(71)*400
            bias=rng.randrange(-1439,1440)
            self.mem.write(ZONE,zone(bias))
            self.mem.write(SRC,calendar(representative,offset,weekday=1234))
            self.cpu.tsc=rng.getrandbits(64)
            before=self.cpu.tsc
            self.assertEqual(self.call(NAMES[0],ZONE,SRC,OUT),1)
            self.assertEqual(self.mem.read(OUT,16),
                             calendar(representative-timedelta(minutes=bias),offset))
            self.assertEqual(self.call(NAMES[1],ZONE,OUT,SRC),1)
            self.assertEqual(self.mem.read(SRC,16),calendar(representative,offset))
            self.assertEqual(self.cpu.tsc,before)
        self.assertEqual(self.errors,[42])

    def test_fixed_utc_null_and_exact_calendar_boundaries(self):
        earliest=datetime(1601,1,1)
        latest=datetime(2827,12,31,23,59,59,999000)
        for source,bias,name,want in (
                (calendar(earliest),0,NAMES[0],calendar(earliest)),
                (calendar(earliest),-1,NAMES[0],calendar(earliest+timedelta(minutes=1))),
                (calendar(earliest),1,NAMES[0],None),
                (calendar(earliest),-1,NAMES[1],None),
                (calendar(latest,28000),0,NAMES[1],calendar(latest,28000)),
                (calendar(latest,28000),-1,NAMES[0],None),
                (calendar(latest,28000),1,NAMES[1],None),
                (calendar(latest,28000),1,NAMES[0],calendar(latest-timedelta(minutes=1),28000))):
            self.mem.write(ZONE,zone(bias))
            self.mem.write(SRC,source)
            self.mem.write(OUT,b"!"*16)
            self.assertEqual(self.call(name,ZONE,SRC,OUT),int(want is not None))
            self.assertEqual(self.mem.read(OUT,16),want if want is not None else b"!"*16)
        self.mem.write(ZONE,zone(345))
        self.mem.write(SRC,calendar(datetime(2024,2,29,23,5),weekday=4321))
        for name in NAMES:
            self.assertEqual(self.call(name,0,SRC,OUT),1)
            self.assertEqual(self.mem.read(OUT,16),calendar(datetime(2024,2,29,23,5)))
        self.assertEqual(self.errors,[42]+[87]*4)

    def test_snapshot_aliasing_and_exact_output(self):
        value=datetime(2000,1,1,0,5,7,99000)
        raw=calendar(value)
        for name,sign in zip(NAMES,(-1,1)):
            for out in (SRC-15,SRC,SRC+15,ZONE,ZONE+68,ZONE+156):
                self.mem.write(ZONE,zone(345))
                self.mem.write(SRC,raw)
                initial=bytearray(self.mem.read(0x1000,0x1000))
                initial[out-0x1000:out-0x1000+16]=calendar(value+timedelta(minutes=sign*345))
                self.assertEqual(self.call(name,ZONE,SRC,out),1)
                self.assertEqual(self.mem.read(0x1000,0x1000),initial)
        self.assertEqual(self.errors,[42])

    def test_malformed_records_and_exact_read_write_spans(self):
        value=calendar(datetime(2000,2,29))
        self.mem.map(0,512,"rw",b"!"*512)
        self.mem.map(0x3000,512,"r",b"!"*512)
        self.mem.map(0x4000,15,"rw",b"!"*15)
        self.mem.map(0x400f,157,"rw",b"!"*157)
        self.mem.map(0x5000,172,"x",b"!"*172)
        for name in NAMES:
            self.mem.write(SRC,value)
            for record in (zone(-1440),zone(1440),zone(-2147483648),zone(2147483647),
                           zone(0,1,0),zone(0,0,1),zone(0,1,1)):
                self.mem.write(ZONE,record)
                self.mem.write(OUT,b"!"*16)
                self.assertEqual(self.call(name,ZONE,SRC,OUT),0)
                self.assertEqual(self.mem.read(OUT,16),b"!"*16)
            self.mem.write(ZONE,zone(0))
            for index,replacement in ((0,1600),(0,30828),(1,0),(1,13),(3,0),(3,30),
                                      (4,24),(5,60),(6,60),(7,1000)):
                raw=bytearray(value);struct.pack_into("<H",raw,2*index,replacement)
                self.mem.write(SRC,raw)
                self.assertEqual(self.call(name,ZONE,SRC,OUT),0)
                self.assertEqual(self.mem.read(OUT,16),b"!"*16)
            self.mem.write(SRC,value)
            for args in ((True,SRC,OUT),(-1,SRC,OUT),(2**64-1,SRC,OUT),
                         (0x1f55,SRC,OUT),(0x4000,SRC,OUT),(0x5000,SRC,OUT),
                         (ZONE,0,OUT),(ZONE,-1,OUT),(ZONE,True,OUT),
                         (ZONE,0x1ff1,OUT),(ZONE,0x4000,OUT),(ZONE,0x5000,OUT),
                         (ZONE,SRC,0),(ZONE,SRC,True),(ZONE,SRC,-1),(ZONE,SRC,0x3000),
                         (ZONE,SRC,0x4000),(ZONE,SRC,0x1ff1),(ZONE,SRC,2**64-1)):
                self.assertEqual(self.call(name,*args),0)
                self.assertEqual(self.mem.read(OUT,16),b"!"*16)
                self.assertEqual(self.mem.read(0,512),b"!"*512)
                self.assertEqual(self.mem.read(0x4000,15),b"!"*15)
                self.assertEqual(self.mem.read(0x400f,157),b"!"*157)
            # Exact last byte of a single mapping is allowed for each record.
            self.mem.write(0x2000-172,zone(0))
            self.assertEqual(self.call(name,0x2000-172,SRC,0x2000-16),1)
            self.assertEqual(self.mem.read(0x2000-16,16),value)
        self.assertEqual(self.errors,[42]+[87]*72)

    def test_new_named_imports_on_all_execution_selections(self):
        value=datetime(2000,2,29,23,30,9,123000)
        for name,sign in zip(NAMES,(-1,1)):
            code=bytearray.fromhex("48 83 ec 28")
            def rel(op,target):
                code.extend(bytes.fromhex(op))
                code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
            for i in range(2):
                rel("48 8d 0d",0x3000)
                rel("48 8d 15",0x3100)
                rel("4c 8d 05",0x3120+i*16)
                rel("ff 15",0x2200+0x40*i)
                rel("89 05",0x31e0+i*4)
            code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
            image,_=fixture("kernel32.dll",(name,),bytes(code))
            with self.assertRaises(PEExecutionError):create_pe_cpu(image)
            for backend in backends():
                cpu=create_pe_cpu(image,win32_clock=True,backend=backend,return_from_entry=True)
                try:
                    base=IMAGE_BASE
                    cpu.memory.write(base+0x3000,zone(-330))
                    cpu.memory.write(base+0x3100,calendar(value,weekday=0xffff))
                    cpu.run(1000)
                    self.assertEqual(struct.unpack("<2I",cpu.memory.read(base+0x31e0,8)),(1,1))
                    self.assertEqual(cpu.memory.read(base+0x3120,32),
                                     calendar(value+timedelta(minutes=sign*-330))*2)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
