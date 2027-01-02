"""Fixed ASCII invariant case mapping, without host locales or code pages."""
import random
import struct
import unittest

from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.__main__ import resolve_services
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.text_conversion import text_services

LCID, LOWER, UPPER = 0x7f, 0x100, 0x200
SRC,OUT = 0x10000,0x30000
HIGH,MAX = 0xfacebeef00000000,(1<<64)-1


def encode(values,wide):
    return struct.pack("<"+"H"*len(values),*values) if wide else bytes(values)


def reference(values,flag,wide):
    # Independent numeric ASCII mapping; all other code units unchanged.
    return encode([v+32 if flag==LOWER and 65<=v<=90 else
                   v-32 if flag==UPPER and 97<=v<=122 else v for v in values],wide)


class InvariantCaseTests(unittest.TestCase):
    def setUp(self):
        self.mem=Memory();self.mem.map(SRC,65536,"rw",b"!"*65536)
        self.mem.map(OUT,131072,"rw",b"!"*131072)
        self.errors=[42]
        self.api=text_services(self.mem,set_last_error=self.errors.append)

    def call(self,wide,locale,flag,source,count,output,capacity):
        return self.api["kernel32.dll","LCMapString"+("W" if wide else "A")](
            locale,flag,source,count,output,capacity)

    def check(self,wide,values,flag,count=None):
        raw=encode(values,wide);want=reference(values,flag,wide)
        self.mem.write(SRC+1,raw)
        self.mem.write(OUT,b"!"*(len(want)+2))
        if count is None:count=len(values)
        self.assertEqual(self.call(wide,HIGH|LCID,HIGH|flag,SRC+1,HIGH|count,MAX,0),len(values))
        self.assertEqual(self.call(wide,LCID,flag,SRC+1,count,OUT+1,0x7fffffff),len(values))
        self.assertEqual(self.mem.read(OUT,len(want)+2),b"!"+want+b"!")

    def test_all_ascii_and_seeded_counted_sequences(self):
        rng=random.Random(74100)
        for wide in (False,True):
            for flag in (LOWER,UPPER):
                self.check(wide,list(range(128)),flag)
                for _ in range(512):
                    values=rng.choices(range(128),k=rng.randrange(1,128))
                    self.check(wide,values,flag)
        self.assertEqual(self.errors,[42])

    def test_signed_negative_counts_and_in_place_exact_bounds(self):
        values=[65,98,90,0]
        for wide in (False,True):
            raw=encode(values+[97,98],wide);width=2 if wide else 1
            for flag in (LOWER,UPPER):
                want=reference(values,flag,wide)
                for count in (0xffffffff,0xfffffffe,0x80000000):
                    self.mem.write(SRC,raw)
                    self.mem.write(OUT,b"!"*32)
                    self.assertEqual(self.call(wide,LCID,flag,SRC,count,0,0),4)
                    self.assertEqual(self.call(wide,LCID,flag,SRC,count,OUT,4),4)
                    self.assertEqual(self.mem.read(OUT,32),want+b"!"*(32-len(want)))
                    self.assertEqual(self.call(wide,LCID,flag,SRC,count,SRC,4),4)
                    self.assertEqual(self.mem.read(SRC,len(raw)),want+raw[len(want):])
                self.mem.write(SRC,raw)
                self.assertEqual(self.call(wide,LCID,flag,SRC,3,OUT,3),3)
                # Positive length excludes NUL unless explicitly counted.
                self.assertEqual(self.mem.read(OUT,3*width),want[:3*width])
                self.mem.write(SRC,bytes(width))
                self.assertEqual(self.call(wide,LCID,flag,SRC,MAX,OUT,1),1)
                self.assertEqual(self.mem.read(OUT,width),bytes(width))
        self.assertEqual(self.errors,[42])

    def test_invalid_non_ascii_and_unsupported_locale_flags(self):
        for wide in (False,True):
            self.mem.write(OUT,b"!"*16)
            for value in (range(128,65536) if wide else range(128,256)):
                self.mem.write(SRC,encode([value],wide))
                self.assertEqual(self.call(wide,LCID,UPPER,SRC,1,OUT,1),0)
                self.assertEqual(self.errors[-1],87)
            self.mem.write(SRC,encode([65,0],wide))
            for locale in (0,0x409,0x400,0x800,65001,True,-1,1<<64,[]):
                self.assertEqual(self.call(wide,locale,UPPER,SRC,1,OUT,1),0)
                self.assertEqual(self.errors[-1],87)
            for flag in (0,1,0x300,0x400,0x800,True,-1,1<<64,[]):
                self.assertEqual(self.call(wide,LCID,flag,SRC,1,OUT,1),0)
                self.assertEqual(self.errors[-1],1004)
            self.assertEqual(self.mem.read(OUT,16),b"!"*16)

    def test_capacity_disjoint_spans_permissions_and_limits(self):
        for wide in (False,True):
            width=2 if wide else 1
            values=[65,98,67,0];raw=encode(values,wide);size=len(raw)
            self.mem.write(SRC,raw)
            self.mem.write(OUT,b"!"*16)
            for count in (0,32769 if wide else 65537,True,[],1<<64,-1):
                self.assertEqual(self.call(wide,LCID,UPPER,SRC,count,OUT,4),0)
                self.assertEqual(self.errors[-1],87)
            for capacity in (0x80000000,True,[],1<<64,-1):
                self.assertEqual(self.call(wide,LCID,UPPER,SRC,4,OUT,capacity),0)
                self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.call(wide,LCID,UPPER,SRC,4,OUT,3),0)
            self.assertEqual(self.errors[-1],122)
            for ptr in (0,-1,True,1<<64,SRC+1,SRC-1,[]):
                self.assertEqual(self.call(wide,LCID,UPPER,SRC,4,ptr,4),0)
                self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.mem.read(SRC,size),raw)
            self.assertEqual(self.mem.read(OUT,16),b"!"*16)
            start=0x60000+int(wide)*0x10000
            self.mem.map(start,size-1,"rw",b"!"*(size-1))
            self.mem.map(start+size-1,1,"rw",b"!")
            self.mem.map(start+0x1000,size,"r",raw)
            self.mem.map(start+0x2000,size,"w")
            for ptr in (start,start+0x1000):
                self.assertEqual(self.call(wide,LCID,LOWER,SRC,4,ptr,4),0)
                self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.call(wide,LCID,LOWER,SRC,4,start+0x2000,4),4)
            self.assertEqual(self.call(wide,LCID,UPPER,start,4,OUT,4),0)
            self.assertEqual(self.call(wide,LCID,UPPER,start+0x1000,4,start+0x1000,4),0)
            # Adjacent but nonoverlapping exact output is valid.
            self.assertEqual(self.call(wide,LCID,LOWER,SRC,4,SRC+size,4),4)
            self.assertEqual(self.mem.read(SRC+size,size),reference(values,LOWER,wide))
            max_units=65536//width
            self.mem.write(SRC,encode([65]*(max_units-1)+[0],wide))
            self.assertEqual(self.call(wide,LCID,LOWER,SRC,0xffffffff,OUT,max_units),max_units)
            self.assertEqual(self.mem.read(OUT,65536),encode([97]*(max_units-1)+[0],wide))
            self.mem.write(SRC,encode([65]*max_units,wide))
            self.assertEqual(self.call(wide,LCID,LOWER,SRC,0xffffffff,OUT,max_units),0)
            self.assertEqual(self.errors[-1],87)
        top=2**64-8;self.mem.map(top,8,"rw",encode([65,98,67,0],True))
        self.assertEqual(self.call(True,LCID,LOWER,top,0xffffffff,top,4),4)
        self.assertEqual(self.mem.read(top,8),encode([97,98,99,0],True))

    def test_repeated_named_guest_imports_all_four_engines(self):
        names=("LCMapStringA","LCMapStringW")
        code=bytearray.fromhex("48 83 ec 38")
        def emit(s):code.extend(bytes.fromhex(s))
        def rel(op,target):
            emit(op);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        def imm(op,value):emit(op);code.extend(struct.pack("<I",value))
        for group in range(2):
            for i,wide in enumerate((False,True)):
                imm("b9",LCID);imm("ba",UPPER if group else LOWER)
                rel("4c 8d 05",0x3400+i*0x20)
                imm("41 b9",0xffffffff)
                rel("48 8d 05",0x3600+group*0x40+i*0x20)
                emit("48 89 44 24 20");imm("48 c7 44 24 28",4)
                rel("ff 15",0x2200+group*0x40+i*8);rel("89 05",0x3100+group*8+i*4)
        emit("48 83 c4 38 31 c0 c3")
        image,_=fixture("kernel32.dll",names,bytes(code))
        enabled=resolve_services(False,False,win32_environment=True)
        for name in names:self.assertIn(("kernel32.dll",name),enabled)
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        values=[65,98,67,0]
        for backend in backends():
            cpu=create_pe_cpu(image,win32_environment=True,return_from_entry=True,backend=backend)
            try:
                for i,wide in enumerate((False,True)):
                    raw=encode(values,wide)
                    cpu.memory.map(IMAGE_BASE+0x3400+i*0x20,len(raw),"r",raw)
                    for group in range(2):
                        cpu.memory.map(IMAGE_BASE+0x3600+group*0x40+i*0x20,len(raw),"rw",b"!"*len(raw))
                cpu.run(1000)
                self.assertEqual(struct.unpack("<4I",cpu.memory.read(IMAGE_BASE+0x3100,16)),(4,)*4)
                for group,flag in enumerate((LOWER,UPPER)):
                    for i,wide in enumerate((False,True)):
                        want=reference(values,flag,wide)
                        self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3600+group*0x40+i*0x20,len(want)),want)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
