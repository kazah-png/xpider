"""Explicit invariant locale identity and name-based fixed ASCII mapping."""
import random
import struct
import unittest

from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_text_invariant_map import encode, reference, LOWER, UPPER
from tests.test_tls import IMAGE_BASE
from xpider_emu.__main__ import resolve_services
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.text_conversion import text_services

LCID=0x7f
LOC,SRC,OUT=0x10000,0x20000,0x40000
HIGH,MAX=0xfacebeef00000000,(1<<64)-1


class LocaleNameTests(unittest.TestCase):
    def setUp(self):
        self.mem=Memory()
        self.mem.map(LOC,8,"rw",b"\0\0!!!!!!")
        self.mem.map(SRC,65536,"rw",b"!"*65536)
        self.mem.map(OUT,65536,"rw",b"!"*65536)
        self.errors=[42]
        self.api=text_services(self.mem,set_last_error=self.errors.append)

    def call(self,name,*args):
        return self.api["kernel32.dll",name](*args)

    def test_explicit_name_and_id_round_trip(self):
        for cap in (0,1,2,85,0x7fffffff,HIGH|1):
            self.mem.write(OUT,b"!"*8)
            self.assertEqual(self.call("LCIDToLocaleName",HIGH|LCID,OUT+1,cap,HIGH),1)
            want=b"!"*8 if cap==0 else b"!\0\0!!!!!"
            self.assertEqual(self.mem.read(OUT,8),want)
            if cap:
                self.assertEqual(self.call("LocaleNameToLCID",OUT+1,HIGH),LCID)
                self.assertEqual(self.call("IsValidLocaleName",OUT+1),1)
        self.assertEqual(self.call("LCIDToLocaleName",LCID,0,0,0),1)
        self.assertEqual(self.errors,[42])
        top=2**64-2
        self.mem.map(top,2,"rw",b"!!")
        self.assertEqual(self.call("LCIDToLocaleName",LCID,top,1,0),1)
        self.assertEqual(self.mem.read(top,2),b"\0\0")
        self.assertEqual(self.call("LocaleNameToLCID",top,0),LCID)

    def test_invalid_identity_flags_and_exact_permissions(self):
        self.mem.map(0x60000,1,"r",b"\0")
        self.mem.map(0x60001,1,"r",b"\0")
        self.mem.map(0x61000,2,"r",b"!!")
        self.mem.map(0x62000,2,"w")
        for pointer in (0,-1,True,MAX,LOC+2,LOC+7,0x60000,0x62000,[]):
            prior=self.errors[:]
            self.assertEqual(self.call("IsValidLocaleName",pointer),0)
            self.assertEqual(self.errors,prior)
            self.assertEqual(self.call("LocaleNameToLCID",pointer,0),0)
            self.assertEqual(self.errors[-1],87)
        for locale in (0,0x409,0x400,0x800,0x1007f,True,-1,1<<64):
            self.assertEqual(self.call("LCIDToLocaleName",locale,OUT,1,0),0)
        for flags in (1,0x8000000,True,-1,1<<64):
            self.assertEqual(self.call("LocaleNameToLCID",LOC,flags),0)
            self.assertEqual(self.call("LCIDToLocaleName",LCID,OUT,1,flags),0)
        for cap in (0x80000000,-1,True,1<<64):
            self.assertEqual(self.call("LCIDToLocaleName",LCID,OUT,cap,0),0)
        for pointer in (0,-1,True,MAX,OUT+65535,0x61000,0x60000,[]):
            self.assertEqual(self.call("LCIDToLocaleName",LCID,pointer,1,0),0)
            self.assertEqual(self.errors[-1],87)
        self.assertEqual(self.mem.read(OUT,8),b"!"*8)
        self.assertEqual(self.call("LCIDToLocaleName",LCID,0x62000,1,0),1)
        self.assertEqual(self.mem.permissions_at(0x62000),"w")

    def test_mapping_seeded_counted_and_terminated_cases(self):
        rng=random.Random(74104)
        for flag in (LOWER,UPPER):
            for values in [list(range(128))]+[rng.choices(range(128),k=rng.randrange(1,128)) for _ in range(512)]:
                raw=encode(values,True);want=reference(values,flag,True)
                self.mem.write(SRC+1,raw)
                self.mem.write(OUT,b"!"*(len(raw)+2))
                self.assertEqual(self.call("LCMapStringEx",LOC,HIGH|flag,SRC+1,HIGH|len(values),MAX,0,0,0,0),len(values))
                self.assertEqual(self.call("LCMapStringEx",LOC,flag,SRC+1,len(values),OUT+1,len(values),0,0,0),len(values))
                self.assertEqual(self.mem.read(OUT,len(raw)+2),b"!"+want+b"!")
            for count in (0xffffffff,0xfffffffe,0x80000000):
                raw=encode([65,98,90,0,67],True)
                self.mem.write(SRC,raw)
                self.assertEqual(self.call("LCMapStringEx",LOC,flag,SRC,count,SRC,4,0,0,0),4)
                self.assertEqual(self.mem.read(SRC,len(raw)),reference([65,98,90,0],flag,True)+raw[8:])
        self.assertEqual(self.errors,[42])

    def test_mapping_rejects_reserved_tail_and_bad_spans(self):
        raw=encode([65,98,67,0],True);self.mem.write(SRC,raw)
        good=(LOC,UPPER,SRC,4,OUT,4,0,0,0)
        for index, values in ((0,(0,LOC+2,True,MAX)),(1,(0,0x300)),
                              (2,(0,True,MAX)),(3,(0,32769)),
                              (4,(0,True,MAX,SRC+1)),(5,(3,0x80000000)),
                              (6,(1,HIGH,True)),(7,(1,HIGH,True)),(8,(1,HIGH,True))):
            for value in values:
                args=list(good);args[index]=value
                self.assertEqual(self.call("LCMapStringEx",*args),0)
                self.assertEqual(self.errors[-1],1004 if index==1 else 122 if index==5 and value==3 else 87)
                self.assertEqual(self.mem.read(OUT,8),b"!"*8)
        self.mem.write(SRC,encode([0x00e1],True))
        self.assertEqual(self.call("LCMapStringEx",LOC,UPPER,SRC,1,OUT,1,0,0,0),0)
        self.assertEqual(self.errors[-1],87)

    def test_repeated_named_guest_imports_all_four_engines(self):
        names=("LCIDToLocaleName","LocaleNameToLCID","IsValidLocaleName","LCMapStringEx")
        code=bytearray.fromhex("48 83 ec 58")
        def emit(s):code.extend(bytes.fromhex(s))
        def rel(op,target):
            emit(op);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        def imm(op,value):emit(op);code.extend(struct.pack("<I",value))
        for group in range(2):
            loc=0x3400+group*0x20
            # A and B descriptor imports share the exact same invariant profile.
            imm("b9",LCID);rel("48 8d 15",loc);imm("41 b8",1);emit("45 31 c9")
            rel("ff 15",0x2200+group*0x40);rel("89 05",0x3100+group*16)
            rel("48 8d 0d",loc);emit("31 d2")
            rel("ff 15",0x2208+group*0x40);rel("89 05",0x3104+group*16)
            rel("48 8d 0d",loc)
            rel("ff 15",0x2210+group*0x40);rel("89 05",0x3108+group*16)
            rel("48 8d 0d",loc);imm("ba",UPPER if group else LOWER)
            rel("4c 8d 05",0x3500);imm("41 b9",0xffffffff)
            rel("48 8d 05",0x3600+group*0x20)
            emit("48 89 44 24 20");imm("48 c7 44 24 28",4)
            for offset in (0x30,0x38,0x40):
                imm(f"48 c7 44 24 {offset:02x}",0)
            rel("ff 15",0x2218+group*0x40);rel("89 05",0x310c+group*16)
        # A nonzero ninth argument must be seen rather than silently dropped.
        rel("48 8d 0d",0x3400);imm("ba",UPPER)
        rel("4c 8d 05",0x3500);imm("41 b9",4)
        rel("48 8d 05",0x3680);emit("48 89 44 24 20")
        imm("48 c7 44 24 28",4);imm("48 c7 44 24 40",1)
        rel("ff 15",0x2218);rel("89 05",0x3120)
        emit("48 83 c4 58 31 c0 c3")
        image,_=fixture("kernel32.dll",names,bytes(code))
        enabled=resolve_services(False,False,win32_environment=True)
        for name in names:self.assertIn(("kernel32.dll",name),enabled)
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        values=[65,98,67,0]
        for backend in backends():
            cpu=create_pe_cpu(image,win32_environment=True,return_from_entry=True,backend=backend)
            try:
                cpu.memory.map(IMAGE_BASE+0x3500,8,"r",encode(values,True))
                for group in range(2):
                    cpu.memory.map(IMAGE_BASE+0x3400+group*0x20,2,"rw",b"!!")
                    cpu.memory.map(IMAGE_BASE+0x3600+group*0x20,8,"rw",b"!"*8)
                cpu.memory.map(IMAGE_BASE+0x3680,8,"rw",b"!"*8)
                cpu.run(1000)
                self.assertEqual(struct.unpack("<9I",cpu.memory.read(IMAGE_BASE+0x3100,36)),(1,LCID,1,4)*2+(0,))
                for group,flag in enumerate((LOWER,UPPER)):
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3400+group*0x20,2),b"\0\0")
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3600+group*0x20,8),reference(values,flag,True))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3680,8),b"!"*8)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
