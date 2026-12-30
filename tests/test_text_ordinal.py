"""Bounded ordinal WCHAR operations, independent unit-level witnesses."""
import itertools
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from tests.test_sse41_extrema import backends
from xpider_emu.__main__ import resolve_services
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.text_conversion import text_services

LENA, LENW = "lstrlenA", "lstrlenW"
COMPARE, FIND = "CompareStringOrdinal", "FindStringOrdinal"
START, END, FIRST, LAST = 0x100000, 0x200000, 0x400000, 0x800000
FLAGS = (START, END, FIRST, LAST)
A, B = 0x10000, 0x30000
HIGH = 0xfacebeef00000000
MAX = (1 << 64)-1
MISS = 0xffffffff


def units(values):
    return struct.pack("<"+"H"*len(values),*values)


def ascii_upper(values):
    return tuple(value-32 if 97<=value<=122 else value for value in values)


def comparison(left,right,ignore):
    if ignore:
        left,right=ascii_upper(left),ascii_upper(right)
    for a,b in zip(left,right):
        if a!=b:return 1 if a<b else 3
    return 1 if len(left)<len(right) else 3 if len(left)>len(right) else 2


def match(source,value,flag,ignore):
    if ignore:
        source,value=ascii_upper(source),ascii_upper(value)
    candidates=[i for i in range(len(source)-len(value)+1)
                if tuple(source[i:i+len(value)])==tuple(value)]
    if flag==START:return 0 if 0 in candidates else MISS
    if flag==END:return len(source)-len(value) if len(source)-len(value) in candidates else MISS
    if not candidates:return MISS
    return candidates[0] if flag==FIRST else candidates[-1]


class OrdinalTests(unittest.TestCase):
    def setUp(self):
        self.mem=Memory()
        self.mem.map(A,65536,"rw",b"!"*65536)
        self.mem.map(B,65536,"rw",b"!"*65536)
        self.errors=[42]
        self.api=text_services(self.mem,set_last_error=self.errors.append)

    def call(self,name,*args):return self.api["kernel32.dll",name](*args)

    def test_lengths_raw_bytes_and_wchars(self):
        for ptr in (A,A+1):
            raw=bytes(range(1,256))+b"\0ignored"
            self.mem.write(ptr,raw)
            self.assertEqual(self.call(LENA,ptr),255)
            self.assertEqual(self.mem.read(ptr,len(raw)),raw)
            wide=units((0x100,0x1000,0xd800,0xdc00,0xdfff,0xffff,0xfeff,0,65))
            self.mem.write(ptr,wide)
            self.assertEqual(self.call(LENW,ptr),7)
            self.assertEqual(self.mem.read(ptr,len(wide)),wide)
            self.assertEqual(self.call(LENA,0),0)
            self.assertEqual(self.call(LENW,0),0)
            self.mem.write(ptr,b"\0\0")
            self.assertEqual(self.call(LENA,ptr),0)
            self.assertEqual(self.call(LENW,ptr),0)
        self.assertEqual(self.errors,[42])
        self.mem.write(A,b"x"*65535+b"\0")
        self.assertEqual(self.call(LENA,A),65535)
        self.mem.write(A,units((0xd800,)*32767+(0,)))
        self.assertEqual(self.call(LENW,A),32767)

    def test_every_wchar_and_ordinal_order(self):
        # Every raw unit, including isolated surrogates and noncharacters.
        for value in range(65536):
            partner=65535-value
            self.mem.write(A+1,units((value,)))
            self.mem.write(B+1,units((partner,)))
            self.assertEqual(self.call(COMPARE,A+1,HIGH|1,B+1,1,HIGH),
                             comparison((value,),(partner,),False))
        for left,right in (((0xd800,0xdc00),(0xe000,)), ((0x100,),(0xff,)),
                           ((0xe9,),(0x65,0x301)), ((65,0,66),(65,0,67)),
                           ((),()), ((),(0,)), ((0,),(0,0))):
            self.mem.write(A,units(left));self.mem.write(B,units(right))
            self.assertEqual(self.call(COMPARE,A,len(left),B,len(right),0),
                             comparison(left,right,False))
        self.mem.write(A,units((65,0,66)));self.mem.write(B,units((65,0,67)))
        for negative in (MISS,MAX,HIGH|MISS):
            self.assertEqual(self.call(COMPARE,A,negative,B,negative,0),2)
        self.assertEqual(self.call(COMPARE,A,3,B,3,0),1)
        self.assertEqual(self.call(COMPARE,A,3,A,3,0),2)
        # Empty counted ranges are not dereferenced.
        self.assertEqual(self.call(COMPARE,MAX,0,MAX,0,0),2)
        self.assertEqual(self.errors,[42])

    def test_ascii_ordinal_case_and_non_ascii_rejection(self):
        for a,b in itertools.product(range(128),repeat=2):
            self.mem.write(A,units((a,)));self.mem.write(B,units((b,)))
            self.assertEqual(self.call(COMPARE,A,1,B,1,HIGH|1),
                             comparison((a,),(b,),True))
        self.assertEqual(self.errors,[42])
        for raw in ((0x80,), (0xe9,), (0xd800,0xdc00), (0x212a,), (0xdf,)):
            self.mem.write(A,units(raw));self.mem.write(B,units((65,)))
            for left,n,right,m in ((A,len(raw),B,1),(B,1,A,len(raw))):
                self.assertEqual(self.call(COMPARE,left,n,right,m,1),0)
                self.assertEqual(self.errors[-1],87)
                self.assertEqual(self.call(FIND,FIRST,left,n,right,m,1),MISS)
                self.assertEqual(self.errors[-1],87)

    def test_find_four_directions_seeded_code_unit_positions(self):
        rng=random.Random(92195)
        cases=[((65,65,65,65),(65,65)),((0,65,0,65),(0,65)),
               ((0xd800,0xdc00,65,0xdc00),(0xdc00,)),
               ((0x4100,0x0042),(0x4241,)), # unaligned false byte match
               ((65,97,65),(97,)), ((),(0,)), ((0,), (0,0))]
        for i in range(4096):
            alphabet=(0,65,66,97,98,0x7f) if i%2 else (0,65,0xff,0x100,0xd800,0xdc00,0xffff)
            source=tuple(rng.choices(alphabet,k=rng.randrange(20)))
            if source and i%3==0:
                position=rng.randrange(len(source))
                value=source[position:position+rng.randrange(1,5)]
            else:
                value=tuple(rng.choices(alphabet,k=rng.randrange(1,6)))
            cases.append((source,value))
        for source,value in cases:
            raw,wanted=units(source),units(value)
            self.mem.write(A+1,raw);self.mem.write(B+1,wanted)
            for ignore in ((0,1) if all(x<128 for x in source+value) else (0,)):
                for flag in FLAGS:
                    self.errors.append(42)
                    self.assertEqual(self.call(FIND,HIGH|flag,A+1,HIGH|len(source),
                                               B+1,len(value),ignore),
                                     match(source,value,flag,ignore),(source,value,flag,ignore))
                    self.assertEqual(self.errors[-1],0)
            self.assertEqual(self.mem.read(A+1,len(raw)),raw)
            self.assertEqual(self.mem.read(B+1,len(wanted)),wanted)
        self.mem.write(A,units((65,97,65,0,65)))
        self.mem.write(B,units((65,0,65)))
        self.assertEqual(self.call(FIND,LAST,A,MAX,B,MAX,1),2)
        self.assertEqual(self.call(FIND,LAST,A,5,B,3,1),2)

    def test_invalid_arguments_exact_spans_and_no_wrap(self):
        self.mem.write(A,units((65,0)))
        self.mem.write(B,units((65,0)))
        for pointer in (0,-1,1<<64,True,[],0x50000):
            self.assertEqual(self.call(COMPARE,pointer,1,B,1,0),0)
            self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.call(FIND,FIRST,A,1,pointer,1,0),MISS)
            self.assertEqual(self.errors[-1],87)
            if pointer!=0:
                self.assertEqual(self.call(LENW,pointer),0)
                self.assertEqual(self.errors[-1],87)
        for count in (32769,0xfffffffe,0x80000000,True,[],1<<64,-1):
            for x,y in ((count,1),(1,count)):
                self.assertEqual(self.call(COMPARE,A,x,B,y,0),0)
                self.assertEqual(self.errors[-1],87)
                self.assertEqual(self.call(FIND,FIRST,A,x,B,y,0),MISS)
                self.assertEqual(self.errors[-1],87)
        for ignore in (2,3,MISS,-1,1<<64,True,[]):
            self.assertEqual(self.call(COMPARE,A,1,B,1,ignore),0)
            self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.call(FIND,FIRST,A,1,B,1,ignore),MISS)
            self.assertEqual(self.errors[-1],87)
        for flag in (0,1,START|END,FIRST|LAST,MISS,True,[]):
            self.assertEqual(self.call(FIND,flag,A,1,B,1,0),MISS)
            self.assertEqual(self.errors[-1],1004)
        self.assertEqual(self.call(FIND,FIRST,A,1,B,0,0),MISS)
        self.assertEqual(self.errors[-1],87)
        self.mem.map(0x60000,2,"r",units((65,)))
        self.mem.map(0x60002,2,"r",units((0,)))
        self.mem.map(0x61000,3,"r",b"A\0\0")
        self.mem.map(0x62000,4,"w",units((65,0)))
        for pointer in (0x60000,0x61000,0x62000):
            for count in (2,MAX):
                self.assertEqual(self.call(COMPARE,pointer,count,B,1,0),0)
                self.assertEqual(self.errors[-1],87)
                self.assertEqual(self.call(FIND,FIRST,A,1,pointer,count,0),MISS)
                self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.call(LENW,pointer),0)
            self.assertEqual(self.errors[-1],87)
        top=MAX-3
        self.mem.map(top,4,"r",units((65,0)))
        self.assertEqual(self.call(LENW,top),1)
        self.assertEqual(self.call(COMPARE,top,MAX,B,1,0),2)
        self.assertEqual(self.call(FIND,FIRST,top,2,B,1,0),0)
        self.assertEqual(self.call(COMPARE,top,3,B,1,0),0)
        self.assertEqual(self.errors[-1],87)
        self.mem.write(A,units((65,)*32768));self.mem.write(B,units((65,65)))
        self.assertEqual(self.call(FIND,LAST,A,32768,B,2,0),32766)
        self.assertEqual(self.call(COMPARE,A,32768,B,2,0),3)
        self.assertEqual(self.call(LENW,A),0)
        self.assertEqual(self.errors[-1],87)
        self.assertEqual(self.call(COMPARE,A,MAX,B,2,0),0)
        self.assertEqual(self.call(FIND,FIRST,A,MAX,B,2,0),MISS)
        self.mem.write(A,b"x"*65536)
        self.assertEqual(self.call(LENA,A),0)
        self.assertEqual(self.errors[-1],87)


def guest(threads):
    names=(LENA,LENW,COMPARE,FIND)+(("SetLastError","GetLastError") if threads else ())
    iat={name:0x2100+i*8 for i,name in enumerate(names)}
    code=bytearray.fromhex("48 83 ec 38")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(name):rel("ff 15",iat[name])
    def save(i):rel("89 05",0x3100+4*i)
    def imm(prefix,value):emit(prefix+" "+struct.pack("<I",value).hex())
    def slot(offset,value):emit("48 c7 44 24 "+f"{offset:02x} "+struct.pack("<I",value).hex())
    def compare(ignore):
        rel("48 8d 0d",0x3000);imm("ba",1)
        rel("4c 8d 05",0x3040);imm("41 b9",1)
        slot(0x20,ignore);call(COMPARE)
    def find(flag,needle,ignore):
        imm("b9",flag);rel("48 8d 15",0x3000);imm("41 b8",3)
        rel("4c 8d 0d",needle)
        slot(0x20,1);slot(0x28,ignore);call(FIND)
    if threads:imm("b9",42);call("SetLastError")
    rel("48 8d 0d",0x3080);call(LENA);save(0)
    rel("48 8d 0d",0x3000);call(LENW);save(1)
    compare(0);save(2)
    compare(1);save(3)
    if threads:call("GetLastError");save(4)
    find(FIRST,0x3040,1);save(5)
    find(LAST,0x3040,1);save(6)
    if threads:imm("b9",43);call("SetLastError")
    find(FIRST,0x3060,0);save(7)
    if threads:call("GetLastError");save(8)
    emit("48 83 c4 38 31 c0 c3")
    assert len(code)<=0x200
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2180,0x2100)
    data[0x580:0x58d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x21c0+0x30*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x500+i*8,rva)
        start=0x400+rva-0x2000
        raw=bytes(2)+name.encode("ascii")+bytes(1)
        data[start:start+len(raw)]=raw
    return parse_pe(data)


class OrdinalGuestTests(unittest.TestCase):
    def test_named_imports_fifth_and_sixth_arguments_all_engines(self):
        enabled=resolve_services(False,False,win32_environment=True)
        for name in (LENA,LENW,COMPARE,FIND):
            self.assertIn(("kernel32.dll",name),enabled)
        for threads in (False,True):
            image=guest(threads)
            with self.assertRaises(PEExecutionError):
                create_pe_cpu(image,win32_threads=threads)
            for backend in backends():
                cpu=create_pe_cpu(image,win32_environment=True,win32_threads=threads,
                                  return_from_entry=True,backend=backend)
                try:
                    base=image.image_base
                    source=units((65,97,65,0))
                    cpu.memory.write(base+0x3000,source)
                    cpu.memory.write(base+0x3040,units((97,0)))
                    cpu.memory.write(base+0x3060,units((90,0)))
                    cpu.memory.write(base+0x3080,b"\xff\x80A\0")
                    cpu.run(1000)
                    results=struct.unpack("<9I",cpu.memory.read(base+0x3100,36))
                    self.assertEqual(results,(3,3,1,2,42 if threads else 0,0,2,MISS,0))
                    self.assertEqual(cpu.memory.read(base+0x3000,len(source)),source)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
