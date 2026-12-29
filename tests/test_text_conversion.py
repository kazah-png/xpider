"""Explicit synthetic UTF-8 conversion with independent code-unit witnesses."""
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

MB, WC = "MultiByteToWideChar", "WideCharToMultiByte"
SRC, OUT = 0x10000, 0x30000
HIGH = 0xfacebeef00000000
MAX = (1 << 64)-1
UTF8 = 65001


def utf8(cp):
    if cp<0x80:return bytes([cp])
    if cp<0x800:return bytes([0xc0|(cp>>6),0x80|(cp&63)])
    if cp<0x10000:return bytes([0xe0|(cp>>12),0x80|((cp>>6)&63),0x80|(cp&63)])
    return bytes([0xf0|(cp>>18),0x80|((cp>>12)&63),0x80|((cp>>6)&63),0x80|(cp&63)])


def utf16(cp):
    if cp<0x10000:return struct.pack("<H",cp)
    value=cp-0x10000
    return struct.pack("<HH",0xd800+(value>>10),0xdc00+(value&1023))


class TextConversionTests(unittest.TestCase):
    def setUp(self):
        self.mem=Memory()
        self.mem.map(SRC,65536,"rw")
        self.mem.map(OUT,131072,"rw",b"!"*131072)
        self.errors=[42]
        self.api=text_services(self.mem,set_last_error=self.errors.append)

    def call(self,name,*args):return self.api["kernel32.dll",name](*args)

    def pair(self,raw,wide,both=True):
        self.mem.write(SRC,raw)
        self.mem.write(OUT,b"!"*(len(wide)+2))
        self.assertEqual(self.call(MB,HIGH|UTF8,HIGH|8,SRC,HIGH|len(raw),0,HIGH),len(wide)//2)
        self.assertEqual(self.call(MB,HIGH|UTF8,8,SRC,len(raw),OUT+1,0x7fffffff),len(wide)//2)
        self.assertEqual(self.mem.read(OUT,len(wide)+2),b"!"+wide+b"!")
        if both:
            self.mem.write(SRC,wide)
            self.mem.write(OUT,b"!"*(len(raw)+2))
            self.assertEqual(self.call(WC,UTF8,HIGH|0x80,SRC,len(wide)//2,0,0,0,0),len(raw))
            self.assertEqual(self.call(WC,UTF8,0x80,SRC,len(wide)//2,OUT+1,0x7fffffff,0,0),len(raw))
            self.assertEqual(self.mem.read(OUT,len(raw)+2),b"!"+raw+b"!")

    def test_all_unicode_scalars_and_no_implicit_normalization(self):
        # Exhaustive valid scalar values, including NUL, BOM, combining
        # marks, noncharacters, BMP and supplementary-plane boundaries.
        for begin in range(0,0x110000,8192):
            cps=[cp for cp in range(begin,min(begin+8192,0x110000))
                 if not 0xd800<=cp<=0xdfff]
            if cps:self.pair(b"".join(map(utf8,cps)),b"".join(map(utf16,cps)))
        rng=random.Random(31099)
        for _ in range(256):
            cps=rng.choices([0,0x41,0x301,0xe9,0xfeff,0xffff,0x10000,0x10ffff],k=11)
            self.pair(b"".join(map(utf8,cps)),b"".join(map(utf16,cps)))
        self.assertEqual(self.errors,[42])

    def test_malformed_utf8_and_utf16_strict_and_replacement(self):
        replacement=utf16(0xfffd)
        samples=[(b"\xc2A",replacement+utf16(65)),
                 (b"\xe1\x80",replacement),
                 (b"\xe1\x80A",replacement+utf16(65)),
                 (b"\xf1\x80\x80A",replacement+utf16(65)),
                 (b"\xf0\x80\x80A",replacement*3+utf16(65)),
                 (b"\xc0\xaf",replacement*2),
                 (b"\xed\xa0\x80",replacement*3),
                 (b"\xf4\x90\x80\x80",replacement*4),
                 (b"\xe2\x82\x00",replacement+bytes(2))]
        samples.extend((bytes([value]),replacement) for value in range(128,256))
        for raw,want in samples:
            self.mem.write(SRC,raw)
            self.mem.write(OUT,b"!"*32)
            for capacity in (0,32):
                self.assertEqual(self.call(MB,UTF8,8,SRC,len(raw),OUT,capacity),0)
                self.assertEqual(self.errors[-1],1113)
                self.assertEqual(self.mem.read(OUT,32),b"!"*32)
            self.assertEqual(self.call(MB,UTF8,0,SRC,len(raw),0,0),len(want)//2)
            self.assertEqual(self.call(MB,UTF8,0,SRC,len(raw),OUT,32),len(want)//2)
            self.assertEqual(self.mem.read(OUT,32),want+b"!"*(32-len(want)))
        invalid=[(struct.pack("<H",cp),utf8(0xfffd)) for cp in range(0xd800,0xe000)]
        invalid += [(struct.pack("<3H",0xd800,0xd801,0xdc00),utf8(0xfffd)+utf8(0x10400)),
                    (struct.pack("<3H",0xdc00,65,0xdfff),utf8(0xfffd)+b"A"+utf8(0xfffd))]
        for wide,want in invalid:
            self.mem.write(SRC,wide);self.mem.write(OUT,b"!"*32)
            for capacity in (0,32):
                self.assertEqual(self.call(WC,UTF8,0x80,SRC,len(wide)//2,OUT,capacity),0)
                self.assertEqual(self.errors[-1],1113)
                self.assertEqual(self.mem.read(OUT,32),b"!"*32)
            self.assertEqual(self.call(WC,UTF8,0,SRC,len(wide)//2,0,0),len(want))
            self.assertEqual(self.call(WC,UTF8,0,SRC,len(wide)//2,OUT,32),len(want))
            self.assertEqual(self.mem.read(OUT,32),want+b"!"*(32-len(want)))

    def test_counted_and_nul_terminated_exact_output(self):
        cps=(0x101,0x10000,0,0x41)
        raw=b"".join(map(utf8,cps));wide=b"".join(map(utf16,cps))
        self.pair(raw,wide)
        for name,input_data,expected,unit in ((MB,raw,wide[:-2],2),
                                               (WC,wide,raw[:-1],1)):
            self.mem.write(SRC+1,input_data)
            for count in (0xffffffff,MAX,HIGH|0xffffffff):
                self.mem.write(OUT,b"!"*32)
                self.assertEqual(self.call(name,UTF8,0,SRC+1,count,0,0),len(expected)//unit)
                self.assertEqual(self.call(name,UTF8,0,SRC+1,count,OUT+1,32),len(expected)//unit)
                self.assertEqual(self.mem.read(OUT,32),b"!"+expected+b"!"*(31-len(expected)))
            self.mem.write(OUT,b"!"*32)
            self.assertEqual(self.call(name,UTF8,0,SRC+1,MAX,OUT+1,len(expected)//unit-1),0)
            self.assertEqual(self.errors[-1],122)
            self.assertEqual(self.mem.read(OUT,32),b"!"*32)
        # Exact terminal unit at the very top of the address space.
        top=(1<<64)-2
        self.mem.map(top,2,"rw",b"A\0")
        self.assertEqual(self.call(MB,UTF8,8,top,MAX,OUT,2),2)
        self.assertEqual(self.mem.read(OUT,4),utf16(65)+bytes(2))
        self.mem.write(top,bytes(2))
        self.assertEqual(self.call(WC,UTF8,0x80,top,MAX,OUT,1),1)
        self.assertEqual(self.mem.read(OUT,1),bytes(1))
        self.mem.write(SRC,b"A")
        self.assertEqual(self.call(MB,UTF8,8,SRC,1,top,100),1)
        self.assertEqual(self.mem.read(top,2),utf16(65))

    def test_invalid_flags_counts_pointers_and_overlap(self):
        for name,source,count,validflag in ((MB,b"ABCD",4,8),(WC,b"A\0B\0",2,0x80)):
            self.mem.write(SRC,source)
            for page in (0,1,1252,65000,65002,True,1<<64,-1):
                self.assertEqual(self.call(name,page,0,SRC,count,OUT,10),0)
                self.assertEqual(self.errors[-1],87)
            for flag in (1,2,4,0xffffffff,0x88,0x80 if name==MB else 8):
                self.assertEqual(self.call(name,UTF8,flag,SRC,count,OUT,10),0)
                self.assertEqual(self.errors[-1],1004)
            for bad in (0,0xfffffffe,0x80000000,True,[],1<<64,-1):
                self.assertEqual(self.call(name,UTF8,validflag,SRC,bad,OUT,10),0)
                self.assertEqual(self.errors[-1],87)
            for bad in (0xffffffff,0x80000000,True,[],1<<64,-1):
                self.assertEqual(self.call(name,UTF8,validflag,SRC,count,OUT,bad),0)
                self.assertEqual(self.errors[-1],87)
            for pointer in (0,1<<64,-1,True,[],0x50000):
                self.assertEqual(self.call(name,UTF8,0,pointer,count,OUT,10),0)
                self.assertEqual(self.errors[-1],87)
            for pointer in (SRC,SRC+1,SRC-1,0,True,[],1<<64,0x50000):
                before=self.mem.read(SRC,len(source))
                self.assertEqual(self.call(name,UTF8,0,SRC,count,pointer,10),0)
                self.assertEqual(self.errors[-1],87)
                self.assertEqual(self.mem.read(SRC,len(source)),before)
            # Ignore output pointer even when aliased on a size probe.
            self.assertGreater(self.call(name,UTF8,validflag,SRC,count,SRC,0),0)
        for default,used in ((1,0),(0,1),(MAX,0),(False,0),(0,[])):
            self.assertEqual(self.call(WC,UTF8,0,SRC,2,0,0,default,used),0)
            self.assertEqual(self.errors[-1],87)

    def test_bounded_input_single_spans_and_no_partial_publication(self):
        self.mem.write(SRC,b"x"*65535+b"\0")
        self.assertEqual(self.call(MB,UTF8,8,SRC,MAX,OUT,65536),65536)
        self.assertEqual(self.mem.read(OUT,131072),utf16(120)*65535+bytes(2))
        self.assertEqual(self.call(MB,UTF8,8,SRC,65537,OUT,65536),0)
        self.mem.write(SRC,b"x"*65536)
        self.assertEqual(self.call(MB,UTF8,8,SRC,MAX,0,0),0)
        self.mem.write(SRC,struct.pack("<H",0xd800)*32768)
        self.assertEqual(self.call(WC,UTF8,0,SRC,32768,OUT,98304),98304)
        self.assertEqual(self.mem.read(OUT,98304),utf8(0xfffd)*32768)
        self.assertEqual(self.call(WC,UTF8,0,SRC,32769,OUT,131072),0)
        self.assertEqual(self.call(WC,UTF8,0,SRC,MAX,0,0),0)
        self.mem.map(0x60000,1,"r",b"A");self.mem.map(0x60001,1,"r",b"\0")
        self.mem.map(0x61000,2,"r",b"A\0");self.mem.map(0x61002,2,"r",bytes(2))
        self.mem.map(0x62000,4,"w",b"A\0B\0")
        for name,ptr,count in ((MB,0x60000,2),(MB,0x60000,MAX),
                               (WC,0x61000,2),(WC,0x61000,MAX),
                               (MB,0x62000,4),(WC,0x62000,2)):
            self.assertEqual(self.call(name,UTF8,0,ptr,count,0,0),0)
            self.assertEqual(self.errors[-1],87)
        self.mem.map(0x63000,2,"rw",b"!!");self.mem.map(0x63002,2,"rw",b"!!")
        self.mem.map(0x64000,4,"r",b"!!!!")
        self.mem.write(SRC,b"AB")
        for ptr in (0x63000,0x63001,0x64000):
            self.assertEqual(self.call(MB,UTF8,8,SRC,2,ptr,2),0)
        self.assertEqual(self.mem.read(0x63000,2),b"!!")
        self.assertEqual(self.mem.read(0x63002,2),b"!!")


def guest(threads):
    names=(MB,WC)+(("SetLastError","GetLastError") if threads else ())
    iat={name:0x2100+i*8 for i,name in enumerate(names)}
    code=bytearray.fromhex("48 83 ec 48")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(name):rel("ff 15",iat[name])
    def save(i):rel("89 05",0x3100+4*i)
    def slot(offset,value):
        emit("48 c7 44 24 "+f"{offset:02x} "+struct.pack("<I",value).hex())
    def conversion(name,src,out,capacity,flag,default=0,used=0):
        emit("b9 "+struct.pack("<I",UTF8).hex()+" ba "+struct.pack("<I",flag).hex())
        rel("4c 8d 05",src)
        emit("41 b9 ff ff ff ff")
        rel("48 8d 05",out);emit("48 89 44 24 20")
        slot(0x28,capacity)
        if name==WC:slot(0x30,default);slot(0x38,used)
        call(name)
    if threads:emit("b9 2a 00 00 00");call("SetLastError")
    conversion(MB,0x3000,0x3040,0,8);save(0)
    conversion(MB,0x3000,0x3040,4,8);save(1)
    conversion(WC,0x3040,0x3060,0,0x80);save(2)
    conversion(WC,0x3040,0x3060,6,0x80);save(3)
    if threads:call("GetLastError");save(4)
    conversion(WC,0x3040,0x3080,6,0x80,used=1);save(5)
    if threads:call("GetLastError");save(6)
    conversion(MB,0x3000,0x3080,4,4);save(7)
    if threads:call("GetLastError");save(8)
    emit("48 83 c4 48 31 c0 c3")
    assert len(code)<=0x200
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2180,0x2100)
    data[0x580:0x58d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x21c0+0x30*i
        struct.pack_into("<Q",data,0x480+i*8,rva);struct.pack_into("<Q",data,0x500+i*8,rva)
        start=0x400+rva-0x2000
        raw=bytes(2)+name.encode("ascii")+bytes(1)
        data[start:start+len(raw)]=raw
    return parse_pe(data)


class TextGuestTests(unittest.TestCase):
    def test_named_six_and_eight_argument_imports_all_engines(self):
        enabled=resolve_services(False,False,win32_environment=True)
        for name in (MB,WC):self.assertIn(("kernel32.dll",name),enabled)
        for threads in (False,True):
            image=guest(threads)
            with self.assertRaises(PEExecutionError):create_pe_cpu(image,win32_threads=threads)
            for backend in backends():
                cpu=create_pe_cpu(image,win32_environment=True,win32_threads=threads,
                                  return_from_entry=True,backend=backend)
                try:
                    base=image.image_base
                    source=b"A"+utf8(0x1f600)+b"\0"
                    cpu.memory.write(base+0x3000,source)
                    cpu.memory.write(base+0x3040,b"!"*64)
                    cpu.memory.write(base+0x3080,b"!"*32)
                    cpu.run(1000)
                    self.assertEqual(cpu.memory.read(base+0x3040,9),utf16(65)+utf16(0x1f600)+bytes(2)+b"!")
                    self.assertEqual(cpu.memory.read(base+0x3060,7),source+b"!")
                    self.assertEqual(cpu.memory.read(base+0x3080,32),b"!"*32)
                    results=struct.unpack("<9I",cpu.memory.read(base+0x3100,36))
                    self.assertEqual(results,(4,4,6,6,42 if threads else 0,0,87 if threads else 0,
                                              0,1004 if threads else 0))
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
