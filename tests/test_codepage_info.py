"""Fixed UTF-8 metadata with exact guest ABI, no host NLS state."""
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

VALID, INFO, ANSI, WIDE = ("IsValidCodePage", "GetCPInfo", "GetCPInfoExA", "GetCPInfoExW")
UTF8, OUT, HIGH = 65001, 0x10000, 0xfacebeef00000000


def expected(name):
    result = bytearray({INFO: 20, ANSI: 284, WIDE: 544}[name])
    result[0] = 4
    result[4] = ord("?")
    if name != INFO:
        result[18:20] = b"\xfd\xff"
        result[20:24] = b"\xe9\xfd\0\0"
        label = b"UTF-8" if name == ANSI else b"U\0T\0F\0-\x008\0"
        result[24:24+len(label)] = label
    return bytes(result)


class CodePageInfoTests(unittest.TestCase):
    def setUp(self):
        self.mem = Memory()
        self.mem.map(OUT, 1024, "rw", b"!"*1024)
        self.errors = [42]
        self.api = text_services(self.mem, set_last_error=self.errors.append)

    def call(self, name, *args):
        return self.api["kernel32.dll", name](*args)

    def query(self, name, page, pointer, flags=0):
        return self.call(name, page, pointer) if name == INFO else self.call(name, page, flags, pointer)

    def test_exact_records_padding_and_narrow_register_arguments(self):
        for name in (INFO, ANSI, WIDE):
            record = expected(name)
            self.mem.write(OUT, b"!"*1024)
            self.assertEqual(self.query(name, HIGH|UTF8, OUT+1, HIGH), 1)
            self.assertEqual(self.mem.read(OUT, 1024), b"!"+record+b"!"*(1023-len(record)))
        self.assertEqual(self.errors, [42])

    def test_only_explicit_utf8_and_reserved_flags(self):
        for page in list(range(65536)) + [0xffffffff, HIGH|UTF8, -1, True, 1<<64, None]:
            good = type(page) is int and 0 <= page < 1<<64 and page & 0xffffffff == UTF8
            self.assertEqual(self.call(VALID, page), int(good), page)
        self.assertEqual(self.errors, [42])
        rng = random.Random(65001)
        for page in [0,1,2,3,42,1252,1200,20127,65000,65002,-1,True,1<<64]+[rng.randrange(2**32) for _ in range(256)]:
            if page == UTF8:
                continue
            for name in (INFO, ANSI, WIDE):
                self.assertEqual(self.query(name,page,OUT),0)
                self.assertEqual(self.errors[-1],87)
        for flags in (1,2,0xffffffff,True,-1,1<<64,None):
            for name in (ANSI,WIDE):
                self.assertEqual(self.query(name,UTF8,OUT,flags),0)
                self.assertEqual(self.errors[-1],87)
        self.assertEqual(self.mem.read(OUT,1024),b"!"*1024)

    def test_complete_record_spans_permissions_and_top_of_address_space(self):
        for index,name in enumerate((INFO,ANSI,WIDE)):
            record=expected(name)
            length=len(record)
            start=0x20000+index*0x10000
            self.mem.map(start,length-1,"rw",b"!"*(length-1))
            self.mem.map(start+length-1,1,"rw",b"!")
            self.mem.map(start+0x1000,length,"r",b"!"*length)
            self.mem.map(start+0x2000,length,"w",bytes(length))
            for pointer in (0,-1,True,1<<64,start,start+0x1000,OUT+1025-length):
                self.assertEqual(self.query(name,UTF8,pointer),0)
                self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.mem.read(start,length-1),b"!"*(length-1))
            self.assertEqual(self.mem.read(start+length-1,1),b"!")
            self.assertEqual(self.mem.read(start+0x1000,length),b"!"*length)
            self.assertEqual(self.query(name,UTF8,start+0x2000),1)
            self.assertEqual(self.mem.read(OUT,1024),b"!"*1024)
        top=(1<<64)-544
        self.mem.map(top,544,"rw",b"!"*544)
        self.assertEqual(self.query(WIDE,UTF8,top+1),0)
        self.assertEqual(self.mem.read(top,544),b"!"*544)
        self.assertEqual(self.query(WIDE,UTF8,top),1)
        self.assertEqual(self.mem.read(top,544),expected(WIDE))

    def test_description_agrees_with_existing_conversion_contract(self):
        self.assertEqual(self.query(WIDE,UTF8,OUT),1)
        info=self.mem.read(OUT,544)
        max_bytes=int.from_bytes(info[:4],"little")
        replacement=int.from_bytes(info[18:20],"little")
        self.mem.map(0x60000,32,"rw",bytes(32))
        for scalar,n in ((0x41,1),(0xe9,2),(0x20ac,3),(0x10ffff,4)):
            raw=chr(scalar).encode("utf-16-le")
            self.mem.write(0x60000,raw)
            size=self.call("WideCharToMultiByte",UTF8,0x80,0x60000,len(raw)//2,0,0,0,0)
            self.assertEqual(size,n)
            self.assertLessEqual(size,max_bytes)
        self.mem.write(0x60000,b"\xff")
        self.assertEqual(self.call("MultiByteToWideChar",UTF8,0,0x60000,1,OUT,1),1)
        self.assertEqual(self.mem.read(OUT,2),struct.pack("<H",replacement))
        self.assertEqual(self.errors,[42])


def guest():
    names=(VALID,INFO,ANSI,WIDE,"SetLastError","GetLastError")
    iat={name:0x2100+i*8 for i,name in enumerate(names)}
    code=bytearray.fromhex("48 83 ec 28")
    def rel(op,target):
        code.extend(bytes.fromhex(op));code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def imm(op,value):
        code.extend(bytes.fromhex(op));code.extend(struct.pack("<I",value))
    def call(name):rel("ff 15",iat[name])
    def save(i):rel("89 05",0x3100+4*i)
    imm("b9",42);call("SetLastError")
    imm("b9",UTF8);call(VALID);save(0)
    imm("b9",0);call(VALID);save(1)
    imm("b9",UTF8);rel("48 8d 15",0x3200);call(INFO);save(2)
    imm("b9",UTF8);imm("ba",0);rel("4c 8d 05",0x3300);call(ANSI);save(3)
    imm("b9",UTF8);imm("ba",0);rel("4c 8d 05",0x3500);call(WIDE);save(4)
    call("GetLastError");save(5)
    imm("b9",UTF8);imm("ba",1);rel("4c 8d 05",0x3500);call(WIDE);save(6)
    call("GetLastError");save(7)
    code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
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


class CodePageGuestTests(unittest.TestCase):
    def test_opt_in_and_named_imports_four_engines(self):
        enabled=resolve_services(False,False,win32_environment=True)
        for name in (VALID,INFO,ANSI,WIDE):
            self.assertIn(("kernel32.dll",name),enabled)
        image=guest()
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,win32_threads=True)
        for backend in backends():
            with self.subTest(backend=backend):
                cpu=create_pe_cpu(image,win32_environment=True,win32_threads=True,
                                  return_from_entry=True,backend=backend)
                try:
                    base=image.image_base
                    cpu.memory.map(base+0x3200,20,"rw",b"!"*20)
                    # Explicitly map scratch for all three records.
                    cpu.memory.map(base+0x3300,284,"rw",b"!"*284)
                    cpu.memory.map(base+0x3500,544,"rw",b"!"*544)
                    cpu.run(1000)
                    self.assertEqual(struct.unpack("<8I",cpu.memory.read(base+0x3100,32)),(1,0,1,1,1,42,0,87))
                    for name,rva in ((INFO,0x3200),(ANSI,0x3300),(WIDE,0x3500)):
                        record=expected(name)
                        self.assertEqual(cpu.memory.read(base+rva,len(record)),record)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
