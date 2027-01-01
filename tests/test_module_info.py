"""Non-owning synthetic module queries and their Win64 guest records."""
import random
import struct
import tempfile
import unittest
from pathlib import Path

from pe_loader import parse_pe
from tests.test_cli import run_cli
from tests.test_tls import build_image
from xpider_emu import codegen
from xpider_emu.memory import Memory
from xpider_emu.module_info import module_services
from xpider_emu.native import load_library
from xpider_emu.pe_runner import (create_pe_cpu, PEExecutionError, PEB_BASE,
                                   LDR_BASE, LDR_ENTRY_OFFSET, PROCESS_PARAMS_BASE)

BASE=0x150000000
SIZE=0x4000
PATH="Xpider\\fixture.exe"
HANDLE="GetModuleHandleW"
EXT="GetModuleHandleExW"
FILENAME="GetModuleFileNameW"


def wide(text):
    return text.encode("utf-16-le")+bytes(2)


class ModuleInfoTests(unittest.TestCase):
    def setUp(self):
        self.mem=Memory()
        self.mem.map(0x1000,1024,"rw")
        self.mem.map(0x2000,128,"rw",b"!"*128)
        self.mem.map(0x3000,64,"r")
        self.errors=[42]
        self.api=module_services(self.mem,BASE,SIZE,set_last_error=self.errors.append)

    def call(self,name,*args):
        return self.api["kernel32.dll",name](*args)

    def name(self,text):
        self.mem.write(0x1000,wide(text))
        return 0x1000

    def test_module_name_spelling_null_and_no_other_modules(self):
        rng=random.Random(632)
        for i in range(256):
            variant=PATH if i%2 else "fixture.exe"
            mixed="".join(c.upper() if rng.getrandbits(1) else c.lower() for c in variant)
            self.assertEqual(self.call(HANDLE,self.name(mixed)),BASE)
        self.assertEqual(self.call(HANDLE,0),BASE)
        self.assertEqual(self.errors,[42])
        for bad in ("","fixture","other/fixture.exe","D:\\Xpider\\fixture.exe",
                    "Xpider/fixture.exe","kernel32.dll","fixture.exe."):
            self.assertEqual(self.call(HANDLE,self.name(bad)),0)
            self.assertEqual(self.errors[-1],126)

    def test_invalid_module_name_spans_utf16_and_bound(self):
        # A read-only region is readable; 0x303f lacks a full WCHAR.
        for pointer in (0x303f,0x4000,0x13ff,0xffffffffffffffff):
            self.assertEqual(self.call(HANDLE,pointer),0)
            self.assertEqual(self.errors[-1],87)
        self.mem.write(0x1000,b"\x00\xd8\0\0")
        self.assertEqual(self.call(HANDLE,0x1000),0)
        self.assertEqual(self.errors[-1],87)
        self.mem.write(0x1000,wide("x"*260))
        self.assertEqual(self.call(HANDLE,0x1000),0)
        self.assertEqual(self.errors[-1],87)
        self.mem.write(0x1000,wide("x"*259))
        self.assertEqual(self.call(HANDLE,0x1000),0)
        self.assertEqual(self.errors[-1],126)

    def test_filename_exact_capacity_truncation_and_suffix(self):
        for handle in (0,BASE):
            for cap in range(1,len(PATH)+5):
                self.mem.write(0x2000,b"!"*128)
                self.errors[:]=[42]
                self.assertEqual(self.call(FILENAME,handle,0x2001,0xdeadbeef00000000|cap),
                                 cap if cap<=len(PATH) else len(PATH))
                out=wide(PATH[:cap-1])
                self.assertEqual(self.mem.read(0x2000,128),b"!"+out+b"!"*(127-len(out)))
                self.assertEqual(self.errors,[42,122] if cap<=len(PATH) else [42])
        self.assertEqual(self.call(FILENAME,BASE,0x2000,0),0)
        self.assertEqual(self.errors[-1],122)

    def test_filename_failures_and_exact_actual_span(self):
        for handle,output,capacity,error in ((BASE+1,0x2000,40,126),(0,0,20,87),
              (0,0x3000,20,87),(0,0x207f,1,87),(0,0x2060,0xffffffff,87)):
            before=self.mem.read(0x2000,128)
            self.assertEqual(self.call(FILENAME,handle,output,capacity),0)
            self.assertEqual(self.errors[-1],error)
            self.assertEqual(self.mem.read(0x2000,128),before)
        exact=0x2080-len(wide(PATH))
        self.assertEqual(self.call(FILENAME,BASE,exact,0xffffffff),len(PATH))
        self.assertEqual(self.mem.read(exact,len(wide(PATH))),wide(PATH))

    def test_nonowning_ex_flags_and_complete_output_span(self):
        for flags,src in ((2,0),(2,self.name("FIXTURE.EXE")),(6,BASE),(6,BASE+SIZE-1)):
            self.assertEqual(self.call(EXT,0xfeedface00000000|flags,src,0x2001),1)
            self.assertEqual(self.mem.read(0x2001,8),BASE.to_bytes(8,"little"))
        self.assertEqual(self.errors,[42])
        for flags,src,error in ((0,0,87),(1,0,87),(3,0,87),(4,BASE,87),(7,BASE,87),
                               (8,0,87),(6,0,126),(6,BASE-1,126),(6,BASE+SIZE,126),
                               (2,0x4000,87),(2,self.name("kernel32.dll"),126)):
            self.mem.write(0x2000,b"!"*128)
            self.assertEqual(self.call(EXT,flags,src,0x2001),0)
            self.assertEqual(self.errors[-1],error)
            self.assertEqual(self.mem.read(0x2000,128),b"!"+bytes(8)+b"!"*119)
        for out in (0,0x3000,0x2079,0x4000):
            before=self.mem.read(0x2000,128)
            self.assertEqual(self.call(EXT,2,0,out),0)
            self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.mem.read(0x2000,128),before)
        self.assertEqual(self.call(EXT,2,self.name("fixture.exe"),0x1000),1)
        self.assertEqual(self.mem.read(0x1000,8),BASE.to_bytes(8,"little"))

    def test_main_identity_is_not_inferred_from_host_or_command_line(self):
        for base,size in ((0,1),(True,1),(-1,1),(BASE,0),(1<<64,1),(1<<63,1<<64)):
            with self.assertRaises(ValueError): module_services(self.mem,base,size)
        empty=module_services(self.mem,BASE,SIZE)
        self.assertEqual(empty["kernel32.dll",HANDLE](0),BASE)


def guest(*, thread_services=True, ansi=False):
    suffix = "A" if ansi else "W"
    handle, ext, filename = ("GetModuleHandle"+suffix, "GetModuleHandleEx"+suffix,
                             "GetModuleFileName"+suffix)
    names=(handle,ext,filename)+(("SetLastError","GetLastError") if thread_services else ())
    iat={name:0x20d0+i*8 for i,name in enumerate(names)}
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s); code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(name): rel("ff 15",iat[name])
    if thread_services:
        emit("b9 2a 00 00 00"); call("SetLastError")
    emit("31 c9"); call(handle); rel("48 89 05",0x3100)
    rel("48 8d 0d",0x2280); call(handle); rel("48 89 05",0x3108)
    emit("b9 06 00 00 00"); rel("48 8d 15",0x1000); rel("4c 8d 05",0x3110)
    call(ext); rel("89 05",0x3118)
    rel("48 8b 0d",0x3110); rel("48 8d 15",0x3000); emit("41 b8 40 00 00 00")
    call(filename); rel("89 05",0x311c)
    if thread_services:
        call("GetLastError"); rel("89 05",0x3120)
    emit("31 c9"); rel("48 8d 15",0x3080); emit("41 b8 04 00 00 00")
    call(filename); rel("89 05",0x3124)
    if thread_services:
        call("GetLastError"); rel("89 05",0x3128)
    emit("b9 02 00 00 00"); rel("48 8d 15",0x22a0); rel("4c 8d 05",0x3110)
    call(ext); rel("89 05",0x312c)
    if thread_services:
        call("GetLastError"); rel("89 05",0x3130)
    emit("48 83 c4 28 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2120,0x20d0)
    data[0x520:0x52d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x2140+0x40*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4d0+i*8,rva)
        record=b"\0\0"+name.encode("ascii")+b"\0"
        at=0x400+rva-0x2000; data[at:at+len(record)]=record
    for rva,value in ((0x2280,"FIXTURE.EXE"),(0x22a0,"kernel32.dll")):
        raw=value.encode("ascii")+bytes(1) if ansi else wide(value); at=0x400+rva-0x2000; data[at:at+len(raw)]=raw
    # Unused DIR64 field with a real relocation allows running the same
    # RIP-relative import fixture at a different image base.
    struct.pack_into("<II",data,0x98+112+5*8,0x2500,12)
    struct.pack_into("<IIHH",data,0x900,0x3000,12,0xa1f0,0)
    struct.pack_into("<Q",data,0xbf0,0x140001000)
    return data


class ModuleGuestTests(unittest.TestCase):
    def test_relocated_guest_queries_match_peb_ldr_and_process_path(self):
        image=parse_pe(guest())
        with self.assertRaisesRegex(PEExecutionError,"unresolved import"):
            create_pe_cpu(image,win32_threads=True)
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            for base in (image.image_base,BASE):
                cpu=create_pe_cpu(image,load_base=base,return_from_entry=True,win32_threads=True,
                                  win32_module=True,command_line="different --arguments",backend=backend)
                try:
                    cpu.memory.write(base+0x3000,b"!"*0x140)
                    cpu.run(1000)
                    self.assertEqual(cpu.memory.read(base+0x3000,64),wide(PATH)+b"!"*(64-len(wide(PATH))))
                    self.assertEqual(cpu.memory.read(base+0x3080,16),wide(PATH[:3])+b"!"*8)
                    self.assertEqual(struct.unpack("<3Q",cpu.memory.read(base+0x3100,24)),(base,base,0))
                    self.assertEqual(struct.unpack("<7I",cpu.memory.read(base+0x3118,28)),
                                     (1,len(PATH),42,4,122,0,126))
                    self.assertEqual(cpu.memory.read(PEB_BASE+0x10,8),base.to_bytes(8,"little"))
                    entry=LDR_BASE+LDR_ENTRY_OFFSET
                    self.assertEqual(cpu.memory.read(entry+0x30,8),base.to_bytes(8,"little"))
                    for address in (entry+0x50,PROCESS_PARAMS_BASE+0x68):
                        pointer=int.from_bytes(cpu.memory.read(address,8),"little")
                        self.assertEqual(cpu.memory.read(pointer,len(wide(PATH))),wide(PATH))
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()

    def test_guest_without_scheduler_uses_all_four_engines(self):
        image=parse_pe(guest(thread_services=False))
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            cpu=create_pe_cpu(image,return_from_entry=True,win32_module=True,backend=backend)
            try:
                cpu.run(1000)
                base=image.image_base
                self.assertEqual(cpu.memory.read(base+0x3000,len(wide(PATH))),wide(PATH))
                self.assertEqual(cpu.memory.read(base+0x3080,8),wide(PATH[:3]))
                self.assertEqual(struct.unpack("<3Q",cpu.memory.read(base+0x3100,24)),(base,base,0))
                self.assertEqual(struct.unpack("<7I",cpu.memory.read(base+0x3118,28)),
                                 (1,len(PATH),0,4,0,0,0))
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()

    def test_cli_preflight_opt_in_and_win32_all(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"guest.exe"; path.write_bytes(guest())
            denied=run_cli("check-pe",str(path),"--win32-threads")
            self.assertNotEqual(denied.returncode,0)
            for flags in (("--win32-module","--win32-threads"),("--win32-all",)):
                for command in ("check-pe","run-pe"):
                    result=run_cli(command,str(path),"--return-from-entry",*flags)
                    self.assertEqual(result.returncode,0,result.stdout+result.stderr)


if __name__=="__main__": unittest.main()
