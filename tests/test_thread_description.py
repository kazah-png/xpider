"""Per-thread WCHAR descriptions and caller-owned LocalFree copies."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_threads import make_cpu, THREAD_FN_RVA
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_sse41_extrema import backends
from xpider_emu.__main__ import resolve_services
from xpider_emu.local_memory import LOCAL_MEMORY_BASE
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.threads import CURRENT_THREAD, CURRENT_PROCESS, LAST_ERROR_OFFSET, thread_services
from xpider_emu.thread_description import thread_description_services
from xpider_emu.memory import MemoryFault

OUT = IMAGE_BASE+0x3100
SOURCE = 0x300000
INVALID_HANDLE = 0x80070006
INVALID_ARG = 0x80070057
OUT_OF_MEMORY = 0x8007000e
U64 = 1 << 64


class ThreadDescriptionTests(unittest.TestCase):
    def setUp(self):
        self.cpu=make_cpu(win32_memory=True)
        self.memory=self.cpu.memory
        self.scheduler=self.cpu.scheduler
        self.heap=self.cpu.local_memory
        self.api=thread_description_services(self.scheduler,self.heap)
        self.get=self.api["kernel32.dll","GetThreadDescription"]
        self.set=self.api["kernel32.dll","SetThreadDescription"]
        self.thread_api=thread_services(self.scheduler)
        self.memory.map(SOURCE,2048,"rw")
        self.memory.write(self.cpu.gs_base+LAST_ERROR_OFFSET,struct.pack("<I",0x1234))

    def worker(self):
        return self.thread_api["kernel32.dll","CreateThread"](
            0,0,IMAGE_BASE+THREAD_FN_RVA,0,4)

    def set_raw(self,handle,raw):
        self.memory.write(SOURCE,raw+b"\0\0")
        self.assertEqual(self.set(handle,SOURCE),0)

    def snapshot(self,handle,raw,out=OUT):
        self.assertEqual(self.get(handle,out),0)
        pointer=int.from_bytes(self.memory.read(out,8),"little")
        self.assertEqual(self.heap.size(pointer),len(raw)+2)
        self.assertEqual(self.memory.read(pointer,len(raw)+2),raw+b"\0\0")
        return pointer

    def test_independent_names_copies_and_lifetime(self):
        a,b=self.worker(),self.worker()
        first="principal 😀".encode("utf-16le")
        self.set_raw(CURRENT_THREAD,first)
        p=self.snapshot(CURRENT_THREAD,first)
        q=self.snapshot(a,b"")
        self.assertNotEqual(p,q)
        self.set_raw(a,"trabajador".encode("utf-16le"))
        self.set_raw(b,first)
        self.memory.write(p,b"\0\0")  # edits only the caller's allocated copy
        r=self.snapshot(CURRENT_THREAD,first)
        self.assertNotIn(r,(p,q))
        self.assertEqual(self.thread_api["kernel32.dll","ResumeThread"](a),1)
        self.assertTrue(self.scheduler.switch())
        self.snapshot(CURRENT_THREAD,"trabajador".encode("utf-16le"))
        self.set_raw(CURRENT_THREAD,b"n\0")
        self.scheduler.exit_current(4)
        self.assertTrue(self.scheduler.switch())
        saved=self.snapshot(a,b"n\0")
        self.assertEqual(self.thread_api["kernel32.dll","CloseHandle"](a),1)
        self.assertEqual(self.get(a,OUT),INVALID_HANDLE)
        self.assertEqual(self.set(a,SOURCE),INVALID_HANDLE)
        self.assertEqual(self.memory.read(saved,4),b"n\0\0\0")
        self.snapshot(b,first)
        self.assertEqual(self.memory.read(q,2),b"\0\0")
        self.assertEqual(self.memory.read(self.cpu.gs_base+LAST_ERROR_OFFSET,4),
                         struct.pack("<I",0x1234))
        for pointer in (p,q,r,saved):
            self.assertTrue(self.heap.free(pointer))

    def test_seeded_mutation_and_copy_ledger(self):
        rng=random.Random(0x5e7d35c)
        handles=[CURRENT_THREAD]+[self.worker() for _ in range(7)]
        ledger={h:b"" for h in handles}
        copies={}
        for i in range(1024):
            h=rng.choice(handles)
            action=rng.randrange(4)
            if action==0:
                # Any nonzero WCHAR code unit is copied literally, even
                # surrogate code units with no matching partner.
                n=rng.randrange(30)
                raw=b"".join(struct.pack("<H",rng.randrange(1,65536)) for _ in range(n))
                self.set_raw(h,raw)
                ledger[h]=raw
                self.memory.write(SOURCE,b"! "*n)
            elif action==1 and copies:
                pointer=rng.choice(tuple(copies))
                self.assertTrue(self.heap.free(pointer))
                del copies[pointer]
            elif action==2 and copies:
                pointer=rng.choice(tuple(copies))
                self.memory.write(pointer,b"\0\0")
                copies[pointer]=b"\0\0"+copies[pointer][2:]
            else:
                pointer=self.snapshot(h,ledger[h])
                self.assertNotIn(pointer,copies)
                copies[pointer]=ledger[h]+b"\0\0"
            for pointer,expected in copies.items():
                self.assertEqual(self.memory.read(pointer,len(expected)),expected)
        for h,raw in ledger.items():
            pointer=self.snapshot(h,raw)
            self.assertTrue(self.heap.free(pointer))
        for pointer in copies:
            self.assertTrue(self.heap.free(pointer))

    def test_invalid_handles_pointers_and_spans_do_not_change_state(self):
        self.set_raw(CURRENT_THREAD,b"A\0")
        self.memory.write(OUT,b"!"*16)
        mapped=self.memory.mapped_size
        for bad in (0,1,CURRENT_PROCESS,0x10009,True,-1,U64,[]):
            self.assertEqual(self.get(bad,OUT),INVALID_HANDLE)
            self.assertEqual(self.set(bad,SOURCE),INVALID_HANDLE)
        for bad in (0,True,-1,U64,0x1234,[]):
            self.assertEqual(self.get(CURRENT_THREAD,bad),INVALID_ARG)
            self.assertEqual(self.set(CURRENT_THREAD,bad),INVALID_ARG)
        self.memory.map(0x400000,7,"rw",b"1234567")
        self.memory.map(0x500000,8,"r",b"x"*8)
        self.memory.map(0x600000,1,"r",b"x")
        self.memory.map(0x700000,2,"w")
        for bad in (IMAGE_BASE+0x1000,0x400000,0x500000):
            self.assertEqual(self.get(CURRENT_THREAD,bad),INVALID_ARG)
        for bad in (0x600000,0x700000,U64-1):
            self.assertEqual(self.set(CURRENT_THREAD,bad),INVALID_ARG)
        self.assertEqual(self.memory.read(OUT,16),b"!"*16)
        self.assertEqual(self.memory.read(0x400000,7),b"1234567")
        self.assertEqual(self.memory.mapped_size,mapped+18)
        p=self.snapshot(CURRENT_THREAD,b"A\0")
        self.assertTrue(self.heap.free(p))
        self.assertEqual(self.memory.read(self.cpu.gs_base+LAST_ERROR_OFFSET,4),
                         struct.pack("<I",0x1234))

    def test_exact_limit_terminator_and_uint64_endpoint(self):
        raw=b"\x01\xd8"*1023
        self.set_raw(CURRENT_THREAD,raw)
        p=self.snapshot(CURRENT_THREAD,raw)
        self.assertTrue(self.heap.free(p))
        self.memory.write(SOURCE,b"x\0"*1024)
        self.assertEqual(self.set(CURRENT_THREAD,SOURCE),INVALID_ARG)
        p=self.snapshot(CURRENT_THREAD,raw)
        self.assertTrue(self.heap.free(p))
        self.memory.map(U64-8,8,"rw",b"Z\0\0\0!!!!")
        self.assertEqual(self.set(CURRENT_THREAD,U64-8),0)
        p=self.snapshot(CURRENT_THREAD,b"Z\0",U64-8)
        self.assertTrue(self.heap.free(p))
        self.memory.write(U64-2,b"Z\0")
        self.assertEqual(self.set(CURRENT_THREAD,U64-2),INVALID_ARG)
        self.assertEqual(self.get(CURRENT_THREAD,U64-7),INVALID_ARG)
        p=self.snapshot(CURRENT_THREAD,b"Z\0")
        self.assertTrue(self.heap.free(p))

    def test_exhaustion_preserves_output_and_does_not_leak(self):
        self.set_raw(CURRENT_THREAD,b"S\0")
        self.memory.write(OUT,b"!"*8)
        blocks=[self.heap.allocate(1) for _ in range(512)]
        self.assertTrue(all(blocks))
        mapped=self.memory.mapped_size
        self.assertEqual(self.get(CURRENT_THREAD,OUT),OUT_OF_MEMORY)
        self.assertEqual(self.memory.read(OUT,8),b"!"*8)
        self.assertEqual(self.memory.mapped_size,mapped)
        self.assertTrue(self.heap.free(blocks[-1]))
        self.assertEqual(self.get(CURRENT_THREAD,0),INVALID_ARG)
        self.assertEqual(self.memory.mapped_size,mapped-16)
        self.assertEqual(self.snapshot(CURRENT_THREAD,b"S\0"),blocks[-1])
        self.assertEqual(self.memory.read(self.cpu.gs_base+LAST_ERROR_OFFSET,4),
                         struct.pack("<I",0x1234))

    def test_scope_and_process_independence(self):
        for threads,memory in ((False,False),(True,False),(False,True),(True,True)):
            services=resolve_services(False,False,win32_threads=threads,win32_memory=memory) or {}
            for name in ("GetThreadDescription","SetThreadDescription"):
                self.assertEqual(("kernel32.dll",name) in services,threads and memory)
        self.set_raw(CURRENT_THREAD,b"A\0")
        other=make_cpu(win32_memory=True)
        api=thread_description_services(other.scheduler,other.local_memory)
        self.assertEqual(api["kernel32.dll","GetThreadDescription"](CURRENT_THREAD,OUT),0)
        p=int.from_bytes(other.memory.read(OUT,8),"little")
        self.assertEqual(other.memory.read(p,2),b"\0\0")
        p0=self.snapshot(CURRENT_THREAD,b"A\0")
        self.assertEqual(p,p0)


def guest():
    names=("SetThreadDescription","GetThreadDescription","LocalFree","LocalSize",
           "GetLastError","SetLastError")
    iat={name:0x2100+i*8 for i,name in enumerate(names)}
    code=bytearray()
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(name):rel("ff 15",iat[name])
    def save(off):rel("48 89 05",0x3000+off)
    def current():emit("48 c7 c1 fe ff ff ff")
    emit("48 83 ec 28 b9 34 12 00 00")
    call("SetLastError")
    current();rel("48 8d 15",0x2300);call("SetThreadDescription");save(0)
    current();rel("48 8d 15",0x3010);call("GetThreadDescription");save(8)
    rel("48 8b 0d",0x3010);emit("48 89 cb 48 8b 03");save(24)
    call("LocalSize");save(32)
    current();rel("48 8d 15",0x2308);call("SetThreadDescription");save(40)
    emit("48 8b 03");save(48)
    emit("48 89 d9");call("LocalFree");save(56)
    emit("31 c9");rel("48 8d 15",0x3010);call("GetThreadDescription");save(64)
    call("GetLastError");save(72)
    emit("48 83 c4 28 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2180,0x2100)
    data[0x580:0x58d]=b"kernel32.dll\0"
    data[0x700:0x70a]=b"A\0B\0C\0\0\0\0\0"
    for i,name in enumerate(names):
        rva=0x21c0+0x30*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x500+i*8,rva)
        raw=b"\0\0"+name.encode()+b"\0"
        start=0x400+rva-0x2000
        data[start:start+len(raw)]=raw
    return parse_pe(data)


class ThreadDescriptionGuestTests(unittest.TestCase):
    def test_hresult_and_local_free_calling_convention_all_backends(self):
        image=guest()
        for flags in ({},{'win32_threads':True},{'win32_memory':True}):
            with self.assertRaisesRegex(PEExecutionError,"unresolved import"):
                create_pe_cpu(image,**flags)
        for backend in backends():
            cpu=create_pe_cpu(image,win32_threads=True,win32_memory=True,
                              return_from_entry=True,backend=backend)
            try:
                cpu.run(1000)
                data=struct.unpack("<10Q",cpu.memory.read(IMAGE_BASE+0x3000,80))
                self.assertEqual(data,(0,0,LOCAL_MEMORY_BASE,0x4300420041,8,
                                       0,0x4300420041,0,INVALID_HANDLE,0x1234))
                self.assertEqual(cpu.scheduler.threads[0].description,b"")
                self.assertIsNone(cpu.local_memory.size(LOCAL_MEMORY_BASE))
                with self.assertRaises(MemoryFault):
                    cpu.memory.read(LOCAL_MEMORY_BASE,1)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
