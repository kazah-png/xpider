"""Read-only guest views of explicitly supplied virtual files."""
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from tests.test_vfs import IMAGE_BASE, PATH_RVA
from xpider_emu import codegen
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import INVALID_HANDLE, VirtualFiles, file_services

G = 65536
BASE = 0x7FF800000000


class MapTests(unittest.TestCase):
    def setUp(self):
        self.data = bytes(range(256))*257 + b"tail"
        self.memory = Memory()
        self.table = VirtualFiles({"asset":self.data,"empty":b""})
        self.file = self.table.open("asset")
        self.errors = []
        self.api = file_services(self.table,self.memory,set_last_error=self.errors.append)

    def call(self,name,*args):
        return self.api["kernel32.dll",name](*args)

    def create(self,size=0,handle=None):
        return self.call("CreateFileMappingW",self.file if handle is None else handle,
                         0,2,size>>32,size&0xffffffff,0)

    def view(self,handle,offset=0,size=0):
        return self.call("MapViewOfFile",handle,4,offset>>32,offset&0xffffffff,size)

    def test_partial_views_ignore_cursor_and_survive_both_handle_closes(self):
        self.table.seek(self.file,99)
        handle=self.create()
        self.assertNotEqual(handle,0)
        first=self.view(handle,0,17)
        second=self.view(handle,G,0)
        self.assertEqual((first,second),(BASE,BASE+G))
        self.assertEqual(self.memory.read(first,17),self.data[:17])
        self.assertEqual(self.memory.read(second,len(self.data)-G),self.data[G:])
        self.assertEqual(self.table.seek(self.file,0,1),99)
        self.assertEqual(self.call("CloseHandle",self.file),1)
        third=self.view(handle,0,1)
        self.assertEqual(third,BASE+2*G)
        self.assertEqual(self.call("CloseHandle",handle),1)
        self.assertEqual(self.view(handle),0)
        self.assertEqual(self.errors[-1],6)
        for pointer in (first,second,third):
            self.assertEqual(self.memory.permissions_at(pointer),"r")
            with self.assertRaises(MemoryFault):
                self.memory.write(pointer,b"x")
            with self.assertRaises(MemoryFault):
                self.memory.read(pointer,1,execute=True)
            self.assertEqual(self.call("UnmapViewOfFile",pointer),1)
            with self.assertRaises(MemoryFault):
                self.memory.read(pointer,1)
        self.assertEqual(self.memory.mapped_size,0)
        self.assertEqual(self.call("UnmapViewOfFile",first),0)
        self.assertEqual(self.errors[-1],487)

    def test_reject_unsupported_creation_and_view_arguments_before_mapping(self):
        empty=self.table.open("empty")
        meta=self.table.open("asset",readable=False)
        search,_=self.table.find_first("*")
        for args,error in (((INVALID_HANDLE,0,2,0,0,0),6),
                           ((search,0,2,0,0,0),6),
                           ((meta,0,2,0,0,0),5),
                           ((empty,0,2,0,0,0),1006),
                           ((self.file,0,4,0,0,0),87),
                           ((self.file,1,2,0,0,0),87),
                           ((self.file,0,2,0,0,1),87),
                           ((self.file,0,2,1,0,0),87),
                           ((self.file,0,2,0,len(self.data)+1,0),87)):
            self.assertEqual(self.call("CreateFileMappingW",*args),0)
            self.assertEqual(self.errors[-1],error)
        handle=self.create(G+3)
        self.assertNotEqual(handle,0)
        for args,error in (((self.file,4,0,0,1),6),
                           ((handle,2,0,0,1),5),
                           ((handle,4,0,1,1),1132),
                           ((handle,4,1,0,0),87),
                           ((handle,4,0,G,4),87),
                           ((handle,4,0,0,1<<64),87),
                           ((handle,4,0,0,-1),87)):
            self.assertEqual(self.call("MapViewOfFile",*args),0)
            self.assertEqual(self.errors[-1],error)
            self.assertEqual(self.memory.mapped_size,0)
        self.assertEqual(self.table.size(handle),None)
        self.assertIsNone(self.table.read(handle,1))
        self.assertEqual(self.table.find_close(handle),0)
        self.assertEqual(self.call("CloseHandle",search),0)
        pointer=self.view(handle,G,0)
        self.assertEqual(self.memory.read(pointer,3),self.data[G:G+3])
        with self.assertRaises(MemoryFault):
            self.memory.read(pointer,4)
        self.assertEqual(self.call("UnmapViewOfFile",pointer+1),0)
        self.assertEqual(self.memory.read(pointer,3),self.data[G:G+3])
        self.assertEqual(self.call("UnmapViewOfFile",pointer),1)

    def test_caps_and_nonrecycled_handles(self):
        handles=[self.create() for _ in range(32)]
        self.assertEqual(len(set(handles)),32)
        self.assertTrue(all(handles))
        self.assertEqual(self.create(),0)
        self.assertEqual(self.errors[-1],8)
        self.assertEqual(self.call("CloseHandle",handles[0]),1)
        fresh=self.create()
        self.assertGreater(fresh,handles[-1])
        views=[self.view(fresh,size=1) for _ in range(32)]
        self.assertEqual(len(set(views)),32)
        self.assertTrue(all(views))
        self.assertEqual(self.view(fresh,size=1),0)
        self.assertEqual(self.errors[-1],8)
        self.assertEqual(self.call("UnmapViewOfFile",views[5]),1)
        self.assertEqual(self.view(fresh,size=1),views[5])

    def test_memory_quota_and_occupied_ranges(self):
        self.memory.map(BASE,16,"rw",b"unrelated")
        handle=self.create()
        view=self.view(handle,size=4)
        self.assertEqual(view,BASE+G)
        self.assertEqual(self.memory.read(BASE,9),b"unrelated")
        self.assertEqual(self.call("UnmapViewOfFile",BASE),0)
        self.assertEqual(self.call("UnmapViewOfFile",view),1)
        mem=Memory(max_region_size=8,max_total_size=8)
        api=file_services(self.table,mem,set_last_error=self.errors.append)
        self.assertEqual(api["kernel32.dll","MapViewOfFile"](handle,4,0,0,9),0)
        self.assertEqual(self.errors[-1],8)
        self.assertEqual(mem.mapped_size,0)
        pointer=api["kernel32.dll","MapViewOfFile"](handle,4,0,0,8)
        self.assertEqual(pointer,BASE)
        self.assertEqual(mem.read(pointer,8),self.data[:8])

    def test_small_view_arena_and_unmapping_ownership(self):
        from unittest.mock import patch
        handle=self.create()
        with patch("xpider_emu.vfs.VIEW_SIZE", G+1):
            first=self.view(handle,size=1)
            second=self.view(handle,size=1)
            self.assertEqual((first,second),(BASE,BASE+G))
            self.assertEqual(self.view(handle,size=1),0)
            self.assertEqual(self.errors[-1],8)
            self.assertEqual(self.call("UnmapViewOfFile",first),1)
            self.assertEqual(self.view(handle,size=1),first)
        # A trusted host replaced one region, not a guest-created view.
        self.memory.unmap(second,1)
        self.memory.map(second,1,"rw",b"!")
        self.assertEqual(self.call("UnmapViewOfFile",second),0)
        self.assertEqual(self.memory.read(second,1),b"!")

    def test_low_dwords_and_preserved_error(self):
        self.errors.append(123)
        hi=0xdeadbeef00000000
        handle=self.call("CreateFileMappingW",self.file,0,hi|2,hi,hi|3,0)
        pointer=self.call("MapViewOfFile",handle,hi|4,hi,hi,3)
        self.assertEqual(self.memory.read(pointer,3),self.data[:3])
        self.assertEqual(self.errors,[123])
        self.assertEqual(self.call("UnmapViewOfFile",pointer),1)
        self.assertEqual(self.errors,[123])


def guest(rejected=None):
    names=("CreateFileW","CreateFileMappingW","MapViewOfFile","UnmapViewOfFile","CloseHandle")
    iat={name:0x20d0+i*8 for i,name in enumerate(names)}
    code=bytearray()

    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s)
        code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(name): rel("ff 15",iat[name])

    emit("48 83 ec 38")
    rel("48 8d 0d",PATH_RVA)
    emit("ba 00 00 00 80 45 31 c0 45 31 c9")
    emit("48 c7 44 24 20 03 00 00 00 48 c7 44 24 28 00 00 00 00 48 c7 44 24 30 00 00 00 00")
    call("CreateFileW")
    emit("48 89 c3 48 89 c1 31 d2 41 b8 02 00 00 00 45 31 c9")
    emit("48 c7 44 24 20 04 00 01 00")
    emit("48 c7 44 24 28 01 00 00 00" if rejected=="name" else
         "48 c7 44 24 28 00 00 00 00")
    call("CreateFileMappingW")
    if rejected=="name":
        emit("48 83 c4 38 c3")
    emit("48 89 c6 48 89 d9")
    call("CloseHandle")
    emit("48 89 f1 ba 04 00 00 00 45 31 c0 41 b9 00 00 01 00")
    emit("48 c7 44 24 20 05 00 00 00" if rejected=="size" else
         "48 c7 44 24 20 04 00 00 00")
    call("MapViewOfFile")
    if rejected=="size":
        emit("48 83 c4 38 c3")
    emit("48 89 c7 48 89 f1")
    call("CloseHandle")
    emit("8b 07")
    rel("89 05",0x3100)
    emit("48 89 f9")
    call("UnmapViewOfFile")
    emit("48 83 c4 38 c3")

    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2120,0x20d0)
    data[0x520:0x52d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x2140+0x20*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4d0+i*8,rva)
        at=0x400+rva-0x2000
        record=b"\0\0"+name.encode("ascii")+b"\0"
        data[at:at+len(record)]=record
    raw="asset".encode("utf-16-le")+b"\0\0"
    at=0x400+PATH_RVA-0x2000
    data[at:at+len(raw)]=raw
    return data


class MappingGuestTests(unittest.TestCase):
    def test_guest_maps_offset_reads_after_close_then_unmaps(self):
        image=parse_pe(guest())
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,return_from_entry=True)
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            with self.subTest(backend=backend):
                cpu=create_pe_cpu(image,return_from_entry=True,backend=backend,
                                  files={"asset":bytes(G)+b"ABCDtail"})
                try:
                    cpu.run(200)
                    self.assertEqual(cpu.regs["rax"],1)
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100,4),b"ABCD")
                    self.assertEqual(cpu.regs["rdi"],BASE)
                    with self.assertRaises(MemoryFault):
                        cpu.memory.read(BASE,1)
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()

    def test_guest_stack_name_and_out_of_extent_size_are_rejected(self):
        for rejected in ("name","size"):
            image=parse_pe(guest(rejected))
            for backend in ("interpreter","jit","native","block"):
                if backend=="native" and load_library() is None: continue
                if backend=="block" and not codegen.available(): continue
                with self.subTest(rejected=rejected,backend=backend):
                    cpu=create_pe_cpu(image,return_from_entry=True,backend=backend,
                                      files={"asset":bytes(G)+b"ABCDtail"})
                    try:
                        cpu.run(200)
                        self.assertEqual(cpu.regs["rax"],0)
                        with self.assertRaises(MemoryFault):
                            cpu.memory.read(BASE,1)
                    finally:
                        if cpu.native_runner is not None: cpu.native_runner.close()
