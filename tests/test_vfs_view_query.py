"""Owned virtual file views in the opt-in x64 memory query model."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from tests.test_vfs import IMAGE_BASE
from tests.test_sse41_extrema import backends
from xpider_emu.heap import GuestHeap, memory_services, HEAP_BASE, HEAP_SIZE
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import VirtualFiles, VIEW_BASE, VIEW_GRANULARITY, VIEW_SIZE

BASE = VIEW_BASE
G = VIEW_GRANULARITY
PAGE = 4096
OUT = 0x10000
PATH_RVA = 0x2400


def record(base, size, address, initial, current=None):
    page = address // PAGE * PAGE
    return struct.pack("<QQI4xQIII4x", page, base, initial, base+size-page,
                       0x1000, initial if current is None else current, 0x40000)


class ViewQueryTests(unittest.TestCase):
    def setUp(self):
        self.mem = Memory()
        self.mem.map(OUT, 128, "rw", b"!"*128)
        self.table = VirtualFiles({"asset": bytes(2*G+19)})
        self.source = self.table.open("asset")
        self.mapping, error = self.table.create_mapping(self.source, 0)
        self.assertEqual(error, 0)
        self.errors = [42]
        self.heap = GuestHeap(self.mem)
        self.api = memory_services(self.heap, set_last_error=self.errors.append,
                                   file_table=self.table)

    def call(self, name, *args):
        return self.api["kernel32.dll", name](*args)

    def view(self, base, size, access):
        self.assertEqual(self.table.map_view(self.mem, self.mapping, 0, size,
                                             access=access, requested_base=base), (base, 0))

    def assert_query(self, address, expected):
        self.mem.write(OUT, b"!"*128)
        previous = len(self.errors)
        self.assertEqual(self.call("VirtualQuery", address, OUT+16, (1<<32)+48),
                         48 if expected is not None else 0)
        self.assertEqual(self.mem.read(OUT, 128),
                         b"!"*16+expected+b"!"*64 if expected is not None else b"!"*128)
        self.assertEqual(len(self.errors), previous+(expected is None))
        if expected is None:
            self.assertEqual(self.errors[-1], 87)

    def test_seeded_view_interval_ledger(self):
        rng = random.Random(0x5138)
        views = {}
        for _ in range(2048):
            base = BASE+rng.randrange(16)*2*G
            if base in views:
                self.assertTrue(self.table.unmap_view(self.mem, base))
                del views[base]
            else:
                size = rng.choice((1, 17, PAGE-1, PAGE, PAGE+1, G-1, G, G+19))
                mode = rng.choice(((1,4),(4,2)))
                self.view(base,size,mode[0])
                views[base] = (size,mode[1])
                if mode[0] == 1:
                    self.mem.write(base,b"x")
            for address in (base, base+PAGE-1, base+PAGE, base+G-1,
                            base+G, base+G+18, base+G+19,
                            BASE+rng.randrange(32*G)):
                match = next(((p,n,prot) for p,(n,prot) in views.items()
                              if p <= address < p+n), None)
                expected = record(match[0],match[1],address,match[2]) if match else None
                self.assert_query(address,expected)

    def test_partial_tail_and_adjacent_view_identity(self):
        self.view(BASE,G,4)
        self.view(BASE+G,PAGE+3,4)
        self.view(BASE+2*G,1,1)
        self.assert_query(BASE+G-1,record(BASE,G,BASE+G-1,2))
        self.assert_query(BASE+G,record(BASE+G,PAGE+3,BASE+G,2))
        self.assert_query(BASE+G+PAGE+2,record(BASE+G,PAGE+3,BASE+G+PAGE+2,2))
        self.assert_query(BASE+G+PAGE+3,None)
        self.assert_query(BASE+2*G,record(BASE+2*G,1,BASE+2*G,4))
        self.assert_query(BASE+2*G+1,None)
        for address in (BASE-1,BASE+VIEW_SIZE,True,-1,1<<64):
            self.assert_query(address,None)

    def test_handle_closure_and_private_writes(self):
        self.view(BASE,PAGE+7,1)
        self.view(BASE+G,PAGE+7,4)
        self.assertTrue(self.table.close(self.mapping))
        self.assertTrue(self.table.close(self.source))
        self.mem.write(BASE+PAGE,b"private")
        self.assert_query(BASE+PAGE+6,record(BASE,PAGE+7,BASE+PAGE+6,4))
        self.assert_query(BASE+G+PAGE+6,record(BASE+G,PAGE+7,BASE+G+PAGE+6,2))
        self.assertEqual(self.mem.read(BASE+G+PAGE,7),bytes(7))
        self.assertTrue(self.table.unmap_view(self.mem,BASE))
        self.assert_query(BASE,None)
        source = self.table.open("asset")
        mapping,error = self.table.create_mapping(source,0)
        self.assertEqual(error,0)
        self.assertEqual(self.table.map_view(self.mem,mapping,0,9), (BASE,0))
        self.assert_query(BASE+8,record(BASE,9,BASE+8,2))
        self.assertEqual(self.mem.read(BASE,9),bytes(9))

    def test_stale_and_foreign_mappings_not_reported(self):
        self.view(BASE,17,4)
        self.mem.unmap(BASE,17)
        self.assert_query(BASE,None)
        self.mem.map(BASE,17,"rw",b"!"*17)
        self.assert_query(BASE+16,None)
        self.assertFalse(self.table.unmap_view(self.mem,BASE))
        self.mem.map(BASE+G,8,"r",b"foreign!")
        self.assert_query(BASE+G,None)
        self.assertEqual(self.mem.read(BASE,17),b"!"*17)
        other_memory = Memory()
        other_memory.map(BASE,17,"rw")
        other_memory.map(OUT,48,"rw",b"!"*48)
        query = memory_services(GuestHeap(other_memory),file_table=self.table)["kernel32.dll","VirtualQuery"]
        self.assertEqual(query(BASE,OUT,48),0)
        self.assertEqual(other_memory.read(OUT,48),b"!"*48)

    def test_spans_permissions_and_heap_unchanged(self):
        self.view(BASE,64,1)
        self.view(BASE+G,64,4)
        for address,output,length in ((BASE,OUT+81,48),(BASE,OUT,47),
                                      (BASE,OUT,True),(BASE,OUT,1<<64),
                                      (BASE,0,48),(BASE,BASE+G,48)):
            self.assertEqual(self.call("VirtualQuery",address,output,length),0)
            self.assertEqual(self.errors[-1],87)
        self.assertEqual(self.mem.read(OUT,128),b"!"*128)
        self.assertEqual(self.mem.read(BASE+G,64),bytes(64))
        self.mem.map((1<<64)-48,48,"rw")
        self.assertEqual(self.call("VirtualQuery",BASE,(1<<64)-48,48),48)
        self.assertEqual(self.mem.read((1<<64)-48,48),record(BASE,64,BASE,4))
        self.assertEqual(self.call("VirtualQuery",BASE,BASE+8,48),48)
        self.assertEqual(self.mem.read(BASE,64),bytes(8)+record(BASE,64,BASE,4)+bytes(8))
        # Querying views does not grant allocation/protection authority.
        self.assertEqual(self.call("VirtualProtect",BASE,64,2,OUT),0)
        self.assertEqual(self.call("VirtualFree",BASE,0,0x8000),0)
        self.assert_query(BASE,record(BASE,64,BASE,4))
        heap_only = memory_services(self.heap)["kernel32.dll","VirtualQuery"]
        self.assertEqual(heap_only(BASE,OUT,48),0)
        self.assertEqual(self.heap.allocate(size=1),HEAP_BASE)
        self.assert_query(HEAP_BASE+PAGE,struct.pack("<QQI4xQIII4x",HEAP_BASE+PAGE,
                          HEAP_BASE,4,G-PAGE,0x1000,4,0x20000))
        self.assert_query(HEAP_BASE+G,struct.pack("<QQI4xQIII4x",HEAP_BASE+G,
                          0,0,HEAP_SIZE-G,0x10000,0,0))


def guest():
    names = ("CreateFileW","CreateFileMappingW","MapViewOfFile","UnmapViewOfFile",
             "CloseHandle","VirtualQuery","GetLastError","SetLastError")
    iat = {name:0x20d0+i*8 for i,name in enumerate(names)}
    code = bytearray()

    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s)
        code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(name): rel("ff 15",iat[name])
    def view(access):
        emit("48 89 f1 ba "+struct.pack("<I",access).hex()+" 45 31 c0 45 31 c9")
        emit("48 c7 44 24 20 03 10 00 00")
        call("MapViewOfFile")
    def query(reg, out, status):
        emit(reg)
        rel("48 8d 15",out)
        emit("41 b8 30 00 00 00")
        call("VirtualQuery")
        rel("89 05",status)

    emit("48 83 ec 38")
    rel("48 8d 0d",PATH_RVA)
    emit("ba 00 00 00 80 45 31 c0 45 31 c9")
    emit("48 c7 44 24 20 03 00 00 00 48 c7 44 24 28 00 00 00 00 48 c7 44 24 30 00 00 00 00")
    call("CreateFileW")
    emit("48 89 c3 48 89 c1 31 d2 41 b8 08 00 00 00 45 31 c9")
    emit("48 c7 44 24 20 00 00 00 00 48 c7 44 24 28 00 00 00 00")
    call("CreateFileMappingW")
    emit("48 89 c6 48 89 d9")
    call("CloseHandle")
    view(1)
    emit("48 89 c7 c7 07 57 58 59 5a")
    view(4)
    emit("49 89 c4 48 89 f1")
    call("CloseHandle")
    emit("b9 2a 00 00 00")
    call("SetLastError")
    query("48 8d 8f 02 10 00 00",0x3000,0x3100)
    query("49 8d 8c 24 02 10 00 00",0x3030,0x3104)
    call("GetLastError")
    rel("89 05",0x3108)
    emit("48 89 f9")
    call("UnmapViewOfFile")
    query("48 89 f9",0x3060,0x310c)
    call("GetLastError")
    rel("89 05",0x3110)
    emit("4c 89 e1")
    call("UnmapViewOfFile")
    emit("48 83 c4 38 c3")
    assert len(code)<=0x200
    data = build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2120,0x20d0)
    data[0x520:0x52d] = b"kernel32.dll\x00"
    for i,name in enumerate(names):
        rva = 0x2140+0x30*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4d0+i*8,rva)
        at = 0x400+rva-0x2000
        raw = b"\x00\x00"+name.encode("ascii")+b"\x00"
        data[at:at+len(raw)] = raw
    raw = "asset".encode("utf-16-le")+b"\x00\x00"
    at = 0x400+PATH_RVA-0x2000
    data[at:at+len(raw)] = raw
    return parse_pe(data)


class ViewQueryGuestTests(unittest.TestCase):
    def test_guest_observes_owned_mapped_views_in_all_engines(self):
        image = guest()
        files = {"asset":bytes(PAGE+3)}
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,win32_threads=True,files=files)
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,win32_threads=True,win32_memory=True)
        for backend in backends():
            for tree in (False,True):
                cpu = create_pe_cpu(image,return_from_entry=True,backend=backend,
                                    win32_threads=True,win32_memory=True,
                                    files=files,file_tree=tree)
                try:
                    cpu.run(1000)
                    self.assertEqual(cpu.regs["rax"],1)
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3000,144),
                                     record(BASE,PAGE+3,BASE+PAGE+2,4)
                                     +record(BASE+G,PAGE+3,BASE+G+PAGE+2,2)+bytes(48))
                    self.assertEqual(struct.unpack("<5I",cpu.memory.read(IMAGE_BASE+0x3100,20)),
                                     (48,48,42,0,87))
                finally:
                    if cpu.native_runner is not None:
                        cpu.native_runner.close()
