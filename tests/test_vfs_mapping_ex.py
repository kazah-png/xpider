"""Exact-address read/private-copy views confined to synthetic VRAM-independent arena."""
import random
import struct
import unittest
from unittest.mock import patch

from pe_loader import parse_pe
from tests.test_tls import build_image
from tests.test_vfs import IMAGE_BASE
PATH_RVA=0x2400
from tests.test_sse41_extrema import backends
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import (VirtualFiles, file_services, VIEW_BASE, VIEW_GRANULARITY,
                            VIEW_SIZE, MAX_VIEWS, FILE_MAP_COPY, FILE_MAP_READ)

G=VIEW_GRANULARITY
BASE=VIEW_BASE
HIGH=0x5eadf00d00000000


class MappingExTests(unittest.TestCase):
    def setUp(self):
        self.data=random.Random(8228).randbytes(2*G+271)
        self.table=VirtualFiles({"asset":self.data})
        self.mem=Memory()
        self.file=self.table.open("asset")
        self.mapping,error=self.table.create_mapping(self.file,0)
        self.assertEqual(error,0)
        self.errors=[123]
        self.api=file_services(self.table,self.mem,set_last_error=self.errors.append)

    def call(self,name,*args):
        return self.api["kernel32.dll",name](*args)

    def view(self,base,size=4,offset=0,access=4,handle=None):
        return self.call("MapViewOfFileEx",self.mapping if handle is None else handle,
                         HIGH+access,HIGH,HIGH+offset,size,base)

    def test_exact_address_both_access_modes_and_null_first_fit(self):
        a,b=BASE+5*G,BASE+2*G
        self.assertEqual(self.view(a,7,G,1),a)
        self.assertEqual(self.view(b,9,G,4),b)
        self.assertEqual(self.mem.read(a,7),self.data[G:G+7])
        self.assertEqual(self.mem.read(b,9),self.data[G:G+9])
        self.assertEqual(self.mem.permissions_at(a),"rw")
        self.assertEqual(self.mem.permissions_at(b),"r")
        self.mem.write(a,b"private")
        self.assertEqual(self.mem.read(b,7),self.data[G:G+7])
        self.assertEqual(self.view(a),0)
        self.assertEqual(self.errors[-1],487)
        self.assertEqual(self.mem.read(a,7),b"private")
        self.assertEqual(self.view(0),BASE)
        ordinary=self.call("MapViewOfFile",self.mapping,4,0,0,G+1)
        self.assertEqual(ordinary,BASE+3*G) # second span must skip the occupied b
        for p in (a,b,BASE,ordinary):
            self.assertEqual(self.call("UnmapViewOfFile",p),1)
        self.assertEqual(self.view(a,7,G,1),a)
        self.assertEqual(self.mem.read(a,7),self.data[G:G+7])

    def test_alignment_arena_edges_and_full_span_collisions(self):
        self.mem.map(BASE+G-1,2,"rw",b"AB")
        for base,size,error in ((BASE+1,4,1132),(BASE-G,4,487),
                                (BASE+VIEW_SIZE,4,487),(BASE+VIEW_SIZE-G,G+1,487),
                                ((1<<64)-G,4,487),(BASE, G,487),(BASE+G,4,487),
                                (-1,4,87),(True,4,87),(1<<64,4,87)):
            before=self.mem.mapped_size
            self.assertEqual(self.view(base,size),0)
            self.assertEqual(self.errors[-1],error)
            self.assertEqual(self.mem.mapped_size,before)
        self.assertEqual(self.mem.read(BASE+G-1,2),b"AB")
        base=BASE+VIEW_SIZE-G
        self.assertEqual(self.view(base,G),base)
        self.assertEqual(self.mem.read(base,G),self.data[:G])
        self.assertEqual(self.view(base,1),0)
        self.assertEqual(self.errors[-1],487)
        self.assertEqual(self.call("UnmapViewOfFile",base),1)
        # Exact byte extent, not rounded up during span checking.
        self.mem.map(BASE+3*G+4,1,"r",b"!")
        self.assertEqual(self.view(BASE+3*G,4),BASE+3*G)
        self.assertEqual(self.mem.read(BASE+3*G+4,1),b"!")

    def test_seeded_placement_ledger_with_automatic_and_explicit_views(self):
        rng=random.Random(0x8228)
        # A foreign two-byte mapping overlaps two allocation slots.
        occupied=(BASE+4*G-1,BASE+4*G+1)
        self.mem.map(occupied[0],2,"rw",b"!!")
        ledger={}
        with patch("xpider_emu.vfs.VIEW_SIZE",12*G):
            for _ in range(2048):
                if ledger and rng.randrange(3)==0:
                    p=rng.choice(tuple(ledger))
                    self.assertEqual(self.call("UnmapViewOfFile",p),1)
                    del ledger[p]
                    continue
                size=rng.choice((1,17,G-1,G,G+1))
                offset=rng.choice((0,G))
                access=rng.choice((1,4))
                base=0 if rng.randrange(3)==0 else BASE+rng.randrange(12)*G
                ranges=[occupied]+[(p,p+n) for p,(n,_) in ledger.items()]
                candidates=(base,) if base else tuple(BASE+i*G for i in range(12))
                expected=next((p for p in candidates if p+size<=BASE+12*G and
                               all(p+size<=start or p>=stop for start,stop in ranges)),0)
                actual=self.view(base,size,offset,access)
                self.assertEqual(actual,expected)
                if expected:
                    ledger[actual]=(size,self.data[offset:offset+size])
                    self.assertEqual(self.mem.permissions_at(actual),"rw" if access==1 else "r")
                else:
                    self.assertEqual(self.errors[-1],487 if base else 8)
                for p,(n,data) in ledger.items():
                    self.assertEqual(self.mem.read(p,n),data)
                self.assertEqual(self.mem.read(occupied[0],2),b"!!")

    def test_quota_and_stale_record_protection(self):
        p=BASE+3*G
        self.assertEqual(self.view(p),p)
        self.mem.unmap(p,4)
        self.assertEqual(self.view(p),0)  # retained owned record, even if trusted code unmapped it
        self.assertEqual(self.errors[-1],487)
        self.mem.map(p,4,"rw",b"keep")
        self.assertEqual(self.call("UnmapViewOfFile",p),0)
        self.assertEqual(self.mem.read(p,4),b"keep")
        for i in range(MAX_VIEWS-1):
            self.assertEqual(self.view(BASE+(i+10)*G,1),BASE+(i+10)*G)
        self.assertEqual(self.view(BASE+100*G,1),0)
        self.assertEqual(self.errors[-1],8)
        self.assertEqual(self.call("UnmapViewOfFile",BASE+10*G),1)
        self.assertEqual(self.view(BASE+100*G,1),BASE+100*G)
        table=VirtualFiles({"a":b"12345"})
        mapping,e=table.create_mapping(table.open("a"),0)
        self.assertEqual(e,0)
        mem=Memory(max_region_size=4,max_total_size=4)
        self.assertEqual(table.map_view(mem,mapping,0,5,requested_base=BASE+G),(0,8))
        self.assertEqual(mem.mapped_size,0)
        self.assertEqual(table.map_view(mem,mapping,0,4,requested_base=BASE+G),(BASE+G,0))
        self.assertEqual(table.map_view(mem,mapping,0,1,requested_base=BASE),(0,8))
        foreign=Memory()
        self.assertEqual(table.map_view(foreign,mapping,0,1,requested_base=BASE),(0,87))
        self.assertEqual(foreign.mapped_size,0)

    def test_alias_lifetime_and_failed_arguments(self):
        alias,error=self.table.duplicate(self.mapping)
        self.assertEqual(error,0)
        self.assertEqual(self.call("CloseHandle",self.mapping),1)
        self.assertEqual(self.call("CloseHandle",self.file),1)
        p=BASE+7*G
        for offset,size,access,error in ((1,1,4,1132),(0,-1,4,87),(0,1,2,5),
                                         (3*G,1,4,87),(2*G,272,4,87)):
            self.assertEqual(self.view(p,size,offset,access,alias),0)
            self.assertEqual(self.errors[-1],error)
        self.assertEqual(self.view(p,0,2*G,1,alias),p)
        self.assertEqual(self.mem.read(p,271),self.data[2*G:])
        self.assertEqual(self.call("CloseHandle",alias),1)
        self.mem.write(p,b"x")
        self.assertEqual(self.mem.read(p,1),b"x")
        self.assertEqual(self.view(p,1,handle=alias),0)
        self.assertEqual(self.errors[-1],6)
        self.assertEqual(self.call("UnmapViewOfFile",p),1)
        fresh=self.table.open("asset")
        new,error=self.table.create_mapping(fresh,0)
        self.assertEqual(error,0)
        self.assertEqual(self.view(p,1,2*G,4,new),p)
        self.assertEqual(self.mem.read(p,1),self.data[2*G:2*G+1])


def guest():
    names=("CreateFileW","CreateFileMappingW","MapViewOfFileEx","UnmapViewOfFile","CloseHandle","GetLastError")
    iat={name:0x20d0+i*8 for i,name in enumerate(names)}
    code=bytearray()
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(name):rel("ff 15",iat[name])
    def view(access,base,size=4):
        emit("48 89 f1 ba "+struct.pack("<I",access).hex()+" 45 31 c0 41 b9 00 00 01 00 "
             +"48 c7 44 24 20 "+struct.pack("<I",size).hex())
        emit("48 b8 "+struct.pack("<Q",base).hex()+" 48 89 44 24 28")
        call("MapViewOfFileEx")
    target=BASE+7*G
    emit("48 83 ec 38")
    rel("48 8d 0d",PATH_RVA)
    emit("ba 00 00 00 80 45 31 c0 45 31 c9")
    emit("48 c7 44 24 20 03 00 00 00 48 c7 44 24 28 00 00 00 00 48 c7 44 24 30 00 00 00 00")
    call("CreateFileW")
    emit("48 89 c3 48 89 c1 31 d2 41 b8 08 00 00 00 45 31 c9")
    emit("48 c7 44 24 20 04 00 01 00 48 c7 44 24 28 00 00 00 00")
    call("CreateFileMappingW")
    emit("48 89 c6 48 89 d9");call("CloseHandle")
    view(1,target);emit("48 89 c7");rel("48 89 05",0x3100)
    emit("c7 07 57 58 59 5a")
    view(4,target);rel("48 89 05",0x3108)
    call("GetLastError");rel("89 05",0x3110)
    view(4,0);emit("49 89 c4");rel("48 89 05",0x3118)
    emit("41 8b 04 24");rel("89 05",0x3120)
    emit("48 89 f9");call("UnmapViewOfFile")
    view(1,target);emit("48 89 c7 8b 07");rel("89 05",0x3124)
    emit("48 89 f1");call("CloseHandle")
    emit("48 89 f9");call("UnmapViewOfFile")
    emit("4c 89 e1");call("UnmapViewOfFile")
    emit("48 83 c4 38 c3")
    assert len(code)<=0x200
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2120,0x20d0)
    data[0x520:0x52d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x2140+0x30*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4d0+i*8,rva)
        at=0x400+rva-0x2000
        record=b"\0\0"+name.encode("ascii")+b"\0"
        data[at:at+len(record)]=record
    raw="asset".encode("utf-16-le")+b"\0\0"
    at=0x400+PATH_RVA-0x2000
    data[at:at+len(raw)]=raw
    return data


class MappingExGuestTests(unittest.TestCase):
    def test_six_arguments_and_exact_address_all_engines(self):
        image=parse_pe(guest())
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,return_from_entry=True,win32_threads=True)
        for backend in backends():
            for tree in (False,True):
                cpu=create_pe_cpu(image,return_from_entry=True,backend=backend,win32_threads=True,
                                  files={"asset":bytes(G)+b"ABCDtail"},file_tree=tree)
                try:
                    cpu.run(300)
                    self.assertEqual(cpu.regs["rax"],1)
                    self.assertEqual(struct.unpack("<QQI4xQ",cpu.memory.read(IMAGE_BASE+0x3100,32)),
                                     (BASE+7*G,0,487,BASE))
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3120,8),b"ABCDABCD")
                    for address in (BASE,BASE+7*G):
                        with self.assertRaises(MemoryFault):
                            cpu.memory.read(address,1)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
