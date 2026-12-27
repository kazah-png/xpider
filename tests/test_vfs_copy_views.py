"""Private writable copies of immutable, caller-supplied virtual file bytes."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from tests.test_vfs import IMAGE_BASE, PATH_RVA
from tests.test_sse41_extrema import backends
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.vfs import (VirtualFiles, file_services, VIEW_BASE, VIEW_GRANULARITY,
                            MAX_VIEWS, FILE_MAP_COPY, FILE_MAP_READ)

G=VIEW_GRANULARITY
HIGH=0xfacebeef00000000


class CopyViewTests(unittest.TestCase):
    def setUp(self):
        self.data=random.Random(8227).randbytes(2*G+271)
        self.table=VirtualFiles({"asset":self.data,"dir/other":b"bytes","empty":b""},tree=True)
        self.mem=Memory()
        self.file=self.table.open("asset")
        self.errors=[123]
        self.api=file_services(self.table,self.mem,set_last_error=self.errors.append)

    def call(self,name,*args):
        return self.api["kernel32.dll",name](*args)

    def mapping(self,protection=2,size=0):
        return self.call("CreateFileMappingW",self.file,0,HIGH+protection,HIGH,HIGH+size,0)

    def view(self,h,access=1,offset=0,size=0):
        return self.call("MapViewOfFile",h,HIGH+access,HIGH,HIGH+offset,size)

    def test_isolated_writes_from_both_creation_protections_and_readonly_views(self):
        self.assertEqual(self.table.seek(self.file,11),11)
        for protection in (2,8):
            h=self.mapping(protection)
            a,b,c=(self.view(h,access,G,37) for access in (1,1,4))
            self.assertEqual(self.mem.read(a,37),self.data[G:G+37])
            self.assertEqual(self.mem.read(b,37),self.data[G:G+37])
            self.assertEqual(self.mem.read(c,37),self.data[G:G+37])
            self.assertEqual([self.mem.permissions_at(p) for p in (a,b,c)],["rw","rw","r"])
            self.mem.write(a+3,b"modified")
            self.mem.write(b+7,b"private")
            self.assertEqual(self.mem.read(a,37),self.data[G:G+3]+b"modified"+self.data[G+11:G+37])
            self.assertEqual(self.mem.read(b,37),self.data[G:G+7]+b"private"+self.data[G+14:G+37])
            self.assertEqual(self.mem.read(c,37),self.data[G:G+37])
            with self.assertRaises(MemoryFault):
                self.mem.write(c,b"x")
            for p in (a,b,c):
                with self.assertRaises(MemoryFault):
                    self.mem.read(p,1,execute=True)
            self.assertEqual(self.table.seek(self.file,0,1),11)
            self.assertEqual(self.table.read(self.file,8,advance=False),self.data[11:19])
            for p in (a,b,c):
                self.assertEqual(self.call("UnmapViewOfFile",p),1)
            remap=self.view(h,1,G,37)
            self.assertEqual(remap,a)
            self.assertEqual(self.mem.read(remap,37),self.data[G:G+37])
            self.assertEqual(self.call("UnmapViewOfFile",remap),1)
            self.assertEqual(self.call("CloseHandle",h),1)
        self.assertEqual(self.errors,[123])

    def test_alias_lifetimes_and_fresh_file_content(self):
        h=self.mapping(8,G+21)
        alias,error=self.table.duplicate(h)
        self.assertEqual(error,0)
        first=self.view(h,1,G,0)
        self.assertEqual(self.call("CloseHandle",self.file),1)
        self.assertEqual(self.call("CloseHandle",h),1)
        self.mem.write(first+17,b"last")
        second=self.view(alias,1,G,0)
        self.assertEqual(self.mem.read(second,21),self.data[G:G+21])
        self.assertEqual(self.call("CloseHandle",alias),1)
        self.assertEqual(self.mem.read(first+17,4),b"last")
        self.assertEqual(self.view(alias),0)
        self.assertEqual(self.errors[-1],6)
        fresh=self.table.open("asset")
        self.assertEqual(self.table.seek(fresh,G),G)
        self.assertEqual(self.table.read(fresh,21),self.data[G:G+21])
        self.assertEqual(self.table.duplicate(first),(0,6))
        for p in (first,second):
            self.assertEqual(self.call("UnmapViewOfFile",p),1)
            with self.assertRaises(MemoryFault):
                self.mem.read(p,1)

    def test_seeded_private_view_ledger(self):
        rng=random.Random(0xface82)
        handles=[self.mapping(2),self.mapping(8)]
        ledger={}
        for _ in range(2048):
            action=rng.randrange(5)
            if action==0 and len(ledger)<MAX_VIEWS:
                offset=rng.choice((0,G,2*G))
                size=rng.randrange(1,128)
                access=rng.choice((1,4))
                p=self.view(rng.choice(handles),access,offset,size)
                self.assertNotIn(p,ledger)
                self.assertNotEqual(p,0)
                ledger[p]=(access,bytearray(self.data[offset:offset+size]))
            elif action==1 and ledger:
                p=rng.choice(tuple(ledger))
                self.assertEqual(self.call("UnmapViewOfFile",p),1)
                del ledger[p]
            elif ledger:
                p=rng.choice(tuple(ledger))
                access,data=ledger[p]
                start=rng.randrange(len(data))
                payload=rng.randbytes(rng.randrange(1,len(data)-start+1))
                if access==FILE_MAP_COPY:
                    self.mem.write(p+start,payload)
                    data[start:start+len(payload)]=payload
                else:
                    with self.assertRaises(MemoryFault):
                        self.mem.write(p+start,payload)
            for p,(access,data) in ledger.items():
                self.assertEqual(self.mem.read(p,len(data)),data)
            self.assertEqual(self.table.read(self.file,64,advance=False),self.data[:64])
        for p in ledger:
            self.assertEqual(self.call("UnmapViewOfFile",p),1)
        self.assertEqual(self.mem.mapped_size,0)
        self.assertEqual(self.errors,[123])

    def test_exact_extents_permissions_and_rejected_modes(self):
        h=self.mapping(8,2*G+4)
        for access in (0,2,3,5,8,0x20,0xFFFFFFFF):
            self.assertEqual(self.view(h,access,0,1),0)
            self.assertEqual(self.errors[-1],5)
        for offset,size,error in ((1,1,1132),(2*G,5,87),(3*G,1,87),(0,-1,87),(0,1<<64,87)):
            self.assertEqual(self.view(h,1,offset,size),0)
            self.assertEqual(self.errors[-1],error)
        for protection in (4,0x10,0x20,0x40,0x80,0x102):
            self.assertEqual(self.mapping(protection),0)
            self.assertEqual(self.errors[-1],87)
        p=self.view(h,1,2*G,0)
        before=self.mem.read(p,4)
        for address,payload in ((p-1,b"x"),(p+3,b"xx"),(p+4,b"x")):
            with self.assertRaises(MemoryFault):
                self.mem.write(address,payload)
        self.assertEqual(self.mem.read(p,4),before)
        self.mem.write(p,b"copy")
        self.assertEqual(self.mem.read(p,4),b"copy")
        self.assertEqual(self.call("UnmapViewOfFile",p+1),0)
        self.assertEqual(self.errors[-1],487)
        self.assertEqual(self.call("UnmapViewOfFile",p),1)

    def test_quota_and_stale_owned_view_never_remove_unrelated_memory(self):
        h=self.mapping()
        copies=[self.view(h,1,0,1) for _ in range(MAX_VIEWS)]
        self.assertEqual(len(set(copies)),MAX_VIEWS)
        self.assertEqual(self.view(h,4,0,1),0)
        self.assertEqual(self.errors[-1],8)
        first=copies[0]
        self.mem.unmap(first,1)
        self.mem.map(first,1,"rw",b"!")
        self.assertEqual(self.call("UnmapViewOfFile",first),0)
        self.assertEqual(self.mem.read(first,1),b"!")
        for p in copies[1:]:
            self.assertEqual(self.call("UnmapViewOfFile",p),1)
        self.assertEqual(self.mem.mapped_size,1)
        # A separate table and tight memory quota charge the whole eager copy.
        table=VirtualFiles({"asset":b"abcdef"})
        mapping,error=table.create_mapping(table.open("asset"),0)
        self.assertEqual(error,0)
        mem=Memory(max_region_size=4,max_total_size=4)
        self.assertEqual(table.map_view(mem,mapping,0,5,access=1),(0,8))
        self.assertEqual(mem.mapped_size,0)
        self.assertEqual(table.map_view(mem,mapping,0,4,access=1),(VIEW_BASE,0))
        self.assertEqual(table.map_view(mem,mapping,0,1,access=4),(0,8))
        self.assertEqual(mem.read(VIEW_BASE,4),b"abcd")


def guest(protection):
    names=("CreateFileW","CreateFileMappingW","MapViewOfFile","UnmapViewOfFile","CloseHandle")
    iat={name:0x20d0+i*8 for i,name in enumerate(names)}
    code=bytearray()
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(name):rel("ff 15",iat[name])
    def view(access):
        emit("48 89 f1 ba "+struct.pack("<I",access).hex()+" 45 31 c0 41 b9 00 00 01 00 "
             +"48 c7 44 24 20 04 00 00 00")
        call("MapViewOfFile")
    emit("48 83 ec 38")
    rel("48 8d 0d",PATH_RVA)
    emit("ba 00 00 00 80 45 31 c0 45 31 c9")
    emit("48 c7 44 24 20 03 00 00 00 48 c7 44 24 28 00 00 00 00 48 c7 44 24 30 00 00 00 00")
    call("CreateFileW")
    emit("48 89 c3 48 89 c1 31 d2 41 b8 "+struct.pack("<I",protection).hex()+" 45 31 c9")
    emit("48 c7 44 24 20 04 00 01 00 48 c7 44 24 28 00 00 00 00")
    call("CreateFileMappingW")
    emit("48 89 c6 48 89 d9")
    call("CloseHandle")
    view(1);emit("48 89 c7")
    view(1);emit("49 89 c4")
    view(4);emit("49 89 c5")
    emit("c7 07 57 58 59 5a 8b 07");rel("89 05",0x3100)
    emit("41 8b 04 24");rel("89 05",0x3104)
    emit("41 8b 45 00");rel("89 05",0x3108)
    emit("48 89 f9");call("UnmapViewOfFile")
    view(1);emit("48 89 c7 8b 07");rel("89 05",0x310c)
    emit("48 89 f1");call("CloseHandle")
    emit("41 c7 04 24 74 61 69 6c 41 8b 04 24");rel("89 05",0x3110)
    emit("48 89 f9");call("UnmapViewOfFile")
    emit("4c 89 e1");call("UnmapViewOfFile")
    emit("4c 89 e9");call("UnmapViewOfFile")
    emit("48 83 c4 38 c3")
    assert len(code)<=0x200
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


class CopyViewGuestTests(unittest.TestCase):
    def test_guest_private_writes_and_remapped_address_all_engines(self):
        for protection in (2,8):
            image=parse_pe(guest(protection))
            for backend in backends():
                cpu=create_pe_cpu(image,return_from_entry=True,backend=backend,
                                  files={"asset":bytes(G)+b"ABCDtail"})
                try:
                    cpu.run(300)
                    self.assertEqual(cpu.regs["rax"],1)
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100,20),b"WXYZABCDABCDABCDtail")
                    for address in (VIEW_BASE,VIEW_BASE+G,VIEW_BASE+2*G):
                        with self.assertRaises(MemoryFault):
                            cpu.memory.read(address,1)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
