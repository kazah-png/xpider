"""The synthetic backing budget and address inventory have distinct ledgers."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image, IMAGE_BASE
from xpider_emu import codegen
from xpider_emu.heap import GuestHeap, memory_services, memory_service_placeholders
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

OUT = 0x51000000
LOW, HIGH = 0x10000, 0x800000000000
TOTAL_VIRTUAL = HIGH - LOW
BASE, GRAN = 0x7ff900000000, 65536
KEY = ("kernel32.dll", "GlobalMemoryStatusEx")


def status(total, used, occupied):
    return struct.pack("<II7Q", 64, used*100//total, total, total-used,
                       total, total-used, TOTAL_VIRTUAL,
                       TOTAL_VIRTUAL-occupied, 0)


class MemoryStatusTests(unittest.TestCase):
    def make(self, total=4*1024*1024, reserve=128):
        memory = Memory(max_region_size=total, max_total_size=total)
        memory.map(OUT,reserve,"rw",b"!"*reserve)
        heap = GuestHeap(memory)
        errors = [42]
        api = memory_services(heap,set_last_error=errors.append)
        return memory,heap,errors,api

    def query(self, memory, api, output=OUT):
        memory.write(output,struct.pack("<I",64))
        self.assertEqual(api[KEY](output),1)
        return memory.read(output,64)

    def test_exact_record_budget_and_quota(self):
        for total in (128,129,257,1000,65536,2**64+8192):
            memory,heap,errors,api = self.make(total)
            cap=min(total,2**64-1)
            self.assertEqual(self.query(memory,api,OUT+1),status(cap,128,128))
            self.assertEqual(memory.read(OUT,128),
                             b"!"+status(cap,128,128)+b"!"*63)
            self.assertEqual(errors,[42])
            if total>128 and total<2**32:
                memory.map(0x60000000,total-128,"r")
                self.assertEqual(self.query(memory,api),status(cap,total,total))
                self.assertEqual(heap.allocate(0,1),0)
                memory.unmap(0x60000000,total-128)
                self.assertEqual(self.query(memory,api),status(cap,128,128))

    def test_reserve_commit_decommit_release_independent(self):
        total=2*GRAN+128
        m,h,e,a=self.make(total)
        base=h.reserve(0,GRAN+1)
        self.assertEqual(base,BASE)
        self.assertEqual(self.query(m,a),status(total,128,128+2*GRAN))
        self.assertEqual(h.commit(base,GRAN+1),base)
        self.assertEqual(self.query(m,a),status(total,total,total))
        other=h.reserve(0,1)
        self.assertEqual(other,BASE+2*GRAN)
        self.assertEqual(h.commit(other,1),0)
        self.assertEqual(self.query(m,a),status(total,total,total+GRAN))
        self.assertEqual(h.decommit(base),1)
        self.assertEqual(self.query(m,a),status(total,128,128+3*GRAN))
        self.assertEqual(h.commit(other,1),other)
        self.assertEqual(self.query(m,a),status(total,128+GRAN,128+3*GRAN))
        self.assertEqual(h.release(base),1)
        self.assertEqual(h.release(other),1)
        self.assertEqual(self.query(m,a),status(total,128,128))
        self.assertEqual(e,[42])

    def test_seeded_reservation_and_mapping_ledger(self):
        total=64*GRAN+128
        m,h,e,a=self.make(total)
        rng=random.Random(31081)
        reserved={}; foreign={}
        for i in range(2048):
            slot=rng.randrange(32); base=BASE+slot*GRAN
            if slot in reserved:
                if rng.randrange(3)==0:
                    self.assertEqual(h.release(base),1); del reserved[slot]
                elif rng.getrandbits(1):
                    self.assertEqual(h.commit(base,1),base); reserved[slot]=True
                else:
                    self.assertEqual(h.decommit(base),1); reserved[slot]=False
            elif rng.randrange(3)==0:
                self.assertEqual(h.allocate(base,1),base); reserved[slot]=True
            else:
                self.assertEqual(h.reserve(base,1),base); reserved[slot]=False
            index=rng.randrange(16); off=0x60000000+index*GRAN
            if index in foreign:
                m.unmap(off,foreign.pop(index))
            else:
                size=rng.randrange(1,GRAN)
                m.map(off,size,"r"); foreign[index]=size
            mapped=128+sum(foreign.values())+sum(reserved.values())*GRAN
            occupied=128+sum(foreign.values())+len(reserved)*GRAN
            self.assertEqual(self.query(m,a),status(total,mapped,occupied))
            self.assertEqual(m.mapped_size,mapped)
            self.assertEqual(e,[42])

    def test_clipping_union_and_other_memory_arenas(self):
        total=4*1024*1024
        m,h,e,a=self.make(total)
        # A foreign region inside a reservation consumes backing but not
        # additional addresses, even if it straddles the interval's end.
        base=h.reserve(0,1)
        m.map(base+GRAN-8,20,"r")
        m.map(LOW-6,10,"r"); m.map(HIGH-5,10,"r"); m.map(0,1,"r")
        m.map(2**64-3,3,"r")
        mapped=128+20+10+10+1+3
        occupied=128+GRAN+12+4+5
        self.assertEqual(self.query(m,a),status(total,mapped,occupied))
        # Heap/global/local mappings participate in the common backing
        # budget, including their padded extents, not a second counter.
        for alloc,free,args in (("HeapAlloc","HeapFree",(a["kernel32.dll","GetProcessHeap"](),0)),
                                ("GlobalAlloc","GlobalFree",(0,)),
                                ("LocalAlloc","LocalFree",(0,))):
            p=a["kernel32.dll",alloc](*args,17)
            self.assertNotEqual(p,0)
            self.assertEqual(self.query(m,a),status(total,mapped+32,occupied+32))
            if alloc=="HeapAlloc": self.assertEqual(a["kernel32.dll",free](*args,p),1)
            else: self.assertEqual(a["kernel32.dll",free](p),0)
            self.assertEqual(self.query(m,a),status(total,mapped,occupied))

    def test_size_and_exact_permissions_no_partial_publication(self):
        m,h,e,a=self.make()
        self.assertIn(KEY,memory_service_placeholders())
        for size in (0,1,63,65,0xffffffff):
            m.write(OUT,struct.pack("<I",size))
            before=m.read(OUT,128)
            self.assertEqual(a[KEY](OUT),0)
            self.assertEqual(e[-1],87); self.assertEqual(m.read(OUT,128),before)
        for pointer,width,perm in ((0x61000000,63,"rw"),(0x61010000,64,"r"),
                                   (0x61020000,64,"w"),(2**64-63,63,"rw")):
            m.map(pointer,width,perm,struct.pack("<I",64)+b"!"*(width-4))
            before=m.read(OUT,128)
            self.assertEqual(a[KEY](pointer),0)
            self.assertEqual(e[-1],87); self.assertEqual(m.read(OUT,128),before)
            if "r" in perm:
                self.assertEqual(m.read(pointer,width),struct.pack("<I",64)+b"!"*(width-4))
        m.map(0x62000000,32,"rw",struct.pack("<I",64)+b"!"*28)
        m.map(0x62000020,32,"rw",b"!"*32)
        self.assertEqual(a[KEY](0x62000000),0)
        self.assertEqual(m.read(0x62000000,32),struct.pack("<I",64)+b"!"*28)
        self.assertEqual(m.read(0x62000020,32),b"!"*32)
        for pointer in (0,-1,True,2**64):
            self.assertEqual(a[KEY](pointer),0)
            self.assertEqual(e[-1],87)

        m.unmap(2**64-63,63)
        m.map(2**64-64,64,"rw")
        used=m.mapped_size
        # The exact high-end output is mapped but outside the advertised
        # application interval, so it only contributes to backing usage.
        self.assertEqual(self.query(m,a,2**64-64),
                         status(4*1024*1024,used,used-64))


def guest_image():
    names=("GlobalMemoryStatusEx","VirtualAlloc","VirtualFree")
    iat={name:0x20d0+i*8 for i,name in enumerate(names)}
    code=bytearray()
    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(name): rel("ff 15",iat[name])
    def query(at,result):
        emit("48 b9");code.extend(struct.pack("<Q",at))
        emit("c7 01 40 00 00 00")
        call("GlobalMemoryStatusEx");rel("89 05",result)
    def alloc(first,kind):
        emit("31 c9" if first else "48 89 d9")
        emit("ba 01 00 00 00 41 b8");code.extend(struct.pack("<I",kind))
        emit("41 b9 04 00 00 00");call("VirtualAlloc")
    def free(kind):
        emit("48 89 d9 31 d2 41 b8");code.extend(struct.pack("<I",kind))
        call("VirtualFree")
    emit("48 83 ec 28")
    query(OUT,0x3100);alloc(True,0x2000);emit("48 89 c3")
    query(OUT+64,0x3104);alloc(False,0x1000)
    query(OUT+128,0x3108);free(0x4000)
    query(OUT+192,0x310c);free(0x8000)
    query(OUT+256,0x3110)
    emit("48 83 c4 28 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2120,0x20d0)
    data[0x520:0x52d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x2140+0x40*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4d0+i*8,rva)
        raw=b"\0\0"+name.encode("ascii")+b"\0"
        at=0x400+rva-0x2000;data[at:at+len(raw)]=raw
    return parse_pe(data)


class MemoryStatusGuestTests(unittest.TestCase):
    def test_repeated_named_imports_four_backends(self):
        image=guest_image()
        with self.assertRaisesRegex(PEExecutionError,"unresolved import"):
            create_pe_cpu(image)
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            cpu=create_pe_cpu(image,return_from_entry=True,backend=backend,win32_memory=True)
            try:
                cpu.memory.map(OUT,320,"rw")
                total=272*1024*1024
                mapped=cpu.memory.mapped_size
                occupied=sum(max(0,min(end,HIGH)-max(start,LOW))
                             for start,end in cpu.memory.mapped_ranges())
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(OUT,320),b"".join(
                    status(total,mapped+backing,occupied+reserved)
                    for backing,reserved in ((0,0),(0,GRAN),(GRAN,GRAN),(0,GRAN),(0,0))))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100,20),struct.pack("<5I",*([1]*5)))
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()
