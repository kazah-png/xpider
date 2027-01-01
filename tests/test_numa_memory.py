"""One nominal guest backing budget for installed and available memory queries."""
import random
import struct
import unittest

from tests import test_memory_status as base_tests
from tests.test_memory_status import OUT, BASE, GRAN, KEY, status
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.heap import memory_service_placeholders
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

INSTALLED=("kernel32.dll","GetPhysicallyInstalledSystemMemory")
NODE=("kernel32.dll","GetNumaAvailableMemoryNode")
NODE_EX=("kernel32.dll","GetNumaAvailableMemoryNodeEx")
MAX=(1<<64)-1


def query(test,m,a,installed,available):
    m.write(OUT,b"!"*128)
    m.write(OUT,struct.pack("<I",64))
    test.assertEqual(a[KEY](OUT),1)
    test.assertEqual(a[INSTALLED](OUT+65),1)
    test.assertEqual(a[NODE](0x1234567800000100,OUT+74),1)
    test.assertEqual(a[NODE_EX](0x1234567800010000,OUT+83),1)
    test.assertEqual(struct.unpack_from("<Q",m.read(OUT,64),16)[0],available)
    test.assertEqual(m.read(OUT+64,28),b"!"+struct.pack("<Q",installed)+b"!"+
                     struct.pack("<Q",available)+b"!"+struct.pack("<Q",available)+b"!")


class NumaMemoryTests(unittest.TestCase):
    def make(self,total=4*1024*1024):
        return base_tests.MemoryStatusTests.make(self,total)

    def test_exact_capacity_rounding_saturation_and_full_budget(self):
        for total in (128,129,1023,1024,1025,2048,2049,2**64+8192):
            m,h,e,a=self.make(total)
            capacity=min(total,MAX)
            installed=(capacity+1023)//1024
            query(self,m,a,installed,capacity-128)
            self.assertEqual(e,[42])
            if 128<total<2**32:
                m.map(0x60000000,total-128,"r")
                query(self,m,a,installed,0)
                m.unmap(0x60000000,total-128)
                query(self,m,a,installed,total-128)

    def test_reserve_commit_decommit_release_and_all_heap_arenas(self):
        total=2*GRAN+128
        m,h,e,a=self.make(total)
        installed=(total+1023)//1024
        base=h.reserve(0,GRAN+1)
        query(self,m,a,installed,2*GRAN)
        self.assertEqual(h.commit(base,GRAN+1),base)
        query(self,m,a,installed,0)
        self.assertEqual(h.decommit(base),1)
        query(self,m,a,installed,2*GRAN)
        self.assertEqual(h.release(base),1)
        for alloc,free,args in (("HeapAlloc","HeapFree",(a["kernel32.dll","GetProcessHeap"](),0)),
                                ("GlobalAlloc","GlobalFree",(0,)),("LocalAlloc","LocalFree",(0,))):
            ptr=a["kernel32.dll",alloc](*args,17)
            self.assertNotEqual(ptr,0)
            query(self,m,a,installed,2*GRAN-32)
            self.assertEqual(a["kernel32.dll",free](*args,ptr) if alloc=="HeapAlloc"
                             else a["kernel32.dll",free](ptr),int(alloc=="HeapAlloc"))
            query(self,m,a,installed,2*GRAN)
        self.assertEqual(e,[42])

    def test_independent_seeded_live_backing_ledger(self):
        total=48*GRAN+128
        m,h,e,a=self.make(total);installed=(total+1023)//1024
        reserved={};foreign={};rng=random.Random(63191)
        for i in range(2048):
            slot=rng.randrange(24);base=BASE+slot*GRAN
            if slot in reserved:
                if rng.randrange(3)==0:
                    self.assertEqual(h.release(base),1);del reserved[slot]
                elif rng.getrandbits(1):
                    self.assertEqual(h.commit(base,1),base);reserved[slot]=True
                else:
                    self.assertEqual(h.decommit(base),1);reserved[slot]=False
            elif rng.randrange(3)==0:
                self.assertEqual(h.allocate(base,1),base);reserved[slot]=True
            else:
                self.assertEqual(h.reserve(base,1),base);reserved[slot]=False
            index=rng.randrange(16);off=0x60000000+index*GRAN
            if index in foreign:
                m.unmap(off,foreign.pop(index))
            else:
                size=rng.randrange(1,GRAN)
                m.map(off,size,"r");foreign[index]=size
            mapped=128+sum(foreign.values())+sum(reserved.values())*GRAN
            occupied=128+sum(foreign.values())+len(reserved)*GRAN
            query(self,m,a,installed,total-mapped)
            self.assertEqual(m.read(OUT,64),status(total,mapped,occupied))
            self.assertEqual(e,[42])

    def test_exact_checked_output_spans_invalid_nodes_and_last_error(self):
        m,h,e,a=self.make()
        m.map(0x61000000,7,"rw",b"!"*7)
        m.map(0x61010000,8,"r",b"!"*8)
        m.map(0x61020000,8,"w")
        m.map(0x61030000,4,"rw",b"!"*4)
        m.map(0x61030004,4,"rw",b"?"*4)
        m.map(MAX-7,8,"rw",b"!"*8)
        for name in (INSTALLED,NODE,NODE_EX):
            self.assertIn(name,memory_service_placeholders())
            def call(ptr):
                return a[name](ptr) if name==INSTALLED else a[name](0,ptr)
            m.write(OUT,b"!"*128)
            for ptr in (0,-1,True,MAX,MAX+1,0x61000000,0x61010000,0x61030000,OUT+121):
                self.assertEqual(call(ptr),0)
                self.assertEqual(e[-1],87)
                self.assertEqual(m.read(OUT,128),b"!"*128)
            self.assertEqual(m.read(0x61000000,7),b"!"*7)
            self.assertEqual(m.read(0x61010000,8),b"!"*8)
            self.assertEqual(m.read(0x61030000,4),b"!"*4)
            self.assertEqual(m.read(0x61030004,4),b"?"*4)
            before=len(e)
            self.assertEqual(call(0x61020000),1)
            self.assertEqual(call(MAX-7),1)
            self.assertEqual(len(e),before)
            expected=(m.mapped_limit+1023)//1024 if name==INSTALLED else m.mapped_limit-m.mapped_size
            self.assertEqual(m.read(MAX-7,8),struct.pack("<Q",expected))
        m.write(OUT,b"!"*128)
        for name in (NODE,NODE_EX):
            for bad in (-1,True,1.0,MAX+1,1,0xff,0xffff):
                self.assertEqual(a[name](bad,OUT),0)
                self.assertEqual(e[-1],87)
                self.assertEqual(m.read(OUT,128),b"!"*128)
        self.assertEqual(a[NODE](0x100,OUT),1)
        self.assertEqual(a[NODE_EX](0x100,OUT+8),0)
        self.assertEqual(m.read(OUT+8,8),b"!"*8)
        self.assertEqual(a[NODE_EX](0x10000,OUT+8),1)

    def test_repeated_named_guest_queries_all_engines(self):
        names=(INSTALLED[1],NODE[1],NODE_EX[1])
        code=bytearray.fromhex("48 83 ec 28")
        def rel(op,target):
            code.extend(bytes.fromhex(op));code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        for g in range(2):
            for j in range(3):
                out=0x3100+g*24+j*8
                if j==0:
                    rel("48 8d 0d",out)
                else:
                    code.extend(bytes.fromhex("48 b9"))
                    code.extend(struct.pack("<Q",0xfedcba9800000100 if j==1 else 0xfedcba9800010000))
                    rel("48 8d 15",out)
                rel("ff 15",0x2200+g*0x40+j*8);rel("89 05",0x3140+g*12+j*4)
        code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
        image,_=fixture("kernel32.dll",names,bytes(code))
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,win32_memory=True,backend=backend)
            try:
                capacity=min(cpu.memory.mapped_limit,MAX)
                available=capacity-cpu.memory.mapped_size
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100,48),
                                 struct.pack("<3Q",(capacity+1023)//1024,available,available)*2)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3140,24),struct.pack("<6I",*([1]*6)))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
