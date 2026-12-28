"""Checked busy-block walk and ownership validation for synthetic heaps."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_process_heap import callbacks, HANDLE, BASE
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image, IMAGE_BASE
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

OUT=0x51000000
SIZE=40
HIGH=0xfacebeef00000000


def entry(address,size):
    # Win64 pointer, DWORD length, zero control/region bytes, BUSY flag,
    # and zero reserved union. No host heap metadata is used.
    return struct.pack("<QIBBH",address,size,0,0,4)+bytes(24)


class ProcessHeapWalkTests(unittest.TestCase):
    def setUp(self):
        self.mem=Memory();self.mem.map(OUT,256,"rw",b"!"*256)
        self.errors=[123]
        self.virtual,self.svc=callbacks(self.mem,self.errors)
        self.alloc=self.svc["HeapAlloc"];self.free=self.svc["HeapFree"]
        self.realloc=self.svc["HeapReAlloc"];self.validate=self.svc["HeapValidate"]
        self.walk=self.svc["HeapWalk"]

    def initialize(self,pointer=OUT):
        self.mem.write(pointer,bytes(8)+b"!"*32)

    def collect(self,h,pointer=OUT):
        self.initialize(pointer)
        records=[]
        while self.walk(h,pointer):
            records.append(self.mem.read(pointer,SIZE))
            self.assertLessEqual(len(records),512)
        self.assertEqual(self.errors[-1],259)
        return records

    def test_exact_busy_records_zero_size_and_independent_cursors(self):
        a,b,c=(self.alloc(HANDLE,0,n) for n in (33,0,17))
        self.assertEqual((a,b,c),(BASE,BASE+48,BASE+64))
        self.assertEqual(self.realloc(HANDLE,0,a,3),a)
        self.mem.write(a,b"abc")
        self.initialize(OUT+1);self.initialize(OUT+81)
        self.assertEqual(self.walk(HANDLE,OUT+1),1)
        self.assertEqual(self.mem.read(OUT+1,SIZE),entry(a,3))
        self.assertEqual(self.walk(HANDLE,OUT+81),1)
        self.assertEqual(self.mem.read(OUT+81,SIZE),entry(a,3))
        self.assertEqual(self.walk(HANDLE,OUT+1),1)
        self.assertEqual(self.mem.read(OUT+1,SIZE),entry(b,0))
        self.assertEqual(self.walk(HANDLE,OUT+1),1)
        self.assertEqual(self.mem.read(OUT+1,SIZE),entry(c,17))
        self.assertEqual(self.walk(HANDLE,OUT+81),1)
        self.assertEqual(self.mem.read(OUT+81,SIZE),entry(b,0))
        self.assertEqual(self.errors,[123])
        self.assertEqual(self.walk(HANDLE,OUT+1),0)
        self.assertEqual(self.errors[-1],259)
        self.assertEqual(self.mem.read(OUT+1,SIZE),entry(c,17))
        self.assertEqual(self.mem.read(a,3),b"abc")
        self.assertEqual(self.mem.read(OUT,1),b"!")
        self.assertEqual(self.mem.read(OUT+41,1),b"!")
        self.assertEqual(self.validate(HANDLE,HIGH,0),1)

    def test_heap_identity_stale_cursor_and_mutated_record(self):
        other=self.svc["HeapCreate"](0,0,0)
        a,b=(self.alloc(HANDLE,0,17) for _ in range(2))
        c=self.alloc(other,0,9)
        self.assertEqual(self.collect(other),[entry(c,9)])
        for bad in (entry(c,9),entry(a+1,17),entry(a,18),entry(a,17)[:-1]+b"x"):
            self.mem.write(OUT,bad)
            self.assertEqual(self.walk(HANDLE,OUT),0)
            self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.mem.read(OUT,SIZE),bad)
        self.mem.write(OUT,entry(a,17))
        self.assertEqual(self.realloc(HANDLE,0,a,3),a)
        self.assertEqual(self.walk(HANDLE,OUT),0)
        self.assertEqual(self.errors[-1],87)
        self.assertEqual(self.mem.read(OUT,SIZE),entry(a,17))
        self.mem.write(OUT,entry(a,3));self.assertEqual(self.free(HANDLE,0,a),1)
        self.assertEqual(self.walk(HANDLE,OUT),0)
        self.assertEqual(self.errors[-1],87)
        self.assertEqual(self.collect(HANDLE),[entry(b,17)])
        self.assertEqual(self.svc["HeapDestroy"](other),1)
        self.initialize();self.assertEqual(self.walk(other,OUT),0)
        self.assertEqual(self.errors[-1],87)
        new=self.svc["HeapCreate"](0,0,0)
        self.assertEqual(self.collect(new),[])
        self.assertEqual(self.validate(other,0,0),0)

    def test_validate_preserves_last_error_and_rejects_replaced_backing(self):
        a,b=(self.alloc(HANDLE,0,n) for n in (16,0))
        other=self.svc["HeapCreate"](0,0,0);c=self.alloc(other,0,16)
        for address,valid in ((0,1),(a,1),(b,1),(a+1,0),(c,0),(True,0)):
            self.assertEqual(self.validate(HANDLE,0,address),valid)
        for flags in (1,8,16,True,-1,1<<64):
            self.assertEqual(self.validate(HANDLE,flags,a),0)
        self.assertEqual(self.validate(999,0,0),0)
        self.assertEqual(self.errors,[123])
        self.mem.unmap(b,16);self.mem.map(b,16,"rw",b"foreign")
        self.assertEqual(self.validate(HANDLE,0,0),0)
        self.assertEqual(self.validate(HANDLE,0,b),0)
        self.assertEqual(self.validate(HANDLE,0,a),1)
        self.assertEqual(self.validate(other,0,c),1)
        self.assertEqual(self.errors,[123])
        self.initialize()
        self.assertEqual(self.walk(HANDLE,OUT),0)
        self.assertEqual(self.errors[-1],13)
        self.assertEqual(self.mem.read(OUT,SIZE),bytes(8)+b"!"*32)
        self.assertEqual(self.mem.read(b,7),b"foreign")
        self.assertEqual(self.collect(other),[entry(c,16)])

    def test_walk_checks_complete_read_and_write_spans_even_on_exhaustion(self):
        self.mem.map(0x60000000,SIZE-1,"rw")
        self.mem.map(0x60001000,SIZE,"r")
        self.mem.map(0x60002000,SIZE//2,"rw")
        self.mem.map(0x60002000+SIZE//2,SIZE//2,"rw")
        self.mem.map(0x60003000,SIZE,"x")
        self.mem.map(0x60004000,SIZE,"w")
        self.mem.map((1<<64)-SIZE,SIZE,"rw")
        for pointer in (0,-1,True,0x60000000,0x60001000,0x60002000,0x60003000,
                        0x60004000,(1<<64)-SIZE+1,1<<64):
            self.assertEqual(self.walk(HANDLE,pointer),0)
            self.assertEqual(self.errors[-1],87)
        self.assertEqual(self.walk(HANDLE,(1<<64)-SIZE),0)
        self.assertEqual(self.errors[-1],259)
        a=self.alloc(HANDLE,0,8)
        self.assertEqual(self.walk(HANDLE,(1<<64)-SIZE),1)
        self.assertEqual(self.mem.read((1<<64)-SIZE,SIZE),entry(a,8))
        # The guest can keep its own cursor in an ordinary heap allocation.
        b=self.alloc(HANDLE,0,SIZE)
        self.assertEqual(self.collect(HANDLE,b),[entry(a,8),entry(b,SIZE)])

    def test_seeded_live_ledger_sorted_walk(self):
        rng=random.Random(632911)
        heaps=(HANDLE,self.svc["HeapCreate"](0,0,4096),self.svc["HeapCreate"](0,0,4096))
        live={h:{} for h in heaps}
        for tick in range(2048):
            h=rng.choice(heaps);blocks=live[h];op=rng.randrange(3)
            if (op==0 and len(blocks)<16) or not blocks:
                n=rng.randrange(0,100);at=self.alloc(h,0,n)
                self.assertNotEqual(at,0);blocks[at]=n
            elif op==1:
                at=rng.choice(tuple(blocks));self.assertTrue(self.free(h,0,at));del blocks[at]
                self.assertEqual(self.validate(h,0,at),0)
            else:
                at=rng.choice(tuple(blocks));n=rng.randrange(0,100)
                new=self.realloc(h,0,at,n)
                self.assertNotEqual(new,0);del blocks[at];blocks[new]=n
            for each in heaps:
                self.assertEqual(self.validate(each,0,0),1)
                self.assertEqual(self.collect(each),[entry(at,n) for at,n in sorted(live[each].items())])
                for at in live[each]:
                    self.assertEqual(self.validate(each,0,at),1)


def guest():
    names=("GetProcessHeap","HeapAlloc","HeapValidate","HeapValidate","HeapWalk","HeapWalk",
           "SetLastError","GetLastError")
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(i):rel("ff 15",0x2200+8*i)
    def save(i):rel("89 05",0x3180+4*i)
    def heap():emit("48 89 f1")
    call(0);emit("48 89 c6")
    for n in (0,17):
        heap();emit("31 d2 41 b8");code.extend(struct.pack("<I",n));call(1)
    emit("48 89 c3")
    emit("b9 7b 00 00 00");call(6)
    heap();emit("31 d2 45 31 c0");call(2);save(0)
    heap();emit("31 d2 4c 8d 43 01");call(3);save(1)
    call(7);save(2)
    for i,ptr,j in ((4,0x3100,3),(5,0x3100,4),(4,0x3100,5),(5,0x3140,6)):
        heap();rel("48 8d 15",ptr);call(i);save(j)
    call(7);save(7)
    emit("48 83 c4 28 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2100,0,0,0x2300,0x2200)
    struct.pack_into("<IIIII",data,0x454,0,0,0,0,0)
    data[0x700:0x70d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x2340+0x30*i
        struct.pack_into("<Q",data,0x500+i*8,rva)
        struct.pack_into("<Q",data,0x600+i*8,rva)
        raw=b"\0\0"+name.encode()+b"\0";at=0x400+rva-0x2000
        data[at:at+len(raw)]=raw
    return parse_pe(data)


class ProcessHeapWalkGuestTests(unittest.TestCase):
    def test_repeated_heap_walk_and_validation_imports(self):
        image=guest()
        with self.assertRaises(PEExecutionError):create_pe_cpu(image,win32_threads=True)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,win32_threads=True,
                              win32_memory=True,backend=backend)
            try:
                cpu.memory.write(IMAGE_BASE+0x3100,bytes(SIZE))
                cpu.memory.write(IMAGE_BASE+0x3140,bytes(SIZE))
                cpu.run(1000)
                self.assertEqual(struct.unpack("<8I",cpu.memory.read(IMAGE_BASE+0x3180,32)),
                                 (1,0,123,1,1,0,1,259))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100,SIZE),entry(BASE+16,17))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3140,SIZE),entry(BASE,0))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
