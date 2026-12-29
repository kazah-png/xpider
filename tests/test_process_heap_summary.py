"""Descriptive heap queries over owned guest allocation records only."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_process_heap import callbacks, HANDLE, BASE, LIMIT
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image, IMAGE_BASE
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

OUT=0x51000000
LENGTH=OUT+80
SIZE=40
HIGH=0xfacebeef00000000
MAX=(1<<64)-1


def expected(logical,backing,limit):
    return struct.pack("<I4x4Q",40,logical,backing,backing,limit)


class HeapSummaryTests(unittest.TestCase):
    def setUp(self):
        self.mem=Memory();self.mem.map(OUT,256,"rw",b"!"*256)
        self.errors=[123]
        self.virtual,self.svc=callbacks(self.mem,self.errors)
        self.query=self.svc["HeapQueryInformation"];self.summary=self.svc["HeapSummary"]

    def read_summary(self,handle,pointer=OUT):
        self.mem.write(pointer,struct.pack("<I",SIZE)+b"!"*36)
        self.assertEqual(self.summary(handle,HIGH,pointer),1)
        return self.mem.read(pointer,SIZE)

    def test_exact_owned_bytes_shrink_growth_and_independent_caps(self):
        other=self.svc["HeapCreate"](0,0,4097)
        self.assertEqual(self.read_summary(HANDLE),expected(0,0,LIMIT))
        self.assertEqual(self.read_summary(other),expected(0,0,8192))
        a=self.svc["HeapAlloc"](HANDLE,0,0)
        b=self.svc["HeapAlloc"](HANDLE,0,17)
        c=self.svc["HeapAlloc"](other,0,3)
        virtual=self.svc["VirtualAlloc"](0,4096,0x3000,4)
        local=self.svc["LocalAlloc"](0,20)
        global_=self.svc["GlobalAlloc"](0,24)
        self.assertTrue(all((a,b,c,virtual,local,global_)))
        self.mem.map(BASE+0x1000,64,"rw",b"foreign")
        self.assertEqual(self.read_summary(HANDLE),expected(17,48,LIMIT))
        self.assertEqual(self.read_summary(other),expected(3,16,8192))
        self.assertEqual(self.svc["HeapReAlloc"](HANDLE,0,b,3),b)
        self.assertEqual(self.read_summary(HANDLE),expected(3,48,LIMIT))
        grown=self.svc["HeapReAlloc"](HANDLE,0,b,49)
        self.assertNotEqual(grown,0)
        self.assertEqual(self.read_summary(HANDLE),expected(49,80,LIMIT))
        self.assertEqual(self.svc["HeapFree"](HANDLE,0,a),1)
        self.assertEqual(self.read_summary(HANDLE),expected(49,64,LIMIT))
        self.assertEqual(self.errors,[123])
        self.assertEqual(self.mem.read(BASE+0x1000,7),b"foreign")

    def test_compatibility_length_probes_and_independent_heap_lifetimes(self):
        other=self.svc["HeapCreate"](0,0,4096)
        for h in (HANDLE,other):
            for cap in range(4):
                self.mem.write(OUT,b"!"*96)
                self.assertEqual(self.query(h,HIGH,0,cap,LENGTH),0)
                self.assertEqual(self.errors[-1],122)
                self.assertEqual(self.mem.read(OUT,80),b"!"*80)
                self.assertEqual(self.mem.read(LENGTH,8),struct.pack("<Q",4))
            before=len(self.errors)
            self.assertEqual(self.query(h,0,OUT+1,4,0),1)
            self.assertEqual(self.query(h,0,OUT+1,(1<<32)+4,LENGTH),1)
            self.assertEqual(self.mem.read(OUT,6),b"!"+bytes(4)+b"!")
            self.assertEqual(self.mem.read(LENGTH,8),struct.pack("<Q",4))
            self.assertEqual(len(self.errors),before)
        self.assertEqual(self.svc["HeapDestroy"](other),1)
        self.assertEqual(self.query(other,0,OUT,4,LENGTH),0)
        self.assertEqual(self.errors[-1],6)
        self.assertEqual(self.summary(other,0,OUT),0)
        self.assertEqual(self.errors[-1],6)

    def test_summary_checked_complete_output_and_invalid_size(self):
        self.mem.map(0x60000000,39,"rw",struct.pack("<I",SIZE))
        self.mem.map(0x60001000,40,"r",struct.pack("<I",SIZE))
        self.mem.map(0x60002000,20,"rw",struct.pack("<I",SIZE))
        self.mem.map(0x60002014,20,"rw")
        self.mem.map(0x60003000,40,"w")
        self.mem.map((1<<64)-SIZE,SIZE,"rw")
        for pointer in (0,-1,True,0x60000000,0x60001000,0x60002000,
                        0x60003000,MAX-SIZE+2,MAX+1):
            self.assertEqual(self.summary(HANDLE,0,pointer),0)
            self.assertEqual(self.errors[-1],87)
        for size in (0,4,39,41,MAX&0xffffffff):
            raw=struct.pack("<I",size)+b"!"*36;self.mem.write(OUT,raw)
            self.assertEqual(self.summary(HANDLE,0,OUT),0)
            self.assertEqual(self.mem.read(OUT,SIZE),raw)
        self.assertEqual(self.read_summary(HANDLE,MAX-SIZE+1),expected(0,0,LIMIT))
        before=self.mem.read(OUT,96)
        for flags in (1,True,-1,MAX+1):
            self.assertEqual(self.summary(HANDLE,flags,OUT),0)
        self.assertEqual(self.mem.read(OUT,96),before)

    def test_compatibility_outputs_disjoint_and_short_no_partial_write(self):
        self.mem.map(0x60000000,3,"rw",b"!!!")
        self.mem.map(0x60000003,1,"rw",b"!")
        self.mem.map(0x61000000,7,"rw",b"!"*7)
        self.mem.map(0x61000007,1,"rw",b"!")
        self.mem.map(0x62000000,8,"r")
        self.mem.map(MAX-7,8,"rw")
        for output,length in ((0,LENGTH),(True,LENGTH),(0x60000000,LENGTH),
                              (OUT,OUT),(OUT,OUT+2),(OUT,OUT-4),
                              (OUT,0x61000000),(OUT,0x62000000),(OUT,MAX-6)):
            self.mem.write(OUT,b"!"*96)
            self.assertEqual(self.query(HANDLE,0,output,4,length),0)
            self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.mem.read(OUT,96),b"!"*96)
        for cls in (1,2,-1,True,MAX+1):
            self.assertEqual(self.query(HANDLE,cls,OUT,4,0),0)
        for capacity in (-1,True,MAX+1):
            self.assertEqual(self.query(HANDLE,0,OUT,capacity,LENGTH),0)
        self.assertEqual(self.query(HANDLE,0,OUT,2,OUT),0)
        self.assertEqual(self.errors[-1],87)
        self.assertEqual(self.query(HANDLE,0,0,0,MAX-7),0)
        self.assertEqual(self.errors[-1],122)
        self.assertEqual(self.mem.read(MAX-7,8),struct.pack("<Q",4))
        self.assertEqual(self.query(HANDLE,0,OUT,4,MAX-7),1)

    def test_seeded_allocation_ledger_and_replaced_backing_rejected(self):
        rng=random.Random(0xA110C)
        heaps=(HANDLE,self.svc["HeapCreate"](0,0,4096),self.svc["HeapCreate"](0,0,8192))
        live={h:{} for h in heaps}
        for tick in range(2048):
            h=rng.choice(heaps);items=live[h];op=rng.randrange(3)
            n=rng.randrange(0,100)
            padded=max(16,(n+15)//16*16)
            if (op==0 and len(items)<16) or not items:
                addr=self.svc["HeapAlloc"](h,0,n);self.assertNotEqual(addr,0)
                items[addr]=(n,padded)
            elif op==1:
                addr=rng.choice(tuple(items));self.assertTrue(self.svc["HeapFree"](h,0,addr));del items[addr]
            else:
                addr=rng.choice(tuple(items));old=items.pop(addr)
                new=self.svc["HeapReAlloc"](h,0,addr,n);self.assertNotEqual(new,0)
                items[new]=(n,old[1] if new==addr else padded)
            for each,limit in zip(heaps,(LIMIT,4096,8192)):
                values=live[each].values()
                self.assertEqual(self.read_summary(each),expected(sum(x for x,_ in values),
                                                                 sum(y for _,y in values),limit))
        p=self.svc["HeapAlloc"](HANDLE,0,17)
        self.mem.unmap(p,32);self.mem.map(p,32,"rw",b"foreign")
        self.mem.write(OUT,struct.pack("<I",SIZE)+b"!"*36);before=self.mem.read(OUT,SIZE)
        self.assertEqual(self.summary(HANDLE,0,OUT),0)
        self.assertEqual(self.errors[-1],13)
        self.assertEqual(self.mem.read(OUT,SIZE),before)
        self.assertEqual(self.mem.read(p,7),b"foreign")

    def test_guest_fifth_argument_and_repeated_summary_calls(self):
        image=guest()
        with self.assertRaises(PEExecutionError):create_pe_cpu(image,win32_threads=True)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,win32_threads=True,win32_memory=True,backend=backend)
            try:
                cpu.memory.write(IMAGE_BASE+0x3100,struct.pack("<I",SIZE)+bytes(36))
                cpu.memory.write(IMAGE_BASE+0x3140,struct.pack("<I",SIZE)+bytes(36))
                cpu.run(1000)
                base=IMAGE_BASE
                self.assertEqual(struct.unpack("<6I",cpu.memory.read(base+0x3180,24)),(0,122,1,1,1,123))
                self.assertEqual(cpu.memory.read(base+0x3100,SIZE),expected(0,0,LIMIT))
                self.assertEqual(cpu.memory.read(base+0x3140,SIZE),expected(17,32,LIMIT))
                self.assertEqual(cpu.memory.read(base+0x31a0,8),struct.pack("<Q",4))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()


def guest():
    names=("GetProcessHeap","HeapQueryInformation","HeapSummary","HeapAlloc","SetLastError","GetLastError")
    code=bytearray.fromhex("48 83 ec 38")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(i):rel("ff 15",0x2200+8*i)
    def save(i):rel("89 05",0x3180+4*i)
    call(0);emit("48 89 c6")
    def query(cap):
        emit("48 89 f1 31 d2")
        rel("4c 8d 05",0x3198)
        emit("41 b9");code.extend(struct.pack("<I",cap))
        rel("48 8d 05",0x31a0);emit("48 89 44 24 20");call(1)
    def summary(target):
        emit("48 89 f1 31 d2");rel("4c 8d 05",target);call(2)
    query(0);save(0);call(5);save(1)
    emit("b9 7b 00 00 00");call(4)
    query(4);save(2)
    summary(0x3100);save(3)
    emit("48 89 f1 31 d2 41 b8 11 00 00 00");call(3)
    summary(0x3140);save(4);call(5);save(5)
    emit("48 83 c4 38 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2100,0,0,0x2300,0x2200)
    data[0x700:0x70d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x2340+0x30*i
        struct.pack_into("<Q",data,0x500+i*8,rva)
        struct.pack_into("<Q",data,0x600+i*8,rva)
        raw=b"\0\0"+name.encode()+b"\0";at=0x400+rva-0x2000
        data[at:at+len(raw)]=raw
    return parse_pe(data)
