"""Fixed local-memory ownership and Win64 import ABI."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_sse41_extrema import backends
from xpider_emu.heap import GuestHeap, memory_services, memory_service_placeholders
from xpider_emu.local_memory import LOCAL_MEMORY_BASE as BASE, LOCAL_MEMORY_SYMBOLS
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu

MAX = 4*1024*1024
H = 0x7ff901000000


def services(memory, errors):
    return {name: callback for (_,name),callback in
            memory_services(GuestHeap(memory),set_last_error=errors.append).items()}


class LocalMemoryTests(unittest.TestCase):
    def setUp(self):
        self.mem=Memory()
        self.errors=[123]
        self.s=services(self.mem,self.errors)

    def test_fixed_handles_size_lock_flags_free_and_noop_null(self):
        s=self.s
        for n in (0,1,7,16,17):
            p=s["LocalAlloc"](0x100000040,n)
            self.assertEqual(p,BASE)
            extent=max(1,n)
            self.assertEqual(s["LocalSize"](p),extent)
            self.assertEqual(self.mem.read(p,extent),bytes(extent))
            self.assertEqual(s["LocalHandle"](p),p)
            for _ in range(4):
                self.assertEqual(s["LocalLock"](p),p)
                self.assertEqual(s["LocalFlags"](p),0)
            self.assertEqual(s["LocalUnlock"](p),0)
            self.assertEqual(self.errors[-1],158)
            self.assertEqual(s["LocalFree"](p),0)
            with self.assertRaises(MemoryFault):
                self.mem.read(p,1)
            self.assertEqual(s["LocalFree"](0),0)
            self.assertEqual(self.errors[-1],158)
        self.assertEqual(self.errors,[123]+[158]*5)

    def test_realloc_in_place_move_preservation_and_zero_growth(self):
        s=self.s
        p=s["LocalAlloc"](0,5)
        self.mem.write(p,b"HELLO"+b"!"*11)
        self.assertEqual(s["LocalReAlloc"](p,12,0x40),p)
        self.assertEqual(self.mem.read(p,12),b"HELLO"+bytes(7))
        self.assertEqual(s["LocalReAlloc"](p,3,0),p)
        self.assertEqual(s["LocalReAlloc"](p,5,0),p)
        self.assertEqual(self.mem.read(p,5),b"HEL"+bytes(2))
        guard=s["LocalAlloc"](0,16)
        self.mem.write(guard,b"guard")
        self.assertEqual(s["LocalReAlloc"](p,33,0x40),0)
        self.assertEqual(self.errors[-1],8)
        self.assertEqual(s["LocalSize"](p),5)
        q=s["LocalReAlloc"](p,33,0x100000042)
        self.assertEqual(q,BASE+32)
        self.assertEqual(self.mem.read(q,33),b"HEL"+bytes(30))
        self.assertEqual(self.mem.read(guard,5),b"guard")
        self.assertEqual(s["LocalReAlloc"](q,0,2),q)
        self.assertEqual(s["LocalSize"](q),1)
        self.assertEqual(self.mem.read(q,1),b"H")
        with self.assertRaises(MemoryFault):
            self.mem.read(p,1)
        self.assertEqual(s["LocalFree"](q),0)
        self.assertEqual(s["LocalFree"](guard),0)
        self.assertEqual(self.errors,[123,8])

    def test_invalid_args_return_contract_and_separate_ownership(self):
        s=self.s
        p=s["LocalAlloc"](0,8)
        self.mem.write(p,b"contents")
        foreign=s["HeapAlloc"](H,0,16)
        va=s["VirtualAlloc"](0,16,0x3000,4)
        private=s["HeapCreate"](0,0,0)
        other=s["HeapAlloc"](private,0,16)
        for flags in (2,0x42,0x80,0x10,0x8000,True,-1,1<<64):
            self.assertEqual(s["LocalAlloc"](flags,8),0)
            self.assertEqual(self.errors[-1],87)
        for size in (True,-1,1<<64):
            self.assertEqual(s["LocalAlloc"](0,size),0)
            self.assertEqual(self.errors[-1],87)
            self.assertEqual(s["LocalReAlloc"](p,size,2),0)
            self.assertEqual(self.errors[-1],87)
        self.assertEqual(s["LocalAlloc"](0,MAX+1),0)
        self.assertEqual(self.errors[-1],8)
        self.assertEqual(s["LocalReAlloc"](p,MAX+1,2),0)
        self.assertEqual(self.errors[-1],8)
        self.assertEqual(s["LocalReAlloc"](p,1,0x80),0)
        self.assertEqual(self.errors[-1],87)
        for bad in (p+1,p+16,foreign,va,other,1<<40):
            for name in ("LocalSize","LocalHandle","LocalLock","LocalUnlock"):
                self.assertEqual(s[name](bad),0)
                self.assertEqual(self.errors[-1],6)
            self.assertEqual(s["LocalFlags"](bad),0x8000)
            self.assertEqual(self.errors[-1],6)
            self.assertEqual(s["LocalReAlloc"](bad,16,2),0)
            self.assertEqual(self.errors[-1],6)
            self.assertEqual(s["LocalFree"](bad),bad)
            self.assertEqual(self.errors[-1],6)
        self.assertEqual(s["HeapFree"](H,0,p),0)
        self.assertEqual(s["HeapFree"](private,0,p),0)
        self.assertEqual(s["VirtualFree"](p,0,0x8000),0)
        self.assertEqual(self.mem.read(p,8),b"contents")
        self.assertEqual(s["GetProcessHeaps"](0,0),2)
        self.assertEqual(s["LocalFree"](p),0)

    def test_seeded_allocation_ledger(self):
        rng=random.Random(0x10CA1)
        s=self.s
        foreign=(BASE+23,BASE+50)
        self.mem.map(foreign[0],27,"r",b"foreign")
        live={}
        def first_fit(cap):
            at=BASE
            for lo,hi in sorted([foreign]+[(p,p+v[1]) for p,v in live.items()]):
                if at+cap<=lo:break
                if at<hi:at=(hi+15)//16*16
            return at
        for step in range(1024):
            action=rng.randrange(3) if live else 0
            if action==0:
                n=rng.randrange(100)
                extent=max(n,1)
                cap=(extent+15)//16*16
                p=s["LocalAlloc"](rng.choice((0,0x40)),n)
                self.assertEqual(p,first_fit(cap))
                self.assertEqual(self.mem.read(p,extent),bytes(extent))
                content=rng.randbytes(extent)
                self.mem.write(p,content)
                live[p]=(extent,cap,content)
            else:
                p=rng.choice(tuple(live))
                old,cap,content=live[p]
                if action==1:
                    self.assertEqual(s["LocalFree"](p),0)
                    del live[p]
                else:
                    n=rng.randrange(130)
                    extent=max(n,1)
                    allow=bool(rng.getrandbits(1))
                    moved=extent>cap
                    result=s["LocalReAlloc"](p,n,2 if allow else 0)
                    if moved and not allow:
                        self.assertEqual(result,0)
                        self.assertEqual(self.errors[-1],8)
                    else:
                        target=first_fit((extent+15)//16*16) if moved else p
                        self.assertEqual(result,target)
                        kept=content[:extent]+bytes(max(0,extent-old))
                        del live[p]
                        live[result]=(extent,(extent+15)//16*16 if moved else cap,kept)
            for p,(extent,cap,content) in live.items():
                self.assertEqual(s["LocalSize"](p),extent)
                self.assertEqual(self.mem.read(p,extent),content)
            self.assertEqual(self.mem.mapped_size,27+sum(v[1] for v in live.values()))
            self.assertEqual(self.mem.read(foreign[0],7),b"foreign")

    def test_quota_and_stale_mapping_failures_are_non_destructive(self):
        mem=Memory(max_region_size=64,max_total_size=64)
        errors=[];s=services(mem,errors)
        p=s["LocalAlloc"](0,17)
        mem.write(p,b"still here")
        self.assertEqual(s["LocalReAlloc"](p,33,2),0)
        self.assertEqual(errors[-1],8)
        self.assertEqual(mem.read(p,10),b"still here")
        self.assertEqual(s["LocalSize"](p),17)
        mem.unmap(p,32);mem.map(p,32,"rw",b"foreign")
        self.assertEqual(s["LocalFree"](p),p)
        self.assertEqual(errors[-1],6)
        self.assertEqual(s["LocalSize"](p),0)
        self.assertEqual(mem.read(p,7),b"foreign")
        s=self.s
        blocks=[s["LocalAlloc"](0,1) for _ in range(512)]
        self.assertEqual(blocks,[BASE+16*i for i in range(512)])
        self.assertEqual(s["LocalAlloc"](0,1),0)
        self.assertEqual(self.errors[-1],8)
        self.assertEqual(s["LocalFree"](blocks[-1]),0)
        self.assertEqual(s["LocalAlloc"](0,1),blocks[-1])

    def test_preflight_names_and_process_isolation(self):
        placeholders=memory_service_placeholders()
        self.assertTrue(all(("kernel32.dll",n) in placeholders for n in LOCAL_MEMORY_SYMBOLS))
        a=self.s["LocalAlloc"](0,16)
        mem=Memory();s=services(mem,[])
        b=s["LocalAlloc"](0,16)
        self.assertEqual(a,b)
        self.mem.write(a,b"separate")
        self.assertEqual(mem.read(b,8),bytes(8))
        self.assertEqual(self.s["LocalFree"](a),0)
        self.assertEqual(s["LocalSize"](b),16)


def guest():
    names=("LocalAlloc","LocalReAlloc","LocalSize","LocalLock","LocalFlags",
           "LocalHandle","LocalUnlock","LocalFree","GetLastError")
    iat={name:0x2100+i*8 for i,name in enumerate(names)}
    code=bytearray()
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(name):rel("ff 15",iat[name])
    def save(off):rel("48 89 05",0x3000+off)
    emit("48 83 ec 28 b9 40 00 00 00 ba 07 00 00 00")
    call("LocalAlloc");save(0)
    emit("48 89 c3 c7 03 78 56 34 12")
    emit("48 89 d9 ba 21 00 00 00 41 b8 42 00 00 00")
    call("LocalReAlloc");save(8);emit("48 89 c3 48 8b 03");save(16)
    for name,off in (("LocalSize",24),("LocalLock",32),("LocalFlags",40),
                     ("LocalHandle",48),("LocalUnlock",56)):
        emit("48 89 d9");call(name);save(off)
    call("GetLastError");save(64)
    emit("48 89 d9");call("LocalFree");save(72)
    emit("48 83 c4 28 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2180,0x2100)
    data[0x580:0x58d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x21c0+0x30*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x500+i*8,rva)
        raw=b"\0\0"+name.encode()+b"\0"
        at=0x400+rva-0x2000
        data[at:at+len(raw)]=raw
    return parse_pe(data)


class LocalMemoryGuestTests(unittest.TestCase):
    def test_actual_guest_calls_and_last_error_on_all_backends(self):
        image=guest()
        with self.assertRaisesRegex(PEExecutionError,"unresolved import"):
            create_pe_cpu(image,win32_threads=True)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,win32_threads=True,
                              win32_memory=True,backend=backend)
            try:
                cpu.run(1000)
                q=BASE+16
                self.assertEqual(struct.unpack("<10Q",cpu.memory.read(IMAGE_BASE+0x3000,80)),
                                 (BASE,q,0x12345678,33,q,0,q,0,158,0))
                self.assertIsNone(cpu.local_memory.size(q))
                self.assertIsNone(cpu.local_memory.size(BASE))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
