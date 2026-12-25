"""One default process heap, independent of VirtualAlloc's reservation arena."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image, IMAGE_BASE
from xpider_emu import codegen
from xpider_emu.heap import HEAP_BASE, GuestHeap, memory_services
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.native import load_library
from xpider_emu.pe_runner import PEB_BASE, PEExecutionError, create_pe_cpu

BASE = 0x7FF902000000
HANDLE = 0x7FF901000000
LIMIT = 16*1024*1024
MAX_BLOCKS = 512
MAX_BLOCK = 4*1024*1024
FAIL_SIZE = (1<<64)-1


def callbacks(mem, errors):
    virtual = GuestHeap(mem)
    svc = memory_services(virtual, set_last_error=errors.append)
    return virtual, {name: callback for (_, name), callback in svc.items()}


class ProcessHeapTests(unittest.TestCase):
    def setUp(self):
        self.mem=Memory()
        self.errors=[42]
        self.virtual,self.svc=callbacks(self.mem,self.errors)

    def test_handle_zero_size_alignment_and_separate_virtual_arena(self):
        get,alloc,size,free=(self.svc[n] for n in
                             ("GetProcessHeap","HeapAlloc","HeapSize","HeapFree"))
        self.assertEqual(get(),HANDLE)
        self.assertEqual(get(999),HANDLE)
        first=alloc(HANDLE,0,0)
        second=alloc(HANDLE,8,17)
        self.assertEqual((first,second),(BASE,BASE+16))
        self.assertEqual((size(HANDLE,0,first),size(HANDLE,0,second)),(0,17))
        self.assertEqual(self.mem.read(first,16),bytes(16))
        self.assertEqual(self.mem.read(second,32),bytes(32))
        va=self.svc["VirtualAlloc"](0,16,0x3000,4)
        self.assertEqual(va,HEAP_BASE)
        self.assertIsNone(self.virtual.query(first))
        self.assertEqual(free(HANDLE,0,va),0)
        self.assertEqual(self.svc["VirtualFree"](second,0,0x8000),0)
        self.assertEqual(size(HANDLE,0,va),FAIL_SIZE)
        self.assertEqual(free(HANDLE,0,first),1)
        self.assertEqual(free(HANDLE,0,second),1)
        self.assertEqual(self.svc["VirtualFree"](va,0,0x8000),1)
        self.assertEqual(self.mem.mapped_size,0)
        self.assertEqual(self.errors,[42,87,87])

    def test_reallocate_moves_or_stays_and_preserves_requested_prefix(self):
        a,r,s,f=(self.svc[n] for n in ("HeapAlloc","HeapReAlloc","HeapSize","HeapFree"))
        p=a(HANDLE,0,5)
        self.mem.write(p,b"HELLO"+b"!"*11)
        self.assertEqual(r(HANDLE,16|8,p,12),p)
        self.assertEqual(self.mem.read(p,16),b"HELLO"+bytes(7)+b"!"*4)
        self.assertEqual(s(HANDLE,0,p),12)
        self.assertEqual(r(HANDLE,16,p,3),p)
        self.assertEqual(s(HANDLE,0,p),3)
        self.assertEqual(r(HANDLE,0,p,5),p)
        self.assertEqual(self.mem.read(p,5),b"HEL"+bytes(2))
        guard=a(HANDLE,8,16)
        self.mem.write(guard,b"guard")
        self.assertEqual(r(HANDLE,16,p,17),0)
        self.assertEqual(s(HANDLE,0,p),5)
        moved=r(HANDLE,8,p,33)
        self.assertEqual(moved,BASE+32)
        self.assertEqual(self.mem.read(moved,48),b"HEL"+bytes(45))
        with self.assertRaises(MemoryFault): self.mem.read(p,1)
        self.assertEqual(s(HANDLE,0,moved),33)
        self.assertEqual(self.mem.read(guard,5),b"guard")
        self.assertEqual(s(HANDLE,0,p),FAIL_SIZE)
        self.assertEqual(f(HANDLE,0,moved),1)
        self.assertEqual(f(HANDLE,0,guard),1)
        self.assertEqual(a(HANDLE,0,5),p)
        self.assertEqual(self.mem.read(p,16),bytes(16))
        self.assertEqual(self.errors,[42])

    def test_invalid_args_and_last_error_contract(self):
        a,r,s,f=(self.svc[n] for n in ("HeapAlloc","HeapReAlloc","HeapSize","HeapFree"))
        p=a(HANDLE,8+(1<<32),9)
        self.mem.write(p,b"contents!")
        for args in ((0,0,1),(HANDLE,1,1),(HANDLE,4,1),(HANDLE,16,1),
                     (HANDLE,True,1),(HANDLE,0,-1),(HANDLE,0,MAX_BLOCK+1),
                     (HANDLE,0,1<<64),(HANDLE,0,True)):
            self.assertEqual(a(*args),0)
        for args in ((0,0,p,16),(HANDLE,4,p,1),(HANDLE,0,p+1,1),
                     (HANDLE,0,0,1),(HANDLE,0,p,-1),(HANDLE,0,p,MAX_BLOCK+1),
                     (HANDLE,0,p,False),(HANDLE,0,p,1<<64)):
            self.assertEqual(r(*args),0)
        for args in ((0,0,p),(HANDLE,8,p),(HANDLE,0,p+1),(HANDLE,0,0)):
            self.assertEqual(s(*args),FAIL_SIZE)
        self.assertEqual(self.errors,[42])
        self.assertEqual(self.mem.read(p,9),b"contents!")
        for args in ((0,0,p),(HANDLE,8,p),(HANDLE,0,p+1),(HANDLE,0,0)):
            self.assertEqual(f(*args),0)
            self.assertEqual(self.errors[-1],87)
        self.assertEqual(f(HANDLE,1<<32,p),1)
        self.assertEqual(f(HANDLE,0,p),0)
        self.assertEqual(s(HANDLE,0,p),FAIL_SIZE)

    def test_seeded_first_fit_and_requested_size_ledger(self):
        rng=random.Random(74187)
        a,r,s,f=(self.svc[n] for n in ("HeapAlloc","HeapReAlloc","HeapSize","HeapFree"))
        # Independent occupied intervals, including a foreign unaligned map.
        other=(BASE+23,BASE+50)
        self.mem.map(other[0],other[1]-other[0],"r",b"foreign")
        live={}
        def first_fit(cap):
            at=BASE
            for lo,hi in sorted([other]+[(p,p+v[1]) for p,v in live.items()]):
                if at+cap<=lo: break
                if at<hi: at=(hi+15)//16*16
            return at
        for step in range(768):
            action=rng.randrange(3) if live else 0
            if action==0:
                n=rng.randrange(97)
                cap=max(16,(n+15)//16*16)
                p=a(HANDLE,8,n)
                self.assertEqual(p,first_fit(cap))
                self.assertEqual(self.mem.read(p,cap),bytes(cap))
                data=rng.randbytes(n)
                self.mem.write(p,data)
                live[p]=(n,cap,data)
            else:
                p=rng.choice(tuple(live))
                old,cap,data=live[p]
                if action==1:
                    self.assertEqual(f(HANDLE,0,p),1)
                    del live[p]
                    with self.assertRaises(MemoryFault): self.mem.read(p,1)
                else:
                    n=rng.randrange(129)
                    inplace=bool(rng.getrandbits(1))
                    if n>cap and inplace:
                        self.assertEqual(r(HANDLE,16,p,n),0)
                        self.assertEqual(self.mem.read(p,old),data)
                        continue
                    target=p if n<=cap else first_fit((n+15)//16*16)
                    result=r(HANDLE,8|(16 if inplace else 0),p,n)
                    self.assertEqual(result,target)
                    kept=data[:n]+bytes(max(0,n-old))
                    self.assertEqual(self.mem.read(result,n),kept)
                    del live[p]
                    live[result]=(n,cap if result==p else (n+15)//16*16,kept)
            for p,(n,cap,data) in live.items():
                self.assertEqual(s(HANDLE,0,p),n)
                self.assertEqual(self.mem.read(p,n),data)
            self.assertEqual(self.mem.mapped_size,27+sum(v[1] for v in live.values()))
            self.assertEqual(self.mem.read(other[0],7),b"foreign")

    def test_quotas_and_failed_move_leave_old_bytes(self):
        mem=Memory(max_region_size=64,max_total_size=64)
        _,svc=callbacks(mem,[])
        a,r,s,f=(svc[n] for n in ("HeapAlloc","HeapReAlloc","HeapSize","HeapFree"))
        p=a(HANDLE,0,17)
        mem.write(p,b"still here")
        self.assertEqual(r(HANDLE,8,p,33),0)  # old + new exceed quota
        self.assertEqual(s(HANDLE,0,p),17)
        self.assertEqual(mem.read(p,10),b"still here")
        self.assertEqual(mem.mapped_size,32)
        self.assertEqual(f(HANDLE,0,p),1)
        self.assertEqual(a(HANDLE,0,33),BASE)
        a=self.svc["HeapAlloc"]
        blocks=[a(HANDLE,0,0) for _ in range(MAX_BLOCKS)]
        self.assertEqual(blocks,[BASE+16*i for i in range(MAX_BLOCKS)])
        self.assertEqual(a(HANDLE,0,1),0)
        self.assertEqual(self.svc["HeapFree"](HANDLE,0,blocks[0]),1)
        self.assertEqual(a(HANDLE,8,1),BASE)
        full_mem=Memory()
        _,full=callbacks(full_mem,[])
        bases=[full["HeapAlloc"](HANDLE,0,MAX_BLOCK) for _ in range(LIMIT//MAX_BLOCK)]
        self.assertEqual(bases,[BASE+i*MAX_BLOCK for i in range(LIMIT//MAX_BLOCK)])
        self.assertEqual(full_mem.mapped_size,LIMIT)
        self.assertEqual(full["HeapAlloc"](HANDLE,0,1),0)
        self.assertEqual(full["HeapFree"](HANDLE,0,bases[-1]),1)
        self.assertEqual(full["HeapAlloc"](HANDLE,8,MAX_BLOCK),bases[-1])

    def test_stale_and_foreign_mapping_never_reclassified(self):
        a,r,s,f=(self.svc[n] for n in ("HeapAlloc","HeapReAlloc","HeapSize","HeapFree"))
        p=a(HANDLE,0,16)
        self.mem.unmap(p,16)
        self.assertEqual(s(HANDLE,0,p),FAIL_SIZE)
        self.assertEqual(r(HANDLE,0,p,17),0)
        self.assertEqual(a(HANDLE,0,16),p+16)
        self.mem.map(p,16,"rw",b"foreign")
        self.assertEqual(s(HANDLE,0,p),FAIL_SIZE)
        self.assertEqual(f(HANDLE,0,p),0)
        self.assertEqual(r(HANDLE,0,p,32),0)
        self.assertEqual(self.mem.read(p,7),b"foreign")

    def test_distinct_processes_keep_independent_bytes_and_opaque_handle(self):
        mem=Memory()
        _,svc=callbacks(mem,[])
        first=self.svc["HeapAlloc"](HANDLE,0,7)
        second=svc["HeapAlloc"](HANDLE,0,7)
        self.assertEqual(first,second)
        self.mem.write(first,b"private")
        self.assertEqual(mem.read(second,7),bytes(7))
        self.assertEqual(svc["GetProcessHeap"](),HANDLE)
        self.assertEqual(self.svc["HeapFree"](HANDLE,0,first),1)
        self.assertEqual(svc["HeapSize"](HANDLE,0,second),7)


def guest_image():
    names=("GetProcessHeap","HeapAlloc","HeapReAlloc","HeapSize","HeapFree","GetProcessHeapAgain")
    iat={name:0x20d0+i*8 for i,name in enumerate(names)}
    code=bytearray()
    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s)
        code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(name): rel("ff 15",iat[name])
    def save(off): rel("48 89 05",0x3000+off)
    emit("48 83 ec 28")
    call("GetProcessHeap")
    emit("48 89 c3")  # rbx holds process heap
    save(0)
    emit("65 48 8b 04 25 60 00 00 00 48 8b 40 30") # GS -> PEB -> ProcessHeap
    save(8)
    emit("48 89 d9 ba 08 00 00 00 41 b8 07 00 00 00")
    call("HeapAlloc")
    emit("48 89 c6 c7 06 78 56 34 12")
    save(16)
    emit("48 89 d9 ba 08 00 00 00 49 89 f0 41 b9 21 00 00 00")
    call("HeapReAlloc")
    emit("48 89 c7")
    save(24)
    emit("48 8b 07")
    save(32)
    emit("48 89 d9 31 d2 49 89 f8")
    call("HeapSize")
    save(40)
    emit("48 89 d9 31 d2 49 89 f8")
    call("HeapFree")
    save(48)
    call("GetProcessHeapAgain")
    save(56)
    emit("48 83 c4 28 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2120,0x20d0)
    data[0x520:0x52d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x2140+0x40*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4d0+i*8,rva)
        raw=b"\0\0"+name.removesuffix("Again").encode()+b"\0"
        at=0x400+rva-0x2000
        data[at:at+len(raw)]=raw
    return parse_pe(data)


class ProcessHeapGuestTests(unittest.TestCase):
    def test_opt_in_and_actual_call_abi_on_all_backends(self):
        image=guest_image()
        with self.assertRaisesRegex(PEExecutionError,"unresolved import"):
            create_pe_cpu(image)
        plain=create_pe_cpu(parse_pe(build_image(directory=(0,0))))
        self.assertEqual(plain.memory.read(PEB_BASE+0x30,8),bytes(8))
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            cpu=create_pe_cpu(image,return_from_entry=True,win32_memory=True,backend=backend)
            try:
                cpu.run(1000)
                self.assertEqual(struct.unpack("<8Q",cpu.memory.read(IMAGE_BASE+0x3000,64)),
                                 (HANDLE,HANDLE,BASE,BASE+16,0x12345678,33,1,HANDLE))
                with self.assertRaises(MemoryFault): cpu.memory.read(BASE,1)
                with self.assertRaises(MemoryFault): cpu.memory.read(BASE+16,1)
                self.assertEqual(cpu.heap.live_regions,())
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()


if __name__=="__main__":
    unittest.main()
