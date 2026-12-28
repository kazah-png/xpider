"""Fixed and movable Win64 global memory, with independent object identities."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_local_memory import services
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_sse41_extrema import backends
from xpider_emu.global_memory import (GLOBAL_MEMORY_BASE as BASE, GLOBAL_HANDLE_BASE as HANDLE,
                                     GLOBAL_MEMORY_SYMBOLS)
from xpider_emu.heap import memory_service_placeholders
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu


class GlobalMemoryTests(unittest.TestCase):
    def setUp(self):
        self.mem=Memory()
        self.errors=[123]
        self.s=services(self.mem,self.errors)

    def test_fixed_objects_and_global_unlock_convention(self):
        s=self.s
        for n in (0,1,7,16,17):
            p=s["GlobalAlloc"](0x100000040,n)
            self.assertEqual(p,BASE)
            extent=max(1,n)
            self.assertEqual(s["GlobalSize"](p),extent)
            self.assertEqual(self.mem.read(p,extent),bytes(extent))
            self.assertEqual(s["GlobalHandle"](p),p)
            for _ in range(4):
                self.assertEqual(s["GlobalLock"](p),p)
                self.assertEqual(s["GlobalUnlock"](p),1)
                self.assertEqual(s["GlobalFlags"](p),0)
            self.assertEqual(s["GlobalFree"](p),0)
            with self.assertRaises(MemoryFault):self.mem.read(p,1)
        p=s["GlobalAlloc"](0,8)
        self.mem.write(p,b"original")
        self.assertEqual(s["GlobalReAlloc"](p,15,0),p)
        self.assertEqual(self.mem.read(p,15),b"original"+bytes(7))
        self.assertEqual(s["GlobalReAlloc"](p,33,0),0)
        self.assertEqual(self.errors[-1],8)
        q=s["GlobalReAlloc"](p,33,2)
        self.assertEqual(q,BASE+16)
        self.assertEqual(self.mem.read(q,33),b"original"+bytes(25))
        self.assertEqual(s["GlobalFlags"](q),0)
        self.assertEqual(s["GlobalSize"](p),0)
        self.assertEqual(self.errors[-1],6)
        self.assertEqual(s["GlobalFree"](q),0)

    def test_movable_lock_count_move_discard_and_restore(self):
        s=self.s
        h=s["GlobalAlloc"](0x42,5)
        self.assertEqual(h,HANDLE)
        with self.assertRaises(MemoryFault):self.mem.read(h,1)
        p=s["GlobalLock"](h)
        self.assertEqual(p,BASE)
        self.mem.write(p,b"HELLO")
        self.assertEqual(s["GlobalLock"](h),p)
        self.assertEqual(s["GlobalFlags"](h),2)
        self.assertEqual(s["GlobalHandle"](p),h)
        self.assertEqual(s["GlobalSize"](p),0)
        self.assertEqual(self.errors[-1],6)
        self.assertEqual(s["GlobalReAlloc"](h,33,0),0)
        self.assertEqual(self.errors[-1],8)
        self.assertEqual(s["GlobalReAlloc"](h,12,0),h)
        self.assertEqual(self.mem.read(p,12),b"HELLO"+bytes(7))
        self.assertEqual(s["GlobalReAlloc"](h,0,2),0)
        self.assertEqual(self.errors[-1],212)
        self.assertEqual(s["GlobalUnlock"](h),1)
        self.assertEqual(s["GlobalFlags"](h),1)
        self.assertEqual(s["GlobalUnlock"](h),0)
        self.assertEqual(self.errors[-1],0)
        self.assertEqual(s["GlobalUnlock"](h),0)
        self.assertEqual(self.errors[-1],158)
        self.assertEqual(s["GlobalReAlloc"](h,33,0),h)
        q=s["GlobalLock"](h)
        self.assertEqual(q,BASE+16)
        self.assertEqual(self.mem.read(q,33),b"HELLO"+bytes(28))
        self.assertEqual(s["GlobalHandle"](p),0)
        self.assertEqual(s["GlobalHandle"](q),h)
        # Explicit MOVEABLE permits relocation despite a retained lock.
        self.assertEqual(s["GlobalReAlloc"](h,65,2),h)
        r=s["GlobalLock"](h)
        self.assertNotEqual(r,q)
        self.assertEqual(s["GlobalFlags"](h),2)
        self.assertEqual(self.mem.read(r,65),b"HELLO"+bytes(60))
        self.assertEqual(s["GlobalUnlock"](h),1)
        self.assertEqual(s["GlobalUnlock"](h),0)
        self.assertEqual(s["GlobalReAlloc"](h,0,2),h)
        self.assertEqual(s["GlobalFlags"](h),0x4000)
        self.assertEqual(s["GlobalSize"](h),0)
        self.assertEqual(self.errors[-1],157)
        self.assertEqual(s["GlobalLock"](h),0)
        self.assertEqual(self.errors[-1],157)
        self.assertEqual(s["GlobalReAlloc"](h,7,0x40),h)
        self.assertEqual(s["GlobalFlags"](h),0)
        self.assertEqual(self.mem.read(s["GlobalLock"](h),7),bytes(7))
        self.assertEqual(s["GlobalFree"](h),0)  # locked objects may be freed
        self.assertEqual(s["GlobalFlags"](h),0x8000)
        self.assertEqual(s["GlobalAlloc"](2,0),h+16)

    def test_discarded_quota_lock_bound_and_process_isolation(self):
        s=self.s
        handles=[s["GlobalAlloc"](2,0) for _ in range(512)]
        self.assertEqual(handles,[HANDLE+16*i for i in range(512)])
        self.assertEqual(self.mem.mapped_size,0)
        self.assertEqual(s["GlobalAlloc"](0,16),0)
        self.assertEqual(s["GlobalAlloc"](2,0),0)
        self.assertEqual(self.errors[-1],8)
        h=handles[0]
        self.assertEqual(s["GlobalReAlloc"](h,1,2),h)
        for i in range(1,256):
            self.assertEqual(s["GlobalLock"](h),BASE)
            self.assertEqual(s["GlobalFlags"](h),i)
        self.assertEqual(s["GlobalLock"](h),0)
        self.assertEqual(self.errors[-1],8)
        self.assertEqual(s["GlobalFlags"](h),255)
        for i in range(254,-1,-1):
            self.assertEqual(s["GlobalUnlock"](h),int(i!=0))
            self.assertEqual(s["GlobalFlags"](h),i)
        self.assertEqual(self.errors[-1],0)
        self.assertEqual(s["GlobalFree"](handles[-1]),0)
        self.assertEqual(s["GlobalAlloc"](2,0),HANDLE+16*512)
        other=Memory();other_s=services(other,[])
        self.assertEqual(other_s["GlobalAlloc"](2,1),h)
        self.mem.write(BASE,b"A")
        self.assertEqual(other.read(other_s["GlobalLock"](h),1),b"\0")

    def test_invalid_foreign_and_stale_handles_leave_backing_unchanged(self):
        s=self.s
        h=s["GlobalAlloc"](2,17)
        p=s["GlobalLock"](h)
        self.mem.write(p,b"payload")
        local=s["LocalAlloc"](0,8)
        process=s["HeapAlloc"](0x7ff901000000,0,8)
        virtual=s["VirtualAlloc"](0,4096,0x3000,4)
        for handle in (local,process,virtual,p,p+1,h+1,0x1234):
            self.assertEqual(s["GlobalSize"](handle),0)
            self.assertEqual(s["GlobalLock"](handle),0)
            self.assertEqual(s["GlobalUnlock"](handle),0)
            self.assertEqual(s["GlobalFlags"](handle),0x8000)
            self.assertEqual(s["GlobalReAlloc"](handle,3,2),0)
            self.assertEqual(s["GlobalFree"](handle),handle)
            self.assertEqual(self.errors[-1],6)
        for flags in (0x80,0x100,0x43,True,-1,1<<64):
            self.assertEqual(s["GlobalAlloc"](flags,8),0)
            self.assertEqual(s["GlobalReAlloc"](h,8,flags),0)
            self.assertEqual(self.errors[-1],87)
        for size in (True,-1,1<<64):
            self.assertEqual(s["GlobalAlloc"](2,size),0)
            self.assertEqual(s["GlobalReAlloc"](h,size,2),0)
            self.assertEqual(self.errors[-1],87)
        self.assertEqual(s["GlobalReAlloc"](h,4*1024*1024+1,2),0)
        self.assertEqual(self.errors[-1],8)
        self.assertEqual(s["LocalFree"](p),p)
        self.assertEqual(s["HeapFree"](0x7ff901000000,0,p),0)
        self.assertEqual(s["VirtualFree"](p,0,0x8000),0)
        self.assertEqual(self.mem.read(p,7),b"payload")
        self.mem.unmap(p,32)
        self.mem.map(p,32,"rw",b"replacement")
        self.assertEqual(s["GlobalFree"](h),h)
        self.assertEqual(s["GlobalHandle"](p),0)
        self.assertEqual(s["GlobalFlags"](h),0x8000)
        self.assertEqual(self.mem.read(p,11),b"replacement")
        mem=Memory(max_region_size=64,max_total_size=64)
        small=services(mem,[])
        h2=small["GlobalAlloc"](2,17)
        p2=small["GlobalLock"](h2)
        mem.write(p2,b"retained")
        self.assertEqual(small["GlobalReAlloc"](h2,33,2),0)
        self.assertEqual(small["GlobalFlags"](h2),1)
        self.assertEqual(small["GlobalSize"](h2),17)
        self.assertEqual(mem.read(p2,8),b"retained")

    def test_seeded_movable_object_ledger(self):
        rng=random.Random(0x610ba1)
        s=self.s
        live={}
        next_id=0

        def capacity(n):return (n+15)//16*16
        def first_fit(n):
            pos=BASE
            for p,cap,_,_ in sorted(live.values()):
                if not p:continue
                if pos+capacity(n)<=p:break
                pos=max(pos,p+cap)
            return pos

        for step in range(2048):
            action=rng.randrange(5) if live else 0
            if len(live)>=64 and action==0:action=4
            if action==0:
                n=rng.randrange(100)
                p=first_fit(n) if n else 0
                h=s["GlobalAlloc"](2,n)
                self.assertEqual(h,HANDLE+16*next_id)
                next_id+=1
                live[h]=(p,capacity(n),bytes(n),0)
            else:
                h=rng.choice(tuple(live))
                p,cap,data,locks=live[h]
                if action==1:
                    self.assertEqual(s["GlobalLock"](h),p)
                    if p:
                        data=rng.randbytes(len(data))
                        self.mem.write(p,data)
                        live[h]=(p,cap,data,locks+1)
                elif action==2:
                    self.assertEqual(s["GlobalUnlock"](h),int(locks>1))
                    if locks:live[h]=(p,cap,data,locks-1)
                elif action==3:
                    n=rng.randrange(130)
                    move=bool(rng.getrandbits(1))
                    result=s["GlobalReAlloc"](h,n,2 if move else 0)
                    if n==0 and (not move or locks) or n>cap and p and locks and not move:
                        self.assertEqual(result,0)
                    else:
                        self.assertEqual(result,h)
                        new_p=0 if not n else first_fit(n) if not p or n>cap else p
                        new_cap=0 if not n else capacity(n) if new_p!=p else cap
                        kept=data[:n]+bytes(max(0,n-len(data)))
                        live[h]=(new_p,new_cap,kept,locks)
                else:
                    self.assertEqual(s["GlobalFree"](h),0)
                    del live[h]
            for h,(p,cap,data,locks) in live.items():
                self.assertEqual(s["GlobalSize"](h),len(data),step)
                self.assertEqual(s["GlobalFlags"](h),locks | (0 if p else 0x4000),step)
                if p:
                    self.assertEqual(s["GlobalHandle"](p),h,step)
                    self.assertEqual(self.mem.read(p,len(data)),data,step)
            self.assertEqual(self.mem.mapped_size,sum(v[1] for v in live.values()),step)

    def test_preflight_and_repeated_real_iat_on_all_backends(self):
        self.assertTrue(all(("kernel32.dll",n) in memory_service_placeholders()
                            for n in GLOBAL_MEMORY_SYMBOLS))
        image=guest()
        with self.assertRaisesRegex(PEExecutionError,"unresolved import"):
            create_pe_cpu(image,win32_threads=True)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,win32_threads=True,
                              win32_memory=True,backend=backend)
            try:
                cpu.run(1000)
                self.assertEqual(struct.unpack("<16Q",cpu.memory.read(IMAGE_BASE+0x3000,128)),
                                 (HANDLE,BASE,BASE,2,HANDLE,1,0,0,HANDLE,BASE+16,
                                  0x12345678,0,HANDLE,0x4000,0,0),backend)
                self.assertIsNone(cpu.global_memory.lookup(HANDLE))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()


def guest(prefix="Global"):
    # Two distinct import slots for each repeated lock/unlock name.
    names=("GlobalAlloc","GlobalLock","GlobalLock","GlobalFlags","GlobalHandle",
           "GlobalUnlock","GlobalUnlock","GetLastError","GlobalReAlloc","GlobalSize","GlobalFree")
    names=tuple(prefix+name[6:] if name.startswith("Global") else name for name in names)
    code=bytearray()
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(i):rel("ff 15",0x2100+i*8)
    def save(i):rel("48 89 05",0x3000+8*i)
    def arg():emit("48 89 d9")
    emit("48 83 ec 28 b9 42 00 00 00 ba 08 00 00 00")
    call(0);save(0);emit("48 89 c3")
    arg();call(1);save(1);emit("c7 00 78 56 34 12")
    arg();call(2);save(2);emit("48 89 c7")
    arg();call(3);save(3)
    emit("48 89 f9");call(4);save(4)
    arg();call(5);save(5)
    arg();call(6);save(6);call(7);save(7)
    arg();emit("ba 21 00 00 00 45 31 c0");call(8);save(8)
    arg();call(2);save(9);emit("48 8b 00");save(10)
    arg();call(6);save(11)
    arg();emit("31 d2 41 b8 02 00 00 00");call(8);save(12)
    arg();call(3);save(13)
    arg();call(9);save(14)
    arg();call(10);save(15)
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
