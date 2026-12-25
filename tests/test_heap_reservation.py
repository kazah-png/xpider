"""Whole-granule synthetic reserve / commit / decommit lifetime."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_heap_query import record, PAGE, OUT
from xpider_emu import codegen
from xpider_emu.heap import HEAP_BASE, HEAP_SIZE, GRANULARITY, GuestHeap, memory_services
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu

RESERVE, COMMIT, DECOMMIT, RELEASE = 0x2000, 0x1000, 0x4000, 0x8000


def reserved_record(page, allocation, remaining):
    data = bytearray(record(page, allocation, remaining))
    data[32:36] = RESERVE.to_bytes(4, "little")
    data[36:40] = bytes(4)
    return bytes(data)


class ReservationTests(unittest.TestCase):
    def setUp(self):
        self.mem=Memory()
        self.mem.map(OUT,128,"rw",b"!"*128)
        self.heap=GuestHeap(self.mem)
        self.errors=[42]
        callbacks=memory_services(self.heap,set_last_error=self.errors.append)
        self.alloc=callbacks[("kernel32.dll","VirtualAlloc")]
        self.free=callbacks[("kernel32.dll","VirtualFree")]
        self.query=callbacks[("kernel32.dll","VirtualQuery")]

    def test_reserved_addresses_have_no_backing_commit_and_recommit(self):
        base=self.alloc(0,GRANULARITY+1,RESERVE,4)
        self.assertEqual(base,HEAP_BASE)
        self.assertEqual(self.mem.mapped_size,128)
        self.assertEqual(self.heap.live_regions,(base,))
        self.assertEqual(self.alloc(base,1,RESERVE|COMMIT,4),0)
        self.assertEqual(self.alloc(0,1,RESERVE|COMMIT,4),base+2*GRANULARITY)
        self.assertEqual(self.query(base+PAGE+17,OUT,48),48)
        self.assertEqual(self.mem.read(OUT,128),
                         reserved_record(base+PAGE,base,2*GRANULARITY-PAGE)+b"!"*80)
        with self.assertRaises(MemoryFault): self.mem.read(base,1)
        with self.assertRaises(MemoryFault): self.mem.write(base,b"x")
        self.assertEqual(self.alloc(base,GRANULARITY+1,COMMIT,4),base)
        self.assertEqual(self.mem.read(base,2*GRANULARITY),bytes(2*GRANULARITY))
        self.mem.write(base+PAGE-1,b"cross-page")
        self.assertEqual(self.alloc(base,2*GRANULARITY,COMMIT,4),base)
        self.assertEqual(self.mem.read(base+PAGE-1,10),b"cross-page")
        self.assertEqual(self.heap.query(base+PAGE),record(base+PAGE,base,2*GRANULARITY-PAGE))
        self.assertEqual(self.free(base,0,DECOMMIT),1)
        self.assertEqual(self.free(base,GRANULARITY+1,DECOMMIT),1)
        self.assertEqual(self.mem.mapped_size,128+GRANULARITY)
        with self.assertRaises(MemoryFault): self.mem.read(base,1)
        self.assertEqual(self.heap.query(base),reserved_record(base,base,2*GRANULARITY))
        self.assertEqual(self.alloc(base,2*GRANULARITY,COMMIT,4),base)
        self.assertEqual(self.mem.read(base,2*GRANULARITY),bytes(2*GRANULARITY))
        self.assertEqual(self.free(base,0,RELEASE),1)
        self.assertEqual(self.free(base+2*GRANULARITY,0,RELEASE),1)
        self.assertEqual(self.heap.query(base),record(base,0,HEAP_SIZE))
        self.assertEqual(self.errors,[42,87])

    def test_partial_and_unsupported_requests_preserve_state(self):
        base=self.alloc(0,2*GRANULARITY,RESERVE,4)
        before=self.heap.query(base)
        for args in ((base,1,COMMIT,4),(base+PAGE,GRANULARITY,COMMIT,4),
                     (base,3*GRANULARITY,COMMIT,4),(0,1,COMMIT,4),
                     (base,0,COMMIT,4),(base,2*GRANULARITY,COMMIT,0x40),
                     (base,2*GRANULARITY,0x80000,4),(base,2*GRANULARITY,True,4),
                     (base,True,COMMIT,4),(True,2*GRANULARITY,COMMIT,4),
                     (base,2*GRANULARITY,COMMIT,2**64+4)):
            self.assertEqual(self.alloc(*args),0,args)
            self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.heap.query(base),before)
            self.assertEqual(self.mem.mapped_size,128)
        # DWORD flags use only low bits, SIZE_T does not.
        self.assertEqual(self.alloc(base,2*GRANULARITY,2**32+COMMIT,2**32+4),base)
        self.mem.write(base,b"owned")
        for args in ((base,1,DECOMMIT),(base+PAGE,0,DECOMMIT),
                     (base,3*GRANULARITY,DECOMMIT),(base,1,RELEASE),
                     (base,0,0x100),(base,False,RELEASE),(base,2**64,DECOMMIT)):
            self.assertEqual(self.free(*args),0,args)
            self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.mem.read(base,5),b"owned")
            self.assertEqual(self.heap.query(base),record(base,base,2*GRANULARITY))
        self.assertEqual(self.free(base,2*GRANULARITY,2**32+DECOMMIT),1)
        self.assertEqual(self.free(base,0,RELEASE),1)
        self.assertEqual(self.alloc(0,1,0,0),base) # old synthetic convention
        self.assertEqual(self.free(base,0,0),1)

    def test_seeded_reservation_state_ledger(self):
        rng=random.Random(74109)
        count=HEAP_SIZE//GRANULARITY
        owners=[None]*count
        # The independent ledger records allocation extent, state, and
        # the dirty sentinel (only for committed allocations).
        inventory={}
        for step in range(768):
            if inventory and rng.randrange(3):
                index=rng.choice(list(inventory))
                extent,committed,dirty=inventory[index]
                base=HEAP_BASE+index*GRANULARITY
                action=rng.randrange(3)
                if action==0:
                    self.assertEqual(self.alloc(base,extent*GRANULARITY,COMMIT,4),base)
                    self.assertEqual(self.mem.read(base,4),dirty if committed else bytes(4))
                    dirty=struct.pack("<I",step+1)
                    self.mem.write(base,dirty)
                    inventory[index]=(extent,True,dirty)
                elif action==1:
                    self.assertEqual(self.free(base,0,DECOMMIT),1)
                    inventory[index]=(extent,False,None)
                else:
                    self.assertEqual(self.free(base,0,RELEASE),1)
                    del inventory[index]
                    owners[index:index+extent]=[None]*extent
            else:
                index=rng.randrange(count); extent=rng.randrange(1,5)
                available=index+extent<=count and all(x is None for x in owners[index:index+extent])
                base=HEAP_BASE+index*GRANULARITY
                committed=bool(rng.getrandbits(1))
                self.assertEqual(self.alloc(base,extent*GRANULARITY-13,
                                            RESERVE|(COMMIT if committed else 0),4),
                                 base if available else 0)
                if available:
                    dirty=struct.pack("<I",step+1) if committed else None
                    if committed: self.mem.write(base,dirty)
                    inventory[index]=(extent,committed,dirty)
                    owners[index:index+extent]=[index]*extent
            self.assertEqual(self.mem.mapped_size,128+sum(n*GRANULARITY for n,c,_ in inventory.values() if c))
            self.assertEqual(self.heap.live_regions,tuple(HEAP_BASE+i*GRANULARITY for i in sorted(inventory)))
            for _ in range(16):
                offset=rng.randrange(HEAP_SIZE)
                pos=offset//GRANULARITY; owner=owners[pos]
                page=HEAP_BASE+offset//PAGE*PAGE
                if owner is None:
                    end=pos+1
                    while end<count and owners[end] is None: end+=1
                    expected=record(page,0,HEAP_BASE+end*GRANULARITY-page)
                else:
                    extent,committed,dirty=inventory[owner]
                    base=HEAP_BASE+owner*GRANULARITY
                    expected=(record if committed else reserved_record)(page,base,base+extent*GRANULARITY-page)
                    if committed:
                        self.assertEqual(self.mem.read(base,4),dirty)
                    else:
                        with self.assertRaises(MemoryFault): self.mem.read(page,1)
                self.assertEqual(self.heap.query(HEAP_BASE+offset),expected)

    def test_address_quota_and_backing_quota_are_independent(self):
        mem=Memory(max_region_size=2*GRANULARITY,max_total_size=2*GRANULARITY)
        heap=GuestHeap(mem)
        bases=[heap.reserve(0,1) for _ in range(256)]
        self.assertEqual(bases,[HEAP_BASE+i*GRANULARITY for i in range(256)])
        self.assertEqual(mem.mapped_size,0)
        self.assertEqual(heap.reserve(0,1),0)
        self.assertEqual(heap.commit(bases[0],1),bases[0])
        self.assertEqual(heap.commit(bases[-1],1),bases[-1])
        self.assertEqual(heap.commit(bases[1],1),0)
        self.assertEqual(heap.query(bases[1]),reserved_record(bases[1],bases[1],GRANULARITY))
        self.assertEqual(heap.decommit(bases[-1],0),1)
        self.assertEqual(heap.commit(bases[1],1),bases[1])
        for base in reversed(bases): self.assertEqual(heap.release(base),1)
        self.assertEqual(mem.mapped_size,0)
        self.assertEqual(heap.reserve(0,HEAP_SIZE),HEAP_BASE)
        self.assertEqual(heap.commit(HEAP_BASE,HEAP_SIZE),0)
        self.assertEqual(heap.query(HEAP_BASE),reserved_record(HEAP_BASE,HEAP_BASE,HEAP_SIZE))

    def test_foreign_mappings_in_reserved_or_committed_ranges(self):
        base=self.alloc(0,2*GRANULARITY,RESERVE,4)
        token=self.mem.map(base+PAGE+1,4,"rw",b"safe")
        for _ in range(2):
            self.assertEqual(self.alloc(base,2*GRANULARITY,COMMIT,4),0)
            self.assertEqual(self.free(base,0,DECOMMIT),0)
            self.assertEqual(self.free(base,0,RELEASE),0)
            self.assertIsNone(self.heap.query(base))
            self.assertEqual(self.mem.read(base+PAGE+1,4),b"safe")
        self.mem.unmap(base+PAGE+1,4,token=token)
        self.assertEqual(self.alloc(base,2*GRANULARITY,COMMIT,4),base)
        self.mem.unmap(base,2*GRANULARITY)
        self.mem.map(base,2*GRANULARITY,"rw",b"safe")
        for _ in range(2):
            self.assertEqual(self.alloc(base,2*GRANULARITY,COMMIT,4),0)
            self.assertEqual(self.free(base,0,DECOMMIT),0)
            self.assertEqual(self.free(base,0,RELEASE),0)
            self.assertIsNone(self.heap.query(base))
            self.assertEqual(self.mem.read(base,4),b"safe")
        self.assertEqual(self.heap.live_regions,(base,))


def guest_image():
    names=("VirtualAlloc","VirtualQuery","VirtualFree")
    iat={name:0x20d0+i*8 for i,name in enumerate(names)}
    code=bytearray()
    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s); code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(name): rel("ff 15",iat[name])
    def alloc(first,kind,result):
        emit("31 c9" if first else "48 89 d9") # RCX null / saved base
        emit("ba 01 00 01 00 41 b8"); code.extend(struct.pack("<I",kind))
        emit("41 b9 04 00 00 00")
        call("VirtualAlloc"); rel("48 89 05",result)
    def query(out):
        emit("48 8d 8b 12 10 00 00")
        rel("48 8d 15",out)
        emit("41 b8 30 00 00 00")
        call("VirtualQuery")
    def free(kind,result):
        emit("48 89 d9 31 d2 41 b8"); code.extend(struct.pack("<I",kind))
        call("VirtualFree"); rel("89 05",result)
    emit("48 83 ec 28")
    alloc(True,RESERVE,0x3100); emit("48 89 c3"); query(0x3000)
    alloc(False,COMMIT,0x3108); query(0x3030)
    emit("c7 03 78 56 34 12")
    alloc(False,COMMIT,0x3110)
    emit("8b 03"); rel("89 05",0x3130)
    free(DECOMMIT,0x3120); query(0x3060)
    alloc(False,COMMIT,0x3118)
    emit("8b 03"); rel("89 05",0x3134); query(0x3090)
    free(RELEASE,0x3124); query(0x30c0)
    emit("48 83 c4 28 31 c0 c3")
    assert len(code)<=0x200
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2120,0x20d0)
    data[0x520:0x52d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x2140+0x40*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4d0+i*8,rva)
        raw=b"\0\0"+name.encode("ascii")+b"\0"
        at=0x400+rva-0x2000; data[at:at+len(raw)]=raw
    return parse_pe(data)


class ReservationGuestTests(unittest.TestCase):
    def test_guest_observes_whole_cycle_and_zeroed_recommit(self):
        image=guest_image()
        page=HEAP_BASE+PAGE
        committed=record(page,HEAP_BASE,2*GRANULARITY-PAGE)
        reserved=reserved_record(page,HEAP_BASE,2*GRANULARITY-PAGE)
        expected=reserved+committed+reserved+committed+record(page,0,HEAP_SIZE-PAGE)
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            cpu=create_pe_cpu(image,return_from_entry=True,backend=backend,win32_memory=True)
            try:
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3000,240),expected)
                self.assertEqual(struct.unpack("<4Q",cpu.memory.read(IMAGE_BASE+0x3100,32)),(HEAP_BASE,)*4)
                self.assertEqual(struct.unpack("<II",cpu.memory.read(IMAGE_BASE+0x3120,8)),(1,1))
                self.assertEqual(struct.unpack("<II",cpu.memory.read(IMAGE_BASE+0x3130,8)),(0x12345678,0))
                self.assertEqual(cpu.heap.live_regions,())
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()


if __name__=="__main__": unittest.main()
