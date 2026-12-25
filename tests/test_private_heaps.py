"""Private synthetic heap lifecycle and checked process heap enumeration."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_process_heap import callbacks, HANDLE, BASE, FAIL_SIZE, LIMIT
from tests.test_tls import build_image, IMAGE_BASE
from xpider_emu import codegen
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

PRIVATE_BASE=0x7FF910000000
FIRST_HANDLE=0x7FF901001000
COUNT=8
PAGE=4096
OUT=0x51000000


class PrivateHeapTests(unittest.TestCase):
    def setUp(self):
        self.mem=Memory()
        self.mem.map(OUT,128,"rw",b"!"*128)
        self.errors=[42]
        self.virtual,self.svc=callbacks(self.mem,self.errors)
        self.create=self.svc["HeapCreate"]
        self.destroy=self.svc["HeapDestroy"]
        self.heaps=self.svc["GetProcessHeaps"]
        self.alloc=self.svc["HeapAlloc"]
        self.free=self.svc["HeapFree"]
        self.size=self.svc["HeapSize"]
        self.realloc=self.svc["HeapReAlloc"]

    def test_isolated_handles_destroy_and_slot_reuse(self):
        a,b=self.create(0,0,0),self.create(0,16,128)
        self.assertEqual((a,b),(FIRST_HANDLE,FIRST_HANDLE+16))
        p,q=self.alloc(a,8,7),self.alloc(b,0,9)
        default=self.alloc(HANDLE,0,6)
        self.assertEqual((p,q,default),(PRIVATE_BASE,PRIVATE_BASE+LIMIT,BASE))
        self.mem.write(p,b"private")
        self.mem.write(q,b"otherheap")
        self.mem.write(default,b"public")
        self.assertEqual(self.size(a,0,q),FAIL_SIZE)
        self.assertEqual(self.realloc(b,0,p,33),0)
        self.assertEqual(self.free(HANDLE,0,p),0)
        self.assertEqual(self.svc["VirtualFree"](p,0,0x8000),0)
        self.assertEqual(self.size(a,0,p),7)
        self.assertEqual(self.destroy(a),1)
        with self.assertRaises(MemoryFault): self.mem.read(p,1)
        self.assertEqual(self.mem.read(q,9),b"otherheap")
        self.assertEqual(self.mem.read(default,6),b"public")
        self.assertEqual(self.alloc(a,0,1),0)
        self.assertEqual(self.destroy(a),0)
        c=self.create(0,0,0)
        self.assertEqual(c,FIRST_HANDLE+32)
        again=self.alloc(c,8,7)
        self.assertEqual(again,p)
        self.assertEqual(self.mem.read(again,16),bytes(16))
        self.assertEqual(self.free(a,0,again),0)
        self.assertEqual(self.destroy(HANDLE),0)
        self.assertEqual(self.destroy(c),1)
        self.assertEqual(self.destroy(b),1)
        self.assertEqual(self.free(HANDLE,0,default),1)
        self.assertEqual(self.mem.mapped_size,128)

    def test_enumeration_exact_prefix_and_checked_buffer(self):
        a,b,c=(self.create(0,0,0) for _ in range(3))
        self.assertEqual(self.heaps(0,0),4)
        self.assertEqual(self.heaps(2,OUT),4)
        self.assertEqual(self.mem.read(OUT,128),struct.pack("<QQ",HANDLE,a)+b"!"*112)
        self.assertEqual(self.heaps((1<<32)+10,OUT+96),4)
        self.assertEqual(self.mem.read(OUT+96,32),struct.pack("<4Q",HANDLE,a,b,c))
        before=self.mem.read(OUT,128)
        for args in ((1,0),(2,OUT+120),(4,OUT+97),(1,True),(True,OUT),(1<<64,OUT)):
            self.assertEqual(self.heaps(*args),0)
            self.assertEqual(self.mem.read(OUT,128),before)
            self.assertEqual(self.errors[-1],87)
        self.assertEqual(self.heaps(0,0xffffffffffffffff),4)
        self.assertEqual(self.destroy(b),1)
        d=self.create(0,0,0)
        self.assertEqual(self.heaps(4,OUT),4)
        self.assertEqual(self.mem.read(OUT,32),struct.pack("<4Q",HANDLE,a,c,d))
        # A caller may use an ordinary HeapAlloc buffer for the inventory.
        buffer=self.alloc(HANDLE,0,32)
        self.assertEqual(self.heaps(99,buffer),4)
        self.assertEqual(self.mem.read(buffer,32),struct.pack("<4Q",HANDLE,a,c,d))

    def test_page_rounded_private_capacity_and_invalid_options(self):
        for args in ((1,0,0),(0x40000,0,0),(True,0,0),(0,-1,0),
                     (0,0,-1),(0,128,64),(0,0,LIMIT+1),(0,LIMIT+1,0),
                     (0,True,0),(0,0,1<<64)):
            self.assertEqual(self.create(*args),0)
            self.assertEqual(self.heaps(0,0),1)
        handle=self.create(1<<32,1,1)
        self.assertEqual(handle,FIRST_HANDLE)
        self.assertEqual(self.mem.mapped_size,128) # logical capacity only
        p=self.alloc(handle,8,PAGE-1)
        self.assertEqual(p,PRIVATE_BASE)
        self.assertEqual(self.size(handle,0,p),PAGE-1)
        self.assertEqual(self.alloc(handle,0,1),0)
        self.assertEqual(self.realloc(handle,8,p,PAGE),p)
        self.assertEqual(self.realloc(handle,0,p,PAGE+1),0)
        self.assertEqual(self.size(handle,0,p),PAGE)
        self.assertEqual(self.free(handle,0,p),1)
        self.assertEqual(self.alloc(handle,8,PAGE),p)
        self.assertEqual(self.destroy(handle),1)

    def test_destroy_validates_all_live_blocks_before_releasing_any(self):
        a=self.create(0,0,0)
        first,second=(self.alloc(a,0,16) for _ in range(2))
        self.mem.write(first,b"keep")
        self.mem.unmap(second,16)
        self.mem.map(second,16,"rw",b"foreign")
        before=self.mem.mapped_ranges()
        self.assertEqual(self.destroy(a),0)
        self.assertEqual(self.errors[-1],87)
        self.assertEqual(self.size(a,0,first),16)
        self.assertEqual(self.size(a,0,second),FAIL_SIZE)
        self.assertEqual(self.mem.mapped_ranges(),before)
        self.assertEqual(self.mem.read(first,4),b"keep")
        self.assertEqual(self.mem.read(second,7),b"foreign")
        self.assertEqual(self.heaps(0,0),2)
        b=self.create(0,0,0)
        self.assertEqual(self.alloc(b,0,16),PRIVATE_BASE+LIMIT)

    def test_slot_count_foreign_mapping_and_backing_quota(self):
        self.mem.map(PRIVATE_BASE+7,17,"r",b"other")
        handles=[self.create(0,0,0) for _ in range(COUNT)]
        self.assertEqual(handles,[FIRST_HANDLE+16*i for i in range(COUNT)])
        self.assertEqual(self.heaps(0,0),1+COUNT)
        self.assertEqual(self.create(0,0,0),0)
        self.assertEqual(self.alloc(handles[0],0,1),PRIVATE_BASE+32)
        self.assertEqual(self.destroy(handles[0]),1)
        self.assertEqual(self.mem.read(PRIVATE_BASE+7,5),b"other")
        new=self.create(0,0,0)
        self.assertEqual(new,FIRST_HANDLE+16*COUNT)
        self.assertEqual(self.alloc(new,0,1),PRIVATE_BASE+32)
        mem=Memory(max_region_size=32,max_total_size=32)
        _,svc=callbacks(mem,[])
        x,y=svc["HeapCreate"](0,0,0),svc["HeapCreate"](0,0,0)
        p=svc["HeapAlloc"](x,0,32)
        self.assertNotEqual(p,0)
        self.assertEqual(svc["HeapAlloc"](y,0,1),0)
        self.assertEqual(svc["HeapDestroy"](x),1)
        self.assertEqual(svc["HeapAlloc"](y,8,32),PRIVATE_BASE+LIMIT)

    def test_seeded_lifecycle_inventory_and_live_contents(self):
        rng=random.Random(65200)
        live={}
        generation=0
        for step in range(512):
            action=rng.randrange(4)
            if action==0 or not live:
                h=self.create(0,0,PAGE)
                if len(live)==COUNT:
                    self.assertEqual(h,0)
                else:
                    self.assertEqual(h,FIRST_HANDLE+16*generation)
                    generation+=1
                    slot=next(i for i in range(COUNT) if i not in (v[0] for v in live.values()))
                    live[h]=(slot,[])
            elif action==1:
                h=rng.choice(tuple(live))
                slot,blocks=live.pop(h)
                self.assertEqual(self.destroy(h),1)
                for p,_ in blocks:
                    with self.assertRaises(MemoryFault): self.mem.read(p,1)
                self.assertEqual(self.alloc(h,0,16),0)
            elif action==2:
                h=rng.choice(tuple(live))
                slot,blocks=live[h]
                base=PRIVATE_BASE+slot*LIMIT
                want=next(base+i*16 for i in range(256)
                          if base+i*16 not in (b[0] for b in blocks))
                p=self.alloc(h,8,16)
                self.assertEqual(p,want)
                data=struct.pack("<QQ",h,step)
                self.mem.write(p,data)
                blocks.append((p,data))
            else:
                h=rng.choice(tuple(live))
                _,blocks=live[h]
                if blocks:
                    p,data=blocks.pop(rng.randrange(len(blocks)))
                    self.assertEqual(self.mem.read(p,16),data)
                    self.assertEqual(self.free(h,0,p),1)
            handles=[HANDLE,*live]
            self.assertEqual(self.heaps(16,OUT),len(handles))
            self.assertEqual(self.mem.read(OUT,8*len(handles)),
                             struct.pack("<"+"Q"*len(handles),*handles))
            for h,(_,blocks) in live.items():
                for p,data in blocks:
                    self.assertEqual(self.size(h,0,p),16)
                    self.assertEqual(self.mem.read(p,16),data)
            self.assertEqual(self.mem.mapped_size,128+16*sum(len(v[1]) for v in live.values()))


def guest_image():
    names=("GetProcessHeap","HeapCreate","HeapAlloc","GetProcessHeaps","HeapSize","HeapDestroy")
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
    save(0)
    emit("31 c9 31 d2 45 31 c0")
    call("HeapCreate")
    emit("48 89 c3")
    save(8)
    emit("48 89 d9 ba 08 00 00 00 41 b8 11 00 00 00")
    call("HeapAlloc")
    emit("48 89 c6 c7 06 78 56 34 12")
    save(16)
    emit("b9 02 00 00 00")
    rel("48 8d 15",0x3040)
    call("GetProcessHeaps")
    save(24)
    emit("48 89 d9 31 d2 49 89 f0")
    call("HeapSize")
    save(32)
    emit("48 89 d9")
    call("HeapDestroy")
    save(40)
    emit("31 c9 31 d2")
    call("GetProcessHeaps")
    save(48)
    emit("48 89 d9 31 d2 41 b8 10 00 00 00")
    call("HeapAlloc")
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
        raw=b"\0\0"+name.encode()+b"\0"
        at=0x400+rva-0x2000
        data[at:at+len(raw)]=raw
    return parse_pe(data)


class PrivateHeapGuestTests(unittest.TestCase):
    def test_actual_abi_and_enumeration_on_all_backends(self):
        image=guest_image()
        with self.assertRaisesRegex(PEExecutionError,"unresolved import"):
            create_pe_cpu(image)
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            cpu=create_pe_cpu(image,return_from_entry=True,win32_memory=True,backend=backend)
            try:
                cpu.run(1000)
                self.assertEqual(struct.unpack("<10Q",cpu.memory.read(IMAGE_BASE+0x3000,80)),
                                 (HANDLE,FIRST_HANDLE,PRIVATE_BASE,2,17,1,1,0,HANDLE,FIRST_HANDLE))
                with self.assertRaises(MemoryFault): cpu.memory.read(PRIVATE_BASE,1)
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()


if __name__=="__main__": unittest.main()
