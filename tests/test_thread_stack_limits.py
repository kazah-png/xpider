"""Bounded synthetic stack backing, home space, and current-thread bounds."""
import struct
import unittest

from pe_loader import parse_pe
from tests.test_threads import make_cpu, THREAD_FN_RVA
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image, IMAGE_BASE
from xpider_emu.cpu import CPU
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError, STACK_BASE, STACK_SIZE
from xpider_emu.sync import EventTable
from xpider_emu.threads import (CREATE_SUSPENDED, MAX_THREADS, MAX_THREAD_STACK_SIZE,
                                THREAD_STACK_BASE, THREAD_STACK_PAGE, THREAD_STACK_SIZE,
                                THREAD_TEB_BASE, THREAD_TEB_SIZE, THREAD_EXIT_ADDRESS,
                                ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY,
                                Scheduler, thread_services, thread_stack_extent)

GET = "GetCurrentThreadStackLimits"
OUT = 0x500000
MAX = (1 << 64)-1


def call(api,name,*args):
    return api["kernel32.dll",name](*args)


def qpair(memory,addr):
    return struct.unpack("<QQ",memory.read(addr,16))


class ThreadStackTests(unittest.TestCase):
    def test_sizes_home_space_limits_and_thread_cap(self):
        cpu=make_cpu(); mem=cpu.memory; sched=cpu.scheduler
        events=EventTable(sched)
        api=thread_services(sched, return_address=THREAD_EXIT_ADDRESS, events=events)
        mem.map(OUT,128,"rw",b"!"*128)
        self.assertIn(("kernel32.dll",GET),thread_services())
        call(api,"SetLastError",913)
        self.assertEqual(call(api,GET,OUT+1,OUT+9),0)
        self.assertEqual(mem.read(OUT,18),b"!"+struct.pack("<QQ",STACK_BASE,STACK_BASE+STACK_SIZE)+b"!")
        self.assertEqual(call(api,"GetLastError"),913)
        # Every accepted worker has an independent immutable extent.
        requested=(0,1,4096,4097,0x34567,MAX_THREAD_STACK_SIZE-1,MAX_THREAD_STACK_SIZE)
        expected=(THREAD_STACK_SIZE,4096,4096,8192,0x35000,0x100000,0x100000)
        low=THREAD_STACK_BASE
        for i,(size,extent) in enumerate(zip(requested,expected),2):
            self.assertEqual(thread_stack_extent(size),extent)
            thread_handle=call(api,"CreateThread",0,size,IMAGE_BASE+THREAD_FN_RVA,
                               1234+i,CREATE_SUSPENDED,OUT+32)
            self.assertTrue(thread_handle)
            self.assertEqual(mem.read(OUT+32,8),struct.pack("<I",i)+b"!!!!")
            thread=sched.threads[i-1]
            high=low+extent
            self.assertEqual(thread.stack_bounds,(low,high))
            self.assertEqual(qpair(mem,thread.gs_base+8),(high,low))
            self.assertEqual(thread.regs["rsp"],high-40)
            self.assertEqual(thread.regs["rsp"]%16,8)
            self.assertEqual(thread.regs["rcx"],1234+i)
            self.assertEqual(mem.read(high-40,40),struct.pack("<Q",THREAD_EXIT_ADDRESS)+bytes(32))
            self.assertIn((low,high),mem.mapped_ranges())
            with self.assertRaises(MemoryFault):
                mem.read(high,1)
            self.assertEqual(mem.permissions_at(low),"rw")
            with self.assertRaises(MemoryFault):
                mem.read(low,1,execute=True)
            self.assertEqual(call(api,"ResumeThread",thread_handle),1)
            low=high+THREAD_STACK_PAGE
        self.assertEqual(len(sched.threads),MAX_THREADS)
        before=mem.mapped_ranges()
        self.assertEqual(call(api,"CreateThread",0,4096,IMAGE_BASE+THREAD_FN_RVA),0)
        self.assertEqual(call(api,"GetLastError"),ERROR_NOT_ENOUGH_MEMORY)
        self.assertEqual(mem.mapped_ranges(),before)
        # Bounds are selected from the current allocation, not from stale RSP.
        for i in range(1,MAX_THREADS):
            self.assertTrue(sched.switch())
            self.assertEqual(sched.index,i)
            call(api,"SetLastError",900+i)
            thread=sched.threads[i]
            cpu.regs["rsp"]-=128
            self.assertEqual(call(api,GET,OUT+48,OUT+56),0)
            self.assertEqual(qpair(mem,OUT+48),thread.stack_bounds)
            self.assertEqual(call(api,"GetLastError"),900+i)
        self.assertTrue(sched.switch())
        self.assertEqual(sched.index,0)
        self.assertEqual(call(api,GET,OUT+48,OUT+56),0)
        self.assertEqual(qpair(mem,OUT+48),(STACK_BASE,STACK_BASE+STACK_SIZE))

    def test_reject_invalid_sizes_spans_and_overlap_before_writing(self):
        cpu=make_cpu(); mem=cpu.memory; sched=cpu.scheduler; api=thread_services(sched)
        mem.map(OUT,128,"rw",b"!"*128)
        mem.map(OUT+0x100,8,"r",b"?"*8)
        mem.map(OUT+0x200,4,"rw");mem.map(OUT+0x204,4,"rw")
        mem.map(MAX-7,8,"rw")
        before=mem.mapped_ranges()
        for size in (-1,True,1.0,MAX_THREAD_STACK_SIZE+1,1<<32,MAX,MAX+1):
            self.assertIsNone(thread_stack_extent(size))
            self.assertEqual(call(api,"CreateThread",0,size,IMAGE_BASE+THREAD_FN_RVA,0,0,OUT),0)
            self.assertEqual(call(api,"GetLastError"),ERROR_INVALID_PARAMETER)
            self.assertEqual(sched.create_thread(IMAGE_BASE+THREAD_FN_RVA,stack_size=size),0)
            self.assertEqual(mem.mapped_ranges(),before)
            self.assertEqual(sched.thread_handles,{})
            self.assertEqual(mem.read(OUT,128),b"!"*128)
        for low,high in ((0,OUT),(OUT,0),(OUT,OUT),(OUT,OUT+7),(OUT+7,OUT),
                         (True,OUT),(OUT,OUT+0x100),(OUT+0x100,OUT),
                         (OUT+0x200,OUT),(OUT,OUT+0x200),(OUT,OUT+121),
                         (OUT,MAX-6),(MAX+1,OUT)):
            call(api,"SetLastError",99)
            self.assertEqual(call(api,GET,low,high),0)
            self.assertEqual(call(api,"GetLastError"),ERROR_INVALID_PARAMETER)
            self.assertEqual(mem.read(OUT,128),b"!"*128)
            self.assertEqual(mem.read(MAX-7,8),bytes(8))
        call(api,"SetLastError",22)
        self.assertEqual(call(api,GET,MAX-7,OUT),0)
        self.assertEqual(call(api,"GetLastError"),22)
        self.assertEqual(mem.read(MAX-7,8),struct.pack("<Q",STACK_BASE))
        self.assertEqual(mem.read(OUT,8),struct.pack("<Q",STACK_BASE+STACK_SIZE))

    def test_backing_failure_rolls_back_stack_address_and_thread_identity(self):
        for collision in (False,True):
            # A stack fits but its TEB does not, either due to a total quota
            # or an existing mapping at the deterministic TEB address.
            mem=Memory(max_region_size=0x4000,max_total_size=0x8000 if collision else 0x4000)
            mem.map(0x1000,0x1000,"rw")
            obstacle=THREAD_TEB_BASE if collision else 0x3000
            mem.map(obstacle,0x1000,"rw",b"!"*0x1000)
            cpu=CPU(mem,rip=0x8000);cpu.gs_base=0x1000
            sched=Scheduler(mem,cpu)
            events=EventTable(sched);api=thread_services(sched,events=events)
            out=0x1100
            mem.write(out,b"sentinel")
            before=mem.mapped_ranges();size=mem.mapped_size
            self.assertEqual(call(api,"CreateThread",0,1,0x8000,0,0,out),0)
            self.assertEqual(call(api,"GetLastError"),ERROR_NOT_ENOUGH_MEMORY)
            self.assertEqual(mem.mapped_ranges(),before)
            self.assertEqual(mem.mapped_size,size)
            self.assertEqual(mem.read(out,8),b"sentinel")
            self.assertEqual(mem.read(obstacle,0x1000),b"!"*0x1000)
            self.assertEqual(len(sched.threads),1)
            self.assertEqual(sched.thread_handles,{})
            mem.unmap(obstacle,0x1000)
            handle=call(api,"CreateThread",0,1,0x8000,0,0,out)
            self.assertTrue(handle)
            self.assertEqual(mem.read(out,8),struct.pack("<I",2)+b"inel")
            self.assertEqual(sched.threads[1].stack_bounds,(THREAD_STACK_BASE,THREAD_STACK_BASE+4096))
            self.assertEqual(sched.threads[1].gs_base,THREAD_TEB_BASE)
            self.assertEqual(qpair(mem,THREAD_TEB_BASE+8),(THREAD_STACK_BASE+4096,THREAD_STACK_BASE))
            self.assertIsNotNone(events.get(handle))


def guest():
    names=("CreateThread",GET,"WaitForSingleObject")
    iat={name:0x20d0+i*8 for i,name in enumerate(names)}
    code=bytearray()
    def emit(hex_code):code.extend(bytes.fromhex(hex_code))
    def rel(prefix,target):
        emit(prefix);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def invoke(name):rel("ff 15",iat[name])
    def imm(prefix,value):emit(prefix);code.extend(struct.pack("<Q",value))
    emit("48 83 ec 38")
    rel("48 8d 0d",0x3100);rel("48 8d 15",0x3108);invoke(GET)
    for n,size in enumerate((4097,0x50001)):
        emit("31 c9 ba");code.extend(struct.pack("<I",size))
        rel("4c 8d 05",0x1100);rel("4c 8d 0d",0x3140+n*0x60)
        emit("48 c7 44 24 20 00 00 00 00")
        rel("48 8d 05",0x3120+n*4);emit("48 89 44 24 28")
        invoke("CreateThread");emit("48 89 c1 ba ff ff ff ff");invoke("WaitForSingleObject")
        rel("89 05",0x3128+n*4)
    emit("48 83 c4 38 31 c0 c3")
    assert len(code)<0x100
    code.extend(bytes(0x100-len(code)))
    # Entry spills all four argument-home slots, while exactly 40 bytes
    # remain from entry RSP to the stack's upper boundary.
    emit("48 89 4c 24 08")
    for slot,value in ((16,0x1122334455667788),(24,0x7766554433221100),(32,0xffff123456789abc)):
        imm("48 b8",value);emit("48 89 44 24");code.append(slot)
    emit("48 89 cb 48 83 ec 28 48 89 d9 48 8d 53 08");invoke(GET)
    emit("65 48 8b 04 25 08 00 00 00 48 89 43 10")
    emit("65 48 8b 04 25 10 00 00 00 48 89 43 18")
    emit("48 83 c4 28")
    for n,slot in enumerate((8,16,24,32)):
        emit("48 8b 44 24");code.append(slot)
        emit("48 89 43");code.append(32+n*8)
    emit("b8 07 00 00 00 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2120,0x20d0)
    data[0x520:0x52d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x2140+0x40*i
        struct.pack_into("<Q",data,0x480+8*i,rva)
        struct.pack_into("<Q",data,0x4d0+8*i,rva)
        raw=b"\0\0"+name.encode()+b"\0";at=0x400+rva-0x2000
        data[at:at+len(raw)]=raw
    return parse_pe(data)


class StackGuestTests(unittest.TestCase):
    def test_authored_worker_home_slots_and_named_limits(self):
        image=guest()
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,return_from_entry=True)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,win32_threads=True,win32_sync=True,backend=backend)
            try:
                cpu.run(10000)
                self.assertEqual(qpair(cpu.memory,IMAGE_BASE+0x3100),(STACK_BASE,STACK_BASE+STACK_SIZE))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3120,16),struct.pack("<4I",2,3,0,0))
                low=THREAD_STACK_BASE
                for n,size in enumerate((8192,0x51000)):
                    out=IMAGE_BASE+0x3140+n*0x60
                    high=low+size
                    self.assertEqual(struct.unpack("<8Q",cpu.memory.read(out,64)),
                                     (low,high,high,low,out,0x1122334455667788,
                                      0x7766554433221100,0xffff123456789abc))
                    self.assertEqual(cpu.scheduler.threads[n+1].exit_code,7)
                    low=high+THREAD_STACK_PAGE
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
