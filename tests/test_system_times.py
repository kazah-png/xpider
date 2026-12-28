"""One-processor timing queries count actual idle jumps, not wall time."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_thread_times import guest
from tests.test_threads import make_cpu, IMAGE_BASE, THREAD_FN_RVA
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.threads import CURRENT_PROCESS, LAST_ERROR_OFFSET, thread_services

OUT=IMAGE_BASE+0x3100
MAX=(1<<64)-1


class SystemTimeAccountingTests(unittest.TestCase):
    def setUp(self):
        self.cpu=make_cpu()
        self.scheduler=self.cpu.scheduler
        self.api=thread_services(self.scheduler)
        self.cpu.memory.write(self.cpu.gs_base+LAST_ERROR_OFFSET,struct.pack("<I",123))

    def call(self,name,*args):
        return self.api["kernel32.dll",name](*args)

    def query(self,pointers=None):
        self.cpu.memory.write(OUT,b"!"*32)
        result=self.call("GetSystemTimes",*(pointers if pointers is not None else (OUT,OUT+8,OUT+16)))
        return result,self.cpu.memory.read(OUT,32)

    def test_seeded_idle_and_dispatch_ledger(self):
        rng=random.Random(967)
        idle=work=0
        for _ in range(4096):
            if rng.randrange(3)==0:
                # An external edit to the clock is not an idle interval.
                self.cpu.tsc=rng.getrandbits(63)
            if rng.randrange(2):
                count=rng.randrange(1,10000)
                self.scheduler.advance_idle(self.cpu.tsc+count)
                idle+=count
            else:
                self.scheduler.account_dispatch()
                work+=1
                self.cpu.tsc=(self.cpu.tsc+1)&MAX
            self.scheduler.advance_idle(self.cpu.tsc-1) # no backward jump
            self.assertEqual(self.query(),(1,struct.pack("<3Q",10*idle,10*idle,10*work)+b"!"*8))
        self.assertEqual(self.cpu.memory.read(self.cpu.gs_base+LAST_ERROR_OFFSET,4),struct.pack("<I",123))

    def test_optional_outputs_and_saturation_independent(self):
        self.scheduler.advance_idle(MAX)
        self.scheduler.threads[0].execution_ticks=MAX//10
        for selected in range(8):
            pointers=[OUT+8*i if selected&(1<<i) else 0 for i in range(3)]
            expected=b"".join(struct.pack("<Q",v) if p else b"!"*8
                              for p,v in zip(pointers,(MAX,MAX,(MAX//10)*10)))+b"!"*8
            self.assertEqual(self.query(pointers),(1,expected))
        self.scheduler.account_dispatch()
        self.cpu.tsc=0 # wrapping the clock does not reset either counter
        self.assertEqual(self.query(),(1,struct.pack("<3Q",MAX,MAX,MAX)+b"!"*8))

    def test_invalid_or_overlapping_spans_fail_before_publication(self):
        mem=self.cpu.memory
        mem.map(0,8,"rw",b"0"*8)
        mem.map(0x200000,7,"rw",b"?"*7)
        mem.map(0x200007,8,"rw",b"X"*8)
        mem.map(MAX-7,8,"rw",b"N"*8)
        for i in range(3):
            for bad in (-1,True,IMAGE_BASE,0x200000,MAX-6):
                pointers=[OUT,OUT+8,OUT+16]
                pointers[i]=bad
                self.assertEqual(self.query(pointers),(0,b"!"*32))
                self.assertEqual(mem.read(self.cpu.gs_base+LAST_ERROR_OFFSET,4),struct.pack("<I",87))
                self.assertEqual(mem.read(0x200000,7),b"?"*7)
                self.assertEqual(mem.read(0x200007,8),b"X"*8)
                self.assertEqual(mem.read(MAX-7,8),b"N"*8)
        for offset in range(-7,8):
            self.assertEqual(self.query((OUT+8,OUT+8+offset,0)),(0,b"!"*32))
        self.assertEqual(self.call("GetSystemTimes",MAX-7,0,0),1)
        self.assertEqual(mem.read(MAX-7,8),bytes(8))
        self.assertEqual(mem.read(0,8),b"0"*8)

    def test_closed_thread_history_matches_process_time(self):
        h=self.call("CreateThread",0,0,IMAGE_BASE+THREAD_FN_RVA,0,0)
        self.scheduler.account_dispatch()
        self.assertTrue(self.scheduler.switch())
        self.assertEqual(self.scheduler.index,1)
        for _ in range(7):self.scheduler.account_dispatch()
        self.scheduler.exit_current(0)
        self.assertTrue(self.scheduler.switch())
        self.assertEqual(self.call("CloseHandle",h),1)
        self.scheduler.advance_idle(50)
        self.scheduler.account_dispatch()
        self.assertEqual(self.query(),(1,struct.pack("<3Q",500,500,90)+b"!"*8))
        self.assertEqual(self.call("GetProcessTimes",CURRENT_PROCESS,OUT,OUT+8,OUT+16,OUT+24),1)
        self.assertEqual(struct.unpack("<4Q",self.cpu.memory.read(OUT,32))[2:],(0,90))

    def test_real_cooperative_idle_matches_execution_counter(self):
        for explicit in (False,True):
            cpu=create_pe_cpu(parse_pe(guest(explicit,process=True)),return_from_entry=True,
                              win32_threads=True,win32_sync=True,win32_clock=True)
            steps=cpu.run(1000)
            api=thread_services(cpu.scheduler)
            self.assertEqual(api["kernel32.dll","GetSystemTimes"](OUT,OUT+8,OUT+16),1)
            idle,kernel,user=struct.unpack("<3Q",cpu.memory.read(OUT,24))
            self.assertGreater(idle,0)
            self.assertEqual((idle,kernel,user),(10*(cpu.tsc-steps),10*(cpu.tsc-steps),10*steps))
            self.assertEqual(cpu.scheduler.idle_ticks,cpu.tsc-steps)

    def test_repeated_named_iats_and_sleep_all_cpu_modes(self):
        code=bytearray.fromhex("48 83 ec 28")
        def rel(op,target):
            code.extend(bytes.fromhex(op))
            code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        for i in range(2):
            rel("48 8d 0d",0x3100+24*i)
            rel("48 8d 15",0x3108+24*i)
            rel("4c 8d 05",0x3110+24*i)
            rel("ff 15",0x2200+i*0x40)
            rel("89 05",0x3180+i*4)
            if not i:
                code.extend(bytes.fromhex("b9 03 00 00 00"))
                rel("ff 15",0x2208)
        code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
        image,_=fixture("kernel32.dll",("GetSystemTimes","Sleep"),bytes(code))
        with self.assertRaises(PEExecutionError):create_pe_cpu(image,win32_clock=True)
        for backend in backends():
            cpu=create_pe_cpu(image,win32_threads=True,win32_clock=True,
                              return_from_entry=True,backend=backend)
            try:
                steps=cpu.run(1000)
                first,second=struct.unpack("<3Q",cpu.memory.read(OUT,24)),struct.unpack("<3Q",cpu.memory.read(OUT+24,24))
                self.assertEqual(first,(0,0,60))
                self.assertEqual(second[:2],(30000,30000))
                self.assertGreater(second[2],first[2])
                self.assertEqual(second[2],10*(steps-5))  # store, add rsp, xor, ret, sentinel
                self.assertEqual(cpu.scheduler.idle_ticks,3000)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3180,8),struct.pack("<II",1,1))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
