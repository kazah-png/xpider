"""Read-only nominal clock-adjustment metadata in both Win32 layouts."""
import itertools
import random
import struct
import unittest

from tests.test_clock import make_host
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.clock import clock_services, clock_service_placeholders
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.threads import Scheduler

NAMES=("GetSystemTimeAdjustment","GetSystemTimeAdjustmentPrecise")
OUT=0x1100
U64=(1<<64)-1


class ClockAdjustmentTests(unittest.TestCase):
    def setUp(self):
        self.cpu,self.mem=make_host()
        self.errors=[123]
        self.api=clock_services(self.cpu,memory=self.mem,set_last_error=self.errors.append)

    def call(self,name,*args):
        return self.api["kernel32.dll",name](*args)

    def test_exact_widths_all_output_orders(self):
        for name,width in zip(NAMES,(4,8)):
            values=(10,10,1)
            sizes=(width,width,4)
            for pointers in itertools.permutations((OUT+1,OUT+17,OUT+33)):
                self.mem.write(OUT,b"!"*64)
                self.assertEqual(self.call(name,*pointers),1)
                expected=bytearray(b"!"*64)
                for pointer,size,value in zip(pointers,sizes,values):
                    off=pointer-OUT
                    expected[off:off+size]=value.to_bytes(size,"little")
                self.assertEqual(self.mem.read(OUT,64),expected)
            self.assertEqual(self.call(name,OUT,OUT+width,OUT+2*width),1)
            self.assertEqual(self.mem.read(OUT,width*2+4),struct.pack("<III" if width==4 else "<QQI",10,10,1))
        self.assertEqual(self.errors,[123])

    def test_every_overlap_and_invalid_late_span_before_publication(self):
        self.mem.map(0,32,"rw",b"Z"*32)
        self.mem.map(0x3000,16,"r",b"S"*16)
        self.mem.map(0x4000,3,"rw",b"A"*3)
        self.mem.map(0x4003,8,"rw",b"B"*8)
        for name,width in zip(NAMES,(4,8)):
            sizes=(width,width,4)
            for i,j in itertools.combinations(range(3),2):
                for delta in range(1-sizes[j],sizes[i]):
                    pointers=[OUT,OUT+32,OUT+64]
                    pointers[j]=pointers[i]+delta
                    self.mem.write(OUT-8,b"!"*96)
                    self.assertEqual(self.call(name,*pointers),0)
                    self.assertEqual(self.errors[-1],87)
                    self.assertEqual(self.mem.read(OUT-8,96),b"!"*96)
            for i in range(3):
                for bad in (0,-1,True,1.0,0x3000,0x4000,U64,1<<64,0x2001-sizes[i]):
                    pointers=[OUT,OUT+32,OUT+64]
                    pointers[i]=bad
                    self.assertEqual(self.call(name,*pointers),0)
                    self.assertEqual(self.errors[-1],87)
                    self.assertEqual(self.mem.read(OUT-8,96),b"!"*96)
        self.assertEqual(self.mem.read(0,32),b"Z"*32)
        self.assertEqual(self.mem.read(0x3000,16),b"S"*16)
        self.assertEqual(self.mem.read(0x4000,3),b"A"*3)
        self.assertEqual(self.mem.read(0x4003,8),b"B"*8)

    def test_write_only_exact_top_and_missing_memory(self):
        self.mem.map(U64-19,20,"rw",b"?"*20)
        self.mem.map(0x5000,24,"w")
        for name,width in zip(NAMES,(4,8)):
            ptr=U64-(2*width+4)+1
            self.assertEqual(self.call(name,ptr,ptr+width,ptr+2*width),1)
            self.assertEqual(self.mem.read(ptr,2*width+4),struct.pack("<III" if width==4 else "<QQI",10,10,1))
            self.assertEqual(self.call(name,0x5000,0x5000+width,0x5000+2*width),1)
            api=clock_services(self.cpu,set_last_error=self.errors.append)
            self.assertEqual(api["kernel32.dll",name](OUT,OUT+16,OUT+32),0)
            self.assertEqual(self.errors[-1],87)

    def test_invariant_during_utc_elapsed_and_idle_jumps(self):
        rng=random.Random(92039)
        for n in (0,1,999,1000,2**32,2**48,U64,*(rng.getrandbits(64) for _ in range(2048))):
            self.cpu.tsc=n
            for name,width in zip(NAMES,(4,8)):
                self.assertEqual(self.call(name,OUT,OUT+8,OUT+16),1)
                self.assertEqual(int.from_bytes(self.mem.read(OUT,width),"little"),10)
                self.assertEqual(int.from_bytes(self.mem.read(OUT+8,width),"little"),10)
                self.assertEqual(self.mem.read(OUT+16,4),struct.pack("<I",1))
                self.assertEqual(self.cpu.tsc,n)
            self.call("QueryPerformanceFrequency",OUT+24)
            self.assertEqual(int.from_bytes(self.mem.read(OUT+24,8),"little")*10,10_000_000)
        self.cpu.tsc=37
        scheduler=Scheduler(self.mem,self.cpu)
        self.api=clock_services(self.cpu,scheduler,self.mem,set_last_error=self.errors.append)
        self.call("GetSystemTimeAsFileTime",OUT+32)
        first=int.from_bytes(self.mem.read(OUT+32,8),"little")
        scheduler.advance_idle(50_037)
        self.call("GetSystemTimeAsFileTime",OUT+32)
        self.assertEqual(int.from_bytes(self.mem.read(OUT+32,8),"little")-first,500_000)
        for name,width in zip(NAMES,(4,8)):
            self.assertEqual(self.call(name,OUT,OUT+8,OUT+16),1)
            self.assertEqual(int.from_bytes(self.mem.read(OUT,width),"little"),10)
        self.assertEqual(scheduler.idle_ticks,50_000)
        self.assertEqual(self.cpu.tsc,50_037)
        self.assertEqual(self.errors,[123])

    def test_repeated_named_imports_four_engines(self):
        for name,width in zip(NAMES,(4,8)):
            self.assertIn(("kernel32.dll",name),clock_service_placeholders())
            code=bytearray.fromhex("48 83 ec 28")
            def rel(op,target):
                code.extend(bytes.fromhex(op))
                code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
            for group in range(2):
                base=0x3100+group*0x20
                rel("48 8d 0d",base)
                rel("48 8d 15",base+width)
                rel("4c 8d 05",base+2*width)
                rel("ff 15",0x2200+group*0x40)
                rel("89 05",0x3180+group*4)
            code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
            image,_=fixture("kernel32.dll",(name,),bytes(code))
            with self.assertRaises(PEExecutionError):
                create_pe_cpu(image)
            for backend in backends():
                cpu=create_pe_cpu(image,return_from_entry=True,win32_clock=True,backend=backend)
                try:
                    cpu.memory.write(IMAGE_BASE+0x3100,b"!"*64)
                    cpu.run(1000)
                    record=struct.pack("<III" if width==4 else "<QQI",10,10,1)
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100,64),(record+b"!"*(32-len(record)))*2)
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3180,8),struct.pack("<II",1,1))
                finally:
                    if cpu.native_runner is not None:
                        cpu.native_runner.close()
