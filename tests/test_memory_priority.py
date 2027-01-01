"""Descriptive memory-priority metadata for synthetic threads and processes."""
import random
import struct
import unittest

from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_threads import make_cpu, IMAGE_BASE, THREAD_FN_RVA
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.threads import CURRENT_THREAD, CURRENT_PROCESS, thread_services

OUT = IMAGE_BASE+0x3100
HIGH = 0xfeedcafe00000000
MAX = (1<<64)-1
GT, ST = "GetThreadInformation", "SetThreadInformation"
GP, SP = "GetProcessInformation", "SetProcessInformation"


class MemoryPriorityTests(unittest.TestCase):
    def setUp(self):
        self.cpu = make_cpu()
        self.scheduler = self.cpu.scheduler
        self.api = thread_services(self.scheduler)

    def call(self, name, *args):
        return self.api["kernel32.dll",name](*args)

    def worker(self, suspended=False):
        return self.call("CreateThread",0,0,IMAGE_BASE+THREAD_FN_RVA,0,4 if suspended else 0)

    def get(self, name, handle):
        self.cpu.memory.write(OUT,b"!"*8)
        self.assertEqual(self.call(name,handle,HIGH,OUT+1,HIGH|4),1)
        data = self.cpu.memory.read(OUT,8)
        self.assertEqual(data[:1]+data[5:],b"!"*4)
        return int.from_bytes(data[1:5],"little")

    def set_value(self, name, handle, value):
        self.cpu.memory.write(OUT+1,struct.pack("<I",value))
        return self.call(name,handle,HIGH,OUT+1,HIGH|4)

    def test_inheritance_including_new_workers_and_independent_overrides(self):
        a,b = self.worker(),self.worker(True)
        self.call("SetLastError",173)
        self.assertEqual(self.get(GP,CURRENT_PROCESS),5)
        self.assertEqual([self.get(GT,h) for h in (CURRENT_THREAD,a,b)],[5]*3)
        self.assertEqual(self.set_value(ST,a,2),1)
        self.assertEqual(self.set_value(SP,CURRENT_PROCESS,3),1)
        c = self.worker(True)
        self.assertEqual([self.get(GT,h) for h in (CURRENT_THREAD,a,b,c)],[3,2,3,3])
        self.assertEqual(self.set_value(ST,b,3),1)  # explicit even at default
        self.assertEqual(self.set_value(SP,CURRENT_PROCESS,1),1)
        self.assertEqual([self.get(GT,h) for h in (CURRENT_THREAD,a,b,c)],[1,2,3,1])
        self.assertEqual(self.get(GP,CURRENT_PROCESS),1)
        self.assertEqual(self.get(GT,self.worker()),1)
        self.assertEqual(self.call("GetLastError"),173)

    def test_seeded_five_value_reference_ledger(self):
        rng = random.Random(90140)
        handles = [CURRENT_THREAD]+[self.worker(True) for _ in range(6)]
        expected = [5]*7
        overrides = [False]*7
        process_default = 5
        for _ in range(4096):
            i = rng.randrange(7)
            n = rng.randrange(1,6)
            action = rng.randrange(4)
            self.call("SetLastError",173)
            if action == 0:
                self.assertEqual(self.set_value(ST,handles[i],n),1)
                expected[i],overrides[i] = n,True
            elif action == 1:
                self.assertEqual(self.set_value(SP,CURRENT_PROCESS,n),1)
                process_default = n
                expected = [old if override else n for old,override in zip(expected,overrides)]
            elif action == 2:
                self.assertEqual(self.set_value(ST,handles[i],rng.choice((0,6,0xffffffff))),0)
                self.assertEqual(self.call("GetLastError"),87)
                self.call("SetLastError",173)
            self.assertEqual(self.get(GP,CURRENT_PROCESS),process_default)
            self.assertEqual([self.get(GT,h) for h in handles],expected)
            self.assertEqual(self.call("GetLastError"),173)
        self.assertEqual(self.get(GT,self.worker(True)),process_default)

    def test_lifetime_closed_live_and_exited_inherited_history(self):
        a,b = self.worker(),self.worker(True)
        self.assertEqual(self.set_value(SP,CURRENT_PROCESS,2),1)
        self.assertTrue(self.scheduler.switch())
        self.assertEqual(self.scheduler.index,1)
        self.scheduler.exit_current(12)
        self.assertTrue(self.scheduler.switch())
        self.assertEqual(self.scheduler.index,0)
        self.assertEqual(self.get(GT,a),2)
        self.assertEqual(self.set_value(ST,a,3),0)
        self.assertEqual(self.call("GetLastError"),6)
        self.assertEqual(self.call("CloseHandle",b),1)
        self.assertEqual(self.set_value(SP,CURRENT_PROCESS,4),1)
        self.assertEqual(self.get(GT,a),2)
        self.assertEqual(self.scheduler.threads[2].memory_priority,4)
        self.assertEqual(self.call(GT,b,0,OUT,4),0)
        self.assertEqual(self.call("GetLastError"),6)
        self.assertEqual(self.get(GT,CURRENT_THREAD),4)

    def test_exact_input_output_spans_and_unsupported_classes(self):
        mem = self.cpu.memory
        mem.map(0x200000,3,"rw",b"123")
        mem.map(0x200003,1,"rw",b"4")
        mem.map(0x210000,4,"r",struct.pack("<I",2))
        mem.map(0x220000,4,"w",b"!!!!")
        mem.map(MAX-3,4,"rw",struct.pack("<I",3))
        mem.map(0,4,"rw",struct.pack("<I",5))
        for get,setter,h,wrong in ((GT,ST,CURRENT_THREAD,CURRENT_PROCESS),(GP,SP,CURRENT_PROCESS,CURRENT_THREAD)):
            self.assertEqual(self.call(setter,h,0,0x210000,4),1)
            for bad in (0,-1,None,[],True,float(h),wrong):
                self.assertEqual(self.call(get,bad,0,OUT,4),0)
                self.assertEqual(self.call(setter,bad,0,OUT,4),0)
                self.assertEqual(self.call("GetLastError"),6)
            for cls in (1,2,3,4,0xffffffff,-1,MAX+1,None,True):
                for f in (get,setter):
                    mem.write(OUT,b"!"*8)
                    self.assertEqual(self.call(f,h,cls,OUT,4),0)
                    self.assertEqual(self.call("GetLastError"),87)
                    self.assertEqual(mem.read(OUT,8),b"!"*8)
            for size in (0,3,5,-1,MAX+1,True):
                self.assertEqual(self.call(get,h,0,OUT,size),0)
                self.assertEqual(self.call(setter,h,0,OUT,size),0)
            for ptr in (0,0x200000,MAX-2,MAX+1,None,True):
                self.assertEqual(self.call(get,h,0,ptr,4),0)
                self.assertEqual(self.call(setter,h,0,ptr,4),0)
            self.assertEqual(self.call(get,h,0,0x210000,4),0)
            self.assertEqual(self.call(setter,h,0,0x220000,4),0)
            self.assertEqual(self.call(get,h,0,0x220000,4),1)
            self.assertEqual(self.get(get,h),2)
            mem.write(MAX-3,struct.pack("<I",3))
            self.assertEqual(self.call(setter,h,0,MAX-3,4),1)
            self.assertEqual(self.call(get,h,0,MAX-3,4),1)
            self.assertEqual(mem.read(MAX-3,4),struct.pack("<I",3))
            self.assertEqual(mem.read(0,4),struct.pack("<I",5))
            self.assertEqual(mem.read(0x200000,3),b"123")
            self.assertEqual(mem.read(0x200003,1),b"4")
            self.assertEqual(self.get(get,h),3)

    def test_independent_scheduler_and_memory_metadata(self):
        a,b = self.worker(),self.worker()
        self.call("SetThreadPriority",a,15)
        self.call("SetThreadPriority",b,0xfffffff1)
        self.call("SetPriorityClass",CURRENT_PROCESS,0x80)
        self.call("SetThreadPriorityBoost",a,1)
        self.assertEqual(self.set_value(SP,CURRENT_PROCESS,1),1)
        self.assertEqual(self.set_value(ST,a,5),1)
        for _ in range(20):
            for index in (1,2,0):
                self.assertTrue(self.scheduler.switch())
                self.assertEqual(self.scheduler.index,index)
                self.assertEqual(self.get(GT,CURRENT_THREAD),5 if index==1 else 1)
                self.scheduler.account_dispatch()
        self.assertEqual([t.execution_ticks for t in self.scheduler.threads],[20]*3)
        self.assertEqual(self.call("GetThreadPriority",a),15)
        self.assertEqual(self.call("GetThreadPriority",b),0xfffffff1)
        self.assertEqual(self.call("GetPriorityClass",CURRENT_PROCESS),0x80)
        self.assertTrue(self.scheduler.threads[1].priority_boost_disabled)
        other = make_cpu()
        api=thread_services(other.scheduler)
        self.assertEqual(api["kernel32.dll",GP](CURRENT_PROCESS,0,OUT,4),1)
        self.assertEqual(other.memory.read(OUT,4),struct.pack("<I",5))

    def test_repeated_named_iats_four_args_across_engines(self):
        names = (SP,GT,ST,GP)
        code = bytearray.fromhex("48 83 ec 28")
        def rel(op,target):
            code.extend(bytes.fromhex(op))
            code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        def call(index,handle,pointer,group):
            code.extend(bytes.fromhex("48 b9")+struct.pack("<Q",handle))
            code.extend(bytes.fromhex("31 d2"))
            rel("4c 8d 05",pointer)
            code.extend(bytes.fromhex("41 b9 04 00 00 00"))
            rel("ff 15",0x2200+0x40*group+8*index)
        call(0,CURRENT_PROCESS,0x3160,0)
        call(1,CURRENT_THREAD,0x3100,0)
        call(2,CURRENT_THREAD,0x3164,0)
        call(1,CURRENT_THREAD,0x3104,1)
        call(3,CURRENT_PROCESS,0x3108,0)
        call(0,CURRENT_PROCESS,0x3168,1)
        call(3,CURRENT_PROCESS,0x310c,1)
        call(1,CURRENT_THREAD,0x3110,0)
        code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
        image,_=fixture("kernel32.dll",names,bytes(code))
        with self.assertRaises(PEExecutionError):create_pe_cpu(image,return_from_entry=True)
        for backend in backends():
            cpu=create_pe_cpu(image,win32_threads=True,return_from_entry=True,backend=backend)
            try:
                cpu.memory.write(IMAGE_BASE+0x3160,struct.pack("<3I",2,4,1))
                cpu.run(1000)
                self.assertEqual(struct.unpack("<5I",cpu.memory.read(OUT,20)),(2,4,2,1,4))
                self.assertEqual(cpu.scheduler.memory_priority,1)
                self.assertEqual(cpu.scheduler.threads[0].memory_priority,4)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
