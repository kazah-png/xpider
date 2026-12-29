"""Descriptive process/thread priority boost controls, not host scheduling."""
import random
import struct
import unittest

from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_threads import make_cpu, IMAGE_BASE, THREAD_FN_RVA
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.threads import CURRENT_THREAD, CURRENT_PROCESS, thread_services

OUT = IMAGE_BASE + 0x3100
MAX = (1 << 64)-1
HIGH = 0x5EEDCAFE00000000
GT, ST = "GetThreadPriorityBoost", "SetThreadPriorityBoost"
GP, SP = "GetProcessPriorityBoost", "SetProcessPriorityBoost"


class PriorityBoostTests(unittest.TestCase):
    def setUp(self):
        self.cpu = make_cpu()
        self.scheduler = self.cpu.scheduler
        self.api = thread_services(self.scheduler)

    def call(self, name, *args):
        return self.api["kernel32.dll", name](*args)

    def worker(self, suspended=False):
        return self.call("CreateThread", 0, 0, IMAGE_BASE+THREAD_FN_RVA, 0,
                         4 if suspended else 0)

    def query(self, name, handle):
        self.cpu.memory.write(OUT,b"!"*8)
        self.assertEqual(self.call(name,handle,OUT),1)
        record = self.cpu.memory.read(OUT,8)
        self.assertEqual(record[4:],b"!"*4)
        return int.from_bytes(record[:4],"little")

    def test_process_default_thread_overrides_and_low_dword_bool(self):
        self.call("SetLastError", 173)
        a = self.worker()
        self.assertEqual(self.query(GP,CURRENT_PROCESS),0)
        self.assertEqual(self.query(GT,CURRENT_THREAD),0)
        self.assertEqual(self.query(GT,a),0)
        self.assertEqual(self.call(ST,a,HIGH+0x80000000),1)
        self.assertEqual(self.query(GT,a),1)
        self.assertEqual(self.query(GP,CURRENT_PROCESS),0)
        self.assertEqual(self.call(SP,CURRENT_PROCESS,HIGH+2),1)
        b = self.worker(True)
        self.assertEqual(self.query(GT,b),1)
        self.assertEqual(self.query(GT,CURRENT_THREAD),1)
        self.assertEqual(self.call(ST,b,HIGH),1)
        self.assertEqual(self.query(GT,b),0)
        self.assertEqual(self.query(GP,CURRENT_PROCESS),1)
        self.assertEqual(self.call(SP,CURRENT_PROCESS,HIGH+2),1)
        self.assertEqual(self.query(GT,b),1)
        self.assertEqual(self.call(SP,CURRENT_PROCESS,HIGH),1)
        for h in (CURRENT_THREAD,a,b,self.worker()):
            self.assertEqual(self.query(GT,h),0)
        self.assertEqual(self.call("GetLastError"),173)

    def test_exited_history_and_closed_live_threads(self):
        a,b = self.worker(),self.worker(True)
        self.assertEqual(self.call(ST,a,1),1)
        self.assertTrue(self.scheduler.switch())
        self.scheduler.exit_current(12)
        self.assertTrue(self.scheduler.switch())
        self.assertEqual(self.scheduler.index,0)
        self.assertEqual(self.query(GT,a),1)
        self.assertEqual(self.call(ST,a,0),0)
        self.assertEqual(self.call("GetLastError"),6)
        self.assertEqual(self.call("CloseHandle",b),1)
        self.assertEqual(self.call(SP,CURRENT_PROCESS,0),1)
        self.assertEqual(self.query(GT,a),1)
        self.assertFalse(self.scheduler.threads[2].priority_boost_disabled)
        self.assertEqual(self.call(SP,CURRENT_PROCESS,1),1)
        self.assertTrue(self.scheduler.threads[2].priority_boost_disabled)
        self.assertEqual(self.call("CloseHandle",a),1)
        for h in (a,b):
            self.assertEqual(self.call(GT,h,OUT),0)
            self.assertEqual(self.call(ST,h,0),0)
            self.assertEqual(self.call("GetLastError"),6)

    def test_seeded_process_and_thread_ledger(self):
        rng = random.Random(0xB0057)
        handles = [CURRENT_THREAD]+[self.worker(True) for _ in range(6)]
        ledger = [False]*7
        process = False
        for _ in range(4096):
            i = rng.randrange(7)
            action = rng.randrange(4)
            self.call("SetLastError",173)
            if action == 0:
                value = rng.getrandbits(64) if rng.randrange(2) else HIGH
                self.assertEqual(self.call(ST,handles[i],value),1)
                ledger[i] = bool(value & 0xffffffff)
            elif action == 1:
                value = rng.getrandbits(64) if rng.randrange(2) else HIGH
                self.assertEqual(self.call(SP,CURRENT_PROCESS,value),1)
                process = bool(value & 0xffffffff)
                ledger = [process]*7
            elif action == 2:
                self.assertEqual(self.call(ST,handles[i],MAX+1),0)
                self.assertEqual(self.call("GetLastError"),87)
                self.call("SetLastError",173)
            self.assertEqual(self.query(GP,CURRENT_PROCESS),process)
            self.assertEqual([self.query(GT,h) for h in handles],ledger)
            self.assertEqual(self.call("GetLastError"),173)
        self.assertEqual(self.query(GT,self.worker(True)),process)

    def test_exact_output_span_and_invalid_handle_first(self):
        mem = self.cpu.memory
        mem.map(0x200000,3,"rw",b"123")
        mem.map(0x200003,1,"rw",b"4")
        mem.map(MAX-3,4,"rw",b"XXXX")
        mem.map(0,4,"rw",b"Zero")
        for get,setter,h,wrong in ((GT,ST,CURRENT_THREAD,CURRENT_PROCESS),(GP,SP,CURRENT_PROCESS,CURRENT_THREAD)):
            self.assertEqual(self.call(setter,h,1),1)
            for bad in (0,-1,None,[],True,float(h),wrong):
                mem.write(OUT,b"!"*8)
                self.assertEqual(self.call(get,bad,OUT),0)
                self.assertEqual(self.call(setter,bad,MAX+1),0)
                self.assertEqual(self.call("GetLastError"),6)
                self.assertEqual(mem.read(OUT,8),b"!"*8)
            for bad in (0,True,None,-1,IMAGE_BASE,0x200000,MAX-2,MAX+1):
                self.assertEqual(self.call(get,h,bad),0)
                self.assertEqual(self.call("GetLastError"),87)
            for bad in (True,None,-1,MAX+1,1.0,[]):
                self.assertEqual(self.call(setter,h,bad),0)
                self.assertEqual(self.call("GetLastError"),87)
            self.assertEqual(self.call(get,h,MAX-3),1)
            self.assertEqual(mem.read(MAX-3,4),b"\x01\0\0\0")
            self.assertEqual(mem.read(0,4),b"Zero")
            self.assertEqual(mem.read(0x200000,3),b"123")
            self.assertEqual(mem.read(0x200003,1),b"4")

    def test_no_round_robin_priority_or_accounting_changes(self):
        a,b = self.worker(),self.worker()
        self.call("SetThreadPriority",a,15)
        self.call("SetThreadPriority",b,0xfffffff1)
        self.assertEqual(self.call(SP,CURRENT_PROCESS,1),1)
        for i in range(20):
            for index in (1,2,0):
                self.assertTrue(self.scheduler.switch())
                self.assertEqual(self.scheduler.index,index)
                self.assertEqual(self.query(GT,CURRENT_THREAD),1)
                self.scheduler.account_dispatch()
        self.assertEqual([thread.execution_ticks for thread in self.scheduler.threads],[20]*3)
        self.assertEqual(self.call("GetThreadPriority",a),15)
        self.assertEqual(self.call("GetThreadPriority",b),0xfffffff1)
        other = make_cpu()
        try:
            api = thread_services(other.scheduler)
            self.assertEqual(api["kernel32.dll",GP](CURRENT_PROCESS,OUT),1)
            self.assertEqual(other.memory.read(OUT,4),bytes(4))
        finally:
            if other.native_runner is not None:
                other.native_runner.close()

    def test_repeated_named_iats_all_cpu_selections(self):
        names = (SP,GT,ST,GP)
        code = bytearray.fromhex("48 83 ec 28")
        def rel(op,target):
            code.extend(bytes.fromhex(op))
            code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        def arg(handle):
            code.extend(bytes.fromhex("48 b9")+struct.pack("<Q",handle))
        def set_value(index,handle,val,group):
            arg(handle)
            code.extend(bytes.fromhex("48 ba")+struct.pack("<Q",val))
            rel("ff 15",0x2200+0x40*group+8*index)
        def get(index,handle,out,group):
            arg(handle);rel("48 8d 15",out)
            rel("ff 15",0x2200+0x40*group+8*index)
        set_value(0,CURRENT_PROCESS,HIGH+1,0)
        get(1,CURRENT_THREAD,0x3100,0)
        set_value(2,CURRENT_THREAD,HIGH,0)
        get(1,CURRENT_THREAD,0x3104,1)
        get(3,CURRENT_PROCESS,0x3108,0)
        set_value(0,CURRENT_PROCESS,HIGH,1)
        get(3,CURRENT_PROCESS,0x310c,1)
        set_value(2,CURRENT_THREAD,HIGH+1,1)
        get(1,CURRENT_THREAD,0x3110,0)
        code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
        image,_ = fixture("kernel32.dll",names,bytes(code))
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,return_from_entry=True)
        for backend in backends():
            cpu = create_pe_cpu(image,win32_threads=True,return_from_entry=True,backend=backend)
            try:
                cpu.run(1000)
                self.assertEqual(struct.unpack("<5I",cpu.memory.read(OUT,20)),(1,0,1,0,1))
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
