"""Guest-local process class and independently frozen Toolhelp metadata."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_threads import make_cpu, THREAD_FN_RVA
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_sse41_extrema import backends
from xpider_emu.__main__ import resolve_services
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.threads import CURRENT_THREAD, CURRENT_PROCESS, thread_services
from xpider_emu.toolhelp import toolhelp_services


# Independent documented base-priority rows in the seven supported relative levels.
LEVELS=(-15,-2,-1,0,1,2,15)
ROWS={0x40:(1,2,3,4,5,6,15),0x4000:(1,4,5,6,7,8,15),
      0x20:(1,6,7,8,9,10,15),0x8000:(1,8,9,10,11,12,15),
      0x80:(1,11,12,13,14,15,15),0x100:(16,22,23,24,25,26,31)}
HIGH=0xfacebeef00000000
OUT=0x520000


class ProcessPriorityTests(unittest.TestCase):
    def setUp(self):
        self.cpu=make_cpu()
        self.scheduler=self.cpu.scheduler
        self.api=thread_services(self.scheduler)
        self.toolhelp=toolhelp_services(self.cpu.toolhelp,set_last_error=lambda error:
                                         self.call("SetLastError",error))
        self.cpu.memory.map(OUT,600,"rw")

    def call(self,name,*args):return self.api["kernel32.dll",name](*args)
    def query(self,name,*args):return self.toolhelp["kernel32.dll",name](*args)
    def worker(self,suspended=False):
        return self.call("CreateThread",0,0,IMAGE_BASE+THREAD_FN_RVA,0,4 if suspended else 0)
    def set_class(self,value):return self.call("SetPriorityClass",CURRENT_PROCESS,HIGH|value)
    def get_class(self):return self.call("GetPriorityClass",CURRENT_PROCESS)
    def set_thread(self,handle,value):
        return self.call("SetThreadPriority",handle,HIGH|(value&0xffffffff))
    def snapshot(self):return self.query("CreateToolhelp32Snapshot",6,0)
    def records(self,handle,priority,threads):
        row=ROWS[priority]
        for wide,size in (("",304),("W",568)):
            self.cpu.memory.write(OUT,struct.pack("<I",size)+b"!"*580)
            self.assertEqual(self.query("Process32First"+wide,handle,OUT),1)
            rec=self.cpu.memory.read(OUT,size+1)
            self.assertEqual(struct.unpack_from("<I",rec,28)[0],len(threads))
            self.assertEqual(struct.unpack_from("<i",rec,36)[0],row[3])
            self.assertEqual(rec[-1:],b"!")
        for i,(tid,relative) in enumerate(threads):
            self.cpu.memory.write(OUT,struct.pack("<I",28)+b"!"*28)
            self.assertEqual(self.query("Thread32First" if i==0 else "Thread32Next",handle,OUT),1)
            want=struct.pack("<7I",28,0,tid,0x1234,row[LEVELS.index(relative)],0,0)
            self.assertEqual(self.cpu.memory.read(OUT,32),want+b"!"*4)
        self.assertEqual(self.query("Thread32Next",handle,OUT),0)
        self.assertEqual(self.call("GetLastError"),18)

    def test_all_class_relative_pairs_and_new_worker_default(self):
        self.assertEqual(self.get_class(),0x20)
        handles=[CURRENT_THREAD]+[self.worker(True) for _ in range(6)]
        for handle,relative in zip(handles,LEVELS):
            self.assertEqual(self.set_thread(handle,relative),1)
        for value in ROWS:
            self.call("SetLastError",123)
            self.assertEqual(self.set_class(value),1)
            self.assertEqual(self.get_class(),value)
            self.assertEqual(self.call("GetLastError"),123)
            self.assertEqual([self.call("GetThreadPriority",h) for h in handles],
                             [v&0xffffffff for v in LEVELS])
            snap=self.snapshot()
            self.records(snap,value,tuple(enumerate(LEVELS,1)))
            self.assertEqual(self.cpu.toolhelp.close(snap),1)
        a=self.worker(True)
        self.assertEqual(self.call("GetThreadPriority",a),0)
        snap=self.snapshot()
        self.records(snap,0x100,tuple(enumerate(LEVELS+(0,),1)))

    def test_invalid_full_width_and_unimplemented_modes(self):
        self.assertEqual(self.set_class(0x80),1)
        worker=self.worker()
        snap=self.snapshot()
        for handle in (0,CURRENT_THREAD,worker,snap,CURRENT_PROCESS-1,True,1.0,[]):
            self.assertEqual(self.call("GetPriorityClass",handle),0)
            self.assertEqual(self.call("GetLastError"),6)
            self.assertEqual(self.call("SetPriorityClass",handle,0x20),0)
            self.assertEqual(self.call("GetLastError"),6)
        for value in (0,1,0x60,0x120,0x100000,0x200000,0x2000,0xffffffff,
                      -1,1<<64,True,32.0,[]):
            self.assertEqual(self.call("SetPriorityClass",CURRENT_PROCESS,value),0)
            self.assertEqual(self.call("GetLastError"),87)
            self.assertEqual(self.get_class(),0x80)
        self.records(snap,0x80,((1,0),(2,0)))

    def test_frozen_records_closed_and_exited_workers(self):
        a,b=self.worker(),self.worker(True)
        self.set_class(0x40);self.set_thread(a,2);self.set_thread(b,-2)
        old=self.snapshot()
        self.call("CloseHandle",b)
        self.set_class(0x100);middle=self.snapshot()
        self.scheduler.switch();self.scheduler.exit_current(77);self.scheduler.switch()
        self.set_class(0x4000);late=self.snapshot()
        self.records(old,0x40,((1,0),(2,2),(3,-2)))
        self.records(middle,0x100,((1,0),(2,2),(3,-2)))
        self.records(late,0x4000,((1,0),(3,-2)))
        self.assertEqual(self.call("GetThreadPriority",a),2)
        self.assertEqual(self.call("GetThreadPriority",b),0x7fffffff)

    def test_priority_class_has_no_effect_on_schedule_or_boost(self):
        a,b=self.worker(),self.worker()
        self.set_thread(a,-15);self.set_thread(b,15)
        self.call("SetProcessPriorityBoost",CURRENT_PROCESS,1)
        self.call("SetThreadPriorityBoost",a,0)
        for value in tuple(ROWS)*5:
            self.assertEqual(self.set_class(value),1)
            for index in (1,2,0):
                self.assertTrue(self.scheduler.switch())
                self.assertEqual(self.scheduler.index,index)
                self.assertEqual(self.get_class(),value)
            self.assertEqual([t.priority_boost_disabled for t in self.scheduler.threads],[True,False,True])
        self.assertEqual(self.scheduler.priority_boost_disabled,True)
        other=make_cpu()
        try:
            self.assertEqual(thread_services(other.scheduler)["kernel32.dll","GetPriorityClass"](CURRENT_PROCESS),0x20)
        finally:
            if other.native_runner is not None:other.native_runner.close()

    def test_seeded_class_relative_and_snapshot_ledger(self):
        handles=[CURRENT_THREAD]+[self.worker(True) for _ in range(7)]
        ledger=[0]*8;priority=0x20;frozen=[]
        rng=random.Random(9217)
        for _ in range(4096):
            action=rng.randrange(5);idx=rng.randrange(8)
            if action==0:
                priority=rng.choice(tuple(ROWS))
                self.assertEqual(self.set_class(priority),1)
            elif action==1:
                relative=rng.choice(LEVELS)
                self.assertEqual(self.set_thread(handles[idx],relative),1)
                ledger[idx]=relative
            elif action==2 and len(frozen)<16:
                frozen.append((self.snapshot(),priority,tuple(enumerate(ledger,1))))
            elif action==3:
                self.assertEqual(self.set_class(rng.choice((0,0x60,0x180,0x100000))),0)
                self.assertEqual(self.call("GetLastError"),87)
            elif frozen:
                h,p,records=frozen.pop(rng.randrange(len(frozen)))
                self.records(h,p,records);self.assertEqual(self.cpu.toolhelp.close(h),1)
            self.assertEqual(self.get_class(),priority)
            self.assertEqual([self.call("GetThreadPriority",h) for h in handles],
                             [v&0xffffffff for v in ledger])
        for h,p,records in frozen:self.records(h,p,records)


def guest():
    names = ("GetPriorityClass", "SetPriorityClass", "CreateToolhelp32Snapshot",
             "Thread32First", "GetLastError", "SetLastError", "CloseHandle")
    iat = {name: 0x2100+i*8 for i, name in enumerate(names)}
    code = bytearray()

    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s, target):
        emit(s)
        code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))
    def call(name): rel("ff 15", iat[name])
    def save(i): rel("89 05", 0x3100+4*i)
    def current(): emit("48 c7 c1 ff ff ff ff")
    def set_priority(value):
        current()
        emit("48 ba "+(HIGH+(value & 0xFFFFFFFF)).to_bytes(8, "little").hex())
        call("SetPriorityClass")
    def snapshot():
        emit("b9 06 00 00 00 31 d2")
        call("CreateToolhelp32Snapshot")
        emit("48 89 c3")
    def record():
        emit("48 89 d9 48 8d 54 24 20 c7 02 1c 00 00 00")
        call("Thread32First")
        emit("8b 44 24 30")
    emit("48 83 ec 48 b9 7b 00 00 00")
    call("SetLastError")
    current(); call("GetPriorityClass"); save(0)
    set_priority(0x100); save(1)
    snapshot()
    set_priority(0x40); save(2)
    current(); call("GetPriorityClass"); save(3)
    record(); save(4)
    call("GetLastError"); save(5)
    emit("48 89 d9"); call("CloseHandle"); save(6)
    snapshot(); record(); save(7)
    set_priority(3); save(8)
    call("GetLastError"); save(9)
    emit("31 c9"); call("GetPriorityClass"); save(10)
    call("GetLastError"); save(11)
    emit("48 89 d9"); call("CloseHandle")
    emit("48 83 c4 48 31 c0 c3")
    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2180, 0x2100)
    data[0x580:0x58d] = b"kernel32.dll\0"
    for i, name in enumerate(names):
        rva = 0x21c0+0x30*i
        struct.pack_into("<Q", data, 0x480+i*8, rva)
        struct.pack_into("<Q", data, 0x500+i*8, rva)
        start = 0x400+rva-0x2000
        raw = bytes(2)+name.encode("ascii")+bytes(1)
        data[start:start+len(raw)] = raw
    return parse_pe(data)


class ProcessPriorityGuestTests(unittest.TestCase):
    def test_authored_guest_all_execution_selections(self):
        image = guest()
        for name in ("GetPriorityClass", "SetPriorityClass"):
            self.assertIn(("kernel32.dll", name), resolve_services(False, False, True))
            self.assertNotIn(("kernel32.dll", name), resolve_services(False, False, False) or {})
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image, return_from_entry=True)
        for backend in backends():
            for sync in (False, True):
                cpu = create_pe_cpu(image, return_from_entry=True, win32_threads=True,
                                    win32_sync=sync, backend=backend)
                try:
                    cpu.run(1000)
                    self.assertEqual(struct.unpack("<12I", cpu.memory.read(IMAGE_BASE+0x3100, 48)),
                                     (0x20, 1, 1, 0x40, 24, 123, 1, 4, 0, 87, 0, 6))
                    self.assertFalse(cpu.toolhelp._snapshots)
                finally:
                    if cpu.native_runner is not None:
                        cpu.native_runner.close()
