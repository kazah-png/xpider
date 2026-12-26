"""One implicit fiber per cooperative thread, with independent slot indexes."""
import random
import struct
import tempfile
import unittest
from pathlib import Path

from pe_loader import parse_pe
from tests.test_cli import run_cli
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image
from tests.test_win32_tls import make_thread_tls_pe
from xpider_emu.cpu import CPU
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.threads import Scheduler, thread_services
from xpider_emu import win32_tls

MASK=(1<<64)-1


def dual_guest():
    names=("TlsAlloc","TlsSetValue","TlsGetValue","FlsAlloc","FlsSetValue","FlsGetValue",
           "FlsFree","GetLastError","SetLastError")
    base,out=0x140000000,0x3100
    code=bytearray()
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(name):rel("ff 15",0x20d0+names.index(name)*8)
    def record(idx):rel("48 89 05",out+idx*8)
    emit("48 83 ec 38 b9 63 00 00 00")
    call("SetLastError")
    emit("48 c7 c1 01 00 00 00")
    call("FlsAlloc");record(0)
    call("GetLastError");record(1)
    call("TlsAlloc");record(2);emit("89 c3")
    emit("31 c9");call("FlsAlloc");record(3);emit("89 c6")
    emit("89 d9 48 ba 11 22 33 44 55 66 77 88")
    call("TlsSetValue")
    emit("89 f1 48 ba ff ee dd cc bb aa 99 88")
    call("FlsSetValue")
    emit("89 d9");call("TlsGetValue");record(4)
    emit("89 f1");call("FlsGetValue");record(5)
    call("GetLastError");record(6)
    emit("89 f1");call("FlsFree");record(7)
    emit("89 f1");call("FlsGetValue");record(8)
    call("GetLastError");record(9)
    emit("89 d9");call("TlsGetValue");record(10)
    emit("48 83 c4 38 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2120,0x20d0)
    data[0x520:0x52d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x2140+0x20*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4d0+i*8,rva)
        at=0x400+rva-0x2000
        raw=b"\0\0"+name.encode("ascii")+b"\0";data[at:at+len(raw)]=raw
    return data


class FlsTests(unittest.TestCase):
    def setUp(self):
        self.table=win32_tls.TlsTable()
        self.thread=0;self.errors=[77]*8

    def error(self,code):self.errors[self.thread]=code

    def services(self):
        api=win32_tls.fls_services(self.table,current_thread=lambda:self.thread,set_last_error=self.error)
        return lambda name,*args:api["kernel32.dll",name](*args)

    def test_seeded_process_slots_thread_values_and_error_ledger(self):
        call=self.services()
        rng=random.Random(6317)
        used=set();values=[{} for _ in range(8)]
        errors=[77]*8
        for step in range(2048):
            self.thread=k=rng.randrange(8)
            action=rng.randrange(5);index=rng.randrange(70);arg=index|rng.getrandbits(32)<<32
            if action==0:
                callback=0 if rng.randrange(4) else 1<<32
                if callback:
                    want=0xffffffff;errors[k]=87
                elif len(used)==64:
                    want=0xffffffff;errors[k]=8
                else:
                    want=min(set(range(64))-used);used.add(want)
                got=call("FlsAlloc",callback)
            elif action==1:
                want=int(index in used)
                if want:
                    used.remove(index)
                    for local in values:local.pop(index,None)
                else:errors[k]=87
                got=call("FlsFree",arg)
            elif action==2:
                p=rng.getrandbits(64) if step%5 else 0
                want=int(index in used)
                if want:values[k][index]=p
                else:errors[k]=87
                got=call("FlsSetValue",arg,p)
            elif action==3:
                want=values[k].get(index,0) if index in used else 0
                errors[k]=0 if index in used else 87
                got=call("FlsGetValue",arg)
            else:
                self.table.discard_thread(k);values[k].clear();got=want=None
            self.assertEqual(got,want)
            self.assertEqual(self.errors,errors)
            self.assertEqual(self.table.used,tuple(sorted(used)))
            for t in range(8):
                for i in used:
                    self.assertEqual(self.table.get(i,thread=t),values[t].get(i,0))

    def test_exhaustion_callback_rejection_and_independent_tls_namespace(self):
        call=self.services();tls=win32_tls.tls_services()
        for i in range(64):
            self.assertEqual(call("FlsAlloc",0),i)
            self.assertEqual(tls["kernel32.dll","TlsAlloc"](),i)
            self.assertEqual(call("FlsSetValue",i,100+i),1)
            self.assertEqual(tls["kernel32.dll","TlsSetValue"](i,200+i),1)
        self.assertEqual(call("FlsAlloc",1),0xffffffff);self.assertEqual(self.errors[0],87)
        self.assertEqual(call("FlsAlloc",0),0xffffffff);self.assertEqual(self.errors[0],8)
        self.assertEqual(call("FlsFree",31),1);self.assertEqual(call("FlsAlloc",0),31)
        self.assertEqual(call("FlsGetValue",31),0);self.assertEqual(self.errors[0],0)
        self.assertEqual(tls["kernel32.dll","TlsGetValue"](31),231)
        self.assertEqual(tls["kernel32.dll","TlsFree"](30),1)
        self.assertEqual(call("FlsGetValue",30),130)
        self.assertEqual(call("FlsGetValue",0),100)

    def test_halt_observer_discards_only_exiting_thread_values(self):
        mem=Memory();mem.map(0x1000,0x1000,"rx",b"\xf4");mem.map(0x4000,0x1000,"rw")
        cpu=CPU(mem,rip=0x1000);cpu.gs_base=0x4000
        sched=Scheduler(mem,cpu)
        sched.add_halt_observer(self.table.discard_thread)
        api=win32_tls.fls_services(self.table,current_thread=lambda:sched.index)
        def call(name,*args):return api["kernel32.dll",name](*args)
        i=call("FlsAlloc",0);call("FlsSetValue",i,111)
        self.assertEqual(sched.create_thread(0x1000),2)
        self.assertTrue(sched.switch());self.assertEqual(call("FlsGetValue",i),0)
        call("FlsSetValue",i,222);sched.exit_current(12)
        self.assertTrue(sched.switch())
        self.assertEqual(call("FlsGetValue",i),111)
        self.assertEqual(self.table.get(i,thread=1),0)
        self.assertEqual(self.table.used,(i,))
        self.assertTrue(sched.threads[1].halt_notified)

    def test_guest_two_namespaces_with_nonnull_callback_rejection(self):
        image=parse_pe(dual_guest())
        with self.assertRaises(PEExecutionError):create_pe_cpu(image,win32_threads=True)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,backend=backend,win32_tls=True,win32_threads=True)
            try:
                cpu.run(1000)
                expected=(0xffffffff,87,0,0,0x8877665544332211,
                          0x8899aabbccddeeff,0,1,0,87,0x8877665544332211)
                self.assertEqual(struct.unpack("<11Q",cpu.memory.read(0x140003100,88)),expected)
                self.assertEqual(cpu.fls.used,());self.assertEqual(cpu.tls.used,(0,))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()

    def test_real_guest_worker_slot_independence_and_reuse(self):
        image=parse_pe(make_thread_tls_pe(fls=True))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,backend=backend,win32_tls=True,
                              win32_threads=True,win32_clock=True)
            try:
                cpu.run(1000)
                self.assertEqual(struct.unpack("<6Q",cpu.memory.read(0x140003100,48)),(0,22,11,0,0,0))
                self.assertEqual(cpu.fls.used,())
                self.assertTrue(all(t.halt_notified for t in cpu.scheduler.threads))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()

    def test_cli_preflight_and_execution_are_opt_in(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"fls.exe";path.write_bytes(make_thread_tls_pe(fls=True))
            args=("--win32-threads","--win32-clock")
            self.assertNotEqual(run_cli("check-pe",str(path),*args).returncode,0)
            for command in ("check-pe","run-pe"):
                result=run_cli(command,str(path),*args,"--win32-tls")
                self.assertEqual(result.returncode,0,result.stderr)
