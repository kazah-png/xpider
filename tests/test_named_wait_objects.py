"""One bounded guest-process namespace, distinct handles and shared wait state."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from tests.test_sse41_extrema import backends
from xpider_emu.cpu import CPU
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.sync import (Blocked, EventTable, MAX_OBJECTS, WAIT_ABANDONED_0,
                             WAIT_TIMEOUT, WAIT_FAILED, event_services)
from xpider_emu.threads import Scheduler

PTR = 0x1800
BASE = 0x140000000
RESULT = 0x3100
NAME = 0x3180
KINDS = (
    ("CreateEventW","OpenEventW",0x1f0003,(0,0,0)),
    ("CreateMutexW","OpenMutexW",0x1f0001,(0,0)),
    ("CreateSemaphoreW","OpenSemaphoreW",0x1f0003,(0,1,2)),
    ("CreateWaitableTimerW","OpenWaitableTimerW",0x1f0003,(0,0)),
)


class NamedObjectTests(unittest.TestCase):
    def setUp(self):
        self.mem=Memory()
        self.mem.map(0x1000,0x1000,"rw")
        self.cpu=CPU(self.mem,rip=0x1000)
        self.scheduler=Scheduler(self.mem,self.cpu)
        self.table=EventTable(self.scheduler)
        self.error=123
        self.api=event_services(self.table,self.mem,set_last_error=self.set_error)

    def set_error(self,value):
        self.error=value

    def call(self,name,*args):
        return self.api["kernel32.dll",name](*args)

    def at(self,name):
        self.mem.write(PTR,name+b"\0\0")
        return PTR

    def create(self,kind,name,args=None):
        create,_,_,defaults=KINDS[kind]
        return self.call(create,*(defaults if args is None else args),self.at(name))

    def open(self,kind,name):
        _,opener,access,_=KINDS[kind]
        return self.call(opener,access,0,self.at(name))

    def test_seeded_namespace_and_handle_lifetime_ledger(self):
        rng=random.Random(0x4e414d45)
        names=[s.encode("utf-16le") for s in ("a","A","b","B","señal","😀","z")]+[b"\x00\xd8"]
        ledger={}; handles={}; last_handle=0
        for n in range(2048):
            name=rng.choice(names);kind=rng.randrange(4);op=rng.randrange(4)
            self.error=0x1234
            if op==0 or op==1:
                old=ledger.get(name)
                error=(6 if old is not None and old[0]!=kind else
                       2 if op==1 and old is None else
                       8 if len(handles)==MAX_OBJECTS else
                       183 if op==0 and old is not None else
                       0 if op==0 else 0x1234)
                handle=self.create(kind,name) if op==0 else self.open(kind,name)
                self.assertEqual(self.error,error,(kind,name,op,old))
                if error in (6,2,8):
                    self.assertEqual(handle,0)
                else:
                    last_handle+=1
                    self.assertEqual(handle,last_handle)
                    if old is None:ledger[name]=(kind,set())
                    ledger[name][1].add(handle);handles[handle]=name
            elif op==2 and handles:
                handle=rng.choice(tuple(handles))
                self.assertEqual(self.call("CloseHandle",handle),1)
                name=handles.pop(handle);ledger[name][1].remove(handle)
                if not ledger[name][1]:del ledger[name]
                self.assertIsNone(self.table.get(handle))
            else:
                self.assertEqual(self.call("CloseHandle",last_handle+1),0)
            for name,(kind,aliases) in ledger.items():
                objects=[self.table.get(h) for h in aliases]
                self.assertTrue(all(o is objects[0] for o in objects))
            self.assertEqual(len(self.table._objects),len(handles))
            self.assertEqual(len(self.table._names),len(ledger))

    def test_shared_event_mutex_semaphore_timer_and_creation_parameters(self):
        e=self.create(0,b"e\0");e2=self.create(0,b"e\0",(0,1,1))
        self.assertEqual(self.error,183)
        self.assertFalse(self.table.get(e).manual_reset)
        self.assertEqual(self.table.wait(e2),WAIT_TIMEOUT)
        self.assertEqual(self.call("SetEvent",e),1)
        self.assertEqual(self.table.wait(e2),0)
        self.assertEqual(self.table.wait(e),WAIT_TIMEOUT)
        m=self.create(1,b"m\0");m2=self.create(1,b"m\0",(0,1))
        self.assertIsNone(self.table.get(m).owner)
        self.assertEqual(self.table.wait(m2),0)
        self.assertEqual(self.table.wait(m),0)
        self.assertEqual(self.table.get(m).recursion,2)
        self.assertEqual(self.call("ReleaseMutex",m2),1)
        self.assertEqual(self.call("ReleaseMutex",m),1)
        s=self.create(2,b"s\0")
        s2=self.create(2,b"s\0",(0,-1,0))
        self.assertEqual(self.error,183)
        self.assertEqual((self.table.get(s).count,self.table.get(s).maximum),(1,2))
        self.assertEqual(self.table.wait(s2),0)
        self.assertEqual(self.table.wait(s),WAIT_TIMEOUT)
        self.assertEqual(self.call("ReleaseSemaphore",s2,2,0),1)
        self.assertEqual(self.table.wait(s),0)
        self.assertEqual(self.table.wait(s2),0)
        t=self.create(3,b"t\0");t2=self.create(3,b"t\0",(0,1))
        self.assertFalse(self.table.get(t).manual_reset)
        self.assertEqual(self.table.set_timer(t,-19,1),1)
        self.cpu.tsc=2
        self.assertEqual(self.table.wait(t2),0)
        self.assertEqual(self.table.wait(t),WAIT_TIMEOUT)
        self.assertEqual(self.table.get(t).deadline,1002)
        self.assertEqual(self.table.cancel_timer(t2),1)
        self.assertIsNone(self.table.get(t).deadline)
        for h in (e,m,s,t):
            self.assertEqual(self.call("CloseHandle",h),1)
        for kind,name,alias in ((0,b"e\0",e2),(1,b"m\0",m2),(2,b"s\0",s2),(3,b"t\0",t2)):
            opened=self.open(kind,name)
            self.assertIs(self.table.get(opened),self.table.get(alias))
            self.assertEqual(self.call("CloseHandle",alias),1)
            self.assertEqual(self.call("CloseHandle",opened),1)
            self.assertEqual(self.open(kind,name),0)
            self.assertEqual(self.error,2)

    def test_alias_waits_and_abandonment(self):
        event=self.create(0,b"e\0")
        alias=self.open(0,b"e\0")
        self.scheduler.create_thread(0x1000)
        with self.assertRaises(Blocked):self.table.wait(event,10)
        self.assertEqual(self.scheduler.index,1)
        # Conservatively refuse to close either alias while registered.
        self.assertEqual(self.table.close(event),0)
        self.assertEqual(self.table.close(alias),0)
        self.assertEqual(self.call("SetEvent",alias),1)
        self.assertTrue(self.scheduler.switch())
        self.assertEqual(self.table.wait(event,10),0)
        self.assertEqual(self.table.wait(alias),WAIT_TIMEOUT)
        m=self.create(1,b"m\0");other=self.open(1,b"m\0")
        self.assertEqual(self.table.wait(m),0)
        self.table.abandon_thread(self.scheduler.index)
        self.assertEqual(self.table.wait(other),WAIT_ABANDONED_0)
        self.assertEqual(self.table.wait(m),0)
        s=self.create(2,b"s\0");s2=self.open(2,b"s\0")
        self.mem.write(0x1000,struct.pack("<QQ",s,s2))
        for all_flag in (0,1):
            self.assertEqual(self.call("WaitForMultipleObjects",2,0x1000,all_flag,0),WAIT_FAILED)
            self.assertEqual(self.error,87)
            self.assertEqual(self.table.wait_multiple((s,s2),bool(all_flag)),WAIT_FAILED)
            self.assertEqual(self.table.get(s).count,1)

    def test_checked_names_access_flags_and_exact_spans(self):
        # Case-sensitive exact units, even an isolated surrogate.
        for raw in (b"a\0",b"A\0",b"\x00\xd8"):
            h=self.create(0,raw)
            self.assertNotEqual(h,0)
            alias=self.open(0,raw)
            self.assertIs(self.table.get(h),self.table.get(alias))
        for raw in (b"", "Global\\X".encode("utf-16le"),
                    "Local\\X".encode("utf-16le"),b"q\0"*260):
            self.assertEqual(self.create(0,raw),0)
            self.assertEqual(self.error,87)
        maximum=b"z\0"*259
        self.assertNotEqual(self.create(0,maximum),0)
        self.mem.write(0x1ffe,b"x\0") # missing terminator
        for pointer in (0x1ffe,0x2000,1<<64,0xffffffffffffffff,-1):
            self.assertEqual(self.call("CreateEventW",0,0,0,pointer),0)
            self.assertEqual(self.error,87)
        self.mem.map(0x3000,4,"r",b"k\0\0\0")
        h=self.call("CreateEventW",0,0,1,0x3000)
        self.assertNotEqual(h,0)
        self.mem.map(0x4000,4,"w",b"k\0\0\0")
        self.assertEqual(self.call("CreateEventW",0,0,1,0x4000),0)
        for kind,(create,opener,access,args) in enumerate(KINDS):
            ptr=self.at(b"q\0q\0")
            for bad_access,inherit in ((0,0),(access,1),(access^1,0)):
                self.assertEqual(self.call(opener,bad_access,inherit,ptr),0)
                self.assertEqual(self.error,87)
            self.assertEqual(self.call(create,1,*args[1:],ptr),0)
            self.assertEqual(self.error,87)
            self.assertNotEqual(self.call(create,*args,ptr),0)
            self.assertNotEqual(self.call(opener,access+(1<<32),1<<32,ptr),0)
            for other in range(4):
                if other==kind:continue
                self.assertEqual(self.create(other,b"q\0q\0"),0)
                self.assertEqual(self.error,6)
            for h,name in list(self.table._objects.items()):
                if name is self.table._names[b"q\0q\0"]:
                    self.table.close(h)

    def test_capacity_and_process_isolation(self):
        name=b"c\0"
        original=self.create(0,name)
        aliases=[self.open(0,name) for _ in range(MAX_OBJECTS-1)]
        self.assertEqual(self.open(0,name),0);self.assertEqual(self.error,8)
        self.assertEqual(self.create(0,name),0);self.assertEqual(self.error,8)
        self.assertEqual(self.create(1,name),0);self.assertEqual(self.error,6)
        self.assertEqual(self.create(2,b"s\0",(0,2,1)),0);self.assertEqual(self.error,87)
        self.table.close(original)
        fresh=self.open(0,name)
        self.assertGreater(fresh,max(aliases))
        self.assertIs(self.table.get(fresh),self.table.get(aliases[0]))
        other=EventTable(Scheduler(self.mem,CPU(self.mem,rip=0x1000)))
        self.assertEqual(other.named_open(type(self.table.get(fresh)),name),(0,2))
        self.assertEqual(self.table.wait(fresh),WAIT_TIMEOUT)


def guest():
    names=("CreateEventW","OpenEventW","GetLastError","SetEvent",
           "WaitForSingleObject","CloseHandle")
    iat={name:0x20c0+i*8 for i,name in enumerate(names)}
    code=bytearray()
    def emit(hexstr):code.extend(bytes.fromhex(hexstr))
    def rel(prefix,target):
        emit(prefix);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(name):rel("ff 15",iat[name])
    def record(i):rel("89 05",RESULT+4*i)
    def create():
        emit("31 c9 31 d2 45 31 c0");rel("4c 8d 0d",NAME);call("CreateEventW")
    def open_event():
        emit("b9 03 00 1f 00 31 d2");rel("4c 8d 05",NAME);call("OpenEventW")
    emit("48 83 ec 28")
    create();emit("48 89 c3");record(0)
    create();emit("48 89 c6");record(1)
    call("GetLastError");record(2)
    open_event();emit("48 89 c7");record(3)
    emit("48 89 d9");call("SetEvent");record(4)
    emit("48 89 d9");call("CloseHandle");record(5)
    emit("48 89 f1 31 d2");call("WaitForSingleObject");record(6)
    emit("48 89 f9 31 d2");call("WaitForSingleObject");record(7)
    emit("48 89 f1");call("CloseHandle");record(8)
    emit("48 89 f9");call("CloseHandle");record(9)
    open_event();record(10);call("GetLastError");record(11)
    emit("48 83 c4 28 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2100,0x20c0)
    data[0x500:0x50d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x2120+0x20*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4c0+i*8,rva)
        at=0x400+rva-0x2000
        raw=bytes(2)+name.encode("ascii")+bytes(1)
        data[at:at+len(raw)]=raw
    return data


class NamedObjectGuestTests(unittest.TestCase):
    def test_guest_creates_opens_signals_and_closes_all_backends(self):
        image=parse_pe(guest())
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,win32_sync=True,
                              win32_threads=True,backend=backend)
            try:
                cpu.memory.write(BASE+NAME,"demo".encode("utf-16le")+b"\0\0")
                cpu.run(max_steps=1000)
                self.assertEqual(struct.unpack("<12I",cpu.memory.read(BASE+RESULT,48)),
                                 (1,2,183,3,1,1,0,WAIT_TIMEOUT,1,1,0,2))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()


if __name__=="__main__":
    unittest.main()
