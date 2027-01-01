"""Private named wait-object ASCII and extended-create ABI variants."""
import random
import struct
import unittest

from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.cpu import CPU
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.sync import EventTable, MAX_OBJECTS, WAIT_TIMEOUT, event_services, sync_service_placeholders
from xpider_emu.threads import Scheduler

PTR = 0x1100
HIGH = 0xfacebeef00000000
KINDS = ("Event","Mutex","Semaphore","WaitableTimer")
ACCESS = (0x1f0003,0x1f0001,0x1f0003,0x1f0003)


class WaitVariants(unittest.TestCase):
    def setUp(self):
        self.mem=Memory();self.mem.map(0x1000,0x1000,"rw")
        self.cpu=CPU(self.mem,rip=0x1000)
        self.scheduler=Scheduler(self.mem,self.cpu)
        self.table=EventTable(self.scheduler)
        self.errors=[123]
        self.api=event_services(self.table,self.mem,set_last_error=self.errors.append)

    def call(self,name,*args):
        return self.api["kernel32.dll",name](*args)

    def name(self,text,wide):
        self.mem.write(PTR,text.encode("utf-16le" if wide else "ascii")+(b"\0\0" if wide else b"\0"))
        return PTR

    def create(self,kind,name,wide,extended,options=0):
        pointer=self.name(name,wide)
        suffix="W" if wide else "A"; access=ACCESS[kind]
        if extended:
            args=(0,1,3,pointer,0,HIGH|access) if kind==2 else (0,pointer,HIGH|options,HIGH|access)
            return self.call("Create"+KINDS[kind]+"Ex"+suffix,*args)
        args=((0,options&1,options&2,pointer),(0,options&1,pointer),
              (0,1,3,pointer),(0,options&1,pointer))[kind]
        return self.call("Create"+KINDS[kind]+suffix,*args)

    def open(self,kind,name,wide):
        return self.call("Open"+KINDS[kind]+("W" if wide else "A"),
                         HIGH|ACCESS[kind],HIGH,self.name(name,wide))

    def test_seeded_cross_encoding_namespace_ledger(self):
        rng=random.Random(582041)
        names=["A","a","b","B","item","quote","name-01"]
        ledger={}; handles={}; serial=0
        for _ in range(4096):
            name=rng.choice(names);kind=rng.randrange(4);op=rng.randrange(4)
            self.errors.append(123)
            if op<2:
                old=ledger.get(name)
                error=(6 if old is not None and old[0]!=kind else
                       2 if op==1 and old is None else
                       8 if len(handles)==MAX_OBJECTS else
                       183 if op==0 and old is not None else
                       0 if op==0 else 123)
                wide=bool(rng.randrange(2))
                handle=(self.create(kind,name,wide,bool(rng.randrange(2))) if op==0 else
                        self.open(kind,name,wide))
                self.assertEqual(self.errors[-1],error)
                if error in (6,2,8):self.assertEqual(handle,0)
                else:
                    serial+=1;self.assertEqual(handle,serial)
                    if old is None:ledger[name]=(kind,set())
                    ledger[name][1].add(handle);handles[handle]=name
            elif handles:
                h=rng.choice(tuple(handles));self.assertEqual(self.table.close(h),1)
                name=handles.pop(h);ledger[name][1].remove(h)
                if not ledger[name][1]:del ledger[name]
            self.assertEqual(set(self.table._names),{n.encode("utf-16le") for n in ledger})
            self.assertEqual(len(self.table._objects),len(handles))
            for name,(_,aliases) in ledger.items():
                self.assertTrue(all(self.table.get(h) is self.table._names[name.encode("utf-16le")]
                                    for h in aliases))

    def test_extended_creation_options_and_legacy_aliases(self):
        for flags in range(4):
            h=self.create(0,"e"+str(flags),False,True,flags)
            obj=self.table.get(h)
            self.assertEqual((obj.manual_reset,obj.signaled),(bool(flags&1),bool(flags&2)))
            alias=self.create(0,"e"+str(flags),True,False,flags^3)
            self.assertEqual(self.errors[-1],183)
            self.assertIs(obj,self.table.get(alias))
            self.assertEqual(self.table.wait(alias),0 if flags&2 else WAIT_TIMEOUT)
            self.assertEqual(obj.signaled,bool(flags==3))
        m=self.create(1,"m",True,True,1)
        self.assertEqual(self.table.get(m).owner,self.scheduler.index)
        alias=self.create(1,"m",False,True,0)
        self.assertIs(self.table.get(m),self.table.get(alias))
        self.assertEqual(self.table.get(m).recursion,1)
        self.assertEqual(self.call("ReleaseMutex",alias),1)
        s=self.create(2,"s",False,True)
        alias=self.call("CreateSemaphoreExW",0,-1,0,self.name("s",True),0,ACCESS[2])
        self.assertEqual(self.errors[-1],183)
        self.assertIs(self.table.get(s),self.table.get(alias))
        self.assertEqual((self.table.get(s).count,self.table.get(s).maximum),(1,3))
        self.assertEqual(self.table.wait(alias),0)
        self.assertEqual(self.table.wait(s),WAIT_TIMEOUT)
        t=self.create(3,"t",True,True,1)
        alias=self.open(3,"t",False)
        self.assertTrue(self.table.get(t).manual_reset)
        self.assertEqual(self.table.set_timer(t,-10),1)
        self.cpu.tsc=1
        self.assertEqual(self.table.wait(alias),0)
        self.assertEqual(self.table.wait(t),0)

    def test_malformed_narrow_names_and_exact_boundaries(self):
        for raw in (b"",b"Global\\x",b"Local\\x",b"part\\name",b"\x80",b"\xff",b"x"*260):
            self.mem.write(PTR,raw+b"\0")
            self.assertEqual(self.call("CreateEventA",0,0,0,PTR),0)
            self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.call("OpenEventA",ACCESS[0],0,PTR),0)
            self.assertEqual(self.errors[-1],87)
        self.mem.write(0x1fff,b"x")
        for pointer in (0x1fff,0x2000,2**64-1,-1):
            self.assertEqual(self.call("CreateEventExA",0,pointer,1,ACCESS[0]),0)
            self.assertEqual(self.errors[-1],87)
        self.mem.map(0x3000,260,"r",b"x"*259+b"\0")
        h=self.call("CreateEventA",0,0,0,0x3000)
        self.assertNotEqual(h,0)
        self.assertIs(self.table.get(h),self.table.get(self.open(0,"x"*259,True)))
        wide=self.call("CreateEventW",0,0,0,self.name("ñ",True))
        self.assertNotEqual(wide,0)
        self.mem.write(PTR,b"\xf1\0")
        self.assertEqual(self.call("OpenEventA",ACCESS[0],0,PTR),0)
        self.assertEqual(self.errors[-1],87)

    def test_rejected_fields_never_publish_or_change_existing_object(self):
        for kind,name in enumerate(KINDS):
            h=self.create(kind,name,False,True)
            ptr=self.name(name,True)
            before=(len(self.table._objects),len(self.table._names),self.table._next_handle)
            for attributes,flags,access in ((1,0,ACCESS[kind]),(0,4,ACCESS[kind]),
                                           (0,0,0),(0,0,ACCESS[kind]^1)):
                args=(attributes,1,2,ptr,flags,access) if kind==2 else (attributes,ptr,flags,access)
                self.assertEqual(self.call("Create"+name+"ExW",*args),0)
                self.assertEqual(self.errors[-1],87)
                self.assertEqual((len(self.table._objects),len(self.table._names),self.table._next_handle),before)
            self.assertIsNotNone(self.table.get(h))
        self.assertEqual(self.call("CreateWaitableTimerExA",0,0,2,ACCESS[3]),0)
        self.assertEqual(self.call("CreateSemaphoreExA",0,2,1,0,0,ACCESS[2]),0)
        self.assertEqual(self.errors[-1],87)
        # Null names produce independent, unnamed objects.
        a=self.call("CreateEventExA",0,0,0,ACCESS[0])
        b=self.call("CreateEventExW",0,0,0,ACCESS[0])
        self.assertNotEqual(a,b);self.assertIsNot(self.table.get(a),self.table.get(b))

    def test_real_fifth_and_sixth_slots_repeated_imports(self):
        symbols=("CreateSemaphoreExA","CreateSemaphoreExW","WaitForSingleObject")
        code=bytearray.fromhex("48 83 ec 38")
        def rel(op,target):
            code.extend(bytes.fromhex(op))
            code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        for i,(wide,flags,access) in enumerate(((False,0,ACCESS[2]),(True,0,ACCESS[2]),
                                                (False,1,ACCESS[2]),(True,0,0))):
            code.extend(bytes.fromhex("31 c9 ba 01 00 00 00 41 b8 03 00 00 00"))
            rel("4c 8d 0d",0x3160 if wide else 0x3140)
            code.extend(bytes.fromhex("c7 44 24 20")+struct.pack("<I",flags))
            code.extend(bytes.fromhex("c7 44 24 28")+struct.pack("<I",access))
            rel("ff 15",0x2200+8*wide+0x40*(i//2))
            rel("89 05",0x3100+4*i)
        for i in range(2):
            rel("8b 0d",0x3100+4*i)
            code.extend(bytes.fromhex("31 d2"))
            rel("ff 15",0x2210)
            rel("89 05",0x3110+4*i)
        code.extend(bytes.fromhex("48 83 c4 38 31 c0 c3"))
        image,_=fixture("kernel32.dll",symbols,bytes(code))
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        for symbol in symbols:self.assertIn(("kernel32.dll",symbol),sync_service_placeholders())
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,win32_threads=True,win32_sync=True,backend=backend)
            try:
                cpu.memory.write(IMAGE_BASE+0x3140,b"guest\0")
                cpu.memory.write(IMAGE_BASE+0x3160,"guest\0".encode("utf-16le"))
                cpu.run(1000)
                a,b,c,d=struct.unpack("<4I",cpu.memory.read(IMAGE_BASE+0x3100,16))
                self.assertNotEqual(a,0);self.assertNotEqual(b,0);self.assertNotEqual(a,b)
                self.assertEqual((c,d),(0,0))
                self.assertEqual(struct.unpack("<2I",cpu.memory.read(IMAGE_BASE+0x3110,8)),(0,WAIT_TIMEOUT))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
