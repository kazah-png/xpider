"""Checked aliases of ordinary virtual wait objects and unified PE routing."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from tests.test_sse41_extrema import backends
from tests.test_vfs_duplicate import make_duplicate_pe
from tests.test_vfs import IMAGE_BASE, BUFFER_RVA
from xpider_emu.cpu import CPU
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.sync import (Blocked, EventTable, MAX_OBJECTS, WAIT_ABANDONED_0,
                             WAIT_TIMEOUT, WAIT_FAILED, event_services, sync_service_placeholders)
from xpider_emu.threads import CURRENT_PROCESS, THREAD_HANDLE_BASE, Scheduler

OUT = 0x1000
HIGH = 0xBADABEEF00000000


class DuplicateSyncTests(unittest.TestCase):
    def setUp(self):
        self.mem = Memory()
        self.mem.map(OUT,128,"rw",b"!"*128)
        self.mem.map(0x2000,8,"r",b"?"*8)
        self.mem.map(0x3000,8,"w")
        self.mem.map((1<<64)-8,8,"rw")
        self.cpu = CPU(self.mem,rip=0x1000)
        self.scheduler = Scheduler(self.mem,self.cpu)
        self.table = EventTable(self.scheduler)
        self.errors = [123]
        self.api = event_services(self.table,self.mem,set_last_error=self.errors.append)

    def call(self,name,*args):
        return self.api["kernel32.dll",name](*args)

    def duplicate(self,source,output=OUT):
        self.assertEqual(self.call("DuplicateHandle",CURRENT_PROCESS,source,CURRENT_PROCESS,
                                   output,HIGH|0xffffffff,HIGH,HIGH|2),1)
        return struct.unpack("<Q",self.mem.read(output,8))[0]

    def test_seeded_reference_handle_ledger(self):
        rng = random.Random(0xD09151)
        ids = {}
        next_id = 0
        issued = set()
        creates = (self.table.create,self.table.create_mutex,self.table.create_semaphore,
                   self.table.create_timer)
        for _ in range(2048):
            op = rng.randrange(3)
            if not ids or op==0 and len(ids)<MAX_OBJECTS:
                h = rng.choice(creates)()
                self.assertNotIn(h,issued)
                issued.add(h)
                ids[h]=next_id
                next_id+=1
            elif op==1 and len(ids)<MAX_OBJECTS:
                source = rng.choice(tuple(ids))
                h = self.duplicate(source)
                self.assertNotIn(h,issued)
                issued.add(h)
                ids[h]=ids[source]
            else:
                h = rng.choice(tuple(ids))
                self.assertEqual(self.table.close(h),1)
                self.assertEqual(self.table.duplicate(h),(0,6))
                del ids[h]
            for a,aid in ids.items():
                for b,bid in ids.items():
                    self.assertEqual(self.table.get(a) is self.table.get(b),aid==bid)
            self.assertEqual(len(ids),len(self.table._objects))
        self.assertEqual(self.errors,[123])

    def test_event_mutex_semaphore_timer_shared_state_and_names(self):
        self.mem.write(OUT+32,"demo".encode("utf-16le")+b"\0\0")
        event = self.call("CreateEventW",0,0,0,OUT+32)
        alias = self.duplicate(event)
        self.assertEqual(self.call("SetEvent",alias),1)
        self.assertEqual(self.table.close(event),1)
        opened = self.call("OpenEventW",0x1f0003,0,OUT+32)
        self.assertIs(self.table.get(alias),self.table.get(opened))
        self.assertEqual(self.table.wait(opened),0)
        self.assertEqual(self.table.wait(alias),WAIT_TIMEOUT)
        self.assertEqual(self.table.close(opened),1)
        self.assertEqual(self.table.close(alias),1)
        self.assertEqual(self.call("OpenEventW",0x1f0003,0,OUT+32),0)
        self.assertEqual(self.errors[-1],2)
        m = self.table.create_mutex(True)
        m2 = self.duplicate(m)
        self.assertEqual(self.table.wait(m2),0)
        self.assertEqual(self.table.get(m).recursion,2)
        self.assertEqual(self.table.release_mutex(m2),1)
        self.table.abandon_thread(self.scheduler.index)
        self.assertEqual(self.table.wait(m2),WAIT_ABANDONED_0)
        s = self.table.create_semaphore(1,3)
        s2 = self.duplicate(s)
        self.assertEqual(self.table.wait(s2),0)
        self.assertEqual(self.table.wait(s),WAIT_TIMEOUT)
        self.assertEqual(self.table.release_semaphore(s,3),0)
        self.assertEqual(self.table.get(s2).count,3)
        t = self.table.create_timer()
        t2 = self.duplicate(t)
        self.assertEqual(self.table.set_timer(t,-19,1),1)
        self.cpu.tsc=2
        self.assertEqual(self.table.wait(t2),0)
        self.assertEqual(self.table.wait(t),WAIT_TIMEOUT)
        self.assertEqual(self.table.cancel_timer(t2),1)
        self.assertIsNone(self.table.get(t).deadline)

    def test_pending_wait_and_duplicate_object_multiwait(self):
        event = self.table.create()
        self.scheduler.create_thread(0x1000)
        with self.assertRaises(Blocked):
            self.table.wait(event,10)
        alias = self.duplicate(event)
        self.assertEqual(self.table.close(alias),0)
        self.assertEqual(self.table.set(alias),1)
        self.assertTrue(self.scheduler.switch())
        self.assertEqual(self.table.wait(event,10),0)
        self.assertEqual(self.table.close(event),1)
        self.assertEqual(self.table.wait(alias),WAIT_TIMEOUT)
        semaphore = self.table.create_semaphore(2,2)
        s2 = self.duplicate(semaphore)
        self.mem.write(OUT+16,struct.pack("<QQ",semaphore,s2))
        for all_flag in (0,1):
            self.assertEqual(self.call("WaitForMultipleObjects",2,OUT+16,all_flag,0),WAIT_FAILED)
            self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.table.get(semaphore).count,2)

    def test_validation_capacity_thread_rejection_and_exact_outputs(self):
        h = self.table.create()
        self.table.add_thread(THREAD_HANDLE_BASE)
        good = (CURRENT_PROCESS,h,CURRENT_PROCESS,OUT,0,0,2)
        for index,bad,error in ((0,0,6),(2,0,6),(1,True,6),(1,0,6),
                                (1,THREAD_HANDLE_BASE,6),(1,CURRENT_PROCESS,6),
                                (3,0,87),(3,OUT+124,87),(3,0x2000,87),
                                (3,(1<<64)-7,87),(4,-1,87),(5,1,87),(6,3,87)):
            args = list(good)
            args[index]=bad
            self.assertEqual(self.call("DuplicateHandle",*args),0)
            self.assertEqual(self.errors[-1],error)
            self.assertEqual(self.mem.read(OUT,128),b"!"*128)
            self.assertEqual(len(self.table._objects),2)
        a = self.duplicate(h,(1<<64)-8)
        self.assertIs(self.table.get(a),self.table.get(h))
        self.assertEqual(self.call("DuplicateHandle",CURRENT_PROCESS,h,CURRENT_PROCESS,
                                   0x3000,0,0,2),1)
        while self.table.can_add():
            self.duplicate(h)
        before=self.mem.read(OUT,8)
        self.assertEqual(self.call("DuplicateHandle",*good),0)
        self.assertEqual(self.errors[-1],8)
        self.assertEqual(self.mem.read(OUT,8),before)
        self.assertEqual(self.table.close(h),1)
        newer=self.duplicate(a)
        self.assertGreater(newer,a)
        other=EventTable(Scheduler(self.mem,CPU(self.mem,rip=0x1000)))
        self.assertEqual(other.duplicate(newer),(0,6))


def guest():
    names=("CreateEventW","DuplicateHandle","SetEvent","CloseHandle","WaitForSingleObject",
           "GetLastError","SetLastError")
    iat={name:0x20c0+i*8 for i,name in enumerate(names)}
    result, output=0x3100,0x3180
    code=bytearray()
    def emit(hexstr):code.extend(bytes.fromhex(hexstr))
    def rel(prefix,target):
        emit(prefix);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(name):rel("ff 15",iat[name])
    def record(i):rel("89 05",result+4*i)
    def duplicate():
        emit("48 c7 c1 ff ff ff ff 48 89 da 49 c7 c0 ff ff ff ff")
        rel("4c 8d 0d",output)
        call("DuplicateHandle")
    emit("48 83 ec 38 31 c9 31 d2 45 31 c0 45 31 c9")
    call("CreateEventW");emit("48 89 c3");record(0)
    emit("48 c7 44 24 20 ff ff ff ff 48 c7 44 24 28 01 00 00 00 48 c7 44 24 30 02 00 00 00")
    duplicate();record(1);call("GetLastError");record(2)
    emit("b9 7b 00 00 00");call("SetLastError")
    emit("48 c7 44 24 28 00 00 00 00")
    duplicate();record(3);call("GetLastError");record(4)
    rel("48 8b 35",output)
    emit("48 89 d9");call("SetEvent");record(5)
    emit("48 89 d9");call("CloseHandle");record(6)
    emit("48 89 f1 31 d2");call("WaitForSingleObject");record(7)
    emit("48 89 f1 31 d2");call("WaitForSingleObject");record(8)
    emit("48 89 f1");call("CloseHandle");record(9)
    emit("48 83 c4 38 31 c0 c3")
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


class DuplicateSyncGuestTests(unittest.TestCase):
    def test_guest_sync_only_and_with_vfs_all_backends(self):
        image=parse_pe(guest())
        self.assertIn(("kernel32.dll","DuplicateHandle"),sync_service_placeholders())
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,return_from_entry=True,win32_threads=True)
        for backend in backends():
            for files in (None,{"data.txt":b"abcdef"}):
                cpu=create_pe_cpu(image,return_from_entry=True,win32_sync=True,
                                  win32_threads=True,files=files,backend=backend)
                try:
                    cpu.run(1000)
                    self.assertEqual(struct.unpack("<10I",cpu.memory.read(IMAGE_BASE+0x3100,40)),
                                     (1,0,87,1,123,1,1,0,WAIT_TIMEOUT,1))
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3180,8),struct.pack("<Q",2))
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()

    def test_original_file_guest_with_both_tables_enabled(self):
        image=parse_pe(make_duplicate_pe())
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,win32_sync=True,
                              files={"data.txt":b"abcdef"},backend=backend)
            try:
                cpu.run(200)
                self.assertEqual((cpu.regs["rsi"],cpu.regs["rdi"],cpu.regs["rax"]),(0,1,1))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+BUFFER_RVA,6),b"abcdef")
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()


if __name__=="__main__":
    unittest.main()
