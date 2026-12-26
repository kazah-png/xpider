"""Frozen synthetic process and thread inventories, not host enumeration."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_threads import make_cpu, THREAD_FN_RVA
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_sse41_extrema import backends
from xpider_emu.__main__ import resolve_services
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.threads import (thread_services, THREAD_HANDLE_BASE, CURRENT_PROCESS,
                                SYNTHETIC_PROCESS_ID)
from xpider_emu.toolhelp import (
    toolhelp_services, TOOLHELP_SYMBOLS, SNAPSHOT_HANDLE_BASE, MAX_SNAPSHOTS,
    SNAPSHOT_HANDLE_LIMIT, INVALID_HANDLE,
)

OUT = 0x510000
HIGH = 0xfacebeef00000000
PID = SYNTHETIC_PROCESS_ID
TH, PA, PW = 28, 304, 568


def thread_bytes(tid):
    return struct.pack("<7I", TH, 0, tid, PID, 8, 0, 0)


def process_bytes(count, wide):
    size = PW if wide else PA
    data = bytearray(size)
    for offset, value in ((0, size), (8, PID), (28, count), (36, 8)):
        data[offset:offset+4] = value.to_bytes(4, "little")
    name = "fixture.exe".encode("utf-16-le" if wide else "ascii")
    data[44:44+len(name)] = name
    return bytes(data)


class ToolhelpTests(unittest.TestCase):
    def setUp(self):
        self.cpu = make_cpu()
        self.scheduler = self.cpu.scheduler
        self.mem = self.cpu.memory
        self.table = self.cpu.toolhelp
        self.errors = [123]
        self.services = toolhelp_services(self.table, set_last_error=self.errors.append)
        self.thread_api = thread_services(self.scheduler)
        self.mem.map(OUT, 1024, "rw")

    def call(self, name, *args):
        return self.services["kernel32.dll", name](*args)

    def create(self, flags):
        return self.call("CreateToolhelp32Snapshot", HIGH+flags, 0xffffffff)

    def read(self, name, handle, size, wanted=None):
        self.mem.write(OUT, struct.pack("<I",size)+b"!"*(size+4))
        actual = self.call(name, handle, OUT)
        if wanted is not None:
            self.assertEqual(actual,1)
            self.assertEqual(self.mem.read(OUT,size+8),wanted+b"!"*8)
        else:
            self.assertEqual(actual,0)
            self.assertEqual(self.mem.read(OUT,size+8),struct.pack("<I",size)+b"!"*(size+4))
        return actual

    def worker(self, suspended=False):
        return self.thread_api["kernel32.dll","CreateThread"](
            0,0,IMAGE_BASE+THREAD_FN_RVA,0,4 if suspended else 0)

    def test_frozen_inventory_includes_suspended_closed_and_excludes_exited(self):
        initial = self.create(6)
        a,b = self.worker(),self.worker(True)
        self.assertEqual(self.thread_api["kernel32.dll","CloseHandle"](b),1)
        both = self.create(6)
        self.scheduler.switch()
        self.assertEqual(self.scheduler.index,1)
        self.scheduler.exit_current(77)
        self.scheduler.switch()
        self.assertEqual(self.scheduler.index,0)
        after = self.create(6)
        self.assertNotEqual(a,b)
        for h,ids in ((initial,(1,)),(both,(1,2,3)),(after,(1,3))):
            self.read("Thread32First",h,TH,thread_bytes(ids[0]))
            # Independent process cursor; interleaving does not alter thread position.
            self.read("Process32FirstW",h,PW,process_bytes(len(ids),True))
            for tid in ids[1:]:
                self.read("Thread32Next",h,TH,thread_bytes(tid))
            self.read("Process32Next",h,PA)
            self.assertEqual(self.errors[-1],18)
            self.read("Thread32Next",h,TH)
            self.assertEqual(self.errors[-1],18)
            self.read("Thread32First",h,TH,thread_bytes(ids[0]))
            self.read("Process32First",h,PA,process_bytes(len(ids),False))

    def test_snapshot_categories_and_priority_are_descriptive(self):
        proc,threads = self.create(2),self.create(4)
        self.read("Thread32First",proc,TH)
        self.assertEqual(self.errors[-1],18)
        self.read("Process32FirstW",threads,PW)
        self.assertEqual(self.errors[-1],18)
        self.read("Thread32Next",threads,TH)
        self.assertEqual(self.errors[-1],18)
        before=self.errors[:]
        self.read("Process32First",proc,PA,process_bytes(1,False))
        self.read("Process32FirstW",proc,PW,process_bytes(1,True))
        self.read("Thread32First",threads,TH,thread_bytes(1))
        self.assertEqual(self.errors,before)
        self.assertTrue(self.scheduler.threads[0].runnable)

    def test_blocked_worker_and_process_local_table(self):
        self.worker()
        self.scheduler.switch()
        self.scheduler.block_current()
        self.scheduler.switch()
        self.assertTrue(self.scheduler.threads[1].blocked)
        snap=self.create(6)
        self.read("Thread32First",snap,TH,thread_bytes(1))
        self.read("Thread32Next",snap,TH,thread_bytes(2))
        other=make_cpu()
        try:
            self.assertFalse(other.toolhelp.close(snap))
            foreign,error=other.toolhelp.create(6)
            self.assertEqual(error,0)
            self.assertEqual(foreign,snap)
            self.assertEqual(other.toolhelp._snapshots[foreign].thread_ids,(1,))
            self.assertEqual(other.toolhelp.close(foreign),1)
            self.read("Process32FirstW",snap,PW,process_bytes(2,True))
        finally:
            if other.native_runner is not None:other.native_runner.close()

    def test_bad_output_does_not_consume_or_rewind(self):
        self.worker()
        self.worker(True)
        h = self.create(6)
        for name,size in (("Thread32First",TH),("Process32First",PA),("Process32FirstW",PW)):
            for bad in (0,True,-1,1<<64,0xdeadbeef,[]):
                self.assertEqual(self.call(name,h,bad),0)
                self.assertEqual(self.errors[-1],87)
            for bad_size in (size-1,size+1,0,4):
                self.mem.write(OUT,struct.pack("<I",bad_size)+b"!"*(size+4))
                self.assertEqual(self.call(name,h,OUT),0)
                self.assertEqual(self.errors[-1],87)
                self.assertEqual(self.mem.read(OUT,size+8),struct.pack("<I",bad_size)+b"!"*(size+4))
        self.read("Thread32First",h,TH,thread_bytes(1))
        self.read("Thread32Next",h,TH,thread_bytes(2))
        self.mem.write(OUT,bytes(4))
        self.assertEqual(self.call("Thread32First",h,OUT),0)
        self.assertEqual(self.call("Thread32Next",h,OUT),0)
        self.read("Thread32Next",h,TH,thread_bytes(3))
        self.read("Thread32Next",h,TH)
        self.read("Thread32First",h,TH,thread_bytes(1))
        self.read("Thread32Next",h,TH,thread_bytes(2))

    def test_exact_record_sizes_and_permissions(self):
        h = self.create(6)
        for i,(name,size,wanted) in enumerate((
                ("Thread32First",TH,thread_bytes(1)),
                ("Process32First",PA,process_bytes(1,False)),
                ("Process32FirstW",PW,process_bytes(1,True)))):
            for j,(count,perm,ok) in enumerate(((size,"rw",True),(size-1,"rw",False),
                                                (size,"r",False),(size,"w",False))):
                p=0x600000+i*0x10000+j*0x1000
                raw=struct.pack("<I",size)+b"!"*(count-4)
                self.mem.map(p,count,perm,raw)
                self.assertEqual(self.call(name,h,p),int(ok))
                if "r" in perm:
                    self.assertEqual(self.mem.read(p,count),wanted if ok else raw)
            # Exact last byte at the top of guest address space.
            p=(1<<64)-size
            self.mem.map(p,size,"rw",struct.pack("<I",size)+b"!"*(size-4))
            self.assertEqual(self.call(name,h,p),1)
            self.assertEqual(self.mem.read(p,size),wanted)
            self.mem.unmap(p,size)
            self.assertEqual(self.call(name,h,p),0)
            self.assertEqual(self.errors[-1],87)

    def test_handle_quota_nonreuse_and_no_cross_family(self):
        self.worker()
        for flags in (0,1,8,16,0xf,0x80000006,0xffffffff):
            self.assertEqual(self.create(flags),INVALID_HANDLE)
            self.assertEqual(self.errors[-1],87)
        handles=[self.create(6) for _ in range(MAX_SNAPSHOTS)]
        self.assertEqual(handles,list(range(SNAPSHOT_HANDLE_BASE,SNAPSHOT_HANDLE_BASE+MAX_SNAPSHOTS)))
        self.assertEqual(self.create(6),INVALID_HANDLE)
        self.assertEqual(self.errors[-1],8)
        for bad in (True,0,[],CURRENT_PROCESS,THREAD_HANDLE_BASE+2,0x20000,handles[0]+(1<<32)):
            self.assertEqual(self.table.close(bad),0)
            self.assertEqual(self.call("Thread32First",bad,OUT),0)
            self.assertEqual(self.errors[-1],6)
        self.assertEqual(self.table.close(handles[0]),1)
        self.assertEqual(self.table.close(handles[0]),0)
        new=self.create(6)
        self.assertNotIn(new,handles)
        self.assertEqual(self.call("Thread32First",handles[0],OUT),0)
        self.assertEqual(self.errors[-1],6)
        self.read("Thread32First",new,TH,thread_bytes(1))
        for h in handles[1:]+[new]:
            self.assertEqual(self.table.close(h),1)
        self.table._next_handle=SNAPSHOT_HANDLE_LIMIT-1
        self.assertEqual(self.create(6),SNAPSHOT_HANDLE_LIMIT-1)
        self.assertEqual(self.table.close(SNAPSHOT_HANDLE_LIMIT-1),1)
        self.assertEqual(self.create(6),INVALID_HANDLE)
        self.assertEqual(self.errors[-1],8)

    def test_seeded_cursor_ledger(self):
        rng=random.Random(0x7001)
        for i in range(5):
            self.worker(i%2==0)
        ledger={}
        for _ in range(2048):
            action=rng.randrange(5)
            if action==0 and len(ledger)<MAX_SNAPSHOTS:
                flags=rng.choice((2,4,6))
                h=self.create(flags)
                self.assertNotIn(h,ledger)
                ledger[h]=[flags,-1,-1]
            elif action==1 and ledger:
                h=rng.choice(tuple(ledger))
                self.assertEqual(self.table.close(h),1)
                del ledger[h]
            elif ledger:
                h=rng.choice(tuple(ledger))
                state=ledger[h]
                is_thread=rng.choice((True,False))
                first=rng.choice((True,False))
                wide=rng.choice((True,False))
                cursor=1 if is_thread else 2
                n=6 if is_thread else 1
                index=0 if first else state[cursor]+1
                name=("Thread32" if is_thread else "Process32")+("First" if first else "Next")
                if not is_thread and wide:name+="W"
                size=TH if is_thread else PW if wide else PA
                ready=bool(state[0]&(4 if is_thread else 2)) and (first or state[cursor]>=0) and index<n
                before=len(self.errors)
                self.read(name,h,size,(thread_bytes(index+1) if is_thread else process_bytes(6,wide))
                          if ready else None)
                if ready:state[cursor]=index
                self.assertEqual(self.errors[before:],[] if ready else [18])


def guest():
    names=("CreateToolhelp32Snapshot","Thread32First","Thread32Next","Process32FirstW",
           "CreateThread","CloseHandle","GetLastError","SetLastError")
    iat={name:0x20d0+i*8 for i,name in enumerate(names)}
    result=0x3100
    code=bytearray()
    base=0x1000
    def emit(hexstr):code.extend(bytes.fromhex(hexstr))
    def rel(prefix,target):
        emit(prefix);code.extend(struct.pack("<i",target-(base+len(code)+4)))
    def call(name):rel("ff 15",iat[name])
    def save(i):rel("89 05",result+4*i)
    def snapshot():
        emit("b9 06 00 00 00 31 d2")
        call("CreateToolhelp32Snapshot")
    def query(name,wide=False):
        emit("48 89 d9 48 8d 54 24 40 c7 02 "+struct.pack("<I",PW if wide else TH).hex())
        call(name)
    emit("48 81 ec a8 02 00 00")  # home area + full x64 record
    snapshot();emit("48 89 c3");save(0)
    # A worker created after the snapshot must not appear in it.
    emit("31 c9 31 d2 49 b8 "+(IMAGE_BASE+0x1180).to_bytes(8,"little").hex()
         +" 45 31 c9 48 c7 44 24 20 00 00 00 00 48 c7 44 24 28 00 00 00 00")
    call("CreateThread");emit("48 89 c6")
    emit("b9 7b 00 00 00");call("SetLastError")
    query("Thread32First");save(1)
    emit("8b 44 24 48");save(2)
    query("Thread32Next");save(3);call("GetLastError");save(4)
    query("Process32FirstW",True);save(5)
    emit("8b 44 24 5c");save(6)  # cntThreads at +28
    emit("8b 44 24 48");save(7)  # PID at +8
    emit("48 89 d9");call("CloseHandle");save(8)
    query("Thread32First");save(9);call("GetLastError");save(10)
    snapshot();emit("48 89 c3");save(11)
    query("Thread32First");save(12)
    query("Thread32Next");save(13)
    emit("8b 44 24 48");save(14)
    emit("48 89 d9");call("CloseHandle");save(15)
    emit("48 89 f1");call("CloseHandle");save(16)
    emit("48 81 c4 a8 02 00 00 31 c0 c3")
    assert len(code)<=0x180
    entry=bytes(code);code.clear();base=0x1180
    emit("31 c0 c3")
    data=build_image(code=entry.ljust(0x180,b"\x90")+code,callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2120,0x20d0)
    data[0x520:0x52d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x2140+0x20*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4d0+i*8,rva)
        at=0x400+rva-0x2000
        raw=bytes(2)+name.encode("ascii")+bytes(1)
        data[at:at+len(raw)]=raw
    return data


class ToolhelpGuestTests(unittest.TestCase):
    def test_guest_opt_in_and_disjoint_handles_all_backends(self):
        image=parse_pe(guest())
        for name in TOOLHELP_SYMBOLS:
            self.assertIn(("kernel32.dll",name),resolve_services(False,False,True))
            self.assertNotIn(("kernel32.dll",name),resolve_services(False,False,False) or {})
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,return_from_entry=True)
        for backend in backends():
            for sync in (False,True):
                cpu=create_pe_cpu(image,return_from_entry=True,win32_threads=True,
                                  win32_sync=sync,files={"a.txt":b"test"},backend=backend)
                try:
                    cpu.run(1000)
                    self.assertEqual(struct.unpack("<17I",cpu.memory.read(IMAGE_BASE+0x3100,68)),
                                     (SNAPSHOT_HANDLE_BASE,1,1,0,18,1,1,PID,1,0,6,
                                      SNAPSHOT_HANDLE_BASE+1,1,1,2,1,1))
                    self.assertEqual(cpu.toolhelp._snapshots,{})
                    self.assertFalse(cpu.scheduler.thread_handles)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
