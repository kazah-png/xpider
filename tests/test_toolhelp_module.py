"""One frozen synthetic main module, never a host module inventory."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_threads import make_cpu, THREAD_FN_RVA
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_toolhelp import thread_bytes, process_bytes, PID, HIGH
from tests.test_sse41_extrema import backends
from xpider_emu.__main__ import resolve_services
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.toolhelp import (ToolhelpTable, toolhelp_services, MODULE_TOOLHELP_SYMBOLS,
                                INVALID_HANDLE, MAX_SNAPSHOTS)

A, W = 568, 1080
OUT = 0x530000
SIZE = 0x4000


def module_bytes(base, size, wide):
    result = bytearray(W if wide else A)
    for off, val, length in ((0,len(result),4),(4,1,4),(8,PID,4),(12,65535,4),
                             (16,65535,4),(24,base,8),(32,size,4),(40,base,8)):
        result[off:off+length] = val.to_bytes(length,"little")
    encoding = "utf-16-le" if wide else "ascii"
    name, path = "fixture.exe".encode(encoding), "Xpider\\fixture.exe".encode(encoding)
    result[48:48+len(name)] = name
    start = 560 if wide else 304
    result[start:start+len(path)] = path
    return bytes(result)


class ModuleInventoryTests(unittest.TestCase):
    def setUp(self):
        self.cpu = make_cpu(win32_module=True)
        self.table = self.cpu.toolhelp
        self.mem = self.cpu.memory
        self.mem.map(OUT,W+8,"rw")
        self.errors = [42]
        self.api = toolhelp_services(self.table,set_last_error=self.errors.append)

    def call(self,name,*args):
        return self.api["kernel32.dll",name](*args)

    def create(self,flags,pid=0):
        return self.call("CreateToolhelp32Snapshot",HIGH+flags,HIGH+pid)

    def read(self,name,handle,size,want=None):
        data = struct.pack("<I",size)+b"!"*(size+4)
        self.mem.write(OUT,data)
        self.assertEqual(self.call(name,handle,OUT),int(want is not None))
        self.assertEqual(self.mem.read(OUT,size+8),data if want is None else want+b"!"*8)

    def test_flag_pid_and_dual_opt_in(self):
        disabled = make_cpu()
        self.assertEqual(disabled.toolhelp.create(8),(INVALID_HANDLE,87))
        for name in MODULE_TOOLHELP_SYMBOLS:
            k = "kernel32.dll",name
            for threads,module in ((False,False),(False,True),(True,False),(True,True)):
                self.assertEqual(k in (resolve_services(False,False,threads,win32_module=module)
                                       or {}),threads and module)
        for flags in (0,1,9,16,24,0xf,0x80000008,0xffffffff):
            self.assertEqual(self.create(flags),INVALID_HANDLE)
            self.assertEqual(self.errors[-1],87)
        for flags in (2,4,6,8,10,12,14):
            for pid in (0,PID,PID+1,0xffffffff):
                before = len(self.errors)
                h = self.create(flags,pid)
                if flags&8 and pid not in (0,PID):
                    self.assertEqual(h,INVALID_HANDLE)
                    self.assertEqual(self.errors[before:],[87])
                else:
                    self.assertEqual(self.errors[before:],[])
                    self.read("Module32First",h,A,module_bytes(IMAGE_BASE,SIZE,False) if flags&8 else None)
                    self.assertEqual(self.table.close(h),1)

    def test_three_independent_cursors_and_frozen_extent(self):
        self.cpu.scheduler.create_thread(IMAGE_BASE+THREAD_FN_RVA,0)
        h = self.create(14,PID)
        self.read("Module32NextW",h,W)
        self.assertEqual(self.errors[-1],18)
        self.read("Thread32First",h,28,thread_bytes(1))
        self.read("Module32First",h,A,module_bytes(IMAGE_BASE,SIZE,False))
        self.read("Process32FirstW",h,568,process_bytes(2,True))
        self.read("Thread32Next",h,28,thread_bytes(2))
        self.read("Module32NextW",h,W)
        self.read("Process32Next",h,304)
        self.assertEqual(self.errors[-1],18)
        # Simulate trusted metadata replacement: older snapshots keep their extent.
        self.table.module = (0x160000000,0x9000)
        newer = self.create(8)
        self.read("Module32FirstW",h,W,module_bytes(IMAGE_BASE,SIZE,True))
        self.read("Module32FirstW",newer,W,module_bytes(0x160000000,0x9000,True))
        self.read("Module32Next",h,A)
        self.assertEqual(self.errors[-1],18)
        self.assertEqual(self.table.close(h),1)
        self.read("Module32First",h,A)
        self.assertEqual(self.errors[-1],6)
        self.read("Module32First",newer,A,module_bytes(0x160000000,0x9000,False))

    def test_exact_record_sizes_and_failed_cursor_publication(self):
        h = self.create(8)
        for i,(name,size,wide) in enumerate((("Module32First",A,False),("Module32FirstW",W,True))):
            for wrong in (0,4,size-1,size+1,A if wide else W):
                self.mem.write(OUT,struct.pack("<I",wrong)+b"!"*(size+4))
                self.assertEqual(self.call(name,h,OUT),0)
                self.assertEqual(self.errors[-1],87)
                self.assertEqual(self.mem.read(OUT,size+8),struct.pack("<I",wrong)+b"!"*(size+4))
            for j,(count,perm,ok) in enumerate(((size,"rw",True),(size-1,"rw",False),
                                                (size,"r",False),(size,"w",False))):
                p=0x650000+i*0x10000+j*0x1000
                raw=struct.pack("<I",size)+b"!"*(count-4)
                self.mem.map(p,count,perm,raw)
                self.assertEqual(self.call(name,h,p),int(ok))
                if "r" in perm:
                    self.assertEqual(self.mem.read(p,count),module_bytes(IMAGE_BASE,SIZE,wide) if ok else raw)
            p=(1<<64)-size
            self.mem.map(p,size,"rw",struct.pack("<I",size)+b"!"*(size-4))
            self.assertEqual(self.call(name,h,p),1)
            self.assertEqual(self.mem.read(p,size),module_bytes(IMAGE_BASE,SIZE,wide))
            self.mem.unmap(p,size)
            self.assertEqual(self.call(name,h,p),0)
            self.assertEqual(self.errors[-1],87)
            self.read("Module32Next",h,A)
            self.assertEqual(self.errors[-1],18)

    def test_seeded_mixed_inventory_ledger(self):
        rng=random.Random(83107)
        self.cpu.scheduler.create_thread(IMAGE_BASE+THREAD_FN_RVA,0)
        ledger={}
        for _ in range(2048):
            action=rng.randrange(5)
            if action==0 and len(ledger)<MAX_SNAPSHOTS:
                flags=rng.choice((2,4,6,8,10,12,14))
                h=self.create(flags,PID)
                ledger[h]=[flags,-1,-1,-1]
            elif action==1 and ledger:
                h=rng.choice(tuple(ledger))
                self.assertEqual(self.table.close(h),1)
                del ledger[h]
            elif ledger:
                h=rng.choice(tuple(ledger))
                state=ledger[h]
                kind=rng.randrange(3)
                first,wide=rng.choice((True,False)),rng.choice((True,False))
                index=0 if first else state[kind+1]+1
                limit=2 if kind==1 else 1
                ready=bool(state[0]&(2<<kind)) and (first or state[kind+1]>=0) and index<limit
                name=("Process32","Thread32","Module32")[kind]+("First" if first else "Next")
                if kind!=1 and wide:name+="W"
                size=(568 if wide else 304) if kind==0 else 28 if kind==1 else W if wide else A
                want=(process_bytes(2,wide) if kind==0 else thread_bytes(index+1) if kind==1
                      else module_bytes(IMAGE_BASE,SIZE,wide))
                before=len(self.errors)
                self.read(name,h,size,want if ready else None)
                self.assertEqual(self.errors[before:],[] if ready else [18])
                if ready:state[kind+1]=index

    def test_extent_validation_and_process_isolation(self):
        for module in ((0,1),(1,0),(1,1<<32),((1<<64)-1,2),(True,1)):
            with self.assertRaises(ValueError):
                ToolhelpTable(self.cpu.scheduler,module)
        h=self.create(8)
        other=make_cpu(win32_module=True)
        self.assertEqual(other.toolhelp.close(h),0)
        self.read("Module32First",h,A,module_bytes(IMAGE_BASE,SIZE,False))
        top=ToolhelpTable(self.cpu.scheduler,((1<<64)-0xffffffff,0xffffffff))
        other_h,error=top.create(8,PID)
        self.assertEqual(error,0)
        self.mem.write(OUT,struct.pack("<I",W))
        self.assertEqual(top.enumerate(other_h,OUT,first=True,module=True,wide=True),0)
        self.assertEqual(self.mem.read(OUT,W),module_bytes((1<<64)-0xffffffff,0xffffffff,True))


def guest():
    names=("CreateToolhelp32Snapshot","Module32First","Module32FirstW","Module32Next",
           "GetModuleHandleW","GetLastError","CloseHandle")
    iat={name:0x20d0+i*8 for i,name in enumerate(names)}
    code=bytearray()
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(prefix,target):
        emit(prefix); code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(name):rel("ff 15",iat[name])
    def save(i):rel("89 05",0x3100+4*i)
    def query(name,size):
        emit("48 89 d9 48 8d 54 24 40 c7 02 "+struct.pack("<I",size).hex())
        call(name)
    emit("48 81 ec a8 04 00 00 b9 0e 00 00 00 ba "+struct.pack("<I",PID).hex())
    call("CreateToolhelp32Snapshot");emit("48 89 c3");save(0)
    query("Module32First",A);save(1)
    emit("31 c9");call("GetModuleHandleW");rel("48 89 05",0x3140)
    query("Module32FirstW",W);save(2)
    query("Module32Next",A);save(3);call("GetLastError");save(4)
    emit("48 89 d9");call("CloseHandle");save(5)
    query("Module32FirstW",W);save(6);call("GetLastError");save(7)
    emit("48 81 c4 a8 04 00 00 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2120,0x20d0)
    data[0x520:0x52d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x2140+0x40*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4d0+i*8,rva)
        at=0x400+rva-0x2000
        record=b"\0\0"+name.encode("ascii")+b"\0"
        data[at:at+len(record)]=record
    struct.pack_into("<II",data,0x98+112+5*8,0x2500,12)
    struct.pack_into("<IIHH",data,0x900,0x3000,12,0xa1f0,0)
    struct.pack_into("<Q",data,0xbf0,IMAGE_BASE+0x1000)
    return data


class ModuleInventoryGuestTests(unittest.TestCase):
    def test_relocated_guest_all_engines_and_dual_opt_in(self):
        image=parse_pe(guest())
        for threads,module in ((False,False),(False,True),(True,False)):
            with self.assertRaises(PEExecutionError):
                create_pe_cpu(image,win32_threads=threads,win32_module=module)
        for backend in backends():
            for base in (IMAGE_BASE,0x150000000):
                cpu=create_pe_cpu(image,load_base=base,return_from_entry=True,win32_threads=True,
                                  win32_module=True,win32_sync=True,backend=backend)
                try:
                    record=cpu.regs["rsp"]-0x4a8+0x40
                    cpu.run(1000)
                    self.assertEqual(struct.unpack("<8I",cpu.memory.read(base+0x3100,32)),
                                     (0x11000,1,1,0,18,1,0,6))
                    self.assertEqual(cpu.memory.read(base+0x3140,8),base.to_bytes(8,"little"))
                    self.assertEqual(cpu.memory.read(record,W),module_bytes(base,SIZE,True))
                    self.assertEqual(cpu.toolhelp._snapshots,{})
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
