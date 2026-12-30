"""Named discovery of the immutable VFS's sole default data stream."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from tests.test_sse41_extrema import backends
from tests.test_vfs_find_ansi import record as file_record
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import VirtualFiles, file_services, file_service_placeholders

PATH, OUT = 0x10000, 0x12000
INVALID = (1 << 64)-1
HIGH = 0xfacebeef00000000
SIZE = 600


def stream_record(size):
    return struct.pack("<q",size)+"::$DATA".encode("utf-16-le")+bytes(578)


class StreamSearchTests(unittest.TestCase):
    def setup_table(self,files,tree=False):
        self.table=VirtualFiles(files,tree=tree)
        self.mem=Memory()
        for addr in (PATH,OUT):
            self.mem.map(addr,1024,"rw",b"!"*1024)
        self.errors=[123]
        self.api=file_services(self.table,self.mem,set_last_error=self.errors.append)

    def call(self,name,*args):return self.api["kernel32.dll",name](*args)

    def name(self,name):
        self.mem.write(PATH,name.encode("utf-16-le")+bytes(2))
        return PATH

    def start(self,name,level=0,flags=0,out=OUT):
        return self.call("FindFirstStreamW",self.name(name),level,out,flags)

    def test_seeded_extents_and_shared_file_metadata(self):
        rng=random.Random(30191)
        sizes=[0,1,2,255,256,4095,4096,65535]+[rng.randrange(65536) for _ in range(24)]
        for tree in (False,True):
            names=[f"d/asset{i:02}" for i in range(len(sizes))]
            self.setup_table({name:bytes(size) for name,size in zip(names,sizes)},tree)
            for name,size in zip(names,sizes):
                file=self.table.open(name)
                self.assertNotEqual(file,INVALID)
                self.table.seek(file,size+9,allow_past_end=True)
                name_alias=("C:\\Xpider\\"+name.upper() if tree else "any/path/"+name.upper())
                for alias in (name,name_alias):
                    self.mem.write(OUT,b"!"*1024)
                    h=self.start(alias,HIGH,HIGH,OUT+1)
                    self.assertNotEqual(h,INVALID)
                    self.assertEqual(self.mem.read(OUT,1024),b"!"+stream_record(size)+b"!"*423)
                    self.assertEqual(self.table.handle_count(),2)
                    # Compare the same size/name in the handle metadata,
                    # independent of its file cursor.
                    self.assertEqual(self.call("GetFileInformationByHandleEx",file,7,OUT+608,38),1)
                    handle_data=self.mem.read(OUT+608,38)
                    self.assertEqual(struct.unpack_from("<Q",handle_data,8)[0],size)
                    self.assertEqual(handle_data[24:38],self.mem.read(OUT+9,14))
                    prior=self.mem.read(OUT,1024)
                    for _ in range(2):
                        self.assertEqual(self.call("FindNextStreamW",h,OUT),0)
                        self.assertEqual(self.errors[-1],38)
                        self.assertEqual(self.mem.read(OUT,1024),prior)
                    self.assertEqual(self.call("FindClose",h),1)
                self.assertEqual(self.table.seek(file,0,1,allow_past_end=True),size+9)
                self.assertEqual(self.table.close(file),1)
            self.assertEqual(self.table.handle_count(),0)
            self.assertEqual(self.table.read_io_counters(),(0,0))

    def test_tree_named_identity_and_no_stream_for_directories(self):
        self.setup_table({"d/é😀.bin":b"abc","f":b""},True)
        self.assertEqual(self.table.change_directory("d"),0)
        for name in ("É😀.BIN","C:/Xpider/d/é😀.bin","\\\\?\\C:\\Xpider\\d\\é😀.bin"):
            h=self.start(name)
            self.assertNotEqual(h,INVALID)
            self.assertEqual(self.mem.read(OUT,SIZE),stream_record(3))
            self.assertEqual(self.call("FindClose",h),1)
        for name,error in ((".",38),("C:\\Xpider",38),("C:\\Xpider\\d",38),
                           ("missing",2),("missing/leaf",3),("C:/outside/f",87),
                           ("../f",87),("*.bin",87),("é😀.bin:other:$DATA",87),
                           ("é😀.bin::$DATA",87),("",87)):
            before=self.table._next_handle
            self.mem.write(OUT,b"!"*1024)
            self.assertEqual(self.start(name),INVALID,(name,error))
            self.assertEqual(self.errors[-1],error,(name,error))
            self.assertEqual(self.mem.read(OUT,1024),b"!"*1024)
            self.assertEqual(self.table._next_handle,before)
        self.assertEqual(self.table.handle_count(),0)
        self.assertEqual(self.table.current_directory,"C:\\Xpider\\d")

    def test_search_types_quota_and_nonrecycled_handles(self):
        self.setup_table({"a":b"a","b":b"b"},False)
        file=self.table.open("a")
        mapping,error=self.table.create_mapping(file,0);self.assertEqual(error,0)
        file_search=self.call("FindFirstFileW",self.name("*"),OUT)
        stream=self.start("a")
        before=self.mem.read(OUT,1024)
        for handle in (file,mapping,file_search,0,INVALID,True,[]):
            self.assertEqual(self.call("FindNextStreamW",handle,OUT),0)
            self.assertEqual(self.errors[-1],6)
        for next_file in ("FindNextFileA","FindNextFileW"):
            self.assertEqual(self.call(next_file,stream,OUT),0)
            self.assertEqual(self.errors[-1],6)
        self.assertEqual(self.call("CloseHandle",stream),0)
        self.assertEqual(self.errors[-1],6)
        self.assertEqual(self.table.duplicate(stream),(0,6))
        self.assertEqual(self.mem.read(OUT,1024),before)
        self.assertEqual(self.call("FindNextFileW",file_search,OUT),1)
        self.assertEqual(self.mem.read(OUT,592),file_record("b",1,1,wide=True))
        handles=[stream,file_search]
        for i in range(30):
            h=self.start("b") if i%2 else self.call("FindFirstFileW",self.name("*"),OUT)
            self.assertNotEqual(h,INVALID);handles.append(h)
        self.assertEqual(self.table.handle_count(),34)
        for h in (self.start("a"),self.call("FindFirstFileA",self.name("*"),OUT)):
            self.assertEqual(h,INVALID)
            self.assertEqual(self.errors[-1],4)
        self.assertEqual(self.call("FindClose",stream),1)
        newest=self.start("b")
        self.assertGreater(newest,max(handles))
        self.assertEqual(self.call("FindNextStreamW",stream,OUT),0)
        self.assertEqual(self.errors[-1],6)
        self.assertEqual(self.call("FindClose",stream),0)
        for h in handles[1:]+[newest]:self.assertEqual(self.call("FindClose",h),1)
        self.assertEqual(self.table.handle_count(),2)
        self.assertEqual(self.table.close(file),1)
        self.assertEqual(self.table.close(mapping),1)

    def test_invalid_args_exact_spans_alias_and_eof(self):
        self.setup_table({"a":b""})
        self.mem.map(0x20000,SIZE-1,"rw",b"!"*(SIZE-1))
        self.mem.map(0x21000,SIZE,"r",b"!"*SIZE)
        self.mem.map(0x22000,SIZE//2,"rw",b"!"*(SIZE//2))
        self.mem.map(0x22000+SIZE//2,SIZE//2,"rw",b"!"*(SIZE//2))
        self.mem.map(0x23000,2,"r",b"a\0")
        self.mem.map(0x23002,2,"r",bytes(2))
        self.mem.map(0x24000,2,"r",b"a\0")
        self.mem.map(0x25000,4,"r",b"\x00\xd8\0\0")
        top=(1<<64)-SIZE;self.mem.map(top,SIZE,"rw")
        for value in (1,0xffffffff,-1,True,[],1<<64):
            self.assertEqual(self.start("a",level=value),INVALID)
            self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.start("a",flags=value),INVALID)
            self.assertEqual(self.errors[-1],87)
        for pointer in (0,-1,True,[],1<<64,0x23000,0x24000,0x25000):
            self.assertEqual(self.call("FindFirstStreamW",pointer,0,OUT,0),INVALID)
            self.assertEqual(self.errors[-1],87)
        for output in (0,0x20000,0x21000,0x22000,top+1,True,[]):
            self.assertEqual(self.start("a",out=output),INVALID)
            self.assertEqual(self.errors[-1],87)
        self.assertEqual(self.table._next_handle,0x20000)
        self.assertEqual(self.table.handle_count(),0)
        self.assertEqual(self.mem.read(OUT,1024),b"!"*1024)
        self.assertEqual(self.mem.read(0x20000,SIZE-1),b"!"*(SIZE-1))
        h=self.start("a",out=top)
        self.assertEqual(self.mem.read(top,SIZE),stream_record(0))
        for output in (0,0x20000,0x21000,0x22000,top+1):
            self.assertEqual(self.call("FindNextStreamW",h,output),0)
            self.assertEqual(self.errors[-1],87)
        self.assertEqual(self.call("FindNextStreamW",h,top),0)
        self.assertEqual(self.errors[-1],38)
        self.assertEqual(self.mem.read(top,SIZE),stream_record(0))
        self.assertEqual(self.call("FindClose",h),1)
        h=self.start("a",out=PATH)
        self.assertEqual(self.mem.read(PATH,SIZE),stream_record(0))
        self.assertEqual(self.call("FindClose",h),1)
        self.table._next_handle=INVALID-1
        self.mem.write(OUT,b"!"*1024)
        self.assertEqual(self.start("a"),INVALID)
        self.assertEqual(self.errors[-1],8)
        self.assertEqual(self.mem.read(OUT,1024),b"!"*1024)
        self.assertEqual(self.table.handle_count(),0)

    def test_seeded_independent_mixed_search_handle_ledger(self):
        rng=random.Random(4218)
        self.setup_table({"a":b"a","b":b"bc","c":b""})
        ledger={};next_handle=0x20000
        for _ in range(4096):
            action=rng.randrange(5)
            if action<2:
                if action==0:
                    h=self.start("c");remaining=None
                else:
                    h=self.call("FindFirstFileW",self.name("*"),OUT);remaining=["b","c"]
                if len(ledger)==32:
                    self.assertEqual(h,INVALID)
                    self.assertEqual(self.errors[-1],4)
                else:
                    self.assertEqual(h,next_handle);next_handle+=1
                    ledger[h]=remaining
                    if remaining is None:self.assertEqual(self.mem.read(OUT,SIZE),stream_record(0))
                    else:self.assertEqual(self.mem.read(OUT,592),file_record("a",1,1,wide=True))
            elif ledger:
                h=rng.choice(tuple(ledger));remaining=ledger[h]
                if action==2:
                    self.assertEqual(self.call("FindClose",h),1);del ledger[h]
                elif action==3:
                    self.assertEqual(self.call("FindNextStreamW",h,OUT),0)
                    self.assertEqual(self.errors[-1],38 if remaining is None else 6)
                else:
                    result=self.call("FindNextFileW",h,OUT)
                    if remaining:
                        leaf=remaining.pop(0)
                        self.assertEqual(result,1)
                        self.assertEqual(self.mem.read(OUT,592),file_record(leaf,2 if leaf=="b" else 0,1,wide=True))
                    else:
                        self.assertEqual(result,0)
                        self.assertEqual(self.errors[-1],6 if remaining is None else 18)
            self.assertEqual(self.table.handle_count(),len(ledger))
            self.assertEqual(self.table._next_handle,next_handle)


def guest():
    names=("FindFirstStreamW","FindNextStreamW","FindClose","CloseHandle",
           "GetLastError","SetLastError","GetProcessHandleCount")
    iat={name:0x2100+i*8 for i,name in enumerate(names)}
    code=bytearray.fromhex("48 81 ec a8 02 00 00")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(name):rel("ff 15",iat[name])
    def save(i):rel("89 05",0x3100+4*i)
    def h():emit("48 89 d9")
    def count(i):
        emit("48 c7 c1 ff ff ff ff");rel("48 8d 15",0x3100+4*i);call("GetProcessHandleCount")
    emit("b9 2a 00 00 00");call("SetLastError")
    rel("48 8d 0d",0x3000);emit("31 d2 4c 8d 44 24 20 45 31 c9")
    call("FindFirstStreamW");emit("48 89 c3");save(0)
    call("GetLastError");save(1)
    count(2)
    for i in (3,5):
        h();emit("48 8d 54 24 20");call("FindNextStreamW");save(i)
        call("GetLastError");save(i+1)
    h();call("CloseHandle");save(7);call("GetLastError");save(8)
    h();call("FindClose");save(9);count(10)
    h();emit("48 8d 54 24 20");call("FindNextStreamW");save(11)
    call("GetLastError");save(12)
    emit("48 81 c4 a8 02 00 00 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2180,0x2100)
    data[0x580:0x58d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x21c0+0x30*i
        struct.pack_into("<Q",data,0x480+i*8,rva);struct.pack_into("<Q",data,0x500+i*8,rva)
        start=0x400+rva-0x2000
        raw=bytes(2)+name.encode("ascii")+bytes(1)
        data[start:start+len(raw)]=raw
    return parse_pe(data)


class StreamGuestTests(unittest.TestCase):
    def test_named_imports_handle_lifetime_and_count_all_engines(self):
        image=guest()
        self.assertIn(("kernel32.dll","FindFirstStreamW"),file_service_placeholders())
        with self.assertRaises(PEExecutionError):create_pe_cpu(image,win32_threads=True)
        for backend in backends():
            for tree in (False,True):
                cpu=create_pe_cpu(image,return_from_entry=True,win32_threads=True,
                                  win32_sync=True,files={"asset":b"data"},file_tree=tree,backend=backend)
                try:
                    base=image.image_base
                    cpu.memory.write(base+0x3000,"asset".encode("utf-16-le")+bytes(2))
                    output=cpu.regs["rsp"]-0x2a8+0x20
                    cpu.memory.write(output,b"!"*608)
                    cpu.run(1000)
                    self.assertEqual(cpu.memory.read(output,608),stream_record(4)+b"!"*8)
                    self.assertEqual(struct.unpack("<13I",cpu.memory.read(base+0x3100,52)),
                                     (0x20000,42,1,0,38,0,38,0,6,1,0,0,6))
                    self.assertEqual(cpu.files.handle_count(),0)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
