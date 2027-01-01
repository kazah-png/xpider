"""Checked extended Win32 search over the bounded immutable namespace."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_vfs_find_ansi import record
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import VirtualFiles, file_services, file_service_placeholders

PATH, OUT, WOUT = 0x10000, 0x11000, 0x12000
INVALID = (1 << 64)-1
HIGH = 0xa5a5a5a500000000


class ExtendedFindTests(unittest.TestCase):
    def setup_table(self, files, tree=False):
        self.table=VirtualFiles(files,tree=tree)
        self.mem=Memory()
        for addr in (PATH,OUT,WOUT):
            self.mem.map(addr,1024,"rw",b"!"*1024)
        self.errors=[123]
        self.api=file_services(self.table,self.mem,set_last_error=self.errors.append)

    def call(self,name,*args):
        return self.api["kernel32.dll",name](*args)

    def start(self,pattern,level=0,search=0,flags=0,*,wide=False,output=None,filter=0):
        self.mem.write(PATH,pattern.encode("utf-16-le" if wide else "ascii")+
                       (b"\0\0" if wide else b"\0"))
        return self.call("FindFirstFileExW" if wide else "FindFirstFileExA",
                         PATH,level,(WOUT if wide else OUT) if output is None else output,
                         search,filter,flags)

    def check_result(self,name,size,attributes=1,*,wide=False,output=None):
        output=(WOUT if wide else OUT) if output is None else output
        want=record(name,size,attributes,wide=wide)
        self.assertEqual(self.mem.read(output,len(want)),want)

    def test_all_supported_info_search_and_hint_combinations(self):
        for tree in (False,True):
            self.setup_table({"a":b"a","b/sub":b"xx","c":b"ccc","d/leaf":b""},tree)
            for wide in (False,True):
                for level in (0,1):
                    for search in (0,1):
                        for flags in (0,2):
                            path="*.*"
                            h=self.start(path,HIGH|level,HIGH|search,HIGH|flags,wide=wide)
                            if search and not tree:
                                self.assertEqual(h,INVALID)
                                self.assertEqual(self.errors[-1],2)
                                continue
                            want=([("b",0,16),("d",0,16)] if search else
                                  [("a",1,1),("b",0,16),("c",3,1),("d",0,16)] if tree else
                                  [("a",1,1),("c",3,1),("leaf",0,1),("sub",2,1)])
                            self.assertNotEqual(h,INVALID)
                            self.check_result(*want[0],wide=wide)
                            for i,(name,size,attr) in enumerate(want[1:]):
                                w=bool(i%2)
                                self.assertEqual(self.call("FindNextFileW" if w else "FindNextFileA",
                                                           h,WOUT if w else OUT),1)
                                self.check_result(name,size,attr,wide=w)
                            self.assertEqual(self.call("FindNextFileA",h,OUT),0)
                            self.assertEqual(self.errors[-1],18)
                            self.assertEqual(self.call("FindClose",h),1)

    def test_directory_filter_precedes_ascii_projection_and_shares_next_cursor(self):
        self.setup_table({"a":b"file","b/asset":b"x","é/another":b"y","😀/one":b"z"},True)
        h=self.start("*",1,1,2)
        self.check_result("b",0,16)
        before=self.mem.read(OUT,1024)
        self.assertEqual(self.call("FindNextFileA",h,OUT),0)
        self.assertEqual(self.errors[-1],1113)
        self.assertEqual(self.mem.read(OUT,1024),before)
        self.assertEqual(self.call("FindNextFileW",h,WOUT),1)
        self.check_result("é",0,16,wide=True)
        self.assertEqual(self.call("FindNextFileW",h,WOUT),1)
        self.check_result("😀",0,16,wide=True)
        self.assertEqual(self.call("FindNextFileW",h,WOUT),0)
        self.assertEqual(self.errors[-1],18)
        for pattern,error in (("a",2),("b/*",2),("missing/*",3),("../*",87),("C:/outside/*",87)):
            before=self.table._next_handle
            self.assertEqual(self.start(pattern,1,1,2),INVALID)
            self.assertEqual(self.errors[-1],error)
            self.assertEqual(self.table._next_handle,before)

    def test_invalid_fields_never_allocate_or_write(self):
        self.setup_table({"a":b"x","b/dir":b"y"},True)
        for wide in (False,True):
            for level,search,flags,filter in ([(i,0,0,0) for i in (2,3,0xffffffff)]+
                     [(0,i,0,0) for i in (2,3,0xffffffff)]+
                     [(0,0,1<<i,0) for i in range(32) if i!=1]+
                     [(0,0,0,1),(0,0,2,1<<32),(1,1,2,INVALID)]):
                self.assertEqual(self.start("*",level,search,flags,wide=wide,filter=filter),INVALID)
                self.assertEqual(self.errors[-1],87)
                self.assertEqual(self.table._next_handle,0x20000)
                self.assertEqual(self.mem.read(OUT,1024),b"!"*1024)
                self.assertEqual(self.mem.read(WOUT,1024),b"!"*1024)
        self.assertEqual(self.table._searches,{})

    def test_exact_record_alias_split_and_address_end(self):
        self.setup_table({"a/dir":b"y"},True)
        for wide,n,base in ((False,320,0x20000),(True,592,0x30000)):
            self.mem.map(base,n-1,"rw",b"!"*(n-1))
            self.mem.map(base+0x1000,n,"r",b"!"*n)
            self.mem.map(base+0x2000,n//2,"rw",b"!"*(n//2))
            self.mem.map(base+0x2000+n//2,n//2,"rw",b"!"*(n//2))
            self.mem.map((1<<64)-n,n,"rw",b"!"*n)
            before=self.table._next_handle
            for addr in (0,base,base+0x1000,base+0x2000,(1<<64)-n+1):
                self.assertEqual(self.start("*",1,1,2,wide=wide,output=addr),INVALID)
                self.assertEqual(self.errors[-1],87)
                self.assertEqual(self.table._next_handle,before)
            self.assertEqual(self.mem.read(base,n-1),b"!"*(n-1))
            h=self.start("*",1,1,2,wide=wide,output=(1<<64)-n)
            self.assertNotEqual(h,INVALID)
            self.check_result("a",0,16,wide=wide,output=(1<<64)-n)
            self.assertEqual(self.call("FindClose",h),1)
            self.mem.unmap((1<<64)-n,n)
            h=self.start("*",1,1,2,wide=wide,output=PATH)
            self.assertNotEqual(h,INVALID)
            self.check_result("a",0,16,wide=wide,output=PATH)
            self.assertEqual(self.call("FindClose",h),1)

    def test_seeded_interleaved_filtered_search_ledger(self):
        rng=random.Random(0xface31)
        files={f"x{i:02}/child":b"y" for i in range(0,20,2)}
        files.update({f"x{i:02}":bytes(i) for i in range(1,20,2)})
        self.setup_table(files,True)
        next_handle=0x20000
        ledger={}
        for _ in range(4096):
            op=rng.randrange(3)
            if op==0:
                dirs=bool(rng.randrange(2))
                wide=bool(rng.randrange(2))
                entries=[(f"x{i:02}",0 if i%2==0 else i,16 if i%2==0 else 1)
                         for i in range(20) if not dirs or i%2==0]
                h=self.start("X??",rng.randrange(2),int(dirs),2*rng.randrange(2),wide=wide)
                if len(ledger)==32:
                    self.assertEqual(h,INVALID)
                    self.assertEqual(self.errors[-1],4)
                    continue
                self.assertEqual(h,next_handle)
                next_handle+=1
                self.check_result(*entries[0],wide=wide)
                ledger[h]=entries[1:]
            elif ledger:
                h=rng.choice(tuple(ledger))
                if op==1:
                    wide=bool(rng.randrange(2))
                    result=self.call("FindNextFileW" if wide else "FindNextFileA",
                                     h,WOUT if wide else OUT)
                    if ledger[h]:
                        self.assertEqual(result,1)
                        self.check_result(*ledger[h].pop(0),wide=wide)
                    else:
                        self.assertEqual(result,0)
                        self.assertEqual(self.errors[-1],18)
                else:
                    self.assertEqual(self.call("FindClose",h),1)
                    del ledger[h]
        self.assertEqual(self.table._next_handle,next_handle)
        self.assertEqual(set(self.table._searches),set(ledger))

    def test_authored_guest_duplicate_imports_and_two_stack_slots(self):
        image=guest()
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,win32_threads=True)
        for name in ("FindFirstFileExA","FindFirstFileExW"):
            self.assertIn(("kernel32.dll",name),file_service_placeholders())
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,win32_threads=True,
                              files={"a":b"file","b/asset":b"b","c/leaf":b"c"},
                              file_tree=True,backend=backend)
            try:
                cpu.memory.map(OUT,320,"rw",b"!"*320)
                cpu.memory.map(WOUT,592,"rw",b"!"*592)
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(OUT,320),record("b",0,16))
                self.assertEqual(cpu.memory.read(WOUT,592),record("b",0,16,wide=True))
                self.assertEqual(struct.unpack("<10I",cpu.memory.read(IMAGE_BASE+0x3100,40)),
                                 (0x20000,1,0x20001,1,0xffffffff,87,
                                  0x20002,1,0xffffffff,87))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()


def guest(pattern="*"):
    names=("FindFirstFileExA","FindFirstFileExA","FindFirstFileExW","FindFirstFileExW",
           "FindClose","GetLastError")
    code=bytearray.fromhex("48 83 ec 38")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(i):rel("ff 15",0x2200+8*i)
    def save(i):rel("89 05",0x3100+4*i)
    for slot,(i,wide,bad) in enumerate(((0,False,0),(1,False,0),(0,False,5),(2,True,0),(3,True,6))):
        rel("48 8d 0d",0x2590 if wide else 0x2580)
        emit("ba 01 00 00 00")
        emit("49 b8");code.extend(struct.pack("<Q",WOUT if wide else OUT))
        emit("41 b9 01 00 00 00")
        emit("48 c7 44 24 20");code.extend(struct.pack("<I",1 if bad==5 else 0))
        emit("48 c7 44 24 28");code.extend(struct.pack("<I",1 if bad==6 else 2))
        call(i);save(2*slot)
        if bad:
            call(5)
        else:
            emit("48 89 c1");call(4)
        save(2*slot+1)
    emit("48 83 c4 38 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2100,0,0,0x2300,0x2200)
    struct.pack_into("<IIIII",data,0x454,0,0,0,0,0)
    data[0x700:0x70d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x2340+0x30*i
        struct.pack_into("<Q",data,0x500+i*8,rva)
        struct.pack_into("<Q",data,0x600+i*8,rva)
        raw=b"\0\0"+name.encode()+b"\0";at=0x400+rva-0x2000
        data[at:at+len(raw)]=raw
    narrow=pattern.encode("ascii")+b"\0"
    wide=pattern.encode("utf-16-le")+b"\0\0"
    assert len(narrow)<=16 and len(wide)<=16
    data[0x980:0x980+len(narrow)]=narrow
    data[0x990:0x990+len(wide)]=wide
    return parse_pe(data)
