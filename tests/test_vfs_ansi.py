"""Checked ASCII-only narrow pathname ABI over the immutable virtual files."""
import random
import struct
import tempfile
import unittest
from pathlib import Path

from pe_loader import parse_pe
from tests.test_cli import run_cli
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_sse41_extrema import backends
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import VirtualFiles, file_services, file_service_placeholders

PATH, WPATH, OUT, COUNT = 0x10000, 0x11000, 0x12000, 0x13000
FAIL = 0xffffffff
INVALID = (1<<64)-1
HIGH = 0xfacebeef00000000
READ = 0x80000000
BACKUP = 0x02000000


def record(size, attr=1):
    return struct.pack("<IQQQII",attr,116444736000000000,116444736000000000,
                       116444736000000000,0,size)


class AnsiFileTests(unittest.TestCase):
    def setup_table(self, files, tree=False):
        self.mem=Memory()
        for addr in (PATH,WPATH,OUT,COUNT):self.mem.map(addr,1024,"rw",b"!"*1024)
        self.table=VirtualFiles(files,tree=tree)
        self.errors=[]
        self.api=file_services(self.table,self.mem,set_last_error=self.errors.append)

    def call(self,name,*args):return self.api["kernel32.dll",name](*args)

    def path(self,name,wide=False):
        addr=WPATH if wide else PATH
        raw=name.encode("utf-16-le" if wide else "ascii")+(b"\0\0" if wide else b"\0")
        self.mem.write(addr,raw)
        return addr

    def open(self,addr,access=READ,flags=0,wide=False):
        return self.call("CreateFileW" if wide else "CreateFileA",addr,HIGH|access,
                         HIGH|7,0,HIGH|3,HIGH|flags,0)

    def error(self,err,result,name,*args):
        before=len(self.errors)
        self.assertEqual(self.call(name,*args),result)
        self.assertEqual(self.errors[before:],[err])

    def test_exact_byte_spans_terminator_and_non_ascii(self):
        self.setup_table({"asset":b"abc","a"*259:b"x","é":b"unicode"})
        for ptr,raw in ((0x20000,b"asset\0"),((1<<64)-6,b"asset\0"),
                        (0x22000,b"a"*259+b"\0")):
            self.mem.map(ptr,len(raw),"r",raw)
            self.assertEqual(self.call("GetFileAttributesA",ptr),1)
            expected_handle=0x20000+len(self.table._handles)
            self.assertEqual(self.open(ptr),expected_handle)
        self.mem.map(0x23000,261,"r",b"a"*260+b"\0")
        self.mem.map(0x24000,5,"r",b"asset")
        self.mem.map(0x25000,6,"w",b"asset\0")
        for ptr in (0,-1,True,0x23000,0x24000,0x25000,1<<64):
            self.error(87,FAIL,"GetFileAttributesA",ptr)
            self.error(87,INVALID,"CreateFileA",ptr,READ,0,0,3,0,0)
        # Reject every non-ASCII byte, without allocating or using host code pages.
        before=self.table._next_handle
        for byte in range(128,256):
            self.mem.write(PATH,b"a"+bytes((byte,))+b"\0")
            self.error(87,FAIL,"GetFileAttributesA",PATH)
            self.error(87,0,"GetFileAttributesExA",PATH,0,OUT)
            self.error(87,INVALID,"CreateFileA",PATH,0,0,0,3,0,0)
        self.assertEqual(self.table._next_handle,before)
        self.assertEqual(self.mem.read(OUT,36),b"!"*36)
        self.assertEqual(self.call("GetFileAttributesW",self.path("é",True)),1)

    def test_independent_handles_and_exact_metadata_aliasing(self):
        self.setup_table({"asset":b"abcdef","empty":b""})
        self.errors.append(123)
        a=self.open(self.path("C:/unrelated/ASSET"));w=self.open(self.path("asset",True),wide=True)
        self.assertNotEqual(a,w)
        self.assertEqual(self.table.read(a,2),b"ab")
        self.assertEqual(self.table.read(w,3),b"abc")
        for name,size in (("asset",6),("empty",0)):
            p=self.path(name)
            self.mem.write(OUT,b"!"*64)
            self.assertEqual(self.call("GetFileAttributesExA",p,HIGH,OUT+1),1)
            self.assertEqual(self.mem.read(OUT,64),b"!"+record(size)+b"!"*27)
            self.assertEqual(self.call("GetFileAttributesExW",self.path(name,True),0,OUT+1),1)
            self.assertEqual(self.mem.read(OUT,64),b"!"+record(size)+b"!"*27)
            self.assertEqual(self.call("GetFileAttributesExA",p,0,p),1)
            self.assertEqual(self.mem.read(p,36),record(size))
        self.assertEqual(self.table.read(a,10),b"cdef")
        self.assertEqual(self.table.read(w,10),b"def")
        self.assertEqual(self.errors,[123])
        self.assertEqual(self.call("CloseHandle",a),1)
        self.assertEqual(self.call("CloseHandle",w),1)

    def test_tree_current_directory_and_missing_name_distinctions(self):
        self.setup_table({"folder/asset":b"abc","folder/empty":b"","root":b"z"},tree=True)
        self.assertEqual(self.call("SetCurrentDirectoryW",self.path("folder",True)),1)
        for name,size,attr in (("asset",3,1),("EMPTY",0,1),(".",0,16),
                               ("C:/Xpider/folder/asset",3,1),("C:/Xpider",0,16)):
            p=self.path(name)
            self.assertEqual(self.call("GetFileAttributesA",p),attr)
            self.assertEqual(self.call("GetFileAttributesExA",p,0,OUT),1)
            self.assertEqual(self.mem.read(OUT,36),record(size,attr))
            if attr==1:
                h=self.open(p);self.assertNotEqual(h,INVALID)
                self.assertEqual(self.table.size(h),size);self.assertEqual(self.call("CloseHandle",h),1)
            else:
                h=self.open(p,access=0x81,flags=BACKUP)
                self.assertNotEqual(h,INVALID);self.assertEqual(self.call("CloseHandle",h),1)
        for name,err in (("missing",2),("missing/sub",3),("C:/outside/asset",87),
                         ("../asset",87),("//host/folder/asset",87)):
            ptr=self.path(name)
            self.error(err,FAIL,"GetFileAttributesA",ptr)
            self.error(err,0,"GetFileAttributesExA",ptr,0,OUT)
            self.error(err,INVALID,"CreateFileA",ptr,READ,0,0,3,0,0)
        self.assertEqual(self.table.current_directory,"C:\\Xpider\\folder")

    def test_failure_does_not_allocate_or_change_output(self):
        self.setup_table({"asset":b"abc"})
        ptr=self.path("asset")
        self.mem.map(0x20000,35,"rw",b"!"*35)
        self.mem.map(0x21000,36,"r",b"!"*36)
        self.mem.map((1<<64)-36,36,"rw",b"!"*36)
        for output in (0,0x20000,0x21000,(1<<64)-35,1<<64):
            self.error(87,0,"GetFileAttributesExA",ptr,0,output)
        self.error(87,0,"GetFileAttributesExA",ptr,HIGH|1,OUT)
        self.assertEqual(self.mem.read(OUT,36),b"!"*36)
        self.assertEqual(self.mem.read(0x20000,35),b"!"*35)
        self.assertEqual(self.mem.read(0x21000,36),b"!"*36)
        self.assertEqual(self.call("GetFileAttributesExA",ptr,HIGH,(1<<64)-36),1)
        self.assertEqual(self.mem.read((1<<64)-36,36),record(3))
        base=[READ,0,0,3,0,0]
        for i,v in ((0,0x40000000),(1,8),(2,1),(3,2),(4,0x40000000),(5,1)):
            args=base.copy();args[i]=v
            self.error(87,INVALID,"CreateFileA",ptr,*args)
        self.assertEqual(self.open(ptr),0x20000)
        self.assertEqual(len(self.table._handles),1)

    def test_seeded_flat_name_and_cursor_ledger(self):
        self.setup_table({f"asset{i}":bytes([i])*i for i in range(1,17)})
        rng=random.Random(31015)
        next_handle=0x20000
        for step in range(2048):
            n=rng.randrange(1,21)
            leaf="".join(c.upper() if rng.randrange(2) else c for c in f"asset{n}")
            name=rng.choice(("", "C:/virtual/","X:\\other\\","\\\\?\\D:\\abc\\"))+leaf
            ptr=self.path(name)
            if n>16:
                self.error(2,FAIL,"GetFileAttributesA",ptr)
                self.error(2,0,"GetFileAttributesExA",ptr,0,OUT)
                self.error(2,INVALID,"CreateFileA",ptr,READ,0,0,3,0,0)
                continue
            self.assertEqual(self.call("GetFileAttributesA",ptr),1)
            self.assertEqual(self.call("GetFileAttributesExA",ptr,HIGH,OUT),1)
            self.assertEqual(self.mem.read(OUT,36),record(n))
            h=self.open(ptr);self.assertEqual(h,next_handle);next_handle+=1
            cursor=rng.randrange(n+1)
            self.assertEqual(self.table.read(h,cursor),bytes([n])*cursor)
            self.assertEqual(self.call("GetFileAttributesExA",ptr,0,OUT),1)
            self.assertEqual(self.table.read(h,32),bytes([n])*(n-cursor))
            self.assertEqual(self.call("CloseHandle",h),1)
        self.assertEqual(self.table._next_handle,next_handle)


def guest():
    names=("CreateFileA","CreateFileA","GetFileAttributesA","GetFileAttributesExA",
           "ReadFile","CloseHandle","SetLastError","GetLastError")
    iats=[0x2200+8*i for i in range(len(names))]
    code=bytearray.fromhex("48 83 ec 38")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(i):rel("ff 15",iats[i])
    def save(i):rel("89 05",0x3180+4*i)
    emit("b9 7b 00 00 00");call(6)
    for i in (0,1):
        rel("48 8d 0d",0x2580)
        emit("ba 00 00 00 80 45 31 c0 45 31 c9")
        emit("48 c7 44 24 20 03 00 00 00 48 c7 44 24 28 00 00 00 00 48 c7 44 24 30 00 00 00 00")
        call(i);save(i);emit("48 89 c3")
        emit("48 89 d9");rel("48 8d 15",0x3100+4*i)
        emit("41 b8 03 00 00 00");rel("4c 8d 0d",0x3110+4*i)
        emit("48 c7 44 24 20 00 00 00 00");call(4);save(2+i)
        emit("48 89 d9");call(5);save(4+i)
    rel("48 8d 0d",0x2580);call(2);save(6)
    rel("48 8d 0d",0x2580);emit("31 d2");rel("4c 8d 05",0x3120);call(3);save(7)
    call(7);save(8)
    rel("48 8d 0d",0x2580);emit("31 d2 45 31 c0 45 31 c9")
    emit("48 c7 44 24 20 02 00 00 00 48 c7 44 24 28 00 00 00 00 48 c7 44 24 30 00 00 00 00")
    call(0);save(9);call(7);save(10)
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
    data[0x980:0x986]=b"asset\0"
    return data


class AnsiFileGuestTests(unittest.TestCase):
    def test_authored_guest_duplicate_iats_stack_arguments_and_opt_in(self):
        image=parse_pe(guest())
        with self.assertRaises(PEExecutionError):create_pe_cpu(image,win32_threads=True)
        for name in ("CreateFileA","GetFileAttributesA","GetFileAttributesExA"):
            self.assertIn(("kernel32.dll",name),file_service_placeholders())
        for tree in (False,True):
            for backend in backends():
                cpu=create_pe_cpu(image,return_from_entry=True,win32_threads=True,
                                  files={"asset":b"abc"},file_tree=tree,backend=backend)
                try:
                    cpu.memory.write(IMAGE_BASE+0x3100,b"!"*0x80)
                    cpu.run(1000)
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100,8),b"abc!abc!")
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3110,8),struct.pack("<II",3,3))
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3120,36),record(3))
                    self.assertEqual(struct.unpack("<11I",cpu.memory.read(IMAGE_BASE+0x3180,44)),
                                     (0x20000,0x20001,1,1,1,1,1,1,123,FAIL,87))
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"guest.exe";path.write_bytes(guest())
            files=Path(root)/"files";files.mkdir();(files/"asset").write_bytes(b"abc")
            self.assertNotEqual(run_cli("check-pe",str(path),"--win32-threads").returncode,0)
            for verb in ("check-pe","run-pe"):
                result=run_cli(verb,str(path),"--return-from-entry","--win32-threads","--vfs-dir",str(files))
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
