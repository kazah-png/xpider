"""Descriptive fixed capacity for the supplied read-only virtual tree."""
import itertools
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_sse41_extrema import backends
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import VirtualFiles, file_services, file_service_placeholders

NAMES=("GetDiskFreeSpaceExW","GetDiskFreeSpaceExA")
PATH,OUT=0x10000,0x20000
FILES={"root":b"abc","d/a":b"abc","d/b":b"","d/nested/c":b"12345","é/x":b"12"}
TOTAL=sum(map(len,FILES.values()))


class FileCapacityTests(unittest.TestCase):
    def setUp(self):
        self.mem=Memory();self.mem.map(PATH,1024,"rw",b"!"*1024)
        self.mem.map(OUT,128,"rw",b"!"*128)
        self.table=VirtualFiles(FILES,tree=True)
        self.errors=[123]
        self.api=file_services(self.table,self.mem,set_last_error=self.errors.append)

    def call(self,wide,root=0,outputs=(OUT+1,OUT+17,OUT+33)):
        return self.api["kernel32.dll",NAMES[not wide]](root,*outputs)

    def path(self,name,wide):
        raw=name.encode("utf-16-le" if wide else "ascii")+(b"\0\0" if wide else b"\0")
        self.mem.write(PATH,raw);return PATH

    def assert_fields(self,outputs,total=TOTAL):
        expected=bytearray(b"!"*128)
        for ptr,value in zip(outputs,(0,total,0)):
            if ptr:expected[ptr-OUT:ptr-OUT+8]=struct.pack("<Q",value)
        self.assertEqual(self.mem.read(OUT,128),expected)

    def test_only_tree_binding_and_optional_exact_qwords(self):
        flat=VirtualFiles({"x":b"x"})
        for name in NAMES:
            key=("kernel32.dll",name)
            self.assertNotIn(key,file_service_placeholders())
            self.assertNotIn(key,file_services(flat,self.mem))
            self.assertIn(key,file_service_placeholders(tree=True))
            self.assertIn(key,self.api)
        for wide in (False,True):
            for bits in itertools.product((0,1),repeat=3):
                outputs=tuple(OUT+16*i+1 if bit else 0 for i,bit in enumerate(bits))
                self.mem.write(OUT,b"!"*128)
                self.assertEqual(self.call(wide,0,outputs),1)
                self.assert_fields(outputs)
        self.assertEqual(self.errors,[123])

    def test_existing_directory_aliases_volume_wide_extent_and_cursor_independence(self):
        h=self.table.open("root")
        self.assertEqual(self.table.read(h,2),b"ab")
        mapping,err=self.table.create_mapping(h,0)
        self.assertEqual(err,0)
        directory,err=self.table.open_directory("d",read_attributes=True,list_directory=True)
        self.assertEqual(err,0)
        self.assertEqual(self.table.change_directory("d"),0)
        before=self.table._next_handle
        for wide in (False,True):
            for path in (".","nested","nested/","C:/Xpider/d/","C:\\Xpider",
                         "C:\\","c:/","\\\\?\\c:\\","\\\\?\\C:\\Xpider\\d\\nested"):
                self.mem.write(OUT,b"!"*128)
                self.assertEqual(self.call(wide,self.path(path,wide)),1)
                self.assert_fields((OUT+1,OUT+17,OUT+33))
        # Wide non-ASCII directories remain supported; A never guesses a code page.
        self.assertEqual(self.call(True,self.path("C:/Xpider/é",True)),1)
        self.assertEqual(self.table._next_handle,before)
        self.assertEqual(self.table.read(h,4),b"c")
        self.assertEqual(self.table._handles[directory].directory_cursor,0)
        self.assertEqual(self.table.current_directory,"C:\\Xpider\\d")
        self.assertEqual(self.table.close(mapping),1)
        self.assertEqual(self.errors,[123])

    def test_invalid_paths_and_unrepresentable_narrow_input(self):
        for wide in (False,True):
            for name,err in (("missing",3),("missing/sub",3),("root",267),("d/a",267),
                             ("C:/outside",87),("D:\\",87),("../d",87),
                             ("//host/share",87),("",87),("d//",87)):
                self.mem.write(OUT,b"!"*128)
                before=len(self.errors)
                self.assertEqual(self.call(wide,self.path(name,wide)),0)
                self.assertEqual(self.errors[before:],[err],name)
                self.assertEqual(self.mem.read(OUT,128),b"!"*128)
        for ptr in (0x90000,-1,True,1<<64):
            self.assertEqual(self.call(True,ptr),0);self.assertEqual(self.errors[-1],87)
        self.mem.write(PATH,b"\xe9\0")
        self.assertEqual(self.call(False,PATH),0);self.assertEqual(self.errors[-1],87)
        self.assertEqual(self.mem.read(OUT,128),b"!"*128)

    def test_output_overlap_readonly_short_and_aliased_input(self):
        self.mem.map(0x30000,7,"rw",b"!"*7)
        self.mem.map(0x31000,8,"r",b"!"*8)
        self.mem.map((1<<64)-8,8,"rw",b"!"*8)
        valid=(OUT+1,OUT+17,OUT+33)
        for wide in (False,True):
            for i,j in itertools.combinations(range(3),2):
                bad=list(valid);bad[j]=bad[i]+7
                self.mem.write(OUT,b"!"*128)
                self.assertEqual(self.call(wide,0,bad),0)
                self.assertEqual(self.errors[-1],87)
                self.assertEqual(self.mem.read(OUT,128),b"!"*128)
            for i in range(3):
                for invalid in (0x30000,0x31000,(1<<64)-7,1<<64,-1,True):
                    bad=list(valid);bad[i]=invalid
                    self.assertEqual(self.call(wide,0,bad),0)
                    self.assertEqual(self.errors[-1],87)
                    self.assertEqual(self.mem.read(OUT,128),b"!"*128)
            self.assertEqual(self.call(wide,self.path("C:/Xpider/d",wide),(0,PATH,0)),1)
            self.assertEqual(self.mem.read(PATH,8),struct.pack("<Q",TOTAL))
            self.assertEqual(self.call(wide,0,(0,(1<<64)-8,0)),1)
            self.assertEqual(self.mem.read((1<<64)-8,8),struct.pack("<Q",TOTAL))
        self.assertEqual(self.mem.read(0x30000,7),b"!"*7)
        self.assertEqual(self.mem.read(0x31000,8),b"!"*8)

    def test_empty_maximum_and_seeded_logical_size_ledger(self):
        blob=bytes(16*1024*1024)
        for files in ({}, {"x":b""}, {f"d/{i}":blob for i in range(4)}):
            table=VirtualFiles(files,tree=True);api=file_services(table,self.mem)
            self.mem.write(OUT,b"!"*128)
            self.assertEqual(api["kernel32.dll",NAMES[0]](0,OUT+1,OUT+17,OUT+33),1)
            self.assert_fields((OUT+1,OUT+17,OUT+33),sum(map(len,files.values())))
        rng=random.Random(153027)
        for tick in range(2048):
            lengths=[rng.randrange(257) for _ in range(rng.randrange(1,33))]
            files={f"d{i%4}/f{i}":bytes([i])*v for i,v in enumerate(lengths)}
            table=VirtualFiles(files,tree=True);api=file_services(table,self.mem)
            self.mem.write(OUT,b"!"*128)
            wide=bool(tick&1);path=self.path(f"d{rng.randrange(min(4,len(lengths)))}",wide)
            self.assertEqual(api["kernel32.dll",NAMES[not wide]](path,OUT+1,OUT+17,OUT+33),1)
            self.assert_fields((OUT+1,OUT+17,OUT+33),sum(lengths))
            self.assertEqual(table._next_handle,0x20000)


def guest():
    names=(NAMES[0],NAMES[1],NAMES[1],"GetLastError","SetLastError")
    iats=[0x2200+8*i for i in range(len(names))]
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(i):rel("ff 15",iats[i])
    def save(i):rel("89 05",0x3180+4*i)
    emit("b9 7b 00 00 00");call(4)
    for i,addr in enumerate((0x2580,0x25a0,0x25b0)):
        rel("48 8d 0d",addr)
        rel("48 8d 15",0x3100+24*i)
        rel("4c 8d 05",0x3108+24*i)
        rel("4c 8d 0d",0x3110+24*i)
        call(i);save(i)
    call(3);save(3)
    rel("48 8d 0d",0x25c0);emit("31 d2 45 31 c0 45 31 c9")
    call(1);save(4);call(3);save(5)
    emit("48 83 c4 28 31 c0 c3")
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
    for addr,raw in ((0x2580,"C:\\".encode("utf-16-le")+b"\0\0"),
                     (0x25a0,b"d\0"),(0x25b0,b"missing\0"),(0x25c0,b"root\0")):
        at=0x400+addr-0x2000;data[at:at+len(raw)]=raw
    return data


class FileCapacityGuestTests(unittest.TestCase):
    def test_authored_guest_tree_opt_in_repeated_imports_and_last_error(self):
        image=parse_pe(guest())
        for kwargs in ({},{"files":FILES}):
            with self.assertRaises(PEExecutionError):create_pe_cpu(image,win32_threads=True,**kwargs)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,win32_threads=True,
                              files=FILES,file_tree=True,backend=backend)
            try:
                cpu.memory.write(IMAGE_BASE+0x3100,b"!"*72)
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100,72),
                                 struct.pack("<3Q",0,TOTAL,0)*2+b"!"*24)
                # The missing-directory call sets 3. Existing file is not
                # a directory and replaces it with 267.
                self.assertEqual(struct.unpack("<6I",cpu.memory.read(IMAGE_BASE+0x3180,24)),
                                 (1,1,0,3,0,267))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
