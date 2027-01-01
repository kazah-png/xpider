"""One descriptive 96-byte HRESULT disk-space query of the immutable tree."""
import random
import struct
import unittest

from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import VirtualFiles, file_services, file_service_placeholders

NAMES=("GetDiskSpaceInformationW","GetDiskSpaceInformationA")
FILES={"a":bytes(511),"d/b":bytes(2),"d/c":b""}
PATH,OUT=0x10000,0x20000
SIZE=96
INVALID=0x80070057
NOT_FOUND=0x80070003


def expected(logical):
    units=-(-logical//512)
    data=bytearray(SIZE)
    for off in (0,24,48):
        data[off:off+8]=units.to_bytes(8,"little")
    data[88:92]=(1).to_bytes(4,"little")
    data[92:96]=(512).to_bytes(4,"little")
    return bytes(data)


class SpaceInformationTests(unittest.TestCase):
    def setUp(self):
        self.table=VirtualFiles(FILES,tree=True)
        self.mem=Memory()
        self.mem.map(PATH,1024,"rw",b"!"*1024)
        self.mem.map(OUT,128,"rw",b"!"*128)
        self.errors=[123]
        self.api=file_services(self.table,self.mem,set_last_error=self.errors.append)

    def call(self,wide,root=0,out=OUT,api=None):
        return (api or self.api)["kernel32.dll",NAMES[not wide]](root,out)

    def path(self,name,wide):
        self.mem.write(PATH,(name+"\0").encode("utf-16-le" if wide else "ascii"))
        return PATH

    def test_exact_record_roots_and_same_capacity_as_legacy_and_ex(self):
        handle=self.table.open("a")
        self.table.read(handle,4)
        self.assertEqual(self.table.change_directory("d"),0)
        before=self.table.handle_count()
        for wide in (False,True):
            key=("kernel32.dll",NAMES[not wide])
            self.assertNotIn(key,file_service_placeholders())
            self.assertIn(key,file_service_placeholders(tree=True))
            self.assertNotIn(key,file_services(VirtualFiles(FILES),self.mem))
            for root in (None,"C:/","c:\\","\\\\?\\C:\\"):
                self.mem.write(OUT,b"!"*128)
                self.assertEqual(self.call(wide,0 if root is None else self.path(root,wide),OUT+3),0)
                self.assertEqual(self.mem.read(OUT,128),b"!"*3+expected(513)+b"!"*29)
            suffix="W" if wide else "A"
            self.assertEqual(self.api["kernel32.dll","GetDiskFreeSpace"+suffix](
                0,OUT,OUT+4,OUT+8,OUT+12),1)
            self.assertEqual(struct.unpack("<4I",self.mem.read(OUT,16)),(1,512,0,2))
            self.assertEqual(self.api["kernel32.dll","GetDiskFreeSpaceEx"+suffix](0,0,OUT,0),1)
            self.assertEqual(int.from_bytes(self.mem.read(OUT,8),"little"),513)
        self.assertEqual(self.errors,[123])
        self.assertEqual(self.table.handle_count(),before)
        self.assertEqual(len(self.table.read(handle,1000)),507)
        self.assertEqual(self.table.current_directory,"C:\\Xpider\\d")

    def test_path_rejections_hresult_last_error_and_no_writes(self):
        for wide in (False,True):
            for name in ("","C:","D:\\","C:/Xpider",".","d","//host/share"):
                self.assertEqual(self.call(wide,self.path(name,wide)),NOT_FOUND)
                self.assertEqual(self.errors[-1],3)
            for ptr in (-1,True,0.0,2**64,0x90000):
                self.assertEqual(self.call(wide,ptr),INVALID)
                self.assertEqual(self.errors[-1],87)
            self.mem.write(PATH,b"x"*1024)
            self.assertEqual(self.call(wide,PATH),INVALID)
            self.assertEqual(self.errors[-1],87)
        self.assertEqual(self.mem.read(OUT,128),b"!"*128)
        self.mem.write(PATH,b"\xff\0")
        self.assertEqual(self.call(False,PATH),INVALID)
        self.mem.write(PATH,b"\x00\xd8\0\0")
        self.assertEqual(self.call(True,PATH),INVALID)

    def test_complete_output_spans_alias_end_and_write_only(self):
        maximum=2**64-SIZE
        self.mem.map(maximum,SIZE,"rw",b"!"*SIZE)
        self.mem.map(0x30000,SIZE-1,"rw",b"!"*(SIZE-1))
        self.mem.map(0x31000,SIZE,"r",b"!"*SIZE)
        self.mem.map(0x32000,SIZE//2,"rw",b"!"*(SIZE//2))
        self.mem.map(0x32000+SIZE//2,SIZE//2,"rw",b"!"*(SIZE//2))
        self.mem.map(0x33000,SIZE,"w")
        for wide in (False,True):
            for ptr in (0,-1,True,1.0,2**64,maximum+1,0x30000,0x31000,0x32000,OUT+33):
                self.assertEqual(self.call(wide,0,ptr),INVALID)
                self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.mem.read(OUT,128),b"!"*128)
            self.assertEqual(self.call(wide,0,maximum),0)
            self.assertEqual(self.mem.read(maximum,SIZE),expected(513))
            self.assertEqual(self.call(wide,0,0x33000),0)
            root=self.path("C:/",wide)
            self.assertEqual(self.call(wide,root,root),0)
            self.assertEqual(self.mem.read(root,SIZE),expected(513))
        self.assertEqual(self.mem.read(0x30000,SIZE-1),b"!"*(SIZE-1))
        self.assertEqual(self.mem.read(0x31000,SIZE),b"!"*SIZE)
        self.assertEqual(self.mem.read(0x32000,SIZE//2),b"!"*(SIZE//2))

    def test_seeded_aggregate_rounding_empty_and_maximum_volumes(self):
        rng=random.Random(301536)
        blob=bytes(16*1024*1024)
        cases=[{},{"empty":b""},*({"x":bytes(n)} for n in (1,511,512,513,1024,1025)),
               {f"d/{i}":blob for i in range(4)}]
        cases.extend({f"d{i%4}/f{i}":bytes(n) for i,n in enumerate(
            rng.randrange(1025) for _ in range(rng.randrange(1,33)))} for _ in range(1024))
        for files in cases:
            table=VirtualFiles(files,tree=True)
            self.assertEqual(self.call(bool(len(files)&1),api=file_services(table,self.mem)),0)
            self.assertEqual(self.mem.read(OUT,SIZE),expected(sum(map(len,files.values()))))
            self.assertEqual(self.mem.read(OUT+SIZE,128-SIZE),b"!"*(128-SIZE))
            self.assertEqual(table.handle_count(),0)

    def test_repeated_named_imports_hresult_and_last_error_all_engines(self):
        code=bytearray.fromhex("48 83 ec 28")
        def rel(op,target):
            code.extend(bytes.fromhex(op))
            code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        def emit(s):code.extend(bytes.fromhex(s))
        for group in range(2):
            for i in range(2):
                if group==0:
                    emit("31 c9")
                else:
                    rel("48 8d 0d",0x3000+16*i)
                rel("48 8d 15",0x3040+SIZE*(2*group+i))
                rel("ff 15",0x2200+0x40*group+8*i)
                rel("89 05",0x31c0+4*(2*group+i))
            rel("ff 15",0x2210+0x40*group)
            rel("89 05",0x31d0+4*group)
        emit("48 83 c4 28 31 c0 c3")
        image,_=fixture("kernel32.dll",(*NAMES,"GetLastError"),bytes(code))
        for kwargs in ({},{"files":FILES}):
            with self.assertRaises(PEExecutionError):
                create_pe_cpu(image,win32_threads=True,**kwargs)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,win32_threads=True,
                              files=FILES,file_tree=True,backend=backend)
            try:
                cpu.memory.write(IMAGE_BASE+0x3000,"C:/\0".encode("utf-16-le"))
                cpu.memory.write(IMAGE_BASE+0x3010,b"D:/\0")
                cpu.memory.write(IMAGE_BASE+0x3040,b"!"*(4*SIZE))
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3040,4*SIZE),
                                 expected(513)*3+b"!"*SIZE)
                self.assertEqual(struct.unpack("<6I",cpu.memory.read(IMAGE_BASE+0x31c0,24)),
                                 (0,0,0,NOT_FOUND,0,3))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
