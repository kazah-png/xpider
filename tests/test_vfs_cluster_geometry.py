"""Descriptive legacy volume geometry, not a physical allocation model."""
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

NAMES = ("GetDiskFreeSpaceW", "GetDiskFreeSpaceA")
PATH, OUT = 0x10000, 0x20000
OUTPUTS = (OUT+1, OUT+13, OUT+25, OUT+37)
FILES = {"a": bytes(511), "d/b": bytes(2), "d/c": b""}


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.mem = Memory()
        self.mem.map(PATH, 1024, "rw", b"!"*1024)
        self.mem.map(OUT, 128, "rw", b"!"*128)
        self.table = VirtualFiles(FILES, tree=True)
        self.errors = [123]
        self.api = file_services(self.table, self.mem, set_last_error=self.errors.append)

    def path(self, name, wide):
        self.mem.write(PATH, (name+"\0").encode("utf-16-le" if wide else "ascii"))
        return PATH

    def call(self, wide, root=0, outputs=OUTPUTS, api=None):
        return (api or self.api)["kernel32.dll", NAMES[not wide]](root, *outputs)

    def assert_geometry(self, total):
        expected = bytearray(b"!"*128)
        for pointer, value in zip(OUTPUTS, (1, 512, 0, total)):
            struct.pack_into("<I", expected, pointer-OUT, value)
        self.assertEqual(self.mem.read(OUT, 128), expected)

    def test_tree_only_root_aliases_and_independent_logical_capacity(self):
        handle = self.table.open("a")
        self.table.read(handle, 4)
        self.assertEqual(self.table.change_directory("d"), 0)
        before = self.table.handle_count()
        for wide in (False, True):
            key = ("kernel32.dll", NAMES[not wide])
            self.assertNotIn(key, file_service_placeholders())
            self.assertIn(key, file_service_placeholders(tree=True))
            self.assertNotIn(key, file_services(VirtualFiles({'a':b'a'}), self.mem))
            self.mem.write(OUT,b"!"*128)
            self.assertEqual(self.call(wide, 0), 1)
            self.assert_geometry(2)
            for name in ("C:/", "c:\\", "\\\\?\\C:\\"):
                self.mem.write(OUT,b"!"*128)
                self.assertEqual(self.call(wide,self.path(name,wide)),1)
                self.assert_geometry(2)
            cb = self.api["kernel32.dll","GetDiskFreeSpaceExW" if wide else "GetDiskFreeSpaceExA"]
            self.assertEqual(cb(0,0,OUT+64,0),1)
            self.assertEqual(struct.unpack("<Q",self.mem.read(OUT+64,8))[0],513)
        self.assertEqual(self.table.handle_count(),before)
        self.assertEqual(self.table.current_directory,"C:\\Xpider\\d")
        self.assertEqual(len(self.table.read(handle,1000)),507)
        self.assertEqual(self.errors,[123])

    def test_checked_mandatory_disjoint_outputs_and_failed_paths(self):
        self.mem.map(0x30000,3,"rw",b"!"*3)
        self.mem.map(0x31000,4,"r",b"!"*4)
        self.mem.map((1<<64)-4,4,"rw",b"!"*4)
        for wide in (False,True):
            self.mem.write(OUT,b"!"*128)
            for name in ("", "C:", "D:\\", "C:/Xpider", ".", "d", "//host/share"):
                self.assertEqual(self.call(wide,self.path(name,wide)),0)
                self.assertEqual(self.errors[-1],3)
            for root in (-1,True,0x90000,1<<64):
                self.assertEqual(self.call(wide,root),0)
                self.assertEqual(self.errors[-1],87)
            for i,j in itertools.combinations(range(4),2):
                bad=list(OUTPUTS);bad[j]=bad[i]+3
                self.assertEqual(self.call(wide,0,bad),0)
                self.assertEqual(self.errors[-1],87)
            for i in range(4):
                for invalid in (0,-1,True,0x30000,0x31000,(1<<64)-3,1<<64):
                    bad=list(OUTPUTS);bad[i]=invalid
                    self.assertEqual(self.call(wide,0,bad),0)
                    self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.mem.read(OUT,128),b"!"*128)
            root=self.path("C:/",wide)
            self.assertEqual(self.call(wide,root,(root,OUT+13,OUT+25,(1<<64)-4)),1)
            self.assertEqual(self.mem.read(root,4),struct.pack("<I",1))
            self.assertEqual(self.mem.read((1<<64)-4,4),struct.pack("<I",2))
        self.assertEqual(self.mem.read(0x30000,3),b"!"*3)
        self.assertEqual(self.mem.read(0x31000,4),b"!"*4)

    def test_empty_sector_edges_maximum_and_seeded_geometry(self):
        rng=random.Random(92011)
        blob=bytes(16*1024*1024)
        fixtures=[{}, {"empty":b""}, *({"x":bytes(n)} for n in (1,511,512,513,1024,1025)),
                  {f"d/{i}":blob for i in range(4)}]
        fixtures.extend({f"d{i%4}/f{i}":bytes(n) for i,n in enumerate(
            rng.randrange(1025) for _ in range(rng.randrange(1,33)))} for _ in range(1024))
        for files in fixtures:
            table=VirtualFiles(files,tree=True)
            self.mem.write(OUT,b"!"*128)
            self.assertEqual(self.call(bool(len(files)&1),api=file_services(table,self.mem)),1)
            logical=sum(map(len,files.values()))
            whole,remainder=divmod(logical,512)
            self.assert_geometry(whole+bool(remainder))
            self.assertEqual(table.handle_count(),0)


def guest():
    names=(*NAMES,"GetLastError","SetLastError")
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(i):rel("ff 15",0x2200+8*i)
    def save(i):rel("89 05",0x3180+4*i)
    emit("b9 7b 00 00 00");call(3)
    for i,addr in enumerate((0x2580,0x25a0,0x25b0)):
        rel("48 8d 0d",addr)
        rel("48 8d 15",0x3100+16*i)
        rel("4c 8d 05",0x3104+16*i)
        rel("4c 8d 0d",0x3108+16*i)
        rel("48 8d 05",0x310c+16*i);emit("48 89 44 24 20")
        call(min(i,1));save(i)
    call(2);save(3)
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
                     (0x25a0,b"C:/\0"),(0x25b0,b"d\0")):
        at=0x400+addr-0x2000;data[at:at+len(raw)]=raw
    return data


class GeometryGuestTests(unittest.TestCase):
    def test_authored_fifth_argument_and_tree_opt_in(self):
        image=parse_pe(guest())
        for kwargs in ({},{"files":FILES}):
            with self.assertRaises(PEExecutionError):
                create_pe_cpu(image,win32_threads=True,**kwargs)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,win32_threads=True,
                              files=FILES,file_tree=True,backend=backend)
            try:
                cpu.memory.write(IMAGE_BASE+0x3100,b"!"*48)
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100,48),
                                 struct.pack("<4I",1,512,0,2)*2+b"!"*16)
                self.assertEqual(struct.unpack("<4I",cpu.memory.read(IMAGE_BASE+0x3180,16)),
                                 (1,1,0,3))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
