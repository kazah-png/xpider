"""Fixed volume identity and reverse mount-list queries on the supplied tree."""
import random
import struct
import unittest

from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import VirtualFiles, file_services, file_service_placeholders

NAME = "GetVolumeNameForVolumeMountPoint"
PATHS = "GetVolumePathNamesForVolumeName"
GUID = "\\\\?\\Volume{00000000-0000-0000-0000-000000000001}\\"
ROOT = "C:\\"
PATH, OUT, COUNT = 0x1000, 0x2000, 0x3000
HIGH = 0xcafe123400000000


def text(s, wide):
    return s.encode("utf-16-le" if wide else "ascii")


class VolumeIdentityTests(unittest.TestCase):
    def setUp(self):
        self.mem = Memory()
        self.mem.map(PATH, 1024, "rw", b"!"*1024)
        self.mem.map(OUT, 256, "rw", b"!"*256)
        self.mem.map(COUNT, 16, "rw", b"?"*16)
        self.table = VirtualFiles({"d/asset": b"abc"}, tree=True)
        self.errors = [123]
        self.api = file_services(self.table, self.mem, set_last_error=self.errors.append)

    def call(self, kind, wide, *args):
        return self.api["kernel32.dll", kind+("W" if wide else "A")](*args)

    def path(self, s, wide):
        self.mem.write(PATH, text(s+"\0", wide))
        return PATH

    def test_exact_capacity_roundtrip_aliases_and_tree_binding(self):
        for wide in (False, True):
            for kind in (NAME, PATHS):
                key = "kernel32.dll", kind+("W" if wide else "A")
                self.assertIn(key, file_service_placeholders(tree=True))
                self.assertNotIn(key, file_service_placeholders())
                self.assertNotIn(key, file_services(VirtualFiles({"asset": b"x"}), self.mem))
            result = text(GUID+"\0", wide)
            for name in (ROOT, ROOT.lower(), "\\\\?\\"+ROOT, GUID, GUID.upper()):
                self.path(name, wide)
                for size in (0, 1, 49, 50, 51, 0xffffffff):
                    self.mem.write(OUT, b"!"*256)
                    before = len(self.errors)
                    self.assertEqual(self.call(NAME, wide, PATH, OUT, HIGH|size), int(size>=50))
                    self.assertEqual(self.errors[before:], [] if size>=50 else [122])
                    self.assertEqual(self.mem.read(OUT, 256),
                                     (result+b"!"*(256-len(result))) if size>=50 else b"!"*256)
                # Reuse the complete identity buffer as the reverse output.
                self.assertEqual(self.call(PATHS, wide, OUT, OUT, 5, COUNT), 1)
                self.assertEqual(self.mem.read(OUT, len(text(ROOT+"\0\0", wide))), text(ROOT+"\0\0", wide))
                self.assertEqual(self.mem.read(COUNT, 16), struct.pack("<I",5)+b"?"*12)
            self.path(GUID, wide)
            for size in range(6):
                before = len(self.errors)
                self.mem.write(OUT, b"!"*256)
                self.mem.write(COUNT, b"?"*16)
                self.assertEqual(self.call(PATHS, wide, PATH, OUT if size else 0, HIGH|size, COUNT), int(size==5))
                self.assertEqual(self.errors[before:], [] if size==5 else [234])
                data = text(ROOT+"\0\0", wide) if size==5 else b""
                self.assertEqual(self.mem.read(OUT,256),data+b"!"*(256-len(data)))
                self.assertEqual(self.mem.read(COUNT,16),struct.pack("<I",5)+b"?"*12)

    def test_reject_other_names_and_unreadable_inputs(self):
        for wide in (False, True):
            for kind in (NAME,PATHS):
                for name in ("", "D:\\", "C:", "C:\\Xpider\\", ROOT+"/",
                             GUID[:-1], GUID.replace("0001}","0002}"),
                             GUID+"asset", "\\\\host\\share\\"):
                    self.mem.write(OUT,b"!"*256)
                    self.mem.write(COUNT,b"?"*16)
                    args=(PATH,OUT,100,COUNT) if kind==PATHS else (PATH,OUT,100)
                    self.path(name,wide)
                    self.assertEqual(self.call(kind,wide,*args),0)
                    self.assertEqual(self.errors[-1],3)
                    self.assertEqual(self.mem.read(OUT,256),b"!"*256)
                    self.assertEqual(self.mem.read(COUNT,16),b"?"*16)
                for ptr in (0,-1,True,1<<64,0x9000):
                    args=(ptr,OUT,100,COUNT) if kind==PATHS else (ptr,OUT,100)
                    self.assertEqual(self.call(kind,wide,*args),0)
                    self.assertEqual(self.errors[-1],87)
                self.mem.write(PATH,b"\x00\xd8\0\0" if wide else b"\xff\0")
                self.assertEqual(self.call(kind,wide,PATH,OUT,100,COUNT),0)
                self.assertEqual(self.errors[-1],87)
            self.path(ROOT,wide)
            self.assertEqual(self.call(PATHS,wide,PATH,OUT,5,COUNT),0)
            self.assertEqual(self.errors[-1],3)

    def test_complete_outputs_and_disjoint_count_before_write(self):
        for wide,base in ((False,0x4000),(True,0x5000)):
            width=2 if wide else 1
            self.mem.map(base,50*width-1,"rw",b"!"*(50*width-1))
            self.mem.map(base+0x100,50*width,"r",b"!"*(50*width))
            self.mem.map(base+0x200,50*width,"w")
            self.mem.map(base+0x300,2,"rw",b"!!")
            self.mem.map(base+0x302,100,"rw",b"!"*100)
            self.path(ROOT,wide)
            for ptr in (base,base+0x100,base+0x300,0,True,-1,1<<64):
                self.assertEqual(self.call(NAME,wide,PATH,ptr,50),0)
                self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.call(NAME,wide,PATH,base+0x200,50),1)
            self.path(GUID,wide)
            self.mem.write(OUT,b"!"*256)
            self.mem.write(COUNT,b"?"*16)
            for count in (0,True,-1,1<<64,base+0x100,base+0x300,
                          OUT+5*width-1):
                self.assertEqual(self.call(PATHS,wide,PATH,OUT,5,count),0)
                self.assertEqual(self.errors[-1],87)
            for ptr in (0,True,base+0x100,base+0x300,OUT+257-5*width):
                self.assertEqual(self.call(PATHS,wide,PATH,ptr,5,COUNT),0)
                self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.mem.read(OUT,256),b"!"*256)
            self.assertEqual(self.mem.read(COUNT,16),b"?"*16)
            self.assertEqual(self.call(PATHS,wide,PATH,base+0x200,5,COUNT),1)
            # Even a short list must be completely writable over its declared
            # span before publishing the required length.
            self.mem.write(COUNT,b"?"*16)
            self.assertEqual(self.call(PATHS,wide,PATH,base+0x100,1,COUNT),0)
            self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.mem.read(COUNT,16),b"?"*16)

    def test_seeded_case_aliases_and_table_state_independence(self):
        rng=random.Random(31055)
        h=self.table.open("d/asset")
        self.table.read(h,1)
        self.assertEqual(self.table.change_directory("d"),0)
        nxt=self.table._next_handle
        for n in range(1024):
            wide=bool(n&1)
            name="".join(ch.upper() if rng.randrange(2) else ch.lower() for ch in GUID)
            self.path(name,wide)
            self.assertEqual(self.call(NAME,wide,PATH,PATH,50),1)
            self.assertEqual(self.mem.read(PATH,len(text(GUID+"\0",wide))),text(GUID+"\0",wide))
            # The required-length result can overwrite the already-read input.
            self.assertEqual(self.call(PATHS,wide,PATH,OUT,5,PATH),1)
            self.assertEqual(self.mem.read(PATH,4),struct.pack("<I",5))
            self.assertEqual(self.mem.read(OUT,len(text(ROOT+"\0\0",wide))),text(ROOT+"\0\0",wide))
        self.assertEqual(self.table._next_handle,nxt)
        self.assertEqual(self.table.read(h,5),b"bc")
        self.assertEqual(self.table.current_directory,"C:\\Xpider\\d")
        self.assertEqual(self.errors,[123])

    def test_repeated_named_imports_four_engines(self):
        for wide in (False,True):
            names=tuple(kind+("W" if wide else "A") for kind in (NAME,PATHS))
            code=bytearray.fromhex("48 83 ec 28")
            def rel(op,target):
                code.extend(bytes.fromhex(op))
                code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
            for group in range(2):
                rel("48 8d 0d",0x3000)
                rel("48 8d 15",0x3040+group*0x80)
                code.extend(bytes.fromhex("41 b8 32 00 00 00"))
                rel("ff 15",0x2200+group*0x40)
                rel("89 05",0x3180+group*8)
                rel("48 8d 0d",0x3040+group*0x80)
                rel("48 8d 15",0x3140+group*0x10)
                code.extend(bytes.fromhex("41 b8 05 00 00 00"))
                rel("4c 8d 0d",0x3170+group*4)
                rel("ff 15",0x2208+group*0x40)
                rel("89 05",0x3184+group*8)
            code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
            image,_=fixture("kernel32.dll",names,bytes(code))
            for options in ({},{"files":{"asset":b"x"}}):
                with self.assertRaises(PEExecutionError):
                    create_pe_cpu(image,**options)
            for backend in backends():
                cpu=create_pe_cpu(image,return_from_entry=True,files={"asset":b"x"},file_tree=True,backend=backend)
                try:
                    cpu.memory.write(IMAGE_BASE+0x3000,text(ROOT+"\0",wide))
                    cpu.run(1000)
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3180,16),struct.pack("<4I",1,1,1,1))
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3170,8),struct.pack("<2I",5,5))
                    for group in range(2):
                        expected=text(GUID+"\0",wide)
                        self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3040+group*0x80,len(expected)),expected)
                        expected=text(ROOT+"\0\0",wide)
                        self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3140+group*0x10,len(expected)),expected)
                finally:
                    if cpu.native_runner is not None:
                        cpu.native_runner.close()
