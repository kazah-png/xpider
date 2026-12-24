"""Fixed virtual FILETIMEs, including checked Win64 optional output spans."""
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from tests.test_vfs import IMAGE_BASE, PATH_RVA
from xpider_emu import codegen
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import INVALID_HANDLE, VirtualFiles, file_services

# Independent FILETIME calculation: 369 years, including 89 leap days.
EPOCH = (369 * 365 + 89) * 86400 * 10_000_000
STAMP = EPOCH.to_bytes(8, "little")
OUT = 0x2000


class FileTimeTests(unittest.TestCase):
    def setUp(self):
        self.memory = Memory()
        self.memory.map(0x1000, 0x100, "rw", "asset".encode("utf-16-le")+b"\0\0")
        self.memory.map(OUT, 64, "rw", b"!"*64)
        self.memory.map(0x3000, 8, "r")
        self.table = VirtualFiles({"asset": b"abcdef", "empty": b""})
        self.handle = self.table.open("asset")
        self.errors = [123]
        self.api = file_services(self.table, self.memory, set_last_error=self.errors.append)

    def call(self, name, *args):
        return self.api["kernel32.dll", name](*args)

    def test_all_optional_output_combinations(self):
        for mask in range(8):
            with self.subTest(mask=mask):
                self.memory.write(OUT,b"!"*64)
                slots = [OUT+1, OUT+17, OUT+33]
                args = [p if mask & (1<<i) else 0 for i,p in enumerate(slots)]
                self.assertEqual(self.call("GetFileTime",self.handle,*args),1)
                expected = bytearray(b"!"*64)
                for pointer in args:
                    if pointer:
                        expected[pointer-OUT:pointer-OUT+8] = STAMP
                self.assertEqual(self.memory.read(OUT,64),bytes(expected))
        self.assertEqual(self.errors,[123])

    def test_invalid_span_or_overlap_is_atomic(self):
        for outputs in ((OUT,0x3000,OUT+16),(OUT,OUT+57,0),
                        (OUT,OUT+4,0),(OUT,0,OUT),
                        (OUT,0,0xffffffffffffffff),(OUT,0x4000,0)):
            with self.subTest(outputs=outputs):
                self.assertEqual(self.call("GetFileTime",self.handle,*outputs),0)
                self.assertEqual(self.errors[-1],87)
                self.assertEqual(self.memory.read(OUT,64),b"!"*64)

    def test_typed_handles_and_read_access(self):
        metadata = self.table.open("asset",readable=False)
        search,_ = self.table.find_first("*")
        mapping,error = self.table.create_mapping(self.handle,0)
        self.assertEqual(error,0)
        closed = self.table.open("asset")
        self.table.close(closed)
        for handle,error in ((0,6),(INVALID_HANDLE,6),(search,6),(mapping,6),
                             (closed,6),(metadata,5)):
            self.assertEqual(self.call("GetFileTime",handle,OUT,0,0),0)
            self.assertEqual(self.errors[-1],error)
            self.assertEqual(self.call("GetFileTime",handle,0,0,0),0)
            self.assertEqual(self.errors[-1],error)
        self.assertEqual(self.memory.read(OUT,64),b"!"*64)
        empty = self.table.open("empty")
        self.assertEqual(self.call("GetFileTime",empty,OUT,0,0),1)
        self.assertEqual(self.memory.read(OUT,8),STAMP)

    def test_named_enumeration_and_handle_metadata_are_consistent(self):
        h2=self.table.open("ASSET")
        self.assertEqual(self.table.read(self.handle,2),b"ab")
        self.table.seek(h2,99,allow_past_end=True)
        for _ in range(3):
            self.assertEqual(self.call("GetFileAttributesExW",0x1000,0,OUT),1)
            extended = self.memory.read(OUT,36)
            self.assertEqual(extended,struct.pack("<I",1)+STAMP*3+struct.pack("<II",0,6))
            search,record = self.table.find_first("*")
            self.assertEqual(record[:36],extended)
            empty_record = self.table.find_next(search)
            self.assertEqual(empty_record[:36],extended[:32]+bytes(4))
            self.table.find_close(search)
            for handle in (self.handle,h2):
                self.assertEqual(self.call("GetFileTime",handle,OUT,OUT+8,OUT+16),1)
                self.assertEqual(self.memory.read(OUT,24),extended[4:28])
        self.assertEqual(self.table.seek(self.handle,0,1),2)
        self.assertEqual(self.table.seek(h2,0,1,allow_past_end=True),99)
        self.assertEqual(self.errors,[123])


def guest():
    names=("CreateFileW","GetFileTime","CloseHandle")
    iat={name:0x20d0+i*8 for i,name in enumerate(names)}
    code=bytearray()
    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s)
        code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(name): rel("ff 15",iat[name])

    emit("48 83 ec 38")
    rel("48 8d 0d",PATH_RVA)
    emit("ba 00 00 00 80 45 31 c0 45 31 c9")
    emit("48 c7 44 24 20 03 00 00 00 48 c7 44 24 28 00 00 00 00 48 c7 44 24 30 00 00 00 00")
    call("CreateFileW")
    emit("48 89 c3 48 89 c1")
    rel("48 8d 15",0x3100)
    emit("45 31 c0")
    rel("4c 8d 0d",0x3110)
    call("GetFileTime")
    emit("89 c6 48 89 d9")
    call("CloseHandle")
    emit("48 89 d9 31 d2 45 31 c0 45 31 c9")
    call("GetFileTime")  # Closed handle must fail even with all outputs omitted.
    emit("48 83 c4 38 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2120,0x20d0)
    data[0x520:0x52d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x2140+0x20*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4d0+i*8,rva)
        at=0x400+rva-0x2000
        record=b"\0\0"+name.encode("ascii")+b"\0"
        data[at:at+len(record)]=record
    raw="asset".encode("utf-16-le")+b"\0\0"
    at=0x400+PATH_RVA-0x2000
    data[at:at+len(raw)]=raw
    return data


class FileTimeGuestTests(unittest.TestCase):
    def test_guest_optional_outputs_and_closed_handle(self):
        image=parse_pe(guest())
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,return_from_entry=True)
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            with self.subTest(backend=backend):
                cpu=create_pe_cpu(image,return_from_entry=True,backend=backend,
                                  files={"asset":b"data"})
                try:
                    cpu.memory.write(IMAGE_BASE+0x3100,b"!"*32)
                    cpu.run(200)
                    self.assertEqual(cpu.regs["rsi"],1)
                    self.assertEqual(cpu.regs["rax"],0)
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100,32),
                                     STAMP+b"!"*8+STAMP+b"!"*8)
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()
