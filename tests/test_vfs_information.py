"""Coherent handle identity and explicit Win64 file information layouts."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from tests.test_vfs import IMAGE_BASE
from tests.test_vfs_time import STAMP
from xpider_emu import codegen
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu
from xpider_emu.vfs import INVALID_HANDLE, VirtualFiles, file_services

OUT = 0x2000
PATH_RVA = 0x2280
SERIAL = 1  # one synthetic volume per guest table
LEGACY = "GetFileInformationByHandle"
EXTENDED = "GetFileInformationByHandleEx"


def expected_legacy(size, index):
    return struct.pack("<I", 1) + STAMP*3 + struct.pack(
        "<6I", SERIAL, size >> 32, size & 0xffffffff, 1, index >> 32, index & 0xffffffff)


def expected_extended(cls, size, index):
    if cls == 0:
        return STAMP*4 + struct.pack("<I", 1) + bytes(4)
    if cls == 1:
        return struct.pack("<QQI", size, size, 1) + bytes(4)
    if cls == 9:
        return struct.pack("<II", 1, 0)
    if cls == 18:
        return struct.pack("<Q", SERIAL) + index.to_bytes(16, "little")
    raise AssertionError(cls)


class FileInformationTests(unittest.TestCase):
    def setUp(self):
        self.memory = Memory()
        self.memory.map(OUT, 104, "rw", b"!"*104)
        self.memory.map(0x3000, 64, "r")
        self.memory.map(0x4000, 64, "rw", "asset".encode("utf-16-le")+b"\0\0")
        self.table = VirtualFiles({"z": b"data", "Asset": b"data", "empty": b""})
        self.handle = self.table.open("asset")
        self.errors = [123]
        self.api = file_services(self.table, self.memory, set_last_error=self.errors.append)

    def call(self, name, *args):
        return self.api["kernel32.dll", name](*args)

    def test_exact_record_layouts_and_large_buffer_suffix(self):
        self.assertEqual(self.call(LEGACY, self.handle, OUT+1), 1)
        self.assertEqual(self.memory.read(OUT, 104),
                         b"!"+expected_legacy(4, 1)+b"!"*51)
        for cls in (0, 1, 9, 18):
            record = expected_extended(cls, 4, 1)
            for capacity in (len(record), len(record)+11, 0xffffffff):
                self.memory.write(OUT, b"!"*104)
                self.assertEqual(self.call(EXTENDED, self.handle, cls, OUT+1, capacity), 1)
                self.assertEqual(self.memory.read(OUT, 104),
                                 b"!"+record+b"!"*(103-len(record)))
        self.assertEqual(self.errors, [123])

    def test_aliases_identical_contents_and_reopen(self):
        for name, size, index in (("x:/ASSET", 4, 1), ("asset", 4, 1),
                                  ("empty", 0, 2), ("Z", 4, 3)):
            for readable in (True, False):
                h = self.table.open(name, readable=readable)
                self.assertNotEqual(h, self.handle)
                self.assertEqual(self.call(LEGACY, h, OUT), 1)
                self.assertEqual(self.memory.read(OUT, 52), expected_legacy(size, index))
                for cls in (0, 1, 9, 18):
                    record = expected_extended(cls, size, index)
                    self.assertEqual(self.call(EXTENDED, h, cls, OUT, len(record)), 1)
                    self.assertEqual(self.memory.read(OUT, len(record)), record)
                self.assertEqual(self.table.close(h), 1)
                self.assertEqual(self.call(LEGACY, h, OUT), 0)
                self.assertEqual(self.errors[-1], 6)

    def test_name_order_not_handle_or_content_order(self):
        rng = random.Random(118)
        names = [f"file-{i:02}" for i in range(32)]
        for _ in range(24):
            order = names[:]
            rng.shuffle(order)
            table = VirtualFiles(dict.fromkeys(order, b"same"))
            api = file_services(table, self.memory)
            rng.shuffle(order)
            for name in order:
                h = table.open(name)
                self.assertEqual(api["kernel32.dll", LEGACY](h, OUT), 1)
                i = names.index(name)+1
                self.assertEqual(self.memory.read(OUT, 52), expected_legacy(4, i))
                self.assertEqual(api["kernel32.dll", EXTENDED](h, 18, OUT, 24), 1)
                self.assertEqual(self.memory.read(OUT, 24), expected_extended(18, 4, i))
                table.close(h)

    def test_typed_and_closed_handles_do_not_write(self):
        search, _ = self.table.find_first("*")
        mapping, error = self.table.create_mapping(self.handle, 0)
        self.assertEqual(error, 0)
        closed = self.table.open("asset")
        self.table.close(closed)
        for handle in (0, INVALID_HANDLE, search, mapping, closed):
            self.assertEqual(self.call(LEGACY, handle, OUT), 0)
            self.assertEqual(self.errors[-1], 6)
            for cls in (0, 1, 9, 18):
                self.assertEqual(self.call(EXTENDED, handle, cls, OUT, 40), 0)
                self.assertEqual(self.errors[-1], 6)
        self.assertEqual(self.memory.read(OUT, 104), b"!"*104)

    def test_invalid_span_and_class_leave_output_unchanged(self):
        for pointer in (0, OUT+53, 0x3000, 0x5000, 0xffffffffffffffff):
            self.assertEqual(self.call(LEGACY, self.handle, pointer), 0)
            self.assertEqual(self.errors[-1], 87)
        for cls in range(30):
            if cls not in (0, 1, 7, 8, 9, 16, 17, 18):
                self.assertEqual(self.call(EXTENDED, self.handle, cls, OUT, 104), 0)
                self.assertEqual(self.errors[-1], 87)
        for cls in (0, 1, 9, 18):
            size = len(expected_extended(cls, 4, 1))
            for length in (0, size-1, 1<<32):
                self.assertEqual(self.call(EXTENDED, self.handle, cls, OUT, length), 0)
                self.assertEqual(self.errors[-1], 87)
            for pointer in (0, OUT+105-size, 0x3000, 0x5000, 0xffffffffffffffff):
                self.assertEqual(self.call(EXTENDED, self.handle, cls, pointer, size), 0)
                self.assertEqual(self.errors[-1], 87)
        self.assertEqual(self.memory.read(OUT, 104), b"!"*104)

    def test_consistent_metadata_and_independent_cursor(self):
        self.assertEqual(self.table.read(self.handle, 2), b"da")
        self.table.seek(self.handle, 42, allow_past_end=True)
        for _ in range(2):
            self.assertEqual(self.call("GetFileAttributesExW", 0x4000, 0, OUT), 1)
            named = self.memory.read(OUT, 36)
            self.assertEqual(self.call(LEGACY, self.handle, OUT), 1)
            info = self.memory.read(OUT, 52)
            self.assertEqual(info[:28]+info[32:40], named)
            self.assertEqual(self.call(EXTENDED, self.handle, 0, OUT, 40), 1)
            basic = self.memory.read(OUT, 40)
            self.assertEqual(basic[:24]+basic[32:36], named[4:28]+named[:4])
            self.assertEqual(self.call("GetFileSizeEx", self.handle, OUT), 1)
            self.assertEqual(self.memory.read(OUT, 8), (4).to_bytes(8, "little"))
            self.assertEqual(self.table.seek(self.handle, 0, 1, allow_past_end=True), 42)
        self.assertEqual(self.errors, [123])


def guest(*, streams=False):
    names = ("CreateFileW", LEGACY, EXTENDED, "CloseHandle")
    iat = {name: 0x20d0+i*8 for i, name in enumerate(names)}
    code = bytearray()
    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s, target):
        emit(s)
        code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))
    def call(name): rel("ff 15", iat[name])
    emit("48 83 ec 38")
    rel("48 8d 0d", PATH_RVA)
    # Metadata-only handle (zero desired access).
    emit("31 d2 45 31 c0 45 31 c9")
    emit("48 c7 44 24 20 03 00 00 00 48 c7 44 24 28 00 00 00 00 48 c7 44 24 30 00 00 00 00")
    call("CreateFileW")
    emit("48 89 c3 48 89 c1")
    rel("48 8d 15", 0x3000)
    call(LEGACY)
    rel("89 05", 0x3180)
    queries = ((0,0x3040,40,0x3184), (1,0x3070,24,0x3188),
               (18,0x3090,24,0x318c), (18,0x30b0,23,0x3190))
    if streams:
        queries += ((7,0x30e0,38,0x319c), (8,0x3110,16,0x31a0),
                    (7,0x3130,37,0x31a4))
    for cls, addr, size, status in queries:
        emit("48 89 d9 48 ba")
        code.extend(struct.pack("<Q", 0xdeadbeef00000000|cls))
        rel("4c 8d 05", addr)
        emit("49 b9")
        code.extend(struct.pack("<Q", 0xabad1dea00000000|size))
        call(EXTENDED)
        rel("89 05", status)
    emit("48 89 d9")
    call("CloseHandle")
    rel("89 05", 0x3194)
    emit("48 89 d9")
    rel("48 8d 15", 0x30d0)
    call(LEGACY)
    rel("89 05", 0x3198)
    emit("48 83 c4 38 31 c0 c3")
    data = build_image(code=bytes(code), callbacks=(), directory=(0,0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2120, 0x20d0)
    data[0x520:0x52d] = b"kernel32.dll\0"
    for i, name in enumerate(names):
        rva = 0x2140+0x40*i
        struct.pack_into("<Q", data, 0x480+i*8,rva)
        struct.pack_into("<Q", data, 0x4d0+i*8,rva)
        offset = 0x400+rva-0x2000
        record = b"\0\0"+name.encode("ascii")+b"\0"
        data[offset:offset+len(record)] = record
    raw = "asset".encode("utf-16-le")+b"\0\0"
    at = 0x400+PATH_RVA-0x2000
    data[at:at+len(raw)] = raw
    return data


class FileInformationGuestTests(unittest.TestCase):
    def test_guest_win64_records_and_typed_failure(self):
        image = parse_pe(guest())
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image, return_from_entry=True)
        for backend in ("interpreter", "jit", "native", "block"):
            if backend == "native" and load_library() is None: continue
            if backend == "block" and not codegen.available(): continue
            with self.subTest(backend=backend):
                cpu = create_pe_cpu(image, return_from_entry=True, backend=backend,
                                    files={"asset": b"data"})
                try:
                    cpu.memory.write(IMAGE_BASE+0x3000, b"!"*0x180)
                    cpu.run(1000)
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3000,64),
                                     expected_legacy(4,1)+b"!"*12)
                    for cls,rva,capacity in ((0,0x3040,48),(1,0x3070,32),(18,0x3090,32)):
                        record = expected_extended(cls,4,1)
                        self.assertEqual(cpu.memory.read(IMAGE_BASE+rva, capacity),
                                         record+b"!"*(capacity-len(record)))
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x30b0,0x70), b"!"*0x70)
                    self.assertEqual(struct.unpack("<7I",cpu.memory.read(IMAGE_BASE+0x3180,28)),
                                     (1,1,1,1,0,1,0))
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()
