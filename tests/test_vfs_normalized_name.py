"""Canonical name and directory case-policy records in the immutable tree."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image
from tests.test_vfs import IMAGE_BASE
from tests.test_vfs_directory_batches import expected as directory_records
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import INVALID_HANDLE, VirtualFiles, file_services

NAME, CASE, NORMALIZED = 2, 23, 24
OUT, SIZE = 0x2000, 8192
HIGH = 0xDEADBEEF00000000
FILES = {"D/Asset": b"data", "D/Straße/😀": b"x", "d/b": b"xx", "root": b""}


def record(path):
    name = path.encode("utf-16-le")
    return struct.pack("<I", len(name)) + name


class NamePolicyTests(unittest.TestCase):
    def setUp(self):
        self.table = VirtualFiles(FILES, tree=True)
        self.mem = Memory()
        self.mem.map(OUT, SIZE, "rw", b"!" * SIZE)
        self.errors = [123]
        self.api = file_services(self.table, self.mem, set_last_error=self.errors.append)

    def call(self, handle, cls, ptr=OUT, size=SIZE):
        return self.api["kernel32.dll", "GetFileInformationByHandleEx"](
            handle, cls, ptr, size)

    def check_name(self, handle, path):
        want = record(path)
        for cls in (NAME, NORMALIZED):
            self.mem.write(OUT, b"!" * SIZE)
            self.assertEqual(self.call(handle, HIGH | cls, OUT+1, HIGH | len(want)), 1)
            self.assertEqual(self.mem.read(OUT, len(want)+2), b"!" + want + b"!")
            self.assertEqual(self.call(handle, cls, OUT+1, 0xffffffff), 1)
            self.assertEqual(self.mem.read(OUT+1, len(want)), want)
        final = self.api["kernel32.dll", "GetFinalPathNameByHandleW"]
        self.assertEqual(final(handle, OUT, SIZE//2, 4), (len(want)-4)//2)
        self.assertEqual(self.mem.read(OUT, len(want)-2), want[4:] + bytes(2))

    def test_seeded_canonical_names_and_aliases(self):
        rng = random.Random(0x24C5)
        names = [f"Dir-{i%4}/Straße/Item-{i:02}😀" for i in range(32)]
        for _ in range(16):
            order = names[:]
            rng.shuffle(order)
            self.table = VirtualFiles(dict.fromkeys(order, b"same"), tree=True)
            self.api = file_services(self.table, self.mem, set_last_error=self.errors.append)
            for name in order:
                for alias in (name.upper(), "C:/Xpider/"+name, "\\\\?\\C:\\Xpider\\"+name):
                    h = self.table.open(alias, readable=rng.choice((True, False)))
                    self.assertNotEqual(h, INVALID_HANDLE)
                    self.check_name(h, "\\Xpider\\"+name.casefold().replace("/", "\\"))
                    self.assertEqual(self.table.close(h), 1)
        self.assertEqual(self.errors, [123])

    def test_all_capacities_long_utf16_and_exact_header_on_failure(self):
        parts = ["😀"*129+"x"]*7 + ["ß"*129+"x"]
        name = "/".join(parts)
        self.table = VirtualFiles({name: b"x"}, tree=True)
        self.api = file_services(self.table, self.mem, set_last_error=self.errors.append)
        h = self.table.open(name)
        want = record("\\Xpider\\"+"\\".join(p.casefold() for p in parts))
        self.assertGreater(len(want), 520)
        for cap in (*range(8), *range(len(want)-8, len(want)+8), 0xffffffff):
            for cls in (NAME, NORMALIZED):
                self.mem.write(OUT, b"!"*SIZE)
                before = len(self.errors)
                self.assertEqual(self.call(h, cls, OUT, HIGH | cap), int(cap >= len(want)))
                if cap < 4:
                    self.assertEqual(self.errors[-1], 87)
                    written = b""
                elif cap < len(want):
                    self.assertEqual(self.errors[-1], 234)
                    written = want[:4]
                else:
                    self.assertEqual(len(self.errors), before)
                    written = want
                self.assertEqual(self.mem.read(OUT, SIZE), written+b"!"*(SIZE-len(written)))
        for cap in range(len(record("\\Xpider")), 0, -1):
            root, err = self.table.open_directory(".")
            self.assertEqual(err, 0)
            self.assertEqual(self.call(root, NORMALIZED, OUT, cap), int(cap >= len(record("\\Xpider"))))
            self.table.close(root)

    def test_case_policy_requires_directory_attribute_access(self):
        for name in (".", "D", "d/STRASSE"):
            for attr in (False, True):
                for listing in (False, True):
                    h, err = self.table.open_directory(name, read_attributes=attr,
                                                       list_directory=listing)
                    self.assertEqual(err, 0)
                    self.mem.write(OUT, b"!"*SIZE)
                    self.assertEqual(self.call(h, HIGH | CASE, OUT+1, HIGH | 4), int(attr))
                    self.assertEqual(self.mem.read(OUT, 6), b"!"+(bytes(4) if attr else b"!"*4)+b"!")
                    if not attr:
                        self.assertEqual(self.errors[-1], 5)
                    self.assertEqual(self.table.close(h), 1)
        h = self.table.open("D/Asset")
        before = self.mem.read(OUT, SIZE)
        self.assertEqual(self.call(h, CASE), 0)
        self.assertEqual(self.errors[-1], 87)
        self.assertEqual(self.mem.read(OUT, SIZE), before)

    def test_exact_spans_readonly_split_and_uint64_end(self):
        file = self.table.open("D/Asset")
        directory, err = self.table.open_directory("d", read_attributes=True)
        self.assertEqual(err, 0)
        for h, cls, raw in ((file, NORMALIZED, record("\\Xpider\\d\\asset")),
                            (directory, CASE, bytes(4))):
            size = len(raw)
            mem = Memory()
            mem.map(0x1000, size, "rw", b"!"*size)
            mem.map(0x2000, size-1, "rw", b"!"*(size-1))
            mem.map(0x3000, size, "r", b"!"*size)
            mem.map(0x4000, size//2, "rw", b"!"*(size//2))
            mem.map(0x4000+size//2, size-size//2, "rw", b"!"*(size-size//2))
            high = (1<<64)-size
            mem.map(high, size, "rw", b"!"*size)
            api = file_services(self.table, mem, set_last_error=self.errors.append)
            query = api["kernel32.dll", "GetFileInformationByHandleEx"]
            for ptr in (0, 0x2000, 0x3000, 0x4000, high+1):
                self.assertEqual(query(h, cls, ptr, size), 0)
                self.assertEqual(self.errors[-1], 87)
            self.assertEqual(mem.read(0x2000, size-1), b"!"*(size-1))
            self.assertEqual(mem.read(0x4000, size//2), b"!"*(size//2))
            self.assertEqual(mem.read(0x4000+size//2, size-size//2), b"!"*(size-size//2))
            self.assertEqual(mem.read(high, size), b"!"*size)
            for ptr in (0x1000, high):
                self.assertEqual(query(h, cls, ptr, 0xffffffff), 1)
                self.assertEqual(mem.read(ptr, size), raw)
            if cls == CASE:
                self.assertEqual(query(h, cls, 0x1000, 3), 0)
                self.assertEqual(self.errors[-1], 87)
            else:
                self.assertEqual(query(h, cls, high+size-4, 4), 0)
                self.assertEqual(self.errors[-1], 234)
                self.assertEqual(mem.read(high+size-4, 4), raw[:4])
                self.assertEqual(query(h, cls, high+size-3, 4), 0)
                self.assertEqual(self.errors[-1], 87)

    def test_lifetimes_duplicate_cwd_and_cursor_independence(self):
        h, err = self.table.open_directory("d", read_attributes=True, list_directory=True)
        self.assertEqual(err, 0)
        alias, err = self.table.duplicate(h)
        self.assertEqual(err, 0)
        first = directory_records((("asset",4,1),))
        second = directory_records((("b",2,1),))
        for handle, raw in ((h, first), (alias, second)):
            self.assertEqual(self.call(handle, 14, OUT, len(raw)), 1)
            self.assertEqual(self.mem.read(OUT, len(raw)), raw)
            self.check_name(handle, "\\Xpider\\d")
            self.assertEqual(self.call(handle, CASE, OUT, 4), 1)
            self.assertEqual(self.mem.read(OUT, 4), bytes(4))
        file = self.table.open("d/asset")
        self.table.seek(file, 8, allow_past_end=True)
        self.assertEqual(self.table.change_directory("d/strasse"), 0)
        self.check_name(file, "\\Xpider\\d\\asset")
        self.assertEqual(self.table.seek(file, 0, 1, allow_past_end=True), 8)
        self.assertEqual(self.table.close(h), 1)
        self.check_name(alias, "\\Xpider\\d")
        self.assertEqual(self.call(alias, CASE, OUT, 4), 1)
        last = directory_records((("strasse",0,16),))
        self.assertEqual(self.call(alias, 14, OUT, len(last)), 1)
        self.assertEqual(self.mem.read(OUT, len(last)), last)
        mapping, err = self.table.create_mapping(file, 0)
        self.assertEqual(err, 0)
        search, _ = self.table.find_first("C:/Xpider/d/*")
        before = self.mem.read(OUT, SIZE)
        for invalid in (0, INVALID_HANDLE, h, mapping, search):
            for cls in (CASE, NORMALIZED):
                self.assertEqual(self.call(invalid, cls), 0)
                self.assertEqual(self.errors[-1], 6)
        self.assertEqual(self.mem.read(OUT, SIZE), before)
        flat = VirtualFiles({"asset": b"x"})
        api = file_services(flat, self.mem, set_last_error=self.errors.append)
        for cls in (CASE, NORMALIZED):
            self.assertEqual(api["kernel32.dll", "GetFileInformationByHandleEx"](
                flat.open("asset"), cls, OUT, SIZE), 0)
            self.assertEqual(self.errors[-1], 87)
        self.assertEqual(self.mem.read(OUT, SIZE), before)


def guest():
    names = ("CreateFileW", "GetFileInformationByHandleEx",
             "GetFileInformationByHandleEx", "CloseHandle")
    code = bytearray.fromhex("48 83 ec 38")

    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s, target):
        emit(s)
        code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))
    def call(i): rel("ff 15", 0x2200+8*i)

    rel("48 8d 0d", 0x2580)
    emit("ba 80 00 00 00 45 31 c0 45 31 c9")
    emit("48 c7 44 24 20 03 00 00 00 48 c7 44 24 28 00 00 00 02 48 c7 44 24 30 00 00 00 00")
    call(0)
    emit("48 89 c3")
    for cls, addr, size, iat, status in (
        (NORMALIZED, 0x3000, 64, 1, 0x3100),
        (NAME, 0x3040, 64, 2, 0x3104),
        (CASE, 0x3080, 4, 1, 0x3108),
        (NORMALIZED, 0x30c0, 4, 2, 0x310c),
    ):
        emit("48 89 d9 48 ba")
        code.extend(struct.pack("<Q", HIGH | cls))
        rel("4c 8d 05", addr)
        emit("49 b9")
        code.extend(struct.pack("<Q", HIGH | size))
        call(iat)
        rel("89 05", status)
    emit("48 89 d9"); call(3); rel("89 05", 0x3110)
    emit("48 83 c4 38 31 c0 c3")
    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2100, 0, 0, 0x2300, 0x2200)
    struct.pack_into("<IIIII", data, 0x454, 0, 0, 0, 0, 0)
    data[0x700:0x70d] = b"kernel32.dll\0"
    for i, name in enumerate(names):
        rva = 0x2340+0x40*i
        struct.pack_into("<Q", data, 0x500+i*8, rva)
        struct.pack_into("<Q", data, 0x600+i*8, rva)
        raw = b"\0\0" + name.encode("ascii") + b"\0"
        at = 0x400+rva-0x2000
        data[at:at+len(raw)] = raw
    raw = "D/STRASSE".encode("utf-16-le")+bytes(2)
    data[0x980:0x980+len(raw)] = raw
    return parse_pe(data)


class NamePolicyGuestTests(unittest.TestCase):
    def test_authored_repeated_imports_all_four_engines(self):
        image = guest()
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image, return_from_entry=True)
        want = record("\\Xpider\\d\\strasse")
        for backend in backends():
            cpu = create_pe_cpu(image, return_from_entry=True, backend=backend,
                                files=FILES, file_tree=True)
            try:
                cpu.memory.write(IMAGE_BASE+0x3000, b"!"*0x140)
                cpu.run(1000)
                for addr, raw in ((0x3000, want), (0x3040, want), (0x3080, bytes(4)),
                                  (0x30c0, want[:4])):
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+addr, 64),
                                     raw+b"!"*(64-len(raw)))
                self.assertEqual(struct.unpack("<5I", cpu.memory.read(IMAGE_BASE+0x3100, 20)),
                                 (1, 1, 1, 0, 1))
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
