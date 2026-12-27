"""Checked ASCII enumeration over the existing immutable virtual search table."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_sse41_extrema import backends
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import VirtualFiles, file_services, file_service_placeholders

PATH, OUT, WOUT = 0x10000, 0x11000, 0x12000
INVALID = (1 << 64) - 1
ROOT = "C:\\Xpider"


def record(name, size, attributes=1, *, wide=False):
    header = struct.pack("<IQQQIIII", attributes, *([116444736000000000]*3),
                         size >> 32, size & 0xFFFFFFFF, 0, 0)
    if wide:
        return header + name.encode("utf-16-le").ljust(520, b"\0") + bytes(28)
    return header + name.encode("ascii").ljust(260, b"\0") + bytes(16)


class NarrowFindTests(unittest.TestCase):
    def setup_table(self, files, tree=False):
        self.table = VirtualFiles(files, tree=tree)
        self.mem = Memory()
        for address, size in ((PATH, 1024), (OUT, 600), (WOUT, 600)):
            self.mem.map(address, size, "rw", b"!"*size)
        self.errors = [123]
        self.api = file_services(self.table, self.mem, set_last_error=self.errors.append)

    def call(self, name, *args):
        return self.api["kernel32.dll", name](*args)

    def first(self, pattern, output=OUT, *, wide=False):
        self.mem.write(PATH, pattern.encode("utf-16-le" if wide else "ascii") +
                       (b"\0\0" if wide else b"\0"))
        return self.call("FindFirstFileW" if wide else "FindFirstFileA", PATH, output)

    def next(self, handle, output=OUT, *, wide=False):
        return self.call("FindNextFileW" if wide else "FindNextFileA", handle, output)

    def error(self, code, result, name, *args):
        before = len(self.errors)
        self.assertEqual(self.call(name, *args), result)
        self.assertEqual(self.errors[before:], [code])

    def test_exact_record_and_mixed_encoding_cursor(self):
        self.setup_table({"B.TXT": b"bbb", "a": b"x", "folder/asset": b"data"}, True)
        h = self.first("*.*")
        self.assertEqual(h, 0x20000)
        self.assertEqual(self.mem.read(OUT, 600), record("a", 1) + b"!"*280)
        self.assertEqual(self.next(h, WOUT, wide=True), 1)
        self.assertEqual(self.mem.read(WOUT, 600), record("b.txt", 3, wide=True)+b"!"*8)
        self.assertEqual(self.next(h), 1)
        self.assertEqual(self.mem.read(OUT, 320), record("folder", 0, 16))
        self.assertEqual(self.errors, [123])
        self.error(18, 0, "FindNextFileA", h, OUT)
        self.assertEqual(self.mem.read(OUT, 320), record("folder", 0, 16))
        self.assertEqual(self.call("FindClose", h), 1)
        self.error(6, 0, "FindNextFileA", h, OUT)
        self.assertEqual(self.first("folder/*", PATH), 0x20001)
        self.assertEqual(self.mem.read(PATH, 320), record("asset", 4))
        for pattern, error in (("bad/*", 3), ("missing", 2), ("../*", 87),
                               ("//host/share/*", 87)):
            self.assertEqual(self.first(pattern), INVALID)
            self.assertEqual(self.errors[-1], error)

    def test_unrepresentable_record_does_not_consume_or_allocate(self):
        self.setup_table({"a": b"a", "é": b"e", "😀": b"x"})
        h = self.first("*")
        self.assertEqual(h, 0x20000)
        before = self.mem.read(OUT, 600)
        for _ in range(2):
            self.error(1113, 0, "FindNextFileA", h, OUT)
            self.assertEqual(self.mem.read(OUT, 600), before)
        self.assertEqual(self.next(h, WOUT, wide=True), 1)
        self.assertEqual(self.mem.read(WOUT, 592), record("é", 1, wide=True))
        self.error(1113, 0, "FindNextFileA", h, OUT)
        self.assertEqual(self.next(h, WOUT, wide=True), 1)
        self.assertEqual(self.mem.read(WOUT, 592), record("😀", 1, wide=True))
        self.error(18, 0, "FindNextFileA", h, OUT)
        self.assertEqual(self.first("?"), 0x20001)
        self.setup_table({"é": b"x", "😀": b"y"})
        self.assertEqual(self.first("*"), INVALID)
        self.assertEqual(self.errors[-1], 1113)
        self.assertEqual(self.table._searches, {})
        self.assertEqual(self.table._next_handle, 0x20000)
        self.assertEqual(self.first("*", WOUT, wide=True), 0x20000)
        self.assertEqual(self.mem.read(WOUT, 592), record("é", 1, wide=True))

    def test_input_and_output_span_failure_and_exact_boundary(self):
        self.setup_table({"a"*259: b"xyz", "b": b"b"})
        for value in range(128, 256):
            self.mem.write(PATH, bytes((value, 0)))
            self.error(87, INVALID, "FindFirstFileA", PATH, OUT)
        self.mem.map(0x20000, 261, "r", b"a"*260+b"\0")
        self.mem.map(0x21000, 1, "r", b"*")
        self.mem.map(0x22000, 319, "rw", b"!"*319)
        self.mem.map(0x23000, 320, "r", b"!"*320)
        self.mem.map((1<<64)-320, 320, "rw", b"!"*320)
        self.mem.write(PATH, b"*\0")
        for pointer in (0, 0x20000, 0x21000):
            self.error(87, INVALID, "FindFirstFileA", pointer, OUT)
        for pointer in (0, 0x22000, 0x23000, (1<<64)-319, 1<<64):
            self.error(87, INVALID, "FindFirstFileA", PATH, pointer)
        self.assertEqual(self.mem.read(OUT, 600), b"!"*600)
        self.assertEqual(self.table._next_handle, 0x20000)
        h = self.first("a"*259, (1<<64)-320)
        self.assertEqual(h, 0x20000)
        self.assertEqual(self.mem.read((1<<64)-320, 320), record("a"*259, 3))
        h = self.first("*")
        for pointer in (0, 0x22000, 0x23000, (1<<64)-319):
            self.error(87, 0, "FindNextFileA", h, pointer)
        self.assertEqual(self.next(h, (1<<64)-320), 1)
        self.assertEqual(self.mem.read((1<<64)-320, 320), record("b", 1))
        self.assertEqual(self.mem.read(0x22000, 319), b"!"*319)

    def test_independent_searches_and_quota(self):
        self.setup_table({"f0": b"x", "f1": b"yy"})
        handles = [self.first("f?") for _ in range(32)]
        self.assertEqual(len(set(handles)), 32)
        self.assertEqual(self.first("*"), INVALID)
        self.assertEqual(self.errors[-1], 4)
        for h in handles:
            self.assertEqual(self.next(h), 1)
            self.assertEqual(self.mem.read(OUT, 320), record("f1", 2))
            self.error(18, 0, "FindNextFileA", h, OUT)
        self.assertEqual(self.first("*"), INVALID)
        self.assertEqual(self.call("FindClose", handles[0]), 1)
        self.assertEqual(self.first("*"), 0x20020)
        self.error(6, 0, "CloseHandle", handles[1])
        self.assertEqual(self.call("FindClose", handles[1]), 1)

    def test_seeded_interleaved_cursor_ledger(self):
        names = [f"a{i:02}" for i in range(16)] + ["é", "😀"]
        self.setup_table({name: bytes(i+1) for i, name in enumerate(names)})
        rng = random.Random(31338)
        ledger = {}
        next_handle = 0x20000
        for _ in range(2048):
            operation = rng.randrange(4)
            if operation == 0 and len(ledger) < 32:
                h = self.first("*")
                self.assertEqual(h, next_handle)
                next_handle += 1
                self.assertEqual(self.mem.read(OUT, 320), record(names[0], 1))
                ledger[h] = 1
            elif ledger:
                h = rng.choice(list(ledger))
                index = ledger[h]
                if operation == 1:
                    self.assertEqual(self.call("FindClose", h), 1)
                    del ledger[h]
                    continue
                wide = operation == 2
                output = WOUT if wide else OUT
                old = self.mem.read(output, 600)
                if index == len(names):
                    self.assertEqual(self.next(h, output, wide=wide), 0)
                    self.assertEqual(self.errors[-1], 18)
                    self.assertEqual(self.mem.read(output, 600), old)
                elif not wide and index >= 16:
                    self.assertEqual(self.next(h, output), 0)
                    self.assertEqual(self.errors[-1], 1113)
                    self.assertEqual(self.mem.read(output, 600), old)
                else:
                    self.assertEqual(self.next(h, output, wide=wide), 1)
                    want = record(names[index], index+1, wide=wide)
                    self.assertEqual(self.mem.read(output, 600), want+old[len(want):])
                    ledger[h] += 1


def guest():
    names = ("FindFirstFileA", "FindFirstFileA", "FindNextFileW",
             "FindNextFileA", "FindClose", "SetLastError", "GetLastError")
    code = bytearray.fromhex("48 83 ec 28")
    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s, target):
        emit(s)
        code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))
    def address(register, value):
        emit(register)
        code.extend(struct.pack("<Q", value))
    def call(i): rel("ff 15", 0x2200+8*i)
    def save(i): rel("89 05", 0x3100+4*i)
    emit("b9 7b 00 00 00")
    call(5)
    for i in (0, 1):
        rel("48 8d 0d", 0x2580)
        address("48 ba", OUT)
        call(i); save(5*i); emit("48 89 c3")
        emit("48 89 d9"); address("48 ba", WOUT); call(2); save(5*i+1)
        emit("48 89 d9"); address("48 ba", OUT); call(3); save(5*i+2)
        call(6); save(5*i+3)
        emit("48 89 d9"); call(4); save(5*i+4)
    emit("48 83 c4 28 31 c0 c3")
    data = build_image(code=bytes(code), callbacks=(), directory=(0,0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2100, 0, 0, 0x2300, 0x2200)
    struct.pack_into("<IIIII", data, 0x454, 0, 0, 0, 0, 0)
    data[0x700:0x70d]=b"kernel32.dll\0"
    for i, name in enumerate(names):
        rva=0x2340+0x30*i
        struct.pack_into("<Q", data, 0x500+i*8, rva)
        struct.pack_into("<Q", data, 0x600+i*8, rva)
        raw=b"\0\0"+name.encode()+b"\0"; at=0x400+rva-0x2000
        data[at:at+len(raw)]=raw
    data[0x980:0x982]=b"*\0"
    return parse_pe(data)


class NarrowFindGuestTests(unittest.TestCase):
    def test_authored_guest_with_shared_search_and_duplicate_iat(self):
        image = guest()
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image, win32_threads=True)
        for name in ("FindFirstFileA", "FindNextFileA"):
            self.assertIn(("kernel32.dll", name), file_service_placeholders())
        for tree in (False, True):
            for backend in backends():
                cpu = create_pe_cpu(image, return_from_entry=True, win32_threads=True,
                                    files={"a": b"x", "é": b"yy", "😀": b"zzz"},
                                    file_tree=tree, backend=backend)
                try:
                    cpu.memory.map(OUT, 320, "rw", b"!"*320)
                    cpu.memory.map(WOUT, 592, "rw", b"!"*592)
                    cpu.run(1000)
                    self.assertEqual(cpu.memory.read(OUT, 320), record("a", 1))
                    self.assertEqual(cpu.memory.read(WOUT, 592), record("é", 2, wide=True))
                    self.assertEqual(struct.unpack("<10I", cpu.memory.read(IMAGE_BASE+0x3100, 40)),
                                     (0x20000, 1, 0, 1113, 1, 0x20001, 1, 0, 1113, 1))
                finally:
                    if cpu.native_runner is not None:
                        cpu.native_runner.close()
