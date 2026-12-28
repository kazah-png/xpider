"""Ordered file lookup over the explicitly supplied immutable tree."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_sse41_extrema import backends
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import VirtualFiles, file_services, file_service_placeholders

NAMES = ("SearchPathA", "SearchPathW")
PATH, NAME, EXT, OUT, PART = 0x10000, 0x11000, 0x12000, 0x13000, 0x14000
FILES = {"a/item.bin": b"a", "b/item.bin": b"b", "b/raw": b"",
         "a/item.txt": b"t", "a/folder/x": b"x", "é/item.bin": b"u",
         "item.bin": b"r", "a/😀.bin": b"w"}
HIGH = 0xfacebeef00000000


def encoded(text, wide):
    return text.encode("utf-16-le" if wide else "ascii") + bytes(2 if wide else 1)


class SearchPathTests(unittest.TestCase):
    def setUp(self):
        self.mem = Memory()
        for addr in (PATH, NAME, EXT, OUT, PART):
            self.mem.map(addr, 1024, "rw", b"!" * 1024)
        self.table = VirtualFiles(FILES, tree=True)
        self.errors = [123]
        self.api = file_services(self.table, self.mem, set_last_error=self.errors.append)

    def inputs(self, path, name, ext, wide):
        result = []
        for address, text in zip((PATH, NAME, EXT), (path, name, ext)):
            if text is not None:
                self.mem.write(address, encoded(text, wide))
            result.append(address if text is not None else 0)
        return result

    def call(self, wide, path, name, ext=None, capacity=260, output=OUT, part=PART):
        return self.api["kernel32.dll", NAMES[wide]](
            *self.inputs(path, name, ext, wide), HIGH | capacity, output, part)

    def result(self, wide, path, name, ext, expected):
        self.mem.write(OUT, b"!" * 1024)
        self.mem.write(PART, b"!" * 8)
        text = "C:\\Xpider\\" + expected
        raw = encoded(text, wide)
        units = len(raw) // (2 if wide else 1)
        self.assertEqual(self.call(wide, path, name, ext, units), units - 1)
        self.assertEqual(self.mem.read(OUT, len(raw) + 1), raw + b"!")
        offset = len(encoded(text[:text.rfind("\\") + 1], wide)) - (2 if wide else 1)
        self.assertEqual(self.mem.read(PART, 8), struct.pack("<Q", OUT + offset))

    def test_order_extension_and_current_directory(self):
        for name in NAMES:
            key = ("kernel32.dll", name)
            self.assertNotIn(key, file_service_placeholders())
            self.assertNotIn(key, file_services(VirtualFiles(FILES), self.mem))
            self.assertIn(key, file_service_placeholders(tree=True))
        for wide in (False, True):
            self.assertEqual(self.table.change_directory("C:/Xpider"), 0)
            for path, leaf, ext, expected in (
                ("a;b", "ITEM", ".BIN", "a\\item.bin"),
                ("missing;b;a/", "item", ".bin", "b\\item.bin"),
                ("b;a", "item.txt", ".bin", "a\\item.txt"),
                ("a;b", "RAW", None, "b\\raw"),
                (None, "item.bin", None, "item.bin"),
                ("\\\\?\\C:\\Xpider\\b;C:/Xpider/a", "item", ".bin", "b\\item.bin")):
                self.result(wide, path, leaf, ext, expected)
            self.assertEqual(self.table.change_directory("a"), 0)
            self.result(wide, None, "item", ".bin", "a\\item.bin")
            self.result(wide, "C:/Xpider/b;.", "item", ".bin", "b\\item.bin")
        self.assertEqual(self.errors, [123])
        self.assertEqual(self.table._next_handle, 0x20000)

    def test_missing_and_malformed_inputs_are_nonpublishing(self):
        for wide in (False, True):
            for path, leaf, ext, error in (
                ("a;b", "missing", None, 2), ("missing;absent", "item", ".bin", 3),
                ("a", "folder", None, 2), ("a;", "item", ".bin", 87),
                ("a;../b", "item", ".bin", 87), ("a;C:/foreign", "item", ".bin", 87),
                ("a;C:/Xpider//", "item", ".bin", 87),
                ("", "item", ".bin", 87), (None, None, None, 87),
                ("a", "b/item", ".bin", 87), ("a", ".", None, 87),
                ("a", "item*", ".bin", 87), ("a", "item", "bin", 87),
                ("a", "item.bin", ".bad/path", 87)):
                before = len(self.errors)
                self.assertEqual(self.call(wide, path, leaf, ext), 0)
                self.assertEqual(self.errors[before:], [error])
                self.assertEqual(self.mem.read(OUT, 32), b"!" * 32)
                self.assertEqual(self.mem.read(PART, 8), b"!" * 8)
        self.assertEqual(self.table._next_handle, 0x20000)

    def test_unicode_projection_and_size_probe(self):
        self.result(True, "a", "😀", ".bin", "a\\😀.bin")
        self.result(True, "é", "item", ".bin", "é\\item.bin")
        self.assertEqual(self.table.change_directory("é"), 0)
        self.assertEqual(self.call(False, None, "item", ".bin"), 0)
        self.assertEqual(self.errors[-1], 1113)
        for wide in (False, True):
            self.mem.write(OUT, b"!" * 1024)
            self.mem.write(PART, b"!" * 8)
            needed = len("C:\\Xpider\\a\\item.bin") + 1
            for count in (0, 1, needed - 1):
                self.assertEqual(self.call(wide, "C:/Xpider/a", "item", ".bin",
                                           count, 0, (1 << 64)), needed)
            self.assertEqual(self.mem.read(OUT, 32), b"!" * 32)
            self.assertEqual(self.mem.read(PART, 8), b"!" * 8)

    def test_exact_fault_and_aliased_input_spans(self):
        for i, wide in enumerate((False, True)):
            raw = encoded("C:\\Xpider\\a\\item.bin", wide)
            base = 0x20000 + i * 0x10000
            self.mem.map(base, len(raw) - 1, "rw", b"!" * (len(raw) - 1))
            self.mem.map(base + 0x1000, len(raw), "r", b"!" * len(raw))
            self.mem.map(base + 0x2000, len(raw) // 2, "rw")
            self.mem.map(base + 0x2000 + len(raw) // 2, len(raw) - len(raw) // 2, "rw")
            self.mem.map(base + 0x3000, len(raw), "rw")
            for invalid in (0, base, base + 0x1000, base + 0x2000, 1 << 64):
                self.assertEqual(self.call(wide, "a", "item", ".bin", 260, invalid), 0)
                self.assertEqual(self.errors[-1], 87)
            for part in (OUT+1, base, base+0x1000, 1 << 64):
                # base itself is writable for 8 bytes; test its short tail.
                if part == base:
                    part += len(raw) - 7
                self.mem.write(OUT, b"!" * 32)
                self.assertEqual(self.call(wide, "a", "item", ".bin", 260, OUT, part), 0)
                self.assertEqual(self.mem.read(OUT, 32), b"!" * 32)
            self.assertEqual(self.call(wide, "a", "item", ".bin", 260, base+0x3000, 0),
                             len(raw) // (2 if wide else 1) - 1)
            self.assertEqual(self.mem.read(base+0x3000, len(raw)), raw)
            for output in (PATH, NAME, EXT):
                self.assertEqual(self.call(wide, "a", "item", ".bin", 260, output, 0),
                                 len(raw) // (2 if wide else 1) - 1)
                self.assertEqual(self.mem.read(output, len(raw)), raw)

    def test_seeded_ordered_namespace_ledger(self):
        rng = random.Random(42013)
        files = {f"d{i}/f{j}.dat": b"" for i in range(5) for j in range(5)
                 if (i+j) % 3}
        self.table = VirtualFiles(files, tree=True)
        self.api = file_services(self.table, self.mem, set_last_error=self.errors.append)
        for tick in range(2048):
            dirs = [rng.randrange(7) for _ in range(rng.randrange(1, 8))]
            leaf = rng.randrange(7)
            expected = next((f"d{i}\\f{leaf}.dat" for i in dirs
                             if f"d{i}/f{leaf}.dat" in files), None)
            path = ";".join(f"d{i}" for i in dirs)
            wide = bool(tick & 1)
            if expected is not None:
                self.result(wide, path, f"F{leaf}", ".DAT", expected)
            else:
                self.mem.write(OUT, b"!" * 32)
                self.assertEqual(self.call(wide, path, f"f{leaf}", ".dat"), 0)
                self.assertEqual(self.errors[-1], 2 if any(i < 5 for i in dirs) else 3)
                self.assertEqual(self.mem.read(OUT, 32), b"!" * 32)
        self.assertEqual(self.table._next_handle, 0x20000)


def guest():
    names = ("SearchPathA", "SearchPathW", "SearchPathA", "GetLastError", "SetLastError")
    code = bytearray.fromhex("48 83 ec 38")
    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s, target):
        emit(s); code.extend(struct.pack("<i", target - (0x1000 + len(code) + 4)))
    def call(i): rel("ff 15", 0x2200 + 8*i)
    def save(i): rel("89 05", 0x3180 + 4*i)
    emit("b9 7b 00 00 00"); call(4)
    for i, (path, name, ext) in enumerate(((0x2580, 0x2590, 0x25a0),
                                          (0x25b0, 0x25c0, 0x25d0),
                                          (0x2580, 0x25e0, 0x25a0))):
        rel("48 8d 0d", path); rel("48 8d 15", name); rel("4c 8d 05", ext)
        emit("41 b9 04 01 00 00")
        rel("48 8d 05", 0x3100 + 48*i); emit("48 89 44 24 20")
        rel("48 8d 05", 0x3198 + 8*i); emit("48 89 44 24 28")
        call(i); save(i)
    call(3); save(3)
    emit("48 83 c4 38 31 c0 c3")
    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2100, 0, 0, 0x2300, 0x2200)
    struct.pack_into("<IIIII", data, 0x454, 0, 0, 0, 0, 0)
    data[0x700:0x70d] = b"kernel32.dll\0"
    for i, name in enumerate(names):
        rva = 0x2340+0x30*i
        struct.pack_into("<Q", data, 0x500+8*i, rva)
        struct.pack_into("<Q", data, 0x600+8*i, rva)
        raw = b"\0\0" + name.encode() + b"\0"; at = 0x400+rva-0x2000
        data[at:at+len(raw)] = raw
    for rva, text, wide in ((0x2580,"a;b",False),(0x2590,"item",False),(0x25a0,".bin",False),
                            (0x25b0,"b;a",True),(0x25c0,"item",True),(0x25d0,".bin",True),
                            (0x25e0,"missing",False)):
        raw = encoded(text, wide); at = 0x400+rva-0x2000
        data[at:at+len(raw)] = raw
    return data


class SearchPathGuestTests(unittest.TestCase):
    def test_authored_guest_both_stack_slots_and_repeated_imports(self):
        image = parse_pe(guest())
        for kwargs in ({}, {"files": FILES}):
            with self.assertRaises(PEExecutionError):
                create_pe_cpu(image, win32_threads=True, **kwargs)
        for backend in backends():
            cpu = create_pe_cpu(image, return_from_entry=True, win32_threads=True,
                                files=FILES, file_tree=True, backend=backend)
            try:
                cpu.memory.write(IMAGE_BASE+0x3100, b"!"*144)
                cpu.memory.write(IMAGE_BASE+0x3198, b"!"*24)
                cpu.run(1000)
                a, w = "C:\\Xpider\\a\\item.bin", "C:\\Xpider\\b\\item.bin"
                for i, (name, wide) in enumerate(((a, False), (w, True))):
                    raw = encoded(name, wide)
                    addr = IMAGE_BASE+0x3100+48*i
                    self.assertEqual(cpu.memory.read(addr, 48), raw+b"!"*(48-len(raw)))
                    off = len(encoded(name[:name.rfind("\\")+1], wide)) - (2 if wide else 1)
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3198+8*i, 8),
                                     struct.pack("<Q", addr+off))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3160, 32), b"!"*32)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x31a8, 8), b"!"*8)
                self.assertEqual(struct.unpack("<4I",cpu.memory.read(IMAGE_BASE+0x3180,16)),
                                 (len(a), len(w), 0, 2))
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()
