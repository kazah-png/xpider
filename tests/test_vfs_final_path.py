"""Handle-relative paths remain within the explicit immutable guest tree."""

import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from tests.test_vfs import IMAGE_BASE
from tests.test_vfs_current_directory import OUT, ROOT, wide
from xpider_emu import codegen
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import INVALID_HANDLE, VirtualFiles, file_services, file_service_placeholders

NAME = "GetFinalPathNameByHandleW"
PREFIX = "\\\\?\\"
CAPACITY = 8192
GENERIC_READ = 0x80000000
BACKUP = 0x02000000


class FinalPathTests(unittest.TestCase):
    def setUp(self):
        self.table = VirtualFiles({"a/file": b"same", "b/file": b"same",
                                   "Straße/😀/asset": b"data", "file": b"root"}, tree=True)
        self.mem = Memory()
        self.mem.map(OUT, CAPACITY, "rw", b"!" * CAPACITY)
        self.errors = [42]
        self.callbacks = file_services(self.table, self.mem, set_last_error=self.errors.append)

    def call(self, handle, capacity=260, output=OUT, flags=0):
        return self.callbacks["kernel32.dll", NAME](handle, output, capacity, flags)

    def check_path(self, handle, absolute):
        for flags, target in ((0, PREFIX + absolute), (4, absolute[2:])):
            raw = wide(target)
            units = len(raw) // 2
            old = self.mem.read(OUT, CAPACITY)
            self.assertEqual(self.call(handle, 0, 0, flags), units)
            self.assertEqual(self.call(handle, units-1, OUT, flags), units)
            self.assertEqual(self.mem.read(OUT, CAPACITY), old)
            self.assertEqual(self.call(handle, (0xbeef << 32) | units, OUT,
                                       (0xbaad << 32) | flags), units-1)
            self.assertEqual(self.mem.read(OUT, CAPACITY), raw + old[len(raw):])

    def test_handles_keep_canonical_identity_independent_of_cwd_and_access(self):
        files = []
        for alias, expected in (("A/FILE", ROOT+"\\a\\file"),
                                ("c:/XPIDER/B/FILE", ROOT+"\\b\\file"),
                                ("STRASSE/😀/ASSET", ROOT+"\\strasse\\😀\\asset"),
                                ("file", ROOT+"\\file")):
            for readable in (True, False):
                h = self.table.open(alias, readable=readable)
                self.assertNotEqual(h, INVALID_HANDLE)
                files.append((h, expected))
        root, error = self.table.open_directory(".")
        self.assertEqual(error, 0)
        self.assertEqual(self.table.change_directory("a"), 0)
        current, error = self.table.open_directory(".", read_attributes=True)
        self.assertEqual(error, 0)
        files.append((self.table.open("FILE"), ROOT+"\\a\\file"))
        self.assertEqual(self.table.change_directory(ROOT+"\\b"), 0)
        for h, expected in files + [(root, ROOT), (current, ROOT+"\\a")]:
            self.check_path(h, expected)
        self.assertEqual(self.table.current_directory, ROOT+"\\b")
        self.assertEqual(self.errors, [42])

    def test_seeded_canonical_names_and_distinct_file_ids(self):
        rng = random.Random(8712)
        names = [f"Dir-{i%4}/Item-{i:02}" for i in range(32)]
        for _ in range(8):
            rng.shuffle(names)
            self.table = VirtualFiles(dict.fromkeys(names, b"same"), tree=True)
            self.callbacks = file_services(self.table, self.mem, set_last_error=self.errors.append)
            canonical = sorted(n.casefold().replace("/", "\\") for n in names)
            for name in names:
                path = name.casefold().replace("/", "\\")
                handle = self.table.open(name.upper())
                self.check_path(handle, ROOT + "\\" + path)
                record, error = self.table.information(handle, 18)
                self.assertEqual(error, 0)
                self.assertEqual(int.from_bytes(record[8:], "little"), canonical.index(path)+1)
                self.assertEqual(self.table.close(handle), 1)
        self.assertEqual(self.errors, [42])

    def test_returned_dos_path_reopens_and_only_exact_virtual_prefix_is_accepted(self):
        handle = self.table.open("Straße/😀/asset")
        expected = PREFIX + ROOT + "\\strasse\\😀\\asset"
        units = len(wide(expected))//2
        self.assertEqual(self.call(handle, units), units-1)
        opened = self.callbacks["kernel32.dll", "CreateFileW"](OUT, GENERIC_READ, 0, 0, 3, 0, 0)
        self.assertNotEqual(opened, INVALID_HANDLE)
        self.assertEqual(self.table.information(handle), self.table.information(opened))
        self.assertEqual(self.table.read(opened, 99), b"data")
        self.assertEqual(self.callbacks["kernel32.dll", "GetFileAttributesW"](OUT), 1)
        root, error = self.table.open_directory(PREFIX + ROOT)
        self.assertEqual(error, 0)
        self.check_path(root, ROOT)
        self.assertEqual(self.table.change_directory(PREFIX + ROOT+"\\a"), 0)
        self.assertEqual(self.table.current_directory, ROOT+"\\a")
        self.assertEqual(self.table.full_path(PREFIX+ROOT+"\\b\\file")[0], wide(ROOT+"\\b\\file"))
        search, record = self.table.find_first(PREFIX+ROOT+"\\b\\*")
        self.assertNotEqual(search, INVALID_HANDLE)
        self.assertIsNotNone(record)
        for bad in (PREFIX+"C:\\Outside\\file", PREFIX+"D:\\Xpider\\a",
                    PREFIX+ROOT+"2\\a", PREFIX+ROOT+"\\..\\file", PREFIX+"a",
                    PREFIX+"UNC\\server\\share", PREFIX+"GLOBALROOT\\Device\\x",
                    "\\\\.\\C:\\Xpider\\file", PREFIX+ROOT+"\\.\\file",
                    PREFIX+ROOT+"\\\\file"):
            self.assertEqual(self.table.open(bad), INVALID_HANDLE, bad)
            self.assertEqual(self.table.change_directory(bad), 87, bad)
            self.assertEqual(self.table.named_information(bad), (None, 87), bad)
        self.assertEqual(self.table.current_directory, ROOT+"\\a")

    def test_long_utf16_paths_can_be_queried_and_reopened(self):
        parts = ["😀"*129+"x"]*7 + ["ß"*129+"x"]
        name = "/".join(parts)
        self.table = VirtualFiles({name: b"x"}, tree=True)
        self.callbacks = file_services(self.table, self.mem, set_last_error=self.errors.append)
        handle = self.table.open(name)
        absolute = ROOT+"\\"+"\\".join(p.casefold() for p in parts)
        self.check_path(handle, absolute)
        expected = wide(PREFIX+absolute)
        self.assertGreater(len(expected), 2*260)
        self.assertEqual(self.call(handle, 0xffffffff), len(expected)//2-1)
        reopened = self.callbacks["kernel32.dll", "CreateFileW"](OUT, 0, 0, 0, 3, 0, 0)
        self.assertNotEqual(reopened, INVALID_HANDLE)
        self.assertEqual(self.table.information(handle), self.table.information(reopened))

    def test_rejected_flags_and_nonfile_handles_leave_output_untouched(self):
        file = self.table.open("file")
        closed = self.table.open("file")
        self.table.close(closed)
        mapping, error = self.table.create_mapping(file, 0)
        self.assertEqual(error, 0)
        search, _ = self.table.find_first("*")
        before = self.mem.read(OUT, CAPACITY)
        for flags in (1, 2, 3, 5, 6, 7, 8, 12, 16, 0xffffffff):
            self.assertEqual(self.call(file, flags=flags), 0)
            self.assertEqual(self.errors[-1], 87)
            self.assertEqual(self.mem.read(OUT, CAPACITY), before)
        for handle in (0, mapping, search, closed, INVALID_HANDLE, file+(1<<32)):
            self.assertEqual(self.call(handle), 0)
            self.assertEqual(self.errors[-1], 6)
            self.assertEqual(self.call(handle, 0, 0), 0)
            self.assertEqual(self.errors[-1], 6)
            self.assertEqual(self.mem.read(OUT, CAPACITY), before)
        self.assertEqual(self.table.seek(file, 0, 1), 0)
        self.assertEqual(self.table.read(file, 99), b"root")

    def test_exact_written_span_and_flat_mode(self):
        handle = self.table.open("file")
        expected = wide(PREFIX+ROOT+"\\file")
        size = len(expected)
        before = self.mem.read(OUT, CAPACITY)
        self.mem.map(0x70000000, size, "r")
        for pointer in (0, OUT+CAPACITY-size+1, 0x70000000, (1<<64)-size+1):
            self.assertEqual(self.call(handle, size//2, pointer), 0)
            self.assertEqual(self.errors[-1], 87)
            self.assertEqual(self.mem.read(OUT, CAPACITY), before)
        self.assertEqual(self.call(handle, 0, 0x70000000), size//2)
        self.assertEqual(self.call(handle, 0xffffffff, OUT+CAPACITY-size), size//2-1)
        self.assertEqual(self.mem.read(OUT, CAPACITY), before[:-size]+expected)
        high = (1<<64)-size
        self.mem.map(high, size, "rw")
        self.assertEqual(self.call(handle, size//2, high), size//2-1)
        self.assertEqual(self.mem.read(high, size), expected)
        flat = VirtualFiles({"file": b"x"})
        self.assertEqual(flat.final_path(flat.open("file")), (None, 87))
        self.assertNotIn(("kernel32.dll", NAME), file_services(flat, self.mem))
        self.assertNotIn(("kernel32.dll", NAME), file_service_placeholders())
        self.assertIn(("kernel32.dll", NAME), file_service_placeholders(tree=True))


def guest_image(directory):
    names = ("CreateFileW", NAME, "SetCurrentDirectoryW", "GetFileAttributesW", "CloseHandle")
    iat = {name: 0x20d0+i*8 for i, name in enumerate(names)}
    code = bytearray()

    def emit(s): code.extend(bytes.fromhex(s))

    def rel(s, target):
        emit(s)
        code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))

    def imm(s, value):
        emit(s)
        code.extend(struct.pack("<Q", value))

    def call(name): rel("ff 15", iat[name])

    emit("48 83 ec 38")
    rel("48 8d 0d", 0x2280)
    emit("31 d2 45 31 c0 45 31 c9")
    emit("48 c7 44 24 20 03 00 00 00")
    emit("48 c7 44 24 28"); code.extend(struct.pack("<I", BACKUP if directory else 0))
    emit("48 c7 44 24 30 00 00 00 00")
    call(names[0]); emit("48 89 c3")
    rel("48 8d 0d", 0x22e0); call(names[2]); rel("89 05", 0x3000)
    # Size query, exact/default DOS query, then driveless query with
    # nonzero upper DWORDs to exercise the actual Win64 argument widths.
    for i, (pointer, capacity, flags) in enumerate(((0, 0, 0), (OUT, 260, 0),
                                                      (OUT+1024, 260, 4))):
        emit("48 89 d9")
        imm("48 ba", pointer)
        imm("49 b8", (0x1234<<32)|capacity)
        imm("49 b9", (0x5678<<32)|flags)
        call(NAME); rel("89 05", 0x3004+i*4)
    imm("48 b9", OUT); call(names[3]); rel("89 05", 0x3010)
    emit("48 89 d9"); call(names[4]); rel("89 05", 0x3014)
    emit("48 89 d9"); imm("48 ba", OUT+2048); emit("41 b8 04 01 00 00 45 31 c9")
    call(NAME); rel("89 05", 0x3018)
    emit("48 83 c4 38 31 c0 c3")
    assert len(code) <= 0x200
    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2120, 0x20d0)
    data[0x520:0x52d] = b"kernel32.dll\0"
    for i, name in enumerate(names):
        rva = 0x2140+0x40*i
        struct.pack_into("<Q", data, 0x480+i*8, rva)
        struct.pack_into("<Q", data, 0x4d0+i*8, rva)
        raw = b"\0\0"+name.encode("ascii")+b"\0"
        at = 0x400+rva-0x2000
        data[at:at+len(raw)] = raw
    for rva, name in ((0x2280, "Dir/😀" if directory else "Dir/😀/FILE"), (0x22e0, "b")):
        raw = wide(name)
        at = 0x400+rva-0x2000
        data[at:at+len(raw)] = raw
    return parse_pe(data)


class FinalPathGuestTests(unittest.TestCase):
    def test_file_and_directory_queries_through_win64_all_four_engines(self):
        files = {"Dir/😀/file": b"nested", "b/file": b"other"}
        for directory in (False, True):
            image = guest_image(directory)
            with self.assertRaisesRegex(PEExecutionError, "unresolved import"):
                create_pe_cpu(image, files=files)
            for backend in ("interpreter", "jit", "native", "block"):
                if backend == "native" and load_library() is None: continue
                if backend == "block" and not codegen.available(): continue
                with self.subTest(directory=directory, backend=backend):
                    cpu = create_pe_cpu(image, return_from_entry=True, backend=backend,
                                        files=files, file_tree=True)
                    try:
                        cpu.memory.map(OUT, 3072, "rw", b"!"*3072)
                        cpu.run(1000)
                        absolute = ROOT+"\\dir\\😀"+("" if directory else "\\file")
                        dos, relative = wide(PREFIX+absolute), wide(absolute[2:])
                        self.assertEqual(cpu.memory.read(OUT, 1024), dos+b"!"*(1024-len(dos)))
                        self.assertEqual(cpu.memory.read(OUT+1024, 1024),
                                         relative+b"!"*(1024-len(relative)))
                        self.assertEqual(cpu.memory.read(OUT+2048, 1024), b"!"*1024)
                        self.assertEqual(struct.unpack("<7I", cpu.memory.read(IMAGE_BASE+0x3000, 28)),
                                         (1,len(dos)//2,len(dos)//2-1,len(relative)//2-1,
                                          0x10 if directory else 1,1,0))
                    finally:
                        if cpu.native_runner is not None: cpu.native_runner.close()
