"""The fixed synthetic volume's lexical mount-point query, not host paths."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_sse41_extrema import backends
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import VirtualFiles, file_services, file_service_placeholders

NAMES = ("GetVolumePathNameW", "GetVolumePathNameA")
PATH, OUT = 0x10000, 0x20000
FILES = {"root": b"abc", "d/a": b"x", "d/nested/b": b"", "é/x": b"12"}
HIGH = 0xfacebeef00000000
ROOT = "C:\\"
EXTENDED = "\\\\?\\" + ROOT


def encoded(name, wide):
    return (name + "\0").encode("utf-16-le" if wide else "ascii")


class VolumePathTests(unittest.TestCase):
    def setUp(self):
        self.mem = Memory()
        self.mem.map(PATH, 1024, "rw", b"!" * 1024)
        self.mem.map(OUT, 128, "rw", b"!" * 128)
        self.table = VirtualFiles(FILES, tree=True)
        self.errors = [123]
        self.api = file_services(self.table, self.mem, set_last_error=self.errors.append)

    def call(self, wide, path=PATH, out=OUT, size=32):
        return self.api["kernel32.dll", NAMES[not wide]](path, out, size)

    def path(self, name, wide):
        self.mem.write(PATH, encoded(name, wide))
        return PATH

    def assert_root(self, name, wide, out=OUT):
        data = encoded(name, wide)
        self.assertEqual(self.mem.read(out, len(data)), data)
        self.assertEqual(self.mem.read(out + len(data), 1), b"!")

    def test_tree_only_binding_and_exact_capacity(self):
        for name in NAMES:
            key = ("kernel32.dll", name)
            self.assertNotIn(key, file_service_placeholders())
            self.assertNotIn(key, file_services(VirtualFiles(FILES), self.mem))
            self.assertIn(key, file_service_placeholders(tree=True))
            self.assertIn(key, self.api)
        for wide in (False, True):
            for root in (ROOT, EXTENDED):
                self.path(root, wide)
                for n in range(len(root) + 3):
                    self.mem.write(OUT, b"!" * 128)
                    before = len(self.errors)
                    self.assertEqual(self.call(wide, size=HIGH | n), int(n >= len(root)))
                    if n < len(root):
                        self.assertEqual(self.errors[before:], [122])
                        self.assertEqual(self.mem.read(OUT, 128), b"!" * 128)
                    else:
                        self.assertEqual(self.errors[before:], [])
                        self.assert_root(root[:-1] if n == len(root) else root, wide)
                self.mem.write(OUT, b"!" * 128)
                self.assertEqual(self.call(wide, size=0xffffffff), 1)
                self.assert_root(root, wide)
                self.assertEqual(self.api["kernel32.dll", "GetDriveTypeW" if wide else "GetDriveTypeA"](OUT), 3)
                self.assertEqual(self.api["kernel32.dll", "GetDiskFreeSpaceExW" if wide else "GetDiskFreeSpaceExA"](OUT, 0, OUT+32, 0), 1)
                self.assertEqual(self.mem.read(OUT+32, 8), struct.pack("<Q", sum(map(len, FILES.values()))))

    def test_seeded_lexical_paths_missing_leaves_and_cwd_independence(self):
        handle = self.table.open("root")
        self.assertEqual(self.table.read(handle, 1), b"a")
        self.assertEqual(self.table.change_directory("d"), 0)
        before = self.table._next_handle
        rng = random.Random(480035)
        for i in range(2048):
            sep = rng.choice(("/", "\\"))
            ext = rng.choice((False, True))
            rooted = ext or rng.choice((False, True))
            prefix = ("//?/" if ext else "") + rng.choice(("C:", "c:")) + sep + "Xpider" + sep if rooted else ""
            parts = rng.choice((["d", "nested", "b"], ["absent"], ["absent", "sub", "leaf"],
                                ["root"], ["d"], ["d", "a"], ["nested", "b"]))
            name = prefix + sep.join(parts) + (sep if i % 3 == 0 else "")
            for wide in (False, True):
                self.mem.write(OUT, b"!" * 128)
                self.assertEqual(self.call(wide, self.path(name, wide)), 1, name)
                self.assert_root(EXTENDED if ext else ROOT, wide)
        for name in (".", "./", "./missing", "C:", "c:/", "C:/Xpider", "C:/Xpider/é/x"):
            self.mem.write(OUT, b"!" * 128)
            self.assertEqual(self.call(True, self.path(name, True)), 1, name)
            self.assert_root(ROOT, True)
        self.assertEqual(self.table._next_handle, before)
        self.assertEqual(self.table.read(handle, 5), b"bc")
        self.assertEqual(self.table.current_directory, "C:\\Xpider\\d")
        self.assertEqual(self.errors, [123])

    def test_reject_unsupported_namespaces_and_empty_error(self):
        for wide in (False, True):
            for name in ("", "D:\\", "C:/outside", "C:root", "//host/share",
                         "//?/UNC/host/share", "//./C:/Xpider", "//?/D:/Xpider",
                         "../d", "d/../a", "C:/Xpider/../outside", "d//",
                         "C:/Xpider//", "d/*", "d/file:stream", "part. ", "/",
                         "/d", "d/" * 9 + "x"):
                before = bytes(self.mem.read(OUT, 128))
                self.assertEqual(self.call(wide, self.path(name, wide)), 0, name)
                self.assertEqual(self.errors[-1], 0 if not name else 87, name)
                self.assertEqual(self.mem.read(OUT, 128), before)
            for ptr in (0, -1, True, 1 << 64, 0x90000):
                self.assertEqual(self.call(wide, ptr), 0)
                self.assertEqual(self.errors[-1], 87)
        self.assertEqual(self.mem.read(OUT, 128), b"!" * 128)

    def test_input_encodings_and_complete_bounded_snapshot(self):
        for byte in range(128, 256):
            self.mem.write(PATH, b"d/" + bytes([byte]) + b"\0")
            self.assertEqual(self.call(False), 0)
            self.assertEqual(self.errors[-1], 87)
        for raw in (b"\x00\xd8\0\0", b"\x00\xdc\0\0"):
            self.mem.write(PATH, raw)
            self.assertEqual(self.call(True), 0)
            self.assertEqual(self.errors[-1], 87)
        for wide in (False, True):
            # Canonical absolute path, including NUL, is exactly 260 units.
            name = "C:/Xpider/" + "a" * 249
            self.assertEqual(self.call(wide, self.path(name, wide)), 1)
            self.assertEqual(self.call(wide, self.path(name + "a", wide)), 0)
            self.assertEqual(self.errors[-1], 87)
        self.mem.map(0x30000, 3, "r", b"abc")
        self.mem.map(0x31000, 6, "r", b"a\0b\0c\0")
        self.assertEqual(self.call(False, 0x30000), 0)
        self.assertEqual(self.call(True, 0x31000), 0)
        self.mem.map((1 << 64) - 4, 4, "r", b".\0\0\0")
        self.assertEqual(self.call(True, (1 << 64) - 4), 1)

    def test_exact_output_span_alias_and_readonly_failures(self):
        for wide in (False, True):
            unit = 2 if wide else 1
            base = 0x30000 if wide else 0x40000
            self.mem.map(base, unit * 4 - 1, "rw", b"!" * (unit * 4 - 1))
            self.mem.map(base + 0x1000, unit * 4, "r", b"!" * (unit * 4))
            self.mem.map(base + 0x2000, unit * 4, "w")
            self.mem.map(base + 0x3000, 2, "rw", b"!!")
            self.mem.map(base + 0x3002, unit * 4, "rw", b"!" * (unit * 4))
            self.path("missing", wide)
            for pointer in (0, -1, True, 1 << 64, base, base+0x1000, base+0x3000):
                self.assertEqual(self.call(wide, out=pointer, size=4), 0)
                self.assertEqual(self.errors[-1], 87)
            self.assertEqual(self.mem.read(base, unit * 4 - 1), b"!" * (unit * 4 - 1))
            self.assertEqual(self.mem.read(base+0x3000, 2), b"!!")
            self.assertEqual(self.call(wide, out=base+0x2000, size=0xffffffff), 1)
            self.assertEqual(self.call(wide, out=PATH, size=4), 1)
            self.assertEqual(self.mem.read(PATH, unit * 4), encoded(ROOT, wide))
            self.assertEqual(self.call(wide, self.path(EXTENDED+"Xpider/d/absent", wide),
                                       out=PATH+unit, size=8), 1)
            self.assertEqual(self.mem.read(PATH+unit, unit * 8), encoded(EXTENDED, wide))
        # Last writable byte of the 64-bit address space is included;
        # moving the entire span one byte right is rejected.
        edge = (1 << 64) - 8
        self.mem.map(edge, 8, "rw", b"!" * 8)
        self.path("missing", True)
        self.assertEqual(self.call(True, out=edge, size=4), 1)
        self.assertEqual(self.mem.read(edge, 8), encoded(ROOT, True))
        self.assertEqual(self.call(True, out=edge+1, size=4), 0)
        self.assertEqual(self.mem.read(edge, 8), encoded(ROOT, True))


def guest():
    names = (NAMES[0], NAMES[1], NAMES[1], "GetLastError", "SetLastError")
    code = bytearray.fromhex("48 83 ec 28")
    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s, target):
        emit(s)
        code.extend(struct.pack("<i", target - (0x1000 + len(code) + 4)))
    def call(i): rel("ff 15", 0x2200 + 8*i)
    def save(i): rel("89 05", 0x3180 + 4*i)
    emit("b9 7b 00 00 00")
    call(4)
    for i, (path, output, size) in enumerate(((0x2580, 0x3100, 7),
                                              (0x25a0, 0x3120, 4),
                                              (0x25b0, 0x3140, 2))):
        rel("48 8d 0d", path)
        rel("48 8d 15", output)
        emit("49 b8")
        code.extend(struct.pack("<Q", HIGH | size))
        call(i)
        save(i)
        call(3)
        save(i+3)
    emit("48 83 c4 28 31 c0 c3")
    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2100, 0, 0, 0x2300, 0x2200)
    struct.pack_into("<IIIII", data, 0x454, 0, 0, 0, 0, 0)
    data[0x700:0x70d] = b"kernel32.dll\0"
    for i, name in enumerate(names):
        rva = 0x2340+0x30*i
        struct.pack_into("<Q", data, 0x500+i*8, rva)
        struct.pack_into("<Q", data, 0x600+i*8, rva)
        raw = b"\0\0"+name.encode()+b"\0"
        at = 0x400+rva-0x2000
        data[at:at+len(raw)] = raw
    for addr, raw in ((0x2580, encoded(EXTENDED+"Xpider", True)),
                      (0x25a0, b"missing\0"), (0x25b0, b"root\0")):
        at = 0x400+addr-0x2000
        data[at:at+len(raw)] = raw
    return parse_pe(data)


class VolumePathGuestTests(unittest.TestCase):
    def test_guest_all_engines_repeated_imports_and_exact_buffers(self):
        image = guest()
        for kwargs in ({}, {"files": FILES}):
            with self.assertRaises(PEExecutionError):
                create_pe_cpu(image, win32_threads=True, **kwargs)
        for backend in backends():
            cpu = create_pe_cpu(image, return_from_entry=True, win32_threads=True,
                                files=FILES, file_tree=True, backend=backend)
            try:
                cpu.memory.write(IMAGE_BASE+0x3100, b"!"*0x60)
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100, 0x20),
                                 encoded(EXTENDED[:-1], True)+b"!"*18)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3120, 0x20),
                                 encoded(ROOT, False)+b"!"*28)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3140, 0x20), b"!"*32)
                self.assertEqual(struct.unpack("<6I", cpu.memory.read(IMAGE_BASE+0x3180, 24)),
                                 (1, 1, 0, 123, 123, 122))
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
