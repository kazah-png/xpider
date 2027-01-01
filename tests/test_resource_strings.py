"""Counted RT_STRING records in explicitly authored test images."""
import struct
import unittest

from pe_loader import ResourceEntry, parse_pe
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image, IMAGE_BASE
from xpider_emu.memory import Memory
from xpider_emu.module_info import module_services, module_service_placeholders
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

BASE = 0x150000000
OUT = 0x400000
BLOCK = 0x2500

def encoded(strings):
    assert len(strings) == 16
    result = bytearray()
    for string in strings:
        raw = string.encode("utf-16-le")
        result.extend(struct.pack("<H", len(raw) // 2))
        result.extend(raw)
    return bytes(result)


def entry(size, *, name=1, lang=0, rva=BLOCK, desc=0x2460):
    return ResourceEntry(6, name, lang, rva, size, 1200, desc)


class ResourceStringsTests(unittest.TestCase):
    def setUp(self):
        self.mem = Memory()
        self.mem.map(OUT, 4096, "rw", b"!" * 4096)
        self.errors = []

    def make_api(self, data, *, other=None, size=None, name=1):
        self.mem.map(BASE + BLOCK, len(data), "r", data)
        entries = [entry(len(data) if size is None else size, name=name)]
        if other is not None:
            self.mem.map(BASE + 0x2800, len(other), "r", other)
            entries.append(entry(len(other), lang=1033, rva=0x2800, desc=0x2470))
        return module_services(self.mem, BASE, 0x40000, resources=entries,
                               set_last_error=self.errors.append)

    def test_every_slot_and_capacity_with_counted_raw_wchar_spans(self):
        strings = ["", "alpha", "A\0B", "\U0001f642", "a" * 51, "\u03a9"] + [
            f"slot-{i}" for i in range(6, 16)]
        data = encoded(strings)
        api = self.make_api(data, other=encoded(["other"] * 16))
        w = api["user32.dll", "LoadStringW"]
        offset = 0
        for slot, string in enumerate(strings):
            raw = string.encode("utf-16-le")
            units = len(raw) // 2
            for capacity in (1, 2, 3, 10, 70, 0x1_0000_0046):
                actual_capacity = capacity & 0xffffffff
                copied = min(units, actual_capacity - 1)
                self.mem.write(OUT, b"!" * 160)
                self.assertEqual(w(BASE, slot, OUT, capacity), copied)
                expected = raw[:copied * 2] + b"\0\0"
                self.assertEqual(self.mem.read(OUT, 160), expected + b"!" * (160-len(expected)))
            self.assertEqual(w(0, slot, OUT, 0), units)
            self.assertEqual(int.from_bytes(self.mem.read(OUT, 8), "little"),
                             BASE + BLOCK + offset + 2 if units else 0)
            offset += 2 + len(raw)
        self.assertEqual(self.errors, [])

    def test_ansi_projection_and_parameter_errors_preserve_output(self):
        data = encoded(["abc", "\u03a9", "", "a\0b"] + [""] * 12)
        api = self.make_api(data)
        a = api["user32.dll", "LoadStringA"]
        w = api["user32.dll", "LoadStringW"]
        self.assertEqual(a(0, 0, OUT, 3), 2)
        self.assertEqual(self.mem.read(OUT, 5), b"ab\0!!")
        self.assertEqual(a(BASE, 3, OUT, 4), 3)
        self.assertEqual(self.mem.read(OUT, 5), b"a\0b\0!")
        self.assertEqual(a(0, 2, OUT, 2), 0)
        self.assertEqual(self.mem.read(OUT, 2), b"\0\0")
        for callback, args, error in (
                (a, (0, 1, OUT, 1), 1113),
                (a, (0, 0, OUT, 0), 87),
                (w, (0, 0, OUT, 0xffffffff), 87),
                (w, (BASE+1, 0, OUT, 3), 126),
                (w, (0, 65536, OUT, 3), 87),
                (w, (0, -1, OUT, 3), 87),
                (w, (0, 16, OUT, 3), 1814),
                (w, (0, 0, 0, 3), 87),
                (w, (0, 0, OUT+4095, 3), 87),
                (w, (0, 0, OUT+4092, 0), 87),
                (w, (0, 0, BASE+BLOCK, 4), 87)):
            before = self.mem.read(OUT, 4096)
            self.assertEqual(callback(*args), 0)
            self.assertEqual(self.errors[-1], error)
            self.assertEqual(self.mem.read(OUT, 4096), before)

    def test_last_slot_largest_id_malformed_tail_and_full_span(self):
        data = encoded([""] * 15 + ["z" * 65535])
        # Each variant has a fresh memory and descriptor. A valid 65535-unit
        # last slot must not be confused with a truncated or trailing block.
        for raw, size, valid in ((data, len(data), True),
                                 (data[:-2], len(data), False),
                                 (data[:-2], len(data)-2, False),
                                 (data+b"\0\0", len(data)+2, False),
                                 (data, 31, False)):
            self.mem = Memory()
            self.mem.map(OUT, 4096, "rw", b"!"*4096)
            api = self.make_api(raw, size=size, name=4096)
            w = api["user32.dll", "LoadStringW"]
            before = self.mem.read(OUT, 4096)
            self.assertEqual(w(0, 65535, OUT, 0), 65535 if valid else 0)
            if valid:
                self.assertEqual(struct.unpack("<Q", self.mem.read(OUT, 8))[0],
                                 BASE+BLOCK+32)
            else:
                self.assertEqual(self.errors[-1], 1812)
                self.assertEqual(self.mem.read(OUT, 4096), before)
        # Even a selected early slot fails if the later count is malformed.
        self.mem = Memory()
        self.mem.map(OUT, 4096, "rw", b"!"*4096)
        bad = encoded(["first"] + [""] *15)[:-2] + b"\xff\xff"
        w = self.make_api(bad)["user32.dll", "LoadStringW"]
        self.assertEqual(w(0, 0, OUT, 32), 0)
        self.assertEqual(self.errors[-1], 1812)
        self.assertEqual(self.mem.read(OUT, 80), b"!"*80)


def guest():
    code = bytearray.fromhex("48 83 ec 28")
    def emit(hex_bytes):
        code.extend(bytes.fromhex(hex_bytes))
    def rel(hex_bytes, target):
        emit(hex_bytes)
        code.extend(struct.pack("<i", target - (0x1000 + len(code) + 4)))
    for i, cap, target, save in ((0, 4, 0x3100, 0x3130),
                                 (0, 0, 0x3110, 0x3138),
                                 (1, 4, 0x3120, 0x3140)):
        emit("31 c9 ba 03 00 00 00")
        rel("4c 8d 05", target)
        emit("41 b9")
        code.extend(struct.pack("<I", cap))
        rel("ff 15", 0x2200 + 8*i)
        rel("48 89 05", save)
    emit("48 83 c4 28 31 c0 c3")
    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2100, 0, 0, 0x22e0, 0x2200)
    data[0x6e0:0x6eb] = b"user32.dll\0"
    for i, name in enumerate(("LoadStringW", "LoadStringA")):
        rva = 0x2300+i*0x20
        struct.pack_into("<Q", data, 0x500+i*8, rva)
        struct.pack_into("<Q", data, 0x600+i*8, rva)
        raw = b"\0\0" + name.encode() + b"\0"
        at = 0x400+rva-0x2000
        data[at:at+len(raw)] = raw
    struct.pack_into("<II", data, 0x98+112+16, 0x2400, 0x80)
    for offset, key, destination in ((0,6,0x80000020), (0x20,1,0x80000040),
                                       (0x40,0,0x60)):
        struct.pack_into("<IIHHHHII", data, 0x800+offset,
                         0,0,0,0,0,1,key,destination)
    block = encoded([""]*3 + ["sample"] + [""]*12)
    struct.pack_into("<IIII", data, 0x860, BLOCK, len(block), 1200, 0)
    data[0x900:0x900+len(block)] = block
    struct.pack_into("<II", data, 0x98+112+5*8, 0x23e0, 12)
    struct.pack_into("<IIHH", data, 0x7e0, 0x3000, 12, 0xa1f0, 0)
    struct.pack_into("<Q", data, 0xbf0, IMAGE_BASE+0x1000)
    return data


class ResourceStringGuestTests(unittest.TestCase):
    def test_opt_in_and_relocated_four_backend_calls(self):
        image = parse_pe(guest())
        for name in ("LoadStringW", "LoadStringA"):
            self.assertIn(("user32.dll", name), module_service_placeholders())
        with self.assertRaisesRegex(PEExecutionError, "unresolved import"):
            create_pe_cpu(image)
        for backend in backends():
            for base in (IMAGE_BASE, BASE):
                cpu = create_pe_cpu(image, return_from_entry=True, win32_module=True,
                                    load_base=base, backend=backend)
                try:
                    cpu.run(1000)
                    self.assertEqual(cpu.memory.read(base+0x3100, 8), b"s\0a\0m\0\0\0")
                    pointer = struct.unpack("<Q", cpu.memory.read(base+0x3110, 8))[0]
                    self.assertEqual(pointer, base+BLOCK+8)
                    self.assertEqual(cpu.memory.read(pointer, 12), "sample".encode("utf-16-le"))
                    self.assertEqual(cpu.memory.read(base+0x3120, 4), b"sam\0")
                    self.assertEqual(struct.unpack("<3Q", cpu.memory.read(base+0x3130, 24)),
                                     (3,6,3))
                finally:
                    if cpu.native_runner is not None:
                        cpu.native_runner.close()
