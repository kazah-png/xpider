"""Win64 legacy split-DWORD file seek and size call boundaries."""

import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from tests.test_vfs import IMAGE_BASE, PATH_RVA, BUFFER_RVA, READ_PTR_RVA
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.vfs import INVALID_HANDLE, MAX_FILE_POSITION, VirtualFiles, file_services


FAIL = 0xFFFFFFFF


class LegacySeekTests(unittest.TestCase):
    def setUp(self):
        self.memory = Memory()
        self.memory.map(0x1000, 9, "rw", b"!" * 9)
        self.memory.map(0x2000, 4, "r", bytes(4))
        self.memory.map(0x3000, 4, "w")
        self.table = VirtualFiles({"a": b"abcdef"})
        self.handle = self.table.open("a")
        services = file_services(self.table, self.memory)
        self.seek = services[("kernel32.dll", "SetFilePointer")]
        self.size = services[("kernel32.dll", "GetFileSize")]

    def position(self):
        return self.table.seek(self.handle, 0, 1, allow_past_end=True)

    def set_high(self, high):
        self.memory.write(0x1000, struct.pack("<I", high & FAIL))

    def test_signed_low_word_and_null_high_limit(self):
        h = self.handle
        self.assertEqual(self.seek(h, 0xDEADBEEFFFFFFFFE, 0, 0xCAFE00000002), 4)
        self.assertEqual(self.table.read(h, 2), b"ef")
        self.assertEqual(self.seek(h, FAIL - 2, 0, 1), 3)
        self.assertEqual(self.seek(h, 0x80000000, 0, 1), FAIL)
        self.assertEqual(self.position(), 3)
        self.assertEqual(self.seek(h, 0x7FFFFFFF, 0, 0), 0x7FFFFFFF)
        self.assertEqual(self.seek(h, 0x7FFFFFFF, 0, 1), 0xFFFFFFFE)
        self.assertEqual(self.seek(h, 1, 0, 1), FAIL)  # valid low DWORD
        self.assertEqual(self.position(), FAIL)
        self.assertEqual(self.seek(h, 1, 0, 1), FAIL)  # would overflow DWORD
        self.assertEqual(self.position(), FAIL)
        self.assertEqual(self.table.read(h, 1), b"")
        self.assertEqual(self.table.size(h), 6)

    def test_signed_split_distance_and_high_result(self):
        h = self.handle
        for high, low, method, expected in (
                (1, 0xFFFFFFFF, 0, 0x1FFFFFFFF),
                (0, 1, 1, 0x200000000),
                (-1, 0xFFFFFFFD, 1, 0x1FFFFFFFD),
                (-1, 0xFFFFFFFB, 2, 1),
                (0x7FFFFFFF, 0xFFFFFFFF, 0, MAX_FILE_POSITION)):
            self.set_high(high)
            self.assertEqual(self.seek(h, low, 0x1000, method), expected & FAIL)
            self.assertEqual(self.memory.read(0x1000, 9),
                             struct.pack("<I", expected >> 32) + b"!" * 5)
            self.assertEqual(self.position(), expected)
        self.set_high(0)
        self.assertEqual(self.seek(h, 1, 0x1000, 1), FAIL)
        self.assertEqual(self.position(), MAX_FILE_POSITION)
        self.assertEqual(self.memory.read(0x1000, 4), bytes(4))
        self.set_high(0x80000000)
        self.assertEqual(self.seek(h, 0, 0x1000, 1), FAIL)
        self.assertEqual(self.position(), MAX_FILE_POSITION)
        self.assertEqual(self.memory.read(0x1000, 4), b"\x00\x00\x00\x80")
        self.assertEqual(self.seek(h, 0, 0, 1), FAIL)
        self.assertEqual(self.position(), MAX_FILE_POSITION)
        # Reposition inside actual data and read from original immutable asset.
        self.set_high(-1)
        self.assertEqual(self.seek(h, FAIL, 0x1000, 2), 5)
        self.assertEqual(self.table.read(h, 1), b"f")

    def test_bad_optional_pointer_and_failed_seek_are_atomic(self):
        h = self.handle
        self.table.seek(h, 2)
        self.set_high(1)
        saved = self.memory.read(0x1000, 9)
        for pointer in (0x1006, 0x2000, 0x3000, 0x4000):
            self.assertEqual(self.seek(h, 1, pointer, 0), FAIL)
            self.assertEqual(self.position(), 2)
            self.assertEqual(self.memory.read(0x1000, 9), saved)
        self.assertEqual(self.seek(h, 1, 0x1000, 3), FAIL)
        self.assertEqual(self.seek(INVALID_HANDLE, 1, 0x1000, 0), FAIL)
        self.assertEqual(self.seek(self.table.open("a", readable=False), 1, 0x1000, 0), FAIL)
        self.assertEqual(self.memory.read(0x1000, 9), saved)
        self.assertEqual(self.position(), 2)

    def test_legacy_size_checks_the_optional_output(self):
        h = self.handle
        self.table.seek(h, 2)
        for pointer in (0x1006, 0x2000, 0x4000):
            self.assertEqual(self.size(h, pointer), FAIL)
        self.assertEqual(self.memory.read(0x1000, 9), b"!" * 9)
        self.assertEqual(self.size(INVALID_HANDLE, 0x1000), FAIL)
        self.assertEqual(self.size(h, 0x1000), 6)
        self.assertEqual(self.memory.read(0x1000, 9), bytes(4) + b"!" * 5)
        self.assertEqual(self.size(h, 0), 6)
        self.assertEqual(self.position(), 2)


def make_seek_pe():
    """Guest seeks +4GiB+2 then -3 from EOF, then reads a mapped asset."""
    names = ("CreateFileW", "SetFilePointer", "ReadFile")
    iat = {name: 0x20B0 + i * 8 for i, name in enumerate(names)}
    high_rva = 0x3038
    code = bytearray()

    def emit(hexstr):
        code.extend(bytes.fromhex(hexstr))

    def imm(prefix, value):
        emit(prefix)
        code.extend(struct.pack("<Q", value))

    def call(name):
        emit("ff 15")
        code.extend(struct.pack("<i", iat[name] - (0x1000 + len(code) + 4)))

    emit("48 83 ec 38")
    imm("48 b9", IMAGE_BASE + PATH_RVA)
    emit("ba 00 00 00 80 45 31 c0 45 31 c9")
    emit("48 c7 44 24 20 03 00 00 00 48 c7 44 24 28 00 00 00 00 48 c7 44 24 30 00 00 00 00")
    call("CreateFileW")
    emit("48 89 c3")
    imm("49 b8", IMAGE_BASE + high_rva)
    emit("41 c7 00 01 00 00 00 48 89 d9 ba 02 00 00 00 45 31 c9")
    call("SetFilePointer")
    emit("89 c6")                               # esi = first low DWORD
    imm("49 b8", IMAGE_BASE + high_rva)
    emit("41 8b 38")                            # edi = first high DWORD
    emit("41 c7 00 ff ff ff ff 48 89 d9 ba fd ff ff ff 41 b9 02 00 00 00")
    call("SetFilePointer")
    emit("41 89 c4")                            # r12d = second low DWORD
    emit("48 89 d9")
    imm("48 ba", IMAGE_BASE + BUFFER_RVA)
    emit("41 b8 03 00 00 00")
    imm("49 b9", IMAGE_BASE + READ_PTR_RVA)
    emit("48 c7 44 24 20 00 00 00 00")
    call("ReadFile")
    emit("f4")
    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x20E0, 0x20B0)
    for i, name in enumerate(names):
        rva = 0x2100 + i * 0x20
        struct.pack_into("<Q", data, 0x480 + i * 8, rva)
        struct.pack_into("<Q", data, 0x4B0 + i * 8, rva)
        offset = 0x400 + rva - 0x2000 + 2
        encoded = name.encode("ascii") + b"\0"
        data[offset:offset + len(encoded)] = encoded
    data[0x4E0:0x4ED] = b"kernel32.dll\0"
    path = "data.txt".encode("utf-16-le") + bytes(2)
    data[0x600:0x600 + len(path)] = path
    return data


class LegacySeekGuestTests(unittest.TestCase):
    def test_guest_observes_high_result_and_signed_end_seek(self):
        cpu = create_pe_cpu(parse_pe(make_seek_pe()), return_from_entry=True,
                            files={"data.txt": b"abcdef"})
        cpu.run(max_steps=200)
        self.assertEqual((cpu.regs["rsi"], cpu.regs["rdi"], cpu.regs["r12"]), (2, 1, 3))
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual(cpu.memory.read(IMAGE_BASE + 0x3038, 4), bytes(4))
        self.assertEqual(cpu.memory.read(IMAGE_BASE + BUFFER_RVA, 3), b"def")
        self.assertEqual(cpu.memory.read(IMAGE_BASE + READ_PTR_RVA, 4), b"\x03\0\0\0")
