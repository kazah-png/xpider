"""The immutable virtual file's one unnamed data stream and no compression."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_vfs import IMAGE_BASE
from tests.test_vfs_information import guest
from xpider_emu import codegen
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.vfs import INVALID_HANDLE, VirtualFiles, file_services

OUT = 0x2000
STREAM = 7
COMPRESSION = 8
API = ("kernel32.dll", "GetFileInformationByHandleEx")


def expected_stream(size):
    return (bytes(4) + (14).to_bytes(4, "little")
            + size.to_bytes(8, "little") * 2
            + "::$DATA".encode("utf-16-le"))


def expected_compression(size):
    return size.to_bytes(8, "little") + bytes(8)


class StreamInformationTests(unittest.TestCase):
    def setUp(self):
        self.mem = Memory()
        self.mem.map(OUT, 104, "rw", b"!" * 104)
        self.mem.map(0x3000, 64, "r", b"?" * 64)
        self.table = VirtualFiles({"f": b"data", "empty": b""})
        self.errors = [123]
        self.call = file_services(self.table, self.mem,
                                  set_last_error=self.errors.append)[API]
        self.h = self.table.open("f")

    def test_seeded_extents_and_metadata_only_reopens(self):
        rng = random.Random(305)
        sizes = [0, 1, 2, 255, 256, 4095, 4096, 65535]
        sizes += [rng.randrange(65536) for _ in range(24)]
        for tree in (False, True):
            names = [f"d/f{i:02}" for i in range(len(sizes))]
            table = VirtualFiles({n: bytes(k) for n, k in zip(names, sizes)}, tree=tree)
            call = file_services(table, self.mem, set_last_error=self.errors.append)[API]
            for name, size in zip(names, sizes):
                for readable in (False, True):
                    h = table.open(name.upper(), readable=readable)
                    self.assertNotEqual(h, INVALID_HANDLE)
                    if readable:
                        table.seek(h, size + 123, allow_past_end=True)
                    for cls, record in ((STREAM, expected_stream(size)),
                                        (COMPRESSION, expected_compression(size))):
                        for cap in (len(record), len(record) + 1, 0xffffffff):
                            self.mem.write(OUT, b"!" * 104)
                            self.assertEqual(call(h, cls | 1 << 32, OUT + 8,
                                                  cap | 1 << 32), 1)
                            self.assertEqual(self.mem.read(OUT, 104),
                                             b"!" * 8 + record + b"!" * (96 - len(record)))
                    if readable:
                        self.assertEqual(table.seek(h, 0, 1, allow_past_end=True), size + 123)
                    table.close(h)
        self.assertEqual(self.errors, [123])

    def test_every_short_capacity_and_invalid_span_is_nonpublishing(self):
        for cls, length, short_error in ((STREAM, 38, 122), (COMPRESSION, 16, 87)):
            for cap in range(length):
                self.assertEqual(self.call(self.h, cls, OUT, cap), 0)
                self.assertEqual(self.errors[-1], short_error)
            for ptr in (0, 0x3000, 0x4000, OUT + 96, 0xfffffffffffffff8):
                self.assertEqual(self.call(self.h, cls, ptr, length), 0)
                self.assertEqual(self.errors[-1], 87)
            self.assertEqual(self.mem.read(OUT, 104), b"!" * 104)
            self.assertEqual(self.mem.read(0x3000, 64), b"?" * 64)
        for offset in range(1, 8):
            self.assertEqual(self.call(self.h, STREAM, OUT + offset, 38), 0)
            self.assertEqual(self.errors[-1], 87)
        self.assertEqual(self.mem.read(OUT, 104), b"!" * 104)

    def test_exact_record_not_declared_capacity_and_write_only_mapping(self):
        for cls, record in ((STREAM, expected_stream(4)), (COMPRESSION, expected_compression(4))):
            addr = 0x4000 + cls * 0x100
            self.mem.map(addr, len(record), "w")
            self.assertEqual(self.call(self.h, cls, addr, 0xffffffff), 1)
            # Read back only after changing permissions is not necessary:
            # use a separate exact rw mapping to check the published bytes.
            addr += 0x80
            self.mem.map(addr, len(record), "rw")
            self.assertEqual(self.call(self.h, cls, addr, len(record)), 1)
            self.assertEqual(self.mem.read(addr, len(record)), record)
        self.assertEqual(self.errors, [123])

    def test_directory_has_no_stream_and_zero_compression_extent(self):
        table = VirtualFiles({"d/f": b"data"}, tree=True)
        call = file_services(table, self.mem, set_last_error=self.errors.append)[API]
        for name in (".", "d"):
            for attrs, listing in ((False, False), (True, False), (False, True), (True, True)):
                h, error = table.open_directory(name, read_attributes=attrs, list_directory=listing)
                self.assertEqual(error, 0)
                self.mem.write(OUT, b"!" * 104)
                self.assertEqual(call(h, STREAM, OUT, 104), 0)
                self.assertEqual(self.errors[-1], 18)
                self.assertEqual(self.mem.read(OUT, 104), b"!" * 104)
                self.assertEqual(call(h, COMPRESSION, OUT, 16), 1)
                self.assertEqual(self.mem.read(OUT, 104), bytes(16) + b"!" * 88)
                self.assertEqual(self.errors[-1], 18)
                table.close(h)

    def test_nonfile_and_closed_handles(self):
        search, _ = self.table.find_first("*")
        mapping, error = self.table.create_mapping(self.h, 0)
        self.assertEqual(error, 0)
        self.table.close(self.h)
        for h in (0, INVALID_HANDLE, search, mapping, self.h):
            for cls in (STREAM, COMPRESSION):
                self.assertEqual(self.call(h, cls, OUT, 104), 0)
                self.assertEqual(self.errors[-1], 6)
        self.assertEqual(self.mem.read(OUT, 104), b"!" * 104)

    def test_authored_guest_queries_metadata_only_handle(self):
        image = parse_pe(guest(streams=True))
        for backend in ("interpreter", "jit", "native", "block"):
            if backend == "native" and load_library() is None:
                continue
            if backend == "block" and not codegen.available():
                continue
            with self.subTest(backend=backend):
                cpu = create_pe_cpu(image, return_from_entry=True, backend=backend,
                                    files={"asset": b"data"})
                try:
                    cpu.memory.write(IMAGE_BASE + 0x3000, b"!" * 0x180)
                    cpu.run(1000)
                    self.assertEqual(cpu.memory.read(IMAGE_BASE + 0x30e0, 48),
                                     expected_stream(4) + b"!" * 10)
                    self.assertEqual(cpu.memory.read(IMAGE_BASE + 0x3110, 32),
                                     expected_compression(4) + b"!" * 16)
                    self.assertEqual(cpu.memory.read(IMAGE_BASE + 0x3130, 48), b"!" * 48)
                    self.assertEqual(struct.unpack("<3I", cpu.memory.read(IMAGE_BASE + 0x319c, 12)),
                                     (1, 1, 0))
                finally:
                    if cpu.native_runner is not None:
                        cpu.native_runner.close()
