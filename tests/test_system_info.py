"""Coherent guest-only x64 system and processor topology records."""

import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image, IMAGE_BASE
from xpider_emu import codegen
from xpider_emu.heap import GuestHeap, memory_services, memory_service_placeholders
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

OUT = 0x51000000
LENGTH = OUT+512
CURRENT = 0xffffffffffffffff
SYSTEM = "GetSystemInfo"
NATIVE = "GetNativeSystemInfo"
LOGICAL = "GetLogicalProcessorInformationEx"
ACTIVE = "GetActiveProcessorCount"
MAXIMUM = "GetMaximumProcessorCount"
AFFINITY = "GetProcessAffinityMask"
NUMBER_EX = "GetCurrentProcessorNumberEx"
NUMBER = "GetCurrentProcessorNumber"
GROUP_COUNTS = ("GetActiveProcessorGroupCount", "GetMaximumProcessorGroupCount")

# Offsets from the x64 ABI, not the implementation's layout objects.
INFO_BYTES = (struct.pack("<II", 9, 4096)
              + struct.pack("<QQQ", 0x10000, 0x7fffffffffff, 1)
              + struct.pack("<IIIHH", 1, 8664, 65536, 6, 0x0f00))
PROCESSOR_BODY = bytes(22)+b"\x01\0"+struct.pack("<Q", 1)+bytes(8)
CORE = struct.pack("<II", 0, 48)+PROCESSOR_BODY
NODE = struct.pack("<II", 1, 48)+struct.pack("<I", 0)+bytes(18)+b"\x01\0"+struct.pack("<Q", 1)+bytes(8)
PACKAGE = struct.pack("<II", 3, 48)+PROCESSOR_BODY
GROUP = struct.pack("<IIHH", 4, 80, 1, 1)+bytes(20)+b"\x01\x01"+bytes(38)+struct.pack("<Q", 1)
ALL = CORE+NODE+PACKAGE+GROUP
RELATIONS = {0: CORE, 1: NODE, 3: PACKAGE, 4: GROUP, 0xffff: ALL}


class SystemInfoTests(unittest.TestCase):
    def setUp(self):
        self.mem = Memory()
        self.mem.map(OUT, 1024, "rw", b"!"*1024)
        self.errors = [42]
        self.heap = GuestHeap(self.mem)
        self.api = memory_services(self.heap, set_last_error=self.errors.append)

    def call(self, name, *args):
        return self.api["kernel32.dll", name](*args)

    def set_capacity(self, n, pointer=LENGTH):
        self.mem.write(pointer, struct.pack("<I", n))

    def length(self, pointer=LENGTH):
        return int.from_bytes(self.mem.read(pointer, 4), "little")

    def test_exact_system_info_and_memory_arena_coherence(self):
        for name in (SYSTEM, NATIVE):
            before = self.mem.read(OUT, 1024)
            self.assertEqual(self.call(name, OUT+1), 0)
            self.assertEqual(self.mem.read(OUT, 1024), before[:1]+INFO_BYTES+before[49:])
            self.assertEqual(self.errors, [42])

        self.mem.map(0x71100000, 16, "r")
        self.mem.map(0x71101000, 48, "rw")
        for pointer in (0, True, OUT+1024-47, 0x71100000, (1<<64)-47):
            before = self.mem.read(OUT, 1024)
            self.assertEqual(self.call(SYSTEM, pointer), 0)
            self.assertEqual(self.errors[-1], 87)
            self.assertEqual(self.mem.read(OUT, 1024), before)
        self.assertEqual(self.call(NATIVE, 0x71101000), 0)
        self.assertEqual(self.mem.read(0x71101000, 48), INFO_BYTES)

        # The reported minimum/maximum describes the synthetic application
        # interval, not allocated pages. Actual heap query/rounding agrees
        # with the page size and reservation granularity.
        ptr = self.call("VirtualAlloc", 0, 4097, 0x3000, 4)
        self.assertNotEqual(ptr, 0)
        self.assertEqual(ptr % 65536, 0)
        self.assertEqual(self.call("VirtualQuery", ptr+4096+1, OUT, 48), 48)
        base, allocation, _, region_size, state, protection, kind = struct.unpack(
            "<QQI4xQIII4x", self.mem.read(OUT, 48))
        self.assertEqual((base, allocation, region_size, state, protection, kind),
                         (ptr+4096, ptr, 65536-4096, 0x1000, 4, 0x20000))
        self.assertEqual(self.call("VirtualFree", ptr, 0, 0x8000), 1)

    def test_group_counts_and_current_processor_are_fixed(self):
        for name in (ACTIVE, MAXIMUM):
            for group in (0, 0xffff, (0xbeef<<16), (0xabcd<<32)|0xffff):
                self.assertEqual(self.call(name, group), 1)
            for group in (1, 2, 0xfffe, 0x10001, 1<<64, True, -1):
                self.assertEqual(self.call(name, group), 0)
                self.assertEqual(self.errors[-1], 87)
        prior = self.errors[:]
        for name in GROUP_COUNTS:
            self.assertEqual(self.call(name), 1)
        self.assertEqual(self.call(NUMBER), 0)
        self.assertEqual(self.call(NUMBER_EX, OUT+1020), 0)
        self.assertEqual(self.mem.read(OUT, 1024), b"!"*1020+bytes(4))
        self.assertEqual(self.errors, prior)
        self.assertEqual(self.call(NUMBER_EX, OUT+1021), 0)
        self.assertEqual(self.errors[-1], 87)
        self.assertEqual(self.mem.read(OUT, 1024), b"!"*1020+bytes(4))

    def test_affinity_requires_current_pseudo_handle_and_two_checked_outputs(self):
        self.assertEqual(self.call(AFFINITY, CURRENT, OUT+1, OUT+9), 1)
        self.assertEqual(self.mem.read(OUT, 18), b"!"+struct.pack("<QQ", 1, 1)+b"!")
        self.assertEqual(self.errors, [42])
        before = self.mem.read(OUT, 1024)
        for handle in (0, 1, 0x10000, CURRENT-1, 0xffffffff):
            self.assertEqual(self.call(AFFINITY, handle, OUT, OUT+8), 0)
            self.assertEqual(self.errors[-1], 6)
        self.mem.map(0x71100000, 8, "r")
        for a, b in ((OUT, OUT+1), (OUT, OUT), (0, OUT+8), (OUT, 0),
                     (OUT+1017, OUT), (OUT, 0x71100000), (0x71100000, OUT),
                     ((1<<64)-7, OUT)):
            self.assertEqual(self.call(AFFINITY, CURRENT, a, b), 0)
            self.assertEqual(self.errors[-1], 87)
            self.assertEqual(self.mem.read(OUT, 1024), before)
        self.assertEqual(self.call(AFFINITY, CURRENT, OUT+1008, OUT+1016), 1)
        self.assertEqual(self.mem.read(OUT+1008, 16), struct.pack("<QQ", 1, 1))

    def test_each_relationship_size_query_exact_layout_and_suffix(self):
        for kind, record in RELATIONS.items():
            size = len(record)
            for capacity in (0, 1, size-1):
                self.set_capacity(capacity)
                old = self.mem.read(OUT, 512)
                self.assertEqual(self.call(LOGICAL, kind, 0 if not capacity else OUT+3, LENGTH), 0)
                self.assertEqual(self.length(), size)
                self.assertEqual(self.errors[-1], 122)
                self.assertEqual(self.mem.read(OUT, 512), old)
            for capacity in (size, size+5, 0xffffffff):
                self.set_capacity(capacity)
                old = self.mem.read(OUT, 512)
                previous = self.errors[:]
                self.assertEqual(self.call(LOGICAL, (0xabcd<<32)|kind, OUT+3, LENGTH), 1)
                self.assertEqual(self.length(), size)
                self.assertEqual(self.mem.read(OUT, 512), old[:3]+record+old[3+size:])
                self.assertEqual(self.errors, previous)
        # Walk the variable-length results using only the record header.
        offset, kinds = 0, []
        while offset < len(ALL):
            kind, size = struct.unpack_from("<II", self.mem.read(OUT+3, len(ALL)), offset)
            kinds.append((kind, size))
            offset += size
        self.assertEqual(kinds, [(0,48),(1,48),(3,48),(4,80)])
        self.assertEqual(offset, 224)

    def test_invalid_length_or_output_cannot_commit_partial_topology(self):
        self.mem.map(0x71000000, 4, "r", struct.pack("<I", len(ALL)))
        self.mem.map(0x71001000, 4, "w", struct.pack("<I", len(ALL)))
        self.mem.map(0x71002000, len(ALL), "r")
        for kind in (2, 5, 6, 7, 8, 0xffffffff, -1, True):
            self.set_capacity(len(ALL))
            before = self.mem.read(OUT, 1024)
            self.assertEqual(self.call(LOGICAL, kind, OUT, LENGTH), 0)
            self.assertEqual(self.errors[-1], 87)
            self.assertEqual(self.mem.read(OUT, 1024), before)
        for output, length in ((OUT, 0), (OUT, 0x71000000), (OUT, 0x71001000),
                               (OUT, OUT+1021), (0, LENGTH), (LENGTH-1, LENGTH),
                               (OUT+1024-len(ALL)+1, LENGTH), (0x71002000, LENGTH),
                               ((1<<64)-len(ALL)+1, LENGTH)):
            self.set_capacity(len(ALL))
            before = self.mem.read(OUT, 1024)
            self.assertEqual(self.call(LOGICAL, 0xffff, output, length), 0)
            self.assertEqual(self.errors[-1], 87)
            self.assertEqual(self.mem.read(OUT, 1024), before)
        # A short overlapping range also cannot overwrite the length field.
        self.set_capacity(4)
        before = self.mem.read(OUT, 1024)
        self.assertEqual(self.call(LOGICAL, 0xffff, LENGTH-2, LENGTH), 0)
        self.assertEqual(self.errors[-1], 87)
        self.assertEqual(self.mem.read(OUT, 1024), before)
        # Adjacent spans and an exact end-of-address-space record are legal.
        high = (1<<64)-len(ALL)
        self.mem.map(high, len(ALL), "rw")
        self.set_capacity(0xffffffff)
        self.assertEqual(self.call(LOGICAL, 0xffff, high, LENGTH), 1)
        self.assertEqual(self.mem.read(high, len(ALL)), ALL)
        self.set_capacity(len(ALL))
        self.assertEqual(self.call(LOGICAL, 0xffff, LENGTH-len(ALL), LENGTH), 1)
        self.assertEqual(self.mem.read(LENGTH-len(ALL), len(ALL)), ALL)
        self.assertEqual(self.length(), len(ALL))

    def test_topology_independent_of_guest_mapping_and_placeholder_registry(self):
        names = (SYSTEM, NATIVE, ACTIVE, MAXIMUM, *GROUP_COUNTS, NUMBER,
                 NUMBER_EX, AFFINITY, LOGICAL)
        placeholders = memory_service_placeholders()
        for name in names:
            self.assertIn(("kernel32.dll", name), placeholders)
            self.assertIn(("kernel32.dll", name), self.api)
        other = Memory()
        other.map(OUT, 1024, "rw")
        other.map(0x7ff000000000, 1024, "rw")
        other_api = memory_services(GuestHeap(other))
        self.call(SYSTEM, OUT)
        other_api["kernel32.dll", SYSTEM](OUT)
        self.assertEqual(self.mem.read(OUT, 48), other.read(OUT, 48))
        other.write(LENGTH, struct.pack("<I", len(ALL)))
        self.assertEqual(other_api["kernel32.dll", LOGICAL](0xffff, OUT, LENGTH), 1)
        self.assertEqual(other.read(OUT, len(ALL)), ALL)


def guest_image():
    names = (SYSTEM, NATIVE, ACTIVE, LOGICAL, "GetLastError", AFFINITY, NUMBER_EX, MAXIMUM, NUMBER)
    iat = {name: 0x20d0+i*8 for i, name in enumerate(names)}
    code = bytearray()

    def emit(s): code.extend(bytes.fromhex(s))

    def imm(s, value):
        emit(s)
        code.extend(struct.pack("<Q", value))

    def rel(s, target):
        emit(s)
        code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))

    def call(name): rel("ff 15", iat[name])

    def status(offset): rel("89 05", 0x3000+offset)

    emit("48 83 ec 28 b8 01 00 00 00 31 c9 0f a2")
    status(0); rel("89 1d", 0x3004)       # CPUID signature, logical count
    imm("48 b9", OUT); call(SYSTEM)
    imm("48 b9", OUT+64); call(NATIVE)
    imm("48 b9", 0xa12345670000ffff); call(ACTIVE); status(8)
    # First query reports the needed size with ERROR_INSUFFICIENT_BUFFER.
    imm("48 b9", 0x123400000000ffff); emit("31 d2"); imm("49 b8", LENGTH)
    call(LOGICAL); status(12); call("GetLastError"); status(16)
    imm("48 b9", 0x123400000000ffff); imm("48 ba", OUT+128); imm("49 b8", LENGTH)
    call(LOGICAL); status(20); call("GetLastError"); status(24)
    imm("48 b9", CURRENT); imm("48 ba", OUT+544); imm("49 b8", OUT+552)
    call(AFFINITY); status(28)
    imm("48 b9", OUT+576); call(NUMBER_EX)
    imm("48 b9", 0x8765000000000001); call(MAXIMUM); status(32)
    call("GetLastError"); status(36)
    call(NUMBER); status(40)
    emit("48 83 c4 28 31 c0 c3")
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
    return parse_pe(data)


class SystemInfoGuestTests(unittest.TestCase):
    def test_guest_cpuid_and_win64_topology_all_engines(self):
        image = guest_image()
        with self.assertRaisesRegex(PEExecutionError, "unresolved import"):
            create_pe_cpu(image, win32_threads=True)
        for backend in ("interpreter", "jit", "native", "block"):
            if backend == "native" and load_library() is None: continue
            if backend == "block" and not codegen.available(): continue
            with self.subTest(backend=backend):
                cpu = create_pe_cpu(image, return_from_entry=True, backend=backend,
                                    win32_memory=True, win32_threads=True)
                try:
                    cpu.memory.map(OUT, 1024, "rw", b"!"*1024)
                    cpu.memory.write(LENGTH, bytes(4))
                    cpu.run(1000)
                    self.assertEqual(cpu.memory.read(OUT, 64), INFO_BYTES+b"!"*16)
                    self.assertEqual(cpu.memory.read(OUT+64, 64), INFO_BYTES+b"!"*16)
                    self.assertEqual(cpu.memory.read(OUT+128, len(ALL)), ALL)
                    self.assertEqual(cpu.memory.read(OUT+128+len(ALL), 512-128-len(ALL)),
                                     b"!"*(512-128-len(ALL)))
                    self.assertEqual(cpu.memory.read(LENGTH, 4), struct.pack("<I", len(ALL)))
                    self.assertEqual(cpu.memory.read(OUT+544, 16), struct.pack("<QQ", 1, 1))
                    self.assertEqual(cpu.memory.read(OUT+576, 4), bytes(4))
                    results = struct.unpack("<11I", cpu.memory.read(IMAGE_BASE+0x3000, 44))
                    self.assertEqual(results, (0x6f0,0x10800,1,0,122,1,122,1,0,87,0))
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()
