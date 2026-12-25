"""Non-executable whole-allocation data protections and native mirror refresh."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_heap_query import record, PAGE, OUT
from xpider_emu import codegen
from xpider_emu.cpu import StepLimitExceeded
from xpider_emu.heap import HEAP_BASE, GRANULARITY, GuestHeap, memory_services
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu

RO, RW = 2, 4
RESERVE, COMMIT, DECOMMIT, RELEASE = 0x2000, 0x1000, 0x4000, 0x8000


def protected_record(page, base, remaining, current):
    data = bytearray(record(page, base, remaining))
    struct.pack_into("<I", data, 36, current)
    return bytes(data)


def backends():
    for backend in ("interpreter", "jit", "native", "block"):
        if backend == "native" and load_library() is None:
            continue
        if backend == "block" and not codegen.available():
            continue
        yield backend


class HeapProtectTests(unittest.TestCase):
    def setUp(self):
        self.mem = Memory()
        self.mem.map(OUT, 64, "rw", b"!"*64)
        self.heap = GuestHeap(self.mem)
        self.errors = [42]
        callbacks = memory_services(self.heap, set_last_error=self.errors.append)
        self.protect = callbacks[("kernel32.dll", "VirtualProtect")]
        self.alloc = callbacks[("kernel32.dll", "VirtualAlloc")]
        self.free = callbacks[("kernel32.dll", "VirtualFree")]

    def test_whole_data_region_retains_bytes_and_allocation_protection(self):
        base = self.alloc(0, GRANULARITY+1, RESERVE|COMMIT, RW)
        extent = 2*GRANULARITY
        self.mem.write(base+PAGE-1, b"cross-page")
        mapped = self.mem.mapped_size
        rev = self.mem.mapping_revision
        self.assertEqual(self.protect(base, extent, (1<<32)|RO, OUT), 1)
        self.assertEqual(self.mem.read(OUT, 64), struct.pack("<I", RW)+b"!"*60)
        self.assertEqual(self.mem.mapping_revision, rev+1)
        self.assertEqual(self.mem.mapped_size, mapped)
        for offset in (0, PAGE-1, PAGE, GRANULARITY, extent-1):
            page = base + offset//PAGE*PAGE
            self.assertEqual(self.heap.query(base+offset),
                             protected_record(page, base, base+extent-page, RO))
            with self.assertRaises(MemoryFault):
                self.mem.write(base+offset, b"x")
            with self.assertRaises(MemoryFault):
                self.mem.read(base+offset, 1, execute=True)
        self.assertEqual(self.mem.read(base+PAGE-1, 10), b"cross-page")
        self.assertEqual(self.protect(base, extent, RO, OUT), 1)
        self.assertEqual(self.mem.mapping_revision, rev+1)
        self.assertEqual(self.mem.read(OUT, 4), struct.pack("<I", RO))
        self.assertEqual(self.alloc(base, extent, COMMIT, RW), base)
        self.assertEqual(self.mem.permissions_at(base), "r")
        self.assertEqual(self.protect(base, extent, RW, OUT), 1)
        self.assertEqual(self.mem.read(OUT, 4), struct.pack("<I", RO))
        self.mem.write(base+PAGE-1, b"new")
        self.assertEqual(self.mem.read(base+PAGE-1, 10), b"newss-page")
        self.assertEqual(self.protect(base, extent, RO, OUT), 1)
        self.assertEqual(self.free(base, 0, DECOMMIT), 1)
        self.assertEqual(self.alloc(base, extent, COMMIT, RW), base)
        self.assertEqual(self.mem.permissions_at(base), "rw")
        self.assertEqual(self.mem.read(base, extent), bytes(extent))
        self.assertEqual(self.free(base, 0, RELEASE), 1)
        self.assertEqual(self.errors, [42])

    def test_seeded_whole_region_transitions_and_page_queries(self):
        rng = random.Random(0x50724F)
        ledger = {}
        for i in range(12):
            extent = (i%3+1)*GRANULARITY
            base = self.alloc(0, extent, RESERVE|COMMIT, RW)
            content = struct.pack("<I", i+1)
            self.mem.write(base, content)
            ledger[base] = (extent, RW, content)
        for step in range(768):
            base = rng.choice(list(ledger))
            extent, prior, content = ledger[base]
            target = rng.choice((RO, RW))
            rev = self.mem.mapping_revision
            self.assertEqual(self.protect(base, extent, target, OUT), 1)
            self.assertEqual(self.mem.read(OUT, 4), struct.pack("<I", prior))
            self.assertEqual(self.mem.mapping_revision, rev + int(prior != target))
            self.assertEqual(self.mem.read(base, 4), content)
            if target == RW:
                content = struct.pack("<I", step+100)
                self.mem.write(base, content)
            else:
                with self.assertRaises(MemoryFault):
                    self.mem.write(base, b"bad!")
            ledger[base] = (extent, target, content)
            for _ in range(8):
                selected = rng.choice(list(ledger))
                width, protect, expected = ledger[selected]
                offset = rng.randrange(width)
                page = selected+offset//PAGE*PAGE
                self.assertEqual(self.heap.query(selected+offset),
                                 protected_record(page, selected, selected+width-page, protect))
                self.assertEqual(self.mem.read(selected, 4), expected)
        self.assertEqual(self.errors, [42])

    def test_invalid_span_flags_output_and_foreign_mapping_preserve_state(self):
        base = self.alloc(0, GRANULARITY, RESERVE|COMMIT, RW)
        reserved = self.alloc(0, GRANULARITY, RESERVE, RW)
        self.mem.write(base, b"owned")
        self.mem.map(OUT+128, 4, "r", b"safe")
        self.mem.map(OUT+256, 3, "rw", b"!!!")
        self.mem.map((1<<64)-4, 4, "rw", b"last")
        self.assertEqual(self.protect(base, GRANULARITY, RO, (1<<64)-4), 1)
        self.assertEqual(self.mem.read((1<<64)-4, 4), struct.pack("<I", RW))
        self.assertEqual(self.protect(base, GRANULARITY, RW, OUT), 1)
        self.mem.write(OUT, b"!"*64)
        old = self.heap.query(base)
        rev = self.mem.mapping_revision
        for args in (
                (base, 0, RO, OUT), (base, PAGE, RO, OUT),
                (base+1, GRANULARITY, RO, OUT), (base, 2*GRANULARITY, RO, OUT),
                (base, 1<<64, RO, OUT), (reserved, GRANULARITY, RO, OUT),
                (base, GRANULARITY, 1, OUT), (base, GRANULARITY, 0x20, OUT),
                (base, GRANULARITY, 0x40, OUT), (base, GRANULARITY, 0x104, OUT),
                (base, GRANULARITY, True, OUT), (base, GRANULARITY, 1<<64|RO, OUT),
                (base, GRANULARITY, RO, 0), (base, GRANULARITY, RO, OUT+128),
                (base, GRANULARITY, RO, OUT+256), (base, GRANULARITY, RO, (1<<64)-3),
                (base, GRANULARITY, RO, base), (base, GRANULARITY, RO, base+GRANULARITY-4)):
            self.assertEqual(self.protect(*args), 0, args)
            self.assertEqual(self.errors[-1], 87)
            self.assertEqual(self.heap.query(base), old)
            self.assertEqual(self.mem.mapping_revision, rev)
            self.assertEqual(self.mem.read(base, 5), b"owned")
            self.assertEqual(self.mem.read(OUT, 64), b"!"*64)
        self.mem.unmap(base, GRANULARITY)
        self.mem.map(base, GRANULARITY, "rw", b"foreign")
        rev = self.mem.mapping_revision
        self.assertEqual(self.protect(base, GRANULARITY, RO, OUT), 0)
        self.assertEqual(self.mem.mapping_revision, rev)
        self.assertEqual(self.mem.permissions_at(base), "rw")
        self.assertEqual(self.mem.read(base, 7), b"foreign")
        self.assertEqual(self.mem.read(OUT, 64), b"!"*64)

    def test_mapping_revision_and_token_identity(self):
        mem = Memory()
        token = mem.map(0x1000, 16, "rw", b"owned")
        rev = mem.mapping_revision
        mem.write(0x1005, b"!")
        self.assertEqual(mem.mapping_revision, rev)
        for args in ((0x1000, 15, "r", token), (0x1000, 16, "r", object()),
                     (0x1000, 16, "rx", token), (0x1000, 16, "", token)):
            with self.assertRaises(ValueError):
                mem.protect_data(*args[:3], token=args[3])
            self.assertEqual(mem.mapping_revision, rev)
        self.assertEqual(mem.protect_data(0x1000, 16, "r", token=token), "rw")
        self.assertEqual(mem.mapping_revision, rev+1)
        self.assertTrue(mem.owns_mapping(0x1000, 16, token))
        self.assertEqual(mem.read(0x1000, 6), b"owned!")
        mem.unmap(0x1000, 16, token=token)
        replacement = mem.map(0x1000, 16, "rx", b"code")
        self.assertEqual(mem.mapping_revision, rev+3)
        with self.assertRaises(ValueError):
            mem.protect_data(0x1000, 16, "rw", token=replacement)
        self.assertEqual(mem.permissions_at(0x1000), "rx")


def image_with_calls(fault=False):
    names = ("VirtualAlloc", "VirtualProtect", "VirtualQuery", "VirtualFree")
    iat = {name: 0x20d0+i*8 for i, name in enumerate(names)}
    code = bytearray()
    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s, target):
        emit(s)
        code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))
    def call(name): rel("ff 15", iat[name])
    def protect(flag, out, result):
        emit("48 89 d9 ba 00 00 01 00 41 b8")
        code.extend(struct.pack("<I", flag))
        rel("4c 8d 0d", out)
        call("VirtualProtect")
        rel("89 05", result)
    def query(out):
        emit("48 89 d9")
        rel("48 8d 15", out)
        emit("41 b8 30 00 00 00")
        call("VirtualQuery")
    emit("48 83 ec 28 31 c9 ba 00 00 01 00 41 b8 00 30 00 00 41 b9 04 00 00 00")
    call("VirtualAlloc")
    emit("48 89 c3 c7 03 78 56 34 12")
    protect(RO, 0x3100, 0x3108)
    query(0x3000)
    emit("8b 03"); rel("89 05", 0x3110)
    if fault:
        emit("c7 03 ef be ad de")  # store to the protected data page
    else:
        protect(RW, 0x3104, 0x310c)
        query(0x3030)
        emit("c7 03 ef be ad de 8b 03"); rel("89 05", 0x3114)
        protect(RO, 0x3118, 0x311c)
        emit("48 89 d9 31 d2 41 b8 00 40 00 00")
        call("VirtualFree")
        emit("48 89 d9 ba 00 00 01 00 41 b8 00 10 00 00 41 b9 04 00 00 00")
        call("VirtualAlloc")
        emit("8b 03"); rel("89 05", 0x3120)
        query(0x3060)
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


class ProtectGuestTests(unittest.TestCase):
    def test_guest_observes_protection_old_values_and_recommit(self):
        image = image_with_calls()
        ro = protected_record(HEAP_BASE, HEAP_BASE, GRANULARITY, RO)
        rw = protected_record(HEAP_BASE, HEAP_BASE, GRANULARITY, RW)
        for backend in backends():
            cpu = create_pe_cpu(image, return_from_entry=True, backend=backend, win32_memory=True)
            try:
                cpu.run(200)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3000, 144), ro+rw+rw)
                self.assertEqual(struct.unpack("<9I", cpu.memory.read(IMAGE_BASE+0x3100, 36)),
                                 (RW, RO, 1, 1, 0x12345678, 0xdeadbeef, RW, 1, 0))
                self.assertEqual(cpu.memory.read(HEAP_BASE, 4), bytes(4))
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()

    def test_guest_store_is_denied_after_protection_in_all_engines(self):
        image = image_with_calls(fault=True)
        for backend in backends():
            cpu = create_pe_cpu(image, return_from_entry=True, backend=backend, win32_memory=True)
            try:
                with self.assertRaises(MemoryFault, msg=backend):
                    cpu.run(200)
                self.assertEqual(cpu.memory.read(HEAP_BASE, 4), struct.pack("<I", 0x12345678))
                self.assertEqual(cpu.memory.permissions_at(HEAP_BASE), "r")
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3110, 4), struct.pack("<I", 0x12345678))
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()

    def test_same_extent_data_remap_refreshes_the_mirror_between_runs(self):
        image = parse_pe(build_image(code=bytes.fromhex("8b 03 8b 0b f4"), directory=(0, 0)))
        for backend in backends():
            cpu = create_pe_cpu(image, backend=backend)
            try:
                cpu.regs["rbx"] = OUT
                old = cpu.memory.map(OUT, 4, "rw", struct.pack("<I", 7))
                with self.assertRaises(StepLimitExceeded):
                    cpu.run(1)
                self.assertEqual(cpu.regs["rax"], 7)
                cpu.memory.unmap(OUT, 4, token=old)
                cpu.memory.map(OUT, 4, "r", struct.pack("<I", 19))
                cpu.run(10)
                self.assertEqual(cpu.regs["rcx"], 19, backend)
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()
