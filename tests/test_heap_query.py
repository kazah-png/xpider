"""Public x64 query layout, restricted to the synthetic guest heap."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image, IMAGE_BASE
from xpider_emu import codegen
from xpider_emu.heap import HEAP_BASE, HEAP_SIZE, GRANULARITY, GuestHeap, memory_services
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

OUT = 0x50000000
PAGE = 4096


def record(page, allocation, remaining):
    """Build the public record by field offset, independently of heap.py."""
    data = bytearray(48)
    data[0:8] = page.to_bytes(8, "little")
    data[8:16] = allocation.to_bytes(8, "little")
    data[24:32] = remaining.to_bytes(8, "little")
    if allocation:
        for offset, value in ((16, 4), (32, 0x1000), (36, 4), (40, 0x20000)):
            data[offset:offset+4] = value.to_bytes(4, "little")
    else:
        data[32:36] = (0x10000).to_bytes(4, "little")
    return bytes(data)


class HeapQueryTests(unittest.TestCase):
    def setUp(self):
        self.mem = Memory()
        self.mem.map(OUT, 128, "rw", b"!" * 128)
        self.heap = GuestHeap(self.mem)
        self.errors = [42]
        self.query = memory_services(self.heap, set_last_error=self.errors.append)[
            ("kernel32.dll", "VirtualQuery")]

    def test_rounding_and_remaining_bytes(self):
        self.assertEqual(self.heap.query(HEAP_BASE+123),
                         record(HEAP_BASE, 0, HEAP_SIZE))
        first = self.heap.allocate(size=2*GRANULARITY-1)
        second = self.heap.allocate(size=1)
        self.assertEqual(second, first+2*GRANULARITY)
        for offset in (0, 1, PAGE-1, PAGE, GRANULARITY+12, 2*GRANULARITY-1):
            page = first + offset//PAGE*PAGE
            self.assertEqual(self.heap.query(first+offset),
                             record(page, first, second-page))
        self.assertEqual(self.heap.query(second),
                         record(second, second, GRANULARITY))
        self.assertEqual(self.heap.release(first), 1)
        self.assertEqual(self.heap.query(first+PAGE+17),
                         record(first+PAGE, 0, second-first-PAGE))
        self.assertEqual(self.heap.release(second), 1)
        self.assertEqual(self.heap.query(HEAP_BASE+HEAP_SIZE-1),
                         record(HEAP_BASE+HEAP_SIZE-PAGE, 0, PAGE))

    def test_seeded_page_ledger(self):
        rng = random.Random(14231)
        # One entry per granule, carrying allocation identity separately.
        ledger = [None] * (HEAP_SIZE//GRANULARITY)
        live = {}
        for step in range(512):
            if live and rng.randrange(3) == 0:
                pos = rng.choice(list(live))
                count = live.pop(pos)
                self.assertEqual(self.heap.release(HEAP_BASE+pos*GRANULARITY), 1)
                ledger[pos:pos+count] = [None] * count
            else:
                pos = rng.randrange(len(ledger))
                count = rng.randrange(1, 5)
                available = pos+count <= len(ledger) and all(
                    cell is None for cell in ledger[pos:pos+count])
                base = HEAP_BASE+pos*GRANULARITY
                self.assertEqual(self.heap.allocate(base, count*GRANULARITY-13),
                                 base if available else 0)
                if available:
                    live[pos] = count
                    ledger[pos:pos+count] = [pos] * count
            for _ in range(16):
                offset = rng.randrange(HEAP_SIZE)
                pos = offset//GRANULARITY
                page = HEAP_BASE+offset//PAGE*PAGE
                owner = ledger[pos]
                end = pos+1
                while end < len(ledger) and ledger[end] == owner:
                    end += 1
                allocation = 0 if owner is None else HEAP_BASE+owner*GRANULARITY
                self.assertEqual(self.heap.query(HEAP_BASE+offset),
                                 record(page, allocation, HEAP_BASE+end*GRANULARITY-page))

    def test_record_and_exact_span(self):
        addr = self.heap.allocate(size=1)
        self.assertEqual(self.query(addr+PAGE+4, OUT+80, 2**32+48), 48)
        self.assertEqual(self.mem.read(OUT, 128),
                         b"!"*80+record(addr+PAGE, addr, GRANULARITY-PAGE))
        self.assertEqual(self.errors, [42])
        before = self.mem.read(OUT, 128)
        for args in ((addr, OUT, 47), (addr, OUT+81, 48), (addr, 0, 48),
                     (addr, 2**64-47, 48), (addr, OUT, 2**64),
                     (HEAP_BASE-1, OUT, 48), (HEAP_BASE+HEAP_SIZE, OUT, 48),
                     (True, OUT, 48), (addr, OUT, True)):
            self.assertEqual(self.query(*args), 0)
            self.assertEqual(self.errors[-1], 87)
            self.assertEqual(self.mem.read(OUT, 128), before)
        self.mem.map(OUT+256, 48, "r", b"!"*48)
        self.assertEqual(self.query(addr, OUT+256, 48), 0)
        self.assertEqual(self.mem.read(OUT+256, 48), b"!"*48)

    def test_foreign_partial_pages_never_claimed_free(self):
        foreign = HEAP_BASE+3*PAGE+7
        token = self.mem.map(foreign, PAGE, "r", b"other")
        self.assertEqual(self.heap.query(HEAP_BASE), record(HEAP_BASE, 0, 3*PAGE))
        for page in (3, 4):
            self.assertIsNone(self.heap.query(HEAP_BASE+page*PAGE))
        self.assertEqual(self.heap.query(HEAP_BASE+5*PAGE),
                         record(HEAP_BASE+5*PAGE, 0, HEAP_SIZE-5*PAGE))
        self.mem.unmap(foreign, PAGE, token=token)
        self.assertEqual(self.heap.query(HEAP_BASE), record(HEAP_BASE, 0, HEAP_SIZE))

    def test_stale_mapping_not_released_or_reported_as_owned(self):
        addr = self.heap.allocate(size=1)
        self.mem.unmap(addr, GRANULARITY)
        self.assertIsNone(self.heap.query(addr))
        self.mem.map(addr, GRANULARITY, "rw", b"foreign")
        for _ in range(2):
            self.assertEqual(self.heap.release(addr), 0)
            self.assertIsNone(self.heap.query(addr))
            self.assertEqual(self.heap.live_regions, (addr,))
            self.assertEqual(self.mem.read(addr, 7), b"foreign")

    def test_output_may_reside_in_queried_allocation(self):
        addr = self.heap.allocate(size=1)
        self.assertEqual(self.query(addr+17, addr+8, 48), 48)
        self.assertEqual(self.mem.read(addr, 64),
                         bytes(8)+record(addr, addr, GRANULARITY)+bytes(8))
        self.assertEqual(self.errors, [42])


def guest_image():
    names = ("VirtualAlloc", "VirtualQuery", "VirtualFree", "VirtualQueryAgain")
    iat = {name: 0x20d0+i*8 for i, name in enumerate(names)}
    code = bytearray()
    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s, target):
        emit(s)
        code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))
    def call(name): rel("ff 15", iat[name])
    emit("48 83 ec 28 31 c9 ba 01 00 01 00 41 b8 00 30 00 00 41 b9 04 00 00 00")
    call("VirtualAlloc")
    emit("48 89 c3 48 8d 8b 12 10 00 00")
    rel("48 8d 15", 0x3000)
    emit("41 b8 30 00 00 00")
    call("VirtualQuery")
    rel("89 05", 0x3060)
    emit("48 89 d9 31 d2 41 b8 00 80 00 00")
    call("VirtualFree")
    rel("89 05", 0x3064)
    emit("48 8d 8b 12 10 00 00")
    rel("48 8d 15", 0x3030)
    emit("41 b8 30 00 00 00")
    call("VirtualQueryAgain")
    rel("89 05", 0x3068)
    emit("48 83 c4 28 31 c0 c3")
    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2120, 0x20d0)
    data[0x520:0x52d] = b"kernel32.dll\0"
    for i, name in enumerate(names):
        rva = 0x2140+0x40*i
        struct.pack_into("<Q", data, 0x480+i*8, rva)
        struct.pack_into("<Q", data, 0x4d0+i*8, rva)
        raw = b"\0\0"+name.removesuffix("Again").encode("ascii")+b"\0"
        at = 0x400+rva-0x2000
        data[at:at+len(raw)] = raw
    return parse_pe(data)


class HeapQueryGuestTests(unittest.TestCase):
    def test_guest_observes_commit_then_free_in_all_engines(self):
        image = guest_image()
        with self.assertRaisesRegex(PEExecutionError, "unresolved import"):
            create_pe_cpu(image)
        for backend in ("interpreter", "jit", "native", "block"):
            if backend == "native" and load_library() is None: continue
            if backend == "block" and not codegen.available(): continue
            with self.subTest(backend=backend):
                cpu = create_pe_cpu(image, return_from_entry=True, backend=backend,
                                    win32_memory=True)
                try:
                    cpu.run(1000)
                    page = HEAP_BASE+PAGE
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3000, 96),
                                     record(page, HEAP_BASE, 2*GRANULARITY-PAGE)
                                     +record(page, 0, HEAP_SIZE-PAGE))
                    self.assertEqual(struct.unpack("<III", cpu.memory.read(
                        IMAGE_BASE+0x3060, 12)), (48, 1, 48))
                    self.assertEqual(cpu.heap.live_regions, ())
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()


if __name__ == "__main__":
    unittest.main()
