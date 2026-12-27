"""Checked thread affinity for the fixed, cooperative one-processor guest."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_threads import make_cpu, THREAD_FN_RVA
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_sse41_extrema import backends
from xpider_emu.__main__ import resolve_services
from xpider_emu.heap import GuestHeap, memory_services
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.threads import CURRENT_THREAD, CURRENT_PROCESS, thread_services

GET = "GetThreadGroupAffinity"
SET = "SetThreadGroupAffinity"
MASK = "SetThreadAffinityMask"
# x64 GROUP_AFFINITY: KAFFINITY, WORD, three reserved WORDs.
RECORD = b"\x01" + bytes(15)
OUT = 0x520000
SOURCE = OUT+64
LIMIT = 1 << 64


class ThreadAffinityTests(unittest.TestCase):
    def setUp(self):
        self.cpu = make_cpu()
        self.scheduler = self.cpu.scheduler
        self.api = thread_services(self.scheduler)
        self.mem = self.cpu.memory
        self.mem.map(OUT, 128, "rw", b"!"*128)
        self.mem.write(SOURCE, RECORD)

    def call(self, name, *args):
        return self.api["kernel32.dll", name](*args)

    def worker(self, suspended=False):
        return self.call("CreateThread", 0, 0, IMAGE_BASE+THREAD_FN_RVA, 0,
                         4 if suspended else 0)

    def test_exact_record_matches_process_and_topology(self):
        self.call("SetLastError", 901)
        a, b = self.worker(), self.worker(True)
        for h in (CURRENT_THREAD, a, b):
            self.assertEqual(self.call(GET, h, OUT+1), 1)
            self.assertEqual(self.mem.read(OUT, 18), b"!"+RECORD+b"!")
            self.assertEqual(self.call(SET, h, SOURCE, OUT+1), 1)
            self.assertEqual(self.call(SET, h, SOURCE, 0), 1)
            self.assertEqual(self.call(MASK, h, 1), 1)
            self.assertEqual(self.call("GetLastError"), 901)
        system = memory_services(GuestHeap(self.mem), set_last_error=lambda error:
                                 self.call("SetLastError", error))
        self.assertEqual(system["kernel32.dll", "GetProcessAffinityMask"](
            CURRENT_PROCESS, OUT+24, OUT+32), 1)
        self.assertEqual(self.mem.read(OUT+24, 16), RECORD[:8]*2)
        self.assertEqual(system["kernel32.dll", "GetActiveProcessorCount"](0), 1)
        self.assertEqual(system["kernel32.dll", "GetCurrentProcessorNumber"](), 0)
        self.assertEqual(self.call("GetLastError"), 901)

    def test_invalid_full_width_masks_groups_and_reserved_words(self):
        for mask in (0, 2, 3, 1<<32, (1<<32)|1, LIMIT-1, LIMIT, -1):
            self.assertEqual(self.call(MASK, CURRENT_THREAD, mask), 0)
            self.assertEqual(self.call("GetLastError"), 87)
        # Flip each bit of the canonical sixteen-byte record independently.
        for bit in range(128):
            bad = (1 ^ (1<<bit)).to_bytes(16, "little")
            self.mem.write(SOURCE, bad)
            before = self.mem.read(OUT, 128)
            self.assertEqual(self.call(SET, CURRENT_THREAD, SOURCE, OUT), 0)
            self.assertEqual(self.call("GetLastError"), 87)
            self.assertEqual(self.mem.read(OUT, 128), before)
        self.assertEqual(self.call(GET, CURRENT_THREAD, OUT), 1)
        self.assertEqual(self.mem.read(OUT, 16), RECORD)

    def test_exact_spans_permissions_and_aliases(self):
        self.mem.map(LIMIT-16, 16, "rw", RECORD)
        self.mem.map(OUT+0x1000, 16, "r", RECORD)
        self.mem.map(OUT+0x2000, 16, "w")
        self.mem.map(OUT+0x3000, 8, "rw", RECORD[:8])
        self.mem.map(OUT+0x3008, 8, "rw", RECORD[8:])
        self.assertEqual(self.call(GET, CURRENT_THREAD, LIMIT-16), 1)
        self.assertEqual(self.call(SET, CURRENT_THREAD, LIMIT-16, LIMIT-16), 1)
        self.assertEqual(self.call(SET, CURRENT_THREAD, OUT+0x1000, OUT+0x2000), 1)
        for bad in (0, OUT+113, LIMIT-15, OUT+0x3000):
            before = self.mem.read(OUT, 128)
            self.assertEqual(self.call(GET, CURRENT_THREAD, bad), 0)
            self.assertEqual(self.call(SET, CURRENT_THREAD, bad, OUT), 0)
            self.assertEqual(self.call("GetLastError"), 87)
            self.assertEqual(self.mem.read(OUT, 128), before)
        for bad in (OUT+0x1000, OUT+113, LIMIT-15, OUT+0x3000):
            before = self.mem.read(OUT, 128)
            self.assertEqual(self.call(SET, CURRENT_THREAD, SOURCE, bad), 0)
            self.assertEqual(self.call("GetLastError"), 87)
            self.assertEqual(self.mem.read(OUT, 128), before)
        self.assertEqual(self.call(SET, CURRENT_THREAD, OUT+0x2000, OUT), 0)
        self.assertEqual(self.call("GetLastError"), 87)
        # Source is snapshotted before even a partially overlapping write.
        self.assertEqual(self.call(SET, CURRENT_THREAD, SOURCE, SOURCE+1), 1)
        self.assertEqual(self.mem.read(SOURCE, 18), b"\x01"+RECORD+b"!")

    def test_handle_lifetime_and_round_robin(self):
        a, b = self.worker(), self.worker()
        self.call("SetThreadPriority", a, 15)
        for _ in range(8):
            for index in (1, 2, 0):
                self.assertTrue(self.scheduler.switch())
                self.assertEqual(self.scheduler.index, index)
                self.assertEqual(self.call(SET, CURRENT_THREAD, SOURCE, OUT), 1)
                self.assertEqual(self.call(MASK, CURRENT_THREAD, 1), 1)
        self.assertEqual(self.call("GetThreadPriority", a), 15)
        self.scheduler.switch()
        self.scheduler.exit_current(77)
        self.scheduler.switch()
        self.assertEqual(self.call(GET, a, OUT), 1)
        self.assertEqual(self.call(SET, a, SOURCE, OUT), 0)
        self.assertEqual(self.call(MASK, a, 1), 0)
        self.assertEqual(self.call("GetLastError"), 6)
        self.assertEqual(self.call("CloseHandle", a), 1)
        for bad in (a, 0, CURRENT_PROCESS, b+(1<<32), b+1):
            before = self.mem.read(OUT, 128)
            for name, args in ((GET, (OUT,)), (SET, (SOURCE, OUT)), (MASK, (1,))):
                self.assertEqual(self.call(name, bad, *args), 0)
                self.assertEqual(self.call("GetLastError"), 6)
            self.assertEqual(self.mem.read(OUT, 128), before)
        self.assertEqual(self.call(GET, b, OUT), 1)

    def test_seeded_record_and_handle_ledger(self):
        handles = [CURRENT_THREAD]+[self.worker(True) for _ in range(7)]
        rng = random.Random(0xAFF1)
        for _ in range(2048):
            h = rng.choice(handles)
            valid = rng.randrange(3) == 0
            value = 1 if valid else 1 ^ (1<<rng.randrange(128))
            self.mem.write(SOURCE, value.to_bytes(16, "little"))
            self.mem.write(OUT, b"!"*32)
            self.call("SetLastError", 42)
            self.assertEqual(self.call(SET, h, SOURCE, OUT+8), int(valid))
            self.assertEqual(self.call("GetLastError"), 42 if valid else 87)
            self.assertEqual(self.mem.read(OUT, 32),
                             b"!"*8+(RECORD if valid else b"!"*16)+b"!"*8)
            self.assertEqual(self.call(GET, h, OUT), 1)
            self.assertEqual(self.mem.read(OUT, 16), RECORD)


def guest():
    # Repeated GET import exercises both IAT slots.
    names = (GET, SET, MASK, "GetLastError", "SetLastError", GET)
    code = bytearray()

    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s, target):
        emit(s)
        code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))
    def call(i): rel("ff 15", 0x2100+i*8)
    def save(i): rel("89 05", 0x3100+4*i)
    def current(): emit("48 c7 c1 fe ff ff ff")

    emit("48 83 ec 28 b9 2a 00 00 00"); call(4)
    current(); rel("48 8d 15", 0x3140); call(0); save(0)
    current(); rel("48 8d 15", 0x3140); rel("4c 8d 05", 0x3150); call(1); save(1)
    current(); emit("ba 01 00 00 00"); call(2); save(2)
    call(3); save(3)
    current(); emit("48 ba 01 00 00 00 01 00 00 00"); call(2); save(4)
    call(3); save(5)
    current(); rel("48 8d 15", 0x3160); call(5); save(6)
    emit("48 83 c4 28 31 c0 c3")
    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2180, 0x2100)
    data[0x580:0x58d] = b"kernel32.dll\0"
    for i, name in enumerate(names):
        rva = 0x21c0+0x30*i
        struct.pack_into("<Q", data, 0x480+i*8, rva)
        struct.pack_into("<Q", data, 0x500+i*8, rva)
        start = 0x400+rva-0x2000
        raw = bytes(2)+name.encode("ascii")+bytes(1)
        data[start:start+len(raw)] = raw
    return parse_pe(data)


class ThreadAffinityGuestTests(unittest.TestCase):
    def test_authored_guest_all_execution_selections(self):
        image = guest()
        for name in (GET, SET, MASK):
            self.assertIn(("kernel32.dll", name), resolve_services(False, False, True))
            self.assertNotIn(("kernel32.dll", name), resolve_services(False, False, False) or {})
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image, return_from_entry=True)
        for backend in backends():
            for sync in (False, True):
                cpu = create_pe_cpu(image, return_from_entry=True, win32_threads=True,
                                    win32_sync=sync, backend=backend)
                try:
                    cpu.run(1000)
                    self.assertEqual(struct.unpack("<7I", cpu.memory.read(IMAGE_BASE+0x3100, 28)),
                                     (1, 1, 1, 42, 0, 87, 1))
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3140, 48), RECORD*3)
                finally:
                    if cpu.native_runner is not None:
                        cpu.native_runner.close()
