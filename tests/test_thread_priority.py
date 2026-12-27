"""Descriptive thread priority is guest-local and frozen by Toolhelp."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_threads import make_cpu, THREAD_FN_RVA
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_sse41_extrema import backends
from xpider_emu.__main__ import resolve_services
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.threads import CURRENT_THREAD, CURRENT_PROCESS, thread_services
from xpider_emu.toolhelp import toolhelp_services

# Independent normal-class table from the documented Win32 priorities.
LEVELS = {-15: 1, -2: 6, -1: 7, 0: 8, 1: 9, 2: 10, 15: 15}
ERROR_RETURN = 0x7FFFFFFF
HIGH = 0xfacebeef00000000
OUT = 0x520000


class ThreadPriorityTests(unittest.TestCase):
    def setUp(self):
        self.cpu = make_cpu()
        self.scheduler = self.cpu.scheduler
        self.api = thread_services(self.scheduler)
        self.toolhelp = toolhelp_services(self.cpu.toolhelp, set_last_error=lambda error:
                                          self.call("SetLastError", error))
        self.cpu.memory.map(OUT, 600, "rw")

    def call(self, name, *args):
        return self.api["kernel32.dll", name](*args)

    def worker(self, suspended=False):
        return self.call("CreateThread", 0, 0, IMAGE_BASE+THREAD_FN_RVA, 0,
                         4 if suspended else 0)

    def priority(self, handle):
        return self.call("GetThreadPriority", handle)

    def set_priority(self, handle, value):
        return self.call("SetThreadPriority", handle, HIGH+(value & 0xFFFFFFFF))

    def snapshot(self):
        return self.toolhelp["kernel32.dll", "CreateToolhelp32Snapshot"](6, 0)

    def records(self, handle, expected):
        for i, (tid, level) in enumerate(expected):
            self.cpu.memory.write(OUT, struct.pack("<I", 28)+b"!"*28)
            name = "Thread32First" if i == 0 else "Thread32Next"
            self.assertEqual(self.toolhelp["kernel32.dll", name](handle, OUT), 1)
            want = struct.pack("<7I", 28, 0, tid, 0x1234, level, 0, 0)
            self.assertEqual(self.cpu.memory.read(OUT, 32), want+b"!"*4)
        self.assertEqual(self.toolhelp["kernel32.dll", "Thread32Next"](handle, OUT), 0)
        self.assertEqual(self.call("GetLastError"), 18)
        self.cpu.memory.write(OUT, struct.pack("<I", 304)+b"!"*300)
        self.assertEqual(self.toolhelp["kernel32.dll", "Process32First"](handle, OUT), 1)
        self.assertEqual(struct.unpack_from("<Ii", self.cpu.memory.read(OUT, 304), 32), (0, 8))
        self.assertEqual(struct.unpack_from("<I", self.cpu.memory.read(OUT, 304), 28)[0],
                         len(expected))

    def test_signed_dword_and_independent_defaults(self):
        self.call("SetLastError", 123)
        for value in LEVELS:
            self.assertEqual(self.set_priority(CURRENT_THREAD, value), 1)
            self.assertEqual(self.priority(CURRENT_THREAD), value & 0xFFFFFFFF)
            self.assertEqual(self.call("GetLastError"), 123)
        a, b = self.worker(), self.worker(True)
        self.assertEqual((self.priority(a), self.priority(b)), (0, 0))
        self.assertEqual(self.set_priority(a, -2), 1)
        self.assertEqual(self.set_priority(b, 1), 1)
        self.assertEqual(self.priority(CURRENT_THREAD), 15)
        self.assertEqual(self.priority(a), 0xFFFFFFFE)
        self.assertEqual(self.priority(b), 1)

    def test_invalid_priorities_and_handle_lifetimes(self):
        a = self.worker()
        self.assertEqual(self.set_priority(a, -15), 1)
        for bad in (-2147483648, -16, -14, -3, 3, 14, 16, 0x10000, 0x20000, ERROR_RETURN):
            self.assertEqual(self.set_priority(a, bad), 0)
            self.assertEqual(self.call("GetLastError"), 87)
            self.assertEqual(self.priority(a), 0xFFFFFFF1)
        snap = self.snapshot()
        for bad in (0, CURRENT_PROCESS, a+(1<<32), a+1, snap):
            self.assertEqual(self.priority(bad), ERROR_RETURN)
            self.assertEqual(self.call("GetLastError"), 6)
            self.assertEqual(self.set_priority(bad, 0), 0)
            self.assertEqual(self.call("GetLastError"), 6)
        self.scheduler.switch()
        self.scheduler.exit_current(77)
        self.scheduler.switch()
        self.assertEqual(self.priority(a), 0xFFFFFFF1)
        self.assertEqual(self.set_priority(a, 1), 0)
        self.assertEqual(self.call("GetLastError"), 6)
        self.assertEqual(self.call("CloseHandle", a), 1)
        self.assertEqual(self.priority(a), ERROR_RETURN)

    def test_frozen_priority_and_process_class(self):
        a = self.worker()
        b = self.worker(True)
        self.set_priority(CURRENT_THREAD, -15)
        self.set_priority(a, 2)
        self.set_priority(b, -2)
        first = self.snapshot()
        self.set_priority(CURRENT_THREAD, 15)
        self.set_priority(a, -1)
        self.set_priority(b, 1)
        self.call("CloseHandle", b)
        second = self.snapshot()
        self.scheduler.switch()
        self.scheduler.exit_current(0)
        self.scheduler.switch()
        third = self.snapshot()
        self.records(first, ((1, 1), (2, 10), (3, 6)))
        self.records(second, ((1, 15), (2, 7), (3, 9)))
        self.records(third, ((1, 15), (3, 9)))

    def test_round_robin_and_current_pseudohandle(self):
        a, b = self.worker(), self.worker()
        self.set_priority(CURRENT_THREAD, 15)
        self.set_priority(a, -15)
        self.set_priority(b, 2)
        for _ in range(10):
            for index, value in ((1, -15), (2, 2), (0, 15)):
                self.assertTrue(self.scheduler.switch())
                self.assertEqual(self.scheduler.index, index)
                self.assertEqual(self.priority(CURRENT_THREAD), value & 0xFFFFFFFF)
        self.scheduler.switch()
        self.assertEqual(self.set_priority(CURRENT_THREAD, 0), 1)
        self.assertEqual(self.priority(a), 0)
        self.assertEqual(self.priority(b), 2)
        other = make_cpu()
        try:
            self.assertEqual(thread_services(other.scheduler)["kernel32.dll", "GetThreadPriority"](
                CURRENT_THREAD), 0)
        finally:
            if other.native_runner is not None:
                other.native_runner.close()

    def test_seeded_priority_and_snapshot_ledger(self):
        handles = [CURRENT_THREAD]+[self.worker(True) for _ in range(7)]
        ledger = [0]*8
        rng = random.Random(0x7002)
        snapshots = []
        for _ in range(2048):
            index = rng.randrange(8)
            action = rng.randrange(4)
            if action == 0:
                value = rng.choice(tuple(LEVELS))
                self.assertEqual(self.set_priority(handles[index], value), 1)
                ledger[index] = value
            elif action == 1:
                value = rng.choice((-3, 3, 16, 0x10000))
                self.assertEqual(self.set_priority(handles[index], value), 0)
                self.assertEqual(self.call("GetLastError"), 87)
            elif action == 2 and len(snapshots)<16:
                snapshots.append((self.snapshot(), tuple((i+1, LEVELS[v])
                                                         for i, v in enumerate(ledger))))
            elif snapshots:
                h, expected = snapshots.pop(rng.randrange(len(snapshots)))
                self.records(h, expected)
                self.assertEqual(self.cpu.toolhelp.close(h), 1)
            self.assertEqual([self.priority(h) for h in handles],
                             [value & 0xFFFFFFFF for value in ledger])
        for h, expected in snapshots:
            self.records(h, expected)


def guest():
    names = ("GetThreadPriority", "SetThreadPriority", "CreateToolhelp32Snapshot",
             "Thread32First", "GetLastError", "SetLastError", "CloseHandle")
    iat = {name: 0x2100+i*8 for i, name in enumerate(names)}
    code = bytearray()

    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s, target):
        emit(s)
        code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))
    def call(name): rel("ff 15", iat[name])
    def save(i): rel("89 05", 0x3100+4*i)
    def current(): emit("48 c7 c1 fe ff ff ff")
    def set_priority(value):
        current()
        emit("48 ba "+(HIGH+(value & 0xFFFFFFFF)).to_bytes(8, "little").hex())
        call("SetThreadPriority")
    def snapshot():
        emit("b9 06 00 00 00 31 d2")
        call("CreateToolhelp32Snapshot")
        emit("48 89 c3")
    def record():
        emit("48 89 d9 48 8d 54 24 20 c7 02 1c 00 00 00")
        call("Thread32First")
        emit("8b 44 24 30")
    emit("48 83 ec 48 b9 7b 00 00 00")
    call("SetLastError")
    current(); call("GetThreadPriority"); save(0)
    set_priority(-15); save(1)
    snapshot()
    set_priority(15); save(2)
    current(); call("GetThreadPriority"); save(3)
    record(); save(4)
    call("GetLastError"); save(5)
    emit("48 89 d9"); call("CloseHandle"); save(6)
    snapshot(); record(); save(7)
    set_priority(3); save(8)
    call("GetLastError"); save(9)
    emit("31 c9"); call("GetThreadPriority"); save(10)
    call("GetLastError"); save(11)
    emit("48 89 d9"); call("CloseHandle")
    emit("48 83 c4 48 31 c0 c3")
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


class ThreadPriorityGuestTests(unittest.TestCase):
    def test_authored_guest_all_execution_selections(self):
        image = guest()
        for name in ("GetThreadPriority", "SetThreadPriority"):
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
                    self.assertEqual(struct.unpack("<12I", cpu.memory.read(IMAGE_BASE+0x3100, 48)),
                                     (0, 1, 1, 15, 1, 123, 1, 15, 0, 87, ERROR_RETURN, 6))
                    self.assertFalse(cpu.toolhelp._snapshots)
                finally:
                    if cpu.native_runner is not None:
                        cpu.native_runner.close()
