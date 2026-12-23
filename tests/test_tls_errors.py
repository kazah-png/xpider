"""Last-error disambiguates valid zero TLS slots from rejected indexes."""
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from xpider_emu.cpu import CPU
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.threads import Scheduler, thread_services
from xpider_emu.win32_tls import TlsTable, tls_services, MAX_TLS_INDEXES


class TlsErrorTests(unittest.TestCase):
    def setUp(self):
        self.table = TlsTable()
        self.error = 99
        self.api = tls_services(self.table, set_last_error=self.set_error)

    def set_error(self, code):
        self.error = code

    def call(self, name, *args):
        return self.api["kernel32.dll", name](*args)

    def test_valid_zero_nonzero_and_dirty_high_index(self):
        index = self.call("TlsAlloc")
        self.assertEqual(self.error, 99)
        self.assertEqual(self.call("TlsGetValue", index), 0)
        self.assertEqual(self.error, 0)
        self.error = 123
        self.assertEqual(self.call("TlsSetValue", index | 0xDEADBEEF00000000,
                                   0x123456789ABCDEF0), 1)
        self.assertEqual(self.error, 123)
        self.assertEqual(self.call("TlsGetValue", index | 0xFFFFFFFF00000000),
                         0x123456789ABCDEF0)
        self.assertEqual(self.error, 0)
        self.error = 77
        self.assertEqual(self.call("TlsSetValue", index, 0), 1)
        self.assertEqual(self.error, 77)
        self.assertEqual(self.call("TlsGetValue", index), 0)
        self.assertEqual(self.error, 0)

    def test_invalid_freed_and_never_allocated_indexes(self):
        index = self.call("TlsAlloc")
        self.call("TlsSetValue", index, 19)
        for invalid in (1, 64, 0xFFFFFFFF, 0xABCD00000040):
            for name, extra in (("TlsGetValue", ()), ("TlsSetValue", (99,)),
                                ("TlsFree", ())):
                self.error = 19
                self.assertEqual(self.call(name, invalid, *extra), 0)
                self.assertEqual(self.error, 87)
            self.assertEqual(self.table.used, (index,))
            self.assertEqual(self.table.get(index), 19)
        self.error = 68
        self.assertEqual(self.call("TlsFree", index), 1)
        self.assertEqual(self.error, 68)
        for name, extra in (("TlsGetValue", ()), ("TlsSetValue", (1,)), ("TlsFree", ())):
            self.assertEqual(self.call(name, index, *extra), 0)
            self.assertEqual(self.error, 87)
        self.assertEqual(self.call("TlsAlloc"), index)
        self.assertEqual(self.call("TlsGetValue", index), 0)
        self.assertEqual(self.error, 0)

    def test_exhaustion_and_reuse(self):
        self.assertEqual([self.call("TlsAlloc") for _ in range(MAX_TLS_INDEXES)],
                         list(range(MAX_TLS_INDEXES)))
        self.assertEqual(self.error, 99)
        self.assertEqual(self.call("TlsAlloc"), 0xFFFFFFFF)
        self.assertEqual(self.error, 8)
        self.assertEqual(self.table.used, tuple(range(MAX_TLS_INDEXES)))
        self.assertEqual(self.call("TlsFree", 13), 1)
        self.assertEqual(self.call("TlsAlloc"), 13)
        self.assertEqual(self.error, 8)
        self.assertEqual(self.call("TlsGetValue", 13), 0)
        self.assertEqual(self.error, 0)

    def test_actual_thread_slots_survive_switch_and_reallocation(self):
        memory = Memory()
        memory.map(0x1000, 0x1000, "rx", b"\xF4")
        memory.map(0x4000, 0x1000, "rw")
        cpu = CPU(memory, rip=0x1000)
        cpu.gs_base = 0x4000
        scheduler = Scheduler(memory, cpu)
        threads = thread_services(scheduler)
        set_err = threads["kernel32.dll", "SetLastError"]
        get_err = threads["kernel32.dll", "GetLastError"]
        self.api = tls_services(self.table, current_thread=lambda: scheduler.index,
                                set_last_error=set_err)
        set_err(99)
        slot = self.call("TlsAlloc")
        self.call("TlsSetValue", slot, 111)
        self.assertEqual(scheduler.create_thread(0x1000), 2)
        self.assertTrue(scheduler.switch())
        self.assertEqual(get_err(), 0)
        set_err(17)
        self.assertEqual(self.call("TlsGetValue", slot), 0)
        self.assertEqual(get_err(), 0)
        self.call("TlsSetValue", slot, 222)
        self.assertEqual(self.call("TlsGetValue", 63), 0)
        self.assertEqual(get_err(), 87)
        self.assertTrue(scheduler.switch())
        self.assertEqual(get_err(), 99)
        self.assertEqual(self.call("TlsGetValue", slot), 111)
        self.assertEqual(get_err(), 0)
        self.assertEqual(self.call("TlsFree", slot), 1)
        self.assertEqual(self.call("TlsAlloc"), slot)
        self.assertTrue(scheduler.switch())
        self.assertEqual(get_err(), 87)
        self.assertEqual(self.call("TlsGetValue", slot), 0)
        self.assertEqual(get_err(), 0)


def make_guest():
    names = ("TlsAlloc", "TlsFree", "TlsSetValue", "TlsGetValue",
             "SetLastError", "GetLastError", "CreateThread", "SwitchToThread")
    iat = {name: 0x20D0+i*8 for i, name in enumerate(names)}
    base, worker, out = 0x140000000, 0x1140, 0x3100
    code = bytearray()

    def emit(hexstr):
        code.extend(bytes.fromhex(hexstr))

    def rel(prefix, target):
        emit(prefix)
        code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))

    def call(name):
        rel("ff 15", iat[name])

    def record(slot):
        rel("89 05", out+slot*4)

    def error(slot):
        call("GetLastError")
        record(slot)

    emit("48 83 ec 38 b9 63 00 00 00")
    call("SetLastError")
    call("TlsAlloc")
    emit("89 c3")  # EBX is the shared slot
    error(0)
    emit("31 c9 31 d2 49 b8")
    code.extend(struct.pack("<Q", base+worker))
    emit("41 89 d9")
    emit("48 c7 44 24 20 00 00 00 00 48 c7 44 24 28 00 00 00 00")
    call("CreateThread")
    call("SwitchToThread")
    error(1)       # worker's TLS failure must not change parent's last error
    emit("89 d9")
    call("TlsGetValue")
    record(2)
    error(3)
    emit("89 d9")
    call("TlsFree")
    call("TlsAlloc")
    record(4)
    call("SwitchToThread")
    emit("48 83 c4 38 31 c0 c3")

    assert len(code) < worker-0x1000
    code.extend(bytes(worker-0x1000-len(code)))
    emit("48 83 ec 28 89 cb b9 11 00 00 00")
    call("SetLastError")
    emit("89 d9")
    call("TlsGetValue")
    record(5)
    error(6)
    emit("89 d9 ba 2a 00 00 00")
    call("TlsSetValue")
    emit("b9 ff ff ff ff")
    call("TlsGetValue")
    record(7)
    error(8)
    call("SwitchToThread")
    error(9)
    emit("89 d9")
    call("TlsGetValue")
    record(10)
    error(11)
    emit("48 83 c4 28 31 c0 c3")
    assert len(code) <= 0x200

    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2120, 0x20D0)
    data[0x520:0x52D] = b"kernel32.dll\0"
    for i, name in enumerate(names):
        rva = 0x2140+0x20*i
        struct.pack_into("<Q", data, 0x480+i*8, rva)
        struct.pack_into("<Q", data, 0x4D0+i*8, rva)
        at = 0x400+rva-0x2000
        raw = b"\0\0"+name.encode("ascii")+b"\0"
        data[at:at+len(raw)] = raw
    return data


class TlsErrorGuestTests(unittest.TestCase):
    def test_guest_observes_last_error_per_thread(self):
        cpu = create_pe_cpu(parse_pe(make_guest()), return_from_entry=True,
                            win32_tls=True, win32_threads=True, win32_clock=True)
        self.assertLess(cpu.run(max_steps=1000), 1000)
        results = struct.unpack("<12I", cpu.memory.read(0x140003100, 48))
        self.assertEqual(results, (99, 99, 0, 0, 0, 0, 0, 0, 87, 87, 0, 0))
        for thread in cpu.scheduler.threads:
            self.assertTrue(thread.halted)

    def test_tls_only_does_not_enable_thread_services(self):
        with self.assertRaisesRegex(PEExecutionError, "import"):
            create_pe_cpu(parse_pe(make_guest()), win32_tls=True)
