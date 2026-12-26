import struct
import tempfile
import unittest
from pathlib import Path

from pe_loader import parse_pe
from tests.test_pe_loader import make_pe
from tests.test_tls import build_image
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu
from xpider_emu.win32_tls import (MAX_TLS_INDEXES, TLS_OUT_OF_INDEXES, TlsTable,
                                  tls_services)


IMPORT_NAMES = ("TlsAlloc", "TlsSetValue", "TlsGetValue", "TlsFree")
NAME_RVAS = (0x10E0, 0x10F0, 0x1100, 0x1110)

# sub rsp,0x28; call TlsAlloc; mov rbx,rax; mov rcx,rbx; mov edx,42;
# call TlsSetValue; mov rcx,rbx; call TlsGetValue; mov r12,rax;
# mov rcx,rbx; call TlsFree; mov rax,r12; hlt
CODE = bytes.fromhex(
    "48 83 ec 28"
    "ff 15 a6 00 00 00"
    "48 89 c3"
    "48 89 d9"
    "ba 2a 00 00 00"
    "ff 15 9d 00 00 00"
    "48 89 d9"
    "ff 15 9c 00 00 00"
    "49 89 c4"
    "48 89 d9"
    "ff 15 98 00 00 00"
    "4c 89 e0"
    "f4")


def make_tls_import_pe():
    """Build a fixture importing the four kernel32 TLS services."""
    data = make_pe()
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x1040, 40)
    struct.pack_into("<IIIII", data, 0x240, 0x1080, 0, 0, 0x1130, 0x10B0)
    struct.pack_into("<QQQQQ", data, 0x280, *NAME_RVAS, 0)
    struct.pack_into("<QQQQQ", data, 0x2B0, *NAME_RVAS, 0)
    for rva, name in zip(NAME_RVAS, IMPORT_NAMES):
        offset = 0x200 + rva - 0x1000
        struct.pack_into("<H", data, offset, 0)
        data[offset + 2:offset + 2 + len(name) + 1] = name.encode("ascii") + b"\0"
    data[0x330:0x33D] = b"kernel32.dll\0"
    data[0x200:0x200 + len(CODE)] = CODE
    return data



def make_thread_tls_pe(*, fls=False):
    """Two cooperative threads share an index but not its stored pointer."""
    names = (*IMPORT_NAMES, "CreateThread", "SwitchToThread")
    iat = {name: 0x20C0 + i * 8 for i, name in enumerate(names)}
    base, worker, results = 0x140000000, 0x1100, 0x3100
    code = bytearray()

    def emit(hex_code):
        code.extend(bytes.fromhex(hex_code))

    def relative(prefix, target):
        emit(prefix)
        code.extend(struct.pack("<i", target - (0x1000 + len(code) + 4)))

    def call(name):
        relative("ff 15", iat[name])

    def get(slot):
        emit("89 d9")                   # mov ecx, ebx (shared index)
        call("TlsGetValue")
        relative("48 89 05", results + slot * 8)

    emit("48 83 ec 38")
    if fls:
        emit("31 c9")
    call("TlsAlloc")
    emit("89 c3 89 d9 ba 0b 00 00 00")
    call("TlsSetValue")                  # caller stores 11
    emit("31 c9 31 d2 49 b8")
    code.extend(struct.pack("<Q", base + worker))
    emit("41 89 d9")                     # pass index in r9d
    emit("48 c7 44 24 20 00 00 00 00 48 c7 44 24 28 00 00 00 00")
    call("CreateThread")
    call("SwitchToThread")
    get(2)                              # caller still has 11
    emit("89 d9")
    call("TlsFree")
    if fls:
        emit("31 c9")
    call("TlsAlloc")                     # same index, all values reset
    relative("48 89 05", results + 3 * 8)
    call("SwitchToThread")
    get(5)
    emit("89 d9")
    call("TlsFree")
    emit("f4")

    assert len(code) < worker - 0x1000
    code.extend(bytes(worker - 0x1000 - len(code)))
    emit("48 83 ec 28 89 cb")             # worker receives index in ecx
    get(0)                              # a new worker starts with zero
    emit("89 d9 ba 16 00 00 00")
    call("TlsSetValue")                  # worker stores 22
    get(1)
    call("SwitchToThread")
    get(4)                              # parent has freed/reallocated index
    emit("48 83 c4 28 c3")

    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2100, 0x20C0)
    data[0x500:0x50D] = b"kernel32.dll\0"
    for index, name in enumerate(names):
        rva = 0x2120 + 0x20 * index
        struct.pack_into("<Q", data, 0x480 + index * 8, rva)
        struct.pack_into("<Q", data, 0x4C0 + index * 8, rva)
        offset = 0x400 + rva - 0x2000
        name = "Fls" + name[3:] if fls and name.startswith("Tls") else name
        data[offset:offset + 2 + len(name) + 1] = b"\0\0" + name.encode("ascii") + b"\0"
    return data


class TlsTableTests(unittest.TestCase):
    def test_alloc_reuses_freed_indexes_and_reports_exhaustion(self):
        table = TlsTable()
        indexes = [table.alloc() for _ in range(3)]
        self.assertEqual(indexes, [0, 1, 2])
        self.assertEqual(table.used, (0, 1, 2))
        self.assertEqual(table.free(1), 1)
        self.assertEqual(table.alloc(), 1)
        self.assertEqual(table.free(99), 0)
        for _ in range(MAX_TLS_INDEXES):
            table.alloc()
        self.assertEqual(table.alloc(), TLS_OUT_OF_INDEXES)

    def test_values_require_a_live_index(self):
        table = TlsTable()
        self.assertEqual(table.set(0, 7), 0)
        self.assertEqual(table.get(0), 0)
        index = table.alloc()
        self.assertEqual(table.set(index, 7), 1)
        self.assertEqual(table.get(index), 7)
        self.assertEqual(table.set(index, (1 << 64) + 5), 1)
        self.assertEqual(table.get(index), 5)
        table.free(index)
        self.assertEqual(table.get(index), 0)

    def test_thread_values_and_reused_index(self):
        table = TlsTable()
        first, other = table.alloc(), table.alloc()
        self.assertEqual(table.set(first, 17), 1)
        self.assertEqual(table.get(first, thread=1), 0)
        self.assertEqual(table.set(first, 99, thread=1), 1)
        self.assertEqual(table.set(other, 25, thread=1), 1)
        self.assertEqual(table.get(first), 17)
        self.assertEqual(table.get(first, thread=1), 99)
        self.assertEqual(table.free(first), 1)
        self.assertEqual(table.set(first, 6, thread=1), 0)
        self.assertEqual(table.alloc(), first)
        self.assertEqual(table.get(first), 0)
        self.assertEqual(table.get(first, thread=1), 0)
        self.assertEqual(table.get(other, thread=1), 25)

    def test_dword_indexes_and_pointer_values(self):
        table = TlsTable()
        index = table.alloc()
        upper = 0x12345678 << 32
        self.assertEqual(table.set(index | upper, 0x123456789abcdef0), 1)
        self.assertEqual(table.get(index | upper), 0x123456789abcdef0)
        self.assertEqual(table.free(index | upper), 1)
        self.assertEqual(table.get(index), 0)

    def test_service_mapping_covers_the_four_calls(self):
        table = TlsTable()
        services = tls_services(table)
        self.assertEqual(set(services), {("kernel32.dll", name) for name in IMPORT_NAMES})
        index = services[("kernel32.dll", "TlsAlloc")]()
        self.assertEqual(services[("kernel32.dll", "TlsSetValue")](index, 9), 1)
        self.assertEqual(services[("kernel32.dll", "TlsGetValue")](index), 9)
        self.assertEqual(services[("kernel32.dll", "TlsFree")](index), 1)
        self.assertEqual(table.used, ())


class TlsServiceRunnerTests(unittest.TestCase):
    def test_imported_tls_calls_run_through_the_registry(self):
        table = TlsTable()
        cpu = create_pe_cpu(parse_pe(make_tls_import_pe()), tls_services(table),
                            return_from_entry=True)
        cpu.run(max_steps=50)
        self.assertEqual(cpu.regs["rax"], 42)
        self.assertEqual(table.used, ())

    def test_scheduled_threads_have_independent_tls_values(self):
        cpu = create_pe_cpu(parse_pe(make_thread_tls_pe()), win32_tls=True,
                            win32_threads=True, win32_clock=True)
        self.assertLess(cpu.run(max_steps=1000), 1000)
        self.assertEqual(struct.unpack("<6Q", cpu.memory.read(0x140003100, 48)),
                         (0, 22, 11, 0, 0, 0))
        self.assertEqual(cpu.tls.used, ())
        self.assertTrue(all(thread.halted for thread in cpu.scheduler.threads))

    def test_thread_tls_cli(self):
        from tests.test_cli import run_cli
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "thread-tls.exe"
            path.write_bytes(make_thread_tls_pe())
            flags = ("--win32-tls", "--win32-threads", "--win32-clock")
            checked = run_cli("check-pe", str(path), *flags)
            enabled = run_cli("run-pe", str(path), *flags)
            disabled = run_cli("run-pe", str(path), *flags[1:])
        self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assertEqual(enabled.returncode, 0, enabled.stderr)
        self.assertNotEqual(disabled.returncode, 0, disabled.stderr)

    def test_services_must_be_registered_explicitly(self):
        with self.assertRaisesRegex(PEExecutionError, "import"):
            create_pe_cpu(parse_pe(make_tls_import_pe()), return_from_entry=True)

    def test_cli_flag_enables_the_services(self):
        from tests.test_cli import run_cli
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tls-services.exe"
            path.write_bytes(make_tls_import_pe())
            enabled = run_cli("run-pe", str(path), "--win32-tls")
            disabled = run_cli("run-pe", str(path))
            checked = run_cli("check-pe", str(path), "--win32-tls")
        self.assertEqual(enabled.returncode, 0, enabled.stderr)
        self.assertIn("RAX: 42", enabled.stdout)
        self.assertNotEqual(disabled.returncode, 0)
        self.assertIn("Error:", disabled.stderr)
        self.assertEqual(checked.returncode, 0, checked.stderr)


if __name__ == "__main__":
    unittest.main()
