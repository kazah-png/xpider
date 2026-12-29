"""Exact permanent ASCII creation string, independent of environment copies."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from xpider_emu import codegen
from xpider_emu.environment import (
    COMMAND_LINE_ANSI_BASE as BASE, environment_services,
)
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.native import load_library
from xpider_emu.pe_runner import PEExecutionError, PROCESS_PARAMS_BASE, create_pe_cpu
from xpider_emu.startup_data import map_startup_data

A = "GetCommandLineA"
W = "GetCommandLineW"


def fixture(command, mem=None):
    mem = Memory() if mem is None else mem
    startup = map_startup_data(mem, 0x2000, command, {"A": "before"})
    mem.map(0x1000, 8, "rw", startup.environment_address.to_bytes(8, "little"))
    errors = []
    services = environment_services(mem, startup, {"A": "before"},
                                    set_last_error=errors.append,
                                    environment_pointer=0x1000)
    return mem, startup, errors, lambda name, *args: services[("kernel32.dll", name)](*args)


class CommandLineAnsiTests(unittest.TestCase):
    def test_exact_seeded_ascii_and_stable_address(self):
        rng = random.Random(1903)
        samples = ["", 'demo "a b" /x', "".join(map(chr, range(1, 128))), "x" * 32767]
        samples += ["".join(chr(rng.randrange(1, 128)) for _ in range(rng.randrange(0, 129)))
                    for _ in range(1024)]
        for text in samples:
            mem, startup, errors, call = fixture(text)
            before = mem.mapped_size
            wide = text.encode("utf-16-le") + bytes(2)
            payload = text.encode("ascii") + bytes(1)
            self.assertEqual(call(W), startup.command_line_address)
            self.assertEqual(mem.mapped_size, before)
            self.assertEqual(call(A), BASE)
            self.assertEqual(call(A, 1, 2, 3, 4), BASE)
            self.assertEqual(mem.mapped_size, before + len(payload))
            self.assertEqual(mem.read(BASE, len(payload)), payload)
            self.assertEqual(mem.read(call(W), len(wide)), wide)
            self.assertEqual(mem.permissions_at(BASE), "r")
            with self.assertRaises(MemoryFault):
                mem.read(BASE, len(payload) + 1)
            with self.assertRaises(MemoryFault):
                mem.write(BASE, b"x")
            self.assertEqual(errors, [])

    def test_unicode_never_lossily_projects_or_allocates(self):
        for text in ("é", "A😀", "＂ --flag", "‐argument", "Ā", "\u007f\u0080"):
            mem, startup, errors, call = fixture(text)
            before = mem.mapped_ranges()
            self.assertEqual(call(A), 0)
            self.assertEqual(call(A), 0)
            self.assertEqual(errors, [1113, 1113])
            self.assertEqual(mem.mapped_ranges(), before)
            self.assertEqual(mem.read(call(W), startup.command_line_size),
                             text.encode("utf-16-le") + bytes(2))

    def test_independent_lifetime_and_environment_mutation(self):
        mem, startup, errors, call = fixture('fixture "unchanged"')
        narrow = b'fixture "unchanged"\0'
        mem.map(0x8000, 16, "rw", b"A\0t\0")
        before = call("GetEnvironmentStringsA")
        permanent = call(A)
        self.assertEqual(call("SetEnvironmentVariableA", 0x8000, 0x8002), 1)
        after = call("GetEnvironmentStringsW")
        self.assertNotEqual(before, after)
        self.assertEqual(call("FreeEnvironmentStringsA", permanent), 0)
        self.assertEqual(call("FreeEnvironmentStringsW", permanent), 0)
        self.assertEqual(call("FreeEnvironmentStringsA", before), 1)
        self.assertEqual(call("FreeEnvironmentStringsW", after), 1)
        self.assertEqual(call(A), permanent)
        self.assertEqual(mem.read(permanent, len(narrow)), narrow)
        self.assertEqual(call(W), startup.command_line_address)
        self.assertEqual(errors, [87, 87])

    def test_quota_and_occupied_range_retry_without_foreign_writes(self):
        mem = Memory(max_region_size=40, max_total_size=40)
        mem, _, errors, call = fixture("x", mem)
        space = 40 - mem.mapped_size
        mem.map(0x8000, space, "rw")
        self.assertEqual(call(A), 0)
        mem.unmap(0x8000, space)
        mem.map(BASE+1, 1, "rw", b"!")
        self.assertEqual(call(A), 0)
        self.assertEqual(mem.read(BASE+1, 1), b"!")
        mem.unmap(BASE+1, 1)
        self.assertEqual(call(A), BASE)
        self.assertEqual(mem.read(BASE, 2), b"x\0")
        self.assertEqual(errors, [8, 8])

    def test_creation_snapshot_and_replaced_mapping_never_rebound(self):
        mem, startup, errors, call = fixture("start")
        # Trusted harness replacement is not a new process creation.
        total = startup.command_line_size + startup.environment_size
        mem.unmap(startup.command_line_address, total)
        mem.map(startup.command_line_address, total, "r", b"n\0e\0w\0")
        self.assertEqual(call(A), BASE)
        self.assertEqual(mem.read(BASE, 6), b"start\0")
        mem.unmap(BASE, 6)
        mem.map(BASE, 6, "r", b"other\0")
        self.assertEqual(call(A), 0)
        self.assertEqual(mem.read(BASE, 6), b"other\0")
        mem.unmap(BASE, 6)
        self.assertEqual(call(A), 0)
        self.assertEqual(errors, [87, 87])


def guest():
    names = (A, W, "SetLastError", "GetLastError")
    iat = {name: 0x20d0 + 8*i for i, name in enumerate(names)}
    code = bytearray.fromhex("48 83 ec 28 b9 2a 00 00 00")

    def rel(op, target):
        code.extend(bytes.fromhex(op))
        code.extend(struct.pack("<i", target - (0x1000 + len(code) + 4)))

    rel("ff 15", iat["SetLastError"])
    for i, name in enumerate((A, W, A)):
        rel("ff 15", iat[name])
        rel("48 89 05", 0x3100 + 8*i)
        rel("ff 15", iat["GetLastError"])
        rel("89 05", 0x3118 + 4*i)
    code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2120, 0x20d0)
    data[0x520:0x52d] = b"kernel32.dll\0"
    for i, name in enumerate(names):
        rva = 0x2140+0x40*i
        struct.pack_into("<Q", data, 0x480+i*8, rva)
        struct.pack_into("<Q", data, 0x4d0+i*8, rva)
        at = 0x400+rva-0x2000
        record = b"\0\0" + name.encode("ascii") + b"\0"
        data[at:at+len(record)] = record
    return data


class CommandLineAnsiGuestTests(unittest.TestCase):
    def test_repeated_real_imports_and_peb_across_backends(self):
        image = parse_pe(guest())
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image, win32_threads=True)
        for backend in ("interpreter", "jit", "native", "block"):
            if backend == "native" and load_library() is None: continue
            if backend == "block" and not codegen.available(): continue
            for command in ("", 'fixture --arg "two words"', "é😀"):
                with self.subTest(backend=backend, command=command):
                    cpu = create_pe_cpu(image, return_from_entry=True, win32_environment=True,
                                        win32_threads=True, command_line=command, backend=backend)
                    try:
                        cpu.run(200)
                        a, w, second, e1, e2, e3 = struct.unpack(
                            "<QQQIII", cpu.memory.read(image.image_base+0x3100, 36))
                        self.assertEqual(w, int.from_bytes(
                            cpu.memory.read(PROCESS_PARAMS_BASE+0x78, 8), "little"))
                        wide = command.encode("utf-16-le") + bytes(2)
                        self.assertEqual(cpu.memory.read(w, len(wide)), wide)
                        if command.isascii():
                            self.assertEqual((a, second, e1, e2, e3),
                                             (BASE, BASE, 42, 42, 42))
                            payload = command.encode("ascii") + b"\0"
                            self.assertEqual(cpu.memory.read(a, len(payload)), payload)
                        else:
                            self.assertEqual((a, second, e1, e2, e3),
                                             (0, 0, 1113, 1113, 1113))
                    finally:
                        if cpu.native_runner is not None: cpu.native_runner.close()
