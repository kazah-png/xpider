"""Bounded ownership and byte-level environment enumeration fixtures."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from xpider_emu import codegen
from xpider_emu.environment import environment_services, ENVIRONMENT_COPY_BASE as BASE
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.native import load_library
from xpider_emu.pe_runner import PEExecutionError, PROCESS_PARAMS_BASE, create_pe_cpu
from xpider_emu.startup_data import map_startup_data, MAX_ENVIRONMENT_BYTES as SLOT

GET = "GetEnvironmentStringsW"
FREE = "FreeEnvironmentStringsW"


def expected(values):
    return ("\0".join(f"{key}={value}" for key, value in sorted(values.items()))
            + "\0\0").encode("utf-16-le")


def fixture(values, memory=None):
    memory = Memory() if memory is None else memory
    startup = map_startup_data(memory, 0x2000, "", values)
    errors = []
    services = environment_services(memory, startup, values, set_last_error=errors.append)
    return memory, startup, errors, services[("kernel32.dll", GET)], services[("kernel32.dll", FREE)]


class EnvironmentCopyTests(unittest.TestCase):
    def test_seeded_blocks_match_startup_and_independent_unicode_ledger(self):
        rng = random.Random(650)
        for count in range(129):
            values = {f"Key{i:03d}é": rng.choice(("", "😀", "x=y", "%Unknown%", "café"))
                      for i in range(count)}
            entries = list(values.items())
            rng.shuffle(entries)
            mem, startup, errors, get, free = fixture(dict(entries))
            raw = expected(values)
            first, second = get(), get()
            self.assertNotEqual(first, second)
            for addr in (first, second):
                self.assertEqual(mem.read(addr, len(raw)), raw)
                self.assertEqual(mem.permissions_at(addr), "r")
                with self.assertRaises(MemoryFault):
                    mem.read(addr, len(raw)+1)
                with self.assertRaises(MemoryFault):
                    mem.write(addr, b"!")
            self.assertEqual(mem.read(startup.environment_address, len(raw)), raw)
            self.assertEqual(free(first), 1)
            with self.assertRaises(MemoryFault):
                mem.read(first, 1)
            self.assertEqual(mem.read(second, len(raw)), raw)
            self.assertEqual(free(second), 1)
            self.assertEqual(mem.mapped_size, startup.command_line_size + startup.environment_size)
            self.assertEqual(errors, [])

    def test_copy_lifetime_never_releases_startup_or_partial_pointers(self):
        values = {"Name": "unchanged"}
        mem, startup, errors, get, free = fixture(values)
        raw = expected(values)
        values["Name"] = "mutated"
        first = get()
        for invalid in (None, True, 0, -1, float(first), first+2,
                        startup.environment_address, startup.command_line_address):
            self.assertEqual(free(invalid), 0)
        self.assertEqual(mem.read(first, len(raw)), raw)
        self.assertEqual(free(first), 1)
        self.assertEqual(free(first), 0)
        self.assertEqual(mem.read(startup.environment_address, len(raw)), raw)
        self.assertEqual(get(), first)
        self.assertEqual(errors, [87]*9)

    def test_capacity_exact_span_and_reuse(self):
        mem, startup, errors, get, free = fixture({"X": "a"*(SLOT//2-4)})
        raw = mem.read(startup.environment_address, SLOT)
        self.assertEqual(len(raw), SLOT)
        addresses = [get() for _ in range(32)]
        self.assertEqual(addresses, [BASE+i*SLOT for i in range(32)])
        before = mem.mapped_size
        self.assertEqual(get(), 0)
        self.assertEqual(mem.mapped_size, before)
        self.assertEqual(errors, [8])
        self.assertEqual(free(addresses[11]), 1)
        self.assertEqual(get(), addresses[11])
        for addr in addresses:
            self.assertEqual(mem.read(addr, SLOT), raw)
            self.assertEqual(free(addr), 1)
        self.assertEqual(mem.mapped_size, startup.command_line_size + SLOT)

    def test_occupied_slots_and_mapping_identity(self):
        mem, _, errors, get, free = fixture({})
        mem.map(BASE+2, 1, "rw", b"!")
        first = get()
        self.assertEqual(first, BASE+SLOT)
        mem.unmap(first, 4)
        mem.map(first, 4, "rw", b"keep")
        self.assertEqual(free(first), 0)
        self.assertEqual(mem.read(first, 4), b"keep")
        self.assertEqual(mem.read(BASE+2, 1), b"!")
        second = get()
        self.assertEqual(second, BASE+2*SLOT)
        self.assertEqual(free(second), 1)
        self.assertEqual(errors, [87])

    def test_quota_failure_leaves_no_copy_record(self):
        mem = Memory(max_region_size=10, max_total_size=10)
        mem, startup, errors, get, free = fixture({}, mem)
        mem.map(0x6000, 4, "rw")
        self.assertEqual(get(), 0)
        self.assertEqual(free(BASE), 0)
        self.assertEqual(mem.mapped_size, 10)
        mem.unmap(0x6000, 4)
        self.assertEqual(get(), BASE)
        self.assertEqual(free(BASE), 1)
        self.assertEqual(mem.read(startup.environment_address,4), bytes(4))
        self.assertEqual(errors, [8, 87])


def guest():
    # Read a dword from each of two copies, freeing the first in between.
    code = bytearray.fromhex("48 83 ec 28")
    def rel(op, target):
        code.extend(bytes.fromhex(op))
        code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))
    rel("ff 15", 0x20d0)
    rel("48 89 05", 0x3100)
    code.extend(bytes.fromhex("8b 00"))
    rel("89 05", 0x3110)
    rel("ff 15", 0x20d0)
    rel("48 89 05", 0x3108)
    rel("48 8b 0d", 0x3100)
    rel("ff 15", 0x20d8)
    rel("89 05", 0x3114)
    rel("48 8b 0d", 0x3108)
    code.extend(bytes.fromhex("8b 01"))
    rel("89 05", 0x3118)
    rel("ff 15", 0x20d8)
    code.extend(bytes.fromhex("48 83 c4 28 c3"))
    data = build_image(code=bytes(code), callbacks=(), directory=(0,0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2120, 0x20d0)
    data[0x520:0x52d] = b"kernel32.dll\0"
    for i, name in enumerate((GET, FREE)):
        rva = 0x2140+0x40*i
        struct.pack_into("<Q", data, 0x480+i*8, rva)
        struct.pack_into("<Q", data, 0x4d0+i*8, rva)
        at = 0x400+rva-0x2000
        item = b"\0\0"+name.encode("ascii")+b"\0"
        data[at:at+len(item)] = item
    return data


class EnvironmentCopyGuestTests(unittest.TestCase):
    def test_guest_two_owned_copies_and_remaining_peb_all_backends(self):
        image = parse_pe(guest())
        values = {"A": "é😀", "Z": ""}
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image)
        for backend in ("interpreter", "jit", "native", "block"):
            if backend == "native" and load_library() is None: continue
            if backend == "block" and not codegen.available(): continue
            with self.subTest(backend=backend):
                cpu = create_pe_cpu(image, return_from_entry=True, win32_environment=True,
                                    environment=values, backend=backend)
                try:
                    cpu.run(200)
                    base = image.image_base
                    first, second, before, result, after = struct.unpack(
                        "<QQIII", cpu.memory.read(base+0x3100, 28))
                    word = int.from_bytes(b"A\0=\0", "little")
                    self.assertEqual((first, second), (BASE, BASE+SLOT))
                    self.assertEqual((before, result, after, cpu.regs["rax"]), (word,1,word,1))
                    for address in (first, second):
                        with self.assertRaises(MemoryFault):
                            cpu.memory.read(address, 1)
                    ptr = int.from_bytes(cpu.memory.read(PROCESS_PARAMS_BASE+0x80,8), "little")
                    raw = expected(values)
                    self.assertEqual(cpu.memory.read(ptr, len(raw)), raw)
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()


if __name__ == "__main__":
    unittest.main()
