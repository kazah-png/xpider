"""Deterministic synthetic startup buffers; no platform startup is implied."""

import unittest

from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.host_services import GuestMemoryService, HostServiceCPU
from xpider_emu.startup_data import (MAX_COMMAND_LINE_BYTES, MAX_ENVIRONMENT_BYTES,
                                    MAX_ENVIRONMENT_ENTRIES, map_startup_data)


class StartupDataTests(unittest.TestCase):
    def test_utf16_addresses_sorted_environment_and_permissions(self):
        memory = Memory()
        startup = map_startup_data(memory, 0x2000, 'game "??"', {"Z": "O", "A": "first"})
        command = 'game "??"\0'.encode("utf-16-le")
        environment = "A=first\0Z=O\0\0".encode("utf-16-le")
        self.assertEqual(startup.command_line_address, 0x2000)
        self.assertEqual(startup.command_line_size, len(command))
        self.assertEqual(startup.environment_address, 0x2000 + len(command))
        self.assertEqual(startup.environment_size, len(environment))
        self.assertEqual(memory.read(startup.command_line_address, len(command)), command)
        self.assertEqual(memory.read(startup.environment_address, len(environment)), environment)
        with self.assertRaises(MemoryFault):
            memory.write(startup.command_line_address, b"x")

    def test_empty_buffers_do_not_inherit_host_environment(self):
        memory = Memory()
        startup = map_startup_data(memory, 0x4000)
        self.assertEqual(memory.read(startup.command_line_address, startup.command_line_size), b"\0\0")
        self.assertEqual(memory.read(startup.environment_address, startup.environment_size), b"\0\0\0\0")

    def test_trusted_service_can_read_supplied_guest_command_line(self):
        memory = Memory()
        # sub rsp,32; call rax; hlt
        memory.map(0x1000, 7, "rx", bytes.fromhex("48 83 ec 20 ff d0 f4"))
        memory.map(0x3000, 0x100, "rw")
        startup = map_startup_data(memory, 0x5000, "demo.exe --test")
        cpu = HostServiceCPU(memory, rip=0x1000)
        cpu.regs.update(rsp=0x3100, rax=0x6000,
                        rcx=startup.command_line_address, rdx=startup.command_line_size)
        observed = []

        def read_command_line(guest, address, byte_count, _unused1, _unused2):
            observed.append(guest.read(address, byte_count).decode("utf-16-le").rstrip("\0"))
            return byte_count

        cpu.register_service(0x6000, GuestMemoryService(read_command_line))
        cpu.run()
        self.assertEqual(observed, ["demo.exe --test"])
        self.assertEqual(cpu.regs["rax"], startup.command_line_size)

    def test_invalid_inputs_leave_memory_unmapped(self):
        bad_inputs = (
            {"address": 1},
            {"address": True},
            {"address": (1 << 64) - 2},
            {"command_line": "x\0y"},
            {"command_line": "\ud800"},
            {"command_line": "x" * (MAX_COMMAND_LINE_BYTES // 2)},
            {"environment": {"": "x"}},
            {"environment": {"X=Y": "z"}},
            {"environment": {"X": "a\0b"}},
            {"environment": {"X": "x" * (MAX_ENVIRONMENT_BYTES // 2)}},
            {"environment": {str(i): "" for i in range(MAX_ENVIRONMENT_ENTRIES + 1)}},
        )
        for overrides in bad_inputs:
            with self.subTest(input=repr(overrides)[:100]):
                memory = Memory()
                args = {"address": 0x2000, **overrides}
                with self.assertRaises(ValueError):
                    map_startup_data(memory, **args)
                with self.assertRaises(MemoryFault):
                    memory.read(0x2000, 1)

    def test_rejects_wrong_types_and_overlapping_mapping(self):
        memory = Memory()
        for environment in ([], {1: "x"}, {"x": 1}):
            with self.subTest(environment=environment), self.assertRaises(TypeError):
                map_startup_data(memory, 0x2000, environment=environment)
        memory.map(0x2000, 4, "rw", b"test")
        with self.assertRaisesRegex(ValueError, "overlapping"):
            map_startup_data(memory, 0x2000)
        self.assertEqual(memory.read(0x2000, 4), b"test")


if __name__ == "__main__":
    unittest.main()
