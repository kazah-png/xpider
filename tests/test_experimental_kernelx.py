"""Exercise the opt-in reference-derived GetConsoleType service."""

import struct
import unittest

from pe_loader import parse_pe
from xpider_emu.experimental_kernelx import CommandLineW, CONSOLE_TYPE_XBOX_ONE, GuestIdentity, LastError, kernelx_services
from xpider_emu.host_services import HostServiceError
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu
from xpider_emu.startup_data import StartupData, map_startup_data
from tests.test_pe_imports import make_import_pe


def make_console_type_pe():
    data = make_import_pe()
    # Keep only one imported function; rename the fixture module and symbol.
    struct.pack_into("<QQ", data, 0x280, 0x10d0, 0)
    struct.pack_into("<QQ", data, 0x2a0, 0x10d0, 0)
    data[0x2c0:0x2cc] = b"kernelx.dll\0"
    data[0x2d2:0x2e1] = b"GetConsoleType\0"
    # Allocate the x64 home area; call via IAT; restore the stack and halt.
    code = bytes.fromhex("48 83 ec 20 ff 15 96 00 00 00 48 83 c4 20 f4")
    data[0x200:0x200 + len(code)] = code
    return data


def make_command_line_pe():
    data = make_console_type_pe()
    data[0x2d2:0x2e2] = b"GetCommandLineW\0"
    # Call twice through IAT and compare the returned pointers for stability.
    code = bytes.fromhex("48 83 ec 20 ff 15 96 00 00 00 48 89 c3 "
                         "ff 15 8d 00 00 00 48 39 d8 48 83 c4 20 f4")
    data[0x200:0x200 + len(code)] = code
    return data


def make_last_error_pe():
    data = make_import_pe()
    struct.pack_into("<QQQ", data, 0x280, 0x10d0, 0x10e8, 0)
    struct.pack_into("<QQQ", data, 0x2a0, 0x10d0, 0x10e8, 0)
    data[0x2c0:0x2cc] = b"kernelx.dll\0"
    struct.pack_into("<H", data, 0x2d0, 0)
    data[0x2d2:0x2df] = b"GetLastError\0"
    struct.pack_into("<H", data, 0x2e8, 0)
    data[0x2ea:0x2f7] = b"SetLastError\0"
    # Reserve the x64 home area, set the error, then retrieve it via the IAT.
    code = bytes.fromhex("48 83 ec 20 b9 ef be ad de ff 15 99 00 00 00 "
                         "ff 15 8b 00 00 00 48 83 c4 20 f4")
    data[0x200:0x200 + len(code)] = code
    return data


def make_identity_pe():
    data = make_import_pe()
    struct.pack_into("<QQQ", data, 0x280, 0x10d0, 0x10f0, 0)
    struct.pack_into("<QQQ", data, 0x2a0, 0x10d0, 0x10f0, 0)
    data[0x2c0:0x2cc] = b"kernelx.dll\0"
    struct.pack_into("<H", data, 0x2d0, 0)
    process_name = b"GetCurrentProcessId\0"
    data[0x2d2:0x2d2 + len(process_name)] = process_name
    struct.pack_into("<H", data, 0x2f0, 0)
    thread_name = b"GetCurrentThreadId\0"
    data[0x2f2:0x2f2 + len(thread_name)] = thread_name
    # Call both IAT slots, add their results, restore the caller's home space.
    code = bytes.fromhex("48 83 ec 20 ff 15 96 00 00 00 89 c3 "
                         "ff 15 96 00 00 00 01 d8 48 83 c4 20 f4")
    data[0x200:0x200 + len(code)] = code
    return data


class ExperimentalKernelXTests(unittest.TestCase):
    def test_no_service_is_registered_implicitly(self):
        with self.assertRaisesRegex(PEExecutionError, "unresolved import"):
            create_pe_cpu(parse_pe(make_console_type_pe()))

    def test_guest_calls_console_type_service_via_import_table(self):
        image = parse_pe(make_console_type_pe())
        cpu = create_pe_cpu(image, kernelx_services())
        original_rsp = cpu.regs["rsp"]
        cpu.run(max_steps=20)
        self.assertTrue(cpu.halted)
        self.assertEqual(cpu.regs["rax"], CONSOLE_TYPE_XBOX_ONE)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual(cpu.regs["rsp"], original_rsp)

    def test_service_registries_are_independent(self):
        first = kernelx_services()
        first.clear()
        self.assertIn(("kernelx.dll", "GetConsoleType"), kernelx_services())

    def test_command_line_requires_explicit_binding_and_is_stable(self):
        image = parse_pe(make_command_line_pe())
        with self.assertRaisesRegex(PEExecutionError, "unresolved import"):
            create_pe_cpu(image, kernelx_services())
        binding = CommandLineW()
        cpu = create_pe_cpu(image, kernelx_services(command_line=binding))
        startup = map_startup_data(cpu.memory, 0x600000, 'test.exe "a b"')
        binding.bind(startup, cpu.memory)
        cpu.run(max_steps=30)
        self.assertEqual(cpu.regs["rax"], startup.command_line_address)
        self.assertEqual(cpu.regs["rbx"], cpu.regs["rax"])
        self.assertEqual(cpu.memory.read(cpu.regs["rax"], startup.command_line_size),
                         'test.exe "a b"\0'.encode("utf-16-le"))
        with self.assertRaises(MemoryFault):
            cpu.memory.write(cpu.regs["rax"], b"x")
        with self.assertRaisesRegex(ValueError, "already bound"):
            binding.bind(startup, cpu.memory)

    def test_unbound_or_wrong_process_guest_memory_is_rejected(self):
        image = parse_pe(make_command_line_pe())
        binding = CommandLineW()
        cpu = create_pe_cpu(image, kernelx_services(command_line=binding))
        with self.assertRaisesRegex(HostServiceError, "has not been bound"):
            cpu.run(max_steps=30)

        foreign = Memory()
        startup = map_startup_data(foreign, 0x600000, "other-process.exe")
        binding = CommandLineW()
        binding.bind(startup, foreign)
        cpu = create_pe_cpu(image, kernelx_services(command_line=binding))
        map_startup_data(cpu.memory, 0x600000, "different-proc.exe")
        with self.assertRaisesRegex(HostServiceError, "absent or changed"):
            cpu.run(max_steps=30)

    def test_binding_rejects_invalid_descriptors_and_writable_memory(self):
        memory = Memory()
        startup = map_startup_data(memory, 0x600000, "demo")
        binding = CommandLineW()
        with self.assertRaises(TypeError):
            binding.bind(None, memory)
        with self.assertRaisesRegex(ValueError, "descriptor"):
            binding.bind(StartupData(startup.command_line_address, 1,
                                     startup.environment_address, startup.environment_size), memory)
        writable = Memory()
        contents = memory.read(startup.command_line_address,
                               startup.command_line_size + startup.environment_size)
        writable.map(startup.command_line_address, len(contents), "rw", contents)
        with self.assertRaisesRegex(ValueError, "read-only"):
            binding.bind(startup, writable)
        with self.assertRaises(TypeError):
            kernelx_services(command_line=startup)

    def test_last_error_is_explicit_and_guest_can_set_and_get(self):
        image = parse_pe(make_last_error_pe())
        with self.assertRaisesRegex(PEExecutionError, "unresolved import"):
            create_pe_cpu(image, kernelx_services())
        context = LastError()
        cpu = create_pe_cpu(image, kernelx_services(last_error=context))
        cpu.run(max_steps=30)
        self.assertEqual(cpu.regs["rax"], 0xDEADBEEF)

    def test_last_error_contexts_are_isolated_and_use_dword(self):
        first = LastError()
        second = LastError()
        services = kernelx_services(last_error=first)
        other = kernelx_services(last_error=second)
        get_first = services[("kernelx.dll", "GetLastError")]
        set_first = services[("kernelx.dll", "SetLastError")]
        get_second = other[("kernelx.dll", "GetLastError")]
        self.assertEqual(get_first(0, 0, 0, 0), 0)
        set_first(0x12345678DEADBEEF, 0, 0, 0)
        self.assertEqual(get_first(0, 0, 0, 0), 0xDEADBEEF)
        self.assertEqual(get_second(0, 0, 0, 0), 0)
        with self.assertRaises(TypeError):
            kernelx_services(last_error=object())

    def test_identity_imports_require_explicit_context(self):
        image = parse_pe(make_identity_pe())
        with self.assertRaisesRegex(PEExecutionError, "unresolved import"):
            create_pe_cpu(image, kernelx_services())
        cpu = create_pe_cpu(image, kernelx_services(identity=GuestIdentity(11, 31)))
        cpu.run(max_steps=30)
        self.assertEqual(cpu.regs["rax"], 42)

    def test_identity_contexts_are_independent_and_validate_ids(self):
        first = kernelx_services(identity=GuestIdentity(11, 31))
        second = kernelx_services(identity=GuestIdentity(123, 456))
        for name, expected_first, expected_second in (("GetCurrentProcessId", 11, 123),
                                                       ("GetCurrentThreadId", 31, 456)):
            key = ("kernelx.dll", name)
            self.assertEqual(first[key](0, 0, 0, 0), expected_first)
            self.assertEqual(second[key](0, 0, 0, 0), expected_second)
        for invalid in (-1, 1 << 32, True, "1"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                GuestIdentity(invalid, 1)
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                GuestIdentity(1, invalid)
        with self.assertRaises(TypeError):
            kernelx_services(identity=object())


if __name__ == "__main__":
    unittest.main()
