"""Exercise the opt-in reference-derived GetConsoleType service."""

import struct
import unittest

from pe_loader import parse_pe
from serio_emu.experimental_kernelx import CONSOLE_TYPE_XBOX_ONE, kernelx_services
from serio_emu.pe_runner import PEExecutionError, create_pe_cpu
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


if __name__ == "__main__":
    unittest.main()
