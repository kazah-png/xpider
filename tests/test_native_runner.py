"""End-to-end checks for --backend native on a real PE image.

The native runner mirrors the guest memory into the C core, runs the blocks it
supports and hands everything else back to the interpreter, so a guest must end
in exactly the state the interpreter alone produces.
"""

import unittest

from tests.test_pe_loader import make_pe
from tests.test_pe_runner import executable_fixture
from xpider_emu.native import load_library
from pe_loader import parse_pe
from xpider_emu.pe_runner import create_pe_cpu

SKIP = "the native core is not built"


def counting_fixture(count=500):
    code = (bytes([0xB9]) + count.to_bytes(4, "little")
            + bytes([0xFF, 0xC9, 0x75, 0xFC])
            + bytes([0x48, 0xC7, 0xC0, 0x2A, 0x00, 0x00, 0x00])
            + bytes([0xF4]))
    return executable_fixture(code)


def state(cpu):
    return (dict(cpu.regs), dict(cpu.flags), cpu.rip, cpu.tsc, cpu.halted)


@unittest.skipIf(load_library() is None, SKIP)
class NativeRunnerTests(unittest.TestCase):
    def run_pe(self, data, backend):
        image = parse_pe(bytes(data))
        return create_pe_cpu(image, backend=backend)

    def test_backend_native_matches_the_interpreter(self):
        data = counting_fixture()
        plain = self.run_pe(data, "interpreter")
        native = self.run_pe(data, "native")
        self.assertEqual(plain.run(100_000), native.run(100_000))
        self.assertEqual(state(plain), state(native))
        self.assertEqual(plain.regs["rax"], 42)
        self.assertEqual(native.regs["rax"], 42)
        self.assertEqual(native.native_runner.executed, 1003)

    def test_unknown_backend_is_rejected(self):
        with self.assertRaises(ValueError):
            self.run_pe(counting_fixture(), "turbo")

    def test_fallback_instructions_stay_interpreted(self):
        # CLD (0xFC) is outside both the recompiled and the native subset.
        code = bytes.fromhex("b82a000000"      # mov eax, 42
                             "fc"              # cld
                             "f4")
        data = executable_fixture(code)
        plain = self.run_pe(data, "interpreter")
        native = self.run_pe(data, "native")
        self.assertEqual(plain.run(1000), native.run(1000))
        self.assertEqual(state(plain), state(native))
        self.assertEqual(native.regs["rax"], 42)
        self.assertEqual(native.native_runner.fallbacks, 1)

    def test_native_run_stops_at_a_fault(self):
        from xpider_emu.memory import MemoryFault

        code = bytes.fromhex("488b03")         # mov rax, [rbx]
        data = executable_fixture(code + bytes([0xF4]))
        plain = self.run_pe(data, "interpreter")
        native = self.run_pe(data, "native")
        plain.regs["rbx"] = 0x9000
        native.regs["rbx"] = 0x9000
        with self.assertRaises(MemoryFault):
            plain.run(100)
        with self.assertRaises(MemoryFault):
            native.run(100)
        self.assertEqual(plain.rip, native.rip)
        self.assertEqual(plain.tsc, native.tsc)
        self.assertEqual(plain.last_instruction_address,
                         native.last_instruction_address)

    def test_divide_error_matches(self):
        from xpider_emu.cpu import DivideError

        code = bytes.fromhex("31c9" "f7f9")      # xor ecx, ecx ; idiv ecx
        data = executable_fixture(code + bytes([0xF4]))
        plain = self.run_pe(data, "interpreter")
        native = self.run_pe(data, "native")
        with self.assertRaises(DivideError):
            plain.run(100)
        with self.assertRaises(DivideError):
            native.run(100)
        self.assertEqual(plain.rip, native.rip)
        self.assertEqual(plain.tsc, native.tsc)
        self.assertEqual(native.native_runner.fallbacks, 1)


if __name__ == "__main__":
    unittest.main()
