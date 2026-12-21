"""End-to-end checks for --backend native on a real PE image.

The native runner mirrors the guest memory into the C core, runs the blocks it
supports and hands everything else back to the interpreter, so a guest must end
in exactly the state the interpreter alone produces.
"""

import struct
import unittest

from tests.test_pe_loader import make_pe
from tests.test_pe_runner import executable_fixture
from xpider_emu import codegen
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

    @unittest.skipUnless(codegen.available(), "the block emitter is unavailable")
    def test_byte_swap_runs_in_all_backends(self):
        code = bytes.fromhex("41 0F C9 49 0F CF F4")   # bswap r9d; bswap r15; hlt
        states = []
        for backend in ("interpreter", "native", "block"):
            with self.subTest(backend=backend):
                cpu = self.run_pe(executable_fixture(code), backend)
                cpu.regs["r9"] = 0xDEADBEEF12345678
                cpu.regs["r15"] = 0x0102030405060708
                self.assertEqual(cpu.run(10), 3)
                self.assertEqual(cpu.regs["r9"], 0x78563412)
                self.assertEqual(cpu.regs["r15"], 0x0807060504030201)
                states.append(state(cpu))
                if backend == "native":
                    self.assertEqual(cpu.native_runner.fallbacks, 0)
                elif backend == "block":
                    self.assertEqual(cpu.native_runner.executed, 2)
        self.assertEqual(states[1:], [states[0], states[0]])

    @unittest.skipUnless(codegen.available(), "the block emitter is unavailable")
    def test_register_setcc_changes_only_its_byte(self):
        for encoding, name, shift in (
                ("0f 94 c3", "rbx", 0),        # BL
                ("0f 94 c4", "rax", 8),        # AH
                ("40 0f 94 c4", "rsp", 0),     # SPL, not AH
                ("41 0f 94 c4", "r12", 0)):    # R12B
            for zf in (False, True):
                with self.subTest(encoding=encoding, zf=zf):
                    data = executable_fixture(bytes.fromhex(encoding + " f4"))
                    states = []
                    for backend in ("interpreter", "native", "block"):
                        cpu = self.run_pe(data, backend)
                        if name != "rsp":
                            cpu.regs[name] = 0x1122334455667788
                        old = cpu.regs[name]
                        cpu.flags.update(zf=zf, cf=True, sf=True, of=True)
                        flags = dict(cpu.flags)
                        expected = (old & ~(0xFF << shift)) | (int(zf) << shift)
                        self.assertEqual(cpu.run(2), 2)
                        self.assertEqual(cpu.regs[name], expected)
                        self.assertEqual(cpu.flags, flags)
                        states.append(state(cpu))
                        if backend == "block":
                            self.assertEqual(cpu.native_runner.executed, 1)
                    self.assertEqual(states[1:], [states[0], states[0]])

    @unittest.skipUnless(codegen.available(), "the block emitter is unavailable")
    def test_register_cmov_keeps_flags_and_uses_the_destination_width(self):
        for width, prefix in ((32, "45"), (64, "4d")):
            for taken in (False, True):
                with self.subTest(width=width, taken=taken):
                    # cmovz r10d,r11d or cmovz r10,r11; hlt
                    data = executable_fixture(bytes.fromhex(prefix + " 0f 44 d3 f4"))
                    states = []
                    old = 0x11223344AABBCCDD
                    source = 0xDEADBEEF12345678
                    expected = (source if taken else old) & ((1 << width) - 1)
                    for backend in ("interpreter", "native", "block"):
                        cpu = self.run_pe(data, backend)
                        cpu.regs.update(r10=old, r11=source)
                        cpu.flags.update(zf=taken, cf=True, sf=True, of=True)
                        flags = dict(cpu.flags)
                        self.assertEqual(cpu.run(2), 2)
                        self.assertEqual(cpu.regs["r10"], expected)
                        self.assertEqual(cpu.regs["r11"], source)
                        self.assertEqual(cpu.flags, flags)
                        states.append(state(cpu))
                        if backend == "block":
                            self.assertEqual(cpu.native_runner.executed, 1)
                    self.assertEqual(states[1:], [states[0], states[0]])

    @unittest.skipUnless(codegen.available(), "the block emitter is unavailable")
    def test_cmp_memory_immediate_drives_branches_in_blocks(self):
        for prefix, immediate, raw in (
                (b"\x48\x83\x3d", b"\xff", b"\xff" * 8),
                (b"\x81\x3d", b"\x00\x00\x00\x80", b"\x00\x00\x00\x80"),
                (b"\x48\x81\x3d", b"\x00\x00\x00\x80",
                 b"\x00\x00\x00\x80\xff\xff\xff\xff")):
            for equal in (True, False):
                suffix = bytes.fromhex("75 06 b8 2a 00 00 00 f4 b8 00 00 00 00 f4")
                value = raw if equal else bytes((1,)) + raw[1:]
                code = prefix + struct.pack("<i", len(suffix)) + immediate + suffix + value
                data = executable_fixture(code)
                with self.subTest(prefix=prefix, equal=equal):
                    results = []
                    for backend in ("interpreter", "native", "block"):
                        cpu = self.run_pe(data, backend)
                        self.assertEqual(cpu.run(10), 4)
                        self.assertEqual(cpu.regs["rax"], 42 if equal else 0)
                        results.append(state(cpu))
                        if backend == "block":
                            self.assertEqual(cpu.native_runner.executed, 3)
                    self.assertEqual(results[1:], [results[0], results[0]])

    @unittest.skipUnless(codegen.available(), "the block emitter is unavailable")
    def test_memory_alu_flags_survive_a_following_load(self):
        # xor eax,eax; add eax,[rip+7]; mov ecx,[rip+1]; hlt; dd 1
        code = bytes.fromhex("31 c0 03 05 07 00 00 00 8b 0d 01 00 00 00 f4 01 00 00 00")
        plain = self.run_pe(executable_fixture(code), "interpreter")
        block = self.run_pe(executable_fixture(code), "block")
        self.assertEqual(plain.run(10), block.run(10))
        self.assertEqual(state(plain), state(block))
        self.assertEqual(block.regs["rax"], 1)
        self.assertFalse(block.flags["zf"])
        self.assertEqual(block.native_runner.executed, 3)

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
