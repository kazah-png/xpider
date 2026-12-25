"""Cross-engine signed SSE2 packed comparisons and a real x86-64 oracle."""

import itertools
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from xpider_emu import codegen
from xpider_emu.cpu import CPU, UnsupportedInstruction
from xpider_emu.jit import BlockJit
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.native import load_library
from xpider_emu.native_runner import BlockRunner, NativeRunner

CODE, DATA, OUTPUT = 0x1000, 0x10000, 0x20000
HIGH = 0xFEDCBA9876543210ABCDEF1234567890
CASES = ((0x64, 8, "pcmpgtb"), (0x65, 16, "pcmpgtw"), (0x66, 32, "pcmpgtd"))


def inputs(bits):
    # Every signed boundary combination, equality, reversed sign, and values
    # differing by a single bit. Fill every lane in both 64-bit halves.
    minimum, maximum = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    values = (minimum, minimum + 1, -2, -1, 0, 1, 2, maximum - 1, maximum)
    pairs = list(itertools.product(values, repeat=2))
    lanes = 128 // bits
    pairs += [(0, 0)] * (-len(pairs) % lanes)
    width = bits // 8
    for start in range(0, len(pairs), lanes):
        group = pairs[start:start + lanes]
        left = b"".join(a.to_bytes(width, "little", signed=True) for a, _ in group)
        right = b"".join(b.to_bytes(width, "little", signed=True) for _, b in group)
        expected = b"".join(bytes([255 if a > b else 0]) * width for a, b in group)
        yield left, right, expected


def guest_program(opcode, groups):
    code = bytearray()
    for i in range(len(groups)):
        a, b = 32 * i, 32 * i + 16
        code += bytes.fromhex("440f1088") + a.to_bytes(4, "little")  # xmm9,[rax+a]
        code += bytes.fromhex("440f10b8") + b.to_bytes(4, "little")  # xmm15,[rax+b]
        code += bytes((0x66, 0x45, 0x0F, opcode, 0xCF))  # xmm9,xmm15
        code += bytes.fromhex("440f118a") + (48 * i).to_bytes(4, "little")
        code += bytes.fromhex("440f1088") + a.to_bytes(4, "little")
        code += bytes((0x66, 0x44, 0x0F, opcode, 0x88)) + b.to_bytes(4, "little")
        code += bytes.fromhex("440f118a") + (48 * i + 16).to_bytes(4, "little")
        code += bytes((0x66, 0x45, 0x0F, opcode, 0xFF))  # xmm15,xmm15
        code += bytes.fromhex("440f11ba") + (48 * i + 32).to_bytes(4, "little")
    return code + b"\xf4"


def cpu_for(code, data=b"", data_size=0x1000):
    memory = Memory()
    memory.map(CODE, 0x4000, "rx", code)
    memory.map(DATA, data_size, "r", data)
    memory.map(OUTPUT, 0x1000, "rw")
    cpu = CPU(memory, rip=CODE)
    cpu.regs["rax"], cpu.regs["rdx"] = DATA, OUTPUT
    cpu.ymm_high[9] = cpu.ymm_high[15] = HIGH
    cpu.flags["cf"], cpu.flags["of"], cpu.flags["pf"] = True, True, True
    return cpu


def select(cpu, backend):
    if backend == "jit":
        cpu.jit_runner = BlockJit(cpu)
    elif backend in ("native", "block"):
        cpu.native_runner = (NativeRunner if backend == "native" else BlockRunner)(cpu)


class SignedCompareTests(unittest.TestCase):
    def check_backend(self, backend):
        for opcode, bits, mnemonic in CASES:
            groups = list(inputs(bits))
            data = b"".join(a + b for a, b, _ in groups)
            cpu = cpu_for(guest_program(opcode, groups), data)
            flags = dict(cpu.flags)
            select(cpu, backend)
            try:
                steps = len(groups) * 9 + 1
                self.assertEqual(cpu.run(1000), steps)
                expected = b"".join(c * 2 + bytes(16) for _, _, c in groups)
                self.assertEqual(cpu.memory.read(OUTPUT, len(expected)), expected,
                                 (backend, mnemonic))
                self.assertEqual(cpu.flags, flags)
                self.assertEqual((cpu.ymm_high[9], cpu.ymm_high[15]), (HIGH, HIGH))
                if backend == "jit":
                    self.assertEqual(cpu.jit_runner.fallbacks, 0)
                elif backend == "native":
                    self.assertEqual(cpu.native_runner.fallbacks, 0)
                elif backend == "block":
                    self.assertEqual(cpu.native_runner.fallbacks, 1)
                    self.assertEqual(cpu.native_runner.executed, steps - 1)
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()

    def test_interpreter_and_python_jit(self):
        for backend in ("interpreter", "jit"):
            self.check_backend(backend)

    @unittest.skipIf(load_library() is None, "native core not built")
    def test_native(self):
        self.check_backend("native")

    @unittest.skipUnless(codegen.available(), "native block emitter unavailable")
    def test_blocks(self):
        self.check_backend("block")

    def test_rejected_prefixes_and_short_memory_do_not_change_destinations(self):
        for op, _, _ in CASES:
            for prefix in (b"", b"\xf2", b"\xf3", b"\x66"):
                # The valid 66 memory form reaches the boundary check; all
                # others are unsupported MMX or reserved prefix forms.
                code = prefix + bytes((0x44, 0x0F, op, 0x08, 0xF4))
                fault = MemoryFault if prefix == b"\x66" else UnsupportedInstruction
                for backend in ("interpreter", "jit", "native", "block"):
                    if backend == "native" and load_library() is None:
                        continue
                    if backend == "block" and not codegen.available():
                        continue
                    cpu = cpu_for(code, bytes(15), 15)
                    value = 0xDEADBEEF1234567887654321FEEDFACE
                    cpu.xmm["xmm9"] = value
                    flags = dict(cpu.flags)
                    select(cpu, backend)
                    try:
                        with self.assertRaises(fault):
                            cpu.run(10)
                        self.assertEqual(cpu.xmm["xmm9"], value)
                        self.assertEqual(cpu.ymm_high[9], HIGH)
                        self.assertEqual(cpu.flags, flags)
                    finally:
                        if cpu.native_runner is not None:
                            cpu.native_runner.close()

    @unittest.skipUnless(codegen.available(), "native block emitter unavailable")
    def test_reserved_and_out_of_range_kind_bits_remain_invalid(self):
        for kind in (15, 16, 31, 47, 63, 80, 88, 104, 128):
            with self.assertRaises(ValueError):
                codegen.xmm_alu(kind, 0, src=1)
            raw = codegen.operation(codegen.XMM_ALU_REG, dst=0, src=1)
            with self.assertRaises(codegen.BlockRejected):
                codegen.compile_block([(*raw[:4], kind << codegen.ADDRESS_KIND_SHIFT)])

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64", "amd64") and
                         shutil.which("gcc"), "GNU x86-64 assembly oracle unavailable")
    def test_real_sse2_register_memory_and_self_alias(self):
        # The native oracle uses baseline x86-64 SSE2, with aligned m128
        # operands, not the emulator's relaxed-alignment extension.
        asm = [".text", ".globl compare", "compare:"]
        expected = bytearray()
        data = bytearray()
        index = 0
        for _, bits, mnemonic in CASES:
            for a, b, output in inputs(bits):
                at, out = len(data), len(expected)
                data += a + b
                expected += output * 2 + bytes(16)
                asm.extend((f"movups {at}(%rdi), %xmm9", f"movups {at + 16}(%rdi), %xmm15",
                            f"{mnemonic} %xmm15, %xmm9", f"movups %xmm9, {out}(%rsi)",
                            f"movups {at}(%rdi), %xmm9", f"{mnemonic} {at + 16}(%rdi), %xmm9",
                            f"movups %xmm9, {out + 16}(%rsi)",
                            f"{mnemonic} %xmm15, %xmm15", f"movups %xmm15, {out + 32}(%rsi)"))
                index += 1
        asm.extend(("ret", '.section .note.GNU-stack,"",@progbits'))
        self.assertGreater(index, 20)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "compare.S").write_text("\n".join(asm) + "\n")
            (root / "main.c").write_text(
                '#include <stdio.h>\n'
                'extern void compare(const unsigned char*, unsigned char*);\n'
                f'_Alignas(16) static unsigned char data[{len(data)}];\n'
                f'static unsigned char output[{len(expected)}];\n'
                'int main(void) { if (fread(data,1,sizeof data,stdin)!=sizeof data) return 1;'
                ' compare(data,output); return fwrite(output,1,sizeof output,stdout)!=sizeof output; }\n')
            subprocess.run(["gcc", "-march=x86-64", str(root / "main.c"),
                            str(root / "compare.S"), "-o", str(root / "compare")], check=True)
            result = subprocess.run([str(root / "compare")], input=bytes(data),
                                    capture_output=True, check=True)
        self.assertEqual(result.stdout, bytes(expected))
