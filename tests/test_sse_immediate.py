"""Cross-engine checks for the ten legacy SSE2 immediate shift forms."""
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
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.native_runner import BlockRunner, NativeRunner

CODE, DATA, OUTPUT = 0x1000, 0x8000, 0x9000
INPUT = bytes.fromhex("fffe018078563412efcdab907f008200")
HIGH = 0x123456789ABCDEF0FEDCBA9876543210
CASES = (
    (0x71, 2, 16, "right", "psrlw"), (0x71, 4, 16, "arith", "psraw"),
    (0x71, 6, 16, "left", "psllw"), (0x72, 2, 32, "right", "psrld"),
    (0x72, 4, 32, "arith", "psrad"), (0x72, 6, 32, "left", "pslld"),
    (0x73, 2, 64, "right", "psrlq"), (0x73, 6, 64, "left", "psllq"),
    (0x73, 3, 128, "right", "psrldq"), (0x73, 7, 128, "left", "pslldq"),
)


def expected(bits, direction, count):
    if bits == 128:
        count *= 8
    width = bits // 8
    result = bytearray()
    for offset in range(0, len(INPUT), width):
        value = int.from_bytes(INPUT[offset:offset + width], "little",
                               signed=direction == "arith")
        if direction == "left":
            value *= 2 ** count
        else:
            value //= 2 ** count
        result += (value % (2 ** bits)).to_bytes(width, "little")
    return bytes(result)


def guest_program(opcode, extension):
    code = bytearray()
    for count in range(256):
        code += bytes.fromhex("440f1008")  # MOVUPS xmm9,[rax]
        code += bytes((0x66, 0x41, 0x0F, opcode,
                       0xC0 | (extension << 3) | 1, count))
        code += bytes.fromhex("440f118a") + (16 * count).to_bytes(4, "little")
    return code + b"\xf4"


def cpu_for(code):
    memory = Memory()
    memory.map(CODE, 0x4000, "rx", code)
    memory.map(DATA, 0x1000, "r", INPUT)
    memory.map(OUTPUT, 0x1000, "rw")
    cpu = CPU(memory, rip=CODE)
    cpu.regs["rax"], cpu.regs["rdx"] = DATA, OUTPUT
    cpu.ymm_high[9] = HIGH
    cpu.flags["cf"], cpu.flags["of"], cpu.flags["pf"] = True, True, True
    return cpu


class ImmediateShiftTests(unittest.TestCase):
    def check_backend(self, backend):
        for opcode, extension, bits, direction, mnemonic in CASES:
            with self.subTest(backend=backend, mnemonic=mnemonic):
                cpu = cpu_for(guest_program(opcode, extension))
                flags = dict(cpu.flags)
                if backend == "jit":
                    cpu.jit_runner = BlockJit(cpu)
                elif backend in ("native", "block"):
                    cpu.native_runner = (NativeRunner if backend == "native" else BlockRunner)(cpu)
                try:
                    self.assertEqual(cpu.run(1000), 769)
                    self.assertEqual(cpu.tsc, 769)
                    actual = cpu.memory.read(OUTPUT, 4096)
                    oracle = b"".join(expected(bits, direction, n) for n in range(256))
                    self.assertEqual(actual, oracle)
                    self.assertEqual(cpu.ymm_high[9], HIGH)
                    self.assertEqual(cpu.flags, flags)
                    if backend == "jit":
                        self.assertEqual(cpu.jit_runner.fallbacks, 0)
                    elif backend == "native":
                        self.assertEqual(cpu.native_runner.fallbacks, 0)
                    elif backend == "block":
                        self.assertEqual(cpu.native_runner.fallbacks, 1)  # HLT only
                        self.assertEqual(cpu.native_runner.executed, 768)
                finally:
                    if cpu.native_runner is not None:
                        cpu.native_runner.close()

    def test_interpreter_and_python_jit_all_immediates(self):
        for backend in ("interpreter", "jit"):
            self.check_backend(backend)

    @unittest.skipIf(load_library() is None, "native core not built")
    def test_native_all_immediates(self):
        self.check_backend("native")

    @unittest.skipUnless(codegen.available(), "native block emitter unavailable")
    def test_native_blocks_all_immediates(self):
        self.check_backend("block")

    def test_invalid_memory_and_reserved_extensions_do_not_write(self):
        for code in (bytes.fromhex("660f711001"), bytes.fromhex("660f73e001"),
                     bytes.fromhex("0f71d001"), bytes.fromhex("f30f71d001")):
            for backend in ("interpreter", "jit", "native", "block"):
                if backend == "native" and load_library() is None:
                    continue
                if backend == "block" and not codegen.available():
                    continue
                with self.subTest(code=code.hex(), backend=backend):
                    cpu = cpu_for(code + b"\xf4")
                    cpu.regs["rax"] = OUTPUT
                    cpu.xmm["xmm0"] = int.from_bytes(INPUT, "little")
                    flags = dict(cpu.flags)
                    if backend == "jit":
                        cpu.jit_runner = BlockJit(cpu)
                    elif backend in ("native", "block"):
                        cpu.native_runner = (NativeRunner if backend == "native" else BlockRunner)(cpu)
                    try:
                        with self.assertRaises(UnsupportedInstruction):
                            cpu.run(10)
                        self.assertEqual(cpu.xmm["xmm0"], int.from_bytes(INPUT, "little"))
                        self.assertEqual(cpu.memory.read(OUTPUT, 16), bytes(16))
                        self.assertEqual(cpu.flags, flags)
                    finally:
                        if cpu.native_runner is not None:
                            cpu.native_runner.close()

    @unittest.skipUnless(codegen.available(), "native block emitter unavailable")
    def test_raw_shift_operations_reject_bad_count_or_kind(self):
        for kind, count in ((10, 0), (0, 256), (-1, 0), (0, -1)):
            with self.assertRaises(ValueError):
                codegen.xmm_shift(kind, 0, count)
        raw = codegen.xmm_shift(0, 0, 0)
        for malformed in ((*raw[:4], 10), (*raw[:3], 256, raw[4])):
            with self.assertRaises(codegen.BlockRejected):
                codegen.compile_block([malformed])

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64", "amd64") and
                         shutil.which("gcc"), "GNU x86-64 assembly oracle unavailable")
    def test_all_counts_match_real_sse2(self):
        assembly = [".text", ".globl shifts", "shifts:"]
        for group, (_, _, bits, direction, mnemonic) in enumerate(CASES):
            for count in range(256):
                assembly += ["movups (%rsi), %xmm9", f"{mnemonic} ${count}, %xmm9",
                             f"movups %xmm9, {(group * 256 + count) * 16}(%rdi)"]
        assembly += ["ret", '.section .note.GNU-stack,"",@progbits']
        harness = """#include <stdio.h>
extern void shifts(unsigned char *, const unsigned char *);
int main(void) {
    unsigned char input[16] = {""" + ",".join(map(str, INPUT)) + """};
    unsigned char out[10*256*16];
    shifts(out, input);
    return fwrite(out, 1, sizeof(out), stdout) == sizeof(out) ? 0 : 1;
}
"""
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work / "shifts.S").write_text("\n".join(assembly) + "\n")
            (work / "test.c").write_text(harness)
            subprocess.run(["gcc", "-march=x86-64", str(work / "test.c"),
                            str(work / "shifts.S"), "-o", str(work / "test")],
                           check=True, capture_output=True, timeout=30)
            result = subprocess.run([str(work / "test")], check=True,
                                    capture_output=True, timeout=30)
        oracle = b"".join(expected(bits, direction, count)
                          for _, _, bits, direction, _ in CASES for count in range(256))
        self.assertEqual(result.stdout, oracle)


if __name__ == "__main__":
    unittest.main()
