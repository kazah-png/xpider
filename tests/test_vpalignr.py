"""VPALIGNR byte counts, lane locality and cross-engine agreement."""
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from xpider_emu import codegen
from xpider_emu.cpu import CPU
from xpider_emu.jit import BlockJit
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.native import load_library
from xpider_emu.native_runner import BlockRunner, NativeRunner

CODE, DATA, OUTPUT = 0x1000, 0x8000, 0xA000
LEFT, RIGHT = bytes(range(1, 33)), bytes(range(65, 97))
FORMS = ((128, False), (128, True), (256, False), (256, True))


def expected(bits, count):
    # Source two supplies the low bytes of each concatenation. No lane
    # borrows from another lane, even when crossing the 16-byte seam.
    result = bytearray()
    for start in range(0, bits // 8, 16):
        lane = RIGHT[start:start + 16] + LEFT[start:start + 16]
        result += (lane[count:count + 16] + bytes(16))[:16]
    return bytes(result).ljust(32, b"\0")


def program(bits, memory_form):
    vex = 0x71 if bits == 128 else 0x75
    code = bytearray()
    for n in range(256):
        code += bytes.fromhex("c5fc1008 c5fc105020")
        # Destination aliases source one for register form. For memory
        # form it is ymm2, whose old upper half is nonzero.
        code += bytes((0xC4, 0xE3, vex, 0x0F))
        code += bytes.fromhex("5020" if memory_form else "ca")
        code += bytes((n,))
        code += bytes.fromhex("c5fc1192" if memory_form else "c5fc118a")
        code += (32 * n).to_bytes(4, "little")
    return code + b"\xf4"


def machine(code, backend):
    memory = Memory()
    memory.map(CODE, 0x4000, "rx", code)
    memory.map(DATA, 0x1000, "r", b"!" + LEFT + RIGHT)
    memory.map(OUTPUT, 0x2000, "rw")
    cpu = CPU(memory, rip=CODE)
    cpu.regs["rax"], cpu.regs["rdx"] = DATA + 1, OUTPUT
    cpu.flags["cf"], cpu.flags["of"], cpu.flags["pf"] = True, True, True
    if backend == "jit":
        cpu.jit_runner = BlockJit(cpu)
    elif backend in ("native", "block"):
        cpu.native_runner = (NativeRunner if backend == "native" else BlockRunner)(cpu)
    return cpu


class AlignRightTests(unittest.TestCase):
    def check_backend(self, backend):
        for bits, memory_form in FORMS:
            with self.subTest(backend=backend, bits=bits, memory=memory_form):
                cpu = machine(program(bits, memory_form), backend)
                flags = dict(cpu.flags)
                try:
                    self.assertEqual(cpu.run(1100), 1025)
                    self.assertEqual(cpu.tsc, 1025)
                    oracle = b"".join(expected(bits, n) for n in range(256))
                    actual = cpu.memory.read(OUTPUT, 8192)
                    # Compare individual vectors so that the first wrong
                    # count is visible without dumping the entire buffer.
                    for count in range(256):
                        with self.subTest(count=count):
                            offset = count * 32
                            self.assertEqual(actual[offset:offset + 32],
                                             oracle[offset:offset + 32])
                    self.assertEqual(cpu.flags, flags)
                    if backend == "native":
                        self.assertEqual(cpu.native_runner.fallbacks, 0)
                    elif backend == "jit":
                        self.assertEqual(cpu.jit_runner.fallbacks, 0)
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
    def test_native_blocks(self):
        self.check_backend("block")

    def test_zero_result_still_requires_full_memory_operand(self):
        for bits in (128, 256):
            for backend in ("interpreter", "jit", "native", "block"):
                if backend == "native" and load_library() is None:
                    continue
                if backend == "block" and not codegen.available():
                    continue
                with self.subTest(bits=bits, backend=backend):
                    vex = 0x71 if bits == 128 else 0x75
                    cpu = machine(bytes((0xC4, 0xE3, vex, 0x0F, 0x00, 0xFF, 0xF4)),
                                  backend)
                    cpu.regs["rax"] = DATA + 0x1000 - bits // 8 + 1
                    cpu.xmm["xmm0"], cpu.ymm_high[0] = 123, 456
                    flags = dict(cpu.flags)
                    try:
                        with self.assertRaises(MemoryFault):
                            cpu.run(10)
                        self.assertEqual(cpu.xmm["xmm0"], 123)
                        self.assertEqual(cpu.ymm_high[0], 456)
                        self.assertEqual(cpu.flags, flags)
                    finally:
                        if cpu.native_runner is not None:
                            cpu.native_runner.close()

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64", "amd64") and
                         shutil.which("gcc"), "GNU x86-64 assembly oracle unavailable")
    def test_all_counts_match_hardware(self):
        assembly = [".text", ".globl alignments", "alignments:"]
        for group, (bits, memory_form) in enumerate(FORMS):
            kind = "xmm" if bits == 128 else "ymm"
            for n in range(256):
                assembly += ["vmovups (%rsi), %ymm1", "vmovups 32(%rsi), %ymm2"]
                source = "32(%rsi)" if memory_form else f"%{kind}2"
                dest = 2 if memory_form else 1
                assembly += [f"vpalignr ${n}, {source}, %{kind}1, %{kind}{dest}",
                             f"vmovups %ymm{dest}, {(group * 256 + n) * 32}(%rdi)"]
        assembly += ["vzeroupper", "ret", '.section .note.GNU-stack,"",@progbits']
        harness = """#include <stdio.h>
extern void alignments(unsigned char *, const unsigned char *);
int main(void) {
    if (!__builtin_cpu_supports("avx2")) return 77;
    unsigned char input[65] = {0,""" + ",".join(map(str, LEFT + RIGHT)) + """};
    unsigned char out[4 * 256 * 32];
    alignments(out, input + 1);
    return fwrite(out, 1, sizeof(out), stdout) == sizeof(out) ? 0 : 1;
}
"""
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work / "align.S").write_text("\n".join(assembly) + "\n")
            (work / "test.c").write_text(harness)
            subprocess.run(["gcc", "-march=x86-64", str(work / "test.c"),
                            str(work / "align.S"), "-o", str(work / "test")],
                           check=True, capture_output=True, timeout=30)
            result = subprocess.run([str(work / "test")], capture_output=True, timeout=30)
        if result.returncode == 77:
            self.skipTest("host AVX2 unavailable")
        self.assertEqual(result.returncode, 0, result.stderr)
        oracle = b"".join(expected(bits, n) for bits, _ in FORMS for n in range(256))
        self.assertEqual(result.stdout, oracle)


if __name__ == "__main__":
    unittest.main()
