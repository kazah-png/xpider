"""VEX packed shuffles, exhaustive immediates and independent CPU oracle."""
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_vpalignr import machine, CODE, DATA, OUTPUT, LEFT
from xpider_emu import codegen
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault
from xpider_emu.native import load_library

NAMES = {1: "vpshufd", 2: "vpshufhw", 3: "vpshuflw"}
FORMS = tuple((prefix, bits, memory)
              for prefix in NAMES for bits in (128, 256) for memory in (False, True))


def expected(prefix, bits, count):
    result = bytearray()
    for start in range(0, bits // 8, 16):
        lane = LEFT[start:start + 16]
        if prefix == 1:
            block, width = lane, 4
        else:
            block, width = lane[8:] if prefix == 2 else lane[:8], 2
        # The immediate comprises four two-bit indices into the selected
        # four-element block. The unselected half is copied verbatim.
        digits = [(count // (4 ** i)) % 4 for i in range(4)]
        shuffled = b"".join(block[i * width:(i + 1) * width] for i in digits)
        result += (shuffled if prefix == 1 else lane[:8] + shuffled
                   if prefix == 2 else shuffled + lane[8:])
    return bytes(result).ljust(32, b"\0")


def program(prefix, bits, memory_form):
    vex = 0xF8 | prefix | (4 if bits == 256 else 0)
    code = bytearray()
    for count in range(256):
        code += bytes.fromhex("c5fc1008")  # load ymm1, including its high half
        code += bytes((0xC5, vex, 0x70, 0x08 if memory_form else 0xC9, count))
        code += bytes.fromhex("c5fc118a")  # store all of ymm1
        code += (32 * count).to_bytes(4, "little")
    return code + b"\xf4"


def available_backends():
    yield "interpreter"
    yield "jit"
    if load_library() is not None:
        yield "native"
    if codegen.available():
        yield "block"


class VexShuffleTests(unittest.TestCase):
    def check_backend(self, backend):
        for prefix, bits, memory_form in FORMS:
            with self.subTest(backend=backend, name=NAMES[prefix], bits=bits,
                              memory=memory_form):
                cpu = machine(program(prefix, bits, memory_form), backend)
                flags = dict(cpu.flags)
                try:
                    self.assertEqual(cpu.run(900), 769)
                    self.assertEqual(cpu.tsc, 769)
                    actual = cpu.memory.read(OUTPUT, 8192)
                    for count in range(256):
                        with self.subTest(count=count):
                            self.assertEqual(actual[count * 32:(count + 1) * 32],
                                             expected(prefix, bits, count))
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

    def test_three_byte_prefix_wig_high_registers_and_rip_relative(self):
        for backend in available_backends():
            for prefix in NAMES:
                for bits in (128, 256):
                    with self.subTest(backend=backend, prefix=prefix, bits=bits):
                        # C4 prefix, W=1 (ignored), destination xmm/ymm10,
                        # source xmm/ymm13, and distinct old destination.
                        vex = 0xF8 | prefix | (4 if bits == 256 else 0)
                        cpu = machine(bytes((0xC4, 0x41, vex, 0x70, 0xD5, 0x1B, 0xF4)),
                                      backend)
                        cpu.xmm["xmm13"] = int.from_bytes(LEFT[:16], "little")
                        cpu.ymm_high[13] = int.from_bytes(LEFT[16:], "little")
                        cpu.xmm["xmm10"], cpu.ymm_high[10] = 123, 456
                        flags = dict(cpu.flags)
                        try:
                            cpu.run(10)
                            actual = (cpu.xmm["xmm10"].to_bytes(16, "little") +
                                      cpu.ymm_high[10].to_bytes(16, "little"))
                            self.assertEqual(actual, expected(prefix, bits, 0x1B))
                            self.assertEqual(cpu.xmm["xmm13"], int.from_bytes(LEFT[:16], "little"))
                            self.assertEqual(cpu.ymm_high[13], int.from_bytes(LEFT[16:], "little"))
                            self.assertEqual(cpu.flags, flags)
                        finally:
                            if cpu.native_runner is not None:
                                cpu.native_runner.close()
                        disp = (DATA + 1 - (CODE + 9)).to_bytes(4, "little", signed=True)
                        cpu = machine(bytes((0xC5, vex, 0x70, 0x0D)) + disp + b"\x1b\xf4",
                                      backend)
                        try:
                            cpu.run(10)
                            actual = (cpu.xmm["xmm1"].to_bytes(16, "little") +
                                      cpu.ymm_high[1].to_bytes(16, "little"))
                            self.assertEqual(actual, expected(prefix, bits, 0x1B))
                        finally:
                            if cpu.native_runner is not None:
                                cpu.native_runner.close()

    def test_bad_vvvv_and_truncated_memory_leave_destination_unchanged(self):
        for backend in available_backends():
            for prefix in NAMES:
                for bits in (128, 256):
                    for invalid in (False, True):
                        with self.subTest(backend=backend, prefix=prefix, bits=bits,
                                          invalid_vvvv=invalid):
                            vex = (0xF0 if invalid else 0xF8) | prefix | (4 if bits == 256 else 0)
                            cpu = machine(bytes((0xC5, vex, 0x70, 0x08, 0x00, 0xF4)),
                                          backend)
                            cpu.regs["rax"] = DATA + 0x1000 - bits // 8 + 1
                            cpu.xmm["xmm1"], cpu.ymm_high[1] = 123, 456
                            flags = dict(cpu.flags)
                            try:
                                with self.assertRaises(UnsupportedInstruction if invalid else MemoryFault):
                                    cpu.run(10)
                                self.assertEqual(cpu.xmm["xmm1"], 123)
                                self.assertEqual(cpu.ymm_high[1], 456)
                                self.assertEqual(cpu.flags, flags)
                            finally:
                                if cpu.native_runner is not None:
                                    cpu.native_runner.close()

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64", "amd64") and
                         shutil.which("gcc"), "GNU x86-64 assembly oracle unavailable")
    def test_all_controls_match_hardware(self):
        assembly = [".text", ".globl shuffles", "shuffles:"]
        for group, (prefix, bits, memory_form) in enumerate(FORMS):
            kind = "xmm" if bits == 128 else "ymm"
            for count in range(256):
                assembly += ["vmovups (%rsi), %ymm1"]
                source = "(%rsi)" if memory_form else f"%{kind}1"
                assembly += [f"{NAMES[prefix]} ${count}, {source}, %{kind}1",
                             f"vmovups %ymm1, {(group * 256 + count) * 32}(%rdi)"]
        assembly += ["vzeroupper", "ret", '.section .note.GNU-stack,"",@progbits']
        harness = """#include <stdio.h>
extern void shuffles(unsigned char *, const unsigned char *);
int main(void) {
    if (!__builtin_cpu_supports("avx2")) return 77;
    unsigned char input[33] = {0,""" + ",".join(map(str, LEFT)) + """};
    unsigned char out[12 * 256 * 32];
    shuffles(out, input + 1);
    return fwrite(out, 1, sizeof(out), stdout) == sizeof(out) ? 0 : 1;
}
"""
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work / "shuffles.S").write_text("\n".join(assembly) + "\n")
            (work / "test.c").write_text(harness)
            subprocess.run(["gcc", "-march=x86-64", str(work / "test.c"),
                            str(work / "shuffles.S"), "-o", str(work / "test")],
                           check=True, capture_output=True, timeout=30)
            result = subprocess.run([str(work / "test")], capture_output=True, timeout=30)
        if result.returncode == 77:
            self.skipTest("host AVX2 unavailable")
        self.assertEqual(result.returncode, 0, result.stderr)
        oracle = b"".join(expected(prefix, bits, count)
                          for prefix, bits, _ in FORMS for count in range(256))
        self.assertEqual(result.stdout, oracle)


if __name__ == "__main__":
    unittest.main()
