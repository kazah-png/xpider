"""Legacy PALIGNR: complete byte counts, emitted code and hardware oracle."""
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_vpalignr import machine, CODE, DATA, OUTPUT, LEFT, RIGHT
from tests.test_vpshuf import available_backends
from xpider_emu import codegen
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault
from xpider_emu.native import load_library

UPPER = 0x13579BDF2468ACE0F0E1D2C3B4A59687
FORMS = ("self", "register", "memory")


def expected(count, first=LEFT[:16], second=RIGHT[:16]):
    return (second + first + bytes(256))[count:count + 16].ljust(16, b"\0")


def program(form):
    code = bytearray()
    for count in range(256):
        code += bytes.fromhex("440f1010 440f106820")
        if form == "memory":
            code += bytes.fromhex("66440f3a0f5020")
        else:
            code += bytes.fromhex("66450f3a0fd2" if form == "self" else "66450f3a0fd5")
        code += bytes((count,))
        code += bytes.fromhex("440f1192") + (16 * count).to_bytes(4, "little")
    return code + b"\xf4"


class LegacyAlignRightTests(unittest.TestCase):
    def assert_direct(self, cpu, backend, count):
        if backend == "jit":
            self.assertEqual(cpu.jit_runner.fallbacks, 0)
        elif backend == "native":
            self.assertEqual(cpu.native_runner.fallbacks, 0)
        elif backend == "block":
            self.assertEqual(cpu.native_runner.fallbacks, 1)
            self.assertEqual(cpu.native_runner.executed, count)

    def check_backend(self, backend):
        for form in FORMS:
            with self.subTest(backend=backend, form=form):
                cpu = machine(program(form), backend)
                cpu.ymm_high[10], cpu.ymm_high[13] = UPPER, UPPER ^ 0x1234
                flags = dict(cpu.flags)
                try:
                    self.assertEqual(cpu.run(1100), 1025)
                    self.assertEqual(cpu.tsc, 1025)
                    second = LEFT[:16] if form == "self" else RIGHT[:16]
                    self.assertEqual(cpu.memory.read(OUTPUT, 4096),
                                     b"".join(expected(n, second=second) for n in range(256)))
                    self.assertEqual(cpu.xmm["xmm13"], int.from_bytes(RIGHT[:16], "little"))
                    self.assertEqual(cpu.ymm_high[10], UPPER)
                    self.assertEqual(cpu.ymm_high[13], UPPER ^ 0x1234)
                    self.assertEqual(cpu.flags, flags)
                    self.assert_direct(cpu, backend, 1024)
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
    def test_emitted_blocks(self):
        self.check_backend("block")

    def test_rip_sib_and_exact_memory_permissions(self):
        disp = (DATA+33-(CODE+11)).to_bytes(4, "little", signed=True)
        for backend in available_backends():
            for code, mode in (
                (bytes.fromhex("664c0f3a0f15") + disp + b"\x1f\xf4", "rip"),
                (bytes.fromhex("664f0f3a0f545ce01ff4"), "sib"),
                (bytes.fromhex("66440f3a0f101ff4"), "exact"),
                (bytes.fromhex("66440f3a0f10fff4"), "short"),
                (bytes.fromhex("66440f3a0f10fff4"), "split"),
                (bytes.fromhex("66440f3a0f10fff4"), "execute"),
                (bytes.fromhex("440f3a0f10fff4"), "unprefixed"),
            ):
                with self.subTest(backend=backend, mode=mode):
                    cpu = machine(code, backend)
                    cpu.xmm["xmm10"], cpu.ymm_high[10] = int.from_bytes(LEFT[:16], "little"), UPPER
                    flags = dict(cpu.flags)
                    if mode == "sib":
                        cpu.regs["r12"], cpu.regs["r11"] = DATA+33, 16
                    elif mode not in ("rip", "unprefixed"):
                        address = 0xD000
                        cpu.regs["rax"] = address
                        if mode == "split":
                            cpu.memory.map(address, 8, "r", RIGHT[:8])
                            cpu.memory.map(address+8, 8, "r", RIGHT[8:16])
                        else:
                            size = 15 if mode == "short" else 16
                            cpu.memory.map(address, size, "x" if mode == "execute" else "r",
                                           RIGHT[:size])
                    try:
                        if mode in ("rip", "sib", "exact"):
                            self.assertEqual(cpu.run(10), 2)
                            self.assertEqual(cpu.xmm["xmm10"].to_bytes(16, "little"), expected(31))
                            self.assert_direct(cpu, backend, 1)
                        else:
                            with self.assertRaises(UnsupportedInstruction if mode == "unprefixed" else MemoryFault):
                                cpu.run(10)
                            self.assertEqual(cpu.xmm["xmm10"], int.from_bytes(LEFT[:16], "little"))
                        self.assertEqual(cpu.ymm_high[10], UPPER)
                        self.assertEqual(cpu.flags, flags)
                    finally:
                        if cpu.native_runner is not None:
                            cpu.native_runner.close()

    @unittest.skipUnless(codegen.available(), "native block emitter unavailable")
    def test_raw_ir_rejects_bad_register_mode_and_address_flags(self):
        for count in (-1, 256, False):
            with self.assertRaises(ValueError):
                codegen.xmm_alignr(0, count, src=1)
        raw = codegen.xmm_alignr(0, 17, src=1)
        for invalid in ((*raw[:4], 0x100 << 16),
                        (raw[0], 16, *raw[2:]),
                        (raw[0], raw[1], 16, *raw[3:]),
                        (*raw[:4], raw[4] | 1)):
            with self.assertRaises(codegen.BlockRejected):
                codegen.compile_block([invalid])
        mem = codegen.xmm_alignr(0, 255, base=0)
        for invalid in ((*mem[:4], mem[4] | 0x4000),
                        (*mem[:4], mem[4] | (0x100 << 16))):
            with self.assertRaises(codegen.BlockRejected):
                codegen.compile_block([invalid])

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64", "amd64") and
                         shutil.which("gcc"), "GNU x86-64 SSSE3 oracle unavailable")
    def test_all_counts_match_hardware(self):
        assembly = [".text", ".globl alignments", "alignments:"]
        for group, form in enumerate(FORMS):
            source = {"self": "%xmm10", "register": "%xmm13", "memory": "16(%rsi)"}[form]
            for count in range(256):
                assembly += ["movups (%rsi), %xmm10", "movups 16(%rsi), %xmm13",
                             f"palignr ${count}, {source}, %xmm10",
                             f"movups %xmm10, {(group * 256 + count) * 16}(%rdi)"]
        assembly += ["ret", '.section .note.GNU-stack,"",@progbits']
        harness = """#include <stdio.h>
extern void alignments(unsigned char *, const unsigned char *);
int main(void) {
    if (!__builtin_cpu_supports("ssse3")) return 77;
    _Alignas(16) unsigned char input[32] = {""" + ",".join(map(str, LEFT[:16] + RIGHT[:16])) + """};
    unsigned char out[3 * 256 * 16];
    alignments(out, input);
    return fwrite(out, 1, sizeof(out), stdout) == sizeof(out) ? 0 : 1;
}
"""
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work / "test.s").write_text("\n".join(assembly) + "\n")
            (work / "main.c").write_text(harness)
            subprocess.run(["gcc", str(work / "main.c"), str(work / "test.s"),
                            "-o", str(work / "oracle")], check=True, capture_output=True)
            result = subprocess.run([str(work / "oracle")], capture_output=True)
            if result.returncode == 77:
                self.skipTest("SSSE3 unavailable on host")
            self.assertEqual(result.returncode, 0, result.stderr)
            expected_bytes = b"".join(expected(n, second=LEFT[:16] if form == "self" else RIGHT[:16])
                                      for form in FORMS for n in range(256))
            self.assertEqual(result.stdout, expected_bytes)
