"""Legacy SSE2 packed shuffles across interpreters and emitted blocks."""
from itertools import product
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_vpalignr import machine, CODE, DATA, OUTPUT, LEFT
from tests.test_vpshuf import expected, available_backends
from xpider_emu import codegen
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault
from xpider_emu.native import load_library

PREFIXES = {1: (0x66, "pshufd"), 2: (0xF3, "pshufhw"), 3: (0xF2, "pshuflw")}
FORMS = tuple(product(PREFIXES, ("self", "register", "memory")))
UPPER = 0x13579BDF2468ACE0F0E1D2C3B4A59687


def program(kind, form):
    prefix, _ = PREFIXES[kind]
    code = bytearray()
    for count in range(256):
        code += bytes.fromhex("440f1010" if form == "self" else "440f1028")
        rex, modrm = (0x44, 0x10) if form == "memory" else (
            0x45, 0xD2 if form == "self" else 0xD5)
        code += bytes((prefix, rex, 0x0F, 0x70, modrm, count))
        code += bytes.fromhex("440f1192") + (16*count).to_bytes(4, "little")
    return code + b"\xf4"


class LegacyShuffleTests(unittest.TestCase):
    def check_backend(self, backend):
        for kind, form in FORMS:
            with self.subTest(backend=backend, kind=kind, form=form):
                cpu = machine(program(kind, form), backend)
                cpu.ymm_high[10] = UPPER
                cpu.ymm_high[13] = UPPER ^ 0x1234
                flags = dict(cpu.flags)
                try:
                    self.assertEqual(cpu.run(900), 769)
                    self.assertEqual(cpu.tsc, 769)
                    actual = cpu.memory.read(OUTPUT, 4096)
                    oracle = b"".join(expected(kind, 128, n)[:16] for n in range(256))
                    self.assertEqual(actual, oracle)
                    self.assertEqual(cpu.ymm_high[10], UPPER)
                    self.assertEqual(cpu.ymm_high[13], UPPER ^ 0x1234)
                    self.assertEqual(cpu.flags, flags)
                    if form != "self":
                        self.assertEqual(cpu.xmm["xmm13"], int.from_bytes(LEFT[:16], "little"))
                    if backend == "jit":
                        self.assertEqual(cpu.jit_runner.fallbacks, 0)
                    elif backend == "native":
                        self.assertEqual(cpu.native_runner.fallbacks, 0)
                    elif backend == "block":
                        self.assertEqual(cpu.native_runner.fallbacks, 1)
                        self.assertEqual(cpu.native_runner.executed, 768)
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

    def test_rip_relative_end_includes_immediate_and_rex_w_is_ignored(self):
        for backend in available_backends():
            for kind, (prefix, _) in PREFIXES.items():
                with self.subTest(backend=backend, kind=kind):
                    # REX.W|R, RIP-relative m128; address is measured from
                    # the complete instruction, including the control byte.
                    disp = (DATA+1-(CODE+10)).to_bytes(4, "little", signed=True)
                    cpu = machine(bytes((prefix, 0x4C, 0x0F, 0x70, 0x15)) +
                                  disp + b"\x1b\xf4", backend)
                    cpu.ymm_high[10] = UPPER
                    try:
                        cpu.run(10)
                        self.assertEqual(cpu.xmm["xmm10"].to_bytes(16, "little"),
                                         expected(kind, 128, 0x1B)[:16])
                        self.assertEqual(cpu.ymm_high[10], UPPER)
                        if backend == "block":
                            self.assertEqual(cpu.native_runner.fallbacks, 1)
                            self.assertEqual(cpu.native_runner.executed, 1)
                        elif backend == "native":
                            self.assertEqual(cpu.native_runner.fallbacks, 0)
                        elif backend == "jit":
                            self.assertEqual(cpu.jit_runner.fallbacks, 0)
                    finally:
                        if cpu.native_runner is not None:
                            cpu.native_runner.close()

    def test_scaled_high_register_address_and_signed_displacement(self):
        for backend in available_backends():
            for kind, (prefix, _) in PREFIXES.items():
                with self.subTest(backend=backend, kind=kind):
                    # REX.WRXB: xmm10, [r12 + r11*2 - 32].
                    cpu = machine(bytes((prefix, 0x4F, 0x0F, 0x70, 0x54, 0x5C,
                                         0xE0, 0xE4, 0xF4)), backend)
                    cpu.regs["r12"], cpu.regs["r11"] = DATA+1, 16
                    cpu.ymm_high[10] = UPPER
                    try:
                        cpu.run(10)
                        self.assertEqual(cpu.xmm["xmm10"].to_bytes(16, "little"),
                                         expected(kind, 128, 0xE4)[:16])
                        self.assertEqual(cpu.ymm_high[10], UPPER)
                        if backend == "block":
                            self.assertEqual(cpu.native_runner.fallbacks, 1)
                            self.assertEqual(cpu.native_runner.executed, 1)
                        elif backend == "native":
                            self.assertEqual(cpu.native_runner.fallbacks, 0)
                        elif backend == "jit":
                            self.assertEqual(cpu.jit_runner.fallbacks, 0)
                    finally:
                        if cpu.native_runner is not None:
                            cpu.native_runner.close()

    def test_faulting_full_memory_read_and_unprefixed_mmx_are_atomic(self):
        for backend in available_backends():
            for prefix in (0x66, 0xF3, 0xF2, None):
                with self.subTest(backend=backend, prefix=prefix):
                    code = (bytes((prefix,)) if prefix else b"") + b"\x44\x0f\x70\x10\x00\xf4"
                    cpu = machine(code, backend)
                    cpu.regs["rax"] = DATA+0x1000-15
                    cpu.xmm["xmm10"], cpu.ymm_high[10] = 123, UPPER
                    flags = dict(cpu.flags)
                    try:
                        with self.assertRaises(MemoryFault if prefix else UnsupportedInstruction):
                            cpu.run(10)
                        self.assertEqual(cpu.xmm["xmm10"], 123)
                        self.assertEqual(cpu.ymm_high[10], UPPER)
                        self.assertEqual(cpu.flags, flags)
                    finally:
                        if cpu.native_runner is not None:
                            cpu.native_runner.close()

    @unittest.skipUnless(codegen.available(), "native block emitter unavailable")
    def test_raw_ir_rejects_bad_kind_control_and_register(self):
        for kind, count in ((3, 0), (0, 256), (-1, 0), (0, -1), (False, 0)):
            with self.assertRaises(ValueError):
                codegen.xmm_shuffle(kind, 0, count, src=1)
        raw = codegen.xmm_shuffle(0, 0, 17, src=1)
        for malformed in ((*raw[:4], 0x300 << 16), (*raw[:4], 0x400 << 16),
                          (raw[0], 16, *raw[2:]), (raw[0], raw[1], 16, *raw[3:])):
            with self.assertRaises(codegen.BlockRejected):
                codegen.compile_block([malformed])
        mem = codegen.xmm_shuffle(2, 0, 255, base=0)
        for malformed in ((*mem[:4], mem[4] | 0x4000),
                          (*mem[:4], mem[4] | (0x400 << 16))):
            with self.assertRaises(codegen.BlockRejected):
                codegen.compile_block([malformed])

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64", "amd64") and
                         shutil.which("gcc"), "GNU x86-64 SSE2 oracle unavailable")
    def test_every_control_matches_real_sse2(self):
        assembly = [".text", ".globl shuffles", "shuffles:"]
        for group, (kind, form) in enumerate(FORMS):
            _, mnemonic = PREFIXES[kind]
            for count in range(256):
                load = "%xmm10" if form == "self" else "%xmm13"
                source = {"self": "%xmm10", "register": "%xmm13", "memory": "(%rsi)"}[form]
                assembly += [f"movups (%rsi), {load}",
                             f"{mnemonic} ${count}, {source}, %xmm10",
                             f"movups %xmm10, {(group*256+count)*16}(%rdi)"]
        assembly += ["ret", '.section .note.GNU-stack,"",@progbits']
        harness = """#include <stdio.h>
extern void shuffles(unsigned char *, const unsigned char *);
int main(void) {
    _Alignas(16) unsigned char input[16] = {""" + ",".join(map(str, LEFT[:16])) + """};
    unsigned char out[9*256*16];
    shuffles(out, input);
    return fwrite(out, 1, sizeof(out), stdout) == sizeof(out) ? 0 : 1;
}
"""
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work / "shuffles.S").write_text("\n".join(assembly)+"\n")
            (work / "test.c").write_text(harness)
            subprocess.run(["gcc", "-march=x86-64", str(work/"test.c"),
                            str(work/"shuffles.S"), "-o", str(work/"test")],
                           check=True, capture_output=True, timeout=30)
            result = subprocess.run([str(work/"test")], check=True,
                                    capture_output=True, timeout=30)
        oracle = b"".join(expected(kind, 128, n)[:16]
                          for kind, _ in FORMS for n in range(256))
        self.assertEqual(result.stdout, oracle)
