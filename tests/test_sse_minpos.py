"""Unsigned horizontal word minima (legacy SSE4.1 and VEX.128)."""
import platform
import random
import shutil
import struct
import sys
import unittest

from tests import test_ssse3_horizontal
from tests.test_sse_compare import CODE, DATA, OUTPUT, HIGH, cpu_for, select
from xpider_emu import codegen
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault
from xpider_emu.native import load_library


def vectors():
    # Every nonempty subset of positions tied for minimum, including lane 7.
    for mask in range(1, 256):
        yield struct.pack("<8H", *(0x8000 if mask & (1 << i) else 0xFFFF
                                   for i in range(8)))
    for value in (0, 1, 0x7FFF, 0x8000, 0xFFFE, 0xFFFF):
        yield struct.pack("<8H", *([value] * 8))
    rng = random.Random(0x4138)
    for _ in range(2048):
        yield struct.pack("<8H", *(rng.randrange(65536) for _ in range(8)))


def expected(source):
    words = struct.unpack("<8H", source)
    position = sorted(range(8), key=lambda i: (words[i], i))[0]
    return struct.pack("<8H", words[position], position, 0, 0, 0, 0, 0, 0)


def backends():
    yield "interpreter"
    yield "jit"
    if load_library() is not None:
        yield "native"
    if codegen.available():
        yield "block"


def batch_program(batch, vex):
    rr, rm = (bytes.fromhex("c4427941"), bytes.fromhex("c4627941")) if vex else (
        bytes.fromhex("66450f3841"), bytes.fromhex("66440f3841"))
    code = bytearray()
    for i in range(len(batch)):
        at, out = i * 16, i * 48
        code += bytes.fromhex("440f10b8") + struct.pack("<i", at)
        code += rr + b"\xcf"  # xmm9,xmm15
        code += bytes.fromhex("440f118a") + struct.pack("<i", out)
        code += rm + b"\x88" + struct.pack("<i", at)
        code += bytes.fromhex("440f118a") + struct.pack("<i", out + 16)
        code += rr + b"\xff"  # xmm15,xmm15
        code += bytes.fromhex("440f11ba") + struct.pack("<i", out + 32)
    return code + b"\xf4"


class MinposTests(unittest.TestCase):
    def check_batches(self, backend, vex):
        all_vectors = list(vectors())
        for start in range(0, len(all_vectors), 64):
            batch = all_vectors[start:start + 64]
            cpu = cpu_for(batch_program(batch, vex), b"".join(batch))
            flags = dict(cpu.flags)
            select(cpu, backend)
            try:
                steps = 7 * len(batch) + 1
                self.assertEqual(cpu.run(1000), steps)
                want = b"".join(expected(s) * 3 for s in batch)
                self.assertEqual(cpu.memory.read(OUTPUT, len(want)), want)
                self.assertEqual(cpu.flags, flags)
                upper = 0 if vex else HIGH
                self.assertEqual((cpu.ymm_high[9], cpu.ymm_high[15]), (upper, upper))
                if backend == "jit":
                    self.assertEqual(cpu.jit_runner.fallbacks, 0)
                elif backend == "native":
                    self.assertEqual(cpu.native_runner.fallbacks, 0)
                elif backend == "block" and not vex:
                    self.assertEqual(cpu.native_runner.executed, steps - 1)
                    self.assertEqual(cpu.native_runner.fallbacks, 1)
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()

    def test_interpreter_and_python_jit(self):
        for backend in ("interpreter", "jit"):
            for vex in (False, True):
                self.check_batches(backend, vex)

    @unittest.skipIf(load_library() is None, "native core not built")
    def test_direct_native(self):
        for vex in (False, True):
            self.check_batches("native", vex)

    @unittest.skipUnless(codegen.available(), "native block emitter unavailable")
    def test_emitted_legacy_and_vex_fallback(self):
        for vex in (False, True):
            self.check_batches("block", vex)

    def test_exact_span_rip_sib_and_vex_w(self):
        source = struct.pack("<8H", 0xFFFE, 0x8000, 0x8001, 0x7FFF,
                             0x7FFF, 0x8001, 0xFFFF, 0x8000)
        for vex in (False, True):
            for w in (0, 0x80) if vex else (0,):
                rip = bytes((0xC4, 0x62, 0x79 | w, 0x41, 0x0D)) if vex else bytes.fromhex("66440f38410d")
                rip += struct.pack("<i", DATA + 3 - (CODE + len(rip) + 4))
                sib = bytes((0xC4, 0x22, 0x79 | w, 0x41, 0x4C, 0x80, 0x10)) if vex else bytes.fromhex("664e0f38414c8010")
                for code, pad in ((rip, 3), (sib, 28)):
                    for short in (0, 1):
                        for backend in backends():
                            cpu = cpu_for(code + b"\xf4", bytes(pad) + source[:16-short], pad+16-short)
                            cpu.regs["r8"] = 3
                            cpu.xmm["xmm9"] = HIGH
                            flags = dict(cpu.flags)
                            select(cpu, backend)
                            try:
                                if short:
                                    with self.assertRaises(MemoryFault):
                                        cpu.run(10)
                                else:
                                    self.assertEqual(cpu.run(10), 2)
                                result = HIGH.to_bytes(16, "little") if short else expected(source)
                                self.assertEqual(cpu.xmm["xmm9"].to_bytes(16, "little"), result)
                                self.assertEqual(cpu.ymm_high[9], HIGH if short or not vex else 0)
                                self.assertEqual(cpu.flags, flags)
                            finally:
                                if cpu.native_runner is not None:
                                    cpu.native_runner.close()

    def test_reserved_encodings_do_not_read_memory(self):
        for prefix in (bytes.fromhex("440f38"), bytes.fromhex("f2440f38"),
                       bytes.fromhex("f3440f38"), bytes.fromhex("c46275"),
                       bytes.fromhex("c4627d"), bytes.fromhex("c46278")):
            for backend in backends():
                cpu = cpu_for(prefix + b"\x41\x08\xf4")
                cpu.regs["rax"] = 0xDEADBEEF
                cpu.xmm["xmm9"] = HIGH
                flags = dict(cpu.flags)
                select(cpu, backend)
                try:
                    with self.assertRaises(UnsupportedInstruction):
                        cpu.run(10)
                    self.assertEqual(cpu.xmm["xmm9"], HIGH)
                    self.assertEqual(cpu.ymm_high[9], HIGH)
                    self.assertEqual(cpu.flags, flags)
                finally:
                    if cpu.native_runner is not None:
                        cpu.native_runner.close()

    @unittest.skipUnless(codegen.available(), "native block emitter unavailable")
    def test_strict_ir_fields(self):
        raw = codegen.xmm_alu(codegen.XMM_MINPOSUW, 9, src=15)
        mem = codegen.xmm_alu(codegen.XMM_MINPOSUW, 9, base=0)
        for bad in ((*raw[:4], 172 << 16), (*raw[:4], 176 << 16),
                    (*raw[:4], 256 << 16), (raw[0], 16, *raw[2:]),
                    (raw[0], raw[1], 16, *raw[3:]),
                    (raw[0] | codegen.WIDTH_32, *raw[1:]),
                    (*raw[:3], 1, raw[4]), (*mem[:4], mem[4] | 0x4000)):
            with self.assertRaises(codegen.BlockRejected):
                codegen.compile_block([bad])

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64", "amd64") and
                         shutil.which("gcc"), "GNU x86-64 oracle unavailable")
    def test_host_sse41(self):
        for mnemonic, feature in (("phminposuw", "sse4.1"), ("vphminposuw", "avx")):
            asm = [".text", ".globl products", "products:"]
            data, want = bytearray(), bytearray()
            for source in vectors():
                at, out = len(data), len(want)
                data += source
                want += expected(source)
                asm.extend((f"movups {at}(%rdi), %xmm15",
                            f"{mnemonic} %xmm15, %xmm9",
                            f"movups %xmm9, {out}(%rsi)"))
            asm.extend(("ret", '.section .note.GNU-stack,"",@progbits'))
            test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(
                self, asm, data, want, feature)
