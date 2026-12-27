"""Packed SSE precision changes across all engines and real SSE2."""
import platform
import random
import shutil
import struct
import sys
import unittest

from tests.test_sse_compare import CODE, DATA, OUTPUT, HIGH, cpu_for, select
from tests.test_sse41_extrema import backends
from tests import test_ssse3_horizontal
from xpider_emu import codegen
from xpider_emu.memory import MemoryFault


def expected(source, widen):
    if widen:
        results = []
        for raw in struct.unpack("<2I", source[:8]):
            if raw & 0x7f800000 == 0x7f800000 and raw & 0x7fffff:
                results.append(((raw >> 31) << 63) | 0x7ff8000000000000 |
                               ((raw & 0x7fffff) << 29))
            else:
                value, = struct.unpack("<f", struct.pack("<I", raw))
                results.append(struct.unpack("<Q", struct.pack("<d", value))[0])
        return struct.pack("<2Q", *results)
    results = []
    for raw in struct.unpack("<2Q", source):
        if raw & 0x7ff0000000000000 == 0x7ff0000000000000 and raw & 0xfffffffffffff:
            bits = ((raw >> 63) << 31) | 0x7fc00000 | ((raw & 0xfffffffffffff) >> 29)
        else:
            value, = struct.unpack("<d", struct.pack("<Q", raw))
            try:
                bits, = struct.unpack("<I", struct.pack("<f", value))
            except OverflowError:
                bits = ((raw >> 63) << 31) | 0x7f800000
        results.append(bits)
    return struct.pack("<4I", *results, 0, 0)


def vectors(widen):
    size, fraction, exponent = (32, 23, 8) if widen else (64, 52, 11)
    rng = random.Random(5050+size)
    masks = (0, 1, (1 << (fraction-1))-1, 1 << (fraction-1), (1 << fraction)-1)
    values = [((i & 1) << (size-1)) | (i << fraction) | masks[i % len(masks)]
              for i in range(1 << exponent)]
    for e in (0, 1, (1 << exponent)-2, (1 << exponent)-1):
        for sign in (0, 1):
            values.extend((sign << (size-1)) | (e << fraction) | m for m in masks)
    if not widen:
        # Exact binary32 midpoint and its adjacent binary64 words, including
        # the transition at zero, subnormal/normal and overflow.
        for center in (0x3690000000000000, 0x380fffffe0000000,
                       0x3ff0000010000000, 0x47effffff0000000):
            for delta in (-1, 0, 1):
                values.extend((center+delta, (1 << 63) | (center+delta)))
    values += [rng.getrandbits(size) for _ in range(512)]
    if len(values) % 2:
        values.append(0)
    # Poison unused high source bytes in the widening case.
    return [struct.pack("<2I", a, b)+rng.randbytes(8) if widen else
            struct.pack("<2Q", a, b) for a, b in zip(values[::2], values[1::2])]


def program(widen, count):
    prefix = b"" if widen else b"\x66"
    code = bytearray()
    for i in range(count):
        disp = struct.pack("<I", i*16)
        code += bytes.fromhex("440f10b8")+disp
        code += prefix+bytes.fromhex("450f5acf")
        code += bytes.fromhex("440f118a")+struct.pack("<I", i*48)
        code += prefix+bytes.fromhex("440f5a88")+disp
        code += bytes.fromhex("440f118a")+struct.pack("<I", i*48+16)
        code += prefix+bytes.fromhex("450f5aff")
        code += bytes.fromhex("440f11ba")+struct.pack("<I", i*48+32)
    return bytes(code)+b"\xf4"


class PrecisionTests(unittest.TestCase):
    def test_all_engines_exponents_and_rounding(self):
        for widen in (False, True):
            sources = vectors(widen)
            for backend in backends():
                for offset in range(0, len(sources), 64):
                    batch = sources[offset:offset+64]
                    cpu = cpu_for(program(widen, len(batch)), b"".join(batch))
                    flags = dict(cpu.flags)
                    select(cpu, backend)
                    try:
                        steps = 7*len(batch)+1
                        self.assertEqual(cpu.run(1000), steps)
                        want = b"".join(expected(s, widen)*3 for s in batch)
                        self.assertEqual(cpu.memory.read(OUTPUT, len(want)), want)
                        self.assertEqual(cpu.flags, flags)
                        self.assertEqual((cpu.ymm_high[9], cpu.ymm_high[15]), (HIGH, HIGH))
                        if backend == "jit":
                            self.assertEqual(cpu.jit_runner.fallbacks, 0)
                        elif backend == "native":
                            self.assertEqual(cpu.native_runner.fallbacks, 0)
                        elif backend == "block":
                            self.assertEqual(cpu.native_runner.executed, steps-1)
                            self.assertEqual(cpu.native_runner.fallbacks, 1)
                    finally:
                        if cpu.native_runner is not None:
                            cpu.native_runner.close()

    def test_exact_unaligned_rip_and_sib_spans(self):
        for widen in (False, True):
            source = vectors(widen)[19]
            size = 8 if widen else 16
            prefix = b"" if widen else b"\x66"
            rip_start = prefix+bytes.fromhex("4c0f5a0d")
            rip = rip_start+struct.pack("<i", DATA+3-CODE-len(rip_start)-4)
            sib = prefix+bytes.fromhex("4e0f5a4c8010")
            for backend in backends():
                for code, pad in ((rip, 3), (sib, 28)):
                    for missing in range(size+1):
                        cpu = cpu_for(code+b"\xf4", bytes(pad)+source[:size-missing],
                                      pad+size-missing)
                        cpu.regs["r8"] = 3
                        cpu.xmm["xmm9"] = HIGH
                        flags = dict(cpu.flags)
                        select(cpu, backend)
                        try:
                            if missing:
                                with self.assertRaises(MemoryFault):
                                    cpu.run(10)
                                want = HIGH.to_bytes(16, "little")
                            else:
                                self.assertEqual(cpu.run(10), 2)
                                want = expected(source, widen)
                            self.assertEqual(cpu.xmm["xmm9"].to_bytes(16, "little"), want)
                            self.assertEqual(cpu.flags, flags)
                            self.assertEqual(cpu.ymm_high[9], HIGH)
                        finally:
                            if cpu.native_runner is not None:
                                cpu.native_runner.close()

    @unittest.skipUnless(codegen.available(), "native block emitter unavailable")
    def test_strict_ir_fields(self):
        for kind in (codegen.XMM_CVTPD2PS, codegen.XMM_CVTPS2PD):
            raw = codegen.xmm_alu(kind, 9, src=15)
            mem = codegen.xmm_alu(kind, 9, base=0)
            for bad in ((*raw[:4], 172<<16), (*raw[:4], 176<<16),
                        (*raw[:4], 256<<16), (raw[0], 16, *raw[2:]),
                        (raw[0], raw[1], 16, *raw[3:]),
                        (raw[0]|codegen.WIDTH_32, *raw[1:]),
                        (*raw[:3], 1, raw[4]), (*mem[:4], mem[4]|0x4000)):
                with self.assertRaises(codegen.BlockRejected):
                    codegen.compile_block([bad])

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64", "amd64") and
                         shutil.which("gcc"), "GNU x86-64 SSE2 oracle unavailable")
    def test_real_sse2(self):
        asm = [".text", ".globl products", "products:"]
        data, want = bytearray(), bytearray()
        for widen in (False, True):
            mnemonic = "cvtps2pd" if widen else "cvtpd2ps"
            for source in vectors(widen):
                at, out = len(data), len(want)
                data += source
                want += expected(source, widen)*3
                asm.extend((f"movups {at}(%rdi), %xmm15",
                            f"{mnemonic} %xmm15, %xmm9", f"movups %xmm9, {out}(%rsi)",
                            f"{mnemonic} {at}(%rdi), %xmm9", f"movups %xmm9, {out+16}(%rsi)",
                            f"{mnemonic} %xmm15, %xmm15", f"movups %xmm15, {out+32}(%rsi)"))
        asm.extend(("ret", '.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(
            self, asm, data, want, "sse2")
