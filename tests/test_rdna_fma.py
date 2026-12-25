"""One-rounding binary32 FMA with a separate rational nearest-value oracle."""
import itertools
import math
import random
import struct
import unittest
from fractions import Fraction

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END, MASK
from tests.test_rdna_ternary import ternary, LOAD_TRIPLES, data_for
from xpider_emu import codegen
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

OP = 331
INF = 0x7F800000
NAN = 0x7FC00000
SIGN = 0x80000000


def f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def reference(a, b, c):
    x, y, z = (f32(v) for v in (a, b, c))
    if any(not math.isfinite(v) for v in (x, y, z)):
        # Host double arithmetic is exact for special values; finite
        # binary32 products cannot overflow double precision.
        special = x*y+z
        return NAN if math.isnan(special) else bits(special)
    value = Fraction(x)*Fraction(y)+Fraction(z)
    if value == 0:
        return bits(x*y+z) if (x == 0 or y == 0) and z == 0 else 0
    sign = SIGN if value < 0 else 0
    value = abs(value)
    # Binary search the ordered positive *encodings*, not a significand
    # decomposition. Treat 2**128 as the hypothetical next finite value
    # (ties at the overflow midpoint round to infinity).
    lo, hi = 0, INF
    while hi-lo > 1:
        mid = (lo+hi)//2
        if Fraction(f32(mid)) <= value:
            lo = mid
        else:
            hi = mid
    lower = Fraction(f32(lo))
    upper = Fraction(2**128) if hi == INF else Fraction(f32(hi))
    distance_low, distance_high = value-lower, upper-value
    selected = hi if distance_high < distance_low or (distance_high == distance_low and lo & 1) else lo
    return sign | selected


def run(triples, dst=0, suffix=()):
    code = [*LOAD_TRIPLES, *ternary(OP, dst, 260, 261, 262), *suffix]
    if dst:
        code.append(unary(1, 0, 256+dst))
    code.append(END)
    padded = list(triples) + [(0, 0, 0)] * (32-len(triples))
    return execute_wave32(words(*code), global_data=data_for(padded))[:len(triples)]


class FmaWaveTests(unittest.TestCase):
    def test_seeded_and_special_values_against_rational_oracle(self):
        edges = (0, SIGN, 1, SIGN|1, 3, 0x007FFFFF, 0x00800000,
                 0x3F000000, 0x3F800000, 0x3F800001, 0xBF800000,
                 0x7F7FFFFF, 0xFF7FFFFF, INF, SIGN|INF, NAN, 0xFF812345)
        triples = list(itertools.product(edges, repeat=3))
        rng = random.Random(331)
        triples += [tuple(rng.getrandbits(32) for _ in range(3)) for _ in range(2048)]
        for start in range(0, len(triples), 32):
            batch = triples[start:start+32]
            self.assertEqual(run(batch), tuple(reference(*triple) for triple in batch),
                             start)

    def test_midpoint_double_rounding_and_cancellation(self):
        cases = [
            # Binary64 loses the tiny negative addend and rounds the
            # product midpoint up. Exact FMA rounds just below it down.
            ((0x3f800001, 0x3fc00000, 0x80000001), 0x3fc00001),
            ((0x3f800001, 0x3fc00000, 0), 0x3fc00002),
            ((0x7f7fffff, 0x40000000, 0xff7fffff), 0x7f7fffff),
            ((0x3f800001, 0x3f7ffffe, 0xbf800000), 0xa8800000),
            ((1, 0x3f000000, 0), 0),
            ((3, 0x3f000000, 0), 2),
            ((0x80000001, 0x3f000000, 0), SIGN),
            ((0x007fffff, 0x3f800000, 1), 0x00800000),
        ]
        for triple, expected in cases:
            self.assertEqual(reference(*triple), expected, triple)
        self.assertEqual(run([t for t, _ in cases]*4), tuple(v for _, v in cases)*4)

    def test_midpoints_across_normal_exponents(self):
        triples = []
        for exponent in range(1, 254):
            a = (exponent << 23) | 1
            for sign in (0, SIGN):
                for tiny in (1, SIGN|1):
                    triples.append((a|sign, 0x3fc00000, tiny))
        for start in range(0, len(triples), 32):
            batch = triples[start:start+32]
            self.assertEqual(run(batch), tuple(reference(*t) for t in batch), start)

    def test_aliases_and_exec_vcc(self):
        triples = [(bits(float(i)), 0x40000000, 0x3f800000) for i in range(32)]
        expected = tuple(reference(*triple) for triple in triples)
        for dst in (4, 5, 6, 31):
            self.assertEqual(run(triples, dst), expected)
        for mask in (0xAAAAAAAA, 0, 0x80000001):
            code = words(*LOAD_TRIPLES, 0x7D8C00C1,
                         0xBEFE03FF, mask, *ternary(OP, 0, 260, 261, 262),
                         0xBEFE03C1, 0x02000080, END)
            self.assertEqual(execute_wave32(code, global_data=data_for(triples)),
                             tuple(v if mask & (1<<i) else i for i,v in enumerate(expected)))

    def test_scalar_inline_and_shared_literal(self):
        val = 0x3fc00000
        for sels, actual, suffix in (
                ((31, 242, 255), (val, 0x3f800000, val), (val,)),
                ((255, 255, 256), (val, val, None), (val,)),
                ((126, 128, 106), (MASK, 0, MASK), ()),
                ((246, 243, 244), (0x40800000, 0xbf800000, 0x40000000), ())):
            code = words(0xBE9F03FF, val, 0x7D8C00C1,
                         *ternary(OP, 0, *sels), *suffix, END)
            self.assertEqual(execute_wave32(code),
                             tuple(reference(*(i if v is None else v for v in actual))
                                   for i in range(32)))

    def test_modifiers_selectors_and_branch_boundaries(self):
        first, second = ternary(OP, 0, 256, 257, 258)
        for bit in range(8,16):
            with self.assertRaises(WaveProgramError):
                execute_wave32(words(first | 1<<bit, second, END))
        for bit in range(27,32):
            with self.assertRaises(WaveProgramError):
                execute_wave32(words(first, second | 1<<bit, END))
        for dst, sels in ((32,(256,257,258)), (0,(288,257,258)), (0,(1,2,3)),
                          (0,(256,249,258))):
            with self.assertRaises(WaveProgramError):
                execute_wave32(words(*ternary(OP, dst, *sels), END))
        with self.assertRaisesRegex(WaveProgramError,"operand word"):
            execute_wave32(words(first))
        with self.assertRaisesRegex(WaveProgramError,"literal"):
            execute_wave32(words(*ternary(OP, 0, 255, 256, 257)))
        with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
            execute_wave32(words(0xBF820001, first, second, END))
        self.assertEqual(execute_wave32(words(0xBF820003,
                                           *ternary(OP, 0, 255, 256, 257),
                                           0x3f800000, END)), tuple(range(32)))


class FmaGuestTests(unittest.TestCase):
    def test_guest_draws_fused_gradient(self):
        output, data_offset = TEXTURE_OFFSET+128, TEXTURE_OFFSET+512
        shader = [*LOAD_TRIPLES, *ternary(OP, 3, 260, 261, 262),
                  unary(7, 0, 259), 0x380000FF, 0xFF000000, END]
        inputs = [(bits(float(i)), 0x40000000, 0x3f800000) for i in range(32)]
        commands = [CMD_RUN_WAVE32_BUFFER, TEXTURE_OFFSET, len(shader), output,
                    data_offset, 512, CMD_SET_TEXTURE, output, 32, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 32, 1, CMD_END]
        image = parse_pe(make_gpu_pe(commands))
        expected = words(*(0xff000000 | (2*i+1) for i in range(32)))
        for backend in ("interpreter","jit","native","block"):
            if backend == "native" and load_library() is None: continue
            if backend == "block" and not codegen.available(): continue
            cpu = create_pe_cpu(image, return_from_entry=True, gpu=True, backend=backend)
            try:
                write_commands(cpu.memory, shader, TEXTURE_ADDRESS)
                cpu.memory.write(VRAM_BASE+data_offset, data_for(inputs))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"], 1)
                self.assertEqual(cpu.memory.read(VRAM_BASE+output,128), expected)
                self.assertEqual(cpu.gpu.present()[:128], expected)
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()


if __name__ == "__main__":
    unittest.main()
