"""Public gfx1030 FP32 integer rounding over the synthetic wave32 path."""
import random
import struct
import unittest
from fractions import Fraction

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

OPS = (33, 34, 35, 36)


def float_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def reference(op, bits):
    # Decode the raw IEEE word into an exact rational, independently of
    # the runtime's host-float rounding operations.
    sign = bits >> 31
    exponent = (bits >> 23) & 255
    mantissa = bits & 0x7FFFFF
    if exponent == 255:
        return 0x7FC00000 if mantissa else bits
    if exponent:
        mantissa |= 1 << 23
    magnitude = Fraction(mantissa) * Fraction(2) ** (max(exponent, 1) - 150)
    whole, remainder = divmod(magnitude.numerator, magnitude.denominator)
    if op == 34 and not sign and remainder:
        whole += 1
    elif op == 36 and sign and remainder:
        whole += 1
    elif op == 35:
        twice = 2 * remainder
        if twice > magnitude.denominator or (twice == magnitude.denominator and whole % 2):
            whole += 1
    return float_bits(float(whole)) | (sign << 31)


def vop2(op, dst, src0, src1):
    return (op << 25) | (dst << 17) | (src1 << 9) | src0


class RoundWaveTests(unittest.TestCase):
    def test_exact_oracle_all_exponents_signs_and_boundary_mantissas(self):
        mantissas = (0, 1, 0x3FFFFF, 0x400000, 0x400001, 0x7FFFFF)
        inputs = [(sign << 31) | (exp << 23) | mant
                  for sign in (0, 1) for exp in range(256) for mant in mantissas]
        rng = random.Random(0x7E21)
        inputs += [rng.getrandbits(32) for _ in range(512)]
        # 3,584 words include signed zeros, subnormals, halves and their
        # adjacent floats, large integral values, infinities and NaNs.
        for op in OPS:
            code = words(0x34020082, 0xDC308000, 0x007D0001,
                         unary(op, 0, 256), END)
            for start in range(0, len(inputs), 32):
                data = inputs[start:start + 32]
                expected = tuple(reference(op, v) for v in data)
                self.assertEqual(execute_wave32(code, global_data=words(*data)),
                                 expected, (op, start))

    def test_signed_zero_and_ties(self):
        values = (0.0, -0.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5,
                  3.5, -3.5, 0.4999999701976776, -0.4999999701976776,
                  0.5000000596046448, -0.5000000596046448, 8388607.5, -8388607.5)
        for op in OPS:
            for value in values:
                bits = float_bits(value)
                code = words(unary(op, 0, 255), bits, END)
                self.assertEqual(execute_wave32(code), (reference(op, bits),)*32)

    def test_masks_and_vcc_preserved(self):
        # Load actual FP32 values before alternating execution. Use saved
        # all-lane VCC to select the result after restoring EXEC.
        raw = [float_bits((i-16)/2) for i in range(32)]
        for op in OPS:
            code = words(0x34020082, 0xDC308000, 0x007D0001,
                         0x7D8C00C1, 0xBEFE03FF, 0xAAAAAAAA,
                         unary(op, 0, 256), 0xBEFE03C1, 0x02000080, END)
            expected = tuple(reference(op, v) if i % 2 else v for i, v in enumerate(raw))
            self.assertEqual(execute_wave32(code, global_data=words(*raw)), expected)
            empty = words(0x34020082, 0xDC308000, 0x007D0001,
                          0xBEFE0380, unary(op, 0, 256), 0xBEFE03C1, END)
            self.assertEqual(execute_wave32(empty, global_data=words(*raw)), tuple(raw))

    def test_scalar_literals_inline_and_high_destination(self):
        value = float_bits(-2.5)
        for op in OPS:
            for selector, prefix, source in (
                    (255, (), value),
                    (31, (0xBE9F03FF, value), value),
                    (240, (), float_bits(0.5)),
                    (241, (), float_bits(-0.5)),
                    (242, (), float_bits(1.0))):
                suffix = (value,) if selector == 255 else ()
                code = words(*prefix, unary(op, 31, selector), *suffix,
                             unary(1, 0, 287), END)
                self.assertEqual(execute_wave32(code),
                                 (reference(op, source),) * 32, (op, selector))

    def test_invalid_operands_and_literal_boundary(self):
        for op in OPS:
            for word in (unary(op, 32, 256), unary(op, 0, 288),
                         unary(op, 0, 249), unary(op, 0, 250)):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(word, END))
            with self.assertRaisesRegex(WaveProgramError, "literal"):
                execute_wave32(words(unary(op, 0, 255)))
            with self.assertRaisesRegex(WaveProgramError, "instruction boundary"):
                execute_wave32(words(0xBF820001, unary(op, 0, 255), 123, END))


class RoundWaveGuestTests(unittest.TestCase):
    def test_guest_draws_floor_ceil_and_even_rounding_in_three_channels(self):
        output, data_offset = TEXTURE_OFFSET + 128, TEXTURE_OFFSET + 512
        shader = [
            0x34020082, 0xDC308000, 0x037D0001,  # v3 = input FP32 bits
            unary(36, 4, 259), unary(34, 5, 259), unary(35, 6, 259),
            unary(7, 4, 260), unary(7, 5, 261), unary(7, 6, 262),
            vop2(26, 5, 136, 5), vop2(26, 6, 144, 6),
            vop2(28, 0, 260, 5), vop2(28, 0, 262, 0),
            0x380000FF, 0xFF000000, END]
        raw = [float_bits(i/2) for i in range(32)]
        commands = [CMD_RUN_WAVE32_BUFFER, TEXTURE_OFFSET, len(shader), output,
                    data_offset, 128, CMD_SET_TEXTURE, output, 32, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 32, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        write_commands(cpu.memory, shader, TEXTURE_ADDRESS)
        cpu.memory.write(VRAM_BASE + data_offset, words(*raw))
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        expected = [0xFF000000 | (i//2) | (((i+1)//2)<<8)
                    | ((i//2+(i%2 and (i//2)%2))<<16) for i in range(32)]
        self.assertEqual(cpu.memory.read(VRAM_BASE + output, 128), words(*expected))
        self.assertEqual(cpu.gpu.present()[:128], words(*expected))


if __name__ == "__main__":
    unittest.main()
