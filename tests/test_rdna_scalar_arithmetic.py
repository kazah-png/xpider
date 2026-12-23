"""Public gfx1030 SOP2 arithmetic, result words and scalar condition codes."""
import ctypes
import itertools
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_wave_scalar import words, mov, binary, compare, vmove, END, MASK
from xpider_emu.gpu import (CMD_RUN_SCALAR, CMD_RUN_WAVE32, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_scalar import execute_scalar, ScalarProgramError
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

OPS = (1, 2, 3, 5, 6, 7, 8, 9, 38, 44)


def reference(op, a, b, carry):
    x, y = ctypes.c_int32(a).value, ctypes.c_int32(b).value
    if op in (1, 5):
        borrow = b + (carry if op == 5 else 0)
        return (a - borrow) % (1 << 32), int(a < borrow)
    if op in (2, 3):
        value = (a + b if op == 2 else a - b) & MASK
        sign = value >> 31
        if op == 2:
            overflow = (a >> 31) == (b >> 31) != sign
        else:
            overflow = (a >> 31) != (b >> 31) and (a >> 31) != sign
        return value, int(overflow)
    if op in (6, 7, 8, 9):
        left, right = (x, y) if op in (6, 8) else (a, b)
        first = (left < right) if op in (6, 7) else (left > right)
        return (a if first else b), int(first)
    if op == 38:
        return (x*y) % (1 << 32), carry
    if op == 44:
        delta = ctypes.c_int32(x-y).value
        return abs(delta) % (1 << 32), int(delta != 0)
    raise AssertionError(op)


class ScalarArithmeticTests(unittest.TestCase):
    def assert_both(self, prefix, register, expected):
        self.assertEqual(execute_scalar(words(*prefix, mov(0, register), END)), expected)
        self.assertEqual(execute_wave32(words(*prefix, vmove(register), END)),
                         (expected,)*32)

    def test_integer_boundary_and_seeded_oracle(self):
        edges = (0, 1, 2, 0x7FFFFFFE, 0x7FFFFFFF, 0x80000000,
                 0x80000001, 0xFFFFFFFE, MASK)
        pairs = list(itertools.product(edges, repeat=2))
        rng = random.Random(0x93030201)
        pairs += [(rng.getrandbits(32), rng.getrandbits(32)) for _ in range(100)]
        for op, (a, b), carry in itertools.product(OPS, pairs, (0, 1)):
            result, scc = reference(op, a, b, carry)
            prefix = (mov(31, 255), b, compare(0, 128, 128+int(not carry)),
                      binary(op, 31, 255, 31), a, binary(10, 4, 129, 128))
            self.assert_both(prefix, 31, result)
            self.assert_both(prefix, 4, scc)

    def test_multiword_borrow_chain_with_literal_and_register_alias(self):
        for a, b in ((1 << 32, 1), (0, (1 << 64)-1), (1, 1<<32),
                     ((1 << 64)-1, (1<<32)+1)):
            low = (a-b) & MASK
            high = ((a-b) >> 32) & MASK
            prefix = (mov(2, 255), a & MASK, mov(3, 255), a >> 32,
                      binary(1, 2, 2, 255), b & MASK,
                      binary(5, 3, 3, 255), b >> 32, binary(10, 4, 129, 128))
            for register, expected in ((2, low), (3, high), (4, int(a < b))):
                self.assert_both(prefix, register, expected)

    def test_signed_overflow_drives_branch_not_result_zero(self):
        # INT_MAX+1 overflows although result is nonzero. Branch skips the
        # first assignment; multiplying zero preserves SCC.
        prefix = (mov(1, 255), 0x7FFFFFFF, binary(2, 1, 1, 129),
                  binary(38, 2, 128, 1), 0xBF850002,
                  mov(3, 255), 0xDEADBEEF, binary(10, 3, 135, 136))
        self.assert_both(prefix, 3, 7)
        # Equal signed extrema choose the second operand (SCC=0).
        for op in (6, 7, 8, 9):
            self.assert_both((compare(0, 128, 128), binary(op, 1, 193, 193),
                              binary(10, 3, 129, 128)), 3, 0)

    def test_empty_exec_runs_arithmetic_and_preserves_vector_mask(self):
        prefix = (0xBE813C80,                    # save and clear EXEC
                  binary(1, 2, 128, 129),        # borrow=1
                  binary(38, 3, 130, 131),       # 6, SCC unchanged
                  binary(10, 4, 3, 128), mov(126, 1), vmove(4), END)
        self.assertEqual(execute_wave32(words(*prefix)), (6,)*32)

    def test_invalid_operands_and_literal_targets_rejected_by_both(self):
        for op in OPS:
            for bad in ((binary(op, 32, 128, 128), END),
                        (binary(op, 0, 249, 128), END),
                        (binary(op, 0, 255, 255), 0, END),
                        (binary(op, 0, 128, 255),),
                        (0xBF820001, binary(op, 0, 255, 128), 0, END)):
                with self.assertRaises(ScalarProgramError):
                    execute_scalar(words(*bad))
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*bad))

    def test_guest_draws_scalar_pixel_and_wave_gradient(self):
        scalar = (mov(1, 255), 0x7FFFFFFF, binary(2, 1, 1, 129),
                  binary(38, 2, 133, 134),
                  binary(10, 3, 255, 128), 0xFF000000,
                  binary(16, 0, 3, 2), END)
        wave = (binary(1, 1, 128, 129), binary(5, 2, 128, 128),
                binary(6, 3, 2, 128), binary(10, 4, 133, 128),
                binary(38, 4, 4, 134), binary(10, 5, 255, 128), 0xFF000000,
                0x4A000004, 0x38000005, END)
        wave_code = TEXTURE_OFFSET+128
        scalar_out, wave_out = TEXTURE_OFFSET+256, TEXTURE_OFFSET+260
        commands = [CMD_RUN_SCALAR, TEXTURE_OFFSET, len(scalar), scalar_out,
                    CMD_SET_TEXTURE, scalar_out, 1, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 1, 1,
                    CMD_RUN_WAVE32, wave_code, len(wave), wave_out,
                    CMD_SET_TEXTURE, wave_out, 32, 1,
                    CMD_DRAW_TEXTURED_QUAD, 1, 0, 32, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)), return_from_entry=True, gpu=True)
        write_commands(cpu.memory, scalar, TEXTURE_ADDRESS)
        write_commands(cpu.memory, wave, VRAM_BASE+wave_code)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        expected = words(*(0xFF000000 | (lane+30) for lane in range(32)))
        self.assertEqual(cpu.memory.read(VRAM_BASE+scalar_out, 4), words(0xFF00001E))
        self.assertEqual(cpu.memory.read(VRAM_BASE+wave_out, 128), expected)
        self.assertEqual(cpu.gpu.present()[:132], words(0xFF00001E)+expected)


if __name__ == "__main__":
    unittest.main()
