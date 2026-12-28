"""Public gfx1030 qword bit updates use a dword index and preserve SCC."""
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET
from tests.test_rdna_wave_scalar import words, mov, binary, vmove, END, MASK
from tests.test_rdna_scalar64 import sop1, pair, condition, U64
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_DRAW_TEXTURED_QUAD, CMD_END, CMD_RUN_SCALAR, CMD_RUN_WAVE32,
                            CMD_SET_TEXTURE, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_scalar import execute_scalar, ScalarProgramError
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError


def replace_bit(value, index, set_bit):
    bits = list(f"{value:064b}")
    bits[63 - index % 64] = "1" if set_bit else "0"
    return int("".join(bits), 2)


class ScalarBitset64Tests(unittest.TestCase):
    def assert_both(self, prefix, reg, want):
        self.assertEqual(execute_scalar(words(*prefix, mov(0, reg), END)), want)
        self.assertEqual(execute_wave32(words(*prefix, vmove(reg), END)), (want,) * 32)

    def assert_pair(self, prefix, reg, want):
        self.assert_both(prefix, reg, want & MASK)
        self.assert_both(prefix, reg + 1, want >> 32)

    def test_exact_encodings_and_all_indices(self):
        # LLVM gfx10_asm_sop.s: little-endian 02 1c/1e 80 be.
        self.assertEqual(sop1(28, 0, 2), 0xbe801c02)
        self.assertEqual(sop1(30, 0, 2), 0xbe801e02)
        rng = random.Random(0xbe801c02)
        for index in range(64):
            for value in (0, U64, 1 << index, U64 ^ (1 << index), rng.getrandbits(64)):
                for high in (0, 0xffffffc0, rng.getrandbits(32) & ~63):
                    selector = high | index
                    for flag in (0, 1):
                        for op in (28, 30):
                            dst = 30 if flag else 2
                            prefix = (*pair(dst, value), mov(5, 255), selector,
                                      condition(flag), sop1(op, dst, 5),
                                      binary(10, 6, 129, 128))
                            self.assert_pair(prefix, dst, replace_bit(value, selector, op == 30))
                            self.assert_both(prefix, 5, selector)
                            self.assert_both(prefix, 6, flag)

    def test_both_destination_aliases(self):
        rng = random.Random(0xbe801e02)
        for dst in (0, 2, 30):
            for src in (dst, dst + 1):
                for index in range(64):
                    value = rng.getrandbits(64)
                    shift = 32 * (src - dst)
                    value = (value & ~(63 << shift)) | index << shift
                    selector = (value >> shift) & MASK
                    for op in (28, 30):
                        self.assert_pair((*pair(dst, value), sop1(op, dst, src)), dst,
                                         replace_bit(value, selector, op == 30))

    def test_inline_and_literal_index(self):
        for op in (28, 30):
            value = 0x8765432112345678
            for src in range(128, 209):
                selector = src - 128 if src <= 192 else (192 - src) & MASK
                self.assert_pair((*pair(30, value), sop1(op, 30, src)), 30,
                                 replace_bit(value, selector, op == 30))
            for selector in (0, 63, 64, MASK, 0x80000020):
                prefix = (*pair(30, value), condition(1), sop1(op, 30, 255), selector,
                          binary(10, 6, 129, 128))
                self.assert_pair(prefix, 30, replace_bit(value, selector, op == 30))
                self.assert_both(prefix, 6, 1)

    def test_empty_exec_preserves_both_masks_and_scc(self):
        prefix = (0x7d8c00c1, mov(126, 128), *pair(30, U64),
                  condition(0), sop1(28, 30, 193), mov(9, 31), binary(10, 6, 129, 128),
                  condition(1), sop1(30, 30, 193), binary(10, 7, 129, 128))
        self.assertEqual(execute_wave32(words(*prefix, vmove(193), END)), tuple(range(32)))
        for reg, want in ((30, MASK), (31, MASK), (6, 0), (7, 1), (9, 0x7fffffff)):
            self.assertEqual(execute_wave32(words(*prefix, mov(126, 255), MASK,
                                                  vmove(reg), END)), (want,) * 32)
        self.assertEqual(execute_wave32(words(*prefix, mov(8, 106), mov(126, 255), MASK,
                                              vmove(8), END)), (MASK,) * 32)

    def test_invalid_operands_and_literal_boundaries(self):
        programs = []
        for op in (28, 30):
            programs += [words(sop1(op, dst, 3), END) for dst in (1, 31, 32, 106, 126)]
            programs += [words(sop1(op, 30, src), END) for src in (32, 105, 106, 126, 127, 209, 254)]
            programs += [words(sop1(op, 30, 255)),
                         words(0xbf820001, sop1(op, 30, 255), 0x12345678, END)]
        for program in programs:
            with self.assertRaises(ScalarProgramError):
                execute_scalar(program)
            with self.assertRaises(WaveProgramError):
                execute_wave32(program)

    def test_guest_bit_updates_drive_pixels(self):
        base = (*pair(30, 0xff0055ff00000000), sop1(28, 30, 255), 32,
                sop1(28, 30, 193), sop1(30, 30, 130),
                binary(16, 0, 30, 31))
        scalar, wave = (*base, END), (*base, vmove(0), END)
        wave_code = TEXTURE_OFFSET + 128
        scalar_out, wave_out = TEXTURE_OFFSET + 256, TEXTURE_OFFSET + 260
        commands = [CMD_RUN_SCALAR, TEXTURE_OFFSET, len(scalar), scalar_out,
                    CMD_RUN_WAVE32, wave_code, len(wave), wave_out,
                    CMD_SET_TEXTURE, scalar_out, 1, 1, CMD_DRAW_TEXTURED_QUAD, 0, 0, 1, 1,
                    CMD_SET_TEXTURE, wave_out, 32, 1, CMD_DRAW_TEXTURED_QUAD, 1, 0, 32, 1, CMD_END]
        for backend in backends():
            cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)), return_from_entry=True,
                                gpu=True, backend=backend)
            try:
                write_commands(cpu.memory, scalar, VRAM_BASE + TEXTURE_OFFSET)
                write_commands(cpu.memory, wave, VRAM_BASE + wave_code)
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"], 1)
                self.assertEqual(cpu.gpu.present()[:132], words(*([0x7f0055fe] * 33)))
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
