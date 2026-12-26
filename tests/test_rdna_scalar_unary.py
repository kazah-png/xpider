"""Public gfx1030 dword SOP1 operations and whole-quad qword masks."""
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_wave_scalar import words, mov, binary, vmove, END, MASK
from tests.test_rdna_scalar64 import sop1, pair, condition, U64
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_DRAW_TEXTURED_QUAD, CMD_END, CMD_RUN_SCALAR, CMD_RUN_WAVE32, CMD_SET_TEXTURE, VRAM_BASE,
)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_scalar import execute_scalar, ScalarProgramError
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

OPS = (5, 7, 9, 11, 13, 15, 17, 19, 21, 23)


def oracle(op, value, previous, scc, width=32):
    bits = f"{value:0{width}b}"
    if op == 5:
        return (value if scc else previous), scc
    if op == 7:
        result = int("".join("0" if b == "1" else "1" for b in bits), 2)
        return result, int(bool(result))
    if op == 9:
        result = int("".join("1111" if "1" in bits[i:i+4] else "0000"
                             for i in range(0, width, 4)), 2)
        return result, int(bool(result))
    if op == 11:
        return int(bits[::-1], 2), scc
    if op in (13, 15):
        count = bits.count("0" if op == 13 else "1")
        return count, int(bool(count))
    if op in (17, 19):
        bits = bits[::-1]
        needle = "0" if op == 17 else "1"
    else:
        needle = "0" if op == 23 and bits[0] == "1" else "1"
    return bits.find(needle) & MASK, scc


class ScalarUnaryTests(unittest.TestCase):
    def assert_both(self, prefix, reg, want):
        self.assertEqual(execute_scalar(words(*prefix, mov(0, reg), END)), want)
        self.assertEqual(execute_wave32(words(*prefix, vmove(reg), END)), (want,) * 32)

    def test_dword_every_position_population_and_seeded_inputs(self):
        rng = random.Random(0x501132)
        values = [0, MASK, 0x7fffffff, 0x80000000, 0x55555555, 0xaaaaaaaa,
                  *(1 << i for i in range(32)), *(MASK ^ (1 << i) for i in range(32)),
                  *((1 << i) - 1 for i in range(33)),
                  *(MASK ^ ((1 << i) - 1) for i in range(33)),
                  *(rng.getrandbits(32) for _ in range(512))]
        for op in OPS:
            for i, value in enumerate(values):
                dst = (2, 30, 31)[i % 3]
                old = value if dst == 2 else 0x12345678
                for flag in (0, 1):
                    want, want_scc = oracle(op, value, old, flag)
                    prefix = (mov(2, 255), value, mov(30, 255), 0x12345678,
                              mov(31, 255), 0x12345678, condition(flag),
                              sop1(op, dst, 2), binary(10, 6, 129, 128))
                    self.assert_both(prefix, dst, want)
                    self.assert_both(prefix, 6, want_scc)
                    if dst != 2:
                        self.assert_both(prefix, 2, value)

    def test_whole_quad_every_nibble_and_full_qword(self):
        rng = random.Random(0x6409)
        for width in (32, 64):
            maximum = (1 << width) - 1
            cases = [0, maximum, 0xf0000000, 1 << (width - 1)]
            cases += [n << offset for n in range(16) for offset in range(0, width, 4)]
            cases += [rng.getrandbits(width) for _ in range(512)]
            for i, value in enumerate(cases):
                dst = (2, 30)[i % 2]
                for flag in (0, 1):
                    result, next_scc = oracle(9, value, 0, flag, width)
                    if width == 64:
                        prefix = (*pair(2, value), *pair(30, U64), condition(flag),
                                  sop1(10, dst, 2), binary(10, 6, 129, 128))
                        self.assert_both(prefix, dst+1, result >> 32)
                    else:
                        prefix = (*pair(2, value), *pair(30, U64), condition(flag),
                                  sop1(9, dst, 2), binary(10, 6, 129, 128))
                        self.assert_both(prefix, dst+1, 0 if dst == 2 else MASK)
                    self.assert_both(prefix, dst, result & MASK)
                    self.assert_both(prefix, 6, next_scc)

    def test_inline_and_literal_sources(self):
        for op in OPS:
            for source, value, extra in ((128, 0, ()), (192, 64, ()),
                                         (193, MASK, ()), (208, MASK-15, ()),
                                         (255, 0x80012345, (0x80012345,))):
                for flag in (0, 1):
                    want, scc = oracle(op, value, 0x22222222, flag)
                    prefix = (mov(31, 255), 0x22222222, condition(flag),
                              sop1(op, 31, source), *extra, binary(10, 6, 129, 128))
                    self.assert_both(prefix, 31, want)
                    self.assert_both(prefix, 6, scc)

    def test_wave_mask_sources_and_empty_exec(self):
        # VCC starts full, EXEC is narrowed to a sparse mask. Operate on
        # both as scalar inputs without changing either mask.
        prefix = (0x7d8c00c1, mov(126, 255), 0x10010001, sop1(9, 30, 126),
                  sop1(13, 31, 106), binary(10, 6, 129, 128))
        self.assertEqual(execute_wave32(words(*prefix, vmove(30), END)),
                         tuple(0xf00f000f if 0x10010001 >> lane & 1 else lane
                               for lane in range(32)))
        self.assertEqual(execute_wave32(words(*prefix, mov(126, 255), MASK,
                                              vmove(31), END)), (0,) * 32)
        # Clear EXEC, compute SCC and qword mask even with no active lanes.
        prefix = (0x7d8c00c1, mov(126, 128), sop1(7, 2, 126),
                  *pair(30, 1 << 60), sop1(10, 30, 30), binary(10, 6, 129, 128))
        self.assertEqual(execute_wave32(words(*prefix, vmove(193), END)), tuple(range(32)))
        for reg, want in ((2, MASK), (30, 0), (31, 0xf0000000), (6, 1)):
            self.assertEqual(execute_wave32(words(*prefix, mov(126, 255), MASK,
                                                  vmove(reg), END)), (want,) * 32)
        self.assertEqual(execute_wave32(words(*prefix, mov(7, 106),
                                              mov(126, 255), MASK, vmove(7), END)),
                         (MASK,) * 32)

    def test_invalid_operands_and_literal_targets(self):
        programs = []
        for op in OPS:
            programs += [words(sop1(op, dst, 2), END) for dst in (32, 106, 126)]
            programs += [words(sop1(op, 2, src), END) for src in (32, 105, 127, 209)]
            programs.append(words(0xbf820001, sop1(op, 2, 255), 0x77777777, END))
            programs.append(words(sop1(op, 2, 255)))
        for dst, src in ((1, 2), (31, 2), (2, 1), (2, 31), (2, 255), (2, 126)):
            programs.append(words(sop1(10, dst, src), END))
        for program in programs:
            with self.assertRaises(ScalarProgramError):
                execute_scalar(program)
            with self.assertRaises(WaveProgramError):
                execute_wave32(program)

    def test_guest_quad_masks_drive_texture_both_dispatches(self):
        scalar = (mov(2, 129), sop1(9, 2, 2), binary(16, 0, 2, 255),
                  0xff005500, END)
        wave = (*pair(30, 1 << 36), sop1(10, 30, 30), sop1(15, 31, 31),
                binary(16, 0, 31, 255), 0xff005500, vmove(0), END)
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
                write_commands(cpu.memory, scalar, TEXTURE_ADDRESS)
                write_commands(cpu.memory, wave, VRAM_BASE+wave_code)
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"], 1)
                self.assertEqual(cpu.gpu.present()[:132],
                                 words(0xff00550f, *([0xff005504] * 32)))
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
