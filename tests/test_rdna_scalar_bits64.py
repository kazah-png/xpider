"""Public gfx1030 bit operations with qword inputs and exact destination widths."""
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_wave_scalar import words, mov, binary, vmove, END, MASK
from tests.test_rdna_scalar64 import sop1, pair, condition, U64, EDGES
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_DRAW_TEXTURED_QUAD, CMD_END, CMD_RUN_SCALAR, CMD_RUN_WAVE32, CMD_SET_TEXTURE, VRAM_BASE,
)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_scalar import execute_scalar, ScalarProgramError
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

REDUCE = (14, 16, 18, 20, 22, 24)


def oracle(op, value, scc):
    bits = f"{value:064b}"
    if op == 12:
        return int(bits[::-1], 2), scc
    if op in (14, 16):
        count = bits.count("0" if op == 14 else "1")
        return count, int(count != 0)
    if op in (18, 20):
        bits = bits[::-1]
        needle = "0" if op == 18 else "1"
    else:
        needle = "0" if op == 24 and bits[0] == "1" else "1"
    return bits.find(needle) & MASK, scc


class ScalarBits64Tests(unittest.TestCase):
    def assert_both(self, prefix, reg, want):
        self.assertEqual(execute_scalar(words(*prefix, mov(0, reg), END)), want)
        self.assertEqual(execute_wave32(words(*prefix, vmove(reg), END)), (want,) * 32)

    def test_reverse_every_bit_and_seeded_words(self):
        rng = random.Random(12064)
        values = [*EDGES, *(1 << i for i in range(64)),
                  *(U64 ^ (1 << i) for i in range(64)),
                  *(rng.getrandbits(64) for _ in range(512))]
        for i, value in enumerate(values):
            dst = (2, 30)[i % 2]
            for scc in (0, 1):
                want, want_scc = oracle(12, value, scc)
                prefix = (*pair(2, value), *pair(30, U64), condition(scc),
                          sop1(12, dst, 2), binary(10, 6, 129, 128))
                self.assert_both(prefix, dst, want & MASK)
                self.assert_both(prefix, dst + 1, want >> 32)
                self.assert_both(prefix, 6, want_scc)
                if dst == 30:
                    self.assert_both(prefix, 3, value >> 32)

    def test_reductions_every_position_population_and_seeded_words(self):
        rng = random.Random(146424)
        values = [*EDGES, *(1 << i for i in range(64)),
                  *(U64 ^ (1 << i) for i in range(64)),
                  *((1 << i) - 1 for i in range(65)),
                  *(U64 ^ ((1 << i) - 1) for i in range(65)),
                  *(rng.getrandbits(64) for _ in range(512))]
        for op in REDUCE:
            for i, value in enumerate(values):
                dst = (2, 3, 30, 31)[i % 4]
                neighbor = (value >> 32 if dst == 2 else value & MASK if dst == 3 else MASK)
                for scc in (0, 1):
                    want, want_scc = oracle(op, value, scc)
                    prefix = (*pair(2, value), *pair(30, U64), condition(scc),
                              sop1(op, dst, 2), binary(10, 6, 129, 128))
                    self.assert_both(prefix, dst, want)
                    self.assert_both(prefix, dst ^ 1, neighbor)
                    self.assert_both(prefix, 6, want_scc)

    def test_high_pair_and_odd_single_destination(self):
        for op in REDUCE:
            for value in (0, 1, 1 << 63, U64, 0x1234567887654321):
                for dst in (30, 31, 1):
                    want, scc = oracle(op, value, 1)
                    prefix = (*pair(30, value), condition(1), sop1(op, dst, 30),
                              binary(10, 6, 129, 128))
                    self.assert_both(prefix, dst, want)
                    self.assert_both(prefix, 6, scc)

    def test_invalid_pair_and_single_destination_encodings(self):
        for op in (12, *REDUCE):
            bad = [(30, src) for src in (1, 3, 31, 32, 106, 126, 128, 255)]
            bad += [(dst, 2) for dst in (32, 106, 126)]
            if op == 12:
                bad += [(1, 2), (31, 2)]
            for dst, src in bad:
                program = words(sop1(op, dst, src), END)
                with self.assertRaises(ScalarProgramError):
                    execute_scalar(program)
                with self.assertRaises(WaveProgramError):
                    execute_wave32(program)

    def test_empty_exec_preserves_vector_masks(self):
        prefix = (0x7d8c00c1,  # full VCC
                  0xbe813c80,  # save and clear EXEC
                  *pair(30, 1 << 63), sop1(12, 30, 30),
                  sop1(16, 3, 30), sop1(20, 5, 30),
                  binary(10, 6, 129, 128))
        self.assertEqual(execute_wave32(words(*prefix, vmove(193), END)), tuple(range(32)))
        for reg, want in ((30, 1), (31, 0), (3, 1), (5, 0), (6, 1)):
            self.assertEqual(execute_wave32(words(*prefix, mov(126, 1), vmove(reg), END)),
                             (want,) * 32)
        self.assertEqual(execute_wave32(words(*prefix, mov(7, 106), mov(126, 1),
                                              vmove(7), END)), (MASK,) * 32)

    def test_guest_bit_search_drives_texture_in_both_paths(self):
        base = (*pair(30, 1 << 42), sop1(20, 31, 30),
                binary(16, 0, 31, 255), 0xff005500)
        scalar = (*base, END)
        wave = (*base, vmove(0), END)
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
                write_commands(cpu.memory, wave, VRAM_BASE + wave_code)
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"], 1)
                self.assertEqual(cpu.gpu.present()[:132], words(*([0xff00552a] * 33)))
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
