"""Public RDNA 2 scalar sign-extension, absolute value and bit predicates."""
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET
from tests.test_rdna_wave_scalar import words, mov, binary, vmove, END, MASK
from tests.test_rdna_scalar64 import sop1, condition
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_DRAW_TEXTURED_QUAD, CMD_END, CMD_RUN_SCALAR, CMD_RUN_WAVE32,
                            CMD_SET_TEXTURE, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_scalar import execute_scalar, ScalarProgramError
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError


def sopc(op, a, b):
    return 0xbf000000 | op << 16 | b << 8 | a


class ScalarSignedBitsTests(unittest.TestCase):
    def assert_both(self, prefix, reg, want):
        self.assertEqual(execute_scalar(words(*prefix, mov(0, reg), END)), want)
        self.assertEqual(execute_wave32(words(*prefix, vmove(reg), END)), (want,) * 32)

    def test_exact_encodings_and_all_low_fields(self):
        for op, expected in ((25, 0xbe801901), (26, 0xbe801a01), (27, 0xbe801b01),
                             (29, 0xbe801d01), (52, 0xbe803401)):
            self.assertEqual(sop1(op, 0, 1), expected)
        self.assertEqual(sopc(12, 0, 1), 0xbf0c0100)
        self.assertEqual(sopc(13, 0, 1), 0xbf0d0100)
        for width, op in ((1, 25), (2, 26)):
            for field in range(1 << (width * 8)):
                value = field | (0xa5a5a500 if width == 1 else 0xcafe0000)
                expected = int.from_bytes(field.to_bytes(width, "little"), "little",
                                          signed=True) & MASK
                flag = field & 1
                prefix = (mov(31, 255), value, condition(flag), sop1(op, 31, 31))
                self.assert_both(prefix, 31, expected)
                if width == 1 or field % 256 == 0 or field in (0x7fff, 0xffff):
                    self.assert_both((*prefix, binary(10, 6, 129, 128)), 6, flag)

    def test_absolute_value_and_scc(self):
        rng = random.Random(0x340000)
        values = (0, 1, MASK, 0x7fffffff, 0x80000000, 0x80000001,
                  *(rng.getrandbits(32) for _ in range(512)))
        for value in values:
            signed = int.from_bytes(value.to_bytes(4, "little"), "little", signed=True)
            want = abs(signed) & MASK
            for flag in (0, 1):
                prefix = (mov(2, 255), value, condition(flag),
                          sop1(52, 31 if flag else 2, 2), binary(10, 6, 129, 128))
                self.assert_both(prefix, 31 if flag else 2, want)
                self.assert_both(prefix, 6, int(want != 0))

    def test_bit_operations_mask_index_and_preserve_operands(self):
        rng = random.Random(0xbf0c)
        for bit in range(32):
            for value in (0, MASK, 1 << bit, MASK ^ (1 << bit), rng.getrandbits(32)):
                for high in (0, 0xffffffe0, rng.getrandbits(32) & ~31):
                    index = high | bit
                    for flag in (0, 1):
                        for op in (27, 29):
                            prefix = (mov(2, 255), value, mov(31, 255), index,
                                      condition(flag), sop1(op, 2, 31),
                                      binary(10, 6, 129, 128))
                            expected = int(f"{value:032b}"[:31-bit] + ("1" if op == 29 else "0")
                                           + f"{value:032b}"[32-bit:], 2)
                            self.assert_both(prefix, 2, expected)
                            self.assert_both(prefix, 31, index)
                            self.assert_both(prefix, 6, flag)
                        for op in (12, 13):
                            prefix = (mov(2, 255), value, mov(31, 255), index,
                                      condition(flag), sopc(op, 2, 31),
                                      binary(10, 6, 129, 128))
                            self.assert_both(prefix, 2, value)
                            self.assert_both(prefix, 31, index)
                            self.assert_both(prefix, 6,
                                             int(f"{value:032b}"[31-bit] == str(op - 12)))

    def test_alias_literals_and_empty_exec(self):
        # Source also names the read/modify/write destination; count must
        # be read before the destination is changed.
        for value in (0, 31, MASK, 0x8000001f):
            for op in (27, 29):
                bit = 1 << (value % 32)
                expect = value & ~bit if op == 27 else value | bit
                self.assert_both((mov(2, 255), value, sop1(op, 2, 2)), 2, expect)
        self.assert_both((sop1(25, 2, 255), 0x12345680), 2, 0xffffff80)
        self.assert_both((sop1(26, 2, 193),), 2, MASK)
        self.assert_both((sopc(13, 255, 193), 0x80000000, binary(10, 6, 129, 128)), 6, 1)
        prefix = (0x7d8c00c1, mov(126, 128), sop1(25, 2, 106),
                  sop1(52, 3, 2), sop1(29, 3, 193), sopc(13, 3, 193),
                  binary(10, 6, 129, 128))
        self.assertEqual(execute_wave32(words(*prefix, vmove(193), END)), tuple(range(32)))
        for reg, want in ((2, MASK), (3, 0x80000001), (6, 1), (7, MASK)):
            self.assertEqual(execute_wave32(words(*prefix, mov(7, 106), mov(126, 255), MASK,
                                                  vmove(reg), END)), (want,) * 32)

    def test_invalid_operands_and_literal_boundaries(self):
        programs = []
        for op in (25, 26, 27, 29, 52):
            programs += [words(sop1(op, dst, 2), END) for dst in (32, 106, 126)]
            programs += [words(sop1(op, 2, src), END) for src in (32, 105, 127, 209)]
            programs.append(words(0xbf820001, sop1(op, 2, 255), 0x77777777, END))
            programs.append(words(sop1(op, 2, 255)))
        for op in (12, 13):
            programs += [words(sopc(op, 255, 255), 1, END), words(sopc(op, 32, 2), END),
                         words(0xbf820001, sopc(op, 2, 255), 0x77777777, END)]
        for program in programs:
            with self.assertRaises(ScalarProgramError):
                execute_scalar(program)
            with self.assertRaises(WaveProgramError):
                execute_wave32(program)

    def test_guest_signed_and_bit_operations_drive_pixels(self):
        scalar = (sop1(25, 2, 193), sop1(52, 2, 2), sop1(29, 2, 132),
                  binary(16, 0, 2, 255), 0xff005500, END)
        wave = (sop1(26, 31, 255), 0xfffe, sop1(52, 31, 31), sopc(13, 31, 129),
                binary(10, 6, 31, 128), binary(16, 0, 6, 255), 0xff005500, vmove(0), END)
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
                self.assertEqual(cpu.gpu.present()[:132],
                                 words(0xff005511, *([0xff005502] * 32)))
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
