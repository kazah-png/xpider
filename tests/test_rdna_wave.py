import struct
import unittest

from xpider_emu.rdna_scalar import MAX_PROGRAM_WORDS
from xpider_emu.rdna_wave import WAVE_LANES, WaveProgramError, execute_wave32


def dwords(*words):
    return struct.pack(f"<{len(words)}I", *words)


class WaveProgramTests(unittest.TestCase):
    def test_move_literal_and_add_distinct_lanes_with_wraparound(self):
        # gfx1030: v_mov_b32 v1, -2; v_add_nc_u32 v0, v0, v1; s_endpgm.
        code = dwords(0x7E0202FF, 0xFFFFFFFE, 0x4A000300, 0xBF810000)
        self.assertEqual(execute_wave32(code), (0xFFFFFFFE, 0xFFFFFFFF, *range(30)))
        self.assertEqual(execute_wave32(dwords(0xBF810000)), tuple(range(WAVE_LANES)))

    def test_vgpr_move_and_inline_sources(self):
        # v_mov_b32 v1, v0; v_add_nc_u32 v0, -1, v1.
        code = dwords(0x7E020300, 0x4A0002C1, 0xBF810000)
        self.assertEqual(execute_wave32(code), (0xFFFFFFFF, *range(31)))

    def test_program_rejects_unsupported_operands_and_truncation(self):
        for code in (b"", b"\x00", dwords(0x7E0002FF), dwords(0x7E000280),
                     dwords(0x7E000200, 0xBF810000),  # SGPR is outside the subset
                     dwords(0x4A004100, 0xBF810000),  # v32 as VOP2 source
                     dwords(0x7E400300, 0xBF810000),  # v32 as destination
                     dwords(0x4C000300, 0xBF810000),  # sub is outside the subset
                     dwords(0xBF810000, 0),
                     dwords(*([0x7E000300] * MAX_PROGRAM_WORDS), 0xBF810000)):
            with self.subTest(code=code[:12]):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(code)


if __name__ == "__main__":
    unittest.main()
