import struct
import unittest

from xpider_emu.rdna_scalar import MAX_PROGRAM_WORDS, ScalarProgramError, execute_scalar


def dwords(*words):
    return struct.pack(f"<{len(words)}I", *words)


class ScalarProgramTests(unittest.TestCase):
    def test_literal_inline_and_register_sources_with_carry(self):
        # Disassembled as gfx1030: s_mov_b32 s1, -2; s_add_u32 s0, s1, 3;
        # s_mov_b32 s2, 64; s_addc_u32 s0, s0, s2; s_endpgm.
        code = dwords(0xBE8103FF, 0xFFFFFFFE, 0x80008301,
                      0xBE8203C0, 0x82000200, 0xBF810000)
        self.assertEqual(execute_scalar(code), 66)

    def test_inline_negative_and_fresh_register_state(self):
        self.assertEqual(execute_scalar(dwords(0xBE8003D0, 0xBF810000)),
                         0xFFFFFFF0)  # s_mov_b32 s0, -16
        self.assertEqual(execute_scalar(dwords(0xBF810000)), 0)

    def test_unsupported_words_and_incomplete_programs_are_rejected(self):
        for code in (b"", b"\x00", dwords(0xBE8003FF), dwords(0xBE800380),
                     dwords(0xBF820000, 0xBF810000),  # branch outside the subset
                     dwords(0xBEA00380, 0xBF810000),  # s32 outside the subset
                     dwords(0xBF810000, 0),
                     dwords(*([0xBE800380] * MAX_PROGRAM_WORDS), 0xBF810000)):
            with self.subTest(code=code[:12]):
                with self.assertRaises(ScalarProgramError):
                    execute_scalar(code)


if __name__ == "__main__":
    unittest.main()
