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

    def test_signed_and_unsigned_comparisons(self):
        # Each row independently pins all six predicates at signed and unsigned boundaries.
        cases = (
            (0x80000000, 0x7FFFFFFF, (0, 1, 0, 0, 1, 1), (0, 1, 1, 1, 0, 0)),
            (0x7FFFFFFF, 0x80000000, (0, 1, 1, 1, 0, 0), (0, 1, 0, 0, 1, 1)),
            (0xFFFFFFFF, 0xFFFFFFFF, (1, 0, 0, 1, 0, 1), (1, 0, 0, 1, 0, 1)),
        )
        for first, second, signed, unsigned in cases:
            for op, expected in enumerate(signed + unsigned):
                with self.subTest(first=first, second=second, op=op):
                    code = dwords(0xBE8103FF, first, 0xBF00FF01 | (op << 16), second,
                                  0x85008081, 0xBF810000)
                    self.assertEqual(execute_scalar(code), expected)

    def test_select_leaves_scc_for_add_with_carry(self):
        # Select a literal via a true comparison, then consume the same SCC.
        self.assertEqual(execute_scalar(dwords(0xBF068181, 0x850080FF, 41,
                                               0x82008000, 0xBF810000)), 42)
        # A false comparison replaces carry from ADD and selects its second source.
        self.assertEqual(execute_scalar(dwords(0x800081C1, 0xBF068180, 0x8500FF80,
                                               17, 0x82008000, 0xBF810000)), 17)
        self.assertEqual(execute_scalar(dwords(0x85008781, 0xBF810000)), 7)

    def test_unsupported_words_and_incomplete_programs_are_rejected(self):
        for code in (b"", b"\x00", dwords(0xBE8003FF), dwords(0xBE800380),
                     dwords(0xBF0680FF),  # missing comparison literal
                     dwords(0xBF06FFFF, 3, 0xBF810000),
                     dwords(0x8500FFFF, 3, 0xBF810000),
                     dwords(0x850081FF),  # validate the unselected source as well
                     dwords(0xBF0C8081, 0xBF810000),  # bit compare outside the subset
                     dwords(0xBF820000, 0xBF810000),  # branch outside the subset
                     dwords(0xBEA00380, 0xBF810000),  # s32 outside the subset
                     dwords(0xBF810000, 0),
                     dwords(*([0xBE800380] * MAX_PROGRAM_WORDS), 0xBF810000)):
            with self.subTest(code=code[:12]):
                with self.assertRaises(ScalarProgramError):
                    execute_scalar(code)


if __name__ == "__main__":
    unittest.main()
