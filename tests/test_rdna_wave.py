import struct
import unittest

from xpider_emu.rdna_scalar import MAX_PROGRAM_WORDS
from xpider_emu.rdna_wave import (WAVE_LANES, WaveProgramError, execute_wave32,
                                  execute_wave32_mutable)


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

    def test_unsigned_predicates_replace_vcc_for_all_lanes(self):
        # v_cmp_*_u32 vcc_lo, 16, v0; v_cndmask_b32 v0, 0, v1, vcc_lo.
        true_lanes = {
            193: range(17, 32),
            194: (16,),
            195: range(16, 32),
            196: range(16),
            197: (*range(16), *range(17, 32)),
            198: range(17),
        }
        for op, active in true_lanes.items():
            with self.subTest(op=op):
                code = dwords(0x7E020281, 0x7D8C00C1,  # first comparison sets every bit
                              0x7C000090 | (op << 17), 0x4A080280,
                              0x02000280, 0xBF810000)
                self.assertEqual(execute_wave32(code), tuple(int(i in active) for i in range(32)))

    def test_compare_literal_is_unsigned_and_vcc_resets_on_dispatch(self):
        # 0xffffffff is greater than every lane ID, despite being negative signed.
        code = dwords(0x7E020281, 0x7D8800FF, 0xFFFFFFFF, 0x02000280, 0xBF810000)
        self.assertEqual(execute_wave32(code), (1,) * WAVE_LANES)
        self.assertEqual(execute_wave32(dwords(0x7E020281, 0x02000280, 0xBF810000)),
                         (0,) * WAVE_LANES)

    def test_cmpx_intersects_exec_and_masked_writes_preserve_inactive_lanes(self):
        # Restrict execution to lanes 0..15, then intersect with lanes > 7.
        code = dwords(0x7E020290, 0x7DA20300, 0x7DA20087,
                      0x7E0002A0, 0x4A000081, 0xBF810000)
        self.assertEqual(execute_wave32(code), (*range(8), *([33] * 8), *range(16, 32)))

    def test_vcc_and_exec_are_independent(self):
        # VCC starts with every bit set. CMPX restricts writes to lanes <16
        # without touching VCC. Another CMP then clears the inactive VCC bits.
        code = dwords(0x7E020290, 0x7D8C00C1, 0x7DA20300, 0x02000280,
                      0x7D8C00C1, 0xBEFE03C1, 0x02000280, 0xBF810000)
        self.assertEqual(execute_wave32(code), (*([16] * 16), *([0] * 16)))
        # Without the second CMP, the old VCC survives both CMPX and scalar MOV.
        code = dwords(0x7E020290, 0x7D8C00C1, 0x7DA20300,
                      0xBEFE03C1, 0x02000280, 0xBF810000)
        self.assertEqual(execute_wave32(code), (16,) * 32)

    def test_empty_exec_can_be_restored_and_lane_31_is_addressable(self):
        code = dwords(0xBEFE0380, 0x7E000285, 0xBEFE03FF, 0x80000000,
                      0x7E000283, 0xBF810000)
        self.assertEqual(execute_wave32(code), (*range(31), 3))
        self.assertEqual(execute_wave32(dwords(0x7E000282, 0xBF810000)), (2,) * 32)

    def test_saveexec_with_aliasing_source_restores_the_original_mask(self):
        # s0 contains a mask for lane zero. AND_SAVEEXEC takes its old value
        # and then overwrites s0 with the original all-lanes mask.
        code = dwords(0xBE800381, 0xBE803C00, 0x7E000287,
                      0xBEFE0300, 0x4A000081, 0xBF810000)
        self.assertEqual(execute_wave32(code), (8, *range(2, 33)))

    def test_saveexec_can_restore_a_nested_mask_even_if_exec_is_empty(self):
        # Save a subset while narrowing to empty; a scalar move still runs.
        code = dwords(0xBEFE03FF, 0x80000000, 0xBE813C80,
                      0x7E000287, 0xBEFE0301, 0x7E000283, 0xBF810000)
        self.assertEqual(execute_wave32(code), (*range(31), 3))

    def test_empty_exec_branch_skips_scalar_code_and_joins_at_end(self):
        # If EXEC is empty, skip a scalar mask reset and vector overwrite.
        code = dwords(0xBEFE0380, 0xBF880002, 0xBEFE03C1, 0x7E000285, 0xBF810000)
        self.assertEqual(execute_wave32(code), tuple(range(32)))
        # Unconditional branch over a literal move, to a different move.
        code = dwords(0xBF820002, 0x7E0002FF, 0xBF810000, 0x7E000285, 0xBF810000)
        self.assertEqual(execute_wave32(code), (5,) * 32)

    def test_branches_check_literal_boundaries_and_budget(self):
        for code in (dwords(0xBF880001, 0x7E0002FF, 1, 0xBF810000),
                     dwords(0xBF828000, 0xBF810000),
                     dwords(0xBF890001, 0xBF810000)):
            with self.subTest(code=code):
                with self.assertRaisesRegex(WaveProgramError, "instruction boundary"):
                    execute_wave32(code)
        with self.assertRaisesRegex(WaveProgramError, "budget"):
            execute_wave32(dwords(0xBF89FFFF, 0xBF810000))

    def test_wave_loop_retires_lanes_when_their_counter_reaches_zero(self):
        code = dwords(0x7E020300, 0x7E000280, 0x7DAA0280, 0xBF880003,
                      0x4A000081, 0x4A0202C1, 0xBF89FFFB, 0xBF810000)
        self.assertEqual(execute_wave32(code), tuple(range(32)))

    def test_read_first_lane_uses_lowest_active_lane_then_broadcasts_the_sgpr(self):
        # Only lanes 8 and 31 are active. Reading v0 into s31 picks lane 8.
        code = dwords(0xBEFE03FF, 0x80000100, 0x7E3E0500, 0xBEFE03C1,
                      0x4A00001F, 0xBF810000)
        self.assertEqual(execute_wave32(code), tuple(range(8, 40)))

    def test_read_first_lane_still_copies_lane_zero_with_empty_exec(self):
        code = dwords(0x7E00028B, 0xBEFE0380, 0x7E000500,
                      0xBEFE03C1, 0x7E000200, 0xBF810000)
        self.assertEqual(execute_wave32(code), (11,) * 32)
        self.assertEqual(execute_wave32(dwords(0x7E000200, 0xBF810000)), (0,) * 32)

    def test_scalar_operand_is_shared_by_vector_compare_and_select(self):
        code = dwords(0xBE800390, 0xBE810389, 0x7E020287, 0x7D880000,
                      0x02000201, 0xBF810000)
        self.assertEqual(execute_wave32(code), (7,) * 16 + (9,) * 16)

    def test_reverse_shifts_use_the_first_operands_low_five_bits(self):
        for word, value, count, expected in (
                (0x340002A1, 0x80000001, None, 2),  # left: 33 -> 1
                (0x2C0002C1, 0x80000000, None, 1),  # logical right: -1 -> 31
                (0x300002C1, 0x80000000, None, 0xFFFFFFFF),  # arithmetic right
                (0x300002FF, 0x7FFFFFFF, 36, 0x07FFFFFF),  # literal count 36 -> 4
                (0x2C0002A0, 0x80000000, None, 0x80000000)):
            with self.subTest(word=hex(word), count=count):
                extra = () if count is None else (count,)
                code = dwords(0x7E0202FF, value, word, *extra, 0xBF810000)
                self.assertEqual(execute_wave32(code), (expected,) * 32)
        # Each lane supplies its own count; check bits 0 through 31.
        code = dwords(0x7E020281, 0x34000300, 0xBF810000)
        self.assertEqual(execute_wave32(code), tuple(1 << lane for lane in range(32)))

    def test_bitwise_ops_preserve_vcc_and_inactive_destinations(self):
        # Lane zero updates only: ((0x55 XOR 0xff) AND 0x0f) OR 0x80 == 0x8a.
        # All VCC bits from the earlier compare must survive these ALU ops.
        code = dwords(0x7D8C00C1, 0xBEFE0381, 0x7E0002FF, 0x55,
                      0x3A0000FF, 0xFF, 0x3600008F, 0x380000FF, 0x80,
                      0xBEFE03C1, 0x02000080, 0xBF810000)
        self.assertEqual(execute_wave32(code), (0x8A, *range(1, 32)))

    def test_signed_and_unsigned_minmax_differ_across_the_sign_bit(self):
        for word, expected in ((0x220002FF, 0x80000000), (0x240002FF, 0x7FFFFFFF),
                               (0x260002FF, 0x7FFFFFFF), (0x280002FF, 0x80000000)):
            for a, b in ((0x80000000, 0x7FFFFFFF), (0x7FFFFFFF, 0x80000000)):
                with self.subTest(word=hex(word), a=a):
                    code = dwords(0x7E0202FF, b, word, a, 0xBF810000)
                    self.assertEqual(execute_wave32(code), (expected,) * 32)

    def test_subtraction_directions_wrap_without_clobbering_vcc(self):
        normal = dwords(0x4C000081, 0xBF810000)  # 1 - lane
        reverse = dwords(0x4E000081, 0xBF810000)  # lane - 1
        self.assertEqual(execute_wave32(normal), tuple((1 - i) & 0xFFFFFFFF for i in range(32)))
        self.assertEqual(execute_wave32(reverse), (0xFFFFFFFF, *range(31)))

        # Set VCC for lane zero, then a subtract should preserve that condition.
        code = dwords(0x7D840080, 0x4E000081, 0x02000080, 0xBF810000)
        self.assertEqual(execute_wave32(code), (0xFFFFFFFF, *([0] * 31)))

    def test_float_predicates_cover_all_four_outcomes(self):
        # Expected predicate lists for less, equal, greater and unordered.
        cases = (
            (0xBF800000, 0x3F800000, {1, 3, 5, 7, 9, 11, 13, 15}),
            (0x80000000, 0, {2, 3, 6, 7, 10, 11, 14, 15}),
            (0x7F800000, 0xFF800000, {4, 5, 6, 7, 12, 13, 14, 15}),
            (0x7FC00001, 0x3F800000, set(range(8, 16))),
            (0x3F800000, 0x7FC00001, set(range(8, 16))),
            (0x7F800001, 0x7FC00000, set(range(8, 16))),
        )
        for a, b, true_ops in cases:
            for op in range(16):
                with self.subTest(op=op, a=a, b=b):
                    compare = 0x7C0002FF | (op << 17)
                    code = dwords(0x7E0202FF, b, compare, a,
                                  0x7E020281, 0x02000280, 0xBF810000)
                    self.assertEqual(execute_wave32(code), (int(op in true_ops),) * 32)

    def test_signed_integer_predicates_use_sign_not_raw_bits(self):
        cases = (
            (0x80000000, 0x7FFFFFFF, {1, 3, 5, 7}),
            (0xFFFFFFFF, 0xFFFFFFFF, {2, 3, 6, 7}),
            (0x7FFFFFFF, 0xFFFFFFFF, {4, 5, 6, 7}),
        )
        for a, b, true_ops in cases:
            for op in range(8):
                with self.subTest(op=op, a=a, b=b):
                    compare = 0x7D0002FF | (op << 17)
                    code = dwords(0x7E0202FF, b, compare, a,
                                  0x7E020281, 0x02000280, 0xBF810000)
                    self.assertEqual(execute_wave32(code), (int(op in true_ops),) * 32)

    def test_float_cmpx_intersects_exec_and_leaves_vcc_unchanged(self):
        # VCC = all lanes. Convert IDs in v1, restrict EXEC to 0..15 using
        # comparison against 16.0 and intersect with 7.5 < v1.
        code = dwords(0x7D8E0080, 0x7E020D00,
                      0x7C2802FF, 0x41800000,
                      0x7C2202FF, 0x40F00000,
                      0x7E000287, 0xBEFE03C1, 0x02000080, 0xBF810000)
        self.assertEqual(execute_wave32(code), (*range(8), *([7] * 8), *range(16, 32)))
        # Signed CMPX with -1 < lane narrows only lanes currently active;
        # TRUE cannot reactivate lanes and FALSE clears all lanes.
        code = dwords(0xBEFE0381, 0x7D2200C1, 0x7DAE0080,
                      0x7E000289, 0x7D200080, 0x7E000287, 0xBF810000)
        self.assertEqual(execute_wave32(code), (9, *range(1, 32)))

    def test_float_comparisons_replace_vcc_only_for_active_lanes(self):
        # All true when initially active; a second ordered compare on the
        # low two lanes must clear old VCC bits from the inactive lanes.
        code = dwords(0x7C1E0080, 0xBEFE0383, 0x7C0E0080,
                      0xBEFE03C1, 0x02000080, 0xBF810000)
        self.assertEqual(execute_wave32(code), (0, 1, *([0] * 30)))

    def test_float_gradient_converts_and_scales_each_lane(self):
        # v_cvt_f32_u32 v0, v0; v_mul_f32 v0, 0.5, v0;
        # v_add_f32 v0, 1.0, v0; v_cvt_u32_f32 v0, v0.
        code = dwords(0x7E000D00, 0x100000F0, 0x060000F2, 0x7E000F00,
                      0xBF810000)
        self.assertEqual(execute_wave32(code), tuple(1 + i // 2 for i in range(32)))

    def test_float_arithmetic_rounding_and_operand_order(self):
        for op, a, b, expected in (
                (3, 0x3F800000, 0x33800000, 0x3F800000),  # halfway, even
                (3, 0x3F800001, 0x33800000, 0x3F800002),  # halfway, odd
                (4, 0x40400000, 0x3F800000, 0x40000000),
                (5, 0x40400000, 0x3F800000, 0xC0000000),
                (8, 0x7F7FFFFF, 0x40000000, 0x7F800000),
                (8, 0x00800000, 0x3F000000, 0x00400000),
                (8, 0x80000000, 0x40000000, 0x80000000),
                (8, 0x7F800000, 0, 0x7FC00000),
                (3, 0x7FC01234, 0x3F800000, 0x7FC00000)):
            with self.subTest(op=op, a=a, b=b):
                code = dwords(0x7E0202FF, b, (op << 25) | 0x2FF, a, 0xBF810000)
                self.assertEqual(execute_wave32(code), (expected,) * 32)

    def test_float_conversions_distinguish_signed_and_unsigned_and_saturate(self):
        for op, value, expected in (
                (5, 0xFFFFFFFF, 0xBF800000),
                (6, 0xFFFFFFFF, 0x4F800000),
                (7, 0xBFC00000, 0),
                (8, 0xBFC00000, 0xFFFFFFFF),
                (7, 0x7F800000, 0xFFFFFFFF),
                (8, 0x7F800000, 0x7FFFFFFF),
                (8, 0xFF800000, 0x80000000),
                (7, 0x7FC00000, 0),
                (8, 0x7FC00000, 0)):
            with self.subTest(op=op, value=value):
                code = dwords(0x7E0000FF | (op << 9), value, 0xBF810000)
                self.assertEqual(execute_wave32(code), (expected,) * 32)

    def test_float_ops_respect_exec_and_preserve_vcc(self):
        # VCC records the first lane. Only that lane does a float round-trip;
        # after restoring EXEC, CNDMASK still selects using the original VCC.
        code = dwords(0x7D840080, 0xBEFE0381, 0x7E000D00, 0x060000F6,
                      0x7E000F00, 0xBEFE03C1, 0x02000080, 0xBF810000)
        self.assertEqual(execute_wave32(code), (4, *([0] * 31)))
        code = dwords(0xBEFE03FF, 0x80000000, 0x7E000D00, 0x100000F0,
                      0x7E000F00, 0xBF810000)
        self.assertEqual(execute_wave32(code), (*range(31), 15))

    def test_lds_interchanges_lanes_at_a_nonzero_byte_offset(self):
        # v1 = lane * 4; write v0 there. Read at (31-lane)*4 instead.
        code = dwords(0x34020082, 0xD8340100, 0x00000001, 0xBF8CC07F,
                      0x4C02009F, 0x34020282, 0xD8D80100, 0x00000001,
                      0xBF8CC07F, 0xBF810000)
        self.assertEqual(execute_wave32(code), tuple(reversed(range(32))))

    def test_lds_is_zeroed_per_dispatch_and_can_read_the_same_address(self):
        write = dwords(0xBEFE0381, 0x7E020287, 0xD8340FFC, 0x00000100,
                       0xBEFE03C1, 0x7E020280, 0xD8D80FFC, 0x00000001,
                       0xBF810000)
        self.assertEqual(execute_wave32(write), (7,) * 32)
        read = dwords(0x7E020280, 0xD8D80FFC, 0x00000001, 0xBF810000)
        self.assertEqual(execute_wave32(read), (0,) * 32)

    def test_lds_masks_memory_accesses_and_preserves_inactive_destinations(self):
        # Only lane zero has an aligned address; inactive lanes neither fault
        # nor write. VCC is still all lanes and can be used after restoring EXEC.
        code = dwords(0x7D8E0080, 0xBEFE0381, 0x7E020287,
                      0xD8340000, 0x00000100, 0xD8D80000, 0x00000000,
                      0xBEFE03C1, 0x02000080, 0xBF810000)
        self.assertEqual(execute_wave32(code), (7, *range(1, 32)))
        # Empty EXEC ignores even addresses that would otherwise be invalid.
        code = dwords(0xBEFE0380, 0xD834FFFF, 0, 0xD8D8FFFF, 0, 0xBF810000)
        self.assertEqual(execute_wave32(code), tuple(range(32)))

    def test_lds_narrow_stores_share_little_endian_bytes_with_dwords(self):
        # v1 = lane * 4. Overwrite byte 1 and halfword 2, and read
        # the complete dword again; the low byte must survive unchanged.
        code = dwords(0x34020082, 0x7E0402FF, 0x11223344,
                      0xD8340100, 0x00000201,
                      0x7E0402FF, 0xAABBCCDD,
                      0xD8780101, 0x00000201, 0xD87C0102, 0x00000201,
                      0xD8D80100, 0x00000001, 0xBF810000)
        self.assertEqual(execute_wave32(code), (0xCCDDDD44,) * 32)

    def test_lds_narrow_loads_extend_signed_and_unsigned_values(self):
        prefix = (0x34020082, 0x7E0402FF, 0x7F8081FE,
                  0xD8340100, 0x00000201)
        for opcode, offset, expected in (
                (0xD8E40000, 1, 0xFFFFFF81),  # signed byte
                (0xD8E80000, 1, 0x81),
                (0xD8EC0000, 0, 0xFFFF81FE),  # signed halfword
                (0xD8F00000, 0, 0x81FE),
                (0xD8E40000, 3, 0x7F),       # positive signed byte
                (0xD8EC0000, 2, 0x7F80)):    # positive signed halfword
            with self.subTest(opcode=opcode, offset=offset):
                code = dwords(*prefix, opcode | (0x100 + offset),
                              0x00000001, 0xBF810000)
                self.assertEqual(execute_wave32(code), (expected,) * 32)

    def test_lds_narrow_adjacent_lanes_and_edge_addresses(self):
        # All 32 byte writes share just eight dwords without conflicting.
        code = dwords(0xD8780000, 0, 0x4C02009F, 0xD8E80000, 1,
                      0xBF810000)
        self.assertEqual(execute_wave32(code), tuple(reversed(range(32))))
        # Distinct halfwords are also allowed in the same dword.
        code = dwords(0x34020081, 0xD87C0000, 1, 0xD8F00000, 1,
                      0xBF810000)
        self.assertEqual(execute_wave32(code), tuple(range(32)))
        # Only lane 0 can address the final byte; inactive lanes keep v0.
        code = dwords(0xBEFE0381, 0x7E0202FF, 0xABCD,
                      0xD8780FFF, 0x00000100, 0xD8E40FFF, 0,
                      0xBF810000)
        self.assertEqual(execute_wave32(code), (0xFFFFFFCD, *range(1, 32)))
        code = dwords(0xBEFE0381, 0x7E0202FF, 0xABCD,
                      0xD87C0FFE, 0x00000100, 0xD8EC0FFE, 0,
                      0xBF810000)
        self.assertEqual(execute_wave32(code), (0xFFFFABCD, *range(1, 32)))

    def test_lds_narrow_loads_are_zeroed_between_dispatches(self):
        for store, load, offset in ((0xD8780000, 0xD8E80000, 4095),
                                    (0xD87C0000, 0xD8F00000, 4094)):
            with self.subTest(offset=offset):
                write = dwords(0xBEFE0381, 0x7E020287,
                               store | offset, 0x00000100,
                               0xBEFE03C1, 0x7E020280,
                               load | offset, 1, 0xBF810000)
                self.assertEqual(execute_wave32(write), (7,) * 32)
                read = dwords(0x7E020280, load | offset, 1, 0xBF810000)
                self.assertEqual(execute_wave32(read), (0,) * 32)

    def test_lds_narrow_operations_reject_bad_addresses_and_operands(self):
        for words in ((0xD87C0000, 0),        # unaligned halfword lanes
                      (0xD8E81000, 0),        # out-of-range byte
                      (0xD8F00FFF, 1),        # unaligned/crosses bound
                      (0xD8780000, 1),        # conflicting byte stores
                      (0xD87C0000, 1),        # conflicting halfword stores
                      (0xD8780000, 0x10000000),  # store destination set
                      (0xD8E40000, 0x00000100),  # load data field set
                      (0xD8F20000, 0),        # GDS is unsupported
                      (0xBF820001, 0xD8E80000, 0)):
            with self.subTest(words=words), self.assertRaises(WaveProgramError):
                execute_wave32(dwords(*words, 0xBF810000))

    def test_lds_rejects_invalid_addresses_and_conflicting_stores(self):
        for words in ((0xD8D80000, 0),  # misaligned lane ID
                      (0xD8D81000, 1),  # offset beyond LDS
                      (0xD8340000, 1),  # all lanes store to the same address
                      (0x7E0202FF, 0xFFFFFFFC, 0xD8D80004, 1)):
            with self.subTest(words=words), self.assertRaises(WaveProgramError):
                execute_wave32(dwords(*words, 0xBF810000))

    def test_lds_checks_both_words_and_branch_instruction_boundaries(self):
        for words in ((0xD8340000,),  # missing second word
                      (0xD8360000, 0, 0xBF810000),  # GDS is not local
                      (0xD8350000, 0, 0xBF810000),  # reserved bit
                      (0xD8340000, 0x00002000, 0xBF810000),  # v32 data
                      (0xD8D80000, 0x20000000, 0xBF810000),  # v32 dest
                      (0xD8D80000, 0x00000100, 0xBF810000),  # extra operand
                      (0xBF820001, 0xD8D80000, 0, 0xBF810000)):
            with self.subTest(words=words), self.assertRaises(WaveProgramError):
                execute_wave32(dwords(*words))

    def test_global_loads_use_a_64_bit_address_pair_and_signed_offset(self):
        data = dwords(*(0xA0000000 + lane for lane in range(33)))
        # v1 = lane * 4, v2 = 0; load with +4 then with -4.
        code = dwords(0x34020082, 0xDC308004, 0x007D0001,
                      0xBF8C3F70, 0xBF810000)
        self.assertEqual(execute_wave32(code, global_data=data),
                         tuple(0xA0000001 + lane for lane in range(32)))
        code = dwords(0x34020082, 0x4A020284, 0xDC308FFC, 0x007D0001,
                      0xBF8C3F70, 0xBF810000)
        self.assertEqual(execute_wave32(code, global_data=data),
                         tuple(0xA0000000 + lane for lane in range(32)))

    def test_global_narrow_loads_extend_each_lane_at_the_requested_width(self):
        # Four public gfx1030 encodings, packed byte/halfword input.
        for opcode, width, signed in ((0xDC208000, 1, False), (0xDC248000, 1, True),
                                      (0xDC288000, 2, False), (0xDC2C8000, 2, True)):
            with self.subTest(opcode=opcode):
                limit = 1 << (width * 8 - 1)
                raw = [0, limit - 1, limit, 2 * limit - 1] * 8
                data = b"".join(v.to_bytes(width, "little") for v in raw)
                # v1 = lane * width; v2 = 0.
                addr = 0x7E020300 if width == 1 else 0x34020081
                code = dwords(addr, opcode, 0x007D0001, 0xBF8C3F70, 0xBF810000)
                expected = tuple((v - 2 * limit if signed and v >= limit else v)
                                 & 0xFFFFFFFF for v in raw)
                self.assertEqual(execute_wave32(code, global_data=data), expected)

    def test_global_narrow_loads_use_width_specific_alignment_and_bounds(self):
        data = bytes.fromhex("017f80ff")
        for op, offset, expected in ((0xDC208000, 3, 255), (0xDC248000, 2, 0xFFFFFF80),
                                     (0xDC288000, 2, 0xFF80),
                                     (0xDC2C8000, 2, 0xFFFFFF80)):
            with self.subTest(op=op, offset=offset):
                code = dwords(op | offset, 0x007D0001, 0xBF810000)
                self.assertEqual(execute_wave32(code, global_data=data), (expected,) * 32)
                # Both the upper and lower bounds remain checked.
                for displacement in (4, 0xFFF):
                    with self.assertRaises(WaveProgramError):
                        execute_wave32(dwords(op | displacement, 0x007D0001, 0xBF810000),
                                       global_data=data)
        for op in (0xDC288000, 0xDC2C8000):
            with self.assertRaises(WaveProgramError):
                execute_wave32(dwords(op | 1, 0x007D0001, 0xBF810000), global_data=data)

    def test_global_narrow_loads_preserve_inactive_lanes_and_require_a_window(self):
        # v1 = lane; only the first lane is active and only it can read.
        for op in (0xDC208000, 0xDC248000, 0xDC288000, 0xDC2C8000):
            code = dwords(0x7E020300, 0xBEFE0381, op, 0x007D0001,
                          0xBEFE03C1, 0xBF810000)
            with self.subTest(op=op):
                self.assertEqual(execute_wave32(code, global_data=dwords(7)),
                                 (7, *range(1, 32)))
                with self.assertRaises(WaveProgramError):
                    execute_wave32(code)
                # The exact read encodings exclude cache flags and extra operands.
                for words in ((op | 0x1000, 0x007D0001), (op, 0x007D0101)):
                    with self.assertRaises(WaveProgramError):
                        execute_wave32(dwords(*words, 0xBF810000), global_data=dwords(7))

    def test_global_multi_dword_loads_write_each_consecutive_destination(self):
        for op, count in ((0xDC348000, 2), (0xDC3C8000, 3), (0xDC388000, 4)):
            # Use dword-aligned overlapping records, displaced by one dword
            # (not necessarily aligned to the full record length).
            data = dwords(*(0xA0000000 + x for x in range(32 + count)))
            for component in range(count):
                with self.subTest(op=op, component=component):
                    # v1 = lane * 4; v2 = 0; destination aliases both.
                    code = dwords(0x34020082, op | 4, 0x017D0001,
                                  0xBF8C3F70, 0x7E000300 + 1 + component, 0xBF810000)
                    self.assertEqual(execute_wave32(code, global_data=data),
                                     tuple(0xA0000001 + x + component for x in range(32)))

    def test_global_multi_dword_loads_preserve_every_inactive_destination(self):
        for op, count in ((0xDC348000, 2), (0xDC3C8000, 3), (0xDC388000, 4)):
            for component in range(count):
                with self.subTest(op=op, component=component):
                    # Set every destination to the same sentinel, then
                    # only lane zero is allowed to read before restoring EXEC.
                    setup = tuple(0x7E0002A0 | (reg << 17) for reg in range(4, 4 + count))
                    code = dwords(*setup, 0xBEFE0381, op, 0x047D0001, 0xBF8C3F70,
                                  0xBEFE03C1, 0x7E000304 + component, 0xBF810000)
                    self.assertEqual(execute_wave32(code, global_data=dwords(*range(count))),
                                     (component, *([32] * 31)))

    def test_global_multi_dword_loads_check_full_range_and_destination_group(self):
        for op, count in ((0xDC348000, 2), (0xDC3C8000, 3), (0xDC388000, 4)):
            data = dwords(*range(count + 1))
            dst = 32 - count
            code = dwords(op | 4, (dst << 24) | 0x007D0001,
                          0x7E000300 + 31, 0xBF810000)
            self.assertEqual(execute_wave32(code, global_data=data), (count,) * 32)
            for words in ((op | 8, 0x007D0001),  # full record no longer fits
                          (op | 2, 0x007D0001),  # non-dword alignment
                          (op, ((dst + 1) << 24) | 0x007D0001),  # exceeds v31
                          (op | 0x1000, 0x007D0001),  # cache flag
                          (0xBF820001, op, 0x007D0001)):
                with self.subTest(words=words), self.assertRaises(WaveProgramError):
                    execute_wave32(dwords(*words, 0xBF810000), global_data=data)

    def test_global_load_can_alias_the_address_register(self):
        code = dwords(0x34020082, 0xDC308000, 0x017D0001,
                      0x7E000301, 0xBF810000)
        data = dwords(*range(100, 132))
        self.assertEqual(execute_wave32(code, global_data=data), tuple(range(100, 132)))

    def test_global_loads_honor_exec_and_leave_vcc_unchanged(self):
        # Only lane 0 can access the one-dword window. VCC was set for
        # all lanes before masking, and must stay set on restoring EXEC.
        code = dwords(0x34020082, 0x7D8E0080, 0xBEFE0381,
                      0xDC308000, 0x007D0001, 0xBF8C3F70,
                      0xBEFE03C1, 0x02000080, 0xBF810000)
        self.assertEqual(execute_wave32(code, global_data=dwords(99)), (99, *range(1, 32)))
        empty = dwords(0xBEFE0380, 0xDC308800, 0x007D0001, 0xBF810000)
        self.assertEqual(execute_wave32(empty, global_data=dwords(99)), tuple(range(32)))

    def test_global_loads_require_a_bounded_window_and_valid_active_addresses(self):
        load = (0xDC308000, 0x007D0001, 0xBF810000)
        for data in (None, b"", b"123", bytes(65540), bytearray(4)):
            with self.subTest(data_type=type(data)), self.assertRaises(WaveProgramError):
                execute_wave32(dwords(*load), global_data=data)
        # High dword, misalignment, last lane out of range, negative offset.
        for words in ((0x7E040281, *load),
                      (0x7E020281, *load),
                      (0x34020082, *load),
                      (0xDC308FFC, 0x007D0001, 0xBF810000)):
            with self.subTest(words=words), self.assertRaises(WaveProgramError):
                execute_wave32(dwords(*words), global_data=dwords(99))
        # Last aligned dword of the maximum input is valid.
        code = dwords(0x7E0202FF, 65532, *load)
        self.assertEqual(execute_wave32(code, global_data=bytes(65532) + dwords(7)),
                         (7,) * 32)

    def test_global_load_rejects_unsupported_encodings_and_operand_boundaries(self):
        for words in ((0xDC308000,),                # missing second word
                      (0xDC309000, 0x007D0001),      # DLC flag
                      (0xDC308000, 0x00000001),      # scalar base
                      (0xDC308000, 0x007D0101),      # extra DATA
                      (0xDC308000, 0x007D001F),      # pair extends past v31
                      (0xDC308000, 0x207D0001),      # v32 destination
                      (0xDC708000, 0x007D0100),      # global store
                      (0xBF820001, 0xDC308000, 0x007D0001)):
            with self.subTest(words=words), self.assertRaises(WaveProgramError):
                code = dwords(*words) if len(words) == 1 else dwords(*words, 0xBF810000)
                execute_wave32(code, global_data=dwords(99))

    def test_global_dword_store_reads_back_and_updates_the_private_snapshot(self):
        # v1 = lane * 4; write lane into its record, read it back into
        # v3, add one, and store the result again.
        code = dwords(0x34020082, 0xDC708000, 0x007D0001,
                      0xBF8C3F70, 0xDC308000, 0x037D0001,
                      0x4A060681, 0xDC708000, 0x007D0301, 0xBF810000)
        original = b"\xa5" * 128
        self.assertEqual(execute_wave32_mutable(code, global_data=original),
                         dwords(*range(1, 33)))
        self.assertEqual(original, b"\xa5" * 128)

    def test_global_store_honors_exec_and_preserves_untouched_bytes(self):
        code = dwords(0x34020082, 0xBEFE0381, 0xDC708004, 0x007D0001,
                      0xBF810000)
        self.assertEqual(execute_wave32_mutable(code, global_data=dwords(7, 8, 9)),
                         dwords(7, 0, 9))
        # No active lanes can touch even an invalid offset.
        code = dwords(0xBEFE0380, 0xDC708FFF, 0x007D0001, 0xBF810000)
        self.assertEqual(execute_wave32_mutable(code, global_data=dwords(7)), dwords(7))

    def test_global_store_rejects_collisions_bounds_and_unsupported_operands(self):
        for words in ((0xDC708000, 0x007D0001),  # duplicate active addresses
                      (0x34020082, 0xDC708004, 0x007D0001),  # last lane out of range
                      (0xBEFE0381, 0xDC708001, 0x007D0001),  # misaligned
                      (0xBEFE0381, 0xDC708FFC, 0x007D0001),  # negative
                      (0xBEFE0381, 0x7E040281, 0xDC708000, 0x007D0001),  # high word
                      (0xDC709000, 0x007D0001),  # cache flag
                      (0xDC708000, 0x007D2001),  # v32 data
                      (0xDC708000, 0x017D0001),  # nonzero VDST
                      (0xDC708000, 0x00000001),  # scalar base
                      (0xDC708000, 0x007D001F),  # out-of-range address pair
                      (0xBF820001, 0xDC708000, 0x007D0001)):  # operand boundary
            with self.subTest(words=words), self.assertRaises(WaveProgramError):
                execute_wave32_mutable(dwords(*words, 0xBF810000), global_data=bytes(128))
        with self.assertRaises(WaveProgramError):
            execute_wave32_mutable(dwords(0xDC708000), global_data=bytes(128))

    def test_global_narrow_stores_truncate_and_allow_adjacent_lane_writes(self):
        for op, width, addr in ((0xDC608000, 1, 0x7E020300),
                                (0xDC688000, 2, 0x34020081)):
            with self.subTest(op=op):
                # v1 = lane * width. Set high bits in v0 without
                # changing its lane-specific low bits.
                code = dwords(addr, 0x380000FF, 0xFFFF80F0,
                              op, 0x007D0001, 0xBF8C3F70, 0xBF810000)
                mask = (1 << (8 * width)) - 1
                expected = b"".join(((0xFFFF80F0 | lane) & mask).to_bytes(width, "little")
                                    for lane in range(32))
                self.assertEqual(execute_wave32_mutable(code, global_data=bytes(32 * width)),
                                 expected)

    def test_global_narrow_stores_share_bytes_with_loads_and_dword_stores(self):
        # Establish full dwords, modify one byte and one halfword, read
        # back through the dword load, then copy to a second record array.
        code = dwords(0x34020082, 0x7E0602FF, 0xFF112200,
                      0xDC708000, 0x007D0301,
                      0xDC608000, 0x007D0001,
                      0x7E0602FF, 0xABCD00EE, 0xDC688002, 0x007D0301,
                      0xBF8C3F70, 0xDC308000, 0x037D0001,
                      0xDC708080, 0x007D0301, 0xBF810000)
        expected = dwords(*(0x00EE2200 | lane for lane in range(32)))
        self.assertEqual(execute_wave32_mutable(code, global_data=bytes(256)),
                         expected + expected)

    def test_global_narrow_stores_check_width_bounds_and_mask(self):
        for op, offset, expected in ((0xDC608000, 3, bytes.fromhex("a5a5a500")),
                                     (0xDC688000, 2, bytes.fromhex("a5a50000"))):
            with self.subTest(op=op):
                code = dwords(0xBEFE0381, op | offset, 0x007D0001, 0xBF810000)
                self.assertEqual(execute_wave32_mutable(code, global_data=b"\xa5" * 4),
                                 expected)
                for words in ((op, 0x007D0001),  # collision
                              (0xBEFE0381, op | 4, 0x007D0001),  # past end
                              (0xBEFE0381, op | 0xFFF, 0x007D0001),  # below start
                              (op | 0x1000, 0x007D0001),  # cache flag
                              (op, 0x007D2001)):  # invalid source
                    with self.assertRaises(WaveProgramError):
                        execute_wave32_mutable(dwords(*words, 0xBF810000),
                                               global_data=bytes(4))
                # Both ordinary dispatches must reject even skipped stores.
                code = dwords(0xBF820002, op, 0x007D0001, 0xBF810000)
                with self.assertRaises(WaveProgramError):
                    execute_wave32(code, global_data=bytes(4))
        code = dwords(0xBEFE0381, 0xDC688001, 0x007D0001, 0xBF810000)
        with self.assertRaises(WaveProgramError):
            execute_wave32_mutable(code, global_data=bytes(4))

    def test_global_multi_dword_stores_preserve_record_order_and_gaps(self):
        for op, count in ((0xDC748000, 2), (0xDC7C8000, 3), (0xDC788000, 4)):
            with self.subTest(op=op):
                # v1 = lane * 16; v2 = 0. v3..v6 contain lane plus a
                # component-specific constant. Offset by one dword.
                setup = tuple(0x4A000000 | (reg << 17) | (128 + reg)
                              for reg in range(3, 3 + count))
                code = dwords(0x34020084, *setup, op | 4, 0x007D0301,
                              0xBF8C3F70, 0xBF810000)
                original = b"\xa5" * (32 * 16 + 4)
                expected = bytearray(original)
                for lane in range(32):
                    struct.pack_into(f"<{count}I", expected, 16 * lane + 4,
                                     *(lane + reg for reg in range(3, 3 + count)))
                self.assertEqual(execute_wave32_mutable(code, global_data=original),
                                 bytes(expected))

    def test_global_multi_dword_store_can_alias_address_and_honor_exec(self):
        for op, count in ((0xDC748000, 2), (0xDC7C8000, 3), (0xDC788000, 4)):
            with self.subTest(op=op):
                # v1 = lane * 16, v2 = 0, v3 and v4 are constants.
                # Select lane 1, use address pair as start of source group.
                code = dwords(0x34020084, 0x7E060287, 0x7E080288,
                              0xBEFE0382, op | 0xFF0, 0x007D0101, 0xBF810000)
                expected = dwords(*(16, 0, 7, 8)[:count])
                self.assertEqual(execute_wave32_mutable(code, global_data=b"\xa5" * 16),
                                 expected + b"\xa5" * (16 - len(expected)))

    def test_global_multi_dword_stores_check_full_source_and_disjoint_ranges(self):
        for op, count in ((0xDC748000, 2), (0xDC7C8000, 3), (0xDC788000, 4)):
            data = bytes(512)
            last_source = 32 - count
            code = dwords(0xBEFE0381, op | 4, 0x007D0001 | (last_source << 8), 0xBF810000)
            self.assertEqual(execute_wave32_mutable(code, global_data=data), data)
            for words in ((0x34020082, op, 0x007D0301),  # distinct but overlapping records
                          (0xBEFE0381, op | 2, 0x007D0301),  # misaligned
                          (0xBEFE0381, op | 4, 0x007D0001 | ((last_source + 1) << 8)),
                          (op | 0x1000, 0x007D0301),  # cache flag
                          (0xBF820001, op, 0x007D0301)):  # operand boundary
                with self.subTest(words=words), self.assertRaises(WaveProgramError):
                    execute_wave32_mutable(dwords(*words, 0xBF810000), global_data=data)
            with self.assertRaises(WaveProgramError):
                execute_wave32_mutable(dwords(0xBEFE0381, op | 4, 0x007D0301, 0xBF810000),
                                       global_data=bytes(count * 4))
            with self.assertRaises(WaveProgramError):
                execute_wave32(dwords(op, 0x007D0301, 0xBF810000), global_data=data)

    def test_global_store_requires_explicit_mutable_dispatch_even_if_unreachable(self):
        code = dwords(0xBF820002, 0xDC708000, 0x007D0001, 0xBF810000)
        with self.assertRaises(WaveProgramError):
            execute_wave32(code)
        with self.assertRaises(WaveProgramError):
            execute_wave32(code, global_data=bytes(128))
        self.assertEqual(execute_wave32_mutable(code, global_data=bytes(128)), bytes(128))

    def test_program_rejects_unsupported_operands_and_truncation(self):
        for code in (b"", b"\x00", dwords(0x7E0002FF), dwords(0x7E000280),
                     dwords(0x7E000220, 0xBF810000),  # s32 is outside the subset
                     dwords(0x7E400500, 0xBF810000),  # read-first lane into s32
                     dwords(0x7E000480, 0xBF810000),  # read-first requires a VGPR
                     dwords(0x4A004100, 0xBF810000),  # v32 as VOP2 source
                     dwords(0x7E400300, 0xBF810000),  # v32 as destination
                     dwords(0x7D824100, 0xBF810000),  # v32 as VOPC source
                     dwords(0xBEFE03FF),  # missing EXEC immediate
                     dwords(0xBEFE0320, 0xBF810000),  # s32 is outside the subset
                     dwords(0xBEFE3C80, 0xBF810000),  # EXEC is not a save destination
                     dwords(0xBE803CFF),  # missing SAVEEXEC literal
                     dwords(0x7D8200FF),  # missing compare literal
                     dwords(0x02004100, 0xBF810000),  # v32 as CNDMASK source
                     dwords(0x50000300, 0xBF810000),  # add-with-carry is outside the subset
                     dwords(0xBF810000, 0),
                     dwords(*([0x7E000300] * MAX_PROGRAM_WORDS), 0xBF810000)):
            with self.subTest(code=code[:12]):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(code)


if __name__ == "__main__":
    unittest.main()
