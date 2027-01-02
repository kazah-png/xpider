"""Bounded RDNA 2 integer, FP32 and FP16 conversion operations on one synthetic 32-lane wave.

Every lane starts active. The synthetic ABI supplies the lane ID in v0 and
returns v0 on termination. EXEC controls vector writes independently of VCC;
a private, bounded LDS models byte-addressed local communication, not
hardware scheduling. Explicit data windows supply bounded global memory;
only the separate mutable dispatch supports stores and global atomics.
Grid dispatches run independent waves with explicit group IDs; the mutable
grid shares one private global snapshot across sequential groups. Explicit
multi-wave workgroups share one LDS allocation within each group and
can advance waves cooperatively through checked barrier phases.
"""

import math
import operator
import struct
from typing import NamedTuple

from .fp16 import half_to_single, single_to_half
from .rdna_scalar import (BINARY_OPS, SOPC_32, LITERAL, MASK32, MAX_PROGRAM_STEPS,
                          MAX_PROGRAM_WORDS, S_BRANCH, S_CBRANCH_SCC0,
                          S_CBRANCH_SCC1, S_ENDPGM, SGPR_COUNT, SOP1_ENCODING,
                          SOP1_MASK, SOP2_ENCODING, SOP2_MASK, SOPC_ENCODING,
                          SOPC_MASK, SOPP_MASK, S_MOV_B32, ScalarProgramError,
                          binary_scalar, compare_scalar, decode_scalar64, execute_scalar64,
                          decode_sopk, immediate_scalar, SOP1_UNARY_32, unary_scalar)


WAVE_LANES = 32
MAX_GRID_GROUPS = 64
MAX_GROUP_WAVES = 32
S_BARRIER = 0xBF8A0000
VGPR_COUNT = 32
LDS_BYTES = 4096
MAX_GLOBAL_BYTES = 65536
DS_ENCODING = 0xD8000000
DS_MASK = 0xFC000000
DS_WRITE_B32 = 13
DS_WRITE_B8 = 30
DS_WRITE_B16 = 31
DS_READ_B32 = 54
DS_READ_I8 = 57
DS_READ_U8 = 58
DS_READ_I16 = 59
DS_READ_U16 = 60
LDS_WRITES = {DS_WRITE_B32: 4, DS_WRITE_B8: 1, DS_WRITE_B16: 2,
              77: 8, 222: 12, 223: 16}
LDS_READS = {DS_READ_B32: 4, DS_READ_I8: 1, DS_READ_U8: 1,
             DS_READ_I16: 2, DS_READ_U16: 2, 118: 8, 254: 12, 255: 16}
LDS_SIGNED = frozenset((DS_READ_I8, DS_READ_I16))
# Two separately scaled unsigned 8-bit offsets, one element per
# address. A 64-bit element occupies two consecutive VGPRs.
LDS_PAIR_WRITES = {14: (4, 1), 15: (4, 64), 78: (8, 1), 79: (8, 64)}
LDS_PAIR_READS = {55: (4, 1), 56: (4, 64), 119: (8, 1), 120: (8, 64)}
LDS_PAIRS = {**LDS_PAIR_WRITES, **LDS_PAIR_READS}
# Single-dword read/modify/write operations. Returning forms have an
# explicit destination for the prior memory value; exchange only returns.
LDS_ATOMIC_OPS = frozenset((*range(13), 16))
LDS_ATOMIC_RETURN = frozenset((*range(32, 46), 48))
LDS_ATOMICS = LDS_ATOMIC_OPS | LDS_ATOMIC_RETURN
LDS_ATOMIC_TWO_DATA = frozenset((12, 16, 44, 48))
GLOBAL_LOAD_UBYTE = 0xDC208000
GLOBAL_LOAD_SBYTE = 0xDC248000
GLOBAL_LOAD_USHORT = 0xDC288000
GLOBAL_LOAD_SSHORT = 0xDC2C8000
GLOBAL_LOAD_DWORD = 0xDC308000
GLOBAL_LOAD_DWORDX2 = 0xDC348000
GLOBAL_LOAD_DWORDX3 = 0xDC3C8000
GLOBAL_LOAD_DWORDX4 = 0xDC388000
GLOBAL_LOAD_WIDTHS = {GLOBAL_LOAD_UBYTE: 1, GLOBAL_LOAD_SBYTE: 1,
                      GLOBAL_LOAD_USHORT: 2, GLOBAL_LOAD_SSHORT: 2,
                      GLOBAL_LOAD_DWORD: 4, GLOBAL_LOAD_DWORDX2: 8,
                      GLOBAL_LOAD_DWORDX3: 12, GLOBAL_LOAD_DWORDX4: 16}
GLOBAL_LOAD_SIGNED = frozenset((GLOBAL_LOAD_SBYTE, GLOBAL_LOAD_SSHORT))
GLOBAL_STORE_BYTE = 0xDC608000
GLOBAL_STORE_SHORT = 0xDC688000
GLOBAL_STORE_DWORD = 0xDC708000
GLOBAL_STORE_DWORDX2 = 0xDC748000
GLOBAL_STORE_DWORDX3 = 0xDC7C8000
GLOBAL_STORE_DWORDX4 = 0xDC788000
GLOBAL_STORE_WIDTHS = {GLOBAL_STORE_BYTE: 1, GLOBAL_STORE_SHORT: 2,
                       GLOBAL_STORE_DWORD: 4, GLOBAL_STORE_DWORDX2: 8,
                       GLOBAL_STORE_DWORDX3: 12, GLOBAL_STORE_DWORDX4: 16}
# Public gfx1030 dword and qword global atomics, no extra cache
# modifiers. Map to the shared integer atomic ALU (exchange uses op 45,
# compare/exchange op 48 with global's reversed operand order).
GLOBAL_ATOMIC_ALU = {
    0xDCC08000: (4, 45),  # SWAP
    0xDCC48000: (4, 48),  # CMPSWAP
    0xDCC88000: (4, 0),  # ADD
    0xDCCC8000: (4, 1),  # SUB
    0xDCD48000: (4, 5),  # SMIN
    0xDCD88000: (4, 7),  # UMIN
    0xDCDC8000: (4, 6),  # SMAX
    0xDCE08000: (4, 8),  # UMAX
    0xDCE48000: (4, 9),  # AND
    0xDCE88000: (4, 10),  # OR
    0xDCEC8000: (4, 11),  # XOR
    0xDCF08000: (4, 3),  # INC
    0xDCF48000: (4, 4),  # DEC
    0xDD408000: (8, 45),  # SWAP_X2
    0xDD448000: (8, 48),  # CMPSWAP_X2
    0xDD488000: (8, 0),  # ADD_X2
    0xDD4C8000: (8, 1),  # SUB_X2
    0xDD548000: (8, 5),  # SMIN_X2
    0xDD588000: (8, 7),  # UMIN_X2
    0xDD5C8000: (8, 6),  # SMAX_X2
    0xDD608000: (8, 8),  # UMAX_X2
    0xDD648000: (8, 9),  # AND_X2
    0xDD688000: (8, 10),  # OR_X2
    0xDD6C8000: (8, 11),  # XOR_X2
    0xDD708000: (8, 3),  # INC_X2
    0xDD748000: (8, 4),  # DEC_X2
}
GLOBAL_ATOMIC_GLC = 0x10000
# Public gfx1030 SMEM, ordinary scalar pairs or raw buffer descriptors.
# Cache modifiers, swizzled/structured resources and special offsets are absent.
SMEM_ENCODING = 0xF4000000
SMEM_MASK = 0xFC000000
SMEM_NULL = 125
SMEM_LOAD_COUNTS = {0: 1, 1: 2, 2: 4, 3: 8, 4: 16,
                    8: 1, 9: 2, 10: 4, 11: 8, 12: 16}
# Untyped raw MUBUF byte, short and dword transfers (gfx1030). Restrict to the canonical
# RDNA raw descriptor flags and ordinary SGPR offsets or inline zero.
MUBUF_ENCODING = 0xE0000000
MUBUF_MASK = 0xFC000000
MUBUF_LOAD_WIDTHS = {8: 1, 9: 1, 10: 2, 11: 2, 12: 4, 13: 8, 15: 12, 14: 16}
MUBUF_LOAD_SIGNED = frozenset((9, 11))
MUBUF_STORE_WIDTHS = {24: 1, 26: 2, 28: 4, 29: 8, 31: 12, 30: 16}
MUBUF_WIDTHS = {**MUBUF_LOAD_WIDTHS, **MUBUF_STORE_WIDTHS}
MUBUF_COUNTS = {op: max(1, width // 4) for op, width in MUBUF_WIDTHS.items()}
MUBUF_RAW_FLAGS = 0x31014000
MUBUF_ZERO = 128
GLOBAL_LOAD_MASK = 0xFFFFF000
GLOBAL_SADDR_OFF = 0x7D
S_WAIT_LGKMCNT_ZERO = 0xBF8CC07F
S_WAIT_VMCNT_ZERO = 0xBF8C3F70
VGPR_SELECTOR_BASE = 256
VOP1_ENCODING = 0x7E000000
VOP1_MASK = 0xFE000000
VOPC_ENCODING = 0x7C000000
VOPC_MASK = 0xFE000000
VOP3A_ENCODING = 0xD4000000
VOP3A_MASK = 0xFC000000
VOP3P_ENCODING = 0xCC000000
VOP3P_MASK = 0xFF800000
V_PK_MAD_I16 = 0
V_PK_MUL_LO_U16 = 1
V_PK_ADD_I16 = 2
V_PK_SUB_I16 = 3
V_PK_LSHLREV_B16 = 4
V_PK_LSHRREV_B16 = 5
V_PK_ASHRREV_I16 = 6
V_PK_MAX_I16 = 7
V_PK_MIN_I16 = 8
V_PK_MAD_U16 = 9
V_PK_ADD_U16 = 10
V_PK_SUB_U16 = 11
V_PK_MAX_U16 = 12
V_PK_MIN_U16 = 13
V_PK_FMA_F16 = 14
V_PK_ADD_F16 = 15
V_PK_MUL_F16 = 16
V_PK_MIN_F16 = 17
V_PK_MAX_F16 = 18
PACKED_INTEGER = frozenset(range(V_PK_MAD_I16, V_PK_MIN_U16 + 1))
PACKED_FLOAT = frozenset(range(V_PK_FMA_F16, V_PK_MAX_F16 + 1))
# These VOP3P reductions produce a single dword, not two short results.
V_DOT2_I32_I16, V_DOT2_U32_U16 = 20, 21
V_DOT4_I32_I8, V_DOT4_U32_U8 = 22, 23
V_DOT8_I32_I4, V_DOT8_U32_U4 = 24, 25
PACKED_DOT = {
    V_DOT2_I32_I16: (16, True), V_DOT2_U32_U16: (16, False),
    V_DOT4_I32_I8: (8, True), V_DOT4_U32_U8: (8, False),
    V_DOT8_I32_I4: (4, True), V_DOT8_U32_U4: (4, False),
}
PACKED_OPS = PACKED_INTEGER | PACKED_FLOAT | frozenset(PACKED_DOT)
PACKED_TERNARY = frozenset((V_PK_MAD_I16, V_PK_MAD_U16, V_PK_FMA_F16))
PACKED_SIGNED_CLAMP = frozenset((V_PK_MAD_I16, V_PK_ADD_I16, V_PK_SUB_I16))
PACKED_UNSIGNED_CLAMP = frozenset((V_PK_MAD_U16, V_PK_ADD_U16, V_PK_SUB_U16))
PACKED_CLAMP = PACKED_SIGNED_CLAMP | PACKED_UNSIGNED_CLAMP
PACKED_CLAMP_CONTROL = 1 << 12  # internal bit after selectors and sign masks
# Explicit register-lane transfers and full-dword integer operations (gfx1030).
V_READLANE_B32, V_WRITELANE_B32 = 864, 865
V_BFM_B32 = 867
V_BCNT_U32_B32 = 868
V_MBCNT_LO_U32_B32 = 869
V_MBCNT_HI_U32_B32 = 870
MASKED_BIT_COUNTS = frozenset((V_MBCNT_LO_U32_B32, V_MBCNT_HI_U32_B32))
V_ADD_NC_U16, V_SUB_NC_U16 = 771, 772
V_MAD_U16, V_MAD_I16 = 832, 862
V_MIN3_I16, V_MIN3_U16 = 850, 851
V_MAX3_I16, V_MAX3_U16 = 853, 854
V_MED3_I16, V_MED3_U16 = 856, 857
V_MUL_LO_U32 = 361
V_MUL_HI_U32 = 362
V_MUL_HI_I32 = 364
V_XOR3_B32 = 376
V_PACK_B32_F16 = 785
V_CVT_PK_U16_U32 = 874
V_CVT_PK_I16_I32 = 875
V_PERM_B32 = 836
V_LSHL_ADD_U32 = 838
V_ADD_LSHL_U32 = 839
V_ADD3_U32 = 877
V_LSHL_OR_B32 = 879
V_AND_OR_B32 = 881
V_OR3_B32 = 882
V_MAD_U32_U16 = 883
V_MAD_I32_I16 = 885
V_SUB_NC_I32 = 886
V_ADD_NC_I32 = 895
V_MAD_I32_I24 = 322
V_MAD_U32_U24 = 323
V_BFE_U32 = 328
V_BFE_I32 = 329
V_BFI_B32 = 330
V_FMA_F32 = 331
V_LERP_U8 = 333
V_ALIGNBIT_B32 = 334
V_ALIGNBYTE_B32 = 335
V_MIN3_F32 = 337
V_MIN3_I32 = 338
V_MIN3_U32 = 339
V_MAX3_F32 = 340
V_MAX3_I32 = 341
V_MAX3_U32 = 342
V_MED3_F32 = 343
V_MED3_I32 = 344
V_MED3_U32 = 345
V_SAD_U8 = 346
V_SAD_HI_U8 = 347
V_SAD_U16 = 348
V_SAD_U32 = 349
V_CNDMASK_B32 = 1
V_CNDMASK_E64 = 256 + V_CNDMASK_B32
# gfx1030 VOP3B: carry/borrow input forms promote VOP2 opcodes 40..42.
V_ADD_CO_U32, V_SUB_CO_U32, V_SUBREV_CO_U32 = 783, 784, 793
V_ADD_CO_CI_U32, V_SUB_CO_CI_U32, V_SUBREV_CO_CI_U32 = 296, 297, 298
CARRY_INPUT_OPS = frozenset((V_ADD_CO_CI_U32, V_SUB_CO_CI_U32, V_SUBREV_CO_CI_U32))
CARRY_OPS = CARRY_INPUT_OPS | {V_ADD_CO_U32, V_SUB_CO_U32, V_SUBREV_CO_U32}
V_LSHLREV_B64, V_LSHRREV_B64, V_ASHRREV_I64 = 767, 768, 769
SHIFT64_OPS = frozenset((V_LSHLREV_B64, V_LSHRREV_B64, V_ASHRREV_I64))
V_MAD_U64_U32, V_MAD_I64_I32 = 374, 375
MAD64_OPS = frozenset((V_MAD_U64_U32, V_MAD_I64_I32))
V_MOV_B32 = 1
V_READFIRSTLANE_B32 = 2
V_CVT_F32_I32 = 5
V_CVT_F32_U32 = 6
V_CVT_U32_F32 = 7
V_CVT_I32_F32 = 8
V_CVT_F16_F32 = 10
V_CVT_F32_F16 = 11
V_CVT_RPI_I32_F32 = 12
V_CVT_FLR_I32_F32 = 13
V_CVT_OFF_F32_I4 = 14
V_CVT_F32_UBYTE0 = 17
V_CVT_F32_UBYTE1 = 18
V_CVT_F32_UBYTE2 = 19
V_CVT_F32_UBYTE3 = 20
V_FRACT_F32 = 32
V_TRUNC_F32 = 33
V_CEIL_F32 = 34
V_RNDNE_F32 = 35
V_FLOOR_F32 = 36
V_RCP_F32 = 42
V_RSQ_F32 = 46
V_SQRT_F32 = 51
V_NOT_B32 = 55
V_BFREV_B32 = 56
V_FFBH_U32 = 57
V_FFBL_B32 = 58
V_FFBH_I32 = 59
V_FREXP_EXP_I32_F32 = 63
V_FREXP_MANT_F32 = 64
V_CVT_F16_U16, V_CVT_F16_I16 = 80, 81
V_CVT_U16_F16, V_CVT_I16_F16 = 82, 83
SHORT_TO_HALF = frozenset((V_CVT_F16_U16, V_CVT_F16_I16))
HALF_TO_SHORT = frozenset((V_CVT_U16_F16, V_CVT_I16_F16))
V_RCP_F16 = 84
V_SQRT_F16 = 85
V_RSQ_F16 = 86
V_FREXP_MANT_F16, V_FREXP_EXP_I16_F16 = 89, 90
V_FLOOR_F16, V_CEIL_F16, V_TRUNC_F16 = 91, 92, 93
V_RNDNE_F16, V_FRACT_F16 = 94, 95
HALF_ROUND = frozenset((V_FLOOR_F16, V_CEIL_F16, V_TRUNC_F16,
                        V_RNDNE_F16, V_FRACT_F16))
V_ADD_F32 = 3
V_SUB_F32 = 4
V_SUBREV_F32 = 5
V_MUL_F32 = 8
V_MUL_I32_I24, V_MUL_HI_I32_I24 = 9, 10
V_MUL_U32_U24, V_MUL_HI_U32_U24 = 11, 12
V_DOT4C_I32_I8 = 13
V_MIN_F32 = 15
V_MAX_F32 = 16
V_MIN_I32 = 17
V_MAX_I32 = 18
V_MIN_U32 = 19
V_MAX_U32 = 20
V_LSHRREV_B32 = 22
V_ASHRREV_I32 = 24
V_LSHLREV_B32 = 26
V_AND_B32 = 27
V_OR_B32 = 28
V_XOR_B32 = 29
V_XNOR_B32 = 30
V_ADD_NC_U32 = 37
V_SUB_NC_U32 = 38
V_SUBREV_NC_U32 = 39
V_CVT_PKRTZ_F16_F32 = 47
V_ADD_F16, V_SUB_F16, V_SUBREV_F16, V_MUL_F16 = 50, 51, 52, 53
V_MAX_F16, V_MIN_F16, V_LDEXP_F16 = 57, 58, 59
V_LDEXP_F32 = 866
V_FMA_F16 = 843
V_MIN3_F16, V_MAX3_F16, V_MED3_F16 = 849, 852, 855
CMPX_OPCODE_OFFSET = 16
VCC_LO = 106
EXEC_LO = 126
S_AND_SAVEEXEC_B32 = 60
S_XOR_SAVEEXEC_B32 = 62
S_CBRANCH_EXECZ = 0xBF880000
S_CBRANCH_EXECNZ = 0xBF890000
BRANCH_OPS = (S_BRANCH, S_CBRANCH_SCC0, S_CBRANCH_SCC1,
              S_CBRANCH_EXECZ, S_CBRANCH_EXECNZ)


def _signed32(value: int) -> int:
    return (value ^ 0x80000000) - 0x80000000


def _atomic_alu(op: int, old: int, data: int, data2: int, *, bits: int = 32) -> int:
    """Calculate the next integer word; only the common ALU subset uses 64 bits."""
    mask = (1 << bits) - 1
    sign = 1 << (bits - 1)
    if op in LDS_ATOMIC_RETURN:
        op -= 32
    if op == 0:
        return (old + data) & mask
    if op == 1:
        return (old - data) & mask
    if op == 2:
        return (data - old) & mask
    if op == 3:
        return 0 if old >= data else old + 1
    if op == 4:
        return data if old == 0 or old > data else old - 1
    if op == 5:
        return old if (old ^ sign) - sign <= (data ^ sign) - sign else data
    if op == 6:
        return old if (old ^ sign) - sign >= (data ^ sign) - sign else data
    if op == 7:
        return min(old, data)
    if op == 8:
        return max(old, data)
    if op == 9:
        return old & data
    if op == 10:
        return old | data
    if op == 11:
        return old ^ data
    if op == 12:
        return (old & ~data) | data2
    if op == 13:  # returning exchange (45), not ordinary store (13)
        return data
    if op == 16:
        return data2 if old == data else old
    raise AssertionError("unvalidated integer atomic")


def _float32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def _float_bits(value: float) -> int:
    # Fixed synthetic mode: round to nearest-even, keep denormals and
    # canonicalise NaNs. Do not model the hardware's programmable FP mode.
    if math.isnan(value):
        return 0x7FC00000
    try:
        return struct.unpack("<I", struct.pack("<f", value))[0]
    except OverflowError:
        return 0xFF800000 if value < 0 else 0x7F800000


def _finite_significand(bits: int) -> tuple[int, int]:
    """Return a signed integer significand and binary scale for finite FP32."""
    exponent = (bits >> 23) & 0xFF
    significand = bits & 0x7FFFFF
    if exponent:
        significand |= 1 << 23
    return (-significand if bits & 0x80000000 else significand,
            max(1, exponent) - 150)


def _fma_f32(a: int, b: int, c: int) -> int:
    """One exact product-plus-sum, rounded once in the fixed wave FP mode."""
    magnitudes = tuple(bits & 0x7FFFFFFF for bits in (a, b, c))
    infinity = 0x7F800000
    nan = 0x7FC00000
    product_sign = (a ^ b) & 0x80000000
    if any(value > infinity for value in magnitudes):
        return nan
    if infinity in magnitudes[:2]:
        if 0 in magnitudes[:2] or (magnitudes[2] == infinity
                                   and product_sign != (c & 0x80000000)):
            return nan
        return product_sign | infinity
    if magnitudes[2] == infinity:
        return c
    sa, ea = _finite_significand(a)
    sb, eb = _finite_significand(b)
    sc, ec = _finite_significand(c)
    # 2**-298 is the smallest possible finite product scale. Accumulating
    # at that scale cannot lose a low bit even across extreme cancellation.
    exact = (sa * sb << (ea + eb + 298)) + (sc << (ec + 298))
    if not exact:
        # Exact cancellation is +0 in round-to-nearest; two zero terms
        # of the same negative sign produce -0 instead.
        return product_sign & c & 0x80000000 if (sa == 0 or sb == 0) and sc == 0 else 0
    sign = 0x80000000 if exact < 0 else 0
    magnitude = abs(exact)
    highest = magnitude.bit_length() - 1 - 298
    unit = max(-149, highest - 23)
    shift = unit + 298
    significand, remainder = divmod(magnitude, 1 << shift)
    half = 1 << (shift - 1)
    if remainder > half or (remainder == half and significand & 1):
        significand += 1
    if not significand:
        return sign
    if significand == 1 << 24:
        significand >>= 1
        unit += 1
    exponent = unit + significand.bit_length() - 1
    if exponent > 127:
        return sign | infinity
    if exponent < -126:
        return sign | significand
    return sign | ((exponent + 127) << 23) | (significand & 0x7FFFFF)


def _is_nan_f32(bits: int) -> bool:
    return (bits & 0x7FFFFFFF) > 0x7F800000


def _order_key_f32(bits: int) -> int:
    """Order non-NaN encodings, negative values reversed, including signed zeros."""
    return bits ^ (MASK32 if bits & 0x80000000 else 0x80000000)


def _extremum_f32(a: int, b: int, *, maximum: bool) -> int:
    """RDNA2 IEEE-style selection in the fixed synthetic FP32 subset.

    Unlike arithmetic's canonical NaN, a selected input is returned as
    its exact bits. Quiet a signalling NaN before considering the numeric
    operand; quiet NaNs do not win over a number. The documented signed
    zero choice follows the order of the raw non-NaN keys.
    """
    for value in (a, b):
        if _is_nan_f32(value) and not value & 0x400000:
            return value | 0x400000
    if _is_nan_f32(a):
        return b
    if _is_nan_f32(b):
        return a
    left, right = _order_key_f32(a), _order_key_f32(b)
    if maximum:
        return a if left >= right else b
    return a if left < right else b


def _min_f32(a: int, b: int) -> int:
    return _extremum_f32(a, b, maximum=False)


def _max_f32(a: int, b: int) -> int:
    return _extremum_f32(a, b, maximum=True)


def _min3_f32(a: int, b: int, c: int) -> int:
    return _min_f32(_min_f32(a, b), c)


def _max3_f32(a: int, b: int, c: int) -> int:
    return _max_f32(_max_f32(a, b), c)


def _med3_f32(a: int, b: int, c: int) -> int:
    if any(_is_nan_f32(bits) for bits in (a, b, c)):
        return _min3_f32(a, b, c)
    top = _max3_f32(a, b, c)

    def equal(value):
        # Numeric equality, not raw bit equality: opposite zero signs
        # are equal for the median's documented tie selection.
        return top == value or not ((top | value) & 0x7FFFFFFF)

    if equal(a):
        return _max_f32(b, c)
    if equal(b):
        return _max_f32(a, c)
    return _max_f32(a, b)


FLOAT_SELECTION = {
    V_MIN_F32: _min_f32,
    V_MAX_F32: _max_f32,
}
FLOAT_TERNARY = {
    V_FMA_F32: _fma_f32,
    V_MIN3_F32: _min3_f32,
    V_MAX3_F32: _max3_f32,
    V_MED3_F32: _med3_f32,
}


def _float_to_int(bits: int, low: int, high: int, rounding=math.trunc) -> int:
    value = _float32(bits)
    if math.isnan(value):
        return 0
    # Clamp infinities and out-of-range values before rounding. The
    # mathematical integer endpoints are themselves fixed under every
    # admitted rounding rule.
    return rounding(min(high, max(low, value))) & MASK32


def _round_float(bits: int, operation) -> int:
    """Round one FP32 lane to an integral FP32 in the fixed synthetic mode."""
    value = _float32(bits)
    if not math.isfinite(value):
        return _float_bits(value)
    integral = operation(value)
    # Python's integer rounding loses the sign of zero. Restore it
    # explicitly; all nonzero integral FP32 results are exactly representable.
    if integral == 0:
        return bits & 0x80000000
    return _float_bits(float(integral))


def _fract_f32(bits: int) -> int:
    """DX-style nonnegative fractional part, rounded once below unity."""
    if (bits & 0x7FFFFFFF) >= 0x7F800000:
        return 0x7FC00000
    if bits & 0x7FFFFFFF == 0:
        return 0
    # floor of a finite binary32 value is exactly representable. Reuse
    # the exact FMA path to avoid any intermediate floating-point rounding.
    negative_floor = _float_bits(float(-math.floor(_float32(bits))))
    return min(0x3F7FFFFF, _fma_f32(bits, 0x3F800000, negative_floor))


def _frexp_f32(bits: int) -> tuple[int, int]:
    """Normalized binary32 significand bits and signed exponent word."""
    magnitude = bits & 0x7FFFFFFF
    if magnitude == 0 or magnitude >= 0x7F800000:
        # This is selection, not arithmetic: preserve the special word.
        return bits, 0
    significand, scale = _finite_significand(magnitude)
    width = significand.bit_length()
    fraction = (significand << (24 - width)) & 0x7FFFFF
    mantissa = (bits & 0x80000000) | 0x3F000000 | fraction
    return mantissa, (width + scale) & MASK32


FLOAT_DECOMPOSE = {
    V_FRACT_F32: _fract_f32,
    V_FREXP_EXP_I32_F32: lambda a: _frexp_f32(a)[1],
    V_FREXP_MANT_F32: lambda a: _frexp_f32(a)[0],
}


FLOAT_ROUND = {
    V_TRUNC_F32: math.trunc,
    V_CEIL_F32: math.ceil,
    V_RNDNE_F32: round,
    V_FLOOR_F32: math.floor,
}


def _wave_half_to_single(bits: int) -> int:
    bits &= 0xffff
    if bits & 0x7c00 == 0x7c00 and bits & 0x3ff:
        return 0x7fc00000
    return half_to_single(bits)


def _wave_single_to_half(bits: int, mode=0) -> int:
    # Preserve the wave model's canonical quiet NaN policy, independent
    # of the CPU's payload-preserving F16C conversion. The ordinary
    # nonpacked operation zeroes the unused high half in this model.
    if bits & 0x7f800000 == 0x7f800000 and bits & 0x7fffff:
        return 0x7e00
    return single_to_half(bits, mode)


def _half_units(raw: int) -> int:
    """Magnitude of a finite binary16 value in units of 2**-24."""
    exponent, fraction = (raw >> 10) & 31, raw & 1023
    return ((1024 + fraction) << (exponent - 1)) if exponent else fraction


def _round_half_units(magnitude: int, fractional_bits: int, sign: int) -> int:
    """Round an exact nonnegative fixed-point value directly to binary16."""
    # Keep eleven significant bits, or the subnormal grid if coarser.
    # Multiplication uses the 2**-48 grid; addition uses 2**-24.
    shift = max(fractional_bits - 24, magnitude.bit_length() - 11, 0)
    whole, remainder = divmod(magnitude, 1 << shift)
    if shift and (remainder > (1 << (shift - 1)) or
                  (remainder == (1 << (shift - 1)) and whole & 1)):
        whole += 1
    units = whole << (shift + 24 - fractional_bits)
    if units < 1024:
        return sign | units
    top = units.bit_length() - 1
    exponent = top - 9
    if exponent >= 31:
        return sign | 0x7c00
    return sign | (exponent << 10) | ((units >> (top - 10)) & 1023)



def _frexp_f16(raw: int) -> tuple[int, int]:
    """Normalized binary16 significand and signed low-WORD exponent."""
    raw &= 0xffff
    magnitude = raw & 0x7fff
    if not magnitude or magnitude >= 0x7c00:
        # Like FP32 FREXP this selects, rather than computes, the input
        # special value. Preserve signed zero and every NaN payload.
        return raw, 0
    field, fraction = magnitude >> 10, magnitude & 1023
    if field:
        power = field - 14
    else:
        # The highest nonzero bit of an exact subnormal becomes the
        # implicit leading bit of the significand in [0.5, 1).
        width = fraction.bit_length()
        power = width - 24
        fraction = (fraction << (11 - width)) & 1023
    return (raw & 0x8000) | 0x3800 | fraction, power & 0xffff


HALF_DECOMPOSE = {
    V_FREXP_MANT_F16: lambda a: _frexp_f16(a)[0],
    V_FREXP_EXP_I16_F16: lambda a: _frexp_f16(a)[1],
}


def _round_f16(op: int, value: int) -> int:
    """Integral or DX fractional rounding on the exact binary16 grid."""
    sign, magnitude = value & 0x8000, value & 0x7fff
    if magnitude > 0x7c00:
        return 0x7e00
    if magnitude == 0x7c00:
        return 0x7e00 if op == V_FRACT_F16 else sign | magnitude
    unit = 1 << 24
    units = _half_units(magnitude)
    whole, remainder = divmod(units, unit)
    if op == V_FRACT_F16:
        # Exact nonnegative modulus of the signed value, with one
        # nearest-even rounding. As for F32 fract, remain below unity.
        fraction = (-units if sign else units) % unit
        return min(0x3bff, _round_half_units(fraction, 24, 0))
    if (op == V_FLOOR_F16 and sign and remainder
            or op == V_CEIL_F16 and not sign and remainder
            or op == V_RNDNE_F16 and (remainder > unit // 2
                                      or remainder == unit // 2 and whole & 1)):
        whole += 1
    # Integral results of finite halves are exact. Zero retains its
    # input sign, including ceil of a small negative or a tie to zero.
    return _round_half_units(whole * unit, 24, sign)


def _ldexp_bits(value: int, power: int, *, half=False) -> int:
    """Scale a finite IEEE word by a signed integral power of two, once."""
    width, fraction_bits, bias = (16, 10, 15) if half else (32, 23, 127)
    word_mask = (1 << width) - 1
    sign_bit = 1 << (width - 1)
    fraction_mask = (1 << fraction_bits) - 1
    infinity = sign_bit - (1 << fraction_bits)
    sign, magnitude = value & sign_bit, value & (sign_bit - 1)
    if magnitude > infinity:
        return infinity | (1 << (fraction_bits - 1))
    if magnitude in (0, infinity):
        return sign | magnitude
    power = ((power & word_mask) ^ sign_bit) - sign_bit
    field = magnitude >> fraction_bits
    significand = (magnitude & fraction_mask) | ((1 << fraction_bits) if field else 0)
    scale = max(1, field) - bias - fraction_bits + power
    highest = scale + significand.bit_length() - 1
    minimum = 1 - bias - fraction_bits
    # In particular, never allocate an integer proportional to an
    # adversarial signed source exponent. Outside these bounds the
    # rounded result is already determined, even for subnormal input.
    if highest > bias:
        return sign | infinity
    if highest < minimum - 1:
        return sign
    unit = max(minimum, highest - fraction_bits)
    shift = unit - scale
    if shift > 0:
        rounded, tail = divmod(significand, 1 << shift)
        midpoint = 1 << (shift - 1)
        if tail > midpoint or (tail == midpoint and rounded & 1):
            rounded += 1
    else:
        rounded = significand << -shift
    if not rounded:
        return sign
    if rounded == 1 << (fraction_bits + 1):
        rounded >>= 1
        unit += 1
    exponent = unit + rounded.bit_length() - 1
    if exponent > bias:
        return sign | infinity
    if exponent < 1 - bias:
        return sign | rounded
    return sign | ((exponent + bias) << fraction_bits) | (rounded & fraction_mask)


def _half_arithmetic(op: int, left: int, right: int) -> int:
    """Unmodified low-half arithmetic in the fixed wave numeric policy."""
    a, b = left & 0xffff, right & 0xffff
    if op == V_LDEXP_F16:
        return _ldexp_bits(a, b, half=True)
    if op == V_SUBREV_F16:
        a, b = b, a
    if op in (V_SUB_F16, V_SUBREV_F16):
        b ^= 0x8000
    aa, bb = a & 0x7fff, b & 0x7fff
    if aa > 0x7c00 or bb > 0x7c00:
        return 0x7e00
    if op == V_MUL_F16:
        sign = (a ^ b) & 0x8000
        if aa == 0x7c00 or bb == 0x7c00:
            return 0x7e00 if aa == 0 or bb == 0 else sign | 0x7c00
        return _round_half_units(_half_units(aa) * _half_units(bb), 48, sign)
    if aa == bb == 0x7c00:
        return a if a == b else 0x7e00
    if aa == 0x7c00 or bb == 0x7c00:
        return a if aa == 0x7c00 else b
    x, y = _half_units(aa), _half_units(bb)
    total = (-x if a & 0x8000 else x) + (-y if b & 0x8000 else y)
    # Under nearest-even, exact cancellation is +0 except -0 + -0.
    sign = 0x8000 if total < 0 or (total == 0 and a == b == 0x8000) else 0
    return _round_half_units(abs(total), 24, sign)


def _fma_f16(a: int, b: int, c: int) -> int:
    """One exact half product-plus-sum on the 2**-48 grid."""
    a, b, c = a & 0xffff, b & 0xffff, c & 0xffff
    aa, bb, cc = a & 0x7fff, b & 0x7fff, c & 0x7fff
    infinity, nan = 0x7c00, 0x7e00
    product_sign = (a ^ b) & 0x8000
    if max(aa, bb, cc) > infinity:
        return nan
    if infinity in (aa, bb):
        if 0 in (aa, bb) or (cc == infinity and product_sign != c & 0x8000):
            return nan
        return product_sign | infinity
    if cc == infinity:
        return c
    product = _half_units(aa) * _half_units(bb)
    addend = _half_units(cc) << 24
    exact = (-product if product_sign else product) + (-addend if c & 0x8000 else addend)
    if not exact:
        # Exact cancellation is +0; two negative zero terms retain -0.
        return product_sign & c & 0x8000 if not product and not addend else 0
    return _round_half_units(abs(exact), 48, 0x8000 if exact < 0 else 0)


def _signed16(value: int) -> int:
    return value - 65536 if value & 0x8000 else value


def _packed_integer(op: int, chosen: tuple[int, ...], *, clamp=False) -> int:
    """Independent short arithmetic, with saturation before truncation."""
    if clamp and op in PACKED_SIGNED_CLAMP:
        chosen = tuple(_signed16(value) for value in chosen)
    a, b = chosen[:2]
    if op in (V_PK_MAD_I16, V_PK_MAD_U16):
        value = a * b + chosen[2]
    elif op == V_PK_MUL_LO_U16:
        value = a * b
    elif op in (V_PK_ADD_I16, V_PK_ADD_U16):
        value = a + b
    elif op in (V_PK_SUB_I16, V_PK_SUB_U16):
        value = a - b
    elif op == V_PK_LSHLREV_B16:
        value = b << (a & 15)
    elif op == V_PK_LSHRREV_B16:
        value = b >> (a & 15)
    elif op == V_PK_ASHRREV_I16:
        value = _signed16(b) >> (a & 15)
    elif op in (V_PK_MAX_I16, V_PK_MIN_I16):
        select = max if op == V_PK_MAX_I16 else min
        value = select(_signed16(a), _signed16(b))
    elif op in (V_PK_MAX_U16, V_PK_MIN_U16):
        select = max if op == V_PK_MAX_U16 else min
        value = select(a, b)
    else:
        raise AssertionError("invalid packed integer operation")
    if clamp:
        minimum, maximum = (-32768, 32767) if op in PACKED_SIGNED_CLAMP else (0, 65535)
        value = min(maximum, max(minimum, value))
    return value & 0xffff


def _packed_short(op: int, inputs: tuple[int, ...], controls: int) -> int:
    # Each destination half has a distinct three-bit source selector
    # and three-bit sign-negation mask, after register words are read.
    result = 0
    for half in range(2):
        select = (controls >> (half * 3)) & 7
        negate = (controls >> (6 + half * 3)) & 7
        chosen = tuple(((value >> (16 if select & (1 << i) else 0)) & 0xffff) ^
                       (0x8000 if negate & (1 << i) else 0)
                       for i, value in enumerate(inputs))
        if op in PACKED_INTEGER:
            value = _packed_integer(op, chosen, clamp=bool(controls & PACKED_CLAMP_CONTROL))
        elif op == V_PK_FMA_F16:
            value = _fma_f16(*chosen)
        elif op in (V_PK_MIN_F16, V_PK_MAX_F16):
            value = _extremum_f16(*chosen, maximum=op == V_PK_MAX_F16)
        else:
            value = _half_arithmetic(V_ADD_F16 if op == V_PK_ADD_F16 else V_MUL_F16,
                                     *chosen)
        result |= value << (16 * half)
    return result


def _is_nan_f16(bits: int) -> bool:
    return (bits & 0x7fff) > 0x7c00


def _extremum_f16(a: int, b: int, *, maximum: bool) -> int:
    """IEEE-style low-half selection, preserving the selected raw payload."""
    a, b = a & 0xffff, b & 0xffff
    for value in (a, b):
        if _is_nan_f16(value) and not value & 0x200:
            return value | 0x200
    if _is_nan_f16(a):
        return b
    if _is_nan_f16(b):
        return a
    # Monotone non-NaN keys include the signed-zero tie ordering.
    left = a ^ (0xffff if a & 0x8000 else 0x8000)
    right = b ^ (0xffff if b & 0x8000 else 0x8000)
    return (a if left >= right else b) if maximum else (a if left < right else b)


def _half_ternary(op: int, a: int, b: int, c: int) -> int:
    a, b, c = a & 0xffff, b & 0xffff, c & 0xffff
    if op == V_MIN3_F16 or (op == V_MED3_F16 and any(
            _is_nan_f16(v) for v in (a, b, c))):
        return _extremum_f16(_extremum_f16(a, b, maximum=False), c, maximum=False)
    top = _extremum_f16(_extremum_f16(a, b, maximum=True), c, maximum=True)
    if op == V_MAX3_F16:
        return top
    # As in FP32, +0 and -0 compare numerically equal when choosing
    # the remaining pair, rather than imposing a sorted-bit median.
    if top == a or not ((top | a) & 0x7fff):
        return _extremum_f16(b, c, maximum=True)
    if top == b or not ((top | b) & 0x7fff):
        return _extremum_f16(a, c, maximum=True)
    return _extremum_f16(a, b, maximum=True)


HALF_SELECTION = frozenset((V_MIN_F16, V_MAX_F16))
HALF_TERNARY = frozenset((V_FMA_F16, V_MIN3_F16, V_MAX3_F16, V_MED3_F16))
HALF_BINARY = frozenset((V_ADD_F16, V_SUB_F16, V_SUBREV_F16, V_MUL_F16, V_LDEXP_F16)) | HALF_SELECTION


def _short_to_half(word: int, signed: bool) -> int:
    value = word & 0xffff
    if signed:
        value = _signed16(value)
    return _round_half_units(abs(value), 0, 0x8000 if value < 0 else 0)


def _half_to_short(word: int, signed: bool) -> int:
    # Binary16 widening is exact. Use the existing fixed truncate/clamp
    # rule on that value, then retain only the result's low WORD.
    low, high = (-32768, 32767) if signed else (0, 65535)
    return _float_to_int(_wave_half_to_single(word), low, high) & 0xffff


CONVERSIONS = {
    V_CVT_F32_I32: lambda a: _float_bits(float(_signed32(a))),
    V_CVT_F32_U32: lambda a: _float_bits(float(a)),
    V_CVT_U32_F32: lambda a: _float_to_int(a, 0, MASK32),
    V_CVT_I32_F32: lambda a: _float_to_int(a, -(1 << 31), (1 << 31) - 1),
    V_CVT_F16_F32: _wave_single_to_half,
    V_CVT_F32_F16: _wave_half_to_single,
    V_CVT_F16_U16: lambda a: _short_to_half(a, False),
    V_CVT_F16_I16: lambda a: _short_to_half(a, True),
    V_CVT_U16_F16: lambda a: _half_to_short(a, False),
    V_CVT_I16_F16: lambda a: _half_to_short(a, True),
    # The RPI name denotes nearest with ties toward +infinity, not
    # nearest-even, and floor moves negative fractions toward -infinity.
    V_CVT_RPI_I32_F32: lambda a: _float_to_int(
        a, -(1 << 31), (1 << 31) - 1, lambda x: math.floor(x + 0.5)),
    V_CVT_FLR_I32_F32: lambda a: _float_to_int(
        a, -(1 << 31), (1 << 31) - 1, math.floor),
    # Four-bit signed interpolation offset; the high 28 source bits
    # play no part and every resulting binary fraction is exact.
    V_CVT_OFF_F32_I4: lambda a: _float_bits(((a & 15) ^ 8) / 16 - 0.5),
    V_CVT_F32_UBYTE0: lambda a: _float_bits(float(a & 0xFF)),
    V_CVT_F32_UBYTE1: lambda a: _float_bits(float((a >> 8) & 0xFF)),
    V_CVT_F32_UBYTE2: lambda a: _float_bits(float((a >> 16) & 0xFF)),
    V_CVT_F32_UBYTE3: lambda a: _float_bits(float(a >> 24)),
}


def _sqrt_float(word: int, half: bool) -> int:
    """Fixed ordinary square root, rounded once to the target format."""
    fraction_bits, exponent_bits, bias = (10, 5, 15) if half else (23, 8, 127)
    sign_mask = 1 << (fraction_bits + exponent_bits)
    exponent_max = (1 << exponent_bits) - 1
    fraction_mask = (1 << fraction_bits) - 1
    sign = word & sign_mask
    fraction = word & fraction_mask
    exponent = (word >> fraction_bits) & exponent_max
    infinity = exponent_max << fraction_bits
    nan = infinity | (1 << (fraction_bits - 1))
    # RDNA2's ordinary FP32 square root flushes a denormal input
    # to its signed zero; the ordinary FP16 operation retains it.
    if exponent == 0 and (not fraction or not half):
        return sign
    if sign or (exponent == exponent_max and fraction):
        return nan
    if exponent == exponent_max:
        return infinity
    # x = significand * 2**scale. Choose the grid for sqrt(x);
    # every nonzero finite root in these formats is normal. Scaling
    # the radicand into squared grid units always shifts left.
    significand = ((1 << fraction_bits) | fraction) if exponent else fraction
    scale = max(1, exponent) - bias - fraction_bits
    root_exponent = (significand.bit_length() - 1 + scale) // 2
    radicand = significand << (scale + 2 * (fraction_bits - root_exponent))
    root = math.isqrt(radicand)
    # Compare against the exact midpoint between adjacent roots,
    # including nearest-even at an exact midpoint.
    midpoint = (2 * root + 1) ** 2
    if 4 * radicand > midpoint or (4 * radicand == midpoint and root & 1):
        root += 1
    if root == 1 << (fraction_bits + 1):
        root >>= 1
        root_exponent += 1
    return ((root_exponent + bias) << fraction_bits) | (root & fraction_mask)


def _reciprocal_float(word: int, half: bool) -> int:
    """Round the ordinary reciprocal once on an exact target-format grid."""
    fraction_bits, exponent_bits, bias = (10, 5, 15) if half else (23, 8, 127)
    sign_mask = 1 << (fraction_bits + exponent_bits)
    exponent_max = (1 << exponent_bits) - 1
    fraction_mask = (1 << fraction_bits) - 1
    sign = word & sign_mask
    fraction = word & fraction_mask
    exponent = (word >> fraction_bits) & exponent_max
    infinity = exponent_max << fraction_bits
    if exponent == exponent_max:
        return infinity | (1 << (fraction_bits - 1)) if fraction else sign
    # Ordinary FP32 RCP flushes denormals on input and output.
    # FP16 admits gradual underflow in both directions.
    if exponent == 0 and (not fraction or not half):
        return sign | infinity
    significand = ((1 << fraction_bits) | fraction) if exponent else fraction
    scale = max(1, exponent) - bias - fraction_bits
    # For x = significand * 2**scale, floor(log2(1/x)) is
    # -scale-ceil(log2(significand)), without host FP estimates.
    result_exponent = -scale - (significand - 1).bit_length()
    if result_exponent > bias:
        return sign | infinity
    grid_exponent = max(1 - bias, result_exponent)
    power = fraction_bits - grid_exponent - scale
    numerator = 1 << max(power, 0)
    denominator = significand << max(-power, 0)
    rounded, remainder = divmod(numerator, denominator)
    if 2 * remainder > denominator or (2 * remainder == denominator and rounded & 1):
        rounded += 1
    if rounded == 1 << (fraction_bits + 1):
        rounded >>= 1
        grid_exponent += 1
    if grid_exponent > bias:
        return sign | infinity
    if rounded < 1 << fraction_bits:
        return sign | (rounded if half else 0)
    return sign | ((grid_exponent + bias) << fraction_bits) | (rounded & fraction_mask)


def _reciprocal_sqrt_float(word: int, half: bool) -> int:
    """Round 1/sqrt(x) directly, without rounding an intermediate root."""
    fraction_bits, exponent_bits, bias = (10, 5, 15) if half else (23, 8, 127)
    sign_mask = 1 << (fraction_bits + exponent_bits)
    exponent_max = (1 << exponent_bits) - 1
    fraction_mask = (1 << fraction_bits) - 1
    sign = word & sign_mask
    fraction = word & fraction_mask
    exponent = (word >> fraction_bits) & exponent_max
    infinity = exponent_max << fraction_bits
    nan = infinity | (1 << (fraction_bits - 1))
    # Ordinary FP32 flushes input denormals; FP16 retains them.
    if exponent == 0 and (not fraction or not half):
        return sign | infinity
    if sign or (exponent == exponent_max and fraction):
        return nan
    if exponent == exponent_max:
        return 0
    significand = ((1 << fraction_bits) | fraction) if exponent else fraction
    scale = max(1, exponent) - bias - fraction_bits
    # floor(log2(1/x)) = -scale-ceil(log2(significand)).
    # Halve that floor to get the output exponent. Every positive
    # finite input supported here has a normal reciprocal square root.
    result_exponent = (-scale - (significand - 1).bit_length()) // 2
    # In squared destination-grid units y*y is exactly num/den.
    power = 2 * (fraction_bits - result_exponent) - scale
    numerator = 1 << max(power, 0)
    denominator = significand << max(-power, 0)
    rounded = math.isqrt(numerator // denominator)
    midpoint = denominator * (2 * rounded + 1) ** 2
    if 4 * numerator > midpoint or (4 * numerator == midpoint and rounded & 1):
        rounded += 1
    if rounded == 1 << (fraction_bits + 1):
        rounded >>= 1
        result_exponent += 1
    return ((result_exponent + bias) << fraction_bits) | (rounded & fraction_mask)


def _reverse_bits(value: int) -> int:
    for shift, mask in ((1, 0x55555555), (2, 0x33333333), (4, 0x0F0F0F0F),
                        (8, 0x00FF00FF), (16, 0x0000FFFF)):
        value = ((value & mask) << shift) | ((value >> shift) & mask)
    return value


def _first_high(value: int) -> int:
    return 32 - value.bit_length() if value else MASK32


UNARY_BITS = {
    V_NOT_B32: lambda a: a ^ MASK32,
    V_BFREV_B32: _reverse_bits,
    V_FFBH_U32: _first_high,
    V_FFBL_B32: lambda a: (a & -a).bit_length() - 1 if a else MASK32,
    V_FFBH_I32: lambda a: _first_high(a ^ MASK32 if a & 0x80000000 else a),
}


# Promoted GFX10 VOP1 instructions have the same single-source operation
# in VOP3A, at opcode 384 + the compact VOP1 opcode. READFIRSTLANE has a
# scalar destination and is not included in this vector-write family.
UNARY_VOP1 = {V_MOV_B32: "move",
              **dict.fromkeys(CONVERSIONS, "convert"),
              **dict.fromkeys(FLOAT_ROUND, "float-round"),
              V_SQRT_F32: "sqrt-float", V_SQRT_F16: "sqrt-float",
              V_RCP_F32: "rcp-float", V_RCP_F16: "rcp-float",
              V_RSQ_F32: "rsq-float", V_RSQ_F16: "rsq-float",
              **dict.fromkeys(HALF_ROUND, "half-round"),
              **dict.fromkeys(HALF_DECOMPOSE, "half-decompose"),
              **dict.fromkeys(FLOAT_DECOMPOSE, "float-decompose"),
              **dict.fromkeys(UNARY_BITS, "unary-bits")}
VOP3_UNARY = {384 + op: op for op in UNARY_VOP1}


FLOAT_BINARY = {
    V_ADD_F32: operator.add,
    V_SUB_F32: operator.sub,
    V_SUBREV_F32: lambda a, b: b - a,
    V_MUL_F32: operator.mul,
}
FLOAT_INLINE = {240 + index: _float_bits(value) for index, value in
                enumerate((0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0))}


# The four ordinary multiply forms use only the low 24 source bits,
# with a full-width result word. The high signed product is sign-extended.
PRODUCT24 = {
    V_MUL_I32_I24: lambda a, b: _signed24(a) * _signed24(b),
    V_MUL_HI_I32_I24: lambda a, b: (_signed24(a) * _signed24(b)) >> 32,
    V_MUL_U32_U24: lambda a, b: (a & 0xffffff) * (b & 0xffffff),
    V_MUL_HI_U32_U24: lambda a, b: ((a & 0xffffff) * (b & 0xffffff)) >> 32,
}


def _integer_dot(a: int, b: int, accumulator: int, width: int,
                 signed: bool, clamp: bool = False) -> int:
    """Reduce all subwords and the dword addend before wrapping or clamping."""
    mask, sign = (1 << width) - 1, 1 << (width - 1)
    def element(word, shift):
        field = (word >> shift) & mask
        return (field ^ sign) - sign if signed else field

    value = (_signed32(accumulator) if signed else accumulator)
    value += sum(element(a, shift) * element(b, shift)
                 for shift in range(0, 32, width))
    if clamp:
        minimum, maximum = (-(1 << 31), (1 << 31) - 1) if signed else (0, MASK32)
        value = max(minimum, min(maximum, value))
    return value & MASK32


def _dot4c_i8(a: int, b: int, previous: int) -> int:
    """Four signed byte products plus the old dword destination, wrapping."""
    return _integer_dot(a, b, previous, 8, True)


# Reverse shifts take the count from the first source, independently per lane.
BINARY_U32 = {
    **PRODUCT24,
    V_MIN_I32: lambda a, b: min(_signed32(a), _signed32(b)),
    V_MAX_I32: lambda a, b: max(_signed32(a), _signed32(b)),
    V_MIN_U32: min,
    V_MAX_U32: max,
    V_LSHRREV_B32: lambda count, value: value >> (count & 31),
    V_ASHRREV_I32: lambda count, value: _signed32(value) >> (count & 31),
    V_LSHLREV_B32: lambda count, value: value << (count & 31),
    V_AND_B32: operator.and_,
    V_OR_B32: operator.or_,
    V_XOR_B32: operator.xor,
    V_XNOR_B32: lambda a, b: ~(a ^ b),
    V_ADD_NC_U32: operator.add,
    V_SUB_NC_U32: operator.sub,
    V_SUBREV_NC_U32: lambda a, b: b - a,
    V_CVT_PKRTZ_F16_F32: lambda a, b: (_wave_single_to_half(a, 3) |
                                      (_wave_single_to_half(b, 3) << 16)),
}
VOP2_OPS = frozenset((V_CNDMASK_B32, V_DOT4C_I32_I8, *BINARY_U32, *FLOAT_BINARY, *FLOAT_SELECTION, *HALF_BINARY))
# gfx1030 promotes these VOP2 opcodes by 256 in VOP3A. CNDMASK
# uses an explicit third mask source and follows its own decode path.
VOP3_BINARY = {256 + op: op for op in (
    V_ADD_F32, V_SUB_F32, V_SUBREV_F32, V_MUL_F32, V_MIN_F32, V_MAX_F32,
    *PRODUCT24,
    V_MIN_I32, V_MAX_I32, V_MIN_U32, V_MAX_U32,
    V_LSHRREV_B32, V_ASHRREV_I32, V_LSHLREV_B32,
    V_AND_B32, V_OR_B32, V_XOR_B32, V_XNOR_B32, V_ADD_NC_U32, V_SUB_NC_U32, V_SUBREV_NC_U32,
    V_CVT_PKRTZ_F16_F32, V_ADD_F16, V_SUB_F16, V_SUBREV_F16, V_MUL_F16,
    V_MIN_F16, V_MAX_F16, V_LDEXP_F16,
)}
# These opcodes have only a VOP3 encoding, not a promoted VOP2.
# Keep VOP2_OPS captured before extending the shared binary ALU table.
VOP3_PRODUCTS = {
    V_MUL_LO_U32: operator.mul,
    V_MUL_HI_U32: lambda a, b: (a * b) >> 32,
    V_MUL_HI_I32: lambda a, b: (_signed32(a) * _signed32(b)) >> 32,
}
VOP3_BINARY.update({op: op for op in VOP3_PRODUCTS})
VOP3_BINARY[V_LDEXP_F32] = V_LDEXP_F32
BINARY_U32.update(VOP3_PRODUCTS)
# Full-width signed add/sub are VOP3A-only.  Their optional CLAMP
# limits the mathematical signed result before dword reduction.
VOP3_SIGNED_ADD_SUB = {
    V_ADD_NC_I32: lambda a, b: _signed32(a) + _signed32(b),
    V_SUB_NC_I32: lambda a, b: _signed32(a) - _signed32(b),
}
VOP3_BINARY.update({op: op for op in VOP3_SIGNED_ADD_SUB})
BINARY_U32.update(VOP3_SIGNED_ADD_SUB)

# These two unsigned short forms have an explicitly documented OP_SEL
# field and optional saturation. No promoted VOP2 form exists.
VOP3_SHORT_ADD_SUB = {
    V_ADD_NC_U16: operator.add,
    V_SUB_NC_U16: operator.sub,
}
VOP3_BINARY.update({op: op for op in VOP3_SHORT_ADD_SUB})

# Six short integer order statistics use all four OP_SEL bits.
VOP3_SHORT_EXTREMA = frozenset((V_MIN3_I16, V_MIN3_U16, V_MAX3_I16,
                                V_MAX3_U16, V_MED3_I16, V_MED3_U16))
VOP3_SHORT_SIGNED = frozenset((V_MIN3_I16, V_MAX3_I16, V_MED3_I16))


VOP3_SHORT_MAD = frozenset((V_MAD_U16, V_MAD_I16))


def _short_mad(op, a, b, c, clamp):
    a, b, c = (value & 0xffff for value in (a, b, c))
    signed = op == V_MAD_I16
    if signed:
        a, b, c = (_signed16(value) for value in (a, b, c))
    result = a * b + c
    if clamp:
        low, high = (-32768, 32767) if signed else (0, 65535)
        result = max(low, min(high, result))
    return result & 0xffff


def _short_extremum(op, a, b, c):
    values = tuple(value & 0xffff for value in (a, b, c))
    if op in VOP3_SHORT_SIGNED:
        values = tuple(_signed16(value) for value in values)
    low, high = min(values), max(values)
    result = (low if op in (V_MIN3_I16, V_MIN3_U16) else
              high if op in (V_MAX3_I16, V_MAX3_U16) else sum(values) - low - high)
    return result & 0xffff


# Narrow full dwords independently, saturating before packing. FP16
# packing is a raw low-half transfer rather than an arithmetic conversion.
VOP3_PACKS = {
    V_CVT_PK_U16_U32: lambda a, b: min(a, 0xffff) | (min(b, 0xffff) << 16),
    V_CVT_PK_I16_I32: lambda a, b: ((max(-32768, min(32767, _signed32(a))) & 0xffff)
                                   | ((max(-32768, min(32767, _signed32(b))) & 0xffff) << 16)),
    V_PACK_B32_F16: lambda a, b: (a & 0xffff) | ((b & 0xffff) << 16),
}
VOP3_BINARY.update({op: op for op in VOP3_PACKS})
BINARY_U32.update(VOP3_PACKS)

# Bit count and mask construction are ordinary binary operations. The
# masked count forms additionally depend on the physical wave32 lane ID.
VOP3_BINARY.update({op: op for op in (V_BFM_B32, V_BCNT_U32_B32, *MASKED_BIT_COUNTS)})
BINARY_U32.update({
    V_BFM_B32: lambda width, offset: ((1 << (width & 31)) - 1) << (offset & 31),
    V_BCNT_U32_B32: lambda bits, base: bits.bit_count() + base,
})



def _signed24(value: int) -> int:
    return ((value & 0xFFFFFF) ^ 0x800000) - 0x800000


def _lerp_bytes(a: int, b: int, rounding: int) -> int:
    # Each byte is independent; its low bit in the third source selects
    # upward rounding for an odd sum.
    return sum((((a >> shift & 255) + (b >> shift & 255)
                 + (rounding >> shift & 1)) >> 1) << shift
               for shift in range(0, 32, 8))


def _sad_lanes(a: int, b: int, width: int) -> int:
    mask = (1 << width) - 1
    return sum(abs((a >> shift & mask) - (b >> shift & mask))
               for shift in range(0, 32, width))


def _permute_bytes(a: int, b: int, control: int) -> int:
    # V_PERM_B32 selects from {S0,S1}, least-significant byte first.
    # Controls 8..11 expand the sign of each consecutive halfword;
    # 12 produces zero and every remaining byte control produces ones.
    source = (a << 32) | b
    result = 0
    for shift in range(0, 32, 8):
        sel = (control >> shift) & 255
        if sel < 8:
            value = (source >> (8 * sel)) & 255
        elif sel < 12:
            value = 255 * ((source >> (16 * (sel - 8) + 15)) & 1)
        else:
            value = 0 if sel == 12 else 255
        result |= value << shift
    return result


def _signed_field(value: int, offset: int, width: int) -> int:
    # VOP3A uses five bits of each selector. The last real source bit
    # supplies the sign if the field runs past the dword boundary.
    offset &= 31
    width = min(width & 31, 32 - offset)
    if not width:
        return 0
    field = (value >> offset) & ((1 << width) - 1)
    sign = 1 << (width - 1)
    return (field ^ sign) - sign


TERNARY_U32 = {
    V_XOR3_B32: lambda a, b, c: a ^ b ^ c,
    V_PERM_B32: _permute_bytes,
    V_LSHL_ADD_U32: lambda a, b, c: (a << (b & 31)) + c,
    V_ADD_LSHL_U32: lambda a, b, c: (a + b) << (c & 31),
    V_ADD3_U32: lambda a, b, c: a + b + c,
    V_LSHL_OR_B32: lambda a, b, c: (a << (b & 31)) | c,
    V_AND_OR_B32: lambda a, b, c: (a & b) | c,
    V_OR3_B32: lambda a, b, c: a | b | c,
    V_MAD_U32_U16: lambda a, b, c: (a & 0xFFFF) * (b & 0xFFFF) + c,
    V_MAD_I32_I16: lambda a, b, c: _signed16(a & 0xFFFF) * _signed16(b & 0xFFFF) + c,
    V_MAD_I32_I24: lambda a, b, c: _signed24(a) * _signed24(b) + c,
    V_MAD_U32_U24: lambda a, b, c: (a & 0xFFFFFF) * (b & 0xFFFFFF) + c,
    V_BFE_U32: lambda a, b, c: (a >> (b & 31)) & ((1 << (c & 31)) - 1),
    V_BFE_I32: _signed_field,
    V_BFI_B32: lambda a, b, c: (a & b) | (~a & c),
    V_LERP_U8: _lerp_bytes,
    V_ALIGNBIT_B32: lambda a, b, c: ((a << 32) | b) >> (c & 31),
    V_ALIGNBYTE_B32: lambda a, b, c: ((a << 32) | b) >> (8 * (c & 31)),
    V_MIN3_I32: lambda a, b, c: min(a, b, c, key=_signed32),
    V_MIN3_U32: min,
    V_MAX3_I32: lambda a, b, c: max(a, b, c, key=_signed32),
    V_MAX3_U32: max,
    V_MED3_I32: lambda a, b, c: sorted((a, b, c), key=_signed32)[1],
    V_MED3_U32: lambda a, b, c: sorted((a, b, c))[1],
    V_SAD_U8: lambda a, b, c: _sad_lanes(a, b, 8) + c,
    V_SAD_HI_U8: lambda a, b, c: (_sad_lanes(a, b, 8) << 16) + c,
    V_SAD_U16: lambda a, b, c: _sad_lanes(a, b, 16) + c,
    V_SAD_U32: lambda a, b, c: abs(a - b) + c,
}
# The low bits of the VOPC opcode are an outcome mask. FP32 uses the
# fourth bit for unordered (NaN); integers only need less/equal/greater.
# GFX10 splits FP16 ordered/unordered opcodes into two distinct ranges.
COMPARE_F32 = range(16)
COMPARE_I32 = range(128, 136)
COMPARE_U32 = range(192, 200)
# GFX10's short integer ranges contain six relational predicates each,
# not the adjacent CLASS/reserved encodings.
COMPARE_I16 = range(137, 143)
COMPARE_U16 = range(169, 175)
COMPARE_SHORT_INT = frozenset((*COMPARE_I16, *COMPARE_U16))
COMPARE_F16 = frozenset((*range(200, 208), *range(232, 240)))
COMPARE_SHORT = COMPARE_F16 | COMPARE_SHORT_INT
CLASS_F32, CLASS_F16 = 136, 143
COMPARE_CLASS = frozenset((CLASS_F32, CLASS_F16))
# The pinned GFX10 wave32 assembler confirms ordinary CLASS_F32 and
# both CMPX widths. Ordinary CLASS_F16 uses a wave64 destination in
# that fixture; do not extend the wave32 ordinary destination model.
COMPARE_OPS = frozenset((*COMPARE_F32, *COMPARE_I32, *COMPARE_U32, CLASS_F32)) | COMPARE_SHORT
CMPX_OPS = COMPARE_OPS | COMPARE_CLASS
CMPX_E64_OPS = COMPARE_SHORT | COMPARE_CLASS


def _float_class(value, width):
    fraction_bits, exponent_bits = (10, 5) if width == 16 else (23, 8)
    fraction = value & ((1 << fraction_bits) - 1)
    exponent = (value >> fraction_bits) & ((1 << exponent_bits) - 1)
    negative = bool(value & (1 << (width - 1)))
    if exponent == (1 << exponent_bits) - 1:
        if fraction:
            return 1 if fraction & (1 << (fraction_bits - 1)) else 0
        return 2 if negative else 9
    if exponent == 0:
        if fraction:
            return 4 if negative else 7
        return 5 if negative else 6
    return 3 if negative else 8


def _compare(op: int, a: int, b: int) -> bool:
    if op in COMPARE_CLASS:
        return bool(b & (1 << _float_class(a, 16 if op == CLASS_F16 else 32)))
    if op in COMPARE_F16:
        predicate = op - (200 if op < 208 else 224)
        a, b = a & 0xffff, b & 0xffff
        if _is_nan_f16(a) or _is_nan_f16(b):
            return bool(predicate & 8)
        # Normalize both zero encodings before ordering the raw half bits.
        if not a & 0x7fff:
            a = 0
        if not b & 0x7fff:
            b = 0
        a ^= 0xffff if a & 0x8000 else 0x8000
        b ^= 0xffff if b & 0x8000 else 0x8000
        outcome = 1 if a < b else 2 if a == b else 4
        return bool(predicate & outcome)
    if op in COMPARE_F32:
        a, b = _float32(a), _float32(b)
        if math.isnan(a) or math.isnan(b):
            return bool(op & 8)
    elif op in COMPARE_I32:
        a, b = _signed32(a), _signed32(b)
    elif op in COMPARE_SHORT_INT:
        a, b = a & 0xffff, b & 0xffff
        if op in COMPARE_I16:
            a, b = _signed16(a), _signed16(b)
    outcome = 1 if a < b else 2 if a == b else 4
    return bool(op & outcome)


class WaveProgramError(ValueError):
    """The program falls outside the supported vector subset."""


class _Instruction(NamedTuple):
    kind: str
    op: int
    dst: int
    src0: int
    src1: int
    literal: int
    next_pc: int
    src2: int = 0
    sdst: int = 0
    op_sel: int = 0
    clamp: bool = False


def _valid_global_address(addr: int, saddr: int) -> bool:
    # OFF uses a full vector address pair; a scalar base
    # replaces that pair with one unsigned vector offset.
    return (addr < VGPR_COUNT
            and (addr + 1 < VGPR_COUNT if saddr == GLOBAL_SADDR_OFF
                 else saddr % 2 == 0 and saddr + 1 < SGPR_COUNT))


def _decode(words: tuple[int, ...]) -> dict[int, _Instruction]:
    result = {}
    index = 0
    while index < len(words):
        pc = index
        word = words[index]
        index += 1
        if word == S_ENDPGM:
            if index != len(words):
                raise WaveProgramError("unexpected data after S_ENDPGM")
            result[pc] = _Instruction("end", 0, 0, 0, 0, 0, index)
            break
        if word == S_BARRIER:
            result[pc] = _Instruction("barrier", 0, 0, 0, 0, 0, index)
            continue
        if word in (S_WAIT_LGKMCNT_ZERO, S_WAIT_VMCNT_ZERO):
            result[pc] = _Instruction("wait", 0, 0, 0, 0, 0, index)
            continue
        if word & SMEM_MASK == SMEM_ENCODING:
            op = (word >> 18) & 0xFF
            if op not in SMEM_LOAD_COUNTS or word & 0x3E000:
                raise WaveProgramError("unsupported scalar memory operation or modifier")
            if index == len(words):
                raise WaveProgramError("missing scalar memory operand word")
            operands = words[index]
            index += 1
            base = 2 * (word & 63)
            dst = (word >> 6) & 127
            soffset = operands >> 25
            count = SMEM_LOAD_COUNTS[op]
            buffer = op >= 8
            if (base + (4 if buffer else 2) > SGPR_COUNT
                    or (buffer and (base % 4 or operands & 0x100000))
                    or dst + count > SGPR_COUNT or dst % min(count, 4)
                    or operands & 0x01E00000
                    or not (soffset < SGPR_COUNT or soffset == SMEM_NULL)):
                raise WaveProgramError("unsupported scalar memory operand")
            displacement = ((operands & 0x1FFFFF) ^ 0x100000) - 0x100000
            result[pc] = _Instruction("scalar-load", op, dst, base, soffset,
                                      displacement, index)
            continue
        if word & MUBUF_MASK == MUBUF_ENCODING:
            op = (word >> 18) & 127
            offen = bool(word & 0x1000)
            if op not in MUBUF_COUNTS or word & 0x0203E000:
                raise WaveProgramError("unsupported vector buffer operation or modifier")
            if index == len(words):
                raise WaveProgramError("missing vector buffer operand word")
            operands = words[index]
            index += 1
            addr = operands & 255
            dst = (operands >> 8) & 255
            resource = 4 * ((operands >> 16) & 31)
            soffset = operands >> 24
            if (operands & 0x00E00000 or resource + 4 > SGPR_COUNT
                    or dst + MUBUF_COUNTS[op] > VGPR_COUNT
                    or (addr >= VGPR_COUNT if offen else addr != 0)
                    or not (soffset < SGPR_COUNT or soffset == MUBUF_ZERO)):
                raise WaveProgramError("unsupported vector buffer operand")
            result[pc] = _Instruction("buffer-store" if op in MUBUF_STORE_WIDTHS
                                      else "buffer-load", op, dst, addr, resource,
                                      word & 0xFFF, index, soffset, int(offen))
            continue
        global_op = word & GLOBAL_LOAD_MASK
        if (global_op & ~GLOBAL_ATOMIC_GLC) in GLOBAL_ATOMIC_ALU:
            if index == len(words):
                raise WaveProgramError("missing global atomic operand word")
            operands = words[index]
            index += 1
            addr, data, saddr, dst = ((operands >> shift) & 0xFF
                                      for shift in (0, 8, 16, 24))
            returning = bool(global_op & GLOBAL_ATOMIC_GLC)
            width, alu = GLOBAL_ATOMIC_ALU[global_op & ~GLOBAL_ATOMIC_GLC]
            count = width // 4
            source_count = 2 * count if alu == 48 else count
            if (not _valid_global_address(addr, saddr)
                    or data + source_count > VGPR_COUNT
                    or (dst + count > VGPR_COUNT if returning else dst != 0)):
                raise WaveProgramError("unsupported global atomic operand")
            displacement = ((word & 0xFFF) ^ 0x800) - 0x800
            result[pc] = _Instruction("global-atomic", global_op, dst, addr, data,
                                      displacement, index, saddr)
            continue
        if global_op in GLOBAL_LOAD_WIDTHS or global_op in GLOBAL_STORE_WIDTHS:
            if index == len(words):
                raise WaveProgramError("missing global memory operand word")
            operands = words[index]
            index += 1
            addr, data, saddr, dst = ((operands >> shift) & 0xFF
                                      for shift in (0, 8, 16, 24))
            store = global_op in GLOBAL_STORE_WIDTHS
            width = (GLOBAL_STORE_WIDTHS if store else GLOBAL_LOAD_WIDTHS)[global_op]
            count = max(1, width // 4)
            if (not _valid_global_address(addr, saddr)
                    or (store and (data + count > VGPR_COUNT or dst))
                    or (not store and (data or dst + count > VGPR_COUNT))):
                raise WaveProgramError("unsupported global memory operand")
            displacement = ((word & 0xFFF) ^ 0x800) - 0x800
            result[pc] = _Instruction("global-store" if store else "global-load",
                                      global_op, dst, addr, data, displacement, index,
                                      saddr)
            continue
        if word & DS_MASK == DS_ENCODING:
            op = (word >> 18) & 0xFF
            if word & 0x30000 or (op not in LDS_WRITES and op not in LDS_READS
                                 and op not in LDS_ATOMICS and op not in LDS_PAIRS):
                raise WaveProgramError("unsupported data share operation")
            if index == len(words):
                raise WaveProgramError("missing data share operand word")
            operands = words[index]
            index += 1
            addr, data, unused, dst = ((operands >> shift) & 0xFF
                                       for shift in (0, 8, 16, 24))
            if op in LDS_PAIRS:
                width, _ = LDS_PAIRS[op]
                count = width // 4
                write = op in LDS_PAIR_WRITES
                if (addr >= VGPR_COUNT
                        or (write and (data + count > VGPR_COUNT
                                      or unused + count > VGPR_COUNT or dst))
                        or (not write and (data or unused or dst + 2 * count > VGPR_COUNT))):
                    raise WaveProgramError("unsupported data share pair operand")
                result[pc] = _Instruction("lds-pair", op, dst, addr, data,
                                          word & 0xFFFF, index, unused)
                continue
            if (addr >= VGPR_COUNT
                    or (unused >= VGPR_COUNT if op in LDS_ATOMIC_TWO_DATA else unused != 0)
                    or (op in LDS_WRITES and
                        (data + max(1, LDS_WRITES[op] // 4) > VGPR_COUNT or dst))
                    or (op in LDS_READS and
                        (dst + max(1, LDS_READS[op] // 4) > VGPR_COUNT or data))
                    or (op in LDS_ATOMICS and (data >= VGPR_COUNT or
                        (dst >= VGPR_COUNT if op in LDS_ATOMIC_RETURN else dst != 0)))):
                raise WaveProgramError("unsupported data share operand")
            result[pc] = _Instruction("lds", op, dst, addr, data,
                                      word & 0xFFFF, index, unused)
            continue
        if word & VOP3P_MASK == VOP3P_ENCODING:
            op, dst = (word >> 16) & 127, word & 255
            clamp = bool(word & 0x8000)
            dot = op in PACKED_DOT
            if (op not in PACKED_OPS or dst >= VGPR_COUNT
                    or (clamp and op not in PACKED_CLAMP and not dot)):
                raise WaveProgramError("unsupported VOP3P operation, destination or clamp")
            if index == len(words):
                raise WaveProgramError("missing VOP3P operand word")
            operands = words[index]
            index += 1
            src0, src1, src2 = ((operands >> shift) & 511 for shift in (0, 9, 18))
            ternary = op in PACKED_TERNARY or dot
            selectors = (src0, src1, src2) if ternary else (src0, src1)
            if not ternary and (src2 or word & 0x2400 or operands & 0x80000000):
                raise WaveProgramError("nonzero unused VOP3P source or modifier")
            # In the actual GFX10 encoding the high src0/src1 selectors
            # are bits 59/60 and high src2 is bit 14. LLVM's pinned
            # VOP3Pe_gfx10 definition resolves the SDM table ambiguity.
            select_low = (word >> 11) & 7
            select_high = ((operands >> 27) & 3) | (((word >> 14) & 1) << 2)
            negate_low = (operands >> 29) & 7
            negate_high = (word >> 8) & 7
            # Integer dots use only the ordinary complete packed input
            # encoding. Nondefault short selectors (even if supported by
            # DOT2 hardware) are not interpreted as two half results.
            if dot and (select_low or select_high != 7 or negate_low or negate_high):
                raise WaveProgramError("unsupported VOP3P integer dot modifier")
            # Integer NEG semantics are not part of this bounded subset.
            # Do not silently interpret an integer modifier as a float sign flip.
            if op in PACKED_INTEGER and (negate_low or negate_high):
                raise WaveProgramError("unsupported integer VOP3P negation")
            if any(not (src < SGPR_COUNT or VGPR_SELECTOR_BASE <= src < VGPR_SELECTOR_BASE + VGPR_COUNT)
                   for src in selectors):
                raise WaveProgramError("unsupported VOP3P register source")
            if len({src for src in selectors if src < SGPR_COUNT}) > 2:
                raise WaveProgramError("too many VOP3P scalar sources")
            if dot:
                result[pc] = _Instruction("packed-dot", op, dst, src0, src1, 0,
                                          index, src2, clamp=clamp)
                continue
            controls = select_low | select_high << 3 | negate_low << 6 | negate_high << 9
            if clamp:
                controls |= PACKED_CLAMP_CONTROL
            result[pc] = _Instruction("packed-short", op, dst, src0, src1, 0,
                                      index, src2, op_sel=controls)
            continue
        if word & VOP3A_MASK == VOP3A_ENCODING:
            op, dst = (word >> 16) & 0x3FF, word & 0xFF
            if op in (V_READLANE_B32, V_WRITELANE_B32):
                # These are neither lane ALU operations nor EXEC
                # predicates. S1 is a uniform register/inline selector,
                # and read's scalar destination has a different range.
                read = op == V_READLANE_B32
                if word & 0xFF00 or dst >= (SGPR_COUNT if read else VGPR_COUNT):
                    raise WaveProgramError("unsupported lane transfer destination or modifier")
                if index == len(words):
                    raise WaveProgramError("missing lane transfer operand word")
                operands = words[index]
                index += 1
                src0, src1 = operands & 511, (operands >> 9) & 511
                if operands & 0xFFFC0000:
                    raise WaveProgramError("nonzero unused lane transfer source or modifier")
                if not (src1 < SGPR_COUNT or src1 == VCC_LO
                        or 128 <= src1 <= 208 or src1 in FLOAT_INLINE):
                    raise WaveProgramError("unsupported lane selector")
                if read:
                    if not VGPR_SELECTOR_BASE <= src0 < VGPR_SELECTOR_BASE + VGPR_COUNT:
                        raise WaveProgramError("unsupported readlane vector source")
                elif not (src0 < SGPR_COUNT or src0 in (VCC_LO, EXEC_LO)
                          or 128 <= src0 <= 208 or src0 in FLOAT_INLINE):
                    raise WaveProgramError("unsupported writelane data source")
                # No literal, M0/LDS-direct or other special-register
                # sources in this subset. The instruction is two words.
                result[pc] = _Instruction("read-lane" if read else "write-lane",
                                          op, dst, src0, src1, 0, index)
                continue
            # Most supported operations use unmodified VOP3. FMA_F16
            # accepts OP_SEL; short unsigned add/sub accept both OP_SEL
            # and CLAMP, with no unused SRC2 half selector. Short MAD
            # accepts all three source selectors, destination and CLAMP.
            short = op in VOP3_SHORT_ADD_SUB
            short_extrema = op in VOP3_SHORT_EXTREMA
            short_mad = op in VOP3_SHORT_MAD
            clamp = bool(word & 0x8000) and (short or short_mad or op in VOP3_SIGNED_ADD_SUB)
            op_sel = (word >> 11) & 15 if short or short_extrema or short_mad or op == V_FMA_F16 else 0
            unary = op in VOP3_UNARY
            cmpx_e64 = op - CMPX_OPCODE_OFFSET in CMPX_E64_OPS
            compare = op in COMPARE_OPS or cmpx_e64
            select = op == V_CNDMASK_E64
            carry = op in CARRY_OPS
            mad64 = op in MAD64_OPS
            shift64 = op in SHIFT64_OPS
            dual = carry or mad64
            sdst = (word >> 8) & 0x7f if dual else 0
            valid_dest = (dst == EXEC_LO if cmpx_e64 else
                          (dst < SGPR_COUNT or dst == VCC_LO) if compare else
                          dst + (2 if mad64 or shift64 else 1) <= VGPR_COUNT)
            if ((op not in TERNARY_U32 and op not in FLOAT_TERNARY and op not in HALF_TERNARY
                 and not short_extrema and not short_mad and op not in VOP3_BINARY and not unary and not compare and not select and not dual
                 and not shift64)
                    or not valid_dest or word & (0x8000 if dual else
                                                0x0700 if short_mad else
                                                0x8700 if short_extrema or op == V_FMA_F16 else
                                                0x2700 if short else
                                                0x7F00 if op in VOP3_SIGNED_ADD_SUB else 0xFF00)
                    or (dual and not (sdst < SGPR_COUNT or sdst == VCC_LO))):
                raise WaveProgramError("unsupported VOP3 operation, destination or modifier")
            if index == len(words):
                raise WaveProgramError("missing VOP3A operand word")
            operands = words[index]
            index += 1
            if operands & 0xF8000000:
                raise WaveProgramError("unsupported VOP3A operand modifier")
            src0, src1, src2 = ((operands >> shift) & 0x1FF for shift in (0, 9, 18))
            binary = op in VOP3_BINARY
            two_sources = binary or compare or shift64 or (carry and op not in CARRY_INPUT_OPS)
            if unary and (src1 or src2):
                raise WaveProgramError("nonzero unused VOP3 unary source")
            if two_sources and src2:
                raise WaveProgramError("nonzero unused VOP3 source")
            if (select or op in CARRY_INPUT_OPS) and not (src2 < SGPR_COUNT or src2 == VCC_LO):
                raise WaveProgramError("unsupported VOP3 mask source")
            if shift64 and not VGPR_SELECTOR_BASE <= src1 < VGPR_SELECTOR_BASE + VGPR_COUNT - 1:
                raise WaveProgramError("unsupported VOP3 shift operand pair")
            if mad64 and not VGPR_SELECTOR_BASE <= src2 < VGPR_SELECTOR_BASE + VGPR_COUNT - 1:
                # The bounded widening MAD accepts a complete consecutive
                # vector accumulator pair only, not a scalar or literal qword.
                raise WaveProgramError("unsupported VOP3 accumulator pair")
            selectors = ((src0,) if unary else (src0, src1) if two_sources
                         else (src0, src1, src2))
            if any(not (src < SGPR_COUNT or src in (EXEC_LO, VCC_LO, LITERAL)
                        or 128 <= src <= 208 or src in FLOAT_INLINE
                        or VGPR_SELECTOR_BASE <= src < VGPR_SELECTOR_BASE + VGPR_COUNT)
                   for src in selectors):
                raise WaveProgramError("unsupported VOP3A source")
            if ((op in COMPARE_SHORT_INT or op - CMPX_OPCODE_OFFSET in COMPARE_SHORT_INT)
                    and any(src in FLOAT_INLINE for src in selectors)):
                # Integer short compares accept the integer inline constants
                # and raw literals, not ambiguous typed float selectors.
                raise WaveProgramError("unsupported float inline short integer compare source")
            if op - 256 in PRODUCT24 and any(
                    src in FLOAT_INLINE for src in selectors):
                raise WaveProgramError("unsupported float inline 24-bit product source")
            if unary and VOP3_UNARY[op] in SHORT_TO_HALF and src0 in FLOAT_INLINE:
                raise WaveProgramError("unsupported float inline short integer conversion source")
            if short_mad and any(src in FLOAT_INLINE for src in selectors):
                raise WaveProgramError("unsupported float inline short MAD source")
            if (compare and (op in COMPARE_CLASS or op - CMPX_OPCODE_OFFSET in COMPARE_CLASS)
                    and src1 in FLOAT_INLINE):
                # The mask is a raw bit field. Keep typed floating inline
                # selectors on the value side only.
                raise WaveProgramError("unsupported float inline class mask")
            # High-half selection is bounded to ordinary register sources.
            # Do not silently reinterpret typed constants, masks or literals.
            if (short or short_extrema or short_mad or op == V_FMA_F16) and any(
                    op_sel & (1 << side) and not (
                        src < SGPR_COUNT or VGPR_SELECTOR_BASE <= src < VGPR_SELECTOR_BASE + VGPR_COUNT)
                    for side, src in enumerate(selectors)):
                raise WaveProgramError("unsupported high-half FMA source" if op == V_FMA_F16
                                       else "unsupported high-half short source")
            # Inline constants use no scalar read slot. At most two distinct
            # scalar register/mask/literal values can feed one instruction.
            scalar_values = {src for src in selectors
                             if src < SGPR_COUNT or src in (EXEC_LO, VCC_LO, LITERAL)}
            if len(scalar_values) > 2:
                raise WaveProgramError("too many VOP3A scalar sources")
            literal = 0
            if LITERAL in selectors:
                if index == len(words):
                    raise WaveProgramError("missing VOP3A literal")
                literal = words[index]
                index += 1
            kind = ("compare-e64" if compare else "select-e64" if select
                    else "carry-e64" if carry else "mad64" if mad64
                    else "shift64" if shift64
                    else UNARY_VOP1[VOP3_UNARY[op]] if unary
                    else "binary-e64" if binary else "ternary")
            decoded_op = (VOP3_UNARY[op] if unary
                          else VOP3_BINARY[op] if binary else op)
            result[pc] = _Instruction(kind, decoded_op,
                                      dst, src0, src1, literal, index, src2, sdst, op_sel, clamp)
            continue
        branch = word & SOPP_MASK
        if branch in BRANCH_OPS:
            displacement = ((word & 0xFFFF) ^ 0x8000) - 0x8000
            result[pc] = _Instruction("branch", branch, index + displacement, 0, 0, 0, index)
            continue
        try:
            immediate = decode_sopk(word)
            scalar64 = decode_scalar64(word) if immediate is None else None
        except ScalarProgramError as exc:
            raise WaveProgramError(str(exc)) from exc
        if immediate is not None:
            op, dst, value = immediate
            result[pc] = _Instruction("scalar-immediate", op, dst, 0, 0, value, index)
            continue
        if scalar64 is not None:
            kind, op, dst, selectors = scalar64
            literal = 0
            if LITERAL in selectors:
                if index == len(words):
                    raise WaveProgramError("missing wave literal")
                literal = words[index]
                index += 1
            result[pc] = _Instruction(kind, op, dst, selectors[0],
                                      selectors[1] if len(selectors) == 2 else 0,
                                      literal, index)
            continue
        if word & SOP1_MASK == SOP1_ENCODING:
            op, dst, src0 = (word >> 8) & 0xFF, (word >> 16) & 0x7F, word & 0xFF
            src1 = 0
            if op == S_MOV_B32 and (dst < SGPR_COUNT or dst == EXEC_LO):
                kind = "scalar-move"
            elif op in SOP1_UNARY_32 and dst < SGPR_COUNT:
                kind = "scalar-unary"
            elif op in (S_AND_SAVEEXEC_B32, S_XOR_SAVEEXEC_B32) and dst < SGPR_COUNT:
                kind = "saveexec"
            else:
                raise WaveProgramError(f"unsupported wave scalar word {word:#010x}")
            register_source = src0 < SGPR_COUNT or src0 in (EXEC_LO, VCC_LO)
        elif word & SOPC_MASK == SOPC_ENCODING or word & SOP2_MASK == SOP2_ENCODING:
            src0, src1 = word & 0xFF, (word >> 8) & 0xFF
            if word & SOPC_MASK == SOPC_ENCODING:
                kind, op, dst = "scalar-compare", (word >> 16) & 0x7F, 0
                if op not in SOPC_32:
                    raise WaveProgramError("unsupported scalar comparison")
            else:
                kind = "scalar-binary"
                op, dst = (word >> 23) & 0x7F, (word >> 16) & 0x7F
                if op not in BINARY_OPS or dst >= SGPR_COUNT:
                    raise WaveProgramError("unsupported scalar binary operation or destination")
            selectors = (src0, src1)
            if any(not (src < SGPR_COUNT or src in (EXEC_LO, VCC_LO, LITERAL)
                        or 128 <= src <= 208 or src in FLOAT_INLINE)
                   for src in selectors):
                raise WaveProgramError("unsupported scalar source")
            literal = 0
            if LITERAL in selectors:
                if selectors.count(LITERAL) != 1:
                    raise WaveProgramError("two literal sources are not supported")
                if index == len(words):
                    raise WaveProgramError("missing wave literal")
                literal = words[index]
                index += 1
            result[pc] = _Instruction(kind, op, dst, src0, src1, literal, index)
            continue
        else:
            dst, src0, src1 = (word >> 17) & 0xFF, word & 0x1FF, (word >> 9) & 0xFF
            vop2 = word >> 25
            if (word & VOPC_MASK == VOPC_ENCODING and src1 < VGPR_COUNT
                    and (dst in COMPARE_OPS or dst - CMPX_OPCODE_OFFSET in CMPX_OPS)):
                kind, op = "compare", dst
            elif (word & VOP1_MASK == VOP1_ENCODING and src1 == V_READFIRSTLANE_B32
                  and dst < SGPR_COUNT
                  and VGPR_SELECTOR_BASE <= src0 < VGPR_SELECTOR_BASE + VGPR_COUNT):
                kind, op = "read-first-lane", V_READFIRSTLANE_B32
            elif (word & VOP1_MASK == VOP1_ENCODING and dst < VGPR_COUNT
                  and src1 in UNARY_VOP1):
                kind, op = UNARY_VOP1[src1], src1
            elif 256 + vop2 in CARRY_INPUT_OPS and dst < VGPR_COUNT and src1 < VGPR_COUNT:
                kind, op = "carry-e32", 256 + vop2
            elif vop2 in VOP2_OPS and dst < VGPR_COUNT and src1 < VGPR_COUNT:
                kind, op = "binary", vop2
            else:
                raise WaveProgramError(f"unsupported vector word {word:#010x}")
            register_source = (src0 < SGPR_COUNT
                               or VGPR_SELECTOR_BASE <= src0 < VGPR_SELECTOR_BASE + VGPR_COUNT)
        if kind == "convert" and op in SHORT_TO_HALF and src0 in FLOAT_INLINE:
            raise WaveProgramError("unsupported float inline short integer conversion source")
        if kind == "binary" and (op in PRODUCT24 or op == V_DOT4C_I32_I8):
            # Ordinary compact VOP2 sources, including the two modeled
            # named mask words. Integer inline and raw literal data only.
            register_source = register_source or src0 in (EXEC_LO, VCC_LO)
            if src0 in FLOAT_INLINE:
                raise WaveProgramError("unsupported float inline packed integer source")
        if (kind == "compare" and
                (op in COMPARE_SHORT_INT or op - CMPX_OPCODE_OFFSET in COMPARE_SHORT_INT)
                and src0 in FLOAT_INLINE):
            raise WaveProgramError("unsupported float inline short integer compare source")
        literal = 0
        if src0 == LITERAL:
            if index == len(words):
                raise WaveProgramError("missing wave literal")
            literal = words[index]
            index += 1
        elif not (register_source or 128 <= src0 <= 208 or src0 in FLOAT_INLINE):
            raise WaveProgramError("unsupported wave source")
        result[pc] = _Instruction(kind, op, dst, src0, src1, literal, index)
    else:
        raise WaveProgramError("missing S_ENDPGM")
    if any(ins.kind == "branch" and ins.dst not in result for ins in result.values()):
        raise WaveProgramError("branch target is not an instruction boundary")
    return result


def _immediate(selector: int, literal: int) -> int:
    if selector <= 192:
        return selector - 128
    if selector <= 208:
        return (192 - selector) & MASK32
    return FLOAT_INLINE.get(selector, literal)


def execute_wave32(code: bytes, *, global_data: bytes | None = None) -> tuple[int, ...]:
    """Return all v0 lanes after termination; global addresses are window offsets."""
    if global_data is not None:
        _validate_window(global_data)
    return _execute_wave32(code, global_data)


def _validate_window(data: bytes) -> None:
    if (not isinstance(data, bytes) or not 4 <= len(data) <= MAX_GLOBAL_BYTES
            or len(data) % 4):
        raise WaveProgramError("invalid global data window")


def execute_wave32_mutable(code: bytes, *, global_data: bytes) -> bytes:
    """Return a modified private snapshot only when the entire wave finishes."""
    _validate_window(global_data)
    snapshot = bytearray(global_data)
    _execute_wave32(code, snapshot)
    return bytes(snapshot)


def grid_group_count(x: int, y: int, z: int) -> int:
    if (not all(type(v) is int and 1 <= v <= MAX_GRID_GROUPS for v in (x, y, z))
            or x * y * z > MAX_GRID_GROUPS):
        raise WaveProgramError("invalid wave grid dimensions")
    return x * y * z


def execute_wave32_grid(code: bytes, x: int, y: int, z: int, *,
                        global_data: bytes | None = None) -> tuple[int, ...]:
    """Run isolated waves in x-fastest group order with an explicit synthetic ABI."""
    grid_group_count(x, y, z)
    if global_data is not None:
        _validate_window(global_data)
    return tuple(value for group in _run_grid(code, x, y, z, global_data)
                 for value in group)


def execute_wave32_grid_mutable(code: bytes, x: int, y: int, z: int, *,
                                global_data: bytes) -> bytes:
    """Share a private mutable window across groups; publish only on success."""
    grid_group_count(x, y, z)
    _validate_window(global_data)
    snapshot = bytearray(global_data)
    for _ in _run_grid(code, x, y, z, snapshot):
        pass
    return bytes(snapshot)


def workgroup_wave_count(x: int, y: int, z: int, waves_per_group: int) -> int:
    groups = grid_group_count(x, y, z)
    if (type(waves_per_group) is not int or not 1 <= waves_per_group <= MAX_GROUP_WAVES
            or groups * waves_per_group > MAX_GRID_GROUPS):
        raise WaveProgramError("invalid workgroup wave count")
    return groups * waves_per_group


def execute_wave32_workgroups(code: bytes, x: int, y: int, z: int,
                              waves_per_group: int, *,
                              global_data: bytes | None = None) -> tuple[int, ...]:
    """Run sequential barrier phases, sharing LDS within each synthetic group."""
    workgroup_wave_count(x, y, z, waves_per_group)
    if global_data is not None:
        _validate_window(global_data)
    return tuple(value for wave in _run_workgroups(code, x, y, z, waves_per_group,
                                                    global_data) for value in wave)


def execute_wave32_workgroups_mutable(code: bytes, x: int, y: int, z: int,
                                      waves_per_group: int, *, global_data: bytes) -> bytes:
    """Stage shared global bytes across all groups and waves before publishing."""
    workgroup_wave_count(x, y, z, waves_per_group)
    _validate_window(global_data)
    snapshot = bytearray(global_data)
    for _ in _run_workgroups(code, x, y, z, waves_per_group, snapshot):
        pass
    return bytes(snapshot)


def _run_workgroups(code, x, y, z, waves_per_group, global_data):
    instructions = _prepare_wave(code, global_data, allow_barriers=True)
    for gz in range(z):
        for gy in range(y):
            for gx in range(x):
                # LDS belongs to this group, not to an individual wave.
                # All other execution state is created afresh for each wave.
                lds = bytearray(LDS_BYTES)
                group = (gx, gy, gz, x, y, z, (gz*y+gy)*x+gx)
                runners = []
                for wave in range(waves_per_group):
                    # s7 wave ordinal, s8 wave count, s9 local invocation
                    # base. This deliberately is not a hardware entry ABI.
                    initial = (*group, wave, waves_per_group, wave * WAVE_LANES)
                    runners.append(_wave_steps(instructions, global_data, initial, lds=lds))
                yield from _run_group_phases(runners)


def _run_group_phases(runners):
    """Advance each live wave to its next barrier or terminal instruction.

    All still-live waves must meet at the same decoded instruction. A wave
    that reaches END leaves the group, matching the public RDNA 2 barrier
    participation rule. Each suspended generator retains its remaining
    instruction budget, registers and masks; LDS and global snapshots are
    shared. The bound is the sum of the individual wave budgets.
    """
    live = list(enumerate(runners))
    results = [None] * len(runners)
    while live:
        waiting = []
        barrier = None
        for ordinal, runner in live:
            try:
                pc = next(runner)
            except StopIteration as finished:
                results[ordinal] = finished.value
                continue
            if barrier is None:
                barrier = pc
            elif pc != barrier:
                raise WaveProgramError("live waves reached different barriers")
            waiting.append((ordinal, runner))
        # All remaining waves have arrived at the same static barrier.
        # Release only this cohort, in the same ascending ordinal order.
        live = waiting
    return results


def _run_grid(code, x, y, z, global_data):
    instructions = _prepare_wave(code, global_data)
    for gz in range(z):
        for gy in range(y):
            for gx in range(x):
                # s0..2 group coordinates, s3..5 grid shape, s6 flat group ID.
                # This is an authored synthetic entry ABI, not a hardware
                # descriptor/user-SGPR layout. No group shares LDS or registers.
                initial = (gx, gy, gz, x, y, z, (gz*y+gy)*x+gx)
                yield _run_wave32(instructions, global_data, initial)


def _execute_wave32(code: bytes, global_data: bytes | bytearray | None) -> tuple[int, ...]:
    return _run_wave32(_prepare_wave(code, global_data), global_data)


def _prepare_wave(code: bytes, global_data: bytes | bytearray | None, *, allow_barriers=False):
    if len(code) % 4 or not 1 <= len(code) // 4 <= MAX_PROGRAM_WORDS:
        raise WaveProgramError("invalid wave program length")
    instructions = _decode(struct.unpack(f"<{len(code) // 4}I", code))
    if not allow_barriers and any(ins.kind == "barrier" for ins in instructions.values()):
        raise WaveProgramError("barrier needs an explicit multi-wave workgroup command")
    if global_data is None and any(ins.kind in ("global-load", "scalar-load", "buffer-load")
                                   for ins in instructions.values()):
        raise WaveProgramError("global, scalar or vector buffer load needs an explicit data window")
    if not isinstance(global_data, bytearray) and any(
            ins.kind in ("global-store", "global-atomic", "buffer-store") for ins in instructions.values()):
        raise WaveProgramError("global or vector buffer store or atomic needs an explicit mutable data window")
    return instructions


def _run_wave32(instructions, global_data, initial_scalars=()) -> tuple[int, ...]:
    # The original singleton dispatches cannot suspend at a barrier.
    runner = _wave_steps(instructions, global_data, initial_scalars)
    try:
        next(runner)
    except StopIteration as finished:
        return finished.value
    raise WaveProgramError("unexpected barrier in isolated wave")


def _wave_steps(instructions, global_data, initial_scalars=(), *, lds=None):
    registers = [tuple(range(WAVE_LANES))] + [(0,) * WAVE_LANES] * (VGPR_COUNT - 1)
    scalar_registers = [0] * SGPR_COUNT
    scalar_registers[:len(initial_scalars)] = initial_scalars
    if lds is None:
        lds = bytearray(LDS_BYTES)
    index = 0
    vcc = 0
    scc = 0
    exec_mask = MASK32

    def scalar_source(selector: int, literal: int) -> int:
        if selector < SGPR_COUNT:
            return scalar_registers[selector]
        if selector == EXEC_LO:
            return exec_mask
        if selector == VCC_LO:
            return vcc
        return _immediate(selector, literal)

    def vector_source(selector: int, literal: int) -> tuple[int, ...]:
        if selector >= VGPR_SELECTOR_BASE:
            return registers[selector - VGPR_SELECTOR_BASE]
        return (scalar_source(selector, literal),) * WAVE_LANES

    def global_addresses(addr: int, saddr: int, displacement: int):
        """Yield active lane offsets without truncating the address sum."""
        low_words = registers[addr]
        if saddr == GLOBAL_SADDR_OFF:
            base_words = registers[addr + 1]
            for lane, (low, high) in enumerate(zip(low_words, base_words)):
                if exec_mask & (1 << lane):
                    yield lane, (low | (high << 32)) + displacement
        else:
            base = scalar_registers[saddr] | (scalar_registers[saddr + 1] << 32)
            for lane, offset in enumerate(low_words):
                if exec_mask & (1 << lane):
                    yield lane, base + offset + displacement

    for _ in range(MAX_PROGRAM_STEPS):
        pc = index
        kind, op, dst, src0, src1, literal, index, src2, sdst, op_sel, clamp = instructions[pc]
        if kind == "end":
            return registers[0]
        if kind == "barrier":
            # Scalar rendezvous, including waves whose EXEC mask is empty.
            # The next instruction and the budget live in this generator.
            yield pc
            continue
        if kind == "wait":
            # Local and global loads retire synchronously; no pending counters.
            continue
        if kind == "scalar-load":
            # Scalar instructions execute even with empty EXEC.
            count = SMEM_LOAD_COUNTS[op]
            low, high = scalar_registers[src0:src0+2]
            offset = 0 if src1 == SMEM_NULL else scalar_registers[src1]
            if op >= 8:
                # A raw V# descriptor: base[47:0], zero stride/swizzle,
                # byte extent in word 2. Word 3 is unused by SMEM.
                # Only aligned, fully in-window raw resources and loads
                # are modelled; hardware OOB return/clamp rules are absent.
                if high >> 16 or (low | offset | literal) & 3:
                    raise WaveProgramError("unsupported scalar buffer descriptor or alignment")
                base = low | (high << 32)
                extent = scalar_registers[src0+2]
                offset += literal
                if (base > len(global_data) or extent > len(global_data) - base
                        or offset > extent - 4*count):
                    raise WaveProgramError("out-of-range scalar buffer resource")
            else:
                # Plain SMEM drops the two low bits of each component
                # independently. Negative combined offsets are undefined.
                base = (low | (high << 32)) & ~3
                offset = (offset & ~3) + (literal & ~3)
            address = base + offset
            if offset < 0 or not 0 <= address <= len(global_data) - 4*count:
                raise WaveProgramError("out-of-range scalar memory address")
            # Full group read before either base or offset can be
            # overwritten by an aliased destination. No implicit cache,
            # hardware counters or host address translation.
            values = struct.unpack_from(f"<{count}I", global_data, address)
            scalar_registers[dst:dst+count] = values
            continue
        if kind in ("buffer-load", "buffer-store"):
            count = MUBUF_COUNTS[op]
            width = MUBUF_WIDTHS[op]
            element_width = min(width, 4)
            alignment_mask = element_width - 1
            low, high, extent, flags = scalar_registers[src1:src1+4]
            offset = 0 if src2 == MUBUF_ZERO else scalar_registers[src2]
            # Canonical raw V#: 48-bit byte base, no stride or swizzle,
            # byte extent, resource level 1 and raw OOB mode 3.
            # Like SMEM, this bounded model rejects out-of-resource
            # requests instead of claiming native hardware OOB policy.
            if high >> 16 or flags != MUBUF_RAW_FLAGS or (low | offset | literal) & alignment_mask:
                raise WaveProgramError("unsupported vector buffer descriptor or alignment")
            base = low | (high << 32)
            if base > len(global_data) or extent > len(global_data) - base:
                raise WaveProgramError("out-of-range vector buffer resource")
            offsets = registers[src0] if sdst else (0,) * WAVE_LANES
            addresses = []
            for lane, lane_offset in enumerate(offsets):
                if not exec_mask & (1 << lane):
                    continue
                relative = offset + literal + lane_offset
                if lane_offset & alignment_mask or relative > extent - width:
                    raise WaveProgramError("unaligned or out-of-range vector buffer address")
                addresses.append((lane, base + relative))
            if kind == "buffer-store":
                # Ordinary stores must not overlap. The entire window
                # is private until wave termination, and all addresses
                # are validated before the first write.
                ordered = sorted(address for _, address in addresses)
                if any(left + width > right for left, right in zip(ordered, ordered[1:])):
                    raise WaveProgramError("conflicting vector buffer lane writes")
                mask = (1 << (8 * element_width)) - 1
                for lane, address in addresses:
                    record = b"".join((registers[dst+i][lane] & mask).to_bytes(element_width, "little")
                                      for i in range(count))
                    global_data[address:address+width] = record
            else:
                values = [list(registers[dst+i]) for i in range(count)]
                for lane, address in addresses:
                    for i, vector in enumerate(values):
                        start = address + i * element_width
                        vector[lane] = int.from_bytes(global_data[start:start+element_width],
                                                      "little", signed=op in MUBUF_LOAD_SIGNED) & MASK32
                # Publish only after every active record succeeds, including
                # the case where VADDR aliases one of the outputs.
                for i, vector in enumerate(values):
                    registers[dst+i] = tuple(vector)
            continue
        if kind == "global-atomic":
            width, alu = GLOBAL_ATOMIC_ALU[op & ~GLOBAL_ATOMIC_GLC]
            count = width // 4
            # Validate every active complete word before the first RMW.
            # Unlike ordinary stores, identical lane addresses are legal.
            addresses = []
            for lane, address in global_addresses(src0, src2, literal):
                if address % width or not 0 <= address <= len(global_data) - width:
                    raise WaveProgramError("unaligned or out-of-range global atomic address")
                addresses.append((lane, address))
            sources = registers[src1:src1 + count]
            compare_sources = registers[src1 + count:src1 + 2 * count] if alu == 48 else ()
            returned = ([list(registers[dst + i]) for i in range(count)]
                        if op & GLOBAL_ATOMIC_GLC else None)
            # Explicit deterministic single-wave ordering; no hardware
            # arbitration or cross-wave coherency is modeled.
            for lane, address in addresses:
                data = sum(source[lane] << (32*i) for i, source in enumerate(sources))
                old = int.from_bytes(global_data[address:address + width], "little")
                if alu == 48:
                    # Global DATA contains replacement followed by comparison;
                    # DS_CMPST uses the opposite order. Both are full words.
                    comparison = sum(source[lane] << (32*i)
                                     for i, source in enumerate(compare_sources))
                    new = _atomic_alu(alu, old, comparison, data, bits=8*width)
                else:
                    new = _atomic_alu(alu, old, data, 0, bits=8*width)
                global_data[address:address + width] = new.to_bytes(width, "little")
                if returned is not None:
                    for i in range(count):
                        returned[i][lane] = (old >> (32*i)) & MASK32
            if returned is not None:
                for i, values in enumerate(returned):
                    registers[dst + i] = tuple(values)
            continue
        if kind == "global-store":
            # All active records must be aligned, in range and disjoint.
            # The entire wave works on a private copy, so a later instruction
            # fault cannot publish writes even from an earlier store.
            width = GLOBAL_STORE_WIDTHS[op]
            count = max(1, width // 4)
            element_width = min(width, 4)
            mask = (1 << (element_width * 8)) - 1
            writes = []
            for lane, address in global_addresses(src0, src2, literal):
                if address % element_width or not 0 <= address <= len(global_data) - width:
                    raise WaveProgramError("unaligned or out-of-range global address")
                record = b"".join((registers[src1 + i][lane] & mask).to_bytes(element_width, "little")
                                  for i in range(count))
                writes.append((address, record))
            # Multi-dword records may overlap even at distinct dword offsets.
            addresses = sorted(address for address, _ in writes)
            if any(left + width > right for left, right in zip(addresses, addresses[1:])):
                raise WaveProgramError("conflicting global lane writes")
            for address, record in writes:
                global_data[address:address + width] = record
            continue
        if kind == "global-load":
            # Both address modes use a mathematical sum; overflow or
            # underflow must not alias the small window. Publish only after
            # all active reads succeed, including address/destination aliases.
            width = GLOBAL_LOAD_WIDTHS[op]
            count = max(1, width // 4)
            element_width = min(width, 4)
            values = [list(registers[dst + i]) for i in range(count)]
            for lane, address in global_addresses(src0, src2, literal):
                if address % element_width or not 0 <= address <= len(global_data) - width:
                    raise WaveProgramError("unaligned or out-of-range global address")
                for i, vector in enumerate(values):
                    start = address + i * element_width
                    vector[lane] = int.from_bytes(global_data[start:start + element_width],
                                                  "little", signed=op in GLOBAL_LOAD_SIGNED) & MASK32
            for i, vector in enumerate(values):
                registers[dst + i] = tuple(vector)
            continue
        if kind == "lds-pair":
            width, scale = LDS_PAIRS[op]
            count = width // 4
            offsets = ((literal & 0xFF) * width * scale,
                       (literal >> 8) * width * scale)
            addresses = []
            for lane, base in enumerate(registers[src0]):
                if not exec_mask & (1 << lane):
                    continue
                pair = tuple(base + off for off in offsets)
                if any(address % width or address + width > LDS_BYTES for address in pair):
                    raise WaveProgramError("unaligned or out-of-range LDS address")
                addresses.append((lane, pair))
            if op in LDS_PAIR_WRITES:
                # The equal aligned element widths make any overlapping
                # write share its start, including two offsets of one lane.
                flat = [address for _, pair in addresses for address in pair]
                if len(set(flat)) != len(flat):
                    raise WaveProgramError("conflicting LDS lane writes")
                for lane, pair in addresses:
                    for address, source in zip(pair, (src1, src2)):
                        record = b"".join(registers[source + i][lane].to_bytes(4, "little")
                                          for i in range(count))
                        lds[address:address + width] = record
            else:
                # Collect both elements before publishing any destination,
                # so the first VGPR pair can alias the address VGPR.
                values = [list(registers[dst + i]) for i in range(2 * count)]
                for lane, pair in addresses:
                    for which, address in enumerate(pair):
                        for i in range(count):
                            start = address + 4 * i
                            values[which * count + i][lane] = int.from_bytes(
                                lds[start:start + 4], "little")
                for i, vector in enumerate(values):
                    registers[dst + i] = tuple(vector)
            continue
        if kind == "lds":
            # Validate every active lane before any access. Addresses are
            # byte offsets into this wave's private, zero-initialized LDS.
            write = op in LDS_WRITES
            atomic = op in LDS_ATOMICS
            width = 4 if atomic else (LDS_WRITES if write else LDS_READS)[op]
            # Contiguous wide records require dword alignment in this
            # bounded model, not alignment to the entire record length.
            element_width = min(width, 4)
            count = max(1, width // 4)
            addresses = []
            for lane, base in enumerate(registers[src0]):
                if not exec_mask & (1 << lane):
                    continue
                address = base + literal
                if address % element_width or address + width > LDS_BYTES:
                    raise WaveProgramError("unaligned or out-of-range LDS address")
                addresses.append((lane, address))
            if atomic:
                # Unlike ordinary stores, contended atomics intentionally
                # update the same word. Serialize active lanes in ascending
                # order as a reproducible synthetic choice, not hardware
                # arbitration. Snapshot input/destination vectors before
                # publishing return values, including register aliases.
                source = registers[src1]
                second = registers[src2] if op in LDS_ATOMIC_TWO_DATA else None
                returned = list(registers[dst]) if op in LDS_ATOMIC_RETURN else None
                for lane, address in addresses:
                    old = int.from_bytes(lds[address:address + 4], "little")
                    new = _atomic_alu(op, old, source[lane], second[lane] if second is not None else 0)
                    lds[address:address + 4] = new.to_bytes(4, "little")
                    if returned is not None:
                        returned[lane] = old
                if returned is not None:
                    registers[dst] = tuple(returned)
            elif write:
                # Wide records can overlap without sharing a start.
                ordered = sorted(address for _, address in addresses)
                if any(b < a + width for a, b in zip(ordered, ordered[1:])):
                    raise WaveProgramError("conflicting LDS lane writes")
                mask = (1 << (element_width * 8)) - 1
                for lane, address in addresses:
                    record = b"".join((registers[src1 + i][lane] & mask).to_bytes(
                        element_width, "little") for i in range(count))
                    lds[address:address + width] = record
            else:
                # Read every lane and component before publishing, so a
                # destination group may also contain the address VGPR.
                values = [list(registers[dst + i]) for i in range(count)]
                for lane, address in addresses:
                    for i, vector in enumerate(values):
                        start = address + i * element_width
                        vector[lane] = int.from_bytes(
                            lds[start:start + element_width], "little",
                            signed=op in LDS_SIGNED) & MASK32
                for i, vector in enumerate(values):
                    registers[dst + i] = tuple(vector)
            continue
        if kind == "branch":
            if (op == S_BRANCH or (op == S_CBRANCH_EXECZ and not exec_mask)
                    or (op == S_CBRANCH_EXECNZ and exec_mask)
                    or (op == S_CBRANCH_SCC0 and not scc)
                    or (op == S_CBRANCH_SCC1 and scc)):
                index = dst
            continue
        if kind == "scalar-move":
            value = scalar_source(src0, literal)
            if dst == EXEC_LO:
                exec_mask = value
            else:
                scalar_registers[dst] = value
            continue
        if kind == "saveexec":
            value = scalar_source(src0, literal)  # Read before saving, even if src == dst.
            scalar_registers[dst] = exec_mask
            exec_mask = (exec_mask & value) if op == S_AND_SAVEEXEC_B32 else (exec_mask ^ value)
            scc = int(exec_mask != 0)
            continue
        if kind == "scalar-immediate":
            scalar_registers[dst], scc = immediate_scalar(
                op, scalar_registers[dst], literal, scc)
            continue
        if kind.startswith("scalar64-"):
            sources = (src0,) if kind == "scalar64-unary" else (src0, src1)
            try:
                scc = execute_scalar64(kind, op, dst, sources, scalar_registers, literal, scc)
            except ScalarProgramError as exc:
                raise WaveProgramError(str(exc)) from exc
            continue
        if kind == "scalar-unary":
            value = scalar_source(src0, literal)
            scalar_registers[dst], scc = unary_scalar(op, value, scalar_registers[dst], scc)
            continue
        if kind in ("scalar-binary", "scalar-compare"):
            # Scalar instructions execute once even when no vector lane is active.
            a, b = scalar_source(src0, literal), scalar_source(src1, literal)
            if kind == "scalar-compare":
                scc = compare_scalar(op, a, b)
            else:
                try:
                    scalar_registers[dst], scc = binary_scalar(op, a, b, scc)
                except ScalarProgramError as exc:
                    raise WaveProgramError(str(exc)) from exc
            continue
        if kind in ("read-lane", "write-lane"):
            # Explicit transfers ignore EXEC, even when every lane is
            # inactive. Snapshot the selector before an aliased scalar
            # destination can replace it. Wave32 uses the low five bits.
            lane = scalar_source(src1, literal) & (WAVE_LANES - 1)
            if kind == "read-lane":
                scalar_registers[dst] = registers[src0 - VGPR_SELECTOR_BASE][lane]
            else:
                value = scalar_source(src0, literal)
                output = list(registers[dst])
                output[lane] = value
                registers[dst] = tuple(output)
            continue
        if kind == "read-first-lane":
            # READFIRSTLANE ignores the mask for the access itself. When EXEC
            # is empty it still reads lane zero and updates the scalar register.
            lane = ((exec_mask & -exec_mask).bit_length() - 1) if exec_mask else 0
            scalar_registers[dst] = registers[src0 - VGPR_SELECTOR_BASE][lane]
            continue
        left = vector_source(src0, literal)
        if kind in ("compare", "compare-e64"):
            wide = kind == "compare-e64"
            updates_exec = op - CMPX_OPCODE_OFFSET in (
                CMPX_E64_OPS if wide else CMPX_OPS)
            predicate = op - CMPX_OPCODE_OFFSET if updates_exec else op
            right = vector_source(src1, literal) if wide else registers[src1]
            if predicate in COMPARE_F16 or predicate == CLASS_F16:
                if src0 in FLOAT_INLINE:
                    left = (single_to_half(FLOAT_INLINE[src0], 0),) * WAVE_LANES
                if predicate in COMPARE_F16 and wide and src1 in FLOAT_INLINE:
                    right = (single_to_half(FLOAT_INLINE[src1], 0),) * WAVE_LANES
            mask = sum(1 << lane for lane, (a, b) in enumerate(zip(left, right))
                       if exec_mask & (1 << lane) and _compare(predicate, a, b))
            if updates_exec:
                exec_mask = mask
            elif wide and dst != VCC_LO:
                scalar_registers[dst] = mask
            else:
                vcc = mask
            continue
        if kind == "shift64":
            base = src1 - VGPR_SELECTOR_BASE
            source_low, source_high = registers[base:base+2]
            low, high = list(registers[dst]), list(registers[dst+1])
            # Both words are a single lane value. Read the count and
            # complete source pair before publishing either result word.
            for lane, (count, lo, hi) in enumerate(zip(left, source_low, source_high)):
                if not exec_mask & (1 << lane):
                    continue
                count &= 63
                if op == V_LSHLREV_B64:
                    value = ((hi << 32) | lo) << count
                elif op == V_LSHRREV_B64:
                    value = ((hi << 32) | lo) >> count
                else:
                    value = ((_signed32(hi) << 32) | lo) >> count
                low[lane], high[lane] = value & MASK32, (value >> 32) & MASK32
            registers[dst:dst+2] = (tuple(low), tuple(high))
            continue
        if kind == "mad64":
            right = vector_source(src1, literal)
            base = src2 - VGPR_SELECTOR_BASE
            add_low, add_high = registers[base:base+2]
            low, high = list(registers[dst]), list(registers[dst+1])
            mask = 0
            # Snapshot both source words and scalar operands before either
            # destination retires. Signed MAD sign-extends each operand
            # to the conceptual 65-bit result; the mask is bit 64, not a
            # test for signed 64-bit overflow.
            signed = op == V_MAD_I64_I32
            for lane, (a, b, lo, hi) in enumerate(zip(left, right, add_low, add_high)):
                if not exec_mask & (1 << lane):
                    continue
                value = (_signed32(a) * _signed32(b) + (_signed32(hi) << 32) + lo
                         if signed else a * b + (hi << 32) + lo)
                low[lane], high[lane] = value & MASK32, (value >> 32) & MASK32
                mask |= ((value >> 64) & 1) << lane
            registers[dst:dst+2] = (tuple(low), tuple(high))
            if sdst == VCC_LO:
                vcc = mask
            else:
                scalar_registers[sdst] = mask
            continue
        if kind in ("carry-e32", "carry-e64"):
            wide = kind == "carry-e64"
            right = vector_source(src1, literal) if wide else registers[src1]
            incoming = (scalar_source(src2 if wide else VCC_LO, literal)
                        if op in CARRY_INPUT_OPS else 0)
            output = list(registers[dst])
            mask = 0
            # Read all source values and the input mask before publishing
            # either destination. This includes aliases of SDST and VDST.
            for lane, (a, b) in enumerate(zip(left, right)):
                if not exec_mask & (1 << lane):
                    continue
                bit = (incoming >> lane) & 1
                if op in (V_ADD_CO_U32, V_ADD_CO_CI_U32):
                    value = a + b + bit
                    carry_out = value > MASK32
                else:
                    value = (b - a if op in (V_SUBREV_CO_U32, V_SUBREV_CO_CI_U32) else a - b) - bit
                    carry_out = value < 0
                output[lane] = value & MASK32
                mask |= int(carry_out) << lane
            registers[dst] = tuple(output)
            if not wide or sdst == VCC_LO:
                vcc = mask
            else:
                scalar_registers[sdst] = mask
            continue
        if kind == "move":
            values = left
        elif kind == "convert":
            if (op == V_CVT_F32_F16 or op in HALF_TO_SHORT) and src0 in FLOAT_INLINE:
                # The same inline selectors carry a value in the input
                # precision. For half input, do not truncate FP32 bits.
                left = (single_to_half(FLOAT_INLINE[src0], 0),) * WAVE_LANES
            values = tuple(CONVERSIONS[op](a) for a in left)
        elif kind == "float-round":
            values = tuple(_round_float(a, FLOAT_ROUND[op]) for a in left)
        elif kind == "sqrt-float":
            half = op == V_SQRT_F16
            if half and src0 in FLOAT_INLINE:
                left = (single_to_half(FLOAT_INLINE[src0], 0),) * WAVE_LANES
            values = tuple(_sqrt_float(a, half) for a in left)
        elif kind == "rcp-float":
            half = op == V_RCP_F16
            if half and src0 in FLOAT_INLINE:
                left = (single_to_half(FLOAT_INLINE[src0], 0),) * WAVE_LANES
            values = tuple(_reciprocal_float(a, half) for a in left)
        elif kind == "rsq-float":
            half = op == V_RSQ_F16
            if half and src0 in FLOAT_INLINE:
                left = (single_to_half(FLOAT_INLINE[src0], 0),) * WAVE_LANES
            values = tuple(_reciprocal_sqrt_float(a, half) for a in left)
        elif kind == "half-round":
            if src0 in FLOAT_INLINE:
                left = (single_to_half(FLOAT_INLINE[src0], 0),) * WAVE_LANES
            values = tuple(_round_f16(op, a) for a in left)
        elif kind == "half-decompose":
            if src0 in FLOAT_INLINE:
                left = (single_to_half(FLOAT_INLINE[src0], 0),) * WAVE_LANES
            values = tuple(HALF_DECOMPOSE[op](a) for a in left)
        elif kind == "float-decompose":
            values = tuple(FLOAT_DECOMPOSE[op](a) for a in left)
        elif kind == "unary-bits":
            values = tuple(UNARY_BITS[op](a) for a in left)
        elif kind == "packed-dot":
            right, third = vector_source(src1, literal), vector_source(src2, literal)
            width, signed = PACKED_DOT[op]
            values = tuple(_integer_dot(a, b, c, width, signed, clamp)
                           for a, b, c in zip(left, right, third))
        elif kind == "packed-short":
            right = vector_source(src1, literal)
            sources = (left, right, vector_source(src2, literal)) if op in PACKED_TERNARY else (left, right)
            values = tuple(_packed_short(op, raw, op_sel) for raw in zip(*sources))
        elif kind == "ternary":
            right, third = vector_source(src1, literal), vector_source(src2, literal)
            if op in VOP3_SHORT_EXTREMA or op in VOP3_SHORT_MAD:
                if src0 in FLOAT_INLINE:
                    left = (single_to_half(FLOAT_INLINE[src0], 0),) * WAVE_LANES
                if src1 in FLOAT_INLINE:
                    right = (single_to_half(FLOAT_INLINE[src1], 0),) * WAVE_LANES
                if src2 in FLOAT_INLINE:
                    third = (single_to_half(FLOAT_INLINE[src2], 0),) * WAVE_LANES
                shift0, shift1, shift2, shiftd = (
                    16 if op_sel & (1 << i) else 0 for i in range(4))
                keep = MASK32 ^ (0xffff << shiftd)
                operation = (lambda a, b, c: _short_mad(op, a, b, c, clamp)
                             if op in VOP3_SHORT_MAD else _short_extremum(op, a, b, c))
                values = tuple((old & keep) |
                               (operation(a >> shift0, b >> shift1, c >> shift2) << shiftd)
                               for old, a, b, c in zip(registers[dst], left, right, third))
            elif op in HALF_TERNARY:
                if src0 in FLOAT_INLINE:
                    left = (single_to_half(FLOAT_INLINE[src0], 0),) * WAVE_LANES
                if src1 in FLOAT_INLINE:
                    right = (single_to_half(FLOAT_INLINE[src1], 0),) * WAVE_LANES
                if src2 in FLOAT_INLINE:
                    third = (single_to_half(FLOAT_INLINE[src2], 0),) * WAVE_LANES
                if op == V_FMA_F16:
                    # OP_SEL chooses each register half independently; only
                    # the selected destination half is replaced. Snapshot all
                    # words before the common EXEC-masked publication below.
                    shift0, shift1, shift2, shiftd = (
                        16 if op_sel & (1 << i) else 0 for i in range(4))
                    keep = MASK32 ^ (0xffff << shiftd)
                    values = tuple((old & keep) |
                                   (_fma_f16(a >> shift0, b >> shift1, c >> shift2) << shiftd)
                                   for old, a, b, c in zip(registers[dst], left, right, third))
                else:
                    values = tuple(_half_ternary(op, a, b, c)
                                   for a, b, c in zip(left, right, third))
            else:
                operation = FLOAT_TERNARY[op] if op in FLOAT_TERNARY else TERNARY_U32[op]
                values = tuple(operation(a, b, c) & MASK32
                               for a, b, c in zip(left, right, third))
        elif kind == "select-e64":
            mask = scalar_source(src2, literal)
            values = tuple(b if mask & (1 << lane) else a for lane, (a, b)
                           in enumerate(zip(left, vector_source(src1, literal))))
        elif op == V_CNDMASK_B32:
            values = tuple(b if vcc & (1 << lane) else a
                           for lane, (a, b) in enumerate(zip(left, registers[src1])))
        else:
            right = vector_source(src1, literal) if kind == "binary-e64" else registers[src1]
            if op == V_DOT4C_I32_I8:
                # The compact accumulator reads the old destination
                # as its third source, before any active lane writes.
                values = tuple(_dot4c_i8(a, b, old)
                               for a, b, old in zip(left, right, registers[dst]))
            elif op in VOP3_SHORT_ADD_SUB:
                if src0 in FLOAT_INLINE:
                    left = (single_to_half(FLOAT_INLINE[src0], 0),) * WAVE_LANES
                if src1 in FLOAT_INLINE:
                    right = (single_to_half(FLOAT_INLINE[src1], 0),) * WAVE_LANES
                shift0, shift1, shiftd = (16 if op_sel & (1 << i) else 0 for i in (0, 1, 3))
                keep = MASK32 ^ (0xffff << shiftd)
                operation = VOP3_SHORT_ADD_SUB[op]
                # Apply saturation in the full integer domain and then
                # publish only the selected half of the old destination.
                calculated = (operation((a >> shift0) & 0xffff, (b >> shift1) & 0xffff)
                              for a, b in zip(left, right))
                if clamp:
                    calculated = (max(0, min(0xffff, value)) for value in calculated)
                values = tuple((old & keep) | ((value & 0xffff) << shiftd)
                               for old, value in zip(registers[dst], calculated))
            elif op == V_PACK_B32_F16:
                # Inline float selectors are encoded at source precision;
                # ordinary words and literals retain their exact half bits.
                if src0 in FLOAT_INLINE:
                    left = (single_to_half(FLOAT_INLINE[src0], 0),) * WAVE_LANES
                if src1 in FLOAT_INLINE:
                    right = (single_to_half(FLOAT_INLINE[src1], 0),) * WAVE_LANES
                values = tuple(VOP3_PACKS[op](a, b) for a, b in zip(left, right))
            elif op in HALF_BINARY:
                if src0 in FLOAT_INLINE:
                    left = (single_to_half(FLOAT_INLINE[src0], 0),) * WAVE_LANES
                if kind == "binary-e64" and src1 in FLOAT_INLINE:
                    right = (single_to_half(FLOAT_INLINE[src1], 0),) * WAVE_LANES
                if op in HALF_SELECTION:
                    values = tuple(_extremum_f16(a, b, maximum=op == V_MAX_F16)
                                   for a, b in zip(left, right))
                else:
                    values = tuple(_half_arithmetic(op, a, b) for a, b in zip(left, right))
            elif op in FLOAT_SELECTION:
                operation = FLOAT_SELECTION[op]
                values = tuple(operation(a, b) for a, b in zip(left, right))
            elif op == V_LDEXP_F32:
                values = tuple(_ldexp_bits(a, b) for a, b in zip(left, right))
            elif op in FLOAT_BINARY:
                operation = FLOAT_BINARY[op]
                values = tuple(_float_bits(operation(_float32(a), _float32(b)))
                               for a, b in zip(left, right))
            elif op in MASKED_BIT_COUNTS:
                # The prefix mask is determined by the lane's fixed
                # position, not its rank among EXEC-active lanes. In
                # wave32 there are no preceding high-word lanes.
                values = tuple((b + ((a & ((1 << lane) - 1)).bit_count()
                                     if op == V_MBCNT_LO_U32_B32 else 0)) & MASK32
                               for lane, (a, b) in enumerate(zip(left, right)))
            else:
                operation = BINARY_U32[op]
                if clamp:
                    # Only the checked signed VOP3A add/sub forms carry
                    # this bit. Limit the widened result, never its wrap.
                    values = tuple(max(-(1 << 31), min((1 << 31) - 1, operation(a, b))) & MASK32
                                   for a, b in zip(left, right))
                else:
                    values = tuple(operation(a, b) & MASK32 for a, b in zip(left, right))
        registers[dst] = tuple(new if exec_mask & (1 << lane) else old
                               for lane, (old, new) in enumerate(zip(registers[dst], values)))
    raise WaveProgramError("wave instruction budget exhausted")
