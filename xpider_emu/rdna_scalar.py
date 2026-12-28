"""A bounded interpreter for a few public RDNA 2 scalar encodings.

This is not a GPU wavefront or shader loader. Each call starts with zeroed
registers and SCC, has no memory instructions, and returns s0
only after a terminal S_ENDPGM.
"""

import operator
import struct


MAX_PROGRAM_WORDS = 64
MAX_PROGRAM_STEPS = 256
SGPR_COUNT = 32
MASK32 = (1 << 32) - 1
S_ENDPGM = 0xBF810000
SOPP_MASK = 0xFFFF0000
S_BRANCH = 0xBF820000
S_CBRANCH_SCC0 = 0xBF840000
S_CBRANCH_SCC1 = 0xBF850000
SOP1_MASK = 0xFF800000
SOP1_ENCODING = 0xBE800000
SOP2_MASK = 0xC0000000
SOP2_ENCODING = 0x80000000
SOPC_MASK = 0xFF800000
SOPC_ENCODING = 0xBF000000
SOPK_MASK = 0xF0000000
SOPK_ENCODING = 0xB0000000
S_MOVK_I32 = 0
S_CMOVK_I32 = 2
S_ADDK_I32 = 15
S_MULK_I32 = 16
SOPK_COMPARE = frozenset(range(3, 15))
SOPK_OPS = frozenset((S_MOVK_I32, S_CMOVK_I32, S_ADDK_I32,
                      S_MULK_I32, *SOPK_COMPARE))
S_MOV_B32 = 3
S_ADD_U32 = 0
S_SUB_U32 = 1
S_ADD_I32 = 2
S_SUB_I32 = 3
S_ADDC_U32 = 4
S_SUBB_U32 = 5
S_MIN_I32 = 6
S_MIN_U32 = 7
S_MAX_I32 = 8
S_MAX_U32 = 9
S_CSELECT_B32 = 10
S_AND_B32 = 14
S_OR_B32 = 16
S_XOR_B32 = 18
S_ANDN2_B32 = 20
S_ORN2_B32 = 22
S_NAND_B32 = 24
S_NOR_B32 = 26
S_XNOR_B32 = 28
S_LSHL_B32 = 30
S_LSHR_B32 = 32
S_ASHR_I32 = 34
S_BFM_B32 = 36
S_BFM_B64 = 37
S_MUL_I32 = 38
S_BFE_U32 = 39
S_BFE_I32 = 40
S_BFE_U64 = 41
S_BFE_I64 = 42
S_ABSDIFF_I32 = 44
S_LSHL_ADD_U32 = frozenset(range(46, 50))
S_PACK_LL_B32_B16 = 50
S_PACK_LH_B32_B16 = 51
S_PACK_HH_B32_B16 = 52
S_MUL_HI_U32 = 53
S_MUL_HI_I32 = 54
PACK_HALFWORDS = {
    S_PACK_LL_B32_B16: (0, 0),
    S_PACK_LH_B32_B16: (0, 16),
    S_PACK_HH_B32_B16: (16, 16),
}
# SOPC 0..5 compare signed values; 6..11 repeat the predicates unsigned.
COMPARE = (operator.eq, operator.ne, operator.gt, operator.ge,
           operator.lt, operator.le)
S_BITCMP0_B32 = 12
S_BITCMP1_B32 = 13
SOPC_32 = frozenset(range(14))
LITERAL = 255


class ScalarProgramError(ValueError):
    """The program falls outside the supported scalar subset."""


def _signed32(value: int) -> int:
    return (value ^ (1 << 31)) - (1 << 31)


# These SOP2 instructions set SCC from the truncated result, unlike ADD.
BITWISE = {
    S_AND_B32: operator.and_,
    S_OR_B32: operator.or_,
    S_XOR_B32: operator.xor,
    S_ANDN2_B32: lambda a, b: a & ~b,
    S_ORN2_B32: lambda a, b: a | ~b,
    S_NAND_B32: lambda a, b: ~(a & b),
    S_NOR_B32: lambda a, b: ~(a | b),
    S_XNOR_B32: lambda a, b: ~(a ^ b),
    S_LSHL_B32: lambda a, b: a << (b & 31),
    S_LSHR_B32: lambda a, b: a >> (b & 31),
    S_ASHR_I32: lambda a, b: _signed32(a) >> (b & 31),
}
EXTREMA = {
    S_MIN_I32: (True, operator.lt),
    S_MIN_U32: (False, operator.lt),
    S_MAX_I32: (True, operator.gt),
    S_MAX_U32: (False, operator.gt),
}
BINARY_OPS = frozenset((S_ADD_U32, S_SUB_U32, S_ADD_I32, S_SUB_I32,
                        S_ADDC_U32, S_SUBB_U32, S_CSELECT_B32,
                        S_MUL_I32, S_ABSDIFF_I32, S_BFM_B32, S_BFE_U32, S_BFE_I32,
                        *S_LSHL_ADD_U32, *PACK_HALFWORDS,
                        S_MUL_HI_U32, S_MUL_HI_I32, *EXTREMA, *BITWISE))


def compare_scalar(op: int, a: int, b: int) -> int:
    """Return SCC for a decoded dword SOPC predicate."""
    if op in (S_BITCMP0_B32, S_BITCMP1_B32):
        return int(((a >> (b & 31)) & 1) == op - S_BITCMP0_B32)
    if op < len(COMPARE):
        a, b = _signed32(a), _signed32(b)
    return int(COMPARE[op % len(COMPARE)](a, b))


def decode_sopk(word: int):
    """Recognize the ordinary-register SOPK arithmetic/comparison forms."""
    op = (word >> 23) & 31
    if word & SOPK_MASK != SOPK_ENCODING or op not in SOPK_OPS:
        return None
    dst = (word >> 16) & 127
    if dst >= SGPR_COUNT:
        raise ScalarProgramError("unsupported scalar immediate register")
    return op, dst, word & 0xFFFF


def immediate_scalar(op: int, previous: int, immediate: int,
                     scc: int) -> tuple[int, int]:
    """Return one ordinary SGPR and SCC from a decoded SOPK operation."""
    signed = (immediate ^ 0x8000) - 0x8000
    value = signed & MASK32
    if op == S_MOVK_I32:
        return value, scc
    if op == S_CMOVK_I32:
        return (value if scc else previous), scc
    if op in SOPK_COMPARE:
        # The encoded destination is only a comparison source. Unsigned
        # comparisons zero-extend the immediate rather than sign-extend it.
        return previous, compare_scalar(op - 3, previous,
                                        value if op < 9 else immediate)
    if op == S_ADDK_I32:
        # Shared signed addition reports mathematical dword overflow in SCC.
        return binary_scalar(S_ADD_I32, previous, value, scc)
    return binary_scalar(S_MUL_I32, previous, value, scc)


def _extract_field(a: int, b: int, bits: int, signed: bool) -> int:
    """Extract a complete in-word field using the public SOP2 selectors."""
    offset, width = b & (bits - 1), (b >> 16) & 127
    # The seven-bit width can encode a field beyond the source. Keep
    # the supported subset explicit rather than assume overflow behavior
    # from the ISA guide's shift/mask shorthand.
    if width > bits - offset:
        raise ScalarProgramError("scalar bitfield exceeds source width")
    if not width:
        return 0
    field = (a >> offset) & ((1 << width) - 1)
    if signed and field & (1 << (width - 1)):
        field -= 1 << width
    return field & ((1 << bits) - 1)


def binary_scalar(op: int, a: int, b: int, scc: int) -> tuple[int, int]:
    """Return the destination word and next SCC for a decoded SOP2."""
    if op == S_CSELECT_B32:
        return (a if scc else b), scc
    if op in BITWISE:
        result = BITWISE[op](a, b) & MASK32
        return result, int(result != 0)
    if op in EXTREMA:
        signed, predicate = EXTREMA[op]
        first = predicate(_signed32(a), _signed32(b)) if signed else predicate(a, b)
        return (a if first else b), int(first)
    if op == S_BFM_B32:
        # Both selectors use only their low five bits. Truncate the
        # shifted mask to a dword; the operation does not change SCC.
        return (((1 << (a & 31)) - 1) << (b & 31)) & MASK32, scc
    if op in (S_BFE_U32, S_BFE_I32):
        result = _extract_field(a, b, 32, op == S_BFE_I32)
        return result, int(result != 0)
    if op in S_LSHL_ADD_U32:
        # SCC describes overflow of the full shifted sum, not just
        # carry out of an already truncated shifted source.
        total = (a << (op - 45)) + b
        return total & MASK32, int(total > MASK32)
    if op in PACK_HALFWORDS:
        a_shift, b_shift = PACK_HALFWORDS[op]
        return ((a >> a_shift) & 0xFFFF) | (((b >> b_shift) & 0xFFFF) << 16), scc
    if op in (S_MUL_HI_U32, S_MUL_HI_I32):
        if op == S_MUL_HI_I32:
            a, b = _signed32(a), _signed32(b)
        return ((a * b) >> 32) & MASK32, scc
    if op == S_MUL_I32:
        # Only the low word is retained; signedness does not change it.
        return (a * b) & MASK32, scc
    if op == S_ABSDIFF_I32:
        # The subtraction wraps to a signed dword before the absolute
        # value. In particular abs(INT_MIN) is still 0x80000000.
        result = abs(_signed32((a - b) & MASK32)) & MASK32
        return result, int(result != 0)
    if op in (S_ADD_I32, S_SUB_I32):
        total = (_signed32(a) + _signed32(b) if op == S_ADD_I32
                 else _signed32(a) - _signed32(b))
        return total & MASK32, int(not -(1 << 31) <= total < (1 << 31))
    if op in (S_SUB_U32, S_SUBB_U32):
        total = a - b - (scc if op == S_SUBB_U32 else 0)
        return total & MASK32, int(total < 0)
    total = a + b + (scc if op == S_ADDC_U32 else 0)
    return total & MASK32, total >> 32


def _source(selector: int, registers: list[int], literal: int) -> int:
    if selector < SGPR_COUNT:
        return registers[selector]
    if 128 <= selector <= 192:
        return selector - 128
    if 193 <= selector <= 208:
        return (192 - selector) & MASK32
    return literal  # LITERAL is the only other selector accepted at decode time.


# Ordinary scalar SOP1 operands; only opcodes 3..24 alternate dword/qword.
S_SEXT_I32_I8 = 25
S_SEXT_I32_I16 = 26
S_BITSET0_B32 = 27
S_BITSET1_B32 = 29
S_ABS_I32 = 52
SOP1_UNARY_32 = frozenset((5, 7, 9, 11, 13, 15, 17, 19, 21, 23,
                           S_SEXT_I32_I8, S_SEXT_I32_I16, S_BITSET0_B32,
                           S_BITSET1_B32, S_ABS_I32))


def unary_scalar(op: int, value: int, previous: int, scc: int,
                 width: int = 32) -> tuple[int, int]:
    """Shared SOP1 arithmetic after decoding the operand width.

    Normalize the qword opcode to its adjacent dword opcode. Reductions
    always return a single dword, including the no-match sentinel.
    """
    if width == 32:
        if op in (S_SEXT_I32_I8, S_SEXT_I32_I16):
            bits = 8 if op == S_SEXT_I32_I8 else 16
            field = value & ((1 << bits) - 1)
            sign = 1 << (bits - 1)
            return ((field ^ sign) - sign) & MASK32, scc
        if op in (S_BITSET0_B32, S_BITSET1_B32):
            bit = 1 << (value & 31)
            return (previous & ~bit if op == S_BITSET0_B32 else previous | bit), scc
        if op == S_ABS_I32:
            result = abs(_signed32(value)) & MASK32
            return result, int(result != 0)
    if width == 64:
        op -= 1
    mask = (1 << width) - 1
    if op == 3:
        return value, scc
    if op == 5:
        return (value if scc else previous), scc
    if op == 7:
        result = mask ^ value
        return result, int(result != 0)
    if op == 9:
        # Expand each nonempty four-lane group, without changing EXEC.
        result = sum(15 << shift for shift in range(0, width, 4)
                     if value & (15 << shift))
        return result, int(result != 0)
    if op == 11:
        result = 0
        for bit in range(width):
            result = (result << 1) | ((value >> bit) & 1)
        return result, scc
    if op in (13, 15):
        count = value.bit_count()
        result = width - count if op == 13 else count
        return result, int(result != 0)
    if op in (17, 19):
        candidate = mask ^ value if op == 17 else value
        return ((candidate & -candidate).bit_length() - 1) & MASK32, scc
    # FLBIT or first bit unlike the sign; neither changes SCC.
    candidate = mask ^ value if op == 23 and value >> (width - 1) else value
    return (width - candidate.bit_length() if candidate else MASK32), scc


# First 64-bit scalar forms: ordinary even-aligned SGPR pairs only.
# Special mask registers and qword immediates are deliberately not aliases
# for a pair. Shift and bit-test counts are ordinary dword operands.
MASK64 = (1 << 64) - 1
SOP1_PAIR_64 = frozenset((4, 6, 8, 10, 12))  # MOV, CMOV, NOT, WQM, BREV
SOP1_REDUCE_64 = frozenset((14, 16, 18, 20, 22, 24))
S_BITSET0_B64 = 28
S_BITSET1_B64 = 30
SOP1_BITSET_64 = frozenset((S_BITSET0_B64, S_BITSET1_B64))
SOP1_64 = SOP1_PAIR_64 | SOP1_REDUCE_64 | SOP1_BITSET_64
SOP2_LOGIC_64 = {
    15: operator.and_, 17: operator.or_, 19: operator.xor,
    21: lambda a, b: a & ~b, 23: lambda a, b: a | ~b,
    25: lambda a, b: ~(a & b), 27: lambda a, b: ~(a | b),
    29: lambda a, b: ~(a ^ b),
}
SOP2_SHIFT_64 = frozenset((31, 33, 35))
SOP2_EXTRACT_64 = frozenset((S_BFE_U64, S_BFE_I64))
SOP2_64 = frozenset((11, S_BFM_B64, *SOP2_LOGIC_64, *SOP2_SHIFT_64, *SOP2_EXTRACT_64))
SOPC_64 = frozenset((14, 15, 18, 19))


def _pair_selector(selector):
    return 0 <= selector < SGPR_COUNT - 1 and selector % 2 == 0


def decode_scalar64(word):
    """Recognize and validate the shared, bounded qword scalar subset.

    Return kind, opcode, destination and sources, or None for other
    encodings. Validate pairs before consuming an optional dword literal.
    """
    src0, src1 = word & 255, (word >> 8) & 255
    dst = (word >> 16) & 127
    if word & SOP1_MASK == SOP1_ENCODING:
        op = src1
        if op not in SOP1_64:
            return None
        kind, sources = "scalar64-unary", (src0,)
        if op in SOP1_REDUCE_64:
            if dst >= SGPR_COUNT:
                raise ScalarProgramError("unsupported scalar reduction destination")
            pairs = (src0,)
        elif op in SOP1_BITSET_64:
            pairs = (dst,)
        else:
            pairs = (src0, dst)
    elif word & SOPC_MASK == SOPC_ENCODING:
        op = dst
        if op not in SOPC_64:
            return None
        kind, sources, dst = "scalar64-compare", (src0, src1), 0
        pairs = (src0, src1) if op in (18, 19) else (src0,)
    elif word & SOP2_MASK == SOP2_ENCODING:
        op = (word >> 23) & 127
        if op not in SOP2_64:
            return None
        kind, sources = "scalar64-binary", (src0, src1)
        if op == S_BFM_B64:
            pairs = (dst,)
        elif op in SOP2_SHIFT_64 or op in SOP2_EXTRACT_64:
            pairs = (src0, dst)
        else:
            pairs = (src0, src1, dst)
    else:
        return None
    if not all(_pair_selector(src) for src in pairs):
        raise ScalarProgramError("unsupported scalar register pair")
    dwords = ()
    if kind == "scalar64-unary" and op in SOP1_BITSET_64:
        dwords = (src0,)
    elif kind == "scalar64-binary" and op == S_BFM_B64:
        dwords = (src0, src1)
    elif ((kind == "scalar64-binary" and (op in SOP2_SHIFT_64 or op in SOP2_EXTRACT_64))
          or (kind == "scalar64-compare" and op in (14, 15))):
        dwords = (src1,)
    if (not all(src < SGPR_COUNT or 128 <= src <= 208 or src == LITERAL
                for src in dwords) or dwords.count(LITERAL) > 1):
        raise ScalarProgramError("unsupported scalar qword dword operand")
    return kind, op, dst, sources


def execute_scalar64(kind, op, dst, sources, registers, literal, scc):
    """Execute one validated qword operation and return SCC.

    Both parts of each pair (and any dword count) are read before
    either destination word is assigned, including source aliases.
    """
    def qword(index):
        return registers[index] | (registers[index + 1] << 32)

    if kind == "scalar64-binary" and op == S_BFM_B64:
        # Both selectors are ordinary dwords, not register pairs.
        width, offset = (_source(src, registers, literal) & 63 for src in sources)
        result = (((1 << width) - 1) << offset) & MASK64
        registers[dst:dst+2] = (result & MASK32, result >> 32)
        return scc

    if kind == "scalar64-unary" and op in SOP1_BITSET_64:
        # The source is a dword bit index, not a qword pair. Read it
        # and both old destination words before writing either half.
        index = _source(sources[0], registers, literal) & 63
        previous = qword(dst)
        bit = 1 << index
        result = previous & ~bit if op == S_BITSET0_B64 else previous | bit
        registers[dst:dst+2] = (result & MASK32, result >> 32)
        return scc

    a = qword(sources[0])
    if kind == "scalar64-unary":
        if op in SOP1_REDUCE_64:
            result, scc = unary_scalar(op, a, 0, scc, 64)
            registers[dst] = result
            return scc
        result, scc = unary_scalar(op, a, qword(dst), scc, 64)
    elif kind == "scalar64-compare":
        if op in (14, 15):
            count = _source(sources[1], registers, literal) & 63
            return int(((a >> count) & 1) == op - 14)
        b = qword(sources[1])
        return int(a == b if op == 18 else a != b)
    elif op == 11:
        b = qword(sources[1])
        result = a if scc else b
    else:
        if op in SOP2_SHIFT_64:
            count = _source(sources[1], registers, literal) & 63
            if op == 31:
                result = a << count
            elif op == 33:
                result = a >> count
            else:
                result = ((a ^ (1 << 63)) - (1 << 63)) >> count
        elif op in SOP2_EXTRACT_64:
            result = _extract_field(a, _source(sources[1], registers, literal),
                                    64, op == S_BFE_I64)
        else:
            result = SOP2_LOGIC_64[op](a, qword(sources[1]))
        result &= MASK64
        scc = int(result != 0)
    registers[dst:dst+2] = (result & MASK32, result >> 32)
    return scc


Instruction = tuple[str, int, int, tuple[int, ...], int, int]


def _decode(words: tuple[int, ...]) -> dict[int, Instruction]:
    instructions = {}
    index = 0
    while index < len(words):
        pc = index
        word = words[index]
        index += 1
        sop2_op = (word >> 23) & 0x7F
        sopc_op = (word >> 16) & 0x7F
        dst = (word >> 16) & 0x7F
        branch = word & SOPP_MASK
        src0, src1 = word & 0xFF, (word >> 8) & 0xFF
        if word == S_ENDPGM:
            if index != len(words):
                raise ScalarProgramError("unexpected data after S_ENDPGM")
            instructions[pc] = ("end", 0, 0, (), 0, index)
            break
        if branch in (S_BRANCH, S_CBRANCH_SCC0, S_CBRANCH_SCC1):
            delta = ((word & 0xFFFF) ^ 0x8000) - 0x8000
            # SOPP displacements are relative to the next word, not the branch.
            instructions[pc] = ("branch", branch, index + delta, (), 0, index)
            continue
        immediate = decode_sopk(word)
        if immediate is not None:
            op, dst, value = immediate
            instructions[pc] = ("scalar-immediate", op, dst, (), value, index)
            continue
        wide = decode_scalar64(word)
        if wide is not None:
            kind, op, dst, selectors = wide
        elif word & SOP1_MASK == SOP1_ENCODING and src1 == S_MOV_B32:
            kind, op, selectors = "move", S_MOV_B32, (src0,)
        elif word & SOP1_MASK == SOP1_ENCODING and src1 in SOP1_UNARY_32:
            kind, op, selectors = "unary", src1, (src0,)
        elif word & SOPC_MASK == SOPC_ENCODING and sopc_op in SOPC_32:
            kind, op, selectors = "compare", sopc_op, (src0, src1)
            dst = 0
        elif word & SOP2_MASK == SOP2_ENCODING and sop2_op in BINARY_OPS:
            kind, op, selectors = "binary", sop2_op, (src0, src1)
        else:
            raise ScalarProgramError(f"unsupported scalar word {word:#010x}")
        if dst >= SGPR_COUNT:
            raise ScalarProgramError("unsupported scalar destination")
        if any(not (src < SGPR_COUNT or 128 <= src <= 208 or src == LITERAL)
               for src in selectors):
            raise ScalarProgramError("unsupported scalar source")
        literal = 0
        if LITERAL in selectors:
            if selectors.count(LITERAL) > 1:
                raise ScalarProgramError("two literal sources are not supported")
            if index == len(words):
                raise ScalarProgramError("missing scalar literal")
            literal = words[index]
            index += 1
        instructions[pc] = (kind, op, dst, selectors, literal, index)
    else:
        raise ScalarProgramError("missing S_ENDPGM")
    for kind, _, dst, _, _, _ in instructions.values():
        if kind == "branch" and dst not in instructions:
            raise ScalarProgramError("branch target is not an instruction boundary")
    return instructions


def execute_scalar(code: bytes) -> int:
    """Execute a little-endian scalar program and return its final s0."""
    if len(code) % 4 or not 1 <= len(code) // 4 <= MAX_PROGRAM_WORDS:
        raise ScalarProgramError("invalid scalar program length")
    instructions = _decode(struct.unpack(f"<{len(code) // 4}I", code))
    registers = [0] * SGPR_COUNT
    index = 0
    scc = 0
    for _ in range(MAX_PROGRAM_STEPS):
        kind, op, dst, selectors, literal, index = instructions[index]
        if kind == "end":
            return registers[0]
        if kind == "branch":
            if op == S_BRANCH or (op == S_CBRANCH_SCC0 and not scc) or (
                    op == S_CBRANCH_SCC1 and scc):
                index = dst
            continue
        if kind == "scalar-immediate":
            registers[dst], scc = immediate_scalar(op, registers[dst], literal, scc)
            continue
        if kind.startswith("scalar64-"):
            scc = execute_scalar64(kind, op, dst, selectors, registers, literal, scc)
            continue
        operands = tuple(_source(src, registers, literal) for src in selectors)
        if kind == "move":
            registers[dst] = operands[0]
            continue
        if kind == "unary":
            registers[dst], scc = unary_scalar(op, operands[0], registers[dst], scc)
            continue
        a, b = operands
        if kind == "compare":
            scc = compare_scalar(op, a, b)
        else:
            registers[dst], scc = binary_scalar(op, a, b, scc)
    raise ScalarProgramError("scalar instruction budget exhausted")
