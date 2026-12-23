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
S_LSHL_B32 = 30
S_LSHR_B32 = 32
S_ASHR_I32 = 34
S_MUL_I32 = 38
S_ABSDIFF_I32 = 44
# SOPC 0..5 compare signed values; 6..11 repeat the predicates unsigned.
COMPARE = (operator.eq, operator.ne, operator.gt, operator.ge,
           operator.lt, operator.le)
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
                        S_MUL_I32, S_ABSDIFF_I32, *EXTREMA, *BITWISE))


def compare_scalar(op: int, a: int, b: int) -> int:
    """Return SCC for a decoded signed or unsigned SOPC comparison."""
    if op < len(COMPARE):
        a, b = _signed32(a), _signed32(b)
    return int(COMPARE[op % len(COMPARE)](a, b))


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
        if word & SOP1_MASK == SOP1_ENCODING and src1 == S_MOV_B32:
            kind, op, selectors = "move", S_MOV_B32, (src0,)
        elif word & SOPC_MASK == SOPC_ENCODING and sopc_op < 2 * len(COMPARE):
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
        operands = tuple(_source(src, registers, literal) for src in selectors)
        if kind == "move":
            registers[dst] = operands[0]
            continue
        a, b = operands
        if kind == "compare":
            scc = compare_scalar(op, a, b)
        else:
            registers[dst], scc = binary_scalar(op, a, b, scc)
    raise ScalarProgramError("scalar instruction budget exhausted")
