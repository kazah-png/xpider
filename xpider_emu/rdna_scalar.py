"""A bounded interpreter for a few public RDNA 2 scalar encodings.

This is not a GPU wavefront or shader loader. Each call starts with zeroed
registers and carries, has no memory or branch instructions, and returns s0
only after a terminal S_ENDPGM.
"""

import struct


MAX_PROGRAM_WORDS = 64
SGPR_COUNT = 32
MASK32 = (1 << 32) - 1
S_ENDPGM = 0xBF810000
SOP1_MASK = 0xFF800000
SOP1_ENCODING = 0xBE800000
SOP2_MASK = 0xC0000000
SOP2_ENCODING = 0x80000000
S_MOV_B32 = 3
S_ADD_U32 = 0
S_ADDC_U32 = 4
LITERAL = 255


class ScalarProgramError(ValueError):
    """The program falls outside the supported scalar subset."""


def execute_scalar(code: bytes) -> int:
    """Execute a little-endian scalar program and return its final s0."""
    if len(code) % 4 or not 1 <= len(code) // 4 <= MAX_PROGRAM_WORDS:
        raise ScalarProgramError("invalid scalar program length")
    words = struct.unpack(f"<{len(code) // 4}I", code)
    registers = [0] * SGPR_COUNT
    index = 0
    carry = 0

    def source(selector: int) -> int:
        nonlocal index
        if selector < SGPR_COUNT:
            return registers[selector]
        if 128 <= selector <= 192:
            return selector - 128
        if 193 <= selector <= 208:
            return (192 - selector) & MASK32
        if selector == LITERAL:
            if index == len(words):
                raise ScalarProgramError("missing scalar literal")
            literal = words[index]
            index += 1
            return literal
        raise ScalarProgramError("unsupported scalar source")

    while index < len(words):
        word = words[index]
        index += 1
        if word == S_ENDPGM:
            if index != len(words):
                raise ScalarProgramError("unexpected data after S_ENDPGM")
            return registers[0]
        if word & SOP1_MASK == SOP1_ENCODING and (word >> 8) & 0xFF == S_MOV_B32:
            dst = (word >> 16) & 0x7F
            if dst >= SGPR_COUNT:
                raise ScalarProgramError("unsupported scalar destination")
            registers[dst] = source(word & 0xFF)
            continue
        if word & SOP2_MASK == SOP2_ENCODING:
            op = (word >> 23) & 0x7F
            dst = (word >> 16) & 0x7F
            if op in (S_ADD_U32, S_ADDC_U32) and dst < SGPR_COUNT:
                src0, src1 = word & 0xFF, (word >> 8) & 0xFF
                if src0 == src1 == LITERAL:
                    raise ScalarProgramError("two literal sources are not supported")
                total = source(src0) + source(src1) + (carry if op == S_ADDC_U32 else 0)
                registers[dst] = total & MASK32
                carry = total >> 32
                continue
        raise ScalarProgramError(f"unsupported scalar word {word:#010x}")
    raise ScalarProgramError("missing S_ENDPGM")
