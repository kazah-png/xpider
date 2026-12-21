"""Straight-line RDNA 2 integer operations on one synthetic 32-lane wave.

Every lane is active. The synthetic ABI supplies the lane ID in v0 and
returns v0 on termination. Comparisons update the low 32 bits of VCC; the
subset does not model EXEC, memory or scheduling.
"""

import operator
import struct

from .rdna_scalar import LITERAL, MASK32, MAX_PROGRAM_WORDS, S_ENDPGM


WAVE_LANES = 32
VGPR_COUNT = 32
VGPR_SELECTOR_BASE = 256
VOP1_ENCODING = 0x7E000000
VOP1_MASK = 0xFE000000
VOPC_ENCODING = 0x7C000000
VOPC_MASK = 0xFE000000
V_CNDMASK_B32 = 1
V_MOV_B32 = 1
V_ADD_NC_U32 = 37
COMPARE_U32 = {
    193: operator.lt,
    194: operator.eq,
    195: operator.le,
    196: operator.gt,
    197: operator.ne,
    198: operator.ge,
}


class WaveProgramError(ValueError):
    """The program falls outside the supported vector subset."""


def execute_wave32(code: bytes) -> tuple[int, ...]:
    """Return all v0 lanes after a successfully terminated program."""
    if len(code) % 4 or not 1 <= len(code) // 4 <= MAX_PROGRAM_WORDS:
        raise WaveProgramError("invalid wave program length")
    words = struct.unpack(f"<{len(code) // 4}I", code)
    registers = [tuple(range(WAVE_LANES))] + [(0,) * WAVE_LANES] * (VGPR_COUNT - 1)
    index = 0
    vcc = 0

    def source(selector: int) -> tuple[int, ...]:
        nonlocal index
        if VGPR_SELECTOR_BASE <= selector < VGPR_SELECTOR_BASE + VGPR_COUNT:
            return registers[selector - VGPR_SELECTOR_BASE]
        if 128 <= selector <= 192:
            value = selector - 128
        elif 193 <= selector <= 208:
            value = (192 - selector) & MASK32
        elif selector == LITERAL and index < len(words):
            value = words[index]
            index += 1
        else:
            raise WaveProgramError("unsupported vector source or missing literal")
        return (value,) * WAVE_LANES

    while index < len(words):
        word = words[index]
        index += 1
        if word == S_ENDPGM:
            if index != len(words):
                raise WaveProgramError("unexpected data after S_ENDPGM")
            return registers[0]
        op, src0 = (word >> 17) & 0xFF, word & 0x1FF
        src1 = (word >> 9) & 0xFF
        if word & VOPC_MASK == VOPC_ENCODING and op in COMPARE_U32 and src1 < VGPR_COUNT:
            predicate = COMPARE_U32[op]
            vcc = sum(1 << lane for lane, (a, b) in
                      enumerate(zip(source(src0), registers[src1])) if predicate(a, b))
            continue
        dest = op
        if dest < VGPR_COUNT:
            if word & VOP1_MASK == VOP1_ENCODING and src1 == V_MOV_B32:
                registers[dest] = source(src0)
                continue
            vop2 = word >> 25
            if vop2 in (V_ADD_NC_U32, V_CNDMASK_B32) and src1 < VGPR_COUNT:
                left, right = source(src0), registers[src1]
                if vop2 == V_ADD_NC_U32:
                    registers[dest] = tuple((a + b) & MASK32 for a, b in zip(left, right))
                else:
                    registers[dest] = tuple(b if vcc & (1 << lane) else a
                                            for lane, (a, b) in enumerate(zip(left, right)))
                continue
        raise WaveProgramError(f"unsupported vector word {word:#010x}")
    raise WaveProgramError("missing S_ENDPGM")
