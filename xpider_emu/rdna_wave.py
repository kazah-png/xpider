"""Straight-line RDNA 2 integer operations on one synthetic 32-lane wave.

Every lane starts active. The synthetic ABI supplies the lane ID in v0 and
returns v0 on termination. EXEC controls vector writes independently of VCC;
the subset does not model memory or hardware scheduling.
"""

import operator
import struct

from .rdna_scalar import (LITERAL, MASK32, MAX_PROGRAM_WORDS, S_ENDPGM, SGPR_COUNT,
                          SOP1_ENCODING, SOP1_MASK, S_MOV_B32)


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
CMPX_OPCODE_OFFSET = 16
VCC_LO = 106
EXEC_LO = 126
S_AND_SAVEEXEC_B32 = 60
S_XOR_SAVEEXEC_B32 = 62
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
    scalar_registers = [0] * SGPR_COUNT
    index = 0
    vcc = 0
    exec_mask = MASK32

    def immediate(selector: int) -> int:
        nonlocal index
        if 128 <= selector <= 192:
            return selector - 128
        if 193 <= selector <= 208:
            return (192 - selector) & MASK32
        if selector == LITERAL and index < len(words):
            value = words[index]
            index += 1
            return value
        raise WaveProgramError("unsupported wave source or missing literal")

    def scalar_source(selector: int) -> int:
        if selector < SGPR_COUNT:
            return scalar_registers[selector]
        if selector == EXEC_LO:
            return exec_mask
        if selector == VCC_LO:
            return vcc
        return immediate(selector)

    def source(selector: int) -> tuple[int, ...]:
        if VGPR_SELECTOR_BASE <= selector < VGPR_SELECTOR_BASE + VGPR_COUNT:
            return registers[selector - VGPR_SELECTOR_BASE]
        return (immediate(selector),) * WAVE_LANES

    def write(dest: int, values: tuple[int, ...]) -> None:
        registers[dest] = tuple(new if exec_mask & (1 << lane) else old
                                for lane, (old, new) in enumerate(zip(registers[dest], values)))

    while index < len(words):
        word = words[index]
        index += 1
        if word == S_ENDPGM:
            if index != len(words):
                raise WaveProgramError("unexpected data after S_ENDPGM")
            return registers[0]
        if word & SOP1_MASK == SOP1_ENCODING:
            op = (word >> 8) & 0xFF
            dest = (word >> 16) & 0x7F
            if op == S_MOV_B32 and (dest < SGPR_COUNT or dest == EXEC_LO):
                value = scalar_source(word & 0xFF)
                if dest == EXEC_LO:
                    exec_mask = value
                else:
                    scalar_registers[dest] = value
                continue
            if op in (S_AND_SAVEEXEC_B32, S_XOR_SAVEEXEC_B32) and dest < SGPR_COUNT:
                value = scalar_source(word & 0xFF)  # Read before saving, even if src == dest.
                scalar_registers[dest] = exec_mask
                exec_mask = (exec_mask & value) if op == S_AND_SAVEEXEC_B32 else (exec_mask ^ value)
                continue
        op, src0 = (word >> 17) & 0xFF, word & 0x1FF
        src1 = (word >> 9) & 0xFF
        if word & VOPC_MASK == VOPC_ENCODING and src1 < VGPR_COUNT:
            updates_exec = op - CMPX_OPCODE_OFFSET in COMPARE_U32
            predicate = COMPARE_U32.get(op - CMPX_OPCODE_OFFSET if updates_exec else op)
            if predicate is not None:
                mask = sum(1 << lane for lane, (a, b) in
                           enumerate(zip(source(src0), registers[src1]))
                           if exec_mask & (1 << lane) and predicate(a, b))
                if updates_exec:
                    exec_mask = mask
                else:
                    vcc = mask
                continue
        dest = op
        if dest < VGPR_COUNT:
            if word & VOP1_MASK == VOP1_ENCODING and src1 == V_MOV_B32:
                write(dest, source(src0))
                continue
            vop2 = word >> 25
            if vop2 in (V_ADD_NC_U32, V_CNDMASK_B32) and src1 < VGPR_COUNT:
                left, right = source(src0), registers[src1]
                if vop2 == V_ADD_NC_U32:
                    write(dest, tuple((a + b) & MASK32 for a, b in zip(left, right)))
                else:
                    write(dest, tuple(b if vcc & (1 << lane) else a
                                      for lane, (a, b) in enumerate(zip(left, right))))
                continue
        raise WaveProgramError(f"unsupported vector word {word:#010x}")
    raise WaveProgramError("missing S_ENDPGM")
