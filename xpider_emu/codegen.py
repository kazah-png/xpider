"""Compile blocks of guest operations into host machine code.

The emitter in ``native/xpider_emit.c`` turns a flat list of operations over
the guest register file and address space into host code. This module is its
Python face: it validates the operations, keeps a cache so a block is compiled
once, and runs it against a :class:`~xpider_emu.native.NativeCore`.

An operation is a five-tuple ``(code, destination, source, immediate,
address)``. The codes are the constants below; ``operation()`` builds a tuple
and masks the immediate, and ``load()``, ``store()`` and ``lea()`` fill in the
address word. Anything the emitter does not cover is refused here, so a caller
can fall back to the interpreter instead of finding the gap at run time.

    >>> block = compile_block([operation(MOV_IMM, dst=0, immediate=40),
    ...                        operation(ADD_IMM, dst=0, immediate=2),
    ...                        store(0, base="rsp", displacement=8)])
    >>> block.run(core)          # rax is 42, and it reached the stack
    3

The block keeps the guest's five flags across the call, and the number it
returns is the operations it retired. A block that faults on a memory access
stops there, returns the count of the ones before it, and leaves the fault in
the core, which is what the interpreter does.
"""

import ctypes

from .native import load_library

# Operation codes, matching native/xpider_emit.c.
MOV_IMM = 1
MOV_REG = 2
ADD_IMM = 3
ADD_REG = 4
SUB_IMM = 5
SUB_REG = 6
AND_IMM = 7
AND_REG = 8
OR_IMM = 9
OR_REG = 10
XOR_IMM = 11
XOR_REG = 12
CMP_IMM = 13
CMP_REG = 14
SHL_IMM = 15
SHR_IMM = 16
SAR_IMM = 17
INC = 18
DEC = 19
NOT = 20
LOAD = 21
STORE = 22
LEA = 23
NOP = 24
TEST_REG = 25
STORE_IMM = 26
JCC = 27
JMP = 28
IMUL_REG = 29
IMUL_IMM = 30
LOAD_EXTEND = 31
EXTEND_REG = 32
GROUP3 = 33
ALU_MEM = 34
BSWAP = 35
CMP_MEM_IMM = 36
CMOV_REG = 37
SET_REG = 38
TEST_MEM_IMM = 39
TEST_IMM = 40
CALL_REL = 41
RET_NEAR = 42
ADD_MEM_IMM = 43
INCDEC_MEM = 44
XMM_MOVE_REG = 45
XMM_LOAD = 46
XMM_STORE = 47
XMM_ALU_REG = 48
XMM_ALU_MEM = 49
XMM_SHIFT = 50
XMM_SHUFFLE_REG = 51
XMM_SHUFFLE_MEM = 52
XMM_PACK_REG = 53
XMM_PACK_MEM = 54
XMM_UNPACK_REG = 55
XMM_UNPACK_MEM = 56
XMM_INSERT_WORD_REG = 57
XMM_INSERT_WORD_MEM = 58
XMM_EXTRACT_WORD = 59
XMM_BYTE_MASK = 60
XMM_DWORD_MASK = 61
XMM_QWORD_MASK = 62
XMM_FP_SHUFFLE_REG = 63
XMM_FP_SHUFFLE_MEM = 64
XMM_HALF_REG = 65
XMM_HALF_LOAD = 66
XMM_HALF_STORE = 67
XMM_DUP_REG = 68
XMM_DUP_MEM = 69
XMM_PTEST_REG = 70
XMM_PTEST_MEM = 71
XMM_BLEND_REG = 72
XMM_BLEND_MEM = 73
XMM_ALIGNR_REG = 74
XMM_ALIGNR_MEM = 75
XMM_BLEND_IMMEDIATE_KINDS = {0x0C: 0, 0x0D: 1, 0x0E: 2}
XMM_BLEND_VARIABLE_KINDS = {0x10: 3, 0x14: 4, 0x15: 5}
XMM_UNPACK_KINDS = {0x60: 0, 0x61: 1, 0x62: 2, 0x6C: 3,
                    0x68: 4, 0x69: 5, 0x6A: 6, 0x6D: 7}
XMM_PACK_KINDS = {0x63: 0, 0x67: 1, 0x6B: 2}
XMM_OPERATIONS = (XMM_MOVE_REG, XMM_LOAD, XMM_STORE, XMM_ALU_REG, XMM_ALU_MEM,
                  XMM_SHIFT, XMM_SHUFFLE_REG, XMM_SHUFFLE_MEM, XMM_PACK_REG, XMM_PACK_MEM,
                  XMM_UNPACK_REG, XMM_UNPACK_MEM, XMM_INSERT_WORD_REG, XMM_INSERT_WORD_MEM,
                  XMM_EXTRACT_WORD, XMM_BYTE_MASK, XMM_DWORD_MASK, XMM_QWORD_MASK,
                  XMM_FP_SHUFFLE_REG, XMM_FP_SHUFFLE_MEM,
                  XMM_HALF_REG, XMM_HALF_LOAD, XMM_HALF_STORE, XMM_DUP_REG, XMM_DUP_MEM,
                  XMM_PTEST_REG, XMM_PTEST_MEM, XMM_BLEND_REG, XMM_BLEND_MEM,
                  XMM_ALIGNR_REG, XMM_ALIGNR_MEM)
XMM_SHUFFLE_KINDS = {0x66: 0, 0xF3: 1, 0xF2: 2}
XMM_SHIFT_KINDS = {
    (0x71, 2): 0, (0x71, 4): 1, (0x71, 6): 2,
    (0x72, 2): 3, (0x72, 4): 4, (0x72, 6): 5,
    (0x73, 2): 6, (0x73, 6): 7, (0x73, 3): 8, (0x73, 7): 9,
}
(XMM_XOR, XMM_ADD32, XMM_EQ32, XMM_AND, XMM_ANDN, XMM_OR,
 XMM_SUB32, XMM_ADD64, XMM_SUB64, XMM_ADD8, XMM_ADD16,
 XMM_SUB8, XMM_SUB16, XMM_EQ8, XMM_EQ16) = range(15)
XMM_GT8, XMM_GT16, XMM_GT32 = range(32, 35)
XMM_MINUB, XMM_MAXUB, XMM_MINSW, XMM_MAXSW = range(35, 39)
XMM_AVG8, XMM_AVG16 = 39, 40
XMM_MULLO16, XMM_MULHI_U16, XMM_MULHI_S16 = 41, 42, 43
XMM_MULUDQ, XMM_MADDWD, XMM_SADBW = 44, 45, 46
XMM_SAT_KINDS = {0xEC: 64, 0xED: 65, 0xDC: 66, 0xDD: 67,
                 0xE8: 68, 0xE9: 69, 0xD8: 70, 0xD9: 71}
XMM_COUNT_SHIFT_KINDS = {0xD1: 72, 0xE1: 73, 0xF1: 74,
                         0xD2: 75, 0xE2: 76, 0xF2: 77,
                         0xD3: 78, 0xF3: 79}
XMM_HORIZONTAL_KINDS = {0x01: 96, 0x02: 97, 0x03: 98,
                        0x05: 99, 0x06: 100, 0x07: 101}
XMM_PMADDUBSW = 102
XMM_PSHUFB = 103
XMM_ABS_KINDS = {0x1C: 104, 0x1D: 105, 0x1E: 106}
XMM_SIGN_ROUND_KINDS = {0x08: 107, 0x09: 108, 0x0A: 109, 0x0B: 110}
XMM_SSSE3_KINDS = {**XMM_HORIZONTAL_KINDS, **XMM_ABS_KINDS, **XMM_SIGN_ROUND_KINDS,
                   0x00: XMM_PSHUFB, 0x04: XMM_PMADDUBSW}
# Leave the old reserved kind 128 and the memory flag at bit 4 untouched.
XMM_SSE41_KINDS = {opcode: 129 + opcode - 0x38 for opcode in range(0x38, 0x41)}
# PCMPGTQ is SSE4.2; keep its shared map38 operation distinct.
XMM_SSE41_KINDS.update({0x28: 138, 0x29: 139, 0x37: 140, 0x2B: 141})
# 160..171 leave the memory-mode bit (4) and reserved 142..159 clear.
XMM_WIDEN_KINDS = {base + i: 160 + group * 6 + i
                   for group, base in enumerate((0x20, 0x30)) for i in range(6)}
XMM_MINPOSUW = 175
XMM_MAP38_KINDS = {**XMM_SSSE3_KINDS, **XMM_SSE41_KINDS, **XMM_WIDEN_KINDS,
                   0x41: XMM_MINPOSUW}
XMM_CVTPD2PS, XMM_CVTPS2PD = 173, 174

# The source width of a widening load, as it travels in the address word.
WIDTH_BITS = {8: 0, 16: 1, 32: 2, 64: 3}
ADDRESS_WIDTH_SHIFT = 10
ADDRESS_SIGN = 0x1000
ADDRESS_BYTE = 0x2000
ADDRESS_ALIGNED = 0x4000
ADDRESS_KIND_SHIFT = 16

CONDITIONS = {"o": 0, "no": 1, "b": 2, "ae": 3, "e": 4, "ne": 5, "be": 6,
              "a": 7, "s": 8, "ns": 9, "p": 10, "np": 11, "l": 12, "ge": 13,
              "le": 14, "g": 15}
"""The guest's condition codes. They mean the same thing to the host, because a
block keeps the guest's flags in the flags register, in the guest's positions."""

WIDTH_32 = 0x100
"""Bit 8 of an operation code: a 32-bit operand size, as the guest's own
truncation rule. A 32-bit result zeroes the upper half of the register."""

REGISTERS = ("rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
             "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15")

SCALES = {1: 0, 2: 1, 4: 2, 8: 3}
"""A scale is stored as the shift it stands for."""
ADDRESS_SCALE_SHIFT = 4
NO_INDEX = 0x100
NO_BASE = 0x200

REJECTIONS = {
    -1: "the platform could not allocate executable memory",
    -2: "the emitter does not cover this operation",
    -3: "the emitted code did not fit the block",
}

MASK64 = 0xFFFFFFFFFFFFFFFF


class CodegenUnavailable(RuntimeError):
    """The core is missing, or the platform cannot run emitted code."""


class BlockRejected(ValueError):
    """The emitter refused the block; keep it on the interpreter."""


def _bind(library) -> bool:
    """Teach one loaded library the block entry points, once."""
    if getattr(library, "blocks_bound", False):
        return True
    try:
        library.xpider_block_create.restype = ctypes.c_void_p
        library.xpider_block_create.argtypes = []
        library.xpider_block_destroy.restype = None
        library.xpider_block_destroy.argtypes = [ctypes.c_void_p]
        library.xpider_block_compile.restype = ctypes.c_long
        library.xpider_block_compile.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        library.xpider_block_run.restype = ctypes.c_long
        library.xpider_block_run.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        library.xpider_block_code_size.restype = ctypes.c_size_t
        library.xpider_block_code_size.argtypes = [ctypes.c_void_p]
        library.xpider_block_instructions.restype = ctypes.c_long
        library.xpider_block_instructions.argtypes = [ctypes.c_void_p]
        library.xpider_take_code_written.restype = ctypes.c_int
        library.xpider_take_code_written.argtypes = [ctypes.c_void_p]
        library.xpider_block_set_span.restype = None
        library.xpider_block_set_span.argtypes = [ctypes.c_void_p,
                                                   ctypes.c_uint64,
                                                   ctypes.c_size_t]
        library.xpider_dispatch_create.restype = ctypes.c_void_p
        library.xpider_dispatch_create.argtypes = []
        library.xpider_dispatch_destroy.restype = None
        library.xpider_dispatch_destroy.argtypes = [ctypes.c_void_p]
        library.xpider_dispatch_reset.restype = None
        library.xpider_dispatch_reset.argtypes = [ctypes.c_void_p]
        library.xpider_dispatch_count.restype = ctypes.c_size_t
        library.xpider_dispatch_count.argtypes = [ctypes.c_void_p]
        library.xpider_dispatch_insert.restype = ctypes.c_int
        library.xpider_dispatch_insert.argtypes = [ctypes.c_void_p,
                                                   ctypes.c_uint64,
                                                   ctypes.c_void_p]
        library.xpider_run_blocks.restype = ctypes.c_long
        library.xpider_run_blocks.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                               ctypes.c_long,
                                               ctypes.POINTER(ctypes.c_uint64),
                                               ctypes.POINTER(ctypes.c_long)]
    except AttributeError:
        return False
    library.blocks_bound = True
    return True


def available(library=None) -> bool:
    """True when blocks can be compiled and run on this platform."""
    library = library or load_library()
    if library is None or not _bind(library):
        return False
    return int(library.xpider_codegen_selfcheck()) == 1


def _library(library=None):
    library = library or load_library()
    if library is None:
        raise CodegenUnavailable("the native core is not built")
    if not _bind(library) or int(library.xpider_codegen_selfcheck()) != 1:
        raise CodegenUnavailable("this platform cannot run emitted code")
    return library


def register(name: str) -> int:
    """The index of a register inside the file the blocks operate on."""
    try:
        return REGISTERS.index(name)
    except ValueError:
        raise KeyError(name) from None


def _index(value) -> int:
    """Accept a register name or an index and return the index."""
    index = register(value) if isinstance(value, str) else int(value)
    if not 0 <= index < 16:
        raise ValueError("register indices run from 0 to 15")
    return index


def operation(code, dst=0, src=0, immediate=0, width=64):
    """Build one arithmetic or move operation, checking what the emitter reads."""
    if width not in (32, 64):
        raise ValueError("width must be 32 or 64")
    if width == 64:
        immediate &= MASK64
    else:
        immediate &= 0xFFFFFFFF
    return (code | (0 if width == 64 else WIDTH_32), _index(dst), _index(src),
            immediate, 0)


def memory_operation(code, register_index, base=None, index=None, scale=1,
                     displacement=0, width=64):
    """Build one memory operation.

    ``base`` and ``index`` take a register name or index, ``scale`` is 1, 2, 4
    or 8, and ``displacement`` is the signed offset. With no base the address
    is the displacement alone, sign-extended the way the guest does it.
    """
    if width not in (32, 64):
        raise ValueError("width must be 32 or 64")
    if scale not in SCALES:
        raise ValueError("scale must be 1, 2, 4 or 8")
    if base is not None and not -2 ** 31 <= displacement < 2 ** 31:
        raise ValueError("a displacement with a base register is 32 bits")
    if base is None and not -2 ** 63 <= displacement < 2 ** 63:
        raise ValueError("an absolute address is a signed 64-bit value")
    address = 0
    if base is None:
        address |= NO_BASE
    if index is None:
        address |= NO_INDEX
    else:
        address |= _index(index) | (SCALES[scale] << ADDRESS_SCALE_SHIFT)
    if code & 0xFF in (STORE_IMM, CMP_MEM_IMM, TEST_MEM_IMM, ADD_MEM_IMM, INCDEC_MEM):
        # The destination word carries a value or a group digit, not a register.
        destination = register_index & MASK64
    else:
        destination = _index(register_index)
    return (code | (0 if width == 64 else WIDTH_32), destination,
            0 if base is None else _index(base), displacement & MASK64, address)


def xmm_memory(register, store=False, aligned=False, **address):
    """Move all 128 bits of an XMM register to or from guest memory."""
    plain = memory_operation(XMM_STORE if store else XMM_LOAD, register, **address)
    return (*plain[:4], plain[4] | (ADDRESS_ALIGNED if aligned else 0))


def xmm_half_move(reg, *, high=False, src=None, store=False, **address):
    """Move a qword to/from memory, or from the opposite register half."""
    if type(high) is not bool or type(store) is not bool:
        raise ValueError("half move requires boolean high/store selectors")
    if src is not None:
        if store or address:
            raise ValueError("register half move cannot store to memory")
        plain = operation(XMM_HALF_REG, reg, src)
    else:
        plain = memory_operation(XMM_HALF_STORE if store else XMM_HALF_LOAD,
                                 reg, **address)
    return (*plain[:4], plain[4] | (int(high) << ADDRESS_KIND_SHIFT))


def xmm_duplicate(kind, dst, src=None, **address):
    """Duplicate even/odd dwords (0/1) or the low qword (2)."""
    if type(kind) is not int or kind not in (0, 1, 2):
        raise ValueError("unknown packed duplication")
    if src is None:
        plain = memory_operation(XMM_DUP_MEM, dst, **address)
    else:
        if address:
            raise ValueError("register duplication has no memory address")
        plain = operation(XMM_DUP_REG, dst, src)
    return (*plain[:4], plain[4] | (kind << ADDRESS_KIND_SHIFT))


def xmm_ptest(dst, src=None, **address):
    """Read two vectors, with a legacy aligned memory form, and set flags."""
    if src is None:
        return memory_operation(XMM_PTEST_MEM, dst, **address)
    return operation(XMM_PTEST_REG, dst, src)


def xmm_alu(kind, dst, src=None, **address):
    """Apply a bitwise, packed integer or precision conversion to XMM operands."""
    if (type(kind) is not int
            or not (0 <= kind <= XMM_EQ16 or XMM_GT8 <= kind <= XMM_SADBW
                    or kind in XMM_SAT_KINDS.values()
                    or kind in XMM_COUNT_SHIFT_KINDS.values()
                    or kind in XMM_MAP38_KINDS.values()
                    or kind in (XMM_CVTPD2PS, XMM_CVTPS2PD))):
        raise ValueError("unknown packed XMM operation")
    if src is None:
        plain = memory_operation(XMM_ALU_MEM, dst, **address)
    else:
        plain = operation(XMM_ALU_REG, dst, src)
    return (*plain[:4], plain[4] | (kind << ADDRESS_KIND_SHIFT))


def xmm_shift(kind, dst, count):
    """Emit one SSE2 immediate shift (the count saturates, never masks)."""
    if type(kind) is not int or kind not in XMM_SHIFT_KINDS.values():
        raise ValueError("unknown packed XMM shift")
    if type(count) is not int or not 0 <= count <= 255:
        raise ValueError("packed XMM shift requires an imm8")
    plain = operation(XMM_SHIFT, dst, immediate=count)
    return (*plain[:4], kind)


def xmm_shuffle(kind, dst, count, src=None, **address):
    """Shuffle dwords or one qword of words from a complete XMM source."""
    if type(kind) is not int or kind not in XMM_SHUFFLE_KINDS.values():
        raise ValueError("unknown packed XMM shuffle")
    if type(count) is not int or not 0 <= count <= 255:
        raise ValueError("packed XMM shuffle requires an imm8")
    if src is None:
        plain = memory_operation(XMM_SHUFFLE_MEM, dst, **address)
    else:
        plain = operation(XMM_SHUFFLE_REG, dst, src)
    return (*plain[:4], plain[4] | (((kind << 8) | count) << ADDRESS_KIND_SHIFT))


def xmm_fp_shuffle(bits, dst, count, src=None, **address):
    """Select low lanes from the old destination, high lanes from source."""
    if type(bits) is not int or bits not in (32, 64):
        raise ValueError("packed FP shuffle requires 32- or 64-bit lanes")
    if type(count) is not int or not 0 <= count <= 255:
        raise ValueError("packed FP shuffle requires an imm8")
    if src is None:
        plain = memory_operation(XMM_FP_SHUFFLE_MEM, dst, **address)
    else:
        plain = operation(XMM_FP_SHUFFLE_REG, dst, src)
    mode = count | (0x100 if bits == 64 else 0)
    return (*plain[:4], plain[4] | (mode << ADDRESS_KIND_SHIFT))


def xmm_alignr(dst, count, src=None, **address):
    """Shift the old destination:source concatenation by imm8 bytes."""
    if type(count) is not int or not 0 <= count <= 255:
        raise ValueError("packed XMM byte alignment requires an imm8")
    if src is None:
        plain = memory_operation(XMM_ALIGNR_MEM, dst, **address)
    else:
        plain = operation(XMM_ALIGNR_REG, dst, src)
    return (*plain[:4], plain[4] | (count << ADDRESS_KIND_SHIFT))


def xmm_blend(kind, dst, count=0, src=None, **address):
    """Select complete lanes by imm8 or the corresponding XMM0 sign bit."""
    if type(kind) is not int or not 0 <= kind <= 5:
        raise ValueError("unknown packed XMM blend")
    if type(count) is not int or not 0 <= count <= 255 or (kind >= 3 and count):
        raise ValueError("invalid packed XMM blend control")
    if src is None:
        plain = memory_operation(XMM_BLEND_MEM, dst, **address)
    else:
        plain = operation(XMM_BLEND_REG, dst, src)
    return (*plain[:4], plain[4] | (((kind << 8) | count) << ADDRESS_KIND_SHIFT))


def xmm_pack(kind, dst, src=None, **address):
    """Saturate signed words/dwords into a pair of narrow halves."""
    if type(kind) is not int or kind not in XMM_PACK_KINDS.values():
        raise ValueError("unknown packed XMM narrowing operation")
    if src is None:
        plain = memory_operation(XMM_PACK_MEM, dst, **address)
    else:
        plain = operation(XMM_PACK_REG, dst, src)
    return (*plain[:4], plain[4] | (kind << ADDRESS_KIND_SHIFT))


def xmm_unpack(kind, dst, src=None, **address):
    """Interleave matching low or high halves of two XMM sources."""
    if type(kind) is not int or kind not in XMM_UNPACK_KINDS.values():
        raise ValueError("unknown packed XMM interleave operation")
    if src is None:
        plain = memory_operation(XMM_UNPACK_MEM, dst, **address)
    else:
        plain = operation(XMM_UNPACK_REG, dst, src)
    return (*plain[:4], plain[4] | (kind << ADDRESS_KIND_SHIFT))


def xmm_insert_word(dst, control, src=None, **address):
    """Insert a GPR low word or checked m16 into an XMM lane."""
    if type(control) is not int or not 0 <= control <= 255:
        raise ValueError("word insertion requires an imm8")
    if src is None:
        plain = memory_operation(XMM_INSERT_WORD_MEM, dst, **address)
    else:
        plain = operation(XMM_INSERT_WORD_REG, dst, src)
    return (*plain[:4], plain[4] | (control << ADDRESS_KIND_SHIFT))


def xmm_extract_word(dst, src, control):
    """Extract one XMM word lane into a zero-extended GPR."""
    if type(control) is not int or not 0 <= control <= 255:
        raise ValueError("word extraction requires an imm8")
    plain = operation(XMM_EXTRACT_WORD, dst, src)
    return (*plain[:4], control << ADDRESS_KIND_SHIFT)


def xmm_byte_mask(dst, src):
    """Collect all sixteen XMM byte sign bits into a zero-extended GPR."""
    return operation(XMM_BYTE_MASK, dst, src)


def xmm_sign_mask(bits, dst, src):
    """Collect packed dword or qword sign bits into a zero-extended GPR."""
    if type(bits) is not int or bits not in (32, 64):
        raise ValueError("unknown packed XMM sign mask width")
    return operation(XMM_DWORD_MASK if bits == 32 else XMM_QWORD_MASK, dst, src)


def add_memory_immediate(immediate, width=64, **address):
    """Add an immediate to a memory value and write back the sum."""
    return memory_operation(ADD_MEM_IMM, immediate, width=width, **address)


def incdec_memory(decrement, width=64, **address):
    """Increment or decrement guest memory without changing carry."""
    return memory_operation(INCDEC_MEM, int(bool(decrement)), width=width, **address)


def compare_memory_immediate(immediate, width=64, **address):
    """Compare a memory value with an immediate without writing either."""
    return memory_operation(CMP_MEM_IMM, immediate, width=width, **address)


def test_memory_immediate(immediate, width=64, **address):
    """Test a memory value against an immediate without writing either."""
    return memory_operation(TEST_MEM_IMM, immediate, width=width, **address)


def load(dst, **address):
    """``dst`` takes the value at the address."""
    return memory_operation(LOAD, dst, **address)


def store(value, width=64, **address):
    """The value of ``value`` goes to the address.

    A width of 8 writes one byte, which is the only store whose size the
    operand-size bit cannot say.
    """
    if width == 8:
        plain = memory_operation(STORE, value, **address)
        return (plain[0], plain[1], plain[2], plain[3],
                plain[4] | ADDRESS_BYTE)
    return memory_operation(STORE | (0 if width == 64 else WIDTH_32),
                            value, **address)


def lea(dst, **address):
    """``dst`` takes the address itself, without touching memory."""
    return memory_operation(LEA, dst, **address)


def multiply(dst, src=None, immediate=None, width=64):
    """``dst`` becomes ``src * immediate``, or ``dst * src``.

    The guest has three forms and they all write the product to the register in
    the ModRM field, which is ``dst`` here; ``src`` is the register operand and
    defaults to ``dst`` when the second operand is an immediate.
    """
    if src is None and immediate is None:
        raise ValueError("a multiply needs a second operand")
    if immediate is not None:
        masked = immediate & MASK64 if width == 64 else immediate & 0xFFFFFFFF
        first = _index(dst) if src is None else _index(src)
        return (IMUL_IMM | (0 if width == 64 else WIDTH_32), _index(dst),
                first, masked, 0)
    return (IMUL_REG | (0 if width == 64 else WIDTH_32), _index(dst),
            _index(src), 0, 0)


ALU_KINDS = {ADD_REG: 0, OR_REG: 1, AND_REG: 2, SUB_REG: 3, XOR_REG: 4,
             CMP_REG: 5, TEST_REG: 6}
"""The kind digit the memory form carries, one per arithmetic operation."""


def alu_memory(code, dst, width=64, **address):
    """``dst`` is combined with the value at the address, and the kind of the
    combination is the operation ``code`` (ADD_REG, SUB_REG and so on)."""
    if code not in ALU_KINDS:
        raise ValueError("the memory form takes an arithmetic operation")
    if width not in (32, 64):
        raise ValueError("width must be 32 or 64")
    plain = memory_operation(ALU_MEM, dst, **address)
    word = plain[4] | (ALU_KINDS[code] << ADDRESS_KIND_SHIFT)
    return (plain[0] | (0 if width == 64 else WIDTH_32), plain[1], plain[2],
            plain[3], word)


def compare_memory_register(register, width=64, **address):
    """Compare memory minus a register without writing either operand."""
    plain = memory_operation(ALU_MEM, register, width=width, **address)
    return (*plain[:4], plain[4] | (7 << ADDRESS_KIND_SHIFT))


def group3(extension, operand, width=64):
    """The one-operand forms: 4 is mul, 5 is imul, 6 is div, 7 is idiv.

    They read and write the accumulator pair, so only the operand is named; the
    core does the work, because it is the same work the interpreter does.
    """
    if extension not in (4, 5, 6, 7):
        raise ValueError("the one-operand forms are 4, 5, 6 and 7")
    if width not in (32, 64):
        raise ValueError("width must be 32 or 64")
    return (GROUP3 | (0 if width == 64 else WIDTH_32), extension,
            _index(operand), 0, 0)


def widen(dst, src, source_width=8, signed=False, width=64):
    """``dst`` takes ``src`` widened from ``source_width``.

    ``width`` is the destination the guest names: a 32-bit destination is
    zeroed above it, which matters only for the signed forms.
    """
    if source_width not in (8, 16, 32):
        raise ValueError("a widening source is 8, 16 or 32 bits")
    if width not in (32, 64):
        raise ValueError("width must be 32 or 64")
    flag = 0x100 if signed else 0
    return (EXTEND_REG | (0 if width == 64 else WIDTH_32), _index(dst),
            _index(src), source_width | flag, 0)


def load_widened(dst, source_width=8, signed=False, width=64, **address):
    """``dst`` takes the value at the address, widened."""
    if source_width not in (8, 16, 32):
        raise ValueError("a widening source is 8, 16 or 32 bits")
    if width not in (32, 64):
        raise ValueError("width must be 32 or 64")
    plain = memory_operation(LOAD_EXTEND | (0 if width == 64 else WIDTH_32),
                             dst, **address)
    word = plain[4] | (WIDTH_BITS[source_width] << ADDRESS_WIDTH_SHIFT)
    if signed:
        word |= ADDRESS_SIGN
    return (plain[0], plain[1], plain[2], plain[3], word)


def conditional_move(condition, dst, src, width=64):
    """Select a register value using one of the guest's 16 conditions."""
    if not 0 <= condition < 16:
        raise ValueError("a condition code runs from 0 to 15")
    return operation(CMOV_REG, dst, src, immediate=condition, width=width)


def set_condition(condition, dst, high_byte=False):
    """Write zero or one to the selected byte of a guest register."""
    if not 0 <= condition < 16:
        raise ValueError("a condition code runs from 0 to 15")
    dst = _index(dst)
    if high_byte and dst >= 4:
        raise ValueError("only the first four registers have high-byte forms")
    return operation(SET_REG, dst, immediate=condition | (16 if high_byte else 0))


def jump(target):
    """An unconditional branch; it has to be the block's last operation."""
    return (JMP, 0, 0, target & MASK64, 0)


def call_direct(target, return_address):
    """Push the next guest address and transfer to the direct call target."""
    return (CALL_REL, return_address & MASK64, 0, target & MASK64, 0)


def branch(condition, target, fall_through):
    """A conditional branch: ``target`` when the condition holds, else the
    address of the next instruction. ``condition`` is a name or a code."""
    if isinstance(condition, str):
        try:
            code = CONDITIONS[condition]
        except KeyError:
            raise KeyError(condition) from None
    else:
        code = int(condition)
    if not 0 <= code < 16:
        raise ValueError("a condition code runs from 0 to 15")
    return (JCC, code, fall_through & MASK64, target & MASK64, 0)


def store_immediate(value, width=32, **address):
    """A 32-bit immediate goes to the address, sign-extended when wide.

    The guest has no wider store-immediate form, so the value travels in the
    destination word of the operation and the emitter widens it the way the
    guest's own encoding does.
    """
    if width == 8:
        # The one-byte store form carries a byte, and the address word has to
        # say so: the operand size bits are taken by the address itself.
        if not 0 <= value <= 0xFF:
            raise ValueError("a byte store takes a byte")
        plain = memory_operation(STORE_IMM, value, **address)
        return (plain[0], plain[1], plain[2], plain[3],
                plain[4] | ADDRESS_BYTE)
    if width not in (32, 64):
        raise ValueError("a store is 8, 32 or 64 bits")
    if not -2 ** 31 <= value < 2 ** 31:
        raise ValueError("the immediate is a signed 32-bit field")
    return memory_operation(STORE_IMM | (0 if width == 64 else WIDTH_32),
                            value & MASK64, **address)


class EmittedBlock:
    """One compiled block, runnable against any core of the same library."""

    __slots__ = ("library", "_handle", "operations", "retired", "code_size",
                 "code_written", "stores")

    def __init__(self, library, operations) -> None:
        self.operations = tuple(operations)
        if not self.operations:
            raise BlockRejected("a block needs at least one operation")
        if not _bind(library):
            raise CodegenUnavailable("the core has no block entry points")
        flat = [word for item in self.operations for word in item]
        array = (ctypes.c_uint64 * len(flat))(*flat)
        self.library = library
        self._handle = library.xpider_block_create()
        if not self._handle:
            raise MemoryError("the core could not allocate a block")
        count = int(library.xpider_block_compile(
            self._handle, array, len(self.operations)))
        if count < 0:
            library.xpider_block_destroy(self._handle)
            self._handle = None
            raise BlockRejected(
                REJECTIONS.get(count, f"the emitter returned {count}"))
        self.retired = count
        self.code_size = int(library.xpider_block_code_size(self._handle))
        self.code_written = 0
        # Only a block that stores can write over code, so only that block has
        # to ask the core whether one of its stores landed there.
        self.stores = any(item[0] & 0xFF == STORE for item in self.operations)

    def run(self, core) -> int:
        """Run the block on ``core``; returns the operations retired.

        A store the block makes into an executable segment goes through the
        core rather than the inlined path, so the core can report it here: the
        cache is dropped, because the bytes those blocks were compiled from may
        no longer be there.
        """
        if self._handle is None:
            raise ValueError("this block has been closed")
        retired = int(self.library.xpider_block_run(core.handle, self._handle))
        if self.stores and self.library.xpider_take_code_written(core.handle):
            self.code_written += 1
            clear_cache()
        return retired

    @property
    def handle(self):
        return self._handle

    def set_span(self, start: int, length: int) -> None:
        """Where in the guest this block sits, for the dispatch loop."""
        if self._handle is None:
            raise ValueError("this block has been closed")
        self.library.xpider_block_set_span(self._handle, start & MASK64, length)

    def close(self) -> None:
        if self._handle is not None:
            self.library.xpider_block_destroy(self._handle)
            self._handle = None

    def __del__(self):  # pragma: no cover - best-effort cleanup
        try:
            self.close()
        except Exception:
            pass

    def __len__(self) -> int:
        return len(self.operations)


CACHE_LIMIT = 512
_cache = {}


def compile_block(operations, library=None, start=None) -> EmittedBlock:
    """Compile ``operations``, or return the block already compiled for them.

    ``start`` is the guest address they were decoded from. It joins the cache
    key because a block that falls through has to know where it ends, so the
    same operations at two addresses are two blocks.
    """
    library = _library(library)
    key = (id(library), start, tuple(tuple(item) for item in operations))
    block = _cache.get(key)
    if block is not None:
        return block
    block = EmittedBlock(library, operations)
    if len(_cache) >= CACHE_LIMIT:
        # The oldest entry goes; a caller that still holds the block keeps it
        # alive and it stays valid, this only forgets the way back to it.
        _cache.pop(next(iter(_cache)))
    _cache[key] = block
    return block


def run(core, operations, library=None) -> int:
    """Compile ``operations`` if needed and run them on ``core``."""
    return compile_block(operations, library).run(core)


def clear_cache() -> None:
    """Drop every compiled block; the ones still referenced stay valid."""
    _cache.clear()


class Dispatch:
    """The loop that runs many blocks without crossing back out.

    A block on its own is not worth much: the crossing costs more than the four
    instructions an average block holds. The dispatch loop looks the guest's
    address up, runs the block that starts there and goes again, all inside the
    core. A miss is the only thing that returns.
    """

    __slots__ = ("library", "_handle")

    def __init__(self, library=None) -> None:
        self.library = _library(library)
        self._handle = self.library.xpider_dispatch_create()
        if not self._handle:
            raise MemoryError("the core could not allocate a dispatch table")

    @property
    def handle(self):
        return self._handle

    def insert(self, address: int, block) -> bool:
        """Make ``block`` the one that runs at ``address``."""
        return bool(self.library.xpider_dispatch_insert(
            self._handle, address & MASK64, block.handle))

    def clear(self) -> None:
        """Forget every block, which a write into code requires."""
        self.library.xpider_dispatch_reset(self._handle)

    def count(self) -> int:
        return int(self.library.xpider_dispatch_count(self._handle))

    def run(self, core, budget: int = 1_000_000):
        """Run blocks until a miss, a fault or the budget.

        Returns ``(retired, last_start, last_done)``: the instructions retired,
        the address of the last block entered and how many of its operations
        completed, which is what a fault needs to be located.
        """
        start = ctypes.c_uint64(0)
        done = ctypes.c_long(0)
        retired = self.library.xpider_run_blocks(
            core.handle, self._handle, budget, ctypes.byref(start),
            ctypes.byref(done))
        return int(retired), int(start.value), int(done.value)

    def close(self) -> None:
        if self._handle:
            self.library.xpider_dispatch_destroy(self._handle)
            self._handle = None

    def __del__(self):  # pragma: no cover - best-effort cleanup
        try:
            self.close()
        except Exception:
            pass
