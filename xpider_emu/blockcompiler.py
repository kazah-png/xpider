"""Decode guest bytes into the operations a block runs.

The emitter in ``native/xpider_emit.c`` compiles a list of operations; this
module is what turns guest instructions into that list, so a block can come
from a real function instead of from a test.

The subset is deliberately narrow and the decoder stops at the first byte it
cannot express, returning only the whole instructions it managed. A caller
runs that prefix as a block and hands the rest to the interpreter, which is
how the engine stays correct while the subset grows.

Supported today: ``mov`` between registers and memory, ``mov`` of an immediate,
``lea``, a store of a 32-bit immediate, the register forms of add, or, and,
sub, xor, cmp and test, the immediate forms of the first six, ``inc``, ``dec``,
``not``, the three shifts by a literal, and ``nop``. Some arithmetic can
read from memory, including ``test`` against a register or immediate.
Arithmetic with memory writeback still stops the decoded prefix.

    >>> block = decode_block(memory, 0x1000)
    >>> block.length, len(block.operations)
    (19, 5)
"""

from . import codegen

MAX_INSTRUCTION = 15
"""No x86-64 instruction is longer than this."""


class DecoderError(Exception):
    """These bytes are outside the subset, so the prefix stops here."""


class DecodedBlock:
    """A prefix of whole guest instructions, as block operations."""

    __slots__ = ("operations", "ends", "length", "address")

    def __init__(self, address, operations, ends, length):
        self.address = address
        self.operations = tuple(operations)
        self.ends = tuple(ends)
        self.length = length

    def __len__(self):
        return len(self.operations)

    def rip_after(self, retired):
        """Where the guest is after a block retires ``retired`` operations."""
        if retired <= 0:
            return self.address
        return self.address + self.ends[retired - 1]

    def __repr__(self):
        return (f"DecodedBlock(address=0x{self.address:x}, "
                f"operations={len(self.operations)}, length={self.length})")


class _Reader:
    """Bytes of one instruction, read lazily so a short mapping is a stop."""

    __slots__ = ("memory", "address", "offset")

    def __init__(self, memory, address):
        self.memory = memory
        self.address = address
        self.offset = 0

    def take(self, count):
        if count <= 0:
            return b""
        try:
            data = self.memory.read(self.address + self.offset, count)
        except Exception:
            raise DecoderError("past the end of the mapped code") from None
        if len(data) != count:
            raise DecoderError("past the end of the mapped code")
        self.offset += count
        return data

    def byte(self):
        return self.take(1)[0]

    def signed_byte(self):
        value = self.byte()
        return value - 0x100 if value & 0x80 else value

    def u32(self):
        return int.from_bytes(self.take(4), "little")

    def s32(self):
        value = self.u32()
        return value - (1 << 32) if value & 0x80000000 else value

    def u64(self):
        return int.from_bytes(self.take(8), "little")


class _Operand:
    """A decoded ModRM operand: a register, or an address the block can form."""

    __slots__ = ("register", "base", "index", "scale", "displacement",
                 "rip_relative")

    def __init__(self, register=None, base=None, index=None, scale=1,
                 displacement=0, rip_relative=False):
        self.register = register
        self.base = base
        self.index = index
        self.scale = scale
        self.displacement = displacement
        self.rip_relative = rip_relative

    @property
    def is_register(self):
        return self.register is not None



def _modrm(reader, rex):
    """Decode ModRM, the SIB byte and any displacement."""
    byte = reader.byte()
    mod = byte >> 6
    field = (byte >> 3) & 7
    rm = byte & 7
    if rex & 4:
        field |= 8
    if mod == 3:
        return _Operand(register=rm | (8 if rex & 1 else 0)), field
    base = index = None
    scale = 1
    displacement = 0
    if rm == 4:
        sib = reader.byte()
        scale = 1 << (sib >> 6)
        raw_index = (sib >> 3) & 7
        raw_base = sib & 7
        if raw_index != 4 or (rex & 2):
            index = raw_index | (8 if rex & 2 else 0)
        if raw_base == 5 and mod == 0:
            displacement = reader.s32()
        else:
            base = raw_base | (8 if rex & 1 else 0)
    elif rm == 5 and mod == 0:
        # RIP-relative: the address is fixed once the instruction's position is
        # known, so the caller turns it into an absolute one as soon as the
        # whole instruction has been read.
        return _Operand(displacement=reader.s32(), rip_relative=True), field
    else:
        base = rm | (8 if rex & 1 else 0)
    if mod == 1:
        displacement = reader.signed_byte()
    elif mod == 2:
        displacement = reader.s32()
    return _Operand(base=base, index=index, scale=scale,
                    displacement=displacement), field


def _register_operand(operand):
    if not operand.is_register:
        raise DecoderError("this form needs a register operand")
    return operand.register


def _memory_operand(operand):
    if operand.is_register:
        raise DecoderError("this form needs a memory operand")
    return operand


def _widening(field, operand, source_width, signed, reader, width):
    """A widening move: from a register, or from memory on the way in."""
    if operand.is_register:
        return codegen.widen(field, operand.register, source_width, signed,
                             width)
    return codegen.load_widened(field, source_width, signed, width=width,
                                **_address_fields(operand, reader))


def _address_fields(operand, reader):
    """The keyword arguments a memory operation takes.

    ``reader.offset`` is the end of the instruction by the time every caller
    asks, which is what a RIP-relative displacement is measured from.
    """
    displacement = operand.displacement
    if operand.rip_relative:
        displacement += reader.address + reader.offset
    return {"base": operand.base, "index": operand.index,
            "scale": operand.scale, "displacement": displacement}


ALU_RM_DESTINATION = {0x01: codegen.ADD_REG, 0x09: codegen.OR_REG,
                      0x21: codegen.AND_REG, 0x29: codegen.SUB_REG,
                      0x31: codegen.XOR_REG, 0x39: codegen.CMP_REG}
ALU_REG_DESTINATION = {0x03: codegen.ADD_REG, 0x0B: codegen.OR_REG,
                       0x23: codegen.AND_REG, 0x2B: codegen.SUB_REG,
                       0x33: codegen.XOR_REG, 0x3B: codegen.CMP_REG}
GROUP1 = {0: codegen.ADD_IMM, 1: codegen.OR_IMM, 4: codegen.AND_IMM,
          5: codegen.SUB_IMM, 6: codegen.XOR_IMM, 7: codegen.CMP_IMM}
SHIFTS = {4: codegen.SHL_IMM, 5: codegen.SHR_IMM, 7: codegen.SAR_IMM}
UNARY = {0: codegen.INC, 1: codegen.DEC}

def _decode_xmm_shuffle(reader, rex, prefix):
    operand, field = _modrm(reader, rex)
    count = reader.byte()
    kind = codegen.XMM_SHUFFLE_KINDS[prefix]
    if operand.is_register:
        return codegen.xmm_shuffle(kind, field, count, src=operand.register)
    return codegen.xmm_shuffle(kind, field, count, **_address_fields(operand, reader))


def _decode_one(reader):
    """Decode one instruction; raises DecoderError to stop the prefix."""
    start = reader.offset
    rex = 0
    operand_size = False
    code_segment = False
    while True:
        if reader.offset - start >= 15:
            raise DecoderError("instruction longer than 15 bytes")
        byte = reader.byte()
        if 0x40 <= byte <= 0x4F:
            rex = byte
            continue
        if byte == 0x66:
            # The operand-size prefix is only harmless in front of a
            # multi-byte nop, which is how compilers pad an alignment.
            operand_size = True
            continue
        if byte == 0x2E:
            # GAS uses a CS prefix to pad a multi-byte NOP to a longer size.
            code_segment = True
            continue
        break
    if byte in (0xF2, 0xF3) and not (operand_size or code_segment or rex):
        # Only explicitly selected packed shuffle/duplication forms are
        # emitted here, not other scalar/repeat-prefixed operations.
        prefix = byte
        byte = reader.byte()
        if 0x40 <= byte <= 0x4F:
            rex = byte
            byte = reader.byte()
        if byte == 0x0F:
            second = reader.byte()
            if second == 0x70:
                return _decode_xmm_shuffle(reader, rex, prefix)
            if (prefix, second) in ((0xF3, 0x12), (0xF3, 0x16), (0xF2, 0x12)):
                operand, field = _modrm(reader, rex)
                kind = 2 if prefix == 0xF2 else int(second == 0x16)
                if operand.is_register:
                    return codegen.xmm_duplicate(kind, field, src=operand.register)
                return codegen.xmm_duplicate(kind, field, **_address_fields(operand, reader))
        raise DecoderError("unsupported F2/F3-prefixed operation")
    if byte in (0x67, 0xF0, 0xF2, 0xF3, 0x26, 0x36, 0x3E,
                0x64, 0x65):
        raise DecoderError(f"prefix 0x{byte:02X}")
    wide = bool(rex & 8)
    width = 64 if wide else 32
    opcode = byte

    if opcode == 0x90 and not code_segment:
        return codegen.operation(codegen.NOP)
    if opcode != 0x0F and (operand_size or code_segment):
        raise DecoderError("prefix outside alignment padding")
    if 0x70 <= opcode <= 0x7F:
        # Jcc rel8. The fall-through is where the next instruction starts, so
        # both addresses are known as soon as the displacement is read.
        displacement = reader.signed_byte()
        end = reader.address + reader.offset
        return codegen.branch(opcode - 0x70, end + displacement, end)
    if opcode == 0xEB:
        displacement = reader.signed_byte()
        end = reader.address + reader.offset
        return codegen.jump(end + displacement)
    if opcode in (0xE8, 0xE9):
        displacement = reader.s32()
        end = reader.address + reader.offset
        if opcode == 0xE8:
            return codegen.call_direct(end + displacement, end)
        return codegen.jump(end + displacement)
    if opcode == 0xC3 and not rex:
        return codegen.operation(codegen.RET_NEAR)
    if opcode == 0x0F:
        second = reader.byte()
        if second == 0x1F:
            # A multi-byte nop: the operand says how long it is and nothing
            # else. Compilers pad loops with these, sometimes behind one or two
            # operand-size prefixes and a CS prefix. No memory is read.
            _, field = _modrm(reader, rex)
            if field & 7:
                raise DecoderError("NOP requires opcode extension /0")
            return codegen.operation(codegen.NOP)
        if second == 0x3A and operand_size and not code_segment:
            third = reader.byte()
            if third == 0x0F:
                operand, field = _modrm(reader, rex)
                count = reader.byte()
                if operand.is_register:
                    return codegen.xmm_alignr(field, count, src=operand.register)
                return codegen.xmm_alignr(field, count, **_address_fields(operand, reader))
            kind = codegen.XMM_BLEND_IMMEDIATE_KINDS.get(third)
            if kind is None:
                raise DecoderError("unsupported 66 0F 3A operation")
            operand, field = _modrm(reader, rex)
            count = reader.byte()
            if operand.is_register:
                return codegen.xmm_blend(kind, field, count, src=operand.register)
            return codegen.xmm_blend(kind, field, count, **_address_fields(operand, reader))
        if second == 0x38 and operand_size and not code_segment:
            third = reader.byte()
            if third in codegen.XMM_BLEND_VARIABLE_KINDS:
                operand, field = _modrm(reader, rex)
                kind = codegen.XMM_BLEND_VARIABLE_KINDS[third]
                if operand.is_register:
                    return codegen.xmm_blend(kind, field, src=operand.register)
                return codegen.xmm_blend(kind, field, **_address_fields(operand, reader))
            if third == 0x17:
                operand, field = _modrm(reader, rex)
                if operand.is_register:
                    return codegen.xmm_ptest(field, src=operand.register)
                return codegen.xmm_ptest(field, **_address_fields(operand, reader))
            if third == 0x2A:
                operand, field = _modrm(reader, rex)
                if operand.is_register:
                    raise DecoderError("MOVNTDQA requires memory")
                return codegen.xmm_memory(field, aligned=True, **_address_fields(operand, reader))
            kind = codegen.XMM_MAP38_KINDS.get(third)
            if kind is None:
                raise DecoderError("unsupported 66 0F 38 operation")
            operand, field = _modrm(reader, rex)
            if operand.is_register:
                return codegen.xmm_alu(kind, field, src=operand.register)
            return codegen.xmm_alu(kind, field, **_address_fields(operand, reader))
        if second == 0x5A and not code_segment:
            kind = codegen.XMM_CVTPD2PS if operand_size else codegen.XMM_CVTPS2PD
            operand, field = _modrm(reader, rex)
            if operand.is_register:
                return codegen.xmm_alu(kind, field, src=operand.register)
            return codegen.xmm_alu(kind, field, **_address_fields(operand, reader))
        if (second == 0x2B or (second == 0xE7 and operand_size)) and not code_segment:
            operand, field = _modrm(reader, rex)
            if operand.is_register:
                raise DecoderError("streaming store requires memory")
            return codegen.xmm_memory(field, store=True, aligned=True,
                                      **_address_fields(operand, reader))
        if second in (0x10, 0x11, 0x28, 0x29) and not code_segment:
            # MOVUPS/MOVAPS and their 66-prefixed packed-double forms.
            # Both move bits; only the memory alignment rule differs.
            operand, field = _modrm(reader, rex)
            store = second in (0x11, 0x29)
            if operand.is_register:
                dst, src = (operand.register, field) if store else (field, operand.register)
                return codegen.operation(codegen.XMM_MOVE_REG, dst=dst, src=src)
            return codegen.xmm_memory(field, store=store, aligned=second in (0x28, 0x29),
                                      **_address_fields(operand, reader))
        if second in (0x12, 0x13, 0x16, 0x17) and not code_segment:
            operand, field = _modrm(reader, rex)
            high = second in (0x16, 0x17)
            store = second in (0x13, 0x17)
            if operand.is_register:
                if operand_size or store:
                    raise DecoderError("invalid packed half move register form")
                return codegen.xmm_half_move(field, high=high, src=operand.register)
            return codegen.xmm_half_move(field, high=high, store=store,
                                         **_address_fields(operand, reader))
        if not code_segment and second == 0xC6:
            operand, field = _modrm(reader, rex)
            count = reader.byte()
            bits = 64 if operand_size else 32
            if operand.is_register:
                return codegen.xmm_fp_shuffle(bits, field, count, src=operand.register)
            return codegen.xmm_fp_shuffle(bits, field, count, **_address_fields(operand, reader))
        if operand_size and not code_segment and second == 0x70:
            return _decode_xmm_shuffle(reader, rex, 0x66)
        if operand_size and not code_segment and second in (0x71, 0x72, 0x73):
            operand, field = _modrm(reader, rex)
            kind = codegen.XMM_SHIFT_KINDS.get((second, field & 7))
            if kind is None or not operand.is_register:
                raise DecoderError("invalid packed immediate shift")
            return codegen.xmm_shift(kind, operand.register, reader.byte())
        if operand_size and not code_segment and second in (0xC4, 0xC5, 0xD7):
            operand, field = _modrm(reader, rex)
            if second == 0xD7:
                if not operand.is_register:
                    raise DecoderError("PMOVMSKB requires an XMM source")
                return codegen.xmm_byte_mask(field, operand.register)
            control = reader.byte()
            if second == 0xC5:
                if not operand.is_register:
                    raise DecoderError("PEXTRW requires an XMM source")
                return codegen.xmm_extract_word(field, operand.register, control)
            if operand.is_register:
                return codegen.xmm_insert_word(field, control, src=operand.register)
            return codegen.xmm_insert_word(field, control, **_address_fields(operand, reader))
        if operand_size and not code_segment and second in codegen.XMM_PACK_KINDS:
            operand, field = _modrm(reader, rex)
            kind = codegen.XMM_PACK_KINDS[second]
            if operand.is_register:
                return codegen.xmm_pack(kind, field, src=operand.register)
            return codegen.xmm_pack(kind, field, **_address_fields(operand, reader))
        if not code_segment and second == 0x50:
            operand, field = _modrm(reader, rex)
            if not operand.is_register:
                raise DecoderError("MOVMSK requires an XMM source")
            return codegen.xmm_sign_mask(64 if operand_size else 32, field, operand.register)
        if not code_segment and second in (0x14, 0x15):
            operand, field = _modrm(reader, rex)
            kind = (3 if operand_size else 2) | (4 if second == 0x15 else 0)
            if operand.is_register:
                return codegen.xmm_unpack(kind, field, src=operand.register)
            return codegen.xmm_unpack(kind, field, **_address_fields(operand, reader))
        if operand_size and not code_segment and second in codegen.XMM_UNPACK_KINDS:
            operand, field = _modrm(reader, rex)
            kind = codegen.XMM_UNPACK_KINDS[second]
            if operand.is_register:
                return codegen.xmm_unpack(kind, field, src=operand.register)
            return codegen.xmm_unpack(kind, field, **_address_fields(operand, reader))
        packed = None
        if second in (0x54, 0x55, 0x56, 0x57):  # packed PS/PD logical forms
            packed = {0x54: codegen.XMM_AND, 0x55: codegen.XMM_ANDN,
                      0x56: codegen.XMM_OR, 0x57: codegen.XMM_XOR}[second]
        elif operand_size and second in codegen.XMM_SAT_KINDS:
            packed = codegen.XMM_SAT_KINDS[second]
        elif operand_size and second in codegen.XMM_COUNT_SHIFT_KINDS:
            packed = codegen.XMM_COUNT_SHIFT_KINDS[second]
        elif operand_size:  # the 66-prefixed integer forms
            packed = {0xEF: codegen.XMM_XOR, 0xFE: codegen.XMM_ADD32,
                      0x76: codegen.XMM_EQ32, 0xDB: codegen.XMM_AND,
                      0xDF: codegen.XMM_ANDN, 0xEB: codegen.XMM_OR,
                      0xFC: codegen.XMM_ADD8, 0xFD: codegen.XMM_ADD16,
                      0xD4: codegen.XMM_ADD64, 0xF8: codegen.XMM_SUB8,
                      0xF9: codegen.XMM_SUB16, 0xFA: codegen.XMM_SUB32,
                      0xFB: codegen.XMM_SUB64, 0x74: codegen.XMM_EQ8,
                      0x75: codegen.XMM_EQ16, 0x64: codegen.XMM_GT8,
                      0x65: codegen.XMM_GT16, 0x66: codegen.XMM_GT32,
                      0xDA: codegen.XMM_MINUB, 0xDE: codegen.XMM_MAXUB,
                      0xEA: codegen.XMM_MINSW, 0xEE: codegen.XMM_MAXSW,
                      0xE0: codegen.XMM_AVG8, 0xE3: codegen.XMM_AVG16,
                      0xD5: codegen.XMM_MULLO16, 0xE4: codegen.XMM_MULHI_U16,
                      0xE5: codegen.XMM_MULHI_S16, 0xF4: codegen.XMM_MULUDQ,
                      0xF5: codegen.XMM_MADDWD, 0xF6: codegen.XMM_SADBW}.get(second)
        if packed is not None and not code_segment:
            operand, field = _modrm(reader, rex)
            if operand.is_register:
                return codegen.xmm_alu(packed, field, src=operand.register)
            return codegen.xmm_alu(packed, field, **_address_fields(operand, reader))
        if operand_size or code_segment:
            raise DecoderError("prefix outside alignment padding")
        if 0xC8 <= second <= 0xCF:
            register = (second - 0xC8) | (8 if rex & 1 else 0)
            return codegen.operation(codegen.BSWAP, dst=register, width=width)
        widening = {0xB6: (8, False), 0xB7: (16, False),
                    0xBE: (8, True), 0xBF: (16, True)}.get(second)
        if widening is not None:
            operand, field = _modrm(reader, rex)
            return _widening(field, operand, widening[0], widening[1], reader,
                             width)
        if 0x40 <= second <= 0x4F:
            operand, field = _modrm(reader, rex)
            return codegen.conditional_move(second & 0xF, field,
                                            _register_operand(operand), width)
        if 0x90 <= second <= 0x9F:
            operand, _ = _modrm(reader, rex)
            register = _register_operand(operand)
            high_byte = not rex and 4 <= register < 8
            return codegen.set_condition(second & 0xF,
                                         register - 4 if high_byte else register,
                                         high_byte)
        if second == 0xAF:
            operand, field = _modrm(reader, rex)
            return codegen.multiply(field, src=_register_operand(operand),
                                    width=width)
        if 0x80 <= second <= 0x8F:
            displacement = reader.s32()
            end = reader.address + reader.offset
            return codegen.branch(second - 0x80, end + displacement, end)
        raise DecoderError(f"opcode 0F {second:02X}")
    if 0xB8 <= opcode <= 0xBF:
        register = (opcode - 0xB8) | (8 if rex & 1 else 0)
        immediate = reader.u64() if wide else reader.u32()
        return codegen.operation(codegen.MOV_IMM, dst=register,
                                 immediate=immediate, width=width)
    if opcode in ALU_RM_DESTINATION:
        operand, field = _modrm(reader, rex)
        if opcode == 0x39 and not operand.is_register:
            return codegen.compare_memory_register(field, width=width,
                                                   **_address_fields(operand, reader))
        return codegen.operation(ALU_RM_DESTINATION[opcode],
                                 dst=_register_operand(operand), src=field,
                                 width=width)
    if opcode in ALU_REG_DESTINATION:
        operand, field = _modrm(reader, rex)
        if operand.is_register:
            return codegen.operation(ALU_REG_DESTINATION[opcode], dst=field,
                                     src=operand.register, width=width)
        # A memory source needs no scratch: the value is read into a host
        # register and the operation runs there.
        return codegen.alu_memory(ALU_REG_DESTINATION[opcode], field,
                                  width=width,
                                  **_address_fields(operand, reader))
    if opcode == 0xA9:
        return codegen.operation(codegen.TEST_IMM, dst=0,
                                 immediate=reader.s32(), width=width)
    if opcode == 0x85:
        operand, field = _modrm(reader, rex)
        if not operand.is_register:
            return codegen.alu_memory(codegen.TEST_REG, field, width=width,
                                      **_address_fields(operand, reader))
        return codegen.operation(codegen.TEST_REG,
                                 dst=_register_operand(operand), src=field,
                                 width=width)
    if opcode == 0x88:
        # mov r/m8, r8: a byte of a register to memory.
        operand, field = _modrm(reader, rex)
        if operand.is_register:
            raise DecoderError("a byte move into a register")
        return codegen.store(field, width=8, **_address_fields(operand, reader))
    if opcode in (0x89, 0x8B):
        operand, field = _modrm(reader, rex)
        if opcode == 0x89:
            if operand.is_register:
                return codegen.operation(codegen.MOV_REG,
                                         dst=operand.register, src=field,
                                         width=width)
            return codegen.store(field, **_address_fields(operand, reader), width=width)
        if operand.is_register:
            return codegen.operation(codegen.MOV_REG, dst=field,
                                     src=operand.register, width=width)
        return codegen.load(field, **_address_fields(operand, reader), width=width)
    if opcode == 0x8D:
        operand, field = _modrm(reader, rex)
        _memory_operand(operand)
        return codegen.lea(field, **_address_fields(operand, reader), width=width)
    if opcode == 0xC6:
        operand, field = _modrm(reader, rex)
        if field != 0:
            raise DecoderError(f"opcode C6 /{field}")
        value = reader.byte()
        if operand.is_register:
            raise DecoderError("a byte move into a register")
        return codegen.store_immediate(value, width=8,
                                       **_address_fields(operand, reader))
    if opcode == 0xC7:
        operand, field = _modrm(reader, rex)
        if field != 0:
            raise DecoderError(f"opcode C7 /{field}")
        immediate = reader.s32()
        if operand.is_register:
            return codegen.operation(codegen.MOV_IMM, dst=operand.register,
                                     immediate=immediate & codegen.MASK64,
                                     width=width)
        return codegen.store_immediate(immediate, **_address_fields(operand, reader),
                                       width=width)
    if opcode == 0x63:
        # movsxd, the 64-bit sign-extending move; the 32-bit form is a plain
        # move and does not widen anything, so only the 64-bit one is taken.
        if not wide:
            raise DecoderError("movsxd without REX.W")
        operand, field = _modrm(reader, rex)
        return _widening(field, operand, 32, True, reader, width)
    if opcode in (0x69, 0x6B):
        # imul r, r/m, immediate: destination in the register field.
        operand, field = _modrm(reader, rex)
        immediate = reader.s32() if opcode == 0x69 else reader.signed_byte()
        return codegen.multiply(field, src=_register_operand(operand),
                                immediate=immediate, width=width)
    if opcode in (0x81, 0x83):
        operand, field = _modrm(reader, rex)
        code = GROUP1.get(field)
        if code is None:
            raise DecoderError(f"group 1 digit {field}")
        immediate = reader.s32() if opcode == 0x81 else reader.signed_byte()
        if code == codegen.CMP_IMM and not operand.is_register:
            return codegen.compare_memory_immediate(
                immediate, width=width, **_address_fields(operand, reader))
        if code == codegen.ADD_IMM and not operand.is_register:
            return codegen.add_memory_immediate(
                immediate, width=width, **_address_fields(operand, reader))
        return codegen.operation(code, dst=_register_operand(operand),
                                 immediate=immediate, width=width)
    if opcode == 0xFF:
        operand, field = _modrm(reader, rex)
        code = UNARY.get(field)
        if code is None:
            raise DecoderError(f"opcode FF /{field}")
        if not operand.is_register:
            return codegen.incdec_memory(code == codegen.DEC, width=width,
                                         **_address_fields(operand, reader))
        return codegen.operation(code, dst=_register_operand(operand),
                                 width=width)
    if opcode == 0xF7:
        operand, field = _modrm(reader, rex)
        if field == 0:
            immediate = reader.s32()
            if operand.is_register:
                return codegen.operation(codegen.TEST_IMM, dst=operand.register,
                                         immediate=immediate, width=width)
            return codegen.test_memory_immediate(
                immediate, width=width, **_address_fields(operand, reader))
        if field == 2:
            return codegen.operation(codegen.NOT,
                                     dst=_register_operand(operand),
                                     width=width)
        if field in (4, 5, 6, 7):
            # mul, imul, div and idiv, one operand, which has to be a register:
            # the block would otherwise need to read memory twice.
            return codegen.group3(field, _register_operand(operand), width)
        raise DecoderError(f"opcode F7 /{field}")
    if opcode == 0xC1:
        operand, field = _modrm(reader, rex)
        code = SHIFTS.get(field)
        if code is None:
            raise DecoderError(f"shift digit {field}")
        count = reader.byte()
        return codegen.operation(code, dst=_register_operand(operand),
                                 immediate=count, width=width)
    raise DecoderError(f"opcode 0x{opcode:02X}")


def decode_block(memory, address, limit=32, max_bytes=256):
    """Decode whole instructions at ``address`` until the subset runs out.

    A prefix that stops of its own accord is the normal case, not an error: the
    caller runs what it got and hands the rest to the interpreter. Nothing is
    consumed when the very first instruction is outside the subset.
    """
    reader = _Reader(memory, address)
    operations = []
    ends = []
    while len(operations) < limit and reader.offset < max_bytes:
        start = reader.offset
        try:
            operation = _decode_one(reader)
            if reader.offset - start > 15:
                raise DecoderError("instruction longer than 15 bytes")
        except DecoderError:
            reader.offset = start
            break
        operations.append(operation)
        ends.append(reader.offset)
        if operation[0] & 0xFF in (codegen.JCC, codegen.JMP,
                                      codegen.CALL_REL, codegen.RET_NEAR):
            break                     # a branch ends the block
    return DecodedBlock(address, operations, ends, reader.offset)


def compile_prefix(memory, address, limit=32):
    """Decode a prefix and compile it; returns the decoded block.

    The block is cached by :func:`xpider_emu.codegen.compile_block` on its
    operations, so a caller that walks the same code twice compiles it once.
    """
    decoded = decode_block(memory, address, limit=limit)
    if not decoded.operations:
        raise DecoderError(f"nothing at 0x{address:x} is in the subset")
    return decoded, codegen.compile_block(decoded.operations)
