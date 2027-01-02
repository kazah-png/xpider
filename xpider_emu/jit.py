"""A template JIT for integer blocks, including memory operands.

This is a *block recompiler*, not a full one. It decodes a run of supported
instructions once and stores a tuple of Python closures, so the run loop calls
them directly instead of going through the interpreter's byte-level dispatch.
Anything outside the subset ends the block, and a block whose first instruction
is unsupported is left to ``CPU.step``.

Supported: NOP, multi-byte NOP, HLT, JMP rel8/rel32, Jcc rel8, CALL rel32, RET,
MOV, LEA, MOVZX/MOVSX, PUSH/POP, and the register and memory forms of
ADD/OR/AND/SUB/XOR/CMP/TEST, the imm8 group, INC/DEC and MOV immediate.
Memory operands support base, index, scale, displacement, RIP-relative
addressing and every REX extension.

Guest-visible behavior matches the interpreter: one timestamp tick per
executed instruction, the same flags, and on a fault the same ``rip``,
``last_instruction_address`` and error. Self-modifying code stays correct: the
device registers a write hook on guest memory and drops any cached block whose
bytes were overwritten.
"""

from .cpu import (BMI2_NEUTRAL_FORMS, BMI_FLAG_FORMS, BMI_FLAG_GROUP, DivideError, PACKED_COUNT_SHIFTS, PACKED_WIDEN_SIZES, REGISTERS,
                  VEX_BROADCAST_WIDTHS, VEX_IMMEDIATE_SHIFTS, VEX_PACKED_MOVES, VEX_NONTEMPORAL_STORES, VEX_PACKED_LANES, VEX_PACKED_LANES_MAP2, VEX_PACK_UNPACK, VEX_HORIZONTAL_INT, VEX_SIGN_MASK_FORMS, VEX_SHUFFLE_FORMS, VEX_VARIABLE_SHIFTS)
from .memory import MemoryFault


MASK64 = (1 << 64) - 1
MAX_BLOCK_INSTRUCTIONS = 64
MAX_BLOCK_BYTES = 256
MAX_PEEK = 16
MANDATORY_PREFIXES = frozenset((0x66, 0xF2, 0xF3))
ADDRESSING_PREFIXES = frozenset((0x64, 0x65, 0x67))
IGNORED_PREFIXES = frozenset((0xF0, 0x2E, 0x36, 0x3E, 0x26))
_SUPPORTED_BINARY = {
    0x01: ("add", False), 0x03: ("add", True),
    0x09: ("or", False), 0x0B: ("or", True),
    0x21: ("and", False), 0x23: ("and", True),
    0x29: ("sub", False), 0x2B: ("sub", True),
    0x31: ("xor", False), 0x33: ("xor", True),
    0x39: ("cmp", False), 0x3B: ("cmp", True),
    0x85: ("test", False),
}
_GROUP_IMM8 = {0: "add", 1: "or", 4: "and", 5: "sub", 6: "xor", 7: "cmp"}
_SUPPORTED_BYTE = {
    0x00: ("add", False), 0x02: ("add", True),
    0x08: ("or", False), 0x0A: ("or", True),
    0x20: ("and", False), 0x22: ("and", True),
    0x28: ("sub", False), 0x2A: ("sub", True),
    0x30: ("xor", False), 0x32: ("xor", True),
    0x38: ("cmp", False), 0x3A: ("cmp", True),
    0x84: ("test", False),
}
_EXTEND = {0xB6: (8, False), 0xB7: (16, False), 0xBE: (8, True), 0xBF: (16, True)}


class BlockJit:
    """Compile and run blocks of supported instructions for one CPU."""

    def __init__(self, cpu) -> None:
        self.cpu = cpu
        self.blocks = {}
        self.rejected = set()
        self.fallback_sites = set()
        self.executed = 0
        self.compiled = 0
        self.fallbacks = 0
        self.stepped = 0
        cpu.memory.add_write_hook(self._on_write)
        self._hooked = True

    def close(self) -> None:
        if self._hooked:
            self.cpu.memory.remove_write_hook(self._on_write)
            self._hooked = False

    def _on_write(self, address: int, size: int) -> None:
        """Drop blocks whose bytes a guest write may have changed."""
        end = address + size
        for start in [start for start, block in self.blocks.items()
                      if start < end and address < start + len(block[2])]:
            del self.blocks[start]
        self.rejected.clear()

    def _peek(self, address: int):
        """Read a few bytes of guest code, shrinking near a region end."""
        for size in (MAX_PEEK, 8, 4, 2, 1):
            try:
                return self.cpu.memory.read(address, size, execute=True)
            except MemoryFault:
                continue
        return None

    def compile(self, rip: int):
        """Return ``(handlers, addresses, code, end)`` for the block at ``rip``."""
        handlers = []
        addresses = []
        code = bytearray()
        cursor = rip
        while len(handlers) < MAX_BLOCK_INSTRUCTIONS and len(code) < MAX_BLOCK_BYTES:
            window = self._peek(cursor)
            if not window:
                break
            decoded = _decode(window, cursor)
            if decoded is None:
                break
            length, handler, terminated = decoded
            handlers.append(handler)
            addresses.append(cursor)
            code += window[:length]
            cursor += length
            if terminated:
                break
        if not handlers:
            return None
        return (tuple(handlers), tuple(addresses), bytes(code), cursor)

    def _execute(self, block):
        cpu = self.cpu
        handlers, addresses, _code, end = block
        executed = 0
        finished = False
        try:
            for handler in handlers:
                executed += 1
                if handler(cpu):
                    finished = True
                    break
        except Exception:
            cpu.tsc = (cpu.tsc + executed) & MASK64
            cpu.last_instruction_address = addresses[executed - 1]
            raise
        if not finished:
            cpu.rip = end
        cpu.tsc = (cpu.tsc + executed) & MASK64
        cpu.last_instruction_address = addresses[executed - 1]
        self.executed += executed
        return executed

    def summary(self) -> str:
        """Describe how much of the run came from compiled blocks."""
        total = self.executed + self.stepped
        share = 100.0 * self.stepped / total if total else 0.0
        return (f"Recompiler: {self.executed} instructions in {self.compiled} "
                f"blocks, {self.stepped} interpreted ({share:.1f}%)")

    def run(self, max_steps: int = 100_000) -> int:
        """Run until HLT or the instruction limit, mixing blocks and steps."""
        from .cpu import StepLimitExceeded

        cpu = self.cpu
        steps = 0
        while not cpu.halted and steps < max_steps:
            cpu._raise_if_terminal()
            block = self.blocks.get(cpu.rip)
            if block is None and cpu.rip not in self.rejected:
                block = self.compile(cpu.rip)
                if block is None:
                    self.rejected.add(cpu.rip)
                else:
                    self.blocks[cpu.rip] = block
                    self.compiled += 1
            if block is None or steps + len(block[0]) > max_steps:
                self.fallbacks += 1
                self.stepped += 1
                if block is None:
                    # An instruction no block could start with is the honest
                    # coverage gap; the step budget is not.
                    self.fallback_sites.add(cpu.rip)
                cpu.step()
                steps += 1
                continue
            try:
                steps += self._execute(block)
            except Exception as exc:
                cpu._fault = exc
                raise
        if not cpu.halted:
            raise StepLimitExceeded(f"execution exceeded {max_steps} instructions")
        return steps

def _address(cpu, operand, next_rip):
    """Effective address of a decoded memory operand."""
    if operand[0] == "rip":
        return (next_rip + operand[1]) & MASK64
    _kind, base, index, scale, displacement = operand
    address = displacement
    if base is not None:
        address += cpu.regs[REGISTERS[base]]
    if index is not None:
        address += cpu.regs[REGISTERS[index]] * scale
    return address & MASK64


def _read(cpu, operand, width, next_rip):
    if operand[0] == "reg":
        return cpu._read_reg(operand[1], width)
    return int.from_bytes(
        cpu.memory.read(_address(cpu, operand, next_rip), width // 8), "little")


def _write(cpu, operand, value, width, next_rip):
    if operand[0] == "reg":
        cpu._write_reg(operand[1], value, width)
        return
    cpu.memory.write(_address(cpu, operand, next_rip),
                     (value & ((1 << width) - 1)).to_bytes(width // 8, "little"))


def _is_memory(operand):
    return operand[0] != "reg"


def _mov(destination, source, width, next_rip):
    def handler(cpu, _d=destination, _s=source, _w=width, _n=next_rip):
        cpu.rip = _n
        value = _read(cpu, _s, _w, _n)
        _write(cpu, _d, value, _w, _n)
        return False
    return handler


def _lea(register, operand, width, next_rip):
    def handler(cpu, _r=register, _o=operand, _w=width, _n=next_rip):
        cpu.rip = _n
        cpu._write_reg(_r, _address(cpu, _o, _n), _w)
        return False
    return handler


def _alu(kind, destination, source, width, next_rip):
    """One register/memory integer operation with the interpreter's flags."""
    def handler(cpu, _kind=kind, _d=destination, _s=source, _w=width, _n=next_rip):
        cpu.rip = _n
        result = cpu._arithmetic(_kind, _read(cpu, _d, _w, _n),
                                 _read(cpu, _s, _w, _n), _w)
        if _kind != "cmp" and _kind != "test":
            _write(cpu, _d, result, _w, _n)
        return False
    return handler


def _alu_immediate(kind, destination, immediate, width, next_rip):
    value = immediate & ((1 << width) - 1)

    def handler(cpu, _kind=kind, _d=destination, _v=value, _w=width, _n=next_rip):
        cpu.rip = _n
        result = cpu._arithmetic(_kind, _read(cpu, _d, _w, _n), _v, _w)
        if _kind != "cmp":
            _write(cpu, _d, result, _w, _n)
        return False
    return handler


def _inc_dec(destination, width, increment, next_rip):
    """INC/DEC leave the carry flag untouched, unlike ADD/SUB."""
    def handler(cpu, _d=destination, _w=width, _i=increment, _n=next_rip):
        cpu.rip = _n
        carry = cpu.flags["cf"]
        result = cpu._arithmetic("add" if _i else "sub",
                                 _read(cpu, _d, _w, _n), 1, _w)
        cpu.flags["cf"] = carry
        _write(cpu, _d, result, _w, _n)
        return False
    return handler

def _push(source, next_rip):
    """PUSH r64 or PUSH imm, always eight bytes wide in 64-bit mode."""
    def handler(cpu, _s=source, _n=next_rip):
        cpu.rip = _n
        value = cpu._read_reg(_s[1], 64) if _s[0] == "reg" else _s[1]
        rsp = (cpu.regs["rsp"] - 8) & MASK64
        cpu.memory.write(rsp, (value & MASK64).to_bytes(8, "little"))
        cpu.regs["rsp"] = rsp
        return False
    return handler


def _pop(register, next_rip):
    def handler(cpu, _r=register, _n=next_rip):
        cpu.rip = _n
        rsp = cpu.regs["rsp"]
        value = int.from_bytes(cpu.memory.read(rsp, 8), "little")
        cpu.regs["rsp"] = (rsp + 8) & MASK64
        cpu._write_reg(_r, value, 64)
        return False
    return handler


def _call(target, next_rip):
    def handler(cpu, _t=target, _n=next_rip):
        cpu.rip = _n
        rsp = (cpu.regs["rsp"] - 8) & MASK64
        cpu.memory.write(rsp, _n.to_bytes(8, "little"))
        cpu.regs["rsp"] = rsp
        cpu.rip = _t
        return True
    return handler


def _ret(next_rip):
    def handler(cpu, _n=next_rip):
        cpu.rip = _n
        rsp = cpu.regs["rsp"]
        target = int.from_bytes(cpu.memory.read(rsp, 8), "little")
        cpu.regs["rsp"] = (rsp + 8) & MASK64
        cpu.rip = target
        return True
    return handler


def _extend(register, source, source_width, signed, width, next_rip):
    """MOVZX/MOVSX from an 8- or 16-bit operand."""
    def handler(cpu, _r=register, _s=source, _sw=source_width, _sign=signed,
                _w=width, _n=next_rip):
        cpu.rip = _n
        raw = _read(cpu, _s, _sw, _n)
        if _sign and raw & (1 << (_sw - 1)):
            raw -= 1 << _sw
        cpu._write_reg(_r, raw, _w)
        return False
    return handler


def _nop(cpu):
    return False


def _hlt(next_rip):
    def handler(cpu, _n=next_rip):
        cpu.halted = True
        cpu.rip = _n
        return True
    return handler


def _jump(target):
    def handler(cpu, _t=target):
        cpu.rip = _t
        return True
    return handler


def _branch(condition, next_rip, target, address):
    def handler(cpu, _code=condition, _n=next_rip, _t=target, _a=address):
        cpu.rip = _t if cpu._condition(_code, _a) else _n
        return True
    return handler


def _signed(value, bits):
    return value - (1 << bits) if value & (1 << (bits - 1)) else value

def _decode_modrm(window, offset, rex):
    """Decode a ModRM byte and its addressing bytes.

    Returns ``(offset, reg, operand)`` where ``operand`` is ``("reg", n)``,
    ``("mem", base, index, scale, displacement)`` or ``("rip", displacement)``,
    or ``None`` when the window ends first.
    """
    if offset >= len(window):
        return None
    modrm = window[offset]
    offset += 1
    mod = modrm >> 6
    reg = ((modrm >> 3) & 7) | (8 if rex & 4 else 0)
    rm_bits = modrm & 7
    rm = rm_bits | (8 if rex & 1 else 0)
    if mod == 3:
        return offset, reg, ("reg", rm)
    base = None
    index = None
    scale = 1
    displacement = 0
    if rm_bits == 4:
        if offset >= len(window):
            return None
        sib = window[offset]
        offset += 1
        scale = 1 << (sib >> 6)
        index_bits = (sib >> 3) & 7
        base_bits = sib & 7
        if index_bits != 4 or rex & 2:
            index = index_bits | (8 if rex & 2 else 0)
        if mod == 0 and base_bits == 5:
            if offset + 4 > len(window):
                return None
            displacement = int.from_bytes(window[offset:offset + 4], "little",
                                          signed=True)
            offset += 4
        else:
            base = base_bits | (8 if rex & 1 else 0)
    elif mod == 0 and rm_bits == 5:
        if offset + 4 > len(window):
            return None
        displacement = int.from_bytes(window[offset:offset + 4], "little",
                                      signed=True)
        offset += 4
        return offset, reg, ("rip", displacement)
    else:
        base = rm
    if mod == 1:
        if offset + 1 > len(window):
            return None
        displacement += _signed(window[offset], 8)
        offset += 1
    elif mod == 2:
        if offset + 4 > len(window):
            return None
        displacement += int.from_bytes(window[offset:offset + 4], "little",
                                       signed=True)
        offset += 4
    return offset, reg, ("mem", base, index, scale, displacement)

def _decode(window, address):
    """Decode one supported instruction into ``(length, handler, terminates)``.

    Returns ``None`` for anything outside the subset, including a window too
    short to hold the instruction and any legacy prefix.
    """
    length = 0
    rex = 0
    mandatory = 0
    operand16 = False
    repeat = 0
    lock = False
    blocking = False
    address32 = False
    segment_blocking = False
    if window and window[0] in (0xC4, 0xC5):
        return _decode_vex(window, address)
    while length < len(window):
        byte = window[length]
        if 0x40 <= byte <= 0x4F:
            rex = byte
            length += 1
        elif byte in MANDATORY_PREFIXES:
            mandatory = byte
            if byte == 0x66:
                operand16 = True
            else:
                repeat = byte
            length += 1
        elif byte in ADDRESSING_PREFIXES:
            blocking = True
            address32 |= byte == 0x67
            segment_blocking |= byte in (0x64, 0x65)
            length += 1
        elif byte in IGNORED_PREFIXES:
            lock = lock or byte == 0xF0
            length += 1
        else:
            break
    if length >= len(window):
        return None
    opcode = window[length]
    length += 1
    width = 64 if rex & 8 else 32
    if opcode == 0xD7:
        if lock or repeat or segment_blocking:
            return None
        return length, _xlat(address32), False
    if blocking:
        # Segment and address-size overrides change where an access lands, so
        # only the no-op forms are accepted with one.
        if opcode == 0x90:
            return length, _nop, False
        if opcode == 0x0F and length < len(window) and window[length] == 0x1F:
            decoded = _decode_modrm(window, length + 1, rex)
            if decoded is None or (decoded[1] & 7):
                return None
            return decoded[0], _nop, False
        return None
    if lock and opcode == 0x0F and length < len(window) and window[length] in (0x2B, 0xE7, 0xF7):
        return None
    if (opcode == 0x0F and length < len(window) and window[length] in (0x51, 0x5D, 0x5F, 0x5B, 0xE6)
            and (lock or (operand16 and repeat))):
        return None
    if opcode == 0x0F and window[length:length+1] == b"\xc7" and repeat == 0xF3:
        if lock or length + 2 > len(window) or window[length+1] & 0xF8 != 0xF8:
            return None
        register = (window[length+1] & 7) | (8 if rex & 1 else 0)
        return length + 2, _mov_immediate(register, 0, 64), False
    if opcode == 0x0F and length < len(window) and window[length] == 0xC3:
        if mandatory or lock:
            return None
        decoded = _decode_modrm(window, length + 1, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        if not _is_memory(operand):
            return None
        # The synthetic model treats the cache hint as an ordinary
        # exact-width store, using the final RIP-relative address.
        return length, _mov(operand, ("reg", reg), width, address + length), False
    if opcode == 0x0F and length < len(window) and window[length] in (0xD0, 0x7C, 0x7D):
        if lock or not ((operand16 and repeat == 0) or (not operand16 and repeat == 0xF2)):
            return None
        second = window[length]
        decoded = _decode_modrm(window, length + 1, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        return length, _call_method("_legacy_horizontal_fp",
                                    (second, reg, operand, 64 if operand16 else 32),
                                    address + length), False
    if opcode == 0x0F and length < len(window) and window[length] == 0xF0:
        if mandatory != 0xF2 or operand16 or lock:
            return None
        decoded = _decode_modrm(window, length+1, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        if operand[0] == "reg":
            return None
        return length, _sse_load(reg, operand, 0, False, address+length), False
    if opcode == 0x0F and window[length:length+2] == b"\x38\xf6":
        if lock or not ((operand16 and repeat == 0) or (not operand16 and repeat == 0xF3)):
            return None
        decoded = _decode_modrm(window, length+2, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        return length, _adx_scalar(reg, operand, 64 if rex & 8 else 32,
                                   "cf" if operand16 else "of", address+length), False
    if (opcode == 0x0F and length + 1 < len(window)
            and window[length] == 0x38 and window[length+1] in (0xF0, 0xF1)
            and repeat != 0xF3):
        third = window[length+1]
        decoded = _decode_modrm(window, length+2, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        size = 64 if rex & 8 else 16 if operand16 else 32
        if repeat == 0xF2:
            return length, _crc_scalar(reg, operand, 8 if third == 0xF0 else size,
                                       rex, address+length), False
        if operand[0] == "reg":
            return None
        return length, _movbe(reg, operand, size, third == 0xF0, address+length), False
    if mandatory and opcode not in (0x0F, 0x90):
        # The string instructions are the only non-0F opcodes that carry a
        # meaningful legacy prefix: REP, REPE and REPNE.
        if not (mandatory in (0xF2, 0xF3) and opcode in _STRING_OPCODES):
            return None
    if opcode in _STRING_OPCODES:
        return length, _string(opcode, rex, mandatory, address,
                             address + length), False
    if opcode == 0x90:
        return length, _nop, False
    if opcode == 0xF4:
        return length, _hlt(address + length), True
    if opcode == 0xC3:
        return length, _ret(address + length), True
    if 0xB0 <= opcode <= 0xB7:
        if length + 1 > len(window):
            return None
        register = (opcode & 7) | (8 if rex & 1 else 0)
        return length + 1, _mov_imm_byte(register, window[length], rex), False
    if 0x50 <= opcode <= 0x57:
        return length, _push(("reg", opcode & 7 | (8 if rex & 1 else 0)),
                             address + length), False
    if 0x58 <= opcode <= 0x5F:
        return length, _pop(opcode & 7 | (8 if rex & 1 else 0),
                            address + length), False
    if opcode in (0x68, 0x6A):
        size = 4 if opcode == 0x68 else 1
        if length + size > len(window):
            return None
        immediate = int.from_bytes(window[length:length + size], "little",
                                   signed=True) & MASK64
        return length + size, _push(("imm", immediate),
                                    address + length + size), False
    if opcode in (0xA8, 0xA9):
        # TEST AL/eAX/rAX with an immediate, accumulator form.
        size = 1 if opcode == 0xA8 else 4
        if length + size > len(window):
            return None
        immediate = int.from_bytes(window[length:length + size], "little",
                                   signed=True)
        length += size
        return (length, _test_immediate(("reg", 0), immediate,
                                        8 if size == 1 else width,
                                        address + length), False)
    if opcode in (0x98, 0x99):
        return length, _accumulator_sign(opcode, width), False
    if (opcode & 0xC0) == 0 and (opcode & 7) in (4, 5):
        # ADD/OR/AND/SUB/XOR/CMP with an immediate, accumulator form.
        kind = _GROUP_IMM8.get((opcode >> 3) & 7)
        if kind is None:
            return None
        size = 1 if opcode & 1 == 0 else 4
        if length + size > len(window):
            return None
        immediate = int.from_bytes(window[length:length + size], "little",
                                   signed=True)
        length += size
        next_rip = address + length
        if size == 1:
            handler = _alu_immediate_byte(kind, ("reg", 0), immediate, rex,
                                          next_rip)
        else:
            handler = _alu_immediate(kind, ("reg", 0), immediate, width,
                                     next_rip)
        return length, handler, False
    if opcode == 0xEB:
        if length + 1 > len(window):
            return None
        target = (address + length + 1 + _signed(window[length], 8)) & MASK64
        return length + 1, _jump(target), True
    if opcode == 0xE9 or opcode == 0xE8:
        if length + 4 > len(window):
            return None
        offset = int.from_bytes(window[length:length + 4], "little", signed=True)
        next_rip = address + length + 4
        target = (next_rip + offset) & MASK64
        if opcode == 0xE8:
            return length + 4, _call(target, next_rip), True
        return length + 4, _jump(target), True
    if 0x70 <= opcode <= 0x7F:
        if length + 1 > len(window):
            return None
        next_rip = address + length + 1
        target = (next_rip + _signed(window[length], 8)) & MASK64
        handler = _branch(opcode & 0xF, next_rip, target, address)
        return length + 1, handler, True
    if 0xB8 <= opcode <= 0xBF:
        register = (opcode & 7) | (8 if rex & 1 else 0)
        size = 8 if width == 64 else 4
        if length + size > len(window):
            return None
        value = int.from_bytes(window[length:length + size], "little")
        return length + size, _mov_immediate(register, value, width), False
    return _decode_operand_forms(window, address, length, rex,
                                opcode, width, mandatory)

def _mov_immediate(register, value, width):
    def handler(cpu, _r=register, _v=value, _w=width):
        cpu._write_reg(_r, _v, _w)
        return False
    return handler


def _store_immediate_byte(operand, value, rex, next_rip):
    def handler(cpu, _o=operand, _v=value, _rex=rex, _n=next_rip):
        cpu.rip = _n
        _write_byte(cpu, _o, _v, _rex, _n)
        return False
    return handler


def _store_immediate(operand, value, width, next_rip):
    def handler(cpu, _o=operand, _v=value, _w=width, _n=next_rip):
        cpu.rip = _n
        _write(cpu, _o, _v, _w, _n)
        return False
    return handler


def _decode_vex(window, address):
    """Decode the VEX forms the interpreter also implements.

    Register allocation is not in yet, so each handler delegates to the same
    interpreter helper the scalar path uses: the point of compiling these is
    that a vector instruction no longer ends the block, which is what used to
    cost a dispatch per AVX instruction in a hot loop.
    """
    if window[0] == 0xC5:
        if len(window) < 2:
            return None
        byte1 = window[1]
        rex = 0 if byte1 & 0x80 else 4
        map_id = 1
        vvvv = (~(byte1 >> 3)) & 0xF
        bits = 256 if byte1 & 4 else 128
        prefix = byte1 & 3
        length = 2
    else:
        if len(window) < 3:
            return None
        first, second = window[1], window[2]
        rex = ((0 if first & 0x80 else 4) | (0 if first & 0x40 else 2)
               | (0 if first & 0x20 else 1) | (8 if second & 0x80 else 0))
        map_id = first & 0x1F
        vvvv = (~(second >> 3)) & 0xF
        bits = 256 if second & 4 else 128
        prefix = second & 3
        length = 3
    if length >= len(window):
        return None
    opcode = window[length]
    length += 1
    if map_id == 1 and prefix == 0 and opcode == 0x77:
        return length, _vex_zero(bits), False
    decoded = _decode_modrm(window, length, rex)
    if decoded is None:
        return None
    length, reg, operand = decoded
    next_rip = address + length
    if map_id == 2 and prefix == 0 and (opcode in BMI_FLAG_FORMS or opcode == 0xF3):
        if bits != 128:
            return None
        kind = BMI_FLAG_GROUP.get(reg & 7) if opcode == 0xF3 else BMI_FLAG_FORMS[opcode]
        if kind is None:
            return None
        dest = vvvv if opcode == 0xF3 else reg
        return length, _bmi_flags(kind, dest, vvvv, operand, 64 if rex & 8 else 32,
                                  next_rip), False
    bmi2 = BMI2_NEUTRAL_FORMS.get((map_id, prefix, opcode))
    if bmi2 is not None:
        if bits != 128 or (bmi2 == "rorx" and vvvv != 0):
            return None
        width = 64 if rex & 8 else 32
        immediate = 0
        if bmi2 == "rorx":
            if length >= len(window):
                return None
            immediate = window[length]
            length += 1
            next_rip += 1
        return length, _bmi2_neutral(bmi2, reg, vvvv, operand, width,
                                     immediate, next_rip), False
    if map_id == 2 and prefix == 1 and opcode in (0x0E, 0x0F, 0x17):
        if vvvv != 0 or (opcode != 0x17 and rex & 8):
            return None
        return length, _vex_test_flags(opcode, reg, operand, bits, next_rip), False
    sign_mask = VEX_SIGN_MASK_FORMS.get((prefix, opcode)) if map_id == 1 else None
    if sign_mask is not None:
        if vvvv != 0 or operand[0] != "reg":
            return None
        return length, _vex_sign_mask(reg, operand[1], bits, sign_mask, next_rip), False
    shuffle = VEX_SHUFFLE_FORMS.get((map_id, prefix, opcode))
    if shuffle is not None:
        extra = 0 if shuffle == 5 else 1
        if (shuffle < 3 and vvvv != 0) or length + extra > len(window):
            return None
        return length + extra, _vex_shuffle(shuffle, reg, vvvv, operand, bits,
                                            window[length] if extra else 0,
                                            next_rip + extra), False
    if prefix == 1 and ((map_id == 3 and opcode in (0, 1, 4, 5))
                        or (map_id == 2 and opcode in (0x0C, 0x0D, 0x16, 0x36))):
        variable = map_id == 2
        whole = opcode in (0, 1, 0x16, 0x36)
        if ((whole and bits != 256) or bool(rex & 8) != (opcode in (0, 1))
                or (not variable and (vvvv != 0 or length >= len(window)))):
            return None
        immediate = 0 if variable else window[length]
        extra = 0 if variable else 1
        return length + extra, _vex_permute(opcode, reg, vvvv, operand, bits,
                                            immediate, next_rip + extra, variable), False
    if map_id == 3 and prefix == 1 and 0x60 <= opcode <= 0x63:
        if bits != 128 or vvvv != 0 or length >= len(window):
            return None
        return length + 1, _sse_string_compare(opcode, reg, operand, window[length],
                                               64 if rex & 8 else 32, next_rip + 1,
                                               vex=True), False
    if map_id == 3 and prefix == 1 and opcode in (0x06, 0x18, 0x19, 0x38, 0x39, 0x46):
        if (bits != 256 or rex & 8 or length >= len(window)
                or (opcode in (0x19, 0x39) and vvvv != 0)):
            return None
        return length + 1, _vex_lane128(opcode, reg, vvvv, operand, window[length],
                                        next_rip + 1), False
    if map_id == 3 and prefix == 1 and opcode in (0x14, 0x15, 0x16, 0x17, 0x20, 0x21, 0x22):
        if bits != 128 or (opcode < 0x20 and vvvv != 0) or length >= len(window):
            return None
        return length + 1, _sse_lane_transfer(opcode, reg, vvvv, operand, rex,
                                              window[length], next_rip + 1, vex=True), False
    if map_id == 3 and prefix == 1 and 0x08 <= opcode <= 0x0B:
        scalar = opcode >= 0x0A
        if (scalar and bits != 128) or (not scalar and vvvv != 0) or length >= len(window):
            return None
        return length + 1, _sse_round(opcode, reg, vvvv, operand, bits,
                                      window[length], next_rip + 1, vex=True), False
    if map_id == 3 and prefix == 1 and opcode in (0x40, 0x41):
        if (opcode == 0x41 and bits != 128) or length >= len(window):
            return None
        return length + 1, _sse_dot(reg, vvvv, operand, bits, 32 if opcode == 0x40 else 64,
                                    window[length], next_rip + 1, vex=True), False
    if map_id == 3 and prefix == 1 and opcode == 0x42:
        if length >= len(window):
            return None
        return length + 1, _sse_mpsad(reg, vvvv, operand, bits, window[length],
                                      next_rip + 1, vex=True), False
    if map_id == 3 and prefix == 1 and opcode == 0x1D:
        if vvvv != 0 or rex & 8 or length >= len(window):
            return None
        return length + 1, _vex_single_to_half(reg, operand, bits,
                                              window[length], next_rip + 1), False
    if map_id == 3:
        # The 0F 3A map is the immediate map: every form there ends in an imm8.
        if length + 1 > len(window):
            return None
        return length + 1, _vex_delegate(window[0], address,
                                         next_rip + 1), False
    if map_id == 2 and prefix == 1 and opcode in VEX_BROADCAST_WIDTHS:
        lane_bits = VEX_BROADCAST_WIDTHS[opcode]
        if (vvvv != 0 or rex & 8 or (opcode in (0x19, 0x1A, 0x5A) and bits != 256)
                or (lane_bits == 128 and operand[0] == "reg")):
            return None
        return length, _vex_broadcast(reg, operand, bits, lane_bits, next_rip), False
    if map_id == 2 and prefix == 1 and opcode in (0x8C, 0x8E, 0x2C, 0x2D, 0x2E, 0x2F):
        integer = opcode in (0x8C, 0x8E)
        if operand[0] == "reg" or (not integer and rex & 8):
            return None
        lane_bits = 64 if (rex & 8 if integer else opcode & 1) else 32
        store = opcode in (0x8E, 0x2E, 0x2F)
        return length, _vex_masked_move(reg, vvvv, operand, bits, lane_bits,
                                        store, next_rip), store
    if map_id == 2 and prefix == 1 and opcode == 0x13:
        if vvvv != 0 or rex & 8:
            return None
        return length, _vex_half_to_single(reg, operand, bits, next_rip), False
    if map_id == 2 and prefix == 1 and opcode == 0x2A:
        if vvvv != 0 or operand[0] == "reg":
            return None
        return length, _vex_move(reg, operand, bits, True, True, next_rip), False
    if map_id == 2 and prefix == 1 and opcode == 0x41:
        if bits != 128 or vvvv != 0:
            return None
        return length, _sse_minposuw(reg, operand, next_rip, vex=True), False
    if map_id == 2 and prefix == 1 and opcode in PACKED_WIDEN_SIZES:
        if vvvv != 0:
            return None
        return length, _sse_widen(opcode, reg, operand, next_rip, bits), False
    if map_id == 2 and prefix == 1:
        shift = VEX_VARIABLE_SHIFTS.get((opcode, bool(rex & 8)))
        if shift is not None:
            return length, _vex_variable_shift(reg, vvvv, operand, bits,
                                               *shift, next_rip), False
    horizontal = VEX_HORIZONTAL_INT.get(opcode) if map_id == 2 and prefix == 1 else None
    if horizontal is not None:
        if horizontal[1] == "abs" and vvvv != 0:
            return None
        return length, _vex_horizontal_int(reg, vvvv, operand, bits,
                                           *horizontal, next_rip), False
    structure = VEX_PACK_UNPACK.get((map_id, prefix, opcode))
    if structure is not None:
        return length, _vex_pack_unpack(reg, vvvv, operand, bits,
                                        *structure, next_rip), False
    lane = VEX_PACKED_LANES_MAP2.get((prefix, opcode)) if map_id == 2 else None
    if lane is not None:
        lane_bits, operation = lane
        return length, _vex_lane(lane_bits, operation, vvvv, reg, operand,
                                 bits, next_rip), False
    if map_id != 1:
        return None
    if opcode == 0xC2:
        scalar = prefix in (2, 3)
        if length >= len(window) or (scalar and bits != 128):
            return None
        return length + 1, _fp_mask_compare(reg, vvvv, operand, bits,
                                              64 if prefix in (1, 3) else 32,
                                              window[length], scalar, next_rip + 1), False
    if prefix == 1 and opcode == 0xF7:
        if bits != 128 or vvvv != 0 or operand[0] != "reg":
            return None
        return length, _call_method("_maskmovdqu", (reg, operand[1]), next_rip), True
    if prefix == 3 and opcode == 0xF0:
        if vvvv != 0 or operand[0] == "reg":
            return None
        return length, _vex_move(reg, operand, bits, False, True, next_rip), False
    move = VEX_PACKED_MOVES.get((prefix, opcode))
    if move is not None:
        if vvvv != 0:
            return None
        if (prefix, opcode) in VEX_NONTEMPORAL_STORES:
            if operand[0] == "reg":
                return None
            return length, _stream_store(reg, operand, bits, next_rip), True
        aligned, load = move
        return length, _vex_move(reg, operand, bits, aligned, load,
                                 next_rip), False
    if prefix in (2, 3) and opcode in (0x10, 0x11):
        if bits != 128 or (operand[0] != "reg" and vvvv != 0):
            return None
        return length, _vex_scalar_move(opcode, reg, vvvv, operand,
                                        32 if prefix == 2 else 64, next_rip), False
    if prefix in (0, 1) and opcode in (0x51, 0x58, 0x59, 0x5C, 0x5D, 0x5E,
                                       0x5F):
        if opcode == 0x51 and vvvv != 0:
            return None
        lane_bits = 32 if prefix == 0 else 64
        return length, _vex_fp(opcode, vvvv, reg, operand, bits, lane_bits,
                               next_rip), False
    if prefix in (2, 3) and opcode in (0x51, 0x58, 0x59, 0x5C, 0x5D, 0x5E, 0x5F):
        if bits != 128:
            return None
        return length, _vex_scalar_fp(opcode, reg, vvvv, operand,
                                      32 if prefix == 2 else 64, next_rip), False
    if prefix in (1, 3) and opcode in (0xD0, 0x7C, 0x7D):
        return length, _call_method("_vex_horizontal_fp",
                                    (opcode, reg, vvvv, operand, bits,
                                     32 if prefix == 3 else 64), next_rip), False
    lane = VEX_PACKED_LANES.get((prefix, opcode))
    if lane is not None:
        lane_bits, operation = lane
        return length, _vex_lane(lane_bits, operation, vvvv, reg, operand,
                                 bits, next_rip), False
    if prefix == 1 and opcode in PACKED_COUNT_SHIFTS:
        return length, _vex_count_shift(reg, vvvv, operand, bits,
                                        *PACKED_COUNT_SHIFTS[opcode], next_rip), False
    if prefix == 1 and opcode in (0x71, 0x72, 0x73):
        shift = VEX_IMMEDIATE_SHIFTS.get((opcode, reg & 7))
        if shift is None or operand[0] != "reg" or length >= len(window):
            return None
        return length + 1, _vex_shift(vvvv, operand[1], bits, *shift,
                                      window[length], next_rip + 1), False
    if opcode in _VEX_IMMEDIATE_FORMS:
        # These carry one imm8, which the ModRM decode above does not read.
        if length + 1 > len(window):
            return None
        return length + 1, _vex_delegate(window[0], address,
                                         next_rip + 1), False
    # Everything else in map 1 encodes its length with the ModRM byte alone.
    # Instead of duplicating each semantic, the handler runs the interpreter's
    # own decoder for it: the block keeps going, which is what the recompiler
    # needs, and the result cannot drift from the interpreter's.
    return length, _vex_delegate(window[0], address, next_rip), False


def _decode_escaped(window, address, length, rex, width, mandatory=0):
    """Decode the 0F forms in the subset: MOVZX/MOVSX and the multi-byte NOP."""
    if length >= len(window):
        return None
    second = window[length]
    length += 1
    if second == 0x1F:
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, _operand = decoded
        if reg & 7:
            return None
        return length, _nop, False
    if mandatory == 0x66 and second == 0x3A:
        if length >= len(window) or window[length] not in (0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x14, 0x15, 0x16, 0x17, 0x20, 0x21, 0x22, 0x40, 0x41, 0x42, 0x60, 0x61, 0x62, 0x63):
            return None
        third = window[length]
        decoded = _decode_modrm(window, length + 1, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        if length >= len(window):
            return None
        if third in (0x14, 0x15, 0x16, 0x17, 0x20, 0x21, 0x22):
            return length + 1, _sse_lane_transfer(third, reg, reg, operand, rex,
                                                  window[length], address + length + 1), False
        if 0x08 <= third <= 0x0B:
            return length + 1, _sse_round(third, reg, reg, operand, 128,
                                          window[length], address + length + 1), False
        if 0x60 <= third <= 0x63:
            return length + 1, _sse_string_compare(third, reg, operand, window[length],
                                                   64 if rex & 8 else 32,
                                                   address + length + 1), False
        if third == 0x0F:
            return length + 1, _sse_alignr(reg, operand, window[length],
                                           address + length + 1), False
        if third in (0x40, 0x41):
            return length + 1, _sse_dot(reg, reg, operand, 128, 32 if third == 0x40 else 64,
                                        window[length], address + length + 1), False
        if third != 0x42:
            bits = {0x0C: 32, 0x0D: 64, 0x0E: 16}[third]
            return length + 1, _sse_blend(reg, operand, bits, window[length],
                                          address + length + 1), False
        return length + 1, _sse_mpsad(reg, reg, operand, 128, window[length],
                                      address + length + 1), False
    if mandatory == 0x66 and second == 0x38:
        if length >= len(window) or window[length] not in (*range(12), 0x10, 0x14, 0x15, 0x17, 0x1C, 0x1D, 0x1E,
                                                      *PACKED_WIDEN_SIZES, 0x28, 0x29, 0x2A, 0x2B, 0x37, *range(0x38, 0x42)):
            return None
        third = window[length]
        decoded = _decode_modrm(window, length + 1, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        if third in (0x10, 0x14, 0x15):
            bits = {0x10: 8, 0x14: 32, 0x15: 64}[third]
            return length, _sse_blend(reg, operand, bits, None, address + length), False
        if third == 0x2A:
            if operand[0] == "reg":
                return None
            return length, _sse_load(reg, operand, 0, True, address + length), False
        if third == 0x17:
            return length, _sse_ptest(reg, operand, address + length), False
        if third in PACKED_WIDEN_SIZES:
            return length, _sse_widen(third, reg, operand, address + length), False
        if third in (0x28, 0x29, 0x2B, 0x37):
            kind = {0x28: ("muldq", 32), 0x29: ("eq", 64),
                    0x2B: ("pack_u", 32), 0x37: ("gt", 64)}[third]
            return length, _sse_lanewise(kind, reg, operand, address + length), False
        if third == 0x41:
            return length, _sse_minposuw(reg, operand, address + length), False
        if 0x38 <= third <= 0x40:
            kind = (("min_s", 8), ("min_s", 32), ("min_u", 16), ("min_u", 32),
                    ("max_s", 8), ("max_s", 32), ("max_u", 16), ("max_u", 32),
                    ("mul", 32))[third - 0x38]
            return length, _sse_lanewise(kind, reg, operand, address + length), False
        return length, _sse_ssse3(third, reg, operand, address + length), False
    if mandatory == 0xF3 and second in (0xB8, 0xBC, 0xBD):
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        return length, _count_bits(second, reg, operand, width,
                                   address + length), False
    if second in (0xBC, 0xBD) and not mandatory:
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        return length, _bit_scan(second, reg, operand, width,
                                 address + length), False
    if second in (0xA3, 0xAB, 0xB3, 0xBB, 0xBA) and not mandatory:
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        if second == 0xBA:
            if (reg & 7) < 4 or length + 1 > len(window):
                return None
            operation = ("bt", "bts", "btr", "btc")[(reg & 7) - 4]
            offset = ("imm", window[length])
            length += 1
        else:
            operation = {0xA3: "bt", 0xAB: "bts",
                         0xB3: "btr", 0xBB: "btc"}[second]
            offset = ("reg", reg)
        return length, _bit_test(operation, operand, offset, width,
                                 address + length), False
    if second in (0xA4, 0xA5, 0xAC, 0xAD):
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        if length + (1 if second in (0xA4, 0xAC) else 0) > len(window):
            return None
        if second in (0xA4, 0xAC):
            count = window[length]
            length += 1
        else:
            count = lambda cpu: cpu.regs["rcx"] & 0xFF
        kind = "shld" if second in (0xA4, 0xA5) else "shrd"
        handler = _double_shift(kind, reg, operand, count, width,
                                address + length)
        return length, handler, False
    if second in (0x10, 0x11, 0x12, 0x13, 0x16, 0x17, 0x28, 0x29, 0x57, 0x6F, 0x7F, 0x6E, 0x7E,
                  0xD7, 0xC2, 0xC4, 0xC5, 0xC6, 0x14, 0x15, 0x50, 0xEF, 0xFE, 0x76, 0x70, 0x71, 0x72, 0x73, 0x51, 0x58, 0x59, 0x5C, 0x5D, 0x5E, 0x5F,
                  0x2E, 0x2F, 0x5A, 0x5B, 0xE6, 0x2A, 0x2C, 0x2D, 0x2B, 0xE7, 0xF7) or second in _LANEWISE:
        return _decode_sse(window, address, length, rex, width, mandatory, second)
    if 0x40 <= second <= 0x4F or 0x90 <= second <= 0x9F or second == 0xAF:
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        next_rip = address + length
        if second == 0xAF:
            return length, _imul_two(reg, operand, width, next_rip), False
        if second >= 0x90:
            return length, _setcc(second & 0xF, operand, rex, next_rip), False
        handler = _cmovcc(second & 0xF, reg, operand, width, next_rip)
        return length, handler, False
    if 0x80 <= second <= 0x8F:
        if length + 4 > len(window):
            return None
        offset = int.from_bytes(window[length:length + 4], "little", signed=True)
        next_rip = address + length + 4
        target = (next_rip + offset) & MASK64
        return (length + 4, _branch(second & 0xF, next_rip, target, address),
                True)
    if second in _EXTEND:
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        source_width, signed = _EXTEND[second]
        if (source_width == 8 and operand[0] == "reg" and not rex
                and 4 <= operand[1] <= 7):
            return None                   # AH..BH encodings without a REX prefix
        handler = _extend(reg, operand, source_width, signed, width, address + length)
        return length, handler, False
    return None


def _decode_operand_forms(window, address, length, rex, opcode, width, mandatory=0):
    """Decode the ModRM-based instructions and the 0F escape."""
    if opcode == 0x0F:
        return _decode_escaped(window, address, length, rex, width, mandatory)
    if opcode in (0x86, 0x87):
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        next_rip = address + length
        if opcode == 0x86:
            return length, _xchg_byte(operand, reg, rex, next_rip), False
        return length, _xchg(operand, reg, width, next_rip), False
    if opcode == 0x8D:
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        if not _is_memory(operand):
            return None
        return length, _lea(reg, operand, width, address + length), False
    if opcode in (0x88, 0x8A):
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        next_rip = address + length
        if opcode == 0x88:
            return length, _mov_byte(operand, ("reg", reg), rex, next_rip), False
        return length, _mov_byte(("reg", reg), operand, rex, next_rip), False
    if opcode in _SUPPORTED_BYTE:
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        kind, source_is_reg = _SUPPORTED_BYTE[opcode]
        next_rip = address + length
        if kind == "test":
            return length, _alu_byte("test", operand, ("reg", reg), rex,
                                     next_rip), False
        if source_is_reg:
            return length, _alu_byte(kind, ("reg", reg), operand, rex,
                                     next_rip), False
        return length, _alu_byte(kind, operand, ("reg", reg), rex, next_rip), False
    if opcode in (0x89, 0x8B) or opcode in _SUPPORTED_BINARY:
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        next_rip = address + length
        if opcode == 0x89:
            return length, _mov(operand, ("reg", reg), width, next_rip), False
        if opcode == 0x8B:
            return length, _mov(("reg", reg), operand, width, next_rip), False
        kind, source_is_reg = _SUPPORTED_BINARY[opcode]
        if kind == "test":
            return length, _alu("test", operand, ("reg", reg), width, next_rip), False
        if source_is_reg:
            return length, _alu(kind, ("reg", reg), operand, width, next_rip), False
        return length, _alu(kind, operand, ("reg", reg), width, next_rip), False
    if opcode == 0x63:
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        return length, _movsxd(reg, operand, width, address + length), False
    if opcode in (0x69, 0x6B):
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        size = 4 if opcode == 0x69 else 1
        if length + size > len(window):
            return None
        immediate = int.from_bytes(window[length:length + size], "little",
                                   signed=True)
        length += size
        handler = _imul_three(reg, operand, immediate, width, address + length)
        return length, handler, False
    if opcode in (0xC1, 0xD1, 0xD3):
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        extension = reg & 7
        if extension not in (0, 1, 4, 5, 7):
            return None
        if opcode == 0xC1:
            if length + 1 > len(window):
                return None
            count = window[length]
            length += 1
        elif opcode == 0xD1:
            count = 1
        else:
            count = lambda cpu: cpu.regs["rcx"] & 0xFF
        return length, _shift(extension, operand, count, width,
                              address + length), False
    if opcode == 0xF7:
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        extension = reg & 7
        next_rip = address + length
        if extension == 0:
            if length + 4 > len(window):
                return None
            immediate = int.from_bytes(window[length:length + 4], "little",
                                       signed=True)
            length += 4
            return length, _test_immediate(operand, immediate, width,
                                           address + length), False
        if extension in (4, 5, 6, 7):
            return length, _mul_div(extension, operand, width, rex,
                                    next_rip), False
        if extension not in (2, 3):
            return None
        return length, _unary(extension, operand, width, next_rip), False
    if opcode in (0x80, 0xC0, 0xD0, 0xD2, 0xF6, 0xFE):
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        extension = reg & 7
        if opcode == 0x80:
            kind = _GROUP_IMM8.get(extension)
            if kind is None or length + 1 > len(window):
                return None
            immediate = window[length]
            length += 1
            handler = _alu_immediate_byte(kind, operand, immediate, rex,
                                          address + length)
            return length, handler, False
        if opcode == 0xFE:
            if extension not in (0, 1):
                return None
            handler = _inc_dec_byte(operand, extension == 0, rex,
                                    address + length)
            return length, handler, False
        if opcode == 0xF6:
            if extension == 0:
                if length + 1 > len(window):
                    return None
                immediate = window[length]
                length += 1
                return length, _test_immediate_byte(operand, immediate, rex,
                                                    address + length), False
            if extension in (4, 5):
                return length, _mul_div(extension, operand, 8, rex,
                                        address + length), False
            if extension not in (2, 3):
                return None
            return length, _unary_byte(extension, operand, rex,
                                       address + length), False
        if extension not in (4, 5, 7):
            return None
        if opcode == 0xC0:
            if length + 1 > len(window):
                return None
            count = window[length]
            length += 1
        elif opcode == 0xD0:
            count = 1
        else:
            count = lambda cpu: cpu.regs["rcx"] & 0xFF
        handler = _shift_byte(extension, operand, count, rex, address + length)
        return length, handler, False
    if opcode == 0x8F:
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        if reg & 7:
            return None
        return length, _pop_operand(operand, 64, address + length), False
    if opcode == 0xC6:
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        if reg & 7 or length + 1 > len(window):
            return None
        immediate = window[length]
        length += 1
        return length, _store_immediate_byte(operand, immediate, rex,
                                             address + length), False
    if opcode in (0x81, 0x83, 0xFF, 0xC7):
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        extension = reg & 7
        if opcode == 0xFF:
            next_rip = address + length
            if extension in (0, 1):
                handler = _inc_dec(operand, width, extension == 0, next_rip)
                return length, handler, False
            if extension == 2:
                return length, _call_operand(operand, 64, next_rip), True
            if extension == 4:
                return length, _jump_operand(operand, 64, next_rip), True
            if extension == 6:
                return length, _push_operand(operand, 64, next_rip), False
            return None
        if opcode in (0x81, 0x83):
            kind = _GROUP_IMM8.get(extension)
            size = 1 if opcode == 0x83 else 4
            if kind is None or length + size > len(window):
                return None
            immediate = int.from_bytes(window[length:length + size], "little",
                                       signed=True)
            length += size
            handler = _alu_immediate(kind, operand, immediate, width,
                                     address + length)
            return length, handler, False
        if extension != 0 or length + 4 > len(window):
            return None
        immediate = int.from_bytes(window[length:length + 4], "little",
                                   signed=True) & ((1 << width) - 1)
        length += 4
        handler = _store_immediate(operand, immediate, width, address + length)
        return length, handler, False
    return None


def _read_byte(cpu, operand, rex, next_rip):
    if operand[0] == "reg":
        return cpu._read_byte_reg(operand[1], rex)
    return int.from_bytes(cpu.memory.read(_address(cpu, operand, next_rip), 1),
                          "little")


def _write_byte(cpu, operand, value, rex, next_rip):
    if operand[0] == "reg":
        cpu._write_byte_reg(operand[1], value, rex)
        return
    cpu.memory.write(_address(cpu, operand, next_rip), bytes((value & 0xFF,)))


def _adx_scalar(reg, operand, width, flag, next_rip):
    def handler(cpu):
        cpu.rip = next_rip
        source = _read(cpu, operand, width, next_rip)
        total = cpu._read_reg(reg, width) + source + int(cpu.flags[flag])
        cpu._write_reg(reg, total & ((1 << width)-1), width)
        cpu.flags[flag] = bool(total >> width)
        return False
    return handler


def _movbe(reg, operand, width, load, next_rip):
    def handler(cpu):
        cpu.rip = next_rip
        size = width // 8
        address = _address(cpu, operand, next_rip)
        if load:
            cpu._write_reg(reg, int.from_bytes(cpu.memory.read(address, size), "big"), width)
        else:
            cpu.memory.write(address, cpu._read_reg(reg, width).to_bytes(size, "big"))
        return False
    return handler


def _crc_scalar(reg, operand, width, rex, next_rip):
    def handler(cpu):
        cpu.rip = next_rip
        source = (_read_byte(cpu, operand, rex, next_rip) if width == 8
                  else _read(cpu, operand, width, next_rip))
        result = cpu._crc32c(cpu._read_reg(reg, 32), source.to_bytes(width // 8, "little"))
        cpu._write_reg(reg, result, 32)
        return False
    return handler


def _guard_write(cpu, operand, width, next_rip):
    """Validate a memory destination before any flag changes, as the CPU does."""
    if operand[0] != "reg":
        cpu.memory.check_write(_address(cpu, operand, next_rip), width // 8)


def _shift(kind, destination, count, width, next_rip):
    def handler(cpu, _kind=kind, _d=destination, _c=count, _w=width, _n=next_rip):
        cpu.rip = _n
        value = _read(cpu, _d, _w, _n)
        _guard_write(cpu, _d, _w, _n)
        raw = _c(cpu) if callable(_c) else _c
        counted = raw & (0x3F if _w == 64 else 0x1F)
        if not counted:
            result = value
        elif _kind <= 1:
            result = cpu._rotate(_kind, value, counted, _w)
        else:
            result = cpu._shift(_kind, value, counted, _w)
        _write(cpu, _d, result, _w, _n)
        return False
    return handler


_STRING_OPCODES = (0xA4, 0xA5, 0xA6, 0xA7, 0xAA, 0xAB,
                   0xAC, 0xAD, 0xAE, 0xAF)


def _string(opcode, rex, prefix, start, next_rip):
    """MOVS/STOS/LODS/SCAS/CMPS, with REP/REPE/REPNE.

    A repeated form runs one element and leaves RIP on the instruction while
    the count is non-zero, exactly like the interpreter, so the step budget
    bounds the work and every differential test keeps comparing the same
    quantities: the block is cached, so a repetition costs a dispatch per
    element instead of a full decode.
    """
    byte_form = opcode in (0xA4, 0xA6, 0xAA, 0xAC, 0xAE)
    size = 1 if byte_form else (8 if rex & 8 else 4)
    bits = size * 8
    compares = opcode in (0xA6, 0xA7, 0xAE, 0xAF)
    repeat = prefix in (0xF2, 0xF3)

    def element(cpu, _o=opcode, _s=size, _b=bits, _byte=byte_form,
                _rex=rex):
        delta = -_s if cpu.df else _s
        if _o in (0xA4, 0xA5):                       # MOVS
            data = cpu.memory.read(cpu.regs["rsi"], _s)
            cpu.memory.write(cpu.regs["rdi"], data)
            cpu.regs["rsi"] = (cpu.regs["rsi"] + delta) & MASK64
            cpu.regs["rdi"] = (cpu.regs["rdi"] + delta) & MASK64
        elif _o in (0xAA, 0xAB):                     # STOS
            value = cpu._read_reg(0, _b)
            cpu.memory.write(cpu.regs["rdi"], value.to_bytes(_s, "little"))
            cpu.regs["rdi"] = (cpu.regs["rdi"] + delta) & MASK64
        elif _o in (0xAC, 0xAD):                     # LODS
            value = int.from_bytes(cpu.memory.read(cpu.regs["rsi"], _s),
                                   "little")
            if _byte:
                cpu._write_byte_reg(0, value, _rex)
            else:
                cpu._write_reg(0, value, _b)
            cpu.regs["rsi"] = (cpu.regs["rsi"] + delta) & MASK64
        elif _o in (0xAE, 0xAF):                     # SCAS
            value = int.from_bytes(cpu.memory.read(cpu.regs["rdi"], _s),
                                   "little")
            cpu._arithmetic("cmp", cpu._read_reg(0, _b), value, _b)
            cpu.regs["rdi"] = (cpu.regs["rdi"] + delta) & MASK64
        else:                                        # CMPS
            source = int.from_bytes(cpu.memory.read(cpu.regs["rsi"], _s),
                                    "little")
            target = int.from_bytes(cpu.memory.read(cpu.regs["rdi"], _s),
                                    "little")
            cpu._arithmetic("cmp", source, target, _b)
            cpu.regs["rsi"] = (cpu.regs["rsi"] + delta) & MASK64
            cpu.regs["rdi"] = (cpu.regs["rdi"] + delta) & MASK64

    def handler(cpu, _repeat=repeat, _prefix=prefix, _compares=compares,
                _n=next_rip, _element=element, _start=start):
        if not _repeat or cpu.regs["rcx"] == 0:
            cpu.rip = _n
            if _repeat:
                return False
            _element(cpu)
            return False
        _element(cpu)
        cpu.regs["rcx"] = (cpu.regs["rcx"] - 1) & MASK64
        repeat_more = True
        if cpu.regs["rcx"] == 0:
            repeat_more = False
        elif _compares:
            matched = cpu.flags["zf"]
            if ((_prefix == 0xF3 and not matched)
                    or (_prefix == 0xF2 and matched)):
                repeat_more = False
        cpu.rip = _start if repeat_more else _n
        return repeat_more
    return handler


def _bit_scan(second, destination, source, width, next_rip):
    """BSF/BSR. A zero source sets ZF and leaves the destination alone."""
    def handler(cpu, _s=second, _d=destination, _o=source, _w=width, _n=next_rip):
        cpu.rip = _n
        value = _read(cpu, _o, _w, _n)
        if value == 0:
            cpu.flags["zf"] = True
            return False
        if _s == 0xBC:
            result = (value & -value).bit_length() - 1
        else:
            result = value.bit_length() - 1
        cpu._write_reg(_d, result, _w)
        cpu.flags["zf"] = False
        return False
    return handler


def _count_bits(second, destination, source, width, next_rip):
    """POPCNT, TZCNT and LZCNT: the F3 forms of B8, BC and BD."""
    def handler(cpu, _s=second, _d=destination, _o=source, _w=width, _n=next_rip):
        cpu.rip = _n
        value = _read(cpu, _o, _w, _n) & ((1 << _w) - 1)
        if _s == 0xB8:
            result = value.bit_count()
            cpu.flags["cf"] = False
            cpu.flags["of"] = False
            cpu.flags["sf"] = False
            cpu.flags["pf"] = False
            cpu.flags["zf"] = result == 0
        elif _s == 0xBC:
            result = _w if value == 0 else (value & -value).bit_length() - 1
            cpu.flags["cf"] = value == 0
            cpu.flags["zf"] = result == 0
        else:
            result = _w if value == 0 else _w - value.bit_length()
            cpu.flags["cf"] = value == 0
            cpu.flags["zf"] = result == 0
        cpu._write_reg(_d, result, _w)
        return False
    return handler


def _bit_test(operation, destination, offset, width, next_rip):
    """BT/BTS/BTR/BTC on a register or on a memory bit string."""
    def handler(cpu, _k=operation, _d=destination, _o=offset, _w=width,
                _n=next_rip):
        cpu.rip = _n
        if _o[0] == "imm":
            offset_value = _o[1]
        else:
            offset_value = cpu._read_reg(_o[1], _w)
            if offset_value & (1 << (_w - 1)):
                offset_value -= 1 << _w
        size = _w // 8
        if _d[0] == "reg":
            address = None
            bit = offset_value & (_w - 1)
            value = cpu._read_reg(_d[1], _w)
        else:
            block, bit = divmod(offset_value, _w)
            address = (_address(cpu, _d, _n) + block * size) & MASK64
            value = int.from_bytes(cpu.memory.read(address, size), "little")
            if _k != "bt":
                cpu.memory.check_write(address, size)
        cpu.flags["cf"] = bool((value >> bit) & 1)
        if _k == "bt":
            return False
        if _k == "bts":
            value |= 1 << bit
        elif _k == "btr":
            value &= ~(1 << bit)
        else:
            value ^= 1 << bit
        value &= (1 << _w) - 1
        if address is None:
            cpu._write_reg(_d[1], value, _w)
        else:
            cpu.memory.write(address, value.to_bytes(size, "little"))
        return False
    return handler


def _double_shift(kind, register, operand, count, width, next_rip):
    """SHLD/SHRD: shift in bits of ``register`` behind the destination.

    A zero count leaves the destination and the flags alone; OF is defined
    only when the count is one. The formulas mirror the interpreter so the two
    engines cannot disagree about the result.
    """
    def handler(cpu, _k=kind, _r=register, _o=operand, _c=count, _w=width,
                _n=next_rip):
        cpu.rip = _n
        bits = (_c(cpu) if callable(_c) else _c) & (0x3F if _w == 64 else 0x1F)
        value = _read(cpu, _o, _w, _n)
        _guard_write(cpu, _o, _w, _n)
        if bits == 0:
            _write(cpu, _o, value, _w, _n)
            return False
        source = cpu._read_reg(_r, _w)
        mask = (1 << _w) - 1
        if _k == "shld":
            carry_bit = _w - bits
            result = ((value << bits) | (source >> carry_bit)) & mask
        else:
            carry_bit = bits - 1
            result = ((value >> bits) | (source << (_w - bits))) & mask
        sign = 1 << (_w - 1)
        cpu.flags["cf"] = bool((value >> carry_bit) & 1)
        cpu.flags["zf"] = result == 0
        cpu.flags["sf"] = bool(result & sign)
        cpu.flags["pf"] = (result & 0xFF).bit_count() % 2 == 0
        if bits == 1:
            cpu.flags["of"] = bool(result & sign) ^ bool(value & sign)
        _write(cpu, _o, result, _w, _n)
        return False
    return handler


def _imul_two(destination, source, width, next_rip):
    def handler(cpu, _d=destination, _s=source, _w=width, _n=next_rip):
        cpu.rip = _n
        left = cpu._as_signed(cpu._read_reg(_d, _w), _w)
        right = cpu._as_signed(_read(cpu, _s, _w, _n), _w)
        product = left * right
        minimum = -(1 << (_w - 1))
        maximum = (1 << (_w - 1)) - 1
        cpu._write_reg(_d, product, _w)
        cpu.flags["cf"] = cpu.flags["of"] = not minimum <= product <= maximum
        return False
    return handler


def _imul_three(register, source, immediate, width, next_rip):
    def handler(cpu, _r=register, _s=source, _i=immediate, _w=width, _n=next_rip):
        cpu.rip = _n
        left = cpu._as_signed(_read(cpu, _s, _w, _n), _w)
        product = left * _i
        minimum = -(1 << (_w - 1))
        maximum = (1 << (_w - 1)) - 1
        cpu._write_reg(_r, product, _w)
        cpu.flags["cf"] = cpu.flags["of"] = not minimum <= product <= maximum
        return False
    return handler


def _unary(extension, destination, width, next_rip):
    """NOT (2) leaves every flag alone; NEG (3) defines the arithmetic flags."""
    def handler(cpu, _e=extension, _d=destination, _w=width, _n=next_rip):
        cpu.rip = _n
        value = _read(cpu, _d, _w, _n)
        _guard_write(cpu, _d, _w, _n)
        if _e == 2:
            _write(cpu, _d, (~value) & ((1 << _w) - 1), _w, _n)
            return False
        result = (-value) & ((1 << _w) - 1)
        _write(cpu, _d, result, _w, _n)
        sign = 1 << (_w - 1)
        cpu.flags["cf"] = value != 0
        cpu.flags["of"] = value == sign
        cpu.flags["zf"] = result == 0
        cpu.flags["sf"] = bool(result & sign)
        cpu.flags["pf"] = (result & 0xFF).bit_count() % 2 == 0
        return False
    return handler

def _setcc(condition, destination, rex, next_rip):
    def handler(cpu, _code=condition, _d=destination, _rex=rex, _n=next_rip):
        cpu.rip = _n
        _guard_write(cpu, _d, 8, _n)
        taken = 1 if cpu._condition(_code, _n) else 0
        _write_byte(cpu, _d, taken, _rex, _n)
        return False
    return handler


def _cmovcc(condition, destination, source, width, next_rip):
    def handler(cpu, _code=condition, _d=destination, _s=source, _w=width, _n=next_rip):
        cpu.rip = _n
        value = _read(cpu, _s, _w, _n)
        if cpu._condition(_code, _n):
            cpu._write_reg(_d, value, _w)
        return False
    return handler


def _movsxd(register, source, width, next_rip):
    def handler(cpu, _r=register, _s=source, _w=width, _n=next_rip):
        cpu.rip = _n
        raw = _read(cpu, _s, 32, _n)
        if raw & 0x80000000:
            raw -= 1 << 32
        cpu._write_reg(_r, raw, _w)
        return False
    return handler

def _alu_byte(kind, destination, source, rex, next_rip):
    def handler(cpu, _k=kind, _d=destination, _s=source, _rex=rex, _n=next_rip):
        cpu.rip = _n
        result = cpu._arithmetic(_k, _read_byte(cpu, _d, _rex, _n),
                                 _read_byte(cpu, _s, _rex, _n), 8)
        if _k != "cmp" and _k != "test":
            _write_byte(cpu, _d, result, _rex, _n)
        return False
    return handler


def _mov_byte(destination, source, rex, next_rip):
    def handler(cpu, _d=destination, _s=source, _rex=rex, _n=next_rip):
        cpu.rip = _n
        value = _read_byte(cpu, _s, _rex, _n)
        _write_byte(cpu, _d, value, _rex, _n)
        return False
    return handler


def _mov_imm_byte(register, value, rex):
    def handler(cpu, _r=register, _v=value, _rex=rex):
        cpu._write_byte_reg(_r, _v, _rex)
        return False
    return handler


def _alu_immediate_byte(kind, destination, immediate, rex, next_rip):
    value = immediate & 0xFF

    def handler(cpu, _k=kind, _d=destination, _v=value, _rex=rex, _n=next_rip):
        cpu.rip = _n
        result = cpu._arithmetic(_k, _read_byte(cpu, _d, _rex, _n), _v, 8)
        if _k != "cmp":
            _write_byte(cpu, _d, result, _rex, _n)
        return False
    return handler


def _inc_dec_byte(destination, increment, rex, next_rip):
    def handler(cpu, _d=destination, _i=increment, _rex=rex, _n=next_rip):
        cpu.rip = _n
        carry = cpu.flags["cf"]
        result = cpu._arithmetic("add" if _i else "sub",
                                 _read_byte(cpu, _d, _rex, _n), 1, 8)
        cpu.flags["cf"] = carry
        _write_byte(cpu, _d, result, _rex, _n)
        return False
    return handler


def _unary_byte(extension, destination, rex, next_rip):
    def handler(cpu, _e=extension, _d=destination, _rex=rex, _n=next_rip):
        cpu.rip = _n
        value = _read_byte(cpu, _d, _rex, _n)
        if _e == 2:
            _write_byte(cpu, _d, (~value) & 0xFF, _rex, _n)
            return False
        result = (-value) & 0xFF
        _write_byte(cpu, _d, result, _rex, _n)
        cpu.flags["cf"] = value != 0
        cpu.flags["of"] = value == 0x80
        cpu.flags["zf"] = result == 0
        cpu.flags["sf"] = bool(result & 0x80)
        cpu.flags["pf"] = (result & 0xFF).bit_count() % 2 == 0
        return False
    return handler


def _shift_byte(kind, destination, count, rex, next_rip):
    def handler(cpu, _kind=kind, _d=destination, _c=count, _rex=rex, _n=next_rip):
        cpu.rip = _n
        value = _read_byte(cpu, _d, _rex, _n)
        raw = _c(cpu) if callable(_c) else _c
        counted = raw & 0x1F
        if not counted:
            result = value
        elif _kind <= 1:
            result = cpu._rotate(_kind, value, counted, 8)
        else:
            result = cpu._shift(_kind, value, counted, 8)
        _write_byte(cpu, _d, result, _rex, _n)
        return False
    return handler

def _jump_operand(operand, width, next_rip):
    """JMP r/m64: the target comes from a register or memory."""
    def handler(cpu, _o=operand, _w=width, _n=next_rip):
        cpu.rip = _n
        cpu.rip = _read(cpu, _o, _w, _n)
        return True
    return handler


def _call_operand(operand, width, next_rip):
    def handler(cpu, _o=operand, _w=width, _n=next_rip):
        cpu.rip = _n
        target = _read(cpu, _o, _w, _n)
        rsp = (cpu.regs["rsp"] - 8) & MASK64
        cpu.memory.write(rsp, _n.to_bytes(8, "little"))
        cpu.regs["rsp"] = rsp
        cpu.rip = target
        return True
    return handler


def _push_operand(operand, width, next_rip):
    def handler(cpu, _o=operand, _w=width, _n=next_rip):
        cpu.rip = _n
        value = _read(cpu, _o, _w, _n)
        rsp = (cpu.regs["rsp"] - 8) & MASK64
        cpu.memory.write(rsp, (value & MASK64).to_bytes(8, "little"))
        cpu.regs["rsp"] = rsp
        return False
    return handler


def _pop_operand(operand, width, next_rip):
    def handler(cpu, _o=operand, _w=width, _n=next_rip):
        cpu.rip = _n
        rsp = cpu.regs["rsp"]
        value = int.from_bytes(cpu.memory.read(rsp, 8), "little")
        _guard_write(cpu, _o, _w, _n)
        cpu.regs["rsp"] = (rsp + 8) & MASK64
        _write(cpu, _o, value, _w, _n)
        return False
    return handler



def _xlat(address32):
    def execute(cpu):
        address = (cpu.regs["rbx"] + (cpu.regs["rax"] & 0xFF)) & (
            0xFFFFFFFF if address32 else MASK64)
        cpu._write_byte_reg(0, cpu.memory.read(address, 1)[0], 0)
        return False
    return execute


def _accumulator_sign(opcode, width):
    """CBW/CWDE/CDQE (0x98) and CWD/CDQ/CQO (0x99)."""
    def handler(cpu, _op=opcode, _w=width):
        if _op == 0x98:
            if _w == 64:
                cpu._write_reg(0, cpu._sign_extend(cpu._read_reg(0, 32), 32, 64), 64)
            else:
                cpu._write_reg(0, cpu._sign_extend(cpu._read_reg(0, 16), 16, 32), 32)
            return False
        sign = 1 << (_w - 1)
        filled = ((1 << _w) - 1) if cpu._read_reg(0, _w) & sign else 0
        cpu._write_reg(2, filled, _w)
        return False
    return handler


def _test_immediate(destination, immediate, width, next_rip):
    value = immediate & ((1 << width) - 1)

    def handler(cpu, _d=destination, _v=value, _w=width, _n=next_rip):
        cpu.rip = _n
        cpu._arithmetic("test", _read(cpu, _d, _w, _n), _v, _w)
        return False
    return handler


def _xchg(destination, register, width, next_rip):
    """XCHG r/m, r reads both operands before writing either of them."""
    def handler(cpu, _d=destination, _r=register, _w=width, _n=next_rip):
        cpu.rip = _n
        memory_value = _read(cpu, _d, _w, _n)
        register_value = cpu._read_reg(_r, _w)
        _guard_write(cpu, _d, _w, _n)
        _write(cpu, _d, register_value, _w, _n)
        cpu._write_reg(_r, memory_value, _w)
        return False
    return handler


def _xchg_byte(destination, register, rex, next_rip):
    def handler(cpu, _d=destination, _r=register, _rex=rex, _n=next_rip):
        cpu.rip = _n
        memory_value = _read_byte(cpu, _d, _rex, _n)
        register_value = cpu._read_byte_reg(_r, _rex)
        _guard_write(cpu, _d, 8, _n)
        _write_byte(cpu, _d, register_value, _rex, _n)
        cpu._write_byte_reg(_r, memory_value, _rex)
        return False
    return handler


def _mul_div(extension, source, width, rex, next_rip):
    """One-operand MUL/IMUL and DIV/IDIV with the interpreter's semantics."""
    def handler(cpu, _e=extension, _s=source, _w=width, _rex=rex, _n=next_rip):
        cpu.rip = _n
        value = _read_byte(cpu, _s, _rex, _n) if _w == 8 else _read(cpu, _s, _w, _n)
        if _w == 8:
            accumulator = cpu._read_byte_reg(0, _rex)
            if _e == 4:
                product = accumulator * value
                overflow = product > 0xff
            else:
                product = (cpu._as_signed(accumulator, 8)
                           * cpu._as_signed(value, 8))
                overflow = not -0x80 <= product <= 0x7f
            cpu.regs["rax"] = (cpu.regs["rax"] & ~0xffff) | (product & 0xffff)
            cpu.flags["cf"] = cpu.flags["of"] = overflow
            return False
        if _e in (4, 5):
            accumulator = cpu._read_reg(0, _w)
            if _e == 4:
                product = accumulator * value
                overflow = product > (1 << _w) - 1
            else:
                product = (cpu._as_signed(accumulator, _w)
                           * cpu._as_signed(value, _w))
                overflow = not -(1 << (_w - 1)) <= product <= (1 << (_w - 1)) - 1
            cpu._write_reg(0, product, _w)
            cpu._write_reg(2, product >> _w, _w)
            cpu.flags["cf"] = cpu.flags["of"] = overflow
            return False
        dividend = (cpu._read_reg(2, _w) << _w) | cpu._read_reg(0, _w)
        if _e == 6:
            if value == 0:
                raise DivideError("division by zero")
            quotient, remainder = divmod(dividend, value)
            if quotient > (1 << _w) - 1:
                raise DivideError("unsigned quotient does not fit")
        else:
            divisor = cpu._as_signed(value, _w)
            if divisor == 0:
                raise DivideError("division by zero")
            if dividend & (1 << (2 * _w - 1)):
                dividend -= 1 << (2 * _w)
            magnitude = abs(dividend) // abs(divisor)
            quotient = (-magnitude if (dividend < 0) != (divisor < 0)
                        else magnitude)
            if not -(1 << (_w - 1)) <= quotient <= (1 << (_w - 1)) - 1:
                raise DivideError("signed quotient does not fit")
            remainder = dividend - quotient * divisor
        cpu._write_reg(0, quotient, _w)
        cpu._write_reg(2, remainder, _w)
        return False
    return handler


# --- 128-bit vector data movement -------------------------------------------

VECTOR_OPCODES = (0x10, 0x11, 0x28, 0x29, 0x57, 0x6F, 0x7F)


def _vector_read(cpu, operand, next_rip, aligned):
    if operand[0] == "reg":
        return cpu.xmm[f"xmm{operand[1]}"]
    address = _address(cpu, operand, next_rip)
    if aligned and address & 15:
        raise MemoryFault(
            f"unaligned 128-bit SIMD memory operand at {address:#x}")
    return int.from_bytes(cpu.memory.read(address, 16), "little")


def _vector_write(cpu, operand, value, next_rip, aligned):
    if operand[0] == "reg":
        cpu.xmm[f"xmm{operand[1]}"] = value
        return
    address = _address(cpu, operand, next_rip)
    if aligned and address & 15:
        raise MemoryFault(
            f"unaligned 128-bit SIMD memory operand at {address:#x}")
    cpu.memory.write(address, (value & ((1 << 128) - 1)).to_bytes(16, "little"))


def _sse_load(reg, operand, scalar, aligned, next_rip):
    def handler(cpu, _r=reg, _o=operand, _s=scalar, _a=aligned, _n=next_rip):
        cpu.rip = _n
        if not _s:
            cpu.xmm[f"xmm{_r}"] = _vector_read(cpu, _o, _n, _a)
            return False
        mask = (1 << _s) - 1
        if _o[0] == "reg":
            value = cpu.xmm[f"xmm{_o[1]}"] & mask
            cpu.xmm[f"xmm{_r}"] = (cpu.xmm[f"xmm{_r}"] & ~mask) | value
        else:
            address = _address(cpu, _o, _n)
            cpu.xmm[f"xmm{_r}"] = int.from_bytes(
                cpu.memory.read(address, _s // 8), "little")
        return False
    return handler


def _sse_store(reg, operand, scalar, aligned, next_rip):
    def handler(cpu, _r=reg, _o=operand, _s=scalar, _a=aligned, _n=next_rip):
        cpu.rip = _n
        if not _s:
            _vector_write(cpu, _o, cpu.xmm[f"xmm{_r}"], _n, _a)
            return False
        mask = (1 << _s) - 1
        value = cpu.xmm[f"xmm{_r}"] & mask
        if _o[0] == "reg":
            cpu.xmm[f"xmm{_o[1]}"] = (cpu.xmm[f"xmm{_o[1]}"] & ~mask) | value
        else:
            cpu.memory.write(_address(cpu, _o, _n), value.to_bytes(_s // 8, "little"))
        return False
    return handler


def _sse_xor(reg, operand, next_rip):
    def handler(cpu, _r=reg, _o=operand, _n=next_rip):
        cpu.rip = _n
        cpu.xmm[f"xmm{_r}"] ^= _vector_read(cpu, _o, _n, False)
        return False
    return handler


_LANEWISE = {
    0x54: ("and", 128), 0x55: ("andn", 128), 0x56: ("or", 128),
    0x57: ("xor", 128), 0xDB: ("and", 128), 0xDF: ("andn", 128),
    0xEB: ("or", 128), 0xEF: ("xor", 128),
    0xFC: ("add", 8), 0xFD: ("add", 16), 0xFE: ("add", 32),
    0xD4: ("add", 64), 0xF8: ("sub", 8), 0xF9: ("sub", 16),
    0xFA: ("sub", 32), 0xFB: ("sub", 64),
    0x74: ("eq", 8), 0x75: ("eq", 16), 0x76: ("eq", 32),
    0x64: ("gt", 8), 0x65: ("gt", 16), 0x66: ("gt", 32),
    0xDA: ("min_u", 8), 0xDE: ("max_u", 8),
    0xEA: ("min_s", 16), 0xEE: ("max_s", 16),
    0xE0: ("avg", 8), 0xE3: ("avg", 16),
    0xEC: ("sat_add", 8), 0xED: ("sat_add", 16),
    0xDC: ("sat_addu", 8), 0xDD: ("sat_addu", 16),
    0xE8: ("sat_sub", 8), 0xE9: ("sat_sub", 16),
    0xD8: ("sat_subu", 8), 0xD9: ("sat_subu", 16),
    0xD5: ("mullo", 16), 0xE4: ("mulhi_u", 16), 0xE5: ("mulhi_s", 16),
    0xF4: ("muludq", 32), 0xF5: ("maddwd", 16), 0xF6: ("sadbw", 8),
    0xD1: ("shift_right", 16), 0xD2: ("shift_right", 32), 0xD3: ("shift_right", 64),
    0xE1: ("shift_arith", 16), 0xE2: ("shift_arith", 32),
    0xF1: ("shift_left", 16), 0xF2: ("shift_left", 32), 0xF3: ("shift_left", 64),
    0x63: ("pack_s", 16), 0x67: ("pack_u", 16), 0x6B: ("pack_s", 32),
    0x60: ("unpack_l", 8), 0x61: ("unpack_l", 16),
    0x62: ("unpack_l", 32), 0x6C: ("unpack_l", 64),
    0x68: ("unpack_h", 8), 0x69: ("unpack_h", 16),
    0x6A: ("unpack_h", 32), 0x6D: ("unpack_h", 64),
}


def _decode_sse(window, address, length, rex, width, mandatory, second):
    """Vector moves, PXOR/PADDD/PCMPEQD/PSHUFD and MOVD/MOVQ/PMOVMSKB."""
    if second in (0x2B, 0xE7, 0xF7):
        if mandatory not in ((0, 0x66) if second == 0x2B else (0x66,)):
            return None
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        next_rip = address + length
        if second == 0xF7:
            if operand[0] != "reg":
                return None
            return length, _call_method("_maskmovdqu", (reg, operand[1]), next_rip), True
        if operand[0] == "reg":
            return None
        return length, _stream_store(reg, operand, 128, next_rip), True
    if (mandatory, second) in ((0xF3, 0x12), (0xF3, 0x16), (0xF2, 0x12)):
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        next_rip = address + length
        kind = 2 if mandatory == 0xF2 else int(second == 0x16)

        def duplicate(cpu):
            cpu.rip = next_rip
            value = (cpu.xmm[f"xmm{operand[1]}"] if operand[0] == "reg"
                     else _read(cpu, operand, 64 if kind == 2 else 128, next_rip))
            cpu.xmm[f"xmm{reg}"] = cpu._xmm_duplicate(value, kind)
            return False

        return length, duplicate, False
    if second in (0x12, 0x13, 0x16, 0x17):
        if mandatory not in (0, 0x66):
            return None
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        store = second in (0x13, 0x17)
        high = second in (0x16, 0x17)
        if operand[0] == "reg" and (mandatory or store):
            return None
        next_rip = address + length

        def half_move(cpu):
            cpu.rip = next_rip
            name = f"xmm{reg}"
            if store:
                _write(cpu, operand, cpu.xmm[name] >> (64 if high else 0), 64, next_rip)
            else:
                value = (cpu.xmm[f"xmm{operand[1]}"] >> (0 if high else 64)
                         if operand[0] == "reg" else _read(cpu, operand, 64, next_rip))
                cpu.xmm[name] = cpu._merge_lane(cpu.xmm[name], value, 64, high=high)
            return False

        # A store may overwrite subsequent decoded instructions. End this
        # block at the store so the next lookup sees the write-hook invalidation.
        return length, half_move, store
    if second in (0x71, 0x72, 0x73):
        if mandatory != 0x66:
            return None
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        if operand[0] != "reg" or length >= len(window):
            return None
        extension = reg & 7
        count = window[length]
        bits = {0x71: 16, 0x72: 32, 0x73: 64}[second]
        if second == 0x73 and extension in (3, 7):
            bits, count = 128, count * 8
            kind = "right" if extension == 3 else "left"
        else:
            kind = {2: "right", 4: "arith", 6: "left"}.get(extension)
            if kind is None or (second == 0x73 and extension == 4):
                return None

        def shift(cpu):
            cpu.rip = address + length + 1
            name = f"xmm{operand[1]}"
            cpu.xmm[name] = cpu._xmm_lane_shift(cpu.xmm[name], bits, count, kind)
            return False

        return length + 1, shift, False
    if second in (0xC4, 0xC5):
        if mandatory != 0x66:
            return None
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        if length >= len(window) or (second == 0xC5 and operand[0] != "reg"):
            return None
        lane = window[length] & 7
        next_rip = address + length + 1

        def word_lane(cpu):
            cpu.rip = next_rip
            shift = 16 * lane
            if second == 0xC4:
                value = _read(cpu, operand, 16, next_rip)
                name = f"xmm{reg}"
                cpu.xmm[name] = (cpu.xmm[name] & ~(0xFFFF << shift)) | (value << shift)
            else:
                value = (cpu.xmm[f"xmm{operand[1]}"] >> shift) & 0xFFFF
                cpu._write_reg(reg, value, 32)
            return False

        return length + 1, word_lane, False
    if second == 0xC6:
        if mandatory not in (0, 0x66):
            return None
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        if length >= len(window):
            return None
        immediate = window[length]
        next_rip = address + length + 1

        def fp_shuffle(cpu):
            cpu.rip = next_rip
            name = f"xmm{reg}"
            source = _vector_read(cpu, operand, next_rip, False)
            shuffle = cpu._shuffle_pd if mandatory == 0x66 else cpu._shuffle_ps
            cpu.xmm[name] = shuffle(cpu.xmm[name], source, immediate)
            return False

        return length + 1, fp_shuffle, False
    if second in (0x14, 0x15, 0x50):
        if mandatory not in (0, 0x66):
            return None
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        bits = 64 if mandatory == 0x66 else 32
        if second == 0x50:
            if operand[0] != "reg":
                return None
            return length, _sse_movmskb(reg, operand, bits, address + length), False
        return length, _sse_lanewise(("unpack_h" if second == 0x15 else "unpack_l", bits),
                                    reg, operand, address + length), False
    if second in (0x6E, 0x7E, 0xD7):
        if mandatory != 0x66:
            return None
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        next_rip = address + length
        if second == 0xD7:
            if operand[0] != "reg":
                return None
            return length, _sse_movmskb(reg, operand, 8, next_rip), False
        return (length, _sse_movd(reg, operand, width, second == 0x7E,
                                  next_rip), False)
    if second in (0x5A, 0x5B, 0xE6, 0x2A, 0x2C, 0x2D):
        if second == 0x5A:
            if mandatory not in (0, 0x66, 0xF2, 0xF3):
                return None
        elif second == 0x5B:
            if mandatory not in (0, 0x66, 0xF3):
                return None
        elif second == 0xE6:
            if mandatory not in (0x66, 0xF2, 0xF3):
                return None
        elif mandatory not in (0xF2, 0xF3):
            return None
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        next_rip = address + length
        if second == 0x5A and mandatory in (0, 0x66):
            return (length, _call_method("_convert_packed_fp_precision",
                                         (operand, reg, mandatory == 0), next_rip), False)
        if second == 0x5A:
            widths = (32, 64) if mandatory == 0xF3 else (64, 32)
            return (length, _call_method("_convert_fp_precision",
                                         (operand, reg) + widths, next_rip),
                    False)
        if second == 0x5B:
            if mandatory == 0:
                return (length, _call_method("_convert_packed_int_to_float",
                                             (operand, reg, 32, 32), next_rip), False)
            return (length, _call_method("_convert_packed_float_to_int",
                                         (operand, reg, 32, 32, mandatory == 0xF3),
                                         next_rip), False)
        if second == 0xE6:
            return (length, _call_method("_convert_dword_double",
                                         (operand, reg, mandatory == 0xF3,
                                          mandatory == 0x66), next_rip), False)
        fp_width = 64 if mandatory == 0xF2 else 32
        register_width = 64 if rex & 8 else 32
        if second == 0x2A:
            return (length, _call_method("_convert_int_to_fp",
                                         (operand, reg, register_width,
                                          fp_width), next_rip), False)
        return (length, _call_method("_convert_fp_to_int",
                                     (operand, reg, fp_width, register_width,
                                      second == 0x2C), next_rip), False)
    if second in (0x51, 0x58, 0x59, 0x5C, 0x5D, 0x5E, 0x5F):
        if mandatory not in (0, 0x66, 0xF2, 0xF3):
            return None
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        fp_width = 64 if mandatory in (0x66, 0xF2) else 32
        scalar = mandatory in (0xF2, 0xF3)
        return (length, _fp_arithmetic(second, operand, reg, fp_width, scalar,
                                       address + length), False)
    if second == 0xC2:
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        if length >= len(window):
            return None
        return length + 1, _fp_mask_compare(reg, None, operand, 128,
                                              64 if mandatory in (0x66, 0xf2) else 32,
                                              window[length], mandatory in (0xf2, 0xf3),
                                              address + length + 1), False
    if second in (0x2E, 0x2F):
        if mandatory not in (0, 0x66):
            return None
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        fp_width = 64 if mandatory == 0x66 else 32
        return (length, _fp_compare_handler(operand, reg, fp_width,
                                            address + length), False)
    if second in _LANEWISE or second == 0x70:
        if 0x54 <= second <= 0x57:
            if mandatory not in (0, 0x66):
                return None
        elif second == 0x70:
            if mandatory not in (0x66, 0xF2, 0xF3):
                return None
        elif mandatory != 0x66:
            return None
        decoded = _decode_modrm(window, length, rex)
        if decoded is None:
            return None
        length, reg, operand = decoded
        if second == 0x70:
            if length + 1 > len(window):
                return None
            immediate = window[length]
            length += 1
            return (length, _sse_shuffle(reg, operand, immediate,
                                         address + length, mandatory), False)
        return (length, _sse_lanewise(_LANEWISE[second], reg, operand,
                                      address + length), False)
    store = second == 0x11 or second == 0x29 or second == 0x7F
    aligned = second in (0x28, 0x29)
    scalar = 0
    if second in (0x10, 0x11):
        if mandatory == 0xF3:
            scalar = 32
        elif mandatory == 0xF2:
            scalar = 64
        elif mandatory not in (0, 0x66):
            return None
    elif second in (0x28, 0x29):
        if mandatory not in (0, 0x66):
            return None
    elif second in (0x6F, 0x7F):
        if mandatory == 0x66:
            aligned = True
        elif mandatory != 0xF3:
            return None
    elif mandatory not in (0, 0x66):
        return None
    decoded = _decode_modrm(window, length, rex)
    if decoded is None:
        return None
    length, reg, operand = decoded
    next_rip = address + length
    if second == 0x57:
        return length, _sse_xor(reg, operand, next_rip), False
    if store:
        return length, _sse_store(reg, operand, scalar, aligned, next_rip), False
    return length, _sse_load(reg, operand, scalar, aligned, next_rip), False


def _sse_alignr(reg, operand, immediate, next_rip):
    def handler(cpu):
        cpu.rip = next_rip
        source = _vector_read(cpu, operand, next_rip, False)
        cpu.xmm[f"xmm{reg}"] = cpu._xmm_alignr(
            cpu.xmm[f"xmm{reg}"], source, immediate)
        return False

    return handler


def _sse_blend(reg, operand, bits, immediate, next_rip):
    def handler(cpu):
        cpu.rip = next_rip
        source = _vector_read(cpu, operand, next_rip, False)
        left = cpu.xmm[f"xmm{reg}"]
        control = cpu.xmm["xmm0"] if immediate is None else immediate
        cpu.xmm[f"xmm{reg}"] = cpu._xmm_blend(
            left, source, control, bits, variable=immediate is None)
        return False

    return handler


def _sse_string_compare(opcode, reg, operand, immediate, width, next_rip, *, vex=False):
    def handler(cpu):
        cpu.rip = next_rip
        cpu._packed_string_compare(opcode, reg, _guest_operand(cpu, operand, next_rip),
                                    immediate, width, vex=vex)
        return False

    return handler


def _vex_test_flags(opcode, reg, operand, bits, next_rip):
    def handler(cpu):
        cpu.rip = next_rip
        cpu._vex_test_flags(opcode, reg, _guest_operand(cpu, operand, next_rip), bits)
        return False

    return handler


def _vex_sign_mask(reg, source, bits, lane_bits, next_rip):
    def handler(cpu):
        cpu.rip = next_rip
        cpu._vex_sign_mask(reg, source, bits, lane_bits)
        return False

    return handler


def _vex_shuffle(kind, reg, first, operand, bits, immediate, next_rip):
    def handler(cpu):
        cpu.rip = next_rip
        cpu._vex_shuffle(kind, reg, first, _guest_operand(cpu, operand, next_rip),
                         bits, immediate)
        return False

    return handler


def _vex_broadcast(reg, operand, bits, lane_bits, next_rip):
    def handler(cpu):
        cpu.rip = next_rip
        cpu._vex_broadcast(reg, _guest_operand(cpu, operand, next_rip), bits, lane_bits)
        return False

    return handler


def _vex_masked_move(reg, first, operand, bits, lane_bits, store, next_rip):
    def handler(cpu):
        cpu.rip = next_rip
        cpu._vex_masked_move(reg, first, _guest_operand(cpu, operand, next_rip),
                             bits, lane_bits, store)
        return False

    return handler


def _vex_permute(opcode, reg, first, operand, bits, immediate, next_rip, variable):
    def handler(cpu):
        cpu.rip = next_rip
        cpu._vex_permute(opcode, reg, first, _guest_operand(cpu, operand, next_rip),
                         bits, immediate, variable=variable)
        return False

    return handler


def _vex_lane128(opcode, reg, first, operand, immediate, next_rip):
    def handler(cpu):
        cpu.rip = next_rip
        cpu._vex_lane128(opcode, reg, first, _guest_operand(cpu, operand, next_rip), immediate)
        return False

    return handler


def _sse_lane_transfer(opcode, reg, first, operand, rex, immediate, next_rip, *, vex=False):
    def handler(cpu):
        cpu.rip = next_rip
        cpu._lane_transfer_3a(opcode, reg, first, _guest_operand(cpu, operand, next_rip),
                              rex, immediate, vex=vex)
        return False

    return handler


def _sse_round(opcode, reg, first, operand, bits, immediate, next_rip, *, vex=False):
    def handler(cpu):
        cpu.rip = next_rip
        cpu._round_vector(opcode, reg, first, _guest_operand(cpu, operand, next_rip),
                          bits, immediate, vex=vex)
        return False

    return handler


def _sse_dot(reg, first, operand, bits, lane_bits, immediate, next_rip, *, vex=False):
    def handler(cpu):
        cpu.rip = next_rip
        source = cpu._read_vex_operand(_guest_operand(cpu, operand, next_rip),
                                       bits, aligned=False)
        left = cpu._read_vector(first, bits)
        result = cpu._lane128_binary(
            lambda a, b: cpu._xmm_dot_product(a, b, immediate, lane_bits),
            left, source, bits)
        if vex:
            cpu._write_vector(reg, result, bits)
        else:
            cpu.xmm[f"xmm{reg}"] = result
        return False

    return handler


def _sse_mpsad(reg, first, operand, bits, immediate, next_rip, *, vex=False):
    def handler(cpu):
        cpu.rip = next_rip
        source = cpu._read_vex_operand(_guest_operand(cpu, operand, next_rip),
                                       bits, aligned=False)
        left = cpu._read_vector(first, bits)
        result = cpu._packed_mpsad(left, source, immediate, bits)
        if vex:
            cpu._write_vector(reg, result, bits)
        else:
            cpu.xmm[f"xmm{reg}"] = result
        return False

    return handler


def _sse_minposuw(reg, operand, next_rip, *, vex=False):
    def handler(cpu):
        cpu.rip = next_rip
        source = _vector_read(cpu, operand, next_rip, False)
        result = cpu._xmm_minposuw(source)
        if vex:
            cpu._write_vector(reg, result, 128)
        else:
            cpu.xmm[f"xmm{reg}"] = result
        return False
    return handler


def _sse_ptest(reg, operand, next_rip):
    def handler(cpu):
        cpu.rip = next_rip
        source = _vector_read(cpu, operand, next_rip, True)
        cpu._ptest(reg, source)
        return False
    return handler


def _sse_ssse3(opcode, reg, operand, next_rip):
    bits = 32 if opcode in (2, 6) else 16
    subtract = opcode >= 5
    saturate = opcode in (3, 7)

    def handler(cpu):
        cpu.rip = next_rip
        source = _vector_read(cpu, operand, next_rip, False)
        name = f"xmm{reg}"
        if opcode == 0:
            cpu.xmm[name] = cpu._xmm_pshufb(cpu.xmm[name], source)
        elif opcode == 4:
            cpu.xmm[name] = cpu._xmm_pmaddubsw(cpu.xmm[name], source)
        elif opcode in (8, 9, 10):
            cpu.xmm[name] = cpu._xmm_psign(cpu.xmm[name], source, 8 << (opcode - 8))
        elif opcode == 11:
            cpu.xmm[name] = cpu._xmm_pmulhrsw(cpu.xmm[name], source)
        elif opcode in (0x1C, 0x1D, 0x1E):
            cpu.xmm[name] = cpu._packed_abs(source, 8 << (opcode - 0x1C))
        else:
            cpu.xmm[name] = cpu._xmm_horizontal(cpu.xmm[name], source, bits,
                                                subtract=subtract, saturate=saturate)
        return False
    return handler


def _sse_widen(opcode, reg, operand, next_rip, vex_bits=0):
    """Read precisely the narrow source width, not an entire XMM memory span."""
    total_bits = vex_bits or 128
    source_bits, target_bits = PACKED_WIDEN_SIZES[opcode]
    size = (total_bits // target_bits) * source_bits // 8
    signed = opcode < 0x30

    def handler(cpu):
        cpu.rip = next_rip
        source = (cpu.xmm[f"xmm{operand[1]}"] if operand[0] == "reg" else
                  int.from_bytes(cpu.memory.read(_address(cpu, operand, next_rip), size), "little"))
        result = cpu._packed_widen(source, source_bits, target_bits, signed, total_bits)
        if vex_bits:
            cpu._write_vector(reg, result, vex_bits)
        else:
            cpu.xmm[f"xmm{reg}"] = result
        return False

    return handler


def _sse_lanewise(kind, reg, operand, next_rip):
    """Packed logical and wrapping integer operations: no scalar flags."""
    operation, bits = kind

    def handler(cpu, _k=operation, _b=bits, _r=reg, _o=operand, _n=next_rip):
        cpu.rip = _n
        source = _vector_read(cpu, _o, _n, False)
        register = f"xmm{_r}"
        if _k in ("min_u", "max_u", "min_s", "max_s"):
            result = cpu._xmm_lane_minmax(cpu.xmm[register], source, _b,
                                         signed=_k.endswith("_s"),
                                         maximum=_k.startswith("max"))
        elif _k.startswith("sat_"):
            result = cpu._xmm_lane_saturate(cpu.xmm[register], source, _b, _k[4:])
        elif _k.startswith("shift_"):
            result = cpu._xmm_lane_shift(cpu.xmm[register], _b,
                                         source & ((1 << 64)-1), _k[6:])
        elif _k == "avg":
            result = cpu._xmm_average(cpu.xmm[register], source, _b)
        elif _k in ("mullo", "mulhi_u", "mulhi_s"):
            result = cpu._xmm_multiply_words(cpu.xmm[register], source,
                                             high=_k != "mullo", signed=_k == "mulhi_s")
        elif _k in ("unpack_l", "unpack_h"):
            result = cpu._xmm_unpack(cpu.xmm[register], source, _b, _k == "unpack_h")
        elif _k in ("pack_s", "pack_u"):
            result = cpu._xmm_pack(cpu.xmm[register], source, _b, _k == "pack_s")
        elif _k in ("muludq", "muldq", "maddwd", "sadbw"):
            combine = {"muludq": cpu._xmm_multiply_unsigned_dwords,
                       "muldq": cpu._xmm_multiply_signed_dwords,
                       "maddwd": cpu._xmm_madd_words,
                       "sadbw": cpu._xmm_sad_bytes}[_k]
            result = combine(cpu.xmm[register], source)
        else:
            result = cpu._xmm_lane_combine(cpu.xmm[register], source, _b, _k)
        cpu.xmm[register] = result
        return False
    return handler


def _sse_shuffle(reg, operand, immediate, next_rip, mandatory):
    def handler(cpu):
        cpu.rip = next_rip
        source = _vector_read(cpu, operand, next_rip, False)
        result = (cpu._xmm_shuffle_dwords(source, immediate) if mandatory == 0x66
                  else cpu._xmm_shuffle_words(source, immediate, high=mandatory == 0xF3))
        cpu.xmm[f"xmm{reg}"] = result
        return False
    return handler


def _sse_movd(reg, operand, width, store, next_rip):
    """MOVD/MOVQ between a vector register and a GPR or memory."""

    def handler(cpu, _r=reg, _o=operand, _w=width, _s=store, _n=next_rip):
        cpu.rip = _n
        mask = (1 << _w) - 1
        if _s:
            _write(cpu, _o, cpu.xmm[f"xmm{_r}"] & mask, _w, _n)
        else:
            cpu.xmm[f"xmm{_r}"] = _read(cpu, _o, _w, _n) & mask
        return False
    return handler


def _sse_movmskb(register, operand, bits, next_rip):
    def handler(cpu, _r=register, _o=operand, _b=bits, _n=next_rip):
        cpu.rip = _n
        source = cpu.xmm[f"xmm{_o[1]}"]
        cpu._write_reg(_r, cpu._xmm_sign_mask(source, 128 // _b, _b), 32)
        return False
    return handler


def _fp_mask_compare(reg, first, operand, bits, width, immediate, scalar, next_rip):
    def handler(cpu):
        cpu.rip = next_rip
        cpu._fp_mask_compare(_guest_operand(cpu, operand, next_rip), reg, first,
                             width, bits, immediate, scalar)
        return False
    return handler


def _fp_arithmetic(operation, operand, reg, width, scalar, next_rip):
    """Floating-point SQRT/ADD/MUL/SUB/MIN/DIV/MAX.

    The interpreter's own helpers are reused on purpose: the work is Python
    float arithmetic in both cases, so sharing the code guarantees the same
    rounding, NaN and divide-by-zero behavior instead of approximating it.
    """

    def handler(cpu, _op=operation, _o=operand, _r=reg, _w=width,
                _s=scalar, _n=next_rip):
        cpu.rip = _n
        guest = _guest_operand(cpu, _o, _n)
        if _s:
            cpu._scalar_fp_arithmetic(_op, guest, _r, _w)
        else:
            cpu._packed_fp_arithmetic(_op, guest, _r, _w)
        return False
    return handler


_VEX_IMMEDIATE_FORMS = (0x70, 0x71, 0x72, 0x73, 0xC4, 0xC5, 0xC6)


def _vex_delegate(prefix_byte, start, next_rip):
    """Run one VEX instruction through the interpreter's own decoder."""
    def handler(cpu, _p=prefix_byte, _s=start, _n=next_rip):
        # _step_vex is entered with RIP already past the prefix byte, and it
        # resolves a RIP-relative operand against that same position, so the
        # delegate starts one byte in and restores the instruction start only
        # when it faults.
        cpu.rip = _s + 1
        try:
            cpu._step_vex(_p, _s)
        except Exception:
            cpu.rip = _s
            raise
        cpu.rip = _n
        return False
    return handler


def _bmi_flags(kind, dest, other, operand, width, next_rip):
    """Compile scalar flag-changing operands, not a byte decoder."""
    def handler(cpu, _k=kind, _d=dest, _v=other, _o=operand, _w=width, _n=next_rip):
        cpu.rip = _n
        cpu._bmi_flags(_k, _d, _v, _guest_operand(cpu, _o, _n), _w)
        return False
    return handler


def _bmi2_neutral(kind, dest, other, operand, width, immediate, next_rip):
    """Compile the scalar operands instead of delegating the VEX byte decode."""
    def handler(cpu, _k=kind, _d=dest, _v=other, _o=operand,
                _w=width, _i=immediate, _n=next_rip):
        cpu.rip = _n
        cpu._bmi2_neutral(_k, _d, _v, _guest_operand(cpu, _o, _n), _w, _i)
        return False
    return handler


def _vex_shift(dest, source, width, lane_bits, kind, count, next_rip):
    """Compile the register operands and immediate, not another byte decode."""
    def handler(cpu, _d=dest, _s=source, _w=width, _l=lane_bits,
                _k=kind, _c=count, _n=next_rip):
        cpu.rip = _n
        cpu._vex_immediate_shift(_d, _s, _w, _l, _k, _c)
        return False
    return handler


def _vex_count_shift(dest, source, operand, width, lane_bits, kind, next_rip):
    """Compile the two source operands and the exact XMM/m128 count read."""
    def handler(cpu, _d=dest, _s=source, _o=operand, _w=width,
                _l=lane_bits, _k=kind, _n=next_rip):
        cpu.rip = _n
        cpu._vex_count_shift(_d, _s, _guest_operand(cpu, _o, _n), _w, _l, _k)
        return False
    return handler


def _vex_variable_shift(dest, source, operand, width, lane_bits, kind, next_rip):
    """Compile the per-element count operand and its full vector width."""
    def handler(cpu, _d=dest, _s=source, _o=operand, _w=width,
                _l=lane_bits, _k=kind, _n=next_rip):
        cpu.rip = _n
        cpu._vex_variable_shift(_d, _s, _guest_operand(cpu, _o, _n), _w, _l, _k)
        return False
    return handler


def _vex_zero(bits):
    """VZEROUPPER and VZEROALL."""
    def handler(cpu, _b=bits):
        if _b == 256:
            for index in range(16):
                cpu.xmm[f"xmm{index}"] = 0
                cpu.ymm_high[index] = 0
        else:
            for index in range(16):
                cpu.ymm_high[index] = 0
        return False
    return handler


def _stream_store(reg, operand, bits, next_rip):
    def handler(cpu):
        cpu.rip = next_rip
        address = _address(cpu, operand, next_rip)
        if address & (bits // 8 - 1):
            raise MemoryFault(f"unaligned {bits}-bit vector operand at {address:#x}")
        cpu.memory.write(address, cpu._read_vector(reg, bits).to_bytes(bits // 8, "little"))
        return False
    return handler


def _vex_move(register, operand, bits, aligned, load, next_rip):
    """Packed VEX moves, 128 or 256 bits."""
    def handler(cpu, _r=register, _o=operand, _b=bits, _a=aligned,
                _l=load, _n=next_rip):
        cpu.rip = _n
        guest = _guest_operand(cpu, _o, _n)
        if _l:
            cpu._write_vector(_r, cpu._read_vex_operand(guest, _b, _a), _b)
        else:
            cpu._write_vex_operand(guest, cpu._read_vector(_r, _b), _b, _a)
        return False
    return handler


def _vex_single_to_half(reg, operand, bits, immediate, next_rip):
    def handler(cpu):
        cpu.rip = next_rip
        cpu._vex_single_to_half(reg, _guest_operand(cpu, operand, next_rip), bits, immediate)
        return False
    return handler


def _vex_half_to_single(reg, operand, bits, next_rip):
    def handler(cpu):
        cpu.rip = next_rip
        cpu._vex_half_to_single(reg, _guest_operand(cpu, operand, next_rip), bits)
        return False
    return handler


def _vex_scalar_move(opcode, reg, first, operand, lane_bits, next_rip):
    def handler(cpu):
        cpu.rip = next_rip
        cpu._vex_scalar_move(opcode, reg, first,
                             _guest_operand(cpu, operand, next_rip), lane_bits)
        return False
    return handler


def _vex_scalar_fp(opcode, reg, first, operand, lane_bits, next_rip):
    def handler(cpu):
        cpu.rip = next_rip
        cpu._vex_scalar_fp(opcode, reg, first,
                           _guest_operand(cpu, operand, next_rip), lane_bits)
        return False
    return handler


def _vex_fp(opcode, vvvv, register, operand, bits, lane_bits, next_rip):
    """VADD/VMUL/VSUB/VDIV/VMAX/VMIN/VSQRT, packed, lane by lane."""
    def handler(cpu):
        cpu.rip = next_rip
        cpu._vex_packed_fp(opcode, register, vvvv, _guest_operand(cpu, operand, next_rip),
                           bits, lane_bits)
        return False
    return handler


def _vex_lane(lane_bits, operation, vvvv, register, operand, bits, next_rip):
    """Integer lane operations and the bitwise VEX forms."""
    def handler(cpu, _k=operation, _v=vvvv, _r=register, _o=operand,
                _b=bits, _w=lane_bits, _n=next_rip):
        cpu.rip = _n
        cpu._vex_packed_lane(_r, _v, _guest_operand(cpu, _o, _n),
                              _b, _w, _k)
        return False
    return handler


def _vex_pack_unpack(reg, first, operand, bits, lane_bits, operation, next_rip):
    def handler(cpu):
        cpu.rip = next_rip
        cpu._vex_pack_unpack(reg, first, _guest_operand(cpu, operand, next_rip),
                             bits, lane_bits, operation)
        return False
    return handler


def _vex_horizontal_int(reg, first, operand, bits, lane_bits, operation, next_rip):
    def handler(cpu):
        cpu.rip = next_rip
        cpu._vex_horizontal_int(reg, first, _guest_operand(cpu, operand, next_rip),
                                bits, lane_bits, operation)
        return False
    return handler


def _guest_operand(cpu, operand, next_rip):
    """Translate a decoded operand into the interpreter's (kind, value) form."""
    if operand[0] == "reg":
        return operand
    return ("mem", _address(cpu, operand, next_rip))


def _fp_compare_handler(operand, reg, width, next_rip):
    """COMISS/UCOMISS and COMISD/UCOMISD."""

    def handler(cpu, _o=operand, _r=reg, _w=width, _n=next_rip):
        cpu.rip = _n
        cpu._fp_compare(_guest_operand(cpu, _o, _n), _r, _w)
        return False
    return handler


def _call_method(name, arguments, next_rip):
    """Delegate to an interpreter helper with the operand address resolved."""
    def handler(cpu, _name=name, _args=arguments, _n=next_rip):
        cpu.rip = _n
        prepared = []
        for item in _args:
            if isinstance(item, tuple) and item and item[0] in ("reg", "mem", "rip"):
                prepared.append(_guest_operand(cpu, item, _n))
            else:
                prepared.append(item)
        getattr(cpu, _name)(*prepared)
        return False
    return handler


def _test_immediate_byte(destination, immediate, rex, next_rip):
    value = immediate & 0xFF

    def handler(cpu, _d=destination, _v=value, _rex=rex, _n=next_rip):
        cpu.rip = _n
        cpu._arithmetic("test", _read_byte(cpu, _d, _rex, _n), _v, 8)
        return False
    return handler
