"""A template JIT for straight-line integer blocks.

This is a *block recompiler*, not a full one. It decodes a run of simple
integer instructions once and stores a tuple of Python closures, so the run
loop calls them directly instead of going through the interpreter's byte-level
dispatch. Anything outside the supported subset ends the block, and the block
whose first instruction is unsupported is left to ``CPU.step``.

Supported today: NOP, HLT, JMP rel8/rel32, Jcc rel8, MOV between registers,
MOV from an immediate, the register forms of ADD/OR/AND/SUB/XOR/CMP/TEST,
the imm8 group, INC/DEC and MOV immediate to a register. Memory operands,
stack instructions, calls and every vector instruction are deliberately
excluded so a compiled block can never fault.

Self-modifying code stays correct: the device registers a write hook on guest
memory and drops any cached block whose bytes were overwritten.
"""

from .memory import MemoryFault


MASK64 = (1 << 64) - 1
MAX_BLOCK_INSTRUCTIONS = 64
MAX_BLOCK_BYTES = 256
MAX_PEEK = 16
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


class BlockJit:
    """Compile and run blocks of supported instructions for one CPU."""

    def __init__(self, cpu) -> None:
        self.cpu = cpu
        self.blocks = {}
        self.rejected = set()
        self.executed = 0
        self.compiled = 0
        self.fallbacks = 0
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
                      if start < end and address < start + len(block[1])]:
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
        """Return ``(handlers, code, end)`` for the block at ``rip`` or None."""
        handlers = []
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
            code += window[:length]
            cursor += length
            if terminated:
                break
        if not handlers:
            return None
        return (tuple(handlers), bytes(code), cursor)

    def _execute(self, block):
        cpu = self.cpu
        handlers, _code, end = block
        executed = 0
        finished = False
        for handler in handlers:
            executed += 1
            if handler(cpu):
                finished = True
                break
        if not finished:
            cpu.rip = end
        cpu.tsc = (cpu.tsc + executed) & MASK64
        self.executed += executed
        return executed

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


def _nop(cpu):
    return False


def _hlt(next_rip):
    def handler(cpu, _next=next_rip):
        cpu.halted = True
        cpu.rip = _next
        return True
    return handler


def _jump(target):
    def handler(cpu, _target=target):
        cpu.rip = _target
        return True
    return handler


def _branch(condition, next_rip, target, address):
    def handler(cpu, _code=condition, _next=next_rip, _target=target,
                _address=address):
        cpu.rip = _target if cpu._condition(_code, _address) else _next
        return True
    return handler


def _mov_imm(register, value, width):
    def handler(cpu, _register=register, _value=value, _width=width):
        cpu._write_reg(_register, _value, _width)
        return False
    return handler


def _mov_reg(destination, source, width):
    def handler(cpu, _destination=destination, _source=source, _width=width):
        cpu._write_reg(_destination, cpu._read_reg(_source, _width), _width)
        return False
    return handler


def _alu(kind, destination, source, width):
    """Build a handler for a register-only integer operation."""
    if kind in ("cmp", "test"):
        def handler(cpu, _kind=kind, _destination=destination,
                    _source=source, _width=width):
            cpu._arithmetic(_kind, cpu._read_reg(_destination, _width),
                            cpu._read_reg(_source, _width), _width)
            return False
    else:
        def handler(cpu, _kind=kind, _destination=destination,
                    _source=source, _width=width):
            result = cpu._arithmetic(_kind, cpu._read_reg(_destination, _width),
                                     cpu._read_reg(_source, _width), _width)
            cpu._write_reg(_destination, result, _width)
            return False
    return handler


def _alu_immediate(kind, destination, immediate, width):
    """Build a handler for the imm8 group on a register destination."""
    value = immediate & ((1 << width) - 1)
    if kind == "cmp":
        def handler(cpu, _destination=destination, _value=value, _width=width):
            cpu._arithmetic("cmp", cpu._read_reg(_destination, _width),
                            _value, _width)
            return False
    else:
        def handler(cpu, _kind=kind, _destination=destination,
                    _value=value, _width=width):
            result = cpu._arithmetic(_kind, cpu._read_reg(_destination, _width),
                                     _value, _width)
            cpu._write_reg(_destination, result, _width)
            return False
    return handler


def _inc_dec(register, width, increment):
    """INC/DEC leave the carry flag untouched, unlike ADD/SUB."""
    def handler(cpu, _register=register, _width=width,
                _increment=increment):
        carry = cpu.flags["cf"]
        result = cpu._arithmetic("add" if _increment else "sub",
                                 cpu._read_reg(_register, _width), 1, _width)
        cpu.flags["cf"] = carry
        cpu._write_reg(_register, result, _width)
        return False
    return handler


def _signed(value, bits):
    return value - (1 << bits) if value & (1 << (bits - 1)) else value

def _decode(window, address):
    """Decode one supported instruction into ``(length, handler, terminates)``.

    Returns ``None`` for anything outside the subset, including a window that
    is too short to hold the whole instruction and any legacy prefix.
    """
    length = 0
    rex = 0
    if length < len(window) and 0x40 <= window[length] <= 0x4F:
        rex = window[length]
        length += 1
    if length >= len(window):
        return None
    opcode = window[length]
    length += 1
    width = 64 if rex & 8 else 32

    if opcode == 0x90:
        return length, _nop, False
    if opcode == 0xF4:
        return length, _hlt(address + length), True
    if opcode == 0xEB:
        if length + 1 > len(window):
            return None
        target = (address + length + 1 + _signed(window[length], 8)) & MASK64
        return length + 1, _jump(target), True
    if opcode == 0xE9:
        if length + 4 > len(window):
            return None
        offset = int.from_bytes(window[length:length + 4], "little", signed=True)
        target = (address + length + 4 + offset) & MASK64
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
        return length + size, _mov_imm(register, value, width), False

    if opcode in (0x89, 0x8B) or opcode in _SUPPORTED_BINARY:
        if length + 1 > len(window):
            return None
        modrm = window[length]
        if modrm >> 6 != 3:
            return None
        reg = ((modrm >> 3) & 7) | (8 if rex & 4 else 0)
        rm = (modrm & 7) | (8 if rex & 1 else 0)
        if opcode == 0x89:
            return length + 1, _mov_reg(rm, reg, width), False
        if opcode == 0x8B:
            return length + 1, _mov_reg(reg, rm, width), False
        kind, source_is_reg = _SUPPORTED_BINARY[opcode]
        if kind == "test":
            return length + 1, _alu("test", rm, reg, width), False
        if source_is_reg:
            return length + 1, _alu(kind, reg, rm, width), False
        return length + 1, _alu(kind, rm, reg, width), False

    if opcode == 0x83:
        if length + 2 > len(window):
            return None
        modrm = window[length]
        if modrm >> 6 != 3:
            return None
        kind = _GROUP_IMM8.get((modrm >> 3) & 7)
        if kind is None:
            return None
        register = (modrm & 7) | (8 if rex & 1 else 0)
        immediate = _signed(window[length + 1], 8)
        return length + 2, _alu_immediate(kind, register, immediate, width), False

    if opcode == 0xFF:
        if length + 1 > len(window):
            return None
        modrm = window[length]
        extension = (modrm >> 3) & 7
        if modrm >> 6 != 3 or extension not in (0, 1):
            return None
        register = (modrm & 7) | (8 if rex & 1 else 0)
        return length + 1, _inc_dec(register, width, extension == 0), False

    if opcode == 0xC7:
        if length + 5 > len(window):
            return None
        modrm = window[length]
        if modrm >> 6 != 3 or ((modrm >> 3) & 7) != 0:
            return None
        register = (modrm & 7) | (8 if rex & 1 else 0)
        immediate = int.from_bytes(window[length + 1:length + 5], "little",
                                   signed=True)
        return (length + 5,
                _mov_imm(register, immediate & ((1 << width) - 1), width), False)
    return None
