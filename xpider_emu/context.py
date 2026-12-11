"""x64 CONTEXT and EXCEPTION_RECORD buffers for structured faults.

The layouts follow the documented AMD64 offsets. They describe a fault to
guest exception handlers and can resume execution from a modified context;
nothing here claims to be a complete debugger or unwinder.
"""

from .cpu import MASK64


CONTEXT_SIZE = 0x4C0
CONTEXT_FLAGS_OFFSET = 0x30
CONTEXT_MXCSR_OFFSET = 0x34
CONTEXT_SEGMENTS_OFFSET = 0x38
CONTEXT_EFLAGS_OFFSET = 0x44
CONTEXT_GPR_OFFSET = 0x78
CONTEXT_RIP_OFFSET = 0xF8
CONTEXT_XMM_OFFSET = 0x1A0

# CONTEXT_AMD64 | CONTROL | INTEGER | FLOATING_POINT.
CONTEXT_FULL = 0x0010000B
DEFAULT_MXCSR = 0x1F80

# Segment selectors a 64-bit user-mode thread reports.
SEGMENT_CS = 0x33
SEGMENT_DS = 0x2B
SEGMENT_ES = 0x2B
SEGMENT_FS = 0x53
SEGMENT_GS = 0x2B
SEGMENT_SS = 0x2B

# Register order used by the CONTEXT block and by UWOP_PUSH_NONVOL info nibbles.
GPR_NAMES = ("rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
             "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15")

FLAG_BITS = {"cf": 0, "pf": 2, "zf": 6, "sf": 7, "of": 11}
EFLAGS_RESERVED_ONE = 0x2
EFLAGS_INTERRUPT = 0x200

EXCEPTION_RECORD_SIZE = 0x98
MAX_EXCEPTION_PARAMETERS = 15


def _put(memory, address: int, value: int, size: int) -> None:
    mask = (1 << (size * 8)) - 1
    memory.write(address, (value & mask).to_bytes(size, "little"))


def context_offset(register: str) -> int:
    """Return the CONTEXT offset of a general-purpose register or RIP."""
    if register == "rip":
        return CONTEXT_RIP_OFFSET
    return CONTEXT_GPR_OFFSET + GPR_NAMES.index(register) * 8


def eflags_from_cpu(cpu) -> int:
    """Convert the modelled flags to the value a CONTEXT reports."""
    flags = EFLAGS_RESERVED_ONE | EFLAGS_INTERRUPT
    for name, bit in FLAG_BITS.items():
        if cpu.flags.get(name):
            flags |= 1 << bit
    return flags


def write_context(memory, address: int, cpu) -> None:
    """Fill a CONTEXT block from the CPU state at ``address``."""
    memory.write(address, bytes(CONTEXT_SIZE))
    _put(memory, address + CONTEXT_FLAGS_OFFSET, CONTEXT_FULL, 4)
    _put(memory, address + CONTEXT_MXCSR_OFFSET, DEFAULT_MXCSR, 4)
    for offset, selector in ((0, SEGMENT_CS), (2, SEGMENT_DS), (4, SEGMENT_ES),
                             (6, SEGMENT_FS), (8, SEGMENT_GS), (10, SEGMENT_SS)):
        _put(memory, address + CONTEXT_SEGMENTS_OFFSET + offset, selector, 2)
    _put(memory, address + CONTEXT_EFLAGS_OFFSET, eflags_from_cpu(cpu), 4)
    for index, name in enumerate(GPR_NAMES):
        _put(memory, address + CONTEXT_GPR_OFFSET + index * 8, cpu.regs[name], 8)
    _put(memory, address + CONTEXT_RIP_OFFSET, cpu.rip, 8)
    for index in range(16):
        value = cpu.xmm[f"xmm{index}"]
        memory.write(address + CONTEXT_XMM_OFFSET + index * 16,
                     (value & ((1 << 128) - 1)).to_bytes(16, "little"))


def read_context(memory, address: int) -> dict:
    """Read back the modelled fields of a CONTEXT block."""
    values = {
        "context_flags": int.from_bytes(
            memory.read(address + CONTEXT_FLAGS_OFFSET, 4), "little"),
        "mxcsr": int.from_bytes(
            memory.read(address + CONTEXT_MXCSR_OFFSET, 4), "little"),
        "eflags": int.from_bytes(
            memory.read(address + CONTEXT_EFLAGS_OFFSET, 4), "little"),
        "rip": int.from_bytes(memory.read(address + CONTEXT_RIP_OFFSET, 8), "little"),
    }
    for index, name in enumerate(GPR_NAMES):
        values[name] = int.from_bytes(
            memory.read(address + CONTEXT_GPR_OFFSET + index * 8, 8), "little")
    values["xmm"] = tuple(
        int.from_bytes(memory.read(address + CONTEXT_XMM_OFFSET + index * 16, 16),
                       "little")
        for index in range(16))
    return values


def restore_context(memory, address: int, cpu) -> None:
    """Apply the modelled CONTEXT fields back onto a CPU."""
    values = read_context(memory, address)
    for name in GPR_NAMES:
        cpu.regs[name] = values[name] & MASK64
    cpu.rip = values["rip"] & MASK64
    flags = values["eflags"]
    for name, bit in FLAG_BITS.items():
        cpu.flags[name] = bool(flags & (1 << bit))
    for index, value in enumerate(values["xmm"]):
        cpu.xmm[f"xmm{index}"] = value


def write_exception_record(memory, address: int, code: int, fault_address: int,
                           parameters=()) -> None:
    """Fill an EXCEPTION_RECORD for a guest exception."""
    if len(parameters) > MAX_EXCEPTION_PARAMETERS:
        raise ValueError("too many exception parameters")
    memory.write(address, bytes(EXCEPTION_RECORD_SIZE))
    _put(memory, address + 0x00, code, 4)
    _put(memory, address + 0x04, 0, 4)
    _put(memory, address + 0x08, 0, 8)
    _put(memory, address + 0x10, fault_address, 8)
    _put(memory, address + 0x18, len(parameters), 4)
    for index, parameter in enumerate(parameters):
        _put(memory, address + 0x20 + index * 8, parameter, 8)


def read_exception_record(memory, address: int) -> dict:
    """Read back an EXCEPTION_RECORD."""
    count = int.from_bytes(memory.read(address + 0x18, 4), "little")
    parameters = tuple(
        int.from_bytes(memory.read(address + 0x20 + index * 8, 8), "little")
        for index in range(min(count, MAX_EXCEPTION_PARAMETERS)))
    return {
        "code": int.from_bytes(memory.read(address + 0x00, 4), "little"),
        "flags": int.from_bytes(memory.read(address + 0x04, 4), "little"),
        "address": int.from_bytes(memory.read(address + 0x10, 8), "little"),
        "parameters": parameters,
    }
