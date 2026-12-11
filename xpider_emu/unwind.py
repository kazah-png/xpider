"""Parse and validate AMD64 PE unwind metadata (``.pdata`` and UNWIND_INFO).

Xpider never delivers guest exceptions or walks a stack, so this module only
describes the metadata an image carries. Parsing it lets the loader validate
ordinary compiler output instead of rejecting every image that has an
exception directory, and lets ``inspect-pe`` report what the image declares.

All reads are bounded by the file-backed span of the containing section, and
every structure is validated before it is reported.
"""

import struct
from dataclasses import dataclass

from pe_loader import PEFormatError, PEImage


EXCEPTION_DIRECTORY_INDEX = 3
RUNTIME_FUNCTION_SIZE = 12
MAX_RUNTIME_FUNCTIONS = 0x10000
MAX_CHAIN_DEPTH = 32

UNWIND_FLAG_EXCEPTION_HANDLER = 0x1
UNWIND_FLAG_TERMINATION_HANDLER = 0x2
UNWIND_FLAG_CHAIN_INFO = 0x4
UNWIND_FLAGS = (UNWIND_FLAG_EXCEPTION_HANDLER | UNWIND_FLAG_TERMINATION_HANDLER
                | UNWIND_FLAG_CHAIN_INFO)

UNWIND_OPERATION_NAMES = {
    0: "PUSH_NONVOL",
    1: "ALLOC_LARGE",
    2: "ALLOC_SMALL",
    3: "SET_FPREG",
    4: "SAVE_NONVOL",
    5: "SAVE_NONVOL_FAR",
    6: "EPILOG",
    7: "SPARE",
    8: "SAVE_XMM128",
    9: "SAVE_XMM128_FAR",
    10: "PUSH_MACHFRAME",
}


@dataclass(frozen=True)
class UnwindCode:
    """One UNWIND_CODE slot, including the extra words it consumes."""

    offset: int
    operation: int
    info: int
    operands: tuple[int, ...]

    @property
    def name(self) -> str:
        return UNWIND_OPERATION_NAMES.get(self.operation, "UNKNOWN")


@dataclass(frozen=True)
class UnwindInfo:
    """A validated UNWIND_INFO structure."""

    version: int
    flags: int
    prolog_size: int
    frame_register: int
    frame_offset: int
    codes: tuple[UnwindCode, ...]
    chained: "RuntimeFunction | None"
    handler_address: int | None = None

    @property
    def has_handler(self) -> bool:
        return bool(self.flags & (UNWIND_FLAG_EXCEPTION_HANDLER
                                  | UNWIND_FLAG_TERMINATION_HANDLER))


@dataclass(frozen=True)
class RuntimeFunction:
    """One validated RUNTIME_FUNCTION entry."""

    begin_address: int
    end_address: int
    unwind_info_address: int
    info: UnwindInfo | None


def _extra_slots(operation: int, info: int) -> int | None:
    """Return the trailing 16-bit slots an unwind code consumes, if valid."""
    if operation == 1:      # UWOP_ALLOC_LARGE: one slot, or two when info = 1
        return info + 1 if info <= 1 else None
    if operation == 7:      # UWOP_SPARE: reserved but three slots wide
        return 3
    if operation in (0, 2, 3, 10):
        return 0
    if operation in (4, 6, 8):
        return 1
    if operation in (5, 9):
        return 2
    return None


def _executable_section(image: PEImage, rva: int):
    for section in image.sections:
        if (section.executable
                and section.virtual_address <= rva < section.virtual_address + section.mapped_size):
            return section
    return None


def _unwind_codes(raw: bytes, count: int, *, version: int, prolog_size: int,
                  label: str) -> tuple[UnwindCode, ...]:
    codes = []
    position = 0
    previous_offset = None
    while position < count:
        offset = raw[position * 2]
        operation_info = raw[position * 2 + 1]
        operation = operation_info & 0xF
        info = operation_info >> 4
        extra = _extra_slots(operation, info)
        if extra is None:
            raise PEFormatError(
                f"{label}: invalid unwind operation {operation} with info {info}")
        if operation == 6 and version < 2:
            raise PEFormatError(f"{label}: epilog unwind code requires version 2")
        if position + 1 + extra > count:
            raise PEFormatError(f"{label}: unwind code overruns the code array")
        operands = tuple(raw[(position + 1 + index) * 2]
                         | raw[(position + 1 + index) * 2 + 1] << 8
                         for index in range(extra))
        if operation != 6:
            # Offsets are measured from the function start and may equal the
            # prolog length, which is what MSVC emits for its last step.
            if offset > prolog_size:
                raise PEFormatError(
                    f"{label}: unwind offset {offset} lies outside the "
                    f"{prolog_size}-byte prolog")
            if previous_offset is not None and offset > previous_offset:
                raise PEFormatError(
                    f"{label}: unwind codes are not in descending prolog order")
            previous_offset = offset
        codes.append(UnwindCode(offset, operation, info, operands))
        position += 1 + extra
    return tuple(codes)


def _unwind_info(image: PEImage, rva: int, begin: int, end: int, *,
                 label: str, depth: int) -> UnwindInfo:
    if depth > MAX_CHAIN_DEPTH:
        raise PEFormatError(f"{label}: unwind info chain is too deep")
    header = bytes(image.read_rva(rva, 4))
    version_flags, prolog_size, count, frame = header
    version = version_flags & 0x7
    flags = version_flags >> 3
    if version not in (1, 2):
        raise PEFormatError(f"{label}: unsupported unwind info version {version}")
    if flags & ~UNWIND_FLAGS:
        raise PEFormatError(f"{label}: unsupported unwind info flags {flags:#x}")
    if flags & UNWIND_FLAG_CHAIN_INFO and flags & (
            UNWIND_FLAG_EXCEPTION_HANDLER | UNWIND_FLAG_TERMINATION_HANDLER):
        raise PEFormatError(f"{label}: chained unwind info also declares a handler")
    if count and not prolog_size:
        raise PEFormatError(f"{label}: unwind codes declared for an empty prolog")

    codes_size = count * 2
    padded = (codes_size + 3) & ~3
    total = 4 + padded
    has_handler = bool(flags & (UNWIND_FLAG_EXCEPTION_HANDLER
                                | UNWIND_FLAG_TERMINATION_HANDLER))
    if has_handler:
        total += 4
    if flags & UNWIND_FLAG_CHAIN_INFO:
        total += RUNTIME_FUNCTION_SIZE
    body = bytes(image.read_rva(rva, total))
    codes = _unwind_codes(body[4:4 + codes_size], count, version=version,
                          prolog_size=prolog_size, label=label)

    handler_address = None
    if has_handler:
        handler_address, = struct.unpack_from("<I", body, 4 + padded)
        if not handler_address or handler_address >= image.size_of_image:
            raise PEFormatError(f"{label}: exception handler RVA is outside the image")

    chained = None
    if flags & UNWIND_FLAG_CHAIN_INFO:
        offset = 4 + padded + (4 if has_handler else 0)
        chain_begin, chain_end, chain_info = struct.unpack_from("<III", body, offset)
        if not begin <= chain_begin < chain_end <= end:
            raise PEFormatError(f"{label}: chained function lies outside its parent")
        chained = _runtime_function(image, chain_begin, chain_end, chain_info,
                                    label=f"{label} chained", depth=depth + 1)
    return UnwindInfo(version, flags, prolog_size, frame & 0xF, (frame >> 4) & 0xF,
                      codes, chained, handler_address)


def _runtime_function(image: PEImage, begin: int, end: int, info_rva: int, *,
                      label: str, depth: int = 0) -> RuntimeFunction:
    if not begin < end:
        raise PEFormatError(f"{label}: empty or inverted function range")
    if end > image.size_of_image:
        raise PEFormatError(f"{label}: function range extends beyond the image")
    section = _executable_section(image, begin)
    if section is None:
        raise PEFormatError(f"{label}: function does not start in an executable section")
    if end > section.virtual_address + section.mapped_size:
        raise PEFormatError(f"{label}: function range leaves its section")
    if info_rva >= image.size_of_image:
        raise PEFormatError(f"{label}: unwind info RVA is outside the image")
    info = _unwind_info(image, info_rva, begin, end, label=label, depth=depth)
    return RuntimeFunction(begin, end, info_rva, info)


def unwind_directory(image: PEImage) -> tuple[int, int]:
    """Return the exception directory ``(rva, size)``, or ``(0, 0)``."""
    if len(image.data_directories) <= EXCEPTION_DIRECTORY_INDEX:
        return 0, 0
    rva, size = image.data_directories[EXCEPTION_DIRECTORY_INDEX]
    return (rva, size) if rva or size else (0, 0)


def unwind_functions(image: PEImage) -> tuple[RuntimeFunction, ...]:
    """Parse and validate every RUNTIME_FUNCTION in the image.

    Returns an empty tuple when the image has no exception directory. Raises
    PEFormatError for metadata that is truncated, out of bounds or internally
    inconsistent. The runtime still does not deliver exceptions.
    """
    rva, size = unwind_directory(image)
    if not size:
        if rva:
            raise PEFormatError("exception directory has an RVA but no size")
        return ()
    if size % RUNTIME_FUNCTION_SIZE:
        raise PEFormatError("exception directory size is not a multiple of 12 bytes")
    if rva + size > image.size_of_image:
        raise PEFormatError("exception directory extends beyond the image")
    count = size // RUNTIME_FUNCTION_SIZE
    if count > MAX_RUNTIME_FUNCTIONS:
        raise PEFormatError("exception directory exceeds the runtime function limit")
    raw = bytes(image.read_rva(rva, size))
    functions = []
    for index in range(count):
        begin, end, info_rva = struct.unpack_from("<III", raw, index * RUNTIME_FUNCTION_SIZE)
        functions.append(_runtime_function(image, begin, end, info_rva,
                                           label=f"exception entry {index}"))
    return tuple(functions)


def summarize_unwind(functions: tuple[RuntimeFunction, ...]) -> str:
    """Return a one-line summary of already validated unwind records."""
    if not functions:
        return "no unwind metadata"
    versions = sorted({function.info.version for function in functions
                       if function.info is not None})
    handlers = sum(1 for function in functions
                   if function.info is not None and function.info.has_handler)
    chained = sum(1 for function in functions
                  if function.info is not None and function.info.chained is not None)
    parts = [f"{len(functions)} runtime function{'s' if len(functions) != 1 else ''}",
             "version " + "/".join(str(version) for version in versions)]
    if handlers:
        parts.append(f"{handlers} with handlers")
    if chained:
        parts.append(f"{chained} chained")
    return ", ".join(parts)


@dataclass(frozen=True)
class Frame:
    """One frame produced by the simplified unwind walk."""

    address: int
    function: RuntimeFunction | None
    return_address: int | None
    stack_pointer: int | None = None

    @property
    def range(self) -> str:
        if self.function is None:
            return "outside known functions"
        return (f"0x{self.function.begin_address:x}-"
                f"0x{self.function.end_address:x}")


def function_containing(functions: tuple[RuntimeFunction, ...], rva: int):
    """Return the runtime function covering an RVA, or None."""
    for function in functions:
        if function.begin_address <= rva < function.end_address:
            return function
    return None


# Register numbers used by UWOP_PUSH_NONVOL and UWOP_SAVE_NONVOL info nibbles.
REGISTER_NAMES = ("rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
                  "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15")
_MASK64 = (1 << 64) - 1


def _allocation_size(code: UnwindCode) -> int:
    """Return the stack bytes a UWOP_ALLOC_* code reserves."""
    if code.operation == 2:                      # UWOP_ALLOC_SMALL
        return code.info * 8 + 8
    if code.info == 0:                           # UWOP_ALLOC_LARGE, one slot
        return code.operands[0] * 8
    return code.operands[0] | (code.operands[1] << 16)


def _saved_offset(code: UnwindCode) -> int:
    """Return the byte offset of a UWOP_SAVE_NONVOL[_FAR] code."""
    if code.operation == 4:
        return code.operands[0] * 8
    return code.operands[0] | (code.operands[1] << 16)


def _unwind_frame(info: UnwindInfo, prolog_offset: int, rsp: int,
                  registers: dict, read_qword):
    """Undo one prolog and return ``(caller_rsp, caller_registers)``.

    Returns None when a frame needs state this model does not track, such as a
    machine frame or a frame register whose value is unknown.
    """
    regs = dict(registers)
    stack = rsp
    for code in info.codes:
        if code.operation == 6 or code.offset > prolog_offset:
            continue
        operation = code.operation
        if operation == 0:                       # UWOP_PUSH_NONVOL
            value = read_qword(stack)
            if value is None:
                return None
            regs[REGISTER_NAMES[code.info]] = value
            stack += 8
        elif operation in (1, 2):                # UWOP_ALLOC_*
            stack += _allocation_size(code)
        elif operation == 3:                     # UWOP_SET_FPREG
            if not info.frame_register:
                return None
            name = REGISTER_NAMES[info.frame_register]
            if name not in regs:
                return None
            stack = regs[name] - info.frame_offset * 16
        elif operation in (4, 5):                # UWOP_SAVE_NONVOL[_FAR]
            value = read_qword(stack + _saved_offset(code))
            if value is None:
                return None
            regs[REGISTER_NAMES[code.info]] = value
        elif operation == 10:                    # UWOP_PUSH_MACHFRAME
            return None
        stack &= _MASK64
    return stack, regs


def unwind_frames(functions: tuple[RuntimeFunction, ...], *, load_base: int,
                  image_size: int, rip: int, rsp: int, read_qword,
                  registers=None, limit: int = 16):
    """Walk return addresses using the parsed unwind records.

    Each frame undoes its prolog: pushes and allocations move the stack, saved
    non-volatile registers are read back from the stack, and ``UWOP_SET_FPREG``
    frames follow the frame register. Codes above the current instruction are
    ignored, so a fault inside the prolog unwinds only what has run. The walk
    stops when an address leaves the image, the stack cannot be read, or a
    frame needs state this model does not track (a machine frame, or a frame
    register that was not supplied). It never executes exception dispatch.
    ``read_qword`` returns 8 bytes as an integer, or None when the read fails.
    """
    frames = []
    address = rip
    lookup = rip
    stack = rsp
    regs = dict(registers or {})
    while len(frames) < limit:
        rva = lookup - load_base
        function = (function_containing(functions, rva)
                    if 0 <= rva < image_size else None)
        if function is None:
            frames.append(Frame(address, None, None, stack))
            break
        if function.info is None:
            frames.append(Frame(address, function, None, stack))
            break
        state = _unwind_frame(function.info, rva - function.begin_address,
                              stack, regs, read_qword)
        if state is None:
            frames.append(Frame(address, function, None, stack))
            break
        caller_stack, regs = state
        return_address = read_qword(caller_stack)
        if return_address is None:
            frames.append(Frame(address, function, None, stack))
            break
        frames.append(Frame(address, function, return_address, stack))
        if not return_address:
            break
        address = return_address
        lookup = return_address - 1
        stack = caller_stack + 8
    return tuple(frames)


def describe_unwind(image: PEImage) -> str:
    """Validate the image and return a one-line summary of its metadata."""
    return summarize_unwind(unwind_functions(image))
