"""Compile blocks of register operations into host machine code.

The emitter in ``native/xpider_emit.c`` turns a flat list of operations over
the guest register file into host code. This module is its Python face: it
validates the operations, keeps a cache so a block is compiled once, and runs
it against a :class:`~xpider_emu.native.NativeCore`.

An operation is a four-tuple ``(code, destination, source, immediate)``. The
codes are the constants below, and ``operation()`` builds a tuple and masks
the immediate. Anything the emitter does not cover is refused here, so a
caller can fall back to the interpreter instead of finding the gap at run
time.

    >>> block = compile_block([operation(MOV_IMM, dst=0, immediate=40),
    ...                        operation(ADD_IMM, dst=0, immediate=2)])
    >>> block.run(core)          # rax is 42 afterwards
    2

The block keeps the guest's five flags across the call, and the number it
returns is the instructions retired.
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

WIDTH_32 = 0x100
"""Bit 8 of an operation code: a 32-bit operand size, as the guest's own
truncation rule. A 32-bit result zeroes the upper half of the register."""

REGISTERS = ("rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
             "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15")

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


def operation(code, dst=0, src=0, immediate=0, width=64):
    """Build one operation, checking the fields the emitter will read."""
    if width not in (32, 64):
        raise ValueError("width must be 32 or 64")
    if not 0 <= dst < 16 or not 0 <= src < 16:
        raise ValueError("register indices run from 0 to 15")
    if width == 64:
        immediate &= MASK64
    else:
        immediate &= 0xFFFFFFFF
    return (code | (0 if width == 64 else WIDTH_32), dst, src, immediate)


def register(name: str) -> int:
    """The index of a register inside the file the blocks operate on."""
    try:
        return REGISTERS.index(name)
    except ValueError:
        raise KeyError(name) from None


class EmittedBlock:
    """One compiled block, runnable against any core of the same library."""

    __slots__ = ("library", "_handle", "operations", "retired", "code_size")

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

    def run(self, core) -> int:
        """Run the block on ``core``; returns the operations retired."""
        if self._handle is None:
            raise ValueError("this block has been closed")
        return int(self.library.xpider_block_run(core.handle, self._handle))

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


def compile_block(operations, library=None) -> EmittedBlock:
    """Compile ``operations``, or return the block already compiled for them."""
    library = _library(library)
    key = (id(library), tuple(tuple(item) for item in operations))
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
