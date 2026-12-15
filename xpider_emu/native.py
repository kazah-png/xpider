"""Load the optional native core (build/xpider_core.dll) through ctypes.

The core is an experiment: it runs the same integer subset as the Python
recompiler over one flat memory window. Everything else stays on the Python
path, so a missing DLL only means ``load_core()`` returns ``None``.
"""

import ctypes
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
"""The shared library is built by ``scripts/build_native.py``; the name follows
the platform, so the same loader serves Windows and POSIX."""
DLL_PATH = ROOT / "build" / ("xpider_core.dll" if os.name == "nt"
                             else "libxpider_core.so")

FLAGS = ("cf", "pf", "zf", "sf", "of")
FLAG_BITS = {name: 1 << index for index, name in enumerate(FLAGS)}

FAULT_NONE = 0
FAULT_FETCH = 1
FAULT_READ = 2
FAULT_WRITE = 3
FAULT_UNSUPPORTED = 4
FAULT_DIVIDE = 5

PERMISSION_BITS = {"r": 1, "w": 2, "x": 4}


def flags_word(flags: dict) -> int:
    word = 0
    for name, bit in FLAG_BITS.items():
        if flags.get(name):
            word |= bit
    return word


def flags_from_word(word: int) -> dict:
    return {name: bool(word & (1 << index))
            for index, name in enumerate(FLAGS)}


def permission_bits(permissions: str) -> int:
    """Translate a guest permission string into the core's bit mask."""
    bits = 0
    for letter in permissions:
        bits |= PERMISSION_BITS.get(letter, 0)
    return bits


FAULT_NAMES = {
    FAULT_NONE: "none",
    FAULT_FETCH: "fetch",
    FAULT_READ: "read",
    FAULT_WRITE: "write",
    FAULT_UNSUPPORTED: "unsupported",
    FAULT_DIVIDE: "divide",
}

REGISTERS = ("rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
             "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15")

_U64 = ctypes.c_uint64
_LONG = ctypes.c_long


def codegen_available(library=None) -> bool:
    """True when the core can allocate executable memory and run emitted code.

    The check emits a three-instruction function, runs it and verifies the
    result, so a platform that forbids executable memory reports that here
    instead of failing at the first compiled block.
    """
    library = library or load_library()
    if library is None:
        return False
    return int(library.xpider_codegen_selfcheck()) == 1


def load_library(path: Path = DLL_PATH):
    """Return the loaded library, or None when it has not been built."""
    path = Path(path)
    if not path.is_file():
        return None
    library = ctypes.CDLL(str(path))
    library.xpider_create_at.restype = ctypes.c_void_p
    library.xpider_create_at.argtypes = [ctypes.c_void_p, ctypes.c_size_t, _U64]
    library.xpider_create_empty.restype = ctypes.c_void_p
    library.xpider_create_empty.argtypes = []
    library.xpider_create.restype = ctypes.c_void_p
    library.xpider_create.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    library.xpider_destroy.argtypes = [ctypes.c_void_p]
    library.xpider_map_span.restype = ctypes.c_int
    library.xpider_map_span.argtypes = [ctypes.c_void_p, _U64, _U64,
                                        ctypes.c_void_p, ctypes.c_size_t,
                                        ctypes.c_uint]
    library.xpider_run.restype = _LONG
    library.xpider_run.argtypes = [ctypes.c_void_p, _LONG]
    library.xpider_codegen_selfcheck.argtypes = []
    library.xpider_codegen_selfcheck.restype = ctypes.c_int
    library.xpider_take_writes.argtypes = [ctypes.c_void_p]
    library.xpider_take_writes.restype = _U64
    for name in ("xpider_set_rip", "xpider_set_reg", "xpider_set_flags"):
        getattr(library, name).restype = None
    library.xpider_set_rip.argtypes = [ctypes.c_void_p, _U64]
    library.xpider_set_reg.argtypes = [ctypes.c_void_p, ctypes.c_uint, _U64]
    library.xpider_set_flags.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    library.xpider_set_df.argtypes = [ctypes.c_void_p, ctypes.c_int]
    library.xpider_set_tsc.restype = None
    library.xpider_set_tsc.argtypes = [ctypes.c_void_p, _U64]
    for name in ("xpider_set_xmm", "xpider_get_xmm", "xpider_load_xmm",
                 "xpider_save_xmm", "xpider_set_ymm", "xpider_get_ymm",
                 "xpider_load_ymm", "xpider_save_ymm"):
        getattr(library, name).restype = None
    library.xpider_set_xmm.argtypes = [ctypes.c_void_p, ctypes.c_uint, _U64, _U64]
    library.xpider_get_xmm.argtypes = [ctypes.c_void_p, ctypes.c_uint,
                                       ctypes.POINTER(_U64), ctypes.POINTER(_U64)]
    library.xpider_load_xmm.argtypes = [ctypes.c_void_p, ctypes.POINTER(_U64)]
    library.xpider_save_xmm.argtypes = [ctypes.c_void_p, ctypes.POINTER(_U64)]
    library.xpider_set_ymm.argtypes = [ctypes.c_void_p, ctypes.c_uint, _U64, _U64]
    library.xpider_get_ymm.argtypes = [ctypes.c_void_p, ctypes.c_uint,
                                       ctypes.POINTER(_U64), ctypes.POINTER(_U64)]
    library.xpider_load_ymm.argtypes = [ctypes.c_void_p, ctypes.POINTER(_U64)]
    library.xpider_save_ymm.argtypes = [ctypes.c_void_p, ctypes.POINTER(_U64)]
    library.xpider_load_state.restype = None
    library.xpider_load_state.argtypes = [ctypes.c_void_p, ctypes.POINTER(_U64),
                                          _U64, _U64, ctypes.c_uint]
    library.xpider_save_state.restype = None
    library.xpider_save_state.argtypes = [ctypes.c_void_p, ctypes.POINTER(_U64),
                                          ctypes.POINTER(_U64),
                                          ctypes.POINTER(_U64),
                                          ctypes.POINTER(ctypes.c_uint)]
    for name in ("xpider_get_rip", "xpider_get_tsc", "xpider_fault_address",
                 "xpider_last_instruction", "xpider_fault_rip"):
        getattr(library, name).restype = _U64
        getattr(library, name).argtypes = [ctypes.c_void_p]
    library.xpider_get_reg.restype = _U64
    library.xpider_get_reg.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    for name in ("xpider_halted", "xpider_is_halted", "xpider_fault"):
        getattr(library, name).restype = ctypes.c_int
        getattr(library, name).argtypes = [ctypes.c_void_p]
    library.xpider_flags.restype = ctypes.c_uint
    library.xpider_flags.argtypes = [ctypes.c_void_p]
    library.xpider_reset_fault.argtypes = [ctypes.c_void_p]
    library.xpider_clear_halted.argtypes = [ctypes.c_void_p]
    return library


class NativeCore:
    """A guest CPU backed by the C core over one host buffer per region."""

    def __init__(self, library) -> None:
        self.library = library
        self._cpu = library.xpider_create_empty()
        if not self._cpu:
            raise MemoryError("native core could not allocate a CPU")
        self._buffers = []
        self.spans = []

    def close(self) -> None:
        if getattr(self, "_cpu", None):
            self.library.xpider_destroy(self._cpu)
            self._cpu = None
            self._buffers.clear()

    def __del__(self):  # pragma: no cover - best-effort cleanup
        try:
            self.close()
        except Exception:
            pass

    @property
    def handle(self):
        """The core's own handle, which the code generator passes to a block."""
        return self._cpu

    def map_span(self, start: int, end: int, data, permissions: str = "rwx") -> bool:
        """Back the guest range [start, end) with the writable buffer ``data``."""
        if not isinstance(data, (bytearray, memoryview)):
            raise TypeError("native memory must be a writable bytearray")
        if memoryview(data).readonly:
            raise TypeError("native memory must be writable")
        if end - start != len(memoryview(data)):
            raise ValueError("span size must match the buffer length")
        buffer = (ctypes.c_uint8 * (end - start)).from_buffer(data)
        pointer = ctypes.cast(buffer, ctypes.c_void_p)
        if not self.library.xpider_map_span(self._cpu, start, end, pointer,
                                            end - start,
                                            permission_bits(permissions)):
            return False
        self._buffers.append(buffer)
        self.spans.append((start, end))
        return True

    def run(self, max_steps: int = 100_000) -> int:
        return int(self.library.xpider_run(self._cpu, max_steps))

    def reset_fault(self) -> None:
        self.library.xpider_reset_fault(self._cpu)

    def get_rip(self) -> int:
        return int(self.library.xpider_get_rip(self._cpu))

    def set_rip(self, rip: int) -> None:
        self.library.xpider_set_rip(self._cpu, rip)

    def get_reg(self, index: int) -> int:
        return int(self.library.xpider_get_reg(self._cpu, index))

    def set_reg(self, index: int, value: int) -> None:
        self.library.xpider_set_reg(self._cpu, index, value)

    def regs(self) -> dict:
        return {name: self.get_reg(index)
                for index, name in enumerate(REGISTERS)}

    def load_regs(self, regs: dict) -> None:
        for index, name in enumerate(REGISTERS):
            if name in regs:
                self.set_reg(index, regs[name])

    def load_state(self, regs: dict, rip: int, tsc: int, flags: dict) -> None:
        """Push the whole machine state in one call."""
        values = (_U64 * 16)(*[regs.get(name, 0) for name in REGISTERS])
        self.library.xpider_load_state(self._cpu, values, rip, tsc,
                                       flags_word(flags))

    def load_xmm(self, values) -> None:
        """Push sixteen 128-bit vectors, given as ``(low, high)`` pairs."""
        flat = (_U64 * 32)()
        for index, pair in enumerate(values):
            flat[index * 2] = pair[0]
            flat[index * 2 + 1] = pair[1]
        self.library.xpider_load_xmm(self._cpu, flat)

    def save_xmm(self):
        """Return the sixteen vectors as ``(low, high)`` pairs."""
        flat = (_U64 * 32)()
        self.library.xpider_save_xmm(self._cpu, flat)
        return [(int(flat[index * 2]), int(flat[index * 2 + 1]))
                for index in range(16)]

    def get_xmm(self, index: int):
        low = _U64()
        high = _U64()
        self.library.xpider_get_xmm(self._cpu, index, ctypes.byref(low),
                                    ctypes.byref(high))
        return int(low.value), int(high.value)

    def set_xmm(self, index: int, low: int, high: int) -> None:
        self.library.xpider_set_xmm(self._cpu, index, low, high)

    def load_ymm(self, values) -> None:
        """Push the 128-bit upper halves of the sixteen YMM registers."""
        flat = (_U64 * 32)()
        for index, pair in enumerate(values):
            flat[index * 2] = pair[0]
            flat[index * 2 + 1] = pair[1]
        self.library.xpider_load_ymm(self._cpu, flat)

    def save_ymm(self):
        """Return the YMM upper halves as ``(low, high)`` pairs."""
        flat = (_U64 * 32)()
        self.library.xpider_save_ymm(self._cpu, flat)
        return [(int(flat[index * 2]), int(flat[index * 2 + 1]))
                for index in range(16)]

    def get_ymm(self, index: int):
        low = _U64()
        high = _U64()
        self.library.xpider_get_ymm(self._cpu, index, ctypes.byref(low),
                                    ctypes.byref(high))
        return int(low.value), int(high.value)

    def set_ymm(self, index: int, low: int, high: int) -> None:
        self.library.xpider_set_ymm(self._cpu, index, low, high)

    def save_state(self):
        """Return ``(regs, rip, tsc, flags)`` in one call."""
        values = (_U64 * 16)()
        rip = _U64()
        tsc = _U64()
        flags = ctypes.c_uint()
        self.library.xpider_save_state(self._cpu, values, ctypes.byref(rip),
                                       ctypes.byref(tsc), ctypes.byref(flags))
        return ({name: int(values[index]) for index, name in enumerate(REGISTERS)},
                int(rip.value), int(tsc.value), flags_from_word(flags.value))

    def get_tsc(self) -> int:
        return int(self.library.xpider_get_tsc(self._cpu))

    def set_tsc(self, tsc: int) -> None:
        self.library.xpider_set_tsc(self._cpu, tsc & 0xFFFFFFFFFFFFFFFF)

    def flags(self) -> dict:
        word = self.library.xpider_flags(self._cpu)
        return {name: bool(word & (1 << index))
                for index, name in enumerate(FLAGS)}

    def set_flags(self, flags: dict) -> None:
        word = 0
        for name, bit in FLAG_BITS.items():
            if flags.get(name):
                word |= bit
        self.library.xpider_set_flags(self._cpu, word)

    def set_df(self, df: bool) -> None:
        """Tell the core which way the string instructions walk."""
        self.library.xpider_set_df(self._cpu, 1 if df else 0)

    def halted(self) -> bool:
        return bool(self.library.xpider_halted(self._cpu))

    def clear_halted(self) -> None:
        self.library.xpider_clear_halted(self._cpu)

    def fault(self) -> int:
        return int(self.library.xpider_fault(self._cpu))

    def fault_name(self) -> str:
        return FAULT_NAMES.get(self.fault(), "unknown")

    def fault_address(self) -> int:
        return int(self.library.xpider_fault_address(self._cpu))

    def fault_rip(self) -> int:
        return int(self.library.xpider_fault_rip(self._cpu))

    def last_instruction(self) -> int:
        return int(self.library.xpider_last_instruction(self._cpu))

    def take_writes(self) -> int:
        """Stores that reached guest memory since the last call."""
        return int(self.library.xpider_take_writes(self._cpu))


def load_core(memory, path: Path = DLL_PATH, base: int = 0):
    """Return a NativeCore over one flat ``memory`` buffer, or None."""
    library = load_library(path)
    if library is None:
        return None
    core = NativeCore(library)
    if not core.map_span(base, base + len(memory), memory):
        core.close()
        raise MemoryError("native core rejected the memory buffer")
    return core
