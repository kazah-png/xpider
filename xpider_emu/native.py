"""Load the optional native core (build/xpider_core.dll) through ctypes.

The core is an experiment: it runs a small integer subset over one flat memory
buffer. Everything else stays on the Python path, so a missing DLL only means
``load_core()`` returns ``None``.
"""

import ctypes
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DLL_PATH = ROOT / "build" / "xpider_core.dll"

FLAGS = ("cf", "pf", "zf", "sf", "of")


class NativeCore:
    def __init__(self, library, memory: bytearray) -> None:
        self._lib = library
        self.memory = memory
        self._buffer = (ctypes.c_uint8 * len(memory)).from_buffer(memory)
        self._cpu = library.xpider_create(ctypes.cast(self._buffer, ctypes.c_void_p),
                                          len(memory))

    def run(self, max_steps: int = 100_000) -> int:
        return self._lib.xpider_run(self._cpu, max_steps)

    def get_reg(self, index: int) -> int:
        return self._lib.xpider_get_reg(self._cpu, index)

    def get_rip(self) -> int:
        return self._lib.xpider_get_rip(self._cpu)

    def get_tsc(self) -> int:
        return self._lib.xpider_get_tsc(self._cpu)

    def halted(self) -> bool:
        return bool(self._lib.xpider_halted(self._cpu))

    def flags(self) -> dict:
        word = self._lib.xpider_flags(self._cpu)
        return {name: bool(word & (1 << index)) for index, name in enumerate(FLAGS)}


def load_core(memory: bytearray, path: Path = DLL_PATH):
    """Return a NativeCore over ``memory``, or None when the DLL is missing."""
    if not path.is_file():
        return None
    library = ctypes.CDLL(str(path))
    library.xpider_create.restype = ctypes.c_void_p
    library.xpider_create.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    library.xpider_run.restype = ctypes.c_long
    library.xpider_run.argtypes = [ctypes.c_void_p, ctypes.c_long]
    library.xpider_get_reg.restype = ctypes.c_uint64
    library.xpider_get_reg.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    library.xpider_get_rip.restype = ctypes.c_uint64
    library.xpider_get_rip.argtypes = [ctypes.c_void_p]
    library.xpider_get_tsc.restype = ctypes.c_uint64
    library.xpider_get_tsc.argtypes = [ctypes.c_void_p]
    library.xpider_halted.restype = ctypes.c_int
    library.xpider_halted.argtypes = [ctypes.c_void_p]
    library.xpider_flags.restype = ctypes.c_uint
    library.xpider_flags.argtypes = [ctypes.c_void_p]
    return NativeCore(library, memory)
