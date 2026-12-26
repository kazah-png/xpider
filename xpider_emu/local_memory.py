"""Fixed local-memory objects for explicit synthetic Win64 allocation services.

The guest pointer is the handle. A separate bounded allocation ledger prevents
mismatched allocation families from freeing each other's guest mappings.
"""
from .process_heap import ProcessHeap

LOCAL_MEMORY_BASE = 0x7FF903000000
LMEM_MOVEABLE = 2
LMEM_ZEROINIT = 0x40
LMEM_INVALID_HANDLE = 0x8000
ERROR_INVALID_HANDLE = 6
ERROR_NOT_ENOUGH_MEMORY = 8
ERROR_INVALID_PARAMETER = 87
ERROR_NOT_LOCKED = 158
LOCAL_MEMORY_SYMBOLS = ("LocalAlloc", "LocalReAlloc", "LocalFree", "LocalSize",
                        "LocalHandle", "LocalLock", "LocalUnlock", "LocalFlags")


class LocalMemory(ProcessHeap):
    """Fixed guest blocks with a minimum logical extent of one byte."""

    def __init__(self, memory):
        super().__init__(memory, base=LOCAL_MEMORY_BASE)

    def allocate(self, size):
        if not self._valid_size(size):
            return 0
        return super().allocate(max(1, size))

    def reallocate(self, address, size, *, in_place_only=False):
        if not self._valid_size(size):
            return 0
        return super().reallocate(address, max(1, size), in_place_only=in_place_only)


def local_memory_services(heap: LocalMemory, *, set_last_error=None):
    """Only fixed local objects; movable handles and LMEM_MODIFY are absent."""
    def fail(code, result=0):
        if set_last_error is not None:
            set_last_error(code)
        return result

    def dword(value):
        return value & 0xFFFFFFFF if type(value) is int and 0 <= value < 1 << 64 else None

    def valid_size(value):
        return type(value) is int and 0 <= value < 1 << 64

    def alloc(flags=0, size=0, *_rest):
        if dword(flags) not in (0, LMEM_ZEROINIT) or not valid_size(size):
            return fail(ERROR_INVALID_PARAMETER)
        return heap.allocate(size) or fail(ERROR_NOT_ENOUGH_MEMORY)

    def realloc(handle=0, size=0, flags=0, *_rest):
        kind = dword(flags)
        if kind not in (0, LMEM_ZEROINIT, LMEM_MOVEABLE, LMEM_MOVEABLE | LMEM_ZEROINIT) or not valid_size(size):
            return fail(ERROR_INVALID_PARAMETER)
        if heap.size(handle) is None:
            return fail(ERROR_INVALID_HANDLE)
        return heap.reallocate(handle, size, in_place_only=not bool(kind & LMEM_MOVEABLE)) or fail(ERROR_NOT_ENOUGH_MEMORY)

    def free(handle=0, *_rest):
        if type(handle) is not int or not 0 <= handle < 1 << 64:
            return fail(ERROR_INVALID_PARAMETER)
        if handle == 0 or heap.free(handle):
            return 0
        return fail(ERROR_INVALID_HANDLE, handle)

    def size(handle=0, *_rest):
        extent = heap.size(handle)
        return fail(ERROR_INVALID_HANDLE) if extent is None else extent

    def identity(handle=0, *_rest):
        return fail(ERROR_INVALID_HANDLE) if heap.size(handle) is None else handle

    def unlock(handle=0, *_rest):
        # A fixed object has no positive lock count.
        return fail(ERROR_INVALID_HANDLE if heap.size(handle) is None else ERROR_NOT_LOCKED)

    def flags(handle=0, *_rest):
        return fail(ERROR_INVALID_HANDLE, LMEM_INVALID_HANDLE) if heap.size(handle) is None else 0

    return {("kernel32.dll", name): callback for name, callback in (
        ("LocalAlloc", alloc), ("LocalReAlloc", realloc), ("LocalFree", free),
        ("LocalSize", size), ("LocalLock", identity), ("LocalHandle", identity),
        ("LocalUnlock", unlock), ("LocalFlags", flags),
    )}
