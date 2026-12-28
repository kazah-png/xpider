"""Bounded process-local Win64 fixed and movable memory objects.

Fixed handles are guest pointers; movable handles have independent identities.
Neither family exposes actual host memory, a clipboard or interprocess sharing.
"""
from dataclasses import dataclass

from .process_heap import ProcessHeap

GLOBAL_MEMORY_BASE = 0x7FF904000000
GLOBAL_HANDLE_BASE = 0x7FF905000000
MAX_GLOBAL_OBJECTS = 512
MAX_GLOBAL_IDENTITIES = 65536
GMEM_MOVEABLE = 2
GMEM_ZEROINIT = 0x40
GMEM_DISCARDED = 0x4000
GMEM_INVALID_HANDLE = 0x8000
GMEM_LOCKCOUNT = 0xFF
ERROR_INVALID_HANDLE = 6
ERROR_NOT_ENOUGH_MEMORY = 8
ERROR_INVALID_PARAMETER = 87
ERROR_DISCARDED = 157
ERROR_NOT_LOCKED = 158
ERROR_LOCKED = 212
GLOBAL_MEMORY_SYMBOLS = ("GlobalAlloc", "GlobalReAlloc", "GlobalFree", "GlobalSize",
                         "GlobalHandle", "GlobalLock", "GlobalUnlock", "GlobalFlags")


@dataclass
class _MemoryObject:
    address: int
    movable: bool
    locks: int = 0


class MemoryObjects:
    """One owned allocation family and a distinct opaque identity range."""

    def __init__(self, memory, *, base, handle_base):
        self.memory = memory
        self.heap = ProcessHeap(memory, base=base)
        self._handle_base = handle_base
        self._objects: dict[int, _MemoryObject] = {}
        self._next_identity = 0

    def lookup(self, handle):
        if type(handle) is not int:
            return None
        obj = self._objects.get(handle)
        if obj is None or (obj.address and self.heap.size(obj.address) is None):
            return None
        return obj

    def allocate(self, size, movable=False):
        if not self.heap._valid_size(size):
            return 0
        if len(self._objects) >= MAX_GLOBAL_OBJECTS or (
                movable and self._next_identity >= MAX_GLOBAL_IDENTITIES):
            return 0
        # A zero-byte movable allocation owns a handle but no memory.
        address = 0 if movable and not size else self.heap.allocate(max(1, size))
        if not address and (size or not movable):
            return 0
        handle = self._handle_base + 16 * self._next_identity if movable else address
        try:
            self._objects[handle] = _MemoryObject(address, movable)
        except MemoryError:
            if address:
                self.heap.free(address)
            return 0
        if movable:
            self._next_identity += 1
        return handle

    def reallocate(self, handle, size, allow_move):
        obj = self.lookup(handle)
        if obj is None:
            return 0, ERROR_INVALID_HANDLE
        if obj.movable and size == 0:
            # The explicit discard route keeps identity but never discards
            # memory with outstanding locks.
            if not allow_move:
                return 0, ERROR_INVALID_PARAMETER
            if obj.locks:
                return 0, ERROR_LOCKED
            if obj.address and not self.heap.free(obj.address):
                return 0, ERROR_INVALID_HANDLE
            obj.address = 0
            return handle, 0
        if not obj.address:
            address = self.heap.allocate(size)
        else:
            in_place = not allow_move and (not obj.movable or bool(obj.locks))
            address = self.heap.reallocate(obj.address, max(1, size),
                                           in_place_only=in_place)
        if not address:
            return 0, ERROR_NOT_ENOUGH_MEMORY
        obj.address = address
        if obj.movable:
            return handle, 0
        if address != handle:
            del self._objects[handle]
            self._objects[address] = obj
        return address, 0

    def size(self, handle):
        obj = self.lookup(handle)
        if obj is None:
            return None
        return self.heap.size(obj.address) if obj.address else 0

    def free(self, handle):
        obj = self.lookup(handle)
        if obj is None or (obj.address and not self.heap.free(obj.address)):
            return False
        del self._objects[handle]
        return True

    def from_pointer(self, pointer):
        if type(pointer) is not int or pointer <= 0:
            return 0
        for handle, obj in self._objects.items():
            if obj.address == pointer and self.lookup(handle) is not None:
                return handle
        return 0


class GlobalMemory(MemoryObjects):
    """Live ownership ledger independent of LocalAlloc and all other heaps."""

    def __init__(self, memory):
        super().__init__(memory, base=GLOBAL_MEMORY_BASE, handle_base=GLOBAL_HANDLE_BASE)


def memory_object_services(table: MemoryObjects, *, prefix, set_last_error=None):
    """Shared bounded ABI; fixed unlock differs between Local and Global."""
    def fail(code, result=0):
        if set_last_error is not None:
            set_last_error(code)
        return result

    def dword(value):
        return value & 0xFFFFFFFF if type(value) is int and 0 <= value < 1 << 64 else None

    def valid_size(value):
        return type(value) is int and 0 <= value < 1 << 64

    def alloc(flags=0, size=0, *_rest):
        kind = dword(flags)
        if kind not in (0, GMEM_MOVEABLE, GMEM_ZEROINIT, GMEM_MOVEABLE | GMEM_ZEROINIT) or not valid_size(size):
            return fail(ERROR_INVALID_PARAMETER)
        return table.allocate(size, bool(kind & GMEM_MOVEABLE)) or fail(ERROR_NOT_ENOUGH_MEMORY)

    def realloc(handle=0, size=0, flags=0, *_rest):
        kind = dword(flags)
        if kind not in (0, GMEM_MOVEABLE, GMEM_ZEROINIT, GMEM_MOVEABLE | GMEM_ZEROINIT) or not valid_size(size):
            return fail(ERROR_INVALID_PARAMETER)
        result, error = table.reallocate(handle, size, bool(kind & GMEM_MOVEABLE))
        return fail(error) if error else result

    def free(handle=0, *_rest):
        if type(handle) is not int or not 0 <= handle < 1 << 64:
            return fail(ERROR_INVALID_PARAMETER)
        if handle == 0 or table.free(handle):
            return 0
        return fail(ERROR_INVALID_HANDLE, handle)

    def size(handle=0, *_rest):
        obj = table.lookup(handle)
        if obj is None:
            return fail(ERROR_INVALID_HANDLE)
        return table.heap.size(obj.address) if obj.address else fail(ERROR_DISCARDED)

    def identity(pointer=0, *_rest):
        return table.from_pointer(pointer) or fail(ERROR_INVALID_HANDLE)

    def lock(handle=0, *_rest):
        obj = table.lookup(handle)
        if obj is None:
            return fail(ERROR_INVALID_HANDLE)
        if not obj.address:
            return fail(ERROR_DISCARDED)
        if obj.movable:
            # Bound the disclosed low-byte count rather than wrapping it.
            if obj.locks == GMEM_LOCKCOUNT:
                return fail(ERROR_NOT_ENOUGH_MEMORY)
            obj.locks += 1
        return obj.address

    def unlock(handle=0, *_rest):
        obj = table.lookup(handle)
        if obj is None:
            return fail(ERROR_INVALID_HANDLE)
        if not obj.movable:
            return 1 if prefix == "Global" else fail(ERROR_NOT_LOCKED)
        if obj.locks == 0:
            return fail(ERROR_NOT_LOCKED)
        obj.locks -= 1
        # FALSE is successful when the last lock was released.
        return 1 if obj.locks else fail(0)

    def flags(handle=0, *_rest):
        obj = table.lookup(handle)
        if obj is None:
            return fail(ERROR_INVALID_HANDLE, GMEM_INVALID_HANDLE)
        return obj.locks | (0 if obj.address else GMEM_DISCARDED)

    return {("kernel32.dll", prefix + name): callback for name, callback in (
        ("Alloc", alloc), ("ReAlloc", realloc), ("Free", free),
        ("Size", size), ("Lock", lock), ("Handle", identity),
        ("Unlock", unlock), ("Flags", flags),
    )}


def global_memory_services(table: GlobalMemory, *, set_last_error=None):
    """Fixed and movable memory only; no GMEM_MODIFY or sharing semantics."""
    return memory_object_services(table, prefix="Global", set_last_error=set_last_error)
