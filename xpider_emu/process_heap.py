"""One bounded default process heap for synthetic Win64 import services.

The handle is opaque; its blocks reside in a separate guest arena, not the
VirtualAlloc reservation ledger. No host heap, heap internals or platform
protection behaviour is exposed.
"""

from .allocator import GuestArena
from .memory import MemoryFault


PROCESS_HEAP_HANDLE = 0x7FF901000000
PROCESS_HEAP_BASE = 0x7FF902000000
PROCESS_HEAP_SIZE = 0x1000000
PROCESS_HEAP_MAX_BLOCK = 0x400000
PROCESS_HEAP_MAX_BLOCKS = 512
HEAP_ZERO_MEMORY = 8
HEAP_REALLOC_IN_PLACE_ONLY = 16
SIZE_FAILURE = (1 << 64) - 1
ERROR_INVALID_PARAMETER = 87


class ProcessHeap:
    """Track requested byte sizes independently of the 16-byte backing."""

    def __init__(self, memory) -> None:
        self.memory = memory
        self.arena = GuestArena(memory, PROCESS_HEAP_BASE, PROCESS_HEAP_SIZE,
                                max_allocation=PROCESS_HEAP_MAX_BLOCK,
                                max_allocations=PROCESS_HEAP_MAX_BLOCKS)
        self._sizes: dict[int, int] = {}

    @staticmethod
    def _valid_size(size):
        return type(size) is int and 0 <= size <= PROCESS_HEAP_MAX_BLOCK

    def allocate(self, size: int) -> int:
        if not self._valid_size(size):
            return 0
        address = self.arena.allocate(max(1, size))
        if address is None:
            return 0
        try:
            self._sizes[address] = size
        except MemoryError:
            self.arena.free(address)
            return 0
        return address

    def size(self, address: int) -> int | None:
        if type(address) is not int or self.arena.capacity(address) is None:
            return None
        return self._sizes.get(address)

    def free(self, address: int) -> bool:
        if self.size(address) is None or not self.arena.free(address):
            return False
        del self._sizes[address]
        return True

    def reallocate(self, address: int, size: int, *, in_place_only=False) -> int:
        if not self._valid_size(size):
            return 0
        old = self.size(address)
        if old is None:
            return 0
        capacity = self.arena.capacity(address)
        if size <= capacity:
            # Keep backing capacity on shrink. Bytes newly exposed after
            # growth are always zero in this deterministic guest model.
            try:
                if size > old:
                    self.memory.write(address + old, bytes(size - old))
            except MemoryFault:
                return 0
            self._sizes[address] = size
            return address
        if in_place_only:
            return 0
        # Read before allocating, and keep the original mapping live until
        # all new bytes and the requested-size record have been installed.
        try:
            prefix = self.memory.read(address, old) if old else b""
        except MemoryFault:
            return 0
        new = self.allocate(size)
        if new == 0:
            return 0
        try:
            if prefix:
                self.memory.write(new, prefix)
        except MemoryFault:
            self.free(new)
            return 0
        if not self.free(address):
            self.free(new)
            return 0
        return new


PROCESS_HEAP_SYMBOLS = ("GetProcessHeap", "HeapAlloc", "HeapReAlloc", "HeapSize", "HeapFree")


def process_heap_services(heap: ProcessHeap, *, set_last_error=None):
    """Expose the single default heap, preserving each API's error convention."""
    def valid_handle(handle):
        return type(handle) is int and handle == PROCESS_HEAP_HANDLE

    def dword(value):
        return value & 0xFFFFFFFF if type(value) is int and 0 <= value < 1 << 64 else None

    def get_process_heap(*_args):
        return PROCESS_HEAP_HANDLE

    def heap_alloc(handle=0, flags=0, size=0, *_rest):
        if not valid_handle(handle) or dword(flags) not in (0, HEAP_ZERO_MEMORY):
            return 0
        return heap.allocate(size)

    def heap_realloc(handle=0, flags=0, address=0, size=0, *_rest):
        kind = dword(flags)
        if (not valid_handle(handle) or kind is None
                or kind & ~(HEAP_ZERO_MEMORY | HEAP_REALLOC_IN_PLACE_ONLY)):
            return 0
        return heap.reallocate(address, size, in_place_only=bool(kind & HEAP_REALLOC_IN_PLACE_ONLY))

    def heap_size(handle=0, flags=0, address=0, *_rest):
        if not valid_handle(handle) or dword(flags) != 0:
            return SIZE_FAILURE
        size = heap.size(address)
        return SIZE_FAILURE if size is None else size

    def heap_free(handle=0, flags=0, address=0, *_rest):
        if valid_handle(handle) and dword(flags) == 0 and heap.free(address):
            return 1
        if set_last_error is not None:
            set_last_error(ERROR_INVALID_PARAMETER)
        return 0

    return {
        ("kernel32.dll", "GetProcessHeap"): get_process_heap,
        ("kernel32.dll", "HeapAlloc"): heap_alloc,
        ("kernel32.dll", "HeapReAlloc"): heap_realloc,
        ("kernel32.dll", "HeapSize"): heap_size,
        ("kernel32.dll", "HeapFree"): heap_free,
    }
