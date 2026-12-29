"""Bounded default and private heaps for synthetic Win64 import services.

Handles are opaque; each heap's blocks reside in a separate guest arena, not the
VirtualAlloc reservation ledger. No host heap, heap internals or platform
protection behaviour is exposed.
"""

import struct

from .allocator import GuestArena
from .memory import MemoryFault


PROCESS_HEAP_HANDLE = 0x7FF901000000
PROCESS_HEAP_BASE = 0x7FF902000000
PROCESS_HEAP_SIZE = 0x1000000
PROCESS_HEAP_MAX_BLOCK = 0x400000
PROCESS_HEAP_MAX_BLOCKS = 512
PRIVATE_HEAP_BASE = 0x7FF910000000
PRIVATE_HEAP_HANDLE_BASE = 0x7FF901001000
MAX_PRIVATE_HEAPS = 8
MAX_PRIVATE_HEAP_IDENTITIES = 65536
HEAP_PAGE_SIZE = 0x1000
HEAP_ZERO_MEMORY = 8
HEAP_REALLOC_IN_PLACE_ONLY = 16
SIZE_FAILURE = (1 << 64) - 1
ERROR_INVALID_HANDLE = 6
ERROR_INVALID_PARAMETER = 87
ERROR_INSUFFICIENT_BUFFER = 122
ERROR_INVALID_DATA = 13
ERROR_NO_MORE_ITEMS = 259
PROCESS_HEAP_ENTRY_BUSY = 4
HEAP_COMPATIBILITY_INFORMATION = 0
HEAP_SUMMARY_LAYOUT = struct.Struct("<I4x4Q")
HEAP_ENTRY_LAYOUT = struct.Struct("<QIBBH24x")  # Win64 PROCESS_HEAP_ENTRY, busy only


class ProcessHeap:
    """Track requested byte sizes independently of the 16-byte backing."""

    def __init__(self, memory, *, base=PROCESS_HEAP_BASE, size=PROCESS_HEAP_SIZE) -> None:
        self.memory = memory
        self.max_block = min(size, PROCESS_HEAP_MAX_BLOCK)
        self.capacity_limit = size
        self.arena = GuestArena(memory, base, size,
                                max_allocation=self.max_block,
                                max_allocations=PROCESS_HEAP_MAX_BLOCKS)
        self._sizes: dict[int, int] = {}

    def _valid_size(self, size):
        return type(size) is int and 0 <= size <= self.max_block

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

    def _checked_block(self, address: int) -> int | None:
        """Return the requested extent only when its backing is still owned."""
        if type(address) is not int:
            return None
        requested = self._sizes.get(address)
        capacity = self.arena.capacity(address)
        if (not self._valid_size(requested) or capacity is None
                or capacity < max(1, requested)):
            return None
        return requested

    def validate(self, address: int = 0) -> bool:
        if type(address) is not int:
            return False
        if address:
            return self._checked_block(address) is not None
        return (len(self._sizes) == self.arena.allocation_count
                and all(self._checked_block(at) is not None for at in self._sizes))

    def summary(self) -> bytes | None:
        """Describe only owned guest mappings, excluding foreign arena gaps."""
        if not self.validate():
            return None
        # The arena does not reserve address space ahead of allocation.
        # Its reserved extent in this model is the actually mapped
        # backing, and its maximum is the configured descriptive cap.
        committed = self.arena.used_bytes
        return HEAP_SUMMARY_LAYOUT.pack(HEAP_SUMMARY_LAYOUT.size, sum(self._sizes.values()),
                                        committed, committed, self.capacity_limit)

    def busy_entries(self) -> tuple[bytes, ...] | None:
        """Live allocated blocks only, in address order; no host or free metadata."""
        if not self.validate():
            return None
        # There are no in-band heap control records or regions in the
        # synthetic arena. Report the logical size and a zero overhead
        # field, not the allocator's unexposed retained padded capacity.
        return tuple(HEAP_ENTRY_LAYOUT.pack(at, self._sizes[at], 0, 0,
                                            PROCESS_HEAP_ENTRY_BUSY)
                     for at in sorted(self._sizes))

    def free(self, address: int) -> bool:
        if self.size(address) is None or not self.arena.free(address):
            return False
        del self._sizes[address]
        return True

    def free_all(self) -> bool:
        """Release every live block after checking the whole ownership ledger."""
        addresses = tuple(self._sizes)
        if any(self.arena.capacity(address) is None for address in addresses):
            return False
        # The guest service is synchronous; no other guest can change the
        # mappings between this check and the unmaps.
        for address in addresses:
            if not self.free(address):
                return False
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


class ProcessHeapTable:
    """One stable default handle and a small set of private heap identities."""

    def __init__(self, default: ProcessHeap) -> None:
        self.memory = default.memory
        self._heaps: dict[int, tuple[int | None, ProcessHeap]] = {
            PROCESS_HEAP_HANDLE: (None, default),
        }
        self._next_identity = 0

    @property
    def handles(self) -> tuple[int, ...]:
        """Default first, then live private heaps in creation order."""
        return tuple(self._heaps)

    def lookup(self, handle: int) -> ProcessHeap | None:
        if type(handle) is not int:
            return None
        entry = self._heaps.get(handle)
        return None if entry is None else entry[1]

    def create(self, initial: int, maximum: int) -> int:
        if (not all(type(v) is int and 0 <= v <= PROCESS_HEAP_SIZE
                    for v in (initial, maximum))
                or (maximum and initial > maximum)
                or len(self._heaps) > MAX_PRIVATE_HEAPS
                or self._next_identity >= MAX_PRIVATE_HEAP_IDENTITIES):
            return 0
        used = {slot for slot, _ in self._heaps.values()}
        slot = next(i for i in range(MAX_PRIVATE_HEAPS) if i not in used)
        # In this bounded mapping model the initial size is a checked hint,
        # not an eager backing allocation. The maximum is a rounded cap.
        capacity = ((maximum + HEAP_PAGE_SIZE - 1) & -HEAP_PAGE_SIZE
                    if maximum else PROCESS_HEAP_SIZE)
        handle = PRIVATE_HEAP_HANDLE_BASE + 16 * self._next_identity
        base = PRIVATE_HEAP_BASE + slot * PROCESS_HEAP_SIZE
        self._heaps[handle] = (slot, ProcessHeap(self.memory, base=base, size=capacity))
        self._next_identity += 1
        return handle

    def destroy(self, handle: int) -> bool:
        heap = self.lookup(handle)
        if heap is None or handle == PROCESS_HEAP_HANDLE or not heap.free_all():
            return False
        del self._heaps[handle]
        return True


PROCESS_HEAP_SYMBOLS = ("GetProcessHeap", "HeapAlloc", "HeapReAlloc", "HeapSize", "HeapFree",
                        "HeapCreate", "HeapDestroy", "GetProcessHeaps", "HeapValidate", "HeapWalk",
                        "HeapQueryInformation", "HeapSummary")


def process_heap_services(heap: ProcessHeap | ProcessHeapTable, *, set_last_error=None):
    """Expose the bounded heap table, preserving each API's error convention."""
    table = heap if isinstance(heap, ProcessHeapTable) else ProcessHeapTable(heap)

    def fail(error=ERROR_INVALID_PARAMETER):
        if set_last_error is not None:
            set_last_error(error)
        return 0

    def dword(value):
        return value & 0xFFFFFFFF if type(value) is int and 0 <= value < 1 << 64 else None

    def get_process_heap(*_args):
        return PROCESS_HEAP_HANDLE

    def heap_alloc(handle=0, flags=0, size=0, *_rest):
        selected = table.lookup(handle)
        if selected is None or dword(flags) not in (0, HEAP_ZERO_MEMORY):
            return 0
        return selected.allocate(size)

    def heap_realloc(handle=0, flags=0, address=0, size=0, *_rest):
        selected = table.lookup(handle)
        kind = dword(flags)
        if (selected is None or kind is None
                or kind & ~(HEAP_ZERO_MEMORY | HEAP_REALLOC_IN_PLACE_ONLY)):
            return 0
        return selected.reallocate(address, size,
                                   in_place_only=bool(kind & HEAP_REALLOC_IN_PLACE_ONLY))

    def heap_size(handle=0, flags=0, address=0, *_rest):
        selected = table.lookup(handle)
        if selected is None or dword(flags) != 0:
            return SIZE_FAILURE
        size = selected.size(address)
        return SIZE_FAILURE if size is None else size

    def heap_free(handle=0, flags=0, address=0, *_rest):
        selected = table.lookup(handle)
        if selected is not None and dword(flags) == 0 and selected.free(address):
            return 1
        return fail()

    def heap_create(flags=0, initial=0, maximum=0, *_rest):
        if dword(flags) != 0:
            return fail()
        return table.create(initial, maximum) or fail()

    def heap_destroy(handle=0, *_rest):
        return 1 if table.destroy(handle) else fail()

    def get_process_heaps(capacity=0, output=0, *_rest):
        count = dword(capacity)
        if count is None:
            return fail()
        handles = table.handles
        prefix = handles[:min(count, len(handles))]
        if prefix:
            if type(output) is not int or output <= 0:
                return fail()
            try:
                table.memory.write(output, struct.pack("<" + "Q" * len(prefix), *prefix))
            except MemoryFault:
                return fail()
        return len(handles)

    def heap_validate(handle=0, flags=0, address=0, *_rest):
        selected = table.lookup(handle)
        # Microsoft's validation API has no extended last-error result.
        return int(selected is not None and dword(flags) == 0
                   and selected.validate(address))

    def u64(value):
        return type(value) is int and 0 <= value < 1 << 64

    def heap_query_information(handle=0, info_class=0, output=0, capacity=0,
                               returned_length=0, *_rest):
        if table.lookup(handle) is None:
            return fail(ERROR_INVALID_HANDLE)
        if (dword(info_class) != HEAP_COMPATIBILITY_INFORMATION
                or not u64(capacity) or not u64(returned_length)):
            return fail()
        extent = min(capacity, 4)
        if (extent and u64(output) and output and returned_length
                and output < returned_length + 8 and returned_length < output + extent):
            return fail()
        # The heap is the synthetic standard allocation family, never
        # LFH or a native heap. Short probes can report the required size
        # without touching the payload.
        try:
            if returned_length:
                table.memory.check_write(returned_length, 8)
            if capacity >= 4:
                if not u64(output) or not output:
                    return fail()
                table.memory.check_write(output, 4)
        except MemoryFault:
            return fail()
        if returned_length:
            table.memory.write(returned_length, (4).to_bytes(8, "little"))
        if capacity < 4:
            return fail(ERROR_INSUFFICIENT_BUFFER)
        table.memory.write(output, bytes(4))
        return 1

    def heap_summary(handle=0, flags=0, pointer=0, *_rest):
        selected = table.lookup(handle)
        if selected is None:
            return fail(ERROR_INVALID_HANDLE)
        if dword(flags) != 0 or not u64(pointer) or not pointer:
            return fail()
        try:
            if int.from_bytes(table.memory.read(pointer, 4), "little") != HEAP_SUMMARY_LAYOUT.size:
                return fail()
            table.memory.check_write(pointer, HEAP_SUMMARY_LAYOUT.size)
        except MemoryFault:
            return fail()
        record = selected.summary()
        if record is None:
            return fail(ERROR_INVALID_DATA)
        table.memory.write(pointer, record)
        return 1

    def heap_walk(handle=0, pointer=0, *_rest):
        selected = table.lookup(handle)
        if selected is None or type(pointer) is not int or pointer <= 0:
            return fail()
        try:
            previous = table.memory.read(pointer, HEAP_ENTRY_LAYOUT.size)
            table.memory.check_write(pointer, HEAP_ENTRY_LAYOUT.size)
        except MemoryFault:
            return fail()
        entries = selected.busy_entries()
        if entries is None:
            return fail(ERROR_INVALID_DATA)
        if previous[:8] == bytes(8):
            index = 0
        else:
            # The complete preceding record must still describe a live
            # block of this heap. No hidden cursor or allocation is made.
            try:
                index = entries.index(previous) + 1
            except ValueError:
                return fail()
        if index == len(entries):
            return fail(ERROR_NO_MORE_ITEMS)
        table.memory.write(pointer, entries[index])
        return 1

    return {
        ("kernel32.dll", "GetProcessHeap"): get_process_heap,
        ("kernel32.dll", "HeapAlloc"): heap_alloc,
        ("kernel32.dll", "HeapReAlloc"): heap_realloc,
        ("kernel32.dll", "HeapSize"): heap_size,
        ("kernel32.dll", "HeapFree"): heap_free,
        ("kernel32.dll", "HeapCreate"): heap_create,
        ("kernel32.dll", "HeapDestroy"): heap_destroy,
        ("kernel32.dll", "GetProcessHeaps"): get_process_heaps,
        ("kernel32.dll", "HeapValidate"): heap_validate,
        ("kernel32.dll", "HeapWalk"): heap_walk,
        ("kernel32.dll", "HeapQueryInformation"): heap_query_information,
        ("kernel32.dll", "HeapSummary"): heap_summary,
    }
