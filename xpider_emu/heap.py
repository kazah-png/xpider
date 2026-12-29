"""A bounded guest heap behind synthetic VirtualAlloc/VirtualFree.

The heap lives in its own guest address range. Allocations are rounded to a
64 KiB granule; whole reservations may be committed, decommitted and released.
Reserved ranges consume addresses but no guest backing bytes. Nothing is
backed by host memory beyond the guest regions themselves.
"""


import struct

from .memory import MemoryFault
from .process_heap import ProcessHeap, PROCESS_HEAP_SYMBOLS, process_heap_services
from .local_memory import LocalMemory, LOCAL_MEMORY_SYMBOLS, local_memory_services
from .global_memory import GlobalMemory, GLOBAL_MEMORY_SYMBOLS, global_memory_services
from .system_info import SYSTEM_SYMBOLS, system_services


HEAP_BASE = 0x7FF900000000
HEAP_SIZE = 0x1000000          # 16 MiB
GRANULARITY = 0x10000          # 64 KiB, the Windows allocation granularity
MAX_REGIONS = 256
MEM_COMMIT = 0x1000
MEM_RESERVE = 0x2000
MEM_DECOMMIT = 0x4000
MEM_RELEASE = 0x8000
MEM_FREE = 0x10000
MEM_PRIVATE = 0x20000
MEM_MAPPED = 0x40000
PAGE_READONLY = 2
PAGE_READWRITE = 4
DATA_PERMISSIONS = {PAGE_READONLY: "r", PAGE_READWRITE: "rw"}
DATA_PROTECT = {v: k for k, v in DATA_PERMISSIONS.items()}
QUERY_PAGE_SIZE = 0x1000
QUERY_RECORD = struct.Struct("<QQI4xQIII4x")
ERROR_INVALID_PARAMETER = 87


class GuestHeap:
    """First-fit allocator over a fixed guest reserve."""

    def __init__(self, memory) -> None:
        self.memory = memory
        self._free = [(HEAP_BASE, HEAP_SIZE)]
        self._live: dict[int, tuple[int, object | None]] = {}

    @property
    def live_regions(self) -> tuple[int, ...]:
        return tuple(sorted(self._live))

    def reserved_ranges(self) -> tuple[tuple[int, int], ...]:
        """Every live address reservation, including already committed ones."""
        return tuple(sorted((base, base + size)
                            for base, (size, _) in self._live.items()))

    @staticmethod
    def _rounded_size(size):
        if type(size) is not int or not 0 <= size <= HEAP_SIZE:
            return None
        return max(GRANULARITY, -(-size // GRANULARITY) * GRANULARITY)

    def _unmapped(self, base, size):
        return not any(base < end and start < base + size
                       for start, end in self.memory.mapped_ranges())

    def _claim(self, address, size, *, committed):
        if (type(address) is not int or not 0 <= address < 1 << 64
                or size is None or len(self._live) >= MAX_REGIONS):
            return 0
        for index, (start, length) in enumerate(self._free):
            base = address if address else start
            if base % GRANULARITY or base < start or base + size > start + length:
                continue
            if not self._unmapped(base, size):
                return 0
            token = None
            if committed:
                try:
                    token = self.memory.map(base, size, "rw")
                except (MemoryError, ValueError):
                    return 0
            self._live[base] = (size, token)
            remaining = []
            if base > start:
                remaining.append((start, base - start))
            tail = start + length - (base + size)
            if tail:
                remaining.append((base + size, tail))
            self._free[index:index + 1] = remaining
            return base
        return 0

    def allocate(self, address: int = 0, size: int = 0) -> int:
        """Reserve and commit guest memory; return the base address or 0."""
        return self._claim(address, self._rounded_size(size), committed=True)

    def reserve(self, address: int, size: int) -> int:
        """Claim a whole granule-rounded reservation without mapping bytes."""
        if type(size) is not int or size <= 0:
            return 0
        return self._claim(address, self._rounded_size(size), committed=False)

    def commit(self, address: int, size: int) -> int:
        """Commit exactly one reservation (after granule rounding)."""
        if type(address) is not int or type(size) is not int or size <= 0:
            return 0
        entry = self._live.get(address)
        if entry is None or self._rounded_size(size) != entry[0]:
            return 0
        extent, token = entry
        if token is not None:
            # Repeated commits do not discard existing bytes.
            return address if self.memory.owns_mapping(address, extent, token) else 0
        if not self._unmapped(address, extent):
            return 0
        try:
            token = self.memory.map(address, extent, "rw")
        except (MemoryError, ValueError):
            return 0
        self._live[address] = (extent, token)
        return address

    def decommit(self, address: int, size: int = 0) -> int:
        """Drop the backing storage but keep the whole reservation."""
        if type(address) is not int or type(size) is not int or size < 0:
            return 0
        entry = self._live.get(address)
        if entry is None or (size and self._rounded_size(size) != entry[0]):
            return 0
        extent, token = entry
        if token is None:
            return int(self._unmapped(address, extent))
        try:
            self.memory.unmap(address, extent, token=token)
        except ValueError:
            return 0
        self._live[address] = (extent, None)
        return 1

    def release(self, address: int) -> int:
        if type(address) is not int:
            return 0
        entry = self._live.get(address)
        if entry is None:
            return 0
        size, token = entry
        if token is None:
            if not self._unmapped(address, size):
                return 0
        else:
            try:
                self.memory.unmap(address, size, token=token)
            except ValueError:
                return 0
        del self._live[address]
        self._free.append((address, size))
        self._free.sort()
        merged = []
        for start, length in self._free:
            if merged and merged[-1][0] + merged[-1][1] == start:
                merged[-1] = (merged[-1][0], merged[-1][1] + length)
            else:
                merged.append((start, length))
        self._free = merged
        return 1

    def protect(self, address, size, protection, old_pointer) -> int:
        """Change a whole committed heap allocation, returning old DWORD out of line."""
        if (type(address) is not int or type(size) is not int
                or type(protection) is not int or protection not in DATA_PERMISSIONS
                or type(old_pointer) is not int or not 0 < old_pointer <= (1 << 64)-4):
            return 0
        entry = self._live.get(address)
        if entry is None or entry[1] is None or size != entry[0]:
            return 0
        extent, token = entry
        # The result cannot be inside the allocation whose writability
        # changes. Validate it before altering any mapping or output.
        if address < old_pointer + 4 and old_pointer < address + extent:
            return 0
        try:
            self.memory.check_write(old_pointer, 4)
            old = self.memory.protect_data(address, extent, DATA_PERMISSIONS[protection],
                                           token=token)
        except (MemoryFault, ValueError):
            return 0
        self.memory.write(old_pointer, struct.pack("<I", DATA_PROTECT[old]))
        return 1

    def query(self, address: int) -> bytes | None:
        """Return a 48-byte x64 record within this synthetic heap only."""
        if type(address) is not int or not HEAP_BASE <= address < HEAP_BASE + HEAP_SIZE:
            return None
        page = address & -QUERY_PAGE_SIZE
        for base, (size, token) in self._live.items():
            if base <= page < base + size:
                if token is None:
                    if not self._unmapped(base, size):
                        return None
                    state, protect = MEM_RESERVE, 0
                else:
                    if not self.memory.owns_mapping(base, size, token):
                        return None
                    protect = DATA_PROTECT.get(self.memory.permissions_at(base))
                    if protect is None:
                        return None
                    state = MEM_COMMIT
                return QUERY_RECORD.pack(page, base, PAGE_READWRITE,
                                         base + size - page, state,
                                         protect, MEM_PRIVATE)
        for start, length in self._free:
            if not start <= page < start + length:
                continue
            end = start + length
            # Trusted test setup can map non-heap data in this arena.
            # Do not report a partially occupied page as free, or scan
            # across unrelated mappings. They are outside this API.
            for mapped_start, mapped_end in self.memory.mapped_ranges():
                if mapped_end <= page:
                    continue
                if mapped_start >= end:
                    break
                if mapped_start < page + QUERY_PAGE_SIZE:
                    return None
                end = mapped_start & -QUERY_PAGE_SIZE
                break
            return QUERY_RECORD.pack(page, 0, 0, end - page, MEM_FREE, 0, 0)
        return None


def memory_services(heap: GuestHeap, *, set_last_error=None, process_heap=None, local_memory=None, global_memory=None, file_table=None):
    """Return the ``(dll, symbol)`` mapping for the synthetic allocation API."""
    def fail():
        if set_last_error is not None:
            set_last_error(ERROR_INVALID_PARAMETER)
        return 0

    def dword(value):
        return value & 0xFFFFFFFF if type(value) is int and 0 <= value < 1 << 64 else None

    def virtual_alloc(address=0, size=0, allocation_type=0, protect=0, *_rest):
        kind, protection = dword(allocation_type), dword(protect)
        if kind == 0 and protection in (0, PAGE_READWRITE):
            # Preserve the old zero-flag synthetic fixture convention.
            result = heap.allocate(address, size)
        elif (protection != PAGE_READWRITE or type(size) is not int or size <= 0):
            return fail()
        elif kind == MEM_RESERVE:
            result = heap.reserve(address, size)
        elif kind == MEM_COMMIT:
            result = heap.commit(address, size)
        elif kind == MEM_RESERVE | MEM_COMMIT:
            result = heap.allocate(address, size)
        else:
            return fail()
        return result or fail()

    def virtual_free(address=0, size=0, free_type=0, *_rest):
        kind = dword(free_type)
        if kind in (0, MEM_RELEASE) and type(size) is int and size == 0:
            result = heap.release(address)
        elif kind == MEM_DECOMMIT:
            result = heap.decommit(address, size)
        else:
            return fail()
        return result or fail()

    def virtual_query(address=0, output=0, length=0, *_rest):
        record = heap.query(address)
        if record is None and file_table is not None:
            view = file_table.query_view(heap.memory, address)
            if view is not None:
                base, size, initial = view
                page = address & -QUERY_PAGE_SIZE
                protect = DATA_PROTECT.get(heap.memory.permissions_at(base))
                if protect is not None:
                    # Report only the bytes the synthetic view actually owns,
                    # not padding up to the next hardware page boundary.
                    record = QUERY_RECORD.pack(page, base, DATA_PROTECT[initial],
                                               base + size - page, MEM_COMMIT,
                                               protect, MEM_MAPPED)
        if (record is not None and type(length) is int
                and QUERY_RECORD.size <= length < 1 << 64
                and type(output) is int and output > 0):
            try:
                heap.memory.write(output, record)
                return QUERY_RECORD.size
            except MemoryFault:
                pass
        return fail()

    def virtual_protect(address=0, size=0, new_protection=0, old_pointer=0, *_rest):
        return heap.protect(address, size, dword(new_protection), old_pointer) or fail()

    callbacks = {
        ("kernel32.dll", "VirtualProtect"): virtual_protect,
        ("kernel32.dll", "VirtualAlloc"): virtual_alloc,
        ("kernel32.dll", "VirtualFree"): virtual_free,
        ("kernel32.dll", "VirtualQuery"): virtual_query,
    }
    if process_heap is None:
        process_heap = ProcessHeap(heap.memory)
    callbacks.update(process_heap_services(process_heap, set_last_error=set_last_error))
    if local_memory is None:
        local_memory = LocalMemory(heap.memory)
    callbacks.update(local_memory_services(local_memory, set_last_error=set_last_error))
    if global_memory is None:
        global_memory = GlobalMemory(heap.memory)
    callbacks.update(global_memory_services(global_memory, set_last_error=set_last_error))
    callbacks.update(system_services(heap.memory, page_size=QUERY_PAGE_SIZE,
                                     granularity=GRANULARITY, set_last_error=set_last_error,
                                     reservation_ranges=heap.reserved_ranges))
    return callbacks


MEMORY_SYMBOLS = ("VirtualAlloc", "VirtualFree", "VirtualQuery", "VirtualProtect") + PROCESS_HEAP_SYMBOLS + LOCAL_MEMORY_SYMBOLS + GLOBAL_MEMORY_SYMBOLS + SYSTEM_SYMBOLS


def memory_service_placeholders():
    """Return placeholder callbacks so preflight can resolve the imports."""
    return {("kernel32.dll", name): (lambda *_args: 0) for name in MEMORY_SYMBOLS}
