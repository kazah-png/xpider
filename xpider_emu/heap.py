"""A bounded guest heap behind synthetic VirtualAlloc/VirtualFree.

The heap lives in its own guest address range. Allocations are rounded to the
64 KiB granularity Windows uses, freed ranges are reusable and merged, and the
total mapped size never exceeds the heap reserve. Nothing is backed by host
memory beyond the guest regions themselves.
"""


import struct

from .memory import MemoryFault


HEAP_BASE = 0x7FF900000000
HEAP_SIZE = 0x1000000          # 16 MiB
GRANULARITY = 0x10000          # 64 KiB, the Windows allocation granularity
MAX_REGIONS = 256
MEM_COMMIT = 0x1000
MEM_RESERVE = 0x2000
MEM_RELEASE = 0x8000
MEM_FREE = 0x10000
MEM_PRIVATE = 0x20000
PAGE_READWRITE = 4
QUERY_PAGE_SIZE = 0x1000
QUERY_RECORD = struct.Struct("<QQI4xQIII4x")
ERROR_INVALID_PARAMETER = 87


class GuestHeap:
    """First-fit allocator over a fixed guest reserve."""

    def __init__(self, memory) -> None:
        self.memory = memory
        self._free = [(HEAP_BASE, HEAP_SIZE)]
        self._live: dict[int, tuple[int, object]] = {}

    @property
    def live_regions(self) -> tuple[int, ...]:
        return tuple(sorted(self._live))

    def allocate(self, address: int = 0, size: int = 0) -> int:
        """Reserve and commit guest memory; return the base address or 0."""
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            return 0
        size = max(GRANULARITY, -(-size // GRANULARITY) * GRANULARITY)
        if size > HEAP_SIZE or len(self._live) >= MAX_REGIONS:
            return 0
        for index, (start, length) in enumerate(self._free):
            base = address if address else start
            if base % GRANULARITY or base < start or base + size > start + length:
                continue
            try:
                token = self.memory.map(base, size, "rw")
            except Exception:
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

    def release(self, address: int) -> int:
        entry = self._live.get(address)
        if entry is None:
            return 0
        size, token = entry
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

    def query(self, address: int) -> bytes | None:
        """Return a 48-byte x64 record within this synthetic heap only."""
        if type(address) is not int or not HEAP_BASE <= address < HEAP_BASE + HEAP_SIZE:
            return None
        page = address & -QUERY_PAGE_SIZE
        for base, (size, token) in self._live.items():
            if base <= page < base + size:
                if not self.memory.owns_mapping(base, size, token):
                    return None
                return QUERY_RECORD.pack(page, base, PAGE_READWRITE,
                                         base + size - page, MEM_COMMIT,
                                         PAGE_READWRITE, MEM_PRIVATE)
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


def memory_services(heap: GuestHeap, *, set_last_error=None):
    """Return the ``(dll, symbol)`` mapping for the synthetic allocation API."""
    def virtual_alloc(address=0, size=0, _type=0, _protect=0, *_rest):
        return heap.allocate(address, size)

    def virtual_free(address=0, _size=0, _type=0, *_rest):
        return heap.release(address)

    def virtual_query(address=0, output=0, length=0, *_rest):
        record = heap.query(address)
        if (record is not None and type(length) is int
                and QUERY_RECORD.size <= length < 1 << 64
                and type(output) is int and output > 0):
            try:
                heap.memory.write(output, record)
                return QUERY_RECORD.size
            except MemoryFault:
                pass
        if set_last_error is not None:
            set_last_error(ERROR_INVALID_PARAMETER)
        return 0

    return {
        ("kernel32.dll", "VirtualAlloc"): virtual_alloc,
        ("kernel32.dll", "VirtualFree"): virtual_free,
        ("kernel32.dll", "VirtualQuery"): virtual_query,
    }


MEMORY_SYMBOLS = ("VirtualAlloc", "VirtualFree", "VirtualQuery")


def memory_service_placeholders():
    """Return placeholder callbacks so preflight can resolve the imports."""
    return {("kernel32.dll", name): (lambda *_args: 0) for name in MEMORY_SYMBOLS}
