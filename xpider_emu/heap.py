"""A bounded guest heap behind synthetic VirtualAlloc/VirtualFree.

The heap lives in its own guest address range. Allocations are rounded to the
64 KiB granularity Windows uses, freed ranges are reusable and merged, and the
total mapped size never exceeds the heap reserve. Nothing is backed by host
memory beyond the guest regions themselves.
"""


HEAP_BASE = 0x7FF900000000
HEAP_SIZE = 0x1000000          # 16 MiB
GRANULARITY = 0x10000          # 64 KiB, the Windows allocation granularity
MAX_REGIONS = 256
MEM_COMMIT = 0x1000
MEM_RESERVE = 0x2000
MEM_RELEASE = 0x8000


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
        entry = self._live.pop(address, None)
        if entry is None:
            return 0
        size, token = entry
        self.memory.unmap(address, size, token=token)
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


def memory_services(heap: GuestHeap):
    """Return the ``(dll, symbol)`` mapping for the synthetic allocation API."""
    def virtual_alloc(address=0, size=0, _type=0, _protect=0, *_rest):
        return heap.allocate(address, size)

    def virtual_free(address=0, _size=0, _type=0, *_rest):
        return heap.release(address)

    return {
        ("kernel32.dll", "VirtualAlloc"): virtual_alloc,
        ("kernel32.dll", "VirtualFree"): virtual_free,
    }


MEMORY_SYMBOLS = ("VirtualAlloc", "VirtualFree")


def memory_service_placeholders():
    """Return placeholder callbacks so preflight can resolve the imports."""
    return {("kernel32.dll", name): (lambda *_args: 0) for name in MEMORY_SYMBOLS}
