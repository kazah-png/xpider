"""Bounded synthetic guest arena; this is not an Xbox or Windows heap API.

Allocations are separate guest mappings, selected deterministically from a
caller-provided address range. The arena does not reserve its address range:
it also avoids other guest mappings that exist when an allocation is made.
The object is intended for trusted, single-threaded test setup and services.
"""

from .memory import Memory


ALIGNMENT = 16
MAX_ARENA_SIZE = 64 * 1024 * 1024
MAX_ALLOCATION_SIZE = 16 * 1024 * 1024
MAX_ALLOCATION_COUNT = 4096


def _valid_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _align(value: int) -> int:
    return (value + ALIGNMENT - 1) & -ALIGNMENT


class GuestArena:
    """Manage bounded, zero-initialized guest blocks in one Memory object.

    ``allocate`` accepts a positive byte count and returns a 16-byte-aligned
    guest address, or ``None`` when the arena is exhausted. Requests beyond
    the configured or hard per-allocation limit raise ValueError. ``free``
    accepts only a currently owned block's start and returns a success boolean.
    Freed addresses can be reused; stale numeric pointers cannot be identified
    once reuse occurs. No Windows/Xbox handle or API behavior is implied.
    """

    def __init__(self, memory: Memory, base: int, size: int, *,
                 max_allocation: int = MAX_ALLOCATION_SIZE,
                 max_allocations: int = MAX_ALLOCATION_COUNT) -> None:
        if not isinstance(memory, Memory):
            raise TypeError("memory must be a Memory instance")
        if (not _valid_int(base) or not _valid_int(size) or base < 0
                or base % ALIGNMENT or size <= 0 or size > MAX_ARENA_SIZE
                or base + size > 1 << 64):
            raise ValueError("invalid guest arena range")
        if (not _valid_int(max_allocation) or not 0 < max_allocation <= MAX_ALLOCATION_SIZE
                or not _valid_int(max_allocations) or not 0 < max_allocations <= MAX_ALLOCATION_COUNT):
            raise ValueError("invalid guest arena limit")
        self._memory = memory
        self._base = base
        self._end = base + size
        self._max_allocation = max_allocation
        self._max_allocations = max_allocations
        self._allocations: dict[int, tuple[int, object]] = {}
        self._used = 0

    @property
    def used_bytes(self) -> int:
        """Bytes currently mapped for this arena, including alignment padding."""
        return self._used

    @property
    def allocation_count(self) -> int:
        return len(self._allocations)

    def allocate(self, size: int) -> int | None:
        if not _valid_int(size) or size <= 0 or size > self._max_allocation:
            raise ValueError("invalid guest allocation size")
        mapped_size = _align(size)
        if len(self._allocations) >= self._max_allocations:
            return None
        candidate = self._base
        # A trusted caller may have removed backing behind the arena. Keep
        # its outstanding allocation identity reserved rather than silently
        # replacing the ledger entry with a newly mapped block.
        occupied = set(self._memory.mapped_ranges())
        occupied.update((at, at + extent) for at, (extent, _) in self._allocations.items())
        for start, end in sorted(occupied):
            if end <= candidate:
                continue
            if start >= self._end:
                break
            if candidate + mapped_size <= start:
                break
            candidate = _align(end)
            if candidate >= self._end:
                return None
        if candidate + mapped_size > self._end:
            return None
        try:
            token = self._memory.map(candidate, mapped_size, "rw")
        except MemoryError:
            return None
        try:
            self._allocations[candidate] = (mapped_size, token)
        except BaseException:
            self._memory.unmap(candidate, mapped_size, token=token)
            raise
        self._used += mapped_size
        return candidate

    def capacity(self, address: int) -> int | None:
        """Return the padded size only for a currently owned exact block."""
        if not _valid_int(address):
            return None
        allocation = self._allocations.get(address)
        if allocation is None:
            return None
        size, token = allocation
        return size if self._memory.owns_mapping(address, size, token) else None

    def free(self, address: int) -> bool:
        if not _valid_int(address):
            return False
        allocation = self._allocations.get(address)
        if allocation is None:
            return False
        size, token = allocation
        try:
            self._memory.unmap(address, size, token=token)
        except ValueError:
            return False
        del self._allocations[address]
        self._used -= size
        return True
