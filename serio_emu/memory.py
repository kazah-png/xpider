"""Small, bounded virtual address space for the experimental CPU."""

from dataclasses import dataclass, field


class MemoryFault(Exception):
    """An address is unmapped, outside its region, or lacks permission."""


@dataclass
class _Region:
    start: int
    data: bytearray
    permissions: str
    token: object = field(default_factory=object, repr=False, compare=False)

    @property
    def end(self) -> int:
        return self.start + len(self.data)


class Memory:
    def __init__(self) -> None:
        self._regions: list[_Region] = []

    def map(self, address: int, size: int, permissions: str = "rw", data: bytes = b"") -> object:
        if address < 0 or size <= 0 or address + size > 1 << 64:
            raise ValueError("invalid mapping range")
        if not permissions or any(p not in "rwx" for p in permissions):
            raise ValueError("permissions must contain only r, w, x")
        if len(data) > size:
            raise ValueError("initial data exceeds region size")
        if any(address < region.end and region.start < address + size for region in self._regions):
            raise ValueError("overlapping memory mapping")
        region = _Region(address, bytearray(data) + bytearray(size - len(data)), permissions)
        self._regions.append(region)
        return region.token

    def mapped_ranges(self) -> tuple[tuple[int, int], ...]:
        """Return sorted, half-open mapped ranges without exposing their data."""
        return tuple(sorted((region.start, region.end) for region in self._regions))

    def unmap(self, address: int, size: int, *, token: object | None = None) -> None:
        """Unmap exactly one complete region, optionally checking its identity.

        A token returned by map lets a trusted owner avoid unmapping a region
        that was removed and replaced at the same address. Invalid requests do
        not change any mappings. Partial or spanning unmaps are unsupported.
        """
        if (not isinstance(address, int) or isinstance(address, bool)
                or not isinstance(size, int) or isinstance(size, bool)
                or address < 0 or size <= 0 or address + size > 1 << 64):
            raise ValueError("invalid unmapping range")
        for index, region in enumerate(self._regions):
            if region.start == address and len(region.data) == size:
                if token is not None and token is not region.token:
                    raise ValueError("mapping ownership mismatch")
                del self._regions[index]
                return
        raise ValueError("no exact matching mapping")

    def _locate(self, address: int, size: int, permission: str) -> tuple[_Region, int]:
        if address < 0 or size < 0 or address + size > 1 << 64:
            raise MemoryFault(f"invalid memory range: {address:#x}, {size}")
        for region in self._regions:
            if region.start <= address and address + size <= region.end:
                if permission not in region.permissions:
                    raise MemoryFault(f"{permission} permission denied at {address:#x}")
                return region, address - region.start
        raise MemoryFault(f"unmapped memory at {address:#x} ({size} bytes)")

    def read(self, address: int, size: int, *, execute: bool = False) -> bytes:
        region, offset = self._locate(address, size, "x" if execute else "r")
        return bytes(region.data[offset:offset + size])

    def check_write(self, address: int, size: int) -> None:
        """Verify a write can complete before the CPU changes its flags."""
        self._locate(address, size, "w")

    def write(self, address: int, data: bytes) -> None:
        region, offset = self._locate(address, len(data), "w")
        region.data[offset:offset + len(data)] = data
