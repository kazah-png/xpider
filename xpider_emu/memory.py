"""Small, bounded virtual address space for the experimental CPU."""

from dataclasses import dataclass, field


class MemoryFault(Exception):
    """An address is unmapped, outside its region, or lacks permission."""

    def __init__(self, message: str, *, address: int | None = None,
                 size: int | None = None) -> None:
        super().__init__(message)
        self.address = address
        self.size = size


class MemoryLimitError(MemoryError):
    """A mapping exceeds an explicit guest-memory quota."""


MAX_REGION_SIZE = 256 * 1024 * 1024
MAX_MAPPED_SIZE = 272 * 1024 * 1024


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
    def __init__(self, *, max_region_size: int = MAX_REGION_SIZE,
                 max_total_size: int = MAX_MAPPED_SIZE) -> None:
        if (not isinstance(max_region_size, int) or isinstance(max_region_size, bool)
                or not isinstance(max_total_size, int) or isinstance(max_total_size, bool)
                or max_region_size <= 0 or max_total_size <= 0
                or max_region_size > max_total_size):
            raise ValueError("invalid memory quota")
        self._regions: list[_Region] = []
        self._max_region_size = max_region_size
        self._max_total_size = max_total_size
        self._mapped_size = 0
        self._mapping_revision = 0
        self._write_hooks: list = []

    @property
    def mapped_size(self) -> int:
        """Return total mapped guest bytes without exposing mappings."""
        return self._mapped_size

    @property
    def mapped_limit(self) -> int:
        """Configured guest backing quota, not host physical memory."""
        return self._max_total_size

    @property
    def mapping_revision(self) -> int:
        """Monotonic identity for mapping and permission changes, not writes."""
        return self._mapping_revision

    def map(self, address: int, size: int, permissions: str = "rw", data: bytes = b"") -> object:
        if (not isinstance(address, int) or isinstance(address, bool)
                or not isinstance(size, int) or isinstance(size, bool)
                or address < 0 or size <= 0 or address + size > 1 << 64):
            raise ValueError("invalid mapping range")
        if not isinstance(permissions, str) or not permissions or any(p not in "rwx" for p in permissions):
            raise ValueError("permissions must contain only r, w, x")
        if len(data) > size:
            raise ValueError("initial data exceeds region size")
        if size > self._max_region_size:
            raise MemoryLimitError("mapping exceeds per-region memory limit")
        if size > self._max_total_size - self._mapped_size:
            raise MemoryLimitError("mapping exceeds total memory limit")
        if any(address < region.end and region.start < address + size for region in self._regions):
            raise ValueError("overlapping memory mapping")
        # Allocate once, and do not record the region until its initial data
        # has been copied. A failed allocation or copy leaves memory unchanged.
        contents = bytearray(size)
        contents[:len(data)] = data
        region = _Region(address, contents, permissions)
        self._regions.append(region)
        self._mapped_size += size
        self._mapping_revision += 1
        return region.token

    def mapped_ranges(self) -> tuple[tuple[int, int], ...]:
        """Return sorted, half-open mapped ranges without exposing their data."""
        return tuple(sorted((region.start, region.end) for region in self._regions))

    def owns_mapping(self, address: int, size: int, token: object) -> bool:
        """Check exact extent and identity without returning the memory contents."""
        return any(region.start == address and len(region.data) == size
                   and region.token is token for region in self._regions)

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
                self._mapped_size -= len(region.data)
                self._mapping_revision += 1
                return
        raise ValueError("no exact matching mapping")

    def protect_data(self, address: int, size: int, permissions: str, *, token: object) -> str:
        """Change one owned non-executable region between r and rw in place."""
        if (type(address) is not int or type(size) is not int
                or address < 0 or size <= 0 or address + size > 1 << 64
                or permissions not in ("r", "rw")):
            raise ValueError("invalid data protection range or permissions")
        for region in self._regions:
            if region.start == address and len(region.data) == size:
                if region.token is not token or region.permissions not in ("r", "rw"):
                    raise ValueError("data mapping ownership or permissions mismatch")
                old = region.permissions
                if old != permissions:
                    region.permissions = permissions
                    self._mapping_revision += 1
                return old
        raise ValueError("no exact matching data mapping")

    def _locate(self, address: int, size: int, permission: str) -> tuple[_Region, int]:
        if (not isinstance(address, int) or isinstance(address, bool)
                or not isinstance(size, int) or isinstance(size, bool)
                or address < 0 or size < 0 or address + size > 1 << 64):
            raise MemoryFault("invalid memory range")
        for region in self._regions:
            if region.start <= address and address + size <= region.end:
                if permission not in region.permissions:
                    raise MemoryFault(
                        f"{permission} permission denied at {address:#x}",
                        address=address, size=size)
                return region, address - region.start
        raise MemoryFault(f"unmapped memory at {address:#x} ({size} bytes)",
                          address=address, size=size)

    def permissions_at(self, address: int) -> str:
        """Return the permission string of the mapping holding ``address``."""
        if (not isinstance(address, int) or isinstance(address, bool)
                or address < 0):
            raise ValueError("invalid address")
        for region in self._regions:
            if region.start <= address < region.end:
                return region.permissions
        raise MemoryFault(f"unmapped memory at {address:#x}", address=address)

    def read(self, address: int, size: int, *, execute: bool = False) -> bytes:
        region, offset = self._locate(address, size, "x" if execute else "r")
        return bytes(region.data[offset:offset + size])

    def check_read(self, address: int, size: int) -> None:
        """Verify readability of a whole mapped span without copying bytes."""
        self._locate(address, size, "r")

    def check_write(self, address: int, size: int) -> None:
        """Verify a write can complete before the CPU changes its flags."""
        self._locate(address, size, "w")

    def add_write_hook(self, hook) -> None:
        """Register a callback invoked with ``(address, size)`` after a write."""
        if not callable(hook):
            raise ValueError("write hook must be callable")
        self._write_hooks.append(hook)

    def remove_write_hook(self, hook) -> None:
        """Undo :meth:`add_write_hook`; raises ``ValueError`` if unknown."""
        self._write_hooks.remove(hook)

    def write(self, address: int, data: bytes) -> None:
        region, offset = self._locate(address, len(data), "w")
        region.data[offset:offset + len(data)] = data
        for hook in self._write_hooks:
            hook(address, len(data))
