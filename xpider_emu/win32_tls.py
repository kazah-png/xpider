"""Opt-in synthetic thread-local storage services.

These are explicit stand-ins for the kernel32 ``TlsAlloc``, ``TlsFree``,
``TlsSetValue`` and ``TlsGetValue`` calls. Values live inside this runtime,
there is a single synthetic thread, and nothing outside the guest mapping is
touched. They are registered only when a caller asks for them; the default
runner resolves no imports.
"""

from .cpu import MASK64


MAX_TLS_INDEXES = 64
TLS_OUT_OF_INDEXES = 0xFFFFFFFF


class TlsTable:
    """Deterministic TLS index and value table for one synthetic thread."""

    def __init__(self) -> None:
        self._used: set[int] = set()
        self._values: dict[int, int] = {}

    @property
    def used(self) -> tuple[int, ...]:
        return tuple(sorted(self._used))

    def alloc(self, *_args) -> int:
        for index in range(MAX_TLS_INDEXES):
            if index not in self._used:
                self._used.add(index)
                self._values.pop(index, None)
                return index
        return TLS_OUT_OF_INDEXES

    def free(self, index: int = 0, *_args) -> int:
        if index not in self._used:
            return 0
        self._used.discard(index)
        self._values.pop(index, None)
        return 1

    def set(self, index: int = 0, value: int = 0, *_args) -> int:
        if index not in self._used:
            return 0
        self._values[index] = value & MASK64
        return 1

    def get(self, index: int = 0, *_args) -> int:
        return self._values.get(index, 0)


def tls_services(table: TlsTable | None = None):
    """Return the ``(dll, symbol)`` mapping for the TLS services.

    ``kernel32.dll`` names are matched case-insensitively by the runner, and
    symbol names are case-sensitive. An existing table can be supplied so the
    caller can inspect or reset the state it is testing.
    """
    table = table if table is not None else TlsTable()
    return {
        ("kernel32.dll", "TlsAlloc"): table.alloc,
        ("kernel32.dll", "TlsFree"): table.free,
        ("kernel32.dll", "TlsSetValue"): table.set,
        ("kernel32.dll", "TlsGetValue"): table.get,
    }
