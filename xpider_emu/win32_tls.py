"""Opt-in synthetic thread-local storage services.

These are explicit stand-ins for the kernel32 ``TlsAlloc``, ``TlsFree``,
``TlsSetValue`` and ``TlsGetValue`` calls. Values live inside this runtime,
indexes are shared by the synthetic process, but each thread has private
values. Nothing outside the runtime is touched. Services are registered
only on request; the default runner resolves no imports.
"""

from .cpu import MASK64


TLS_SYMBOLS = ("TlsAlloc", "TlsFree", "TlsSetValue", "TlsGetValue")
MAX_TLS_INDEXES = 64
TLS_OUT_OF_INDEXES = 0xFFFFFFFF


class TlsTable:
    """Process-wide allocation indexes with independent synthetic thread values."""

    def __init__(self) -> None:
        self._used: set[int] = set()
        self._values: dict[int, dict[int, int]] = {}

    @property
    def used(self) -> tuple[int, ...]:
        return tuple(sorted(self._used))

    def alloc(self, *_args) -> int:
        for index in range(MAX_TLS_INDEXES):
            if index not in self._used:
                self._used.add(index)
                return index
        return TLS_OUT_OF_INDEXES

    def free(self, index: int = 0, *_args) -> int:
        index &= 0xFFFFFFFF
        if index not in self._used:
            return 0
        self._used.discard(index)
        for values in self._values.values():
            values.pop(index, None)
        return 1

    def set(self, index: int = 0, value: int = 0, *_args, thread: int = 0) -> int:
        index &= 0xFFFFFFFF
        if index not in self._used:
            return 0
        self._values.setdefault(thread, {})[index] = value & MASK64
        return 1

    def get(self, index: int = 0, *_args, thread: int = 0) -> int:
        return self._values.get(thread, {}).get(index & 0xFFFFFFFF, 0)


def tls_services(table: TlsTable | None = None, *, current_thread=None):
    """Return the ``(dll, symbol)`` mapping for the TLS services.

    ``kernel32.dll`` names are matched case-insensitively by the runner, and
    symbol names are case-sensitive. An existing table can be supplied so the
    caller can inspect the state it is testing. A thread-index callback
    selects the calling thread at dispatch time; without one, use thread zero.
    """
    table = table if table is not None else TlsTable()

    def set_value(index=0, value=0, *_args):
        return table.set(index, value, thread=current_thread())

    def get_value(index=0, *_args):
        return table.get(index, thread=current_thread())

    return {
        ("kernel32.dll", "TlsAlloc"): table.alloc,
        ("kernel32.dll", "TlsFree"): table.free,
        ("kernel32.dll", "TlsSetValue"): table.set if current_thread is None else set_value,
        ("kernel32.dll", "TlsGetValue"): table.get if current_thread is None else get_value,
    }
