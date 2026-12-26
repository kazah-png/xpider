"""Opt-in synthetic thread-local and implicit-fiber-local storage services.

These are explicit stand-ins for the kernel32 ``TlsAlloc``, ``TlsFree``,
``TlsSetValue`` and ``TlsGetValue`` calls. Values live inside this runtime,
indexes are shared by the synthetic process, but each thread has private
values. Nothing outside the runtime is touched. Services are registered
only on request; the default runner resolves no imports.
"""

from .cpu import MASK64


TLS_SYMBOLS = ("TlsAlloc", "TlsFree", "TlsSetValue", "TlsGetValue")
FLS_SYMBOLS = ("FlsAlloc", "FlsFree", "FlsSetValue", "FlsGetValue")
MAX_TLS_INDEXES = 64
TLS_OUT_OF_INDEXES = 0xFFFFFFFF
ERROR_NOT_ENOUGH_MEMORY = 8
ERROR_INVALID_PARAMETER = 87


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
        value = self.get_checked(index, thread=thread)
        return 0 if value is None else value

    def discard_thread(self, thread: int) -> None:
        """Drop one implicit fiber's values without freeing process indexes."""
        self._values.pop(thread, None)

    def get_checked(self, index: int, *, thread: int = 0) -> int | None:
        """Distinguish a live slot containing zero from an invalid index."""
        index &= 0xFFFFFFFF
        if index not in self._used:
            return None
        return self._values.get(thread, {}).get(index, 0)


def tls_services(table: TlsTable | None = None, *, current_thread=None,
                 set_last_error=None):
    """Return the ``(dll, symbol)`` mapping for the TLS services.

    ``kernel32.dll`` names are matched case-insensitively by the runner, and
    symbol names are case-sensitive. An existing table can be supplied so the
    caller can inspect the state it is testing. A thread-index callback
    selects the calling thread at dispatch time; without one, use thread zero.
    The optional last-error callback lets the thread-enabled runner distinguish
    an unset but valid slot from a rejected index. It runs in the caller's
    context and does not store error state in the shared TLS table.
    """
    table = table if table is not None else TlsTable()

    def thread():
        return 0 if current_thread is None else current_thread()

    def error(code):
        if set_last_error is not None:
            set_last_error(code)

    def alloc(*_args):
        index = table.alloc()
        if index == TLS_OUT_OF_INDEXES:
            error(ERROR_NOT_ENOUGH_MEMORY)
        return index

    def free(index=0, *_args):
        result = table.free(index)
        if not result:
            error(ERROR_INVALID_PARAMETER)
        return result

    def set_value(index=0, value=0, *_args):
        result = table.set(index, value, thread=thread())
        if not result:
            error(ERROR_INVALID_PARAMETER)
        return result

    def get_value(index=0, *_args):
        result = table.get_checked(index, thread=thread())
        if result is None:
            error(ERROR_INVALID_PARAMETER)
            return 0
        # Unlike most Win32 services, TlsGetValue clears the calling
        # thread's last error on every successful retrieval.
        error(0)
        return result

    return {
        ("kernel32.dll", "TlsAlloc"): alloc,
        ("kernel32.dll", "TlsFree"): free,
        ("kernel32.dll", "TlsSetValue"): set_value,
        ("kernel32.dll", "TlsGetValue"): get_value,
    }

def fls_services(table: TlsTable | None = None, *, current_thread=None,
                 set_last_error=None):
    """FLS for the implicit fiber of each synthetic thread.

    The caller supplies a table distinct from its TLS table. With no
    fiber switching, the slot lifetime and allocation model is the same
    as TLS, but the namespaces are independent. Callback execution is
    not modeled: reject non-null FlsAlloc callbacks without allocating.
    """
    services = tls_services(table, current_thread=current_thread,
                            set_last_error=set_last_error)

    def alloc(callback=0, *_args):
        if type(callback) is not int or callback != 0:
            if set_last_error is not None:
                set_last_error(ERROR_INVALID_PARAMETER)
            return TLS_OUT_OF_INDEXES
        return services[("kernel32.dll", "TlsAlloc")]()

    return {
        ("kernel32.dll", "FlsAlloc"): alloc,
        ("kernel32.dll", "FlsFree"): services[("kernel32.dll", "TlsFree")],
        ("kernel32.dll", "FlsSetValue"): services[("kernel32.dll", "TlsSetValue")],
        ("kernel32.dll", "FlsGetValue"): services[("kernel32.dll", "TlsGetValue")],
    }
