"""Bounded thread descriptions and caller-owned LocalFree snapshots."""

from .memory import MemoryFault
from .threads import CURRENT_THREAD

THREAD_DESCRIPTION_SYMBOLS = ("GetThreadDescription", "SetThreadDescription")
MAX_DESCRIPTION_UNITS = 1023
E_INVALID_HANDLE = 0x80070006
E_INVALIDARG = 0x80070057
E_OUTOFMEMORY = 0x8007000E


def thread_description_services(scheduler=None, local_memory=None):
    """Expose the two imports only with explicit thread and local-memory support."""
    if scheduler is None:
        return {("kernel32.dll", name): lambda *_args: 0
                for name in THREAD_DESCRIPTION_SYMBOLS}
    if local_memory is None or local_memory.memory is not scheduler.memory:
        raise ValueError("thread descriptions require the process local-memory arena")
    memory = scheduler.memory

    def lookup(handle):
        if type(handle) is not int or not 0 <= handle < 1 << 64:
            return None
        index = (scheduler.index if handle == CURRENT_THREAD
                 else scheduler.thread_handles.get(handle))
        return None if index is None else scheduler.threads[index]

    def set_description(handle=0, pointer=0, *_rest):
        thread = lookup(handle)
        if thread is None:
            return E_INVALID_HANDLE
        if type(pointer) is not int or not 0 < pointer < 1 << 64:
            return E_INVALIDARG
        # Snapshot WCHARs up to the first NUL. Keep code units exactly as
        # supplied, independent of host encodings and thread names.
        raw = bytearray()
        try:
            for i in range(MAX_DESCRIPTION_UNITS+1):
                unit = memory.read(pointer+2*i, 2)
                if unit == b"\0\0":
                    thread.description = bytes(raw)
                    return 0
                raw += unit
        except MemoryFault:
            return E_INVALIDARG
        return E_INVALIDARG

    def get_description(handle=0, out=0, *_rest):
        thread = lookup(handle)
        if thread is None:
            return E_INVALID_HANDLE
        if type(out) is not int or not 0 < out < 1 << 64:
            return E_INVALIDARG
        try:
            memory.check_write(out, 8)
        except MemoryFault:
            return E_INVALIDARG
        raw = thread.description + b"\0\0"
        address = local_memory.allocate(len(raw))
        if not address:
            return E_OUTOFMEMORY
        try:
            memory.write(address, raw)
            memory.write(out, address.to_bytes(8, "little"))
        except MemoryFault:
            local_memory.free(address)
            return E_INVALIDARG
        return 0

    return {("kernel32.dll", name): callback for name, callback in (
        ("GetThreadDescription", get_description),
        ("SetThreadDescription", set_description),
    )}
