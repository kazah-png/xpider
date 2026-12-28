"""Independent fixed and movable local-memory objects for synthetic Win64."""

from .global_memory import MemoryObjects, memory_object_services

LOCAL_MEMORY_BASE = 0x7FF903000000
LOCAL_HANDLE_BASE = 0x7FF906000000
LOCAL_MEMORY_SYMBOLS = ("LocalAlloc", "LocalReAlloc", "LocalFree", "LocalSize",
                        "LocalHandle", "LocalLock", "LocalUnlock", "LocalFlags")


class LocalMemory(MemoryObjects):
    """Share allocation mechanics, never global handles or backing mappings."""

    def __init__(self, memory):
        super().__init__(memory, base=LOCAL_MEMORY_BASE, handle_base=LOCAL_HANDLE_BASE)


def local_memory_services(heap: LocalMemory, *, set_last_error=None):
    """Local fixed and movable objects; no LMEM_MODIFY or spontaneous discard."""
    return memory_object_services(heap, prefix="Local", set_last_error=set_last_error)
