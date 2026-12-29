"""Frozen inventories of the one synthetic process, its threads and main module."""

from dataclasses import dataclass
import struct

from .memory import MemoryFault
from .module_info import MODULE_BASENAME, MODULE_PATH
from .threads import (MAIN_THREAD_ID, SYNTHETIC_PROCESS_ID,
                      ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER,
                      PROCESS_PRIORITY_BASE, NORMAL_PRIORITY_CLASS)

# Below the file namespace (0x20000) and above all worker handles.
SNAPSHOT_HANDLE_BASE = 0x11000
SNAPSHOT_HANDLE_LIMIT = 0x20000
MAX_SNAPSHOTS = 16
INVALID_HANDLE = (1 << 64) - 1
SNAP_PROCESS, SNAP_THREAD, SNAP_MODULE = 2, 4, 8
THREAD_ENTRY_SIZE = 28
PROCESS_ENTRY_A_SIZE, PROCESS_ENTRY_W_SIZE = 304, 568
MODULE_ENTRY_A_SIZE, MODULE_ENTRY_W_SIZE = 568, 1080
ERROR_NOT_ENOUGH_MEMORY = 8
ERROR_NO_MORE_FILES = 18
BASE_PRIORITY = PROCESS_PRIORITY_BASE[NORMAL_PRIORITY_CLASS]  # default metadata

TOOLHELP_SYMBOLS = ("CreateToolhelp32Snapshot", "Thread32First", "Thread32Next",
                    "Process32First", "Process32Next", "Process32FirstW", "Process32NextW")
MODULE_TOOLHELP_SYMBOLS = ("Module32First", "Module32Next", "Module32FirstW", "Module32NextW")


@dataclass
class Snapshot:
    flags: int
    threads: tuple[tuple[int, int], ...]
    module: tuple[int, int] | None = None
    process_base_priority: int = BASE_PRIORITY
    module_cursor: int = -1
    thread_cursor: int = -1
    process_cursor: int = -1

    @property
    def thread_ids(self):
        return tuple(tid for tid, _ in self.threads)


class ToolhelpTable:
    """Process-local numbered snapshots; no host or cross-process enumeration."""

    def __init__(self, scheduler, module=None):
        if module is not None:
            base, size = module
            if (type(base) is not int or type(size) is not int or
                    base <= 0 or not 0 < size <= 0xFFFFFFFF or base+size > 1 << 64):
                raise ValueError("invalid synthetic module extent")
            module = (base, size)
        self.scheduler = scheduler
        self.module = module
        self._snapshots = {}
        self._next_handle = SNAPSHOT_HANDLE_BASE

    def handle_count(self) -> int:
        return len(self._snapshots)

    @staticmethod
    def in_namespace(handle):
        return type(handle) is int and SNAPSHOT_HANDLE_BASE <= handle < SNAPSHOT_HANDLE_LIMIT

    def close(self, handle):
        return int(self.in_namespace(handle) and self._snapshots.pop(handle, None) is not None)

    def create(self, flags, pid=0):
        supported = SNAP_THREAD | SNAP_PROCESS
        if self.module is not None:
            supported |= SNAP_MODULE
        if type(flags) is not int or flags <= 0 or flags & ~supported:
            return INVALID_HANDLE, ERROR_INVALID_PARAMETER
        if flags & SNAP_MODULE and (type(pid) is not int or pid not in (0, SYNTHETIC_PROCESS_ID)):
            return INVALID_HANDLE, ERROR_INVALID_PARAMETER
        if len(self._snapshots) >= MAX_SNAPSHOTS or self._next_handle >= SNAPSHOT_HANDLE_LIMIT:
            return INVALID_HANDLE, ERROR_NOT_ENOUGH_MEMORY
        # The current CPU holds the live register state of its thread;
        # other threads are captured at the cooperative switch boundary.
        # A suspended/blocked thread is still alive, even if its handle closed.
        scheduler = self.scheduler
        priority_class = scheduler.priority_class
        threads = tuple((i+MAIN_THREAD_ID, t.base_priority(priority_class))
                        for i, t in enumerate(scheduler.threads)
                        if not (scheduler.cpu.halted if i == scheduler.index else t.halted))
        handle = self._next_handle
        self._next_handle += 1
        self._snapshots[handle] = Snapshot(
            flags, threads, self.module if flags & SNAP_MODULE else None,
            process_base_priority=PROCESS_PRIORITY_BASE[priority_class])
        return handle, 0

    @staticmethod
    def thread_record(thread_id, base_priority):
        return struct.pack("<IIIIiiI", THREAD_ENTRY_SIZE, 0, thread_id,
                           SYNTHETIC_PROCESS_ID, base_priority, 0, 0)

    @staticmethod
    def process_record(thread_count, wide, base_priority=BASE_PRIORITY):
        size = PROCESS_ENTRY_W_SIZE if wide else PROCESS_ENTRY_A_SIZE
        name = MODULE_BASENAME.encode("utf-16-le" if wide else "ascii")
        # x64 PROCESSENTRY32: DWORDs, aligned ULONG_PTR, DWORDs/LONG,
        # then MAX_PATH characters and any trailing ABI alignment padding.
        record = bytearray(size)
        struct.pack_into("<III4xQIIIiI", record, 0, size, 0, SYNTHETIC_PROCESS_ID,
                         0, 0, thread_count, 0, base_priority, 0)
        record[44:44+len(name)] = name
        return bytes(record)

    @staticmethod
    def module_record(module, wide):
        base, image_size = module
        size = MODULE_ENTRY_W_SIZE if wide else MODULE_ENTRY_A_SIZE
        record = bytearray(size)
        struct.pack_into("<IIIII4xQI4xQ", record, 0, size, 1, SYNTHETIC_PROCESS_ID,
                         0xFFFF, 0xFFFF, base, image_size, base)
        width = 2 if wide else 1
        encoding = "utf-16-le" if wide else "ascii"
        name, path = MODULE_BASENAME.encode(encoding), MODULE_PATH.encode(encoding)
        record[48:48+len(name)] = name
        path_offset = 48+256*width
        record[path_offset:path_offset+len(path)] = path
        return bytes(record)

    def enumerate(self, handle, pointer, *, first, thread=False, wide=False, module=False):
        snapshot = self._snapshots.get(handle) if self.in_namespace(handle) else None
        if snapshot is None:
            return ERROR_INVALID_HANDLE
        flag = SNAP_MODULE if module else SNAP_THREAD if thread else SNAP_PROCESS
        cursor = (snapshot.module_cursor if module else snapshot.thread_cursor if thread
                  else snapshot.process_cursor)
        length = len(snapshot.threads) if thread else 1
        index = 0 if first else cursor+1
        # Next requires a preceding successful First. A missing category
        # and a completed enumeration both share the documented error.
        if not snapshot.flags & flag or (not first and cursor < 0) or index >= length:
            return ERROR_NO_MORE_FILES
        size = ((MODULE_ENTRY_W_SIZE if wide else MODULE_ENTRY_A_SIZE) if module else
                THREAD_ENTRY_SIZE if thread else PROCESS_ENTRY_W_SIZE if wide else PROCESS_ENTRY_A_SIZE)
        if type(pointer) is not int or not 0 < pointer < 1 << 64:
            return ERROR_INVALID_PARAMETER
        memory = self.scheduler.memory
        try:
            if int.from_bytes(memory.read(pointer, 4), "little") != size:
                return ERROR_INVALID_PARAMETER
            memory.check_write(pointer, size)
            record = (self.module_record(snapshot.module, wide) if module else
                      self.thread_record(*snapshot.threads[index]) if thread else
                      self.process_record(len(snapshot.threads), wide, snapshot.process_base_priority))
            memory.write(pointer, record)
        except MemoryFault:
            return ERROR_INVALID_PARAMETER
        # Preserve the old cursor on a bad buffer or failed restart.
        if module:
            snapshot.module_cursor = index
        elif thread:
            snapshot.thread_cursor = index
        else:
            snapshot.process_cursor = index
        return 0


def toolhelp_services(table=None, *, set_last_error=None, include_module=False):
    if table is None:
        names = TOOLHELP_SYMBOLS + (MODULE_TOOLHELP_SYMBOLS if include_module else ())
        return {("kernel32.dll", name): (lambda *_args: 0) for name in names}

    def create(flags, pid=0, *_args):
        # The PID is ignored for process/thread-only inventory. A module
        # snapshot is restricted to this guest's single synthetic process.
        handle, error = table.create(flags & 0xFFFFFFFF, pid & 0xFFFFFFFF)
        if error and set_last_error is not None:
            set_last_error(error)
        return handle

    def read(handle, pointer, *, first, thread=False, wide=False, module=False):
        error = table.enumerate(handle, pointer, first=first, thread=thread, wide=wide, module=module)
        if error and set_last_error is not None:
            set_last_error(error)
        return int(not error)

    services = {("kernel32.dll", "CreateToolhelp32Snapshot"): create,
            ("kernel32.dll", "Thread32First"): lambda h, p, *_: read(h, p, first=True, thread=True),
            ("kernel32.dll", "Thread32Next"): lambda h, p, *_: read(h, p, first=False, thread=True),
            ("kernel32.dll", "Process32First"): lambda h, p, *_: read(h, p, first=True),
            ("kernel32.dll", "Process32Next"): lambda h, p, *_: read(h, p, first=False),
            ("kernel32.dll", "Process32FirstW"): lambda h, p, *_: read(h, p, first=True, wide=True),
            ("kernel32.dll", "Process32NextW"): lambda h, p, *_: read(h, p, first=False, wide=True)}
    if table.module is not None:
        services.update({
            ("kernel32.dll", "Module32First"): lambda h, p, *_: read(h, p, first=True, module=True),
            ("kernel32.dll", "Module32Next"): lambda h, p, *_: read(h, p, first=False, module=True),
            ("kernel32.dll", "Module32FirstW"): lambda h, p, *_: read(h, p, first=True, wide=True, module=True),
            ("kernel32.dll", "Module32NextW"): lambda h, p, *_: read(h, p, first=False, wide=True, module=True),
        })
    return services
