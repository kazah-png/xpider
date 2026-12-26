"""Frozen inventories of the one synthetic process and its cooperative threads."""

from dataclasses import dataclass
import struct

from .memory import MemoryFault
from .module_info import MODULE_BASENAME
from .threads import (MAIN_THREAD_ID, SYNTHETIC_PROCESS_ID,
                      ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER)

# Below the file namespace (0x20000) and above all worker handles.
SNAPSHOT_HANDLE_BASE = 0x11000
SNAPSHOT_HANDLE_LIMIT = 0x20000
MAX_SNAPSHOTS = 16
INVALID_HANDLE = (1 << 64) - 1
SNAP_PROCESS, SNAP_THREAD = 2, 4
THREAD_ENTRY_SIZE = 28
PROCESS_ENTRY_A_SIZE, PROCESS_ENTRY_W_SIZE = 304, 568
ERROR_NOT_ENOUGH_MEMORY = 8
ERROR_NO_MORE_FILES = 18
BASE_PRIORITY = 8  # descriptive only; no priority scheduling

TOOLHELP_SYMBOLS = ("CreateToolhelp32Snapshot", "Thread32First", "Thread32Next",
                    "Process32First", "Process32Next", "Process32FirstW", "Process32NextW")


@dataclass
class Snapshot:
    flags: int
    thread_ids: tuple[int, ...]
    thread_cursor: int = -1
    process_cursor: int = -1


class ToolhelpTable:
    """Process-local numbered snapshots; no host or cross-process enumeration."""

    def __init__(self, scheduler):
        self.scheduler = scheduler
        self._snapshots = {}
        self._next_handle = SNAPSHOT_HANDLE_BASE

    @staticmethod
    def in_namespace(handle):
        return type(handle) is int and SNAPSHOT_HANDLE_BASE <= handle < SNAPSHOT_HANDLE_LIMIT

    def close(self, handle):
        return int(self.in_namespace(handle) and self._snapshots.pop(handle, None) is not None)

    def create(self, flags):
        if type(flags) is not int or flags not in (SNAP_THREAD, SNAP_PROCESS, SNAP_PROCESS | SNAP_THREAD):
            return INVALID_HANDLE, ERROR_INVALID_PARAMETER
        if len(self._snapshots) >= MAX_SNAPSHOTS or self._next_handle >= SNAPSHOT_HANDLE_LIMIT:
            return INVALID_HANDLE, ERROR_NOT_ENOUGH_MEMORY
        # The current CPU holds the live register state of its thread;
        # other threads are captured at the cooperative switch boundary.
        # A suspended/blocked thread is still alive, even if its handle closed.
        scheduler = self.scheduler
        ids = tuple(i+MAIN_THREAD_ID for i, t in enumerate(scheduler.threads)
                    if not (scheduler.cpu.halted if i == scheduler.index else t.halted))
        handle = self._next_handle
        self._next_handle += 1
        self._snapshots[handle] = Snapshot(flags, ids)
        return handle, 0

    @staticmethod
    def thread_record(thread_id):
        return struct.pack("<IIIIiiI", THREAD_ENTRY_SIZE, 0, thread_id,
                           SYNTHETIC_PROCESS_ID, BASE_PRIORITY, 0, 0)

    @staticmethod
    def process_record(thread_count, wide):
        size = PROCESS_ENTRY_W_SIZE if wide else PROCESS_ENTRY_A_SIZE
        name = MODULE_BASENAME.encode("utf-16-le" if wide else "ascii")
        # x64 PROCESSENTRY32: DWORDs, aligned ULONG_PTR, DWORDs/LONG,
        # then MAX_PATH characters and any trailing ABI alignment padding.
        record = bytearray(size)
        struct.pack_into("<III4xQIIIiI", record, 0, size, 0, SYNTHETIC_PROCESS_ID,
                         0, 0, thread_count, 0, BASE_PRIORITY, 0)
        record[44:44+len(name)] = name
        return bytes(record)

    def enumerate(self, handle, pointer, *, first, thread=False, wide=False):
        snapshot = self._snapshots.get(handle) if self.in_namespace(handle) else None
        if snapshot is None:
            return ERROR_INVALID_HANDLE
        flag = SNAP_THREAD if thread else SNAP_PROCESS
        cursor = snapshot.thread_cursor if thread else snapshot.process_cursor
        length = len(snapshot.thread_ids) if thread else 1
        index = 0 if first else cursor+1
        # Next requires a preceding successful First. A missing category
        # and a completed enumeration both share the documented error.
        if not snapshot.flags & flag or (not first and cursor < 0) or index >= length:
            return ERROR_NO_MORE_FILES
        size = THREAD_ENTRY_SIZE if thread else PROCESS_ENTRY_W_SIZE if wide else PROCESS_ENTRY_A_SIZE
        if type(pointer) is not int or not 0 < pointer < 1 << 64:
            return ERROR_INVALID_PARAMETER
        memory = self.scheduler.memory
        try:
            if int.from_bytes(memory.read(pointer, 4), "little") != size:
                return ERROR_INVALID_PARAMETER
            memory.check_write(pointer, size)
            record = (self.thread_record(snapshot.thread_ids[index]) if thread else
                      self.process_record(len(snapshot.thread_ids), wide))
            memory.write(pointer, record)
        except MemoryFault:
            return ERROR_INVALID_PARAMETER
        # Preserve the old cursor on a bad buffer or failed restart.
        if thread:
            snapshot.thread_cursor = index
        else:
            snapshot.process_cursor = index
        return 0


def toolhelp_services(table=None, *, set_last_error=None):
    if table is None:
        return {("kernel32.dll", name): (lambda *_args: 0) for name in TOOLHELP_SYMBOLS}

    def create(flags, _pid=0, *_args):
        # The PID is ignored by both supported inventory flags; no host PID
        # or additional process can be selected by supplying this field.
        handle, error = table.create(flags & 0xFFFFFFFF)
        if error and set_last_error is not None:
            set_last_error(error)
        return handle

    def read(handle, pointer, *, first, thread=False, wide=False):
        error = table.enumerate(handle, pointer, first=first, thread=thread, wide=wide)
        if error and set_last_error is not None:
            set_last_error(error)
        return int(not error)

    return {("kernel32.dll", "CreateToolhelp32Snapshot"): create,
            ("kernel32.dll", "Thread32First"): lambda h, p, *_: read(h, p, first=True, thread=True),
            ("kernel32.dll", "Thread32Next"): lambda h, p, *_: read(h, p, first=False, thread=True),
            ("kernel32.dll", "Process32First"): lambda h, p, *_: read(h, p, first=True),
            ("kernel32.dll", "Process32Next"): lambda h, p, *_: read(h, p, first=False),
            ("kernel32.dll", "Process32FirstW"): lambda h, p, *_: read(h, p, first=True, wide=True),
            ("kernel32.dll", "Process32NextW"): lambda h, p, *_: read(h, p, first=False, wide=True)}
