"""Checked same-process handle aliases for opt-in synthetic object tables."""

import struct

from .memory import MemoryFault
from .threads import CURRENT_PROCESS, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER

DUPLICATE_SAME_ACCESS = 2


def duplicate_handle_service(memory, duplicate, *, set_last_error=None):
    """Share the seven-argument ABI; the selected table owns alias allocation."""
    def fail(code):
        if set_last_error is not None:
            set_last_error(code)
        return 0

    def duplicate_handle(source_process, source, target_process, output,
                         desired_access, inherit, options):
        # Only the single synthetic process and the unchanged-access,
        # noninheritable subset exist. No host/cross-process handles,
        # CLOSE_SOURCE, access conversion or pseudo-object duplication.
        if (type(source_process) is not int or type(target_process) is not int
                or source_process != CURRENT_PROCESS or target_process != CURRENT_PROCESS):
            return fail(ERROR_INVALID_HANDLE)
        if type(source) is not int or not 0 <= source < 1 << 64:
            return fail(ERROR_INVALID_HANDLE)
        if (not all(type(v) is int and 0 <= v < 1 << 64
                    for v in (desired_access, inherit, options))
                or inherit & 0xFFFFFFFF or options & 0xFFFFFFFF != DUPLICATE_SAME_ACCESS
                or memory is None or type(output) is not int or not 0 < output <= (1 << 64)-8):
            return fail(ERROR_INVALID_PARAMETER)
        # No alias is allocated on malformed output or an unavailable slot.
        try:
            memory.check_write(output, 8)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        alias, error = duplicate(source)
        if error:
            return fail(error)
        memory.write(output, struct.pack("<Q", alias))
        return 1

    return duplicate_handle
