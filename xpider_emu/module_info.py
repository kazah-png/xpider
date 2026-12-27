"""Opt-in queries of the single explicitly mapped synthetic PE module."""

from functools import partial

from .memory import MemoryFault

MODULE_PATH = "Xpider\\fixture.exe"
MODULE_BASENAME = MODULE_PATH.rsplit("\\", 1)[-1]
MODULE_SYMBOLS = tuple(name + suffix for suffix in ("W", "A")
                       for name in ("GetModuleHandle", "GetModuleHandleEx", "GetModuleFileName"))
MAX_MODULE_NAME_UNITS = 260
UNCHANGED_REFCOUNT = 2
FROM_ADDRESS = 4
ERROR_INVALID_PARAMETER = 87
ERROR_INSUFFICIENT_BUFFER = 122
ERROR_MOD_NOT_FOUND = 126


def module_service_placeholders():
    return {("kernel32.dll", name): (lambda *_args: 0) for name in MODULE_SYMBOLS}


def module_services(memory, image_base: int, image_size: int, *, set_last_error=None):
    """Expose the main image identity only; no DLL loading or export lookup."""
    if (type(image_base) is not int or type(image_size) is not int
            or image_base <= 0 or image_size <= 0 or image_base + image_size > 1 << 64):
        raise ValueError("invalid module extent")
    names = {MODULE_PATH.casefold(), MODULE_BASENAME.casefold()}
    ansi_names = {name.encode("ascii") for name in names}
    paths = {True: MODULE_PATH.encode("utf-16-le"), False: MODULE_PATH.encode("ascii")}

    def fail(error, value=0):
        if set_last_error is not None:
            set_last_error(error)
        return value

    def name_error(pointer, wide):
        if type(pointer) is not int or pointer < 0:
            return ERROR_INVALID_PARAMETER
        if not pointer:
            return 0
        raw = bytearray()
        width = 2 if wide else 1
        try:
            for i in range(MAX_MODULE_NAME_UNITS):
                unit = memory.read(pointer + width*i, width)
                if unit == bytes(width):
                    if wide:
                        matched = raw.decode("utf-16-le").casefold() in names
                    else:
                        # Only the fixed ASCII synthetic names exist. Bytes
                        # outside ASCII never match; no host code page is used.
                        matched = bytes(raw).lower() in ansi_names
                    return 0 if matched else ERROR_MOD_NOT_FOUND
                raw += unit
        except (MemoryFault, UnicodeError):
            return ERROR_INVALID_PARAMETER
        return ERROR_INVALID_PARAMETER

    def get_module_handle(pointer=0, *_args, wide):
        error = name_error(pointer, wide)
        return fail(error) if error else image_base

    def get_module_handle_ex(flags=0, name_or_address=0, output=0, *_args, wide):
        # The current module cannot be unloaded; this subset only supports
        # the explicitly non-owning forms (no PIN or reference increment).
        flags &= 0xffffffff
        if type(output) is not int or output <= 0:
            return fail(ERROR_INVALID_PARAMETER)
        try:
            memory.check_write(output, 8)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        if flags == UNCHANGED_REFCOUNT:
            error = name_error(name_or_address, wide)
        elif flags == UNCHANGED_REFCOUNT | FROM_ADDRESS:
            error = (0 if type(name_or_address) is int
                     and image_base <= name_or_address < image_base + image_size
                     else ERROR_MOD_NOT_FOUND)
        else:
            error = ERROR_INVALID_PARAMETER
        # Resolve the source before writing, so even overlapping guest
        # name/output storage is well-defined. A valid output gets NULL
        # on failure, as specified for this query.
        memory.write(output, (0 if error else image_base).to_bytes(8, "little"))
        return fail(error) if error else 1

    def get_module_file_name(handle=0, output=0, capacity=0, *_args, wide):
        if handle not in (0, image_base):
            return fail(ERROR_MOD_NOT_FOUND)
        capacity &= 0xffffffff
        if not capacity:
            return fail(ERROR_INSUFFICIENT_BUFFER)
        if type(output) is not int or output <= 0:
            return fail(ERROR_INVALID_PARAMETER)
        path = paths[wide]
        width = 2 if wide else 1
        units = len(path) // width
        copied = min(capacity - 1, units)
        data = path[:width*copied] + bytes(width)
        try:
            memory.write(output, data)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        if copied < units:
            return fail(ERROR_INSUFFICIENT_BUFFER, capacity)
        return copied

    callbacks = (("GetModuleHandle", get_module_handle),
                 ("GetModuleHandleEx", get_module_handle_ex),
                 ("GetModuleFileName", get_module_file_name))
    return {("kernel32.dll", name + suffix): partial(callback, wide=wide)
            for suffix, wide in (("W", True), ("A", False))
            for name, callback in callbacks}
