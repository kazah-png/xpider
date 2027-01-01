"""Opt-in identity and resource queries of the single synthetic PE module."""

from functools import partial
import struct

from pe_loader import MAX_EXPORT_NAME

from .memory import MemoryFault
from .resource_info import RESOURCE_KEYS, resource_services
from .threads import CURRENT_PROCESS, ERROR_INVALID_HANDLE

MODULE_PATH = "Xpider\\fixture.exe"
PROCESS_IMAGE_PATH = "C:\\" + MODULE_PATH
MODULE_BASENAME = MODULE_PATH.rsplit("\\", 1)[-1]
MODULE_SYMBOLS = tuple(name + suffix for suffix in ("W", "A")
                       for name in ("GetModuleHandle", "GetModuleHandleEx", "GetModuleFileName",
                                    "QueryFullProcessImageName"))
PSAPI_NAME_SYMBOLS = tuple(name + suffix for name in
                           ("GetModuleBaseName", "GetModuleFileNameEx")
                           for suffix in ("A", "W"))
PSAPI_SYMBOLS = ("GetModuleInformation", "EnumProcessModules", "EnumProcessModulesEx") + PSAPI_NAME_SYMBOLS
MODULE_KEYS = (tuple(("kernel32.dll", name) for name in MODULE_SYMBOLS)
               + (("kernel32.dll", "GetProcAddress"),)
               + tuple(("kernel32.dll", "K32" + name) for name in PSAPI_SYMBOLS)
               + tuple(("psapi.dll", name) for name in PSAPI_SYMBOLS) + RESOURCE_KEYS)
MODULEINFO_LAYOUT = struct.Struct("<QI4xQ")
MAX_MODULE_NAME_UNITS = 260
UNCHANGED_REFCOUNT = 2
FROM_ADDRESS = 4
ERROR_INVALID_PARAMETER = 87
ERROR_INSUFFICIENT_BUFFER = 122
ERROR_MOD_NOT_FOUND = 126
ERROR_PROC_NOT_FOUND = 127


def module_service_placeholders():
    return {key: (lambda *_args: 0) for key in MODULE_KEYS}


def module_services(memory, image_base: int, image_size: int, *, entry_rva=0,
                    set_last_error=None, resources=(), exports=()):
    """Expose the main image identity and admitted local exports; no DLL loading."""
    if (type(image_base) is not int or type(image_size) is not int
            or image_base <= 0 or not 0 < image_size <= 0xffffffff
            or image_base + image_size > 1 << 64
            or type(entry_rva) is not int or not 0 <= entry_rva < image_size):
        raise ValueError("invalid module extent")
    names = {MODULE_PATH.casefold(), MODULE_BASENAME.casefold(), PROCESS_IMAGE_PATH.casefold()}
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

    # Freeze the admitted authored export identities at binding. The
    # runner supplies only the ordinary mapped main-image section RVAs.
    by_name, by_ordinal = {}, {}
    for symbol in exports:
        if symbol.forwarder is not None or not 0 < symbol.rva < image_size:
            continue
        address = image_base + symbol.rva
        if symbol.name is not None:
            by_name[symbol.name.encode("ascii")] = address
        if 0 < symbol.ordinal <= 0xffff:
            by_ordinal[symbol.ordinal] = address

    def get_proc_address(handle=0, name_or_ordinal=0, *_args):
        if type(handle) is not int or handle != image_base:
            return fail(ERROR_MOD_NOT_FOUND)
        if type(name_or_ordinal) is not int or not 0 <= name_or_ordinal < 1 << 64:
            return fail(ERROR_INVALID_PARAMETER)
        if name_or_ordinal <= 0xffff:
            address = by_ordinal.get(name_or_ordinal)
        else:
            raw = bytearray()
            try:
                for i in range(MAX_EXPORT_NAME + 1):
                    byte = memory.read(name_or_ordinal + i, 1)
                    if byte == b"\0":
                        break
                    raw.extend(byte)
                else:
                    return fail(ERROR_INVALID_PARAMETER)
            except MemoryFault:
                return fail(ERROR_INVALID_PARAMETER)
            address = by_name.get(bytes(raw))
        if address is None:
            return fail(ERROR_PROC_NOT_FOUND)
        try:
            # Data or code is eligible; do not read payload or bypass
            # guest page permissions. A hole/unmapped export never resolves.
            memory.permissions_at(address)
        except MemoryFault:
            return fail(ERROR_PROC_NOT_FOUND)
        return address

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

    # These are descriptive records of the one image known at binding.
    # No host process, module list, DLL loading or memory introspection.
    module_info = MODULEINFO_LAYOUT.pack(
        image_base, image_size, image_base + entry_rva if entry_rva else 0)
    module_handle = image_base.to_bytes(8, "little")

    def dword(value):
        return value & 0xffffffff if type(value) is int and 0 <= value < 1 << 64 else None

    def span(pointer, length):
        return type(pointer) is int and 0 < pointer <= (1 << 64) - length

    def get_psapi_module_name(process=0, module=0, output=0, capacity=0,
                              *_args, wide, basename):
        if type(process) is not int or process != CURRENT_PROCESS:
            return fail(ERROR_INVALID_HANDLE)
        if type(module) is not int or module not in (0, image_base):
            return fail(ERROR_MOD_NOT_FOUND)
        capacity = dword(capacity)
        if capacity is None:
            return fail(ERROR_INVALID_PARAMETER)
        if not capacity:
            return fail(ERROR_INSUFFICIENT_BUFFER)
        width = 2 if wide else 1
        raw = (MODULE_BASENAME.encode("utf-16-le" if wide else "ascii")
               if basename else paths[wide])
        copied = min(len(raw) // width, capacity - 1)
        data = raw[:copied * width] + bytes(width)
        if not span(output, len(data)):
            return fail(ERROR_INVALID_PARAMETER)
        try:
            memory.write(output, data)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        # Unlike GetModuleFileName, these projections return the number
        # of characters actually copied, even for the truncated prefix.
        return copied

    def query_full_process_image_name(process=0, flags=0, output=0, size_pointer=0,
                                      *_args, wide):
        if type(process) is not int or process != CURRENT_PROCESS:
            return fail(ERROR_INVALID_HANDLE)
        # One synthetic DOS identity. No native device path or other
        # process/host lookup, and no dependency on the current VFS path.
        if dword(flags) != 0 or not span(size_pointer, 4) or not span(output, 1):
            return fail(ERROR_INVALID_PARAMETER)
        width = 2 if wide else 1
        data = PROCESS_IMAGE_PATH.encode("utf-16-le" if wide else "ascii") + bytes(width)
        units = len(data) // width - 1
        try:
            capacity = int.from_bytes(memory.read(size_pointer, 4), "little")
            memory.check_write(size_pointer, 4)
            if capacity <= units:
                return fail(ERROR_INSUFFICIENT_BUFFER)
            if (not span(output, len(data))
                    or output < size_pointer + 4 and size_pointer < output + len(data)):
                return fail(ERROR_INVALID_PARAMETER)
            memory.check_write(output, len(data))
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        # Both outputs were preflighted and are disjoint. No partial
        # path/count on a short capacity or an inaccessible span.
        memory.write(output, data)
        memory.write(size_pointer, units.to_bytes(4, "little"))
        return 1

    def get_module_information(process=0, module=0, output=0, capacity=0, *_args):
        if type(process) is not int or process != CURRENT_PROCESS:
            return fail(ERROR_INVALID_HANDLE)
        if type(module) is not int or module != image_base:
            return fail(ERROR_MOD_NOT_FOUND)
        capacity = dword(capacity)
        if capacity is None or not span(output, len(module_info)):
            return fail(ERROR_INVALID_PARAMETER)
        if capacity < len(module_info):
            return fail(ERROR_INSUFFICIENT_BUFFER)
        try:
            memory.write(output, module_info)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        return 1

    def enum_process_modules_ex(process=0, output=0, capacity=0, needed=0,
                                filter_flag=0, *_args):
        if type(process) is not int or process != CURRENT_PROCESS:
            return fail(ERROR_INVALID_HANDLE)
        capacity, filter_flag = dword(capacity), dword(filter_flag)
        if capacity is None or filter_flag not in (0, 1, 2, 3) or not span(needed, 4):
            return fail(ERROR_INVALID_PARAMETER)
        # DEFAULT/64BIT/ALL see the sole PE32+ image; 32BIT sees none.
        required = 0 if filter_flag == 1 else len(module_handle)
        publish_handle = required and capacity >= required
        if publish_handle and (not span(output, required)
                or output < needed + 4 and needed < output + required):
            return fail(ERROR_INVALID_PARAMETER)
        try:
            memory.check_write(needed, 4)
            if publish_handle:
                memory.check_write(output, required)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        if publish_handle:
            memory.write(output, module_handle)
        memory.write(needed, required.to_bytes(4, "little"))
        return 1

    def enum_process_modules(process=0, output=0, capacity=0, needed=0, *_args):
        return enum_process_modules_ex(process, output, capacity, needed, 0)

    callbacks = (("GetModuleHandle", get_module_handle),
                 ("GetModuleHandleEx", get_module_handle_ex),
                 ("GetModuleFileName", get_module_file_name),
                 ("QueryFullProcessImageName", query_full_process_image_name))
    services = {("kernel32.dll", name + suffix): partial(callback, wide=wide)
                for suffix, wide in (("W", True), ("A", False))
                for name, callback in callbacks}
    services["kernel32.dll", "GetProcAddress"] = get_proc_address
    for name, callback in (("GetModuleInformation", get_module_information),
                           ("EnumProcessModules", enum_process_modules),
                           ("EnumProcessModulesEx", enum_process_modules_ex)):
        services["kernel32.dll", "K32" + name] = callback
        services["psapi.dll", name] = callback
    for suffix, wide in (("A", False), ("W", True)):
        for name, basename in (("GetModuleBaseName", True), ("GetModuleFileNameEx", False)):
            symbol = name + suffix
            callback = partial(get_psapi_module_name, wide=wide, basename=basename)
            services["psapi.dll", symbol] = callback
            services["kernel32.dll", "K32" + symbol] = callback
    services.update(resource_services(memory, image_base, image_size, resources,
                                      set_last_error=set_last_error))
    return services
