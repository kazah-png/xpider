"""Opt-in resource identity, mapped spans and counted strings of the authored PE."""

from functools import partial

from pe_loader import MAX_RESOURCE_NAME_UNITS, ResourceEntry
from .memory import MemoryFault

RESOURCE_KEYS = tuple(("kernel32.dll", name) for name in (
    "FindResourceW", "FindResourceA", "FindResourceExW", "FindResourceExA",
    "SizeofResource", "LoadResource", "LockResource")) + (
    ("user32.dll", "LoadStringW"), ("user32.dll", "LoadStringA"))
ERROR_INVALID_PARAMETER = 87
ERROR_MOD_NOT_FOUND = 126
ERROR_RESOURCE_DATA_NOT_FOUND = 1812
ERROR_RESOURCE_TYPE_NOT_FOUND = 1813
ERROR_RESOURCE_NAME_NOT_FOUND = 1814
ERROR_RESOURCE_LANG_NOT_FOUND = 1815
ERROR_NO_UNICODE_TRANSLATION = 1113
RT_STRING = 6
MAX_STRING_BLOCK_BYTES = 16 * (2 + 2 * 0xffff)


def resource_services(memory, image_base, image_size, entries, *, set_last_error=None):
    """Use only the loader's frozen, validated resource metadata.

    Returned values refer to the current guest's own mapped bytes. There
    is no host module, allocation or resource export. Only the explicit
    counted-string service interprets guest-local RT_STRING records.
    """
    types = {}
    descriptors = {}
    loaded = {}
    for entry in entries:
        if (not isinstance(entry, ResourceEntry)
                or not 0 < entry.descriptor_rva <= image_size-16
                or not 0 < entry.rva < image_size
                or not 0 <= entry.size <= image_size-entry.rva):
            raise ValueError("invalid resource descriptor")
        handle = image_base + entry.descriptor_rva
        if handle in descriptors:
            raise ValueError("duplicate resource descriptor")
        descriptors[handle] = entry
        languages = types.setdefault(entry.type, {}).setdefault(entry.name, {})
        if entry.language in languages:
            raise ValueError("duplicate resource identity")
        languages[entry.language] = handle

    def fail(error):
        if set_last_error is not None:
            set_last_error(error)
        return 0

    def module_error(module):
        if type(module) is not int or not 0 <= module < 1 << 64:
            return ERROR_INVALID_PARAMETER
        return 0 if module in (0, image_base) else ERROR_MOD_NOT_FOUND

    def identifier(pointer, wide):
        # MAKEINTRESOURCE uses only a WORD. Other values refer to a
        # checked, bounded guest string. Do not query host code pages.
        if type(pointer) is not int or not 0 <= pointer < 1 << 64:
            raise ValueError("invalid resource identifier")
        if pointer <= 0xffff:
            return pointer
        width = 2 if wide else 1
        raw = bytearray()
        for i in range(MAX_RESOURCE_NAME_UNITS+1):
            unit = memory.read(pointer+width*i, width)
            if not any(unit):
                text = raw.decode("utf-16-le" if wide else "ascii")
                if not text:
                    raise ValueError("empty resource name")
                if text.startswith("#"):
                    number = text[1:]
                    if not number or any(not "0" <= c <= "9" for c in number):
                        raise ValueError("invalid numeric resource name")
                    identity = int(number)
                    if identity > 0xffff:
                        raise ValueError("resource ID out of range")
                    return identity
                return text
            raw.extend(unit)
        raise ValueError("unterminated resource name")

    def find(module, type_pointer, name_pointer, language, *, wide):
        error = module_error(module)
        if error:
            return fail(error)
        try:
            resource_type = identifier(type_pointer, wide)
            name = identifier(name_pointer, wide)
        except (MemoryFault, UnicodeError, ValueError):
            return fail(ERROR_INVALID_PARAMETER)
        names = types.get(resource_type)
        if names is None:
            return fail(ERROR_RESOURCE_TYPE_NOT_FOUND)
        languages = names.get(name)
        if languages is None:
            return fail(ERROR_RESOURCE_NAME_NOT_FOUND)
        if language is None:
            # There is no host/user locale. Prefer neutral language zero
            # when present, otherwise the lowest numeric language.
            return languages[min(languages)]
        if type(language) is not int or not 0 <= language < 1 << 64:
            return fail(ERROR_INVALID_PARAMETER)
        handle = languages.get(language & 0xffff)
        return handle if handle is not None else fail(ERROR_RESOURCE_LANG_NOT_FOUND)

    def find_resource(module=0, name=0, resource_type=0, *_args, wide=True):
        return find(module, resource_type, name, None, wide=wide)

    def find_resource_ex(module=0, resource_type=0, name=0, language=0, *_args, wide=True):
        if language is None:
            return fail(ERROR_INVALID_PARAMETER)
        return find(module, resource_type, name, language, wide=wide)

    def get_descriptor(module, handle):
        error = module_error(module)
        if error:
            return None, error
        entry = descriptors.get(handle) if type(handle) is int else None
        return entry, 0 if entry is not None else ERROR_RESOURCE_DATA_NOT_FOUND

    def sizeof_resource(module=0, handle=0, *_args):
        entry, error = get_descriptor(module, handle)
        return fail(error) if error else entry.size

    def load_resource(module=0, handle=0, *_args):
        entry, error = get_descriptor(module, handle)
        if error:
            return fail(error)
        address = image_base + entry.rva
        try:
            memory.check_read(address, max(1, entry.size))
        except MemoryFault:
            return fail(ERROR_RESOURCE_DATA_NOT_FOUND)
        loaded[address] = max(loaded.get(address, 0), max(1, entry.size))
        return address

    def lock_resource(handle=0, *_args):
        size = loaded.get(handle) if type(handle) is int else None
        if size is None:
            return fail(ERROR_RESOURCE_DATA_NOT_FOUND)
        try:
            memory.check_read(handle, size)
        except MemoryFault:
            return fail(ERROR_RESOURCE_DATA_NOT_FOUND)
        return handle

    def load_string(module=0, string_id=0, output=0, capacity=0, *_args, wide):
        error = module_error(module)
        if error:
            return fail(error)
        if (type(string_id) is not int or not 0 <= string_id < 1 << 64
                or type(capacity) is not int or not 0 <= capacity < 1 << 64
                or type(output) is not int or not 0 < output < 1 << 64):
            return fail(ERROR_INVALID_PARAMETER)
        # UINT identifier and signed int character count. This bounded
        # model admits the ordinary 16-bit string ID domain, no aliases.
        string_id &= 0xffffffff
        capacity &= 0xffffffff
        if string_id > 0xffff or capacity >= 0x80000000 or (not wide and not capacity):
            return fail(ERROR_INVALID_PARAMETER)
        handle = find(module, RT_STRING, string_id // 16 + 1, None, wide=True)
        if not handle:
            return 0
        entry = descriptors[handle]
        address = image_base + entry.rva
        if not 32 <= entry.size <= MAX_STRING_BLOCK_BYTES or entry.size % 2:
            return fail(ERROR_RESOURCE_DATA_NOT_FOUND)
        try:
            # Snapshot only the one selected block, validate all sixteen
            # length-prefixed UTF-16 code-unit spans before any output.
            raw = memory.read(address, entry.size)
        except MemoryFault:
            return fail(ERROR_RESOURCE_DATA_NOT_FOUND)
        cursor = 0
        for slot in range(16):
            if cursor + 2 > len(raw):
                return fail(ERROR_RESOURCE_DATA_NOT_FOUND)
            units = int.from_bytes(raw[cursor:cursor + 2], "little")
            start = cursor + 2
            cursor = start + 2 * units
            if cursor > len(raw):
                return fail(ERROR_RESOURCE_DATA_NOT_FOUND)
            if slot == string_id % 16:
                selected_start, selected_units = start, units
        if cursor != len(raw):
            return fail(ERROR_RESOURCE_DATA_NOT_FOUND)
        if wide and not capacity:
            # A non-owning guest pointer, no implicit terminator or
            # permission changes. Empty slots deterministically give NULL.
            result = selected_units
            data = (address + selected_start if result else 0).to_bytes(8, "little")
        elif wide:
            result = min(selected_units, capacity - 1)
            data = raw[selected_start:selected_start + result * 2] + b"\0\0"
        else:
            # ASCII-only profile, no dependency on a host code page.
            try:
                ascii_bytes = raw[selected_start:selected_start + selected_units * 2].decode(
                    "utf-16-le").encode("ascii")
            except UnicodeError:
                return fail(ERROR_NO_UNICODE_TRANSLATION)
            result = min(len(ascii_bytes), capacity - 1)
            data = ascii_bytes[:result] + b"\0"
        try:
            memory.write(output, data)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        return result

    return {("kernel32.dll", "FindResourceW"): find_resource,
            ("kernel32.dll", "FindResourceA"): partial(find_resource, wide=False),
            ("kernel32.dll", "FindResourceExW"): find_resource_ex,
            ("kernel32.dll", "FindResourceExA"): partial(find_resource_ex, wide=False),
            ("kernel32.dll", "SizeofResource"): sizeof_resource,
            ("kernel32.dll", "LoadResource"): load_resource,
            ("kernel32.dll", "LockResource"): lock_resource,
            ("user32.dll", "LoadStringW"): partial(load_string, wide=True),
            ("user32.dll", "LoadStringA"): partial(load_string, wide=False)}
