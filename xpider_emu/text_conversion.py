"""Bounded explicit UTF-8/UTF-16LE conversions and invariant guest text.

Only the explicit UTF-8 code page and ASCII ordinal/invariant case mapping
are modeled. No locale, ACP, OEMCP or host-provided text behavior is queried.
"""

import struct

from .memory import MemoryFault

TEXT_SYMBOLS = ("MultiByteToWideChar", "WideCharToMultiByte",
                "lstrlenA", "lstrlenW", "CompareStringOrdinal", "FindStringOrdinal",
                "IsValidCodePage", "GetCPInfo", "GetCPInfoExA", "GetCPInfoExW",
                "LCMapStringA", "LCMapStringW", "LCMapStringEx",
                "LocaleNameToLCID", "LCIDToLocaleName", "IsValidLocaleName")
CP_UTF8 = 65001
LOCALE_INVARIANT = 0x7f
LCMAP_LOWERCASE, LCMAP_UPPERCASE = 0x100, 0x200
# Descriptive metadata of the only admitted encoding. UTF-8 has no
# DBCS lead-byte pairs. The name is fixed, not a localized host string.
CPINFO_UTF8 = struct.pack("<I2s12x2x", 4, b"?")
CPINFOEX_UTF8_PREFIX = struct.pack("<I2s12xHI", 4, b"?", 0xfffd, CP_UTF8)
CPINFOEX_UTF8_A = CPINFOEX_UTF8_PREFIX + b"UTF-8".ljust(260, b"\0")
CPINFOEX_UTF8_W = CPINFOEX_UTF8_PREFIX + "UTF-8".encode("utf-16-le").ljust(520, b"\0")
MB_ERR_INVALID_CHARS = 8
WC_ERR_INVALID_CHARS = 0x80
ERROR_INVALID_PARAMETER = 87
ERROR_INSUFFICIENT_BUFFER = 122
ERROR_INVALID_FLAGS = 1004
ERROR_NO_UNICODE_TRANSLATION = 1113
MAX_CONVERSION_INPUT_BYTES = 65536
MAX_U64 = (1 << 64) - 1
CSTR_LESS_THAN, CSTR_EQUAL, CSTR_GREATER_THAN = 1, 2, 3
FIND_STARTSWITH, FIND_ENDSWITH = 0x00100000, 0x00200000
FIND_FROMSTART, FIND_FROMEND = 0x00400000, 0x00800000
FIND_FLAGS = frozenset((FIND_STARTSWITH, FIND_ENDSWITH, FIND_FROMSTART, FIND_FROMEND))
NO_ORDINAL_MATCH = 0xFFFFFFFF


def _dword(value):
    return value & 0xFFFFFFFF if type(value) is int and 0 <= value <= MAX_U64 else None


def _counted_input(memory, pointer, count, width, *, allow_empty=False):
    """Snapshot one bounded, readable input including any counted NUL."""
    if type(pointer) is not int or not 0 < pointer <= MAX_U64:
        raise ValueError("invalid input pointer")
    if allow_empty and count == 0:
        return b""  # Non-null pointer, but no bytes are accessed.
    if count != 0xFFFFFFFF:
        if not 0 < count <= MAX_CONVERSION_INPUT_BYTES // width:
            raise ValueError("invalid input count")
        return memory.read(pointer, count * width)
    # A terminated string must fit within one mapping and the byte limit.
    # Inspect only complete code units at the actual source alignment.
    for start, end in memory.mapped_ranges():
        if start <= pointer < end:
            size = min(end - pointer, MAX_CONVERSION_INPUT_BYTES)
            raw = memory.read(pointer, size - size % width)
            if width == 1:
                terminator = raw.find(b"\0")
                if terminator >= 0:
                    return raw[:terminator + 1]
            else:
                for offset in range(0, len(raw), width):
                    if raw[offset:offset+width] == bytes(width):
                        return raw[:offset+width]
            break
    raise ValueError("unterminated or unmapped input")


def _ordinal_input(memory, pointer, count, ignore_case):
    """Keep each UTF-16 code unit separate, including surrogate pairs."""
    raw = _counted_input(memory, pointer, count, 2, allow_empty=True)
    if count == 0xFFFFFFFF:
        raw = raw[:-2]
    # A Unicode decoder would merge paired surrogates, changing both
    # numeric comparison order and the returned indexes.
    units = "".join(chr(unit) for (unit,) in struct.iter_unpack("<H", raw))
    if ignore_case:
        if not units.isascii():
            raise ValueError("non-ASCII ordinal case mapping is unsupported")
        units = units.upper()
    return units


def text_services(memory, *, set_last_error=None):
    """Expose complete conversions and bounded, read-only text queries."""
    def fail(error, result=0):
        if set_last_error is not None:
            set_last_error(error)
        return result

    def is_valid_code_page(code_page=0, *_args):
        return int(_dword(code_page) == CP_UTF8)

    def write_code_page_info(code_page, output, record):
        if (_dword(code_page) != CP_UTF8 or type(output) is not int
                or not 0 < output <= (1 << 64) - len(record)):
            return fail(ERROR_INVALID_PARAMETER)
        try:
            memory.check_write(output, len(record))
            memory.write(output, record)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        return 1

    def get_cp_info(code_page=0, output=0, *_args):
        return write_code_page_info(code_page, output, CPINFO_UTF8)

    def get_cp_info_ex(code_page=0, flags=0, output=0, *_args, wide):
        if _dword(flags) != 0:
            return fail(ERROR_INVALID_PARAMETER)
        return write_code_page_info(code_page, output,
                                    CPINFOEX_UTF8_W if wide else CPINFOEX_UTF8_A)

    def convert(code_page, flags, source, count, output, capacity, *, wide_to_utf8):
        code_page, flags, count, capacity = map(_dword, (code_page, flags, count, capacity))
        if (code_page != CP_UTF8 or flags is None or count is None or capacity is None
                or capacity > 0x7FFFFFFF):
            return fail(ERROR_INVALID_PARAMETER)
        strict_flag = WC_ERR_INVALID_CHARS if wide_to_utf8 else MB_ERR_INVALID_CHARS
        if flags not in (0, strict_flag):
            return fail(ERROR_INVALID_FLAGS)
        source_width, output_width = (2, 1) if wide_to_utf8 else (1, 2)
        try:
            raw = _counted_input(memory, source, count, source_width)
        except (MemoryFault, ValueError):
            return fail(ERROR_INVALID_PARAMETER)
        try:
            # In replacement mode decode ill-formed maximal subparts to
            # U+FFFD. In strict mode reject the entire invalid input.
            source_encoding, target_encoding = (("utf-16-le", "utf-8") if wide_to_utf8
                                                 else ("utf-8", "utf-16-le"))
            result = raw.decode(source_encoding, "strict" if flags else "replace").encode(target_encoding)
        except UnicodeError:
            return fail(ERROR_NO_UNICODE_TRANSLATION)
        required = len(result) // output_width
        if capacity == 0:
            return required  # A size probe does not use the output pointer.
        if (type(output) is not int or not 0 < output <= (1 << 64) - len(result)
                or source < output + len(result) and output < source + len(raw)):
            return fail(ERROR_INVALID_PARAMETER)
        # No partial conversion is published by this bounded subset.
        # Reject overlapping actual ranges and check only the used span.
        if capacity < required:
            return fail(ERROR_INSUFFICIENT_BUFFER)
        try:
            memory.write(output, result)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        return required

    def multi_byte_to_wide(code_page=0, flags=0, source=0, count=0,
                           output=0, capacity=0, *_args):
        return convert(code_page, flags, source, count, output, capacity, wide_to_utf8=False)

    def wide_to_multi_byte(code_page=0, flags=0, source=0, count=0,
                           output=0, capacity=0, default_char=0, used_default=0, *_args):
        if (type(default_char) is not int or default_char != 0
                or type(used_default) is not int or used_default != 0):
            return fail(ERROR_INVALID_PARAMETER)
        return convert(code_page, flags, source, count, output, capacity, wide_to_utf8=True)

    def map_invariant_string(locale=0, flags=0, source=0, count=0,
                             output=0, capacity=0, *_args, width):
        locale, flags, count, capacity = map(_dword, (locale, flags, count, capacity))
        if (locale != LOCALE_INVARIANT or count is None or capacity is None
                or capacity > 0x7fffffff):
            return fail(ERROR_INVALID_PARAMETER)
        if flags not in (LCMAP_LOWERCASE, LCMAP_UPPERCASE):
            return fail(ERROR_INVALID_FLAGS)
        # LCMapString's signed negative count denotes a terminated string
        # (not just -1). Other text APIs retain their existing count rules.
        if count & 0x80000000:
            count = 0xffffffff
        try:
            raw = _counted_input(memory, source, count, width)
            decoded = raw.decode("ascii" if width == 1 else "utf-16-le")
        except (MemoryFault, ValueError):
            return fail(ERROR_INVALID_PARAMETER)
        if not decoded.isascii():
            return fail(ERROR_INVALID_PARAMETER)
        # Case changes in this admitted domain are fixed-width, including
        # counted NULs. A complete source is frozen before exact in-place
        # mapping or output to a disjoint span.
        mapped = decoded.lower() if flags == LCMAP_LOWERCASE else decoded.upper()
        result = mapped.encode("ascii" if width == 1 else "utf-16-le")
        required = len(result) // width
        if not capacity:
            return required
        if (type(output) is not int or not 0 < output <= (1 << 64)-len(result)
                or (output != source and source < output + len(result)
                    and output < source + len(raw))):
            return fail(ERROR_INVALID_PARAMETER)
        if capacity < required:
            return fail(ERROR_INSUFFICIENT_BUFFER)
        try:
            memory.check_write(output, len(result))
            memory.write(output, result)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        return required

    def invariant_name(pointer):
        # LOCALE_NAME_INVARIANT is a nonnull pointer to an empty WCHAR
        # string, distinct from NULL (the unsupported user default).
        if type(pointer) is not int or not 0 < pointer <= MAX_U64 - 1:
            return False
        try:
            return memory.read(pointer, 2) == bytes(2)
        except MemoryFault:
            return False

    def locale_name_to_lcid(pointer=0, flags=0, *_args):
        if _dword(flags) != 0 or not invariant_name(pointer):
            return fail(ERROR_INVALID_PARAMETER)
        return LOCALE_INVARIANT

    def lcid_to_locale_name(locale=0, output=0, capacity=0, flags=0, *_args):
        capacity = _dword(capacity)
        if (_dword(locale) != LOCALE_INVARIANT or _dword(flags) != 0
                or capacity is None or capacity > 0x7fffffff):
            return fail(ERROR_INVALID_PARAMETER)
        if capacity == 0:
            return 1  # Required count includes the one WCHAR terminator.
        if type(output) is not int or not 0 < output <= MAX_U64 - 1:
            return fail(ERROR_INVALID_PARAMETER)
        try:
            memory.write(output, bytes(2))
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        return 1

    def is_valid_locale_name(pointer=0, *_args):
        # A predicate over the explicitly admitted invariant identity,
        # not a host installed-locale or language capability query.
        return int(invariant_name(pointer))

    def map_invariant_string_ex(locale=0, flags=0, source=0, count=0,
                                output=0, capacity=0, version=0,
                                reserved=0, sort_handle=0, *_args):
        if (not invariant_name(locale)
                or any(type(value) is not int or value != 0
                       for value in (version, reserved, sort_handle))):
            return fail(ERROR_INVALID_PARAMETER)
        return map_invariant_string(LOCALE_INVARIANT, flags, source, count,
                                    output, capacity, width=2)

    def string_length(pointer=0, *_args, width):
        # Both APIs explicitly accept null; count raw bytes or WCHARs,
        # not decoded Unicode scalars or host code-page characters.
        if type(pointer) is int and pointer == 0:
            return 0
        try:
            raw = _counted_input(memory, pointer, 0xFFFFFFFF, width)
        except (MemoryFault, ValueError):
            return fail(ERROR_INVALID_PARAMETER)
        return len(raw) // width - 1

    def compare_ordinal(first=0, first_count=0, second=0, second_count=0,
                        ignore_case=0, *_args):
        first_count, second_count, ignore_case = map(
            _dword, (first_count, second_count, ignore_case))
        if first_count is None or second_count is None or ignore_case not in (0, 1):
            return fail(ERROR_INVALID_PARAMETER)
        try:
            left = _ordinal_input(memory, first, first_count, ignore_case)
            right = _ordinal_input(memory, second, second_count, ignore_case)
        except (MemoryFault, ValueError):
            return fail(ERROR_INVALID_PARAMETER)
        # Compare unsigned WCHAR values, not the little-endian bytes of
        # their storage, and retain every counted NUL.
        return (CSTR_LESS_THAN if left < right else
                CSTR_GREATER_THAN if left > right else CSTR_EQUAL)

    def find_ordinal(flags=0, source=0, source_count=0, value=0,
                     value_count=0, ignore_case=0, *_args):
        flags, source_count, value_count, ignore_case = map(
            _dword, (flags, source_count, value_count, ignore_case))
        if flags not in FIND_FLAGS:
            return fail(ERROR_INVALID_FLAGS, NO_ORDINAL_MATCH)
        if source_count is None or value_count is None or ignore_case not in (0, 1):
            return fail(ERROR_INVALID_PARAMETER, NO_ORDINAL_MATCH)
        try:
            text = _ordinal_input(memory, source, source_count, ignore_case)
            needle = _ordinal_input(memory, value, value_count, ignore_case)
            if not needle:
                raise ValueError("empty ordinal search value is unsupported")
        except (MemoryFault, ValueError):
            return fail(ERROR_INVALID_PARAMETER, NO_ORDINAL_MATCH)
        if flags == FIND_FROMSTART:
            index = text.find(needle)
        elif flags == FIND_FROMEND:
            index = text.rfind(needle)
        elif flags == FIND_STARTSWITH:
            index = 0 if text.startswith(needle) else -1
        else:
            index = len(text) - len(needle) if text.endswith(needle) else -1
        # Unlike CompareStringOrdinal, the valid search reports success
        # through LastError even if no value was found.
        if set_last_error is not None:
            set_last_error(0)
        return NO_ORDINAL_MATCH if index < 0 else index

    return {("kernel32.dll", "MultiByteToWideChar"): multi_byte_to_wide,
            ("kernel32.dll", "WideCharToMultiByte"): wide_to_multi_byte,
            ("kernel32.dll", "lstrlenA"): lambda *args: string_length(*args, width=1),
            ("kernel32.dll", "lstrlenW"): lambda *args: string_length(*args, width=2),
            ("kernel32.dll", "CompareStringOrdinal"): compare_ordinal,
            ("kernel32.dll", "FindStringOrdinal"): find_ordinal,
            ("kernel32.dll", "IsValidCodePage"): is_valid_code_page,
            ("kernel32.dll", "GetCPInfo"): get_cp_info,
            ("kernel32.dll", "GetCPInfoExA"): lambda *args: get_cp_info_ex(*args, wide=False),
            ("kernel32.dll", "GetCPInfoExW"): lambda *args: get_cp_info_ex(*args, wide=True),
            ("kernel32.dll", "LCMapStringA"): lambda *args: map_invariant_string(*args, width=1),
            ("kernel32.dll", "LCMapStringW"): lambda *args: map_invariant_string(*args, width=2),
            ("kernel32.dll", "LCMapStringEx"): map_invariant_string_ex,
            ("kernel32.dll", "LocaleNameToLCID"): locale_name_to_lcid,
            ("kernel32.dll", "LCIDToLocaleName"): lcid_to_locale_name,
            ("kernel32.dll", "IsValidLocaleName"): is_valid_locale_name}
