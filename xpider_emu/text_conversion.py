"""Bounded explicit UTF-8/UTF-16LE conversions over guest memory.

Only the explicit UTF-8 code page is modeled. No locale, ACP, OEMCP
or other host-provided text behavior is queried.
"""

from .memory import MemoryFault

TEXT_SYMBOLS = ("MultiByteToWideChar", "WideCharToMultiByte")
CP_UTF8 = 65001
MB_ERR_INVALID_CHARS = 8
WC_ERR_INVALID_CHARS = 0x80
ERROR_INVALID_PARAMETER = 87
ERROR_INSUFFICIENT_BUFFER = 122
ERROR_INVALID_FLAGS = 1004
ERROR_NO_UNICODE_TRANSLATION = 1113
MAX_CONVERSION_INPUT_BYTES = 65536
MAX_U64 = (1 << 64) - 1


def _dword(value):
    return value & 0xFFFFFFFF if type(value) is int and 0 <= value <= MAX_U64 else None


def _counted_input(memory, pointer, count, width):
    """Snapshot one bounded, readable input including any counted NUL."""
    if type(pointer) is not int or not 0 < pointer <= MAX_U64:
        raise ValueError("invalid input pointer")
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


def text_services(memory, *, set_last_error=None):
    """Publish only complete UTF conversions, with explicit Win64 counts."""
    def fail(error):
        if set_last_error is not None:
            set_last_error(error)
        return 0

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

    return {("kernel32.dll", TEXT_SYMBOLS[0]): multi_byte_to_wide,
            ("kernel32.dll", TEXT_SYMBOLS[1]): wide_to_multi_byte}
