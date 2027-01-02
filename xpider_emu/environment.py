"""Opt-in environment services over explicit synthetic process data."""
from collections.abc import Mapping
import re

from .memory import MemoryFault
from .text_conversion import TEXT_SYMBOLS, text_services
from .system_info import SYSTEM_DIRECTORY_PATHS
from .startup_data import (MAX_COMMAND_LINE_BYTES, MAX_ENVIRONMENT_BYTES, MAX_ENVIRONMENT_ENTRIES,
                           encode_environment_block, encode_utf16)


ENVIRONMENT_SYMBOLS = ("GetCommandLineW", "GetEnvironmentVariableW",
                       "ExpandEnvironmentStringsW", "GetEnvironmentStringsW",
                       "FreeEnvironmentStringsW", "SetEnvironmentVariableW",
                       "GetStartupInfoW", "GetStartupInfoA", "GetStdHandle",
                       "SetStdHandle", "SetStdHandleEx",
                       "GetEnvironmentVariableA", "ExpandEnvironmentStringsA",
                       "SetEnvironmentVariableA", "GetEnvironmentStringsA",
                       "FreeEnvironmentStringsA", "GetCommandLineA", "SetEnvironmentStringsW",
                       "GetTempPathW", "GetTempPathA")
MAX_STRING_BYTES = MAX_ENVIRONMENT_BYTES
MAX_TEMP_PATH_UNITS = 261
# Separate from the bounded file-view, heap, and VRAM arenas.
ENVIRONMENT_COPY_BASE = 0x7FF700000000
MAX_ENVIRONMENT_COPIES = 32
# Two alternating exact current-block mappings, separate from owned copies.
ENVIRONMENT_CURRENT_BASE = ENVIRONMENT_COPY_BASE + MAX_ENVIRONMENT_COPIES * MAX_ENVIRONMENT_BYTES
# A separate permanent process string, outside both environment arenas.
COMMAND_LINE_ANSI_BASE = ENVIRONMENT_CURRENT_BASE + 2 * MAX_ENVIRONMENT_BYTES
ERROR_INVALID_PARAMETER = 87
ERROR_ENVVAR_NOT_FOUND = 203
ERROR_NOT_ENOUGH_MEMORY = 8
ERROR_NO_UNICODE_TRANSLATION = 1113
INVALID_HANDLE_VALUE = (1 << 64) - 1
# STD_INPUT_HANDLE, STD_OUTPUT_HANDLE and STD_ERROR_HANDLE are DWORDs.
STANDARD_HANDLE_OFFSETS = {0xFFFFFFF6: 0, 0xFFFFFFF5: 8, 0xFFFFFFF4: 16}
# x64 STARTUPINFOA/W have the same size and pointer offsets. The runtime
# starts without any console, desktop, title, handle inheritance or flags.
STARTUP_INFO_RECORD = (104).to_bytes(4, "little") + bytes(100)


def explicit_environment(environment):
    """Take a bounded copy, rejecting ambiguous case-folded names."""
    if environment is None:
        return {}
    if not isinstance(environment, Mapping):
        raise ValueError("environment must be a mapping of strings to strings")
    result = {}
    folded = set()
    size = 2
    for name, value in environment.items():
        if len(result) >= MAX_ENVIRONMENT_ENTRIES:
            raise ValueError("too many environment entries")
        if not isinstance(name, str) or not name or "=" in name:
            raise ValueError("invalid environment name")
        if not isinstance(value, str):
            raise ValueError("invalid environment value")
        name_bytes = encode_utf16(name, "environment name", MAX_ENVIRONMENT_BYTES)
        value_bytes = encode_utf16(value, "environment value", MAX_ENVIRONMENT_BYTES)
        size += len(name_bytes) + len(value_bytes) + 4
        if size > MAX_ENVIRONMENT_BYTES:
            raise ValueError("environment exceeds size limit")
        key = name.casefold()
        if key in folded:
            raise ValueError("duplicate case-insensitive environment name")
        folded.add(key)
        result[name] = value
    return result


def _read_wide(memory, pointer):
    if type(pointer) is not int or pointer <= 0:
        raise ValueError("invalid input pointer")
    raw = bytearray()
    for offset in range(0, MAX_STRING_BYTES, 2):
        chunk = memory.read(pointer + offset, 2)
        if chunk == b"\0\0":
            return raw.decode("utf-16-le"), len(raw) + 2
        raw += chunk
    raise ValueError("unterminated input string")


def _read_ascii(memory, pointer):
    # The A projection uses ASCII, not a host-dependent ANSI code page.
    # Its character budget matches the existing UTF-16 code-unit budget.
    if type(pointer) is not int or not 0 < pointer < 1 << 64:
        raise ValueError("invalid input pointer")
    raw = bytearray()
    for offset in range(MAX_STRING_BYTES // 2):
        chunk = memory.read(pointer + offset, 1)
        if chunk == b"\0":
            return raw.decode("ascii"), len(raw) + 1
        raw += chunk
    raise ValueError("unterminated input string")


def _read_environment_block(memory, pointer):
    """Snapshot a complete bounded UTF-16LE double-NUL block."""
    if type(pointer) is not int or not 0 < pointer < 1 << 64:
        raise ValueError("invalid environment block pointer")
    raw = bytearray()
    previous_zero = False
    for offset in range(0, MAX_ENVIRONMENT_BYTES, 2):
        unit = memory.read(pointer + offset, 2)
        raw.extend(unit)
        zero = unit == bytes(2)
        if zero and previous_zero:
            # Require one complete readable span, not an accidental
            # sequence assembled across distinct adjacent mappings.
            memory.check_read(pointer, len(raw))
            break
        previous_zero = zero
    else:
        raise OverflowError("environment block exceeds byte limit")
    text = raw[:-4].decode("utf-16-le")
    if not text:
        return {}
    result = {}
    folded = set()
    for entry in text.split("\0"):
        name, sep, value = entry.partition("=")
        if not name or not sep or name.casefold() in folded:
            raise ValueError("invalid or duplicate environment name")
        if len(result) >= MAX_ENVIRONMENT_ENTRIES:
            raise OverflowError("environment block exceeds entry limit")
        result[name] = value
        folded.add(name.casefold())
    return result


def _expand(text, values):
    """Expand once, with an explicit bounded output size."""
    out = bytearray()

    def append(part):
        if len(part) > MAX_STRING_BYTES - 2 - len(out):
            raise OverflowError("expanded environment string exceeds limit")
        out.extend(part)

    at = 0
    for match in re.finditer(r"%([^%]*)%", text):
        append(text[at:match.start()].encode("utf-16-le"))
        name = match.group(1).casefold()
        append(values[name] if name in values else match.group().encode("utf-16-le"))
        at = match.end()
    append(text[at:].encode("utf-16-le"))
    return bytes(out) + bytes(2)


def environment_services(memory, startup, environment, *, set_last_error=None,
                         environment_pointer=None, standard_handles_address=None):
    """Use only the supplied startup data, never the host environment."""
    environment = explicit_environment(environment)
    values = {name.casefold(): value.encode("utf-16-le")
              for name, value in environment.items()}
    block = encode_environment_block(environment)
    copies = {}
    current_address = startup.environment_address
    current_token = None
    # Capture the supplied creation string once; a later environment update,
    # guest process-parameter edit or unrelated mapping is not its source.
    command_ascii = None
    command_error = ERROR_INVALID_PARAMETER
    command_token = None
    if (type(startup.command_line_size) is int
            and 2 <= startup.command_line_size <= MAX_COMMAND_LINE_BYTES
            and startup.command_line_size % 2 == 0):
        try:
            text = memory.read(startup.command_line_address,
                               startup.command_line_size).decode("utf-16-le")
            if text.endswith("\0") and "\0" not in text[:-1]:
                try:
                    command_ascii = text.encode("ascii")
                except UnicodeEncodeError:
                    command_error = ERROR_NO_UNICODE_TRANSLATION
        except (MemoryFault, UnicodeDecodeError):
            pass

    def fail(code):
        if set_last_error is not None:
            set_last_error(code)
        return 0

    def u64(value):
        return type(value) is int and 0 <= value < 1 << 64

    def get_startup_info(output=0, *_args):
        # This is the creation snapshot, not the current handle table.
        # Neither the A nor W record contains any non-null string pointer.
        if not u64(output) or not output:
            return fail(ERROR_INVALID_PARAMETER)
        try:
            memory.write(output, STARTUP_INFO_RECORD)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        return 0  # VOID in the Win32 ABI.

    def standard_slot(selector):
        if (not u64(selector) or not u64(standard_handles_address)
                or not 0 < standard_handles_address <= (1 << 64) - 24):
            return None
        offset = STANDARD_HANDLE_OFFSETS.get(selector & 0xFFFFFFFF)
        return None if offset is None else standard_handles_address + offset

    def get_standard_handle(selector=0, *_args):
        address = standard_slot(selector)
        if address is not None:
            try:
                return int.from_bytes(memory.read(address, 8), "little")
            except MemoryFault:
                pass
        fail(ERROR_INVALID_PARAMETER)
        return INVALID_HANDLE_VALUE

    def set_standard_handle_ex(selector=0, value=0, previous=0, *_args):
        address = standard_slot(selector)
        if address is None or not u64(value) or not u64(previous):
            return fail(ERROR_INVALID_PARAMETER)
        # A previous-value output must not overwrite any of the three
        # process-wide slots. Check both destinations before publishing.
        if (previous and previous < standard_handles_address + 24
                and standard_handles_address < previous + 8):
            return fail(ERROR_INVALID_PARAMETER)
        try:
            old = memory.read(address, 8)
            memory.check_write(address, 8)
            if previous:
                memory.check_write(previous, 8)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        # The values are opaque, not references to host handles. Other
        # guest services validate handles when used; replacement does not
        # open, duplicate or close an object.
        memory.write(address, value.to_bytes(8, "little"))
        if previous:
            memory.write(previous, old)
        return 1

    def set_standard_handle(selector=0, value=0, *_args):
        return set_standard_handle_ex(selector, value)

    def get_command_line(*_args):
        return startup.command_line_address

    def get_command_line_a(*_args):
        nonlocal command_token
        if command_ascii is None:
            return fail(command_error)
        address = COMMAND_LINE_ANSI_BASE
        size = len(command_ascii)
        if command_token is not None:
            if (not memory.owns_mapping(address, size, command_token)
                    or memory.permissions_at(address) != "r"):
                return fail(ERROR_INVALID_PARAMETER)
            return address
        try:
            command_token = memory.map(address, size, "r", command_ascii)
        except (ValueError, MemoryError):
            return fail(ERROR_NOT_ENOUGH_MEMORY)
        return address

    def store(pointer, capacity, payload, *, include_nul, source=None, unit=2):
        if type(capacity) is not int:
            return fail(ERROR_INVALID_PARAMETER)
        # Win64 DWORD size is the low half of the ABI argument slot.
        capacity &= 0xffffffff
        required = len(payload) // unit
        if capacity < required:
            return required
        if type(pointer) is not int or pointer <= 0:
            return fail(ERROR_INVALID_PARAMETER)
        if source is not None:
            address, length = source
            if pointer < address + length and address < pointer + len(payload):
                return fail(ERROR_INVALID_PARAMETER)
        try:
            memory.check_write(pointer, len(payload))
            memory.write(pointer, payload)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        result = required if include_nul else required - 1
        if result == 0 and set_last_error is not None:
            # Empty values are distinct from a missing variable.
            set_last_error(0)
        return result

    def get_variable(name_pointer, output, capacity, *_args, ansi=False):
        reader = _read_ascii if ansi else _read_wide
        try:
            name, _ = reader(memory, name_pointer)
        except (MemoryFault, ValueError):
            return fail(ERROR_INVALID_PARAMETER)
        if not name or "=" in name:
            return fail(ERROR_INVALID_PARAMETER)
        key = name.casefold()
        if key not in values:
            return fail(ERROR_ENVVAR_NOT_FOUND)
        payload = values[key] + bytes(2)
        if ansi:
            try:
                payload = payload.decode("utf-16-le").encode("ascii")
            except UnicodeEncodeError:
                return fail(ERROR_NO_UNICODE_TRANSLATION)
        return store(output, capacity, payload, include_nul=False, unit=1 if ansi else 2)

    def get_temp_path(capacity=0, output=0, *_args, ansi=False):
        if not u64(capacity):
            return fail(ERROR_INVALID_PARAMETER)
        # Observe the current explicit environment, not its old creation
        # snapshot or the host process. Empty entries supply no path.
        path = next((values[key].decode("utf-16-le")
                     for key in ("tmp", "temp", "userprofile") if values.get(key)),
                    SYSTEM_DIRECTORY_PATHS["GetWindowsDirectory"])
        # This subset accepts already absolute, ordinary C: drive paths;
        # no host lookup, current-directory guess, device alias, traversal
        # or percent expansion. Keep the chosen spelling, add one slash.
        path = path.replace("/", "\\")
        if path[:3].casefold() != "c:\\":
            return fail(ERROR_INVALID_PARAMETER)
        tail = path[3:].rstrip("\\")
        if tail and any(not part or part in (".", "..") or part.endswith((".", " "))
                        or any(c in '<>:"|*?' or ord(c) < 32 for c in part)
                        for part in tail.split("\\")):
            return fail(ERROR_INVALID_PARAMETER)
        path = path[:3] + (tail + "\\" if tail else "")
        wide = path.encode("utf-16-le") + bytes(2)
        if len(wide) > 2 * MAX_TEMP_PATH_UNITS:
            return fail(ERROR_INVALID_PARAMETER)
        if ansi:
            try:
                payload = path.encode("ascii") + bytes(1)
            except UnicodeEncodeError:
                return fail(ERROR_NO_UNICODE_TRANSLATION)
        else:
            payload = wide
        return store(output, capacity, payload, include_nul=False, unit=1 if ansi else 2)

    def expand_variables(source, output, capacity, *_args, ansi=False):
        reader = _read_ascii if ansi else _read_wide
        try:
            text, size = reader(memory, source)
            payload = _expand(text, values)
        except (MemoryFault, ValueError):
            return fail(ERROR_INVALID_PARAMETER)
        except OverflowError:
            return fail(ERROR_NOT_ENOUGH_MEMORY)
        if ansi:
            try:
                payload = payload.decode("utf-16-le").encode("ascii")
            except UnicodeEncodeError:
                return fail(ERROR_NO_UNICODE_TRANSLATION)
        return store(output, capacity, payload, include_nul=True, source=(source, size),
                     unit=1 if ansi else 2)

    def get_strings(*_args, ansi=False):
        # Both encodings share the same bounded ownership budget. Project
        # the full immutable current snapshot before allocating any slot.
        payload = block
        if ansi:
            try:
                payload = block.decode("utf-16-le").encode("ascii")
            except UnicodeEncodeError:
                return fail(ERROR_NO_UNICODE_TRANSLATION)
        # Distinct bounded slots; only the exact byte extent is mapped.
        for slot in range(MAX_ENVIRONMENT_COPIES):
            address = ENVIRONMENT_COPY_BASE + slot * MAX_ENVIRONMENT_BYTES
            if address in copies:
                continue
            if any(start < address + len(payload) and address < stop
                   for start, stop in memory.mapped_ranges()):
                continue
            try:
                token = memory.map(address, len(payload), "r", payload)
            except MemoryError:
                return fail(ERROR_NOT_ENOUGH_MEMORY)
            copies[address] = (len(payload), token, ansi)
            return address
        return fail(ERROR_NOT_ENOUGH_MEMORY)

    def free_strings(address=0, *_args, ansi=False):
        if type(address) is not int or address not in copies:
            return fail(ERROR_INVALID_PARAMETER)
        try:
            size, token, owned_ansi = copies[address]
            if owned_ansi != ansi:
                return fail(ERROR_INVALID_PARAMETER)
            memory.unmap(address, size, token=token)
        except ValueError:
            # Never free an unrelated replacement at the same address.
            return fail(ERROR_INVALID_PARAMETER)
        del copies[address]
        return 1

    def set_variable(name_pointer, value_pointer, *_args, ansi=False):
        reader = _read_ascii if ansi else _read_wide
        try:
            name, _ = reader(memory, name_pointer)
            if not name or "=" in name or type(value_pointer) is not int:
                return fail(ERROR_INVALID_PARAMETER)
            value = None if value_pointer == 0 else reader(memory, value_pointer)[0]
        except (MemoryFault, ValueError):
            return fail(ERROR_INVALID_PARAMETER)
        # Preserve the first spelling of a case-insensitive name. A null
        # value deletes it; a non-null empty string stores an empty value.
        key = name.casefold()
        original = next((name for name in environment if name.casefold() == key), name)
        updated = dict(environment)
        if value is None:
            updated.pop(original, None)
        else:
            updated[original] = value
        return publish_environment(updated)

    def set_environment_strings(pointer=0, *_args):
        try:
            updated = _read_environment_block(memory, pointer)
        except (MemoryFault, ValueError):
            return fail(ERROR_INVALID_PARAMETER)
        except OverflowError:
            return fail(ERROR_NOT_ENOUGH_MEMORY)
        return publish_environment(updated)

    def publish_environment(updated):
        nonlocal environment, values, block, current_address, current_token
        # Both mutation forms use the same checked ProcessParameters
        # binding, read-only alternating mappings and ownership rollback.
        try:
            if (environment_pointer is None
                    or int.from_bytes(memory.read(environment_pointer, 8), "little") != current_address):
                return fail(ERROR_INVALID_PARAMETER)
            memory.check_write(environment_pointer, 8)
        except (MemoryFault, ValueError):
            return fail(ERROR_INVALID_PARAMETER)
        if updated == environment:
            return 1
        try:
            new_block = encode_environment_block(updated)
            new_values = {name.casefold(): value.encode("utf-16-le") for name, value in updated.items()}
        except ValueError:
            # Inputs have already been validated; the entry/byte budget failed.
            return fail(ERROR_NOT_ENOUGH_MEMORY)
        # Allocate the new exact block before releasing the previous one.
        # The initial block shares the permanent command-line mapping.
        for slot in range(2):
            address = ENVIRONMENT_CURRENT_BASE + slot * MAX_ENVIRONMENT_BYTES
            if address == current_address or any(start < address + len(new_block) and address < stop
                                                for start, stop in memory.mapped_ranges()):
                continue
            try:
                token = memory.map(address, len(new_block), "r", new_block)
            except MemoryError:
                return fail(ERROR_NOT_ENOUGH_MEMORY)
            break
        else:
            return fail(ERROR_NOT_ENOUGH_MEMORY)
        # No guest instruction can run between the checked publication and
        # ownership-checked release. Restore the pointer on an invalid release.
        memory.write(environment_pointer, address.to_bytes(8, "little"))
        if current_token is not None:
            try:
                memory.unmap(current_address, len(block), token=current_token)
            except ValueError:
                memory.write(environment_pointer, current_address.to_bytes(8, "little"))
                memory.unmap(address, len(new_block), token=token)
                return fail(ERROR_INVALID_PARAMETER)
        current_address, current_token = address, token
        environment = updated
        values = new_values
        block = new_block
        return 1

    services = {("kernel32.dll", symbol): callback for symbol, callback in zip(
        ENVIRONMENT_SYMBOLS, (get_command_line, get_variable, expand_variables,
                              get_strings, free_strings, set_variable, get_startup_info,
                              get_startup_info, get_standard_handle, set_standard_handle,
                              set_standard_handle_ex,
                              lambda *args: get_variable(*args, ansi=True),
                              lambda *args: expand_variables(*args, ansi=True),
                              lambda *args: set_variable(*args, ansi=True),
                              lambda *args: get_strings(*args, ansi=True),
                              lambda *args: free_strings(*args, ansi=True),
                              get_command_line_a, set_environment_strings, get_temp_path,
                              lambda *args: get_temp_path(*args, ansi=True)))}
    services.update(text_services(memory, set_last_error=set_last_error))
    return services


def environment_service_placeholders():
    return {("kernel32.dll", symbol): (lambda *_args: 0) for symbol in ENVIRONMENT_SYMBOLS + TEXT_SYMBOLS}
