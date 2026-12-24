"""Synthetic startup data for controlled guest tests.

These buffers do not describe a Windows PEB, process parameters or Xbox ABI.
Callers explicitly choose their contents and where to map them; the host
process environment and command line are never inspected.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from .memory import Memory


MAX_COMMAND_LINE_BYTES = 64 * 1024
MAX_ENVIRONMENT_BYTES = 64 * 1024
MAX_ENVIRONMENT_ENTRIES = 4096


@dataclass(frozen=True)
class StartupData:
    """Addresses and byte sizes, including UTF-16LE terminators."""

    command_line_address: int
    command_line_size: int
    environment_address: int
    environment_size: int


def encode_utf16(text: str, label: str,
                 limit: int = MAX_COMMAND_LINE_BYTES - 2) -> bytes:
    """Encode text as UTF-16LE, rejecting NULs, bad types and oversized input.

    A code point uses at least two bytes, so the length is checked before
    encoding to keep a hostile caller from forcing an unbounded copy.
    """
    if not isinstance(text, str):
        raise TypeError(f"{label} must be a string")
    if "\0" in text:
        raise ValueError(f"{label} cannot contain NUL")
    if len(text) > limit // 2:
        raise ValueError(f"{label} exceeds size limit")
    try:
        encoded = text.encode("utf-16-le")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{label} is not valid Unicode") from exc
    if len(encoded) > limit:
        raise ValueError(f"{label} exceeds size limit")
    return encoded


def encode_environment_block(environment: Mapping[str, str] | None) -> bytes:
    """Encode a bounded, key-sorted environment with a double NUL terminator."""
    if environment is not None and not isinstance(environment, Mapping):
        raise TypeError("environment must be a mapping of strings to strings")

    entries = []
    size = 2  # Additional terminating NUL after the individual entries.
    for key, value in (() if environment is None else environment.items()):
        if len(entries) >= MAX_ENVIRONMENT_ENTRIES:
            raise ValueError("too many environment entries")
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("environment keys and values must be strings")
        if not key or "=" in key:
            raise ValueError("environment names must be nonempty and cannot contain '='")
        key_data = encode_utf16(key, "environment name", MAX_ENVIRONMENT_BYTES)
        value_data = encode_utf16(value, "environment value", MAX_ENVIRONMENT_BYTES)
        encoded = key_data + b"=\0" + value_data + b"\0\0"
        size += len(encoded)
        if size > MAX_ENVIRONMENT_BYTES:
            raise ValueError("environment exceeds size limit")
        entries.append((key, encoded))
    entries.sort(key=lambda item: item[0])
    # An empty environment consists of two NUL code units too.
    return b"".join(encoded for _, encoded in entries) + (b"\0\0" if entries else b"\0\0\0\0")


def map_startup_data(memory: Memory, address: int, command_line: str = "",
                     environment: Mapping[str, str] | None = None, *,
                     max_payload_bytes: int | None = None) -> StartupData:
    """Map explicit, read-only UTF-16LE buffers and return guest addresses.

    The command line is NUL-terminated. The environment is a deterministic,
    key-sorted sequence of ``key=value`` strings with a double NUL terminator.
    Environment names are nonempty and cannot contain ``=``. Neither this
    format nor these addresses are installed in CPU registers or claim to be
    an operating-system process structure. Validation finishes before mapping.
    """
    if not isinstance(address, int) or isinstance(address, bool) or address < 0 or address % 2:
        raise ValueError("startup data address must be a nonnegative, two-byte aligned integer")
    command = encode_utf16(command_line, "command line") + bytes(2)
    env = encode_environment_block(environment)
    payload = command + env
    if max_payload_bytes is not None and len(payload) > max_payload_bytes:
        raise ValueError("startup data exceeds reserved process strings size")
    if address + len(payload) > 1 << 64:
        raise ValueError("startup data exceeds 64-bit address space")
    memory.map(address, len(payload), permissions="r", data=payload)
    return StartupData(address, len(command), address + len(command), len(env))
