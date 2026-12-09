"""Parse and validate the AMD64 PE TLS directory.

Xpider does not create real threads, but a controlled fixture can still use
thread-local storage: the runner copies the module's TLS template into a
synthetic per-thread block, publishes it through the TEB and writes the module
TLS index. TLS callbacks are parsed and reported but never invoked.

All reads are bounded by the file-backed span of the containing section.
"""

import struct
from dataclasses import dataclass

from pe_loader import PEFormatError, PEImage


TLS_DIRECTORY_INDEX = 9
TLS_DIRECTORY_SIZE = 40
MAX_TLS_CALLBACKS = 64
MAX_TLS_SIZE = 1 << 20


@dataclass(frozen=True)
class TLSDirectory:
    """A validated IMAGE_TLS_DIRECTORY64 with its callback list."""

    start_address: int
    end_address: int
    index_address: int
    callbacks_address: int
    size_of_zero_fill: int
    characteristics: int
    callbacks: tuple[int, ...]

    @property
    def template_size(self) -> int:
        return self.end_address - self.start_address


def tls_directory(image: PEImage) -> tuple[int, int]:
    """Return the TLS directory ``(rva, size)``, or ``(0, 0)``."""
    if len(image.data_directories) <= TLS_DIRECTORY_INDEX:
        return 0, 0
    rva, size = image.data_directories[TLS_DIRECTORY_INDEX]
    return (rva, size) if rva or size else (0, 0)


def _section_for(image: PEImage, rva: int):
    for section in image.sections:
        if section.virtual_address <= rva < section.virtual_address + section.mapped_size:
            return section
    return None


def _check_image_address(image: PEImage, address: int, label: str):
    rva = address - image.image_base
    if not 0 <= rva < image.size_of_image:
        raise PEFormatError(f"{label}: address {address:#x} is outside the image")
    return rva


def _check_writable(image: PEImage, address: int, label: str) -> int:
    rva = _check_image_address(image, address, label)
    section = _section_for(image, rva)
    if section is None or not section.characteristics & 0x80000000:
        raise PEFormatError(f"{label}: address {address:#x} is not in a writable section")
    return rva


def _read_callbacks(image: PEImage, address: int) -> tuple[int, ...]:
    if not address:
        return ()
    rva = _check_image_address(image, address, "TLS callbacks")
    callbacks = []
    while True:
        if len(callbacks) >= MAX_TLS_CALLBACKS:
            raise PEFormatError("TLS callback array is unterminated or too long")
        raw = bytes(image.read_rva(rva + len(callbacks) * 8, 8))
        callback, = struct.unpack("<Q", raw)
        if not callback:
            return tuple(callbacks)
        callback_rva = _check_image_address(image, callback, "TLS callback")
        section = _section_for(image, callback_rva)
        if section is None or not section.executable:
            raise PEFormatError(
                f"TLS callback {callback:#x} does not point into code")
        callbacks.append(callback)


def parse_tls(image: PEImage) -> TLSDirectory | None:
    """Parse and validate the TLS directory, or return None when absent."""
    rva, size = tls_directory(image)
    if not size:
        if rva:
            raise PEFormatError("TLS directory has an RVA but no size")
        return None
    if size < TLS_DIRECTORY_SIZE:
        raise PEFormatError("TLS directory is truncated")
    if rva + TLS_DIRECTORY_SIZE > image.size_of_image:
        raise PEFormatError("TLS directory extends beyond the image")
    raw = bytes(image.read_rva(rva, TLS_DIRECTORY_SIZE))
    (start, end, index, callbacks_address, zero_fill,
     characteristics) = struct.unpack("<QQQQII", raw)

    start_rva = _check_image_address(image, start, "TLS template")
    end_rva = _check_image_address(image, end, "TLS template")
    if end_rva < start_rva:
        raise PEFormatError("TLS template range is inverted")
    if end_rva - start_rva > MAX_TLS_SIZE:
        raise PEFormatError("TLS template exceeds the size limit")
    if end_rva - start_rva:
        image.read_rva(start_rva, end_rva - start_rva)

    _check_writable(image, index, "TLS index")
    callbacks = _read_callbacks(image, callbacks_address)
    return TLSDirectory(start, end, index, callbacks_address, zero_fill,
                        characteristics, callbacks)


def describe_tls(image: PEImage) -> str:
    """Return a one-line summary of the validated TLS metadata."""
    directory = parse_tls(image)
    if directory is None:
        return "no TLS directory"
    parts = [f"{directory.template_size}-byte template"]
    if directory.size_of_zero_fill:
        parts.append(f"{directory.size_of_zero_fill} bytes of zero fill")
    parts.append(f"{len(directory.callbacks)} callback"
                 f"{'s' if len(directory.callbacks) != 1 else ''}")
    return ", ".join(parts)
