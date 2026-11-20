"""Small, defensive PE32+ AMD64 image reader.

This module maps the raw bytes of a standard PE image at its preferred base.
It can parse imports but is not an operating-system loader: it does not resolve
imports or handle relocations, TLS, exceptions, signatures or platform formats.
Never treat successful parsing as evidence that a program can be executed.
"""

from dataclasses import dataclass
import struct


class PEFormatError(ValueError):
    """The input is malformed, unsupported, or exceeds the resource limit."""


MAX_IMAGE_SIZE = 256 * 1024 * 1024
MAX_SECTIONS = 96
MAX_IMPORT_MODULES = 4096
MAX_IMPORT_SYMBOLS = 65536
MAX_IMPORT_NAME = 1024


@dataclass(frozen=True)
class ImportSymbol:
    name: str | None
    ordinal: int | None
    iat_rva: int


@dataclass(frozen=True)
class ImportModule:
    name: str
    symbols: tuple[ImportSymbol, ...]


@dataclass(frozen=True)
class Section:
    name: str
    virtual_address: int
    virtual_size: int
    raw_offset: int
    raw_size: int
    characteristics: int

    @property
    def mapped_size(self):
        return max(self.virtual_size, self.raw_size)

    @property
    def executable(self):
        return bool(self.characteristics & 0x20000000)


@dataclass(frozen=True)
class PEImage:
    image_base: int
    entry_point_rva: int
    size_of_image: int
    size_of_headers: int
    sections: tuple[Section, ...]
    data_directories: tuple[tuple[int, int], ...]
    _source: bytes

    @property
    def entry_point(self):
        return self.image_base + self.entry_point_rva

    def header_data(self):
        """Return the file-backed portion of the PE headers."""
        return self._source[:self.size_of_headers]

    def section_data(self, section):
        """Return a section's raw bytes; the mapped tail is implicitly zero."""
        if section not in self.sections:
            raise ValueError("section does not belong to this image")
        return self._source[section.raw_offset:section.raw_offset + section.raw_size]

    def _file_span(self, rva):
        """Return the contiguous file-backed bytes beginning at an RVA."""
        if 0 <= rva < self.size_of_headers:
            return memoryview(self._source)[rva:self.size_of_headers]
        for section in self.sections:
            offset = rva - section.virtual_address
            if 0 <= offset < section.raw_size:
                start = section.raw_offset + offset
                return memoryview(self._source)[start:section.raw_offset + section.raw_size]
        raise PEFormatError(f"RVA {rva:#x} is not file-backed")

    def _read_rva(self, rva, size):
        span = self._file_span(rva)
        if size > len(span):
            raise PEFormatError(f"truncated file-backed data at RVA {rva:#x}")
        return span[:size]

    def _import_name(self, rva):
        span = self._file_span(rva)
        raw = bytes(span[:MAX_IMPORT_NAME + 1])
        end = raw.find(b"\0")
        if end < 0:
            raise PEFormatError("unterminated or oversized import name")
        if end == 0:
            raise PEFormatError("empty import name")
        try:
            return raw[:end].decode("ascii")
        except UnicodeDecodeError as exc:
            raise PEFormatError("non-ASCII import name") from exc

    def imports(self):
        """Parse bounded PE32+ import descriptors and their lookup tables.

        Each IAT slot is reported as an RVA. Imports are not resolved or
        written to memory. Only file-backed structures are accepted. When an
        IAT directory is present, every entry and terminator must be within it.
        """
        iat_range = None
        if len(self.data_directories) > 12:
            iat_start, iat_size = self.data_directories[12]
            if iat_start or iat_size:
                if not iat_start or not iat_size or iat_start + iat_size > self.size_of_image:
                    raise PEFormatError("invalid IAT directory range")
                self._read_rva(iat_start, iat_size)
                iat_range = (iat_start, iat_start + iat_size)
        if len(self.data_directories) <= 1:
            if iat_range:
                raise PEFormatError("IAT directory without import directory")
            return ()
        rva, size = self.data_directories[1]
        if not rva and not size:
            if iat_range:
                raise PEFormatError("IAT directory without import directory")
            return ()
        if not rva or size < 20 or rva + size > self.size_of_image:
            raise PEFormatError("invalid import directory range")

        modules = []
        total_symbols = 0
        offset = 0
        while offset + 20 <= size:
            fields = struct.unpack("<IIIII", self._read_rva(rva + offset, 20))
            offset += 20
            if not any(fields):
                return tuple(modules)
            if len(modules) >= MAX_IMPORT_MODULES:
                raise PEFormatError("too many import modules")
            lookup_rva, _, _, name_rva, iat_rva = fields
            if not name_rva or not iat_rva:
                raise PEFormatError("invalid import descriptor")
            name = self._import_name(name_rva)
            lookup_rva = lookup_rva or iat_rva
            symbols = []
            index = 0
            while True:
                # Require both lookup and IAT entries, including the null
                # terminator, to be present in the file-backed image.
                thunk, = struct.unpack("<Q", self._read_rva(lookup_rva + index * 8, 8))
                slot_rva = iat_rva + index * 8
                if iat_range and not (iat_range[0] <= slot_rva and slot_rva + 8 <= iat_range[1]):
                    raise PEFormatError("import IAT entry lies outside IAT directory")
                self._read_rva(slot_rva, 8)
                if not thunk:
                    break
                total_symbols += 1
                if total_symbols > MAX_IMPORT_SYMBOLS:
                    raise PEFormatError("too many import symbols")
                if thunk & (1 << 63):
                    if thunk & 0x7FFFFFFFFFFF0000:
                        raise PEFormatError("invalid import ordinal")
                    symbol = ImportSymbol(None, thunk & 0xffff, iat_rva + index * 8)
                else:
                    if thunk > 0xffffffff or not thunk:
                        raise PEFormatError("invalid import name RVA")
                    self._read_rva(thunk, 2)  # Hint.
                    symbol = ImportSymbol(self._import_name(thunk + 2), None, iat_rva + index * 8)
                symbols.append(symbol)
                index += 1
            modules.append(ImportModule(name, tuple(symbols)))
        raise PEFormatError("unterminated import directory")

    def map_image(self):
        """Return an independent, zero-filled bytearray at the preferred base.

        Offsets in the returned array are RVAs. No fixups are applied.
        """
        result = bytearray(self.size_of_image)
        result[:self.size_of_headers] = self._source[:self.size_of_headers]
        for section in self.sections:
            if section.raw_size:
                start = section.virtual_address
                result[start:start + section.raw_size] = self._source[
                    section.raw_offset:section.raw_offset + section.raw_size
                ]
        return result


def parse_pe(data):
    """Parse bytes containing a PE32+ executable for AMD64.

    Bounds and section layout are checked before any image allocation. Raises
    PEFormatError for invalid or unsupported inputs. The preferred image base
    is retained, and the returned image is not relocated or linked.
    """
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("data must be bytes-like")
    data = bytes(data)

    def need(offset, size, label):
        if offset < 0 or size < 0 or offset > len(data) or size > len(data) - offset:
            raise PEFormatError(f"truncated {label}")

    def unpack(fmt, offset, label):
        need(offset, struct.calcsize(fmt), label)
        return struct.unpack_from(fmt, data, offset)

    need(0, 64, "DOS header")
    if data[:2] != b"MZ":
        raise PEFormatError("missing DOS signature")
    pe_offset, = unpack("<I", 0x3c, "PE offset")
    need(pe_offset, 24, "PE header")
    if data[pe_offset:pe_offset + 4] != b"PE\0\0":
        raise PEFormatError("missing PE signature")
    machine, section_count, _, _, _, optional_size, _ = unpack(
        "<HHIIIHH", pe_offset + 4, "COFF header"
    )
    if machine != 0x8664:
        raise PEFormatError("only AMD64 images are supported")
    if not 1 <= section_count <= MAX_SECTIONS:
        raise PEFormatError("invalid section count")
    opt = pe_offset + 24
    need(opt, optional_size, "optional header")
    if optional_size < 112:
        raise PEFormatError("PE32+ optional header is too short")
    magic, = unpack("<H", opt, "optional header magic")
    if magic != 0x20b:
        raise PEFormatError("only PE32+ images are supported")
    entry_rva, = unpack("<I", opt + 16, "entry point")
    image_base, = unpack("<Q", opt + 24, "image base")
    size_image, size_headers = unpack("<II", opt + 56, "image and header sizes")
    if not 0 < size_image <= MAX_IMAGE_SIZE:
        raise PEFormatError("image size exceeds limit or is zero")
    if not 0 < size_headers <= min(size_image, len(data)):
        raise PEFormatError("invalid header size")
    if image_base + size_image > (1 << 64):
        raise PEFormatError("image address exceeds 64-bit space")
    if entry_rva >= size_image and entry_rva != 0:
        raise PEFormatError("entry point outside image")
    directory_count, = unpack("<I", opt + 108, "directory count")
    available_directories = (optional_size - 112) // 8
    if directory_count > available_directories:
        raise PEFormatError("data directory table exceeds optional header")
    directories = tuple(unpack("<II", opt + 112 + i * 8, "data directory")
                        for i in range(directory_count))
    table = opt + optional_size
    need(table, section_count * 40, "section table")
    if table + section_count * 40 > size_headers:
        raise PEFormatError("section table extends beyond headers")
    sections = []
    for i in range(section_count):
        offset = table + i * 40
        name_bytes = data[offset:offset + 8].split(b"\0", 1)[0]
        name = name_bytes.decode("ascii", errors="replace")
        virtual_size, rva, raw_size, raw_offset = unpack("<IIII", offset + 8, "section")
        characteristics, = unpack("<I", offset + 36, "section characteristics")
        section = Section(name, rva, virtual_size, raw_offset, raw_size, characteristics)
        if section.mapped_size:
            if rva < size_headers or rva >= size_image or section.mapped_size > size_image - rva:
                raise PEFormatError("section lies outside image or overlaps headers")
            for previous in sections:
                if previous.mapped_size and rva < previous.virtual_address + previous.mapped_size and previous.virtual_address < rva + section.mapped_size:
                    raise PEFormatError("overlapping sections")
        if raw_size:
            need(raw_offset, raw_size, "section raw data")
            if raw_offset < size_headers:
                raise PEFormatError("section raw data overlaps headers")
            for previous in sections:
                if (previous.raw_size
                        and raw_offset < previous.raw_offset + previous.raw_size
                        and previous.raw_offset < raw_offset + raw_size):
                    raise PEFormatError("overlapping section raw data")
        sections.append(section)
    return PEImage(image_base, entry_rva, size_image, size_headers,
                   tuple(sections), directories, data)
