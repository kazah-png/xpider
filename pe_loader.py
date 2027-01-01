"""Small, defensive PE32+ AMD64 image reader.

This module maps standard PE images and can apply bounded AMD64 relocations.
It can parse imports, exports, resource and debug-directory metadata but is not an operating-system loader: it does
not resolve imports or handle TLS, exceptions, signatures or platform formats.
Never treat successful parsing as evidence that a program can be executed.
"""

from bisect import bisect_right
from dataclasses import dataclass
import struct


class PEFormatError(ValueError):
    """The input is malformed, unsupported, or exceeds the resource limit."""


MAX_IMAGE_SIZE = 256 * 1024 * 1024
MAX_SECTIONS = 96
MAX_IMPORT_MODULES = 4096
MAX_IMPORT_SYMBOLS = 65536
MAX_IMPORT_NAME = 1024
MAX_RELOCATIONS = 1_000_000
MAX_EXPORTS = 65536
MAX_EXPORT_NAME = 1024
MAX_RESOURCE_DIRECTORY_SIZE = 16 * 1024 * 1024
MAX_RESOURCE_ENTRIES = 4096
MAX_RESOURCE_NAME_UNITS = 1024
MAX_DEBUG_ENTRIES = 1024
DEBUG_DIRECTORY_RECORD = struct.Struct("<IIHHIIII")
IMAGE_FILE_RELOCS_STRIPPED = 0x0001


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
class ExportSymbol:
    name: str | None
    ordinal: int
    rva: int
    forwarder: str | None = None


@dataclass(frozen=True)
class ExportTable:
    module: str | None
    symbols: tuple[ExportSymbol, ...]


@dataclass(frozen=True)
class ResourceEntry:
    type: int | str
    name: int | str
    language: int
    rva: int
    size: int
    codepage: int
    descriptor_rva: int


@dataclass(frozen=True)
class DebugEntry:
    timestamp: int
    major_version: int
    minor_version: int
    type: int
    size: int
    rva: int
    file_offset: int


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
    characteristics: int
    _source: bytes

    @property
    def entry_point(self):
        return self.image_base + self.entry_point_rva

    @property
    def relocations_stripped(self):
        """Whether the COFF header requires loading at the preferred base."""
        return bool(self.characteristics & IMAGE_FILE_RELOCS_STRIPPED)

    def header_data(self):
        """Return the file-backed portion of the PE headers."""
        return self._source[:self.size_of_headers]

    def section_data(self, section):
        """Return a section's raw bytes; the mapped tail is implicitly zero."""
        if section not in self.sections:
            raise ValueError("section does not belong to this image")
        return self._source[section.raw_offset:section.raw_offset + section.raw_size]

    def _file_span_bounds(self, rva):
        """Return the file bounds of the contiguous backing at an RVA."""
        if 0 <= rva < self.size_of_headers:
            return rva, self.size_of_headers
        for section in self.sections:
            offset = rva - section.virtual_address
            if 0 <= offset < section.raw_size:
                return section.raw_offset + offset, section.raw_offset + section.raw_size
        raise PEFormatError(f"RVA {rva:#x} is not file-backed")

    def _file_span(self, rva):
        """Return the contiguous file-backed bytes beginning at an RVA."""
        start, end = self._file_span_bounds(rva)
        return memoryview(self._source)[start:end]

    def _read_rva(self, rva, size):
        span = self._file_span(rva)
        if size > len(span):
            raise PEFormatError(f"truncated file-backed data at RVA {rva:#x}")
        return span[:size]

    def read_rva(self, rva, size):
        """Return file-backed bytes at an RVA, bounded by its section."""
        return self._read_rva(rva, size)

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

    def _name_at(self, rva, what):
        """Read a NUL-terminated ASCII string out of file-backed data."""
        span = self._file_span(rva)
        raw = bytes(span[:MAX_EXPORT_NAME + 1])
        end = raw.find(b"\0")
        if end < 0:
            raise PEFormatError(f"unterminated or oversized {what}")
        if end == 0:
            raise PEFormatError(f"empty {what}")
        try:
            return raw[:end].decode("ascii")
        except UnicodeDecodeError as exc:
            raise PEFormatError(f"non-ASCII {what}") from exc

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
        iat_slots = []
        offset = 0
        while offset + 20 <= size:
            fields = struct.unpack("<IIIII", self._read_rva(rva + offset, 20))
            offset += 20
            if not any(fields):
                # Every table includes a null terminator. If it overlaps a
                # different table's entry, resolving imports would overwrite
                # that terminator and silently corrupt the table layout.
                ordered_slots = sorted(iat_slots)
                if any(b < a + 8 for a, b in zip(ordered_slots, ordered_slots[1:])):
                    raise PEFormatError("overlapping import IAT entries or terminators")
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
                iat_entry = self._read_rva(slot_rva, 8)
                iat_slots.append(slot_rva)
                if not thunk:
                    # The IAT has the same shape as the lookup table; binding
                    # can replace symbol entries but not the null terminator.
                    if any(iat_entry):
                        raise PEFormatError("nonzero import IAT terminator")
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

    def exports(self):
        """Parse the export directory: module name, symbols and forwarders.

        Export names must be sorted (as every linker emits them), ordinals must
        address an entry of the address table and an entry whose RVA falls
        inside the export directory itself is reported as a forwarder string.
        """
        if not self.data_directories:
            return ExportTable(None, ())
        rva, size = self.data_directories[0]
        if not rva and not size:
            return ExportTable(None, ())
        if not rva or size < 40 or rva + size > self.size_of_image:
            raise PEFormatError("invalid export directory range")
        (header) = struct.unpack("<IIHHIIIIIII", self._read_rva(rva, 40))
        (_characteristics, _timestamp, _major, _minor, module_rva, ordinal_base,
         addresses_count, names_count, addresses_rva, names_rva,
         ordinals_rva) = header
        if addresses_count > MAX_EXPORTS or names_count > MAX_EXPORTS:
            raise PEFormatError("too many exports")
        if names_count > addresses_count:
            raise PEFormatError("more export names than export addresses")
        if addresses_count and ordinal_base + addresses_count - 1 > 0xffffffff:
            raise PEFormatError("export ordinal base overflows")
        if addresses_count and not addresses_rva:
            raise PEFormatError("export address table missing")
        if names_count and (not names_rva or not ordinals_rva):
            raise PEFormatError("export name table missing")
        addresses = (struct.unpack(f"<{addresses_count}I",
                                   self._read_rva(addresses_rva, addresses_count * 4))
                     if addresses_count else ())
        named = {}
        if names_count:
            name_rvas = struct.unpack(f"<{names_count}I",
                                      self._read_rva(names_rva, names_count * 4))
            ordinals = struct.unpack(f"<{names_count}H",
                                     self._read_rva(ordinals_rva, names_count * 2))
            previous = None
            for symbol_rva, index in zip(name_rvas, ordinals):
                if index >= addresses_count:
                    raise PEFormatError("export ordinal out of range")
                name = self._name_at(symbol_rva, "export name")
                # The name pointer table is lexically ordered by the
                # referenced ASCII strings, not by their storage RVAs.
                if previous is not None and name <= previous:
                    raise PEFormatError("export names are not strictly sorted")
                previous = name
                if index in named:
                    raise PEFormatError("duplicate export ordinal")
                named[index] = name
        module = self._name_at(module_rva, "export module name") if module_rva else None
        symbols = []
        for index, address in enumerate(addresses):
            if not address:
                continue
            if address >= self.size_of_image:
                raise PEFormatError("export address outside the image")
            forwarder = None
            if rva <= address < rva + size:
                forwarder = self._name_at(address, "export forwarder")
            symbols.append(ExportSymbol(named.get(index), ordinal_base + index,
                                        address, forwarder))
        return ExportTable(module, tuple(symbols))

    def resources(self):
        """Describe a bounded three-level PE resource tree without extracting data.

        Accept ordinary numeric IDs and UTF-16 names at type/name levels,
        numeric language IDs, and file-backed leaf spans. All tree offsets
        are relative to the resource directory, not the image base.
        """
        if len(self.data_directories) <= 2:
            return ()
        rva, size = self.data_directories[2]
        if not rva and not size:
            return ()
        if (not rva or not 16 <= size <= MAX_RESOURCE_DIRECTORY_SIZE
                or rva + size > self.size_of_image):
            raise PEFormatError("invalid resource directory range")
        data = self._read_rva(rva, size)
        entries, spans, seen, names = [], [], set(), {}
        remaining = MAX_RESOURCE_ENTRIES

        def bounded(offset, length, alignment):
            if offset % alignment or offset + length > size:
                raise PEFormatError("resource metadata outside directory or misaligned")
            return data[offset:offset+length]

        def mark(offset, length, alignment):
            view = bounded(offset, length, alignment)
            spans.append((offset, offset+length))
            return view

        def read_name(offset):
            if offset not in names:
                length, = struct.unpack("<H", bounded(offset, 2, 2))
                if not 1 <= length <= MAX_RESOURCE_NAME_UNITS:
                    raise PEFormatError("invalid resource name length")
                raw = mark(offset, 2 + 2*length, 2)[2:]
                try:
                    text = bytes(raw).decode("utf-16-le")
                except UnicodeDecodeError as exc:
                    raise PEFormatError("invalid resource name encoding") from exc
                if "\0" in text:
                    raise PEFormatError("NUL in resource name")
                names[offset] = (text, struct.unpack(f"<{length}H", raw))
            return names[offset]

        def walk(offset, path):
            nonlocal remaining
            if offset in seen:
                raise PEFormatError("repeated or cyclic resource directory")
            seen.add(offset)
            flags, _, _, _, named, numeric = struct.unpack(
                "<IIHHHH", bounded(offset, 16, 4))
            if flags or (len(path) == 2 and named):
                raise PEFormatError("unsupported resource directory flags or language names")
            count = named + numeric
            if count > remaining:
                raise PEFormatError("too many resource entries")
            remaining -= count
            rows = mark(offset, 16+8*count, 4)[16:]
            previous = None
            for index in range(count):
                key, target = struct.unpack_from("<II", rows, 8*index)
                if bool(key & 0x80000000) != (index < named):
                    raise PEFormatError("resource name/ID entry order mismatch")
                if index == named:
                    previous = None
                if index < named:
                    identity, ordering = read_name(key & 0x7fffffff)
                else:
                    if key > 0xffff:
                        raise PEFormatError("resource numeric ID exceeds WORD")
                    identity = ordering = key
                if previous is not None and ordering <= previous:
                    raise PEFormatError("duplicate or unsorted resource identifiers")
                previous = ordering
                child_path = (*path, identity)
                directory = bool(target & 0x80000000)
                if directory != (len(child_path) < 3):
                    raise PEFormatError("resource tree must have exactly three levels")
                target &= 0x7fffffff
                if directory:
                    walk(target, child_path)
                else:
                    address, length, codepage, reserved = struct.unpack(
                        "<IIII", mark(target, 16, 4))
                    if reserved or not address or address+length > self.size_of_image:
                        raise PEFormatError("invalid resource data span")
                    self._read_rva(address, length)
                    entries.append(ResourceEntry(*child_path, address, length, codepage, rva+target))

        walk(0, ())
        spans.sort()
        if any(end > next_start for (_, end), (next_start, _) in zip(spans, spans[1:])):
            raise PEFormatError("overlapping resource metadata")
        starts = [start+rva for start, _ in spans]
        ends = [end+rva for _, end in spans]
        for entry in entries:
            if entry.size:
                candidate = bisect_right(ends, entry.rva)
                if candidate < len(starts) and starts[candidate] < entry.rva+entry.size:
                    raise PEFormatError("resource data overlaps metadata")
        return tuple(entries)

    def debug_entries(self):
        """Validate bounded IMAGE_DEBUG_DIRECTORY records, not their payloads.

        Mapped records must agree with the corresponding file backing.
        Unmapped records may describe only file bytes outside headers and
        section backing. Empty records use zero locations in this subset.
        Types, timestamps and versions are opaque numeric metadata.
        """
        if len(self.data_directories) <= 6:
            return ()
        rva, size = self.data_directories[6]
        if not rva and not size:
            return ()
        width = DEBUG_DIRECTORY_RECORD.size
        if (not rva or rva % 4 or not size or size % width
                or size // width > MAX_DEBUG_ENTRIES
                or rva + size > self.size_of_image):
            raise PEFormatError("invalid debug directory range")
        table = self._read_rva(rva, size)
        entries = []
        mapped_file_ranges = [(0, self.size_of_headers)] + [
            (section.raw_offset, section.raw_offset + section.raw_size)
            for section in self.sections if section.raw_size]
        for reserved, timestamp, major, minor, kind, length, address, offset in (
                DEBUG_DIRECTORY_RECORD.iter_unpack(table)):
            if reserved:
                raise PEFormatError("nonzero reserved debug directory field")
            if not length:
                if address or offset:
                    raise PEFormatError("nonzero location for empty debug record")
            elif not offset or offset + length > len(self._source):
                raise PEFormatError("debug data outside file")
            elif address:
                start, end = self._file_span_bounds(address)
                if start != offset or length > end - start:
                    raise PEFormatError("debug RVA and file span disagree")
            elif any(offset < end and start < offset + length
                     for start, end in mapped_file_ranges):
                raise PEFormatError("unmapped debug span overlaps mapped file data")
            entries.append(DebugEntry(timestamp, major, minor, kind, length, address, offset))
        return tuple(entries)

    def relocations(self):
        """Return DIR64 target RVAs after validating the base relocation table.

        ABSOLUTE padding entries are ignored. Relocation metadata must be
        file-backed and each eight-byte target must fit in a single mapped
        header or section region. Other relocation types are not supported.
        """
        if len(self.data_directories) <= 5:
            return ()
        rva, size = self.data_directories[5]
        if not rva and not size:
            return ()
        if not rva or not size or rva + size > self.size_of_image:
            raise PEFormatError("invalid relocation directory range")
        directory = self._read_rva(rva, size)
        targets = []
        offset = 0
        entry_count = 0
        while offset < size:
            if size - offset < 8:
                raise PEFormatError("truncated relocation block header")
            page_rva, block_size = struct.unpack_from("<II", directory, offset)
            if (page_rva & 0xfff or block_size < 8 or block_size % 4
                    or block_size > size - offset):
                raise PEFormatError("invalid relocation block")
            count = (block_size - 8) // 2
            entry_count += count
            if entry_count > MAX_RELOCATIONS:
                raise PEFormatError("too many relocation entries")
            for index in range(count):
                entry, = struct.unpack_from("<H", directory, offset + 8 + index * 2)
                kind, in_page = entry >> 12, entry & 0xfff
                if kind == 0:
                    continue
                if kind != 10:
                    raise PEFormatError(f"unsupported relocation type {kind}")
                target = page_rva + in_page
                in_header = target < self.size_of_headers and target + 8 <= self.size_of_headers
                in_section = any(section.virtual_address <= target
                                 and target + 8 <= section.virtual_address + section.mapped_size
                                 for section in self.sections if section.mapped_size)
                if target + 8 > self.size_of_image or not (in_header or in_section):
                    raise PEFormatError("relocation target lies outside a mapped region")
                targets.append(target)
            offset += block_size
        ordered = sorted(targets)
        if any(b < a + 8 for a, b in zip(ordered, ordered[1:])):
            raise PEFormatError("overlapping relocation targets")
        return tuple(targets)

    def map_image(self, load_base=None):
        """Return an independent, zero-filled bytearray for the selected base.

        Offsets in the returned array are RVAs. The default is the preferred
        base. An alternate base requires a relocation directory; DIR64 fixups
        are applied modulo 2**64. Import resolution remains separate.
        """
        if load_base is None:
            load_base = self.image_base
        if (not isinstance(load_base, int) or isinstance(load_base, bool)
                or load_base < 0 or load_base + self.size_of_image > 1 << 64):
            raise PEFormatError("invalid image load base")
        if load_base != self.image_base and self.relocations_stripped:
            raise PEFormatError("cannot relocate image with relocations stripped")
        has_directory = (len(self.data_directories) > 5
                         and any(self.data_directories[5]))
        targets = self.relocations()
        if load_base != self.image_base and not has_directory:
            raise PEFormatError("cannot relocate image without relocation directory")
        result = bytearray(self.size_of_image)
        result[:self.size_of_headers] = self._source[:self.size_of_headers]
        for section in self.sections:
            if section.raw_size:
                start = section.virtual_address
                result[start:start + section.raw_size] = self._source[
                    section.raw_offset:section.raw_offset + section.raw_size
                ]
        delta = load_base - self.image_base
        if delta:
            for target in targets:
                original, = struct.unpack_from("<Q", result, target)
                struct.pack_into("<Q", result, target, (original + delta) & ((1 << 64) - 1))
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
    if pe_offset < 64:
        raise PEFormatError("PE header overlaps the DOS header")
    need(pe_offset, 24, "PE header")
    if data[pe_offset:pe_offset + 4] != b"PE\0\0":
        raise PEFormatError("missing PE signature")
    machine, section_count, _, _, _, optional_size, coff_characteristics = unpack(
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
    section_alignment, file_alignment = unpack("<II", opt + 32, "alignments")
    size_image, size_headers = unpack("<II", opt + 56, "image and header sizes")

    def is_power_of_two(value):
        return value > 0 and not value & (value - 1)

    if not is_power_of_two(section_alignment):
        raise PEFormatError("invalid section alignment")
    if not is_power_of_two(file_alignment) or not 0x200 <= file_alignment <= 0x10000:
        raise PEFormatError("invalid file alignment")
    if section_alignment < file_alignment:
        raise PEFormatError("section alignment is smaller than file alignment")
    if section_alignment < 0x1000 and section_alignment != file_alignment:
        raise PEFormatError("sub-page section alignment must match file alignment")
    if not 0 < size_image <= MAX_IMAGE_SIZE:
        raise PEFormatError("image size exceeds limit or is zero")
    if not 0 < size_headers <= min(size_image, len(data)):
        raise PEFormatError("invalid header size")
    if size_image % section_alignment:
        raise PEFormatError("image size is not section-aligned")
    if size_headers % file_alignment:
        raise PEFormatError("header size is not file-aligned")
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
            if rva % section_alignment:
                raise PEFormatError("section virtual address is not section-aligned")
            if rva < size_headers or rva >= size_image or section.mapped_size > size_image - rva:
                raise PEFormatError("section lies outside image or overlaps headers")
            for previous in sections:
                if previous.mapped_size and rva < previous.virtual_address + previous.mapped_size and previous.virtual_address < rva + section.mapped_size:
                    raise PEFormatError("overlapping sections")
        if raw_size:
            if raw_offset % file_alignment or raw_size % file_alignment:
                raise PEFormatError("section raw data is not file-aligned")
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
                   tuple(sections), directories, coff_characteristics, data)
