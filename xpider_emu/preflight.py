"""Partial, non-executing checks for the experimental PE test runner.

These checks describe known loader restrictions; they cannot establish that a
program will run, determine instruction coverage, or assess Xbox compatibility.
"""

from dataclasses import dataclass

from pe_loader import PEFormatError, PEImage, ImportModule
from .pe_runner import (ENTRY_RETURN_ADDRESS, PEB_BASE, PEB_SIZE,
                        PROCESS_EXTRA_BASE, PROCESS_EXTRA_SIZE, SERVICE_BASE,
                        SERVICE_SIZE, STACK_BASE, STACK_SIZE, TEB_BASE, TEB_SIZE)
from .tls import parse_tls
from .unwind import describe_unwind


DIRECTORY_NAMES = (
    "export", "import", "resource", "exception", "certificate", "base relocation",
    "debug", "architecture", "global pointer", "TLS", "load config", "bound import",
    "IAT", "delay import", "CLR", "reserved",
)
SUPPORTED_DIRECTORIES = frozenset((1, 5, 6, 12))  # Debug data is ignored.


@dataclass(frozen=True)
class PreflightIssue:
    """A loader restriction or malformed structure detected before execution."""

    code: str
    message: str


@dataclass(frozen=True)
class PreflightReport:
    """Partial diagnostic results; an empty issue list does not imply compatibility."""

    load_base: int | None
    imports: tuple[ImportModule, ...]
    issues: tuple[PreflightIssue, ...]


def preflight(image: PEImage, services=None, *, load_base=None,
              return_from_entry: bool = False,
              ignore_exception_directory: bool = False) -> PreflightReport:
    """Collect known runner restrictions without allocating or executing an image.

    ``services`` is the same explicit ``(DLL name, name-or-ordinal)`` to
    callable mapping accepted by ``create_pe_cpu``. DLL names are matched
    without regard to case; symbol names remain case-sensitive. Invalid import
    or relocation metadata is reported without preventing independent checks.
    """
    issues = []

    def add(code, message):
        issues.append(PreflightIssue(code, message))

    if not isinstance(ignore_exception_directory, bool):
        add("exception_directory", "ignore_exception_directory must be a boolean")
    for index, (rva, size) in enumerate(image.data_directories):
        if not (rva or size) or index in SUPPORTED_DIRECTORIES:
            continue
        if index == 2:
            try:
                image.resources()
            except PEFormatError as exc:
                add("resource_directory", str(exc))
            continue
        if index == 3:
            if ignore_exception_directory is True:
                continue
            # The metadata is validated but never used to deliver exceptions.
            try:
                describe_unwind(image)
            except PEFormatError as exc:
                add("exception_directory", str(exc))
            continue
        if index == 0:
            # Validate metadata. Only the opt-in module runtime can
            # resolve ordinary exports of the main guest image.
            try:
                image.exports()
            except PEFormatError as exc:
                add("export_directory", str(exc))
            continue
        if index == 9:
            # TLS is described and installed by the runner; callbacks are not
            # invoked and no real thread exists.
            try:
                parse_tls(image)
            except PEFormatError as exc:
                add("tls_directory", str(exc))
            continue
        name = DIRECTORY_NAMES[index] if index < len(DIRECTORY_NAMES) else "unknown"
        add("unsupported_directory", f"unsupported PE directory {index} ({name})")

    if not image.entry_point_rva:
        add("entry_point", "PE has no entry point")
    elif not any(s.executable and s.virtual_address <= image.entry_point_rva
                 < s.virtual_address + s.mapped_size for s in image.sections):
        add("entry_point", "entry point is outside an executable section")

    if load_base is None:
        load_base = image.image_base
    valid_base = (isinstance(load_base, int) and not isinstance(load_base, bool)
                  and load_base >= 0 and load_base + image.size_of_image <= 1 << 64)
    if not valid_base:
        add("load_base", "invalid image load base")
    elif load_base < STACK_BASE + STACK_SIZE and STACK_BASE < load_base + image.size_of_image:
        add("stack_overlap", "experimental stack overlaps the image")
    if valid_base and (load_base < PROCESS_EXTRA_BASE + PROCESS_EXTRA_SIZE
                       and TEB_BASE < load_base + image.size_of_image):
        add("thread_block_overlap",
            "synthetic thread environment block overlaps the image")
    if not isinstance(return_from_entry, bool):
        add("entry_return", "return_from_entry must be a boolean")
    elif (return_from_entry and valid_base
          and load_base <= ENTRY_RETURN_ADDRESS < load_base + image.size_of_image):
        add("entry_return", "entry return sentinel overlaps the image")

    has_relocations = len(image.data_directories) > 5 and any(image.data_directories[5])
    try:
        image.relocations()
    except PEFormatError as exc:
        add("relocations", f"invalid or unsupported relocations: {exc}")
    if valid_base and load_base != image.image_base:
        if image.relocations_stripped:
            add("relocations", "cannot relocate image marked RELOCS_STRIPPED")
        elif not has_relocations:
            add("relocations", "cannot relocate image without relocation directory")

    registry = {(module.casefold(), symbol): callback
                for (module, symbol), callback in (services or {}).items()}
    try:
        imports = image.imports()
    except PEFormatError as exc:
        add("imports", f"invalid or unsupported import metadata: {exc}")
        imports = ()
    occupied = set()
    import_count = 0
    for module in imports:
        for symbol in module.symbols:
            import_count += 1
            identifier = symbol.name if symbol.name is not None else symbol.ordinal
            key = (module.name.casefold(), identifier)
            if key not in registry:
                add("unresolved_import", f"unresolved import: {module.name}!{identifier}")
            elif not callable(registry[key]):
                add("invalid_service", f"service is not callable: {module.name}!{identifier}")
            slot = set(range(symbol.iat_rva, symbol.iat_rva + 8))
            if occupied & slot:
                add("iat_overlap", "overlapping IAT entries")
            occupied.update(slot)
            # The runner patches file-backed IAT slots before applying section
            # permissions. A slot in an execute-only, write-only or unmapped
            # section cannot later be read by an indirect guest call.
            in_header = symbol.iat_rva + 8 <= image.size_of_headers
            readable_section = any(
                section.virtual_address <= symbol.iat_rva
                and symbol.iat_rva + 8 <= section.virtual_address + section.mapped_size
                and section.characteristics & 0x40000000
                for section in image.sections
            )
            if not in_header and not readable_section:
                add("iat_unreadable", f"IAT entry is not guest-readable: {module.name}!{identifier}")
    if import_count * 16 > SERVICE_SIZE:
        add("import_limit", "too many imports")
    if (import_count and valid_base and load_base < SERVICE_BASE + SERVICE_SIZE
            and SERVICE_BASE < load_base + image.size_of_image):
        add("service_overlap", "service region overlaps the image")
    return PreflightReport(load_base if valid_base else None, imports, tuple(issues))
