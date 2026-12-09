"""Run controlled PE fixtures in the limited interpreter, not an OS."""

from pe_loader import PEFormatError, PEImage
from .host_services import HostServiceCPU
from .memory import Memory
from .unwind import unwind_functions


STACK_BASE = 0x7FFF00000000
STACK_SIZE = 0x10000
SERVICE_BASE = 0x7FFE00000000
SERVICE_SIZE = 0x100000
ENTRY_RETURN_ADDRESS = 0x7FFD00000000


class PEExecutionError(ValueError):
    """The image needs a loader feature unavailable to the interpreter."""


def create_pe_cpu(image: PEImage, services=None, *, load_base=None,
                  return_from_entry: bool = False,
                  ignore_exception_directory: bool = False) -> HostServiceCPU:
    """Map a PE using explicitly registered services and optional relocation.

    This is deliberately restricted to test programs: no operating system,
    process startup or other PE runtime metadata are provided. PE debug
    directory metadata is ignored rather than parsed or executed. The
    optional mapping keys are (case-insensitive DLL name, symbol name or
    ordinal); values are trusted callbacks. When return_from_entry is enabled,
    a synthetic caller supplies a return address and Windows x64 home space;
    RET from the entry point reaches a one-byte HLT sentinel. This does not
    implement operating-system process startup or exit. An exception directory
    is accepted once its unwind metadata validates; the runtime still does not
    deliver exceptions, and execution errors remain terminal.
    ignore_exception_directory skips that validation for controlled test
    images.
    """
    if not image.entry_point_rva:
        raise PEExecutionError("PE has no entry point")
    if not isinstance(return_from_entry, bool):
        raise ValueError("return_from_entry must be a boolean")
    if not isinstance(ignore_exception_directory, bool):
        raise ValueError("ignore_exception_directory must be a boolean")
    if load_base is None:
        load_base = image.image_base
    if not isinstance(load_base, int) or isinstance(load_base, bool) or load_base < 0 or load_base + image.size_of_image > 1 << 64:
        raise PEExecutionError("invalid image load base")
    # Debug data and bound imports are ignored; the exception directory is
    # accepted when its unwind metadata validates. Unwind info is descriptive
    # only: guest exceptions are never delivered and stacks are never walked.
    for index, (rva, size) in enumerate(image.data_directories):
        if not (rva or size) or index in (1, 5, 6, 12):
            continue
        if index == 3:
            if ignore_exception_directory:
                continue
            try:
                unwind_functions(image)
            except PEFormatError as exc:
                raise PEExecutionError(
                    f"invalid exception directory: {exc}") from exc
            continue
        raise PEExecutionError("PE directories are not supported for execution")
    if not any(s.executable and s.virtual_address <= image.entry_point_rva
               < s.virtual_address + s.mapped_size for s in image.sections):
        raise PEExecutionError("entry point is outside an executable section")
    if load_base < STACK_BASE + STACK_SIZE and STACK_BASE < load_base + image.size_of_image:
        raise PEExecutionError("experimental stack overlaps the image")
    if return_from_entry and load_base <= ENTRY_RETURN_ADDRESS < load_base + image.size_of_image:
        raise PEExecutionError("entry return sentinel overlaps the image")

    # Validate any relocation directory even at the preferred base. Only
    # allocate a full relocated image when the requested base differs.
    image.relocations()
    relocated = image.map_image(load_base) if load_base != image.image_base else None

    imports = image.imports()
    registry = {(module.casefold(), symbol): callback
                for (module, symbol), callback in (services or {}).items()}
    patches = {}
    callbacks = []
    occupied = set()
    for module in imports:
        for symbol in module.symbols:
            key = (module.name.casefold(), symbol.name if symbol.name is not None else symbol.ordinal)
            if key not in registry:
                raise PEExecutionError(f"unresolved import: {module.name}!{key[1]}")
            if not callable(registry[key]):
                raise PEExecutionError(f"service is not callable: {module.name}!{key[1]}")
            slot = set(range(symbol.iat_rva, symbol.iat_rva + 8))
            if occupied & slot:
                raise PEExecutionError("overlapping IAT entries")
            occupied.update(slot)
            address = SERVICE_BASE + len(callbacks) * 16
            if address >= SERVICE_BASE + SERVICE_SIZE:
                raise PEExecutionError("too many imports")
            patches[symbol.iat_rva] = address.to_bytes(8, "little")
            callbacks.append((address, registry[key]))
    if callbacks and load_base < SERVICE_BASE + SERVICE_SIZE and SERVICE_BASE < load_base + image.size_of_image:
        raise PEExecutionError("service region overlaps the image")

    def patched_data(rva, data):
        result = bytearray(data)
        for slot, value in patches.items():
            if rva <= slot and slot + 8 <= rva + len(result):
                result[slot - rva:slot - rva + 8] = value
        return result

    memory = Memory()
    headers = image.header_data() if relocated is None else relocated[:image.size_of_headers]
    memory.map(load_base, image.size_of_headers, "r", patched_data(0, headers))
    for section in image.sections:
        if not section.mapped_size:
            continue
        flags = section.characteristics
        permissions = ("r" if flags & 0x40000000 else "") + (
            "w" if flags & 0x80000000 else "") + ("x" if flags & 0x20000000 else "")
        if permissions:
            data = image.section_data(section) if relocated is None else relocated[
                section.virtual_address:section.virtual_address + section.mapped_size]
            memory.map(load_base + section.virtual_address, section.mapped_size,
                       permissions, patched_data(section.virtual_address, data))
    try:
        memory.map(STACK_BASE, STACK_SIZE, "rw")
    except ValueError as exc:
        raise PEExecutionError("experimental stack overlaps the image") from exc
    if return_from_entry:
        # Synthetic caller: at function entry RSP is 8 mod 16. The return
        # address is followed by 32 bytes of caller-provided home space.
        memory.map(ENTRY_RETURN_ADDRESS, 1, "x", b"\xf4")
        stack_pointer = STACK_BASE + STACK_SIZE - 40
        memory.write(stack_pointer, ENTRY_RETURN_ADDRESS.to_bytes(8, "little"))
    else:
        stack_pointer = STACK_BASE + STACK_SIZE
    cpu = HostServiceCPU(memory, rip=load_base + image.entry_point_rva)
    cpu.regs["rsp"] = stack_pointer
    for address, callback in callbacks:
        cpu.register_service(address, callback)
    return cpu
