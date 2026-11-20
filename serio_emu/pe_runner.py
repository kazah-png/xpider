"""Run controlled PE fixtures in the limited interpreter, not an OS."""

from pe_loader import PEImage
from .host_services import HostServiceCPU
from .memory import Memory


STACK_BASE = 0x7FFF00000000
STACK_SIZE = 0x10000
SERVICE_BASE = 0x7FFE00000000
SERVICE_SIZE = 0x100000


class PEExecutionError(ValueError):
    """The image needs a loader feature unavailable to the interpreter."""


def create_pe_cpu(image: PEImage, services=None) -> HostServiceCPU:
    """Map a PE at its preferred address using explicitly registered services.

    This is deliberately restricted to test programs: no operating system,
    process startup, relocations or PE runtime metadata are provided. The
    optional mapping keys are (case-insensitive DLL name, symbol name or
    ordinal); values are trusted callbacks. The image must terminate with HLT.
    """
    if not image.entry_point_rva:
        raise PEExecutionError("PE has no entry point")
    if any((rva or size) and i not in (1, 12)
           for i, (rva, size) in enumerate(image.data_directories)):
        raise PEExecutionError("PE directories are not supported for execution")
    if not any(s.executable and s.virtual_address <= image.entry_point_rva
               < s.virtual_address + s.mapped_size for s in image.sections):
        raise PEExecutionError("entry point is outside an executable section")
    if image.image_base < STACK_BASE + STACK_SIZE and STACK_BASE < image.image_base + image.size_of_image:
        raise PEExecutionError("experimental stack overlaps the image")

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
    if callbacks and image.image_base < SERVICE_BASE + SERVICE_SIZE and SERVICE_BASE < image.image_base + image.size_of_image:
        raise PEExecutionError("service region overlaps the image")

    def patched_data(rva, data):
        result = bytearray(data)
        for slot, value in patches.items():
            if rva <= slot and slot + 8 <= rva + len(result):
                result[slot - rva:slot - rva + 8] = value
        return result

    memory = Memory()
    memory.map(image.image_base, image.size_of_headers, "r", patched_data(0, image.header_data()))
    for section in image.sections:
        if not section.mapped_size:
            continue
        flags = section.characteristics
        permissions = ("r" if flags & 0x40000000 else "") + (
            "w" if flags & 0x80000000 else "") + ("x" if flags & 0x20000000 else "")
        if permissions:
            memory.map(image.image_base + section.virtual_address, section.mapped_size,
                       permissions, patched_data(section.virtual_address, image.section_data(section)))
    try:
        memory.map(STACK_BASE, STACK_SIZE, "rw")
    except ValueError as exc:
        raise PEExecutionError("experimental stack overlaps the image") from exc
    cpu = HostServiceCPU(memory, rip=image.entry_point)
    cpu.regs["rsp"] = STACK_BASE + STACK_SIZE
    for address, callback in callbacks:
        cpu.register_service(address, callback)
    return cpu
