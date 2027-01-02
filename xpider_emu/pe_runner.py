"""Run controlled PE fixtures in the limited interpreter, not an OS."""

from pe_loader import PEFormatError, PEImage
from .audio import AUDIO_SYMBOLS, AudioDevice, audio_services
from .clock import (CLOCK_SYMBOLS, clock_service_placeholders, clock_services)
from .environment import (ENVIRONMENT_SYMBOLS, TEXT_SYMBOLS, explicit_environment,
                          environment_service_placeholders, environment_services)
from .gpu import (GPU_SYMBOLS, VRAM_BASE, VRAM_SIZE, GpuDevice,
                   ring_services,
                  gpu_service_placeholders, gpu_services)
from .process_heap import PROCESS_HEAP_HANDLE, ProcessHeap, ProcessHeapTable
from .local_memory import LocalMemory
from .global_memory import GlobalMemory
from .heap import (MEMORY_SYMBOLS, GuestHeap, memory_service_placeholders,
                   memory_services)
from .handle_services import duplicate_handle_service
from .host_services import HostServiceCPU, StackArgumentService
from .input import (INPUT_SYMBOLS, XINPUT_MODULES, XINPUT_SYMBOLS,
                    XINPUT_EXTENDED_MODULES, XINPUT_EXTENDED_SYMBOLS, XINPUT_AUDIO_KEYS, InputDevice,
                    input_services, input_service_placeholders)
from .jit import BlockJit
from .memory import Memory
from .module_info import (MODULE_PATH, MODULE_BASENAME, MODULE_KEYS,
                          module_service_placeholders, module_services)
from .seh import SEH_BASE, SEH_SIZE, dispatch_fault
from .startup_data import encode_utf16, map_startup_data
from .vfs import (FILE_SYMBOLS, FILE_TREE_SYMBOLS, TREE_ROOT, CURRENT_DIRECTORY_UNITS,
                  VirtualFiles, file_service_placeholders,
                  file_services)
from .sync import SYNC_SYMBOLS, EventTable, event_services, sync_service_placeholders
from .threads import (CLIENT_PROCESS_OFFSET, CLIENT_THREAD_OFFSET, LAST_ERROR_OFFSET,
                      MAIN_THREAD_ID, SYNTHETIC_PROCESS_ID, THREAD_EXIT_ADDRESS,
                      THREAD_SYMBOLS, Scheduler, thread_services, ERROR_INVALID_HANDLE)
from .thread_description import THREAD_DESCRIPTION_SYMBOLS, thread_description_services
from .toolhelp import (TOOLHELP_SYMBOLS, MODULE_TOOLHELP_SYMBOLS, ToolhelpTable,
                       toolhelp_services)
from .tls import TLSDirectory, parse_tls
from .unwind import unwind_directory, unwind_functions
from .win32_tls import FLS_SYMBOLS, TLS_SYMBOLS, TlsTable, fls_services, tls_services


STACK_BASE = 0x7FFF00000000
STACK_SIZE = 0x100000   # 1 MiB, the Windows x64 default reserve
SERVICE_BASE = 0x7FFE00000000
SERVICE_SIZE = 0x100000
ENTRY_RETURN_ADDRESS = 0x7FFD00000000
TEB_BASE = 0x7FFD80000000
TEB_SIZE = 0x1000
PEB_BASE = TEB_BASE + TEB_SIZE
PEB_SIZE = 0x1000
TLS_SLOTS_BASE = PEB_BASE + PEB_SIZE
TLS_SLOTS_SIZE = 0x1000
LDR_BASE = TLS_SLOTS_BASE + TLS_SLOTS_SIZE
LDR_SIZE = 0x1000
LDR_ENTRY_OFFSET = 0x100
LDR_STRING_OFFSET = 0x200
PROCESS_PARAMS_BASE = LDR_BASE + LDR_SIZE
PROCESS_PARAMS_SIZE = 0x1000
PROCESS_STRINGS_BASE = PROCESS_PARAMS_BASE + PROCESS_PARAMS_SIZE
PROCESS_STRINGS_SIZE = 0x1000
PROCESS_EXTRA_BASE = PROCESS_STRINGS_BASE + PROCESS_STRINGS_SIZE
PROCESS_EXTRA_SIZE = 0x1000
PROCESS_DIRECTORY_ADDRESS = PROCESS_EXTRA_BASE + len(MODULE_PATH.encode("utf-16-le")) + 2
DEFAULT_COMMAND_LINE = MODULE_PATH
TLS_BLOCK_BASE = 0x7FFD80010000
LOADER_STUB_BASE = 0x7FFC00000000
DLL_PROCESS_ATTACH = 1
DLL_PROCESS_DETACH = 0
MAX_DETACH_STEPS = 100_000


def _install_thread_environment(memory: Memory, image_base: int) -> None:
    """Write a synthetic TEB/PEB pair for controlled test binaries.

    Only the fields that test code actually reads are populated, at their
    documented offsets; everything else stays zero. There is no real thread,
    process or loader data behind these structures.
    """
    def put(address: int, value: int, size: int = 8) -> None:
        memory.write(address, value.to_bytes(size, "little"))

    put(TEB_BASE + 0x00, (1 << 64) - 1)             # ExceptionList
    put(TEB_BASE + 0x08, STACK_BASE + STACK_SIZE)   # StackBase
    put(TEB_BASE + 0x10, STACK_BASE)                # StackLimit
    put(TEB_BASE + 0x30, TEB_BASE)                  # Self
    put(TEB_BASE + CLIENT_PROCESS_OFFSET, SYNTHETIC_PROCESS_ID)
    put(TEB_BASE + CLIENT_THREAD_OFFSET, MAIN_THREAD_ID)
    put(TEB_BASE + 0x60, PEB_BASE)                  # ProcessEnvironmentBlock
    put(TEB_BASE + LAST_ERROR_OFFSET, 0, 4)         # LastErrorValue
    put(PEB_BASE + 0x02, 0, 1)                      # BeingDebugged
    put(PEB_BASE + 0x10, image_base)                # ImageBaseAddress
    put(PEB_BASE + 0x18, 0)                         # Ldr, set by its installer


def _install_loader_list(memory: Memory, image: PEImage,
                         load_base: int) -> None:
    """Publish a one-entry PEB.Ldr list describing the main image.

    The three circular lists each contain the executable, so code that walks
    them finds the image base, entry point, image size and module names. No
    other module exists and nothing is resolved.
    """
    def put(address: int, value: int, size: int = 8) -> None:
        memory.write(address, value.to_bytes(size, "little"))

    entry = LDR_BASE + LDR_ENTRY_OFFSET
    strings = LDR_BASE + LDR_STRING_OFFSET
    full_name = MODULE_PATH.encode("utf-16-le") + b"\0\0"
    base_name = MODULE_BASENAME.encode("utf-16-le") + b"\0\0"
    memory.write(strings, full_name + base_name)

    # PEB_LDR_DATA: length, Initialized, SsHandle and three list heads.
    put(LDR_BASE + 0x00, 0x58, 4)
    memory.write(LDR_BASE + 0x04, b"\x01")
    for head, links in ((0x10, 0x00), (0x20, 0x10), (0x30, 0x20)):
        put(LDR_BASE + head, entry + links)
        put(LDR_BASE + head + 8, entry + links)
        put(entry + links, LDR_BASE + head)
        put(entry + links + 8, LDR_BASE + head)

    put(entry + 0x30, load_base)                       # DllBase
    put(entry + 0x38, load_base + image.entry_point_rva)  # EntryPoint
    put(entry + 0x40, image.size_of_image, 4)          # SizeOfImage
    put(entry + 0x48, len(full_name) - 2, 2)           # FullDllName.Length
    put(entry + 0x4A, len(full_name), 2)               # FullDllName.MaximumLength
    put(entry + 0x50, strings)                         # FullDllName.Buffer
    put(entry + 0x58, len(base_name) - 2, 2)           # BaseDllName.Length
    put(entry + 0x5A, len(base_name), 2)               # BaseDllName.MaximumLength
    put(entry + 0x60, strings + len(full_name))        # BaseDllName.Buffer
    put(PEB_BASE + 0x18, LDR_BASE)                     # PEB.Ldr


def _install_process_parameters(memory: Memory, command_line: str, environment, *, file_tree=False):
    """Publish RTL_USER_PROCESS_PARAMETERS with the synthetic command line.

    Only the fields test code reads are filled in: the command line, the image
    path, the current directory and the environment block, all as UTF-16LE
    buffers. Standard handles initially contain zero and no console exists;
    the opt-in environment services share those three guest slots.
    """
    data = map_startup_data(memory, PROCESS_STRINGS_BASE, command_line, environment,
                            max_payload_bytes=PROCESS_STRINGS_SIZE)
    image_path = encode_utf16(MODULE_PATH, "image path") + bytes(2)
    current_directory = encode_utf16(TREE_ROOT, "current directory") + bytes(2)
    memory.map(PROCESS_EXTRA_BASE, PROCESS_EXTRA_SIZE, "rw")
    image_address = PROCESS_EXTRA_BASE
    current_address = PROCESS_DIRECTORY_ADDRESS
    memory.write(image_address, image_path + current_directory)

    def put(address: int, value: int, size: int = 8) -> None:
        memory.write(address, value.to_bytes(size, "little"))

    def unicode_string(address: int, buffer: int, length: int) -> None:
        put(address, length, 2)              # Length, in bytes
        put(address + 2, length + 2, 2)      # MaximumLength, with room for NUL
        put(address + 8, buffer)             # Buffer

    put(PROCESS_PARAMS_BASE + 0x00, 0x100, 4)     # MaximumLength
    put(PROCESS_PARAMS_BASE + 0x04, 0x100, 4)     # Length
    unicode_string(PROCESS_PARAMS_BASE + 0x38, current_address,
                   len(current_directory) - 2)    # CurrentDirectory.DosPath
    if file_tree:
        put(PROCESS_PARAMS_BASE + 0x3A, CURRENT_DIRECTORY_UNITS * 2, 2)
    unicode_string(PROCESS_PARAMS_BASE + 0x50, 0, 0)  # DllPath is empty
    unicode_string(PROCESS_PARAMS_BASE + 0x60, image_address,
                   len(image_path) - 2)           # ImagePathName
    unicode_string(PROCESS_PARAMS_BASE + 0x70, data.command_line_address,
                   data.command_line_size - 2)    # CommandLine
    put(PROCESS_PARAMS_BASE + 0x80, data.environment_address)  # Environment
    put(PEB_BASE + 0x20, PROCESS_PARAMS_BASE)
    return data


def _install_tls(memory: Memory, image: PEImage, load_base: int,
                 directory: TLSDirectory) -> None:
    """Publish a synthetic per-thread copy of the module TLS template.

    The runtime owns a single synthetic thread, so the module TLS index is
    written as 0 and the thread's slot array holds one entry.
    """
    template = b""
    if directory.template_size:
        template = bytes(image.read_rva(
            directory.start_address - image.image_base, directory.template_size))
    total = len(template) + directory.size_of_zero_fill
    pages = max(1, (total + 0xFFF) // 0x1000)
    memory.map(TLS_BLOCK_BASE, pages * 0x1000, "rw")
    if template:
        memory.write(TLS_BLOCK_BASE, template)
    memory.map(TLS_SLOTS_BASE, TLS_SLOTS_SIZE, "rw")
    memory.write(TLS_SLOTS_BASE, TLS_BLOCK_BASE.to_bytes(8, "little"))
    memory.write(TEB_BASE + 0x58, TLS_SLOTS_BASE.to_bytes(8, "little"))
    memory.write(load_base + directory.index_address - image.image_base,
                 (0).to_bytes(4, "little"))


def _build_callback_stub(image_base: int, entry: int | None,
                         callbacks: tuple[int, ...],
                         reason: int = DLL_PROCESS_ATTACH) -> bytes:
    """Return a loader stub that calls each TLS callback, then continues.

    The stub reserves Windows x64 home space and keeps RSP 16-byte aligned for
    the callback calls, so the callee and the following code see the expected
    alignment. Each callback receives (image base, reason, 0). With an entry
    address the stub jumps there; without one it halts, which is how the
    process-detach stub ends.
    """
    code = bytearray(b"\x48\x83\xec\x28")            # sub rsp, 0x28
    for callback in callbacks:
        code += b"\x48\xb9" + image_base.to_bytes(8, "little")   # mov rcx, base
        code += b"\xba" + reason.to_bytes(4, "little")             # mov edx, reason
        code += b"\x45\x33\xc0"                                    # xor r8d, r8d
        code += b"\x48\xb8" + callback.to_bytes(8, "little")       # mov rax, cb
        code += b"\xff\xd0"                                        # call rax
    code += b"\x48\x83\xc4\x28"                                   # add rsp, 0x28
    if entry is None:
        code += b"\xf4"                                            # hlt
    else:
        code += b"\x48\xb8" + entry.to_bytes(8, "little")         # mov rax, entry
        code += b"\xff\xe0"                                        # jmp rax
    return bytes(code)


class PEExecutionError(ValueError):
    """The image needs a loader feature unavailable to the interpreter."""


def create_pe_cpu(image: PEImage, services=None, *, load_base=None,
                  return_from_entry: bool = False,
                  ignore_exception_directory: bool = False,
                  command_line: str | None = None,
                  win32_tls: bool = False,
                  win32_threads: bool = False,
                  win32_sync: bool = False,
                  gpu: bool = False,
                  win32_memory: bool = False,
                  win32_clock: bool = False,
                  win32_environment: bool = False,
                  win32_module: bool = False,
                  environment=None,
                  audio: bool = False,
                  input_device: bool = False,
                  input_script=None,
                  jit: bool = False,
                  backend: str = "interpreter",
                  files=None, file_tree: bool = False,
                  file_directories: tuple[str, ...] | list[str] = ()) -> HostServiceCPU:
    """Map a PE using explicitly registered services and optional relocation.

    This is deliberately restricted to test programs: no operating system,
    process startup or other PE runtime metadata are provided. PE debug
    directory metadata is ignored rather than parsed or executed. The
    optional mapping keys are (case-insensitive DLL name, symbol name or
    ordinal); values are trusted callbacks. The entry point starts with RSP
    at 8 mod 16 in both modes, as a loader would call it. When
    return_from_entry is enabled, a synthetic caller also supplies a return
    address and Windows x64 home space, and RET from the entry point reaches a
    one-byte HLT sentinel. This does not implement operating-system process
    startup or exit. An exception directory
    is accepted once its unwind metadata validates; the runtime still does not
    deliver exceptions, and execution errors remain terminal.
    ignore_exception_directory skips that validation for controlled test
    images. A TLS directory is validated and its template is installed as a
    synthetic per-thread block published through the TEB; TLS callbacks run
    through generated loader stubs. ``command_line`` fills a synthetic
    RTL_USER_PROCESS_PARAMETERS block reachable from PEB.ProcessParameters; it
    defaults to the module name and is never read from the host. An optional
    explicit environment mapping populates the same startup block. Opt-in
    win32_environment resolves explicit command-line and environment services.
    win32_module exposes non-owning queries and resource identities of the one synthetic PE module.
    With ``win32_tls`` enabled, dynamic TLS indexes belong to the runtime
    and stored values are selected by the currently scheduled thread. A
    separate FLS table models each thread's implicit fiber without callbacks.
    The optional file mapping is flat by default; ``file_tree=True`` retains
    bounded relative paths and derives directories from those explicit bytes.
    The optional file_directories manifest also admits explicitly empty
    directories and their prefixes, without consulting the host.
    It adds current-directory queries and changes within the synthetic root.
    It does not recursively read a host directory.
    """
    if type(file_tree) is not bool:
        raise ValueError("file_tree must be boolean")
    if file_tree and files is None:
        files = {}
    if not isinstance(file_directories, (tuple, list)):
        raise ValueError("directory manifest must be a tuple or list")
    if file_directories and not file_tree:
        raise ValueError("explicit directories require tree mode")
    file_table = (VirtualFiles(files, tree=file_tree, directories=file_directories)
                  if files is not None else None)
    if not image.entry_point_rva:
        raise PEExecutionError("PE has no entry point")
    if not isinstance(return_from_entry, bool):
        raise ValueError("return_from_entry must be a boolean")
    if not isinstance(ignore_exception_directory, bool):
        raise ValueError("ignore_exception_directory must be a boolean")
    if command_line is None:
        command_line = DEFAULT_COMMAND_LINE
    if not isinstance(command_line, str):
        raise ValueError("command_line must be a string")
    if "\0" in command_line:
        raise ValueError("command_line cannot contain NUL")
    # Reject oversized input before mapping anything.
    encode_utf16(command_line, "command line")
    environment = explicit_environment(environment)
    if load_base is None:
        load_base = image.image_base
    if not isinstance(load_base, int) or isinstance(load_base, bool) or load_base < 0 or load_base + image.size_of_image > 1 << 64:
        raise PEExecutionError("invalid image load base")
    # Debug data, bound imports and the TLS directory are accepted; the
    # exception directory is accepted when its unwind metadata validates.
    # Unwind info is descriptive only: guest exceptions are never delivered
    # and stacks are never walked.
    resource_entries = ()
    local_exports = ()
    for index, (rva, size) in enumerate(image.data_directories):
        if not (rva or size) or index in (1, 5, 6, 9, 12):
            continue
        if index == 0 and win32_module:
            try:
                # Opt-in only: forwarders and addresses outside a mapped
                # section remain descriptive, never callable resolutions.
                local_exports = tuple(symbol for symbol in image.exports().symbols
                    if symbol.forwarder is None and any(
                        section.virtual_address <= symbol.rva <
                        section.virtual_address + section.mapped_size
                        for section in image.sections))
            except PEFormatError as exc:
                raise PEExecutionError(f"invalid export directory: {exc}") from exc
            continue
        if index == 2:
            try:
                resource_entries = image.resources()
            except PEFormatError as exc:
                raise PEExecutionError(f"invalid resource directory: {exc}") from exc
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
    if win32_tls:
        for service_set in (tls_services(), fls_services()):
            for key, callback in service_set.items():
                registry.setdefault(key, callback)
    if win32_threads:
        for service_set in (thread_services(), toolhelp_services(include_module=win32_module)):
            for key, callback in service_set.items():
                registry.setdefault(key, callback)
    if win32_threads and win32_memory:
        for key, callback in thread_description_services().items():
            registry.setdefault(key, callback)
    if win32_sync:
        for key, callback in sync_service_placeholders().items():
            registry.setdefault(key, callback)
    if gpu:
        for key, callback in gpu_service_placeholders().items():
            registry.setdefault(key, callback)
    if input_device:
        for key, callback in input_service_placeholders().items():
            registry.setdefault(key, callback)
    if files is not None:
        for key, callback in file_service_placeholders(tree=file_tree).items():
            registry.setdefault(key, callback)
    if win32_memory:
        for key, callback in memory_service_placeholders().items():
            registry.setdefault(key, callback)
    if win32_clock:
        for key, callback in clock_service_placeholders().items():
            registry.setdefault(key, callback)
    if win32_environment:
        for key, callback in environment_service_placeholders().items():
            registry.setdefault(key, callback)
    if win32_module:
        for key, callback in module_service_placeholders().items():
            registry.setdefault(key, callback)
    patches = {}
    callbacks = []
    occupied = set()
    thread_addresses = {}
    close_addresses = []
    duplicate_addresses = []
    sync_addresses = {}
    tls_addresses = {}
    gpu_addresses = {}
    audio_addresses = {}
    input_addresses = {}
    file_addresses = {}
    memory_addresses = {}
    clock_addresses = {}
    environment_addresses = {}
    module_addresses = {}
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
            if module.name.casefold() == "kernel32.dll":
                if symbol.name == "CloseHandle":
                    close_addresses.append(address)
                if symbol.name == "DuplicateHandle":
                    duplicate_addresses.append(address)
                if (symbol.name in THREAD_SYMBOLS or symbol.name in THREAD_DESCRIPTION_SYMBOLS
                        or symbol.name in TOOLHELP_SYMBOLS
                        or win32_module and symbol.name in MODULE_TOOLHELP_SYMBOLS):
                    thread_addresses.setdefault(symbol.name, []).append(address)
                elif symbol.name in TLS_SYMBOLS + FLS_SYMBOLS:
                    tls_addresses.setdefault(symbol.name, []).append(address)
                elif symbol.name in SYNC_SYMBOLS:
                    sync_addresses.setdefault(symbol.name, []).append(address)
            if (module.name.casefold() == "gpu.dll"
                    and symbol.name in GPU_SYMBOLS):
                gpu_addresses.setdefault(symbol.name, []).append(address)
            if (module.name.casefold() == "audio.dll"
                    and symbol.name in AUDIO_SYMBOLS):
                audio_addresses.setdefault(symbol.name, []).append(address)
            if ((module.name.casefold() == "input.dll" and symbol.name in INPUT_SYMBOLS)
                    or (module.name.casefold() in XINPUT_MODULES and symbol.name in XINPUT_SYMBOLS)
                    or (module.name.casefold() in XINPUT_EXTENDED_MODULES
                        and symbol.name in XINPUT_EXTENDED_SYMBOLS) or key in XINPUT_AUDIO_KEYS):
                input_addresses.setdefault(key, []).append(address)
            if (module.name.casefold() == "kernel32.dll"
                    and symbol.name in FILE_SYMBOLS + FILE_TREE_SYMBOLS):
                file_addresses.setdefault(symbol.name, []).append(address)
            if (module.name.casefold() == "kernel32.dll"
                    and symbol.name in MEMORY_SYMBOLS):
                memory_addresses.setdefault(symbol.name, []).append(address)
            if (module.name.casefold() == "kernel32.dll"
                    and symbol.name in CLOCK_SYMBOLS):
                clock_addresses.setdefault(symbol.name, []).append(address)
            if (module.name.casefold() == "kernel32.dll"
                    and symbol.name in ENVIRONMENT_SYMBOLS + TEXT_SYMBOLS):
                environment_addresses.setdefault(symbol.name, []).append(address)
            if key in MODULE_KEYS:
                module_addresses.setdefault(key, []).append(address)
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
        tls = parse_tls(image)
    except PEFormatError as exc:
        raise PEExecutionError(f"invalid TLS directory: {exc}") from exc
    try:
        memory.map(STACK_BASE, STACK_SIZE, "rw")
        memory.map(TEB_BASE, TEB_SIZE, "rw")
        memory.map(PEB_BASE, PEB_SIZE, "rw")
        memory.map(LDR_BASE, LDR_SIZE, "rw")
        memory.map(PROCESS_PARAMS_BASE, PROCESS_PARAMS_SIZE, "rw")
        memory.map(SEH_BASE, SEH_SIZE, "rwx")
        if gpu:
            memory.map(VRAM_BASE, VRAM_SIZE, "rw")
    except ValueError as exc:
        raise PEExecutionError(
            "experimental stack or process block overlaps the image") from exc
    _install_thread_environment(memory, load_base)
    if win32_memory:
        memory.write(PEB_BASE + 0x30, PROCESS_HEAP_HANDLE.to_bytes(8, "little"))
    _install_loader_list(memory, image, load_base)
    startup = _install_process_parameters(memory, command_line, environment, file_tree=file_tree)
    start = load_base + image.entry_point_rva
    detach_address = None
    if tls is not None:
        try:
            _install_tls(memory, image, load_base, tls)
        except ValueError as exc:
            raise PEExecutionError(
                "synthetic TLS block overlaps another region") from exc
        if tls.callbacks:
            # Generated loader stubs run the callbacks with DLL_PROCESS_ATTACH
            # before the entry point and with DLL_PROCESS_DETACH once the guest
            # halts normally.
            attach = _build_callback_stub(load_base, start, tls.callbacks)
            detach = _build_callback_stub(load_base, None, tls.callbacks,
                                          reason=DLL_PROCESS_DETACH)
            try:
                memory.map(LOADER_STUB_BASE, len(attach) + len(detach), "rx",
                           attach + detach)
            except ValueError as exc:
                raise PEExecutionError(
                    "loader stub overlaps another region") from exc
            detach_address = LOADER_STUB_BASE + len(attach)
            start = LOADER_STUB_BASE
    if return_from_entry:
        # Synthetic caller: at function entry RSP is 8 mod 16. The return
        # address is followed by 32 bytes of caller-provided home space.
        memory.map(ENTRY_RETURN_ADDRESS, 1, "x", b"\xf4")
        stack_pointer = STACK_BASE + STACK_SIZE - 40
        memory.write(stack_pointer, ENTRY_RETURN_ADDRESS.to_bytes(8, "little"))
    else:
        # Even without a synthetic caller the guest is entered the way a
        # loader does it: RSP is 8 mod 16 at the entry point, so a caller that
        # reserves 0x28 bytes before a call is aligned for Windows x64.
        stack_pointer = STACK_BASE + STACK_SIZE - 8
    cpu = HostServiceCPU(memory, rip=start)
    if backend not in ("interpreter", "jit", "native", "block"):
        raise ValueError("backend must be interpreter, jit, native or block")
    if jit:
        backend = "jit"
    if backend == "jit":
        cpu.jit_runner = BlockJit(cpu)
    elif backend == "native":
        from .native_runner import NativeRunner

        cpu.native_runner = NativeRunner(cpu)
    elif backend == "block":
        from .native_runner import BlockRunner

        cpu.native_runner = BlockRunner(cpu)
    cpu.regs["rsp"] = stack_pointer
    # Windows x64 keeps the thread environment block at the GS base.
    cpu.gs_base = TEB_BASE
    if not ignore_exception_directory and unwind_directory(image)[0]:
        handlers = unwind_functions(image)
        if any(function.info is not None and function.info.has_handler
               for function in handlers):
            cpu.fault_hook = lambda fault: dispatch_fault(
                image, load_base, cpu, handlers, fault)
    if detach_address is not None:
        def run_detach() -> int:
            # The detach callbacks run after the guest's final state is
            # recorded; restore the registers so run() reports the program's
            # result rather than the cleanup's.
            saved_regs = dict(cpu.regs)
            saved_rip = cpu.rip
            cpu.halted = False
            cpu.rip = detach_address
            cpu.regs["rsp"] = stack_pointer
            steps = cpu.run(max_steps=MAX_DETACH_STEPS)
            cpu.regs.update(saved_regs)
            cpu.rip = saved_rip
            return steps

        cpu.exit_hook = run_detach
    for address, callback in callbacks:
        cpu.register_service(address, callback)
    event_table = None
    last_error_setter = None
    if win32_threads or win32_sync:
        scheduler = Scheduler(memory, cpu,
                              main_stack_bounds=(STACK_BASE, STACK_BASE + STACK_SIZE))
        cpu.scheduler = scheduler
        if win32_sync:
            event_table = EventTable(scheduler)
        if win32_threads:
            if "CreateThread" in thread_addresses:
                memory.map(THREAD_EXIT_ADDRESS, 1, "x", bytes([0xF4]))
            cpu.toolhelp = ToolhelpTable(scheduler, (load_base, image.size_of_image)
                                         if win32_module else None)

            def additional_handle_count():
                # file_table is bound before the first guest dispatch.
                return cpu.toolhelp.handle_count() + (
                    file_table.handle_count() if file_table is not None else 0)

            thread_callbacks = thread_services(
                scheduler, PEB_BASE, THREAD_EXIT_ADDRESS, event_table,
                additional_handle_count=additional_handle_count,
                read_io_counters=lambda: (file_table.read_io_counters()
                                          if file_table is not None else (0, 0)))
            last_error_setter = thread_callbacks[("kernel32.dll", "SetLastError")]
            thread_callbacks.update(toolhelp_services(cpu.toolhelp, set_last_error=last_error_setter))
            for key, callback in thread_callbacks.items():
                if key[1] == "CreateThread":
                    callback = StackArgumentService(callback, 2)
                elif key[1] in ("GetThreadTimes", "GetProcessTimes"):
                    callback = StackArgumentService(callback, 1)
                for address in thread_addresses.get(key[1], ()):
                    cpu.replace_service(address, callback)
        if win32_sync:
            for key, callback in event_services(event_table, memory,
                                                set_last_error=last_error_setter).items():
                if key[1] == "DuplicateHandle":
                    continue  # shared object-table routing installed below
                if key[1] in ("SetWaitableTimer", "CreateSemaphoreExA", "CreateSemaphoreExW"):
                    callback = StackArgumentService(callback, 2)
                elif key[1] == "SetWaitableTimerEx":
                    callback = StackArgumentService(callback, 3)
                elif key[1] == "WaitForMultipleObjectsEx":
                    callback = StackArgumentService(callback, 1)
                for address in sync_addresses.get(key[1], ()):
                    cpu.replace_service(address, callback)
    if win32_tls:
        cpu.tls = TlsTable()
        cpu.fls = TlsTable()
        if cpu.scheduler is not None:
            cpu.scheduler.add_halt_observer(cpu.fls.discard_thread)

        def current_thread():
            return cpu.scheduler.index if cpu.scheduler is not None else 0

        for service_set in (
                tls_services(cpu.tls, current_thread=current_thread,
                             set_last_error=last_error_setter),
                fls_services(cpu.fls, current_thread=current_thread,
                             set_last_error=last_error_setter)):
            for key, callback in service_set.items():
                for address in tls_addresses.get(key[1], ()):
                    cpu.replace_service(address, callback)
    if gpu:
        device = GpuDevice(memory)
        cpu.gpu = device
        cpu.gpu_rings = []
        entries = list(gpu_services(device, event_table).items())
        entries += list(ring_services(device, cpu.gpu_rings).items())
        for key, callback in entries:
            for address in gpu_addresses.get(key[1], ()):
                cpu.replace_service(address, callback)
    if audio:
        device = AudioDevice(now=lambda: cpu.tsc)
        cpu.audio = device
        for key, callback in audio_services(device, memory).items():
            for address in audio_addresses.get(key[1], ()):
                cpu.replace_service(address, callback)
    if input_device:
        controller = InputDevice(now=lambda: cpu.tsc, script=input_script)
        cpu.input = controller
        for key, callback in input_services(controller, memory).items():
            if key == XINPUT_AUDIO_KEYS[0]:
                callback = StackArgumentService(callback, 1)
            for address in input_addresses.get(key, ()):
                cpu.replace_service(address, callback)
    if win32_clock:
        for key, callback in clock_services(cpu, getattr(cpu, "scheduler", None),
                                            memory, set_last_error=last_error_setter).items():
            for address in clock_addresses.get(key[1], ()):
                cpu.replace_service(address, callback)
    if win32_environment:
        for key, callback in environment_services(memory, startup, environment,
                                                  set_last_error=last_error_setter,
                                                  environment_pointer=PROCESS_PARAMS_BASE + 0x80,
                                                  standard_handles_address=PROCESS_PARAMS_BASE + 0x20).items():
            if key[1] in ("MultiByteToWideChar", "FindStringOrdinal", "LCMapStringA", "LCMapStringW"):
                callback = StackArgumentService(callback, 2)
            elif key[1] == "LCMapStringEx":
                callback = StackArgumentService(callback, 5)
            elif key[1] == "CompareStringOrdinal":
                callback = StackArgumentService(callback, 1)
            elif key[1] == "WideCharToMultiByte":
                callback = StackArgumentService(callback, 4)
            for address in environment_addresses.get(key[1], ()):
                cpu.replace_service(address, callback)
    if win32_module:
        for key, callback in module_services(memory, load_base, image.size_of_image,
                                             entry_rva=image.entry_point_rva,
                                             set_last_error=last_error_setter,
                                             resources=resource_entries, exports=local_exports).items():
            if key[1] in ("K32EnumProcessModulesEx", "EnumProcessModulesEx"):
                callback = StackArgumentService(callback, 1)
            for address in module_addresses.get(key, ()):
                cpu.replace_service(address, callback)
    if win32_memory:
        heap = GuestHeap(memory)
        cpu.heap = heap
        cpu.process_heap = ProcessHeap(memory)
        cpu.process_heaps = ProcessHeapTable(cpu.process_heap)
        cpu.local_memory = LocalMemory(memory)
        cpu.global_memory = GlobalMemory(memory)
        if win32_threads:
            for key, callback in thread_description_services(cpu.scheduler, cpu.local_memory).items():
                for address in thread_addresses.get(key[1], ()):
                    cpu.replace_service(address, callback)
        for key, callback in memory_services(heap, set_last_error=last_error_setter,
                                               process_heap=cpu.process_heaps,
                                               local_memory=cpu.local_memory,
                                               global_memory=cpu.global_memory,
                                               file_table=file_table).items():
            if key[1] in ("HeapQueryInformation", "GetSystemCpuSetInformation"):
                callback = StackArgumentService(callback, 1)
            for address in memory_addresses.get(key[1], ()):
                cpu.replace_service(address, callback)
    file_close = None
    if file_table is not None:
        table = file_table
        cpu.files = table
        file_callbacks = file_services(table, memory, set_last_error=last_error_setter,
                                       current_directory_record=(PROCESS_PARAMS_BASE + 0x38,
                                                                 PROCESS_DIRECTORY_ADDRESS) if file_tree else None)
        file_close = file_callbacks[("kernel32.dll", "CloseHandle")]
        for key, callback in file_callbacks.items():
            if key[1] == "DuplicateHandle":
                continue  # shared object-table routing installed below
            if key[1] in ("CreateFileW", "CreateFileA"):
                callback = StackArgumentService(callback, 3)
            elif key[1] in ("GetVolumeInformationW", "GetVolumeInformationA",
                            "GetVolumeInformationByHandleW"):
                callback = StackArgumentService(callback, 4)
            elif key[1] in ("CreateFileMappingW", "MapViewOfFileEx",
                            "FindFirstFileExW", "FindFirstFileExA", "SearchPathW", "SearchPathA",
                            "LockFileEx", "OpenFileById"):
                callback = StackArgumentService(callback, 2)
            elif key[1] in ("CreateFile2", "ReadFile", "LockFile", "UnlockFile", "UnlockFileEx", "MapViewOfFile",
                            "GetDiskFreeSpaceW", "GetDiskFreeSpaceA"):
                callback = StackArgumentService(callback, 1)
            for address in file_addresses.get(key[1], ()):
                cpu.replace_service(address, callback)
    if duplicate_addresses and (win32_sync or file_table is not None):
        def duplicate_object(handle):
            # A live sync object selects its own table, including an
            # unsupported thread completion. No fall-through on rejection.
            if event_table is not None and event_table.get(handle) is not None:
                return event_table.duplicate(handle)
            if file_table is not None:
                return file_table.duplicate(handle)
            return 0, ERROR_INVALID_HANDLE

        duplicate_callback = StackArgumentService(duplicate_handle_service(
            memory, duplicate_object, set_last_error=last_error_setter), 3)
        for address in duplicate_addresses:
            cpu.replace_service(address, duplicate_callback)
    if close_addresses and (win32_threads or win32_sync or files is not None):
        def close_handle(handle, *_args):
            # Handle spaces are disjoint. A rejected close (e.g. active
            # waiter) must not fall through to a different object table.
            if event_table is not None and event_table.get(handle) is not None:
                return event_table.close(handle)
            if win32_threads and handle in cpu.scheduler.thread_handles:
                return cpu.scheduler.close_thread_handle(handle, event_table)
            if win32_threads and cpu.toolhelp.in_namespace(handle):
                result = cpu.toolhelp.close(handle)
                if not result:
                    last_error_setter(ERROR_INVALID_HANDLE)
                return result
            return file_close(handle) if file_close is not None else 0

        for address in close_addresses:
            cpu.replace_service(address, close_handle)
    return cpu
