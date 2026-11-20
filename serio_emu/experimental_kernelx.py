"""Small, opt-in Xbox ERA service experiments; not a console implementation.

GetConsoleType follows the behavior in the MIT-licensed SlimEra reference:
https://github.com/XWine1/SlimEra/blob/397807a9563f62b56cf7aaea9809b6fa635ba651/kernelx.cpp
https://github.com/XWine1/SlimEra/blob/397807a9563f62b56cf7aaea9809b6fa635ba651/era.h
SlimEra forwards GetCommandLineW to the Windows API; this experiment uses
explicit synthetic guest data rather than the host process command line:
https://learn.microsoft.com/en-us/windows/win32/api/processenv/nf-processenv-getcommandlinew
SlimEra also forwards GetLastError and SetLastError to Kernel32:
https://learn.microsoft.com/en-us/windows/win32/api/errhandlingapi/nf-errhandlingapi-getlasterror
https://learn.microsoft.com/en-us/windows/win32/api/errhandlingapi/nf-errhandlingapi-setlasterror
SlimEra forwards GetCurrentProcessId and GetCurrentThreadId to Kernel32:
https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-getcurrentprocessid
https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-getcurrentthreadid
Copyright (c) 2025 XWine1. See third_party/SlimEra.LICENSE for the MIT license.
"""

from dataclasses import dataclass

from .host_services import GuestMemoryService
from .memory import Memory, MemoryFault
from .startup_data import MAX_COMMAND_LINE_BYTES, MAX_ENVIRONMENT_BYTES, StartupData


CONSOLE_TYPE_XBOX_ONE = 1


def _get_console_type(_rcx: int, _rdx: int, _r8: int, _r9: int) -> int:
    """Return SlimEra's experimental Xbox One console type constant."""
    return CONSOLE_TYPE_XBOX_ONE


class CommandLineW:
    """Explicitly bind a process's synthetic command line after CPU creation.

    Pass this object to ``kernelx_services`` before creating the CPU, then
    call ``bind(startup, cpu.memory)`` with data mapped by ``map_startup_data``.
    Binding is one-shot and validates a read-only guest mapping. No host
    command-line information is read. This is not a Windows PEB.
    """

    def __init__(self) -> None:
        self._address = None
        self._contents = None

    def bind(self, startup: StartupData, memory: Memory) -> None:
        if self._address is not None:
            raise ValueError("command line is already bound")
        if not isinstance(startup, StartupData) or not isinstance(memory, Memory):
            raise TypeError("binding requires StartupData and guest Memory")
        address, size = startup.command_line_address, startup.command_line_size
        env_address, env_size = startup.environment_address, startup.environment_size
        if (any(not isinstance(value, int) or isinstance(value, bool)
                for value in (address, size, env_address, env_size))
                or address <= 0 or address % 2 or size < 2 or size % 2
                or size > MAX_COMMAND_LINE_BYTES or env_address != address + size
                or env_size < 4 or env_size % 2 or env_size > MAX_ENVIRONMENT_BYTES
                or env_address + env_size > 1 << 64):
            raise ValueError("invalid startup data descriptor")
        data = memory.read(address, size + env_size)
        command, environment = data[:size], data[size:]
        if command[-2:] != b"\0\0" or environment[-4:] != b"\0\0\0\0":
            raise ValueError("startup data is not terminated")
        try:
            decoded = command[:-2].decode("utf-16-le")
        except UnicodeDecodeError as exc:
            raise ValueError("command line is not valid UTF-16LE") from exc
        if "\0" in decoded:
            raise ValueError("command line contains an embedded NUL")
        try:
            memory.check_write(address, size + env_size)
        except MemoryFault:
            pass
        else:
            raise ValueError("startup data must be read-only")
        self._address = address
        self._contents = command

    def __call__(self, guest, _rcx: int, _rdx: int, _r8: int, _r9: int) -> int:
        if self._address is None:
            raise ValueError("command line has not been bound")
        if guest.read(self._address, len(self._contents)) != self._contents:
            raise ValueError("bound command line is absent or changed in guest memory")
        return self._address


class LastError:
    """An explicitly supplied last-error value for one simulated thread.

    The initial zero is a synthetic choice. This does not implement threads,
    a TEB, or error updates by other APIs. Create a separate context for each
    simulated thread; no host thread-local state is consulted or changed.
    """

    def __init__(self) -> None:
        self._value = 0

    def get(self, _rcx: int, _rdx: int, _r8: int, _r9: int) -> int:
        return self._value

    def set(self, rcx: int, _rdx: int, _r8: int, _r9: int) -> int:
        self._value = rcx & 0xFFFFFFFF
        # Windows specifies a void return; zero satisfies the callback
        # interface and must not be relied upon as guest-visible API behavior.
        return 0


@dataclass(frozen=True)
class GuestIdentity:
    """Explicit process and thread IDs for a single simulated execution.

    IDs are not drawn from the host. Callers are responsible for choosing
    unique IDs if modeling multiple live processes or threads; no scheduler,
    process manager, or guest thread lifecycle is implemented here.
    """

    process_id: int
    thread_id: int

    def __post_init__(self) -> None:
        for value in (self.process_id, self.thread_id):
            if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 0xFFFFFFFF:
                raise ValueError("guest identifiers must be unsigned 32-bit integers")

    def get_process_id(self, _rcx: int, _rdx: int, _r8: int, _r9: int) -> int:
        return self.process_id

    def get_thread_id(self, _rcx: int, _rdx: int, _r8: int, _r9: int) -> int:
        return self.thread_id


def kernelx_services(*, command_line: CommandLineW | None = None,
                     last_error: LastError | None = None,
                     identity: GuestIdentity | None = None) -> dict[tuple[str, str], object]:
    """Create an opt-in service registry for supported experimental ERA imports.

    This is not automatically registered by the PE runner or command line. It
    does not provide the remaining kernelx APIs or establish compatibility.
    """
    services = {("kernelx.dll", "GetConsoleType"): _get_console_type}
    if command_line is not None:
        if not isinstance(command_line, CommandLineW):
            raise TypeError("command_line must be a CommandLineW binding")
        services[("kernelx.dll", "GetCommandLineW")] = GuestMemoryService(command_line)
    if last_error is not None:
        if not isinstance(last_error, LastError):
            raise TypeError("last_error must be a LastError context")
        services[("kernelx.dll", "GetLastError")] = last_error.get
        services[("kernelx.dll", "SetLastError")] = last_error.set
    if identity is not None:
        if not isinstance(identity, GuestIdentity):
            raise TypeError("identity must be a GuestIdentity context")
        services[("kernelx.dll", "GetCurrentProcessId")] = identity.get_process_id
        services[("kernelx.dll", "GetCurrentThreadId")] = identity.get_thread_id
    return services
