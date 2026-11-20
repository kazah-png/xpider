"""Explicit synthetic host functions for the experimental x64 interpreter.

These hooks implement only a small integer subset of the Windows x64 calling
convention. They are not Windows or Xbox services and never invoke host code
unless the caller explicitly registers a trusted Python callback.
"""

from collections.abc import Callable

from .cpu import CPU, CPUError, MASK64


HostCallback = Callable[[int, int, int, int], int]


class HostServiceError(CPUError):
    """A synthetic host call has an invalid ABI state or result."""


class HostServiceCPU(CPU):
    """CPU with explicitly registered integer-only host call targets.

    A service dispatch counts as one CPU step. Register values RCX, RDX, R8
    and R9 are passed as unsigned 64-bit integers, and the returned integer
    goes to RAX. The callee returns using the address at the top of the guest
    stack. Floating-point, stack arguments and guest-memory access through
    callbacks are deliberately outside this small interface.
    """

    def __init__(self, memory, rip: int = 0) -> None:
        super().__init__(memory, rip)
        self._services: dict[int, HostCallback] = {}

    def register_service(self, address: int, callback: HostCallback) -> None:
        if not isinstance(address, int) or isinstance(address, bool) or not 0 <= address <= MASK64:
            raise ValueError("invalid host service address")
        if not callable(callback):
            raise TypeError("host service must be callable")
        if address in self._services:
            raise ValueError("host service address already registered")
        self._services[address] = callback

    def step(self) -> None:
        if self.halted:
            raise CPUError("CPU is halted")
        callback = self._services.get(self.rip)
        if callback is None:
            super().step()
            return

        rsp = self.regs["rsp"]
        if rsp & 15 != 8:
            raise HostServiceError("host call stack is not aligned for Windows x64")
        # Check both the return address and the caller-provided 32-byte home
        # area before invoking a callback or altering the emulated registers.
        return_address = int.from_bytes(self.memory.read(rsp, 8), "little")
        self.memory.check_write(rsp + 8, 32)
        args = tuple(self.regs[name] for name in ("rcx", "rdx", "r8", "r9"))
        try:
            result = callback(*args)
        except Exception as exc:
            raise HostServiceError(f"host service at {self.rip:#x} failed: {exc}") from exc
        if not isinstance(result, int) or isinstance(result, bool) or not 0 <= result <= MASK64:
            raise HostServiceError("host service result must be an unsigned 64-bit integer")
        self.regs["rax"] = result
        self.regs["rsp"] = (rsp + 8) & MASK64
        self.rip = return_address
