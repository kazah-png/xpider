"""Explicit synthetic host functions for the experimental x64 interpreter.

These hooks implement only a small integer subset of the Windows x64 calling
convention. They are not Windows or Xbox services and never invoke host code
unless the caller explicitly registers a trusted Python callback.
"""

from collections.abc import Callable
from dataclasses import dataclass

from .cpu import CPU, CPUError, MASK64, StepLimitExceeded
from .memory import Memory, MemoryFault
from .sync import Blocked
from .threads import QUANTUM_STEPS, ThreadExit


HostCallback = Callable[[int, int, int, int], int]
MAX_GUEST_MEMORY_ACCESS = 1024 * 1024


class GuestMemory:
    """Limited guest-memory access for an explicitly registered service.

    Every operation is limited to one MiB and obeys guest mapping and access
    permissions. This interface is for trusted Python callbacks, not a Python
    sandbox. Writes performed by a callback are not rolled back if it fails.
    """

    def __init__(self, memory: Memory) -> None:
        self.__memory = memory

    @staticmethod
    def _check_size(size: int) -> None:
        if not isinstance(size, int) or isinstance(size, bool) or not 0 <= size <= MAX_GUEST_MEMORY_ACCESS:
            raise ValueError("guest memory access exceeds limit or has invalid size")

    def read(self, address: int, size: int) -> bytes:
        self._check_size(size)
        return self.__memory.read(address, size)

    def write(self, address: int, data: bytes) -> None:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("guest memory data must be bytes-like")
        view = memoryview(data)
        self._check_size(view.nbytes)
        self.__memory.write(address, view.tobytes())


@dataclass(frozen=True)
class GuestMemoryService:
    """Mark a trusted callback as accepting guest memory before its arguments.

    Instances are callable so they can also be supplied in the import-service
    registry. The CPU passes a GuestMemory followed by RCX, RDX, R8 and R9.
    """

    callback: Callable[[GuestMemory, int, int, int, int], int]

    def __post_init__(self) -> None:
        if not callable(self.callback):
            raise TypeError("guest memory service must be callable")

    def __call__(self, memory: GuestMemory, a: int, b: int, c: int, d: int) -> int:
        return self.callback(memory, a, b, c, d)


@dataclass(frozen=True)
class StackArgumentService:
    """Opt a trusted integer callback into a fixed number of stack arguments."""

    callback: Callable[..., int]
    count: int

    def __post_init__(self) -> None:
        if not callable(self.callback):
            raise TypeError("stack argument service must be callable")
        if type(self.count) is not int or not 1 <= self.count <= 4:
            raise ValueError("stack argument count must be between one and four")

    def __call__(self, *args: int) -> int:
        return self.callback(*args)


class HostServiceError(CPUError):
    """A synthetic host call has an invalid ABI state or result."""


class GuestExit(Exception):
    """Request that an explicitly registered service terminate the guest.

    This is a synthetic process-lifecycle signal, not a Windows or Xbox API.
    The exit code must be an unsigned 32-bit integer.
    """

    def __init__(self, exit_code: int) -> None:
        if (not isinstance(exit_code, int) or isinstance(exit_code, bool)
                or not 0 <= exit_code <= 0xFFFFFFFF):
            raise ValueError("guest exit code must be an unsigned 32-bit integer")
        self.exit_code = exit_code
        super().__init__(exit_code)


class HostServiceCPU(CPU):
    """CPU with explicitly registered integer-only host call targets.

    A service dispatch counts as one CPU step. Register values RCX, RDX, R8
    and R9 are passed as unsigned 64-bit integers, and the returned integer
    goes to RAX. The callee returns using the address at the top of the guest
    stack. Wrap a callback in GuestMemoryService to opt into guest-memory
    access. A trusted callback can raise GuestExit to halt the guest and record
    its exit code without returning to the guest caller. ThreadExit instead
    terminates only the scheduled thread without returning.
    StackArgumentService can opt into one to four additional integer
    arguments after the home area. Floating-point
    arguments remain unsupported.

    An optional one-shot exit hook runs after the guest halts normally, which
    lets the PE runner invoke process-detach callbacks outside the instruction
    budget of the main program. It is not called when a step limit or a fault
    ends the run.
    """

    def __init__(self, memory, rip: int = 0) -> None:
        super().__init__(memory, rip)
        self._services: dict[int, HostCallback | GuestMemoryService | StackArgumentService] = {}
        self.exit_code: int | None = None
        # Optional one-shot callable executed after the guest halts normally.
        # It returns the number of extra steps it ran; the runner uses it for
        # TLS process-detach callbacks.
        self.exit_hook: Callable[[], int] | None = None
        # Optional handler for guest faults. It returns True when it resumed
        # execution (for example after a structured exception handler), which
        # makes run() continue instead of propagating the error.
        self.fault_hook: Callable[[BaseException], bool] | None = None
        # Optional cooperative scheduler; when set, run() switches threads
        # every QUANTUM_STEPS instructions.
        self.scheduler = None
        # Set when a service suspends this thread; the scheduler treats
        # the thread as not runnable until it is woken.
        self.blocked = False

    def _run_scheduled(self, max_steps: int) -> int:
        """Interpret one instruction at a time at cooperative boundaries."""
        scheduler = self.scheduler
        steps = quantum = 0
        while True:
            if (self.halted or self.blocked or quantum >= QUANTUM_STEPS
                    or scheduler.threads[scheduler.index].suspend_count):
                quantum = 0
                while not scheduler.switch():
                    if not scheduler.all_blocked():
                        return steps
                    deadline = scheduler.next_deadline()
                    if deadline is None:
                        raise CPUError("every guest thread is blocked")
                    # An idle guest does not retire any instructions. Advance
                    # only its virtual clock to the next timed wakeup.
                    self.tsc = max(self.tsc, deadline)
                    scheduler.wake_sleepers(self.tsc)
                    # A timed wait may have ended while its thread is still
                    # suspended. Continue to the next deadline, if any.
            if steps >= max_steps:
                raise StepLimitExceeded(f"execution exceeded {max_steps} instructions")
            index = scheduler.index
            try:
                self.step()
            except (CPUError, MemoryFault) as exc:
                hook = self.fault_hook
                if hook is None or not hook(exc):
                    raise
                continue
            steps += 1
            quantum = quantum + 1 if scheduler.index == index else 0
            woke = scheduler.wake_sleepers(self.tsc)
            if scheduler.take_yield() or woke:
                # A voluntary yield or timed wake ends the current quantum.
                quantum = QUANTUM_STEPS

    def run(self, max_steps: int = 100_000) -> int:
        if max_steps <= 0:
            raise StepLimitExceeded(f"execution exceeded {max_steps} instructions")
        if self.scheduler is not None:
            steps = self._run_scheduled(max_steps)
        else:
            steps = 0
            while True:
                remaining = max_steps - steps
                if remaining <= 0:
                    raise StepLimitExceeded(
                        f"execution exceeded {max_steps} instructions")
                try:
                    steps += super().run(max_steps=remaining)
                except StepLimitExceeded:
                    raise StepLimitExceeded(
                        f"execution exceeded {max_steps} instructions")
                except (CPUError, MemoryFault) as exc:
                    hook = self.fault_hook
                    if hook is None or not hook(exc):
                        raise
                    continue
                break
        hook = self.exit_hook
        if hook is not None:
            self.exit_hook = None
            steps += hook()
        return steps

    def replace_service(self, address: int,
                        callback: HostCallback | GuestMemoryService | StackArgumentService) -> None:
        """Point an already registered service address at a new callback."""
        if address not in self._services:
            raise ValueError("host service address is not registered")
        if not callable(callback):
            raise TypeError("host service must be callable")
        self._services[address] = callback

    def register_service(self, address: int, callback: HostCallback | GuestMemoryService | StackArgumentService) -> None:
        if not isinstance(address, int) or isinstance(address, bool) or not 0 <= address <= MASK64:
            raise ValueError("invalid host service address")
        if not callable(callback):
            raise TypeError("host service must be callable")
        if address in self._services:
            raise ValueError("host service address already registered")
        self._services[address] = callback

    def _step_impl(self) -> None:
        # CPU.step has already advanced the synthetic instruction clock.
        # Charge before dispatch because a blocking service can switch
        # to a different thread from inside the callback.
        if self.scheduler is not None:
            self.scheduler.account_dispatch()
        callback = self._services.get(self.rip)
        if callback is None:
            super()._step_impl()
            return

        rsp = self.regs["rsp"]
        if rsp & 15 != 8:
            raise HostServiceError("host call stack is not aligned for Windows x64")
        # Check both the return address and the caller-provided 32-byte home
        # area before invoking a callback or altering the emulated registers.
        self.memory.read(rsp, 8)
        self.memory.check_write(rsp + 8, 32)
        args = tuple(self.regs[name] for name in ("rcx", "rdx", "r8", "r9"))
        if isinstance(callback, StackArgumentService):
            raw = self.memory.read(rsp + 40, callback.count * 8)
            args += tuple(int.from_bytes(raw[i:i + 8], "little")
                          for i in range(0, len(raw), 8))
        try:
            if isinstance(callback, GuestMemoryService):
                result = callback(GuestMemory(self.memory), *args)
            else:
                result = callback(*args)
        except GuestExit as exc:
            self.exit_code = exc.exit_code
            self.halted = True
            return
        except ThreadExit as exc:
            if self.scheduler is None:
                raise HostServiceError("thread exit requires a scheduler") from exc
            self.scheduler.exit_current(exc.code)
            return
        except Blocked:
            # The service already flagged the thread and switched away; this
            # CPU now holds another thread, so leave its state untouched. The
            # blocked thread re-runs the same call when it is woken.
            return
        except Exception as exc:
            raise HostServiceError(f"host service at {self.rip:#x} failed: {exc}") from exc
        if not isinstance(result, int) or isinstance(result, bool) or not 0 <= result <= MASK64:
            raise HostServiceError("host service result must be an unsigned 64-bit integer")
        # A service can legitimately modify guest memory, including the saved
        # return address. Like RET, read the return target at return time.
        return_address = int.from_bytes(self.memory.read(rsp, 8), "little")
        self.regs["rax"] = result
        self.regs["rsp"] = (rsp + 8) & MASK64
        self.rip = return_address
