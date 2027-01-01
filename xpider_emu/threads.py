"""Cooperative round-robin scheduling for synthetic guest threads.

The runtime has one interpreter and no preemption inside an instruction. A
thread runs for a fixed quantum of instructions and then the scheduler swaps
its register state for the next runnable thread. Priority metadata does not change the quantum or runnable order. There is no
real parallelism: two threads never execute
at the same instant, but shared memory interleaves deterministically.
"""

from .cpu import SYNTHETIC_LOGICAL_PROCESSORS
from .memory import Memory, MemoryFault


QUANTUM_STEPS = 2000
# Synthetic clock: one instruction is one microsecond.
TICKS_PER_MILLISECOND = 1000
THREAD_STACK_SIZE = 0x40000
THREAD_STACK_PAGE = 0x1000
MAX_THREAD_STACK_SIZE = 0x100000
THREAD_ENTRY_FRAME_BYTES = 0x28  # return slot + Win64 home space
THREAD_STACK_BASE = 0x7FFB00000000
THREAD_TEB_BASE = 0x7FFB10000000
THREAD_TEB_SIZE = 0x2000
THREAD_EXIT_ADDRESS = 0x7FFB20000000
MAX_THREADS = 8
THREAD_HANDLE_BASE = 0x10000
CURRENT_PROCESS = (1 << 64) - 1
CURRENT_THREAD = (1 << 64) - 2
SYNTHETIC_PROCESS_ID = 0x1234
MAIN_THREAD_ID = 1
CLIENT_PROCESS_OFFSET = 0x40
CLIENT_THREAD_OFFSET = 0x48
STILL_ACTIVE = 259
CREATE_SUSPENDED = 4
MAX_SUSPEND_COUNT = 127  # bounded synthetic suspend counter
RESUME_FAILED = 0xFFFFFFFF
LAST_ERROR_OFFSET = 0x68  # DWORD in the synthetic TEB
ERROR_INVALID_HANDLE = 6
ERROR_NOT_ENOUGH_MEMORY = 8
ERROR_INVALID_PARAMETER = 87
# Descriptive process class and conventional thread-relative priority.
# These values never participate in cooperative scheduling.
NORMAL_PRIORITY_CLASS = 0x20
REALTIME_PRIORITY_CLASS = 0x100
PROCESS_PRIORITY_BASE = {0x40: 4, 0x4000: 6, NORMAL_PRIORITY_CLASS: 8,
                         0x8000: 10, 0x80: 13, REALTIME_PRIORITY_CLASS: 24}
THREAD_PRIORITIES = frozenset((-15, -2, -1, 0, 1, 2, 15))

# Only the descriptive memory-priority information class is supported.
MEMORY_PRIORITY_CLASS = 0
MEMORY_PRIORITY_NORMAL = 5
MEMORY_PRIORITIES = frozenset(range(1, MEMORY_PRIORITY_NORMAL + 1))
THREAD_PRIORITY_ERROR_RETURN = 0x7FFFFFFF
# The only valid affinity in the single-logical-processor guest.
THREAD_AFFINITY_MASK = (1 << SYNTHETIC_LOGICAL_PROCESSORS) - 1
GROUP_AFFINITY_RECORD = THREAD_AFFINITY_MASK.to_bytes(8, "little") + bytes(8)
# x64 PROCESSOR_NUMBER: WORD group, BYTE number, BYTE reserved.
IDEAL_PROCESSOR_RECORD = bytes(4)
MAXIMUM_PROCESSORS = 64  # Win64 SDK query sentinel, not the guest processor count
IDEAL_PROCESSOR_FAILED = 0xFFFFFFFF
# A fixed epoch, not the host wall clock. FILETIME counts 100 ns units.
FILETIME_EPOCH = 116444736000000000  # 1970-01-01 UTC
FILETIME_PER_TICK = 10
FILETIME_MAX = (1 << 64) - 1
THREAD_SYMBOLS = frozenset(("CreateThread", "GetCurrentThread", "GetCurrentThreadId",
                            "GetThreadId", "GetExitCodeThread", "GetThreadTimes", "ExitThread", "CloseHandle",
                            "GetCurrentThreadStackLimits",
                            "GetLastError", "SetLastError", "GetCurrentProcess",
                            "GetCurrentProcessId", "GetProcessId", "GetProcessIdOfThread", "GetProcessTimes",
                            "GetProcessHandleCount", "GetProcessIoCounters", "GetThreadIOPendingFlag",
                            "GetSystemTimes", "QueryProcessCycleTime", "QueryThreadCycleTime",
                            "SuspendThread", "ResumeThread", "GetThreadPriority", "SetThreadPriority",
                            "GetThreadPriorityBoost", "SetThreadPriorityBoost",
                            "GetProcessPriorityBoost", "SetProcessPriorityBoost",
                            "GetThreadInformation", "SetThreadInformation",
                            "GetProcessInformation", "SetProcessInformation",
                            "GetPriorityClass", "SetPriorityClass",
                            "GetThreadGroupAffinity", "SetThreadGroupAffinity", "SetThreadAffinityMask",
                            "GetThreadIdealProcessorEx", "SetThreadIdealProcessorEx",
                            "SetThreadIdealProcessor"))


def thread_stack_extent(requested: int) -> int | None:
    """Bound and page-round an explicit synthetic stack backing request."""
    if type(requested) is not int or not 0 <= requested <= MAX_THREAD_STACK_SIZE:
        return None
    if requested == 0:
        return THREAD_STACK_SIZE
    return (requested + THREAD_STACK_PAGE - 1) & ~(THREAD_STACK_PAGE - 1)


def thread_base_priority(priority_class: int, relative: int) -> int:
    if relative == -15:
        return 16 if priority_class == REALTIME_PRIORITY_CLASS else 1
    if relative == 15:
        return 31 if priority_class == REALTIME_PRIORITY_CLASS else 15
    return PROCESS_PRIORITY_BASE[priority_class] + relative


class ThreadExit(Exception):
    """Terminate only the calling synthetic thread, without a guest return."""

    def __init__(self, code: int) -> None:
        self.code = code & 0xFFFFFFFF
        super().__init__(self.code)


class ThreadState:
    """The architectural state of one synthetic thread."""

    def __init__(self) -> None:
        self.regs: dict[str, int] = {}
        self.flags: dict[str, bool] = {}
        self.xmm: dict[str, int] = {}
        self.ymm_high: dict[int, int] = {}
        self.rip = 0
        self.gs_base = 0
        self.halted = False
        self.halt_notified = False
        self.exit_code: int | None = None
        self.blocked = False
        self.suspend_count = 0
        self.sleeping_until: int | None = None
        self.waiting_until: int | None = None
        self.creation_tick = 0
        self.exit_tick: int | None = None
        self.execution_ticks = 0
        self.priority = 0  # normal relative priority, not inherited from the creator
        self.priority_boost_disabled = False
        self.memory_priority = MEMORY_PRIORITY_NORMAL
        self.memory_priority_override = False
        self.description = b""  # guest WCHAR units, independently assigned
        self.stack_bounds: tuple[int, int] | None = None  # immutable allocation geometry

    def base_priority(self, priority_class: int) -> int:
        return thread_base_priority(priority_class, self.priority)

    @property
    def runnable(self) -> bool:
        return not (self.halted or self.blocked or self.suspend_count)

    def capture(self, cpu) -> None:
        self.regs = dict(cpu.regs)
        self.flags = dict(cpu.flags)
        self.xmm = dict(cpu.xmm)
        self.ymm_high = dict(cpu.ymm_high)
        self.rip = cpu.rip
        self.gs_base = cpu.gs_base
        self.halted = cpu.halted
        self.blocked = getattr(cpu, "blocked", False)

    def restore(self, cpu) -> None:
        cpu.regs.update(self.regs)
        cpu.flags.update(self.flags)
        cpu.xmm.update(self.xmm)
        cpu.ymm_high.update(self.ymm_high)
        cpu.rip = self.rip
        cpu.gs_base = self.gs_base
        cpu.halted = self.halted
        cpu.blocked = self.blocked


class Scheduler:
    """Round-robin scheduler over threads that share one interpreter."""

    def __init__(self, memory: Memory, cpu, *,
                 main_stack_bounds: tuple[int, int] | None = None) -> None:
        self.memory = memory
        self.cpu = cpu
        self.threads: list[ThreadState] = []
        self.index = 0
        self._next_stack = THREAD_STACK_BASE
        self._next_teb = THREAD_TEB_BASE
        self._halt_notifiers: dict[int, object] = {}
        self._halt_observers = []
        self._clock_observers = []
        self.thread_handles: dict[int, int] = {}
        self._yield_requested = False
        self.idle_ticks = 0
        self.priority_class = NORMAL_PRIORITY_CLASS
        self.memory_priority = MEMORY_PRIORITY_NORMAL
        self.priority_boost_disabled = False
        self.adopt_current()
        self.threads[0].stack_bounds = main_stack_bounds

    def adopt_current(self) -> None:
        """Record the running CPU as the first thread."""
        thread = ThreadState()
        thread.priority_boost_disabled = self.priority_boost_disabled
        thread.memory_priority = self.memory_priority
        thread.capture(self.cpu)
        thread.creation_tick = self.cpu.tsc
        self.threads.append(thread)

    def create_thread(self, start: int, parameter: int = 0,
                      return_address: int = 0, *, start_suspended: bool = False,
                      stack_size: int = 0) -> int:
        """Prepare a bounded fully backed synthetic stack and its own TEB."""
        size = thread_stack_extent(stack_size)
        if (type(start) is not int or not 0 < start <= CURRENT_PROCESS
                or type(return_address) is not int or not 0 <= return_address <= CURRENT_PROCESS
                or type(parameter) is not int or size is None
                or len(self.threads) >= MAX_THREADS):
            return 0
        stack = self._next_stack
        top = stack + size
        teb = self._next_teb
        # The scheduler does not allocate the page between successive
        # stacks. No demand commitment or real guard-page semantics.
        # On quota/collision failure, do not consume either address or ID.
        stack_token = None
        try:
            stack_token = self.memory.map(stack, size, "rw")
            self.memory.map(teb, THREAD_TEB_SIZE, "rw")
        except (MemoryError, ValueError):
            if stack_token is not None:
                self.memory.unmap(stack, size, token=stack_token)
            return 0
        self._next_stack = top + THREAD_STACK_PAGE
        self._next_teb += THREAD_TEB_SIZE

        thread = ThreadState()
        thread.stack_bounds = stack, top
        thread.priority_boost_disabled = self.priority_boost_disabled
        thread.memory_priority = self.memory_priority
        thread.capture(self.cpu)          # inherit the current register file
        thread.creation_tick = self.cpu.tsc
        thread.regs["rcx"] = parameter & ((1 << 64) - 1)
        # RSP is 8 mod 16; the worker may spill into all four home slots.
        thread.regs["rsp"] = top - THREAD_ENTRY_FRAME_BYTES
        thread.rip = start
        thread.gs_base = teb
        thread.halted = False
        thread.blocked = False
        thread.suspend_count = int(start_suspended)
        if return_address:
            self.memory.write(thread.regs["rsp"],
                              return_address.to_bytes(8, "little"))
        self.threads.append(thread)
        return len(self.threads)

    def describe_thread_environment(self, handle: int, peb_base: int) -> None:
        """Fill the thread's TEB with the fields handlers expect."""
        index = (handle - 1) & 0xFF
        if index <= 0 or index >= len(self.threads):
            return
        thread = self.threads[index]
        teb = thread.gs_base

        def put(offset: int, value: int, size: int = 8) -> None:
            self.memory.write(teb + offset, value.to_bytes(size, "little"))

        put(0x00, (1 << 64) - 1)                       # ExceptionList
        low, high = thread.stack_bounds
        put(0x08, high)                              # StackBase
        put(0x10, low)                               # StackLimit
        put(0x30, teb)                                 # Self
        put(CLIENT_PROCESS_OFFSET, SYNTHETIC_PROCESS_ID)
        put(CLIENT_THREAD_OFFSET, index + MAIN_THREAD_ID)
        put(0x58, 0)                                   # ThreadLocalStoragePointer
        put(0x60, peb_base)                            # ProcessEnvironmentBlock
        put(LAST_ERROR_OFFSET, 0, 4)                   # LastErrorValue

    def account_dispatch(self) -> None:
        """Charge one synthetic microsecond to the thread starting a step."""
        self.threads[self.index].execution_ticks += 1

    def advance_idle(self, deadline: int) -> None:
        """Charge only actual scheduler jumps, never a wrap or external clock edit."""
        delta = max(0, deadline - self.cpu.tsc)
        self.idle_ticks += delta
        self.cpu.tsc += delta

    def switch(self) -> bool:
        """Move to the next runnable thread; return False when all finished."""
        current = self.threads[self.index]
        current.capture(self.cpu)
        if current.halted and not current.halt_notified:
            current.halt_notified = True
            if current.exit_tick is None:
                current.exit_tick = self.cpu.tsc
            if current.exit_code is None:
                current.exit_code = current.regs["rax"] & 0xFFFFFFFF
            # Ownership cleanup must precede the completion signal, and it
            # cannot depend on whether a thread still has an open handle.
            for observer in self._halt_observers:
                observer(self.index)
            notifier = self._halt_notifiers.pop(self.index, None)
            if notifier is not None:
                notifier()
        if len(self.threads) == 1:
            return current.runnable
        for offset in range(1, len(self.threads)):
            index = (self.index + offset) % len(self.threads)
            candidate = self.threads[index]
            if candidate.runnable:
                self.index = index
                candidate.restore(self.cpu)
                return True
        return current.runnable

    def exit_current(self, code: int) -> None:
        """Record an explicit DWORD exit before the next scheduling boundary."""
        current = self.threads[self.index]
        current.exit_code = code & 0xFFFFFFFF
        if current.exit_tick is None:
            current.exit_tick = self.cpu.tsc
        current.sleeping_until = None
        current.waiting_until = None
        self.cpu.blocked = False
        self.cpu.halted = True

    def close_thread_handle(self, handle: int, events=None) -> int:
        """Invalidate an issued handle, without altering the worker's lifetime."""
        if handle not in self.thread_handles:
            return 0
        if events is not None:
            return events.close(handle)
        del self.thread_handles[handle]
        return 1

    def add_halt_observer(self, callback) -> None:
        """Observe every thread's first halt, independently of its handle."""
        self._halt_observers.append(callback)

    def add_clock_observer(self, poll, next_deadline) -> None:
        """Register a bounded timed-object source with the virtual scheduler."""
        self._clock_observers.append((poll, next_deadline))

    def set_halt_notifier(self, index: int, callback) -> None:
        """Run ``callback`` once when the thread at ``index`` halts."""
        self._halt_notifiers[index] = callback

    def block_current(self) -> None:
        """Mark the running thread blocked before a switch."""
        self.cpu.blocked = True
        self.threads[self.index].blocked = True

    def other_runnable(self) -> bool:
        """Whether any other thread could run right now."""
        return any(thread.runnable
                   for index, thread in enumerate(self.threads)
                   if index != self.index)

    def request_yield(self) -> bool:
        """End this quantum after the current instruction or service returns."""
        if not self.other_runnable():
            return False
        self._yield_requested = True
        return True

    def take_yield(self) -> bool:
        requested = self._yield_requested
        self._yield_requested = False
        return requested

    def sleep_current(self, milliseconds: int | None) -> None:
        """Suspend the current thread until a deadline, or indefinitely."""
        thread = self.threads[self.index]
        thread.sleeping_until = (None if milliseconds is None else
                                 self.cpu.tsc + milliseconds * TICKS_PER_MILLISECOND)
        self.block_current()
        self.switch()

    def wake_sleepers(self, now: int) -> bool:
        """Wake blocked threads whose sleep or object-wait deadline elapsed."""
        woke = False
        for index, thread in enumerate(self.threads):
            if thread.halted or not thread.blocked:
                continue
            if any(deadline is not None and now >= deadline
                   for deadline in (thread.sleeping_until, thread.waiting_until)):
                self.wake(index)
                woke = True
        for poll, _ in self._clock_observers:
            if poll(now):
                woke = True
        return woke

    def next_deadline(self) -> int | None:
        """Earliest thread or timed-object deadline, if one exists."""
        deadlines = [deadline for thread in self.threads
                     if thread.blocked and not thread.halted
                     for deadline in (thread.sleeping_until, thread.waiting_until)
                     if deadline is not None]
        for _, next_deadline in self._clock_observers:
            deadline = next_deadline()
            if deadline is not None:
                deadlines.append(deadline)
        return min(deadlines) if deadlines else None

    def all_blocked(self) -> bool:
        """Whether unfinished threads remain but none can run."""
        return (any(not thread.halted for thread in self.threads)
                and not any(thread.runnable for thread in self.threads))

    def wake(self, index: int) -> None:
        """Mark a blocked thread runnable again."""
        if 0 <= index < len(self.threads):
            self.threads[index].blocked = False
            if index == self.index:
                self.cpu.blocked = False


def make_create_thread(scheduler: Scheduler, peb_base: int, return_address: int,
                       events=None):
    """Return a CreateThread-shaped callback for the service registry.

    Security attributes are ignored. Stack requests are bounded and
    fully backed. Creation accepts immediate or initially suspended
    execution and an optional DWORD output ID. Thread
    handles remain distinct from event and file handle ranges.
    """
    def fail(error):
        scheduler.memory.write(scheduler.cpu.gs_base + LAST_ERROR_OFFSET,
                               error.to_bytes(4, "little"))
        return 0

    def create_thread(_attributes=0, stack_size=0, start=0, parameter=0,
                      flags=0, thread_id_ptr=0, *_rest):
        flags &= 0xFFFFFFFF
        if (flags not in (0, CREATE_SUSPENDED) or not start
                or thread_stack_extent(stack_size) is None):
            return fail(ERROR_INVALID_PARAMETER)
        if thread_id_ptr:
            try:
                scheduler.memory.check_write(thread_id_ptr, 4)
            except MemoryFault:
                return fail(ERROR_INVALID_PARAMETER)
        if events is not None and not events.can_add():
            return fail(ERROR_NOT_ENOUGH_MEMORY)
        thread_id = scheduler.create_thread(start, parameter, return_address,
                                            start_suspended=bool(flags & CREATE_SUSPENDED),
                                            stack_size=stack_size)
        if not thread_id:
            return fail(ERROR_NOT_ENOUGH_MEMORY)
        scheduler.describe_thread_environment(thread_id, peb_base)
        handle = THREAD_HANDLE_BASE + thread_id
        scheduler.thread_handles[handle] = thread_id - 1
        if events is not None:
            events.add_thread(handle)
            scheduler.set_halt_notifier(
                thread_id - 1,
                lambda event_handle=handle: events.signal_thread(event_handle))
        if thread_id_ptr:
            scheduler.memory.write(thread_id_ptr, thread_id.to_bytes(4, "little"))
        return handle
    return create_thread


def thread_services(scheduler=None, peb_base=0, return_address=0, events=None, *,
                    additional_handle_count=lambda: 0, read_io_counters=lambda: (0, 0)):
    """Return preflight placeholders or services bound to the synthetic scheduler."""
    if scheduler is None:
        return {("kernel32.dll", name): lambda *_args: 0 for name in THREAD_SYMBOLS}

    def thread_index(handle):
        if handle == CURRENT_THREAD:
            return scheduler.index
        # Only handles issued by the guest CreateThread path are valid.
        return scheduler.thread_handles.get(handle)

    def get_last_error(*_args):
        return int.from_bytes(scheduler.memory.read(
            scheduler.cpu.gs_base + LAST_ERROR_OFFSET, 4), "little")

    def set_last_error(code=0, *_args):
        scheduler.memory.write(scheduler.cpu.gs_base + LAST_ERROR_OFFSET,
                               (code & 0xFFFFFFFF).to_bytes(4, "little"))
        return 0  # VOID service; the synthetic ABI needs an integer result.

    def get_current_thread_stack_limits(low=0, high=0, *_args):
        bounds = scheduler.threads[scheduler.index].stack_bounds
        if (bounds is None or not all(type(p) is int and p > 0 for p in (low, high))
                or abs(low - high) < 8):
            return set_last_error(ERROR_INVALID_PARAMETER)
        try:
            scheduler.memory.check_write(low, 8)
            scheduler.memory.check_write(high, 8)
        except MemoryFault:
            return set_last_error(ERROR_INVALID_PARAMETER)
        for pointer, value in zip((low, high), bounds):
            scheduler.memory.write(pointer, value.to_bytes(8, "little"))
        return 0  # VOID; preserve last error on success.

    def get_thread_id(handle, *_args):
        index = thread_index(handle)
        if index is None:
            set_last_error(ERROR_INVALID_HANDLE)
            return 0
        return index + MAIN_THREAD_ID

    def get_process_id(handle, *_args):
        if handle != CURRENT_PROCESS:
            set_last_error(ERROR_INVALID_HANDLE)
            return 0
        return SYNTHETIC_PROCESS_ID

    def get_process_handle_count(handle=0, output=0, *_args):
        if type(handle) is not int or handle != CURRENT_PROCESS:
            set_last_error(ERROR_INVALID_HANDLE)
            return 0
        if type(output) is not int or not 0 < output <= (1 << 64)-4:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        # The scheduler owns issued thread handles. Their wait-object
        # registrations must not count as another reference.
        count = len(scheduler.thread_handles) + additional_handle_count()
        if events is not None:
            count += events.ordinary_handle_count()
        try:
            scheduler.memory.write(output, count.to_bytes(4, "little"))
        except MemoryFault:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        return 1

    def get_process_io_counters(handle=0, output=0, *_args):
        if type(handle) is not int or handle != CURRENT_PROCESS:
            set_last_error(ERROR_INVALID_HANDLE)
            return 0
        if type(output) is not int or not 0 < output <= (1 << 64)-48:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        # Only explicitly completed synchronous ReadFile requests are
        # counted. Other, write and transfer counters stay zero; this is
        # not host accounting or an asynchronous I/O manager.
        operations, transferred = read_io_counters()
        record = b"".join(v.to_bytes(8, "little")
                          for v in (operations, 0, 0, transferred, 0, 0))
        try:
            scheduler.memory.write(output, record)
        except MemoryFault:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        return 1

    def get_thread_io_pending(handle=0, output=0, *_args):
        if type(handle) is not int or thread_index(handle) is None:
            set_last_error(ERROR_INVALID_HANDLE)
            return 0
        if type(output) is not int or not 0 < output <= (1 << 64)-4:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        # A checked explicit-position read still completes synchronously.
        # Sleeping or waiting on a synthetic object is not I/O pending.
        try:
            scheduler.memory.write(output, bytes(4))
        except MemoryFault:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        return 1

    def get_process_id_of_thread(handle, *_args):
        if thread_index(handle) is None:
            set_last_error(ERROR_INVALID_HANDLE)
            return 0
        return SYNTHETIC_PROCESS_ID

    def suspend_thread(handle, *_args):
        index = thread_index(handle)
        if index is None or scheduler.threads[index].halted:
            set_last_error(ERROR_INVALID_HANDLE)
            return RESUME_FAILED
        thread = scheduler.threads[index]
        previous = thread.suspend_count
        if previous == MAX_SUSPEND_COUNT:
            set_last_error(ERROR_INVALID_PARAMETER)
            return RESUME_FAILED
        # Do not switch inside the callback: the service must first return
        # to its caller, even if it is suspending the currently running thread.
        thread.suspend_count += 1
        return previous

    def resume_thread(handle, *_args):
        index = thread_index(handle)
        if index is None or scheduler.threads[index].halted:
            set_last_error(ERROR_INVALID_HANDLE)
            return RESUME_FAILED
        thread = scheduler.threads[index]
        previous = thread.suspend_count
        if previous:
            thread.suspend_count -= 1
        return previous

    def get_thread_priority(handle, *_args):
        index = thread_index(handle)
        if index is None:
            set_last_error(ERROR_INVALID_HANDLE)
            return THREAD_PRIORITY_ERROR_RETURN
        # The signed Win32 int result is carried in the low DWORD.
        return scheduler.threads[index].priority & 0xFFFFFFFF

    def set_thread_priority(handle, priority, *_args):
        index = thread_index(handle)
        if index is None or (scheduler.cpu.halted if index == scheduler.index
                             else scheduler.threads[index].halted):
            set_last_error(ERROR_INVALID_HANDLE)
            return 0
        priority &= 0xFFFFFFFF
        if priority & 0x80000000:
            priority -= 1 << 32
        if priority not in THREAD_PRIORITIES:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        scheduler.threads[index].priority = priority
        return 1

    def get_priority_class(handle=0, *_args):
        if type(handle) is not int or handle != CURRENT_PROCESS:
            set_last_error(ERROR_INVALID_HANDLE)
            return 0
        return scheduler.priority_class

    def set_priority_class(handle=0, priority=0, *_args):
        if type(handle) is not int or handle != CURRENT_PROCESS:
            set_last_error(ERROR_INVALID_HANDLE)
            return 0
        if type(priority) is not int or not 0 <= priority < 1 << 64:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        priority &= 0xFFFFFFFF
        if priority not in PROCESS_PRIORITY_BASE:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        scheduler.priority_class = priority
        return 1

    def boost_target(handle, *, mutating=False):
        index = thread_index(handle) if type(handle) is int else None
        if index is None or (mutating and (scheduler.cpu.halted if index == scheduler.index
                                           else scheduler.threads[index].halted)):
            set_last_error(ERROR_INVALID_HANDLE)
            return None
        return scheduler.threads[index]

    def write_boost(output, disabled):
        if type(output) is not int or not 0 < output <= (1 << 64)-4:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        try:
            scheduler.memory.write(output, int(disabled).to_bytes(4, "little"))
        except MemoryFault:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        return 1

    def boost_value(value):
        if type(value) is not int or not 0 <= value < 1 << 64:
            set_last_error(ERROR_INVALID_PARAMETER)
            return None
        return bool(value & 0xFFFFFFFF)

    def get_thread_priority_boost(handle=0, output=0, *_args):
        thread = boost_target(handle)
        return 0 if thread is None else write_boost(output, thread.priority_boost_disabled)

    def set_thread_priority_boost(handle=0, disable=0, *_args):
        thread = boost_target(handle, mutating=True)
        if thread is None:
            return 0
        disabled = boost_value(disable)
        if disabled is None:
            return 0
        thread.priority_boost_disabled = disabled
        return 1

    def get_process_priority_boost(handle=0, output=0, *_args):
        if type(handle) is not int or handle != CURRENT_PROCESS:
            set_last_error(ERROR_INVALID_HANDLE)
            return 0
        return write_boost(output, scheduler.priority_boost_disabled)

    def set_process_priority_boost(handle=0, disable=0, *_args):
        if type(handle) is not int or handle != CURRENT_PROCESS:
            set_last_error(ERROR_INVALID_HANDLE)
            return 0
        disabled = boost_value(disable)
        if disabled is None:
            return 0
        # The process setting becomes the default for future workers and
        # resets every live thread's override, including suspended workers
        # or those whose reference has been closed. Do not edit history.
        scheduler.priority_boost_disabled = disabled
        for index, thread in enumerate(scheduler.threads):
            if not (scheduler.cpu.halted if index == scheduler.index else thread.halted):
                thread.priority_boost_disabled = disabled
        return 1

    def memory_priority_span(info_class, pointer, size):
        if (type(info_class) is not int or not 0 <= info_class < 1 << 64
                or info_class & 0xFFFFFFFF != MEMORY_PRIORITY_CLASS
                or type(size) is not int or not 0 <= size < 1 << 64
                or size & 0xFFFFFFFF != 4
                or type(pointer) is not int or not 0 < pointer <= (1 << 64)-4):
            set_last_error(ERROR_INVALID_PARAMETER)
            return False
        return True

    def write_memory_priority(info_class, output, size, priority):
        if not memory_priority_span(info_class, output, size):
            return 0
        try:
            scheduler.memory.write(output, priority.to_bytes(4, "little"))
        except MemoryFault:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        return 1

    def read_memory_priority(info_class, source, size):
        if not memory_priority_span(info_class, source, size):
            return None
        try:
            priority = int.from_bytes(scheduler.memory.read(source, 4), "little")
        except MemoryFault:
            set_last_error(ERROR_INVALID_PARAMETER)
            return None
        if priority not in MEMORY_PRIORITIES:
            set_last_error(ERROR_INVALID_PARAMETER)
            return None
        return priority

    def get_thread_information(handle=0, info_class=0, output=0, size=0, *_args):
        thread = boost_target(handle)
        return 0 if thread is None else write_memory_priority(info_class, output, size, thread.memory_priority)

    def set_thread_information(handle=0, info_class=0, source=0, size=0, *_args):
        thread = boost_target(handle, mutating=True)
        if thread is None:
            return 0
        priority = read_memory_priority(info_class, source, size)
        if priority is None:
            return 0
        thread.memory_priority = priority
        thread.memory_priority_override = True
        return 1

    def get_process_information(handle=0, info_class=0, output=0, size=0, *_args):
        if type(handle) is not int or handle != CURRENT_PROCESS:
            set_last_error(ERROR_INVALID_HANDLE)
            return 0
        return write_memory_priority(info_class, output, size, scheduler.memory_priority)

    def set_process_information(handle=0, info_class=0, source=0, size=0, *_args):
        if type(handle) is not int or handle != CURRENT_PROCESS:
            set_last_error(ERROR_INVALID_HANDLE)
            return 0
        priority = read_memory_priority(info_class, source, size)
        if priority is None:
            return 0
        # The model treats a process change as a new default for future
        # and currently inherited live threads; explicit overrides and
        # exited history remain unchanged.
        scheduler.memory_priority = priority
        for index, thread in enumerate(scheduler.threads):
            if (not thread.memory_priority_override
                    and not (scheduler.cpu.halted if index == scheduler.index else thread.halted)):
                thread.memory_priority = priority
        return 1

    def affinity_target(handle, *, mutating=False):
        index = thread_index(handle)
        if index is None or (mutating and (scheduler.cpu.halted if index == scheduler.index
                                           else scheduler.threads[index].halted)):
            set_last_error(ERROR_INVALID_HANDLE)
            return False
        return True

    def write_group_affinity(output):
        if type(output) is not int or output <= 0:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        try:
            scheduler.memory.write(output, GROUP_AFFINITY_RECORD)
        except MemoryFault:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        return 1

    def get_thread_group_affinity(handle, output, *_args):
        if not affinity_target(handle):
            return 0
        return write_group_affinity(output)

    def set_thread_group_affinity(handle, source, previous=0, *_args):
        if not affinity_target(handle, mutating=True):
            return 0
        if type(source) is not int or source <= 0:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        try:
            # Snapshot all sixteen bytes before touching an optional,
            # potentially aliased output. Only group zero, mask one and
            # zero reserved words are supported in the fixed topology.
            record = scheduler.memory.read(source, len(GROUP_AFFINITY_RECORD))
        except MemoryFault:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        if record != GROUP_AFFINITY_RECORD:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        return write_group_affinity(previous) if previous != 0 else 1

    def set_thread_affinity_mask(handle, mask, *_args):
        if not affinity_target(handle, mutating=True):
            return 0
        if type(mask) is not int or mask != THREAD_AFFINITY_MASK:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        # The previous mask is necessarily the same fixed mask. There is
        # no host affinity operation or change to the round-robin policy.
        return THREAD_AFFINITY_MASK

    def write_ideal_processor(output):
        if type(output) is not int or output <= 0:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        try:
            scheduler.memory.write(output, IDEAL_PROCESSOR_RECORD)
        except MemoryFault:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        return 1

    def get_thread_ideal_processor_ex(handle, output, *_args):
        if not affinity_target(handle):
            return 0
        return write_ideal_processor(output)

    def set_thread_ideal_processor_ex(handle, source, previous=0, *_args):
        if not affinity_target(handle, mutating=True):
            return 0
        if type(source) is not int or source <= 0:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        try:
            # Snapshot before an aliased output, including the reserved byte.
            record = scheduler.memory.read(source, len(IDEAL_PROCESSOR_RECORD))
        except MemoryFault:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        if record != IDEAL_PROCESSOR_RECORD:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        return write_ideal_processor(previous) if previous != 0 else 1

    def set_thread_ideal_processor(handle, processor, *_args):
        # The x64 MAXIMUM_PROCESSORS sentinel is a query, not a new
        # ideal processor. Like other queries it can inspect a retained
        # worker handle; setting a preference requires a live thread.
        number = processor & 0xFFFFFFFF if type(processor) is int else None
        if not affinity_target(handle, mutating=(number != MAXIMUM_PROCESSORS)):
            return IDEAL_PROCESSOR_FAILED
        if number not in (0, MAXIMUM_PROCESSORS):
            set_last_error(ERROR_INVALID_PARAMETER)
            return IDEAL_PROCESSOR_FAILED
        # Zero is both the sole valid processor and the previous ideal.
        # This has no effect on scheduler state.
        return 0

    def get_exit_code(handle, pointer, *_args):
        index = thread_index(handle)
        if index is None:
            set_last_error(ERROR_INVALID_HANDLE)
            return 0
        if not pointer:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        code = scheduler.threads[index].exit_code
        try:
            scheduler.memory.write(pointer, (STILL_ACTIVE if code is None else code)
                                   .to_bytes(4, "little"))
        except MemoryFault:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        return 1

    def write_times(pointers, creation_tick, exit_tick, execution_ticks):
        # The four fixed-size outputs must be independently writable.
        if (not all(type(p) is int and p > 0 for p in pointers)
                or any(abs(a - b) < 8 for i, a in enumerate(pointers)
                       for b in pointers[i+1:])):
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        try:
            for pointer in pointers:
                scheduler.memory.check_write(pointer, 8)
        except MemoryFault:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        creation_time = min(FILETIME_MAX, FILETIME_EPOCH + creation_tick * FILETIME_PER_TICK)
        exit_time = (0 if exit_tick is None else
                     min(FILETIME_MAX, FILETIME_EPOCH + exit_tick * FILETIME_PER_TICK))
        user_time = min(FILETIME_MAX, execution_ticks * FILETIME_PER_TICK)
        # The runtime has no kernel/user mode split: charge all dispatches
        # to synthetic user time, never an idle clock jump.
        for pointer, value in zip(pointers, (creation_time, exit_time, 0, user_time)):
            scheduler.memory.write(pointer, value.to_bytes(8, "little"))
        return 1

    def get_thread_times(handle, created, exited, kernel, user, *_args):
        index = thread_index(handle)
        if index is None:
            set_last_error(ERROR_INVALID_HANDLE)
            return 0
        thread = scheduler.threads[index]
        return write_times((created, exited, kernel, user), thread.creation_tick,
                           thread.exit_tick, thread.execution_ticks)

    def get_process_times(handle, created, exited, kernel, user, *_args):
        if handle != CURRENT_PROCESS:
            set_last_error(ERROR_INVALID_HANDLE)
            return 0
        threads = scheduler.threads
        # Closing a handle does not discard its execution history. Main
        # thread exit is not process exit while any worker remains alive.
        exit_tick = (max(t.exit_tick for t in threads)
                     if all(t.exit_tick is not None for t in threads) else None)
        return write_times((created, exited, kernel, user), threads[0].creation_tick,
                           exit_tick, sum(t.execution_ticks for t in threads))

    def write_cycle_time(output, ticks):
        # A cycle here is one recorded synthetic dispatch, not a host CPU
        # counter or the elapsed virtual clock. Saturate the raw count,
        # independently of the FILETIME conversion used by Get*Times.
        if type(output) is not int or not 0 < output <= (1 << 64)-8:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        try:
            scheduler.memory.write(output, min(FILETIME_MAX, ticks).to_bytes(8, "little"))
        except MemoryFault:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        return 1

    def query_thread_cycle_time(handle=0, output=0, *_args):
        index = thread_index(handle) if type(handle) is int else None
        if index is None:
            set_last_error(ERROR_INVALID_HANDLE)
            return 0
        return write_cycle_time(output, scheduler.threads[index].execution_ticks)

    def query_process_cycle_time(handle=0, output=0, *_args):
        if type(handle) is not int or handle != CURRENT_PROCESS:
            set_last_error(ERROR_INVALID_HANDLE)
            return 0
        return write_cycle_time(output, sum(t.execution_ticks for t in scheduler.threads))

    def get_system_times(idle=0, kernel=0, user=0, *_args):
        # Windows permits any of the three outputs to be omitted. In
        # this one-processor synthetic system no kernel instructions or
        # other processes exist, so kernel time consists of idle time.
        pointers = (idle, kernel, user)
        if any(type(p) is not int or p < 0 for p in pointers):
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        present = [p for p in pointers if p]
        if any(abs(a-b) < 8 for i, a in enumerate(present) for b in present[i+1:]):
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        try:
            for pointer in present:
                scheduler.memory.check_write(pointer, 8)
        except MemoryFault:
            set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        idle_time = min(FILETIME_MAX, scheduler.idle_ticks * FILETIME_PER_TICK)
        user_time = min(FILETIME_MAX, FILETIME_PER_TICK *
                        sum(t.execution_ticks for t in scheduler.threads))
        for pointer, value in zip(pointers, (idle_time, idle_time, user_time)):
            if pointer:
                scheduler.memory.write(pointer, value.to_bytes(8, "little"))
        return 1

    def exit_thread(code, *_args):
        raise ThreadExit(code)

    callbacks = {
        "CreateThread": make_create_thread(scheduler, peb_base, return_address, events),
        "GetCurrentThread": lambda *_args: CURRENT_THREAD,
        "GetCurrentThreadId": lambda *_args: scheduler.index + MAIN_THREAD_ID,
        "GetCurrentThreadStackLimits": get_current_thread_stack_limits,
        "GetThreadId": get_thread_id,
        "GetCurrentProcess": lambda *_args: CURRENT_PROCESS,
        "GetCurrentProcessId": lambda *_args: SYNTHETIC_PROCESS_ID,
        "GetProcessId": get_process_id,
        "GetProcessTimes": get_process_times,
        "GetProcessHandleCount": get_process_handle_count,
        "GetProcessIoCounters": get_process_io_counters,
        "GetThreadIOPendingFlag": get_thread_io_pending,
        "GetSystemTimes": get_system_times,
        "QueryProcessCycleTime": query_process_cycle_time,
        "QueryThreadCycleTime": query_thread_cycle_time,
        "GetProcessIdOfThread": get_process_id_of_thread,
        "SuspendThread": suspend_thread,
        "ResumeThread": resume_thread,
        "GetExitCodeThread": get_exit_code,
        "GetThreadTimes": get_thread_times,
        "GetThreadPriority": get_thread_priority,
        "SetThreadPriority": set_thread_priority,
        "GetPriorityClass": get_priority_class,
        "SetPriorityClass": set_priority_class,
        "GetThreadPriorityBoost": get_thread_priority_boost,
        "SetThreadPriorityBoost": set_thread_priority_boost,
        "GetProcessPriorityBoost": get_process_priority_boost,
        "GetThreadInformation": get_thread_information,
        "SetThreadInformation": set_thread_information,
        "GetProcessInformation": get_process_information,
        "SetProcessInformation": set_process_information,
        "SetProcessPriorityBoost": set_process_priority_boost,
        "GetThreadGroupAffinity": get_thread_group_affinity,
        "SetThreadGroupAffinity": set_thread_group_affinity,
        "SetThreadAffinityMask": set_thread_affinity_mask,
        "GetThreadIdealProcessorEx": get_thread_ideal_processor_ex,
        "SetThreadIdealProcessorEx": set_thread_ideal_processor_ex,
        "SetThreadIdealProcessor": set_thread_ideal_processor,
        "ExitThread": exit_thread,
        "GetLastError": get_last_error,
        "SetLastError": set_last_error,
        "CloseHandle": lambda handle, *_args: scheduler.close_thread_handle(handle, events),
    }
    return {("kernel32.dll", name): callback for name, callback in callbacks.items()}
