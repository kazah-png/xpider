"""Synthetic kernel wait objects for the cooperative thread model.

Events, mutexes, semaphores, timers and thread completions share one handle table. Waiting does not spin:
a service that cannot proceed flags the calling thread blocked, hands the
interpreter to another thread and re-runs the same call when woken, so object
state is always checked live. A finite wait retains its original virtual
clock deadline across every retry. Zero polls, INFINITE has no deadline.
"""

from dataclasses import dataclass, field
from functools import partial

from .handle_services import duplicate_handle_service
from .memory import MemoryFault
from .threads import (THREAD_HANDLE_BASE, TICKS_PER_MILLISECOND,
                      ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER,
                      FILETIME_EPOCH, FILETIME_PER_TICK)


WAIT_OBJECT_0 = 0
WAIT_ABANDONED_0 = 0x80
WAIT_TIMEOUT = 0x102
WAIT_FAILED = 0xFFFFFFFF
INFINITE = 0xFFFFFFFF
MAX_OBJECTS = 24
MAX_HANDLES_PER_WAIT = 16
MAX_SEMAPHORE_COUNT = 0x7FFFFFFF
ERROR_NOT_ENOUGH_MEMORY = 8
ERROR_FILE_NOT_FOUND = 2
ERROR_ALREADY_EXISTS = 183
MAX_OBJECT_NAME_UNITS = 259
ERROR_NOT_OWNER = 288
ERROR_TOO_MANY_POSTS = 298
ERROR_TIMEOUT = 1460


def _valid_semaphore_counts(initial: int, maximum: int) -> bool:
    return (type(initial) is int and type(maximum) is int
            and 0 <= initial <= maximum <= MAX_SEMAPHORE_COUNT and maximum > 0)


def _signed_long(value: int) -> int:
    value &= 0xFFFFFFFF
    return value - (1 << 32) if value & (1 << 31) else value


class Blocked(Exception):
    """Raised by a service to suspend the calling thread until it is woken."""


@dataclass
class WaitObject:
    """Common base: tracks the threads waiting on this object."""

    waiters: set[int] = field(default_factory=set)

    def can_acquire(self, index: int) -> bool:
        raise NotImplementedError

    def acquire(self, index: int) -> None:
        raise NotImplementedError


@dataclass
class Event(WaitObject):
    manual_reset: bool = False
    signaled: bool = False

    def can_acquire(self, index: int) -> bool:
        return self.signaled

    def acquire(self, index: int) -> None:
        if not self.manual_reset:
            self.signaled = False


@dataclass
class WaitableTimer(WaitObject):
    """Relative or absolute manual/auto-reset timer, in virtual microseconds."""

    manual_reset: bool = False
    signaled: bool = False
    deadline: int | None = None
    period_ticks: int = 0

    def can_acquire(self, index: int) -> bool:
        return self.signaled

    def acquire(self, index: int) -> None:
        if not self.manual_reset:
            self.signaled = False


@dataclass
class ThreadCompletion(WaitObject):
    """A permanently signaled wait object after a worker terminates."""

    signaled: bool = False

    def can_acquire(self, index: int) -> bool:
        return self.signaled

    def acquire(self, index: int) -> None:
        pass


@dataclass
class Mutex(WaitObject):
    owner: int | None = None
    recursion: int = 0
    abandoned: bool = False

    def can_acquire(self, index: int) -> bool:
        return self.owner is None or self.owner == index

    def acquire(self, index: int) -> None:
        if self.owner == index:
            self.recursion += 1
        else:
            self.owner = index
            self.recursion = 1
            self.abandoned = False

    def abandon(self, index: int) -> bool:
        if self.owner != index:
            return False
        self.owner = None
        self.recursion = 0
        self.abandoned = True
        return True

    def release(self, index: int) -> bool:
        if self.owner != index:
            return False
        self.recursion -= 1
        if self.recursion <= 0:
            self.owner = None
            self.recursion = 0
        return True


@dataclass
class Semaphore(WaitObject):
    count: int = 0
    maximum: int = 0

    def can_acquire(self, index: int) -> bool:
        return self.count > 0

    def acquire(self, index: int) -> None:
        self.count -= 1


CRITICAL_SECTION_BYTES = 40
MAX_CRITICAL_SECTIONS = 64
MAX_CRITICAL_RECURSION = 0x7FFFFFFF
CRITICAL_SECTION_SYMBOLS = (
    "InitializeCriticalSection", "InitializeCriticalSectionAndSpinCount",
    "InitializeCriticalSectionEx", "EnterCriticalSection",
    "TryEnterCriticalSection", "LeaveCriticalSection", "DeleteCriticalSection",
)


@dataclass
class CriticalSection(Mutex):
    """Address-keyed recursive lock, never an object in the handle table."""

    poisoned: bool = False
    condition_waiters: set[int] = field(default_factory=set)


class CriticalSections:
    """Bounded opaque guest critical sections, with no host locks or spinning."""

    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.memory = getattr(scheduler, "memory", None)
        self.objects: dict[int, CriticalSection] = {}
        self.srw_locks = None
        self.conditions = None
        scheduler.add_halt_observer(self.thread_halted)

    def valid_span(self, address: int) -> bool:
        if (self.memory is None or type(address) is not int
                or address <= 0 or address % 8):
            return False
        if self.srw_locks is not None and any(
                address <= lock < address + CRITICAL_SECTION_BYTES
                for lock in self.srw_locks.objects):
            return False
        if self.conditions is not None and self.conditions.overlaps(address, CRITICAL_SECTION_BYTES):
            return False
        try:
            self.memory.read(address, CRITICAL_SECTION_BYTES)
            self.memory.check_write(address, CRITICAL_SECTION_BYTES)
        except MemoryFault:
            return False
        return True

    def initialize(self, address: int) -> int:
        """Return a synthetic error code, or zero on successful initialization."""
        if (not self.valid_span(address) or any(
                address < other + CRITICAL_SECTION_BYTES
                and other < address + CRITICAL_SECTION_BYTES
                for other in self.objects)):
            return ERROR_INVALID_PARAMETER
        if len(self.objects) >= MAX_CRITICAL_SECTIONS:
            return ERROR_NOT_ENOUGH_MEMORY
        # The guest must treat the storage as opaque. The scheduler owns
        # the live state, not the bytes at this address.
        self.memory.write(address, bytes(CRITICAL_SECTION_BYTES))
        self.objects[address] = CriticalSection()
        return 0

    def _checked(self, address: int) -> CriticalSection:
        if not self.valid_span(address) or address not in self.objects:
            raise ValueError("uninitialized or invalid critical section")
        obj = self.objects[address]
        if obj.poisoned:
            raise ValueError("critical section owner terminated")
        return obj

    def enter(self, address: int, *, blocking: bool) -> int:
        obj = self._checked(address)
        index = self.scheduler.index
        if obj.can_acquire(index):
            if obj.recursion >= MAX_CRITICAL_RECURSION:
                raise ValueError("critical section recursion limit")
            obj.waiters.discard(index)
            obj.acquire(index)
            return 1
        if not blocking:
            return 0
        # Keep the registration even after a wake: another thread may
        # acquire first, and a pending retry must preclude deletion.
        obj.waiters.add(index)
        self.scheduler.block_current()
        self.scheduler.switch()
        raise Blocked()

    def _wake(self, obj: CriticalSection) -> None:
        for index in sorted(obj.waiters):
            self.scheduler.wake(index)

    def leave(self, address: int) -> None:
        obj = self._checked(address)
        if not obj.release(self.scheduler.index):
            raise ValueError("critical section not owned by caller")
        if obj.owner is None:
            self._wake(obj)

    def delete(self, address: int) -> None:
        obj = self._checked(address)
        if obj.owner is not None or obj.waiters or obj.condition_waiters:
            raise ValueError("critical section still owned or awaited")
        del self.objects[address]
        self.memory.write(address, bytes(CRITICAL_SECTION_BYTES))

    def thread_halted(self, index: int) -> None:
        for obj in self.objects.values():
            obj.waiters.discard(index)
            obj.condition_waiters.discard(index)
            if obj.owner == index:
                # Unlike a waitable mutex, critical sections have no
                # abandoned-acquisition result. Undefined guest usage
                # becomes a deterministic diagnostic, not a successful lock.
                obj.poisoned = True
                self._wake(obj)


def critical_section_services(table: CriticalSections, set_last_error=None):
    """Win64 callbacks; invalid void operations fail visibly rather than return."""
    def initialize(address=0, *_args):
        error = table.initialize(address)
        if error:
            raise ValueError(f"critical section initialization failed ({error})")
        return 0

    def initialize_spin(address=0, _spin=0, *_args):
        error = table.initialize(address)
        if error and set_last_error is not None:
            set_last_error(error)
        return int(not error)

    def initialize_ex(address=0, spin=0, flags=0, *_args):
        if flags & 0xFFFFFFFF:
            if set_last_error is not None:
                set_last_error(ERROR_INVALID_PARAMETER)
            return 0
        return initialize_spin(address, spin)

    def enter(address=0, *_args):
        table.enter(address, blocking=True)
        return 0

    def try_enter(address=0, *_args):
        return table.enter(address, blocking=False)

    def leave(address=0, *_args):
        table.leave(address)
        return 0

    def delete(address=0, *_args):
        table.delete(address)
        return 0

    return {("kernel32.dll", name): callback for name, callback in zip(
        CRITICAL_SECTION_SYMBOLS,
        (initialize, initialize_spin, initialize_ex, enter, try_enter, leave, delete))}


SRW_LOCK_BYTES = 8
MAX_LIVE_SRW_LOCKS = 64
SRW_LOCK_SYMBOLS = (
    "InitializeSRWLock", "AcquireSRWLockShared", "AcquireSRWLockExclusive",
    "TryAcquireSRWLockShared", "TryAcquireSRWLockExclusive",
    "ReleaseSRWLockShared", "ReleaseSRWLockExclusive",
)


@dataclass
class SRWLock:
    """Only live ownership and pending retries need an address-keyed record."""

    readers: set[int] = field(default_factory=set)
    writer: int | None = None
    waiters: set[int] = field(default_factory=set)
    condition_waiters: set[int] = field(default_factory=set)
    poisoned: bool = False

    def owns(self, index: int) -> bool:
        return index == self.writer or index in self.readers

    @property
    def idle(self) -> bool:
        return (self.writer is None and not self.readers and not self.waiters
                and not self.condition_waiters and not self.poisoned)


class SRWLocks:
    """Opaque shared/exclusive locks; no host locks, recursion or fairness claim."""

    def __init__(self, scheduler, sections: CriticalSections):
        self.scheduler = scheduler
        self.memory = getattr(scheduler, "memory", None)
        self.sections = sections
        self.conditions = None
        self.objects: dict[int, SRWLock] = {}
        scheduler.add_halt_observer(self.thread_halted)

    def _storage(self, address: int) -> bytes:
        if (self.memory is None or type(address) is not int
                or address <= 0 or address % SRW_LOCK_BYTES
                or any(other <= address < other + CRITICAL_SECTION_BYTES
                       for other in self.sections.objects)
                or (self.conditions is not None
                    and self.conditions.overlaps(address, SRW_LOCK_BYTES))):
            raise ValueError("invalid SRW lock storage")
        try:
            raw = self.memory.read(address, SRW_LOCK_BYTES)
            self.memory.check_write(address, SRW_LOCK_BYTES)
        except MemoryFault as exc:
            raise ValueError("invalid SRW lock storage") from exc
        return raw

    def initialize(self, address: int) -> None:
        self._storage(address)
        if address in self.objects:
            raise ValueError("cannot initialize a live SRW lock")
        self.memory.write(address, bytes(SRW_LOCK_BYTES))

    def _checked(self, address: int) -> SRWLock | None:
        if self._storage(address) != bytes(SRW_LOCK_BYTES):
            raise ValueError("SRW lock not initialized")
        obj = self.objects.get(address)
        if obj is not None and obj.poisoned:
            raise ValueError("SRW lock owner terminated")
        return obj

    def acquire(self, address: int, *, shared: bool, blocking: bool) -> int:
        obj = self._checked(address)
        if obj is None:
            if len(self.objects) >= MAX_LIVE_SRW_LOCKS:
                if not blocking:
                    return 0
                raise ValueError("live SRW lock limit")
            obj = self.objects[address] = SRWLock()
        index = self.scheduler.index
        if obj.owns(index):
            if not blocking:
                return 0
            raise ValueError("SRW lock recursion or conversion is unsupported")
        if obj.writer is None and (shared or not obj.readers):
            obj.waiters.discard(index)
            if shared:
                obj.readers.add(index)
            else:
                obj.writer = index
            return 1
        if not blocking:
            return 0
        # Registrations survive wakeups until successful retry, keeping
        # the storage live. Woken readers/writers recheck ownership.
        obj.waiters.add(index)
        self.scheduler.block_current()
        self.scheduler.switch()
        raise Blocked()

    def _wake(self, obj: SRWLock) -> None:
        for index in sorted(obj.waiters):
            self.scheduler.wake(index)

    def release(self, address: int, *, shared: bool) -> None:
        obj = self._checked(address)
        index = self.scheduler.index
        if obj is None or (index not in obj.readers if shared else obj.writer != index):
            raise ValueError("SRW lock not owned in requested mode")
        if shared:
            obj.readers.remove(index)
        else:
            obj.writer = None
        if obj.writer is None and not obj.readers:
            self._wake(obj)
        if obj.idle:
            del self.objects[address]

    def thread_halted(self, index: int) -> None:
        for address, obj in list(self.objects.items()):
            obj.waiters.discard(index)
            obj.condition_waiters.discard(index)
            if obj.owns(index):
                # SRW locks have no abandoned-ownership result. Treat
                # termination while owning one as invalid guest usage.
                obj.poisoned = True
                self._wake(obj)
            if obj.idle:
                del self.objects[address]


def srw_lock_services(table: SRWLocks):
    def initialize(address=0, *_args):
        table.initialize(address)
        return 0

    def acquire(shared, blocking):
        def service(address=0, *_args):
            result = table.acquire(address, shared=shared, blocking=blocking)
            return 0 if blocking else result
        return service

    def release(shared):
        def service(address=0, *_args):
            table.release(address, shared=shared)
            return 0
        return service

    return {("kernel32.dll", name): callback for name, callback in zip(
        SRW_LOCK_SYMBOLS,
        (initialize, acquire(True, True), acquire(False, True),
         acquire(True, False), acquire(False, False), release(True), release(False)))}


CONDITION_VARIABLE_BYTES = 8
CONDITION_VARIABLE_SYMBOLS = (
    "InitializeConditionVariable", "SleepConditionVariableCS",
    "WakeConditionVariable", "WakeAllConditionVariable", "SleepConditionVariableSRW",
)


@dataclass
class ConditionWait:
    address: int
    section: int
    deadline: int | None
    shared: bool | None = None  # None: critical section; False/True: SRW mode
    error: int | None = None  # None: waiting; zero: notified; ERROR_TIMEOUT: expired


class ConditionVariables:
    """One bounded condition wait per guest thread, with no sticky signal."""

    def __init__(self, scheduler, sections: CriticalSections, srw_locks: SRWLocks):
        self.scheduler = scheduler
        self.memory = getattr(scheduler, "memory", None)
        self.sections = sections
        self.srw_locks = srw_locks
        self.pending: dict[int, ConditionWait] = {}
        scheduler.add_halt_observer(self.thread_halted)

    def overlaps(self, address: int, size: int) -> bool:
        return any(address < wait.address + CONDITION_VARIABLE_BYTES
                   and wait.address < address + size for wait in self.pending.values())

    def _storage(self, address: int) -> bytes:
        if (self.memory is None or type(address) is not int
                or address <= 0 or address % CONDITION_VARIABLE_BYTES
                or address in self.srw_locks.objects
                or any(other <= address < other + CRITICAL_SECTION_BYTES
                       for other in self.sections.objects)):
            raise ValueError("invalid condition variable storage")
        try:
            raw = self.memory.read(address, CONDITION_VARIABLE_BYTES)
            self.memory.check_write(address, CONDITION_VARIABLE_BYTES)
        except MemoryFault as exc:
            raise ValueError("invalid condition variable storage") from exc
        return raw

    def initialize(self, address: int) -> None:
        self._storage(address)
        if self.overlaps(address, CONDITION_VARIABLE_BYTES):
            raise ValueError("condition variable still awaited")
        self.memory.write(address, bytes(CONDITION_VARIABLE_BYTES))

    def _checked(self, address: int) -> None:
        if self._storage(address) != bytes(CONDITION_VARIABLE_BYTES):
            raise ValueError("condition variable not initialized")

    def _finish_wait(self, index: int, wait: ConditionWait, error: int) -> None:
        # A wake or expiry decides the result once. Lock reacquisition is
        # a separate, untimed retry, not another condition wait.
        wait.error = error
        self.scheduler.threads[index].waiting_until = None
        self.scheduler.wake(index)

    def _expired(self, wait: ConditionWait) -> bool:
        return wait.deadline is not None and self.scheduler.cpu.tsc >= wait.deadline

    def wake(self, address: int, *, all_waiters: bool) -> None:
        self._checked(address)
        selected = False
        for index, wait in sorted(self.pending.items()):
            if wait.address != address or wait.error is not None:
                continue
            if self._expired(wait):
                self._finish_wait(index, wait, ERROR_TIMEOUT)
            elif all_waiters or not selected:
                self._finish_wait(index, wait, 0)
                selected = True

    def _checked_lock(self, section: int, shared: bool | None) -> CriticalSection | SRWLock | None:
        return (self.sections._checked(section) if shared is None
                else self.srw_locks._checked(section))

    def _release(self, section: int, shared: bool | None) -> None:
        if shared is None:
            self.sections.leave(section)
        else:
            self.srw_locks.release(section, shared=shared)

    def _acquire(self, section: int, shared: bool | None) -> None:
        if shared is None:
            self.sections.enter(section, blocking=True)
        else:
            self.srw_locks.acquire(section, shared=shared, blocking=True)

    def sleep(self, address: int, section: int, timeout: int, *,
              shared: bool | None = None) -> int:
        """Return a synthetic error code, after reacquiring the original mode."""
        index = self.scheduler.index
        wait = self.pending.get(index)
        if wait is None:
            try:
                self._checked(address)
                obj = self._checked_lock(section, shared)
            except ValueError:
                return ERROR_INVALID_PARAMETER
            if isinstance(obj, CriticalSection):
                owned = obj.owner == index and obj.recursion == 1
            elif isinstance(obj, SRWLock):
                owned = index in obj.readers if shared else obj.writer == index
            else:
                owned = False
            if not owned or type(timeout) is not int or not 0 <= timeout <= INFINITE:
                return ERROR_INVALID_PARAMETER
            if timeout == 0:
                # A nonblocking poll releases and reacquires without a
                # scheduling boundary, so the caller still owns it.
                self._release(section, shared)
                self._acquire(section, shared)
                return ERROR_TIMEOUT
            deadline = (None if timeout == INFINITE else
                        self.scheduler.cpu.tsc + timeout * TICKS_PER_MILLISECOND)
            wait = self.pending[index] = ConditionWait(address, section, deadline, shared)
            obj.condition_waiters.add(index)
            # Register before releasing ownership; neither operation
            # yields the interpreter. No notification can be lost between.
            self.scheduler.threads[index].waiting_until = deadline
            self._release(section, shared)
        else:
            if (address, section, shared) != (wait.address, wait.section, wait.shared):
                raise ValueError("condition wait changed while pending")
            self._checked(address)
            obj = self._checked_lock(section, shared)
            if obj is None:
                raise ValueError("condition lock lost while pending")
            if wait.error is None and self._expired(wait):
                self._finish_wait(index, wait, ERROR_TIMEOUT)
        if wait.error is None:
            self.scheduler.block_current()
            self.scheduler.switch()
            raise Blocked()
        self._acquire(section, shared)
        obj.condition_waiters.discard(index)
        del self.pending[index]
        return wait.error

    def thread_halted(self, index: int) -> None:
        self.pending.pop(index, None)
        # Both lock tables observe termination first. Undefined owner
        # death should diagnose even a condition sleeper with no deadline.
        for waiting, wait in self.pending.items():
            objects = (self.sections.objects if wait.shared is None
                       else self.srw_locks.objects)
            obj = objects.get(wait.section)
            if obj is not None and obj.poisoned:
                self.scheduler.threads[waiting].waiting_until = None
                self.scheduler.wake(waiting)


def condition_variable_services(table: ConditionVariables, set_last_error=None):
    def initialize(address=0, *_args):
        table.initialize(address)
        return 0

    def sleep(address=0, section=0, timeout=0, *_args):
        error = table.sleep(address, section, timeout & 0xFFFFFFFF)
        if error and set_last_error is not None:
            set_last_error(error)
        return int(not error)

    def sleep_srw(address=0, section=0, timeout=0, flags=0, *_args):
        mode = flags & 0xFFFFFFFF
        error = (table.sleep(address, section, timeout & 0xFFFFFFFF, shared=bool(mode))
                 if mode in (0, 1) else ERROR_INVALID_PARAMETER)
        if error and set_last_error is not None:
            set_last_error(error)
        return int(not error)

    def wake(all_waiters):
        def service(address=0, *_args):
            table.wake(address, all_waiters=all_waiters)
            return 0
        return service

    return {("kernel32.dll", name): callback for name, callback in zip(
        CONDITION_VARIABLE_SYMBOLS, (initialize, sleep, wake(False), wake(True), sleep_srw))}


ADDRESS_WAIT_SYMBOLS = ("WaitOnAddress", "WakeByAddressSingle", "WakeByAddressAll")


@dataclass
class AddressWait:
    address: int
    compare: int
    size: int
    timeout: int
    deadline: int | None
    error: int | None = None


class AddressWaits:
    """One pending memory-value wait per guest thread; notifications are FIFO."""

    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.memory = getattr(scheduler, "memory", None)
        # Insertion order represents registration order, independent of
        # thread index. Completed-but-not-returned waits are skipped.
        self.pending: dict[int, AddressWait] = {}
        scheduler.add_halt_observer(self.thread_halted)

    def thread_halted(self, index: int) -> None:
        self.pending.pop(index, None)

    def _expired(self, wait: AddressWait) -> bool:
        return wait.deadline is not None and self.scheduler.cpu.tsc >= wait.deadline

    def _finish(self, index: int, wait: AddressWait, error: int) -> None:
        wait.error = error
        self.scheduler.threads[index].waiting_until = None
        self.scheduler.wake(index)

    def wake(self, address: int, *, all_waiters: bool) -> None:
        # The wake key is an address, not a dereferenced pointer or a
        # byte range. No registration means no signal to remember.
        selected = False
        for index, wait in self.pending.items():
            if wait.address != address or wait.error is not None:
                continue
            if self._expired(wait):
                self._finish(index, wait, ERROR_TIMEOUT)
            elif all_waiters or not selected:
                self._finish(index, wait, 0)
                selected = True

    def wait(self, address: int, compare: int, size: int, timeout: int) -> int:
        """Return a synthetic error code, comparing the original bytes once."""
        index = self.scheduler.index
        wait = self.pending.get(index)
        if wait is None:
            if (self.memory is None or any(type(v) is not int for v in
                    (address, compare, size, timeout))
                    or not address or not compare or size not in (1, 2, 4, 8)
                    or not 0 <= timeout <= INFINITE):
                return ERROR_INVALID_PARAMETER
            try:
                current = self.memory.read(address, size)
                expected = self.memory.read(compare, size)
            except MemoryFault:
                return ERROR_INVALID_PARAMETER
            if current != expected:
                return 0
            if timeout == 0:
                return ERROR_TIMEOUT
            deadline = (None if timeout == INFINITE else
                        self.scheduler.cpu.tsc + timeout * TICKS_PER_MILLISECOND)
            wait = self.pending[index] = AddressWait(address, compare, size, timeout, deadline)
            # Comparing and registering happen in the same interpreter
            # service dispatch, with no possible guest scheduling boundary.
            self.scheduler.threads[index].waiting_until = deadline
        else:
            if (address, compare, size, timeout) != (
                    wait.address, wait.compare, wait.size, wait.timeout):
                self._finish(index, wait, ERROR_INVALID_PARAMETER)
            elif wait.error is None and self._expired(wait):
                self._finish(index, wait, ERROR_TIMEOUT)
        if wait.error is None:
            self.scheduler.block_current()
            self.scheduler.switch()
            raise Blocked()
        del self.pending[index]
        return wait.error


def address_wait_services(table: AddressWaits, set_last_error=None):
    def wait(address=0, compare=0, size=0, timeout=0, *_args):
        error = table.wait(address, compare, size, timeout & 0xFFFFFFFF)
        if error and set_last_error is not None:
            set_last_error(error)
        return int(not error)

    def wake(all_waiters):
        def service(address=0, *_args):
            table.wake(address, all_waiters=all_waiters)
            return 0
        return service

    return {("kernel32.dll", name): callback for name, callback in zip(
        ADDRESS_WAIT_SYMBOLS, (wait, wake(False), wake(True)))}


class EventTable:
    """Handles for synthetic wait objects, one table per runtime."""

    def __init__(self, scheduler) -> None:
        self.scheduler = scheduler
        self._objects: dict[int, WaitObject] = {}
        self._names: dict[bytes, WaitObject] = {}
        # A combined signal/wait can be retried after a cooperative switch.
        # Retain exactly one original argument tuple per blocked thread.
        self._signal_waits: dict[int, tuple[int, int, int]] = {}
        self._next_handle = 1
        self._clock_registered = False
        self.critical_sections = CriticalSections(scheduler)
        self.srw_locks = SRWLocks(scheduler, self.critical_sections)
        self.critical_sections.srw_locks = self.srw_locks
        self.conditions = ConditionVariables(scheduler, self.critical_sections, self.srw_locks)
        self.critical_sections.conditions = self.srw_locks.conditions = self.conditions
        self.address_waits = AddressWaits(scheduler)
        scheduler.add_halt_observer(self.abandon_thread)

    def _unique_objects(self):
        seen = set()
        for obj in self._objects.values():
            if id(obj) not in seen:
                seen.add(id(obj))
                yield obj

    def abandon_thread(self, index: int) -> None:
        """Release all mutex ownership on termination, regardless of recursion."""
        self._signal_waits.pop(index, None)
        for obj in self._unique_objects():
            obj.waiters.discard(index)
            if isinstance(obj, Mutex) and obj.abandon(index):
                self._wake(obj)

    @staticmethod
    def _abandoned(obj: WaitObject) -> bool:
        return isinstance(obj, Mutex) and obj.abandoned

    def ordinary_handle_count(self) -> int:
        """Count references, not distinct objects or thread registrations."""
        return sum(not isinstance(obj, ThreadCompletion) for obj in self._objects.values())

    def can_add(self) -> bool:
        return len(self._objects) < MAX_OBJECTS

    def _add(self, obj: WaitObject) -> int:
        if not self.can_add() or self._next_handle >= THREAD_HANDLE_BASE:
            return 0
        handle = self._next_handle
        self._next_handle += 1
        self._objects[handle] = obj
        return handle

    def named_create(self, kind, name: bytes, create, *, valid=True):
        """Create or acquire a distinct handle for one local named wait object."""
        existing = self._names.get(name)
        if existing is not None:
            if type(existing) is not kind:
                return 0, ERROR_INVALID_HANDLE
            handle = self._add(existing)
            return (handle, ERROR_ALREADY_EXISTS) if handle else (0, ERROR_NOT_ENOUGH_MEMORY)
        if not valid:
            return 0, ERROR_INVALID_PARAMETER
        handle = create()
        if handle:
            self._names[name] = self._objects[handle]
        return (handle, 0) if handle else (0, ERROR_NOT_ENOUGH_MEMORY)

    def named_open(self, kind, name: bytes):
        existing = self._names.get(name)
        if existing is None:
            return 0, ERROR_FILE_NOT_FOUND
        if type(existing) is not kind:
            return 0, ERROR_INVALID_HANDLE
        handle = self._add(existing)
        return (handle, 0) if handle else (0, ERROR_NOT_ENOUGH_MEMORY)

    def create(self, manual_reset: bool = False, signaled: bool = False) -> int:
        return self._add(Event(manual_reset=bool(manual_reset),
                             signaled=bool(signaled)))

    def add_thread(self, handle: int) -> None:
        # The scheduler has already checked capacity. Thread handles occupy
        # a separate range to distinguish them from other kernel objects.
        if not self.can_add() or handle in self._objects:
            raise ValueError("invalid thread handle registration")
        self._objects[handle] = ThreadCompletion()

    def signal_thread(self, handle: int) -> None:
        obj = self._objects.get(handle)
        if isinstance(obj, ThreadCompletion):
            obj.signaled = True
            self._wake(obj)

    def duplicate(self, handle: int) -> tuple[int, int]:
        """Alias a live ordinary wait object; thread completions stay separate."""
        obj = self._objects.get(handle) if type(handle) is int else None
        if not isinstance(obj, (Event, Mutex, Semaphore, WaitableTimer)):
            return 0, ERROR_INVALID_HANDLE
        alias = self._add(obj)
        return (alias, 0) if alias else (0, ERROR_NOT_ENOUGH_MEMORY)

    def close(self, handle: int) -> int:
        """Release one issued handle; refuse a close during a registered wait."""
        obj = self._objects.get(handle)
        if obj is None or obj.waiters:
            return 0
        del self._objects[handle]
        if not any(other is obj for other in self._objects.values()):
            for name, named in self._names.items():
                if named is obj:
                    del self._names[name]
                    break
        if isinstance(obj, ThreadCompletion):
            self.scheduler.thread_handles.pop(handle, None)
        return 1

    def create_mutex(self, initial_owner: bool = False) -> int:
        mutex = Mutex()
        if initial_owner:
            mutex.acquire(self.scheduler.index)
        return self._add(mutex)

    def create_semaphore(self, initial: int = 0, maximum: int = 1) -> int:
        if not _valid_semaphore_counts(initial, maximum):
            return 0
        return self._add(Semaphore(count=initial, maximum=maximum))

    def create_timer(self, manual_reset: bool = False) -> int:
        handle = self._add(WaitableTimer(manual_reset=bool(manual_reset)))
        if handle and not self._clock_registered:
            self.scheduler.add_clock_observer(self.poll_timers, self.next_timer_deadline)
            self._clock_registered = True
        return handle

    def next_timer_deadline(self) -> int | None:
        deadlines = []
        for obj in self._unique_objects():
            if not isinstance(obj, WaitableTimer) or obj.deadline is None:
                continue
            if obj.period_ticks:
                # A repeating signal that is already latched cannot make a
                # blocked wait-all progress. Nor can an unobserved timer or
                # one whose only waiters are suspended revive an idle guest.
                if obj.signaled or not any(
                        self.scheduler.threads[index].blocked
                        and not self.scheduler.threads[index].halted
                        and not self.scheduler.threads[index].suspend_count
                        for index in obj.waiters):
                    continue
            deadlines.append(obj.deadline)
        return min(deadlines) if deadlines else None

    def poll_timers(self, now: int) -> bool:
        """Latch elapsed signals; a periodic timer retains its original phase."""
        if not self._clock_registered:
            return False
        woke = False
        for obj in self._unique_objects():
            if not isinstance(obj, WaitableTimer) or obj.deadline is None or now < obj.deadline:
                continue
            if obj.period_ticks:
                # Skip missed periods arithmetically, never queue multiple
                # signals or round each subsequent deadline from the poll.
                difference = now - obj.deadline
                deadline = obj.deadline + (difference // obj.period_ticks + 1) * obj.period_ticks
                if deadline < 1 << 64:
                    obj.deadline = deadline
                else:
                    obj.deadline = None
                    obj.period_ticks = 0
            else:
                obj.deadline = None
            if not obj.signaled:
                obj.signaled = True
                woke |= bool(obj.waiters)
                self._wake(obj)
        return woke

    def set_timer(self, handle: int, due_100ns: int, period_ms: int = 0) -> int:
        """Arm a signed relative or absolute UTC deadline on the synthetic clock."""
        obj = self._objects.get(handle)
        if (not isinstance(obj, WaitableTimer) or type(due_100ns) is not int
                or not -(1 << 63) <= due_100ns < 1 << 63
                or type(period_ms) is not int or not 0 <= period_ms <= 0x7FFFFFFF):
            return 0
        now = self.scheduler.cpu.tsc
        tick = FILETIME_PER_TICK
        if due_100ns < 0:
            deadline = now + (-due_100ns + tick - 1) // tick
        else:
            # UTC is a fixed epoch plus the same instruction/idle ticks
            # used by clock_services. A past deadline fires at the arm
            # boundary; later periodic expirations retain that phase.
            deadline = max(now, (due_100ns - FILETIME_EPOCH + tick - 1) // tick)
        if deadline >= 1 << 64:
            return 0
        self.poll_timers(now)
        obj.signaled = False
        obj.deadline = deadline
        obj.period_ticks = period_ms * TICKS_PER_MILLISECOND
        if deadline == now:
            self.poll_timers(now)
        return 1

    def cancel_timer(self, handle: int) -> int:
        obj = self._objects.get(handle)
        if not isinstance(obj, WaitableTimer):
            return 0
        self.poll_timers(self.scheduler.cpu.tsc)
        obj.deadline = None           # Do not clear an already signaled timer.
        obj.period_ticks = 0
        return 1

    def get(self, handle: int):
        return self._objects.get(handle)

    def _wake(self, obj: WaitObject) -> None:
        for index in sorted(obj.waiters):
            self.scheduler.wake(index)
        obj.waiters.clear()

    def set(self, handle: int) -> int:
        obj = self._objects.get(handle)
        if not isinstance(obj, Event):
            return 0
        obj.signaled = True
        self._wake(obj)
        return 1

    def reset(self, handle: int) -> int:
        obj = self._objects.get(handle)
        if not isinstance(obj, Event):
            return 0
        obj.signaled = False
        return 1

    def release_mutex(self, handle: int) -> int:
        obj = self._objects.get(handle)
        if not isinstance(obj, Mutex):
            return 0
        if not obj.release(self.scheduler.index):
            return 0
        self._wake(obj)
        return 1

    def release_semaphore(self, handle: int, count: int) -> int | None:
        obj = self._objects.get(handle)
        if (not isinstance(obj, Semaphore) or type(count) is not int
                or not 0 < count <= MAX_SEMAPHORE_COUNT):
            return None
        if obj.count + count > obj.maximum:
            return None
        previous = obj.count
        obj.count += count
        self._wake(obj)
        return previous

    def _clear_waiters(self) -> None:
        for obj in self._unique_objects():
            obj.waiters.discard(self.scheduler.index)

    def _finish(self, result: int) -> int:
        self.scheduler.threads[self.scheduler.index].waiting_until = None
        return result

    def _expired(self) -> bool:
        deadline = self.scheduler.threads[self.scheduler.index].waiting_until
        return deadline is not None and self.scheduler.cpu.tsc >= deadline

    def _block(self, objects, timeout: int) -> None:
        thread = self.scheduler.threads[self.scheduler.index]
        if timeout != INFINITE and thread.waiting_until is None:
            thread.waiting_until = self.scheduler.cpu.tsc + timeout * TICKS_PER_MILLISECOND
        self._clear_waiters()
        for obj in objects:
            obj.waiters.add(self.scheduler.index)
        self.scheduler.block_current()
        self.scheduler.switch()
        raise Blocked()

    def wait(self, handle: int, timeout: int = 0) -> int:
        """Poll once, or suspend the caller when it has to block."""
        self.poll_timers(self.scheduler.cpu.tsc)
        self._clear_waiters()
        obj = self._objects.get(handle)
        if obj is None:
            return self._finish(WAIT_FAILED)
        if self._expired():
            return self._finish(WAIT_TIMEOUT)
        index = self.scheduler.index
        if obj.can_acquire(index):
            result = WAIT_ABANDONED_0 if self._abandoned(obj) else WAIT_OBJECT_0
            obj.acquire(index)
            return self._finish(result)
        if timeout == 0:
            return self._finish(WAIT_TIMEOUT)
        self._block((obj,), timeout)
        return WAIT_TIMEOUT

    def signal_and_wait(self, signal_handle: int, wait_handle: int,
                        timeout: int, alertable: int = 0) -> tuple[int, int]:
        """Signal or release once, then use the existing bounded wait path.

        The cooperative service may re-enter at the same guest CALL after
        switching threads. Only the wait is retried, with its original
        deadline and target. No host handles, APCs or native atomicity.
        """
        index = self.scheduler.index
        pending = self._signal_waits.get(index)

        def fail(error):
            self._signal_waits.pop(index, None)
            self._clear_waiters()
            return self._finish(WAIT_FAILED), error

        if (type(timeout) is not int or not 0 <= timeout <= INFINITE
                or type(alertable) is not int or alertable != 0):
            return fail(ERROR_INVALID_PARAMETER)
        if (type(signal_handle) is not int or not 0 < signal_handle < 1 << 64
                or type(wait_handle) is not int or not 0 < wait_handle < 1 << 64):
            return fail(ERROR_INVALID_HANDLE)
        arguments = (signal_handle, wait_handle, timeout)
        if pending is None:
            signal = self._objects.get(signal_handle)
            target = self._objects.get(wait_handle)
            # Validate both handles and the release preconditions before
            # changing any object. The source cannot be a timer or thread.
            if (not isinstance(signal, (Event, Mutex, Semaphore)) or target is None):
                return fail(ERROR_INVALID_HANDLE)
            if isinstance(signal, Mutex):
                if not self.release_mutex(signal_handle):
                    return fail(ERROR_NOT_OWNER)
            elif isinstance(signal, Semaphore):
                if self.release_semaphore(signal_handle, 1) is None:
                    return fail(ERROR_TOO_MANY_POSTS)
            else:
                self.set(signal_handle)
            self._signal_waits[index] = arguments
        elif pending != arguments:
            # The guest normally re-enters with unchanged register inputs.
            # Do not silently repeat a release if that contract is broken.
            return fail(ERROR_INVALID_PARAMETER)

        result = self.wait(wait_handle, timeout)  # may raise Blocked
        self._signal_waits.pop(index, None)
        return result, ERROR_INVALID_HANDLE if result == WAIT_FAILED else 0

    def wait_multiple(self, handles, wait_all: bool = False, timeout: int = 0) -> int:
        """Wait on several handles; returns the satisfied object's index."""
        self.poll_timers(self.scheduler.cpu.tsc)
        self._clear_waiters()
        handles = tuple(handles)
        if not 0 < len(handles) <= MAX_HANDLES_PER_WAIT or len(set(handles)) != len(handles):
            return self._finish(WAIT_FAILED)
        objects = [self._objects.get(handle) for handle in handles]
        if any(obj is None for obj in objects) or len({id(obj) for obj in objects}) != len(objects):
            return self._finish(WAIT_FAILED)
        if self._expired():
            return self._finish(WAIT_TIMEOUT)
        index = self.scheduler.index
        if wait_all:
            if all(obj.can_acquire(index) for obj in objects):
                result = (WAIT_ABANDONED_0 if any(self._abandoned(obj) for obj in objects)
                          else WAIT_OBJECT_0)
                for obj in objects:
                    obj.acquire(index)
                return self._finish(result)
        else:
            for position, obj in enumerate(objects):
                if obj.can_acquire(index):
                    base = WAIT_ABANDONED_0 if self._abandoned(obj) else WAIT_OBJECT_0
                    obj.acquire(index)
                    return self._finish(base + position)
        if timeout == 0:
            return self._finish(WAIT_TIMEOUT)
        self._block(objects, timeout)
        return WAIT_TIMEOUT


def event_services(table: EventTable, memory=None, *, set_last_error=None):
    """Return the ``(dll, symbol)`` mapping for the synthetic wait API."""
    def fail(code, result=0):
        if set_last_error is not None:
            set_last_error(code)
        return result

    def read_name(pointer, *, wide=True):
        # Keep exact guest UTF-16 code units; the narrow projection
        # accepts only ASCII and widens into the same local namespace.
        if memory is None or type(pointer) is not int or not 0 < pointer < 1 << 64:
            return None
        raw = bytearray()
        width = 2 if wide else 1
        try:
            for i in range(MAX_OBJECT_NAME_UNITS + 1):
                unit = memory.read(pointer + width*i, width)
                if unit == bytes(width):
                    return bytes(raw) if raw else None
                if unit == (b"\\\0" if wide else b"\\") or i == MAX_OBJECT_NAME_UNITS:
                    return None  # no global, local, or private namespace syntax
                if not wide:
                    if unit[0] > 127:
                        return None
                    unit += b"\0"
                raw.extend(unit)
        except MemoryFault:
            return None
        return None

    def create_object(kind, attributes, pointer, create, *, valid=True, wide=True):
        if attributes:
            return fail(ERROR_INVALID_PARAMETER)
        if not pointer:
            if not valid:
                return fail(ERROR_INVALID_PARAMETER)
            return create() or fail(ERROR_NOT_ENOUGH_MEMORY)
        name = read_name(pointer, wide=wide)
        if name is None:
            return fail(ERROR_INVALID_PARAMETER)
        # Existing objects retain their creation parameters. New invalid
        # semaphore counts cannot create an object, even at capacity.
        handle, error = table.named_create(kind, name, create, valid=valid)
        return fail(error, handle)  # named creation sets 0 or ALREADY_EXISTS

    def open_object(kind, all_access, access=0, inherit=0, pointer=0, *_rest, wide=True):
        # Only the existing complete modeled access mask is admissible.
        # Do not silently widen requested rights or enable inheritance.
        if (access & 0xFFFFFFFF) != all_access or inherit & 0xFFFFFFFF:
            return fail(ERROR_INVALID_PARAMETER)
        name = read_name(pointer, wide=wide)
        if name is None:
            return fail(ERROR_INVALID_PARAMETER)
        handle, error = table.named_open(kind, name)
        return handle if handle else fail(error)

    def create_event(attributes=0, manual_reset=0, initial_state=0, name=0, *_rest, wide=True):
        return create_object(Event, attributes, name, lambda: table.create(
            bool(manual_reset & 0xFFFFFFFF), bool(initial_state & 0xFFFFFFFF)), wide=wide)

    def create_mutex(attributes=0, initial_owner=0, name=0, *_rest, wide=True):
        return create_object(Mutex, attributes, name, lambda: table.create_mutex(
            bool(initial_owner & 0xFFFFFFFF)), wide=wide)

    def create_semaphore(attributes=0, initial=0, maximum=0, name=0, *_rest, wide=True):
        initial, maximum = _signed_long(initial), _signed_long(maximum)
        return create_object(Semaphore, attributes, name,
                             lambda: table.create_semaphore(initial, maximum),
                             valid=_valid_semaphore_counts(initial, maximum), wide=wide)

    def create_timer(attributes=0, manual_reset=0, name=0, *_rest, wide=True):
        return create_object(WaitableTimer, attributes, name, lambda: table.create_timer(
            bool(manual_reset & 0xFFFFFFFF)), wide=wide)

    def create_event_ex(attributes=0, name=0, flags=0, access=0, *_rest, wide=True):
        flags &= 0xFFFFFFFF
        if flags & ~3 or (access & 0xFFFFFFFF) != 0x1F0003:
            return fail(ERROR_INVALID_PARAMETER)
        return create_event(attributes, flags & 1, flags & 2, name, wide=wide)

    def create_mutex_ex(attributes=0, name=0, flags=0, access=0, *_rest, wide=True):
        flags &= 0xFFFFFFFF
        if flags & ~1 or (access & 0xFFFFFFFF) != 0x1F0001:
            return fail(ERROR_INVALID_PARAMETER)
        return create_mutex(attributes, flags, name, wide=wide)

    def create_semaphore_ex(attributes, initial, maximum, name, flags, access, *_rest, wide=True):
        if flags & 0xFFFFFFFF or (access & 0xFFFFFFFF) != 0x1F0003:
            return fail(ERROR_INVALID_PARAMETER)
        return create_semaphore(attributes, initial, maximum, name, wide=wide)

    def create_timer_ex(attributes=0, name=0, flags=0, access=0, *_rest, wide=True):
        flags &= 0xFFFFFFFF
        # No high-resolution hardware/host timer flag in the virtual clock.
        if flags & ~1 or (access & 0xFFFFFFFF) != 0x1F0003:
            return fail(ERROR_INVALID_PARAMETER)
        return create_timer(attributes, flags, name, wide=wide)

    def set_timer(handle, due_pointer, period, completion, argument, resume, *_rest):
        if not isinstance(table.get(handle), WaitableTimer):
            return fail(ERROR_INVALID_HANDLE)
        period = _signed_long(period)
        if (memory is None or not due_pointer or period < 0
                or completion or argument or resume & 0xFFFFFFFF):
            return fail(ERROR_INVALID_PARAMETER)
        try:
            due = int.from_bytes(memory.read(due_pointer, 8), "little", signed=True)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        return table.set_timer(handle, due, period) or fail(ERROR_INVALID_PARAMETER)

    def set_timer_ex(handle, due_pointer, period, completion, argument,
                     wake_context, tolerable_delay, *_rest):
        if not isinstance(table.get(handle), WaitableTimer):
            return fail(ERROR_INVALID_HANDLE)
        if wake_context:
            return fail(ERROR_INVALID_PARAMETER)
        # DWORD tolerable delay is only an optional coalescing allowance.
        # Always use the earliest synthetic deadline; never delay a signal.
        return set_timer(handle, due_pointer, period, completion, argument, 0)

    def cancel_timer(handle=0, *_rest):
        return table.cancel_timer(handle) or fail(ERROR_INVALID_HANDLE)

    def set_event(handle=0, *_rest):
        return table.set(handle) or fail(ERROR_INVALID_HANDLE)

    def reset_event(handle=0, *_rest):
        return table.reset(handle) or fail(ERROR_INVALID_HANDLE)

    def release_mutex(handle=0, *_rest):
        if not isinstance(table.get(handle), Mutex):
            return fail(ERROR_INVALID_HANDLE)
        return table.release_mutex(handle) or fail(ERROR_NOT_OWNER)

    def release_semaphore(handle=0, count=0, previous_pointer=0, *_rest):
        obj = table.get(handle)
        if not isinstance(obj, Semaphore):
            return fail(ERROR_INVALID_HANDLE)
        count = _signed_long(count)
        if count <= 0:
            return fail(ERROR_INVALID_PARAMETER)
        if count > obj.maximum - obj.count:
            return fail(ERROR_TOO_MANY_POSTS)
        # A bad optional output must not post a permit or wake a waiter.
        if previous_pointer:
            if memory is None:
                return fail(ERROR_INVALID_PARAMETER)
            try:
                memory.check_write(previous_pointer, 4)
            except MemoryFault:
                return fail(ERROR_INVALID_PARAMETER)
        previous = table.release_semaphore(handle, count)
        if previous_pointer:
            memory.write(previous_pointer, previous.to_bytes(4, "little"))
        return 1

    def wait_for_single_object(handle=0, timeout=0, *_rest):
        result = table.wait(handle, timeout & 0xFFFFFFFF)
        return fail(ERROR_INVALID_HANDLE, result) if result == WAIT_FAILED else result

    def signal_and_wait(signal=0, target=0, timeout=0, alertable=0, *_rest):
        result, error = table.signal_and_wait(signal, target,
                                               timeout & 0xFFFFFFFF, alertable & 0xFFFFFFFF)
        return fail(error, result) if error else result

    def invalid_wait():
        # A failed retry must still clear the original wait registration
        # and deadline. The empty wait never consumes an object.
        return fail(ERROR_INVALID_PARAMETER, table.wait_multiple(()))

    def wait_for_multiple_objects(count=0, handles_pointer=0, wait_all=0,
                                  timeout=0, *_rest):
        count &= 0xFFFFFFFF
        if memory is None or not handles_pointer or not 0 < count <= MAX_HANDLES_PER_WAIT:
            return invalid_wait()
        try:
            raw = memory.read(handles_pointer, count * 8)
        except MemoryFault:
            return invalid_wait()
        # HANDLE is pointer-sized in the guest's Windows x64 ABI.
        handles = [int.from_bytes(raw[index:index + 8], "little")
                   for index in range(0, len(raw), 8)]
        objects = [table.get(handle) for handle in handles]
        live = [obj for obj in objects if obj is not None]
        if len(set(handles)) != len(handles) or len({id(obj) for obj in live}) != len(live):
            return invalid_wait()
        result = table.wait_multiple(handles, bool(wait_all & 0xFFFFFFFF),
                                     timeout & 0xFFFFFFFF)
        return fail(ERROR_INVALID_HANDLE, result) if result == WAIT_FAILED else result

    def wait_for_single_object_ex(handle=0, timeout=0, alertable=0, *_rest):
        if alertable & 0xFFFFFFFF:
            return invalid_wait()
        return wait_for_single_object(handle, timeout)

    def wait_for_multiple_objects_ex(count=0, handles_pointer=0, wait_all=0,
                                     timeout=0, alertable=0, *_rest):
        if alertable & 0xFFFFFFFF:
            return invalid_wait()
        return wait_for_multiple_objects(count, handles_pointer, wait_all, timeout)

    return {
        **{("kernel32.dll", name + suffix): partial(callback, wide=suffix == "W")
           for suffix in ("W", "A")
           for name, callback in (
               ("CreateEvent", create_event), ("CreateMutex", create_mutex),
               ("CreateSemaphore", create_semaphore), ("CreateWaitableTimer", create_timer),
               ("CreateEventEx", create_event_ex), ("CreateMutexEx", create_mutex_ex),
               ("CreateSemaphoreEx", create_semaphore_ex), ("CreateWaitableTimerEx", create_timer_ex),
               ("OpenEvent", partial(open_object, Event, 0x1F0003)),
               ("OpenMutex", partial(open_object, Mutex, 0x1F0001)),
               ("OpenSemaphore", partial(open_object, Semaphore, 0x1F0003)),
               ("OpenWaitableTimer", partial(open_object, WaitableTimer, 0x1F0003)))},
        ("kernel32.dll", "SetWaitableTimer"): set_timer,
        ("kernel32.dll", "SetWaitableTimerEx"): set_timer_ex,
        ("kernel32.dll", "CancelWaitableTimer"): cancel_timer,
        ("kernel32.dll", "SetEvent"): set_event,
        ("kernel32.dll", "ResetEvent"): reset_event,
        ("kernel32.dll", "ReleaseMutex"): release_mutex,
        ("kernel32.dll", "ReleaseSemaphore"): release_semaphore,
        ("kernel32.dll", "WaitForSingleObject"): wait_for_single_object,
        ("kernel32.dll", "WaitForMultipleObjects"): wait_for_multiple_objects,
        ("kernel32.dll", "WaitForSingleObjectEx"): wait_for_single_object_ex,
        ("kernel32.dll", "WaitForMultipleObjectsEx"): wait_for_multiple_objects_ex,
        ("kernel32.dll", "SignalObjectAndWait"): signal_and_wait,
        ("kernel32.dll", "CloseHandle"): lambda handle, *_args: table.close(handle),
        ("kernel32.dll", "DuplicateHandle"): duplicate_handle_service(
            memory, table.duplicate, set_last_error=set_last_error),
        **critical_section_services(table.critical_sections, set_last_error),
        **srw_lock_services(table.srw_locks),
        **condition_variable_services(table.conditions, set_last_error),
        **address_wait_services(table.address_waits, set_last_error),
    }


SYNC_SYMBOLS = tuple(name + suffix for suffix in ("W", "A") for name in (
    "CreateEvent", "CreateMutex", "CreateSemaphore", "CreateWaitableTimer",
    "OpenEvent", "OpenMutex", "OpenSemaphore", "OpenWaitableTimer",
    "CreateEventEx", "CreateMutexEx", "CreateSemaphoreEx", "CreateWaitableTimerEx")) + (
                "SetWaitableTimer", "SetWaitableTimerEx", "CancelWaitableTimer", "SetEvent",
                "ResetEvent", "ReleaseMutex", "ReleaseSemaphore",
                "WaitForSingleObject", "WaitForMultipleObjects",
                "WaitForSingleObjectEx", "WaitForMultipleObjectsEx",
                "SignalObjectAndWait", "CloseHandle", "DuplicateHandle") + CRITICAL_SECTION_SYMBOLS + SRW_LOCK_SYMBOLS + CONDITION_VARIABLE_SYMBOLS + ADDRESS_WAIT_SYMBOLS


def sync_service_placeholders():
    """Return placeholder callbacks so preflight can resolve the imports."""
    return {("kernel32.dll", name): (lambda *_args: 0) for name in SYNC_SYMBOLS}


def sync_services(scheduler, memory=None):
    """Build an object table plus its services for a scheduler."""
    return event_services(EventTable(scheduler), memory)
