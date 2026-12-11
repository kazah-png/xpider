"""Synthetic kernel event objects for the cooperative thread model.

Waiting does not spin: a service that cannot proceed marks the calling thread
blocked and the scheduler moves on. The thread re-runs the same call when it is
woken, so the object state is always checked against the live value. Timeouts
are not modelled: a zero timeout polls and any positive timeout waits until the
object is signalled.
"""

from dataclasses import dataclass, field


WAIT_OBJECT_0 = 0
WAIT_TIMEOUT = 0x102
MAX_EVENTS = 16


class Blocked(Exception):
    """Raised by a service to suspend the calling thread until it is woken."""


@dataclass
class Event:
    manual_reset: bool
    signaled: bool
    waiters: set[int] = field(default_factory=set)


class EventTable:
    """Handles for synthetic events, one table per runtime."""

    def __init__(self, scheduler) -> None:
        self.scheduler = scheduler
        self._events: dict[int, Event] = {}
        self._next_handle = 1

    def create(self, manual_reset: bool = False, signaled: bool = False) -> int:
        if len(self._events) >= MAX_EVENTS:
            return 0
        handle = self._next_handle
        self._next_handle += 1
        self._events[handle] = Event(bool(manual_reset), bool(signaled))
        return handle

    def get(self, handle: int) -> Event | None:
        return self._events.get(handle)

    def set(self, handle: int) -> int:
        event = self._events.get(handle)
        if event is None:
            return 0
        event.signaled = True
        for index in sorted(event.waiters):
            self.scheduler.wake(index)
        event.waiters.clear()
        return 1

    def reset(self, handle: int) -> int:
        event = self._events.get(handle)
        if event is None:
            return 0
        event.signaled = False
        return 1

    def wait(self, handle: int, timeout: int = 0) -> int:
        """Poll once, or suspend the caller when it has to block."""
        event = self._events.get(handle)
        if event is None:
            return WAIT_TIMEOUT
        if event.signaled:
            if not event.manual_reset:
                event.signaled = False
            return WAIT_OBJECT_0
        if timeout == 0:
            return WAIT_TIMEOUT
        event.waiters.add(self.scheduler.index)
        # Flag the thread and hand the interpreter to another one straight
        # away; the service dispatch leaves the (now switched) state alone.
        self.scheduler.block_current()
        self.scheduler.switch()
        raise Blocked()


def event_services(table: EventTable):
    """Return the ``(dll, symbol)`` mapping for the synthetic event API."""
    def create_event(_attributes=0, manual_reset=0, initial_state=0, _name=0, *_rest):
        return table.create(bool(manual_reset), bool(initial_state))

    def set_event(handle=0, *_rest):
        return table.set(handle)

    def reset_event(handle=0, *_rest):
        return table.reset(handle)

    def wait_for_single_object(handle=0, timeout=0, *_rest):
        return table.wait(handle, timeout)

    return {
        ("kernel32.dll", "CreateEventW"): create_event,
        ("kernel32.dll", "SetEvent"): set_event,
        ("kernel32.dll", "ResetEvent"): reset_event,
        ("kernel32.dll", "WaitForSingleObject"): wait_for_single_object,
    }


def sync_services(scheduler):
    """Build an event table plus its services for a scheduler."""
    return event_services(EventTable(scheduler))


SYNC_SYMBOLS = ("CreateEventW", "SetEvent", "ResetEvent",
                "WaitForSingleObject")


def sync_service_placeholders():
    """Return placeholder callbacks so preflight can resolve the imports."""
    return {("kernel32.dll", name): (lambda *_args: 0) for name in SYNC_SYMBOLS}
