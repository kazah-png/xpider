"""Deterministic synthetic time for controlled guests.

The clock is derived from the instruction counter: one executed instruction is
one microsecond, which keeps every timestamp reproducible and independent of
the host. Slept time advances only while other threads execute, so a single
threaded program never sleeps forever.
"""

from .sync import Blocked
from .threads import TICKS_PER_MILLISECOND


QUERY_FREQUENCY = 1_000_000
MASK64 = (1 << 64) - 1


def clock_services(cpu, scheduler=None, memory=None):
    """Return the ``(dll, symbol)`` mapping for the synthetic timer API."""
    def get_tick_count64(*_args):
        return (cpu.tsc // TICKS_PER_MILLISECOND) & MASK64

    def query_performance_counter(pointer=0, *_rest):
        if memory is None or not pointer:
            return 0
        memory.write(pointer, (cpu.tsc & MASK64).to_bytes(8, "little"))
        return 1

    def query_performance_frequency(pointer=0, *_rest):
        if memory is None or not pointer:
            return 0
        memory.write(pointer, QUERY_FREQUENCY.to_bytes(8, "little"))
        return 1

    def sleep(milliseconds=0, *_rest):
        if scheduler is None:
            return 0
        thread = scheduler.threads[scheduler.index]
        deadline = thread.sleeping_until
        if deadline is not None:
            if cpu.tsc < deadline:
                scheduler.block_current()
                raise Blocked()
            thread.sleeping_until = None
            return 0
        if not scheduler.sleep_current(milliseconds):
            return 0
        raise Blocked()

    return {
        ("kernel32.dll", "GetTickCount64"): get_tick_count64,
        ("kernel32.dll", "QueryPerformanceCounter"): query_performance_counter,
        ("kernel32.dll", "QueryPerformanceFrequency"): query_performance_frequency,
        ("kernel32.dll", "Sleep"): sleep,
    }


CLOCK_SYMBOLS = ("GetTickCount64", "QueryPerformanceCounter",
                 "QueryPerformanceFrequency", "Sleep")


def clock_service_placeholders():
    """Return placeholder callbacks so preflight can resolve the imports."""
    return {("kernel32.dll", name): (lambda *_args: 0) for name in CLOCK_SYMBOLS}
