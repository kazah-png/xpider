"""Deterministic synthetic time for controlled guests.

The clock is derived from the instruction counter: one executed instruction is
one microsecond, which keeps every timestamp reproducible and independent of
the host. Slept time advances only while other threads execute, so a single
threaded program never sleeps forever.

The real machine retires on the order of one instruction per cycle at 3.8 GHz
(see ``docs/hardware.md``), so this runs the guest's clock thousands of times
slower than the console's per instruction. That is deliberate: a timestamp that
depends on the host's speed would make every differential test flaky, and the
thing being tested here is behaviour, not throughput.
"""

from .sync import Blocked
from .threads import TICKS_PER_MILLISECOND


QUERY_FREQUENCY = 1_000_000
MASK32 = (1 << 32) - 1
MASK64 = (1 << 64) - 1


def clock_services(cpu, scheduler=None, memory=None):
    """Return the ``(dll, symbol)`` mapping for the synthetic timer API."""
    def get_tick_count64(*_args):
        return (cpu.tsc // TICKS_PER_MILLISECOND) & MASK64

    def get_tick_count(*_args):
        return get_tick_count64() & MASK32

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
        ("kernel32.dll", "GetTickCount"): get_tick_count,
        ("kernel32.dll", "GetTickCount64"): get_tick_count64,
        ("kernel32.dll", "QueryPerformanceCounter"): query_performance_counter,
        ("kernel32.dll", "QueryPerformanceFrequency"): query_performance_frequency,
        ("kernel32.dll", "Sleep"): sleep,
    }


CLOCK_SYMBOLS = ("GetTickCount", "GetTickCount64",
                 "QueryPerformanceCounter", "QueryPerformanceFrequency", "Sleep")


def clock_service_placeholders():
    """Return placeholder callbacks so preflight can resolve the imports."""
    return {("kernel32.dll", name): (lambda *_args: 0) for name in CLOCK_SYMBOLS}
