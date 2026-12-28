"""Deterministic synthetic time for controlled guests.

The clock advances one microsecond per instruction plus idle jumps to pending
scheduler deadlines, keeping timestamps reproducible and independent of the
host. Finite sleeps and object waits can wake even a lone thread.

The real machine retires on the order of one instruction per cycle at 3.8 GHz
(see ``docs/hardware.md``), so this runs the guest's clock thousands of times
slower than the console's per instruction. That is deliberate: a timestamp that
depends on the host's speed would make every differential test flaky, and the
thing being tested here is behaviour, not throughput.
"""

from datetime import date, timedelta
import struct

from .cpu import CPUError
from .sync import Blocked, INFINITE
from .memory import MemoryFault
from .threads import (FILETIME_EPOCH, FILETIME_MAX, FILETIME_PER_TICK,
                      TICKS_PER_MILLISECOND, ERROR_INVALID_PARAMETER)


QUERY_FREQUENCY = 1_000_000
MASK32 = (1 << 32) - 1
MASK64 = (1 << 64) - 1
FILETIME_PER_MILLISECOND = 10_000
MILLISECONDS_PER_DAY = 86_400_000
GREGORIAN_CYCLE_DAYS = 146_097
TIME_ZONE_ID_INVALID = MASK32

# A fixed synthetic UTC zone, with no daylight transitions, registry or
# host-dependent localization. The key name in the dynamic record is
# deliberately empty; there is no guest registry backing it.
UTC_ZONE = struct.pack("<i64s16xi64s16xi", 0, "UTC".encode("utf-16le"),
                       0, b"", 0)
UTC_DYNAMIC_ZONE = UTC_ZONE + bytes(256) + b"\x01" + bytes(3)


def _systemtime(filetime: int) -> bytes:
    """Encode the UTC calendar of a nonnegative, bounded FILETIME."""
    days, milliseconds = divmod(filetime // FILETIME_PER_MILLISECOND,
                                MILLISECONDS_PER_DAY)
    # A 400-year Gregorian cycle has a whole number of weeks. Reduce
    # very large synthetic timestamps before using Python's date type,
    # whose year range ends at 9999.
    cycles, days = divmod(days, GREGORIAN_CYCLE_DAYS)
    day = date(1601, 1, 1) + timedelta(days=days)
    hour, rest = divmod(milliseconds, 3_600_000)
    minute, rest = divmod(rest, 60_000)
    second, millis = divmod(rest, 1000)
    return struct.pack("<8H", day.year + 400 * cycles, day.month,
                       (day.weekday() + 1) % 7, day.day,
                       hour, minute, second, millis)


def _filetime(systemtime: bytes) -> int:
    """Convert the documented SYSTEMTIME calendar domain to FILETIME."""
    year, month, _weekday, day, hour, minute, second, millis = struct.unpack(
        "<8H", systemtime)
    if not (1601 <= year <= 30827 and hour < 24 and minute < 60
            and second < 60 and millis < 1000):
        raise ValueError("invalid SYSTEMTIME")
    cycles, offset = divmod(year - 1601, 400)
    # The representative year has the same leap rule. date validates
    # month and day without imposing Python's year-9999 ceiling.
    days = cycles * GREGORIAN_CYCLE_DAYS + (
        date(1601 + offset, month, day) - date(1601, 1, 1)).days
    milliseconds = (((days * 24 + hour) * 60 + minute) * 60 + second) * 1000 + millis
    return milliseconds * FILETIME_PER_MILLISECOND


def clock_services(cpu, scheduler=None, memory=None, *, set_last_error=None):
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

    def absolute_time():
        # Use the same fixed UTC origin and unsigned saturation as the
        # thread/process accounting services. Idle jumps contribute too.
        return min(FILETIME_MAX, FILETIME_EPOCH + cpu.tsc * FILETIME_PER_TICK)

    def write_time(pointer, data):
        # The real functions return VOID. Diagnose malformed synthetic
        # guest pointers rather than inventing a BOOL or partial output.
        if memory is None or type(pointer) is not int or pointer <= 0:
            raise ValueError("invalid system time output pointer")
        memory.write(pointer, data)
        return 0

    def get_system_time_as_filetime(pointer=0, *_args):
        return write_time(pointer, absolute_time().to_bytes(8, "little"))

    def get_system_time(pointer=0, *_args):
        return write_time(pointer, _systemtime(absolute_time()))

    def invalid_conversion():
        if set_last_error is not None:
            set_last_error(ERROR_INVALID_PARAMETER)
        return 0

    def convert(source, output, size, transform):
        if (memory is None or type(source) is not int or source <= 0
                or type(output) is not int or output <= 0):
            return invalid_conversion()
        try:
            # Snapshot before writing, even if the caller's spans overlap.
            result = transform(memory.read(source, size))
            memory.check_write(output, len(result))
            memory.write(output, result)
        except (MemoryFault, ValueError):
            return invalid_conversion()
        return 1

    def filetime_to_systemtime(source=0, output=0, *_args):
        def transform(raw):
            value = int.from_bytes(raw, "little")
            if value >= 1 << 63:
                raise ValueError("FILETIME outside conversion domain")
            return _systemtime(value)
        return convert(source, output, 8, transform)

    def systemtime_to_filetime(source=0, output=0, *_args):
        return convert(source, output, 16, lambda raw: _filetime(raw).to_bytes(8, "little"))

    def convert_local_filetime(source=0, output=0, *_args):
        # The public API requires distinct input and output records.
        if source == output:
            return invalid_conversion()

        def transform(raw):
            if int.from_bytes(raw, "little") >= 1 << 63:
                raise ValueError("FILETIME outside conversion domain")
            return raw  # UTC is also the fixed local zone.

        return convert(source, output, 8, transform)

    def write_zone(pointer, data):
        if memory is None or type(pointer) is not int or pointer <= 0:
            invalid_conversion()
            return TIME_ZONE_ID_INVALID
        try:
            memory.check_write(pointer, len(data))
            memory.write(pointer, data)
        except (MemoryFault, ValueError):
            invalid_conversion()
            return TIME_ZONE_ID_INVALID
        return 0  # TIME_ZONE_ID_UNKNOWN: no daylight transitions.

    def get_time_zone_information(pointer=0, *_args):
        return write_zone(pointer, UTC_ZONE)

    def get_dynamic_time_zone_information(pointer=0, *_args):
        return write_zone(pointer, UTC_DYNAMIC_ZONE)

    def switch_to_thread(*_args):
        return int(scheduler is not None and scheduler.request_yield())

    def sleep(milliseconds=0, *_rest):
        milliseconds &= MASK32
        if milliseconds == 0:
            switch_to_thread()
            return 0
        if scheduler is None:
            if milliseconds == INFINITE:
                raise CPUError("every guest thread is blocked")
            cpu.tsc = (cpu.tsc + milliseconds * TICKS_PER_MILLISECOND) & MASK64
            return 0
        thread = scheduler.threads[scheduler.index]
        deadline = thread.sleeping_until
        if deadline is not None:
            if cpu.tsc < deadline:
                scheduler.block_current()
                scheduler.switch()
                raise Blocked()
            thread.sleeping_until = None
            return 0
        scheduler.sleep_current(None if milliseconds == INFINITE else milliseconds)
        raise Blocked()

    return {
        ("kernel32.dll", "GetTickCount"): get_tick_count,
        ("kernel32.dll", "GetTickCount64"): get_tick_count64,
        ("kernel32.dll", "QueryPerformanceCounter"): query_performance_counter,
        ("kernel32.dll", "QueryPerformanceFrequency"): query_performance_frequency,
        ("kernel32.dll", "GetSystemTimeAsFileTime"): get_system_time_as_filetime,
        ("kernel32.dll", "GetSystemTimePreciseAsFileTime"): get_system_time_as_filetime,
        ("kernel32.dll", "GetSystemTime"): get_system_time,
        ("kernel32.dll", "GetLocalTime"): get_system_time,
        ("kernel32.dll", "FileTimeToLocalFileTime"): convert_local_filetime,
        ("kernel32.dll", "LocalFileTimeToFileTime"): convert_local_filetime,
        ("kernel32.dll", "GetTimeZoneInformation"): get_time_zone_information,
        ("kernel32.dll", "GetDynamicTimeZoneInformation"): get_dynamic_time_zone_information,
        ("kernel32.dll", "FileTimeToSystemTime"): filetime_to_systemtime,
        ("kernel32.dll", "SystemTimeToFileTime"): systemtime_to_filetime,
        ("kernel32.dll", "Sleep"): sleep,
        ("kernel32.dll", "SwitchToThread"): switch_to_thread,
    }


CLOCK_SYMBOLS = ("GetTickCount", "GetTickCount64",
                 "QueryPerformanceCounter", "QueryPerformanceFrequency", "Sleep",
                 "SwitchToThread", "GetSystemTimeAsFileTime",
                 "GetSystemTimePreciseAsFileTime", "GetSystemTime",
                 "FileTimeToSystemTime", "SystemTimeToFileTime",
                 "GetLocalTime", "FileTimeToLocalFileTime", "LocalFileTimeToFileTime",
                 "GetTimeZoneInformation", "GetDynamicTimeZoneInformation")


def clock_service_placeholders():
    """Return placeholder callbacks so preflight can resolve the imports."""
    return {("kernel32.dll", name): (lambda *_args: 0) for name in CLOCK_SYMBOLS}
