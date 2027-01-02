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
DOS_FIRST_YEAR, DOS_LAST_YEAR = 1980, 2107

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


SYSTEMTIME_MAX_FILETIME = _filetime(struct.pack("<8H", 30827, 12, 0, 31,
                                               23, 59, 59, 999))
FILETIME_PER_MINUTE = 60_000 * FILETIME_PER_MILLISECOND
MAX_FIXED_BIAS = 1439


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

    def query_interrupt_time(pointer=0, *_rest):
        # Thread sleeps and scheduler idle jumps are working-state time,
        # not system suspend. There is no power-state bias or hardware
        # interpolation; all four accessors use the same elapsed clock.
        value = min(FILETIME_MAX, cpu.tsc * FILETIME_PER_TICK)
        return write_time(pointer, value.to_bytes(8, "little"))

    def query_unbiased_interrupt_time(pointer=0, *_rest):
        try:
            query_interrupt_time(pointer)
        except (MemoryFault, ValueError):
            return invalid_conversion()
        return 1

    def compare_filetime(first=0, second=0, *_rest):
        # LONG has no failure sentinel distinct from the ordering result.
        # As for void time queries, malformed input is a guest diagnostic.
        if (memory is None or any(type(p) is not int or p <= 0
                                  for p in (first, second))):
            raise ValueError("invalid FILETIME comparison pointer")
        a = int.from_bytes(memory.read(first, 8), "little")
        b = int.from_bytes(memory.read(second, 8), "little")
        return ((a > b) - (a < b)) & MASK32  # LONG in EAX

    def get_system_time_as_filetime(pointer=0, *_args):
        return write_time(pointer, absolute_time().to_bytes(8, "little"))

    def get_system_time(pointer=0, *_args):
        return write_time(pointer, _systemtime(absolute_time()))

    def invalid_conversion():
        if set_last_error is not None:
            set_last_error(ERROR_INVALID_PARAMETER)
        return 0

    def get_system_time_adjustment(adjustment=0, increment=0, disabled=0,
                                   *_args, width=4):
        # The virtual clock never applies an external correction. Both
        # widths describe its nominal one-microsecond advance, not a
        # physical timer interrupt or a writable clock mode.
        outputs = ((adjustment, FILETIME_PER_TICK.to_bytes(width, "little")),
                   (increment, FILETIME_PER_TICK.to_bytes(width, "little")),
                   (disabled, (1).to_bytes(4, "little")))
        if (memory is None or any(type(p) is not int or p <= 0 for p, _ in outputs)
                or any(a < b+len(y) and b < a+len(x)
                       for i, (a, x) in enumerate(outputs) for b, y in outputs[i+1:])):
            return invalid_conversion()
        try:
            for pointer, data in outputs:
                memory.check_write(pointer, len(data))
        except MemoryFault:
            return invalid_conversion()
        for pointer, data in outputs:
            memory.write(pointer, data)
        return 1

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

    def filetime_to_dos(source=0, date_output=0, time_output=0, *_args):
        if (memory is None or any(type(p) is not int or p <= 0
                                  for p in (source, date_output, time_output))
                or abs(date_output - time_output) < 2):
            return invalid_conversion()
        try:
            # Snapshot before validating and publishing both outputs: the
            # caller may reuse the input bytes as either disjoint WORD.
            value = int.from_bytes(memory.read(source, 8), "little")
            if value >= 1 << 63:
                raise ValueError("FILETIME outside conversion domain")
            year, month, _, day, hour, minute, second, _ = struct.unpack(
                "<8H", _systemtime(value))
            if not DOS_FIRST_YEAR <= year <= DOS_LAST_YEAR:
                raise ValueError("FILETIME outside DOS date domain")
            packed_date = ((year - DOS_FIRST_YEAR) << 9) | (month << 5) | day
            packed_time = (hour << 11) | (minute << 5) | (second // 2)
            memory.check_write(date_output, 2)
            memory.check_write(time_output, 2)
            memory.write(date_output, struct.pack("<H", packed_date))
            memory.write(time_output, struct.pack("<H", packed_time))
        except (MemoryFault, ValueError):
            return invalid_conversion()
        return 1

    def dos_to_filetime(packed_date=0, packed_time=0, output=0, *_args):
        if memory is None or type(output) is not int or output <= 0:
            return invalid_conversion()
        # The Win64 argument slots contain WORD values, not DWORDs or
        # pointers. Invalid calendar fields are rejected, not normalized.
        packed_date &= 0xffff
        packed_time &= 0xffff
        year = DOS_FIRST_YEAR + (packed_date >> 9)
        month, day = (packed_date >> 5) & 15, packed_date & 31
        hour, minute = packed_time >> 11, (packed_time >> 5) & 63
        second = (packed_time & 31) * 2
        try:
            result = _filetime(struct.pack("<8H", year, month, 0, day,
                                           hour, minute, second, 0))
            memory.check_write(output, 8)
            memory.write(output, result.to_bytes(8, "little"))
        except (MemoryFault, ValueError):
            return invalid_conversion()
        return 1

    def convert_local_filetime(source=0, output=0, *_args):
        # The public API requires distinct input and output records.
        if source == output:
            return invalid_conversion()

        def transform(raw):
            if int.from_bytes(raw, "little") >= 1 << 63:
                raise ValueError("FILETIME outside conversion domain")
            return raw  # UTC is also the fixed local zone.

        return convert(source, output, 8, transform)

    def read_fixed_zone(zone, *, dynamic=False):
        if type(zone) is not int or zone < 0:
            raise ValueError("invalid zone pointer")
        if not zone:
            return UTC_ZONE
        raw = memory.read(zone, len(UTC_DYNAMIC_ZONE) if dynamic else len(UTC_ZONE))
        bias = struct.unpack_from("<i", raw)[0]
        if (struct.unpack_from("<H", raw, 70)[0]
                or struct.unpack_from("<H", raw, 154)[0]
                or not -MAX_FIXED_BIAS <= bias <= MAX_FIXED_BIAS):
            raise ValueError("unsupported fixed time zone")
        if dynamic and (raw[172:174] != b"\0\0" or raw[428] != 1):
            # An empty key and disabled dynamic DST select only the
            # supplied fixed-offset description, not a zone database.
            raise ValueError("unsupported dynamic time zone")
        return raw[:len(UTC_ZONE)]

    def convert_zone_calendar(zone=0, source=0, output=0, *_args,
                              to_utc=False, dynamic=False):
        # Both forms admit only fixed offsets with disabled transitions.
        # The null zone means the active synthetic UTC zone.
        if (memory is None
                or any(type(p) is not int or p <= 0 for p in (source, output))):
            return invalid_conversion()
        try:
            raw = read_fixed_zone(zone, dynamic=dynamic)
            bias = struct.unpack_from("<i", raw)[0]
            value = _filetime(memory.read(source, 16))
            delta = bias * FILETIME_PER_MINUTE
            shifted = value + delta if to_utc else value - delta
            if not 0 <= shifted <= SYSTEMTIME_MAX_FILETIME:
                raise ValueError("shifted calendar outside supported domain")
            result = _systemtime(shifted)
            # Both inputs have been snapshotted. A complete writable
            # output is sufficient even if it aliases either input.
            memory.check_write(output, len(result))
            memory.write(output, result)
        except (MemoryFault, ValueError):
            return invalid_conversion()
        return 1

    def get_time_zone_for_year(year=0, zone=0, output=0, *_args):
        # In this subset the fixed description is identical every year.
        # The public argument is a WORD, and neither registry reads nor
        # implicit changes to the current zone are performed.
        if (memory is None or type(year) is not int
                or not 0 <= year < 1 << 64 or not 1601 <= (year & 0xffff) <= 30827
                or type(output) is not int or output <= 0):
            return invalid_conversion()
        try:
            raw = read_fixed_zone(zone, dynamic=True)
            memory.check_write(output, len(raw))
            memory.write(output, raw)
        except (MemoryFault, ValueError):
            return invalid_conversion()
        return 1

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
        ("kernel32.dll", "QueryInterruptTime"): query_interrupt_time,
        ("kernel32.dll", "QueryInterruptTimePrecise"): query_interrupt_time,
        ("kernel32.dll", "QueryUnbiasedInterruptTime"): query_unbiased_interrupt_time,
        ("kernel32.dll", "QueryUnbiasedInterruptTimePrecise"): query_interrupt_time,
        ("kernel32.dll", "CompareFileTime"): compare_filetime,
        ("kernel32.dll", "GetSystemTimeAsFileTime"): get_system_time_as_filetime,
        ("kernel32.dll", "GetSystemTimePreciseAsFileTime"): get_system_time_as_filetime,
        ("kernel32.dll", "GetSystemTime"): get_system_time,
        ("kernel32.dll", "GetSystemTimeAdjustment"): get_system_time_adjustment,
        ("kernel32.dll", "GetSystemTimeAdjustmentPrecise"): (
            lambda *args: get_system_time_adjustment(*args, width=8)),
        ("kernel32.dll", "GetLocalTime"): get_system_time,
        ("kernel32.dll", "FileTimeToLocalFileTime"): convert_local_filetime,
        ("kernel32.dll", "LocalFileTimeToFileTime"): convert_local_filetime,
        ("kernel32.dll", "SystemTimeToTzSpecificLocalTime"): convert_zone_calendar,
        ("kernel32.dll", "TzSpecificLocalTimeToSystemTime"): (
            lambda *args: convert_zone_calendar(*args, to_utc=True)),
        ("kernel32.dll", "SystemTimeToTzSpecificLocalTimeEx"): (
            lambda *args: convert_zone_calendar(*args, dynamic=True)),
        ("kernel32.dll", "TzSpecificLocalTimeToSystemTimeEx"): (
            lambda *args: convert_zone_calendar(*args, to_utc=True, dynamic=True)),
        ("kernel32.dll", "GetTimeZoneInformationForYear"): get_time_zone_for_year,
        ("kernel32.dll", "GetTimeZoneInformation"): get_time_zone_information,
        ("kernel32.dll", "GetDynamicTimeZoneInformation"): get_dynamic_time_zone_information,
        ("kernel32.dll", "FileTimeToDosDateTime"): filetime_to_dos,
        ("kernel32.dll", "DosDateTimeToFileTime"): dos_to_filetime,
        ("kernel32.dll", "FileTimeToSystemTime"): filetime_to_systemtime,
        ("kernel32.dll", "SystemTimeToFileTime"): systemtime_to_filetime,
        ("kernel32.dll", "Sleep"): sleep,
        ("kernel32.dll", "SwitchToThread"): switch_to_thread,
    }


CLOCK_SYMBOLS = ("GetTickCount", "GetTickCount64",
                 "QueryPerformanceCounter", "QueryPerformanceFrequency", "Sleep",
                 "SwitchToThread", "QueryInterruptTime", "QueryInterruptTimePrecise",
                 "QueryUnbiasedInterruptTime", "QueryUnbiasedInterruptTimePrecise",
                 "CompareFileTime", "GetSystemTimeAsFileTime",
                 "GetSystemTimePreciseAsFileTime", "GetSystemTime",
                 "GetSystemTimeAdjustment", "GetSystemTimeAdjustmentPrecise",
                 "FileTimeToSystemTime", "SystemTimeToFileTime",
                 "FileTimeToDosDateTime", "DosDateTimeToFileTime",
                 "GetLocalTime", "FileTimeToLocalFileTime", "LocalFileTimeToFileTime",
                 "GetTimeZoneInformation", "GetDynamicTimeZoneInformation",
                 "SystemTimeToTzSpecificLocalTime", "TzSpecificLocalTimeToSystemTime",
                 "SystemTimeToTzSpecificLocalTimeEx", "TzSpecificLocalTimeToSystemTimeEx",
                 "GetTimeZoneInformationForYear")


def clock_service_placeholders():
    """Return placeholder callbacks so preflight can resolve the imports."""
    return {("kernel32.dll", name): (lambda *_args: 0) for name in CLOCK_SYMBOLS}
