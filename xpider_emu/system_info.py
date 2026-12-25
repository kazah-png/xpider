"""Fixed synthetic x64 system and processor topology queries.

The runtime has one logical processor, one core/package, one processor
group and a nominal single NUMA node. Threads are cooperative, and no
host topology, affinity, CPU feature or physical memory data are queried.
The application-address interval is descriptive rather than an allocation
or mapping guarantee; allocation remains restricted to the guest arenas.
"""

import struct

from .cpu import SYNTHETIC_CPU_SIGNATURE, SYNTHETIC_LOGICAL_PROCESSORS
from .memory import MemoryFault
from .threads import CURRENT_PROCESS, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER

PROCESSOR_ARCHITECTURE_AMD64 = 9
PROCESSOR_AMD_X8664 = 8664
MIN_APPLICATION_ADDRESS = 0x10000
MAX_APPLICATION_ADDRESS = 0x7FFFFFFFFFFF
ACTIVE_MASK = (1 << SYNTHETIC_LOGICAL_PROCESSORS) - 1
ALL_PROCESSOR_GROUPS = 0xFFFF
ERROR_INSUFFICIENT_BUFFER = 122

SYSTEM_INFO_LAYOUT = struct.Struct("<HHIQQQIIIHH")
PROCESSOR_NUMBER_LAYOUT = struct.Struct("<HBB")
GROUP_AFFINITY_LAYOUT = struct.Struct("<QH6x")
RELATION_PROCESSOR_CORE = 0
RELATION_NUMA_NODE = 1
RELATION_PROCESSOR_PACKAGE = 3
RELATION_GROUP = 4
RELATION_ALL = 0xFFFF

SYSTEM_SYMBOLS = ("GetSystemInfo", "GetNativeSystemInfo", "GetActiveProcessorCount",
                  "GetMaximumProcessorCount", "GetActiveProcessorGroupCount",
                  "GetMaximumProcessorGroupCount", "GetCurrentProcessorNumber",
                  "GetCurrentProcessorNumberEx", "GetProcessAffinityMask",
                  "GetLogicalProcessorInformationEx")


def system_info_record(page_size, granularity):
    # The synthetic CPUID has a base family/model/stepping, without an
    # extended family or model. The same signature supplies these WORDs.
    family = (SYNTHETIC_CPU_SIGNATURE >> 8) & 0xF
    revision = ((SYNTHETIC_CPU_SIGNATURE >> 4) & 0xF) << 8 | (SYNTHETIC_CPU_SIGNATURE & 0xF)
    return SYSTEM_INFO_LAYOUT.pack(PROCESSOR_ARCHITECTURE_AMD64, 0, page_size,
                                   MIN_APPLICATION_ADDRESS, MAX_APPLICATION_ADDRESS,
                                   ACTIVE_MASK, SYNTHETIC_LOGICAL_PROCESSORS,
                                   PROCESSOR_AMD_X8664, granularity, family, revision)


def _relationship_records():
    """Variable-sized x64 records, each with its own eight-byte header."""
    affinity = GROUP_AFFINITY_LAYOUT.pack(ACTIVE_MASK, 0)
    # Flags=0 (no SMT), EfficiencyClass=0, GroupCount=1, group 0 mask.
    processor = struct.pack("<BB20xH", 0, 0, 1) + affinity
    # The single synthetic node, one affinity in the modern layout.
    node = struct.pack("<I18xH", 0, 1) + affinity
    group = (struct.pack("<HH20x", 1, 1)
             + struct.pack("<BB38xQ", SYNTHETIC_LOGICAL_PROCESSORS,
                           SYNTHETIC_LOGICAL_PROCESSORS, ACTIVE_MASK))
    bodies = ((RELATION_PROCESSOR_CORE, processor),
              (RELATION_NUMA_NODE, node),
              (RELATION_PROCESSOR_PACKAGE, processor),
              (RELATION_GROUP, group))
    records = {kind: struct.pack("<II", kind, 8 + len(body)) + body
               for kind, body in bodies}
    records[RELATION_ALL] = b"".join(records.values())
    return records


def system_services(memory, *, page_size, granularity, set_last_error=None):
    """Checked read-only system queries behind the Win32 memory opt-in."""
    info = system_info_record(page_size, granularity)
    number = PROCESSOR_NUMBER_LAYOUT.pack(0, 0, 0)
    relationships = _relationship_records()
    affinity = ACTIVE_MASK.to_bytes(8, "little")

    def fail(error=ERROR_INVALID_PARAMETER):
        if set_last_error is not None:
            set_last_error(error)
        return 0

    def pointer(value):
        return type(value) is int and 0 < value < 1 << 64

    def unsigned_arg(value, mask):
        return value & mask if type(value) is int and 0 <= value < 1 << 64 else None

    def overlap(a, length_a, b, length_b):
        return a < b + length_b and b < a + length_a

    def write_record(output, record):
        if not pointer(output):
            return fail()
        try:
            memory.write(output, record)
        except MemoryFault:
            return fail()
        return 0  # VOID in the Win32 ABI.

    def get_system_info(output=0, *_rest):
        return write_record(output, info)

    def get_processor_count(group=0, *_rest):
        group = unsigned_arg(group, 0xFFFF)
        return SYNTHETIC_LOGICAL_PROCESSORS if group in (0, ALL_PROCESSOR_GROUPS) else fail()

    def get_processor_ex(output=0, *_rest):
        return write_record(output, number)

    def get_process_affinity(handle=0, process_mask=0, system_mask=0, *_rest):
        if handle != CURRENT_PROCESS:
            return fail(ERROR_INVALID_HANDLE)
        if (not pointer(process_mask) or not pointer(system_mask)
                or overlap(process_mask, 8, system_mask, 8)):
            return fail()
        try:
            memory.check_write(process_mask, 8)
            memory.check_write(system_mask, 8)
        except MemoryFault:
            return fail()
        memory.write(process_mask, affinity)
        memory.write(system_mask, affinity)
        return 1

    def get_logical_information(relationship=0, output=0, returned_length=0, *_rest):
        record = relationships.get(unsigned_arg(relationship, 0xFFFFFFFF))
        if record is None or not pointer(returned_length):
            return fail()
        try:
            capacity = int.from_bytes(memory.read(returned_length, 4), "little")
            memory.check_write(returned_length, 4)
        except MemoryFault:
            return fail()
        # The length field is in/out; the payload must not overwrite it.
        # Check only the supplied or actually written extent, not the
        # unused buffer tail. A zero-length query does not read the payload.
        extent = min(capacity, len(record))
        if extent and pointer(output) and overlap(output, extent, returned_length, 4):
            return fail()
        size = len(record).to_bytes(4, "little")
        if capacity < len(record):
            memory.write(returned_length, size)
            return fail(ERROR_INSUFFICIENT_BUFFER)
        if not pointer(output):
            return fail()
        try:
            memory.check_write(output, len(record))
        except MemoryFault:
            return fail()
        memory.write(output, record)
        memory.write(returned_length, size)
        return 1

    return {
        ("kernel32.dll", "GetSystemInfo"): get_system_info,
        ("kernel32.dll", "GetNativeSystemInfo"): get_system_info,
        ("kernel32.dll", "GetActiveProcessorCount"): get_processor_count,
        ("kernel32.dll", "GetMaximumProcessorCount"): get_processor_count,
        ("kernel32.dll", "GetActiveProcessorGroupCount"): lambda *_args: 1,
        ("kernel32.dll", "GetMaximumProcessorGroupCount"): lambda *_args: 1,
        ("kernel32.dll", "GetCurrentProcessorNumber"): lambda *_args: 0,
        ("kernel32.dll", "GetCurrentProcessorNumberEx"): get_processor_ex,
        ("kernel32.dll", "GetProcessAffinityMask"): get_process_affinity,
        ("kernel32.dll", "GetLogicalProcessorInformationEx"): get_logical_information,
    }
