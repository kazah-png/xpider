"""Fixed synthetic x64 system and processor topology queries.

The runtime has one logical processor, one core/package, one processor
group and a nominal single NUMA node. Threads are cooperative, and no
host topology, affinity, CPU feature or physical memory data are queried.
Memory status describes the synthetic backing budget and address inventory.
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
MEMORY_STATUS_LAYOUT = struct.Struct("<II7Q")
PROCESSOR_NUMBER_LAYOUT = struct.Struct("<HBB")
CPU_SET_LAYOUT = struct.Struct("<IIIH6BIQ")
SYNTHETIC_CPU_SET_ID = 0x100
GROUP_AFFINITY_LAYOUT = struct.Struct("<QH6x")
RELATION_PROCESSOR_CORE = 0
RELATION_NUMA_NODE = 1
RELATION_PROCESSOR_PACKAGE = 3
RELATION_GROUP = 4
RELATION_ALL = 0xFFFF

# Descriptive paths on the same virtual C: drive as the guest module.
# They do not create directories, discover the host or enable DLL loading.
SYSTEM_DIRECTORY_PATHS = {
    "GetWindowsDirectory": r"C:\Windows",
    "GetSystemWindowsDirectory": r"C:\Windows",
    "GetSystemDirectory": r"C:\Windows\System32",
}
SYSTEM_DIRECTORY_SYMBOLS = tuple(name + suffix for name in SYSTEM_DIRECTORY_PATHS
                                 for suffix in ("A", "W"))

SYSTEM_SYMBOLS = ("GetSystemInfo", "GetNativeSystemInfo", "GetActiveProcessorCount",
                  "GetMaximumProcessorCount", "GetActiveProcessorGroupCount",
                  "GetMaximumProcessorGroupCount", "GetCurrentProcessorNumber",
                  "GetCurrentProcessorNumberEx", "GetProcessAffinityMask",
                  "GetLogicalProcessorInformationEx", "GetLogicalProcessorInformation",
                  "GetProcessGroupAffinity", "GetNumaHighestNodeNumber",
                  "GetNumaNodeProcessorMask", "GetNumaNodeProcessorMaskEx",
                  "GetNumaProcessorNode", "GetNumaProcessorNodeEx", "GlobalMemoryStatusEx",
                  "GetNumaAvailableMemoryNode", "GetNumaAvailableMemoryNodeEx",
                  "GetPhysicallyInstalledSystemMemory", "GetSystemCpuSetInformation") + SYSTEM_DIRECTORY_SYMBOLS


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


def _available_address_bytes(mapped, reserved):
    """Count the union of occupied byte ranges clipped to the app interval."""
    low, high = MIN_APPLICATION_ADDRESS, MAX_APPLICATION_ADDRESS + 1
    occupied = 0
    cursor = low
    for start, end in sorted((*mapped, *reserved)):
        first, last = max(start, cursor), min(end, high)
        if last > first:
            occupied += last - first
            cursor = last
    return high - low - occupied


def system_services(memory, *, page_size, granularity, set_last_error=None,
                    reservation_ranges=None):
    """Checked read-only system queries behind the Win32 memory opt-in."""
    info = system_info_record(page_size, granularity)
    number = PROCESSOR_NUMBER_LAYOUT.pack(0, 0, 0)
    relationships = _relationship_records()
    # Legacy x64 SYSTEM_LOGICAL_PROCESSOR_INFORMATION contains a QWORD
    # mask, DWORD relationship, four padding bytes and 16-byte union.
    # Core flags and NUMA node number are zero; package has no payload.
    legacy = b"".join(struct.pack("<QI20x", ACTIVE_MASK, kind) for kind in
                      (RELATION_PROCESSOR_CORE, RELATION_NUMA_NODE, RELATION_PROCESSOR_PACKAGE))
    group_affinity = GROUP_AFFINITY_LAYOUT.pack(ACTIVE_MASK, 0)
    affinity = ACTIVE_MASK.to_bytes(8, "little")
    # One unallocated, unparked guest CPU set. The identifier is a
    # stable part of this synthetic topology, not a host CPU identity.
    cpu_set = CPU_SET_LAYOUT.pack(CPU_SET_LAYOUT.size, 0, SYNTHETIC_CPU_SET_ID,
                                 0, 0, 0, 0, 0, 0, 0, 0, 0)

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

    def write_record(output, record, *, result=0):
        if not pointer(output):
            return fail()
        try:
            memory.write(output, record)
        except MemoryFault:
            return fail()
        return result  # Zero for the VOID queries, one for BOOL success.

    def directory_query(path, wide):
        # The API takes output first, unlike GetCurrentDirectory. Count
        # characters, not bytes, and never write a truncated path.
        unit = 2 if wide else 1
        data = path.encode("utf-16-le" if wide else "ascii") + bytes(unit)
        required = len(data) // unit
        def query(output=0, capacity=0, *_rest):
            count = unsigned_arg(capacity, 0xffffffff)
            if (count is None or type(output) is not int
                    or not 0 <= output < 1 << 64):
                return fail()
            if count < required:
                return required
            return write_record(output, data, result=required - 1)
        return query

    def backing_usage():
        # One nominal physical/commit backing budget shared by the
        # whole guest and its single synthetic NUMA node.
        total = min(memory.mapped_limit, (1 << 64) - 1)
        return total, min(memory.mapped_size, total)

    def global_memory_status(output=0, *_rest):
        if not pointer(output):
            return fail()
        try:
            if memory.read(output, 4) != struct.pack("<I", MEMORY_STATUS_LAYOUT.size):
                return fail()
            memory.check_write(output, MEMORY_STATUS_LAYOUT.size)
        except MemoryFault:
            return fail()
        # With no pagefile or demand paging, the configured backing
        # budget models both nominal physical capacity and commit limit.
        total, used = backing_usage()
        available = total - used
        total_virtual = MAX_APPLICATION_ADDRESS - MIN_APPLICATION_ADDRESS + 1
        available_virtual = _available_address_bytes(
            memory.mapped_ranges(),
            reservation_ranges() if reservation_ranges is not None else ())
        record = MEMORY_STATUS_LAYOUT.pack(
            MEMORY_STATUS_LAYOUT.size, 100 * used // total, total, available,
            total, available, total_virtual, available_virtual, 0)
        memory.write(output, record)
        return 1

    def get_installed_memory(output=0, *_rest):
        # The configured nominal capacity is not necessarily a whole
        # KiB; round upward so the reported capacity in KiB covers it.
        # This is not a query of host RAM or firmware tables.
        total, _ = backing_usage()
        return write_record(output, ((total + 1023) // 1024).to_bytes(8, "little"),
                            result=1)

    def get_numa_available(node=0, output=0, *_rest, wide=False):
        if unsigned_arg(node, 0xFFFF if wide else 0xFF) != 0:
            return fail()
        total, used = backing_usage()
        return write_record(output, (total - used).to_bytes(8, "little"), result=1)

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

    def write_sized_record(record, output, returned_length, *, length_bytes=4, unit=1):
        """Share checked size-in/out publication for byte and element counts."""
        if record is None or not pointer(returned_length):
            return fail()
        try:
            capacity = int.from_bytes(memory.read(returned_length, length_bytes), "little")
            memory.check_write(returned_length, length_bytes)
        except MemoryFault:
            return fail()
        # Check only the supplied or written extent, not the unused tail.
        # A zero-capacity query does not access the payload at all.
        extent = min(capacity * unit, len(record))
        if extent and pointer(output) and overlap(output, extent, returned_length, length_bytes):
            return fail()
        required = len(record) // unit
        size = required.to_bytes(length_bytes, "little")
        if capacity < required:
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

    def get_cpu_set_information(output=0, capacity=0, returned_length=0,
                                process=0, flags=0, *_rest):
        if type(process) is not int or process not in (0, CURRENT_PROCESS):
            return fail(ERROR_INVALID_HANDLE)
        capacity = unsigned_arg(capacity, 0xffffffff)
        if (capacity is None or unsigned_arg(flags, 0xffffffff) != 0
                or not pointer(returned_length)
                or type(output) is not int or not 0 <= output < 1 << 64):
            return fail()
        # ReturnedLength is output-only, not an in/out size field.
        # A null or short buffer reports exactly the required size.
        # For a non-null buffer validate only its used or supplied prefix.
        extent = min(capacity, len(cpu_set)) if output else 0
        if extent and overlap(output, extent, returned_length, 4):
            return fail()
        try:
            memory.check_write(returned_length, 4)
            if extent:
                memory.check_write(output, extent)
        except MemoryFault:
            return fail()
        size = len(cpu_set).to_bytes(4, "little")
        if not output or capacity < len(cpu_set):
            memory.write(returned_length, size)
            return fail(ERROR_INSUFFICIENT_BUFFER)
        memory.write(output, cpu_set)
        memory.write(returned_length, size)
        return 1

    def get_logical_information(relationship=0, output=0, returned_length=0, *_rest):
        return write_sized_record(relationships.get(unsigned_arg(relationship, 0xFFFFFFFF)),
                                  output, returned_length)

    def get_legacy_information(output=0, returned_length=0, *_rest):
        return write_sized_record(legacy, output, returned_length)

    def get_process_group_affinity(handle=0, group_count=0, group_array=0, *_rest):
        if handle != CURRENT_PROCESS:
            return fail(ERROR_INVALID_HANDLE)
        return write_sized_record(bytes(2), group_array, group_count, length_bytes=2, unit=2)

    def get_numa_highest_node(output=0, *_rest):
        return write_record(output, bytes(4), result=1)

    def get_numa_mask(node=0, output=0, *_rest):
        if unsigned_arg(node, 0xFF) != 0:
            return fail()
        return write_record(output, affinity, result=1)

    def get_numa_mask_ex(node=0, output=0, *_rest):
        if unsigned_arg(node, 0xFFFF) != 0:
            return fail()
        return write_record(output, group_affinity, result=1)

    def write_processor_node(output, width, exists):
        if not pointer(output):
            return fail()
        try:
            memory.write(output, bytes(width) if exists else b"\xff"*width)
        except MemoryFault:
            return fail()
        # Unknown processors return the documented absent-node sentinel
        # and a failed BOOL in this bounded model. Invalid pointers or
        # a malformed PROCESSOR_NUMBER reserved byte write nothing.
        return 1 if exists else fail()

    def get_numa_processor_node(processor=0, output=0, *_rest):
        processor = unsigned_arg(processor, 0xFF)
        if processor is None:
            return fail()
        return write_processor_node(output, 1, processor == 0)

    def get_numa_processor_node_ex(source=0, output=0, *_rest):
        if not pointer(source):
            return fail()
        try:
            group, processor, reserved = PROCESSOR_NUMBER_LAYOUT.unpack(memory.read(source, 4))
        except MemoryFault:
            return fail()
        if reserved:
            return fail()
        # Snapshot the complete input before writing even an aliased output.
        return write_processor_node(output, 2, group == 0 and processor == 0)

    return {
        **{("kernel32.dll", name + suffix): directory_query(path, suffix == "W")
           for name, path in SYSTEM_DIRECTORY_PATHS.items() for suffix in ("A", "W")},
        ("kernel32.dll", "GetSystemInfo"): get_system_info,
        ("kernel32.dll", "GlobalMemoryStatusEx"): global_memory_status,
        ("kernel32.dll", "GetPhysicallyInstalledSystemMemory"): get_installed_memory,
        ("kernel32.dll", "GetNumaAvailableMemoryNode"): get_numa_available,
        ("kernel32.dll", "GetNumaAvailableMemoryNodeEx"): lambda *args: get_numa_available(*args, wide=True),
        ("kernel32.dll", "GetNativeSystemInfo"): get_system_info,
        ("kernel32.dll", "GetActiveProcessorCount"): get_processor_count,
        ("kernel32.dll", "GetMaximumProcessorCount"): get_processor_count,
        ("kernel32.dll", "GetActiveProcessorGroupCount"): lambda *_args: 1,
        ("kernel32.dll", "GetMaximumProcessorGroupCount"): lambda *_args: 1,
        ("kernel32.dll", "GetCurrentProcessorNumber"): lambda *_args: 0,
        ("kernel32.dll", "GetCurrentProcessorNumberEx"): get_processor_ex,
        ("kernel32.dll", "GetProcessAffinityMask"): get_process_affinity,
        ("kernel32.dll", "GetLogicalProcessorInformationEx"): get_logical_information,
        ("kernel32.dll", "GetSystemCpuSetInformation"): get_cpu_set_information,
        ("kernel32.dll", "GetLogicalProcessorInformation"): get_legacy_information,
        ("kernel32.dll", "GetProcessGroupAffinity"): get_process_group_affinity,
        ("kernel32.dll", "GetNumaHighestNodeNumber"): get_numa_highest_node,
        ("kernel32.dll", "GetNumaNodeProcessorMask"): get_numa_mask,
        ("kernel32.dll", "GetNumaNodeProcessorMaskEx"): get_numa_mask_ex,
        ("kernel32.dll", "GetNumaProcessorNode"): get_numa_processor_node,
        ("kernel32.dll", "GetNumaProcessorNodeEx"): get_numa_processor_node_ex,
    }
