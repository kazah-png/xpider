import struct
import tempfile
import unittest
from pathlib import Path

from pe_loader import parse_pe
from tests.test_cli import run_cli
from tests.test_tls import build_image
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.cpu import CPUError
from xpider_emu.sync import (Blocked, EventTable, MAX_OBJECTS, WAIT_FAILED,
                             WAIT_OBJECT_0, WAIT_TIMEOUT)
from xpider_emu.threads import (CLIENT_PROCESS_OFFSET, CLIENT_THREAD_OFFSET,
                                CREATE_SUSPENDED, CURRENT_PROCESS, CURRENT_THREAD,
                                ERROR_INVALID_HANDLE,
                                ERROR_INVALID_PARAMETER, LAST_ERROR_OFFSET,
                                MAX_SUSPEND_COUNT, MAX_THREADS, QUANTUM_STEPS,
                                RESUME_FAILED, STILL_ACTIVE, SYNTHETIC_PROCESS_ID,
                                THREAD_STACK_BASE, THREAD_STACK_SIZE,
                                thread_services)


IMAGE_BASE = 0x140000000
FLAG_RVA = 0x3100
THREAD_FN_RVA = 0x1100
IAT_RVA = 0x20A0
ILT_RVA = 0x2080
NAME_RVA = 0x20D0
DLL_RVA = 0x20C0

# entry: CreateThread(0, 0, thread_fn, 0, 0, NULL); spin until flag; halt.
ENTRY = (
    "48 83 ec 38"                    # sub rsp, 0x38
    "31 c9"                          # xor ecx, ecx
    "31 d2"                          # xor edx, edx
    "49 b8 00 11 00 40 01 00 00 00"  # mov r8, 0x140001100
    "45 31 c9"                       # xor r9d, r9d
    "48 c7 44 24 20 00 00 00 00"  # dwCreationFlags = 0
    "48 c7 44 24 28 00 00 00 00"  # lpThreadId = NULL
    "ff 15 73 10 00 00"              # call [0x20a0]
    "8b 05 cd 20 00 00"              # mov eax, [0x3100]
    "85 c0"                          # test eax, eax
    "74 f6"                          # jz back
    "f4")                            # hlt
THREAD_FN = (
    "c7 05 f6 1f 00 00 01 00 00 00"  # mov dword [0x3100], 1
    "c3")                            # ret to the thread exit sentinel


def make_thread_pe():
    """Build a fixture importing kernel32!CreateThread and using it."""
    text = bytearray(bytes([0x90]) * 0x100)
    entry = bytes.fromhex(ENTRY)
    text[0:len(entry)] = entry
    function = bytes.fromhex(THREAD_FN)
    offset = THREAD_FN_RVA - 0x1000
    text[offset:offset + len(function)] = function

    data = build_image(code=bytes(text), callbacks=(), directory=(0, 0))
    # Import directory at RVA 0x2040 with one kernel32!CreateThread entry.
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, ILT_RVA, 0, 0, DLL_RVA, IAT_RVA)
    struct.pack_into("<QQ", data, 0x480, NAME_RVA, 0)     # ILT at 0x2080
    struct.pack_into("<QQ", data, 0x4A0, NAME_RVA, 0)     # IAT at 0x20A0
    data[0x4C0:0x4CD] = b"kernel32.dll\0"
    struct.pack_into("<H", data, 0x4D0, 0)
    data[0x4D2:0x4D2 + 13] = b"CreateThread\0"
    return data


def make_thread_query_pe(*, explicit_exit=False, main_exit=False, worker_code=0xABCDEF0012345678):
    """Create, poll and join a worker, checking identities and exit status."""
    names = ("CreateThread", "GetCurrentThreadId", "GetCurrentThread", "GetThreadId",
             "GetExitCodeThread", "WaitForSingleObject", "SetEvent")
    if explicit_exit or main_exit:
        names += ("ExitThread",)
    iat = {name: 0x20D0 + i * 8 for i, name in enumerate(names)}
    results = FLAG_RVA
    code = bytearray()

    def emit(hex_code):
        code.extend(bytes.fromhex(hex_code))

    def relative(prefix, target):
        emit(prefix)
        code.extend(struct.pack("<i", target - (0x1000 + len(code) + 4)))

    def call(name):
        relative("ff 15", iat[name])

    def save(slot):
        relative("89 05", results + slot * 4)

    def query_code(slot):
        emit("48 89 d9")                   # mov rcx, rbx (worker handle)
        relative("48 8d 15", results + slot * 4)
        call("GetExitCodeThread")

    emit("48 83 ec 38")
    call("GetCurrentThreadId")
    save(0)
    emit("31 c9 31 d2 49 b8")
    code.extend(struct.pack("<Q", IMAGE_BASE + THREAD_FN_RVA))
    emit("45 31 c9")
    emit("48 c7 44 24 20 00 00 00 00 48 c7 44 24 28 00 00 00 00")
    call("CreateThread")
    emit("48 89 c3")                       # preserve worker handle
    emit("48 89 d9")
    call("GetThreadId")
    save(1)
    query_code(2)
    if main_exit:
        emit("48 b9")
        code.extend(struct.pack("<Q", 0xABCDEF0098765432))
        call("ExitThread")
        emit("b8 01 00 00 00")
        save(10)                          # must not execute
    emit("48 89 d9")
    call("SetEvent")                       # cannot forge thread completion
    save(3)
    emit("48 89 d9 31 d2")
    call("WaitForSingleObject")
    save(4)
    emit("48 89 d9 ba ff ff ff ff")
    call("WaitForSingleObject")            # join, not a spin loop
    save(5)
    query_code(6)
    save(7)
    emit("48 89 d9 31 d2")
    call("WaitForSingleObject")
    save(8)
    emit("f4")
    assert len(code) < THREAD_FN_RVA - 0x1000
    code.extend(bytes(THREAD_FN_RVA - 0x1000 - len(code)))
    emit("48 83 ec 28")
    call("GetCurrentThread")
    emit("48 89 c1")
    call("GetThreadId")
    save(9)
    if explicit_exit:
        emit("48 b9")
        code.extend(struct.pack("<Q", worker_code))
        call("ExitThread")
        emit("b8 01 00 00 00")
        save(11)                          # must not execute
        emit("f4")
    else:
        emit("48 b8")
        code.extend(struct.pack("<Q", worker_code))
        emit("48 83 c4 28 c3")

    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2120, 0x20D0)
    data[0x520:0x52D] = b"kernel32.dll\0"
    for index, name in enumerate(names):
        rva = 0x2140 + 0x20 * index
        struct.pack_into("<Q", data, 0x480 + index * 8, rva)
        struct.pack_into("<Q", data, 0x4D0 + index * 8, rva)
        offset = 0x400 + rva - 0x2000
        data[offset:offset + 2 + len(name) + 1] = b"\0\0" + name.encode("ascii") + b"\0"
    return data


def make_suspended_thread_pe():
    """Pass all six Win64 arguments, wait on a suspended worker, then resume it."""
    names = ("CreateThread", "ResumeThread", "WaitForSingleObject", "GetExitCodeThread")
    iat = {name: 0x20D0 + i * 8 for i, name in enumerate(names)}
    code = bytearray()

    def emit(hex_code):
        code.extend(bytes.fromhex(hex_code))

    def relative(prefix, target):
        emit(prefix)
        code.extend(struct.pack("<i", target - (0x1000 + len(code) + 4)))

    def call(name):
        relative("ff 15", iat[name])

    def save(slot):
        relative("89 05", FLAG_RVA + slot * 4)

    def query_code(slot):
        emit("48 89 d9")
        relative("48 8d 15", FLAG_RVA + slot * 4)
        call("GetExitCodeThread")

    emit("48 83 ec 38 31 c9 31 d2 49 b8")
    code.extend(struct.pack("<Q", IMAGE_BASE + THREAD_FN_RVA))
    emit("45 31 c9")
    emit("48 c7 44 24 20 04 00 00 00")  # fifth argument
    relative("48 8d 05", FLAG_RVA + 4)
    emit("48 89 44 24 28")             # sixth argument: DWORD* thread id
    call("CreateThread")
    emit("48 89 c3 48 89 d9 ba 01 00 00 00")
    call("WaitForSingleObject")
    save(2)
    relative("8b 05", FLAG_RVA)
    save(3)
    query_code(4)
    emit("48 89 d9")
    call("ResumeThread")
    save(5)
    emit("48 89 d9")
    call("ResumeThread")
    save(6)
    emit("48 89 d9 ba ff ff ff ff")
    call("WaitForSingleObject")
    save(7)
    query_code(8)
    emit("48 89 d9")
    call("ResumeThread")
    save(9)
    emit("65 8b 04 25 68 00 00 00")
    save(10)
    emit("f4")
    assert len(code) < THREAD_FN_RVA - 0x1000
    code.extend(bytes(THREAD_FN_RVA - 0x1000 - len(code)))
    emit("b8 01 00 00 00")
    save(0)
    emit("b8 4d 00 00 00 c3")

    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2120, 0x20D0)
    data[0x520:0x52D] = b"kernel32.dll\0"
    for index, name in enumerate(names):
        rva = 0x2140 + 0x20 * index
        struct.pack_into("<Q", data, 0x480 + index * 8, rva)
        struct.pack_into("<Q", data, 0x4D0 + index * 8, rva)
        offset = 0x400 + rva - 0x2000
        data[offset:offset + 2 + len(name) + 1] = b"\0\0" + name.encode("ascii") + b"\0"
    return data


def make_nested_suspension_pe():
    """Suspend a worker twice and then let it suspend itself inside a call."""
    names = ("CreateThread", "SuspendThread", "ResumeThread", "GetCurrentThread",
             "WaitForSingleObject")
    iat = {name: 0x20D0 + i * 8 for i, name in enumerate(names)}
    code = bytearray()

    def emit(hex_code):
        code.extend(bytes.fromhex(hex_code))

    def relative(prefix, target):
        emit(prefix)
        code.extend(struct.pack("<i", target - (0x1000 + len(code) + 4)))

    def call(name):
        relative("ff 15", iat[name])

    def save(slot):
        relative("89 05", FLAG_RVA + slot * 4)

    def copy(source, dest):
        relative("8b 05", FLAG_RVA + source * 4)
        save(dest)

    def worker_call(name, slot):
        emit("48 89 d9")                   # issued worker handle
        call(name)
        save(slot)

    def wait(milliseconds, slot):
        emit("48 89 d9 ba")
        code.extend(struct.pack("<I", milliseconds))
        call("WaitForSingleObject")
        save(slot)

    emit("48 83 ec 38 31 c9 31 d2 49 b8")
    code.extend(struct.pack("<Q", IMAGE_BASE + THREAD_FN_RVA))
    emit("45 31 c9 48 c7 44 24 20 00 00 00 00 48 c7 44 24 28 00 00 00 00")
    call("CreateThread")
    emit("48 89 c3")
    worker_call("SuspendThread", 0)
    worker_call("SuspendThread", 1)
    worker_call("ResumeThread", 2)
    wait(1, 3)
    copy(12, 4)
    worker_call("ResumeThread", 5)
    wait(1, 6)
    copy(12, 7)
    copy(14, 8)
    worker_call("ResumeThread", 9)
    wait(0xFFFFFFFF, 10)
    copy(14, 11)
    emit("f4")
    assert len(code) < THREAD_FN_RVA - 0x1000
    code.extend(bytes(THREAD_FN_RVA - 0x1000 - len(code)))
    emit("48 83 ec 28 b8 01 00 00 00")
    save(12)                               # entered worker
    call("GetCurrentThread")
    emit("48 89 c1")
    call("SuspendThread")                  # resume at the next instruction
    save(13)
    emit("b8 01 00 00 00")
    save(14)
    emit("48 83 c4 28 b8 4d 00 00 00 c3")

    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2120, 0x20D0)
    data[0x520:0x52D] = b"kernel32.dll\0"
    for index, name in enumerate(names):
        rva = 0x2140 + 0x20 * index
        struct.pack_into("<Q", data, 0x480 + index * 8, rva)
        struct.pack_into("<Q", data, 0x4D0 + index * 8, rva)
        offset = 0x400 + rva - 0x2000
        data[offset:offset + 2 + len(name) + 1] = b"\0\0" + name.encode("ascii") + b"\0"
    return data


def make_process_identity_pe():
    """Compare process/thread queries with both threads' GS-relative ClientId fields."""
    names = ("GetCurrentProcessId", "GetCurrentProcess", "GetProcessId",
             "GetProcessIdOfThread", "GetCurrentThreadId", "GetCurrentThread",
             "CreateThread", "WaitForSingleObject")
    iat = {name: 0x20D0 + i * 8 for i, name in enumerate(names)}
    code = bytearray()

    def emit(hex_code):
        code.extend(bytes.fromhex(hex_code))

    def relative(prefix, target):
        emit(prefix)
        code.extend(struct.pack("<i", target - (0x1000 + len(code) + 4)))

    def call(name):
        relative("ff 15", iat[name])

    def save(slot):
        relative("89 05", FLAG_RVA + slot * 4)

    def query_self(first):
        call("GetCurrentProcessId")
        save(first)
        emit("65 8b 04 25 40 00 00 00")
        save(first + 1)
        call("GetCurrentThreadId")
        save(first + 2)
        emit("65 8b 04 25 48 00 00 00")
        save(first + 3)
        call("GetCurrentProcess")
        emit("48 89 c1")
        call("GetProcessId")
        save(first + 4)

    emit("48 83 ec 38")
    query_self(0)
    emit("31 c9 31 d2 49 b8")
    code.extend(struct.pack("<Q", IMAGE_BASE + THREAD_FN_RVA))
    emit("45 31 c9")
    emit("48 c7 44 24 20 00 00 00 00 48 c7 44 24 28 00 00 00 00")
    call("CreateThread")
    emit("48 89 c3 48 89 d9")
    call("GetProcessIdOfThread")
    save(5)
    emit("48 89 d9 ba ff ff ff ff")
    call("WaitForSingleObject")
    save(6)
    emit("48 89 d9")
    call("GetProcessId")  # a worker handle is never a process handle
    save(7)
    emit("65 8b 04 25 68 00 00 00")
    save(8)
    emit("f4")
    assert len(code) < THREAD_FN_RVA - 0x1000
    code.extend(bytes(THREAD_FN_RVA - 0x1000 - len(code)))
    emit("48 83 ec 28")
    query_self(9)
    call("GetCurrentThread")
    emit("48 89 c1")
    call("GetProcessIdOfThread")
    save(14)
    emit("65 8b 04 25 68 00 00 00")
    save(15)
    emit("48 83 c4 28 c3")

    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2120, 0x20D0)
    data[0x520:0x52D] = b"kernel32.dll\0"
    for index, name in enumerate(names):
        rva = 0x2140 + 0x20 * index
        struct.pack_into("<Q", data, 0x480 + index * 8, rva)
        struct.pack_into("<Q", data, 0x4D0 + index * 8, rva)
        offset = 0x400 + rva - 0x2000
        data[offset:offset + 2 + len(name) + 1] = b"\0\0" + name.encode("ascii") + b"\0"
    return data


def make_last_error_pe():
    """Two threads use the services and the same synthetic TEB field."""
    names = ("CreateThread", "GetLastError", "SetLastError",
             "GetThreadId", "WaitForSingleObject")
    iat = {name: 0x20D0 + i * 8 for i, name in enumerate(names)}
    code = bytearray()

    def emit(hex_code):
        code.extend(bytes.fromhex(hex_code))

    def relative(prefix, target):
        emit(prefix)
        code.extend(struct.pack("<i", target - (0x1000 + len(code) + 4)))

    def call(name):
        relative("ff 15", iat[name])

    def save(slot):
        relative("89 05", FLAG_RVA + slot * 4)

    emit("48 83 ec 38")
    call("GetLastError")
    save(0)
    emit("48 b9 78 56 34 12 ef be ad de")  # DWORD truncation
    call("SetLastError")
    emit("65 8b 04 25 68 00 00 00")        # mov eax, gs:[0x68]
    save(1)
    emit("31 c9 31 d2 49 b8")
    code.extend(struct.pack("<Q", IMAGE_BASE + THREAD_FN_RVA))
    emit("45 31 c9")
    emit("48 c7 44 24 20 00 00 00 00 48 c7 44 24 28 00 00 00 00")
    call("CreateThread")
    emit("48 89 c1 ba ff ff ff ff")
    call("WaitForSingleObject")
    save(2)
    call("GetLastError")
    save(3)
    emit("f4")
    assert len(code) < THREAD_FN_RVA - 0x1000
    code.extend(bytes(THREAD_FN_RVA - 0x1000 - len(code)))
    emit("48 83 ec 28")
    call("GetLastError")
    save(4)
    emit("65 c7 04 25 68 00 00 00 aa 55 aa 55") # mov dword gs:[0x68], 0x55aa55aa
    call("GetLastError")
    save(5)
    emit("31 c9")
    call("GetThreadId")                     # invalid handle sets last error
    save(6)
    call("GetLastError")
    save(7)
    emit("48 83 c4 28 c3")

    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2120, 0x20D0)
    data[0x520:0x52D] = b"kernel32.dll\0"
    for index, name in enumerate(names):
        rva = 0x2140 + 0x20 * index
        struct.pack_into("<Q", data, 0x480 + index * 8, rva)
        struct.pack_into("<Q", data, 0x4D0 + index * 8, rva)
        offset = 0x400 + rva - 0x2000
        data[offset:offset + 2 + len(name) + 1] = b"\0\0" + name.encode("ascii") + b"\0"
    return data


def make_close_handle_pe():
    """Close each handle kind in a guest with all three tables enabled."""
    names = ("CreateEventW", "CreateFileW", "CreateThread", "CloseHandle",
             "GetThreadId", "WaitForSingleObject", "GetFileSize")
    iat = {name: 0x20D0 + i * 8 for i, name in enumerate(names)}
    worker_rva = 0x1180  # leave room for the seven-argument open
    code = bytearray()

    def emit(hex_code):
        code.extend(bytes.fromhex(hex_code))

    def relative(prefix, target):
        emit(prefix)
        code.extend(struct.pack("<i", target - (0x1000 + len(code) + 4)))

    def call(name):
        relative("ff 15", iat[name])

    def save(slot):
        relative("89 05", FLAG_RVA + slot * 4)

    emit("48 83 ec 38 31 c9 31 d2 45 31 c0 45 31 c9")
    call("CreateEventW")
    emit("49 89 c4")                      # r12 = event
    relative("48 8d 0d", 0x3180)
    emit("ba 00 00 00 80 45 31 c0 45 31 c9")
    emit("48 c7 44 24 20 03 00 00 00 48 c7 44 24 28 80 00 00 00")
    emit("48 c7 44 24 30 00 00 00 00")
    call("CreateFileW")
    emit("49 89 c5")                      # r13 = file
    emit("31 c9 31 d2 49 b8")
    code.extend(struct.pack("<Q", IMAGE_BASE + worker_rva))
    emit("45 31 c9")
    emit("48 c7 44 24 20 00 00 00 00 48 c7 44 24 28 00 00 00 00")
    call("CreateThread")
    emit("48 89 c3")                      # rbx = worker

    for slot, name, args in (
            (0, "CloseHandle", "48 89 d9"),
            (1, "CloseHandle", "48 89 d9"),
            (2, "GetThreadId", "48 89 d9"),
            (3, "WaitForSingleObject", "48 89 d9 31 d2"),
            (4, "CloseHandle", "4c 89 e1"),
            (5, "WaitForSingleObject", "4c 89 e1 31 d2"),
            (6, "GetFileSize", "4c 89 e9 31 d2"),
            (7, "CloseHandle", "4c 89 e9"),
            (8, "GetFileSize", "4c 89 e9 31 d2")):
        emit(args)
        call(name)
        save(slot)
    emit("f4")
    assert len(code) < worker_rva - 0x1000
    code.extend(bytes(worker_rva - 0x1000 - len(code)))
    emit("b8 2a 00 00 00")
    save(9)                              # worker still ran despite closed handle
    emit("c3")

    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2120, 0x20D0)
    data[0x520:0x52D] = b"kernel32.dll\0"
    for index, name in enumerate(names):
        rva = 0x2140 + 0x20 * index
        struct.pack_into("<Q", data, 0x480 + index * 8, rva)
        struct.pack_into("<Q", data, 0x4D0 + index * 8, rva)
        offset = 0x400 + rva - 0x2000
        data[offset:offset + 2 + len(name) + 1] = b"\0\0" + name.encode("ascii") + b"\0"
    name = "data.txt".encode("utf-16-le") + bytes(2)
    data[0xB80:0xB80 + len(name)] = name
    return data


def make_cpu(**kwargs):
    return create_pe_cpu(parse_pe(build_image(callbacks=(), directory=(0, 0))),
                         return_from_entry=True, win32_threads=True, **kwargs)


class SchedulerTests(unittest.TestCase):
    def test_threads_get_their_own_stack_and_parameters(self):
        cpu = make_cpu()
        scheduler = cpu.scheduler
        self.assertIsNotNone(scheduler)
        self.assertEqual(len(scheduler.threads), 1)
        self.assertEqual(scheduler.create_thread(IMAGE_BASE + THREAD_FN_RVA, 7), 2)
        thread = scheduler.threads[1]
        self.assertEqual(thread.rip, IMAGE_BASE + THREAD_FN_RVA)
        self.assertEqual(thread.regs["rcx"], 7)
        self.assertTrue(THREAD_STACK_BASE <= thread.regs["rsp"]
                        < THREAD_STACK_BASE + THREAD_STACK_SIZE)
        self.assertNotEqual(thread.gs_base, scheduler.threads[0].gs_base)
        self.assertFalse(thread.halted)

    def test_thread_limit_and_invalid_start(self):
        scheduler = make_cpu().scheduler
        self.assertEqual(scheduler.create_thread(0), 0)
        for _ in range(MAX_THREADS - 1):
            self.assertNotEqual(scheduler.create_thread(IMAGE_BASE + 0x1100), 0)
        self.assertEqual(scheduler.create_thread(IMAGE_BASE + 0x1100), 0)

    def test_switch_round_robins_and_reports_completion(self):
        cpu = make_cpu()
        scheduler = cpu.scheduler
        scheduler.create_thread(IMAGE_BASE + 0x1100)
        self.assertTrue(scheduler.switch())
        self.assertEqual(scheduler.index, 1)
        cpu.halted = True                       # the second thread executes HLT
        self.assertTrue(scheduler.switch())     # back to the main thread
        self.assertEqual(scheduler.index, 0)
        self.assertFalse(cpu.halted)            # restored from its saved state
        cpu.halted = True                       # the main thread halts too
        self.assertFalse(scheduler.switch())    # everything stopped


class ThreadServiceTests(unittest.TestCase):
    def test_queries_report_pseudo_handle_identity_and_preserve_invalid_outputs(self):
        for with_sync in (False, True):
            with self.subTest(with_sync=with_sync):
                cpu = make_cpu()
                scheduler = cpu.scheduler
                events = EventTable(scheduler) if with_sync else None
                services = thread_services(scheduler, events=events)
                def call(name, *args):
                    return services[("kernel32.dll", name)](*args)
                pointer = IMAGE_BASE + FLAG_RVA
                self.assertEqual(call("GetCurrentThread"), CURRENT_THREAD)
                self.assertEqual(call("GetThreadId", CURRENT_THREAD), 1)
                handle = call("CreateThread", 0, 0, IMAGE_BASE + THREAD_FN_RVA)
                self.assertEqual(call("GetThreadId", handle), 2)
                self.assertEqual(call("GetExitCodeThread", handle, pointer), 1)
                self.assertEqual(cpu.memory.read(pointer, 4), struct.pack("<I", STILL_ACTIVE))
                for bad in (0, 1, 2, 0xFFFFFFFFFFFFFFFF):
                    self.assertEqual(call("GetThreadId", bad), 0)
                    self.assertEqual(call("GetExitCodeThread", bad, pointer), 0)
                self.assertEqual(call("GetExitCodeThread", handle, 0), 0)
                self.assertEqual(call("GetExitCodeThread", handle, IMAGE_BASE), 0)
                self.assertEqual(cpu.memory.read(pointer, 4), struct.pack("<I", STILL_ACTIVE))
                self.assertTrue(scheduler.switch())
                self.assertEqual(call("GetCurrentThreadId"), 2)
                self.assertEqual(call("GetThreadId", CURRENT_THREAD), 2)
                cpu.regs["rax"] = 0xFEDCBA9876543210
                cpu.halted = True
                self.assertTrue(scheduler.switch())
                self.assertEqual(call("GetExitCodeThread", handle, pointer), 1)
                self.assertEqual(cpu.memory.read(pointer, 4), struct.pack("<I", 0x76543210))
                if events is not None:
                    self.assertEqual(events.reset(handle), 0)
                    self.assertEqual(events.wait(handle, 0), WAIT_OBJECT_0)
                    self.assertEqual(events.wait(handle, 0), WAIT_OBJECT_0)

    def test_process_queries_use_synthetic_identity_and_typed_handles(self):
        cpu = make_cpu()
        scheduler = cpu.scheduler
        events = EventTable(scheduler)
        services = thread_services(scheduler, events=events)
        def call(name, *args):
            return services[("kernel32.dll", name)](*args)
        pid = SYNTHETIC_PROCESS_ID
        self.assertEqual(call("GetCurrentProcess"), CURRENT_PROCESS)
        self.assertEqual(call("GetCurrentProcessId"), pid)
        self.assertEqual(call("GetProcessId", CURRENT_PROCESS), pid)
        self.assertEqual(call("GetProcessIdOfThread", CURRENT_THREAD), pid)
        call("SetLastError", 99)
        handle = call("CreateThread", 0, 0, IMAGE_BASE + THREAD_FN_RVA)
        self.assertEqual(call("GetProcessIdOfThread", handle), pid)
        self.assertEqual(call("GetLastError"), 99)
        self.assertEqual(call("GetProcessId", handle), 0)
        self.assertEqual(call("GetLastError"), ERROR_INVALID_HANDLE)
        for bad in (CURRENT_PROCESS, 0, 1, 0x20000):
            self.assertEqual(call("GetProcessIdOfThread", bad), 0)
            self.assertEqual(call("GetLastError"), ERROR_INVALID_HANDLE)
        for bad in (CURRENT_THREAD, 0, pid, 0x20000):
            self.assertEqual(call("GetProcessId", bad), 0)
        self.assertEqual(call("GetProcessId", CURRENT_PROCESS), pid)
        self.assertEqual(call("GetLastError"), ERROR_INVALID_HANDLE)
        self.assertEqual(call("CloseHandle", CURRENT_PROCESS), 0)
        self.assertEqual(events.wait(CURRENT_PROCESS, 0), WAIT_FAILED)
        self.assertEqual(cpu.memory.read(cpu.gs_base + CLIENT_PROCESS_OFFSET, 16),
                         struct.pack("<QQ", pid, 1))
        self.assertTrue(scheduler.switch())
        self.assertEqual(cpu.memory.read(cpu.gs_base + CLIENT_PROCESS_OFFSET, 16),
                         struct.pack("<QQ", pid, 2))
        self.assertEqual(call("GetCurrentProcessId"), pid)
        self.assertEqual(call("GetLastError"), 0)
        self.assertEqual(call("GetProcessIdOfThread", CURRENT_THREAD), pid)
        self.assertEqual(call("CloseHandle", handle), 1)
        self.assertEqual(call("GetProcessIdOfThread", handle), 0)
        self.assertEqual(call("GetLastError"), ERROR_INVALID_HANDLE)
        self.assertEqual(call("GetProcessIdOfThread", CURRENT_THREAD), pid)

    def test_suspended_creation_checks_flags_and_output_before_allocating(self):
        cpu = make_cpu()
        scheduler = cpu.scheduler
        events = EventTable(scheduler)
        services = thread_services(scheduler, events=events)
        def call(name, *args):
            return services[("kernel32.dll", name)](*args)
        ptr = IMAGE_BASE + FLAG_RVA
        cpu.memory.write(ptr, b"sentinel")
        before = cpu.memory.mapped_ranges()
        for flags, out in ((8, ptr), (CREATE_SUSPENDED, IMAGE_BASE),
                           (CREATE_SUSPENDED, 1)):
            self.assertEqual(call("CreateThread", 0, 0, IMAGE_BASE + THREAD_FN_RVA,
                                  0, flags, out), 0)
            self.assertEqual(call("GetLastError"), ERROR_INVALID_PARAMETER)
            self.assertEqual(scheduler.thread_handles, {})
            self.assertEqual(len(scheduler.threads), 1)
            self.assertEqual(cpu.memory.mapped_ranges(), before)
            self.assertEqual(cpu.memory.read(ptr, 8), b"sentinel")
        handle = call("CreateThread", 0, 0, IMAGE_BASE + THREAD_FN_RVA,
                      0, CREATE_SUSPENDED, ptr)
        self.assertEqual(cpu.memory.read(ptr, 8), struct.pack("<I", 2) + b"inel")
        self.assertEqual(call("GetThreadId", handle), 2)
        self.assertEqual(events.wait(handle, 0), WAIT_TIMEOUT)
        self.assertFalse(scheduler.other_runnable())
        self.assertTrue(scheduler.switch())
        self.assertEqual(scheduler.index, 0)
        scheduler.wake(1)  # an unrelated wake cannot resume initial suspension
        self.assertFalse(scheduler.other_runnable())
        self.assertEqual(call("ResumeThread", CURRENT_PROCESS), RESUME_FAILED)
        self.assertEqual(call("ResumeThread", handle), 1)
        self.assertTrue(scheduler.other_runnable())
        self.assertEqual(call("ResumeThread", handle), 0)
        self.assertTrue(scheduler.switch())
        self.assertEqual(scheduler.index, 1)
        self.assertEqual(call("ResumeThread", CURRENT_THREAD), 0)

    def test_nested_suspend_counts_remain_independent_of_object_waits(self):
        cpu = make_cpu()
        scheduler = cpu.scheduler
        events = EventTable(scheduler)
        services = thread_services(scheduler, events=events)
        def call(name, *args):
            return services[("kernel32.dll", name)](*args)
        handle = call("CreateThread", 0, 0, IMAGE_BASE + THREAD_FN_RVA)
        event = events.create()
        self.assertTrue(scheduler.switch())
        self.assertEqual(scheduler.index, 1)
        with self.assertRaises(Blocked):
            events.wait(event, 1)
        self.assertEqual(scheduler.index, 0)
        self.assertEqual(call("SuspendThread", handle), 0)
        self.assertEqual(call("SuspendThread", handle), 1)
        self.assertEqual(call("ResumeThread", handle), 2)
        self.assertTrue(scheduler.threads[1].blocked)
        self.assertEqual(events.set(event), 1)
        self.assertFalse(scheduler.threads[1].blocked)
        self.assertFalse(scheduler.other_runnable())
        self.assertEqual(call("ResumeThread", handle), 1)
        self.assertEqual(call("ResumeThread", handle), 0)
        self.assertTrue(scheduler.switch())
        self.assertEqual(scheduler.index, 1)
        self.assertEqual(events.wait(event, 1), WAIT_OBJECT_0)

        # Resuming to zero also cannot satisfy a separate unfinished wait.
        second = events.create()
        with self.assertRaises(Blocked):
            events.wait(second, 0xFFFFFFFF)
        self.assertEqual(scheduler.index, 0)
        self.assertEqual(call("SuspendThread", handle), 0)
        self.assertEqual(call("ResumeThread", handle), 1)
        self.assertTrue(scheduler.threads[1].blocked)
        self.assertFalse(scheduler.other_runnable())
        self.assertEqual(events.set(second), 1)
        self.assertTrue(scheduler.other_runnable())

    def test_lone_self_suspended_thread_does_not_execute_or_finish(self):
        cpu = make_cpu()
        scheduler = cpu.scheduler
        services = thread_services(scheduler)
        suspend = services[("kernel32.dll", "SuspendThread")]
        initial_rip, initial_tsc = cpu.rip, cpu.tsc
        self.assertEqual(suspend(CURRENT_THREAD), 0)
        with self.assertRaisesRegex(CPUError, "every guest thread is blocked"):
            cpu.run(max_steps=100)
        self.assertEqual((cpu.rip, cpu.tsc), (initial_rip, initial_tsc))
        self.assertTrue(scheduler.all_blocked())
        self.assertFalse(scheduler.threads[0].halted)

    def test_suspend_limit_invalid_handles_and_last_error(self):
        cpu = make_cpu()
        scheduler = cpu.scheduler
        services = thread_services(scheduler)
        def call(name, *args):
            return services[("kernel32.dll", name)](*args)
        handle = call("CreateThread", 0, 0, IMAGE_BASE + THREAD_FN_RVA,
                      0, CREATE_SUSPENDED, 0)
        call("SetLastError", 99)
        for previous in range(1, MAX_SUSPEND_COUNT):
            self.assertEqual(call("SuspendThread", handle), previous)
        self.assertEqual(call("GetLastError"), 99)
        self.assertEqual(call("SuspendThread", handle), RESUME_FAILED)
        self.assertEqual(call("GetLastError"), ERROR_INVALID_PARAMETER)
        self.assertEqual(scheduler.threads[1].suspend_count, MAX_SUSPEND_COUNT)
        for previous in range(MAX_SUSPEND_COUNT, 0, -1):
            self.assertEqual(call("ResumeThread", handle), previous)
        self.assertEqual(call("ResumeThread", handle), 0)
        self.assertEqual(call("GetLastError"), ERROR_INVALID_PARAMETER)
        for invalid in (0, CURRENT_PROCESS, 0x20000):
            self.assertEqual(call("SuspendThread", invalid), RESUME_FAILED)
            self.assertEqual(call("GetLastError"), ERROR_INVALID_HANDLE)
        self.assertTrue(scheduler.switch())
        cpu.halted = True
        self.assertTrue(scheduler.switch())
        self.assertEqual(call("SuspendThread", handle), RESUME_FAILED)
        self.assertEqual(call("CloseHandle", handle), 1)
        self.assertEqual(call("SuspendThread", handle), RESUME_FAILED)

    def test_idle_scheduler_skips_an_earlier_deadline_on_suspended_thread(self):
        cpu = create_pe_cpu(parse_pe(build_image(code=b"\xf4", callbacks=(), directory=(0, 0))),
                            return_from_entry=True, win32_threads=True)
        scheduler = cpu.scheduler
        services = thread_services(scheduler)
        create = services[("kernel32.dll", "CreateThread")]
        suspend = services[("kernel32.dll", "SuspendThread")]
        handle = create(0, 0, IMAGE_BASE + THREAD_FN_RVA)
        # Main has a finite wait and its saved RIP points to HLT.
        # The worker's earlier deadline expires while it remains suspended.
        scheduler.block_current()
        scheduler.threads[0].waiting_until = 200
        scheduler.threads[1].blocked = True
        scheduler.threads[1].waiting_until = 100
        self.assertEqual(suspend(handle), 0)
        with self.assertRaisesRegex(CPUError, "every guest thread is blocked"):
            cpu.run(max_steps=100)
        self.assertGreaterEqual(cpu.tsc, 200)
        self.assertTrue(scheduler.threads[0].halted)
        self.assertFalse(scheduler.threads[1].blocked)
        self.assertEqual(scheduler.threads[1].suspend_count, 1)

    def test_only_initially_suspended_worker_is_not_mistaken_for_completion(self):
        cpu = make_cpu()
        scheduler = cpu.scheduler
        services = thread_services(scheduler)
        handle = services[("kernel32.dll", "CreateThread")](
            0, 0, IMAGE_BASE + THREAD_FN_RVA, 0, CREATE_SUSPENDED, 0)
        self.assertNotEqual(handle, 0)
        cpu.halted = True
        with self.assertRaisesRegex(CPUError, "every guest thread is blocked"):
            cpu.run(max_steps=100)
        self.assertTrue(scheduler.all_blocked())
        self.assertFalse(scheduler.threads[1].halted)
        self.assertEqual(scheduler.threads[1].suspend_count, 1)

    def test_last_error_is_dword_local_to_teb_and_query_failures_set_it(self):
        cpu = make_cpu()
        scheduler = cpu.scheduler
        services = thread_services(scheduler)
        def call(name, *args):
            return services[("kernel32.dll", name)](*args)
        pointer = IMAGE_BASE + FLAG_RVA
        self.assertEqual(call("GetLastError"), 0)
        call("SetLastError", 0xDEADBEEF12345678)
        self.assertEqual(call("GetLastError"), 0x12345678)
        self.assertEqual(cpu.memory.read(cpu.gs_base + LAST_ERROR_OFFSET, 4),
                         struct.pack("<I", 0x12345678))
        handle = call("CreateThread", 0, 0, IMAGE_BASE + THREAD_FN_RVA)
        self.assertTrue(scheduler.switch())
        self.assertEqual(call("GetLastError"), 0)
        self.assertEqual(call("GetThreadId", 0), 0)
        self.assertEqual(call("GetLastError"), ERROR_INVALID_HANDLE)
        self.assertEqual(call("GetExitCodeThread", 0, pointer), 0)
        self.assertEqual(call("GetLastError"), ERROR_INVALID_HANDLE)
        self.assertEqual(call("GetExitCodeThread", handle, 0), 0)
        self.assertEqual(call("GetLastError"), ERROR_INVALID_PARAMETER)
        self.assertEqual(call("GetExitCodeThread", handle, IMAGE_BASE), 0)
        self.assertEqual(call("GetLastError"), ERROR_INVALID_PARAMETER)
        self.assertEqual(call("GetExitCodeThread", handle, pointer), 1)
        self.assertEqual(call("GetLastError"), ERROR_INVALID_PARAMETER)
        self.assertEqual(call("GetThreadId", handle), 2)
        self.assertEqual(call("GetLastError"), ERROR_INVALID_PARAMETER)
        self.assertTrue(scheduler.switch())
        self.assertEqual(call("GetLastError"), 0x12345678)
        call("SetLastError", 0)
        self.assertEqual(call("GetLastError"), 0)
        self.assertTrue(scheduler.switch())
        self.assertEqual(call("GetLastError"), ERROR_INVALID_PARAMETER)

    def test_close_thread_handle_keeps_worker_runnable_and_invalidates_queries(self):
        for with_sync in (False, True):
            with self.subTest(with_sync=with_sync):
                cpu = make_cpu()
                scheduler = cpu.scheduler
                events = EventTable(scheduler) if with_sync else None
                services = thread_services(scheduler, events=events)
                create = services[("kernel32.dll", "CreateThread")]
                close = services[("kernel32.dll", "CloseHandle")]
                query = services[("kernel32.dll", "GetThreadId")]
                handle = create(0, 0, IMAGE_BASE + THREAD_FN_RVA)
                self.assertEqual(close(handle), 1)
                self.assertEqual(close(handle), 0)
                self.assertEqual(close(CURRENT_THREAD), 0)
                self.assertEqual(query(handle), 0)
                self.assertFalse(scheduler.threads[1].halted)
                if with_sync:
                    self.assertEqual(events.wait(handle, 0), WAIT_FAILED)
                self.assertTrue(scheduler.switch())
                self.assertEqual(scheduler.index, 1)
                cpu.halted = True
                self.assertTrue(scheduler.switch())
                self.assertNotEqual(create(0, 0, IMAGE_BASE + THREAD_FN_RVA), handle)

    def test_close_thread_handle_during_registered_wait_fails_without_losing_waiter(self):
        cpu = make_cpu()
        scheduler = cpu.scheduler
        events = EventTable(scheduler)
        services = thread_services(scheduler, events=events)
        handle = services[("kernel32.dll", "CreateThread")](0, 0, IMAGE_BASE + THREAD_FN_RVA)
        with self.assertRaises(Blocked):
            events.wait(handle, 0xFFFFFFFF)
        self.assertEqual(scheduler.index, 1)
        close = services[("kernel32.dll", "CloseHandle")]
        self.assertEqual(close(handle), 0)
        self.assertTrue(scheduler.threads[0].blocked)
        self.assertEqual(events.get(handle).waiters, {0})
        cpu.halted = True
        self.assertTrue(scheduler.switch())
        self.assertEqual(events.wait(handle, 0), WAIT_OBJECT_0)
        self.assertEqual(close(handle), 1)

    def test_object_exhaustion_does_not_create_an_unwaitable_worker(self):
        cpu = make_cpu()
        scheduler = cpu.scheduler
        events = EventTable(scheduler)
        for _ in range(MAX_OBJECTS):
            self.assertTrue(events.create())
        create = thread_services(scheduler, events=events)[("kernel32.dll", "CreateThread")]
        self.assertEqual(create(0, 0, IMAGE_BASE + THREAD_FN_RVA), 0)
        self.assertEqual(len(scheduler.threads), 1)
        self.assertEqual(scheduler.thread_handles, {})


class ThreadRunnerTests(unittest.TestCase):
    def test_create_thread_service_runs_guest_code(self):
        cpu = create_pe_cpu(parse_pe(make_thread_pe()), return_from_entry=True,
                            win32_threads=True)
        steps = cpu.run(max_steps=20000)
        self.assertGreater(steps, QUANTUM_STEPS)
        self.assertEqual(int.from_bytes(
            cpu.memory.read(IMAGE_BASE + FLAG_RVA, 4), "little"), 1)
        self.assertEqual([thread.halted for thread in cpu.scheduler.threads],
                         [True, True])

    def test_guest_last_error_is_independent_across_join_and_matches_teb(self):
        image = make_last_error_pe()
        cpu = create_pe_cpu(parse_pe(image), return_from_entry=True,
                            win32_threads=True, win32_sync=True)
        cpu.run(max_steps=1000)
        self.assertEqual(struct.unpack("<8I", cpu.memory.read(IMAGE_BASE + FLAG_RVA, 32)),
                         (0, 0x12345678, WAIT_OBJECT_0, 0x12345678,
                          0, 0x55AA55AA, 0, ERROR_INVALID_HANDLE))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last-error.exe"
            path.write_bytes(image)
            result = run_cli("check-pe", str(path), "--win32-threads", "--win32-sync")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_guest_suspended_worker_waits_times_out_then_runs_after_resume(self):
        cpu = create_pe_cpu(parse_pe(make_suspended_thread_pe()),
                            return_from_entry=True, win32_threads=True, win32_sync=True)
        self.assertLess(cpu.run(max_steps=1000), 1000)
        self.assertEqual(struct.unpack("<11I", cpu.memory.read(IMAGE_BASE + FLAG_RVA, 44)),
                         (1, 2, WAIT_TIMEOUT, 0, STILL_ACTIVE, 1, 0,
                          WAIT_OBJECT_0, 77, RESUME_FAILED, ERROR_INVALID_HANDLE))
        self.assertGreaterEqual(cpu.tsc, 1000)
        self.assertTrue(cpu.scheduler.threads[1].halted)

    def test_guest_nested_suspend_and_self_suspend_return_at_service_boundary(self):
        image = make_nested_suspension_pe()
        cpu = create_pe_cpu(parse_pe(image), return_from_entry=True,
                            win32_threads=True, win32_sync=True)
        self.assertLess(cpu.run(max_steps=1000), 1000)
        self.assertEqual(struct.unpack("<15I", cpu.memory.read(IMAGE_BASE + FLAG_RVA, 60)),
                         (0, 1, 2, WAIT_TIMEOUT, 0, 1, WAIT_TIMEOUT, 1, 0, 1,
                          WAIT_OBJECT_0, 1, 1, 0, 1))
        self.assertGreaterEqual(cpu.tsc, 2000)
        self.assertEqual(cpu.scheduler.threads[1].exit_code, 77)
        self.assertEqual(cpu.scheduler.threads[1].suspend_count, 0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested-suspension.exe"
            path.write_bytes(image)
            result = run_cli("check-pe", str(path), "--win32-threads", "--win32-sync")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_guest_process_queries_match_both_thread_client_ids(self):
        image = make_process_identity_pe()
        cpu = create_pe_cpu(parse_pe(image), return_from_entry=True,
                            win32_threads=True, win32_sync=True)
        cpu.run(max_steps=1000)
        pid = SYNTHETIC_PROCESS_ID
        self.assertEqual(struct.unpack("<16I", cpu.memory.read(IMAGE_BASE + FLAG_RVA, 64)),
                         (pid, pid, 1, 1, pid, pid, WAIT_OBJECT_0, 0,
                          ERROR_INVALID_HANDLE, pid, pid, 2, 2, pid, pid, 0))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "process-identity.exe"
            path.write_bytes(image)
            result = run_cli("check-pe", str(path), "--win32-threads", "--win32-sync")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            denied = run_cli("check-pe", str(path), "--win32-sync")
            self.assertNotEqual(denied.returncode, 0)

    def test_guest_observes_thread_identity_and_exit_code_before_and_after_join(self):
        cpu = create_pe_cpu(parse_pe(make_thread_query_pe()), return_from_entry=True,
                             win32_threads=True, win32_sync=True)
        cpu.run(max_steps=1000)
        self.assertEqual(struct.unpack("<10I", cpu.memory.read(IMAGE_BASE + FLAG_RVA, 40)),
                         (1, 2, STILL_ACTIVE, 0, WAIT_TIMEOUT, WAIT_OBJECT_0,
                          0x12345678, 1, WAIT_OBJECT_0, 2))

    def test_worker_exit_thread_does_not_return_or_terminate_main(self):
        cpu = create_pe_cpu(parse_pe(make_thread_query_pe(explicit_exit=True)),
                            return_from_entry=True, win32_threads=True, win32_sync=True)
        cpu.run(max_steps=1000)
        self.assertEqual(struct.unpack("<12I", cpu.memory.read(IMAGE_BASE + FLAG_RVA, 48)),
                         (1, 2, STILL_ACTIVE, 0, WAIT_TIMEOUT, WAIT_OBJECT_0,
                          0x12345678, 1, WAIT_OBJECT_0, 2, 0, 0))
        self.assertIsNone(cpu.exit_code)
        self.assertEqual(cpu.scheduler.threads[1].exit_code, 0x12345678)

    def test_exit_code_equal_to_still_active_does_not_prevent_join(self):
        cpu = create_pe_cpu(parse_pe(make_thread_query_pe(explicit_exit=True,
                                                           worker_code=STILL_ACTIVE)),
                            return_from_entry=True, win32_threads=True, win32_sync=True)
        cpu.run(max_steps=1000)
        results = struct.unpack("<12I", cpu.memory.read(IMAGE_BASE + FLAG_RVA, 48))
        self.assertEqual(results, (1, 2, STILL_ACTIVE, 0, WAIT_TIMEOUT, WAIT_OBJECT_0,
                                   STILL_ACTIVE, 1, WAIT_OBJECT_0, 2, 0, 0))
        self.assertTrue(cpu.scheduler.threads[1].halted)

    def test_main_exit_thread_leaves_worker_runnable_and_both_codes_distinct(self):
        cpu = create_pe_cpu(parse_pe(make_thread_query_pe(main_exit=True)),
                            return_from_entry=True, win32_threads=True, win32_sync=True)
        cpu.run(max_steps=1000)
        results = struct.unpack("<12I", cpu.memory.read(IMAGE_BASE + FLAG_RVA, 48))
        self.assertEqual(results, (1, 2, STILL_ACTIVE, 0, 0, 0, 0, 0, 0, 2, 0, 0))
        self.assertEqual([thread.exit_code for thread in cpu.scheduler.threads],
                         [0x98765432, 0x12345678])
        self.assertTrue(all(thread.halted for thread in cpu.scheduler.threads))
        self.assertIsNone(cpu.exit_code)

    def test_guest_closes_distinct_thread_event_and_file_handles(self):
        cpu = create_pe_cpu(parse_pe(make_close_handle_pe()), return_from_entry=True,
                             win32_threads=True, win32_sync=True, files={"data.txt": b"abc"})
        cpu.run(max_steps=1000)
        self.assertEqual(struct.unpack("<10I", cpu.memory.read(IMAGE_BASE + FLAG_RVA, 40)),
                         (1, 0, 0, WAIT_FAILED, 1, WAIT_FAILED, 3, 1, 0xFFFFFFFF, 42))
        self.assertTrue(cpu.scheduler.threads[1].halted)
        self.assertEqual(cpu.scheduler.thread_handles, {})

    def test_cli_flag_enables_threads(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "threads.exe"
            path.write_bytes(make_thread_pe())
            enabled = run_cli("run-pe", str(path), "--win32-threads")
            disabled = run_cli("run-pe", str(path))
        self.assertEqual(enabled.returncode, 0, enabled.stderr)
        self.assertNotEqual(disabled.returncode, 0)
        self.assertIn("Error:", disabled.stderr)


if __name__ == "__main__":
    unittest.main()
