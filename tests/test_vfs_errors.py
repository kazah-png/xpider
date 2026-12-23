"""Last-error distinctions for the bounded Win64 virtual file API."""
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from tests.test_vfs import IMAGE_BASE, PATH_RVA, find_record
from xpider_emu.cpu import CPU
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.threads import LAST_ERROR_OFFSET, Scheduler, thread_services
from xpider_emu.vfs import INVALID_HANDLE, MAX_SEARCHES, VirtualFiles, file_services


FAIL = 0xFFFFFFFF
PATH, OUT, COUNT, HIGH = 0x1000, 0x2000, 0x2300, 0x2310


class FileErrorTests(unittest.TestCase):
    def setUp(self):
        self.memory = Memory()
        self.memory.map(PATH, 0x1000, "rw")
        self.memory.map(OUT, 0x400, "rw", b"!"*0x400)
        self.table = VirtualFiles({"a.txt": b"abcdef", "b.txt": b"b"})
        self.errors = []
        self.services = file_services(self.table, self.memory, set_last_error=self.errors.append)

    def call(self, name, *args):
        return self.services["kernel32.dll", name](*args)

    def path(self, value):
        self.memory.write(PATH, value.encode("utf-16-le")+b"\0\0")
        return PATH

    def error(self, code, result, name, *args):
        before = len(self.errors)
        self.assertEqual(self.call(name, *args), result)
        self.assertEqual(self.errors[before:], [code])

    def test_create_and_metadata_distinguish_missing_and_bad_args(self):
        missing = self.path("missing")
        self.error(2, INVALID_HANDLE, "CreateFileW", missing, 0x80000000, 0, 0, 3, 0, 0)
        self.error(2, FAIL, "GetFileAttributesW", missing)
        self.error(2, 0, "GetFileAttributesExW", missing, 0, OUT)
        self.error(87, FAIL, "GetFileAttributesW", 0)
        self.error(87, 0, "GetFileAttributesExW", missing, 1, OUT)
        self.error(87, INVALID_HANDLE, "CreateFileW", 0, 0, 0, 0, 3, 0, 0)
        self.error(87, INVALID_HANDLE, "CreateFileW", self.path("a.txt"), 0, 0, 0, 2, 0, 0)
        before = self.errors[:]
        self.assertEqual(self.call("GetFileAttributesW", PATH), 1)
        self.assertEqual(self.call("GetFileAttributesExW", PATH, 0, OUT), 1)
        h = self.call("CreateFileW", PATH, 0, 0, 0, 3, 0, 0)
        self.assertNotEqual(h, INVALID_HANDLE)
        self.assertEqual(self.call("GetFileSize", h, HIGH), 6)
        self.assertEqual(self.call("GetFileSizeEx", h, OUT), 1)
        self.assertEqual(self.errors, before)
        self.error(5, 0, "ReadFile", h, OUT, 3, COUNT, 0)
        self.error(5, FAIL, "SetFilePointer", h, 0, 0, 0)
        self.error(5, 0, "SetFilePointerEx", h, 0, OUT, 0)

    def test_read_and_size_failures_stay_atomic_eof_is_success(self):
        h = self.table.open("a.txt")
        saved = self.memory.read(OUT, 0x400)
        self.error(6, 0, "ReadFile", h+999, OUT, 3, COUNT, 0)
        self.error(87, 0, "ReadFile", h, OUT, 3, COUNT, 1)
        self.error(87, 0, "ReadFile", h, OUT+0x3ff, 3, COUNT, 0)
        self.error(87, 0, "ReadFile", h, COUNT, 3, COUNT, 0)
        self.error(6, FAIL, "GetFileSize", 0, HIGH)
        self.error(87, FAIL, "GetFileSize", h, OUT+0x3ff)
        self.error(87, 0, "GetFileSizeEx", h, 0)
        self.assertEqual(self.memory.read(OUT, 0x400), saved)
        self.assertEqual(self.table.seek(h, 0, 1), 0)
        before = self.errors[:]
        self.assertEqual(self.call("ReadFile", h, OUT, 9, COUNT, 0), 1)
        self.assertEqual(self.memory.read(OUT, 6), b"abcdef")
        self.assertEqual(self.call("ReadFile", h, OUT, 9, COUNT, 0), 1)
        self.assertEqual(self.memory.read(COUNT, 4), bytes(4))
        self.assertEqual(self.errors, before)

    def test_legacy_ambiguous_success_and_negative_seek(self):
        h = self.table.open("a.txt")
        self.memory.write(HIGH, struct.pack("<I", 1))
        self.error(0, FAIL, "SetFilePointer", h, FAIL, HIGH, 0)
        self.assertEqual(self.table.seek(h, 0, 1, allow_past_end=True), 0x1FFFFFFFF)
        self.memory.write(HIGH, struct.pack("<I", 0xFFFFFFFF))
        self.error(131, FAIL, "SetFilePointer", h, FAIL-7, HIGH, 2)
        self.assertEqual(self.memory.read(HIGH, 4), b"\xff"*4)
        self.error(87, FAIL, "SetFilePointer", h, 0, 0, 1)
        self.assertEqual(self.table.seek(h, 0, 1, allow_past_end=True), 0x1FFFFFFFF)
        self.error(131, 0, "SetFilePointerEx", h, (1<<64)-7, OUT, 2)
        self.error(87, 0, "SetFilePointerEx", h, 0, OUT, 3)
        self.error(6, 0, "SetFilePointerEx", h+1, 0, OUT, 0)
        before = self.errors[:]
        self.assertEqual(self.call("SetFilePointerEx", h, 1, OUT, 0), 1)
        self.assertEqual(self.memory.read(OUT, 8), struct.pack("<Q", 1))
        self.assertEqual(self.call("SetFilePointer", h, 1, 0, 1), 2)
        self.assertEqual(self.errors, before)
        # A low DWORD of all ones without a high pointer is also valid here.
        self.assertEqual(self.call("SetFilePointerEx", h, FAIL-1, 0, 0), 1)
        self.error(0, FAIL, "SetFilePointer", h, 1, 0, 1)
        self.error(87, FAIL, "SetFilePointer", h, 1, 0, 1)

    def test_search_distinguishes_exhaustion_bad_handle_and_bad_buffer(self):
        self.error(2, INVALID_HANDLE, "FindFirstFileW", self.path("*.bin"), OUT)
        self.error(87, INVALID_HANDLE, "FindFirstFileW", self.path("*"*260), OUT)
        before = self.errors[:]
        h = self.call("FindFirstFileW", self.path("*.txt"), OUT)
        self.assertEqual(self.memory.read(OUT, 592), find_record("a.txt", 6))
        self.assertEqual(self.errors, before)
        self.error(87, 0, "FindNextFileW", h, OUT+0x3ff)
        self.assertEqual(self.call("FindNextFileW", h, OUT), 1)
        self.assertEqual(self.memory.read(OUT, 592), find_record("b.txt", 1))
        self.error(18, 0, "FindNextFileW", h, OUT)
        self.error(18, 0, "FindNextFileW", h, OUT)
        self.assertEqual(self.memory.read(OUT, 592), find_record("b.txt", 1))
        file = self.table.open("a.txt")
        self.error(6, 0, "FindNextFileW", file, OUT)
        self.error(6, 0, "FindClose", file)
        self.error(6, 0, "CloseHandle", h)
        self.assertEqual(self.call("FindClose", h), 1)
        self.error(6, 0, "FindNextFileW", h, OUT)
        self.assertEqual(self.call("CloseHandle", file), 1)
        self.error(6, 0, "CloseHandle", file)

    def test_bounded_search_capacity_has_distinct_error(self):
        for _ in range(MAX_SEARCHES):
            self.assertNotEqual(self.call("FindFirstFileW", self.path("a.txt"), OUT),
                                INVALID_HANDLE)
        self.error(4, INVALID_HANDLE, "FindFirstFileW", PATH, OUT)
        self.assertEqual(self.call("FindClose", 0x20000), 1)
        self.assertNotEqual(self.call("FindFirstFileW", PATH, OUT), INVALID_HANDLE)


    def test_namespace_exhaustion_and_per_thread_last_error(self):
        self.table._next_handle = INVALID_HANDLE-1
        self.error(8, INVALID_HANDLE, "CreateFileW", self.path("a.txt"), 0, 0, 0, 3, 0, 0)
        self.error(8, INVALID_HANDLE, "FindFirstFileW", PATH, OUT)
        # Bind the actual TEB-backed callback; errors are not stored in
        # the file table shared by the two cooperative threads.
        self.memory.map(0x4000, 0x1000, "rw")
        cpu = CPU(self.memory, rip=0x1000)
        cpu.gs_base = 0x4000
        scheduler = Scheduler(self.memory, cpu)
        thread_api = thread_services(scheduler)
        set_error = thread_api["kernel32.dll", "SetLastError"]
        get_error = thread_api["kernel32.dll", "GetLastError"]
        files = file_services(self.table, self.memory, set_last_error=set_error)
        set_error(99)
        self.assertEqual(scheduler.create_thread(0x1000), 2)
        self.assertTrue(scheduler.switch())
        self.assertEqual(get_error(), 0)
        self.assertEqual(files["kernel32.dll", "GetFileAttributesW"](self.path("missing")), FAIL)
        self.assertEqual(get_error(), 2)
        self.assertTrue(scheduler.switch())
        self.assertEqual(get_error(), 99)
        self.assertEqual(files["kernel32.dll", "GetFileAttributesW"](self.path("a.txt")), 1)
        self.assertEqual(get_error(), 99)
        self.assertTrue(scheduler.switch())
        self.assertEqual(get_error(), 2)


def make_guest():
    names = ("CreateFileW", "SetFilePointer", "GetLastError", "SetLastError", "CloseHandle")
    iat = {name: 0x20C0+i*8 for i, name in enumerate(names)}
    result = 0x3100
    code = bytearray()

    def emit(hexstr):
        code.extend(bytes.fromhex(hexstr))

    def rel(prefix, target):
        emit(prefix)
        code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))

    def call(name):
        rel("ff 15", iat[name])

    def record(slot):
        rel("89 05", result+slot*4)

    emit("48 83 ec 38 b9 63 00 00 00")
    call("SetLastError")
    rel("48 8d 0d", PATH_RVA)
    emit("ba 00 00 00 80 45 31 c0 45 31 c9")
    emit("48 c7 44 24 20 03 00 00 00 48 c7 44 24 28 00 00 00 00 48 c7 44 24 30 00 00 00 00")
    call("CreateFileW")
    emit("48 89 c3")
    record(0)
    call("GetLastError")
    record(1)
    # Seek to 1:ffffffff, which is a valid result despite its low DWORD.
    rel("4c 8d 05", 0x3080)
    emit("41 c7 00 01 00 00 00 48 89 d9 ba ff ff ff ff 45 31 c9")
    call("SetFilePointer")
    record(2)
    call("GetLastError")
    record(3)
    emit("48 89 d9")
    call("CloseHandle")
    record(4)
    emit("48 89 d9")
    call("CloseHandle")
    record(5)
    call("GetLastError")
    record(6)
    emit("48 83 c4 38 31 c0 c3")
    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2100, 0x20C0)
    data[0x500:0x50D] = b"kernel32.dll\0"
    for i, name in enumerate(names):
        rva = 0x2120+0x20*i
        struct.pack_into("<Q", data, 0x480+i*8, rva)
        struct.pack_into("<Q", data, 0x4C0+i*8, rva)
        at = 0x400+rva-0x2000
        record_bytes = b"\0\0"+name.encode("ascii")+b"\0"
        data[at:at+len(record_bytes)] = record_bytes
    path = "a.txt".encode("utf-16-le")+b"\0\0"
    data[0x600:0x600+len(path)] = path
    return data


class FileErrorGuestTests(unittest.TestCase):
    def test_actual_guest_last_error_and_combined_close_dispatch(self):
        cpu = create_pe_cpu(parse_pe(make_guest()), return_from_entry=True,
                            files={"a.txt": b"abc"}, win32_threads=True, win32_sync=True)
        cpu.run(max_steps=1000)
        results = struct.unpack("<7I", cpu.memory.read(IMAGE_BASE+0x3100, 28))
        self.assertEqual(results, (0x20000, 99, FAIL, 0, 1, 0, 6))
        self.assertEqual(cpu.memory.read(cpu.gs_base+LAST_ERROR_OFFSET, 4), struct.pack("<I", 6))
