import struct
import tempfile
import unittest
from pathlib import Path

from pe_loader import parse_pe
from tests.test_cli import run_cli
from tests.test_tls import build_image
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.vfs import (FILE_HANDLE_BASE, FIND_DATA_SIZE, INVALID_HANDLE, MAX_FILE_BYTES, MAX_FILES,
                            MAX_SEARCHES,
                            MAX_FILE_POSITION, VirtualFiles, file_services,
                            load_directory, normalize_name)


IMAGE_BASE = 0x140000000
PATH_RVA = 0x2200
BUFFER_RVA = 0x3000
READ_PTR_RVA = 0x3020
IAT_RVAS = {"CreateFileW": 0x20B0, "ReadFile": 0x20B8, "CloseHandle": 0x20C0,
            "GetFileSizeEx": 0x20C8, "SetFilePointerEx": 0x20D0}
NAME_RVAS = {"CreateFileW": 0x2100, "ReadFile": 0x2120, "CloseHandle": 0x2140,
             "GetFileSizeEx": 0x2160, "SetFilePointerEx": 0x2180}
SIZE_RVA = 0x3030
POSITION_RVA = 0x3038
ILT_RVA = 0x2080
DLL_RVA = 0x20E0


def find_record(name, size):
    # Independent byte layout of WIN32_FIND_DATAW for Win64.
    expected = bytearray(592)
    expected[0:4] = (1).to_bytes(4, "little")
    expected[4:28] = (116444736000000000).to_bytes(8, "little") * 3
    expected[28:32] = (size >> 32).to_bytes(4, "little")
    expected[32:36] = (size & 0xFFFFFFFF).to_bytes(4, "little")
    encoded = name.encode("utf-16-le")
    expected[44:44 + len(encoded)] = encoded
    return bytes(expected)


class VirtualFilesTests(unittest.TestCase):
    def test_open_read_seek_and_close(self):
        table = VirtualFiles({"data.txt": b"hello world"})
        handle = table.open("C:\\game\\DATA.TXT")
        self.assertNotEqual(handle, INVALID_HANDLE)
        self.assertEqual(table.read(handle, 5), b"hello")
        self.assertEqual(table.read(handle, 100), b" world")
        self.assertEqual(table.read(handle, 5), b"")
        self.assertEqual(table.seek(handle, 6), 6)
        self.assertEqual(table.read(handle, 5), b"world")
        self.assertEqual(table.seek(handle, -5, 2), 6)
        self.assertEqual(table.seek(handle, 1, 1), 7)
        self.assertEqual(table.seek(handle, 100), None)
        self.assertEqual(table.size(handle), 11)
        self.assertEqual(table.close(handle), 1)
        self.assertEqual(table.close(handle), 0)
        self.assertEqual(table.read(handle, 1), None)

    def test_create_file_validates_disposition_access_and_optional_arguments(self):
        memory = Memory()
        memory.map(0x1000, 0x100, "rw")
        memory.write(0x1000, "data.txt".encode("utf-16-le") + bytes(2))
        table = VirtualFiles({"data.txt": b"data", "empty": b""})
        create = file_services(table, memory)[("kernel32.dll", "CreateFileW")]
        # access, share, security, disposition, flags, template
        bad = ((0x80000000, 1, 0, 0, 0x80, 0),
               (0x80000000, 1, 0, 1, 0x80, 0),
               (0x80000000, 1, 0, 2, 0x80, 0),
               (0x80000000, 1, 0, 4, 0x80, 0),
               (0x80000000, 1, 0, 5, 0x80, 0),
               (0x40000000, 1, 0, 3, 0x80, 0),
               (0xC0000000, 1, 0, 3, 0x80, 0),
               (0x80000000, 8, 0, 3, 0x80, 0),
               (0x80000000, 1, 1, 3, 0x80, 0),
               (0x80000000, 1, 0, 3, 0x40000000, 0),
               (0x80000000, 1, 0, 3, 0x04000000, 0),
               (0x80000000, 1, 0, 3, 0x80, 1))
        for args in bad:
            with self.subTest(args=args):
                self.assertEqual(create(0x1000, *args), INVALID_HANDLE)
        for pointer in (0, 0x3000, 0x10FF):
            self.assertEqual(create(pointer, 0x80000000, 1, 0, 3, 0x80, 0),
                             INVALID_HANDLE)
        # DWORD arguments ignore the upper half of the ABI slot.
        high = 0xDEADBEEF00000000
        handle = create(0x1000, high | 0x80000000, high | 7, 0,
                        high | 3, high | 0x80, 0)
        self.assertEqual(handle, FILE_HANDLE_BASE)
        self.assertEqual(table.read(handle, 4), b"data")
        self.assertEqual(table.close(handle), 1)
        self.assertEqual(table.named_size("empty"), 0)

    def test_read_file_rejects_bad_outputs_before_consuming(self):
        memory = Memory()
        memory.map(0x1000, 0x40, "rw", b"!" * 0x40)
        memory.map(0x2000, 4, "r", b"rooo")
        table = VirtualFiles({"a": b"abcdef"})
        handle = table.open("a")
        read = file_services(table, memory)[("kernel32.dll", "ReadFile")]
        for buffer, size, count, overlapped in (
                (0, 2, 0x1020, 0), (0x3000, 2, 0x1020, 0),
                (0x103F, 2, 0x1020, 0), (0x2000, 2, 0x1020, 0),
                (0x1000, 2, 0, 0), (0x1000, 2, 0x2000, 0),
                (0x1000, 2, 0x103D, 0), (0x1000, 2, 0x3000, 0),
                (0x1000, 2, 0x1001, 0), (0x1002, 2, 0x1000, 0),
                (0x1000, 2, 0x1020, 1)):
            with self.subTest(buffer=buffer, count=count, overlapped=overlapped):
                self.assertEqual(read(handle, buffer, size, count, overlapped), 0)
                self.assertEqual(memory.read(0x1000, 0x40), b"!" * 0x40)
                self.assertEqual(table.seek(handle, 0, 1), 0)
        self.assertEqual(read(INVALID_HANDLE, 0x1000, 2, 0x1020, 0), 0)
        self.assertEqual(memory.read(0x1000, 0x40), b"!" * 0x40)
        self.assertEqual(read(handle, 0x1000, 2, 0x1020, 0), 1)
        self.assertEqual(memory.read(0x1000, 4), b"ab!!")
        self.assertEqual(memory.read(0x1020, 5), b"\x02\0\0\0!")
        self.assertEqual(table.seek(handle, 0, 1), 2)
        self.assertEqual(table.read(handle, 4), b"cdef")

    def test_read_file_handles_low_dword_short_reads_and_eof(self):
        memory = Memory()
        memory.map(0x1000, 4, "rw", b"!!!!")
        memory.map(0x2000, 5, "rw", b"?????")
        table = VirtualFiles({"a": b"abc", "empty": b""})
        handle = table.open("a")
        read = file_services(table, memory)[("kernel32.dll", "ReadFile")]
        self.assertEqual(read(handle, 0, 0xDEADBEEF00000000, 0x2000, 0), 1)
        self.assertEqual(memory.read(0x2000, 5), bytes(4) + b"?")
        self.assertEqual(table.seek(handle, 0, 1), 0)
        self.assertEqual(read(handle, 0x1000, 0xDEADBEEF00000002, 0x2000, 0), 1)
        self.assertEqual(memory.read(0x1000, 4), b"ab!!")
        self.assertEqual(memory.read(0x2000, 5), b"\x02\0\0\0?")
        # Only the actual payload is checked, not the enormous request.
        self.assertEqual(read(handle, 0x1003, 0xFFFFFFFF, 0x2000, 0), 1)
        self.assertEqual(memory.read(0x1000, 4), b"ab!c")
        self.assertEqual(memory.read(0x2000, 5), b"\x01\0\0\0?")
        self.assertEqual(read(handle, 0x1000, 1, 0x2000, 0), 1)
        self.assertEqual(memory.read(0x1000, 4), b"ab!c")
        self.assertEqual(memory.read(0x2000, 5), bytes(4) + b"?")
        self.assertEqual(table.seek(handle, 1 << 35, allow_past_end=True), 1 << 35)
        self.assertEqual(read(handle, 0x1000, 1, 0x2000, 0), 1)
        self.assertEqual(table.seek(handle, 0, 1, allow_past_end=True), 1 << 35)
        empty = table.open("empty")
        self.assertEqual(read(empty, 0x1000, 10, 0x2000, 0), 1)
        self.assertEqual(memory.read(0x2000, 5), bytes(4) + b"?")

    def test_metadata_only_open_cannot_read_or_seek(self):
        memory = Memory()
        memory.map(0x1000, 0x100, "rw", bytes([0xCC]) * 0x100)
        memory.write(0x1000, b"a\0\0\0")
        table = VirtualFiles({"a": b"abc"})
        services = file_services(table, memory)
        create = services[("kernel32.dll", "CreateFileW")]
        metadata = create(0x1000, 0, 7, 0, 3, 0, 0)
        read = create(0x1000, 0x80000000, 7, 0, 3, 1, 0)
        self.assertNotEqual(metadata, INVALID_HANDLE)
        self.assertNotEqual(read, INVALID_HANDLE)
        self.assertEqual(services[("kernel32.dll", "ReadFile")](metadata, 0x1040, 3, 0x1048, 0), 0)
        self.assertEqual(services[("kernel32.dll", "SetFilePointerEx")](metadata, 1, 0x1040), 0)
        self.assertEqual(table.seek(metadata, 0), None)
        self.assertEqual(memory.read(0x1040, 16), b"\xcc" * 16)
        self.assertEqual(table.size(metadata), 3)
        self.assertEqual(table.read(read, 3), b"abc")
        self.assertEqual(table.close(metadata), 1)
        self.assertEqual(table.close(read), 1)

    def test_extended_seek_past_eof_keeps_the_file_read_only(self):
        table = VirtualFiles({"a": b"abcdef"})
        handle = table.open("a")
        other = table.open("a")
        memory = Memory()
        memory.map(0x1000, 0x100, "rw", bytes([0xCC]) * 0x100)
        services = file_services(table, memory)
        seek = services[("kernel32.dll", "SetFilePointerEx")]
        size = services[("kernel32.dll", "GetFileSizeEx")]
        self.assertEqual(seek(handle, 1 << 34, 0x1000), 1)
        self.assertEqual(int.from_bytes(memory.read(0x1000, 8), "little"), 1 << 34)
        self.assertEqual(table.read(handle, 16), b"")
        self.assertEqual(size(handle, 0x1008), 1)
        self.assertEqual(memory.read(0x1008, 8), b"\x06" + bytes(7))
        self.assertEqual(memory.read(0x1010, 1), b"\xcc")
        self.assertEqual(table.read(other, 1), b"a")
        self.assertEqual(seek(handle, (1 << 64) - 2, 0, 2), 1)
        self.assertEqual(table.read(handle, 16), b"ef")

    def test_failed_extended_seek_does_not_change_position_or_output(self):
        table = VirtualFiles({"a": b"abc"})
        handle = table.open("a")
        memory = Memory()
        memory.map(0x1000, 8, "rw", b"sentinel")
        memory.map(0x2000, 8, "r")
        services = file_services(table, memory)
        seek = services[("kernel32.dll", "SetFilePointerEx")]
        size = services[("kernel32.dll", "GetFileSizeEx")]
        self.assertEqual(seek(handle, 1, 0x2000), 0)
        self.assertEqual(seek(handle, (1 << 64) - 1, 0x1000, 1), 0)
        self.assertEqual(seek(handle, MAX_FILE_POSITION + 1, 0x1000), 0)
        self.assertEqual(seek(handle, 1, 0x1000, 3), 0)
        self.assertEqual(size(handle, 0), 0)
        self.assertEqual(size(handle, 0x2000), 0)
        self.assertEqual(size(INVALID_HANDLE, 0x1000), 0)
        self.assertEqual(memory.read(0x1000, 8), b"sentinel")
        self.assertEqual(table.read(handle, 1), b"a")

    def test_named_file_attributes_do_not_open_or_move_a_handle(self):
        table = VirtualFiles({"data.txt": b"abc", "empty": b""})
        handle = table.open("data.txt")
        self.assertEqual(table.read(handle, 1), b"a")
        memory = Memory()
        memory.map(0x1000, 0x100, "rw", bytes([0xCC]) * 0x100)
        memory.write(0x1000, "C:/DIR/DATA.TXT".encode("utf-16-le") + bytes(2))
        memory.write(0x1040, "empty".encode("utf-16-le") + bytes(2))
        services = file_services(table, memory)
        attr = services[("kernel32.dll", "GetFileAttributesW")]
        extended = services[("kernel32.dll", "GetFileAttributesExW")]
        self.assertEqual(attr(0x1000), 1)
        self.assertEqual(extended(0x1000, 0, 0x1080), 1)
        self.assertEqual(memory.read(0x1080, 36), struct.pack("<IQQQII", 1, *([116444736000000000] * 3), 0, 3))
        self.assertEqual(memory.read(0x10A4, 1), b"\xcc")
        self.assertEqual(attr(0x1040), 1)
        self.assertEqual(extended(0x1040, 0, 0x1080), 1)
        self.assertEqual(memory.read(0x1080, 36), struct.pack("<IQQQII", 1, *([116444736000000000] * 3), 0, 0))
        self.assertEqual(table.read(handle, 2), b"bc")
        self.assertEqual(table.open("empty"), handle + 1)

    def test_invalid_attribute_queries_leave_output_untouched(self):
        memory = Memory()
        memory.map(0x1000, 0x100, "rw", bytes([0xCC]) * 0x100)
        memory.write(0x1000, b"a\0\0\0")
        memory.write(0x1010, b"z\0\0\0")
        memory.write(0x1020, b"\x00\xd8\0\0")  # unpaired surrogate
        memory.map(0x2000, 36, "r")
        services = file_services(VirtualFiles({"a": b"x"}), memory)
        attr = services[("kernel32.dll", "GetFileAttributesW")]
        extended = services[("kernel32.dll", "GetFileAttributesExW")]
        for invalid in (0, 0x1010, 0x1020, 0x3000, 0x10FE):
            self.assertEqual(attr(invalid), 0xFFFFFFFF)
            self.assertEqual(extended(invalid, 0, 0x1080), 0)
        self.assertEqual(extended(0x1000, 1, 0x1080), 0)
        self.assertEqual(extended(0x1000, 0, 0), 0)
        self.assertEqual(extended(0x1000, 0, 0x2000), 0)
        self.assertEqual(extended(0x1000, 0, 0x10E0), 0)
        self.assertEqual(memory.read(0x1080, 0x80), b"\xcc" * 0x80)

    def test_file_search_order_and_independent_typed_handles(self):
        table = VirtualFiles({"Z.dat": b"zz", "A.DAT": b"", "notes": b"abc",
                              "b.dat": b"b"})
        file_handle = table.open("z.dat")
        self.assertEqual(table.read(file_handle, 1), b"z")
        first, record = table.find_first("C:/assets/?.DAT")
        second, other_record = table.find_first("*.dat")
        self.assertNotEqual(first, second)
        self.assertEqual(record, find_record("a.dat", 0))
        self.assertEqual(other_record, record)
        self.assertEqual(table.find_next(first), find_record("b.dat", 1))
        self.assertEqual(table.find_next(first), find_record("z.dat", 2))
        self.assertIsNone(table.find_next(first))
        self.assertIsNone(table.find_next(first))
        self.assertEqual(table.find_next(second), find_record("b.dat", 1))
        self.assertIsNone(table.read(first, 1))
        self.assertIsNone(table.seek(first, 0))
        self.assertIsNone(table.size(first))
        self.assertIsNone(table.find_next(file_handle))
        self.assertEqual(table.close(first), 0)
        self.assertEqual(table.find_close(file_handle), 0)
        self.assertEqual(table.read(file_handle, 1), b"z")
        self.assertEqual(table.find_close(first), 1)
        self.assertEqual(table.find_close(first), 0)
        self.assertEqual(table.find_next(second), find_record("z.dat", 2))
        self.assertEqual(table.find_close(second), 1)
        self.assertGreater(table.open("notes"), second)

    def test_flat_search_wildcards_and_utf16_name_limit(self):
        long_name = "x" * 258 + "😀"
        fitting = "a" * 257 + "😀"
        table = VirtualFiles({"[a].txt": b"1", "a.txt": b"2", "README": b"3",
                              fitting: b"4", long_name: b"5"})
        handle, record = table.find_first("[A].txt")
        self.assertEqual(record, find_record("[a].txt", 1))
        self.assertIsNone(table.find_next(handle))
        table.find_close(handle)
        handle, record = table.find_first("*.*")
        self.assertEqual(record, find_record("[a].txt", 1))
        self.assertEqual(table.find_next(handle), find_record("a.txt", 1))
        self.assertEqual(table.find_next(handle), find_record(fitting, 1))
        self.assertEqual(table.find_next(handle), find_record("readme", 1))
        self.assertIsNone(table.find_next(handle))
        for pattern in ("", "no-match*", "dir/", long_name):
            self.assertEqual(table.find_first(pattern), (INVALID_HANDLE, None))

    def test_search_limit_and_exhaustion_require_find_close(self):
        table = VirtualFiles({"a": b"x"})
        handles = [table.find_first("*")[0] for _ in range(MAX_SEARCHES)]
        self.assertEqual(len(set(handles)), MAX_SEARCHES)
        self.assertNotIn(INVALID_HANDLE, handles)
        self.assertIsNone(table.find_next(handles[0]))
        self.assertEqual(table.find_first("*"), (INVALID_HANDLE, None))
        self.assertEqual(table.find_close(handles[0]), 1)
        handle, record = table.find_first("*")
        self.assertGreater(handle, max(handles))
        self.assertEqual(record, find_record("a", 1))

    def test_search_services_validate_whole_output_before_advancing(self):
        memory = Memory()
        memory.map(0x1000, 0x100, "rw")
        memory.write(0x1000, "*.dat".encode("utf-16-le") + bytes(2))
        memory.write(0x1020, "missing".encode("utf-16-le") + bytes(2))
        memory.write(0x1040, b"\x00\xd8\0\0")
        memory.map(0x2000, FIND_DATA_SIZE + 1, "rw", bytes([0xCC]) * (FIND_DATA_SIZE + 1))
        memory.map(0x3000, FIND_DATA_SIZE, "r")
        table = VirtualFiles({"a.dat": b"a", "b.dat": b"bb"})
        services = file_services(table, memory)
        first = services[("kernel32.dll", "FindFirstFileW")]
        following = services[("kernel32.dll", "FindNextFileW")]
        close = services[("kernel32.dll", "FindClose")]
        for address, output in ((0, 0x2000), (0x1020, 0x2000), (0x1040, 0x2000),
                                (0x4000, 0x2000), (0x1000, 0), (0x1000, 0x3000),
                                (0x1000, 0x2002)):
            self.assertEqual(first(address, output), INVALID_HANDLE)
        self.assertEqual(memory.read(0x2000, FIND_DATA_SIZE + 1),
                         bytes([0xCC]) * (FIND_DATA_SIZE + 1))
        handle = first(0x1000, 0x2000)
        self.assertEqual(handle, FILE_HANDLE_BASE)
        self.assertEqual(memory.read(0x2000, FIND_DATA_SIZE), find_record("a.dat", 1))
        for output in (0, 0x3000, 0x2002):
            self.assertEqual(following(handle, output), 0)
        self.assertEqual(following(handle, 0x2000), 1)
        self.assertEqual(memory.read(0x2000, FIND_DATA_SIZE), find_record("b.dat", 2))
        self.assertEqual(following(handle, 0x2000), 0)
        self.assertEqual(memory.read(0x2000, FIND_DATA_SIZE + 1),
                         find_record("b.dat", 2) + b"\xcc")
        self.assertEqual(close(handle), 1)
        self.assertEqual(following(handle, 0x2000), 0)
        self.assertEqual(close(handle), 0)

    def test_missing_files_and_limits(self):
        table = VirtualFiles({"a": b"x"})
        self.assertEqual(table.open("b"), INVALID_HANDLE)
        self.assertEqual(normalize_name("\\\\?\\C:\\Dir\\File.bin"), "file.bin")
        self.assertEqual(normalize_name("dir/sub/name.BIN"), "name.bin")
        with self.assertRaises(ValueError):
            VirtualFiles({"big": bytes(MAX_FILE_BYTES + 1)})
        with self.assertRaises(ValueError):
            VirtualFiles({f"f{index}": b"" for index in range(MAX_FILES + 1)})
        with self.assertRaises(TypeError):
            VirtualFiles({"bad": "text"})
        with self.assertRaises(ValueError):
            VirtualFiles({"": b"x"})

    def test_load_directory_reads_regular_files_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "b.txt").write_bytes(b"second")
            (root / "a.txt").write_bytes(b"first")
            (root / "sub").mkdir()
            files = load_directory(root)
        self.assertEqual(files, {"a.txt": b"first", "b.txt": b"second"})
        with self.assertRaises(ValueError):
            load_directory(Path(directory) / "missing")


def assemble_entry(extended=False, *, open_only=False, access=0x80000000,
                   disposition=3, flags=0x80, template=0, retry_read=False):
    code = bytearray()
    patches = []

    def emit(data: str) -> None:
        code.extend(bytes.fromhex(data))

    def call(name: str) -> None:
        start = len(code)
        emit("ff 15")
        at = len(code)
        code.extend(bytes(4))
        patches.append((at, start + 6, IAT_RVAS[name]))

    def address(prefix: str, value: int) -> None:
        emit(prefix + " " + value.to_bytes(8, "little").hex())

    emit("48 83 ec 38")                          # home area + three stack arguments
    address("48 b9", IMAGE_BASE + PATH_RVA)      # mov rcx, path
    emit("ba " + access.to_bytes(4, "little").hex())
    emit("45 31 c0 45 31 c9")
    for slot, value in ((0x20, disposition), (0x28, flags), (0x30, template)):
        address("48 b8", value)
        emit("48 89 44 24 " + f"{slot:02x}")
    call("CreateFileW")
    if open_only:
        emit("f4")
        for at, next_offset, target in patches:
            code[at:at + 4] = (target - (0x1000 + next_offset)).to_bytes(4, "little", signed=True)
        return bytes(code)
    emit("48 89 c3")                             # mov rbx, rax
    if extended:
        emit("48 89 d9")                        # mov rcx, rbx
        address("48 ba", IMAGE_BASE + SIZE_RVA) # mov rdx, size output
        call("GetFileSizeEx")
        emit("48 89 d9 48 c7 c2 fc ff ff ff")   # handle, distance -4
        address("49 b8", IMAGE_BASE + POSITION_RVA)
        emit("41 b9 02 00 00 00")               # FILE_END
        call("SetFilePointerEx")
    def read_call(overlapped):
        emit("48 89 d9")                         # mov rcx, rbx
        address("48 ba", IMAGE_BASE + BUFFER_RVA)
        emit("41 b8 10 00 00 00")                # mov r8d, 16
        address("49 b9", IMAGE_BASE + READ_PTR_RVA)
        address("48 b8", overlapped)
        emit("48 89 44 24 20")                   # fifth argument
        call("ReadFile")

    if retry_read:
        read_call(1)
        emit("89 c6")                           # esi = rejected result
    read_call(0)
    emit("48 89 d9")                             # mov rcx, rbx
    call("CloseHandle")
    address("48 ba", IMAGE_BASE + BUFFER_RVA)
    emit("8b 02")                                # mov eax, [rdx]
    emit("f4")
    for at, next_offset, target in patches:
        code[at:at + 4] = (target - (0x1000 + next_offset)).to_bytes(
            4, "little", signed=True)
    return bytes(code)


def make_vfs_pe(extended=False, **open_options):
    data = build_image(code=assemble_entry(extended, **open_options), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, ILT_RVA, 0, 0, DLL_RVA,
                     IAT_RVAS["CreateFileW"])
    symbols = tuple(IAT_RVAS) if extended else tuple(IAT_RVAS)[:3]
    for index, symbol in enumerate(symbols):
        struct.pack_into("<Q", data, 0x480 + index * 8, NAME_RVAS[symbol])
        struct.pack_into("<Q", data, 0x4B0 + index * 8, NAME_RVAS[symbol])
        offset = 0x400 + (NAME_RVAS[symbol] - 0x2000)
        struct.pack_into("<H", data, offset, 0)
        data[offset + 2:offset + 2 + len(symbol) + 1] = symbol.encode("ascii") + b"\0"
    data[0x4E0:0x4ED] = b"kernel32.dll\0"
    path = "data.txt".encode("utf-16-le") + bytes(2)
    data[0x600:0x600 + len(path)] = path
    return data


def make_attributes_pe():
    # A guest can inspect an asset before deciding whether to open it.
    code = bytearray.fromhex("48 83 ec 28 48 b9")
    code += struct.pack("<Q", IMAGE_BASE + PATH_RVA)
    code += bytes.fromhex("31 d2 49 b8")
    code += struct.pack("<Q", IMAGE_BASE + BUFFER_RVA)
    code += bytes.fromhex("ff 15")
    code += struct.pack("<i", 0x20B0 - (0x1000 + len(code) + 4))
    code += bytes.fromhex("f4")
    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, ILT_RVA, 0, 0, DLL_RVA, 0x20B0)
    struct.pack_into("<Q", data, 0x480, 0x2100)
    struct.pack_into("<Q", data, 0x4B0, 0x2100)
    symbol = b"GetFileAttributesExW\0"
    data[0x502:0x502 + len(symbol)] = symbol
    data[0x4E0:0x4ED] = b"kernel32.dll\0"
    path = "data.txt".encode("utf-16-le") + bytes(2)
    data[0x600:0x600 + len(path)] = path
    return data


def make_search_pe():
    names = ("FindFirstFileW", "FindNextFileW", "FindClose")
    iat = {name: 0x20B0 + index * 8 for index, name in enumerate(names)}
    code = bytearray.fromhex("48 83 ec 28")

    def address(prefix, rva):
        code.extend(bytes.fromhex(prefix))
        code.extend(struct.pack("<Q", IMAGE_BASE + rva))

    def call(name):
        code.extend(bytes.fromhex("ff 15"))
        code.extend(struct.pack("<i", iat[name] - (0x1000 + len(code) + 4)))

    address("48 b9", PATH_RVA)
    address("48 ba", 0x3000)
    call("FindFirstFileW")
    code.extend(bytes.fromhex("48 89 c3 48 89 d9"))  # save handle, rcx=rbx
    address("48 ba", 0x3250)
    call("FindNextFileW")
    code.extend(bytes.fromhex("48 89 d9"))
    address("48 ba", 0x3250)
    call("FindNextFileW")  # exhaustion must preserve the previous record
    code.extend(bytes.fromhex("89 c6 48 89 d9"))  # save result in esi
    call("FindClose")
    code.extend(bytes.fromhex("f4"))
    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, ILT_RVA, 0, 0, DLL_RVA, 0x20B0)
    for index, name in enumerate(names):
        rva = 0x2100 + index * 0x20
        struct.pack_into("<Q", data, 0x480 + index * 8, rva)
        struct.pack_into("<Q", data, 0x4B0 + index * 8, rva)
        offset = 0x400 + rva - 0x2000
        data[offset:offset + 2 + len(name) + 1] = bytes(2) + name.encode("ascii") + bytes(1)
    data[0x4E0:0x4ED] = b"kernel32.dll\0"
    path = "*.dat".encode("utf-16-le") + bytes(2)
    data[0x600:0x600 + len(path)] = path
    # The two 592-byte records need a larger .data section.
    section = 0x98 + 0xF0 + 2 * 40
    struct.pack_into("<I", data, section + 8, 0x600)
    struct.pack_into("<I", data, section + 16, 0x600)
    data.extend(bytes(0x400))
    return data


class VfsRunnerTests(unittest.TestCase):
    def test_guest_enumerates_two_read_only_files(self):
        data = make_search_pe()
        cpu = create_pe_cpu(parse_pe(data), return_from_entry=True,
                            files={"B.dat": b"bb", "a.dat": b"a", "skip": b"x"})
        cpu.run(max_steps=500)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual(cpu.regs["rsi"], 0)
        self.assertEqual(cpu.memory.read(IMAGE_BASE + 0x3000, FIND_DATA_SIZE),
                         find_record("a.dat", 1))
        self.assertEqual(cpu.memory.read(IMAGE_BASE + 0x3250, FIND_DATA_SIZE),
                         find_record("b.dat", 2))
        self.assertEqual(cpu.files.find_close(cpu.regs["rbx"]), 0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "B.dat").write_bytes(b"bb")
            (root / "a.dat").write_bytes(b"a")
            path = root / "search.exe"
            path.write_bytes(data)
            checked = run_cli("check-pe", str(path), "--vfs-dir", str(root))
            result = run_cli("run-pe", str(path), "--vfs-dir", str(root))
            disabled = run_cli("run-pe", str(path))
        self.assertNotEqual(disabled.returncode, 0)
        self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("RAX: 1", result.stdout)

    def test_guest_queries_attributes_without_opening_a_file(self):
        data = make_attributes_pe()
        cpu = create_pe_cpu(parse_pe(data), return_from_entry=True,
                            files={"data.txt": b"hello"})
        cpu.run(max_steps=500)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual(cpu.memory.read(IMAGE_BASE + BUFFER_RVA, 36),
                         struct.pack("<IQQQII", 1, *([116444736000000000] * 3), 0, 5))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data.txt").write_bytes(b"hello")
            path = root / "attributes.exe"
            path.write_bytes(data)
            result = run_cli("check-pe", str(path), "--vfs-dir", str(root))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


    def test_guest_create_file_consumes_all_three_stack_arguments(self):
        cases = (({"disposition": 2}, INVALID_HANDLE),
                 ({"access": 0x40000000}, INVALID_HANDLE),
                 ({"flags": 0x40000000}, INVALID_HANDLE),
                 ({"template": 1}, INVALID_HANDLE),
                 ({"disposition": 0xDEADBEEF00000003, "flags": 0xDEADBEEF00000080},
                  FILE_HANDLE_BASE))
        for options, expected in cases:
            with self.subTest(options=options):
                data = make_vfs_pe(open_only=True, **options)
                cpu = create_pe_cpu(parse_pe(data), return_from_entry=True,
                                    files={"data.txt": b"hello"})
                cpu.run(max_steps=500)
                self.assertEqual(cpu.regs["rax"], expected)
                # Rejections did not allocate a handle or alter the asset.
                if expected == INVALID_HANDLE:
                    self.assertEqual(cpu.files.open("data.txt"), FILE_HANDLE_BASE)
                self.assertEqual(cpu.files.named_size("data.txt"), 5)

    def test_guest_rejects_invalid_overlapped_pointer_then_reads_same_bytes(self):
        cpu = create_pe_cpu(parse_pe(make_vfs_pe(retry_read=True)), return_from_entry=True,
                            files={"data.txt": b"hello world"})
        cpu.run(max_steps=500)
        self.assertEqual(cpu.regs["rsi"], 0)
        self.assertEqual(cpu.regs["rax"], int.from_bytes(b"hell", "little"))
        self.assertEqual(cpu.memory.read(IMAGE_BASE + BUFFER_RVA, 16),
                         b"hello world" + bytes(5))
        self.assertEqual(cpu.memory.read(IMAGE_BASE + READ_PTR_RVA, 4), b"\x0b" + bytes(3))

    def test_guest_reads_a_file_from_the_virtual_file_system(self):
        cpu = create_pe_cpu(parse_pe(make_vfs_pe()), return_from_entry=True,
                            files={"data.txt": b"hello"})
        cpu.run(max_steps=500)
        self.assertEqual(cpu.regs["rax"], int.from_bytes(b"hell", "little"))

    def test_guest_queries_size_and_seeks_to_the_last_word(self):
        data = make_vfs_pe(extended=True)
        cpu = create_pe_cpu(parse_pe(data), return_from_entry=True,
                            files={"data.txt": b"headerTAIL"})
        cpu.run(max_steps=500)
        self.assertEqual(cpu.regs["rax"], int.from_bytes(b"TAIL", "little"))
        self.assertEqual(cpu.memory.read(IMAGE_BASE + SIZE_RVA, 16),
                         struct.pack("<QQ", 10, 6))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data.txt").write_bytes(b"headerTAIL")
            path = root / "seek.exe"
            path.write_bytes(data)
            result = run_cli("check-pe", str(path), "--vfs-dir", str(root))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_unknown_file_leaves_an_invalid_handle(self):
        cpu = create_pe_cpu(parse_pe(make_vfs_pe()), return_from_entry=True,
                            files={"other.txt": b"hello"})
        cpu.run(max_steps=500)
        self.assertEqual(cpu.regs["rax"], 0)

    def test_cli_flag_exposes_a_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data.txt").write_bytes(b"hello")
            path = root / "vfs.exe"
            path.write_bytes(make_vfs_pe())
            enabled = run_cli("run-pe", str(path), "--vfs-dir", str(root))
            disabled = run_cli("run-pe", str(path))
        self.assertEqual(enabled.returncode, 0, enabled.stderr)
        self.assertIn(f"RAX: {int.from_bytes(b'hell', 'little')}",
                      enabled.stdout)
        self.assertNotEqual(disabled.returncode, 0)


if __name__ == "__main__":
    unittest.main()
