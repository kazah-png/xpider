import struct
import tempfile
import unittest
from pathlib import Path

from pe_loader import parse_pe
from tests.test_cli import run_cli
from tests.test_tls import build_image
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.vfs import (INVALID_HANDLE, MAX_FILE_BYTES, MAX_FILES,
                            VirtualFiles, load_directory, normalize_name)


IMAGE_BASE = 0x140000000
PATH_RVA = 0x2200
BUFFER_RVA = 0x3000
READ_PTR_RVA = 0x3020
IAT_RVAS = {"CreateFileW": 0x20B0, "ReadFile": 0x20B8, "CloseHandle": 0x20C0}
NAME_RVAS = {"CreateFileW": 0x2100, "ReadFile": 0x2120, "CloseHandle": 0x2140}
ILT_RVA = 0x2080
DLL_RVA = 0x20E0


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


def assemble_entry():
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

    emit("48 83 ec 28")
    address("48 b9", IMAGE_BASE + PATH_RVA)      # mov rcx, path
    emit("31 d2 45 31 c0 45 31 c9")              # arguments
    call("CreateFileW")
    emit("48 89 c3")                             # mov rbx, rax
    emit("48 89 d9")                             # mov rcx, rbx
    address("48 ba", IMAGE_BASE + BUFFER_RVA)    # mov rdx, buffer
    emit("41 b8 10 00 00 00")                    # mov r8d, 16
    address("49 b9", IMAGE_BASE + READ_PTR_RVA)  # mov r9, read count
    call("ReadFile")
    emit("48 89 d9")                             # mov rcx, rbx
    call("CloseHandle")
    address("48 ba", IMAGE_BASE + BUFFER_RVA)
    emit("8b 02")                                # mov eax, [rdx]
    emit("f4")
    for at, next_offset, target in patches:
        code[at:at + 4] = (target - (0x1000 + next_offset)).to_bytes(
            4, "little", signed=True)
    return bytes(code)


def make_vfs_pe():
    data = build_image(code=assemble_entry(), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, ILT_RVA, 0, 0, DLL_RVA,
                     IAT_RVAS["CreateFileW"])
    for index, symbol in enumerate(IAT_RVAS):
        struct.pack_into("<Q", data, 0x480 + index * 8, NAME_RVAS[symbol])
        struct.pack_into("<Q", data, 0x4B0 + index * 8, NAME_RVAS[symbol])
        offset = 0x400 + (NAME_RVAS[symbol] - 0x2000)
        struct.pack_into("<H", data, offset, 0)
        data[offset + 2:offset + 2 + len(symbol) + 1] = symbol.encode("ascii") + b"\0"
    data[0x4E0:0x4ED] = b"kernel32.dll\0"
    path = "data.txt".encode("utf-16-le") + bytes(2)
    data[0x600:0x600 + len(path)] = path
    return data


class VfsRunnerTests(unittest.TestCase):
    def test_guest_reads_a_file_from_the_virtual_file_system(self):
        cpu = create_pe_cpu(parse_pe(make_vfs_pe()), return_from_entry=True,
                            files={"data.txt": b"hello"})
        cpu.run(max_steps=500)
        self.assertEqual(cpu.regs["rax"], int.from_bytes(b"hell", "little"))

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
