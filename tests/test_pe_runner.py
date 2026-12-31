import struct
import tempfile
import unittest
from pathlib import Path

from pe_loader import parse_pe
from xpider_emu.cpu import StepLimitExceeded
from xpider_emu.host_services import GuestExit, GuestMemoryService
from xpider_emu.memory import MemoryFault
from xpider_emu.pe_runner import (ENTRY_RETURN_ADDRESS, LDR_BASE, LDR_ENTRY_OFFSET,
                                  PEB_BASE, PROCESS_PARAMS_BASE, STACK_BASE,
                                  STACK_SIZE, TEB_BASE, create_pe_cpu,
                                  PEExecutionError)
from tests.test_cli import run_cli
from tests.test_pe_loader import make_pe
from tests.test_pe_imports import make_import_pe
from tests.test_pe_relocations import make_reloc_pe


def executable_fixture(code=bytes.fromhex("e8 01 00 00 00 f4 b8 2a 00 00 00 c3")):
    data = make_pe()
    data[0x200:0x200 + len(code)] = code
    return data


MODULE_NAME = "Xpider" + chr(92) + "fixture.exe"


class PERunnerTests(unittest.TestCase):
    def test_executes_entry_point_and_uses_stack(self):
        cpu = create_pe_cpu(parse_pe(executable_fixture()))
        original_rsp = cpu.regs["rsp"]
        self.assertEqual(cpu.run(), 4)
        self.assertEqual(cpu.regs["rax"], 42)
        self.assertEqual(cpu.regs["rsp"], original_rsp)
        self.assertEqual(cpu.memory.read(0x140000000, 2), b"MZ")
        self.assertEqual(cpu.memory.read(0x140001200, 0x100), bytes(0x100))
        with self.assertRaises(MemoryFault):
            cpu.memory.write(0x140001000, b"\x90")

    def test_thread_environment_block_is_reachable_through_gs(self):
        code = bytes.fromhex(
            "65 48 8b 04 25 30 00 00 00"    # mov rax, gs:[0x30] (TEB self)
            "65 48 8b 1c 25 08 00 00 00"    # mov rbx, gs:[0x08] (StackBase)
            "65 48 8b 0c 25 10 00 00 00"    # mov rcx, gs:[0x10] (StackLimit)
            "65 48 8b 14 25 60 00 00 00"    # mov rdx, gs:[0x60] (PEB)
            "f4")
        cpu = create_pe_cpu(parse_pe(executable_fixture(code)))
        cpu.run(max_steps=10)
        self.assertEqual(cpu.regs["rax"], TEB_BASE)
        self.assertEqual(cpu.regs["rbx"], STACK_BASE + STACK_SIZE)
        self.assertEqual(cpu.regs["rcx"], STACK_BASE)
        self.assertEqual(cpu.regs["rdx"], PEB_BASE)
        self.assertEqual(cpu.memory.read(TEB_BASE, 8), b"\xff" * 8)
        self.assertEqual(cpu.memory.read(PEB_BASE + 2, 1), b"\0")
        self.assertEqual(cpu.memory.read(PEB_BASE + 0x10, 8),
                         (0x140000000).to_bytes(8, "little"))

    def test_loader_list_exposes_the_main_module(self):
        cpu = create_pe_cpu(parse_pe(executable_fixture()), return_from_entry=True)
        ldr = int.from_bytes(cpu.memory.read(PEB_BASE + 0x18, 8), "little")
        self.assertEqual(ldr, LDR_BASE)
        head = ldr + 0x20                      # InMemoryOrderModuleList
        flink = int.from_bytes(cpu.memory.read(head, 8), "little")
        entry = flink - 0x10                   # &entry->InMemoryOrderLinks
        self.assertEqual(entry, LDR_BASE + LDR_ENTRY_OFFSET)
        self.assertEqual(int.from_bytes(cpu.memory.read(entry + 0x30, 8), "little"),
                         0x140000000)          # DllBase
        self.assertEqual(int.from_bytes(cpu.memory.read(entry + 0x38, 8), "little"),
                         0x140001000)          # EntryPoint
        self.assertEqual(int.from_bytes(cpu.memory.read(entry + 0x40, 4), "little"),
                         0x2000)               # SizeOfImage
        # The list is circular and both names are UTF-16 strings.
        self.assertEqual(int.from_bytes(cpu.memory.read(flink + 8, 8), "little"), head)
        length = int.from_bytes(cpu.memory.read(entry + 0x58, 2), "little")
        buffer = int.from_bytes(cpu.memory.read(entry + 0x60, 8), "little")
        self.assertEqual(cpu.memory.read(buffer, length).decode("utf-16-le"),
                         "fixture.exe")

        # Guest code walks PEB -> Ldr -> list -> DllBase.
        code = bytes.fromhex("65 48 8b 04 25 60 00 00 00"   # mov rax, gs:[0x60]
                             "48 8b 40 18"                  # mov rax, [rax+0x18]
                             "48 8b 40 20"                  # mov rax, [rax+0x20]
                             "48 8b 40 20"                  # mov rax, [rax+0x20]
                             "c3")
        cpu = create_pe_cpu(parse_pe(executable_fixture(code)),
                            return_from_entry=True)
        cpu.run(max_steps=20)
        self.assertEqual(cpu.regs["rax"], 0x140000000)

    def test_process_parameters_expose_the_synthetic_command_line(self):
        cpu = create_pe_cpu(parse_pe(executable_fixture()), return_from_entry=True)
        params = int.from_bytes(cpu.memory.read(PEB_BASE + 0x20, 8), "little")
        self.assertEqual(params, PROCESS_PARAMS_BASE)

        def string_at(offset):
            length = int.from_bytes(cpu.memory.read(params + offset, 2), "little")
            buffer = int.from_bytes(cpu.memory.read(params + offset + 8, 8), "little")
            return cpu.memory.read(buffer, length).decode("utf-16-le")

        self.assertEqual(string_at(0x70), MODULE_NAME)   # CommandLine
        self.assertEqual(string_at(0x60), MODULE_NAME)   # ImagePathName
        self.assertEqual(string_at(0x38), "C:" + chr(92) + "Xpider")
        environment = int.from_bytes(cpu.memory.read(params + 0x80, 8), "little")
        self.assertEqual(cpu.memory.read(environment, 4), bytes(4))

        # Guest code reads CommandLine.Length through PEB -> params.
        code = bytes.fromhex("65 48 8b 04 25 60 00 00 00"   # mov rax, gs:[0x60]
                             "48 8b 40 20"                  # mov rax, [rax+0x20]
                             "0f b7 40 70"                  # movzx eax, word [rax+0x70]
                             "c3")
        cpu = create_pe_cpu(parse_pe(executable_fixture(code)),
                            return_from_entry=True)
        cpu.run(max_steps=20)
        self.assertEqual(cpu.regs["rax"], 36)   # 18 characters, two bytes each

    def test_process_parameters_accept_a_custom_command_line(self):
        cpu = create_pe_cpu(parse_pe(executable_fixture()), return_from_entry=True,
                            command_line="fixture.exe /test 42")
        params = int.from_bytes(cpu.memory.read(PEB_BASE + 0x20, 8), "little")
        length = int.from_bytes(cpu.memory.read(params + 0x70, 2), "little")
        buffer = int.from_bytes(cpu.memory.read(params + 0x78, 8), "little")
        self.assertEqual(cpu.memory.read(buffer, length).decode("utf-16-le"),
                         "fixture.exe /test 42")
        for bad in (5, b"x", "has" + chr(0) + "nul"):
            with self.subTest(bad=repr(bad)), self.assertRaises(ValueError):
                create_pe_cpu(parse_pe(executable_fixture()), command_line=bad)
        with self.assertRaises(ValueError):
            create_pe_cpu(parse_pe(executable_fixture()), command_line="x" * 40000)

    def test_default_stack_matches_the_windows_reserve(self):
        self.assertEqual(STACK_SIZE, 0x100000)
        cpu = create_pe_cpu(parse_pe(executable_fixture()))
        self.assertEqual(cpu.regs["rsp"], STACK_BASE + STACK_SIZE - 8)
        self.assertEqual(cpu.memory.read(TEB_BASE + 0x08, 8),
                         (STACK_BASE + STACK_SIZE).to_bytes(8, "little"))
        self.assertEqual(cpu.memory.read(TEB_BASE + 0x10, 8),
                         STACK_BASE.to_bytes(8, "little"))
        called = create_pe_cpu(parse_pe(executable_fixture()), return_from_entry=True)
        self.assertEqual(called.regs["rsp"], STACK_BASE + STACK_SIZE - 40)

    def test_rejects_unsupported_runtime_and_nonexecutable_entry(self):
        data = executable_fixture()
        # The certificate directory remains outside the execution subset.
        struct.pack_into("<II", data, 0x98 + 112 + 4 * 8, 0x1100, 16)
        with self.assertRaisesRegex(PEExecutionError, "directories"):
            create_pe_cpu(parse_pe(data))
        data = executable_fixture()
        struct.pack_into("<I", data, 0x188 + 36, 0x40000040)
        with self.assertRaisesRegex(PEExecutionError, "executable"):
            create_pe_cpu(parse_pe(data))
        data = executable_fixture()
        struct.pack_into("<I", data, 0x98 + 16, 0)
        with self.assertRaisesRegex(PEExecutionError, "no entry point"):
            create_pe_cpu(parse_pe(data))

    def test_debug_directory_is_ignored(self):
        data = executable_fixture()
        # Debug data is file metadata; even opaque records are not parsed or
        # executed by this limited runner. Other runtime directories, such as
        # the load configuration, remain unsupported.
        struct.pack_into("<II", data, 0x98 + 112 + 6 * 8, 0x1140, 28)
        data[0x340:0x35c] = b"\xff" * 28
        cpu = create_pe_cpu(parse_pe(data))
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 42)
        struct.pack_into("<II", data, 0x98 + 112 + 10 * 8, 0x1140, 28)
        with self.assertRaisesRegex(PEExecutionError, "directories"):
            create_pe_cpu(parse_pe(data))

    def test_exception_metadata_is_validated_or_skipped(self):
        data = executable_fixture()
        # A placeholder directory fails validation instead of being ignored.
        struct.pack_into("<II", data, 0x98 + 112 + 3 * 8, 0x1140, 12)
        image = parse_pe(data)
        with self.assertRaisesRegex(PEExecutionError, "invalid exception directory"):
            create_pe_cpu(image)
        cpu = create_pe_cpu(image, ignore_exception_directory=True)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 42)
        with self.assertRaisesRegex(ValueError, "boolean"):
            create_pe_cpu(image, ignore_exception_directory=1)
        # A malformed TLS directory is rejected even when unwind metadata is
        # skipped; TLS itself is otherwise accepted.
        struct.pack_into("<II", data, 0x98 + 112 + 9 * 8, 0x1140, 12)
        with self.assertRaisesRegex(PEExecutionError, "invalid TLS directory"):
            create_pe_cpu(parse_pe(data), ignore_exception_directory=True)

    def test_execution_is_bounded(self):
        cpu = create_pe_cpu(parse_pe(executable_fixture(bytes.fromhex("eb fe"))))
        with self.assertRaises(StepLimitExceeded):
            cpu.run(max_steps=10)

    def test_entry_can_return_to_synthetic_caller(self):
        # A typical x64 prologue reserves its own home space and alignment.
        code = bytes.fromhex("48 83 ec 28 b8 2a 00 00 00 48 83 c4 28 c3")
        image = parse_pe(executable_fixture(code))
        cpu = create_pe_cpu(image, return_from_entry=True)
        entry_rsp = cpu.regs["rsp"]
        self.assertEqual(entry_rsp % 16, 8)
        self.assertEqual(int.from_bytes(cpu.memory.read(entry_rsp, 8), "little"),
                         ENTRY_RETURN_ADDRESS)
        cpu.memory.write(entry_rsp + 8, bytes(32))
        with self.assertRaises(MemoryFault):
            cpu.memory.write(ENTRY_RETURN_ADDRESS, b"\x90")
        self.assertEqual(cpu.run(), 5)
        self.assertEqual(cpu.regs["rax"], 42)
        self.assertEqual(cpu.regs["rsp"], entry_rsp + 8)
        self.assertIsNone(cpu.exit_code)

    def test_entry_return_sentinel_cannot_overlap_image(self):
        data = executable_fixture(bytes.fromhex("b8 2a 00 00 00 c3"))
        struct.pack_into("<Q", data, 0x98 + 24, ENTRY_RETURN_ADDRESS)
        image = parse_pe(data)
        with self.assertRaisesRegex(PEExecutionError, "sentinel overlaps"):
            create_pe_cpu(image, return_from_entry=True)
        # The same address remains valid without this optional caller.
        create_pe_cpu(image)

    def test_entry_return_requires_boolean(self):
        image = parse_pe(executable_fixture())
        with self.assertRaisesRegex(ValueError, "boolean"):
            create_pe_cpu(image, return_from_entry=1)

    def test_relocated_image_executes_at_requested_base(self):
        data = make_reloc_pe()
        # mov rax,[rip+0x39]; hlt: load the relocated pointer at RVA 0x1040.
        data[0x200:0x208] = bytes.fromhex("48 8b 05 39 00 00 00 f4")
        cpu = create_pe_cpu(parse_pe(data), load_base=0x150000000)
        self.assertEqual(cpu.rip, 0x150001000)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x150001234)

    def test_relocation_rejects_image_without_fixups(self):
        with self.assertRaisesRegex(ValueError, "without relocation directory"):
            create_pe_cpu(parse_pe(executable_fixture()), load_base=0x150000000)

    def test_imported_service_runs_through_read_only_iat(self):
        data = make_import_pe()
        struct.pack_into("<II", data, 0x98 + 112 + 12 * 8, 0x10a0, 24)
        # Reserve the Windows x64 home area, pass 40 and 2, call IAT slot,
        # then restore the stack. The section (including the IAT) is RX.
        code = bytes.fromhex("48 83 ec 28 b9 28 00 00 00 ba 02 00 00 00 ff 15 8c 00 00 00 48 83 c4 28 f4")
        data[0x200:0x200 + len(code)] = code
        services = {("TEST.DLL", "Ping"): lambda a, b, c, d: a + b,
                    ("test.dll", 17): lambda a, b, c, d: 0}
        cpu = create_pe_cpu(parse_pe(data), services)
        original_rsp = cpu.regs["rsp"]
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 42)
        self.assertEqual(cpu.regs["rsp"], original_rsp)
        with self.assertRaises(MemoryFault):
            cpu.memory.write(0x1400010a0, bytes(8))

    def test_unknown_import_is_rejected_before_execution(self):
        with self.assertRaisesRegex(PEExecutionError, "unresolved import"):
            create_pe_cpu(parse_pe(make_import_pe()))

    def test_imported_service_can_end_guest_execution(self):
        data = make_import_pe()
        # Reserve the home area, pass 42, then invoke the first IAT entry.
        code = bytes.fromhex("48 83 ec 28 b9 2a 00 00 00 ff 15 91 00 00 00 0f 0b")
        data[0x200:0x200 + len(code)] = code

        def terminate(code, unused1, unused2, unused3):
            raise GuestExit(code)

        services = {("test.dll", "Ping"): terminate,
                    ("test.dll", 17): lambda a, b, c, d: 0}
        cpu = create_pe_cpu(parse_pe(data), services)
        cpu.run()
        self.assertTrue(cpu.halted)
        self.assertEqual(cpu.exit_code, 42)

    def test_imported_guest_memory_service_writes_to_guest_stack(self):
        data = make_import_pe()
        struct.pack_into("<II", data, 0x98 + 112 + 12 * 8, 0x10a0, 24)
        # Reserve call space and pass its address as the first argument.
        code = bytes.fromhex("48 83 ec 28 48 89 e1 ff 15 93 00 00 00 48 83 c4 28 f4")
        data[0x200:0x200 + len(code)] = code

        def write_test_value(guest, address, _b, _c, _d):
            guest.write(address, b"hello")
            return 42

        services = {("test.dll", "Ping"): GuestMemoryService(write_test_value),
                    ("test.dll", 17): lambda a, b, c, d: 0}
        cpu = create_pe_cpu(parse_pe(data), services)
        original_rsp = cpu.regs["rsp"]
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 42)
        self.assertEqual(cpu.regs["rsp"], original_rsp)
        self.assertEqual(cpu.memory.read(original_rsp - 0x28, 5), b"hello")

    def test_cli_runs_synthetic_pe(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.exe"
            path.write_bytes(executable_fixture())
            result = run_cli("run-pe", str(path), "--max-steps", "20")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("RAX: 42", result.stdout)
        self.assertIn("Instructions: 4", result.stdout)


if __name__ == "__main__":
    unittest.main()
