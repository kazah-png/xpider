"""End-to-end checks for the public command-line entry point."""

import subprocess
import struct
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_pe_loader import make_pe
from tests.test_pe_imports import make_import_pe
from tests.test_pe_relocations import make_reloc_pe
from tests.test_experimental_kernelx import make_console_type_pe
from xpider_emu.__main__ import MAX_CLI_STEPS
from xpider_emu.tracing import MAX_TRACE_STEPS


ROOT = Path(__file__).resolve().parents[1]


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "xpider_emu", *args],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )


class CLITests(unittest.TestCase):
    def test_demo_executes(self):
        result = run_cli("demo")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("RAX: 42", result.stdout)
        self.assertIn("Instructions: 3", result.stdout)

    def test_inspect_rejects_invalid_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.exe"
            path.write_bytes(b"not a PE")
            result = run_cli("inspect-pe", str(path))
        self.assertEqual(result.returncode, 1)
        self.assertIn("Error:", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_inspect_valid_synthetic_pe(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.exe"
            path.write_bytes(make_pe())
            result = run_cli("inspect-pe", str(path))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("0x140001000", result.stdout)
        self.assertIn(".text", result.stdout)

    def test_inspect_missing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run_cli("inspect-pe", str(Path(directory) / "missing.exe"))
        self.assertEqual(result.returncode, 1)
        self.assertIn("Error:", result.stderr)

    def test_inspect_imports(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "imports.exe"
            path.write_bytes(make_import_pe())
            result = run_cli("inspect-pe", str(path), "--imports")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("test.dll", result.stdout)
        self.assertIn("Ping (IAT RVA 0x10a0)", result.stdout)
        self.assertIn("ordinal 17", result.stdout)

    def test_inspect_escapes_terminal_control_characters(self):
        data = make_import_pe()
        data[0x188:0x190] = b".x\x1b[31m\0"
        data[0x2c0:0x2c9] = b"x\x1b[31m!\0\0"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "imports.exe"
            path.write_bytes(data)
            result = run_cli("inspect-pe", str(path), "--imports")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("\x1b", result.stdout)
        self.assertIn(r"\x1b[31m", result.stdout)

    def test_run_pe_at_relocated_base(self):
        data = make_reloc_pe()
        data[0x200:0x208] = bytes.fromhex("48 8b 05 39 00 00 00 f4")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reloc.exe"
            path.write_bytes(data)
            result = run_cli("run-pe", str(path), "--load-base", "0x150000000")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"RAX: {0x150001234}", result.stdout)

    def test_the_block_backend_runs_the_same_program(self):
        from xpider_emu.native import codegen_available, load_library
        library = load_library()
        if library is None or not codegen_available(library):
            self.skipTest("the block engine needs the native core built")
        data = make_reloc_pe()
        data[0x200:0x208] = bytes.fromhex("48 8b 05 39 00 00 00 f4")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reloc.exe"
            path.write_bytes(data)
            plain = run_cli("run-pe", str(path), "--load-base", "0x150000000")
            blocks = run_cli("run-pe", str(path), "--load-base", "0x150000000",
                             "--backend", "block")
        self.assertEqual(blocks.returncode, 0, blocks.stderr)
        self.assertEqual(plain.stdout, blocks.stdout)

    def test_check_pe_reports_all_unresolved_imports(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "imports.exe"
            path.write_bytes(make_import_pe())
            result = run_cli("check-pe", str(path))
        self.assertEqual(result.returncode, 1)
        self.assertIn("test.dll!Ping", result.stdout)
        self.assertIn("test.dll!17", result.stdout)
        self.assertIn("does not verify instruction coverage or Xbox compatibility", result.stdout)

    def test_check_pe_clean_result_is_not_a_compatibility_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "simple.exe"
            path.write_bytes(make_pe())
            result = run_cli("check-pe", str(path))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("partial check", result.stdout)
        self.assertIn("does not verify instruction coverage or Xbox compatibility", result.stdout)

    def test_experimental_kernelx_is_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "kernelx.exe"
            path.write_bytes(make_console_type_pe())
            default_check = run_cli("check-pe", str(path))
            opt_in_check = run_cli("check-pe", str(path), "--experimental-kernelx")
            result = run_cli("run-pe", str(path), "--experimental-kernelx")
        self.assertEqual(default_check.returncode, 1)
        self.assertEqual(opt_in_check.returncode, 0, opt_in_check.stderr)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("RAX: 1", result.stdout)

    def test_entry_return_is_opt_in(self):
        data = make_pe()
        data[0x200:0x206] = bytes.fromhex("b8 2a 00 00 00 c3")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "return.exe"
            path.write_bytes(data)
            result = run_cli("run-pe", str(path), "--return-from-entry")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("RAX: 42", result.stdout)

    def test_fault_prints_a_backtrace_from_unwind_metadata(self):
        from tests.test_unwind import build_image as build_unwind_image
        text = bytearray(bytes([0x90]) * 0x100)
        text[0:5] = bytes.fromhex("e8 4b 00 00 00")   # call 0x1050
        text[5] = 0xC3                               # ret
        text[0x50:0x54] = bytes.fromhex("48 83 ec 28")
        text[0x54:0x56] = bytes.fromhex("0f 0b")      # ud2
        data = build_unwind_image(
            [(0x1000, 0x1010, struct.pack("<BBBB", 1, 0, 0, 0)),
             (0x1050, 0x1060, struct.pack("<BBBB", 1, 4, 1, 0)
              + struct.pack("<H", 4 | (0x42 << 8)))],
            text=bytes(text))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fault.exe"
            path.write_bytes(data)
            result = run_cli("run-pe", str(path), "--return-from-entry")
        self.assertEqual(result.returncode, 1)
        self.assertIn("Fault:", result.stderr)
        self.assertIn("Call stack (unwind metadata, approximated):", result.stderr)
        self.assertIn("#0 0x140001054 in 0x1050-0x1060", result.stderr)
        self.assertIn("#1 0x140001005 in 0x1000-0x1010", result.stderr)

    def test_run_pe_exposes_a_synthetic_command_line(self):
        data = make_pe()
        # mov rax, gs:[0x60]; mov rax, [rax+0x20]; movzx eax, [rax+0x70]; hlt
        data[0x200:0x210] = bytes.fromhex(
            "65 48 8b 04 25 60 00 00 00"
            "48 8b 40 20"
            "0f b7 40 70"
            "f4")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cmdline.exe"
            path.write_bytes(data)
            result = run_cli("run-pe", str(path), "--command-line", "a b")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("RAX: 6", result.stdout)   # three characters, two bytes each

    def test_stack_overflow_is_reported(self):
        data = make_pe()
        data[0x200:0x205] = bytes.fromhex("e8 fb ff ff ff")   # call self
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "recurse.exe"
            path.write_bytes(data)
            result = run_cli("run-pe", str(path), "--max-steps", "400000")
        self.assertEqual(result.returncode, 1)
        self.assertIn("Fault:", result.stderr)
        self.assertIn("stack overflow", result.stderr)

    def test_tls_directory_is_reported(self):
        from tests.test_tls import build_image
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tls.exe"
            path.write_bytes(build_image(callbacks=(0x1000,)))
            inspect = run_cli("inspect-pe", str(path))
            check = run_cli("check-pe", str(path))
        self.assertEqual(inspect.returncode, 0, inspect.stderr)
        self.assertIn("TLS: 8-byte template, 1 callback", inspect.stdout)
        self.assertEqual(check.returncode, 0, check.stdout + check.stderr)
        self.assertNotIn("unsupported PE directory", check.stdout)

    def test_valid_unwind_metadata_is_reported_and_runs(self):
        data = make_pe()
        data[0x200:0x206] = bytes.fromhex("b8 2a 00 00 00 f4")
        # One function whose unwind info sits in .text; both are file-backed.
        struct.pack_into("<II", data, 0x98 + 112 + 3 * 8, 0x1100, 12)
        struct.pack_into("<III", data, 0x300, 0x1000, 0x1010, 0x1120)
        struct.pack_into("<BBBB", data, 0x320, 1, 4, 1, 0)
        struct.pack_into("<H", data, 0x324, 3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unwind-valid.exe"
            path.write_bytes(data)
            inspect = run_cli("inspect-pe", str(path))
            detailed = run_cli("inspect-pe", str(path), "--unwind")
            check = run_cli("check-pe", str(path))
            run = run_cli("run-pe", str(path), "--return-from-entry")
        self.assertEqual(inspect.returncode, 0, inspect.stderr)
        self.assertIn("Unwind metadata: 1 runtime function, version 1", inspect.stdout)
        self.assertNotIn("PUSH_NONVOL", inspect.stdout)
        self.assertEqual(detailed.returncode, 0, detailed.stderr)
        self.assertIn("0x1000-0x1010: prolog 4 bytes, version 1", detailed.stdout)
        self.assertIn("+3: PUSH_NONVOL info 0", detailed.stdout)
        self.assertEqual(check.returncode, 0, check.stdout + check.stderr)
        self.assertIn("Unwind metadata validated: 1 runtime function, version 1",
                      check.stdout)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("RAX: 42", run.stdout)
        self.assertIn("exception delivery is unsupported", run.stderr)

    def test_exception_metadata_requires_explicit_opt_in(self):
        data = make_pe()
        data[0x200:0x206] = bytes.fromhex("b8 2a 00 00 00 f4")
        struct.pack_into("<II", data, 0x98 + 112 + 3 * 8, 0x1100, 12)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unwind.exe"
            path.write_bytes(data)
            default_check = run_cli("check-pe", str(path))
            opted_check = run_cli("check-pe", str(path), "--ignore-exception-directory")
            default_run = run_cli("run-pe", str(path))
            opted_run = run_cli("run-pe", str(path), "--ignore-exception-directory")
        self.assertEqual(default_check.returncode, 1)
        self.assertEqual(default_run.returncode, 1)
        self.assertEqual(opted_check.returncode, 0, opted_check.stderr)
        self.assertEqual(opted_run.returncode, 0, opted_run.stderr)
        self.assertIn("guest exception handling is unsupported", opted_check.stdout)
        self.assertIn("guest exception handling is unsupported", opted_run.stderr)
        self.assertIn("RAX: 42", opted_run.stdout)

    def test_trace_is_opt_in_and_bounded(self):
        data = make_pe()
        data[0x200:0x202] = bytes.fromhex("eb fe")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "loop.exe"
            path.write_bytes(data)
            normal = run_cli("run-pe", str(path), "--max-steps", "3")
            traced = run_cli("run-pe", str(path), "--max-steps", "3", "--trace")
        self.assertEqual(normal.returncode, 1)
        self.assertNotIn("trace step=", normal.stderr)
        self.assertEqual(traced.returncode, 1)
        self.assertEqual(traced.stderr.count("trace step="), 3)
        self.assertIn("trace step=1 rip=0x140001000", traced.stderr)
        self.assertIn("execution exceeded 3 instructions", traced.stderr)


    def test_run_pe_rejects_invalid_instruction_limits_before_execution(self):
        data = make_pe()
        data[0x200] = 0xf4
        cases = (
            ("0", False, "instruction limit"),
            ("-1", False, "instruction limit"),
            (str(MAX_CLI_STEPS + 1), False, "instruction limit"),
            (str(MAX_TRACE_STEPS + 1), True, "trace limit"),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "limits.exe"
            path.write_bytes(data)
            for max_steps, trace, message in cases:
                with self.subTest(max_steps=max_steps, trace=trace):
                    args = ["run-pe", str(path), "--max-steps", max_steps]
                    if trace:
                        args.append("--trace")
                    result = run_cli(*args)
                    self.assertEqual(result.returncode, 1)
                    self.assertIn(message, result.stderr)
                    self.assertNotIn("trace step=", result.stderr)
                    self.assertNotIn("Test PE executed", result.stdout)

    def test_trace_reports_faulting_instruction_without_changing_error(self):
        data = make_pe()
        # Jump outside mapped memory; tracing the next step must not access it.
        data[0x200:0x205] = bytes.fromhex("e9 fb 3f 00 00")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fault.exe"
            path.write_bytes(data)
            traced = run_cli("run-pe", str(path), "--trace")
        self.assertEqual(traced.returncode, 1)
        self.assertIn("trace step=2 rip=0x140005000", traced.stderr)
        self.assertIn("unmapped memory", traced.stderr)


if __name__ == "__main__":
    unittest.main()
