"""End-to-end checks for the public command-line entry point."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_pe_loader import make_pe
from tests.test_pe_imports import make_import_pe
from tests.test_pe_relocations import make_reloc_pe


ROOT = Path(__file__).resolve().parents[1]


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "serio_emu", *args],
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


if __name__ == "__main__":
    unittest.main()
