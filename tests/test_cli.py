"""End-to-end checks for the public command-line entry point."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_pe_loader import make_pe
from tests.test_pe_imports import make_import_pe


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


if __name__ == "__main__":
    unittest.main()
