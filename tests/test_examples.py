"""Verify the standalone example from the documented module entry point."""

import subprocess
import sys
import unittest
from pathlib import Path


class ExampleTests(unittest.TestCase):
    def test_import_service_example(self):
        result = subprocess.run(
            [sys.executable, "-m", "examples.import_service_demo"],
            cwd=Path(__file__).resolve().parents[1], capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Guest memory: hello", result.stdout)
        self.assertIn("Return value: 5", result.stdout)


if __name__ == "__main__":
    unittest.main()
