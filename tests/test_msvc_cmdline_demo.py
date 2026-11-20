"""Optional MSVC integration test of guest command-line memory access."""

import unittest

from examples.msvc_cmdline_demo import EXPECTED_RESULT, run_demo, toolchain_available


class MSVCCommandLineDemoTests(unittest.TestCase):
    @unittest.skipUnless(toolchain_available(), "requires Windows x64 MSVC compiler, linker and lib on PATH")
    def test_compiled_import_reads_guest_command_line(self):
        steps, result = run_demo()
        self.assertGreater(steps, 0)
        self.assertEqual(result, EXPECTED_RESULT)


if __name__ == "__main__":
    unittest.main()
