"""Optional compiler-built import integration test; no binaries are stored."""

import unittest

from examples.msvc_kernelx_demo import run_demo, toolchain_available
from xpider_emu.experimental_kernelx import CONSOLE_TYPE_XBOX_ONE


class MSVCKernelXDemoTests(unittest.TestCase):
    @unittest.skipUnless(toolchain_available(), "requires Windows x64 MSVC compiler, linker and lib on PATH")
    def test_compiled_import_calls_opt_in_service(self):
        steps, result = run_demo()
        self.assertGreater(steps, 0)
        self.assertEqual(result, CONSOLE_TYPE_XBOX_ONE)


if __name__ == "__main__":
    unittest.main()
