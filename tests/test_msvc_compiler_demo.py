"""Optional integration test with an independently compiled no-CRT PE."""

import unittest

from examples.msvc_compiler_demo import (
    compiler_available,
    run_demo,
    run_division_demo,
    run_predicate_demo,
    run_byte_predicate_demo,
)


class MSVCCompilerDemoTests(unittest.TestCase):
    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_pe_returns_42(self):
        steps, result = run_demo()
        self.assertGreater(steps, 0)
        self.assertEqual(result, 42)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_runtime_division_returns_42(self):
        steps, result = run_division_demo()
        self.assertGreater(steps, 0)
        self.assertEqual(result, 42)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_bit_predicate_returns_37(self):
        steps, result = run_predicate_demo()
        self.assertGreater(steps, 0)
        self.assertEqual(result, 37)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_byte_bit_predicate_returns_37(self):
        steps, result = run_byte_predicate_demo()
        self.assertGreater(steps, 0)
        self.assertEqual(result, 37)


if __name__ == "__main__":
    unittest.main()
