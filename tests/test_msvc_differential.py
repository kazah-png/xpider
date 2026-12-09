"""Compare a controlled compiler-built PE on Windows and in Xpider.

The executable is built solely from the test fixture source and has no CRT,
imports, input or host side effects. Never use this test to run an arbitrary PE.
"""

from pathlib import Path
import subprocess
import tempfile
import unittest

from examples.msvc_compiler_demo import SOURCE, compiler_available
from pe_loader import parse_pe
from xpider_emu.pe_runner import create_pe_cpu


class MSVCDifferentialTests(unittest.TestCase):
    def check_native_result(self, program, expected, *,
                            ignore_exception_directory=False, extra_flags=()):
        with tempfile.TemporaryDirectory(prefix="xpider-differential-") as directory:
            work = Path(directory)
            source = work / "fixture.c"
            obj = work / "fixture.obj"
            exe = work / "fixture.exe"
            # Preserve a pointer fixup so Windows can relocate the fixture
            # when its preferred address is unavailable.
            source.write_text(program + "\nvoid * volatile relocation_anchor = (void *)&entry;\n", encoding="ascii")
            subprocess.run(
                ["cl.exe", "/nologo", "/c", "/O2", "/GS-", "/Zl",
                 *extra_flags, f"/Fo{obj}", str(source)],
                cwd=work, check=True, capture_output=True, timeout=30,
            )
            subprocess.run(
                ["link.exe", "/nologo", "/ENTRY:entry", "/SUBSYSTEM:CONSOLE",
                 "/NODEFAULTLIB", "/FIXED:NO", "/DYNAMICBASE", "/OPT:NOREF", "/MACHINE:X64", f"/OUT:{exe}", str(obj)],
                cwd=work, check=True, capture_output=True, timeout=30,
            )
            cpu = create_pe_cpu(parse_pe(exe.read_bytes()), return_from_entry=True,
                                ignore_exception_directory=ignore_exception_directory)
            cpu.run(max_steps=2000)
            native = subprocess.run([str(exe)], cwd=work, capture_output=True, timeout=10)
        self.assertEqual(native.returncode, expected)
        self.assertEqual(cpu.regs["rax"], native.returncode)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_native_exit_status_matches_emulated_entry_result(self):
        self.check_native_result(SOURCE, 42)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_loop_matches_native_execution(self):
        source = ("unsigned int entry(void) { volatile unsigned int n = 5; "
                  "volatile unsigned int sum = 0; while (n) { sum += n; --n; } "
                  "return sum; }")
        self.check_native_result(source, 15)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_unsigned_byte_variables_match_native_execution(self):
        source = ("unsigned int entry(void) { volatile unsigned char a = 0x7d; "
                  "volatile unsigned char b = 0xa3; "
                  "return ((unsigned int)a + (unsigned int)b) & 0xff; }")
        self.check_native_result(source, 32)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_signed_byte_variable_matches_native_execution(self):
        source = ("unsigned int entry(void) { volatile signed char n = -6; "
                  "if (n < 0) return (unsigned int)((int)n + 20); return 99; }")
        self.check_native_result(source, 14)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_word_read_matches_native_execution(self):
        # C union access forces a 16-bit load after a 32-bit initialization.
        source = ("unsigned int entry(void) { volatile union { unsigned int whole; "
                  "unsigned short word; } value; value.whole = 0x100; "
                  "return (unsigned int)value.word >> 3; }")
        self.check_native_result(source, 32)


    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_comparison_matches_native_execution(self):
        # Volatile locals prevent constant folding and make MSVC emit a
        # comparison-to-boolean sequence (typically CMP, SETL and MOVZX).
        source = ("unsigned int entry(void) { volatile int left = -3; "
                  "volatile int right = 7; return (unsigned int)(left < right); }")
        self.check_native_result(source, 1)


    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_multiply_matches_native_execution(self):
        # Volatile inputs keep the multiplication as a runtime instruction.
        source = ("unsigned int entry(void) { volatile int left = -6; "
                  "volatile int right = 7; return (unsigned int)(left * right + 100); }")
        self.check_native_result(source, 58)


    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_minimum_matches_native_execution(self):
        # Optimized min-like expressions commonly use CMOVcc.
        source = ("unsigned int entry(void) { volatile unsigned int left = 12; "
                  "volatile unsigned int right = 7; return left < right ? left : right; }")
        self.check_native_result(source, 7)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_float_arithmetic_matches_native_execution(self):
        # Volatile operands keep MULSS/ADDSS, CVTSI2SS and the integer cast at
        # runtime; the expected result is (1.5 * 2.25 + 0.5) * 8 = 31.
        source = (
            "int _fltused = 1; "
            "unsigned int entry(void) { volatile float a = 1.5f; "
            "volatile float b = 2.25f; volatile int scale = 8; "
            "float result = (a * b + 0.5f) * (float)scale; "
            "return (unsigned int)result; }"
        )
        self.check_native_result(source, 31, ignore_exception_directory=True)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_double_arithmetic_matches_native_execution(self):
        # The double expression evaluates to 15.5 and truncates to 15.
        source = (
            "int _fltused = 1; "
            "unsigned int entry(void) { volatile double a = 1.5; "
            "volatile double b = 2.25; "
            "return (unsigned int)((a * b + 0.5) * 4.0); }"
        )
        self.check_native_result(source, 15, ignore_exception_directory=True)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_float_loop_matches_native_execution(self):
        # The loop is vectorized into packed single operations on recent MSVC
        # versions; the result is c[0] + c[7] = 2 + 9 = 11.
        source = (
            "int _fltused = 1; "
            "unsigned int entry(void) { volatile float a[8] = {1,2,3,4,5,6,7,8}; "
            "volatile float b[8] = {1,1,1,1,1,1,1,1}; float c[8]; "
            "for (int i = 0; i < 8; i++) c[i] = a[i] * b[i] + 1.0f; "
            "return (unsigned int)(c[0] + c[7]); }"
        )
        self.check_native_result(source, 11, ignore_exception_directory=True)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_vectorized_copy_matches_native_execution(self):
        # This loop is auto-vectorized by recent MSVC versions, exercising
        # MOVDQA, PSHUFD, PADDD, ANDPS, PACKUSWB and accumulator compares.
        source = (
            "unsigned int entry(void) { unsigned char source[512]; "
            "for (unsigned i = 0; i < 512; ++i) source[i] = (unsigned char)i; "
            "unsigned char target[512]; "
            "for (unsigned i = 0; i < 512; ++i) target[i] = source[i]; "
            "return (unsigned int)target[0] + (unsigned int)target[511]; }"
        )
        self.check_native_result(source, 255, ignore_exception_directory=True)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_struct_copy_matches_native_execution(self):
        # A volatile source forces a real 64-byte struct copy, which recent
        # MSVC versions implement with MOVAPS and PSRLDQ rather than a loop.
        source = (
            "struct big { unsigned char data[64]; }; "
            "unsigned int entry(void) { volatile struct big source; "
            "for (unsigned i = 0; i < 64; ++i) source.data[i] = (unsigned char)i; "
            "struct big target; target = source; "
            "return (unsigned int)target.data[0] + (unsigned int)target.data[63]; }"
        )
        self.check_native_result(source, 63, ignore_exception_directory=True)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_avx_float_loop_matches_native_execution(self):
        # Building with /arch:AVX produces VEX-encoded moves and VMULPS; the
        # result is c[0] + c[7] = 2 + 16 = 18.
        source = (
            "int _fltused = 1; "
            "unsigned int entry(void) { volatile float a[8] = {1,2,3,4,5,6,7,8}; "
            "volatile float b[8] = {2,2,2,2,2,2,2,2}; float c[8]; "
            "for (int i = 0; i < 8; i++) c[i] = a[i] * b[i]; "
            "return (unsigned int)(c[0] + c[7]); }"
        )
        self.check_native_result(source, 18, ignore_exception_directory=True,
                                 extra_flags=("/arch:AVX",))

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_avx2_integer_loop_matches_native_execution(self):
        # The loop multiplies int arrays; the result is c[0] + c[7] = 16.
        source = (
            "unsigned int entry(void) { volatile int a[8] = {1,2,3,4,5,6,7,8}; "
            "volatile int b[8] = {8,7,6,5,4,3,2,1}; int c[8]; "
            "for (int i = 0; i < 8; i++) c[i] = a[i] * b[i]; "
            "return (unsigned int)(c[0] + c[7]); }"
        )
        self.check_native_result(source, 16, ignore_exception_directory=True,
                                 extra_flags=("/arch:AVX2",))


if __name__ == "__main__":
    unittest.main()
