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
from xpider_emu import toolchain
from xpider_emu.pe_runner import create_pe_cpu


def check_native_result(program, expected, *, ignore_exception_directory=False,
                        extra_flags=(), max_steps=2000, source_name="fixture.c"):
    """Build the fixture, run it natively and in Xpider, and compare."""
    with tempfile.TemporaryDirectory(prefix="xpider-differential-") as directory:
        work = Path(directory)
        source = work / source_name
        obj = work / "fixture.obj"
        exe = work / "fixture.exe"
        # Preserve a pointer fixup so Windows can relocate the fixture
        # when its preferred address is unavailable.
        source.write_text(program + "\nvoid * volatile relocation_anchor = (void *)&entry;\n", encoding="ascii")
        for command in (
            ["cl.exe", "/nologo", "/c", "/O2", "/GS-", "/Zl",
             *extra_flags, f"/Fo{obj}", str(source)],
            ["link.exe", "/nologo", "/ENTRY:entry", "/SUBSYSTEM:CONSOLE",
             "/NODEFAULTLIB", "/FIXED:NO", "/DYNAMICBASE", "/OPT:NOREF",
             "/MACHINE:X64", f"/OUT:{exe}", str(obj)],
        ):
            result = toolchain.run(command, cwd=work, timeout=60)
            if result.returncode != 0:
                raise RuntimeError(result.stdout + result.stderr)
        cpu = create_pe_cpu(parse_pe(exe.read_bytes()), return_from_entry=True,
                            ignore_exception_directory=ignore_exception_directory)
        cpu.run(max_steps=max_steps)
        native = subprocess.run([str(exe)], cwd=work, capture_output=True, timeout=10)
        if native.returncode != expected:
            raise AssertionError(
                f"native exit status {native.returncode:#x} != {expected:#x}")
        if cpu.regs["rax"] != native.returncode:
            raise AssertionError(
                f"emulated RAX {cpu.regs['rax']:#x} != native {native.returncode:#x}")


class MSVCDifferentialTests(unittest.TestCase):
    def check_native_result(self, program, expected, **kwargs):
        check_native_result(program, expected, **kwargs)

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

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_fma_matches_native_execution(self):
        # /fp:fast contracts a*b+c into VFMADD231SS; the result is 16.
        source = (
            "int _fltused = 1; unsigned int entry(void) { "
            "volatile float a = 1.5f; volatile float b = 2.5f; "
            "volatile float c = 0.25f; float r = a * b + c; "
            "return (unsigned int)(r * 4.0f); }"
        )
        self.check_native_result(source, 16, ignore_exception_directory=True,
                                 extra_flags=("/arch:AVX2", "/fp:fast"))

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_vectorized_integer_loop_matches_native_execution(self):
        # Non-constant arrays let MSVC vectorize the multiply and the reduction;
        # the generated code uses unaligned VPADDD operands and VPHADDD, and
        # the folded result is 0x588.
        source = (
            "unsigned int entry(void) { volatile int a[16]; volatile int b[16]; "
            "int c[16]; "
            "for (int i = 0; i < 16; i++) { a[i] = i * 3 - 8; b[i] = 17 - i; } "
            "for (int i = 0; i < 16; i++) c[i] = a[i] * b[i] + a[i]; "
            "int s = 0; for (int i = 0; i < 16; i++) s += c[i]; "
            "return (unsigned int)(s & 0xffff); }"
        )
        self.check_native_result(source, 0x588, ignore_exception_directory=True,
                                 extra_flags=("/arch:AVX2",), max_steps=20000)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_vectorized_float_loop_matches_native_execution(self):
        # The accumulation loop is vectorized with VXORPS/VADDPS; the result
        # scaled by 100 is 0x2774.
        source = (
            "int _fltused = 1; "
            "unsigned int entry(void) { volatile float a[16]; volatile float b[16]; "
            "float c[16]; "
            "for (int i = 0; i < 16; i++) { a[i] = (float)i * 0.5f; "
            "b[i] = (float)(16 - i) * 0.25f; } "
            "for (int i = 0; i < 16; i++) c[i] = a[i] * b[i] + 1.0f; "
            "float s = 0.0f; for (int i = 0; i < 16; i++) s += c[i]; "
            "return (unsigned int)(s * 100.0f); }"
        )
        self.check_native_result(source, 0x2774, ignore_exception_directory=True,
                                 extra_flags=("/arch:AVX2",), max_steps=20000)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_gs_relative_teb_access_matches_native_execution(self):
        # Both the host and the synthetic TEB keep a self pointer at 0x30, a
        # PEB pointer at 0x60 and stack limits at 0x08/0x10, so a shape check
        # returns 1 in both environments.
        source = (
            "unsigned __int64 __readgsqword(unsigned long);\n"
            "#pragma intrinsic(__readgsqword)\n"
            "unsigned int entry(void) { "
            "unsigned __int64 self = __readgsqword(0x30); "
            "unsigned __int64 base = __readgsqword(0x08); "
            "unsigned __int64 limit = __readgsqword(0x10); "
            "unsigned __int64 peb = __readgsqword(0x60); "
            "return (unsigned int)(self != 0 && peb != 0 && limit < base); }"
        )
        self.check_native_result(source, 1)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_unwind_metadata_is_validated(self):
        # A stack frame makes MSVC emit .pdata/.xdata. The runner validates the
        # unwind metadata instead of rejecting the image, and the program still
        # runs without exception delivery.
        source = (
            "static int heavy(int s) { volatile int f[64]; "
            "for (int i = 0; i < 64; i++) f[i] = s + i; "
            "int t = 0; for (int i = 0; i < 64; i++) t += f[i] ^ i; return t; } "
            "unsigned int entry(void) { return (unsigned int)(heavy(3) & 0xffff); }"
        )
        self.check_native_result(source, 1088, max_steps=20000)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_sixteen_bit_array_matches_native_execution(self):
        # Word-sized arrays make MSVC emit 66-prefixed MOV/TEST/CMP forms; the
        # sum of 0x41..0x4F is 0x438.
        source = (
            "unsigned int entry(void) { volatile unsigned short text[16]; "
            "for (int i = 0; i < 15; i++) text[i] = (unsigned short)(0x41 + i); "
            "text[15] = 0; int n = 0; while (text[n]) n++; int s = 0; "
            "for (int i = 0; i < n; i++) s += (int)text[i]; "
            "return (unsigned int)(s & 0xffff); }"
        )
        self.check_native_result(source, 0x438, ignore_exception_directory=True)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_bmi_operations_match_native_execution(self):
        # The intrinsic prototypes are declared inline so the fixture needs no
        # SDK headers and can be compiled by the plain cl.exe on PATH. Volatile
        # inputs keep ANDN, BEXTR, BLSI, BLSMSK, BLSR, BZHI, SHLX, SARX, PEXT,
        # PDEP, MULX and RORX in the binary. MULX stores into a temporary so
        # the high half is read after the instruction, and both halves fold in
        # asymmetrically; the low byte of the accumulator is 0xBD.
        source = (
            "typedef unsigned __int64 u64; "
            "u64 _andn_u64(u64, u64); u64 _bextr_u64(u64, unsigned int, unsigned int); "
            "u64 _blsi_u64(u64); u64 _blsmsk_u64(u64); u64 _blsr_u64(u64); "
            "u64 _bzhi_u64(u64, unsigned int); u64 _pext_u64(u64, u64); "
            "u64 _pdep_u64(u64, u64); u64 _mulx_u64(u64, u64, u64*); "
            "u64 _rorx_u64(u64, unsigned int);\n"
            "#pragma intrinsic(_andn_u64, _bextr_u64, _blsi_u64, _blsmsk_u64)\n"
            "#pragma intrinsic(_blsr_u64, _bzhi_u64, _pext_u64, _pdep_u64)\n"
            "#pragma intrinsic(_mulx_u64, _rorx_u64)\n"
            "unsigned int entry(void) { "
            "volatile u64 a = 0x00FF00FF00FF00FFULL; "
            "volatile u64 b = 0xFFFF0000FFFF0000ULL; "
            "volatile u64 small = 0x48ULL; "
            "volatile u64 many = 0xF0F0ULL; "
            "volatile u64 mask = 0x00FFULL; "
            "volatile u64 low = 0xFFFFFFFFULL; "
            "volatile unsigned int count = 33; "
            "volatile int signed_value = -16; "
            "volatile u64 deposit_mask = 0x0F0FULL; "
            "volatile u64 factor = 0xFFFFFFFFFFFFFFFFULL; "
            "u64 high = 0; "
            "u64 acc = _andn_u64(a, b) ^ _bextr_u64(b, 16, 8); "
            "acc ^= _blsi_u64(small) + _blsmsk_u64(small) + _blsr_u64(small); "
            "acc ^= _bzhi_u64(low, 12); "
            "acc ^= (a << (count & 63)) + "
            "((u64)((long long)signed_value >> (count & 63))); "
            "u64 product_low = _mulx_u64(low, factor, &high); "
            "acc ^= _pext_u64(many, mask) + _pdep_u64(0xF0ULL, deposit_mask) "
            "+ product_low + 2 * high; "
            "acc ^= _rorx_u64(a, 13); "
            "return (unsigned int)(acc & 0xFF); }"
        )
        self.check_native_result(source, 0xBD, ignore_exception_directory=True,
                                 extra_flags=("/arch:AVX2",))

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_switch_table_matches_native_execution(self):
        source = (
            "unsigned int entry(void) { volatile int x = 6; switch (x) { "
            "case 0: return 1; case 1: return 2; case 2: return 3; "
            "case 3: return 4; case 4: return 5; case 5: return 6; "
            "case 6: return 7; default: return 0; } }"
        )
        self.check_native_result(source, 7, ignore_exception_directory=True)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_stack_arguments_match_native_execution(self):
        source = (
            "int add5(int a, int b, int c, int d, int e) { return a + b + c + d + e; } "
            "unsigned int entry(void) { volatile int a = 1, b = 2, c = 3, d = 4, e = 5; "
            "return (unsigned int)add5(a, b, c, d, e); }"
        )
        self.check_native_result(source, 15, ignore_exception_directory=True)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_bitfields_match_native_execution(self):
        source = (
            "struct flags { unsigned a : 3; unsigned b : 5; unsigned c : 8; }; "
            "unsigned int entry(void) { volatile struct flags f; "
            "f.a = 5; f.b = 17; f.c = 200; "
            "return (unsigned int)(f.a + f.b + f.c); }"
        )
        self.check_native_result(source, 222, ignore_exception_directory=True)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_recursion_matches_native_execution(self):
        source = (
            "unsigned int fact(unsigned int n) { return n < 2 ? 1 : n * fact(n - 1); } "
            "unsigned int entry(void) { return fact(5); }"
        )
        self.check_native_result(source, 120, ignore_exception_directory=True)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_byte_copy_matches_native_execution(self):
        source = (
            "unsigned int entry(void) { volatile unsigned char src[256]; "
            "unsigned char dst[256]; "
            "for (int i = 0; i < 256; i++) src[i] = (unsigned char)(i * 3); "
            "for (int i = 0; i < 256; i++) dst[i] = src[i]; "
            "return (unsigned int)dst[0] + (unsigned int)dst[255]; }"
        )
        self.check_native_result(source, 253, ignore_exception_directory=True,
                                 max_steps=20000)


if __name__ == "__main__":
    unittest.main()
