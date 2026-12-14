"""Larger compiler-built workloads compared with native execution.

These fixtures model the kind of scalar and vector code found in real
programs: matrix maths, hashing, sorting, function-pointer state machines, bit
tricks and C++ virtual dispatch. They are ordinary Xpider regression tests and
are skipped when MSVC is unavailable.
"""

import unittest

from examples.msvc_compiler_demo import compiler_available
from tests.test_msvc_differential import check_native_result


class MSVCWorkloadTests(unittest.TestCase):
    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_matrix_multiply_matches_native_execution(self):
        # A 4x4 float multiply at /arch:AVX2 exercises packed single maths.
        source = (
            "int _fltused = 1; "
            "static void mul(const float *a, const float *b, float *c) { "
            "for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) { "
            "float sum = 0.0f; "
            "for (int k = 0; k < 4; k++) sum += a[i * 4 + k] * b[k * 4 + j]; "
            "c[i * 4 + j] = sum; } } "
            "unsigned int entry(void) { volatile float a[16]; volatile float b[16]; "
            "float c[16]; "
            "for (int i = 0; i < 16; i++) { a[i] = (float)(i + 1) * 0.5f; "
            "b[i] = (float)(16 - i) * 0.25f; } "
            "mul((const float*)a, (const float*)b, c); "
            "float s = 0; for (int i = 0; i < 16; i++) s += c[i]; "
            "return (unsigned int)(s * 8.0f) & 0xffff; }"
        )
        check_native_result(source, 0x10D0, extra_flags=("/arch:AVX2",),
                            max_steps=50000)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_vector_shift_group_matches_native_execution(self):
        # Per-lane shifts write VEX.vvvv, not the r/m source. Distinct volatile
        # inputs make the compiler keep them in different registers, which is
        # what a destination/source mix-up would get wrong.
        source = (
            "#include <intrin.h>" + chr(10) +
            "int _fltused = 1; "
            "unsigned int entry(void) { "
            "volatile int a[8] = {1, 2, 3, 4, 5, 6, 7, 8}; "
            "volatile int b[8] = {-1, -2, -3, -4, -5, -6, -7, -8}; "
            "__m256i va = _mm256_loadu_si256((const __m256i *)a); "
            "__m256i vb = _mm256_loadu_si256((const __m256i *)b); "
            "__m256i left = _mm256_slli_epi32(va, 5); "
            "__m256i right = _mm256_srai_epi32(vb, 2); "
            "__m256i mixed = _mm256_add_epi32(left, right); "
            "__m256i bytes = _mm256_srli_si256(mixed, 4); "
            "int out[8]; int packed[8]; "
            "_mm256_storeu_si256((__m256i *)out, mixed); "
            "_mm256_storeu_si256((__m256i *)packed, bytes); "
            "unsigned int total = 0; "
            "for (int i = 0; i < 8; i++) total += (unsigned int)out[i] "
            "+ (unsigned int)packed[i]; "
            "return total & 0xffff; }"
        )
        check_native_result(source, 0x82B, extra_flags=("/arch:AVX2",),
                            max_steps=20000)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_hash_mix_matches_native_execution(self):
        # FNV-style mixing with a rotate over a byte buffer.
        source = (
            "unsigned int entry(void) { volatile unsigned char data[128]; "
            "for (int i = 0; i < 128; i++) data[i] = (unsigned char)(i * 31 + 7); "
            "unsigned int h = 2166136261u; "
            "for (int i = 0; i < 128; i++) { h ^= data[i]; h *= 16777619u; "
            "h = (h << 13) | (h >> 19); } return h & 0xffff; }"
        )
        check_native_result(source, 0x6EC3, max_steps=20000)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_insertion_sort_matches_native_execution(self):
        # Nested loops with data-dependent memory traffic.
        source = (
            "unsigned int entry(void) { volatile int v[64]; "
            "for (int i = 0; i < 64; i++) v[i] = (i * 37 + 11) % 101 - 50; "
            "int *a = (int*)v; "
            "for (int i = 1; i < 64; i++) { int key = a[i]; int j = i - 1; "
            "while (j >= 0 && a[j] > key) { a[j + 1] = a[j]; j--; } "
            "a[j + 1] = key; } "
            "unsigned int s = 0; "
            "for (int i = 0; i < 64; i++) s = s * 31 + (unsigned int)(a[i] + 100); "
            "return s & 0xffff; }"
        )
        check_native_result(source, 0xA354, max_steps=50000)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_function_pointer_state_machine_matches_native_execution(self):
        # A state machine driven by a table of function pointers.
        source = (
            "typedef int (*step_fn)(int); "
            "static int s0(int x) { return x + 3; } "
            "static int s1(int x) { return x * 5; } "
            "static int s2(int x) { return x ^ 0x5a; } "
            "static int s3(int x) { return x - 7; } "
            "unsigned int entry(void) { step_fn table[4] = { s0, s1, s2, s3 }; "
            "volatile unsigned int state = 1; int value = 11; "
            "for (int i = 0; i < 97; i++) { value = table[state & 3](value); "
            "state = (state * 5 + 1) & 3; } return (unsigned int)(value & 0xffff); }"
        )
        check_native_result(source, 0x8697, max_steps=50000)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_bit_tricks_match_native_execution(self):
        # Population counts and bit reversal written as plain loops.
        source = (
            "unsigned int entry(void) { volatile unsigned int v = 0x9E3779B9u; "
            "unsigned int r = 0; "
            "for (int i = 0; i < 32; i++) { unsigned int x = v << i; "
            "unsigned int pc = 0; while (x) { x &= x - 1; pc++; } "
            "unsigned int rev = 0; "
            "for (int b = 0; b < 32; b++) { rev = (rev << 1) | ((v >> b) & 1); } "
            "r += pc * 3 + (rev & 0xff); } return r & 0xffff; }"
        )
        check_native_result(source, 0x130A, max_steps=50000)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_polynomial_float_loop_matches_native_execution(self):
        # Scalar float maths with a double promotion at the end.
        source = (
            "int _fltused = 1; "
            "static float poly(float x) { return x * x * 0.5f - x * 1.25f + 0.75f; } "
            "unsigned int entry(void) { volatile float x = 1.5f; float acc = 0.0f; "
            "for (int i = 0; i < 64; i++) { acc += poly(x + (float)i * 0.125f); } "
            "double d = (double)acc * 1.5; return (unsigned int)(d * 4.0) & 0xffff; }"
        )
        check_native_result(source, 0x111A, max_steps=20000)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_deep_recursion_matches_native_execution(self):
        # 1200 frames need more than the old 64 KiB stack.
        source = (
            "static int deep(int n) { volatile int pad[16]; pad[0] = n; "
            "if (n == 0) return 0; "
            "return 1 + deep(n - 1) + (pad[0] - n); } "
            "unsigned int entry(void) { return (unsigned int)deep(1200); }"
        )
        check_native_result(source, 1200, max_steps=200000)

    @unittest.skipUnless(compiler_available(), "requires Windows x64 MSVC compiler and linker on PATH")
    def test_compiled_cpp_virtual_dispatch_matches_native_execution(self):
        # C++ with vtables, virtual calls, templates and constructors. The two
        # CRT hooks are stubbed so the fixture links without a runtime.
        source = (
            'extern "C" int _purecall(void) { return 0; } '
            "void operator delete(void*) noexcept {} "
            "void operator delete(void*, unsigned __int64) noexcept {} "
            "class Shape { public: explicit Shape(int sides) : sides_(sides), hits_(0) {} "
            "virtual ~Shape() = default; virtual int area() const = 0; "
            "int sides() const { return sides_; } void hit() { ++hits_; } "
            "protected: int sides_; int hits_; }; "
            "class Box : public Shape { public: "
            "Box(int w, int h) : Shape(4), w_(w), h_(h) {} "
            "int area() const override { return w_ * h_; } int hits() const { return hits_; } "
            "private: int w_, h_; }; "
            "class Tri : public Shape { public: "
            "Tri(int b, int h) : Shape(3), base_(b), ht_(h) {} "
            "int area() const override { return base_ * ht_ / 2; } "
            "private: int base_, ht_; }; "
            "template <typename T> static T clamp(T value, T low, T high) "
            "{ return value < low ? low : (value > high ? high : value); } "
            "unsigned int entry(void) { Box box(7, 9); Tri tri(11, 6); "
            "Shape *shapes[2] = { &box, &tri }; int total = 0; "
            "for (int round = 0; round < 5; ++round) { "
            "for (int i = 0; i < 2; ++i) { total += shapes[i]->area() + shapes[i]->sides(); "
            "shapes[i]->hit(); } } box.hit(); "
            "return (unsigned int)clamp(total + box.hits(), 0, 100000); }"
        )
        check_native_result(source, 521, source_name="fixture.cpp",
                            extra_flags=("/EHs-c-", "/GR-"), max_steps=20000)


if __name__ == "__main__":
    unittest.main()
