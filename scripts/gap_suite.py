"""Compile a set of small programs and report what the backends cannot run.

Run from the repository root with ``python scripts/gap_suite.py``. Each program
is a different shape of compiler output (byte loops, switches, bit tricks,
64-bit arithmetic, sorting, struct copies), so the union of the fallback sites
is a better guide than any single fixture.
"""

import collections
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pe_loader import parse_pe  # noqa: E402
from scripts.msvc import run as msvc_run  # noqa: E402
from scripts.opcode_gap import sites  # noqa: E402
from xpider_emu.pe_runner import create_pe_cpu  # noqa: E402

PROGRAMS = {
    "bytes": """
unsigned char buffer[256];
unsigned int entry(void) {
    unsigned int acc = 0;
    for (unsigned int i = 0; i < 256; i++) buffer[i] = (unsigned char)(i * 7);
    for (unsigned int i = 0; i < 4000; i++) {
        unsigned char value = buffer[i & 255];
        acc += value > 128 ? value : (unsigned char)~value;
        if (value == 0x5a) acc ^= i;
    }
    return acc & 0xffff;
}
""",
    "switches": """
unsigned int entry(void) {
    unsigned int acc = 0;
    for (unsigned int i = 0; i < 4000; i++) {
        switch (i & 15) {
        case 0: acc += 3; break;
        case 1: acc -= 5; break;
        case 2: acc ^= i; break;
        case 3: acc += i * 7; break;
        case 4: acc -= i / 3; break;
        case 5: acc |= i << 2; break;
        case 6: acc &= ~i; break;
        case 7: acc += 11; break;
        case 8: acc -= 13; break;
        case 9: acc ^= acc >> 3; break;
        case 10: acc += 17; break;
        case 11: acc -= 19; break;
        case 12: acc ^= 23; break;
        case 13: acc += 29; break;
        case 14: acc -= 31; break;
        default: acc += 37; break;
        }
    }
    return acc & 0xffff;
}
""",
    "bits": """
static unsigned int popcount32(unsigned int value) {
    unsigned int count = 0;
    while (value) { count += value & 1u; value >>= 1; }
    return count;
}
static unsigned int clz32(unsigned int value) {
    unsigned int count = 0;
    for (int bit = 31; bit >= 0; bit--) {
        if (value & (1u << bit)) break;
        count++;
    }
    return count;
}
unsigned int entry(void) {
    unsigned int acc = 0x12345678u;
    unsigned long long wide = 0x0123456789abcdefull;
    for (unsigned int i = 0; i < 300; i++) {
        acc = (acc << 3) | (acc >> 29);
        acc ^= popcount32(acc);
        wide = (wide >> 5) | (wide << 59);
        if (wide & 1ull) acc += (unsigned int)wide;
        acc += clz32(acc);
    }
    return (acc ^ (unsigned int)wide) & 0xffff;
}
""",
    "wide": """
unsigned long long entry(void) {
    unsigned long long acc = 1;
    for (unsigned int i = 1; i < 4000; i++) {
        acc = acc * 6364136223846793005ull + 1442695040888963407ull;
        acc ^= acc >> 33;
        acc += (unsigned long long)i * 2654435761ull;
        if (acc > 0x8000000000000000ull) acc -= 0x7fffffffffffffffull;
    }
    return acc & 0xffffffffull;
}
""",
    "sorting": """
int values[64];
void sort(int *items, int count) {
    for (int i = 1; i < count; i++) {
        int key = items[i], j = i - 1;
        while (j >= 0 && items[j] > key) { items[j + 1] = items[j]; j--; }
        items[j + 1] = key;
    }
}
unsigned int entry(void) {
    for (int i = 0; i < 64; i++) values[i] = (i * 37) & 63;
    for (int round = 0; round < 40; round++) {
        values[round & 63] = (values[round & 63] * 7) & 63;
        sort(values, 64);
    }
    return (unsigned int)values[0] & 0xffff;
}
""",
    "structs": """
typedef struct { unsigned int a, b, c, d; } Wide;
Wide combine(Wide left, Wide right) {
    Wide result;
    result.a = left.a + right.d;
    result.b = left.b ^ right.c;
    result.c = left.c - right.b;
    result.d = left.d * right.a;
    return result;
}
unsigned int entry(void) {
    Wide acc = {1, 2, 3, 4}, other = {5, 6, 7, 8};
    for (unsigned int i = 0; i < 2000; i++) {
        other.d = i;
        acc = combine(acc, other);
        if (acc.d > 1000) acc.d &= 0xff;
    }
    return (acc.a ^ acc.b ^ acc.c ^ acc.d) & 0xffff;
}
""",
    "bitops": """
#include <intrin.h>
static unsigned int table[128];
unsigned int entry(void) {
    unsigned long long acc = 0x9e3779b97f4a7c15ull;
    for (unsigned int i = 0; i < 512; i++) {
        unsigned long long value = acc | (1ull << (i & 63));
        unsigned long index = 0, reverse = 0;
        _BitScanForward64(&index, value);
        _BitScanReverse64(&reverse, value);
        unsigned long long bits = __popcnt64(value ^ (value >> 7));
        table[i & 127] = (unsigned int)(index * 3 + reverse + bits);
        acc ^= value >> 13;
        acc = _rotl64(acc, (int)(i & 63));
    }
    unsigned int sum = 0;
    for (unsigned int i = 0; i < 128; i++) sum += table[i] ^ (i * 7);
    return sum & 0xffff;
}
""",
    "memops": """
#include <intrin.h>
static unsigned char scratch[1024];
static unsigned int words[256];
unsigned int entry(void) {
    volatile unsigned int length = 192;
    for (unsigned int i = 0; i < 256; i++) words[i] = i * 2654435761u;
    unsigned int acc = 0;
    for (unsigned int round = 0; round < 24; round++) {
        __movsd(words + 64, words, length / 4);
        __stosd(words + 200, acc, length / 8);
        __movsb(scratch + 128, (unsigned char *)words, length);
        __stosb(scratch, (unsigned char)(round * 13), length - 64);
        for (unsigned int i = 0; i < 32; i++) acc += scratch[i * 7] ^ words[i + 40];
        acc = (acc << 5) | (acc >> 27);
    }
    return acc & 0xffff;
}
""",
    "shifts128": """
#include <intrin.h>
unsigned int entry(void) {
    unsigned long long lo = 0x0123456789abcdefull;
    unsigned long long hi = 0xfedcba9876543210ull;
    unsigned long long acc = 0;
    for (unsigned int i = 0; i < 4000; i++) {
        unsigned char count = (unsigned char)((i & 63) + 1);
        lo ^= __shiftleft128(lo, hi, count);
        hi += __shiftright128(lo, hi, count);
        acc = _rotl64(acc ^ hi, (int)(i & 63));
        acc ^= _rotr64(lo, (int)((i * 7) & 63));
        if ((i & 15) == 0) { unsigned long long swap = lo; lo = hi; hi = swap; }
    }
    return (unsigned int)(acc ^ lo ^ hi) & 0xffff;
}
""",

    "avx2": """
#include <intrin.h>
int _fltused = 1;
unsigned int entry(void) {
    volatile float a[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    volatile float b[8] = {8, 7, 6, 5, 4, 3, 2, 1};
    volatile int ia[8] = {3, 1, 4, 1, 5, 9, 2, 6};
    volatile int ib[8] = {2, 7, 1, 8, 2, 8, 1, 8};
    __m256 va = _mm256_loadu_ps((const float *)a);
    __m256 vb = _mm256_loadu_ps((const float *)b);
    __m256i vi = _mm256_loadu_si256((const __m256i *)ia);
    __m256i vj = _mm256_loadu_si256((const __m256i *)ib);
    float total = 0;
    for (unsigned int round = 0; round < 24; round++) {
        __m256 product = _mm256_mul_ps(va, vb);
        __m256 sum = _mm256_add_ps(product, _mm256_set1_ps(0.5f));
        __m256i lanes = _mm256_xor_si256(_mm256_add_epi32(vi, vj),
                                         _mm256_sub_epi32(vi, vj));
        float out[8];
        int packed[8];
        _mm256_storeu_ps(out, sum);
        _mm256_storeu_si256((__m256i *)packed, lanes);
        for (int i = 0; i < 8; i++) total += out[i] + (float)(packed[i] & 7);
        va = _mm256_add_ps(va, _mm256_set1_ps(0.25f));
        vb = _mm256_sub_ps(vb, _mm256_set1_ps(0.125f));
        vi = _mm256_add_epi32(vi, vj);
    }
    _mm256_zeroupper();
    return (unsigned int)(total * 4.0f) & 0xffff;
}
""",

}


def build(work: Path, name: str, source: str) -> Path:
    source_path = work / f"{name}.c"
    source_path.write_text(source, encoding="ascii")
    obj = work / f"{name}.obj"
    exe = work / f"{name}.exe"
    result = msvc_run(["cl.exe", "/nologo", "/c", "/O2", "/GS-", "/Zl",
                       f"/Fo{obj}", str(source_path)], cwd=work)
    if result.returncode != 0:
        raise SystemExit(f"compile failed for {name}:\n{result.stdout}")
    result = msvc_run(["link.exe", "/nologo", "/ENTRY:entry",
                       "/SUBSYSTEM:CONSOLE", "/NODEFAULTLIB", "/FIXED:NO",
                       "/DYNAMICBASE", "/OPT:NOREF", "/MACHINE:X64",
                       f"/OUT:{exe}", str(obj)], cwd=work)
    if result.returncode != 0:
        raise SystemExit(f"link failed for {name}:\n{result.stdout}")
    return exe


def describe(cpu, address: int) -> str:
    """A readable label for the instruction a backend refused."""
    raw = cpu.memory.read(address, 8, execute=True)
    if raw[0] in (0x66, 0xF2, 0xF3, 0xF0):
        return f"{raw[0]:02x} {raw[1]:02x} {raw[2]:02x}"
    if 0x40 <= raw[0] <= 0x4F:
        return f"rex {raw[1]:02x} {raw[2]:02x} {raw[3]:02x}"
    if raw[0] == 0x0F:
        return f"0f {raw[1]:02x} {raw[2]:02x}"
    return f"{raw[0]:02x} {raw[1]:02x} {raw[2]:02x}"


def fingerprint(cpu):
    """Everything a backend could get wrong: registers, flags and memory."""
    regions = []
    for start, end in cpu.memory.mapped_ranges():
        if end - start > (1 << 22):
            continue
        try:
            regions.append((start, cpu.memory.read(start, end - start)))
        except Exception:  # an execute-only region cannot be read back
            regions.append((start, None))
    return (tuple(sorted(cpu.regs.items())), cpu.rip,
            tuple(sorted(cpu.flags.items())), cpu.df, tuple(regions))


def main() -> int:
    total = collections.Counter()
    mismatches = 0
    with tempfile.TemporaryDirectory(prefix="xpider-suite-") as directory:
        work = Path(directory)
        for name, source in PROGRAMS.items():
            exe = build(work, name, source)
            image = parse_pe(exe.read_bytes())
            line = [f"{name:9s}"]
            reference = None
            for backend, options in (("interpreter", {}),
                                     ("recompiler", {"jit": True}),
                                     ("native", {"backend": "native"})):
                cpu = create_pe_cpu(image, return_from_entry=True,
                                    ignore_exception_directory=True, **options)
                steps = cpu.run(max_steps=5_000_000)
                state = fingerprint(cpu)
                if reference is None:
                    reference = state
                    line.append(f"{steps:7d} steps")
                elif state != reference:
                    mismatches += 1
                    line.append(f"{backend.upper()} DIFFERS")
                    for field, (left, right) in enumerate(zip(reference, state)):
                        if left != right:
                            print(f"  {name}: field {field} differs")
                runner = getattr(cpu, "jit_runner", None) or getattr(
                    cpu, "native_runner", None)
                if runner is None:
                    continue
                found = sites(runner)
                line.append(f"{backend} {len(found):3d} sites")
                for address in found:
                    total[(backend, describe(cpu, address))] += 1
            print("  ".join(line))
    print()
    for (backend, form), count in total.most_common():
        print(f"{form:12s} {backend:11s} {count:3d}")
    print(f"{mismatches} backend mismatches")
    return 0 if mismatches == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
