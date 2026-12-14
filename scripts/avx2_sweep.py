"""Check which AVX2 intrinsics this runtime can execute, and whether the
results match the machine.

Run from the repository root with ``python scripts/avx2_sweep.py``. Each entry
is compiled on its own with ``/arch:AVX2`` and run twice: once by Windows and
once by the interpreter. The report is the measurement behind the AVX work,
the same way ``scripts/gap_suite.py`` is the measurement behind the integer
work.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pe_loader import parse_pe  # noqa: E402
from scripts.msvc import build_fixture  # noqa: E402
from xpider_emu.cpu import UnsupportedInstruction  # noqa: E402
from xpider_emu.pe_runner import create_pe_cpu  # noqa: E402

TEMPLATE = """#include <intrin.h>
int _fltused = 1;
unsigned int entry(void) {{
    volatile int a[8] = {{3, 1, 4, 1, 5, 9, 2, 6}};
    volatile int b[8] = {{2, 7, 1, 8, 2, 8, 1, 8}};
    volatile unsigned char bytes[32];
    for (int i = 0; i < 32; i++) bytes[i] = (unsigned char)(i * 37 + 11);
    __m256i va = _mm256_loadu_si256((const __m256i *)a);
    __m256i vb = _mm256_loadu_si256((const __m256i *)b);
    __m256i vc = _mm256_loadu_si256((const __m256i *)bytes);
    __m256i vd = _mm256_loadu_si256((const __m256i *)(bytes + 0));
    __m256 fa = _mm256_castsi256_ps(va);
    __m256 fb = _mm256_castsi256_ps(vb);
    {body}
    int out[8];
    _mm256_storeu_si256((__m256i *)out, result);
    unsigned int acc = 0;
    for (int i = 0; i < 8; i++) acc = (acc * 31u) ^ (unsigned int)out[i];
    return acc & 0xffff;
}}
"""

# Each entry sets ``result`` from the volatile inputs above. Integer and
# floating-point cases are separate because the checksum reads the low lanes as
# integers either way.
CASES = (
    ("add_epi32", "__m256i result = _mm256_add_epi32(va, vb);"),
    ("sub_epi32", "__m256i result = _mm256_sub_epi32(va, vb);"),
    ("mullo_epi16", "__m256i result = _mm256_mullo_epi16(va, vb);"),
    ("madd_epi16", "__m256i result = _mm256_madd_epi16(va, vb);"),
    ("add_epi64", "__m256i result = _mm256_add_epi64(va, vb);"),
    ("sub_epi64", "__m256i result = _mm256_sub_epi64(va, vb);"),
    ("add_epi8", "__m256i result = _mm256_add_epi8(va, vb);"),
    ("slli_epi32", "__m256i result = _mm256_slli_epi32(va, 7);"),
    ("srli_epi32", "__m256i result = _mm256_srli_epi32(vb, 3);"),
    ("srai_epi32", "__m256i result = _mm256_srai_epi32(vb, 2);"),
    ("sllv_epi32", "__m256i result = _mm256_sllv_epi32(va, vb);"),
    ("srlv_epi32", "__m256i result = _mm256_srlv_epi32(va, vb);"),
    ("srli_si256", "__m256i result = _mm256_srli_si256(va, 4);"),
    ("slli_si256", "__m256i result = _mm256_slli_si256(vb, 4);"),
    ("and_si256", "__m256i result = _mm256_and_si256(va, vb);"),
    ("andnot_si256", "__m256i result = _mm256_andnot_si256(va, vb);"),
    ("or_si256", "__m256i result = _mm256_or_si256(va, vb);"),
    ("xor_si256", "__m256i result = _mm256_xor_si256(va, vb);"),
    ("cmpeq_epi32", "__m256i result = _mm256_cmpeq_epi32(va, vb);"),
    ("cmpgt_epi32", "__m256i result = _mm256_cmpgt_epi32(va, vb);"),
    ("max_epi32", "__m256i result = _mm256_max_epi32(va, vb);"),
    ("min_epi32", "__m256i result = _mm256_min_epi32(va, vb);"),
    ("abs_epi32", "__m256i result = _mm256_abs_epi32(vb);"),
    ("sign_epi32", "__m256i result = _mm256_sign_epi32(va, vb);"),
    ("shuffle_epi32", "__m256i result = _mm256_shuffle_epi32(va, 0x1B);"),
    ("shuffle_epi8", "__m256i result = _mm256_shuffle_epi8(vc, vd);"),
    ("unpacklo_epi32", "__m256i result = _mm256_unpacklo_epi32(va, vb);"),
    ("unpackhi_epi16", "__m256i result = _mm256_unpackhi_epi16(va, vb);"),
    ("packus_epi32", "__m256i result = _mm256_packus_epi32(va, vb);"),
    ("packs_epi16", "__m256i result = _mm256_packs_epi16(va, vb);"),
    ("hadd_epi32", "__m256i result = _mm256_hadd_epi32(va, vb);"),
    ("blend_epi16", "__m256i result = _mm256_blend_epi16(va, vb, 0xAA);"),
    ("blendv_epi8", "__m256i result = _mm256_blendv_epi8(va, vb, va);"),
    ("insertf128", "__m256i result = _mm256_insertf128_si256(va, _mm256_castsi256_si128(vb), 1);"),
    ("extractf128", "__m256i result = _mm256_insertf128_si256(vb, _mm256_extractf128_si256(va, 1), 0);"),
    ("permute2x128", "__m256i result = _mm256_permute2x128_si256(va, vb, 0x21);"),
    ("permute4x64", "__m256i result = _mm256_permute4x64_epi64(va, 0x1B);"),
    ("permutevar8x32", "__m256i result = _mm256_permutevar8x32_epi32(va, vb);"),
    ("alignr", "__m256i result = _mm256_alignr_epi8(va, vb, 5);"),
    ("mul_epu32", "__m256i result = _mm256_mul_epu32(va, vb);"),
    ("mullo_epi32", "__m256i result = _mm256_mullo_epi32(va, vb);"),
    ("adds_epi8", "__m256i result = _mm256_adds_epi8(va, vb);"),
    ("avg_epu8", "__m256i result = _mm256_avg_epu8(va, vb);"),
    ("broadcastb", "__m256i result = _mm256_set1_epi8((char)7);"),
    ("broadcastd", "__m256i result = _mm256_set1_epi32(-5);"),
    ("castsi", "__m256i result = _mm256_cvtepi8_epi32(_mm256_castsi256_si128(vc));"),
    ("add_ps", "__m256i result = _mm256_castps_si256(_mm256_add_ps(fa, fb));"),
    ("mul_ps", "__m256i result = _mm256_castps_si256(_mm256_mul_ps(fa, fb));"),
    ("div_ps", "__m256i result = _mm256_castps_si256(_mm256_div_ps(fa, fb));"),
    ("sqrt_ps", "__m256i result = _mm256_castps_si256(_mm256_sqrt_ps(fa));"),
    ("max_ps", "__m256i result = _mm256_castps_si256(_mm256_max_ps(fa, fb));"),
    ("cmp_ps", "__m256i result = _mm256_castps_si256(_mm256_cmp_ps(fa, fb, _CMP_LT_OQ));"),
    ("round_ps", "__m256i result = _mm256_castps_si256(_mm256_round_ps(fa, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));"),
    ("cvtepi32_ps", "__m256i result = _mm256_castps_si256(_mm256_cvtepi32_ps(va));"),
    ("cvttps_epi32", "__m256i result = _mm256_cvttps_epi32(fa);"),
    ("add_pd", "__m256i result = _mm256_castpd_si256(_mm256_add_pd(_mm256_castsi256_pd(va), _mm256_castsi256_pd(vb)));"),
)


def build(work: Path, name: str, body: str) -> Path:
    return build_fixture(work, name, TEMPLATE.format(body=body),
                          extra_flags=("/arch:AVX2",))


def run_native(exe: Path, attempts: int = 3) -> int:
    """Exit status of the fixture as Windows executes it.

    A busy host occasionally refuses to start a process (``WinError 5``); that
    is a launcher flake, so the run is retried.
    """
    for attempt in range(attempts):
        try:
            return subprocess.run([str(exe)], capture_output=True).returncode
        except PermissionError:
            if attempt + 1 == attempts:
                raise
    raise AssertionError("unreachable")


BACKENDS = {
    "interpreter": {},
    "recompiler": {"jit": True},
    "native": {"backend": "native"},
}


def main(argv) -> int:
    names = argv[1:] or ["interpreter", "native"]
    unknown = [name for name in names if name not in BACKENDS]
    if unknown:
        print("unknown backend: " + ", ".join(unknown), file=sys.stderr)
        return 2
    totals = {name: {"match": 0, "differ": 0, "unsupported": 0}
              for name in names}
    with tempfile.TemporaryDirectory(prefix="xpider-avx2-") as directory:
        work = Path(directory)
        for case, body in CASES:
            exe = build(work, case, body)
            native_status = run_native(exe)
            line = [f"{case:16s} {native_status:#06x}"]
            for name in names:
                try:
                    cpu = create_pe_cpu(parse_pe(exe.read_bytes()),
                                        return_from_entry=True,
                                        **BACKENDS[name])
                    cpu.run(max_steps=200_000)
                except UnsupportedInstruction:
                    totals[name]["unsupported"] += 1
                    line.append(f"{name}: unsupported")
                    continue
                emulated = cpu.regs["rax"] & 0xFFFF
                if emulated == native_status:
                    totals[name]["match"] += 1
                    line.append(f"{name}: ok")
                else:
                    totals[name]["differ"] += 1
                    line.append(f"{name}: DIFFERS {emulated:#06x}")
            print("  ".join(line))
    print()
    for name in names:
        counts = totals[name]
        print(f"{name:12s} {counts['match']:3d} match, "
              f"{counts['differ']:3d} differ, "
              f"{counts['unsupported']:3d} unsupported of {len(CASES)}")
    return 0 if all(counts["differ"] == 0 for counts in totals.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
