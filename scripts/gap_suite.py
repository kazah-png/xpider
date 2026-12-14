"""Compile a set of small programs and report what the backends cannot run.

Run from the repository root with ``python scripts/gap_suite.py``. Each program
is a different shape of compiler output (byte loops, switches, bit tricks,
64-bit arithmetic, sorting, struct copies), so the union of the fallback sites
is a better guide than any single fixture.
"""

import collections
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pe_loader import parse_pe  # noqa: E402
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
}


def build(work: Path, name: str, source: str) -> Path:
    source_path = work / f"{name}.c"
    source_path.write_text(source, encoding="ascii")
    obj = work / f"{name}.obj"
    exe = work / f"{name}.exe"
    subprocess.run(["cl.exe", "/nologo", "/c", "/O2", "/GS-", "/Zl",
                    f"/Fo{obj}", str(source_path)],
                   cwd=work, check=True, capture_output=True, timeout=120)
    subprocess.run(["link.exe", "/nologo", "/ENTRY:entry",
                    "/SUBSYSTEM:CONSOLE", "/NODEFAULTLIB", "/FIXED:NO",
                    "/DYNAMICBASE", "/OPT:NOREF", "/MACHINE:X64",
                    f"/OUT:{exe}", str(obj)],
                   cwd=work, check=True, capture_output=True, timeout=120)
    return exe


def describe(cpu, address: int) -> str:
    raw = cpu.memory.read(address, 3, execute=True)
    if raw[0] == 0x0F:
        return f"0f {raw[1]:02x}"
    if raw[0] in (0x66, 0xF2, 0xF3) and raw[1] == 0x0F:
        extra = cpu.memory.read(address + 3, 1, execute=True)[0]
        return f"{raw[0]:02x} 0f {extra:02x}"
    if 0x40 <= raw[0] <= 0x4F:
        return f"rex {raw[1]:02x}"
    return f"{raw[0]:02x}"


def main() -> int:
    total = collections.Counter()
    with tempfile.TemporaryDirectory(prefix="xpider-suite-") as directory:
        work = Path(directory)
        for name, source in PROGRAMS.items():
            exe = build(work, name, source)
            image = parse_pe(exe.read_bytes())
            line = [f"{name:9s}"]
            for backend, options in (("recompiler", {"jit": True}),
                                     ("native", {"backend": "native"})):
                cpu = create_pe_cpu(image, return_from_entry=True,
                                    ignore_exception_directory=True, **options)
                steps = cpu.run(max_steps=5_000_000)
                runner = getattr(cpu, "jit_runner", None) or cpu.native_runner
                found = sites(runner)
                line.append(f"{backend} {len(found):3d} sites")
                for address in found:
                    total[(backend, describe(cpu, address))] += 1
            print("  ".join(line))
    print()
    for (backend, form), count in total.most_common():
        print(f"{form:10s} {backend:11s} {count:3d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
