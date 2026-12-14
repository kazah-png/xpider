"""Measure how much of a compiler-built program the block recompiler runs.

Builds one integer C fixture with MSVC, runs it twice (interpreter and
recompiler) and prints the recompiler's own coverage counters.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pe_loader import parse_pe  # noqa: E402
from xpider_emu.pe_runner import create_pe_cpu  # noqa: E402

SOURCE = """volatile unsigned int divisor = 7;

typedef struct { unsigned int a, b, c, d; } Record;

static unsigned char buffer[512];
static Record records[64];

unsigned int helper(unsigned int x) { return (x * 2654435761u) >> 3; }

static void fill(unsigned char *destination, unsigned char value, unsigned int count) {
    volatile unsigned char *target = destination;
    for (unsigned int i = 0; i < count; i++) target[i] = value;
}

static void copy(unsigned char *destination, const unsigned char *source,
                 unsigned int count) {
    volatile unsigned char *target = destination;
    const volatile unsigned char *from = source;
    for (unsigned int i = 0; i < count; i++) target[i] = from[i];
}

unsigned int entry(void) {
    unsigned int acc = 1;
    fill(buffer, 0x5a, sizeof(buffer));
    copy(buffer + 256, buffer, 128);
    for (unsigned int i = 0; i < 64; i++) {
        records[i].a = i;
        records[i].b = i * 3;
        records[i].c = i ^ 0x55;
        records[i].d = helper(i);
    }
    for (unsigned int i = 1; i < 2000; i++) {
        acc = acc * 1664525u + 1013904223u;
        acc ^= acc >> 13;
        acc += i / divisor + records[i & 63].d;
        acc -= (i * 3) % 11;
        switch (acc & 3) {
        case 0: acc += buffer[i & 255]; break;
        case 1: acc -= records[(i + 1) & 63].c; break;
        case 2: acc ^= buffer[(i * 7) & 255]; break;
        default: acc += divisor; break;
        }
    }
    return acc & 0xffff;
}
"""


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="xpider-coverage-") as directory:
        work = Path(directory)
        source = work / "fixture.c"
        source.write_text(SOURCE, encoding="ascii")
        obj = work / "fixture.obj"
        exe = work / "fixture.exe"
        subprocess.run(["cl.exe", "/nologo", "/c", "/O2", "/GS-", "/Zl",
                        f"/Fo{obj}", str(source)],
                       cwd=work, check=True, capture_output=True, timeout=60)
        subprocess.run(["link.exe", "/nologo", "/ENTRY:entry",
                        "/SUBSYSTEM:CONSOLE", "/NODEFAULTLIB", "/FIXED:NO",
                        "/DYNAMICBASE", "/OPT:NOREF", "/MACHINE:X64",
                        f"/OUT:{exe}", str(obj)],
                       cwd=work, check=True, capture_output=True, timeout=60)
        image = parse_pe(exe.read_bytes())
        plain = create_pe_cpu(image, return_from_entry=True,
                              ignore_exception_directory=True)
        steps = plain.run(max_steps=2_000_000)
        fast = create_pe_cpu(image, return_from_entry=True,
                             ignore_exception_directory=True, jit=True)
        assert fast.run(max_steps=2_000_000) == steps
        assert fast.regs["rax"] == plain.regs["rax"]
        print(f"instructions: {steps}")
        print(fast.jit_runner.summary())
        native = create_pe_cpu(image, return_from_entry=True,
                               ignore_exception_directory=True,
                               backend="native")
        assert native.run(max_steps=2_000_000) == steps
        assert native.regs["rax"] == plain.regs["rax"]
        print(native.native_runner.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
