"""Compile and run a minimal x64 PE using a locally installed MSVC toolchain.

Run this optional example in an x64 Native Tools Command Prompt with
``python -m examples.msvc_compiler_demo``. The fixture has no C runtime or
imports, and is not an Xbox executable. No binaries are stored in the project.
"""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from pe_loader import parse_pe
from xpider_emu.pe_runner import create_pe_cpu


SOURCE = "unsigned int entry(void) { volatile int value = -40; return (unsigned int)(-value + 2); }\n"
DIVISION_SOURCE = (
    "unsigned int entry(void) { volatile int numerator = -84; "
    "volatile int divisor = -2; return (unsigned int)(numerator / divisor); }\n"
)
PREDICATE_SOURCE = (
    "unsigned int entry(void) { volatile unsigned int flags = 0x00114000u; "
    "if (flags & 0x00104000u) return 37u; return 5u; }\n"
)
BYTE_PREDICATE_SOURCE = (
    "unsigned int entry(void) { volatile unsigned char flags = 0x84u; "
    "if (flags & 0x80u) return 37u; return 5u; }\n"
)


def compiler_available() -> bool:
    """MSVC requires Windows and the x64 compiler and linker on PATH."""
    return sys.platform == "win32" and bool(shutil.which("cl.exe") and shutil.which("link.exe"))


def _run_source(source_text: str) -> tuple[int, int]:
    """Build one controlled no-CRT executable in a temporary directory."""
    if not compiler_available():
        raise RuntimeError("MSVC cl.exe and link.exe must be available on PATH on Windows")
    with tempfile.TemporaryDirectory(prefix="xpider-msvc-") as directory:
        work = Path(directory)
        source = work / "fixture.c"
        obj = work / "fixture.obj"
        exe = work / "fixture.exe"
        source.write_text(source_text, encoding="ascii")
        subprocess.run([
            "cl.exe", "/nologo", "/c", "/O2", "/GS-", "/Zl",
            f"/Fo{obj}", str(source),
        ], cwd=work, check=True, capture_output=True, text=True)
        subprocess.run([
            "link.exe", "/nologo", "/ENTRY:entry", "/SUBSYSTEM:CONSOLE",
            "/NODEFAULTLIB", "/FIXED", "/MACHINE:X64", f"/OUT:{exe}", str(obj),
        ], cwd=work, check=True, capture_output=True, text=True)
        image = parse_pe(exe.read_bytes())
        cpu = create_pe_cpu(image, return_from_entry=True)
        steps = cpu.run(max_steps=100)
        return steps, cpu.regs["rax"]


def run_demo() -> tuple[int, int]:
    """Build and run the basic unary-arithmetic fixture."""
    return _run_source(SOURCE)


def run_division_demo() -> tuple[int, int]:
    """Build and run a signed runtime-division fixture."""
    return _run_source(DIVISION_SOURCE)


def run_predicate_demo() -> tuple[int, int]:
    """Build and run a bit-test and conditional-branch fixture."""
    return _run_source(PREDICATE_SOURCE)


def run_byte_predicate_demo() -> tuple[int, int]:
    """Build and run a byte-mask predicate fixture."""
    return _run_source(BYTE_PREDICATE_SOURCE)


def main() -> int:
    if not compiler_available():
        print("Use an x64 Native Tools Command Prompt with MSVC cl.exe and link.exe on PATH.", file=sys.stderr)
        return 2
    steps, result = run_demo()
    print("MSVC-compiled x64 PE completed")
    print(f"Instructions: {steps}")
    print(f"RAX: {result} (expected: 42)")
    return 0 if result == 42 else 1


if __name__ == "__main__":
    raise SystemExit(main())
