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
from serio_emu.pe_runner import create_pe_cpu


SOURCE = "unsigned int entry(void) { volatile int value = -40; return (unsigned int)(-value + 2); }\n"


def compiler_available() -> bool:
    """MSVC requires Windows and the x64 compiler and linker on PATH."""
    return sys.platform == "win32" and bool(shutil.which("cl.exe") and shutil.which("link.exe"))


def run_demo() -> tuple[int, int]:
    """Build the no-CRT executable in a temporary directory and emulate it."""
    if not compiler_available():
        raise RuntimeError("MSVC cl.exe and link.exe must be available on PATH on Windows")
    with tempfile.TemporaryDirectory(prefix="serio-msvc-") as directory:
        work = Path(directory)
        source = work / "fixture.c"
        obj = work / "fixture.obj"
        exe = work / "fixture.exe"
        source.write_text(SOURCE, encoding="ascii")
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
