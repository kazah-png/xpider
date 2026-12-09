"""Compile a minimal test PE importing the experimental KernelX service.

Run in an x64 Native Tools Command Prompt with
``python -m examples.msvc_kernelx_demo``. The import library and executable
are generated locally in a temporary directory. Neither is an Xbox binary.
"""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from examples.msvc_compiler_demo import compiler_available
from pe_loader import parse_pe
from xpider_emu.experimental_kernelx import CONSOLE_TYPE_XBOX_ONE, kernelx_services
from xpider_emu.pe_runner import create_pe_cpu


SOURCE = """__declspec(dllimport) unsigned int GetConsoleType(void);
unsigned int entry(void) { return GetConsoleType(); }
"""
MODULE_DEFINITION = "LIBRARY kernelx.dll\nEXPORTS\n    GetConsoleType\n"


def toolchain_available() -> bool:
    """Require the Windows x64 compiler, linker and import-library tool."""
    return compiler_available() and bool(shutil.which("lib.exe"))


def run_demo() -> tuple[int, int]:
    """Compile, link and emulate a dependency-controlled test PE."""
    if not toolchain_available():
        raise RuntimeError("x64 MSVC cl.exe, link.exe and lib.exe must be on PATH")
    with tempfile.TemporaryDirectory(prefix="xpider-msvc-import-") as directory:
        work = Path(directory)
        source = work / "fixture.c"
        definition = work / "kernelx.def"
        obj = work / "fixture.obj"
        library = work / "kernelx.lib"
        executable = work / "fixture.exe"
        source.write_text(SOURCE, encoding="ascii")
        definition.write_text(MODULE_DEFINITION, encoding="ascii")
        subprocess.run([
            "lib.exe", "/nologo", "/machine:x64", f"/def:{definition}", f"/out:{library}",
        ], cwd=work, check=True, capture_output=True, text=True)
        subprocess.run([
            "cl.exe", "/nologo", "/c", "/O2", "/GS-", "/Zl", f"/Fo{obj}", str(source),
        ], cwd=work, check=True, capture_output=True, text=True)
        subprocess.run([
            "link.exe", "/nologo", "/ENTRY:entry", "/SUBSYSTEM:CONSOLE", "/NODEFAULTLIB",
            "/FIXED", "/MACHINE:X64", f"/OUT:{executable}", str(obj), str(library),
        ], cwd=work, check=True, capture_output=True, text=True)
        image = parse_pe(executable.read_bytes())
        imports = image.imports()
        if not any(module.name.casefold() == "kernelx.dll" and any(
                symbol.name == "GetConsoleType" for symbol in module.symbols)
                for module in imports):
            raise RuntimeError("compiled fixture did not import kernelx.dll!GetConsoleType")
        cpu = create_pe_cpu(image, kernelx_services(), return_from_entry=True)
        steps = cpu.run(max_steps=100)
        return steps, cpu.regs["rax"]


def main() -> int:
    if not toolchain_available():
        print("Use an x64 Native Tools Command Prompt with MSVC cl.exe, link.exe and lib.exe on PATH.",
              file=sys.stderr)
        return 2
    steps, result = run_demo()
    print("MSVC-compiled x64 import fixture completed")
    print(f"Instructions: {steps}")
    print(f"Console type: {result} (expected: {CONSOLE_TYPE_XBOX_ONE})")
    return 0 if result == CONSOLE_TYPE_XBOX_ONE else 1


if __name__ == "__main__":
    raise SystemExit(main())
