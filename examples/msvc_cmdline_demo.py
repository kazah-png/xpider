"""Compile a test PE that imports and reads a synthetic guest command line.

Run with ``python -m examples.msvc_cmdline_demo`` in an x64 Native Tools
Command Prompt. This fixture is not an Xbox binary or process environment.
All generated files remain in a temporary directory.
"""

from pathlib import Path
import subprocess
import sys
import tempfile

from examples.msvc_kernelx_demo import toolchain_available
from pe_loader import parse_pe
from xpider_emu.experimental_kernelx import CommandLineW, kernelx_services
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.startup_data import map_startup_data


SOURCE = """__declspec(dllimport) const unsigned short *GetCommandLineW(void);
unsigned int entry(void) {
    const unsigned short *command = GetCommandLineW();
    return (unsigned int)command[0] + (unsigned int)command[1];
}
"""
MODULE_DEFINITION = "LIBRARY kernelx.dll\nEXPORTS\n    GetCommandLineW\n"
COMMAND_LINE = "AB synthetic argument"
EXPECTED_RESULT = ord("A") + ord("B")
STARTUP_ADDRESS = 0x600000


def run_demo() -> tuple[int, int]:
    """Build and execute a fixture against explicit read-only guest data."""
    if not toolchain_available():
        raise RuntimeError("x64 MSVC cl.exe, link.exe and lib.exe must be on PATH")
    with tempfile.TemporaryDirectory(prefix="xpider-msvc-cmdline-") as directory:
        work = Path(directory)
        source, definition = work / "fixture.c", work / "kernelx.def"
        obj, library, executable = work / "fixture.obj", work / "kernelx.lib", work / "fixture.exe"
        source.write_text(SOURCE, encoding="ascii")
        definition.write_text(MODULE_DEFINITION, encoding="ascii")
        subprocess.run([
            "lib.exe", "/nologo", "/machine:x64", f"/def:{definition}", f"/out:{library}",
        ], cwd=work, check=True, capture_output=True, timeout=30)
        subprocess.run([
            "cl.exe", "/nologo", "/c", "/O2", "/GS-", "/Zl", f"/Fo{obj}", str(source),
        ], cwd=work, check=True, capture_output=True, timeout=30)
        subprocess.run([
            "link.exe", "/nologo", "/ENTRY:entry", "/SUBSYSTEM:CONSOLE", "/NODEFAULTLIB",
            "/FIXED", "/MACHINE:X64", f"/OUT:{executable}", str(obj), str(library),
        ], cwd=work, check=True, capture_output=True, timeout=30)
        image = parse_pe(executable.read_bytes())
        if not any(module.name.casefold() == "kernelx.dll" and any(
                symbol.name == "GetCommandLineW" for symbol in module.symbols)
                for module in image.imports()):
            raise RuntimeError("compiled fixture did not import kernelx.dll!GetCommandLineW")
        binding = CommandLineW()
        cpu = create_pe_cpu(image, kernelx_services(command_line=binding), return_from_entry=True,
                            ignore_exception_directory=True)
        startup = map_startup_data(cpu.memory, STARTUP_ADDRESS, command_line=COMMAND_LINE)
        binding.bind(startup, cpu.memory)
        steps = cpu.run(max_steps=100)
        return steps, cpu.regs["rax"]


def main() -> int:
    if not toolchain_available():
        print("Use an x64 Native Tools Command Prompt with MSVC cl.exe, link.exe and lib.exe on PATH.",
              file=sys.stderr)
        return 2
    steps, result = run_demo()
    print("MSVC-compiled command-line import fixture completed")
    print(f"Instructions: {steps}")
    print(f"First two UTF-16 code units sum: {result} (expected: {EXPECTED_RESULT})")
    return 0 if result == EXPECTED_RESULT else 1


if __name__ == "__main__":
    raise SystemExit(main())
