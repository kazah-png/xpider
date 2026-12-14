"""Compile a test PE that drives the synthetic GPU through a command ring.

Run with ``python -m examples.msvc_gpu_ring_demo`` in an environment where the
MSVC x64 tools are available. The fixture appends a CLEAR command to a ring in
its own data section, sets the write pointer, rings the doorbell and returns
how many commands the device ran. Neither the import library nor the executable
is stored in the project.
"""

from pathlib import Path
import sys
import tempfile

from examples.msvc_compiler_demo import compiler_available
from pe_loader import parse_pe
from xpider_emu import toolchain
from xpider_emu.gpu import GpuDevice
from xpider_emu.pe_runner import create_pe_cpu


SOURCE = """__declspec(dllimport) unsigned int CreateRing(unsigned long long address,
                                               unsigned int words);
__declspec(dllimport) unsigned int SetWritePointer(unsigned int handle,
                                                   unsigned int value);
__declspec(dllimport) unsigned int RingDoorbell(unsigned int handle);

static unsigned int commands[16];

unsigned int entry(void) {
    commands[0] = 1;                /* CMD_CLEAR */
    commands[1] = 0x0000C0FF;       /* colour */
    commands[2] = 3;                /* CMD_FENCE */
    commands[3] = 0x2A;             /* fence value */
    unsigned int handle = CreateRing((unsigned long long)commands, 16);
    if (handle == 0) return 0xDEAD;
    SetWritePointer(handle, 4);
    return RingDoorbell(handle);
}
"""
MODULE_DEFINITION = (
    "LIBRARY gpu.dll\nEXPORTS\n"
    "    CreateRing\n    SetWritePointer\n    RingDoorbell\n"
)


def toolchain_available() -> bool:
    """Require the Windows x64 compiler, linker and import-library tool."""
    return compiler_available() and toolchain.has_tool("lib.exe")


def run_demo():
    """Compile, link and emulate the fixture; return (steps, result, device)."""
    if not toolchain_available():
        raise RuntimeError("x64 MSVC cl.exe, link.exe and lib.exe must be on PATH")
    with tempfile.TemporaryDirectory(prefix="xpider-msvc-gpu-") as directory:
        work = Path(directory)
        source = work / "fixture.c"
        definition = work / "gpu.def"
        obj = work / "fixture.obj"
        library = work / "gpu.lib"
        executable = work / "fixture.exe"
        source.write_text(SOURCE, encoding="ascii")
        definition.write_text(MODULE_DEFINITION, encoding="ascii")
        for command in (
            ["lib.exe", "/nologo", "/machine:x64", f"/def:{definition}",
             f"/out:{library}"],
            ["cl.exe", "/nologo", "/c", "/O2", "/GS-", "/Zl", f"/Fo{obj}",
             str(source)],
            ["link.exe", "/nologo", "/ENTRY:entry", "/SUBSYSTEM:CONSOLE",
             "/NODEFAULTLIB", "/FIXED", "/MACHINE:X64",
             f"/OUT:{executable}", str(obj), str(library)],
        ):
            result = toolchain.run(command, cwd=work)
            if result.returncode != 0:
                raise RuntimeError(result.stdout + result.stderr)
        image = parse_pe(executable.read_bytes())
        cpu = create_pe_cpu(image, return_from_entry=True, gpu=True,
                            ignore_exception_directory=True)
        steps = cpu.run(max_steps=10_000)
        device = cpu.gpu
    return steps, cpu.regs["rax"], device


def main() -> int:
    if not toolchain_available():
        print("Use an x64 Native Tools Command Prompt with cl, link and lib.",
              file=sys.stderr)
        return 2
    steps, result, device = run_demo()
    print(f"steps: {steps}")
    print(f"commands the device ran: {result}")
    print(f"fence: {device.fence:#x}")
    print(f"pixel(0, 0): {device.pixel(0, 0):#010x}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
