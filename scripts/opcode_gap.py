"""Report which instructions fall outside the recompiled and native subsets.

Run from the repository root with ``python scripts/opcode_gap.py path\to.exe``
or without arguments to build the coverage fixture. Each backend runs the same
image, and every instruction it had to hand back is printed with its address
and the first bytes, so the next thing to implement is chosen from data
instead of a guess.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pe_loader import parse_pe  # noqa: E402
from xpider_emu.pe_runner import create_pe_cpu  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MAX_STEPS = 5_000_000


def build_fixture(directory: Path) -> Path:
    """Compile the coverage fixture with MSVC and return the executable."""
    from scripts.jit_coverage import SOURCE

    source = directory / "fixture.c"
    source.write_text(SOURCE, encoding="ascii")
    obj = directory / "fixture.obj"
    exe = directory / "fixture.exe"
    subprocess.run(["cl.exe", "/nologo", "/c", "/O2", "/GS-", "/Zl",
                    f"/Fo{obj}", str(source)],
                   cwd=directory, check=True, capture_output=True, timeout=120)
    subprocess.run(["link.exe", "/nologo", "/ENTRY:entry",
                    "/SUBSYSTEM:CONSOLE", "/NODEFAULTLIB", "/FIXED:NO",
                    "/DYNAMICBASE", "/OPT:NOREF", "/MACHINE:X64",
                    f"/OUT:{exe}", str(obj)],
                   cwd=directory, check=True, capture_output=True, timeout=120)
    return exe


def sites(runner) -> set:
    """Every address a backend handed back to the interpreter.

    Both runners keep ``fallback_sites``; ``rejected`` only holds the addresses
    no block could *start* with, which hides an instruction that merely ends a
    block early.
    """
    found = getattr(runner, "fallback_sites", None)
    if found is None:
        found = getattr(runner, "rejected", set())
    return set(found)


def report(image, steps):
    """Run each backend on the same image and print where it gave up."""
    for name, options in (("recompiler", {"jit": True}),
                          ("native", {"backend": "native"})):
        cpu = create_pe_cpu(image, return_from_entry=True,
                            ignore_exception_directory=True, **options)
        ran = cpu.run(max_steps=steps)
        runner = getattr(cpu, "jit_runner", None) or cpu.native_runner
        found = sites(runner)
        print(f"{name}: {ran} instructions, {len(found)} fallback sites")
        for address in sorted(found):
            raw = cpu.memory.read(address, 8, execute=True)
            print(f"  {address:#x}  {raw.hex()}")


def main(argv) -> int:
    if len(argv) > 1:
        image = parse_pe(Path(argv[1]).read_bytes())
        report(image, MAX_STEPS)
        return 0
    with tempfile.TemporaryDirectory(prefix="xpider-gap-") as directory:
        exe = build_fixture(Path(directory))
        image = parse_pe(exe.read_bytes())
        plain = create_pe_cpu(image, return_from_entry=True,
                              ignore_exception_directory=True)
        steps = plain.run(max_steps=MAX_STEPS)
        print(f"fixture: {steps} instructions, rax {plain.regs['rax']:#x}")
        report(image, MAX_STEPS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
