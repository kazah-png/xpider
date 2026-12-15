"""Build the native core as a shared library.

Run from the repository root with ``python scripts/build_native.py``. On
Windows it finds vcvars64 through vswhere and produces build/xpider_core.dll;
elsewhere it asks the C compiler on the path for build/libxpider_core.so. It
prints the path it wrote, and the runtime finds it from there.
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "native" / "xpider_core.c"
EMITTER = ROOT / "native" / "xpider_emit.c"
OUTPUT = ROOT / "build"
sys.path.insert(0, str(ROOT))


def build_windows() -> int:
    """Compile both sources into build/xpider_core.dll with MSVC."""
    from xpider_emu import toolchain
    result = toolchain.run(
        ["cl", "/nologo", "/O2", "/W3", "/LD",
         f"/Fe:{OUTPUT / 'xpider_core.dll'}",
         f"/Fo:{OUTPUT}{chr(92)}",
         str(SOURCE), str(EMITTER)],
        cwd=ROOT, timeout=300)
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr, file=sys.stderr)
        raise SystemExit("native build failed")
    print(OUTPUT / "xpider_core.dll")
    return 0


def build_posix() -> int:
    """Compile both sources into build/libxpider_core.so with a system compiler."""
    target = OUTPUT / "libxpider_core.so"
    candidates = [os.environ.get("CC")] if os.environ.get("CC") else []
    candidates += ["cc", "gcc", "clang"]
    result = None
    compiler = None
    for candidate in candidates:
        try:
            result = subprocess.run(
                [candidate, "-O2", "-fPIC", "-shared", "-o", str(target),
                 str(SOURCE), str(EMITTER), "-lm"],
                cwd=ROOT, capture_output=True, text=True, timeout=300)
        except FileNotFoundError:
            continue
        compiler = candidate
        if result.returncode == 0:
            break
    if compiler is None:
        raise SystemExit("no C compiler found; set CC")
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr, file=sys.stderr)
        raise SystemExit(f"native build failed with {compiler}")
    print(target)
    return 0


def clear_objects() -> None:
    """Drop object files, so a changed source is never linked stale.

    One build kept a previous ``xpider_emit.obj`` and the library behaved like
    the code before the last edit, which cost an afternoon: the tests passed
    for a different reason and the measurement disagreed with them.
    """
    for stale in OUTPUT.glob("*.obj"):
        stale.unlink()


def main() -> int:
    """Compile the core and the emitter into one library; print its path."""
    OUTPUT.mkdir(exist_ok=True)
    clear_objects()
    return build_windows() if os.name == "nt" else build_posix()


if __name__ == "__main__":
    raise SystemExit(main())
