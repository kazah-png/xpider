"""Build the native core as a DLL with the MSVC toolchain.

Run from the repository root with ``python scripts/build_native.py``. It finds
vcvars64 through vswhere, compiles native/xpider_core.c into build/xpider_core.dll
and prints the path. Nothing else in the runtime depends on it yet.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "native" / "xpider_core.c"
EMITTER = ROOT / "native" / "xpider_emit.c"
OUTPUT = ROOT / "build"
sys.path.insert(0, str(ROOT))
from xpider_emu import toolchain  # noqa: E402


def main() -> int:
    """Compile the core and the emitter into one DLL; print its path."""
    OUTPUT.mkdir(exist_ok=True)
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


if __name__ == "__main__":
    raise SystemExit(main())
