"""Build the native core as a DLL with the MSVC toolchain.

Run from the repository root with ``python scripts/build_native.py``. It finds
vcvars64 through vswhere, compiles native/xpider_core.c into build/xpider_core.dll
and prints the path. Nothing else in the runtime depends on it yet.
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "native" / "xpider_core.c"
OUTPUT = ROOT / "build"
sys.path.insert(0, str(ROOT))
from xpider_emu.toolchain import vcvars  # noqa: E402


def main() -> int:
    OUTPUT.mkdir(exist_ok=True)
    command = (f'call "{vcvars()}" >nul && cl /nologo /O2 /W3 /LD '
               f'/Fe:"{OUTPUT / "xpider_core.dll"}" '
               f'/Fo:"{OUTPUT}" "{SOURCE}"')
    result = subprocess.run(command, shell=True, capture_output=True,
                            text=True, timeout=300)
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr, file=sys.stderr)
        raise SystemExit("native build failed")
    print(OUTPUT / "xpider_core.dll")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
