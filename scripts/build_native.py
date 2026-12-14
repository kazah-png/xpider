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
VSWHERE = (Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
           / "Microsoft Visual Studio" / "Installer" / "vswhere.exe")


def vcvars() -> Path:
    result = subprocess.run(
        [str(VSWHERE), "-latest", "-products", "*", "-property", "installationPath"],
        capture_output=True, text=True, timeout=60)
    root = result.stdout.strip().splitlines()
    if not root:
        raise SystemExit("vswhere found no Visual Studio installation")
    script = Path(root[0]) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    if not script.is_file():
        raise SystemExit(f"missing {script}")
    return script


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
