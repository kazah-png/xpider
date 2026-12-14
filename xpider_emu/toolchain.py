"""Find and run the MSVC toolchain that builds the test fixtures.

Nothing in the runtime needs a compiler: every fixture in the repository is
compiled on demand by ``cl.exe`` and ``link.exe`` so the tests measure code a
real compiler produced. Those tools live outside the default PATH, so a
command is wrapped in a shell that first sources ``vcvars64.bat``. When the
toolchain is already on PATH the wrapper is skipped, which keeps the scripts
usable from a developer prompt.

Discovery is cached: probing vswhere costs a process launch and the tests ask
the same question once per test class.
"""

import functools
import os
import shutil
import subprocess
import sys
from pathlib import Path

VSWHERE = (Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
           / "Microsoft Visual Studio" / "Installer" / "vswhere.exe")


@functools.lru_cache(maxsize=1)
def vcvars() -> Path:
    """Path to the vcvars64 batch script of the newest Visual Studio."""
    result = subprocess.run(
        [str(VSWHERE), "-latest", "-products", "*", "-property",
         "installationPath"],
        capture_output=True, text=True, timeout=60)
    root = result.stdout.strip().splitlines()
    if not root:
        raise FileNotFoundError("vswhere found no Visual Studio installation")
    script = Path(root[0]) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    if not script.is_file():
        raise FileNotFoundError(f"missing {script}")
    return script


@functools.lru_cache(maxsize=1)
def on_path() -> bool:
    """True when the tools and their headers work without a wrapper.

    Having ``cl.exe`` on PATH is not enough: a runner that adds only the
    compiler directory to PATH leaves INCLUDE unset, and then every fixture
    that includes a header fails with C1034. Treat a missing INCLUDE as "wrap
    me in vcvars64".
    """
    if shutil.which("cl.exe") is None or shutil.which("link.exe") is None:
        return False
    return bool(os.environ.get("INCLUDE"))


@functools.lru_cache(maxsize=1)
def available() -> bool:
    """True when a fixture can be compiled on this host."""
    if sys.platform != "win32":
        return False
    if on_path():
        return True
    try:
        vcvars()
    except (FileNotFoundError, OSError):
        return False
    return True


def command(command_line: str) -> str:
    """Prefix ``command_line`` with vcvars64 when the tools are not on PATH."""
    if on_path():
        return command_line
    return f'call "{vcvars()}" >nul && {command_line}'


def run(args: list[str], cwd: Path, timeout: int = 120,
        attempts: int = 3) -> subprocess.CompletedProcess:
    """Run one toolchain command and return the completed process.

    A busy host occasionally refuses to start the shell that wraps vcvars
    (``WinError 5``). That is a launcher flake rather than a compiler error,
    so the command is retried before the failure is reported.
    """
    line = command(subprocess.list2cmdline([str(argument) for argument in args]))
    for attempt in range(attempts):
        try:
            return subprocess.run(line, cwd=cwd, shell=True, capture_output=True,
                                  text=True, timeout=timeout)
        except PermissionError:
            if attempt + 1 == attempts:
                raise
    raise AssertionError("unreachable")


def has_tool(name: str) -> bool:
    """True when a tool such as ``lib.exe`` can be found by the toolchain."""
    if not available():
        return False
    if shutil.which(name) is not None:
        return True
    result = run(["where", name], cwd=Path.cwd())
    return result.returncode == 0
