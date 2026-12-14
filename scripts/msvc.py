"""Run MSVC toolchain commands without a prepared environment.

The measurement scripts compile small C fixtures with ``cl.exe`` and
``link.exe``. Those live outside the default PATH, so each call goes through a
shell that first sources vcvars64. When ``cl.exe`` is already on PATH the
wrapper is skipped, which keeps the scripts usable from a developer prompt.
"""

import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_native import vcvars  # noqa: E402


def ready() -> bool:
    """True when cl.exe is reachable with the inherited environment."""
    return shutil.which("cl.exe") is not None


def command(command_line: str) -> str:
    """Prefix ``command_line`` with vcvars64 when the toolchain is not ready."""
    if ready():
        return command_line
    return f'call "{vcvars()}" >nul && {command_line}'


def run(args: list[str], cwd: Path, timeout: int = 120,
        attempts: int = 3) -> subprocess.CompletedProcess:
    """Run one toolchain command, returns the completed process.

    A busy host occasionally refuses to start the shell that wraps vcvars
    (``WinError 5``). That is a launcher flake, not a compiler error, so the
    command is retried before it is reported.
    """
    line = command(subprocess.list2cmdline(args))
    for attempt in range(attempts):
        try:
            return subprocess.run(line, cwd=cwd, shell=True, capture_output=True,
                                  text=True, timeout=timeout)
        except PermissionError:
            if attempt + 1 == attempts:
                raise
    raise AssertionError("unreachable")
