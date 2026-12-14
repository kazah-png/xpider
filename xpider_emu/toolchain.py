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


def build_fixture(work: Path, name: str, source_text: str,
                  extra_flags: tuple[str, ...] = (),
                  attempts: int = 3) -> Path:
    """Compile and link one no-CRT fixture, returning the executable path.

    The linker is called with the same flags everywhere a fixture is measured
    (``/FIXED:NO`` keeps a relocation so the image can load anywhere), and a
    launcher flake that leaves no compiler output is retried.
    """
    source = work / f"{name}.c"
    obj = work / f"{name}.obj"
    exe = work / f"{name}.exe"
    source.write_text(source_text, encoding="ascii")
    for attempt in range(attempts):
        compiled = run(["cl.exe", "/nologo", "/c", "/O2", "/GS-", "/Zl",
                        *extra_flags, f"/Fo{obj}", str(source)], cwd=work)
        if compiled.returncode != 0:
            if attempt + 1 < attempts and not compiled.stdout.strip():
                continue
            raise RuntimeError(f"compile failed for {name}:" + chr(10)
                               + compiled.stdout + compiled.stderr)
        linked = run(["link.exe", "/nologo", "/ENTRY:entry",
                      "/SUBSYSTEM:CONSOLE", "/NODEFAULTLIB", "/FIXED:NO",
                      "/DYNAMICBASE", "/OPT:NOREF", "/MACHINE:X64",
                      f"/OUT:{exe}", str(obj)], cwd=work)
        if linked.returncode == 0:
            return exe
        if attempt + 1 < attempts and not linked.stdout.strip():
            continue
        raise RuntimeError(f"link failed for {name}:" + chr(10)
                           + linked.stdout + linked.stderr)
    raise AssertionError("unreachable")


def run_binary(path: Path, cwd: Path | None = None, timeout: int = 10,
               attempts: int = 3) -> subprocess.CompletedProcess:
    """Execute a built fixture, retrying the launcher flake."""
    for attempt in range(attempts):
        try:
            return subprocess.run([str(path)], cwd=cwd, capture_output=True,
                                  timeout=timeout)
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
