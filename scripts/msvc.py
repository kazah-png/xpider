"""Compatibility shim: the toolchain helpers live in ``xpider_emu.toolchain``.

The measurement scripts import them from here, which keeps the script and the
test suite on one implementation.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xpider_emu.toolchain import (available, build_fixture, command,  # noqa: E402,F401
                                  has_tool, on_path, run, run_binary, vcvars)

__all__ = ["available", "build_fixture", "command", "has_tool", "on_path",
           "run", "run_binary", "vcvars"]
