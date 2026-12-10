"""Compatibility wrapper for the progress report in xpider_emu.progress.

Run ``python scripts/progress.py`` or the installed ``xpider progress``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xpider_emu.progress import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
