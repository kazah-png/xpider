"""Measure how much of a real program the block decoder understands.

Builds the same optimised fixture the other measurements use, runs it in the
interpreter, and at every instruction boundary asks the decoder whether it
could start a block there. What it cannot take is the work still to do, and
the opcodes it stops on say which operations to add next.

Run from the repository root with ``python scripts/block_coverage.py``. It
needs the MSVC toolchain, like the other fixture scripts.
"""

import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from jit_coverage import SOURCE  # noqa: E402
from msvc import build_fixture  # noqa: E402
from pe_loader import parse_pe  # noqa: E402
from xpider_emu import blockcompiler  # noqa: E402
from xpider_emu.pe_runner import create_pe_cpu  # noqa: E402


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="xpider-blocks-") as directory:
        exe = build_fixture(Path(directory), "fixture", SOURCE)
        image = parse_pe(exe.read_bytes())
        cpu = create_pe_cpu(image, return_from_entry=True,
                            ignore_exception_directory=True)
        understood = 0
        steps = 0
        misses = Counter()
        while not cpu.halted and steps < 2_000_000:
            rip = cpu.rip
            decoded = blockcompiler.decode_block(cpu.memory, rip, limit=1)
            if decoded.operations:
                understood += 1
            else:
                try:
                    misses[cpu.memory.read(rip, 1)[0]] += 1
                except Exception:
                    misses["end"] += 1
            cpu.step()
            steps += 1
        share = 100.0 * understood / steps if steps else 0.0
        print(f"instructions: {steps}")
        print(f"the block decoder takes {understood} of them ({share:.1f}%)")
        if misses:
            print("where it stops, by the byte it finds there:")
            for opcode, count in misses.most_common(8):
                label = opcode if isinstance(opcode, str) else f"0x{opcode:02X}"
                print(f"  {label}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
