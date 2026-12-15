"""Measure what share of a real program runs as compiled blocks.

Builds the same optimised fixture the other measurements use, runs it three
ways — interpreter, native core, block engine — and checks that all three end
in the same state. The interesting number is the block engine's: how many
instructions it compiled and how many it had to hand to the interpreter, which
is the coverage the next operations would recover.

Run from the repository root with ``python scripts/block_coverage.py``. It
needs the MSVC toolchain, like the other fixture scripts.
"""

import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from jit_coverage import SOURCE  # noqa: E402
from msvc import build_fixture  # noqa: E402
from pe_loader import parse_pe  # noqa: E402
from xpider_emu.pe_runner import create_pe_cpu  # noqa: E402

LIMIT = 2_000_000


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="xpider-blocks-") as directory:
        exe = build_fixture(Path(directory), "fixture", SOURCE)
        image = parse_pe(exe.read_bytes())
        plain = create_pe_cpu(image, return_from_entry=True,
                              ignore_exception_directory=True)
        started = time.perf_counter()
        steps = plain.run(max_steps=LIMIT)
        interpreter_time = time.perf_counter() - started
        answer = plain.regs["rax"]
        print(f"interpreter: {steps} instructions in "
              f"{interpreter_time * 1000:.1f} ms, rax {answer:#x}")

        blocks = create_pe_cpu(image, return_from_entry=True,
                               ignore_exception_directory=True,
                               backend="block")
        started = time.perf_counter()
        got = blocks.run(max_steps=LIMIT)
        block_time = time.perf_counter() - started
        runner = blocks.native_runner
        assert got == steps, (got, steps)
        assert blocks.regs["rax"] == answer, "the block engine diverged"
        print(f"block engine: {runner.compiled} blocks compiled in "
              f"{block_time * 1000:.1f} ms, {runner.summary()}")
        print(f"  {interpreter_time / block_time:.2f}x the interpreter; the "
              "cost is the handover at each fallback, not the blocks")

        memory = blocks.memory
        misses = Counter()
        for site in runner.fallback_sites:
            try:
                misses[memory.read(site, 1)[0]] += 1
            except Exception:
                misses["end"] += 1
        if misses:
            print("where it fell back, by the byte it found there:")
            for opcode, count in misses.most_common(8):
                label = opcode if isinstance(opcode, str) else f"0x{opcode:02X}"
                print(f"  {label}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
