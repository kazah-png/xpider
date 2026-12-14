"""Compare the interpreter with the block recompiler on integer loops.

Run from the repository root with ``python scripts/jit_bench.py``. The program
is emitted here, so the numbers depend only on this machine's Python build and
on the two execution paths, not on any guest file.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xpider_emu.cpu import CPU  # noqa: E402
from xpider_emu.jit import BlockJit  # noqa: E402
from xpider_emu.memory import Memory  # noqa: E402

CODE = 0x1000
ITERATIONS = 2000
TRIALS = 5


def program(iterations):
    """mov ecx, iterations ; dec ecx ; jnz -4 ; hlt."""
    return (bytes([0xB9]) + iterations.to_bytes(4, "little")
            + bytes([0xFF, 0xC9, 0x75, 0xFC, 0xF4]))


def build(jit):
    memory = Memory()
    memory.map(CODE, 0x100, "rwx", program(ITERATIONS))
    cpu = CPU(memory, rip=CODE)
    if jit:
        cpu.jit_runner = BlockJit(cpu)
    return cpu


def measure(jit):
    best = None
    for _ in range(TRIALS):
        cpu = build(jit)
        start = time.perf_counter()
        steps = cpu.run(1_000_000)
        elapsed = time.perf_counter() - start
        best = elapsed if best is None else min(best, elapsed)
        assert cpu.regs["rcx"] == 0
    return steps, best


def main():
    steps, plain = measure(False)
    _, fast = measure(True)
    print(f"instructions per run: {steps}")
    print(f"interpreter: {plain * 1000:.1f} ms ({steps / plain / 1e6:.2f} M instructions/s)")
    print(f"recompiler:  {fast * 1000:.1f} ms ({steps / fast / 1e6:.2f} M instructions/s)")
    print(f"speedup: {plain / fast:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
