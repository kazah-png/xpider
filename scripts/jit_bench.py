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
DATA = 0x2000
ITERATIONS = 2000
TRIALS = 5


def program(iterations):
    """mov ecx, iterations ; dec ecx ; jnz -4 ; hlt."""
    return (bytes([0xB9]) + iterations.to_bytes(4, "little")
            + bytes([0xFF, 0xC9, 0x75, 0xFC, 0xF4]))


def sum_program(iterations):
    """Sum an array of 64-bit words: mov rsi, DATA ; xor eax, eax ;
    add rax, [rsi] ; add rsi, 8 ; dec ecx ; jnz back ; hlt."""
    return (bytes([0x48, 0xBE]) + DATA.to_bytes(8, "little")
            + bytes([0x31, 0xC0, 0xB9]) + iterations.to_bytes(4, "little")
            + bytes([0x48, 0x03, 0x06, 0x48, 0x83, 0xC6, 0x08,
                     0xFF, 0xC9, 0x75, 0xF5, 0xF4]))


def build(jit, code=program(ITERATIONS), data=b""):
    memory = Memory()
    memory.map(CODE, 0x100, "rwx", code)
    if data:
        memory.map(DATA, 0x10000, "rw", data)
    cpu = CPU(memory, rip=CODE)
    if jit:
        cpu.jit_runner = BlockJit(cpu)
    return cpu


def measure(jit, code=program(ITERATIONS), data=b"", check=None):
    best = None
    for _ in range(TRIALS):
        cpu = build(jit, code, data)
        start = time.perf_counter()
        steps = cpu.run(1_000_000)
        elapsed = time.perf_counter() - start
        best = elapsed if best is None else min(best, elapsed)
        if check is not None:
            check(cpu)
    return steps, best


def report(name, steps, plain, fast):
    print(f"{name}: {steps} instructions")
    print(f"  interpreter: {plain * 1000:.1f} ms ({steps / plain / 1e6:.2f} M instructions/s)")
    print(f"  recompiler:  {fast * 1000:.1f} ms ({steps / fast / 1e6:.2f} M instructions/s)")
    print(f"  speedup: {plain / fast:.2f}x")


def main():
    steps, plain = measure(False)
    _, fast = measure(True)
    report("counting loop", steps, plain, fast)

    words = [index * 3 for index in range(ITERATIONS)]
    data = b"".join(word.to_bytes(8, "little") for word in words)
    expected = sum(words)

    def check(cpu):
        assert cpu.regs["rax"] == expected, "array sum diverged"

    steps, plain = measure(False, sum_program(ITERATIONS), data, check)
    _, fast = measure(True, sum_program(ITERATIONS), data, check)
    report("array sum loop", steps, plain, fast)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
