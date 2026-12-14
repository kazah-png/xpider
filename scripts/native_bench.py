"""Compare the interpreter, the Python recompiler and the native core.

Run from the repository root with ``python scripts/build_native.py`` once and
then ``python scripts/native_bench.py``. The programs are emitted here, so the
numbers describe this machine's Python build and the three execution paths.
Without the DLL only the two Python paths are measured.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xpider_emu.cpu import CPU  # noqa: E402
from xpider_emu.jit import BlockJit  # noqa: E402
from xpider_emu.memory import Memory  # noqa: E402
from xpider_emu.native import load_core, load_library  # noqa: E402

CODE = 0x100
DATA = 0x2000
ITERATIONS = 2000
TRIALS = 5


def program(iterations):
    """mov ecx, iterations ; dec ecx ; jnz -4 ; hlt."""
    return (bytes([0xB9]) + iterations.to_bytes(4, "little")
            + bytes([0xFF, 0xC9, 0x75, 0xFC, 0xF4]))


def sum_program(iterations):
    """Sum an array of 64-bit words with an eight-byte stride."""
    return (bytes([0x48, 0xBE]) + DATA.to_bytes(8, "little")
            + bytes([0x31, 0xC0, 0xB9]) + iterations.to_bytes(4, "little")
            + bytes([0x48, 0x03, 0x06, 0x48, 0x83, 0xC6, 0x08,
                     0xFF, 0xC9, 0x75, 0xF5, 0xF4]))


def build(code=program(ITERATIONS), data=b"", jit=False):
    memory = Memory()
    memory.map(CODE, 0x100, "rwx", code)
    if data:
        memory.map(DATA, 0x10000, "rw", data)
    cpu = CPU(memory, rip=CODE)
    if jit:
        cpu.jit_runner = BlockJit(cpu)
    return cpu


def native_machine(code=program(ITERATIONS), data=b""):
    memory = Memory()
    memory.map(CODE, 0x100, "rwx", code)
    if data:
        memory.map(DATA, 0x10000, "rw", data)
    ranges = memory.mapped_ranges()
    low = min(start for start, _ in ranges)
    high = max(end for _, end in ranges)
    buffer = bytearray(high - low)
    for start, end in ranges:
        buffer[start - low:end - low] = memory.read(start, end - start)
    core = load_core(buffer, base=low)
    if core is None:
        return None
    for start, end in ranges:
        core.add_span(start, end, memory.permissions_at(start))
    core.set_rip(CODE)
    return core


def measure(jit, code, data=b"", check=None):
    best = None
    steps = 0
    for _ in range(TRIALS):
        cpu = build(code, data, jit)
        start = time.perf_counter()
        steps = cpu.run(1_000_000)
        elapsed = time.perf_counter() - start
        best = elapsed if best is None else min(best, elapsed)
        if check is not None:
            check(cpu.regs["rax"])
    return steps, best


def measure_native(code, data=b"", check=None):
    best = None
    steps = 0
    for _ in range(TRIALS):
        core = native_machine(code, data)
        start = time.perf_counter()
        steps = core.run(1_000_000)
        elapsed = time.perf_counter() - start
        best = elapsed if best is None else min(best, elapsed)
        if check is not None:
            check(core.regs()["rax"])
        core.close()
    return steps, best


def rate(steps, seconds):
    return f"{seconds * 1000:.1f} ms ({steps / seconds / 1e6:.2f} M instructions/s)"


def report(name, steps, plain, fast, native=None):
    print(f"{name}: {steps} instructions")
    print(f"  interpreter: {rate(steps, plain)}")
    print(f"  recompiler:  {rate(steps, fast)}  ({plain / fast:.2f}x)")
    if native is not None:
        print(f"  native core: {rate(steps, native)}  ({plain / native:.2f}x)")
    print()


def main():
    has_native = load_library() is not None
    steps, plain = measure(False, program(ITERATIONS))
    _, fast = measure(True, program(ITERATIONS))
    native = measure_native(program(ITERATIONS))[1] if has_native else None
    report("counting loop", steps, plain, fast, native)

    words = [index * 3 for index in range(ITERATIONS)]
    data = b"".join(word.to_bytes(8, "little") for word in words)
    expected = sum(words)
    code = sum_program(ITERATIONS)

    def check(value):
        assert value == expected, "array sum diverged"

    steps, plain = measure(False, code, data, check)
    _, fast = measure(True, code, data, check)
    native = measure_native(code, data, check)[1] if has_native else None
    report("array sum loop", steps, plain, fast, native)
    if not has_native:
        print("native core skipped: build it with scripts/build_native.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
