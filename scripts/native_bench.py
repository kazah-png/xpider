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
from xpider_emu.native import (NativeCore, load_library,  # noqa: E402
                               load_core)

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
    library = load_library()
    if library is None:
        return None
    core = NativeCore(library)
    for start, end in memory.mapped_ranges():
        buffer = bytearray(memory.read(start, end - start))
        core.map_span(start, end, buffer, memory.permissions_at(start))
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


def report(name, steps, plain, fast, native=None, block=None):
    print(f"{name}: {steps} instructions")
    print(f"  interpreter: {rate(steps, plain)}")
    print(f"  recompiler:  {rate(steps, fast)}  ({plain / fast:.2f}x)")
    if native is not None:
        print(f"  native core: {rate(steps, native)}  ({plain / native:.2f}x)")
    if block is not None:
        print(f"  emitted:     {rate(*block)}  ({plain / block[1]:.2f}x)")
    print()

def block_program(repeat=256):
    """A block with no branches: the arithmetic a loop body would do."""
    from xpider_emu import codegen
    make = codegen.operation
    operations = [make(codegen.MOV_IMM, dst=1, immediate=ITERATIONS)]
    for _ in range(repeat):
        operations.append(make(codegen.ADD_REG, dst=0, src=1))
        operations.append(make(codegen.DEC, dst=1, width=32))
    return operations


def memory_block_program(repeat=256):
    """The same shape, but every step reaches memory through the core."""
    from xpider_emu import codegen
    make = codegen.operation
    operations = [make(codegen.MOV_IMM, dst=15, immediate=DATA),
                  make(codegen.MOV_IMM, dst=14, immediate=1)]
    for index in range(repeat):
        offset = (index % 8) * 8
        operations.append(codegen.load(0, base="r15", displacement=offset))
        operations.append(codegen.store(14, base="r15", displacement=offset))
    return operations


def measure_block(operations, runs=20000, data=b""):
    """Run one compiled block many times; returns retired operations and time."""
    from xpider_emu import codegen
    library = load_library()
    if library is None or not codegen.available(library):
        return None
    core = NativeCore(library)
    core.load_regs({name: 0 for name in codegen.REGISTERS})
    if data:
        assert core.map_span(DATA, DATA + len(data), bytearray(data), "rw")
    block = codegen.compile_block(operations, library)
    best = None
    for _ in range(TRIALS):
        start = time.perf_counter()
        for _ in range(runs):
            block.run(core)
        elapsed = time.perf_counter() - start
        best = elapsed if best is None else min(best, elapsed)
    block.close()
    core.close()
    return len(operations) * runs, best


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
    compiled = measure_block(block_program())
    if compiled is not None:
        print(f"emitted block, {compiled[0] // 20000} register operations per run")
        print(f"  compiled:    {rate(*compiled)}")
        touched = measure_block(memory_block_program(), runs=5000,
                                data=bytes(0x1000))
        print(f"emitted block, {touched[0] // 5000} memory operations per run")
        print(f"  compiled:    {rate(*touched)}")
        print()
    if not has_native:
        print("native core skipped: build it with scripts/build_native.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
