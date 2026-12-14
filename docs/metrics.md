# Published metrics

Every number here is produced by a script in this repository and can be
reproduced from a checkout. None of them is a compatibility percentage: no
commercial Xbox One or Xbox Series X title runs.

## How much of compiled code runs natively

`python scripts/jit_coverage.py` compiles a fixture with MSVC `-O2` and runs it
through all three engines. The fixture is a hash loop with two byte-buffer
loops, an array of structs, a helper call, a division by a volatile global, a
modulo and a four-way switch.

| Metric | Value |
| --- | --- |
| Instructions in the fixture | 78 779 |
| Interpreted by the block recompiler | 0 (0.0%) |
| Interpreted by the native core | 0 (0.0%) |

`python scripts/opcode_gap.py` reports the instructions a backend still hands
back, with their addresses and bytes, so the gap is measured rather than
guessed. Both fixtures report none: the integer one and a floating-point one,
which runs in 133 ms interpreted against 0.6 ms on the core.

`python scripts/gap_suite.py` widens the question to six programs of different
shape — byte loops, a dense 16-way switch, bit tricks with rotations, 64-bit
arithmetic, an insertion sort and a struct-returning helper — and reports the
same thing for each. All six currently run with zero interpreted instructions
in both engines. That is a statement about these six programs, not about real
software: they were written alongside the subset and are small enough to check
by hand.

## How fast

Same fixture, same machine, best of five runs:

| Backend | Time | Throughput |
| --- | ---: | ---: |
| interpreter | 500 ms | 0.16 M instructions/s |
| Python block recompiler | 90 ms | 0.87 M instructions/s |
| native core | 2.7 ms | 29.2 M instructions/s |

`python scripts/native_bench.py` reproduces the smaller loops the CI can run
without a compiler: about 0.25 M/s interpreted, 0.75 M/s recompiled and 60 M/s
natively on a counting loop, and similar ratios on an array sum. The numbers
describe one development machine; they are not a benchmark against other
emulators.

## How much is tested

| Metric | Value |
| --- | --- |
| Tests | 505 |
| Skipped | 41 (the ones that need the MSVC toolchain) |
| Differential suites | interpreter vs block recompiler vs native core |

`python -m unittest discover -s tests -t .` runs them. The three-way suites are
`tests/test_native.py` (every program runs on all three engines and must end
with identical registers, flags, vectors, memory, RIP and timestamp) and
`tests/test_native_runner.py` (the same for a real PE image through
`--backend native`, including a fallback instruction, a memory fault and a
divide error).

## Distance to an emulator

`python -m xpider_emu.progress` prints the weighted estimate: **23.0%**. The
weights, the per-subsystem completions and the rule that a subsystem only
counts as done when code and tests exist are in
[xpider_emu/progress.py](../xpider_emu/progress.py) and
[progress.md](progress.md).
