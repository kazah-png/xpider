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

`python scripts/gap_suite.py` widens the question to ten programs of
different shape — byte loops, a dense 16-way switch, bit tricks with
rotations, 64-bit arithmetic, an insertion sort, a struct-returning helper,
bit scans and counts, string copies with `REP`, 128-bit shifts and AVX2 — and
reports the same thing for each, plus whether the three engines end in the
same state:

| Program | Instructions | Recompiler fallbacks | Native fallbacks | State matches |
| --- | ---: | ---: | ---: | --- |
| bytes | 73 808 | 0 | 0 | yes |
| switches | 53 008 | 0 | 0 | yes |
| bits | 53 798 | 0 | 0 | yes |
| wide | 42 678 | 0 | 0 | yes |
| sorting | 38 188 | 0 | 0 | yes |
| structs | 28 888 | 0 | 0 | yes |
| bitops | 13 462 | 0 | 0 | yes |
| memops | 13 490 | 0 | 0 | yes |
| shifts128 | 120 014 | 0 | 0 | yes |
| avx2 | 2 020 | 0 | 0 | yes |

That is a statement about these ten programs, not about real software: they
were written alongside the subset and are small enough to check by hand. The
AVX2 row needed work in both engines. The block recompiler runs VEX code
without falling back because those instructions delegate to the interpreter's
own decoder; the C core implements the moves, arithmetic (including the
`SQRT`/`MIN`/`MAX` it had been missing), logic, integer lanes, shifts,
shuffles, conversions and `VEXTRACTF128` itself.

## How much of AVX2 runs, and whether it is right

`python scripts/avx2_sweep.py` compiles one small fixture per intrinsic with
`/arch:AVX2`, runs the binary on Windows for the expected result and runs the
same image in the interpreter, so a mismatch means the emulated semantics are
wrong rather than merely slow.

| Metric | Value |
| --- | --- |
| Intrinsics exercised | 92 |
| Identical to the real machine, interpreter | 91 (+1 documented approximation) |
| Identical to the real machine, native core | 91 (+1 documented approximation) |
| Different | 0 |
| Unsupported instruction | 0 |

`RCPPS` and `RSQRTPS` are approximations whose hardware result is not pinned
down by the ISA, so the runtime computes an exact `1/x` and `1/sqrt(x)` and
rounds once. Those two are reported separately and only have to run.

The same run also reports how much of each fixture the C core executes itself:
all 92 run entirely in the core, including the VSIB gathers.

The sweep runs both engines by default (name a backend to run only that one).
The first run found eight instructions the interpreter could not
execute (`VPMADDWD`, `VPCMPGTD`, `VPMULUDQ`, `VPADDSB`, `VPAVGB`,
`VCVTDQ2PS`, `VCVTPS2DQ`/`VCVTTPS2DQ` and `VPERMQ`), all of them ordinary
compiler output. With them in, the whole list matches the machine lane for
lane. The sweep is a sample, not a proof: it says nothing about the
instructions it does not list.

## How fast

`python scripts/native_bench.py` times two small loops — a counting loop and a
sum over an array — on all three engines, on this machine, best of five runs:

| Loop | Interpreter | Block recompiler | Native core |
| --- | ---: | ---: | ---: |
| counting (4 002 instructions) | 0.13 M/s | 0.50 M/s (3.7x) | 39.5 M/s (293x) |
| array sum (8 004 instructions) | 0.11 M/s | 0.54 M/s (4.9x) | 23.3 M/s (214x) |

`python scripts/jit_coverage.py` reports the same for one larger fixture:
78 779 instructions, zero interpreted in both the recompiler and the core.
| native core | 2.7 ms | 29.2 M instructions/s |

`python scripts/native_bench.py` reproduces the smaller loops the CI can run
without a compiler: about 0.25 M/s interpreted, 0.75 M/s recompiled and 60 M/s
natively on a counting loop, and similar ratios on an array sum. The numbers
describe one development machine; they are not a benchmark against other
emulators.

## How much is tested

This is a dated CI snapshot, not an automatically updated count. The
[26 December 2026 run](https://github.com/kazah-png/xpider/actions/runs/51983432448)
at the 50.08% weighted planning milestone, commit
[51fd849](https://github.com/kazah-png/xpider/commit/51fd8493bcb34d5df3612d570673b79ce71aa77e),
passed all four unit-test jobs and packaging.

| CI environment | Discovered | Passed | Skipped |
| --- | ---: | ---: | ---: |
| Ubuntu, Python 3.10 | 2,024 | 1,981 | 43 |
| Ubuntu, Python 3.13 | 2,024 | 1,981 | 43 |
| Windows, Python 3.10 | 2,024 | 1,990 | 34 |
| Windows, Python 3.13 | 2,024 | 1,990 | 34 |

The [Ubuntu 3.13](https://github.com/kazah-png/xpider/actions/runs/51983432448/job/160724959448)
and [Windows 3.13](https://github.com/kazah-png/xpider/actions/runs/51983432448/job/160724959355)
logs enumerate the same 2,024 distinct test IDs with disjoint skip sets.
Every test passed on at least one of the two systems for that exact
revision; no single platform passed every test. Skips reflect
platform/toolchain requirements, not a measured percentage of
commercial software compatibility. The earlier
[23 December snapshot](https://github.com/kazah-png/xpider/actions/runs/51339116083)
at [1ee7744](https://github.com/kazah-png/xpider/commit/1ee7744a73148a37b0f03ca5f809f07d0b1a5e38)
counted 1,023 tests, all passing somewhere across the two systems.

For a Markdown report from an individual
checkout, run `python -m scripts.run_tests` after building the native core.
This optional runner performs the same unittest discovery once, retains
verbose test IDs and tracebacks in the log, and appends the reported counts
to the file named by `GITHUB_STEP_SUMMARY` when that variable is set.
Failures, errors and unexpected successes still exit nonzero; an empty
discovery fails too. Passed counts are explicit success callbacks rather
than differences of totals, so subtest and fixture outcomes do not inflate
them. The current workflow still uses the original unittest command;
the reporting runner is ready to use in its unit-test step. Each report
describes one run, not combined platform coverage or the outcome of
hardware comparisons and packaging.

Run `python -m unittest discover -s tests -v` after building the native
core to obtain the counts for a current checkout. The differential suites
include `tests/test_native.py` (programs run on all three engines and
must end with identical registers, flags, vectors, memory, RIP and
timestamp) and `tests/test_native_runner.py` (including a real PE image,
a fallback instruction, a memory fault and a divide error).

Windows/MSVC fixtures compare emulation against binaries executed by
Windows. The toolchain helper finds MSVC through `vswhere` and sources
`vcvars64` for each command; a developer prompt is not required.
Linux/GNU fixtures provide separate instruction and compiler oracles.

On Linux x86-64, `python -m unittest tests.test_gcc_workload -v` checks an
independent height-field histogram compiled with GCC at `-O2` and `-Os`.
GNU ld's `i386pep` target links each guest as a freestanding PE. Only the
guest build excludes compiler-inserted CET instructions. The Python
interpreter, native core and block emitter must recover the same return value
and all 16 bins as a separate `-O0` Linux build executed on the host. This
checks another compiler's actual calls, branches and image data; it is not a
compatibility or speed benchmark. Run `python scripts/build_native.py` first
to include both accelerated engines.

## Distance to an emulator

`python -m xpider_emu.progress` prints the current weighted estimate. The
weights, the per-subsystem completions and the rule that a subsystem only
counts as done when code and tests exist are in
[xpider_emu/progress.py](../xpider_emu/progress.py) and
[progress.md](progress.md).
