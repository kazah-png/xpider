# Xpider roadmap

Xpider is an experimental x86-64 and PE research runtime for controlled,
self-authored binaries. This roadmap describes research directions, not a
promise of Xbox One game compatibility or a delivery schedule.

## Current alpha baseline

The project can parse a constrained subset of AMD64 PE32+ images, map them
with explicit permissions, resolve only explicitly registered synthetic
services, and execute a deliberately limited x86-64 subset. The runtime has
bounded guest memory, execution and trace limits, terminal instruction faults,
an installable command-line package, and automated checks on Windows and
Linux.

Compatibility claims are limited to the small self-authored and synthetic
fixtures in this repository.

The estimated distance to a functional Xbox Series X emulator is tracked in
[docs/progress.md](docs/progress.md) (currently 25.0%, a weighted planning
estimate rather than a compatibility measure). Related matching-decompilation
work is indexed by [decomp.dev](https://decomp.dev/); that is a different
activity and has no Xbox Series X entry.

## Near-term reliability work

- Grow instruction support only when accompanied by byte-level tests, compiler
  fixtures where appropriate, and boundary/fault coverage.
- Improve PE validation, diagnostics, and relocatable-fixture support without
  accepting malformed or unbounded input.
- Keep synthetic host services deterministic, explicit, and isolated from host
  process state.
- Extend packaging, CI, and documentation so every published behavior can be
  reproduced from source.

## Next step in the execution engine

The three engines now run the same code. `scripts/gap_suite.py` compiles ten
programs of different shape and reports zero fallbacks in both the block
recompiler and the native core, with identical register, flag, vector and
memory state. `scripts/avx2_sweep.py` compiles one fixture per AVX2 intrinsic
and compares each engine with the binary Windows runs: 92 intrinsics, every one
identical except `RSQRTPS`, which the ISA leaves approximate and which this
runtime computes exactly on purpose. Both measurements run in CI, so a
regression is caught on the push rather than by hand.

That closes the "add the next opcode" phase for the exercised subset. The next
body of work is the one the design has been pointing at since the start:

- **Code generation.** The core decodes and executes instruction by instruction
  in C. The next step is a recompiler that decodes a basic block once and emits
  host machine code for it, starting with the integer register forms and a
  small register allocator, and falling back to the current interpreter for
  anything else. `scripts/native_bench.py` (about 40 M instructions/s today)
  is the yardstick, and the differential suites are the safety net.
- **A broader corpus.** The current fixtures were written alongside the subset.
  Compiling larger, independent programs and comparing them with the machine is
  how the next gap gets chosen instead of guessed.

## What this project is, and is not

Xpider **emulates the hardware**: it interprets and, from here on, compiles the
guest's instructions itself, with its own memory model, timers and synthetic
devices. It is deliberately *not* a compatibility layer of the kind used by XCL,
VIctory, larp or VODKA, which run a title's x86-64 code natively on Windows and
reimplement the console system libraries and shaders around it. That route is
shorter to a playable title, but it is a different project with a different
license and a different relationship to the hardware; this one stays an
emulator, keeps its MIT license, and does not accept code from GPL projects.
[docs/prior-art.md](prior-art.md) records that scene project by project, with
the licence each one actually carries today and the line this repository draws
between reading a fact and copying code. [docs/hardware.md](hardware.md) has
the published specification side by side with what of it is modelled here.

## Longer-term research areas

- More user-mode process and thread model work for controlled test binaries.
- Broader loader and ABI experiments that do not depend on console firmware,
  keys, or protected content.
- Carefully scoped graphics, audio, and input research prototypes with
  self-authored test applications.

These areas are large research problems. Their presence on this roadmap does
not imply support for commercial titles, a timeline, or a compatibility target.

## Boundaries

The project will not accept or distribute games, firmware, system dumps, keys,
certificates, protected media, or code intended to bypass DRM, authentication,
licensing, or platform security. See [CONTRIBUTING.md](CONTRIBUTING.md) and
[SECURITY.md](SECURITY.md) for reporting and contribution rules.
