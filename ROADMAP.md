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
[docs/progress.md](docs/progress.md) (currently 23.7%, a weighted planning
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

`scripts/opcode_gap.py` runs an image through both backends and prints every
instruction they handed back, so the next addition is chosen from measurements.
The integer fixture now has none; a floating-point fixture has 60 sites, all
SIMD:

- `66 0F 6F` / `0F 11` / `41 0F 11` — 128-bit aligned and unaligned moves
- `0F 57` — XORPS, the usual way to zero a vector register
- `F2 0F 10`, `F3 0F 10`, `0F 5A`, `0F 5B`, `0F 59`, `F2 0F 59`, `F2 0F 58`
  — the scalar and packed float arithmetic the loop needs
- `66 0F 6E`, `66 0F 70`, `66 0F FE`, `66 0F 2F`, `F2 48 0F 2C`
  — moves between GPRs and vectors, shuffles, compares and conversions

That is the next body of work: XMM state in the core, a documented set of
SSE/SSE2 forms with the interpreter's exact results, and the same
interpreter-versus-recompiler-versus-core differential tests the integer
subset already has. Code generation (a real recompiler with register
allocation) stays the step after it.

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
