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
[docs/progress.md](docs/progress.md) (currently 11.7%, a weighted planning
estimate rather than a compatibility measure). Related matching-decompilation
work is indexed by [decomp.dev](https://decomp.dev/); that is a different
activity and has no Xbox Series X entry.

The estimated distance to a functional Xbox Series X emulator is tracked in
[docs/progress.md](docs/progress.md) (currently 11.7%, a weighted planning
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
