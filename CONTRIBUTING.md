# Contributing to Serio-X

Serio-X is an experimental x86-64 and PE research runtime for controlled,
self-authored test binaries. It is not a functional Xbox One game emulator.

All participants must follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Scope

Useful contributions improve the interpreter, PE validation, deterministic
synthetic services, tests, documentation, and reproducible developer tooling.

Do not submit or request:

- Xbox games, game executables, firmware, system dumps, keys, certificates, or
  encrypted/protected content;
- code intended to bypass DRM, authentication, licensing, or platform security;
- copyrighted binaries or assets that cannot be redistributed under a
  compatible license;
- compatibility claims not backed by a minimal, reproducible test.

## Development setup

Python 3.10 or later is required.

```powershell
python -m pip install .
serio-x demo
python -m unittest discover -s tests -v
```

On Windows with Microsoft x64 `cl.exe` and `link.exe` available, the suite
also builds controlled no-CRT fixtures and compares their native result with
the interpreter.

## Changes and tests

Keep each change focused. New behavior should include:

1. Tests using synthetic bytes, generated PE fixtures, or self-authored source.
2. Validation of fault, permission, and boundary behavior where applicable.
3. Documentation updates when user-visible behavior or limits change.
4. No new unbounded allocation, execution, trace, or parser work.

Please describe the command used to verify the change and any intentionally
unsupported behavior.

## Reporting ordinary bugs

Use the bug-report template and include a minimal reproducible example. Do not
attach proprietary executables or console content. For potential security
issues, follow [SECURITY.md](SECURITY.md).
