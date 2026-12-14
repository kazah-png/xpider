# Native execution core (planned)

Python is the right host for the tooling, the PE loader, the tests and the
device models, but it is the wrong place for the instruction loop: a
console-scale x86-64 core needs to be compiled. The decision is to grow a
native core in **C** (no dependencies, builds with the MSVC toolchain the
repository already uses, and with clang/gcc on the CI runners), loaded from
Python through `ctypes`.

## Contract

`native/xpider_core.h` is the ABI the Python runtime will speak:

- the caller owns one flat guest memory buffer and hands it to
  `xpider_create`, so nothing in the core allocates guest memory;
- `xpider_run` executes at most `max_steps` instructions and returns how many
  it ran, or `-1` for an opcode the core does not implement, which asks the
  Python side to fall back to the interpreter;
- registers, `rip`, the timestamp counter and the flag word are plain getters
  and setters, so the existing Python tests keep working unchanged.

## Staging

1. **Skeleton** — done: the ABI header plus `xpider_core.c`, built by
   `scripts/build_native.py` into `build/xpider_core.dll`. It runs `NOP`, `HLT`,
   `MOV` from an immediate, `INC`/`DEC`, the `0x83` group and `JMP`/`Jcc`
   rel8, is loaded through `xpider_emu/native.py`, and
   `tests/test_native.py` requires the same steps, registers, flags and
   timestamp counter as the interpreter.
2. **Subset parity**: the core grows to the instruction set the Python block
   recompiler already covers, with the same differential tests
   (`tests/test_jit.py`) reused against the native core.
3. **Switch**: `create_pe_cpu(..., backend="native")` runs the core, keeps the
   Python services for imports, devices and faults, and falls back per block.
4. **Beyond Python**: memory protection, page tables and the fault path move to
   the core once it owns the loop, which is also where a real JIT would plug in.

## Why C and not Rust

The repository already compiles C with MSVC for the differential fixtures, has
no external build dependency, and the C ABI is what `ctypes` speaks without
glue. Rust would be a better long-term language for safety; it is a smaller
step from here once the boundary is stable than it would be to start with a
contract nobody has tested.

Nothing in this plan claims Xbox compatibility: the core is another
implementation of the same documented, deliberately small subset.
