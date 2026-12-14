# Code generation: the plan for the next engine

Xpider executes guest code with three engines today: an interpreter, a block
recompiler that runs Python closures, and a segmented C core that decodes and
executes one instruction at a time. All three are *interpreters*: nothing is
compiled into host machine code. This note records the design for the step that
changes that, and the invariants any implementation must keep.

## Why, and why now

The core runs about 40 M instructions per second on the benchmark loops. A
console CPU issues billions per second, so the engine is two orders of magnitude
short of the hardware it models. Decoding is a large share of that cost, and it
is repeated every time an instruction executes.

The measured subset is also unusually well covered: `scripts/gap_suite.py`
reports zero fallbacks on ten program shapes and `scripts/avx2_sweep.py` reports
none on 92 AVX2 intrinsics, both against the real machine. That is the safety
net a code generator needs, and it is the reason the work can start now without
chasing opcodes first.

## The shape of the change

1. **Decode once per basic block.** A block ends at a branch, a call, a return,
   a fault or a self-modifying write. The decoded form is a small array of
   operations with resolved operands, which is what the interpreter does
   inline today.
2. **Emit host code for the operations that pay.** The guest is x86-64 and so
   is the host, but guest registers live in the core's state struct, so the
   emitted code loads the ones it needs into host registers, works there and
   writes them back, rather than aliasing guest and host registers.
3. **Keep the interpreter as the fallback.** Any operation the emitter does not
   cover, any fault, and any block that writes to its own bytes returns to the
   decoded path. Correctness never depends on the emitter being complete.

## Invariants the tests will enforce

- **Same final state.** Registers, flags, RIP, the direction flag, XMM/YMM and
  every mapped byte must match the interpreter exactly, step for step. The
  differential suites already compare all of that.
- **Same fault behaviour.** A faulting instruction must leave RIP on the
  instruction, report the same error type and advance the timestamp once.
- **Same step accounting.** A block still counts one step per instruction, so
  `run(max_steps)` and the nested step limits keep their meaning.
- **Self-modifying code stays correct.** A guest write that touches cached code
  invalidates the affected blocks; the write hook already exists.

## First slice: done

`native/xpider_emit.c` owns the two pieces that are risky to get wrong:
executable memory (`VirtualAlloc` on Windows, `mmap` elsewhere) and the calling
convention between the emulator and the code it runs. The emitted function
reads one register of the emulator's own file, adds an immediate and writes it
back, which exercises the allocation, the encoder, the argument register on
both platforms and the return path. `xpider_codegen_selfcheck()` runs it and
`codegen_available()` reports the result, so a platform that forbids executable
memory fails at startup rather than at the first compiled block. A test in
`tests/test_native.py` asserts it on every run.

## What to build next

A first slice that is small enough to review and still proves the plumbing:

1. An executable-memory allocator behind a platform check, with a clear
   refusal when the platform cannot provide it.
2. An encoder for a handful of operations on the state struct: register moves,
   add/sub/and/or/xor/cmp with immediates and registers, and shifts.
3. The block entry and exit: save the host flags, load the guest's, run, store
   them back, and return the number of instructions retired.
4. A benchmark in `scripts/native_bench.py` and a differential test that runs
   the same block through both engines.

Everything else — memory operands, vector operations, register allocation
across a block — follows in later slices, and the fallback keeps the engine
correct in the meantime.

## What this is not

This is emulation of the console CPU, not a compatibility layer. Guest code
never runs on the host CPU with its own memory model; the emitted code operates
on the emulator's state and its checked memory accessors. .NET
