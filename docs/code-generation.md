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

## The block emitter: done

`native/xpider_emit.c` compiles a list of operations over the guest register
file into host code. It owns the two pieces that are risky to get wrong:
executable memory (`VirtualAlloc` on Windows, `mmap` elsewhere) and the
calling convention between the emulator and the code it runs.

### The block contract

A block is a flat array of four-word operations, `(code, destination, source,
immediate)`. `xpider_block_compile` validates the whole list and refuses it if
any operation is outside the subset, so a rejected block returns to the
interpreter as a unit: there is never a half-compiled block to reason about.
The emitted function takes the core's register file and its flags word and
returns the number of operations it retired.

Both calling conventions are exercised: CI builds the core with MSVC on
Windows and with the system compiler on Linux, and the same differential runs
on both, so the Windows and the System V halves of the emitter are checked
against the same expectations rather than one being trusted.

The operations covered today are the register and immediate forms of add, sub,
and, or, xor and cmp, the moves, the three shifts by a literal count, and inc,
dec and not, in both 32-bit and 64-bit operand sizes. `xpider_emu/codegen.py`
is the Python face: it validates the list, caches one block per distinct list,
and refuses anything the emitter does not cover.

### What the tests taught the emitter

The differential runs one operation list twice, as guest instructions through
the core's own decoder and as a block, and compares registers and flags. It
found three things that the design alone did not:

- **A 32-bit store does not zero the upper half.** The guest rule that a 32-bit
  write zeroes the upper half is a rule about registers; `mov [memory], eax`
  writes four bytes and leaves the rest alone. The emitter now loads with the
  operand size, because a 32-bit load does zero-extend the host register, and
  always stores all eight bytes.
- **A shift leaves the overflow flag alone unless its count is one.** The host
  shift by any other count leaves some value in OF while the guest keeps the
  old one, so the emitter saves OF in a scratch register around the shift and
  merges it back with pushfq/popfq.
- **The carry, zero, sign and parity flags of a shift do agree** with the
  guest's model for every count, so only OF needs the save and restore.

`test_random_blocks_match_the_core` generates operation lists, register
contents and initial flags and compares the two engines; three thousand such
blocks agree, and the 200 that CI runs are a slice of the same generator.

### Cost

`scripts/native_bench.py` measures three engines on the same machine:

    counting loop    interpreter 0.24 M/s   recompiler 0.76 M/s   core 59 M/s
    emitted block    compiled 356 M ops/s

The block has no memory access and no branches, so that figure is the best
case: it measures what the emitter costs per operation, not what a real guest
loop would cost through it. It is 2.8 ns per operation against 17 ns for the
core's decode-and-run loop, which is the headroom that makes the next slices
worth writing.

## Memory operands: done

A block can now load and store guest memory. The address is
`base + index*scale + displacement`, the same form the guest uses, and it is
built with `lea` so that computing an address never disturbs the flags the
block is carrying.

The access itself is a call into the core's checked accessors
(`xpider_memory_read`, `xpider_memory_write`). That is deliberate: the block
does not reimplement the segment lookup, so a fault is reported exactly as the
interpreter reports it, with the same fault kind and the same address. When an
access fails the block stops at that operation, restores the guest's flags and
returns the number of operations it retired before it, so the driver sees the
same state the interpreter would have left.

### What the tests taught this slice

- **The stack has to stay aligned for the call, and the frame owns the
  arithmetic.** Six pushes and the saved flags come to fifty-six bytes, so the
  frame has to be a multiple of sixteen: with forty the callee ran with a
  misaligned stack, and the first accessor that used an aligned vector move
  took the process down.
- **The caller's flags belong in the frame, not at the top of the stack.** The
  block saves them once and restores them at the exit; keeping them in a frame
  slot instead of relying on the stack pointer being where the prologue left it
  removed a class of bug that only showed up under address-space randomisation.
- **A call clobbers the flags register.** The guest's five flags go to `r15`
  across an accessor call, and the branch that checks the result runs before
  they are restored — `test` would otherwise destroy them.
- **Self-modifying code is still out of reach.** The differential caught it as
  a divergence: a store that overwrites a following instruction changes what
  the guest executes, while a block is fixed once compiled. That is the
  invalidation work the design already calls for, and the random test now keeps
  its addressing inside the data region until it exists.

### Cost

    emitted block, 129 register operations per run   333 M operations/s
    emitted block, 130 memory operations per run      57 M operations/s

The second figure is the honest one for a guest that touches memory: a call per
access costs about what the core's decode-and-run loop costs, so code
generation only pays once the fast path is inlined (a segment check in the
block, with the call kept for the slow path). That is the next slice.

## What to build next

1. An inlined fast path for memory: check the cached segment in the block and
   only call the core when the access misses or faults.
2. Branches and chaining: a conditional jump ends a block, and the entry takes
   the guest's RIP so a chained block does not come back to Python.
3. Invalidation, so that a store into the guest's own code drops the blocks
   that cover those bytes.
4. Register allocation across a block, so a value that stays in a host register
   does not make a round trip through the register file.
5. Only then the vector operations.

## What this is not

This is emulation of the console CPU, not a compatibility layer. Guest code
never runs on the host CPU with its own memory model; the emitted code operates
on the emulator's state and its checked memory accessors.
