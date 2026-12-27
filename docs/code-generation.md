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
dec and not, in both 32-bit and 64-bit operand sizes. Both the native
decoder and blocks also run [BSWAP](https://www.intel.com/content/dam/support/us/en/documents/processors/pentium4/sb/25366621.pdf#page=114).
This reverses bytes in a register at its operand width without touching
flags, and the 32-bit form clears the upper half. The undefined 16-bit
form is not compiled. `xpider_emu/codegen.py`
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

### The inlined path, and what it cost

The first version called the accessor for every access and ran a memory-shaped
block at 57 M operations per second, which is the core's own speed: the call
and the byte-by-byte copy inside it ate the whole gain. Two changes fixed that.

**The core publishes a window.** `xpider_window` (start, end, host pointer,
permissions, valid) describes the data segment the last checked access used,
and `xpider_window_offset()` says where it lives inside the core's state, which
is all the block needs to know about that layout. A block starts an access by
checking the window: valid, address inside, width inside, permission present.
When all four hold it reads or writes the host bytes itself; otherwise it
branches to the accessor, which is still the only place a fault is reported.

**The flags leave the flags register once per run of accesses.** A load or a
store changes no flags, and the checks inside the fast path do, so the block
saves the guest's five flags to `r15` before a run of memory operations and
restores them at the end of it. That was worth more than the inlined access:
the same memory block went from 88 M to 249 M operations per second.

    emitted block, 513 register operations per run   980 M operations/s
    emitted block, 514 memory operations per run     281 M operations/s

Against the core's 44 to 61 M on the same machine, register work runs about
fifteen times faster and a memory-shaped block about five times faster.

The first version of this benchmark used 129-operation blocks and reported
344 M, which was wrong in a way worth keeping in mind: a Python call costs more
than a hundred emitted operations, so a small block measures the ctypes
boundary and not the code. The block has to be long enough for the call to
disappear into it. Both figures above come from blocks of about five hundred
operations, and `scripts/native_bench.py` builds them that way on purpose.

### Self-modifying code

A store into a segment that holds code never takes the inlined path: the
window check also asks for the execute right, and a store that would land there
goes through the accessor instead. That is where the core notices it
(`xpider_take_code_written`) and where the runtime hears about it: the block
cache is dropped, so the next block is decoded from the bytes that are really
there.

What this still does not do is stop a block in the middle when one of its own
stores rewrites the instructions it has not run yet. A guest that patches code
has to jump afterwards for the new bytes to take effect, which is the rule
compilers follow, so this costs nothing for real code and is documented as the
contract rather than hidden.

## The decoder: done, and measured

`xpider_emu/blockcompiler.py` turns guest bytes into block operations, so a
block can come from a real function instead of from a test. It decodes whole
instructions and stops at the first byte it cannot express, returning the
prefix it managed plus the offset of each instruction, which is what a driver
needs to advance the guest's RIP after a block retires part of itself.

The subset is the register forms of the arithmetic group, their immediate
forms, `mov` between registers and memory in both directions, `mov` of an
immediate, a store of one, `lea`, `inc`, `dec`, `not`, `test`, the three shifts
by a literal, `nop`, and RIP-relative operands resolved to absolute addresses
at decode time. Arithmetic whose source or destination is memory is refused
rather than guessed at: it would need a scratch register the block does not
have.

Two tests keep it honest. The first is a round trip: a program written by the
test assembler is decoded again and must come back as the same list of
operations, which compares two independent encoders against each other rather
than one against itself. The second decodes a program and compares the block's
effect with the core's, including a faulting access.

### How much of a real program it takes

`scripts/block_coverage.py` builds the same optimised fixture the other
measurements use and asks the decoder, at every instruction boundary, whether
it could start a block there:

    instructions: 78779
    the block decoder takes 58263 of them (74.0%)

The bytes it stops on are the work list, in decreasing order of what they
would buy: the short conditional and unconditional jumps (`74`, `75`, `EB`,
8.5% of the program), the two-byte `0F` family (`cmovcc`, `setcc`, `movzx`,
`imul`), and `6B`/`F7`, which are the rest of the multiply and divide group.
Branches come first because a block that cannot jump cannot hold a loop, and
everything else can be added under it.

RIP-relative operands were the first item on that list and cost ten lines: the
decoder turns `[rip + disp32]` into an absolute address as soon as the whole
instruction has been read, which is exact because a block is compiled for one
address. That alone moved the share from 70.8% to 74.0%.

## Branches, and the driver that follows them

A block can now end in a jump. The emitted terminator needs the flags, which it
has: a block keeps the guest's flags in the flags register in the guest's own
positions, so a `jcc` in emitted code means exactly what the guest's `jcc`
means. The only thing it lacked was somewhere to say where the guest goes next,
so a block takes a fourth argument, the address of the guest's instruction
pointer, and a terminator writes either the target or the fall-through there.
Both addresses are constants the decoder resolved, so the sequence is a
`movabs`, a `jcc` over it, the other `movabs`, and one store.

The decoder learned `jcc rel8`, `jcc rel32`, `jmp rel8` and `jmp rel32`, and it
stops a block at any of them: an operation after a branch would run after the
guest had already gone somewhere else, so `xpider_block_compile` refuses that
shape outright.

`xpider_emu/native_runner.py` grows a `BlockRunner`: the native runner's mirror,
write hook and fallback are reused, and only the unit of work changes. It
decodes at the guest's RIP, compiles once, runs, advances the timestamp by the
instructions retired and hands anything the decoder does not take to the
interpreter one step at a time — the same contract the native backend has with
its unsupported instructions. `create_pe_cpu(backend="block")` selects it.

### What it does to a real program

`scripts/block_coverage.py` builds the same optimised fixture as the other
measurements, runs it three ways and checks they agree:

    interpreter:  78779 instructions in 493.7 ms, rax 0xd3a6
    block engine: 17370 blocks, 67000 instructions compiled,
                  11779 interpreted (15.0%), rax 0xd3a6

85% of a real program's instructions now run as host code, with the same final
state. The 15% left is what the next operations would recover, and the script
prints it by opcode.

### And it is slower

    block engine: 2578.0 ms, 0.19x the interpreter

That is not a surprise and it is worth writing down rather than hiding: 17 370
blocks mean 17 370 crossings from Python into compiled code and back, and a
crossing costs more than the four instructions an average block contains. The
emitted code is fast; the boundary is not. Chaining is the fix, and it is now
the first item on the list for the obvious reason: until a block can end by
jumping straight into the next one, this engine cannot be faster than the
interpreter it competes with.

## Chaining: done, and the next bottleneck found

The engine was 5x slower than the interpreter because every block came back to
Python. It no longer does: the core keeps a dispatch table from guest address to
compiled block, and `xpider_run_blocks` looks the current address up, runs the
block and goes again with the address that block left behind. Python is only
reached when the guest arrives somewhere nothing has been compiled for, when a
block faults, when the instruction is outside the subset, or when the next
cached block is longer than the remaining instruction budget. In the last
case the interpreter runs only the remaining instructions, leaving the full
block cached for the next run.

    interpreter:  78779 instructions in 495.6 ms, rax 0xd3a6
    block engine: 25 blocks compiled in 1195.4 ms, 67000 instructions,
                  11779 interpreted (15.0%), rax 0xd3a6

Twenty-five blocks for the whole program, against seventeen thousand before:
the loop and the switch stay inside the core. The blocks also had to learn
where they sit (`xpider_block_set_span`), because a block that falls through
has to be followed without asking anyone, and the dispatch loop has to report
which block faulted and how far it got, so the caller can point the guest at
the instruction that caused it.

And the ceiling moved without being reached: 0.41x the interpreter, up from
0.19x. The remaining cost is the handover. There are 11 779 instructions the
decoder still refuses, and each one costs a full state sync — registers,
vectors and every mapped region compared and copied — which is more than the
interpreter spends on the instruction itself. So the next two items are now
clear and in this order:

1. A cheaper handover: only what changed, in the direction it changed. The
   sync is the whole cost of a fallback today.
2. The instructions that would remove fallbacks in the first place: `imul`, then
   `cmovcc`, `setcc` and `movzx`, which the measurement at 85% put at 5.7% and
   4.6% of a real program.

Neither is a guess: the fallback count is printed by the same script that
measures the coverage, so each of them can be checked against the same fixture.

## The handover, measured before it was fixed

The engine was 0.43x the interpreter and every guess about why would have been
a guess. A profiler on the runner answered it in one run:

    _sync_out        804.5 ms  in 10279 calls
    _sync_registers  381.7 ms  in 11780 calls
    _adopt           371.8 ms  in 10279 calls
    _fallback_step   282.0 ms  in 11779 calls

`_sync_out` compares every mapped guest region with the copy the core holds, so
the runner can push back what changed. Ten thousand calls, one of which found
anything: the program writes a byte into a megabyte stack, and every crossing
paid to look at all of it.

The fix is a counter. The core keeps the number of stores that have reached
guest memory, its own instructions raise it, and a block's inlined store path
raises it too — three instructions, a load, a `lea` and a store back, chosen
because they do not touch the flags the guest is carrying. A caller that
mirrors memory now asks the counter first:

    _sync_out        7.0 ms    in 10279 calls
    _sync_registers  68.9 ms
    _adopt           71.0 ms
    _fallback_step   163.4 ms

Two smaller things came out of the same profile. A block engine cannot reach
the vector file yet, so it pushes the interpreter's vectors into the core and
no longer copies the core's back on every crossing; and the mirror was being
rebuilt twice per fallback, so it is rebuilt once.

    interpreter:  78779 instructions in 548.0 ms, rax 0xd3a6
    block engine: 67000 instructions in 383.0 ms, rax 0xd3a6
                  1.38x the interpreter

For the first time the compiled path is faster than the interpreted one on a
real program. It is a modest factor and the shape of the remaining cost is
plain in the table above: 163 ms is the interpreter running the 15% the decoder
refuses, and about 140 ms more is the state sync around those runs. Removing
fallbacks removes both at once, which is why `imul` and the `0F` family are the
next slice and not an afterthought.

One thing worth writing down for whoever adds `imul`: the host sets the sign,
zero and parity flags from the product, while the core's `imul_product` leaves
them alone because the guest's architecture calls them undefined. The emitted
sequence has to keep them, the way the shift sequence keeps the overflow flag.

## Multiply, and the afternoon one build lied

`imul` in its three forms (register, register with an immediate, signed
immediate) is the decoder's newest instruction and the largest single item on
the fallback list: 5.7% of the fixture's instructions.

The interesting part is the flags. The host sets the sign, zero and parity
flags from the product; the guest's architecture calls them undefined and the
core leaves the ones it had. So the emitted sequence pushes the flags before
the multiply, multiplies, and then builds one image out of two: carry and
overflow from after, sign, zero and parity from before.

    fallbacks        11779 (15.0%)  ->  7271 (9.2%)
    block engine     1.38x          ->  2.2x the interpreter

Then an afternoon went missing, and the reason is worth recording because it
is a failure mode of the tooling rather than of the code. The differential
said the block engine had started disagreeing with the core by 98
instructions, and the fixture's answer was wrong. The emitted code looked
wrong: it multiplied the destination by the immediate instead of the source.
The C said otherwise. The library was **stale**: the build had not recompiled
the emitter, so the DLL was the one from before the fix, and the unit tests
passed anyway because every immediate test happened to use the same register as
source and destination.

Two things came out of it, and both are in the tree:

- the tests now include an immediate multiply whose source and destination
  differ, which is the case the old code got wrong;
- `scripts/build_native.py` deletes the object files first. A build that
  silently links yesterday's object is worse than a build that fails.

## Widening: the biggest single win so far

Before writing anything, a scan of the fixture's remaining fallbacks said where
the instructions were: `movsxd` 2 614 times, `movzx` of a byte 1 635 times, and
everything else in ones and twos. Between them, two thirds of what still fell
back. Both are the same shape — read something narrower than a register and
widen it — so both went in together.

    fallbacks        7271 (9.2%)  ->  5148 (6.5%)
    block engine     2.2x         ->  3.0x the interpreter

A widening has two things to get right, and the second one is easy to miss. The
inlined path has to read the *source* width, not the destination's, both for the
length of the access and for the window check that guards it. And a signed
widening into a 32-bit destination does not sign-extend to 64 bits: the guest
zeroes above the 32-bit result, so the emitted sequence has to truncate after it
widens, which is one `mov ecx, ecx`.

What is left on the fallback list is now a long tail: `mov r/m8, imm8` (512),
`sub` with a memory source (502), and the group-3 forms (`test` with an
immediate, `neg`, `mul`, `div`) at 1 999. Each of them is a small piece of a
different shape now, rather than three big ones.

## Divide and multiply, and two bugs worth naming

The last big group was the one-operand forms: `mul`, `imul`, `div` and `idiv`,
1 999 of the fixture's remaining fallbacks each for the middle two. They read
and write the accumulator pair, and their faults are their own (a zero divisor,
a quotient that does not fit), so guessing at them would have been the wrong
move — the core already implements them exactly.

So they were extracted instead of reimplemented. `run_group`'s multiply and
divide cases became `group3_wide(cpu, extension, value, width)`, which takes the
operand's value, and `run_group` now reads the operand and calls it. The block
calls the same function through `xpider_group3`, which also maps its negative
codes to the faults the decoder would report. One source of truth, and a
blocked instruction faults exactly where an interpreted one does.

    fallbacks        5148 (6.5%)  ->  1150 (1.5%)
    block engine     3.0x         ->  11x the interpreter

Two bugs came out of writing it, and both are the kind that a test catches and
reading does not:

- **Argument order.** The emitted code passed `(cpu, value, extension, width)`
  because that is the order the operands are *used* in, not the order the
  function is *declared* in. Every call went through with `extension` set to the
  operand, which made `div` with a zero divisor look like an unsupported
  instruction.
- **Flags the loop restored.** The block marked this operation as one of the
  memory group, so the caller saved the guest's flags around the run of
  accesses and put them back afterwards — which silently undid the carry and
  overflow flags that `mul` had just set. The instruction now saves and
  restores its own, because it is the only one in the block that produces flags
  as a side effect of a call.

What is left is 1 150 fallbacks out of 78 779, a long tail of byte-sized moves,
a `sub` with a memory source, and one instruction the decoder still refuses
inside a loop.

## The tail, and what it was worth

Two shapes were left with more than a handful of executions: `mov r/m8, imm8`
(512 of them) and the six arithmetic operations with a memory *source* (502).
Both were inside the hot loop, which is why they were worth more than their
share of the instruction count suggested:

    fallbacks        1150 (1.5%)  ->  136 (0.2%)
    block engine     11x          ->  71x the interpreter

Neither needed the scratch register the plan expected. The memory form reads the
value into a host register and operates there, which is exactly what the
inlined path already does for a load, so the operation became a variant of the
load with an arithmetic step at the end instead of a store. The byte store is
the same immediate store with a width bit in the address word, and the accessor
already knew how to write one byte.

What is left is 136 fallbacks out of 78 779, and the list has stopped being a
list of shapes: three operand-size prefixes, two `0F` forms, one spot where the
decoder stops and one where the block ends. The straight-line decoder now
covers everything this program executes in its loops.

## Padding, and the end of the tail

The 136 fallbacks left were worth more than their count: they cost more than
half the run, because they sat inside loops. A pass over the sites said what
they were, and five of the nine were the same thing: multi-byte nops
(`0F 1F /0`), which is how a compiler pads a loop to an alignment, sometimes
behind one or two operand-size prefixes.

    fallbacks        136  ->  3
    block engine     71x  ->  64 to 145x, which is the noise floor of a run
                             whose remaining cost is Python's, not the guest's

Three instructions out of 78 779 still fall back: one `cmp` of an immediate
against memory, which is the read-modify-write shape the block does not have,
and the `ret` that ends the program. Both are honest gaps rather than shapes
worth a slice of their own.

The number to remember is not the ratio. It is that the straight-line decoder
now covers a real optimised program *completely*, loops included, and what is
left is a boundary cost: 19 blocks, each entered once from Python, and three
instructions handed over. Further speed from here is not a question of more
instructions.

## An immediate compared with memory

The block decoder accepts the 32-bit and 64-bit `CMP [memory], immediate`
forms with an 8-bit or 32-bit signed immediate. It uses the checked read path
and never stores back to the guest: this is a read, not read-modify-write.
For RIP-relative addressing the base is the end of the entire instruction,
including the immediate. The synthetic PE tests cover both encodings and
compare taken and not-taken branches across the three engines.

A memory ALU instruction must not share the saved-flags group for plain loads
and stores. It saves incoming flags for the fault path, but must leave the
operation's new flags live on success. A regression test follows an addition
from memory with a load and checks that the result flags survive to block exit.

The earlier MSVC benchmark numbers above are historical; they were not
remeasured for this change.

## Return through the block table

An unprefixed near return (`C3`) ends the block. The emitted code reads
the full 64-bit return address through the checked guest stack accessor.
Only a successful read advances RSP by eight and publishes the loaded RIP
to the dispatcher; the instruction preserves flags. Prefixed, immediate
and far returns are outside this block subset.

When a read faults, the dispatcher hands the faulting instruction back to
the interpreter even if the block retired nothing. Tests cover a return to
an address above 4 GiB, and faulting stack reads with and without a preceding
instruction in the same block.

On the synthetic GCC 14.2 histogram fixture, both `-O2` and `-Os` go from
1,452 to 738 interpreted instructions. The guest still takes 11,745 and
11,678 steps respectively, with the same score and all 16 bins matching
the native Linux oracle. This is coverage of that fixture, not a speed
measurement.

## Adding directly to guest data

The block decoder accepts `ADD r/m32, imm8/imm32` and
`ADD r/m64, imm8/imm32` with a memory destination. The offset of a
RIP-relative operand is based on the end of the instruction, including the
immediate. The helper uses the checked guest read and write paths and only
publishes the new flags when the store succeeds. Writes into an executable
segment are left to the interpreter.

GCC 14.2's `-O2` build of the synthetic histogram uses this form at the
bin update, reducing the interpreted count from 738 to 25. The `-Os` build
still interprets 738 instructions: it uses the distinct `INC [memory]` form.
Both builds take the same number of guest steps as before and still match
the native Linux oracle.

## The other histogram update

The 32- and 64-bit `INC [memory]` and `DEC [memory]` forms (`FF /0`
and `FF /1`) now use the same checked data path as the immediate ADD.
The runtime publishes arithmetic flags after the store succeeds, keeping
the carry live from the preceding instruction in the block. The byte and
locked forms stay outside this subset.

The `-Os` build of the GCC 14.2 histogram now also interprets 25
instructions instead of 738. Both optimisations still take the same step
counts and match all 16 bins and the score from the Linux oracle. The
remaining fallbacks are outside the histogram update loop.

## The first vector blocks

Packed moves (MOVUPS, MOVAPS, MOVUPD and MOVAPD) now transfer both halves
of an XMM register inside a block. Register copies and checked 16-byte
loads/stores share one core helper, preserving the guest flags and the
upper YMM halves. Aligned memory forms use the interpreter's alignment rule;
a failed access leaves the register or memory intact. Executable writes
remain interpreted.

The block runner activates XMM synchronisation when the first vector block
enters the dispatch table. That keeps the scalar-only path unchanged and
allows compiled moves to see vector changes made by the interpreter at a
fallback. The upper YMM halves do not need to be mirrored for these legacy
operations. The native store path now counts 16-byte writes so the mirror
does not miss them.

GCC 14.2's synthetic histogram saves and restores ten XMM registers. Those
twenty interpreted instructions are now compiled: both `-O2` and `-Os`
go from 25 to 5 fallbacks. The steps and outputs match the previous runs;
no speed claim is made for this first vector subset.

## The first packed ALU operations

XORPS, XORPD, PXOR and AND/ANDN/OR in the PS, PD and SSE2 integer forms
stay in emitted blocks. The wrapping SSE2 add/subtract families
(PADDB/W/D/Q and PSUBB/W/D/Q) and equality masks (PCMPEQB/W/D) do too.
The eight signed/unsigned saturating byte and word adds and subtracts
(`PADDSB/W`, `PADDUSB/W`, `PSUBSB/W`, `PSUBUSB/W`) share the VEX
lane-combination routine while preserving the upper YMM half and flags
of the legacy form. ALU kinds 64..71 extend the mode without consuming
bit 4 (memory source); invalid kind gaps and malformed register/address
fields are rejected.
The four SSE2 extrema instructions (`PMINUB`, `PMAXUB`, `PMINSW`,
`PMAXSW`) also stay in emitted blocks. They select one original lane
from the two operands, using unsigned byte order or signed word order.
The legacy SSE2 `PAVGB` and `PAVGW` forms compute an unsigned byte or
word average with an extended sum and upward rounding. Their original
interpreter semantics also stay inside the Python JIT and native blocks.
The legacy SSE2 `PMULLW`, `PMULHUW` and `PMULHW` forms independently
multiply each pair of 16-bit lanes. They retain the low word, unsigned
high word or signed high word of the full product, respectively.
The grouped SSE2 `PMULUDQ`, `PMADDWD` and `PSADBW` forms also
stay in emitted blocks. They widen the even unsigned doublewords,
sum adjacent signed word products modulo 2^32, or sum eight unsigned
byte absolute differences per qword respectively. VEX PMADDWD shares
the same product-sum wrap rule rather than signed saturation.
The legacy SSE2 `PACKSSWB`, `PACKUSWB` and `PACKSSDW` forms narrow
two signed input vectors with signed or unsigned saturation of the
result. They use distinct pack operation IDs instead of extending
the old ALU mode through its memory flag. The core shares its narrowing
helper with VEX; negative inputs to unsigned packs now clamp to zero,
and the map-1 opcode 67 is VPACKUSWB, not a qword comparison.
The emitter reserves a 72-byte frame after six register pushes: its
stack is 16-byte aligned at each C call on either x86-64 ABI, including
helpers whose compiler uses aligned vector spills.
Eight legacy SSE2 variable-count shifts use the packed ALU register
or memory IR with kinds 72–79 (memory mode bit unchanged). The native
helper reads the whole source before updating the destination, takes
the unsigned low qword and clamps it before delegating to the existing
immediate lane-shift helper. Counts cannot wrap to an imm8. The whole
128-bit memory source must be readable; scalar flags and upper YMM
halves remain unchanged.

Eight legacy SSE2 `PUNPCKL/H` forms interleave byte, word,
dword and qword elements from matching halves of two XMM inputs.
Separate interleave operation IDs encode lane width and half selection;
the emitted helper uses the same lane routine as the VEX core, writing
into a temporary result so source and destination may alias. Like the
interpreter, both native paths check the full 16-byte source under the
relaxed alignment model, rather than promising native memory-fetch or
alignment-exception behavior.
The extended operation kinds keep the existing memory flag separate;
unsupported kinds remain invalid.
They share the core's vector arithmetic with the direct decoder; a memory
source is read as a checked 16-byte operand before any lane changes.
Adds and subtracts wrap independently at the 8-, 16-, 32- or 64-bit lane
width; equality produces an all-ones or zero mask at the 8-, 16- or 32-bit
width. No scalar flags or upper YMM halves change. XORPD is also recognised by the Python interpreter, so the
reference and compiled paths now agree on that legacy packed form.
The ANDN operation complements the old destination, not the source;
self-aliasing consequently clears all 128 bits. The direct native
decoder rejects unprefixed MMX forms rather than changing XMM state.
The memory access follows the existing relaxed alignment model for
packed ALU operations: it checks all 16 bytes, but does not model the
architectural alignment exception for these legacy opcodes. See the
[Intel instruction set reference](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
for hardware semantics.

The differential tests run each register and memory encoding, including
high XMM registers, wraparound, masks, self-aliasing and a faulting read.
The mixed-mode fixture uses a not-yet-emitted MOVLHPS to verify
that fallback still carries XMM state in both directions. Extended
operation kinds occupy bits 0–3 and 5 of the helper mode; bit 4
remains the separate source-memory flag. Rebuild the
core together with the Python decoder when changing this internal ABI. The integer GCC
histogram remains at five interpreted instructions; these tests exercise
additional vector work, not a new speed measurement.

The scalar-lane transfers use six dedicated operation IDs
(57–62): PINSRW register/memory, PEXTRW register-only and the
register-only PMOVMSKB, MOVMSKPS and MOVMSKPD. The insertion and
extraction retain the full imm8 in the IR, selecting its low three
bits; the three mask operations have no immediate and collect 16 byte,
4 dword or 2 qword sign bits, respectively.
The shared native helper takes a GPR index or a checked two-byte
address for insertion, and an XMM index for extraction or mask.
It preserves the other XMM bits and upper YMM state and writes the
zero-extended scalar result to the complete GPR. RIP-relative insertion
uses the address after the final imm8. These helper calls share the
flag-neutral path and the emitter rejects unrelated width, alignment,
address or control bits. All 256 controls and high registers are
tested against real SSE2, with no fallback in any supported transfer.
The unpack helper also serves UNPCKLPS/UNPCKHPS and
UNPCKLPD/UNPCKHPD with the existing dword/qword interleave modes.
These are bit transfers, not floating arithmetic: arbitrary NaN
payloads, signed zero, and all other source bits are preserved.
The same complete m128 check, relaxed packed alignment model,
flag preservation and upper YMM preservation apply. The actual
CPU oracle uses aligned memory for the legacy instructions.

Two additional dedicated operation IDs (63–64) cover SHUFPS and
SHUFPD register and memory forms. The packed mode retains the full
imm8 and a single qword/dword selection bit. Address flags remain
separate and the native helper receives a memory-source bit only
from the emitter. Both operations preserve old destination/source
bits until the full source read succeeds, preserve scalar flags
and leave the upper YMM half untouched. Invalid extra mode bits,
unrelated address flags and out-of-range register indices are
rejected. All controls, register aliases and m128 forms agree with
an actual SSE2 oracle; VEX shuffles use the corrected shared
selection logic but still follow the existing VEX execution path.

Three dedicated operation IDs (65–67) merge a qword from the
opposite register half, load a qword from memory or store a qword
to memory (MOVHLPS/MOVLHPS and MOVLPS/MOVHPS/MOVLPD/MOVHPD).
The sole mode bit selects the destination half for a register or
load, and source half for a store. Address flags are validated
separately. The complete eight-byte memory span is checked before
the selected half or memory is modified, and flags and upper YMM
halves remain untouched. Stores into executable segments leave the
emitted path before writing, so subsequent decoded bytes cannot
be stale; the Python JIT also ends a block on a half store.

The SSE3 duplicate moves use two new operation IDs (68–69) for
register and memory sources, with a strictly checked mode of 0
(even dwords), 1 (odd dwords), or 2 (low qword). The helper reads
a full m128 for the dword forms and only m64 for the qword form,
then replaces both XMM halves atomically. The dword forms reuse
the packed selection helper with fixed lane selectors. The emitter
preserves the scalar flags and the runner synchronizes XMM results;
upper YMM halves are untouched.

Six SSSE3 horizontal packed integer operations extend the existing
packed ALU kinds with 96–101 (PHADDW/D/SW and PHSUBW/D/SW in that
order), kind 102 covers PMADDUBSW (`66 0F 38 04`), and kind 103
covers PSHUFB (`66 0F 38 00`), and kinds 104–106 cover PABSB/W/D
(`66 0F 38 1C/1D/1E`). The decoder maps these eleven encodings to the
register/memory ALU IR; bit 4 remains the separate memory-source flag.
The shared native lane helper computes both original groups into a
local result before writing either half. Exact m128 spans, ignored
REX.W, flag preservation and untouched upper YMM halves follow the
legacy model. The same helper handles both VEX widths in the direct
core; VEX execution does not use this legacy IR. Register and memory
IR fields remain strictly checked, including reserved kinds beyond each supported range.
PMADDUBSW shares a qword helper with the direct VEX path, multiplying
unsigned first-operand bytes by signed second-operand bytes, summing
pairs and clamping only the final words. PSHUFB snapshots the entire
original data and mask lane before replacing the result; each byte
selects from all sixteen data bytes via its mask's low four bits, or
becomes zero when bit 7 is set. The same helper handles VPSHUFB
with VEX.vvvv as data and ModRM r/m as control, independently per lane.
PABSB/W/D ignore the original destination and use the shared native
magnitude helper on each source qword, preserving the unsigned magnitude
of the signed minimum. The direct VEX forms use the same helper and
reject the reserved vvvv field before reading their source.

Kinds 107–110 cover PSIGNB/W/D and PMULHRSW. The first legacy
SSE4.1 ALU group adds kinds 129–137 in opcode order
(`66 0F 38 38..40`), crossing to the next mode byte range without
reusing the reserved kind 128 or moving the separate bit-4 memory
flag. The helper validates the widened mode and exact kind range;
the emitter uses the same checked register or memory IR and preserves
flags. The native lane arithmetic is shared with the direct VEX
forms. This extends coverage, not register allocation.

Kinds 160–171 add all six signed and six unsigned packed widening
forms (PMOVSX/PMOVZX BW/BD/BQ/WD/WQ/DQ), with the separate bit-4
memory flag and the reserved 142–159 range unchanged. The native
helper derives the narrow source width from the kind and reads it
before replacing the full XMM result, including self-aliases. These
are legacy register/memory ALU records, not emitted VEX operations;
the Python JIT and direct native core also execute their 128/256-bit
VEX counterparts.

Legacy MOVNTDQA reuses the aligned XMM_LOAD memory IR record;
the bytecode decoder rejects register forms instead of emitting a move
record for them. The VEX forms are decoded by the Python JIT and direct
native core and retain the existing emitted-block fallback boundary.

Kind 175 adds legacy PHMINPOSUW, a flag-neutral full-XMM
source reduction with the checked register/memory ALU records.
It writes the minimum unsigned word and first matching position,
zeroes the rest of the XMM result, and leaves upper YMM unchanged.
The VEX.128 form has decoded Python JIT/direct native execution but
still crosses the emitted-block boundary.

Legacy PTEST uses separate register and memory IR operations (70/71),
rather than a kind in the flag-neutral packed ALU range. Its native
helper checks an aligned m128 or reads an XMM register, then replaces
only the modeled flags. The emitter exits the neutral-access flag
group before this call, saves the live host flags for the fault path,
and loads the new guest flags after a successful read; the next
conditional move, SETcc or Jcc sees the result, even if a flag-neutral
vector access intervenes. Neither XMM nor upper YMM state changes.

## What to build next

Coverage is no longer the problem: the fixture executes 99.8% of its
instructions in compiled code, and the two shapes that were left were worth
more than their count because they sat in the loop. What is left is the shape
of the generated code itself.

1. **Register allocation across a block.** Every operation still loads its
   operands from the register file and stores them back, so a value that stays
   in a register makes two memory round trips per instruction. This is the
   largest remaining cost and the one a real code generator spends its effort
   on.
2. **Vector arithmetic and wider operations.** Packed moves, logical masks and
   per-lane wrapping add/subtract and equality masks provide a first slice;
   the broader SIMD set and YMM operations are still left to the interpreter.
3. The remaining read-modify-write memory forms and branch boundaries, when
   something measured needs them.

## What this is not

This is emulation of the console CPU, not a compatibility layer. Guest code
never runs on the host CPU with its own memory model; the emitted code operates
on the emulator's state and its checked memory accessors.


The legacy packed precision conversions use neutral packed helper kinds
173 (CVTPD2PS) and 174 (CVTPS2PD), leaving 172 reserved. The former
reads sixteen bytes and clears the upper XMM qword after converting both
double lanes; the latter reads only eight bytes and widens two float
lanes. Both share the native precision routine and existing relaxed
memory alignment policy. Register aliases are safe and flags and YMM
upper state remain unchanged. The deliberate mixed-mode move fixture
now falls back on SQRTPS rather than CVTPD2PS.
