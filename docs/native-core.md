# Native execution core

Python is the right host for the tooling, the PE loader, the tests and the
device models, but it is the wrong place for the instruction loop: a
console-scale x86-64 core has to be compiled. The core is written in **C** (no
dependencies, builds with the MSVC toolchain the repository already uses, and
with clang/gcc elsewhere) and loaded from Python through `ctypes`.

## Status

| Stage | State | What it means |
| --- | --- | --- |
| 1. Skeleton | done | ABI, DLL build, `ctypes` loader, first differential test |
| 2. Subset parity | done | the same instruction set as the Python block recompiler, byte for byte |
| 3. Switch | done | `--backend native` runs the core with Python only for what it does not implement |
| 4. Native memory model | done | segmented guest memory with permission checks and a documented fault path |

A complete `-O2` MSVC program (78 779 instructions: two byte-buffer loops, an
array of structs, a helper call, integer division by a volatile global, a
modulo and a four-way switch) runs **entirely** in the core: zero fallbacks,
and the register, flag and timestamp state matches the interpreter exactly.
`scripts/jit_coverage.py` prints both coverage numbers and
`scripts/native_bench.py` the timings.

Measured on the development machine for that same program:

| Backend | Time | Throughput |
| --- | ---: | ---: |
| interpreter | 500 ms | 0.16 M instr/s |
| Python recompiler | 90 ms | 0.87 M instr/s |
| native core | 2.7 ms | 29.2 M instr/s |

The gap to the interpreter is roughly 220x on integer code; a real emulator
still needs register allocation, SIMD and everything the subset leaves out.

## Vector state

The core keeps the sixteen XMM registers as pairs of 64-bit halves, with
`xpider_set_xmm`/`xpider_get_xmm` and bulk `xpider_load_xmm`/`xpider_save_xmm`
for whole-register transfers. The first implemented instructions were data movement
— `MOVUPS`/`MOVUPD`, `MOVAPS`/`MOVAPD`, `MOVDQA`/`MOVDQU`, `MOVSS`/`MOVSD`
and `XORPS`/`XORPD` — because that is where a compiled function spends its
spills and its register zeroing. The scalar merges, the alignment faults and
the "memory source zeroes the upper lanes" rule are the interpreter's.

Lanewise integer vector operations are in as well: `PXOR`, `PAND`,
`PANDN`, `POR`, wrapping `PADDB/W/D/Q` and `PSUBB/W/D/Q`,
signed and unsigned saturating `PADDSB/W`, `PADDUSB/W`, `PSUBSB/W`, `PSUBUSB/W`,
`PCMPEQB/W/D`, `PMINUB/PMAXUB`, `PMINSW/PMAXSW`, `PAVGB/PAVGW`, `PMULLW/PMULHUW/PMULHW`, `PMULUDQ/PMADDWD/PSADBW`, `PSHUFD`, `MOVD`/`MOVQ` in both directions and `PMOVMSKB`. The latter now also runs in emitted blocks, alongside
`PINSRW` (GPR low word or checked two-byte memory) and `PEXTRW`
(register-only, zero-extended destination). Both word operations use
the three low bits of the imm8; RIP-relative insertion includes that
byte in the next instruction address. All preserve scalar flags and
upper YMM halves. Packed PS/PD sign reductions MOVMSKPS and MOVMSKPD
use the same helper with four dword or two qword sign bits; all three
masks zero-extend the entire scalar result. The four legacy PS/PD
low/high unpacks share the packed integer interleave helper, reading
the original source bits before writing the destination. They support
registers or a complete checked m128 in the relaxed alignment model,
with no floating-point arithmetic. Legacy SHUFPS/SHUFPD now share
the same source-selection helper as VSHUFPS/VSHUFPD; the old XMM
value is the first source, and the complete m128 is read before
writing. VEX double shuffles use one control bit per qword, including
bits 2–3 for the upper lane, and RIP-relative sources include the
imm8 in the next instruction address.
The legacy PS/PD half moves use checked eight-byte accesses or
opposite-half register copies; all preserve the untouched XMM half,
scalar flags and upper YMM bits. SSE3 MOVSLDUP/MOVSHDUP and MOVDDUP
duplicate selected source lanes in both the direct core and emitter,
with exact checked m128/m64 spans and no numeric conversion.
They are bit-exact and flag-free, and they are what a vectorised integer loop is made
of. Immediate `PSRLW/D/Q`, `PSRAW/D`, `PSLLW/D/Q` and
`PSRLDQ/PSLLDQ` also run directly and inside emitted blocks.
The register-only forms use all eight count bits: logical shifts zero
lanes at or beyond their width, signed right shifts extend the sign, and
byte shifts cross the 64-bit half boundary but zero the full XMM at 16
bytes or more. Legacy writes preserve the upper YMM half and all scalar
flags. A ten-instruction-family fixture tests every immediate on the
interpreter, both recompilers and native core; the Linux GNU assembler
also executes every case on an actual SSE2 CPU.

The VEX counterparts reuse that legal group-extension table,
instead of admitting an extra qword arithmetic shift or memory
source. Validate ModRM before reading source data, then read the
complete register and publish through the ordinary VEX upper-half
rules. The Python JIT decodes these same ten forms to direct
closures rather than the VEX byte-decoder delegate.

Floating-point arithmetic (`ADD`/`MUL`/`SUB`/`DIV`), the `COMI*` compares and
the conversions (`CVTPS2PD`, `CVTSD2SS`, `CVTSS2SD`, `CVTDQ2PS`, `CVTSI2SD`,
`CVTSI2SS`, `CVTTSD2SI`, `CVTTSS2SI`) are in, so a floating-point fixture now
runs with **no** interpreted instructions in either engine: 17 753
instructions, 133 ms interpreted against 0.6 ms on the core.

The bit-twiddling families are in as well: `BSF`/`BSR`, the `F3` forms
`POPCNT`, `TZCNT` and `LZCNT`, the four `BT` variants (register offset and
immediate, register and memory destinations, including the signed bit-string
index a memory operand addresses), `SHLD`/`SHRD` and the rotate family.

The string instructions are the last group that used to bounce back to Python
on every copy: `MOVS`, `STOS`, `LODS`, `SCAS` and `CMPS` in byte, word, dword
and qword widths, with `REP`, `REPE` and `REPNE`. The core executes exactly
one element per instruction and rewinds RIP while the count is non-zero, which
is what the interpreter does, so a step limit still bounds the work and the
machine state after every step is identical. The direction flag does not live
in the flag word the runtime syncs, so the runner hands it over with
`xpider_set_df` on every state load; `CLD`/`STD` stay with the interpreter.

The twelve legacy SQRT/MIN/MAX scalar and packed single/double
forms also run without falling back. All use the portable core's
existing floating-point operation helper and the legacy scalar,
packed and segment-aware operand paths. Whole-source validation,
old destination merge, YMM high-half retention and flags follow
the interpreter. The decoded Python JIT likewise uses its existing
numeric helpers rather than redecoding the instruction. A GNU
hardware differential fixture executes 7,680 register/memory cases
with the same authored bytes; a separate raw-bit fixture checks
NaNs, signs and infinities under the fixed model.

VEX is in as well. The core decodes the `C5` and `C4` prefixes, keeps the
128-bit upper half of every YMM register beside the XMM file, and executes:

- the vector moves (`VMOVUPS`/`VMOVAPS`/`VMOVDQU`/`VMOVDQA`, 128 and 256 bits,
  plus `VMOVD`/`VMOVQ` between an XMM register and a general-purpose one);
- the packed and scalar floating-point arithmetic, now including `SQRT`,
  `MIN` and `MAX` with the interpreter's NaN and signed-zero rules, which the
  core did not have before;
- the bitwise forms (`VANDPS/PD`/`VANDNPS/PD`/`VORPS/PD`/`VXORPS/PD` and
  `VPAND`/`VPANDN`/`VPOR`/`VPXOR`), the integer lanes
  (`VPADDD`/`VPADDQ`/`VPSUBD`/`VPSUBQ`), the shift-immediate group,
  `VSHUFPS`/`VSHUFPD`, `VPSHUFD`/`VPSHUFHW`/`VPSHUFLW` (all immediate
  values, with the selected word half and 128-bit lane kept independent),
  `VCVTSI2SS`/`VCVTTSS2SI`, `VPEXTRD`/`VPEXTRQ`, `VPINSRD`/`VPINSRQ`,
  `VEXTRACTF128`/`VEXTRACTI128`, the byte, word, dword and qword add, subtract
  and compare lanes, `VPSHUFB`, `VPABSB/W/D`, `VPACKSSWB/DW`,
  `VPACKUSWB/DW` and `VZEROUPPER`/`VZEROALL`.

A VEX.128 write clears the upper half, as the interpreter does. Every
instruction in the ten-program suite now runs in the core with no fallbacks,
including the AVX2 kernel, which started at 84 and is now 0.

`scripts/gap_suite.py` goes further: it compiles ten programs of different
shape (byte loops, a dense switch, bit tricks with rotations and popcount,
64-bit arithmetic, an insertion sort, a struct-returning helper, bit scans and
counts, string copies, 128-bit shifts and an AVX2 kernel) and reports where
each backend gives up. It also runs every program on the interpreter and
compares registers, flags, RIP, the direction flag and the contents of every
mapped region with the other two engines, so a coverage number cannot hide a
wrong answer. All ten run with zero fallbacks in both engines.

The core computes in host doubles and rounds once when it packs, which is what
the interpreter documents, and it reproduces the NaN canonicalization, the
indefinite value for invalid and out-of-range results and the sign rules for
division by zero.

Legacy SSSE3 horizontal packed additions and subtractions (six XMM
forms including saturated signed words) now run directly in the native
core and emitted blocks. The same integer helper handles the six VEX
forms independently per 128-bit lane at both vector widths, with the
existing VEX upper-half rules. GNU SSSE3 and AVX2 hardware oracles
compare lane results independently of the emulator. PMADDUBSW now
also runs directly and in emitted legacy blocks; its unsigned-by-signed
pair helper is shared with the existing VEX native implementation.
PSHUFB now uses a shared full-lane byte shuffle helper in the direct
core and emitted blocks. VPSHUFB's direct native operand order is
corrected to use the first source as data and the second as control.
The three legacy PABSB/W/D forms use the same unsigned-magnitude helper
as VPABSB/W/D, including signed-minimum lanes. Reserved VEX.vvvv
encodings now fail before a source operand is read. All six VEX horizontal
operations, VPMADDUBSW and VPABSB/W/D now use one direct native
structural path with a complete unaligned m128/m256 readable-span
check before any result is published. Both vector widths preserve
flags, support source aliases and obey upper-half rules.

VEX VHADD, VHSUB and VADDSUB PS/PD now share one direct native
path at 128 and 256 bits, including the previously missing horizontal
subtract forms. The memory operand is checked as one complete
unaligned readable span before the lane-pair arithmetic. Decoded Python
JIT and native execution use the same lane ordering, upper-half and
alias rules; emitted VEX blocks delegate. The finite arithmetic was
compared with 8,448 actual AVX register/memory executions, and the
existing deterministic NaN policy was tested separately.

The eight legacy SSE4.1 integer extrema and PMULLD use the same
native lane helper as their VEX counterparts. The direct VEX word
min/max forms no longer fall back. The register and memory forms
share one checked packed ALU path; a full source read occurs before
the XMM result is published, and legacy high YMM and flags remain
unchanged.

PHMINPOSUW and VPHMINPOSUW share one native unsigned minimum
and position reduction, with strict first-tie selection and complete
source snapshots. The legacy form runs in emitted blocks as a packed
ALU kind; the VEX.128 form runs in the direct native core with its
usual upper-half clearing and reserved-field validation. Neither
changes flags.

LDDQU loads a checked unaligned memory-only XMM operand through
the ordinary XMM helper, preserving the YMM upper half. Direct
native VLDDQU preflights the entire 16-/32-byte source before
reading any qword and publishing a VEX vector destination; the
Python JIT uses its corresponding ordinary vector load. Cache
behavior is outside this model, and the block emitter delegates
these forms. Legacy FS/GS falls back with the existing segment
semantics. No new CPUID feature flags are published.

MOVNTDQA uses the existing checked aligned XMM memory-load helper
in direct native and emitted legacy blocks. VMOVNTDQA in both VEX
widths checks the whole readable span before the existing aligned
vector fetch, so adjacent disjoint mappings are not mistaken for
a single operand. Both reject register sources; the VEX path also
checks reserved vvvv before data access. Cache behavior is not modeled.

All twelve legacy PMOVSX/PMOVZX forms and both VEX widths now
share one unsigned bit-level widening helper. Legacy m16/m32/m64 and
VEX m16/m32/m64/m128 sources read exactly the bytes required by the
destination lane count, including a complete m128 check where needed.
The old direct VPMOVSXBD implementation incorrectly read a whole
m128 for either width. Legacy flags and upper YMM halves are
preserved; VEX.128 clears the high half, and VEX.256 consumes the
successive low XMM lanes without restarting at its destination's
128-bit boundary. The reserved VEX.vvvv field is checked before any
data read.

Legacy PTEST has a separate checked native helper. It reads a full
aligned m128 or an XMM source, computes intersection and subset tests
across both qwords, and writes the modeled flags without modifying any
vector bits. The emitted block installs those flags immediately after
a successful helper call; on a failed access it retains the live
pre-instruction flags.

VPTEST, VTESTPS and VTESTPD now run directly in the native core, at
both vector lengths. They reduce independent qwords into two accumulated
bitwise tests (all bits or the lane sign mask), publish the five modeled
flags only after the full source read in a single readable mapping,
and never write either vector. The decoded Python block handler shares
the interpreter reduction; emitted blocks delegate these VEX forms.

The seven flag-neutral scalar BMI2 forms (SHLX/SARX/SHRX, PEXT/PDEP,
MULX and RORX) now execute directly in the native core, rather than
falling back through the byte decoder. W selects 32/64-bit GPRs, not
vector operands. MULX reuses the portable widened unsigned product,
publishing low then high after both reads (the high half wins if
destinations are identical). Shifts and bit selections use bounded
unsigned operations with no host BMI2 dependency. The Python JIT
uses decoded operand closures; emitted VEX blocks still fall back.
Exact source reads precede any register write and flags are retained.

## Contract

`native/xpider_core.h` is the ABI the Python runtime speaks:

- a CPU starts empty (`xpider_create_empty`) and the caller maps guest regions
  with `xpider_map_span(start, end, host, length, permissions)`. Each region
  keeps its own host buffer, so the image, the stack and the heap may sit
  anywhere in the 64-bit address space; nothing assumes they are contiguous.
- permissions are `XPIDER_PERM_READ`, `_WRITE`, `_EXEC`. An access outside a
  region, or without the needed right, stops the core and records the fault
  address, exactly where the interpreter would raise.
- `xpider_run` executes at most `max_steps` instructions and returns how many
  it **completed**. It stops on `HLT`, on the step limit, or on the first fault;
  `xpider_fault` then reports `none`, `fetch`, `read`, `write` or `unsupported`.
- an unsupported instruction leaves `rip` on the instruction itself, so the
  caller can execute it on the Python path and continue from there;
- registers, `rip`, the timestamp counter and the flag word are plain getters
  and setters, so the existing Python tests keep working unchanged.

## How it is used

`xpider_emu/native_runner.py` mirrors every mapped region into its own
bytearray and maps it into the core:

1. the guest's registers, flags, `rip` and timestamp are pushed in;
2. the core runs until `HLT`, the step limit or a fault;
3. changed regions are copied back into guest memory (a comparison per region,
   so untouched regions cost nothing) and the CPU state is adopted;
4. if the core stopped on a fault or an unsupported instruction, the
   instruction is handed back: `rip` and the timestamp are rewound and
   `CPU.step()` runs it, which either executes it or raises the interpreter's
   own `MemoryFault`.

Guest writes made by Python code (device services, imported callbacks, the
fallback path) are tracked with the memory write hook and pushed into the
mirror before the next segment.

## Staging history

1. **Skeleton**: `NOP`, `HLT`, `MOV` immediate, `INC`/`DEC`, the `0x83` group
   and `JMP`/`Jcc` rel8, built by `scripts/build_native.py`.
2. **Parity**: memory operands (base, index, scale, displacement and
   RIP-relative), byte forms, `PUSH`/`POP`, `CALL`/`RET`, `Jcc rel32`,
   `MOV r/m8, imm8`, the alignment no-ops that carry a `0x66` prefix, the
   `0x81` group,
   `IMUL`, shifts, `MOVZX`/`MOVSX`/`MOVSXD`, `SETcc`/`CMOVcc`, the
   accumulator-immediate forms that closed the last gap in compiled code, and
   the one-operand `MUL`/`IMUL`/`DIV`/`IDIV` forms, `XCHG`, `TEST` with an
   immediate and `CDQ`/`CQO`.
   `tests/test_native.py` runs every program through the interpreter, the
   Python recompiler and the core.
3. **Switch**: `create_pe_cpu(..., backend="native")` and
   `xpider run-pe --backend native`, with `tests/test_native_runner.py`
   covering a real PE image, a fallback instruction and a fault.
4. **Memory model**: one host buffer per region, permission checks in the core,
   and `Memory.permissions_at()` to describe them.

## Why C and not Rust

The repository already compiles C with MSVC for the differential fixtures, has
no external build dependency, and the C ABI is what `ctypes` speaks without
glue. Rust would be a better long-term language for safety; it is a smaller
step from here once the boundary is stable than it would be to start with a
contract nobody has tested.

## What is still missing

- Code generation is young: `native/xpider_emit.c` compiles register
  arithmetic and checked memory access into host code and calls
  `xpider_memory_read`/`xpider_memory_write` for every access, but a block
  cannot branch or reach the vector file yet, and a store into the guest's own
  code does not invalidate the blocks that cover it. An inlined segment check
  is the next step for speed.
- VEX covers what the suite and the intrinsic sweep exercise, not every
  form: every one of the 92 fixtures in the sweep now runs entirely in the
  core, VSIB gathers included, but that is a sample and not the whole ISA.
  There is no `x87`, no legacy MMX and no system instruction. Anything else
  falls back to Python, which is correct but slow.

- No hypervisor, no virtual memory and no interrupt delivery: the fault path
  models a permission check, not a page table walk.

Nothing in this plan claims Xbox compatibility: the core is another
implementation of the same documented, deliberately small subset.
