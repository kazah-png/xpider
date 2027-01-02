# Execution model

This page describes how the experimental interpreter models guest state and
where it deliberately differs from a physical x86-64 processor. It is a design
note for controlled, self-authored binaries; the code in `xpider_emu/cpu.py`
remains the authoritative list of decoded opcodes.

## Guest state

- Sixteen 64-bit general-purpose registers and RIP.
- XMM0–XMM15 stored as unsigned 128-bit integers. The SSE/SSE2 subset includes
  integer and bitwise operations, scalar single/double arithmetic and
  comparisons, and integer/float conversions. Those operations interpret the
  relevant lanes as IEEE-754 bits.
- Five status flags: CF, PF, ZF, SF and OF. AF is not modeled and is always
  reported as clear.
- DF is modeled separately because it only affects string instructions. It is
  not part of the `flags` mapping but is included in PUSHFQ/POPFQ.

### RFLAGS layout

| Flag | Bit | Notes |
| --- | --- | --- |
| CF | 0 | Modeled |
| PF | 2 | Low byte of the result |
| ZF | 6 | Modeled |
| SF | 7 | Modeled |
| DF | 10 | Modeled for string direction |
| OF | 11 | Modeled |
| Reserved | 1 | Always reads as one |

PUSHFQ emits the reserved bit and the modeled flags; every other bit, including
IF, reads as zero. POPFQ ignores bits outside the modeled set, so a later
PUSHFQ does not round-trip them. LAHF/SAHF cover the CF, PF, ZF and SF subset
that the instruction defines.

## Defined versus undefined behavior

Real processors leave some results and flags architecturally undefined. This
runtime always makes a deterministic choice and documents it:

- Status flags that an instruction leaves undefined keep their previous value.
  This applies to rotates with counts above one, DIV/IDIV, MUL/IMUL's PF/ZF/SF,
  BSF/BSR's destination on a zero source, BT/BTS/BTR/BTC except CF, and
  CMPXCHG8B/16B except ZF.
- A shift whose count reaches the operand size produces zero for SHL/SHR and a
  full sign fill for SAR, and preserves CF. The ISA leaves these results
  undefined.
- BSF/BSR with a zero source set ZF and leave the destination unchanged rather
  than claiming a particular hardware value.
- PMOVMSKB/MOVMSKPS/MOVMSKPD accept register sources only, matching the ISA.

These choices make tests reproducible across hosts. They are not a claim about
any specific processor's undefined behavior.

## Instruction prefixes

- Repeated and combined `66`/`F2`/`F3` and segment prefixes are accepted,
  matching compiler NOP padding such as `66 66 2E 0F 1F ...`.
- When more than one mandatory SSE prefix is present, the last one selects the
  instruction.
- `LOCK` is accepted without additional effect because execution is
  single-threaded; inter-thread atomicity is not modeled.
- `FS`/`GS` prefixes add their segment base to memory operands. Both bases are
  zero unless a caller installs them; the PE runner points `GS` at its
  synthetic TEB. The `DS`/`ES`/`SS`/`CS` prefixes are accepted and ignored in
  64-bit mode, as the architecture specifies.
- Address-size overrides (`67`) are rejected for ordinary address
  decoding. The explicit XLATB exception uses an unsigned AL byte
  index and 32-bit EBX addition with wrap/zero-extension before adding
  the optional synthetic FS/GS segment base. Otherwise XLATB uses
  RBX plus unsigned AL modulo 64 bits. It loads exactly one readable
  byte into AL, preserving upper RAX, RBX, vector and flag state,
  including DF. Operand-size and REX do not change these implicit
  registers; LOCK or repeat prefixes reject. Python JIT and direct
  native handle ordinary and address32 forms; FS/GS forms use the
  interpreter. No general address32 ModRM decoding is introduced.
- A lone `66` prefix selects the 16-bit operand size for the integer
  instructions, which is what compilers emit for `short`/`unsigned short`
  data and UTF-16 text loops. 16-bit register writes keep the upper 48 bits,
  unlike the zero-extending 32-bit form, and immediates follow the operand
  size except for the sign-extended `imm32` form under REX.W.
- The number of prefixes is bounded so decoding remains finite.

## Floating point

- Scalar and packed `ADD`, `SUB`, `MUL`, `DIV`, `SQRT`, `MIN` and `MAX` are
  available for single and double precision.
- All twelve legacy SQRT/MIN/MAX PS, PD, SS and SD forms are
  decoded directly by the Python JIT and portable native core as
  well as the interpreter. Reuse the fixed floating-point arithmetic
  rather than add separate rounding or NaN rules. SQRT ignores the
  old destination's numeric value; MIN/MAX retain source bits on
  equal values or NaNs. A scalar operation reads only m32/m64 or
  the low source lane and retains the other XMM bits; packed forms
  require the whole m128 (the existing relaxed alignment model).
  Every form retains the destination upper YMM half and integer flags.
  LOCK and conflicting 66 plus F2/F3 prefixes are rejected before
  destination publication. No new MXCSR/exception mode is implied.
  Compare masked numeric results with the
  [Intel SDM, Volume 1, Table 11-1](https://cdrdv2-public.intel.com/843827/253665-sdm-vol-1-dec-24.pdf#page=280).
- `COMISS`/`UCOMISS` and `COMISD`/`UCOMISD` set ZF, PF and CF; an unordered
  comparison sets all three.
- Conversions cover `CVTSI2SS/SD`, `CVTSS2SI`/`CVTSD2SI` (round to nearest
  even), `CVTTSS2SI`/`CVTTSD2SI` (truncate), `CVTSS2SD`/`CVTSD2SS`, and the
  packed `CVTDQ2PS`/`CVTPS2DQ`/`CVTTPS2DQ` forms.
- The five legacy packed forms `66/F3 0F 5B` (CVTPS2DQ and CVTTPS2DQ)
  and `F3/F2/66 0F E6` (CVTDQ2PD, CVTPD2DQ and CVTTPD2DQ) now execute
  directly through decoded Python and the portable native core, reusing
  the interpreter's fixed nearest-even or truncating numeric rules.
  CVTDQ2PD consumes the two low signed dwords (exact m64) and produces
  two doubles; the other forms consume a complete m128. Double-to-dword
  narrows to the two low dwords and clears XMM bits 64..127.
  NaN, infinity and out-of-range converted integers return 0x80000000.
  The upper YMM half, integer flags and non-destination registers are
  preserved. Complete permitted source spans are required before
  publication, using the existing relaxed alignment model. Reject
  LOCK, conflicting 66 plus F2/F3 and unsupported mandatory prefixes.
  No MXCSR state or floating exception behavior is added.
- Single precision is rounded once from the exact double intermediate, which is
  correctly rounded for these operations. The rounding mode is fixed; MXCSR
  exception flags, masks and denormal control are not modeled.
- NaNs follow the behavior verified against the host processor: arithmetic
  quietens and keeps the first NaN, MIN/MAX return the source operand
  unchanged, and invalid operations produce the indefinite QNaN. Precision
  conversions handle NaN payloads bitwise. x87 is absent.

## Memory access

- Each read or write must fit entirely inside one mapped region, even when two
  regions are adjacent. No access spans a region boundary.
- Section permissions from the PE image are enforced: headers are read-only,
  code sections are executable, and writable sections require explicit flags.
- Guest memory has per-region and total quotas; mapping is all-or-nothing.
- Only the explicitly aligned moves (MOVAPS/MOVAPD/MOVDQA and their VEX
  forms) and the full-width non-temporal loads/stores require aligned
  memory operands. Every
  other supported SSE/AVX memory form accepts unaligned operands,
  so compiler output that mixes vector loads with unaligned arithmetic runs
  unchanged.
- Instructions that are a locked read-modify-write in hardware—XCHG with
  memory, CMPXCHG, CMPXCHG8B/16B, XADD, BTS/BTR/BTC—check write permission even
  on a path that would not store a new value.

Legacy SSE2 packed register/memory-count PSRLW/D/Q, PSRAW/D and
PSLLW/D/Q use the entire unsigned low 64-bit count, ignoring the upper
64 bits. All 128 memory bits must be readable (the same relaxed-alignment
model as other packed ALU operations). Oversized counts zero logical
lanes or sign-fill arithmetic lanes, never masking or truncating the
count. Register aliases use the original count, scalar flags and upper
YMM halves are preserved, and all four execution engines support the
eight encodings. See the [Intel instruction-set reference](https://cdrdv2-public.intel.com/782156/325383-sdm-vol-2abcd.pdf).

Legacy immediate packed shifts are register-only: the ModRM extension
selects the operation and r/m selects the destination XMM register. All
256 count values are used without masking to the lane width. Logical
word/dword/qword shifts zero a lane for an oversized count, arithmetic
word/dword right shifts replicate the sign, and PSLLDQ/PSRLDQ move bytes
across the whole XMM (zero at 16 bytes or more). The direct native core,
Python JIT and block engine support these ten forms.

The VEX.66.0F 71..73 groups provide the same ten immediate shifts
at 128 and 256 bits. Unlike the two-operand legacy forms,
VEX.vvvv names the destination and VEX.B plus ModRM.r/m names
the source, which must be a register; the low ModRM.reg bits
select the operation. Reject memory forms and reserved extensions,
including 73 /4 (there is no VEX arithmetic-right qword immediate
shift), before any data access. VEX.W is ignored. Byte shifts
operate independently within each 128-bit lane, and all eight
immediate bits determine the saturating count. Nonaliased sources
and scalar flags are preserved; VEX.128 clears the destination's
upper half and VEX.256 writes both halves. The Python block JIT
compiles the decoded register operands and count once, sharing
the interpreter's semantic helper; the direct native core uses
the legacy legal-extension whitelist. The emitted block backend
still falls back on these VEX forms. See the [Intel SDM, Vol. 2B](https://cdrdv2-public.intel.com/782151/253667-sdm-vol-2b.pdf).

The eight uniform-count VEX forms VPSRLW/D/Q, VPSRAW/D and
VPSLLW/D/Q (VEX.66.0F D1/D2/D3, E1/E2, F1/F2/F3) instead use
ModRM.reg as the destination, VEX.vvvv as the data register and
ModRM.r/m as the count. Even when the data width is 256 bits,
the count is an XMM register or an entire m128 read (unaligned
allowed); only its low unsigned qword supplies the common count.
The upper count qword and high YMM half are ignored, not interpreted
as additional lane counts. VEX.W is ignored. Logical results zero
for oversized counts and arithmetic right shifts fill with the sign.
The source/count snapshots precede every aliased destination write;
a short memory source leaves both vector halves and flags unchanged.
The Python JIT compiles the decoded operands and calls the shared
semantic helper, and the direct native core uses the checked XMM
read and saturating lane shift. The emitted block backend still
falls back on the VEX forms. This follows the
[Intel SDM, Vol. 2B](https://www.intel.com/content/dam/www/public/us/en/documents/manuals/64-ia-32-architectures-software-developer-vol-2b-manual.pdf)
PSLL, PSRL and PSRA operand definitions.

The five AVX2 per-element variable shifts use VEX.66.0F38:
VPSRLVD/Q (45), VPSRAVD (46) and VPSLLVD/Q (47). W selects the
integer width (32 or 64 bits), except that 46 requires W=0:
arithmetic qword shifts require EVEX and are rejected before any
operand access. The count source is the entire XMM/m128 or YMM/m256
matching the data width, not the uniform-count XMM source above.
Each unsigned count saturates independently; aliased sources are
captured before writes, and faults leave both vector halves and flags
unchanged. The Python block JIT compiles the decoded operand and
calls the same semantic helper as the interpreter. Direct native
execution handles all five legal forms; emitted blocks still fall
back on VEX. See the [Intel SDM, Vol. 2C, variable bit shifts](https://cdrdv2-public.intel.com/774492/325383-sdm-vol-2abcd.pdf#page=2078).

The three legacy SSE2 packed shuffles use opcode 0F 70 with mandatory
prefixes 66 (PSHUFD), F3 (PSHUFHW) or F2 (PSHUFLW). Every immediate is
four two-bit selectors: PSHUFD permutes the four 32-bit elements,
PSHUFHW and PSHUFLW permute the selected four 16-bit words and copy
the other half from the source. Register aliases and complete
16-byte memory sources are supported by all four engines, including
the existing relaxed alignment rule for the synthetic core. RIP-relative
addresses use the end of the instruction including its immediate.
The operations preserve scalar flags and the destination's upper YMM
half. The block decoder only accepts these shuffle forms behind F2/F3;
unrelated repeat/scalar-prefixed instructions retain their previous
fallback behaviour. The direct and VEX native paths share the pure
128-bit permutation but retain their different upper-lane write rules.
See [Intel's optimization manual, §6.4.11](https://cdrdv2-public.intel.com/821612/248966-Optimization-Reference-Manual-V1-050.pdf#page=238).

Legacy SHUFPS (0F C6) and SHUFPD (66 0F C6) now run in all four
engines. SHUFPS selects two dwords from the old destination and two
from the source using successive pairs of control bits. SHUFPD selects
one qword from each using bits 0 and 1; the other bits are ignored.
These operations copy arbitrary bit patterns without FP arithmetic,
preserve flags and upper YMM halves, and read the complete register
or checked 16-byte memory source before changing the destination.
REX.W is ignored, F2/F3 forms are not accepted, and RIP-relative
addresses use the end of the instruction including the immediate.
The synthetic packed alignment model remains relaxed.
See the [Intel SDM, SHUFPD/SHUFPS instruction entries](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).

Legacy MOVLPS/MOVHPS and their 66-prefixed MOVLPD/MOVHPD
memory forms transfer exactly eight bytes, merging the selected
half on load or writing only that half on store. Unprefixed
0F 12/16 register forms are MOVHLPS/MOVLHPS, transferring the source's
opposite half; prefixed PD and store register forms are invalid.
All four engines use the existing bit transfer semantics, including
unaligned complete m64, REX-extended operands, ignored REX.W,
preserved scalar flags and upper YMM halves. A failed transfer leaves
the destination unchanged. The Python JIT ends a block on these
stores and the emitter rejects stores to executable memory before
writing, allowing the interpreter to invalidate decoded code.
See [Intel SDM, MOVLPS/MOVHPS/MOVLPD/MOVHPD/MOVHLPS/MOVLHPS](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).

The three legacy SSE3 duplicate moves are supported by all four engines:
MOVSLDUP (F3 0F 12) copies even dwords, MOVSHDUP (F3 0F 16)
copies odd dwords, and MOVDDUP (F2 0F 12) duplicates the low qword.
The single-precision forms read the entire 16-byte source; MOVDDUP
reads exactly eight bytes from memory. All are raw bit transfers,
preserve flags and upper YMM halves, ignore REX.W and retain the
runtime's relaxed packed memory alignment model. Invalid prefixed
stores remain rejected. These additions do not advertise SSE3 in CPUID.
See [Intel SDM, SSE3 duplicate moves](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).

Legacy SSSE3 horizontal packed integer operations PHADDW, PHADDD,
PHADDSW, PHSUBW, PHSUBD and PHSUBSW (`66 0F 38 01/02/03/05/06/07`)
now run in all four engines. Adjacent pairs from the original destination
occupy the low result half, and pairs from the original source occupy the
high half. Subtraction is even lane minus odd lane; unsaturated results
wrap to the lane width, and the SW forms clamp signed 16-bit results.
Register aliases read both original operands. Memory forms check the full
m128 span and retain the runtime's relaxed packed memory alignment model;
flags and upper YMM halves are untouched, and REX.W is ignored. Unprefixed
MMX forms remain unsupported; CPUID does not advertise SSSE3. See
[Intel SDM, SSSE3 horizontal addition/subtraction](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).

Legacy PMADDUBSW (`66 0F 38 04`) consumes unsigned bytes from the
original destination and signed bytes from the original source.
Adjacent products are added before signed-word saturation, so negative
and positive products can cancel without premature clamping. The same
operand roles apply to VPMADDUBSW in both vector widths: the VEX.vvvv
source supplies unsigned bytes and ModRM r/m supplies signed bytes.
All four engines agree with the Intel-defined operand roles. Legacy
register and memory forms now compile, keep flags and upper YMM halves,
and check the full m128 span under the relaxed alignment model.
See [Intel SDM, PMADDUBSW](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).

Legacy PSHUFB (`66 0F 38 00`) now runs in all four engines. The
original destination holds data and ModRM r/m supplies the control bytes:
for each of sixteen results, bit 7 of the control selects zero, and
otherwise the low four bits select a byte from the original full data
lane. Bits 4–6 have no effect. Register and memory aliases consume the
original operands; exact m128 spans, relaxed alignment, flags and upper
YMM preservation follow the legacy model. Direct native VPSHUFB now
uses the correct operands: VEX.vvvv supplies data and ModRM r/m supplies
controls. The 256-bit form treats the halves independently and the
128-bit VEX form clears the upper half. MMX remains unsupported.
See [Intel SDM, PSHUFB](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).

Legacy PABSB/W/D (`66 0F 38 1C/1D/1E`) now compile as well.
The source is the complete ModRM r/m operand, not the old destination.
Each signed byte, word or dword becomes its unsigned magnitude in the
same lane width, including the minimum signed value (whose bit pattern
does not change). Legacy register and memory forms preserve flags and
upper YMM halves and retain the existing relaxed alignment model.
VPABSB/W/D share the operation at both VEX widths, with the upper
half cleared for VEX.128. The unused encoded VEX.vvvv must be all ones;
other values are rejected before attempting a memory read.
See [Intel SDM, PABSB/W/D](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).

Legacy PSIGNB/W/D (`66 0F 38 08/09/0A`) and PMULHRSW
(`66 0F 38 0B`) now run in all four engines. PSIGN uses each source
lane's sign to negate, zero or retain the corresponding original
destination lane; negation wraps to the lane width. PMULHRSW forms
signed word products, rounds by taking floor((product + 16384) /
32768) and retains the low 16 bits, including 0x8000 for two
signed-minimum operands. The direct VEX native form previously
saturated this unique positive overflow and now shares the same
non-saturating calculation. VEX.vvvv supplies the first operand
and r/m the second; 128-bit VEX clears the upper half. Legacy forms
check the entire m128 source under the existing relaxed alignment
model, retain flags and upper halves and ignore REX.W. MMX and
hardware alignment exceptions remain outside this subset.
See [Intel SDM, PSIGNB/W/D and PMULHRSW](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).

Legacy SSE4.1 `66 0F 38 38..40` (PMINSB/SD/UW/UD,
PMAXSB/SD/UW/UD and PMULLD) now runs directly in the Python JIT,
native interpreter and emitted blocks as well as the Python interpreter.
Each extremum selects the original signed byte/dword or unsigned
word/dword lane; PMULLD retains the low 32 bits of each product,
including signed-minimum and wrap cases. Both operands are read before
the result is written. Memory forms consume a complete m128 under
the existing relaxed alignment model; legacy flags and high YMM halves
are unchanged and REX.W is ignored. The native VEX forms share the
same arithmetic, including newly direct VPMINUW and VPMAXUW in both
widths, with the usual upper-half clearing for 128-bit VEX. See
[Intel SDM, packed integer MIN/MAX and PMULLD](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).
All fifty remaining binary integer lane-table VEX forms at 128 and
256 bits now also use the shared interpreter and direct decoded Python
JIT path: word low/high and rounded products, low dword products,
signed/unsigned widening products, paired signed word multiply-add,
signed/unsigned extrema, signed-or-zero lane projection, and qword
equality/greater-than. The native high signed word product extracts
bits from the unsigned representation of the exact signed product;
all forms require the complete readable memory operand before publishing.
The upper YMM half clears at 128 bits, and modeled flags are unchanged.
The emitted engine delegates these VEX operations, rather than claiming
independent native emission.
Legacy PMULDQ, PCMPEQQ and PACKUSDW (SSE4.1), and PCMPGTQ
(SSE4.2), join those compiled forms at 66 0F 38 28/29/2B/37.
PMULDQ multiplies the signed low dword of each qword into a full
signed 64-bit product; the intervening dwords do not contribute.
PCMPEQQ/PCMPGTQ produce all-one or zero qword masks, with PCMPGTQ
using signed order. PACKUSDW narrows the signed dwords from the prior
destination followed by the source to unsigned saturated words.
The native VEX forms share these rules; VPMULDQ and VPCMPGTQ
now execute directly in 128/256-bit widths, and VPACKUSDW packs each
128-bit lane independently. Qword comparisons use equality or unsigned
comparison after flipping the sign bit, avoiding signed 64-bit
saturation-limit arithmetic. Each legacy form checks the full m128
source, preserves flags and the upper YMM half and ignores REX.W.
VEX checks the full encoded width, ignores W and clears the high half
for 128-bit results. See [Intel SDM, PMULDQ, PCMPEQQ, PCMPGTQ and PACKUSDW](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).
The twelve legacy PMOVSX/PMOVZX BW/BD/BQ/WD/WQ/DQ encodings
(66 0F 38 20..25 and 30..35) compile in all three non-interpreter
paths. Only the low source elements needed to fill the destination
are sign- or zero-extended; exact m16/m32/m64 reads are checked
before writing XMM, preserving flags and the legacy upper YMM half.
Both VEX widths use the same lane semantics with an XMM source or
exact m16/m32/m64/m128 memory span. VEX.vvvv must be encoded as all
ones, W is ignored, and VEX.128 clears the upper YMM half while
VEX.256 fills it from subsequent low-source lanes. These VEX
forms execute directly in the native core and Python JIT. See
[Intel SDM, PMOVSX and PMOVZX](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).
PHMINPOSUW (`66 0F 38 41 /r`) and its VEX.128 counterpart
reduce all eight unsigned source words, choosing the lowest lane index
when minima tie. The result occupies the lowest word and bits 16–18;
the other XMM bits are zero. Legacy execution preserves the high YMM
half while VEX clears it. Both preserve flags and require a complete
m128 source (the existing relaxed data-alignment policy applies).
VEX.L must be zero and encoded VEX.vvvv must be all ones; W is ignored.
See [Intel SDM, PHMINPOSUW](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).

SSE4.1 DPPS/DPPD (`66 0F 3A 40/41 /r ib`) and their
VEX.128 forms share the value-level dot-product implementation;
VDPPS also supports VEX.256. VDPPD with L=1 is reserved. The
upper immediate bits independently select four single-precision
or two double-precision products (disabled products are +0).
Each product is rounded before adding adjacent pairs; DPPS then
adds the two pair sums. The low immediate bits independently
broadcast the **same** final sum to selected destination lanes,
with +0 in the others. DPPD ignores bits 2–3 and 6–7; VDPPS.256
uses the same immediate for both independent 128-bit halves.
Legacy writes preserve the upper YMM half; VEX.128 zeros it.
All forms read complete operands even with a zero mask, snapshot
aliased registers and compute RIP-relative addresses after imm8.
Memory uses the existing relaxed synthetic vector alignment rule.
The previous VDPPS implementation incorrectly treated output mask
bits as product selectors for a partial sum and did not broadcast
the result; that behavior is removed. Finite operations use the
existing nearest-even value-level arithmetic with gradual underflow;
selected NaNs follow the existing deterministic first-NaN/quieting
policy, not a promise of hardware-dependent horizontal NaN payload
selection. MXCSR rounding modes, status and exceptions remain
outside this subset. Integer flags are unchanged.
[Public instruction reference](https://www.intel.com/content/dam/www/public/us/en/documents/manuals/64-ia-32-architectures-software-developer-vol-2a-manual.pdf).

The six legacy SSE4.1 blend forms now execute directly in all four
execution selections. BLENDPS/BLENDPD/PBLENDW
(`66 0F 3A 0C/0D/0E /r ib`) use the low four, two or eight
immediate bits, respectively, to select complete 32-, 64- or 16-bit
lanes from r/m rather than the old destination. PBLENDVB/BLENDVPS/BLENDVPD
(`66 0F 38 10/14/15 /r`) instead select 8-, 32- or 64-bit lanes
by their corresponding sign bit in the original XMM0. Both operands
and the implicit mask are snapshotted before writing, including XMM0
as source or destination. No floating-point transformation or flag
change occurs, and the upper YMM half is preserved. The complete
readable m128 span is checked even when every lane selects the old
destination (existing relaxed synthetic packed-arithmetic alignment);
RIP-relative immediate forms use the address after imm8. The Python
JIT and native block emitter decode the operands and control once,
and the emitted helper shares the direct native semantics.
See [Intel SDM, BLENDPS/PD, PBLENDW, PBLENDVB and BLENDVPS/PD](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).

Legacy XMM PALIGNR (`66 0F 3A 0F /r ib`) also executes directly
in all four selections. It takes sixteen bytes from the concatenation
of the complete r/m source followed by the old destination, starting
at the unsigned immediate byte offset, with zeros beyond the
32-byte concatenation. Counts of 32 or higher therefore produce zero,
but still require the complete readable memory operand (relaxed
synthetic alignment). Legacy execution leaves the upper YMM half
and flags intact; register aliases read the original operands.
RIP-relative memory addresses include the immediate byte. The emitted
helper shares its lane implementation with the direct native VEX
forms, which retain their separate 128-bit lane and upper-half rules.
The unprefixed MMX encoding is not part of this implementation.
See [Intel SDM, PALIGNR](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).

Legacy MPSADBW (`66 0F 3A 42 /r ib`) and VMPSADBW
(`VEX.128/256.66.0F3A.WIG 42 /r ib`) calculate eight unsigned
four-byte absolute-difference sums in each independent 128-bit lane.
The control selects a fixed four-byte block in r/m (bits 1:0) and
the starting position of the sliding first operand (bit 2); VEX.256
uses bits 5:3 for the high lane. Higher unused control bits are ignored.
The sums are eight packed words per lane, with no flags changed.
Legacy preserves upper YMM; VEX.128 clears it and VEX.256 replaces it.
All forms read the complete source before writing a possibly aliased
destination. Memory is one exact readable m128/m256 span, using the
existing relaxed synthetic packed-arithmetic alignment and RIP after
imm8. Python JIT decodes the immediate and operands once; the direct
native core implements all three forms, while emitted blocks delegate.
See [Intel SDM, MPSADBW](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).


LDDQU (`F2 0F F0 /r`) and VLDDQU (VEX.128/256.F2.0F.WIG F0)
load exactly 16 or 32 bytes from an unaligned memory operand.
The legacy form preserves YMM upper bits; VEX.128 clears them and
VEX.256 writes the full vector. GPRs and flags are unchanged.
Require a single complete readable guest span, with no reads of
adjacent cache-line bytes. Register-source encodings, a nonreserved
VEX.vvvv field, and legacy LOCK or combined operand-size prefixes are
rejected. Legacy FS/GS uses the interpreter's existing segment
address semantics; ordinary forms decode in the interpreter, JIT
and direct core. Block execution delegates unsupported emitted forms.
Cache effects, hardware alignment-check traps and CPUID feature
advertising are unchanged. See the [Intel SDM, LDDQU](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).

MOVNTDQA (`66 0F 38 2A /r`) and VMOVNTDQA (VEX.128/256)
are memory-only aligned vector loads. They require a complete
readable 16- or 32-byte span aligned to its width, and do not
read or publish any neighboring bytes. No register-source form
is accepted; the encoded VEX.vvvv must be all ones and W is ignored.
Legacy preserves upper YMM, VEX.128 clears it and VEX.256 replaces
both halves. Flags are unchanged; the synthetic memory system
does not model the non-temporal cache hint or memory types.
See [Intel SDM, MOVNTDQA](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).

MOVNTPS/MOVNTPD/MOVNTDQ and VMOVNTPS/VMOVNTPD/VMOVNTDQ
use memory-only destinations, with 16-byte legacy/VEX.128 and 32-byte
VEX.256 alignment and a complete writable span. The legacy 0F 2B,
66 0F 2B and 66 0F E7 encodings match VEX map 1 counterparts; VEX
encoded vvvv must be all ones and W is ignored. Register destinations
are rejected rather than being treated as an ordinary SIMD register
move. No vector or flag changes; neighbor bytes and memory on failed
preflight are preserved. Legacy stores run in decoded JIT, direct
native core and emitted code; VEX stores use decoded JIT and direct
native execution with the existing block-engine delegation.
No cache policy or weakly ordered memory behavior is modeled.

MASKMOVDQU (`66 0F F7 /r`) and VMASKMOVDQU (VEX.128.66.0F.WIG
F7 /r) select individual bytes using the high bit of the register mask.
Both ModRM operands are registers, the destination is implicit RDI,
and legacy FS/GS overrides use the existing interpreter address path.
The VEX form rejects L=1 and nonreserved vvvv. Active byte spans are
checked independently before any write, even across adjacent mappings;
no destination read or unselected access occurs. A zero mask is a
synthetic no-op even at unmapped addresses; an overflowing selected
byte faults rather than wrapping. The Intel reference permits some
address faults on hardware even when all mask bits are zero, so the
synthetic policy is not a hardware fault-equivalence claim.
Both vector registers (including YMM upper halves), RDI and flags
remain unchanged. Decoded Python JIT and direct native core implement
the unprefixed address path; the emitted block engine delegates the
byte-mask operation. A write-only span is supported by the interpreter,
Python JIT and direct native core; the existing hybrid memory mirror
still needs readable or executable backing for its initial copy.
See the [Intel SDM, MASKMOVDQU and MOVNT*](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).

The four SSE4.2 packed string fragment forms PCMPESTRM/I and
PCMPISTRM/I (`66 0F 3A 60/61/62/63 /r ib`) and their
VEX.128.66.0F3A counterparts use two complete 128-bit operands.
The explicit-length pair takes the saturated magnitude of signed
EAX/EDX (REX.W or VEX.W selects RAX/RDX); the implicit-length pair
ends each fragment at the first zero byte/word or its full width.
The low two control bits select unsigned/signed byte/word elements.
Bits 3:2 select equal-any, inclusive ranges with whole valid pairs,
equal-each (two invalid elements compare true), or equal-ordered
(truncated partial matches at the right fragment boundary).
Bits 5:4 select polarity including masked negation of the valid
second-operand positions. Bit 6 selects least/greatest matching
index in ECX (element count when there are no matches), or a compact
bit mask/expanded element mask in XMM0. Bit 7 is ignored. The index
write zero-extends to RCX and does not change XMM0/YMM0. Legacy mask
writes retain upper YMM0; VEX mask writes clear it. CF indicates any
match, OF bit zero, SF/ZF shortened first/second fragments, PF clears
and DF is preserved; AF remains the synthetic clear flag. The VEX
forms require L=0 and encoded vvvv=1111. Both operands are captured
before an implicit output, including XMM0 aliases; the complete
m128 source is required even for empty lengths, with relaxed
synthetic alignment and RIP relative to the end of imm8.
Python JIT decodes operands and immediate; direct native implements
all eight forms, and emitted blocks delegate. No string memory walk
beyond the two fragments or CPUID feature change is introduced.
See [Intel SDM, PCMPxSTRx](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).

This does not advertise complete SSE4.1, SSE4.2 or AVX2 support.

## AVX / VEX arithmetic

- XMM registers hold the low 128 bits and the upper YMM halves are stored
  separately. Legacy SSE writes preserve the upper halves, VEX.128 writes
  clear them, and VEX.256 writes both.
- The supported VEX subset uses the 0F map: VMOVAPS/UPS, VMOVAPD/UPD, VMOVDQA/DQU,
  VMOVSS/SD, packed and scalar ADD/SUB/MUL/DIV/SQRT/MIN/MAX for single and
  double precision, VCMPPS/PD/SS/SD, VCOMISS/SD, integer conversions,
  CVTSS2SD/CVTSD2SS and packed integer add/sub/compare/logic/min/max/multiply
  for 128- and 256-bit operands.
- All twenty-four packed VEX move forms (VMOVUPS/UPD, VMOVAPS/APD,
  VMOVDQU/DQA, both directions and vector widths) preserve raw bits.
  Loads and register moves clear the upper YMM half for VEX.128;
  stores do not change source registers. The aligned memory forms
  require natural vector alignment. All memory transfers require one
  exact readable/writable span even in native execution, with stores
  checked before publication; W is ignored, but encoded vvvv must be
  1111 in register and memory forms. Flags are unchanged. The Python
  JIT decodes all forms; emitted blocks may delegate. See
  [Intel SDM, MOVAPD/UPD/APS/UPS and MOVDQA/DQU](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).
- CMPPS/PD and CMPSS/SD use the legacy three-bit immediate comparison
  table. VCMPPS/PD and VCMPSS/SD use all five predicate bits: sixteen
  value-level relations, each with a quiet/signaling variant. Ordered
  comparison treats signed zeroes equally; either NaN is unordered.
  The result is a full all-ones or zero mask per compared element.
  Packed operations read the entire 128/256-bit operand even for
  constant-false/true predicates. Scalar forms read exactly m32/m64,
  preserving the remaining XMM bits from the old destination (legacy)
  or VEX first source, and require VEX.L=0. Operands are snapshotted
  before publication, RIP-relative addressing includes the immediate,
  and flags are unchanged. The Python JIT decodes all ten forms and the
  direct native engine executes them; emitted blocks may delegate.
  MXCSR status, quiet/signaling exception differences, and DAZ/FTZ
  modes remain out of scope. See [Intel SDM, CMPPS/PD/SS/SD](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).
- Lane-local operations cover VPSHUFD/HW/LW, VSHUFPS/PD, VPUNPCK/VPACK, per-lane
  shifts, VPSHUFB, VPALIGNR, VBLENDPS/PD/W, broadcasts and 128-bit lane
  insert/extract. [VPALIGNR](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
  concatenates two 16-byte source blocks independently in each 128-bit
  lane, then shifts by the full unsigned immediate byte count. Counts
  of 32 or more produce zero; a memory source is still read in full.
  VSHUFPS repeats the same four two-bit selectors for each 128-bit
  lane. VSHUFPD instead uses one bit per destination qword: bits 0/1
  for the low lane and bits 2/3 for the high lane of a 256-bit result.
  Both forms read their full memory source, including RIP-relative
  addressing from the end of the immediate. All 256 controls have
  been contrasted against actual SSE2/AVX execution.
  VPSHUFD permutes four dwords per 128-bit lane, while VPSHUFHW and
  VPSHUFLW select among the four 16-bit words in the high or low qword and
  retain the other qword. All three support register and unaligned memory
  sources, both vector lengths, and the complete 8-bit control. The
  encoded VEX.vvvv must be 1111b; invalid encodings are rejected before
  reading memory. VPSHUFB selects bytes from the first source within
  each 128-bit group, using the low four control bits and zeroing
  when control bit 7 is set; bits 4 through 6 are ignored. All twelve
  VEX shuffle encodings share complete m128/m256 readable-span checks
  (no combining adjacent mappings), source snapshots and decoded Python
  JIT/direct native execution. VEX.W is ignored in every form.
  The result never changes flags and 128-bit forms clear the upper YMM
  half. Emitted blocks may delegate. See the [Intel SDM](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).
- All thirty-two VEX.128/256 packed interleaving and narrowing forms
  share the interpreter and decoded Python JIT helper and native
  structural path. VUNPCKL/HPS and VUNPCKL/HPD (map 1, 14/15,
  mandatory prefix none/66) are raw dword/qword interleaves, not FP
  arithmetic; NaNs, signed zeros and other original bits are retained.
  VPUNPCKL/HBW, WD, DQ and QDQ interleave the low/high eight bytes
  of each independent 128-bit source group at the selected element
  width. VPACKSSWB, VPACKUSWB, VPACKSSDW and VPACKUSDW all interpret
  the full source lanes as signed, saturating them to the signed or
  unsigned half-width output range. Each group places narrowed
  first-source elements before the second-source elements; no
  elements cross the 128-bit boundary. W is ignored, the two
  explicit sources are read before any destination write, flags
  are unchanged and VEX.128 clears the high YMM half. The complete
  declared unaligned m128/m256 must fit a single readable guest span
  even for half-selecting interleaves. Emitted VEX blocks still
  delegate these operations. The exact guest bytes have been
  compared with [Intel SDM](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
  register and memory forms executed on AVX2 hardware.
- All twenty VEX.66.0F38 horizontal integer, byte multiply-add and
  absolute-value forms (128 and 256 bits) use the shared interpreter
  and direct decoded Python JIT operation. VPHADDW/D/SW and
  VPHSUBW/D/SW operate on adjacent pairs independently in each 128-bit
  half, producing first-source pairs followed by second-source pairs.
  Unsaturated sums/differences wrap; SW uses signed-word saturation.
  VPMADDUBSW combines unsigned bytes from the first source with signed
  bytes from the second in adjacent pairs, saturating only the final
  signed word. VPABSB/W/D use only r/m and return unsigned magnitudes,
  including the unchanged bit pattern of the signed minimum. The
  unary encodings reject reserved vvvv before any source access.
  W is ignored, the full unaligned m128/m256 must fit one readable
  guest span, and source aliases are snapshotted before the write.
  Flags remain unchanged; VEX.128 clears the high YMM half.
  The native structural path checks the same exact operands; emitted
  VEX blocks still delegate. Real GNU AVX2 register/memory executions
  verify the guest instruction bytes.
- The six legacy SSE3 `66/F2 0F 7C/7D/D0` horizontal and
  alternating FP forms (HADDPS/PD, HSUBPS/PD, ADDSUBPS/PD) use
  the same checked arithmetic as the VEX counterparts, with the
  old XMM destination as the first source. The entire m128 must
  be readable in one span and 16-byte aligned, as in the
  [Intel SDM](https://cdrdv2-public.intel.com/868140/253666-089-sdm-vol-2a.pdf#page=549).
  The destination's high YMM half and integer flags remain unchanged.
  Reject LOCK, missing or conflicting mandatory prefixes; legacy
  FS/GS addressing follows the interpreter path. The Python JIT and
  direct native core handle ordinary forms, sharing one native lane
  computation with VEX. Finite GNU x86-64 oracle runs compare the
  exact register and aligned memory guest bytes. The existing
  deterministic FP policy, not hardware exception/rounding state,
  governs special values.
- All twelve VEX.66/F2.0F horizontal and alternating floating-point
  forms (VHADDPS/PD, VHSUBPS/PD and VADDSUBPS/PD at both widths)
  use one interpreter helper and direct decoded Python JIT operands.
  Horizontal results contain adjacent first-source pairs followed by
  second-source pairs in each independent 128-bit half. ADDSUB
  subtracts even elements and adds odd elements. The direct native
  implementation includes HSUB and requires one complete readable
  m128/m256 span, including for unaligned operands. W is ignored,
  aliases are snapshotted, flags unchanged and VEX.128 clears the high
  YMM half. The existing deterministic FP policy is unchanged;
  emitted VEX blocks delegate. Exact GNU AVX guest bytes verify
  finite results, including signed zeros, subnormals and rounding ties.
- VEX 0F 38/3A additions include VPMOVSX/ZX, VPABS, VPMIN/MAX, VPMULDQ,
  VPMULLD, VPCMPEQQ/GTQ, VPACKUSDW, VROUNDPS/PD/SS/SD, VPEXTR/VPINSR,
  VPERMIL and VPERM2F128, plus the is4 variable blends.
- The eighteen legacy/`VEX.128.66.0F3A` narrow element transfers
  cover PEXTRB/W/D/Q, EXTRACTPS, PINSRB/D/Q and INSERTPS. The
  8/16/32/64-bit lane index is the appropriate low portion of the
  immediate. Extraction to a GPR zero-extends the result (or writes
  the full qword); extraction to memory writes just 1/2/4/8 bytes.
  Integer insertion uses the low source bits and replaces one lane.
  INSERTPS selects a register dword with bits 7:6 (ignored for
  m32, which always reads exactly four bytes), writes the lane
  selected by bits 5:4, and then zeroes the lanes specified by bits
  3:0. Source/destination aliases use the old values; all actual
  spans are checked using RIP after imm8, even a fully zeroed
  INSERTPS destination. Legacy writes retain the upper YMM half;
  VEX inserts merge the explicit first source and clear the upper
  half. Extraction changes no vector state and all forms preserve
  flags. VEX.L=1 and nonreserved extraction vvvv are rejected.
  The public extract opcodes 14–17 are distinct from the 4A/4B/4C
  variable blend opcodes; 19 is the 256-bit F128 extraction,
  not VEXTRACTPS. The Python JIT and direct native core decode
  these forms, with emitted-block delegation where necessary.
- Legacy SSE4.1 PTEST (`66 0F 38 17 /r`) checks two XMM sources,
  sets the five modeled flags as for VPTEST, and leaves both entire
  vector registers unchanged. The legacy m128 source must be aligned
  to 16 bytes (Intel SDM Type 4 exception rules); misalignment or a
  short/inaccessible span faults before any flag update. REX.W is
  ignored; both Python and native block engines compile this form.
- VMOVMSKPS, VMOVMSKPD and VPMOVMSKB extract raw sign bits from
  register-only XMM/YMM sources at both vector widths, in increasing
  lane order. The four/eight dword, two/four qword or sixteen/thirty-two
  byte signs form a zero-extended DWORD in the general register
  destination; the entire source register and all modeled flags are
  preserved (including the upper YMM half for VEX.128). Both prefix
  lengths are accepted where encodable, W is ignored, encoded vvvv
  must be 1111b, and memory forms are rejected before accessing data.
  The Python JIT decodes all six forms directly; the native core runs
  the same register-only subset, without claiming AVX/AVX2 CPUID support.
- VPTEST (128 and 256 bits) reduces the entire pair of source vectors
  into ZF (no intersecting bits) and CF (second source is a subset of the
  first). VTESTPS and VTESTPD perform the same reductions over just the
  sign bit of each 32-bit or 64-bit lane; payloads are not interpreted as
  floating-point numbers. All three clear the modeled PF, SF and OF,
  preserve both complete vector registers (including the high halves for
  VEX.128) and DF. Interpreter, decoded JIT and direct native execution
  require the full unaligned memory operand in a single readable mapping
  before publishing flags. VEX.vvvv must be encoded as 1111b; VEX.W is ignored for VPTEST
  but must be zero for VTESTPS/PD. See the [Intel SDM](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).
- All twenty-eight packed VEX.128/256 VADD, VSUB, VMUL, VDIV, VMIN,
  VMAX and VSQRT PS/PD forms use full XMM/YMM operands, with an exact
  unaligned m128 or m256 read contained in one readable mapping. Native
  execution checks this span before reading individual words so adjacent
  separately mapped fragments cannot masquerade as one operand. The
  interpreter and decoded Python JIT share the same packed helper.
  Packed SQRT is unary: encoded vvvv must be 1111b, and only its
  register/memory operand supplies arithmetic values. The binary forms
  snapshot both operands, including aliases. W is ignored. VEX.128
  clears the upper YMM half; VEX.256 replaces the entire register.
  Modeled flags and source registers remain unchanged, except for a
  destination alias. The [Intel SDM](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
  informs operand widths and reserved fields. Existing floating value
  policy and emitted delegation remain, without a new MXCSR model.
- All fourteen scalar VEX.128 VADD, VSUB, VMUL, VDIV, VMIN, VMAX and
  VSQRT SS/SD forms compute one low floating-point lane. The second
  operand is a register or an exact unaligned m32/m64 readable span;
  the remaining XMM bits come from the independent first (vvvv) source,
  and the upper YMM half is zeroed, rather than clearing the whole
  unused XMM portion. Both sources are snapshotted before retirement,
  including aliases. W is ignored, the bounded decoder rejects L=1,
  scalar flags/DF remain unchanged. VSQRT reads only the low second
  source for arithmetic but still merges with the first source.
  Interpreter, decoded Python JIT and direct native execution share
  the existing deterministic floating value policy; emitted blocks
  delegate these forms. The [Intel SDM](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
  defines the merge and memory widths; no new MXCSR state, configurable
  rounding/DAZ/FTZ or exception-flag behavior is modeled.
- VMOVSS/SD register forms (both 10 and 11 /r) merge the raw low
  dword/qword of the second source into the independent vvvv first
  source, including aliases; upper YMM bits clear. A memory load
  reads exactly m32/m64 and zeros every higher bit; a memory store
  writes only that span and leaves all vector registers untouched.
  Memory forms require encoded vvvv=1111b, W is ignored, and this
  bounded decoder accepts L=0 only. No floating conversion or flags
  change. Interpreter, decoded Python JIT and direct native paths
  match the Intel SDM; emitted blocks delegate these forms.
- VZEROUPPER clears every upper half; VZEROALL clears the complete YMM
  registers.
- [VBROADCASTSS/SD/F128 and VPBROADCASTB/W/D/Q, VBROADCASTI128](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
  replicate the low raw scalar (byte, word, dword or qword) from the
  XMM register or an exact m8/m16/m32/m64 source, or a full 16-byte
  memory tuple into both 128-bit halves. All thirteen VEX forms require
  W=0 and encoded vvvv=1111b. SD and the two 128-bit tuple forms
  require L=1; F128/I128 are memory-only. The AVX2 register-source
  SS/SD forms are accepted. Sources are captured before retirement,
  including aliases and special floating bit patterns (no conversion),
  and both narrow and tuple reads require a single complete readable
  mapping (unaligned accepted). VEX.128 clears the high YMM half;
  flags are unchanged. Decoded Python JIT and direct native execution
  cover every form; emitted blocks use the existing VEX path.
- The AVX2 subset also adds VPERMD/VPERMPS, VPSLLVD/VPSRLVD/
  VPSRAVD, VPBLENDD, VPERM2I128 and VINSERTI128/VEXTRACTI128.
  [VPERM2F128/VPERM2I128](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
  select each 128-bit destination half separately from the four source
  halves; each half has its own zero-control bit (3 or 7), which takes
  precedence over its two-bit selector. Bits 2 and 6 are ignored. These
  encodings require VEX.L=1 and VEX.W=0. A memory source still reads all
  32 bytes before a destination write, even when both halves are zeroed.
  VINSERTF128/VINSERTI128 instead read exactly 16 bytes or the low
  XMM half and replace the half selected by immediate bit 0.
  VEXTRACTF128/VEXTRACTI128 use the same bit to select a source half;
  register destinations clear their upper YMM half, while memory
  destinations receive exactly 16 bytes. All four insert/extract forms
  require L=1 and W=0, and extraction additionally requires encoded
  vvvv=1111b. All six forms share decoded Python JIT operands and a
  native handler, preflight the complete memory span (unaligned accepted),
  and leave flags unchanged. Reserved controls and invalid spans fail
  before publication. Emitted blocks still delegate these forms.
- The twelve AVX/AVX2 element permutation forms share a decoded
  Python JIT route and direct native handler with full checked unaligned
  m128/m256 operands and unchanged flags. VPERMILPS immediate selects
  each of four dword elements from its own 128-bit half using two bits
  per destination, repeating the immediate across halves. VPERMILPD
  immediate uses a distinct bit for each destination qword (all four
  low bits in the 256-bit form). Variable VPERMILPS selects with the
  low two bits of each control dword; variable VPERMILPD selects with
  bit 1 of each control qword, not bit 0. Both variable forms use the
  vvvv data source and the r/m control vector. Full-width VPERMQ and
  VPERMPD use four independent two-bit immediate selectors with W=1
  and L=1. VPERMD and VPERMPS read the data from r/m and eight indices
  from vvvv, using their low three bits; W=0, L=1. In-lane forms use
  W=0 at either width; all immediate forms require encoded vvvv=1111b.
  VEX.128 clears the upper YMM half, while all sources are read before
  destination publication. See the [Intel SDM](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).
  Emitted blocks still delegate these forms; no EVEX support is implied.
- FMA3 scalar and packed MADD/MSUB/NMADD/NMSUB plus the packed ADDSUB/SUBADD
  lane variants use exact rational arithmetic so the result is rounded only
  once.
- The map-1 packed wrapping VPADD/VPSUB (8/16/32/64 bits),
  VPCMPEQ/VPCMPGT (8/16/32 bits) and PS/PD/integer AND/ANDN/OR/XOR
  forms share the same decoded interpreter/JIT helper and native
  semantics at both vector widths. Unaligned sources must occupy one
  complete readable vector span; all operands are snapshotted before
  publication, flags are unchanged, and VEX.128 clears the upper YMM
  half. Emitted blocks delegate these forms. See the
  [Intel SDM](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).
- The map-1 VEX.66 signed and unsigned saturating add/subtract
  (VPADDSB/W, VPADDUSB/W, VPSUBSB/W, VPSUBUSB/W) and unsigned
  rounded-average (VPAVGB/W) forms execute directly in decoded Python
  JIT, sharing the interpreter's lane operations. Eight- and sixteen-bit
  lanes saturate at their signed or unsigned limits; averages round
  toward the larger integer after widening the sum. Both widths use
  WIG, snapshot aliases, preserve flags, and clear the upper YMM half
  for VEX.128. The native integer lane table requires the 66 prefix
  and a complete readable m128 or m256 span for every memory operand,
  including widening products. Emitted blocks still delegate.
  See the [Intel SDM](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).
- VEX bitwise operations cover VANDPS/PD, VANDNPS/PD, VORPS/PD, VXORPS/PD
  and the scalar VXORSS/VXORSD merge forms, and VMOVD/VMOVQ move one integer
  or qword between a GPR or memory and the low end of an XMM register.
- The VEX VPHADDW/D and VPHSUBW/D forms (including signed saturated
  words) now use the same integer semantics in the native core,
  independently within each 128-bit half. VEX.128 clears the upper YMM
  half; VEX.256 retains distinct groups in both halves. Memory sources
  check the full vector span. The existing VEX execution path, not the
  legacy block IR, handles these encodings.
- AVX2 also adds VPMADDUBSW, VPSIGNB/W/D, VPMULHRSW, VPBLENDVB and VBLENDVPS/VBLENDVPD with
  their per-lane is4 masks.
- [AVX/AVX2 masked moves](https://cdrdv2-public.intel.com/774492/325383-sdm-vol-2abcd.pdf)
  cover VMASKMOVPS/PD and VPMASKMOVD/Q loads and stores at both
  vector widths. The mask is VEX.vvvv; only its element sign bits matter.
  The memory-only operand accesses only active, exact 4- or 8-byte
  spans; a clear mask never touches that lane, even if it is unmapped.
  A load builds the whole destination before publishing, zeroes inactive
  elements and clears the upper YMM half for VEX.128. A store snapshots
  its source, preflights every active lane before any guest write, and
  leaves inactive memory and its vector registers unchanged. This
  deterministic fault policy does not model hardware partial stores,
  alignment-check exceptions, cache effects or MMIO. Lane offsets cannot
  wrap the emulator address bound; VMASKMOVPS/PD requires W=0, whereas
  VPMASKMOVD/Q selects the element width with W. No flags change. All
  sixteen forms use decoded Python JIT and direct native execution;
  emitted blocks retain the existing delegation path.
- VSIB gathers (VPGATHERDD/DQ/QD/QQ, VGATHERDPS/DPD/QPS/QPD) access only
  active lanes and clear their gather masks as elements are loaded.
- [VCVTPH2PS](https://www.intel.com/content/dam/www/public/us/en/documents/manuals/64-ia-32-architectures-software-developer-vol-2c-manual.pdf)
  adds the F16C binary16-to-binary32 widening direction in VEX.128
  (four lanes, XMM or exact m64) and VEX.256 (eight lanes, XMM
  or exact m128). Both use the low source words; VEX.W=0 and
  encoded VEX.vvvv=1111 are required. Finite half values,
  including subnormals and signed zero, convert exactly; signed
  infinities are retained and NaN sign/payload bits are preserved
  with the quiet bit set. Neither host FP mode nor scalar flags
  change. Source snapshots precede destination writes; split or
  short mappings fail without partial publication. VEX.128 clears
  upper YMM and VEX.256 replaces it. The Python JIT decodes both
  forms, the direct native core handles them, and the emitted
  block engine delegates these VEX instructions.
- [VCVTPS2PH](https://www.intel.com/content/dam/www/public/us/en/documents/manuals/64-ia-32-architectures-software-developer-vol-2c-manual.pdf)
  narrows four XMM or eight YMM binary32 values into exact m64/m128
  or a single XMM register. Here ModRM.reg is the source and r/m
  the destination. Both VEX widths clear unused register bytes
  (the high 64 XMM bits for four lanes and all upper YMM bits).
  Immediate bits 1:0 select nearest-even, down, up or toward zero;
  bit 2 selects the fixed synthetic nearest-even MXCSR direction.
  Higher immediate bits have no value-level effect in this model.
  Integer significand rounding handles signed zeros, gradual
  binary16 underflow, the normal boundary, overflow to infinity or
  the largest finite value according to direction, and quieted NaN
  sign/payload bits. The entire register is snapshotted before an
  aliasing destination write; memory publication checks the full
  narrow span, including RIP-relative displacement after imm8.
  VEX.W=0 and encoded VEX.vvvv=1111 are required. The interpreter,
  decoded Python JIT and direct native core handle both forms,
  while emitted blocks delegate VEX. Neither direction models
  MXCSR exception/status changes, configurable DAZ/FTZ or EVEX.
- CPUID does not advertise AVX, AVX2, F16C, BMI1 or BMI2.

## Scalar byte order and CRC accumulator

The shared 0F 38 F0/F1 map accepts ordinary register/memory MOVBE
loads and stores at 16, 32 and 64 bits (memory only, unaligned exact
spans). The 16-bit form preserves the high register bits, the 32-bit
load clears the upper dword, and the 64-bit form replaces the complete
register. F2 instead selects the CRC32 instruction: byte, word,
dword and qword sources feed the raw reflected Castagnoli accumulator
in the low destination dword. The word source accepts the independent
66 operand-size override in either order with F2; REX.W selects the
qword source for F1. The F0 source is a byte regardless of REX.W,
including AH..BH without REX and the low byte register with REX.
The result always clears the upper destination dword. The instruction
itself neither complements the seed nor complements the result;
software computing a conventional wire CRC supplies those operations
outside the instruction. Both families preserve flags, snapshot aliases
and use exact checked source or destination spans and final RIP-relative
addresses. The Python JIT decodes them directly and the native scalar
dispatcher executes them without requiring host MOVBE or SSE4.2.
The emitted block engine delegates these forms. No new CPUID claim is
made. See the [Intel instruction descriptions](https://www.intel.com/content/dam/www/public/us/en/documents/manuals/64-ia-32-architectures-software-developer-vol-2a-manual.pdf)
for the public encodings.

## Scalar non-temporal store

The public [MOVNTI encodings](https://www.intel.com/content/dam/www/public/us/en/documents/manuals/64-ia-32-architectures-software-developer-vol-2b-manual.pdf)
(NP 0F C3 /r, REX.W for the qword) store only the selected low DWORD
or complete QWORD to a writable memory destination. The cache hint is
modeled as an ordinary exact, possibly unaligned write; no adjacent
byte is accessed and no register, vector or flag changes. The Python
JIT and portable direct native dispatcher execute ordinary ModRM/SIB
and final RIP-relative addresses without calling the host instruction.
The interpreter also admits existing FS/GS-relative addressing;
emitted blocks delegate these forms and address-size overrides remain
outside the subset. Register destinations, 66/F2/F3 and LOCK are
rejected before writing. There is no modeled cache, write-combining,
memory ordering change or new CPUID bit.

## ADX independent carry chains

The public [ADCX and ADOX instructions](https://cdrdv2-public.intel.com/789575/253666-sdm-vol-2a.pdf)
use the 66 and F3 0F 38 F6 encodings respectively, with 32-bit
register destinations/sources or REX.W 64-bit operands and exact
unaligned memory sources. For ADCX, 66 selects the opcode, not a
16-bit operand size. Both sum the unsigned destination, operand and
incoming carry, reduce modulo their operand width and replace just
the respective carry flag: CF for ADCX, OF for ADOX (not signed
overflow). The other modeled flags and DF are preserved, so the two
chains can be interleaved independently. A 32-bit destination clears
its high half; aliasing sees the old register value. Failed memory
reads leave the destination and flags unchanged. LOCK, missing or
conflicting mandatory prefixes are rejected in this subset. The
Python JIT and native dispatcher execute decoded operands directly;
the emitted path delegates the operation. Tests compare results and
flags with exact ADX instructions executed on GNU x86-64 where
available; the runtime does not require host ADX or change CPUID.

## BMI1 and BMI2 scalar forms

- BMI1 adds ANDN, BEXTR and BLSI/BLSMSK/BLSR; BMI2 adds BZHI, SHLX/SARX/SHRX,
  PEXT/PDEP, MULX and RORX. Each one is decoded only from its VEX.L=0 scalar
  encoding, and the VEX.L=1 form is reported as unsupported because the
  manuals specify `#UD` there.
- Operand roles follow the hardware encoding, cross-checked against compiled
  code and native execution: ANDN takes its inverted first source from vvvv
  and the second from r/m; BEXTR takes the control word (start in bits 7:0,
  length in bits 15:8) from vvvv; the BLS forms write their result to vvvv and
  select the operation with ModRM.reg; BZHI reads the bit index from vvvv;
  PEXT/PDEP take the value from vvvv and the mask from r/m; MULX writes the
  high half to ModRM.reg and the low half to vvvv. If the outputs alias,
  MULX retains the high half (both inputs are captured before either
  write). RORX rotates by an imm8 and requires encoded VEX.vvvv=1111b.
  Invalid BMI2 prefix forms are rejected before reading guest data.
  All thirteen forms (the six flag-changing and seven flag-neutral
  operations) execute with decoded operands in the Python JIT and
  directly in the portable native core, at both scalar widths.
  Unsupported BLS group extensions and lengths are rejected before
  reading the data operand. Emitted blocks continue to fall back for
  these VEX forms.
  Memory forms read exactly m32/m64, including unaligned and
  RIP-relative inputs, with the RORX immediate included in next RIP.
  No host BMI1/BMI2 instructions are required and no CPUID bits are added.
- ANDN clears CF and OF and sets ZF/SF from the result. BEXTR clears CF and OF
  and sets ZF from the result. BLSI sets CF when the source is non-zero,
  whereas BLSR and BLSMSK set CF when the source is zero; all three clear OF
  and set ZF/SF from the result, except BLSMSK which always clears ZF. BZHI
  clears OF, sets ZF/SF from the result and sets CF when the index is at or
  above the operand width.
- Flags the manuals leave undefined (PF and AF for these flag-changing forms,
  and SF for BEXTR) are preserved instead of being invented. SHLX, SARX, SHRX, PEXT,
  PDEP, MULX and RORX leave every modeled flag unchanged.
- Shift counts come from the low five or six bits of vvvv, or from the low
  five or six bits of the RORX imm8, matching the operand size.

## Exception directory and unwind metadata

- Images may carry an exception directory (`.pdata`). The loader parses and
  validates every RUNTIME_FUNCTION and its UNWIND_INFO instead of rejecting
  the directory outright:
  - the directory size must be a multiple of 12 bytes and lie inside the image,
  - each function range must be non-empty, start in an executable section and
    stay inside it,
  - the header must use version 1 or 2, set only defined flags, and declare no
    codes unless it has a prolog,
  - every unwind operation must be defined for its info value, fit its operand
    slots, keep its offsets inside the prolog (an offset equal to the prolog
    length is accepted, as MSVC emits) and stay in descending order,
  - a chained entry must lie inside its parent, and chained info may not also
    declare a handler.
- `inspect-pe` and `check-pe` report a summary such as `2 runtime functions,
  version 1`. `inspect-pe --unwind` adds one line per function with its
  prolog, frame register and decoded unwind codes. Malformed metadata is
  reported as an error and blocks execution.
- Structure validation is descriptive only. No guest exception is delivered
  and no handler runs: `UD2`, `INT3` and `INT n` remain terminal traps.
  `--ignore-exception-directory` skips validation for controlled fixtures.
- When a step faults, `run-pe` unwinds with the same records: it undoes the
  prolog codes at or below the faulting instruction, restores saved
  non-volatile registers from the stack, follows frame-pointer frames
  (`UWOP_SET_FPREG`) using the frame register value, reports the containing
  function range for each frame, and stops when an address leaves the image,
  the stack cannot be read, or a frame needs state the model does not track
  (`UWOP_PUSH_MACHFRAME`, or a frame register that was not supplied).

- The guest stack is a 1 MiB region (the Windows x64 default reserve) that
  grows down from `StackBase`. An access just below the region is reported as
  a stack overflow, and memory faults reach the structured exception
  dispatcher as `STATUS_ACCESS_VIOLATION` (`0xC0000005`) when a handler exists.

## Block recompiler

- `--jit` (opt-in) runs the interpreter loop through a small template
  recompiler: a block of supported instructions is decoded once into a tuple of
  Python closures that the run loop calls directly, skipping the byte-level
  dispatch. The guest-visible behavior is unchanged, including the timestamp
  counter, which advances once per executed instruction.
- The subset today is integer code with memory: NOP (including the multi-byte
  and prefixed forms compilers use for alignment), HLT, JMP rel8/rel32,
  Jcc rel8 and rel32, CALL rel32, RET, PUSH/POP, MOV, LEA, MOVZX/MOVSX,
  MOVSXD, XCHG, CBW/CWDE/CDQE (0x98) and CWD/CDQ/CQO (0x99), SHL/SHR/SAR by
  immediate, 1 or CL, two- and three-operand IMUL, the one-operand MUL/IMUL,
  DIV/IDIV, NOT/NEG, SETcc, CMOVcc and the register and memory forms of
  ADD/OR/AND/SUB/XOR/CMP/TEST, the imm8 group and the accumulator-immediate
  forms, MOV r/m8 with an immediate, INC/DEC and MOV immediate. Vector data
  movement (MOVUPS/MOVUPD, MOVAPS/MOVAPD, MOVDQA/MOVDQU, MOVSS/MOVSD, MOVLPS/MOVHPS, MOVLPD/MOVHPD,
  MOVHLPS/MOVLHPS, MOVSLDUP/MOVSHDUP/MOVDDUP, AND/ANDN/OR/XOR in the packed PS and
  PD forms) and the lanewise integer operations (PAND, PANDN, POR, PXOR,
  PADDB/W/D/Q, PSUBB/W/D/Q, PCMPEQB/W/D, PCMPGTB/W/D, PSHUFD/HW/LW, SHUFPS/PD,
  MOVD/MOVQ, PINSRW, PEXTRW, PMOVMSKB, MOVMSKPS/PD, UNPCKLPS/UNPCKHPS,
  UNPCKLPD/UNPCKHPD) are supported too, with the interpreter's scalar merge,
  alignment and upper-lane rules, along with floating-point ADD/MUL/SUB/DIV,
  the COMI compares and the float conversions (CVTPS2PD, CVTSD2SS, CVTSS2SD,
  CVTDQ2PS, CVTSI2SD, CVTSI2SS, CVTTSD2SI, CVTTSS2SI). Operands may use a base register, an index
  register with a scale, an 8- or 32-bit displacement or RIP-relative
  addressing, including the 0Eh-0Fh extended registers through REX.
- Division follows the interpreter exactly: the implicit RDX:RAX dividend, the
  same quotient-fit checks and the same `DivideError`, so a faulting divide
  reports the same `rip`, timestamp and error.
- Register forms follow the same flag rules as the interpreter, including
  INC/DEC leaving the carry flag untouched, and every operation reuses the
  interpreter's own arithmetic helpers.
- A block may fault, and then it must look exactly like an interpreter fault:
  every handler advances `rip` past the instruction before touching memory, the
  block reports the faulting instruction in `last_instruction_address`, the
  timestamp counter advances once per attempted instruction and the error is
  latched exactly as `CPU.step` would. A test compares `rip`,
  `last_instruction_address`, `tsc` and the error type against the interpreter.
- The 8-bit forms are supported too: MOV, the integer operations, the imm8
  group, INC/DEC, NOT/NEG, shifts and MOV from an immediate, including the
  AH/BH/CH/DH encodings that only exist without a REX prefix.
- Indirect control flow is supported too: `CALL r/m64` (0xFF /2),
  `JMP r/m64` (0xFF /4), `PUSH r/m64` (0xFF /6) and `POP r/m64` (0x8F /0).
- The bit and string families are compiled too: `BSF`/`BSR`, the `F3` forms
  `POPCNT`/`TZCNT`/`LZCNT`, `BT`/`BTS`/`BTR`/`BTC` with a register or imm8
  offset, `SHLD`/`SHRD`, and `MOVS`/`STOS`/`LODS`/`SCAS`/`CMPS` with
  `REP`/`REPE`/`REPNE`. A repeated form executes one element and leaves RIP on
  the instruction while the count is non-zero — the same rule the interpreter
  follows — so a step limit bounds the work, the timestamp advances once per
  element, and a differential test compares the two engines step for step.
- VEX is compiled too. The recompiler decodes the `C5`/`C4` prefixes, builds
  direct handlers for the hot forms (256- and 128-bit `VMOVUPS`/`VMOVAPS`/
  `VMOVUPD`/`VMOVAPD`/`VMOVDQU`/`VMOVDQA`, the packed `VADD`/`VSUB`/`VMUL`/`VDIV`/`VMAX`/`VMIN`/
  `VSQRT` forms, the integer lanes and `VZEROUPPER`/`VZEROALL`), and delegates
  everything else in the `0F` and `0F 3A` maps to `CPU._step_vex`. Delegating
  instead of re-implementing is deliberate: the interpreter already implements
  AVX2, BMI1 and BMI2, and a second copy of that much semantic surface would
  drift. The instruction length is still decoded here, including the imm8 that
  the `0F 3A` map and the shift-immediate forms carry, because the block length
  depends on it. A block therefore no longer ends at a vector instruction,
  which is what used to cost a dispatch per AVX instruction in a hot loop.
- Segment overrides stay outside the recompiler and fall back.
- `--jit-stats` prints how many instructions ran from compiled blocks
  and how many were interpreted, which is how coverage of a real program is
  measured. `BlockJit.fallback_sites` holds every address that ended up in the
  interpreter, which is what `scripts/gap_suite.py` reports: `rejected` alone
  only lists addresses no block could start with and hides an instruction that
  merely ends a block early.
- Anything else ends the block at that instruction and the run loop falls back
  to the interpreter for it, so unsupported code still executes correctly.
- Self-modifying code stays correct: guest memory invokes a write hook, and a
  write drops exactly the cached blocks whose bytes it touched.
- Measured with `scripts/jit_bench.py` (2,000 iterations, CPython on the
  development machine): about 3.5-3.9x on a register counting loop and about
  5-6x on an array-sum loop that reads memory every iteration. Real programs
  also execute the unsupported subset, so the end-to-end gain is smaller; there
  is no register allocation, no native code emission and no cache tuning yet.

## Synthetic thread and process environment

- `create_pe_cpu` maps a one-page TEB and a one-page PEB and points the GS
  base at the TEB, so `gs:[offset]` accesses resolve instead of faulting.
- The TEB carries the fields test code reads: `ExceptionList` (-1),
  `StackBase`, `StackLimit`, `Self`, `ClientId` and the PEB pointer. Every
  thread shares the synthetic process ID 0x1234 (`ClientId.UniqueProcess`
  at GS+0x40); the main thread has ID 1 and workers have sequential IDs
  (`ClientId.UniqueThread` at GS+0x48). These agree with the opt-in Win32
  identity queries rather than using a separate main-thread placeholder.
  The PEB
  carries `BeingDebugged` (0), `ImageBaseAddress`, `Ldr` (the module list
  described below) and `ProcessParameters`.
- `PEB.Ldr` points at a `PEB_LDR_DATA` whose three module lists each contain a
  single `LDR_DATA_TABLE_ENTRY` describing the image: `DllBase`, `EntryPoint`,
  `SizeOfImage`, `FullDllName` (`Xpider\fixture.exe`) and `BaseDllName`
  (`fixture.exe`), at their documented offsets. The lists are circular and
  contain no other modules; nothing is resolved through them.
- These structures are placeholders for controlled fixtures. No real thread,
  process, TLS array, module database or debugger state exists, and the values
  are meaningless outside this runtime.

- `ProcessParameters` is a synthetic `RTL_USER_PROCESS_PARAMETERS` block with
  the fields test code reads: `CommandLine`, `ImagePathName`,
  `CurrentDirectory.DosPath` and `Environment`, all UTF-16LE and terminated
  the way the Windows ABI expects (`Length` excludes the terminator,
  `MaximumLength` includes room for it). The command line defaults to the
  module name and can be set with `create_pe_cpu(command_line=...)` or
  `run-pe --command-line`. The environment block is empty unless supplied through repeatable
  `--env NAME=VALUE` or the explicit Python mapping. Handles are zero
  and the host command line is never read.

## Export directory

- The export directory (`IMAGE_EXPORT_DIRECTORY`) is parsed and validated:
  the directory must fit inside the image, the address and name tables
  must be file-backed, referenced ASCII names must be strictly ordered
  lexically (not by their storage RVA), every name ordinal must address
  an entry of the address table, and the ordinal base plus last index
  must fit a DWORD. The current bounded parser still rejects two names
  sharing one ordinal; alias exports are not modelled.
- An address table entry whose RVA falls inside the export directory is
  reported as a forwarder string rather than code. Sparse zero entries
  are omitted. `inspect-pe --exports` lists module name, ordinals,
  RVAs and forwarders; `check-pe` validates directory metadata, but
  inspection does not load or resolve exports.
- Execution of an explicitly authored export-bearing image requires
  `--win32-module`. The loader validates the export directory before
  mapping and freezes only the ordinary (non-forwarded), nonzero export
  RVAs within actual mapped image sections. The direct
  [GetProcAddress](https://learn.microsoft.com/en-us/windows/win32/api/libloaderapi/nf-libloaderapi-getprocaddress)
  synthetic service resolves only that single main module handle. A
  nonzero WORD value (upper 48 bits zero) selects the ordinal; otherwise
  the argument is a guest pointer to a NUL-terminated case-sensitive
  ASCII name, at most 1,024 bytes. Successful lookup returns its
  relocated guest virtual address, including ordinary data exports.
  The address must still be mapped; no export payload is read and no
  code is invoked by the service. Missing names, zero or absent
  ordinals, forwarders, header/gap/outside addresses and no-longer-mapped
  targets return NULL and error 127. Wrong module returns 126;
  malformed pointer or overlong name returns 87. Success preserves
  last error. No dynamic DLL loading, cross-module resolution,
  forwarder execution, platform protection or host lookup; this is
  restricted to the single guest image and does not change ordinary
  guest memory or execution permissions.

## Debug directory inspection

- `inspect-pe --debug` explicitly requests validation of the
  [IMAGE_DEBUG_DIRECTORY](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-image_debug_directory)
  table. The bounded subset accepts up to 1,024 complete 28-byte
  records from one file-backed DWORD-aligned table.
- Reserved characteristics must be zero. Nonempty mapped records
  have matching RVA and file offset coordinates and a complete span
  within the same contiguous backing. Nonempty file-only records have
  zero RVA and a complete file range outside mapped header/section
  bytes. Empty records use zero locations. Type, timestamp and version
  values remain opaque numeric metadata, including unknown types.
- Print the count and at most 64 ordered records only after all records
  validate. No payload interpretation, debug symbols, paths, extraction
  or external lookups. The existing ordinary inspection, preflight and
  execution behavior without this flag remains unchanged: debug data
  is not interpreted by the runner. This does not enable debugging
  a guest, exception delivery, or new executable compatibility.

## Resource directory

- The [PE resource table](https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#the-rsrc-section)
  is checked as an ordinary three-level type/name/language hierarchy, with
  16 MiB directory and 4,096 aggregate entry limits. Type and name are
  WORD IDs or bounded, well-formed UTF-16 names; the language is numeric.
  Named entries precede numeric entries, with strict UTF-16 code-unit or
  numeric ordering. Offsets are relative to the directory start.
- Tables, strings and data descriptions must fit inside the bounded
  directory with the appropriate alignment. Repeated/cyclic tables,
  overlapping metadata, incorrect levels, and leaf data spans outside
  file-backed image bytes or overlapping metadata are rejected. Shared
  exact name string records are allowed. A resource descriptor reports
  the type, name, language, RVA, byte length, code page and descriptor RVA.
- `inspect-pe --resources` prints at most 64 escaped descriptors (and
  the total), without reading out resource contents. `check-pe` and the
  runner validate the directory before allowing ordinary authored code
  to execute. The data remains mapped as ordinary PE section bytes.
- With `--win32-module`, [FindResourceA/W and FindResourceExA/W](https://learn.microsoft.com/en-us/windows/win32/api/libloaderapi/nf-libloaderapi-findresourceexw)
  resolve the frozen tree of that one module: null or the relocated main
  image handle, WORD IDs, bounded exact UTF-16 names (ASCII for A), or
  decimal `#ID` strings. FindResource selects the lowest numeric
  language (neutral zero if present); FindResourceEx selects the exact
  low WORD language, including explicit zero. This deterministic subset
  has no host locale fallback, DLLs, external language files or decoders.
- HRSRC is the relocated address of a validated data descriptor.
  SizeofResource returns its frozen length, including legitimate zero.
  [LoadResource](https://learn.microsoft.com/en-us/windows/win32/api/libloaderapi/nf-libloaderapi-loadresource)
  checks the complete mapped readable span without copying bytes and
  returns its guest address. [LockResource](https://learn.microsoft.com/en-us/windows/win32/api/libloaderapi/nf-libloaderapi-lockresource)
  recognizes only those successfully loaded addresses, rechecking the
  span; it neither locks nor allocates memory. Metadata writes by a guest
  do not change the frozen lookup; section permissions remain in force.
  Success preserves last error; invalid parameters report 87, other main
  module identities 126, missing type/name/language 1813/1814/1815 and
  invalid resource/data handles 1812. No host paths, protected content,
  resource payload extraction, unload or update is added.
- The bounded [LoadStringW](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-loadstringw) and
  [LoadStringA](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-loadstringa) imports
  from user32.dll work only against the same single guest module. Ordinary
  string IDs 0–65535 resolve RT_STRING block number (ID // 16 + 1)
  and slot ID modulo 16 using the same stable language choice. The complete
  block must contain exactly sixteen WORD-counted UTF-16 code-unit records
  (including zero-length slots), with no trailing bytes; its size is bounded
  by sixteen maximum WORD lengths. A positive signed DWORD capacity copies
  at most capacity minus one code units and adds a terminator. Embedded
  zero units are counted; W can copy individual surrogate units. A requires
  the whole selected string to be ASCII-representable (1113 otherwise),
  not a host code page. A zero capacity is rejected for A; for W it writes
  one guest QWORD pointing into the current mapped string, without implying
  a terminator or changing section permissions (NULL for an empty slot).
  Empty copies write just a terminator; success preserves last error.
  Invalid parameters or output spans (87), missing resource types/names
  (1813/1814), and malformed or unreadable blocks (1812) leave output
  untouched. No host files, external MUI, resource export or other resource
  payload interpreters; tests use original authored strings.

## TLS directory

- The TLS directory (`IMAGE_TLS_DIRECTORY64`) is parsed and validated: the
  template range must lie inside the image and be file-backed, the index slot
  must sit in a writable section, and the callback array must terminate within
  the image with every entry pointing into executable code.
- The runner copies the template into a synthetic per-thread block, zero-fills
  the declared tail, writes the module TLS index as 0 and publishes the block
  through `ThreadLocalStoragePointer` (TEB+0x58). The access pattern compilers
  emit for `__declspec(thread)` therefore works: `gs:[0x58]` -> slot[0] ->
  template bytes.
- TLS callbacks are validated and then invoked through generated loader
  stubs. They run with `(image base, DLL_PROCESS_ATTACH, 0)` before the entry
  point, and again with `(image base, DLL_PROCESS_DETACH, 0)` once the guest
  halts normally. The stubs reserve Windows x64 home space, keep the stack
  16-byte aligned for the calls, and the attach stub jumps to the entry point
  with the synthetic frame intact. Registers are restored after the detach run
  so `run()` reports the program's own final state; a step limit or a fault
  skips the detach callbacks. Thread attach/detach reason codes are never
  delivered; static TLS templates and callbacks for additional cooperative
  threads are not implemented.
- Malformed TLS metadata is an error and blocks execution.

- The entry point is entered the way a loader calls it: `RSP` is 8 modulo 16
  at the first instruction, so a function that reserves `0x28` bytes
  before a call is aligned for the Windows x64 convention. With
  `--return-from-entry` a synthetic return address and 32 bytes of home space
  sit above `RSP`; without it the guest is expected to end in `HLT`.

## Structured exceptions

- When a guest step faults, the runtime offers the error to the exception
  handlers declared in the image's UNWIND_INFO records, in unwind order.
- Each handler is called with the documented arguments
  (`ExceptionRecord`, `EstablisherFrame`, `Context`, `DispatcherContext`) from
  a generated stub. `Context` follows the x64 CONTEXT layout (GPRs, RIP,
  EFlags, segment selectors, MXCSR and XMM registers) and `ExceptionRecord`
  carries the mapped status code (`0xC000001D` for `UD2`, `0x80000003` for
  `INT3`, `0xC0000094` for divide errors, `0xC0000005` for memory faults,
  `0xE0000000 | vector` for other `INT n`).
- A handler returning 1 (`ExceptionContinueExecution`) resumes from the
  CONTEXT it may have edited; 0 (`ExceptionContinueSearch`) or 3
  (`ExceptionCollidedUnwind`) moves to the next handler; anything else ends
  the search. A handler that itself faults abandons the dispatch and the
  original fault stays terminal.
- Nested exceptions, longjmp-style unwinding side effects, the dispatcher
  context contents and exception delivery from other threads are not
  modelled, and the runtime still never raises exceptions of its own.

## Synthetic threads

- With `--win32-threads`, `kernel32!CreateThread` starts a second guest thread
  on its own bounded fully backed stack (256 KiB by default, requested
  sizes rounded up to 4 KiB, at most 1 MiB), with its own TEB (self
  pointer, allocated stack limits, PEB pointer) swapped into GS. The
  initial RSP is eight modulo sixteen and has a return slot plus all four
  Win64 argument-home slots. The scheduler leaves one unallocated page
  between successive worker stacks but does not implement guard faults or
  stack growth. Up to eight thread records are allocated per run; records
  and their backing are not recycled.
- One interpreter serves every thread. A thread runs for a fixed quantum of
  2000 instructions and then the scheduler captures its registers, flags, XMM
  state and RIP and restores the next runnable thread, so shared-memory
  interleaving is deterministic and reproducible. Timed wakes also create a
  scheduling boundary. The scheduled path interprets instructions directly
  rather than running native blocks across thread boundaries.
- A thread ends by returning to a sentinel that executes `HLT`, by halting
  itself, or by calling [`ExitThread`](https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-exitthread).
  This non-returning service records the low DWORD of RCX, halts just the
  calling synthetic thread and leaves other threads runnable, including
  when the main thread exits first. The run finishes when every thread has
  halted, with each thread state captured by the scheduler. No host thread is
  terminated; explicit thread exit is not a process-exit callback.
- With `--win32-sync`, `kernel32!CreateEventW`, `CreateMutexW`,
  `CreateSemaphoreW`, `SetEvent`, `ResetEvent`, `ReleaseMutex`,
  `ReleaseSemaphore`, `WaitForSingleObject`, `WaitForMultipleObjects`,
  their nonalertable Ex variants and `SignalObjectAndWait` model kernel wait objects.
  [CreateEventW](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-createeventw)
  and [CreateMutexW](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-createmutexw)
  accept only null security attributes. BOOL arguments use
  the low DWORD, not stray high register bits. With the per-thread error
  slot enabled, unsupported creation arguments set 87 and a full table
  sets 8; neither allocates a handle. SetEvent and ResetEvent reject
  non-event handles with 6, and
  [ReleaseMutex](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-releasemutex)
  distinguishes invalid or wrong-kind handles (6) from a non-owner (288).
  Failed single and multiple waits return WAIT_FAILED and set 6 for an
  unknown handle or 87 for a bad array, count or repeated handle. The
  array is checked before any acquisition; a failed retry clears the
  original wait registration and deadline. Satisfied, abandoned and
  timed-out waits preserve the previous error. These are synthetic
  error choices; security attributes and host handles remain unsupported. Mutexes are owned and recursive: a second thread blocks
  until the owner releases, and a non-owner release fails. When a synthetic
  thread terminates (normal return, HLT or ExitThread), all mutexes it
  still owns become available and abandoned, with recursion reset to zero.
  This occurs once at the scheduling boundary, before signaling any worker
  completion object, even if the worker handle was previously closed.
  Suspension alone does not abandon a mutex. The next successful
  [single wait](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-waitforsingleobject)
  returns 0x80 (WAIT_ABANDONED), and the caller owns the mutex with a
  recursion count of one. A [wait-any](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-waitformultipleobjects)
  returns 0x80 plus the selected index if that object is abandoned; a
  wait-all with any abandoned mutex returns the base 0x80 after acquiring
  every object. An expired or incomplete wait consumes no abandonment.
  Subsequent waits behave normally after acquisition until a new owner
  terminates while holding the mutex. The runtime cannot repair the protected
  guest state; the guest must decide whether it remains consistent.
  [WaitForSingleObjectEx](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-waitforsingleobjectex)
  and [WaitForMultipleObjectsEx](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-waitformultipleobjectsex)
  share the existing checked single-object and wait-any/wait-all paths
  when the low DWORD of the alertable flag is zero. The multiple-object
  variant reads its fifth argument from the Win64 guest stack, not a
  spare register. A nonzero flag is unsupported: it returns WAIT_FAILED
  with error 87 before acquiring any object or reading the handle array,
  and clears the calling thread's pending wait registration and deadline.
  No APC or I/O completion callback delivery is modeled. Nonalertable
  re-entry, timeout, abandonment and last-error behavior are unchanged.
  [SignalObjectAndWait](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-signalobjectandwait)
  accepts a virtual event, owned mutex or non-full semaphore to signal
  (one semaphore permit or one recursion-level release) and any live
  supported wait object as target, including an alias or the same object.
  The two full-width handles and low-DWORD timeout and false alertable
  flag are validated before signaling. This subset has no APCs.
  Wrong-kind/unknown handles fail with 6, non-owner mutex with 288,
  full semaphore with 298, alertable requests with 87. The successful
  signal happens once; a per-thread pending tuple survives cooperative
  switches. Every re-entry retries only the target acquisition with the
  original deadline. A changed retry tuple fails with 87; a target
  closed after wake fails with 6; an already signaled source handle may
  close without repeating or undoing its completed signal. Completion,
  timeout, failed retry and thread termination remove the pending tuple.
  Satisfied, abandoned and timed-out waits preserve last error. No
  native atomicity guarantee: this is a bounded cooperative operation,
  not a host wait, kernel APC mechanism or Windows scheduler.
  Separate from the HANDLE namespace, the same option enables
  [critical sections](https://learn.microsoft.com/en-us/windows/win32/sync/critical-section-objects)
  in guest-provided, aligned, readable and writable 40-byte Win64
  storage. InitializeCriticalSection, InitializeCriticalSectionAndSpinCount
  and InitializeCriticalSectionEx establish at most 64 distinct,
  nonoverlapping live sections. Their contents are opaque zeroed bytes;
  the scheduler keeps owner and recursion state by address. The guest
  must keep that storage mapped and not copy or modify it while live.
  Spin counts are accepted but ignored in this single cooperative
  interpreter; Ex accepts only zero low-DWORD flags. Enter blocks and
  retries the same service when woken; TryEnter returns 0 immediately
  on contention. Each successful recursive acquisition needs a matching
  Leave; only the final release wakes contenders. A woken but pending
  retry still prevents Delete. Acquisition is not guaranteed FIFO.
  Delete accepts only unowned sections with no pending retry or
  condition sleeper, clears
  the opaque storage and makes the address reusable.
  Invalid or duplicate initialization through BOOL variants returns
  0 (87 invalid argument or 8 capacity with per-thread last error).
  Invalid void operations, excessive recursion and reuse after deletion
  give terminal service diagnostics; owner termination poisons rather
  than releases the critical section, since it has no abandoned-wait
  result. These are explicit synthetic rules for undefined guest usage,
  not Windows exception delivery. No real RTL_CRITICAL_SECTION fields,
  native lock, spinning or concurrent host threads are exposed.
  The same option adds [SRW locks](https://learn.microsoft.com/en-gb/windows/win32/sync/slim-reader-writer--srw--locks)
  in aligned readable/writable eight-byte storage, either initialized
  by InitializeSRWLock or statically zeroed (SRWLOCK_INIT). Storage
  stays opaque and zero in this synthetic ABI. Up to 64 live address
  records hold a set of shared readers, one exclusive writer, or
  pending retries; no overlapping live critical section is allowed.
  AcquireSRWLockShared/Exclusive block cooperatively until the mode
  permits acquisition; TryAcquireSRWLockShared/Exclusive return 1
  on acquisition or 0 without registering a waiter on contention or
  capacity. A shared lock admits another reader when no writer owns
  it; exclusive acquisition requires no readers or writer. Release
  must match the calling owner and mode. The final reader or writer
  release wakes contenders to retry, without an ordering or fairness
  guarantee. Idle records are immediately reclaimed, making the zero
  storage reusable without a destroy call. A pending woken retry
  keeps its record live, including while suspended.
  Invalid or nonzero uninitialized storage, mismatched release,
  initialization while live, blocking recursion/conversion and
  blocking capacity exhaustion are terminal synthetic diagnostics;
  TryAcquire by an existing owner returns 0. Termination while owning
  a lock poisons it and wakes registered waiters to diagnose the
  misuse, not to grant abandoned ownership. No last-error changes,
  timed direct SRW acquisitions, native locks or host threads are modeled.
  [Condition variables](https://learn.microsoft.com/en-us/windows/win32/sync/condition-variables)
  use separate aligned, readable/writable eight-byte opaque storage,
  initialized explicitly with InitializeConditionVariable or statically
  zeroed. No live condition wait can overlap a critical section or SRW
  lock. Only one pending condition wait per guest thread is needed; no
  HANDLE or permanent record is allocated for an idle variable.
  [SleepConditionVariableCS](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-sleepconditionvariablecs)
  requires the caller to own the supplied critical section exactly once.
  [SleepConditionVariableSRW](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-sleepconditionvariablesrw)
  requires the matching SRW ownership mode: the low DWORD flags value
  0 is exclusive and 1 is shared. Other flag values are rejected.
  Both register the wait and relinquish ownership without a scheduling
  boundary between those operations. WakeConditionVariable selects one
  unexpired sleeper (deterministically by thread index), WakeAllConditionVariable
  selects all, and a notification without a sleeper is not stored.
  A selected or timed-out thread retries acquisition of the original
  lock in its original mode, without a new condition wait or a
  reacquisition deadline.
  The original low-DWORD timeout is measured on the synthetic clock;
  zero polls atomically and INFINITE has no deadline. Expiry at or before
  a notification wins, but selection before the deadline fixes success
  even if reacquisition or suspension delays the return. The BOOL result
  is 1 on notification or 0 on timeout with last error 1460 when thread
  services are enabled; success preserves last error. Invalid initial
  arguments return 0 with error 87 without releasing the lock. The
  variable and lock stay live until the call has reacquired it; deleting
  its critical section, reinitializing its SRW lock or active variable,
  or overlapping live storage is rejected. Mere lock release does not
  notify a condition sleeper. SRW storage is reclaimed only after both
  kinds of waiters and all owners are gone. Owner death while a thread
  awaits either lock wakes the sleeper for the existing poison diagnostic.
  No spontaneous wakes, atomic host primitives or FIFO guarantee are
  modeled; callers must still recheck their predicate after reacquisition.
  With the same `--win32-sync` option, the synthetic kernel32
  imports [WaitOnAddress](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-waitonaddress),
  [WakeByAddressSingle](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-wakebyaddresssingle)
  and [WakeByAddressAll](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-wakebyaddressall)
  support value-based cooperative waits independent of HANDLEs or opaque
  lock storage. The full pointer-sized length must be 1, 2, 4 or 8;
  both readable guest spans are checked and compared byte-for-byte, with
  no alignment restriction. Differences return 1 immediately, even
  with a zero timeout. Equal bytes register one wait per thread
  before yielding, unless the low-DWORD timeout is zero (poll).
  INFINITE has no deadline. The original virtual deadline is retained
  on every retry. A write alone does not wake a sleeper.
  Explicit notifications match the exact numeric address (not the
  overlapping span); Single selects the oldest unexpired registration,
  All selects every unexpired registration. A wake before the deadline
  fixes success even if suspension delays return; expiry at or before
  notification fixes timeout without consuming a Single notification.
  The wake routines do not read memory, store a signal for future
  waiters or allocate a handle. A successful wait preserves last error;
  timeout returns 0 with error 1460, invalid spans/size or changed retry
  arguments return 0 with synthetic error 87 when thread services
  are enabled. Registration is removed on return or thread termination.
  The guest must keep the waited storage live and recheck its predicate
  after a wake; an unchanged value can be explicitly notified. No
  spontaneous wakes, native futexes or cross-process waits are modeled.
  No real host mutex or thread is used. Semaphores count
  down on acquire and cannot exceed their maximum.
  [CreateSemaphoreW](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-createsemaphorew)
  accepts null security attributes. For new objects, initial and
  maximum counts are signed low-DWORD LONGs, with
  0 <= initial <= maximum <= 0x7fffffff and maximum > 0.
  [ReleaseSemaphore](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-releasesemaphore)
  consumes a signed low-DWORD positive count and optionally writes the
  previous count as a four-byte LONG. Full writable-span validation comes
  before incrementing the count or waking waiters. Zero, negative and
  excessive posts, wrong object kinds, closed handles and bad output
  pointers leave count, registrations and output unchanged. With
  --win32-threads, failures update the calling thread's synthetic last
  error (87 invalid parameter, 6 invalid handle, 298 excess posts, or
  8 exhausted table); successes leave it unchanged. These are bounded
  synthetic error choices, not a complete Windows error model.
  Multi-waits accept up to 16
  distinct handles with "any" or "all" semantics. The array uses eight-byte
  HANDLE entries in the x64 ABI. "Any" returns the first satisfied index;
  "all" acquires nothing until every object is available. Duplicate or
  missing handles, invalid array bounds and invalid counts return
  `WAIT_FAILED` without acquiring any object.
  A wait that cannot proceed marks
  the calling thread blocked and switches away immediately; the woken thread
  re-runs the same call, so the object state is always checked live. Completing
  a wait clears its registrations on all objects, not just the one that woke
  the thread. Auto-reset
  events clear when a waiter consumes them, manual-reset events stay set.
  Zero polls and `INFINITE` has no deadline. Finite DWORD milliseconds
  establish a single virtual-clock deadline on blocking, retained across
  partial wakes; a resumed call at or after its deadline returns
  `WAIT_TIMEOUT` without acquiring an object. If no runnable thread remains,
  the scheduler advances virtual time to the earliest pending deadline
  without spending instruction steps. Waits re-check object state when
  resumed, not in real-time signal order. An unknown handle in either wait
  API returns `WAIT_FAILED`.
- The four wide creation routines also accept a bounded synthetic
  [named wait-object namespace](https://learn.microsoft.com/en-us/windows/win32/sync/object-names).
  A non-null name must supply one through 259 nonzero UTF-16 code units
  and a readable terminator; names compare raw units case-sensitively
  and must not contain a backslash. No host lookup, terminal-session or
  private namespace is performed. Event, mutex, semaphore and timer
  names share this one process-local namespace. A new named object sets
  last error to zero; creation of an existing same-kind object allocates
  a distinct handle with error 183 and keeps all original parameters
  (including counts, ownership, reset mode and timer state).
  A different kind at the same name fails with error 6.
  `OpenEventW`, `OpenMutexW`, `OpenSemaphoreW` and `OpenWaitableTimerW`
  resolve existing same-kind objects under the same sync opt-in.
  They accept only the full modeled access mask (low DWORD 0x1f0001
  for mutexes, 0x1f0003 otherwise) and a false low-DWORD inherit flag,
  rather than silently granting broader access than requested.
  Missing names fail with error 2; wrong-kind names fail with 6;
  malformed arguments fail with 87; exhaustion fails with 8.
  Successful open preserves last error. Unnamed creation retains the
  previous semantics. The full 24-handle quota includes aliases and
  thread completion handles; handle values are not recycled.
  Aliases share event signals, mutex recursion/abandonment, semaphore
  counts and timer deadlines. Closing one handle leaves other aliases
  alive; the final close removes the name and permits new creation.
  Close is conservatively refused for any alias with a registered
  waiter on the shared object. A multiple wait mentioning two aliases
  of the same object is rejected before acquisition, with error 87.
  The corresponding four Create*A and Open*A calls accept only
  NUL-terminated ASCII names of 1..259 bytes, widened into exactly
  the same UTF-16 identity as the W calls. Null creation names remain
  unnamed; non-ASCII narrow bytes, backslashes, empty or unterminated
  names fail with error 87. No host code page is consulted.
  [CreateEventExA/W](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-createeventexw),
  [CreateMutexExA/W](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-createmutexexw),
  [CreateSemaphoreExA/W](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-createsemaphoreexw)
  and [CreateWaitableTimerExA/W](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-createwaitabletimerexw)
  select the same objects through explicit checked low-DWORD flags
  and desired-access masks. Event flags are manual reset (1) and
  initial set (2), combinable; mutex initial owner and timer manual
  reset each use bit 0; semaphore flags must be zero. SemaphoreEx
  receives flags and access in the genuine fifth and sixth Win64
  slots. Access must match the existing complete modeled mask,
  attributes must be null, and unmodeled flags (including timer high
  resolution) are rejected before object creation or alias publication.
  Existing same-kind objects retain original state/counts even if the
  new request selects different valid creation flags; as for legacy
  semaphore creation, initial/maximum counts are ignored on a named
  reopen. No host handles, security descriptors, inheritance, access
  checks or external names are implemented.
  Names are not required for handle aliases: with the sync opt-in,
  the same checked seven-argument `DuplicateHandle` service described
  below can duplicate an ordinary live event, mutex, semaphore or
  timer using the synthetic current-process pseudo-handle for both
  process arguments and only the noninheritable SAME_ACCESS mode.
  A duplicate consumes one of the 24 slots, shares the original
  state even after closing the first numeric handle, and keeps any
  named object alive until its final reference closes. Thread
  completions cannot be duplicated. A successful call preserves
  last error; bad source handles return error 6, invalid flags or
  output error 87, and exhausted handles error 8. This does not
  add cross-process sharing, inheritance, access-rights enforcement,
  security attributes or file-mapping names.
- [CreateWaitableTimerW](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-createwaitabletimerw)
  creates a separate wait object with null security attributes,
  initially nonsignaled. The low DWORD of manual-reset selects persistent
  notification or auto-reset synchronization semantics. It shares the
  existing bounded wait table but is not an event: SetEvent and ResetEvent
  cannot change it. [SetWaitableTimer](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-setwaitabletimer)
  consumes all six Win64 arguments, including the two stack slots at
  callee RSP+0x28 and +0x30. The due-time pointer must supply a readable
  signed little-endian LARGE_INTEGER. Negative relative delays in 100 ns
  units are rounded up to the next virtual microsecond and checked for
  deadline overflow. Nonnegative due times instead represent UTC
  FILETIME instants on the fixed 1970 epoch plus virtual instruction
  and idle ticks used by GetSystemTimeAsFileTime. The first representable
  tick at or after a future instant is selected; an equal or past due
  instant (including zero) signals at the current arm boundary, with
  periodic phase starting at that boundary rather than replaying
  historic periods. No system time adjustment or host clock lookup.
  The period is the signed low-DWORD LONG in
  milliseconds: zero is one-shot, positive is periodic, negative fails.
  Completion routine, its argument and the low DWORD of resume must be
  zero. [SetWaitableTimerEx](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-setwaitabletimerex)
  uses the same deadline and period rules with three Win64 stack slots
  (callee RSP+0x28, +0x30, +0x38). This subset also requires null wake
  context; the DWORD tolerable delay is an optional coalescing allowance
  and the synthetic scheduler always uses the earliest aligned tick.
  No callbacks, resume, power management or coalescing are implemented.
  Rejecting invalid options leaves the timer unchanged.
  Setting a timer cancels the previous deadline and clears its signal
  before any immediate expiry is processed.
  On expiration the timer latches its signal and wakes registered waiters.
  A one-shot becomes inactive; a repeating timer advances to its first
  scheduled deadline strictly after the current clock, preserving the
  phase of the original due time. Missed periods coalesce into one
  signal, not a queued count. If a repeat deadline would exceed the
  64-bit virtual time range, it becomes inactive but retains the last
  signal. The scheduler checks due timers as virtual instructions
  retire and can advance an idle guest to a pending timer. For periodic
  timers an idle jump is needed only for a nonsignaled object with a
  live nonsuspended blocked waiter. Already-latched wait-all objects and
  unattended timers cannot spin the idle scheduler forever; elapsed
  periods are accounted for when the clock next advances or a wait
  polls the object. A successful wait consumes an auto-reset signal
  once; a manual-reset timer stays signaled until rearmed. Both wait
  APIs retain their existing atomic acquisition and timeout precedence.
  [CancelWaitableTimer](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-cancelwaitabletimer)
  deactivates the deadline without altering a signal already delivered
  or waking a pending unsignaled waiter. Closing an eligible timer
  discards its pending deadline. With --win32-threads, invalid handles,
  parameters and exhausted capacity report synthetic errors 6, 87 and 8;
  successes preserve last error. Inheritance, APC callbacks, hardware
  and host timers are absent.
- `CreateThread` returns a distinct synthetic worker handle. With sync
  enabled it registers a thread-completion wait object, not an ordinary event.
  Only the scheduler can signal it, once the worker halts: both wait APIs can
  observe termination repeatedly, and `SetEvent`/`ResetEvent` cannot change
  it. If the wait-object table is full, creation fails without starting a
  worker. [`CreateThread`](https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-createthread)
  now uses all six integer ABI arguments: the fifth and sixth occupy
  eight-byte slots at callee RSP+0x28 and +0x30. Those slots must be readable
  and supplied explicitly, even for zero flags and a null output pointer.
  The low DWORD of the flags can be zero or `CREATE_SUSPENDED` (4). A
  non-null output pointer receives the four-byte synthetic thread ID;
  unknown flags or an unwritable output fail before allocation and set
  synthetic `ERROR_INVALID_PARAMETER` (87). The full SIZE_T stack-size
  request is now checked: zero retains the synthetic default, nonzero
  requests up to 1 MiB are rounded up and fully mapped. A larger value
  fails with 87 rather than truncating. Backing quota/collision or thread
  and wait-object exhaustion return zero with synthetic error 8;
  if TEB backing fails after stack backing, release that exact staged
  mapping without consuming the thread identity or its addresses.
  Security attributes are ignored; reserve-size flags, PE-specific
  stack-size defaults and demand commitment are not modeled.
- [GetCurrentThreadStackLimits](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-getcurrentthreadstacklimits)
  writes two disjoint checked native-width (eight-byte) outputs for the
  current allocated half-open stack extent. The main thread uses its
  existing fixed 1 MiB mapping and every worker uses its admitted extent,
  consistent with the TEB's initial StackLimit and StackBase. Results are
  independent of stack pointer movement and thread switching. Invalid
  output spans or overlap write neither output and set error 87; the
  synthetic VOID callback returns zero and preserves last error on success.
  No host stack inspection is involved.
- An initially suspended worker starts with a suspend count of one.
  [`SuspendThread`](https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-suspendthread)
  increments a live synthetic thread's count;
  [`ResumeThread`](https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-resumethread)
  decrements it to a minimum of zero. Both return the previous count.
  Issued, unclosed worker handles and the current-thread pseudo-handle
  are accepted. Invalid or terminated handles return DWORD -1 and set
  synthetic `ERROR_INVALID_HANDLE`; incrementing beyond the synthetic
  bound of 127 returns DWORD -1 and sets `ERROR_INVALID_PARAMETER`
  without changing the count. Success preserves the caller's last error.
  A thread can execute only when its counter is zero and it is not blocked
  or halted. A self-suspending call records its return value and address
  before the scheduler switches away; only a later resume permits the
  next guest instruction. Object wakeups and timed deadlines are separate
  from suspension: a wait can end while suspended, and resuming cannot
  satisfy a still-blocked wait. Idle execution advances through successive
  deadlines until a thread is runnable or no further timed wake is possible.
  The unfinished worker's completion object remains unsignalled until it
  actually halts. No host threads, native preemption or access rights are
  modelled; an unfinished suspended guest with no runnable thread or wake
  deadline is a deadlock, not normal completion.
- [`CloseHandle`](https://learn.microsoft.com/windows/win32/api/handleapi/nf-handleapi-closehandle)
  closes a synthetic file, event, mutex, semaphore, timer or issued worker handle
  when its service family is enabled. Files, ordinary wait objects and
  worker handles use disjoint numeric ranges; closing one cannot close a
  handle of another kind. Closing a worker handle cannot halt the worker,
  and that handle is no longer valid for queries or waits. Closing a wait
  object with a registered waiter fails rather than invalidating a pending
  wait. Capacity is returned to the wait-object table but closed numbers
  are never reissued. A closed worker's record and stack survive until the
  run ends; pseudo-handles and unknown handles fail.
- With `--win32-threads`,
  [thread identity queries](https://learn.microsoft.com/windows/win32/procthread/thread-handles-and-identifiers)
  return stable synthetic IDs (`GetCurrentThreadId`, `GetThreadId`) and a
  current-thread pseudo-handle (`GetCurrentThread`) usable by the query
  services. [`GetExitCodeThread`](https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-getexitcodethread)
  writes a DWORD: 259 before termination and the low 32 bits of the final
  RAX after a guest return or HLT (or the explicit DWORD passed to
  `ExitThread`). Invalid handles or output pointers fail
  without writing. The pseudo-handle is not a waitable object here.
  A returned code equal to 259 is still a valid termination result: use
  a wait to distinguish it from a running thread. Handle duplication,
  thread access rights and per-thread detach callbacks remain unimplemented.
- With `--win32-threads`,
  [GetThreadPriority](https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-getthreadpriority)
  and [SetThreadPriority](https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-setthreadpriority)
  expose per-thread relative-priority metadata within the current
  process class. Every new thread starts at zero independently of its
  creator. The setter consumes a signed low DWORD and accepts only
  -15, -2, -1, 0, 1, 2 and 15, with respective descriptive base priorities
  1, 6, 7, 8, 9, 10 and 15 in the normal process class. The getter returns the relative priority in
  the low DWORD. Current-thread and issued unclosed worker handles
  are accepted, including blocked and suspended workers; an exited
  worker retains queryable metadata but cannot be changed. Invalid
  handles fail with error 6, unsupported priority values (including
  background mode) with 87. The getter's failure sentinel is
  0x7fffffff; the setter returns zero on failure and one on success.
  Successful calls preserve last error. Changes affect neither runnable
  state, virtual clocks, quantum nor round-robin order. No native
  priority, actual dynamic boosting, background mode or extended
  realtime relative-priority levels are implemented.
- [GetPriorityClass](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-getpriorityclass)
  and [SetPriorityClass](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-setpriorityclass)
  with the same opt-in expose one process-local class. Initial normal
  is 0x20. The checked low DWORD accepts idle (0x40), below normal
  (0x4000), normal, above normal (0x8000), high (0x80) and realtime
  (0x100), as descriptive metadata only. Their ordinary base levels
  are 4, 6, 8, 10, 13 and 24. The conventional relative levels remain
  separate: idle and time-critical map to 1 and 15 (16 and 31 in
  realtime), while the five middle levels add their signed offsets.
  This matches the bounded portion of the
  [documented base-priority table](https://learn.microsoft.com/en-us/windows/win32/procthread/scheduling-priorities).
  Only the exact current-process pseudo handle is valid, errors 6
  (wrong handle) or 87 (unsupported class/argument); zero means failure,
  the getter returns the class and the setter one on success, preserving
  last error. Background resource modes and extended realtime thread
  levels stay outside the subset. No dynamic priority, host privilege,
  scheduling, boost flag, clock, accounting or runnable-state change.
  New Toolhelp process and thread records capture the class-derived
  base priorities; existing snapshots retain their earlier values.
- With `--win32-threads`, the four priority-boost control calls
  [GetThreadPriorityBoost](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-getthreadpriorityboost),
  [SetThreadPriorityBoost](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-setthreadpriorityboost),
  [GetProcessPriorityBoost](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-getprocesspriorityboost)
  and [SetProcessPriorityBoost](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-setprocesspriorityboost)
  expose descriptive disable-boost flags. Both start false. A process
  setter accepts only the current-process pseudo handle and sets the
  default for new workers while replacing every existing live thread's
  flag, even suspended or without an open reference. A thread setter
  affects only its target, without changing the process default;
  a subsequent process setter replaces the override. Exited workers'
  flags remain frozen and readable through retained handles; closed
  handles cannot query them. Setters interpret a nonzero low DWORD as
  disabled, ignoring upper bits; getters write exactly one DWORD BOOL
  (0 or 1) to a complete writable span and preserve adjacent bytes.
  Invalid handles fail with error 6, invalid arguments or spans with 87.
  All four return 1 on success, 0 on failure; success preserves last
  error. No dynamic priority calculation, runnable-state, clock,
  accounting or schedule change, and no host priority interfaces.
- With `--win32-threads`, the class-zero memory-priority subset of
  [GetThreadInformation](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-getthreadinformation),
  [SetThreadInformation](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-setthreadinformation),
  [GetProcessInformation](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-getprocessinformation)
  and [SetProcessInformation](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-setprocessinformation)
  accepts only the documented
  [MEMORY_PRIORITY_INFORMATION](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/ns-processthreadsapi-memory_priority_information)
  record: a single little-endian DWORD 1..5, initially 5.
  Class and size use the low DWORD, with class 0 and size exactly 4.
  The process target is the current-process pseudo handle; thread
  targets use current-thread or a retained issued handle. In this
  bounded descriptive model the process setting supplies the default
  for new and inherited live threads, including suspended workers and
  workers with closed references. A thread setter records an explicit
  independent value even if it equals the current default; later process
  changes leave explicit overrides alone. Exited threads retain the last
  recorded value, readable through valid retained handles; they cannot
  be modified. Checked readable/writable spans and valid values are
  required before changing or publishing a record. Errors are 6 (wrong
  handle) and 87 (other class, size, value or span); success returns 1
  and preserves last error. All other information classes are rejected.
  These metadata values do not alter allocation, residency, page
  trimming, memory permissions, CPU priority, scheduling, or host state.
- With `--win32-threads`,
  [GetThreadGroupAffinity](https://learn.microsoft.com/windows/win32/api/processtopologyapi/nf-processtopologyapi-getthreadgroupaffinity),
  [SetThreadGroupAffinity](https://learn.microsoft.com/windows/win32/api/processtopologyapi/nf-processtopologyapi-setthreadgroupaffinity)
  and [SetThreadAffinityMask](https://learn.microsoft.com/windows/win32/api/winbase/nf-winbase-setthreadaffinitymask)
  expose the same fixed single logical processor as synthetic CPUID
  and the memory opt-in's topology queries. The x64 GROUP_AFFINITY
  record is exactly 16 bytes: QWORD mask 1, WORD group 0, three zero
  reserved WORDs. The group setter accepts that complete record only,
  snapshots it before writing an optional previous-affinity record,
  and permits input/output aliases. The legacy setter accepts only
  the full QWORD mask 1 and returns the previous mask 1. Null optional
  previous output is allowed; invalid mandatory pointers, short
  spans and unsupported masks, groups or reserved fields return zero
  and error 87 without writing. Current-thread and issued worker
  handles use the same lifetime rules as relative priority (error 6
  on invalid handles or a setter targeting an exited worker).
  Successful calls preserve last error. Since the only supported
  affinity is unchanged, no scheduling, priority, clock, processor
  migration or host-affinity operation is introduced.
- With `--win32-threads`,
  [GetThreadIdealProcessorEx](https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-getthreadidealprocessorex),
  [SetThreadIdealProcessorEx](https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-setthreadidealprocessorex)
  and [SetThreadIdealProcessor](https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-setthreadidealprocessor)
  expose the sole synthetic processor as the fixed ideal. The exact
  four-byte PROCESSOR_NUMBER has WORD group 0, BYTE number 0 and
  BYTE reserved 0. The Ex setter snapshots that complete record
  before an optional previous-record write (including aliases);
  the getter requires a writable complete record. The legacy
  setter uses the low DWORD: 0 sets the only possible preference,
  and the Win64 SDK MAXIMUM_PROCESSORS value 64 queries it. Both
  return the previous processor 0 or the failure sentinel
  0xffffffff. Ex forms use BOOL return values. Invalid records,
  processor numbers and required/short pointers fail with error
  87 and no output. Queries accept a retained exited-worker handle;
  setters require a live thread (error 6 on invalid handles or a
  halted setter target). Success preserves last error. These hints
  introduce no new affinity, priority or host scheduling behavior.
- With `--win32-threads`, the first bounded
  [CreateToolhelp32Snapshot](https://learn.microsoft.com/en-us/windows/win32/api/tlhelp32/nf-tlhelp32-createtoolhelp32snapshot)
  subset accepts the low-DWORD flags 2 (process), 4 (thread) or 6
  (both); the PID argument is ignored for these categories. A snapshot
  contains only the one synthetic guest process and its live cooperative
  thread IDs and descriptive base priorities in creation order, including
  blocked and suspended threads and those whose ordinary thread handles
  have been closed. Already halted threads are excluded. The immutable
  inventory is independent of later creation, priority changes, exit or
  handle close. There are at most 16 live snapshots, with nonrecycled
  numeric handles in [0x11000,0x20000).
  [Thread32First/Next](https://learn.microsoft.com/en-us/windows/win32/api/tlhelp32/ns-tlhelp32-threadentry32)
  return an exact 28-byte THREADENTRY32: size, ID and owner PID,
  captured descriptive thread base priority, zero obsolete fields
  and priority delta.
  [Process32First/Next](https://learn.microsoft.com/en-us/windows/win32/api/tlhelp32/ns-tlhelp32-processentry32)
  and their W forms write exact 304-byte ANSI or 568-byte UTF-16
  x64 records respectively. The sole process has the existing synthetic
  PID, captured live-thread count and process-class base priority,
  zero parent/obsolete fields and the fixed module basename fixture.exe
  with a terminated zero-padded name. No real process, module, heap or
  host inventory is exposed and no priority scheduler is added.
  Both families require a readable DWORD dwSize equal to the full
  modeled structure and a complete writable record. First starts or
  restarts its category; Next requires a preceding successful First.
  The process cursor is shared by the ANSI/W variants, but independent
  from thread traversal. Missing category, unstarted Next or exhaustion
  fails with 18; invalid handle 6; bad record or unsupported creation
  flags 87; exhausted snapshot table 8. Creation fails with
  INVALID_HANDLE_VALUE; enumeration failures return zero without
  touching output or cursor. Successful operations preserve last error.
  CloseHandle releases the snapshot via its own handle namespace;
  snapshots are not waitable or duplicable. There is no inheritance,
  host access or cross-process enumeration.
- With both `--win32-threads` and `--win32-module`, snapshots also
  accept flag 8 (SNAPMODULE), alone or combined with 2 and/or 4.
  A module-bearing snapshot requires low-DWORD PID zero or the synthetic
  process ID; other PIDs fail with 87. Process/thread-only behavior is
  unchanged. The snapshot captures the one mapped synthetic PE's actual
  base and declared image extent, including relocation, with no additional
  DLLs or host modules. [Module32First/Next](https://learn.microsoft.com/en-us/windows/win32/api/tlhelp32/nf-tlhelp32-module32first)
  and their W forms write exact 568-byte ANSI or 1080-byte UTF-16
  [x64 MODULEENTRY32 records](https://learn.microsoft.com/en-us/windows/win32/api/tlhelp32/ns-tlhelp32-moduleentry32)
  (base and HMODULE both the image base, DWORD image size, PID, obsolete
  module ID 1, descriptive use counts 0xffff, fixed zero-padded basename
  and path at their respective offsets). The shared ANSI/W module cursor
  is separate from process/thread traversal. The same checked dwSize,
  complete record write, failure/last-error and close conventions apply.
  There is no 32-bit module snapshot, heap inventory, inheritance or
  cross-process enumeration.
- With both `--win32-threads` and `--win32-memory`,
  [`SetThreadDescription`](https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-setthreaddescription)
  and [`GetThreadDescription`](https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-getthreaddescription)
  attach a bounded WCHAR sequence to the same current-thread pseudo-handle
  or issued, unclosed worker handle. Each thread starts with an empty
  description, including suspended workers. The setter snapshots at most
  1,023 nonzero 16-bit code units followed by a readable NUL; it stores
  the exact units without consulting a host encoding. Replacement or
  clearing affects only that thread; terminated workers retain their
  metadata until the synthetic run ends and their unclosed handles
  remain queryable. The getter checks a complete writable eight-byte
  output first, allocates a separately owned fixed local-memory block
  containing the exact description and terminator, then publishes the
  guest pointer. Each successful query transfers that copy to the caller
  for LocalFree; editing or freeing a copy never changes the saved
  description. Return values are 32-bit HRESULTs (0 on success,
  0x80070006 invalid handle, 0x80070057 invalid buffer or missing
  terminator/over-limit, 0x8007000E allocation exhaustion); failures
  leave the output and stored description unchanged. Neither service
  changes the guest's last-error value. Thread access rights, host
  names, cross-process handles and native thread APIs are not modelled.
- With `--win32-threads`,
  [`GetThreadTimes`](https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-getthreadtimes)
  accepts a current-thread pseudo-handle or issued, unclosed worker
  handle and four separate writable eight-byte FILETIME outputs.
  The fifth argument (user time) is read from the Win64 stack.
  The synthetic epoch is 1970-01-01 UTC, not the host wall clock:
  creation and termination timestamps add ten 100-ns units per
  virtual microsecond. The live exit timestamp is deterministically
  zero, and termination freezes the timestamp even if other threads
  continue. The kernel duration is zero because no separate kernel
  execution mode is modelled. User duration counts ten 100-ns units
  per dispatch started by that thread, including synthetic service
  dispatches/retries and a faulting instruction attempt, but never
  idle clock jumps, time spent suspended/blocked, or other threads'
  dispatches. Queries of the current thread include their own dispatch.
  Converted values saturate at the maximum uint64. Invalid handles
  return 0 and set error 6; null, overlapping or unwritable output
  spans return 0 and set error 87 without writing any output. Successful
  queries return 1 and preserve last error. These are deterministic
  timing estimates, not measured host CPU time or Windows scheduling.
- With `--win32-threads`,
  [`GetProcessTimes`](https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-getprocesstimes)
  accepts only the current-process pseudo-handle and uses the same
  checked FILETIME outputs and fifth stack argument as GetThreadTimes.
  Creation uses the initial thread's creation tick. User duration sums
  every recorded thread's dispatch count, including terminated workers
  whose handles have been closed. Kernel duration is zero, and idle
  clock jumps never contribute. The synthetic exit timestamp remains
  zero until every recorded thread has terminated, then reports the
  last termination tick. No external process, host CPU-time or
  process-access-rights query is implemented.
- With `--win32-threads`,
  [`GetProcessHandleCount`](https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-getprocesshandlecount)
  accepts only the current-process pseudo-handle and writes exactly one
  DWORD. It counts the live issued thread and Toolhelp snapshot references
  plus, when enabled, ordinary synchronization references and virtual
  file, directory, mapping and search references. Distinct aliases count
  separately; a worker's wait registration does not count again. Exhausted
  searches and exited workers retain their references until closed; closed
  handles, pseudo-handles, borrowed module identities, standard-handle
  slots, mapped view addresses, allocation pointers and device resources
  are not additional kernel references. Invalid process handles return
  0/error 6; null, short, split or unwritable result spans return 0/error
  87. Success returns 1 and preserves last error. This is the synthetic
  process's handle ledger, not the host's executive object inventory.
- With `--win32-threads`,
  [`GetProcessIoCounters`](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-getprocessiocounters)
  recognizes only the current-process pseudo-handle and publishes an exact
  48-byte [IO_COUNTERS](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-io_counters)
  record: six unsigned QWORDs in SDK order, read/write/other operation
  counts followed by read/write/other byte counts. With an explicit
  virtual file table, each successfully published synchronous ReadFile
  call increments its read-operation count once and adds the actual
  transferred byte count. Successful zero-length and sequential EOF
  completions count as operations with zero bytes; rejected explicit
  EOF, malformed/overlapping spans and other failures do not count.
  Positioned reads and aliases share the process ledger; closure, seek,
  reopen and thread exit do not erase it. Read previews, direct Python
  table access, file queries, directory search and mapped views are not
  ReadFile completions. No write or other I/O categories are modelled
  here; those fields are zero, as is the whole record without a file
  table. Counts saturate independently at uint64. Invalid handles return
  0/error 6; invalid exact output spans return 0/error 87 without
  publication; success returns 1 and preserves last error.
  [`GetThreadIOPendingFlag`](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-getthreadiopendingflag)
  accepts a current-thread pseudo-handle or issued unclosed worker handle
  and writes one DWORD zero (FALSE). Even the positioned ReadFile path
  completes synchronously. An ordinary wait, suspension or retained
  exited worker is not pending I/O. It follows the same handle/output
  validation and last-error convention. No host or asynchronous I/O
  manager is consulted.
- With `--win32-threads`,
  [`QueryThreadCycleTime`](https://learn.microsoft.com/en-us/windows/win32/api/realtimeapiset/nf-realtimeapiset-querythreadcycletime)
  accepts a current-thread pseudo-handle or issued unclosed worker
  handle, including a retained exited worker.
  [`QueryProcessCycleTime`](https://learn.microsoft.com/en-us/windows/win32/api/realtimeapiset/nf-realtimeapiset-queryprocesscycletime)
  accepts only the current-process pseudo-handle. Both write exactly
  one unsigned QWORD. The synthetic cycle unit is one recorded guest
  dispatch, including the query's dispatch when called from guest code;
  the process sum retains closed-worker history. Idle jumps, time spent
  blocked while another thread runs and external clock edits do not
  add cycles to that thread. The raw count saturates at uint64
  independently of FILETIME scaling. Invalid handles return 0/error 6;
  invalid exact output spans return 0/error 87 without writing the
  output. Success returns 1 and preserves last error. These are not
  physical CPU counters or an elapsed-time conversion; no host sampling
  or separate kernel execution occurs.
- With `--win32-threads`,
  [`GetSystemTimes`](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-getsystemtimes)
  accepts three independently optional eight-byte FILETIME output
  records (idle, kernel and user). The scheduler accounts for the
  actual positive time jump when every runnable thread is blocked and
  it advances to the next deadline, independently of the wrapping
  CPU clock. External edits, ordinary dispatches, yields and blocked
  time while another thread runs are not idle jumps. Ten 100-ns units
  are counted per jumped microsecond, and user time is the same sum of
  recorded dispatches reported by GetProcessTimes, including closed
  worker histories and the current query's dispatch. Because there is
  no distinct kernel execution or other guest process, kernel time
  equals idle time here (the public API includes idle in kernel time).
  Converted counts saturate independently at uint64. All present
  output spans are preflighted and must be disjoint; invalid pointers
  return 0/error 87 without writing, success returns 1 and preserves
  last error, even with no requested outputs. No host CPU accounting
  or multiprocessor sampling is performed.
- With `--win32-threads`,
  [`GetCurrentProcess`](https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-getcurrentprocess)
  returns the 64-bit current-process pseudo-handle (-1) and
  [`GetCurrentProcessId`](https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-getcurrentprocessid)
  returns the fixed synthetic PID. [`GetProcessId`](https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-getprocessid)
  recognizes only that pseudo-handle;
  [`GetProcessIdOfThread`](https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-getprocessidofthread)
  recognizes the current-thread pseudo-handle or an issued, unclosed worker
  handle. Both kinds of query return the same synthetic PID. Process and
  thread handles cannot be substituted for each other; the process
  pseudo-handle cannot be closed or waited on in this model.
  No host identity is consulted, and no other processes, process creation,
  real process handles, access rights or host process services are exposed.
- [`GetLastError`](https://learn.microsoft.com/windows/win32/api/errhandlingapi/nf-errhandlingapi-getlasterror)
  and [`SetLastError`](https://learn.microsoft.com/windows/win32/api/errhandlingapi/nf-errhandlingapi-setlasterror)
  under `--win32-threads` access a little-endian DWORD in the calling
  thread's synthetic TEB at offset 0x68. This slot starts at zero in each
  thread and follows its GS base across scheduling; a worker does not
  inherit its creator's value. `SetLastError` takes the low 32 bits.
  Invalid handles in `GetThreadId`, `GetExitCodeThread`, `GetProcessId`
  and `GetProcessIdOfThread` set
  `ERROR_INVALID_HANDLE` (6); a null or unwritable exit-code pointer sets
  the synthetic `ERROR_INVALID_PARAMETER` (87). Successful queries leave
  the error slot alone. Event, mutex, semaphore, waitable timer and wait
  operations use that same slot on failure when both thread and wait-object
  services are enabled (except known wait-object handle closure).
  Read-only virtual file services use it when the virtual-file option
  joins the thread services, including invalid file-handle closure and
  ambiguous successful seeks. Most other services remain outside
  this error path; the separate KernelX
  experiment and host error state are unchanged.
- There is no parallelism, priority or preemption inside an instruction. A
  thread that spins without yielding only makes progress at quantum
  boundaries; if every unfinished thread is blocked and no deadlines remain,
  the run stops with a deadlock error rather than spinning the blocked call.

## Synthetic main module queries

- With `--win32-module` (included in `--win32-all`), the guest can
  retrieve the identity of the one mapped PE. The fixed synthetic
  path `Xpider\fixture.exe` and basename `fixture.exe` are the same
  constants used for the loader list and image path in ProcessParameters;
  a caller-supplied command line does not alter them.
  [GetModuleHandleW](https://learn.microsoft.com/windows/win32/api/libloaderapi/nf-libloaderapi-getmodulehandlew)
  accepts a null name or any of the exact case-folded synthetic names
  (including the fixed absolute alias C:\Xpider\fixture.exe) and
  returns the actual (possibly relocated) nonzero image base. The
  lookup reads up to 260 UTF-16 code units including NUL. No path search,
  DLL names, aliases from unrelated directories, extension inference,
  real loader or host process is consulted. Missing names return 0/126,
  invalid strings 0/87.
  [GetModuleHandleA](https://learn.microsoft.com/windows/win32/api/libloaderapi/nf-libloaderapi-getmodulehandlea)
  exposes the same identity using a bounded single-byte name (260 bytes
  including NUL). Matching uses ASCII case-insensitive comparison
  of the fixed names; non-ASCII bytes do not match, and no host code
  page or locale is used. It reads through the actual one-byte NUL,
  not a WCHAR, and shares the same missing-name and invalid-span rules.
- [GetModuleHandleExW](https://learn.microsoft.com/windows/win32/api/libloaderapi/nf-libloaderapi-getmodulehandleexw)
  accepts only UNCHANGED_REFCOUNT (2) or UNCHANGED_REFCOUNT|FROM_ADDRESS (6)
  in the low DWORD. The latter resolves addresses inside the declared
  image extent, not the service arena, stack or any other module.
  It writes one checked eight-byte handle, returns 1 for success or
  0 for failure; a valid output receives zero on failure. Invalid
  flags or output 87, missing module/address 126. Name input is read
  before publishing the result, including when it overlaps the output.
  [GetModuleHandleExA](https://learn.microsoft.com/windows/win32/api/libloaderapi/nf-libloaderapi-getmodulehandleexa)
  uses the same flags and checked handle output, but reads its optional
  name as single-byte text; FROM_ADDRESS is identical in A and W.
  PIN and reference-counting forms are not implemented.
- [GetModuleFileNameW](https://learn.microsoft.com/windows/win32/api/libloaderapi/nf-libloaderapi-getmodulefilenamew)
  accepts zero or that same image-base handle. The capacity uses the
  low DWORD in UTF-16 code units. A sufficient capacity writes the
  terminated synthetic path and returns its length without NUL. A short
  nonzero capacity writes at most capacity-1 code units and the NUL,
  returns capacity and sets optional last error 122; zero capacity
  returns 0/122 without writing. Only the exact output span is checked
  and no suffix is changed. Invalid output returns 0/87, unknown
  handles 0/126. Successful untruncated queries preserve last error.
  [GetModuleFileNameA](https://learn.microsoft.com/windows/win32/api/libloaderapi/nf-libloaderapi-getmodulefilenamea)
  gives the exact fixed ASCII path with capacity in bytes including NUL.
  Its short-buffer return/last-error convention matches the W form but
  it writes only the selected single-byte prefix and terminator. The
  name and path agree with the corresponding ANSI Toolhelp module record.
  A nonzero image base is required by this opt-in service.
  These are synthetic data queries only: no DLL loading, symbol resolution,
  reference counting, unloading or host paths are provided.

- [QueryFullProcessImageNameA/W](https://learn.microsoft.com/windows/win32/api/winbase/nf-winbase-queryfullprocessimagenamew)
  accepts only the current-process pseudo-handle and flags DWORD zero.
  The absolute DOS projection is the single synthetic name
  `C:\Xpider\fixture.exe`: it adds the fixed virtual drive to the
  existing module identity, independently of VFS opt-in, current
  directory, command line or mapped base. The existing relative
  module/PEB/Toolhelp spellings are unchanged; both module handle
  lookup variants accept this one exact case-insensitive alias too.
  Input capacity comes from a complete readable/writable DWORD in
  bytes (A) or WCHAR units (W). On success, the full terminated path
  and count excluding NUL are published only after both disjoint
  actual output spans are checked. Insufficient capacity fails
  0/122 without changing either output; invalid process 0/6,
  invalid flags or pointers/spans/overlap 0/87. Success retains last
  error. The path is descriptive only, not a promise of an existing
  virtual file. Native paths and host or remote processes are absent.

- [GetModuleBaseNameW](https://learn.microsoft.com/windows/win32/api/psapi/nf-psapi-getmodulebasenamew)
  and [GetModuleFileNameExW](https://learn.microsoft.com/windows/win32/api/psapi/nf-psapi-getmodulefilenameexw),
  their A versions and K32 aliases, return respectively the fixed
  synthetic basename and existing synthetic path. Only the current
  process pseudo-handle and null or exact main-image module handle are
  accepted. The low DWORD capacity counts bytes (A) or UTF-16 code
  units (W). This subset always writes the selected prefix and one NUL
  for a positive capacity, returning the number of characters actually
  copied, excluding NUL, without changing last error. In particular a
  capacity of one writes only the terminator and returns zero. This
  deterministic truncation convention is not the capacity/122 return
  of GetModuleFileName. Zero capacity returns 0/122 without writing,
  invalid process 0/6, unknown module 0/126, and invalid arguments or
  incomplete output spans 0/87. Only the exact written span is checked;
  no extra suffix, host filesystem or other process is accessed.

- [GetModuleInformation](https://learn.microsoft.com/windows/win32/api/psapi/nf-psapi-getmoduleinformation)
  and its K32 alias return one Win64 [MODULEINFO](https://learn.microsoft.com/windows/win32/api/psapi/ns-psapi-moduleinfo):
  QWORD actual image base, DWORD PE SizeOfImage, four zero padding
  bytes and QWORD relocated PE entry point. The current process
  pseudo-handle and exact image-base HMODULE are the only identities
  accepted. The low DWORD capacity must be at least 24; only the
  actual 24-byte record is written, in one complete writable span.
  Short capacity returns 0/122, invalid process 0/6, unknown module
  0/126, invalid arguments or span 0/87. The record is fixed at service
  binding, not derived from host modules or later memory contents.
- [EnumProcessModules](https://learn.microsoft.com/windows/win32/api/psapi/nf-psapi-enumprocessmodules)
  and [EnumProcessModulesEx](https://learn.microsoft.com/windows/win32/api/psapi/nf-psapi-enumprocessmodulesex)
  and their K32 aliases report an inventory containing exactly that
  PE32+ module. The Ex filter uses the fifth Win64 argument:
  DEFAULT (0), 64BIT (2) and ALL (3) select the one module; 32BIT (1)
  selects none. The low DWORD capacity is in bytes. The mandatory
  four-byte required-size output receives 8 or 0; a complete
  eight-byte HMODULE is written only if selected and capacity is at
  least eight bytes. No partial handle or trailing bytes are written;
  a successful size-only probe does not touch the array pointer.
  Both output spans must be fully writable and disjoint when a handle
  is published. Invalid filter, size or output returns 0/87 before
  either output is written; invalid process 0/6. All successes
  preserve optional last error. These three calls are bound under
  psapi.dll and their named K32 counterparts under kernel32.dll,
  without requiring the thread scheduler. Imported service stubs
  are not mapped DLLs and do not enter the inventory.

## Explicit process environment

- With `--win32-environment`, `GetCommandLineW()` returns the same
  read-only UTF-16LE address exposed through ProcessParameters.
  `GetCommandLineA()` returns a distinct permanent read-only ASCII
  projection of the explicit creation string, with one terminating byte.
  It is mapped on first successful request at `0x7FF700220000`, covering
  only the actual content; all later calls reuse the same owned mapping.
  A nonrepresentable string returns 0/error 1113 without allocating
  or substituting characters. Occupied spans or quota exhaustion return
  0/error 8; detection of a removed or replaced owned mapping returns
  0/error 87. The wide address, PEB and environment copies remain
  independent; neither free-environment API accepts this pointer.
  Success preserves last error. This is a deterministic subset of the
  [public command-line API](https://learn.microsoft.com/en-us/windows/win32/api/processenv/nf-processenv-getcommandlinea),
  not an ANSI code-page converter or command-line parser.
  Initial
  variables are explicit, copied at setup and sorted in the existing
  double-NUL-terminated PEB buffer. Command line and environment together
  must initially fit the reserved 4 KiB process-string region. Duplicate names under
  Unicode case folding are rejected (a deterministic synthetic comparison,
  not a claim about Windows ordinal collation); the host is never consulted.
  `GetEnvironmentVariableW(name, output, capacity)` looks up a valid
  nonempty variable name and writes a terminated value, returning the
  number of UTF-16 code units excluding NUL. Empty values return 0 and
  clear optional thread last error; absent names return 0 with error 203.
  A short capacity, including zero, returns the required units including
  NUL without writing. `ExpandEnvironmentStringsW(source, output, capacity)`
  substitutes percent-delimited names once, with the same case folding;
  unknown names, empty percent pairs and unmatched percent signs remain
  literal. Values are not recursively expanded and no shell syntax runs.
  It returns units including NUL, both for success and size queries.
  Input and expanded output are each bounded to 64 KiB including NUL.
  DWORD capacities use the low half of the ABI argument. Both services
  snapshot valid UTF-16 input and check the whole actual output before
  writing; expansion rejects overlapping source/output spans, and invalid
  pointers or names return 0/error 87. Over-limit expansion returns
  0/error 8. Other successful results preserve optional thread last error.
  The public [query](https://learn.microsoft.com/en-us/windows/win32/api/processenv/nf-processenv-getenvironmentvariablew)
  and [expansion](https://learn.microsoft.com/en-us/windows/win32/api/processenv/nf-processenv-expandenvironmentstringsw)
  APIs inform the bounded ABI. `GetEnvironmentStringsW()` allocates a
  separate exact read-only, non-executable copy of the same key-sorted
  UTF-16 block, including two terminating NUL code units even when empty.
  `GetEnvironmentStringsA()` projects the entire current block into
  strict ASCII, including the double byte NUL. Unlike Windows' OEM code
  page, this deterministic subset returns 0/error 1113 if any name or
  value is unrepresentable, before allocating a slot.
  Up to 32 live copies across both encodings occupy distinct slots in a synthetic 2 MiB arena
  (base `0x7FF700000000`); each slot is 64 KiB, but only the actual content
  is mapped. Occupied spans are skipped and the guest memory quota applies.
  `FreeEnvironmentStringsA/W(pointer)` accepts only a live exact copy base
  with the matching encoding;
  it releases that mapping, not the PEB buffer or any other copy. Addresses
  may be reused after release. Mapping ownership is checked before unmapping.
  Earlier snapshots survive mutations, including changes to non-ASCII values.
  Exhaustion returns 0/error 8; an invalid free returns 0/error 87; both
  successful operations preserve optional thread last error. See the public
  [enumeration](https://learn.microsoft.com/en-us/windows/win32/api/processenv/nf-processenv-getenvironmentstringsw)
  and [release](https://learn.microsoft.com/en-us/windows/win32/api/processenv/nf-processenv-freeenvironmentstringsw)
  APIs. `SetEnvironmentVariableW(name, value)` creates or replaces a
  synthetic variable, or removes it when the value pointer is null. A valid
  non-null empty string stores an empty value. Updates use the same case
  folding, preserve existing name spelling and treat deleting an absent name
  or assigning an identical value as a successful no-op. Both input strings
  are read before any change, including when a source lies in the current
  block. An actual update builds a checked block of at most 4,096 entries
  and 64 KiB, including the final terminator, then installs a new exact
  read-only non-executable mapping and updates the checked Environment
  pointer in ProcessParameters. Two alternating 64 KiB slots starting at
  `0x7FF700200000` bound the allocation; both old and new exact blocks must
  fit the guest quota until publication. The original startup mapping is
  permanent because it also holds the command line; subsequent current-block
  mappings are released with their ownership token. Existing enumeration
  copies keep their original bytes and extents; only newly obtained copies
  reflect the change. Lookup, expansion and direct reads through the current
  PEB pointer see the new block. Invalid UTF-16, names or pointer binding
  return 0/error 87; exhaustion returns 0/error 8. Success returns 1 and
  preserves optional thread last error. See the public
  [setter](https://learn.microsoft.com/en-us/windows/win32/api/processenv/nf-processenv-setenvironmentvariablew).
  [SetEnvironmentStringsW](https://learn.microsoft.com/en-us/windows/win32/api/processenv/nf-processenv-setenvironmentstringsw)
  additionally replaces the complete process-local environment in one
  transaction. Read one exact contiguous UTF-16LE block through the
  first double NUL, including two NUL code units for an empty block.
  Each entry must have a nonempty name and an equals delimiter; the
  value may be empty or contain further equals signs. Input order is
  arbitrary; names retain the supplied spelling and the published
  block is sorted by the existing encoder. Reject duplicate
  case-folded names, invalid Unicode, malformed or split spans with
  error 87, and exhaustion of the 64 KiB/4,096-entry budget with
  error 8. Bytes after the terminator are not read or published.
  All parsing completes before the same checked Environment pointer
  update, ownership rollback and quota admission used by individual
  setters. A matching environment is a successful no-op. A readable
  old owned copy or suffix of the current immutable block can be
  the source; copies remain independently owned and immutable.
  Success returns 1, retains last error and changes only the synthetic
  process environment, never host or other process variables.
  The [A query](https://learn.microsoft.com/en-us/windows/win32/api/processenv/nf-processenv-getenvironmentvariablea),
  [A expansion](https://learn.microsoft.com/en-us/windows/win32/api/processenv/nf-processenv-expandenvironmentstringsa)
  and [A setter](https://learn.microsoft.com/en-us/windows/win32/api/processenv/nf-processenv-setenvironmentvariablea)
  use the same live environment and mutation transaction, with a strict
  ASCII projection rather than Windows code-page conversion. Inputs and
  output are bounded to 32,768 bytes including NUL, matching the wide
  code-unit budget. Capacities and successful return counts are bytes:
  query excludes its terminator, expansion includes it, and both short
  probes include it without writing. Non-ASCII input fails with error 87;
  a non-ASCII selected value or expanded result fails with error 1113
  even on a size probe. No replacement characters or partial output are
  written. An unknown name follows the existing missing/literal policy.
  The A setter uses the same unicode case folding, UTF-16 block, quota,
  pointer binding and snapshot ownership as its W counterpart. Wide
  lookup, expansion and older wide copies remain unchanged. No ANSI
  command-line or environment-block allocation, host code page, shell
  evaluation, other process or host variable access is modeled.
- The same opt-in adds [GetStartupInfoW](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-getstartupinfow)
  and its A form. Each writes the exact 104-byte x64 creation record:
  cb=104, other fields and padding zero. This headless synthetic process
  has no desktop, title, window settings, inherited handles or flags.
  There are no string pointers, so the two encodings yield identical
  bytes. A bad output span sets optional error 87 without writing, and
  the VOID callback returns no status. A successful write preserves error.
- [GetStdHandle](https://learn.microsoft.com/en-us/windows/console/getstdhandle),
  [SetStdHandle](https://learn.microsoft.com/en-us/windows/console/setstdhandle)
  and [SetStdHandleEx](https://learn.microsoft.com/en-us/windows/win32/api/processenv/nf-processenv-setstdhandleex)
  expose three process-wide guest-only QWORD slots in ProcessParameters
  at offsets 0x20, 0x28 and 0x30, initially zero. Selectors use the low
  DWORD (-10 input, -11 output, -12 error). Values are opaque 64-bit bits;
  the get/set operations do not validate or create underlying objects.
  SetStdHandleEx optionally returns the previous QWORD in a checked
  writable span disjoint from all three slots. Both writes are checked
  before publication. A successful setter returns 1; valid getters
  return the current slot, including NULL, and preserve last error.
  Invalid selectors, bindings or output spans set optional error 87;
  getters return INVALID_HANDLE_VALUE and setters return 0.
  Replacing a slot does not close the old value, and closing an object
  does not clear a cached slot. Existing synthetic file operations
  still validate the actual handle independently. Changes to these slots
  do not change the startup snapshot. No host descriptor, native console,
  pipe or interprocess redirection is supported.

## Explicit UTF-8 text conversion

- Under `--win32-environment`, the named
  [MultiByteToWideChar](https://learn.microsoft.com/windows/win32/api/stringapiset/nf-stringapiset-multibytetowidechar)
  and [WideCharToMultiByte](https://learn.microsoft.com/windows/win32/api/stringapiset/nf-stringapiset-widechartomultibyte)
  services accept **only** explicit CP_UTF8 (65001), converting between
  UTF-8 bytes and little-endian UTF-16 code units. They consume the fifth
  and sixth, or fifth through eighth, arguments from the Win64 guest
  stack. This does not change the existing strict ASCII projections of
  the A environment/file APIs. No ACP, OEMCP, host locale, normalization
  or best-fit mapping is implemented.
- Counts and flags use their low DWORD, from checked unsigned guest
  register/stack values. A positive signed input count selects exactly
  that many bytes (MB) or UTF-16 code units (WC), including any embedded
  zero. The low DWORD 0xffffffff (-1) scans through the first terminator
  at the source's own code-unit alignment and includes it in the
  converted result and count. Zero/other negative counts, incomplete
  terminators and inputs larger than 65,536 bytes are rejected. The
  complete consumed input must belong to one readable mapping. UTF-16
  supplementary characters count as two code units; the explicit
  counted form does not add a terminator. All Unicode scalar values are
  supported, including BOMs and noncharacters, without normalization.
- Zero flags substitute U+FFFD for malformed input using deterministic
  [Unicode maximal-subpart replacement](https://unicode.org/versions/Unicode17.0.0/core-spec/chapter-3/).
  MB_ERR_INVALID_CHARS (8) and WC_ERR_INVALID_CHARS (0x80) instead
  reject any malformed source with 1113; other flags return 1004.
  The two WC default-character pointers must both be null. Unsupported
  code pages and invalid inputs return 87. This is a bounded synthetic
  subset, not an assertion of identical replacement grouping on all
  Windows versions.
- A zero output capacity returns the exact required units without
  accessing the output pointer. Positive capacity must be sufficient;
  a short capacity returns 0/122 with no partial output. Validate
  the complete nonwrapping actual output span and reject any overlap
  with the consumed source span before publishing; unused capacity is
  not accessed. Invalid pointers/overlap return 0/87, and all successes
  preserve optional last error. No host files, code pages or text
  services are consulted.

- [IsValidCodePage](https://learn.microsoft.com/windows/win32/api/winnls/nf-winnls-isvalidcodepage)
  reports only explicit CP_UTF8, preserving last error for both outcomes.
  [GetCPInfo](https://learn.microsoft.com/windows/win32/api/winnls/nf-winnls-getcpinfo)
  and [GetCPInfoExA/W](https://learn.microsoft.com/windows/win32/api/winnls/nf-winnls-getcpinfoexw)
  expose its fixed metadata in exact 20-, 284- or 544-byte records:
  maximum four bytes per character, descriptive '?' default byte,
  zero lead-byte array, zero padding, and for extended records the
  U+FFFD replacement code unit, DWORD 65001 and fixed NUL-padded
  ASCII/UTF-16LE name "UTF-8". These are synthetic values, not a
  localized system NLS table; the default-pointer restrictions and
  replacement rules of the existing conversion functions are unchanged.
  Code-page and reserved flags are checked low DWORDs, extended flags
  must be zero. All output bytes are checked before writing, including
  padding; malformed spans or unsupported identifiers/flags return
  zero/87 and successful queries preserve last error. ACP/OEM aliases
  are not resolved, and no new conversion or host locale is exposed.

- [GetTempPathW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-gettemppathw)
  and its [A alias](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-gettemppatha)
  select the first nonempty value of the current explicit environment
  in TMP, TEMP, USERPROFILE order (case-insensitive names); otherwise
  use the fixed synthetic Windows directory. Both mutation forms
  therefore affect subsequent queries, without changing old owned
  environment copies. The bounded profile admits ordinary already
  absolute C: drive paths, normalizes slash separators and ensures
  one final backslash, preserving spelling. It rejects a malformed
  selected path rather than silently choosing a lower-priority one,
  including relative paths, other drives and device/UNC aliases,
  parent/dot components and malformed ordinary components. No
  percent expansion or current-directory interpolation is performed.
  The output is at most 261 UTF-16 code units including its NUL;
  ANSI is exact ASCII or fails with error 1113. Low DWORD capacity
  precedes the output pointer. A shortage (including a zero probe)
  returns the required character count including NUL and writes
  nothing; a sufficient checked output receives the complete path
  and the return count excludes NUL. Unsupported arguments or
  malformed used spans return zero/error 87; successful calls
  preserve last error. This is path metadata only: it does not
  validate file existence, consult the host, create a directory,
  grant access, or implement GetTempPath2 or privilege profiles.

- [LCMapStringW](https://learn.microsoft.com/en-us/windows/win32/api/winnls/nf-winnls-lcmapstringw)
  and its [A alias](https://learn.microsoft.com/en-us/windows/win32/api/winnls/nf-winnls-lcmapstringa)
  admit only the explicit invariant LCID 0x7f and one of LCMAP_LOWERCASE
  (0x100) or LCMAP_UPPERCASE (0x200). The bounded subset uses ASCII
  characters only, as single bytes or UTF-16LE WCHARs, changing only
  the selected alphabetic range; every other admitted code unit,
  including counted NUL, is retained. Non-ASCII or malformed Unicode,
  other locales, linguistic casing, sort keys and code-page aliases
  are unsupported. Low DWORD flags and counts are checked; a positive
  source count reads at most 64 KiB in one span, and any signed negative
  count requests a complete NUL-terminated input within that bound.
  The result includes a consumed terminator and does not append one
  to a counted prefix. Zero output capacity probes the exact required
  character count without accessing the destination; nonzero capacity
  must fit the whole result. A complete source is snapshotted before
  publication, permitting exact in-place mapping or disjoint storage,
  but not partial overlap. No partial output on failure. Invalid
  parameters, source text or spans return 0/87, unsupported flags
  0/1004 and short capacity 0/122. Success returns the exact character
  count and preserves last error. Both fifth/sixth arguments are read
  from the guest stack under the environment opt-in. No host locale,
  normalization, sorting, or ANSI code-page lookup is added.

- [LocaleNameToLCID](https://learn.microsoft.com/en-us/windows/win32/api/winnls/nf-winnls-localenametolcid)
  and [LCIDToLocaleName](https://learn.microsoft.com/en-us/windows/win32/api/winnls/nf-winnls-lcidtolocalename)
  expose just the explicit invariant identity: nonnull pointer to
  one terminating WCHAR (empty string) and LCID 0x7f. Both check
  zero low-DWORD flags. The latter returns 1 for a zero-capacity
  probe or writes exactly two zero bytes and returns 1; counts
  include the terminator. Invalid identifiers, flags, negative
  signed capacities or malformed used spans return 0/error 87 in
  this checked profile. Success preserves last error.
  [IsValidLocaleName](https://learn.microsoft.com/en-us/windows/win32/api/winnls/nf-winnls-isvalidlocalename)
  returns 1 for the readable invariant name and 0 otherwise, with
  no last-error mutation. It reads only the first complete WCHAR.
- [LCMapStringEx](https://learn.microsoft.com/en-us/windows/win32/api/winnls/nf-winnls-lcmapstringex)
  admits that same explicit name, with zero version pointer,
  reserved pointer and sort handle (all full-width arguments).
  Once the identity is resolved, it calls the existing LCMapStringW
  subset for the same flags, counted/terminated text, exact probes
  and checked in-place/disjoint output rules. All five additional
  Win64 stack arguments are snapshotted from one readable span before
  invoking the trusted service; no callback runs if the last slot
  is missing. Other names, null/default locale aliases, neutral
  or custom locale flags, version records, sort handles and
  host-installed locale discovery are not implemented.


## Bounded ordinal text queries

- The same environment opt-in exposes
  [lstrlenA](https://learn.microsoft.com/windows/win32/api/winbase/nf-winbase-lstrlena)
  and [lstrlenW](https://learn.microsoft.com/windows/win32/api/winbase/nf-winbase-lstrlenw).
  Count raw bytes or WCHARs up to the first complete NUL, excluding it;
  null itself returns zero without an access. Surrogate pairs count two
  WCHARs and non-ASCII bytes are not decoded. Non-null invalid or
  unterminated inputs fail with zero/87 in this checked subset.
- [CompareStringOrdinal](https://learn.microsoft.com/windows/win32/api/stringapiset/nf-stringapiset-comparestringordinal)
  compares unsigned numeric WCHAR sequences, then length, following the
  [ordinal algorithm](https://learn.microsoft.com/openspecs/windows_protocols/ms-ucoderef/ba172a49-1971-4448-855e-448f8804127e).
  Counted NULs and isolated surrogates remain raw code units; the
  -1 form stops at the terminator and excludes it. Positive counts
  consume one complete readable span of at most 32,768 WCHARs;
  an explicit zero count accesses no bytes from a checked non-null
  pointer. Case-sensitive comparison accepts every raw WCHAR value.
  With ignore-case set to 1, only ASCII inputs are accepted and the
  ASCII letters are mapped to uppercase; no host uppercase table or
  linguistic normalization is consulted. Return 1/2/3 for less,
  equal or greater, preserving optional last error; invalid counts,
  non-ASCII ignore-case, bad pointers or unsupported BOOL values
  return 0/87. The fifth argument is read from the guest stack.
- [FindStringOrdinal](https://learn.microsoft.com/windows/win32/api/libloaderapi/nf-libloaderapi-findstringordinal)
  uses the same raw code-unit input and ASCII case subset. Four
  explicit, mutually exclusive flags select first/last occurrence,
  prefix or suffix, returning the index in WCHARs, never a byte or
  decoded scalar offset. Empty search values, implicit zero flags
  and combinations are not implemented. Both the fifth count and
  sixth BOOL are read from the guest stack. Valid searches clear
  optional last error (including no match); no match is DWORD
  0xffffffff, also used with error 87 for malformed arguments and
  1004 for invalid/unsupported flags. Overlap between the read-only
  inputs is harmless. No string content, mappings or host state are
  written, and no host locale or additional code page is exposed.


## Synthetic clock

- With `--win32-clock`, time advances one microsecond per executed
  instruction plus any idle jumps to pending scheduler deadlines.
  `GetTickCount64` returns whole milliseconds
  (`tsc // 1000`); [`GetTickCount`](https://learn.microsoft.com/windows/win32/api/sysinfoapi/nf-sysinfoapi-gettickcount)
  returns the low 32 bits of that value and wraps after `2^32` guest milliseconds.
  `QueryPerformanceCounter` writes `tsc` and `QueryPerformanceFrequency`
  reports 1 MHz, so every timestamp is reproducible.
- [`QueryInterruptTime`](https://learn.microsoft.com/en-us/windows/win32/api/realtimeapiset/nf-realtimeapiset-queryinterrupttime),
  [`QueryInterruptTimePrecise`](https://learn.microsoft.com/en-us/windows/win32/api/realtimeapiset/nf-realtimeapiset-queryinterrupttimeprecise),
  [`QueryUnbiasedInterruptTime`](https://learn.microsoft.com/en-us/windows/win32/api/realtimeapiset/nf-realtimeapiset-queryunbiasedinterrupttime)
  and [`QueryUnbiasedInterruptTimePrecise`](https://learn.microsoft.com/en-us/windows/win32/api/realtimeapiset/nf-realtimeapiset-queryunbiasedinterrupttimeprecise)
  publish the exact eight-byte elapsed count `min(2^64-1, 10*tsc)`,
  in 100 ns units without the UTC origin. The synthetic machine
  remains in its working state, including thread sleeps and scheduler
  idle jumps, so biased/unbiased and coarse/precise results share
  the same microsecond-resolution counter. No hardware interrupt,
  power-state suspension, timer-resolution change or interpolation
  is modeled. The BOOL unbiased query returns 1 on success, or 0
  with optional last error 87 for invalid output; the other three
  have void semantics and diagnose invalid output. Successful calls
  preserve last error and do not advance the clock.
- [`CompareFileTime`](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-comparefiletime)
  compares two fully readable eight-byte records without calendar
  conversion or clock access. This synthetic comparison orders
  unsigned raw FILETIME values across the entire uint64 domain,
  including values outside the conversion domain. The signed LONG
  result -1, 0 or 1 is encoded in the low DWORD of RAX. Identical
  and overlapping input spans are allowed; both are read in full.
  Null or invalid pointers produce a terminal guest diagnostic,
  rather than an invented ordering result. No input is changed.
- [`GetSystemTimeAsFileTime`](https://learn.microsoft.com/windows/win32/api/sysinfoapi/nf-sysinfoapi-getsystemtimeasfiletime)
  and [`GetSystemTimePreciseAsFileTime`](https://learn.microsoft.com/windows/win32/api/sysinfoapi/nf-sysinfoapi-getsystemtimepreciseasfiletime)
  write one little-endian 64-bit UTC FILETIME: `116444736000000000 + 10*tsc`
  (100 ns units, fixed 1970-01-01 UTC origin), saturated to uint64. Both
  use the same synthetic microsecond resolution, not the host clock.
  [`GetSystemTime`](https://learn.microsoft.com/windows/win32/api/sysinfoapi/nf-sysinfoapi-getsystemtime)
  converts that same value into the 16-byte `SYSTEMTIME` layout of eight
  little-endian WORDs: year, month, weekday (Sunday = 0), day, hour,
  minute, second, millisecond. Sub-millisecond time is truncated;
  calendar days follow Gregorian leap-year rules. A 400-year cycle
  reduction handles extreme synthetic FILETIME values without the
  Python date range overflowing (far-future years are an extension of
  this synthetic model, not a claim of Windows calendar conversion).
  All three functions write the complete checked guest span and have
  void semantics (the service ABI returns zero); null or invalid output
  is a terminal synthetic diagnostic, not a partial write or BOOL
  result. No configurable timezone, clock adjustment or physical RTC is modeled.
- [`GetSystemTimeAdjustment`](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/nf-sysinfoapi-getsystemtimeadjustment)
  and [`GetSystemTimeAdjustmentPrecise`](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/nf-sysinfoapi-getsystemtimeadjustmentprecise)
  describe the fixed synthetic clock. Their first two mandatory outputs
  are respectively DWORDs or QWORDs; the third is a DWORD BOOL in both
  forms. Both adjustment and increment are the nominal ten 100-ns
  units per virtual microsecond, with disabled set to 1. This is a
  fixed descriptive value even when periodic adjustment is disabled,
  not a measurement of a hardware timer interrupt. All three complete
  independently writable spans must be disjoint before any output.
  Success returns 1 and preserves last error; malformed, overlapping
  or inaccessible outputs fail with 0 and optional error 87 without
  partial publication. No time synchronization, adjustment setter,
  privileged operation, host clock read or scheduler change is added.
  The result is independent of elapsed dispatches, idle jumps and
  absolute FILETIME saturation.
- [`FileTimeToSystemTime`](https://learn.microsoft.com/windows/win32/api/timezoneapi/nf-timezoneapi-filetimetosystemtime)
  and [`SystemTimeToFileTime`](https://learn.microsoft.com/windows/win32/api/timezoneapi/nf-timezoneapi-systemtimetofiletime)
  convert explicit guest records without consulting or advancing the
  virtual clock. Forward conversion accepts FILETIME below 2^63 and
  truncates sub-millisecond units. Reverse conversion validates the
  documented SYSTEMTIME input years 1601–30827, real Gregorian month/day,
  and hour/minute/second/millisecond bounds; the weekday is ignored.
  The upper part of the forward FILETIME domain converts to dates in
  30828, which are outside the documented reverse input year range.
  Both snapshot the complete input before a checked output write,
  including overlapping spans in this model. Success returns 1;
  invalid fields, high-bit FILETIME, null or invalid spans return 0
  with output unchanged and synthetic last error 87 when thread
  services are enabled. Success preserves last error. These are UTC
  conversions, not time-zone rules, leap seconds or host clock access.
- [`FileTimeToDosDateTime`](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-filetimetodosdatetime)
  and [`DosDateTimeToFileTime`](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-dosdatetimetofiletime)
  project the documented DOS date/time bit fields into the fixed UTC
  calendar. The date WORD holds year offset from 1980, month and day;
  the time WORD holds hour, minute and two-second units. This
  deterministic subset truncates to the preceding even second
  (including 100 ns fractions), without rollover or host timezone
  conversion. Only real Gregorian dates 1980–2107 are accepted;
  reverse conversion reads the low WORD of each Win64 argument and
  rejects invalid dates, hours, minutes or second fields. Forward
  conversion snapshots the complete FILETIME and checks both
  disjoint two-byte output spans before writing, including input
  aliases. Reverse conversion checks the exact eight-byte output.
  Invalid fields or spans return 0 and error 87 without writing;
  success returns 1 and preserves last error. Neither conversion
  observes or advances virtual time. This is a fixed synthetic
  precision rule, not a native Windows filesystem timing guarantee.
- [`GetLocalTime`](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/nf-sysinfoapi-getlocaltime)
  uses the same calendar snapshot as GetSystemTime: the synthetic local
  zone is permanently UTC. [`FileTimeToLocalFileTime`](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-filetimetolocalfiletime)
  and [`LocalFileTimeToFileTime`](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-localfiletimetofiletime)
  copy the exact eight-byte timestamp below 2^63, including all 100 ns
  units, after checking input/output. Identical pointers are rejected;
  distinct overlapping records are snapshotted. Invalid calls return
  zero and error 87 without writing; success returns one and preserves
  last error.
- [`GetTimeZoneInformation`](https://learn.microsoft.com/en-us/windows/win32/api/timezoneapi/nf-timezoneapi-gettimezoneinformation)
  returns TIME_ZONE_ID_UNKNOWN (zero) with a 172-byte
  [TIME_ZONE_INFORMATION](https://learn.microsoft.com/en-us/windows/win32/api/timezoneapi/ns-timezoneapi-time_zone_information)
  record: zero biases and transition dates, UTF-16 standard name UTC
  and an empty daylight name. [`GetDynamicTimeZoneInformation`](https://learn.microsoft.com/en-us/windows/win32/api/timezoneapi/nf-timezoneapi-getdynamictimezoneinformation)
  adds the empty 128-WCHAR registry key, a true daylight-adjustment
  disabled byte and three zero padding bytes (432 bytes total).
  Invalid output returns 0xffffffff and error 87, without partial
  publication; success preserves last error. These are fixed synthetic
  descriptions, not host localization, registry lookup, configurable
  zones or historical daylight-saving rules.
- [`SystemTimeToTzSpecificLocalTime`](https://learn.microsoft.com/en-us/windows/win32/api/timezoneapi/nf-timezoneapi-systemtimetotzspecificlocaltime)
  and [`TzSpecificLocalTimeToSystemTime`](https://learn.microsoft.com/en-us/windows/win32/api/timezoneapi/nf-timezoneapi-tzspecificlocaltimetosystemtime)
  convert a supplied 16-byte SYSTEMTIME through an explicit fixed-offset
  zone or, for a null first argument, the permanently UTC synthetic
  local zone. The nonnull 172-byte TIME_ZONE_INFORMATION record must
  be fully readable, both transition months zero and the signed LONG
  Bias in -1439..1439 minutes. UTC = local + bias; forward conversion
  subtracts it, reverse adds it. With transitions disabled, secondary
  biases, names and the remaining transition fields are ignored.
  Both calendars must remain in the supported 1601..30827 Gregorian
  range, with checked millisecond fields and a recomputed weekday.
  Both inputs are snapshotted before the exact writable output is
  checked, allowing aliases; no partial publication occurs. Invalid
  dates, pointers, out-of-range bias/results and transition rules
  return zero/error 87; success returns one and preserves last error.
  No host timezone, registry, seasonal transitions, dynamic zone
  database or clock mutation is added.
- [`SystemTimeToTzSpecificLocalTimeEx`](https://learn.microsoft.com/en-us/windows/win32/api/timezoneapi/nf-timezoneapi-systemtimetotzspecificlocaltimeex)
  and [`TzSpecificLocalTimeToSystemTimeEx`](https://learn.microsoft.com/en-us/windows/win32/api/timezoneapi/nf-timezoneapi-tzspecificlocaltimetosystemtimeex)
  accept the same bounded calendar conversions with a complete
  432-byte DYNAMIC_TIME_ZONE_INFORMATION input. The supplied record
  must have zero transition months, an empty key (first WCHAR zero)
  and DynamicDaylightTimeDisabled equal to one. Remaining key storage
  and padding are ignored; a named registry zone or dynamic DST
  request is rejected. A null zone uses the permanent UTC description.
  [`GetTimeZoneInformationForYear`](https://learn.microsoft.com/en-us/windows/win32/api/timezoneapi/nf-timezoneapi-gettimezoneinformationforyear)
  admits local years 1601..30827 from the low WORD, and publishes the
  exact 172-byte basic part of the validated fixed description (or the
  synthetic UTC record for null). The same description applies every
  supported year; no name localization or historical zone lookup.
  As above, inputs are snapshotted before publication, and invalid
  records, years, spans or shifted calendars fail with error 87.
  Successful calls leave last error and the synthetic clock unchanged.
- [`Sleep(n)`](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-sleep)
  uses the low DWORD milliseconds. A finite positive sleep suspends a
  scheduled thread until its deadline; if no runnable thread remains,
  virtual time jumps to the earliest pending deadline. Clock-only guests
  advance virtual time directly, without spending instruction steps.
  `Sleep(0)` yields the remainder of a quantum if another thread is ready
  (no clock jump). [`SwitchToThread`](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-switchtothread)
  uses the same yield boundary and returns 1 when it yields, 0 otherwise.
  Both complete the host-call return before switching registers.
  `Sleep(INFINITE)` has no deadline and reports deadlock if no thread can run.
- Nothing reads the host clock, and virtual time depends on how much work the
  other threads do, not on wall time. The fixed UTC calendar is a view
  of this scheduling model, not a real-time clock.

## Synthetic system topology

The `--win32-memory` option also provides a small read-only set of
system queries. [GetSystemInfo](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/nf-sysinfoapi-getsysteminfo)
and GetNativeSystemInfo write identical 48-byte x64
[SYSTEM_INFO](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/ns-sysinfoapi-system_info)
records: architecture 9 (AMD64), page size 4 KiB, allocation
granularity 64 KiB, mask/count 1, type 8664, family 6 and revision
0x0F00 (model 15, stepping 0). The latter fields and logical count
agree with the fixed CPUID leaf 1. The nominal application-address
interval 0x10000..0x7FFFFFFFFFFF is descriptive, not a promise that
the address is mapped or allocatable. VirtualAlloc is still bounded
to its explicit arena.

[GlobalMemoryStatusEx](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/nf-sysinfoapi-globalmemorystatusex)
requires a readable DWORD length of exactly 64 and a complete writable
[MEMORYSTATUSEX](https://learn.microsoft.com/windows/win32/api/sysinfoapi/ns-sysinfoapi-memorystatusex)
record. Its nominal physical total and commit limit are both the
configured synthetic mapped-byte quota (clamped to UINT64_MAX);
available backing is quota minus all currently mapped guest bytes.
Load is the integer percentage of backing in use. There is no separate
pagefile, demand paging, host RAM or working-set measurement. The
nominal virtual total is the application-address interval above;
available virtual bytes subtract the union of mapped ranges and live
VirtualAlloc reservations clipped to that interval. Committed
reservations are not counted twice, decommitted reservations still
occupy addresses, and mappings outside the interval count only against
the backing budget. Extended virtual availability is zero. This is
descriptive accounting, not an assurance of contiguous allocatable
space or any change to the allocator's individual arena limits.
Malformed length or spans return zero and error 87 without writing;
success returns one and preserves last error.

[GetPhysicallyInstalledSystemMemory](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/nf-sysinfoapi-getphysicallyinstalledsystemmemory)
writes one QWORD of nominal guest capacity in KiB. Round the same
clamped backing quota upward to a whole KiB, so the declared capacity
covers the exact byte budget even when configured to a non-KiB size.
[GetNumaAvailableMemoryNode](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-getnumaavailablememorynode)
and [GetNumaAvailableMemoryNodeEx](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-getnumaavailablememorynodeex)
accept the low BYTE and WORD node selectors respectively, node zero
only. They write a QWORD of available backing bytes equal to the
physical-availability field of GlobalMemoryStatusEx at that guest
boundary. Reservations without backing do not consume these bytes;
committed memory and every other live guest mapping do. All three
BOOL calls require an exact eight-byte writable output (including
write-only spans), return 1 and preserve last error on success, and
return 0/error 87 without writing on invalid node or span. A fully
used budget yields zero available bytes on a successful query. This
is descriptive synthetic metadata, not host RAM, SMBIOS, NUMA
topology, standby pages or physical memory availability.

GetActiveProcessorCount/GetMaximumProcessorCount accept the low WORD
group 0 or ALL_PROCESSOR_GROUPS (0xFFFF), returning 1; other group
numbers fail with zero and optional last error 87. The active and
maximum group counts are 1, and GetCurrentProcessorNumber returns 0.
GetCurrentProcessorNumberEx writes the fixed four-byte
[PROCESSOR_NUMBER](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-processor_number)
with group/number/reserved all zero. GetProcessAffinityMask accepts
only the synthetic current-process pseudohandle and writes two
disjoint x64 QWORD masks of 1 after validating both outputs.

[GetLogicalProcessorInformationEx](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/nf-sysinfoapi-getlogicalprocessorinformationex)
supports RelationProcessorCore (0), RelationNumaNode (1),
RelationProcessorPackage (3), RelationGroup (4) and RelationAll
(0xFFFF). The nominal single core, NUMA node and package each have
one group affinity (48-byte records including header); the group
relationship is 80 bytes, with one active/maximum group and one
logical processor. RelationAll returns the four modeled records in
that order (224 bytes). No SMT, cache, die, module, extended NUMA
topology or host processor information is modeled. Other relationship
selectors fail with error 87. The length DWORD is read and checked
writable before any output; shortage returns zero/error 122 and
writes only the required byte count, allowing a zero-length/null
query. A sufficient capacity requires a complete checked output span
disjoint from the length field; success returns one and the actual
size, leaving other bytes untouched. Failures other than shortage
leave both outputs unchanged.

[GetWindowsDirectoryA/W](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/nf-sysinfoapi-getwindowsdirectoryw),
[GetSystemWindowsDirectoryA/W](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/nf-sysinfoapi-getsystemwindowsdirectoryw)
and [GetSystemDirectoryA/W](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/nf-sysinfoapi-getsystemdirectoryw)
describe the fixed guest installation within the Win32 memory opt-in.
The first two report `C:\Windows`, the last `C:\Windows\System32`.
They take a guest output pointer followed by a low-DWORD character
capacity. A shortage (including a zero-size probe) returns the
required count including the terminator and leaves the output and
last error alone. Sufficient capacity writes exactly the terminated
ASCII or UTF-16LE path, returning the count excluding the terminator.
A malformed argument or insufficient mapped writable extent on the
copy path returns zero/error 87 without writing. Successful calls
preserve last error. These are descriptive strings on the synthetic
C: drive: no host directory discovery, directory creation, per-user
redirection, installed DLLs or file-system existence is implied.

[GetSystemCpuSetInformation](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-getsystemcpusetinformation)
returns one 32-byte x64 CPU-set record for the same synthetic single
logical processor. Size=32, type=CpuSetInformation (0), stable opaque
ID=0x100; group, logical processor, core, nominal cache index, NUMA
node, efficiency, flags, scheduling class, reserved bytes and allocation
tag are all zero. There is no parked, reserved or exclusive CPU set.
Accept only null or the current-process pseudohandle and a zero low
DWORD Flags argument (the fifth Win64 argument); other process handles
fail with error 6. BufferLength is a separate low DWORD byte capacity;
ReturnedLength is a mandatory writable DWORD (read permission is not
needed). Null or short output returns zero/error 122 and writes only
32 to the length. For non-null output, validate the supplied prefix up
to 32 bytes and reject overlap with the length. A sufficient capacity
writes exactly 32 bytes and the length; success returns one and
preserves last error. Invalid spans, flags or scalar arguments fail
without changing either output. This is descriptive only: no CPU-set
assignment, scheduling policy, actual cache topology or host lookup.

The legacy [GetLogicalProcessorInformation](https://learn.microsoft.com/windows/win32/api/sysinfoapi/nf-sysinfoapi-getlogicalprocessorinformation)
uses the same checked byte-capacity convention, but returns exactly
three 32-byte x64 records (96 bytes): core, NUMA node and package.
Each contains an eight-byte processor mask of 1, the relationship
DWORD, four alignment bytes and a zeroed 16-byte union (no SMT,
node number zero). It does not invent cache or group records.
[GetProcessGroupAffinity](https://learn.microsoft.com/windows/win32/api/processtopologyapi/nf-processtopologyapi-getprocessgroupaffinity)
accepts the current-process pseudo-handle and consumes a readable/
writable WORD group count, not a byte-capacity DWORD. Zero capacity
reports error 122 and writes the required count 1 only. Sufficient
capacity writes exactly one WORD group zero and count 1; count and
the written array must be disjoint.

[GetNumaHighestNodeNumber](https://learn.microsoft.com/windows/win32/api/systemtopologyapi/nf-systemtopologyapi-getnumahighestnodenumber)
writes DWORD zero. GetNumaNodeProcessorMask and
GetNumaNodeProcessorMaskEx accept the low BYTE and WORD node selectors
respectively and write QWORD mask 1 or the complete 16-byte group
affinity (mask 1, group/reserved zero) for node zero. Other nodes fail
without changing the output. GetNumaProcessorNode accepts the low
BYTE processor selector and writes BYTE node zero for processor zero.
[GetNumaProcessorNodeEx](https://learn.microsoft.com/windows/win32/api/winbase/nf-winbase-getnumaprocessornodeex)
reads one complete four-byte PROCESSOR_NUMBER and writes a WORD node
zero for group zero, processor zero. Unknown processors return zero
with synthetic error 87 and the documented all-ones node sentinel
(0xff or 0xffff); invalid record pointers, output spans or nonzero
reserved input bytes fail without writing. The Ex input is snapshotted
before a potentially aliased output. Successful BOOL queries preserve
last error. There is no physical NUMA allocation or migration.

These synthetic queries do not enable real thread parallelism,
set host affinity, or inspect or allocate host memory. Successful
queries preserve optional last error. Invalid buffers for void
services produce no write and optional error 87; their synthetic
return slot is zero. Unknown process handles fail with error 6.

## Guest heap

- With `--win32-memory`, `kernel32!VirtualAlloc` reserves and commits guest
  memory from a 16 MiB heap at `0x7FF900000000`; `VirtualFree` releases it.
  Allocations are rounded to the 64 KiB Windows granularity, a requested
  address must be granular and free, and freed ranges are reused and merged.
- The explicit flags MEM_RESERVE (0x2000), MEM_COMMIT (0x1000), their
  combination, MEM_DECOMMIT (0x4000) and MEM_RELEASE (0x8000) support
  a bounded **whole-reservation** lifecycle. Reserve-only claims addresses
  in the same allocator without mapping bytes. Commit-only must name
  the original reservation base, with a nonzero size rounding to the
  entire reservation; it maps zeroed read/write bytes and repeated
  commits preserve contents. Decommit must name the same base with
  size zero or a size rounding to the complete reservation. It unmaps
  backing bytes but preserves the reservation; subsequent commit starts
  zeroed. Repeated decommit is harmless. Release requires size zero,
  returns the entire reservation to the merged free list and works
  whether or not backing storage is committed. See public
  [VirtualAlloc](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtualalloc)
  and [VirtualFree](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtualfree).
  This model intentionally does not commit individual pages or subranges
  (the memory engine maps each full region). Only PAGE_READWRITE is
  accepted for explicit allocation requests; no executable, guard, shared
  or reset flags are supported. Data protection changes are separate. Legacy zero allocation/protection
  flags and zero release flags retain the older synthetic fixture
  convention. Explicit flags are DWORDs and size/address are full-width.
  Invalid or unavailable requests return zero (last error 87 when thread
  errors are enabled), not the full Windows error taxonomy.
- `VirtualProtect` now changes a **whole committed allocation** between
  PAGE_READONLY (2) and PAGE_READWRITE (4), preserving all bytes and
  allocation identity. It takes the original allocation base and exact
  committed granule-rounded extent (not partial pages or spans across
  allocations). The new protection consumes a DWORD; the old protection
  is written as exactly four bytes to a valid, disjoint guest output
  span. A stale/foreign token, uncommitted reservation, wrong extent,
  unsupported protection or invalid output fails before changing either
  the mapping or result. Success returns 1 and preserves last error;
  failure returns 0 with synthetic error 87 when thread errors are enabled.
  Repeat commit preserves both bytes and current protection; decommit
  drops backing, and recommit starts zero-filled and read/write.
  This deliberately bounded part of the public
  [VirtualProtect contract](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtualprotect)
  is for data only: there is no executable or guard-page transition,
  process-heap protection or host-memory change. Native and block
  mirrors refresh on a monotonic mapping revision (including identity
  replacement at the same address and changes of permissions), not
  merely an altered list of intervals.
- At most 256 reservations are live and their total extent never exceeds
  the arena. Only committed regions consume the backing-memory quota.
  A reservation does not become available to another allocation merely
  because it is decommitted. A foreign mapping or stale allocation token
  is never overwritten, read via the allocator or released by it.
- `VirtualQuery` under the same flag describes the fixed heap arena
  and, when explicit virtual files are also enabled, owned file views.
  Within the heap it rounds the address down to a synthetic 4 KiB page (allocation
  rounding remains 64 KiB). The 48-byte x64
  [memory information record](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-memory_basic_information)
  uses the queried page as BaseAddress and the remaining byte extent of
  that allocation or free run. Adjacent allocations stay distinct.
  Committed allocations report MEM_COMMIT, original PAGE_READWRITE
  AllocationProtect, current PAGE_READWRITE or PAGE_READONLY Protect,
  and MEM_PRIVATE;
  reserved allocations report MEM_RESERVE, PAGE_READWRITE as AllocationProtect,
  zero current Protect and MEM_PRIVATE. Free pages report MEM_FREE and zero
  for other undefined fields.
  PartitionId and padding are zero. Bytes outside the 48-byte record are
  untouched, even if a larger SIZE_T length is supplied. Short buffers,
  stale ownership, unrelated mappings and addresses outside the
  arena return zero (last error 87 when thread errors are enabled);
  success returns 48 and preserves last error. A partially occupied
  page is never described as free; free runs stop before the next
  external mapping. Replaced/stale allocation tokens fail queries and
  release without altering the replacement. This is a bounded guest
  model, not a query of PE, stack, other processes, host mappings or
  physical memory.
- With both memory and explicit virtual files enabled, the same
  [VirtualQuery](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtualquery)
  record describes a live owned read-only or private-copy file view.
  The original aligned view base is AllocationBase, BaseAddress is
  the queried 4 KiB page, and RegionSize is the remaining exact byte
  extent from that page (including a possibly partial final page).
  The address must itself be inside the actual view; padding and
  unmapped gaps never claim a region. Each view is distinct even when
  adjacent or derived from the same backing. State is MEM_COMMIT and
  Type is MEM_MAPPED, even after private writes. AllocationProtect and
  Protect describe the modeled read-only or eager read/write memory
  (PAGE_READONLY or PAGE_READWRITE, not native page-fault WRITECOPY).
  Original allocation access and current data protection are reported
  separately. Closing file or mapping handles does not affect a live
  view; unmapping or replacing the owned token invalidates its query.
  The same checked output size, permissions and error contract apply.
  Nothing here makes an arbitrary mapping queryable, supports native
  page rounding of the view, or extends VirtualProtect/VirtualFree to
  file views.
- The heap is ordinary non-executable guest data; neither allocation nor
  data protection requests grant execute permission. The runtime never
  exposes host memory beyond the guest mappings themselves.

### Default and private process heaps

The same opt-in flag also exposes a distinct default process heap through
[GetProcessHeap](https://learn.microsoft.com/en-us/windows/win32/api/heapapi/nf-heapapi-getprocessheap),
[HeapAlloc](https://learn.microsoft.com/en-us/windows/win32/api/heapapi/nf-heapapi-heapalloc),
[HeapReAlloc](https://learn.microsoft.com/en-us/windows/win32/api/heapapi/nf-heapapi-heaprealloc),
[HeapSize](https://learn.microsoft.com/en-us/windows/win32/api/heapapi/nf-heapapi-heapsize)
and [HeapFree](https://learn.microsoft.com/en-us/windows/win32/api/heapapi/nf-heapapi-heapfree).
This is a fixed synthetic handle (0x7FF901000000), also published in the
guest PEB at offset 0x30 when enabled. It is not a dereferenceable heap
structure. The separate 16 MiB read/write arena starts at 0x7FF902000000;
it permits up to 512 simultaneous blocks and 4 MiB per block. It uses
first-fit independent mappings with 16-byte address alignment and
rounding, without claiming external mappings. VirtualFree and VirtualQuery
do not describe or manage these process-heap blocks; VirtualQuery can
also describe explicitly supplied file views as documented above.

- HeapAlloc accepts flags zero or HEAP_ZERO_MEMORY (8), and a size from zero
  to the per-block limit. A zero-byte request still maps a minimum aligned
  block. All new backing bytes are zeroed for determinism, including when
  HEAP_ZERO_MEMORY is not requested. HeapSize reports the original requested
  byte count, not the padded backing size.
- HeapReAlloc preserves the requested prefix up to the smaller of the old
  and new sizes. Shrink retains the backing capacity until free; growth
  within that capacity stays in place and newly exposed bytes are zeroed.
  Growth beyond capacity allocates a separate zeroed block, copies the
  prefix and frees the old block only after success. It requires quota
  for both blocks while moving. HEAP_REALLOC_IN_PLACE_ONLY (16) forbids
  a move; the permitted flags are zero and combinations of 8 and 16.
  A failed reallocation never discards the original block.
- HeapSize and HeapFree accept zero flags. Every operation checks the
  exact live heap handle and, when needed, the live block's base and mapping
  identity. DWORD flags are truncated to their low 32 bits; handles,
  pointers and requested SIZE_T sizes are not truncated. Stale or foreign
  mappings are not returned, freed or treated as live, and outstanding
  unmapped block identities are not silently recycled. Numeric addresses
  of successfully freed blocks can be reused.
- Invalid/exhausted HeapAlloc and HeapReAlloc return zero; failed HeapSize
  returns all-one SIZE_T. These three APIs preserve last error even on
  failure. HeapFree returns one on success and zero with coarse error 87
  on failure when thread errors are enabled. Success preserves last error.
- [HeapCreate](https://learn.microsoft.com/en-us/windows/win32/api/heapapi/nf-heapapi-heapcreate)
  creates one of at most eight additional private heap objects with distinct
  16 MiB arena slots starting at 0x7FF910000000. Only flags zero are
  supported (in particular, no executable heap). Initial and maximum
  sizes are full-width, capped at 16 MiB, and the initial size cannot
  exceed a nonzero maximum. A zero maximum selects the bounded 16 MiB
  capacity; a nonzero maximum is rounded up to 4 KiB. Initial size is
  a checked logical hint, not eager backing commitment. Blocks use
  the same first-fit, requested-size and 16-byte alignment rules as the
  default heap, with the per-block limit capped by the private capacity.
  Opaque handles advance monotonically within a bounded identity space,
  so creating a new heap never revives a destroyed handle even if an
  arena slot is reused. Blocks belonging to other heaps or the virtual
  reservation arena are rejected, and foreign guest mappings are skipped.
- [HeapDestroy](https://learn.microsoft.com/en-us/windows/win32/api/heapapi/nf-heapapi-heapdestroy)
  checks ownership of every live block before releasing any. It frees
  the private heap without requiring individual HeapFree calls, invalidates
  its handle and returns the slot to the table. The default heap cannot
  be destroyed. Any stale ownership fails without releasing the other
  blocks or touching a foreign replacement.
- [GetProcessHeaps](https://learn.microsoft.com/en-us/windows/win32/api/heapapi/nf-heapapi-getprocessheaps)
  returns the active heap count and copies a prefix of that many opaque
  handles (default first, then private heaps in creation order) to the
  guest QWORD array, limited by the low-DWORD capacity. A zero capacity
  queries the count without reading or writing a pointer. A short capacity
  still returns the required total and writes the prefix; a larger capacity
  writes only the actual handles. The complete actual output span must be
  writable or nothing is written. HeapCreate, HeapDestroy and
  GetProcessHeaps fail with zero and coarse error 87 when thread errors are
  enabled; success preserves last error.
- [HeapValidate](https://learn.microsoft.com/en-us/windows/win32/api/heapapi/nf-heapapi-heapvalidate)
  accepts zero low-DWORD flags and a null block pointer for the selected
  heap's entire requested-size/owned-mapping ledger, or an exact live
  block base for one allocation. It verifies the recorded extent fits
  its owned backing; foreign, replaced and released blocks fail. It
  does not inspect arbitrary guest contents or expose real heap headers,
  and returns a BOOL without changing last error, even on failure.
- [HeapWalk](https://learn.microsoft.com/en-us/windows/win32/api/heapapi/nf-heapapi-heapwalk)
  exposes only live busy allocations of the selected synthetic heap in
  ascending address order. Its caller-owned 40-byte Win64
  PROCESS_HEAP_ENTRY contains the QWORD base, DWORD requested bytes,
  zero overhead/region bytes, PROCESS_HEAP_ENTRY_BUSY (4), and an
  all-zero union. A null lpData starts a walk; subsequent calls require
  the exact previous live record. The complete input and output span
  are checked before publication; exhaustion returns 0/error 259
  without changing it. Invalid handles/cursors/spans return 87 and a
  detected inconsistent heap ledger returns 13; success preserves
  last error. Independent cursors need no hidden walk handle or
  cleanup. This is a live busy-only inventory, not a frozen traversal
  of mutable heaps: a removed or resized previous record is rejected;
  equal reused numeric addresses cannot distinguish generations.
  No free/region records, native HeapLock or serialization are modeled.

- [HeapQueryInformation](https://learn.microsoft.com/en-us/windows/win32/api/heapapi/nf-heapapi-heapqueryinformation)
  supports the standard compatibility class (low DWORD 0) for a live
  default or private heap. It reports DWORD zero, not a native
  look-aside list or LFH. The capacity and optional fifth-argument
  ReturnLength are full-width SIZE_T/QWORD fields. With an insufficient
  capacity it returns 0/error 122 and writes 4 to a supplied valid
  length pointer, without accessing the payload. On success it writes
  exactly four zero bytes and, optionally, the eight-byte length 4.
  Requested output spans must be disjoint; malformed arguments or
  pointers fail with 87, invalid heap references with 6, success
  preserves last error. No heap modes are changed.
- [HeapSummary](https://learn.microsoft.com/en-us/windows/win32/api/heapapi/nf-heapapi-heapsummary)
  accepts a live heap, zero low-DWORD flags, and a complete writable
  40-byte Win64 HEAP_SUMMARY whose initial DWORD cb must be 40.
  The four padding bytes are zero, followed by QWORD requested
  logical bytes, owned mapped backing bytes including padding,
  the same mapped bytes as the synthetic reserved extent, and
  the configured arena size as the maximum extent. Shrinking a
  block retains backing capacity; a zero-sized busy block still owns
  its minimum padded mapping. No unrelated mappings, local/global
  memory objects, other heaps or VirtualAlloc regions are included.
  The arena does not actually reserve its unbacked address range;
  these are descriptive guest ledger totals, not native page
  commitment or host memory accounting. A damaged ownership ledger
  returns 0/error 13 without publishing a partial record. Invalid
  handle returns 6; bad flags, size or span return 87. Success
  returns 1 and preserves last error.

  No real heap headers, exceptions, executable memory, serialization
  flags, page commitment for private heaps or host memory APIs are
  implemented.

### Local memory objects

The same `--win32-memory` opt-in provides fixed and movable
[LocalAlloc](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-localalloc),
[LocalReAlloc](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-localrealloc)
and the corresponding LocalFree, LocalSize, LocalHandle, LocalLock,
LocalUnlock and LocalFlags imports. Windows implements local allocation
over the process heap; the synthetic runtime instead uses an independent
16 MiB arena at 0x7FF903000000 (up to 512 live objects, including
discarded handles, and 4 MiB maximum logical backing extent) to enforce
allocation-family ownership, not a separately enumerable process heap.

- LocalAlloc accepts LMEM_FIXED (0), LMEM_MOVEABLE (2), LMEM_ZEROINIT
  (0x40) and MOVEABLE with ZEROINIT. Fixed objects have at least one
  logical byte, with their guest pointer as handle. Movable objects
  have stable opaque handles from 0x7FF906000000 (65,536 lifetime
  identities), separate from the global identity range and data mappings.
  A zero-byte movable object starts discarded with no backing.
- LocalReAlloc uses the same bounded mechanics described below for
  GlobalReAlloc: no conversion of object class, deterministic zero
  growth, exact logical prefix retention, in-place or permitted
  relocating growth, and discard/revival under the original movable
  identity. Explicit zero-size MOVEABLE reallocation discards only
  an unlocked movable object. Fixed zero-size reallocations retain
  a one-byte minimum. No LMEM_MODIFY or implicit discard.
- LocalHandle accepts the exact live backing pointer, while LocalLock
  accepts the handle and returns the backing pointer. Movable lock
  counts are bounded at 255; LocalSize and LocalLock on discarded
  objects return zero with error 157 in this synthetic model.
  LocalFlags reports the low-byte count and 0x4000 when discarded.
  Unlike GlobalUnlock, [LocalUnlock](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-localunlock)
  on fixed objects always fails with error 158; they create no locks.
  For movable objects it returns true while locks remain, false with
  last error zero on the last unlock, or false with error 158 when
  unmatched. LocalFree accepts locked objects, and returns zero on
  success or a null no-op, otherwise the supplied handle.
- All ownership, exact span and failure conventions match the
  global-memory subset below except fixed unlock: foreign, interior
  and stale mappings are not admitted. Failed reallocation retains
  the original backing, logical size, identity and count. Discarded
  handles and fixed objects share the same 512-object local quota;
  global objects are governed by a separate quota. No host heap,
  allocation internals, interprocess sharing or clipboard are modeled.

### Global memory objects

The memory opt-in also implements the bounded subset of
[GlobalAlloc](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-globalalloc),
[GlobalReAlloc](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-globalrealloc),
GlobalFree, GlobalSize, GlobalLock, GlobalUnlock, GlobalHandle and
GlobalFlags. Objects use a separate synthetic 16 MiB guest data arena
at 0x7FF904000000, with 4 MiB maximum logical backing extent and at most
512 live objects, including discarded objects. This enforces ownership
without exposing or enumerating another real Windows heap.

- Allocation accepts low-DWORD GMEM_FIXED (0), GMEM_MOVEABLE (2),
  GMEM_ZEROINIT (0x40) or combinations of MOVEABLE and ZEROINIT.
  Every new allocation is deterministically zeroed and 16-byte aligned.
  A fixed zero-byte request has a one-byte minimum logical extent.
  A movable zero-byte request holds only a discarded handle, with no
  backing. Fixed handles are pointers; movable handles are opaque
  nonrecycling values from a separate identity range (65,536 lifetime
  identities), never data mappings.
- GlobalReAlloc keeps the object class, and the same handle for movable
  objects. Growth within existing capacity stays in place. Unlocked
  movable objects can relocate; locked movable or fixed objects need
  GMEM_MOVEABLE to relocate. The old logical prefix is retained and
  newly exposed bytes are zeroed. On failure backing, logical extent,
  object identity and lock count are retained. For a movable object,
  explicit zero-size reallocation with MOVEABLE discards its backing
  only at lock count zero; positive-size reallocation revives it
  under the same identity. This is the modeled GlobalDiscard macro
  route, not a separate imported function.
- GlobalSize returns the exact logical extent; a discarded object
  gives zero with error 157. GlobalHandle converts an exact live
  backing-base pointer to its owning handle. A movable handle is not
  the data pointer. GlobalLock converts the handle to a pointer and
  increments the count only for movable objects, bounded at 255;
  exhaustion fails with error 8 rather than wrapping. A discarded
  lock fails with error 157. GlobalFlags returns the low-byte lock
  count and GMEM_DISCARDED (0x4000) for a discarded object.
- [GlobalUnlock](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-globalunlock)
  returns true for a fixed object or a movable object with locks still
  outstanding. The final movable unlock returns false with last error
  zero, distinguishing success from an unmatched unlock (error 158).
  Freeing a live object, even one with locks, or passing null to
  GlobalFree succeeds with zero. Unknown or stale handles give error
  6; GlobalFree returns the invalid supplied handle and GlobalFlags
  returns 0x8000. Malformed arguments/unsupported flags give error 87;
  unavailable backing/identity quotas give error 8; locked discard
  gives error 212. Other successful operations preserve last error.
  Memory never becomes inaccessible just because the lock count reaches
  zero; a later explicit move or discard may invalidate the pointer.
  There is no GMEM_MODIFY, spontaneous compaction/discard, interprocess
  sharing, clipboard, host memory or executable allocation support.

## Virtual file system

- With `--vfs-dir DIR` the runner loads the regular files of an explicitly
  chosen directory into guest-visible read-only files; `create_pe_cpu` accepts
  the same contents as a mapping. The runtime never reads a path on its own and
  never writes anything back.
- The default Python mapping and CLI loader retain the flat base-name
  model. Controlled Python callers can opt in to an explicit logical tree:
  `create_pe_cpu(image, files={"left/a": b"one", "right/a": b"two"}, file_tree=True)`
  (or `VirtualFiles(..., tree=True)`). The two names are different files
  and retain independent canonical identities. Only the provided bytes
  exist: directories are inferred from prefixes, never read from disk.
  An optional Python `file_directories=("empty", "scratch/cache")`
  (or `directories=...` in VirtualFiles) admits up to 32 explicitly
  named directories and all their prefixes, even without any files.
  The manifest must be a tuple or list, is consumed at admission and
  requires tree mode. Explicit duplicates after canonicalization and
  declarations of the implicit root fail; declaring an already inferred
  prefix once is allowed. No file may share a directory identity, including
  any explicit ancestor. File IDs remain unchanged, and directory IDs
  follow the same sorted immutable union across all permutations.
  Empty leaves report no matching child records and add no byte capacity.
  The CLI flat loader is unchanged.
  Stored paths are relative with one optional leading `./`, accept
  either separator, and use Python case folding, not
  Windows ordinal collation. Up to eight components including the file
  name and up to 259 UTF-16 code units per component before and after
  folding are accepted. Duplicate canonical files, file/directory
  conflicts, empty components, other dot components, drive/absolute/UNC
  input mapping names, control characters, wildcards in stored names and trailing
  spaces/periods are rejected. There are no symlinks or host drive state.
- Tree mode additionally resolves
  [GetCurrentDirectoryW](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-getcurrentdirectory)
  and [SetCurrentDirectoryW](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-setcurrentdirectory).
  The initial synthetic DOS root is `C:\Xpider`. Relative file lookup,
  named metadata and immediate-child search use the process's selected
  directory; `.` refers to that directory. The precise synthetic root
  (case-folded, either separator) is the only accepted absolute prefix,
  including the root with a final separator. Other drives, UNC, device
  paths, parent components and nested trailing separators still fail.
  Path component and combined eight-component bounds still apply.
  Setting the directory requires an existing virtual directory and
  an absolute canonical string of at most 259 UTF-16 code units.
  A file name reports 267 (DIRECTORY), missing directory 3
  (PATH_NOT_FOUND), invalid input 87 (INVALID_PARAMETER).
  The caller-provided inventory must still contain only relative names.
  No host current directory is read or changed. Existing handles and
  pending searches retain their snapshot/identity when the directory changes.
  The process parameters' CurrentDirectory.DosPath uses a fixed
  520-byte buffer in tree mode with a checked pointer, length and
  maximum length. Set snapshots its input and validates the bound
  record and complete destination span before publishing and changing
  the internal directory. It zeros the unused buffer suffix.
  Get returns the number of UTF-16 units excluding the terminator on
  success; a zero or short capacity returns the required size including
  the terminator without writing. Both use the low DWORD capacity or
  Boolean result as applicable and preserve last error on success.
  The relative path state is process-wide even with cooperative threads.
  No drive-switching, per-drive state or host traversal is provided.
- [GetFullPathNameW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getfullpathnamew)
  is also tree-only. It resolves the accepted relative or synthetic-root
  path against the same directory context, using canonical case-folded
  components, backslashes and the fixed root spelling. Both input and
  output are limited to 259 UTF-16 code units before the terminator.
  The lexical operation does not require the target or its parent to
  exist. A known directory (including the root) returns a null file-part
  value; otherwise the optional eight-byte pointer receives the address
  of the last component inside the output, in UTF-16 byte offsets.
  This is a bounded synthetic subset, not Windows's general path
  normalizer: no additional drive state, dot/parent traversal, short
  names or long-path namespace. The original guest lookup restrictions
  do not change. The low DWORD capacity determines the size result:
  insufficient capacity returns the required units including NUL and
  leaves both outputs untouched; successful copies exclude NUL in their
  returned length and preserve last error. The input is snapshotted;
  the actual output string and optional pointer record must be writable
  and disjoint before either is changed. Invalid input or output reports
  87 and returns zero. Nothing reads, resolves or changes the host path.
- The tree-only A counterparts GetCurrentDirectoryA,
  SetCurrentDirectoryA, GetFullPathNameA and GetFinalPathNameByHandleA
  share the same directory and handle identities. Narrow input is
  strict ASCII, at most 260 bytes including NUL. The three output
  queries return exact byte counts (excluding NUL on success,
  including NUL on short-capacity queries), and an ASCII full-path
  file-part pointer uses the byte offset into the narrow string.
  A non-ASCII canonical result fails with 1113 without returning
  a substituted path or writing any output, even for a size query.
  Setting an ASCII relative path under a Unicode directory is
  permitted if it resolves to an existing virtual directory;
  the process's actual CurrentDirectory.DosPath remains UTF-16.
  The same lexical limits, disjoint checked writes, last-error
  rules and immutable handle-based final paths apply; the latter
  may be longer than the narrow input limit. No native code pages,
  short-name substitution or host directory state are modeled.
  See [GetFullPathNameA](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getfullpathnamea)
  and [GetFinalPathNameByHandleA](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getfinalpathnamebyhandlea).
- The tree-only [GetLongPathNameW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getlongpathnamew)
  and [GetShortPathNameW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getshortpathnamew),
  plus their A counterparts, validate an existing file or inferred
  directory using the same immutable name lookup. This tree has no
  generated short names or alternate long-name aliases, so both calls
  return the supplied spelling unchanged (including relative/rooted
  form, case and slash spelling), not the canonical absolute path.
  They match the documented no-alias fallback, not an NTFS 8.3
  implementation. A literal name containing a tilde is only an
  ordinary name; no alias is synthesized. The checked input is
  at most 260 UTF-16 code units or 260 ASCII bytes including NUL.
  A short low-DWORD capacity returns required units including NUL,
  without touching the output. Success returns units excluding NUL,
  preserves last error and writes only the complete string; exact
  in-place or overlapping destinations are allowed after snapshotting
  the input. Missing leaf/parent report 2/3 respectively, malformed
  paths or invalid spans report 87. No host paths, directory changes,
  handle creation, alias generation or file cursor changes occur.
  An ASCII relative name stays ASCII even within a wide-only directory,
  unlike an absolute canonical-output query.
- [`kernel32!CreateFile2`](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-createfile2)
  opens the same explicit immutable files and, in tree mode only,
  directories with the existing directory marker. Four ordinary Win64
  arguments and the fifth optional pointer select the UTF-16 path,
  access, share, disposition and
  [CREATEFILE2_EXTENDED_PARAMETERS](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/ns-fileapi-createfile2_extended_parameters).
  Null uses zero attributes/flags. Otherwise snapshot the complete
  32-byte x64 record (four DWORDs: size=32, attributes, flags, QoS;
  two QWORDs: security attributes and template). Allow attributes 0,
  NORMAL or READONLY only; flags zero or the existing
  BACKUP_SEMANTICS directory marker only. QoS and both QWORDs must be
  zero. Reject unsupported fields and incomplete spans before opening.
  Reuse CreateFileW's OPEN_EXISTING, read-only access/share rules,
  identity, quota, checked name handling, independent open cursor and
  error semantics. No new namespace, host file access, security
  descriptor or privilege, async I/O or file creation is introduced.
- [`kernel32!CreateFileW`](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-createfilew)
  resolves a guest path to its base name (full canonical relative path
  in tree mode) and reads all seven Win64
  arguments (including three stack slots). This subset accepts
  `OPEN_EXISTING` only, access zero or any combination of
  `GENERIC_READ`, `FILE_READ_DATA` (0x1) and
  `FILE_READ_ATTRIBUTES` (0x80), share-mask bits
  0–2 (read sharing enforced in the immutable subset), null security/template pointers and
  flags/attributes 0, `FILE_ATTRIBUTE_NORMAL` or `FILE_ATTRIBUTE_READONLY`.
  DWORD arguments use their low 32 bits. Missing files, write access,
  creation/truncation modes, overlapped I/O flags and other unsupported
  options return `INVALID_HANDLE` without allocating a handle.
  Zero-access file handles can query this synthetic size and
  ordinary metadata and close but cannot read, seek, map or retrieve
  GetFileTime. The specific data and attribute rights are independent:
  FILE_READ_DATA grants read, seek and immutable mapping;
  FILE_READ_ATTRIBUTES grants GetFileTime. GENERIC_READ grants both.
  This is a bounded guest-object rights model (see
  [file access rights](https://learn.microsoft.com/en-us/windows/win32/fileio/file-access-rights-constants)),
  not a security descriptor or host permission model.
  In explicit tree mode only, a directory (including the root) can also
  be opened with FILE_FLAG_BACKUP_SEMANTICS (0x02000000) combined with
  the listed attributes, OPEN_EXISTING and desired access 0,
  FILE_READ_ATTRIBUTES, FILE_LIST_DIRECTORY, their combination or
  GENERIC_READ (including redundant combinations). Only FILE_LIST_DIRECTORY or GENERIC_READ permits
  handle-based enumeration. There are at most 32 directory
  handles, with distinct non-recycled handles and stable metadata
  identities. This flag is only an opt-in to a synthetic directory object:
  it does not grant privileges, access host paths or add backup/restore.
  File opens using that flag and any write access remain unsupported.
  The low DWORD FILE_SHARE_READ bit participates in two-way compatibility:
  competing data-read opens (or directory-list opens at the same
  canonical directory identity) require both the earlier and later
  opens to allow read sharing. FILE_READ_ATTRIBUTES or access zero
  alone does not consume or restrict a read share, following the
  [CreateFile sharing rules](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-createfilew).
  FILE_SHARE_WRITE and FILE_SHARE_DELETE are accepted but have no
  effect because this store has no write or delete opens. Both A/W
  names, relative/absolute and canonical DOS aliases share the same
  identity. A conflicting open returns INVALID_HANDLE/32
  (ERROR_SHARING_VIOLATION) before consuming a handle or changing
  any open position; a valid new open has its own cursor.
  DuplicateHandle retains the original share mode until its last
  numeric reference closes. Independent immutable mapping snapshots
  and views do not keep an open share alive, and directory sharing
  does not lock child objects. This is a bounded process-local
  read-share model, not a host lock, cross-process
  file table or mutable volume semantics. Direct Python opens share
  all supported modes by default.
  [`LockFile`](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-lockfile)
  and [`UnlockFile`](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-unlockfile)
  now provide immediate exclusive byte-range arbitration in both flat
  and tree tables. Four low DWORD arguments compose the unsigned
  offset and length through the real fifth Win64 argument. The
  supported range has positive length and a last byte at or below
  the existing signed-64-bit cursor limit; it may extend past EOF.
  There are at most 256 live ranges across the private table.
  Overlapping acquisition fails with error 33 (including overlap with
  the same owner); adjacent ranges remain separate. Unlock requires the
  exact interval and owning open object or returns 158. Numeric
  duplicates share ownership, independent/reopened files at the same
  canonical identity do not, and closing the last alias releases all
  its ranges immediately. Access requires a live readable regular-file
  handle. Malformed ranges return 87 and exhausted quota returns 8.
  Both sequential and positioned ReadFile reject an actual nonempty
  transfer overlapping another open's exclusive range with error 33,
  without publishing bytes, count, OVERLAPPED, cursor or completion
  statistics. Zero-byte transfers and metadata queries do not conflict;
  immutable mapped views remain independent of range locks.
  [`LockFileEx`](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-lockfileex)
  and [`UnlockFileEx`](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-unlockfileex)
  extend the same 256-record table with immediate shared acquisition
  (flags 1) and exclusive acquisition (flags 3). The reserved DWORD
  must be zero; a complete readable 32-byte Win64 OVERLAPPED record
  supplies its QWORD offset in the fifth (unlock) or sixth (lock)
  argument. Its event must be null; the record is not rewritten,
  because no pending operation or completion event is created.
  Shared locks allow all readers and may overlap other shared locks
  or the same open object's exclusive range. Exclusive acquisition
  conflicts with every overlapping range, regardless of owner;
  a shared request conflicts with another object's exclusive range.
  Either exact unlock API removes one record, exclusive first if
  an identical shared overlay exists; quota and last-alias cleanup
  apply to both kinds. No blocking acquisition, host locks,
  interprocess coordination, writes or asynchronous I/O are modelled.
  [`ReOpenFile`](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-reopenfile)
  provides a separate immutable regular-file open object at the
  original live handle's canonical identity, with position zero and
  an independently selected supported share mask. Unlike DuplicateHandle,
  the new position and share lifetime are independent. Path aliases
  or a changed virtual working directory cannot redirect the reopen.
  This restricted subset accepts only zero flags and a subset of the
  source's modeled read-data and read-attributes rights (including
  zero); attempts to add rights return 5. This is intentionally narrower
  than the Windows API, which can request different access.
  The original and all other live data-read opens participate in the
  same two-way FILE_SHARE_READ check; failures do not allocate or alter
  cursors. The ordinary file-handle quota and monotonic allocator apply.
  Closed, unknown and mapping/search handles return 6; directory
  handles, unsupported access/share bits or nonzero flags return 87.
  Successful calls preserve last error. No host files, privilege
  flags, permissions, write/delete/share extensions or async I/O are
  modeled.
  [`OpenFileById`](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-openfilebyid)
  opens a fresh object at the immutable manifest's existing file or
  directory identity. A live file/directory handle acts only as the
  synthetic table hint; mapping, search, closed and unknown handles
  are rejected. The complete 24-byte Win64
  [FILE_ID_DESCRIPTOR](https://learn.microsoft.com/en-us/windows/win32/api/winbase/ns-winbase-file_id_descriptor)
  contains two DWORDs (size 24 and kind), followed by an eight-byte
  FileIdType (kind 0, upper union bytes ignored) or sixteen-byte
  ExtendedFileIdType (kind 2). The identity is exactly the value
  reported by FileIdInfo, or the same low QWORD from legacy handle
  information; the full selected identity is compared. Object IDs,
  zero and absent IDs are not admitted. In both flat and tree modes a
  regular file uses flags zero. Explicit tree directories require the
  existing directory-open marker, FILE_FLAG_BACKUP_SEMANTICS
  (0x02000000); it has no privilege effect in this synthetic model.
  The fifth stack argument must be a null security pointer and the
  sixth contains the low-DWORD flags. As for an ordinary path open,
  only the existing read-data/list and read-attributes rights and share
  masks are accepted; no real permissions or host I/O exist. The new
  object obeys the common identity-sharing, lock, position, directory
  continuation and allocation rules. No path resolution occurs, so
  working directory changes cannot affect the target.
  Unsupported descriptor/flags/rights return 87, an unknown identity
  returns 2, and an invalid hint returns 6; the normal directory,
  share and capacity errors remain unchanged. Successful calls preserve
  last error. This bounded subset does not advertise a new filesystem
  capability flag or handle any external volume.
  Directory read, seek, byte-size and mapping requests fail with error 5;
  named and handle metadata expose zero extent. Directory GetFileTime
  requires FILE_READ_ATTRIBUTES or GENERIC_READ. CloseHandle releases
  the handle; FindClose accepts only search handles.
  [`DuplicateHandle`](https://learn.microsoft.com/en-us/windows/win32/api/handleapi/nf-handleapi-duplicatehandle)
  accepts a live regular file, virtual directory or immutable backing mapping
  handle, with both process arguments exactly the synthetic
  GetCurrentProcess pseudo-handle (all 64 bits set). It reads all
  seven ABI arguments, checks a writable eight-byte output before
  allocating, and permits only DUPLICATE_SAME_ACCESS (2), noninheritable
  duplicates. The desired access DWORD is ignored in that mode.
  The new nonrecycled numeric handle refers to the same open object:
  regular file positions and directory continuation/restart state are
  shared, while separately opened objects retain independent cursors.
  Closing either alias leaves the other valid. Mapping aliases retain
  the same immutable bytes and extent; existing views have independent
  lifetimes. Metadata-only access is preserved. The file/directory
  table is limited to 1,024 live handles total, including at most 32
  directory handles; mapping aliases count against the existing
  32-handle limit. Rejected calls do not allocate or change the output.
  There is no cross-process duplication, inheritance, access conversion,
  DUPLICATE_CLOSE_SOURCE, search, thread or host-handle duplication.
  With the sync opt-in, the same service also aliases ordinary wait
  objects as described above; virtual file and wait-object handle
  spaces are disjoint and a rejected duplication never falls through
  to a different object table. Each family requires its respective
  opt-in; this is not a platform-security facility.
  [`ReadFile`](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-readfile)
  consumes all five Win64 arguments. The requested length uses its
  low DWORD. With a null OVERLAPPED pointer, a writable four-byte
  count pointer is required and the read starts at the shared current
  file position. With a nonnull pointer, the synthetic synchronous
  subset reads the complete 32-byte x64
  [OVERLAPPED](https://learn.microsoft.com/en-us/windows/win32/api/minwinbase/ns-minwinbase-overlapped)
  record (`Internal`, `InternalHigh`, low/high offset, `hEvent`).
  Only a null event and offsets at most 2^63-1 are supported;
  the count pointer may then be null. The read starts at that explicit
  position and completes immediately, writing success status zero,
  the full transferred count, advanced 64-bit offset and unchanged null
  event. The shared cursor moves to that same end position; duplicate
  handles observe the new position and independent opens do not.
  A positive positioned read starting at/beyond EOF returns 0 with
  ERROR_HANDLE_EOF (38); an ordinary sequential EOF read succeeds
  with count zero. Zero-length positioned reads publish a zero count
  and select the supplied offset (even past EOF) in this model.
  Positive requests require a nonnull buffer. Only the actual
  nonempty payload span must fit, and all present outputs (payload,
  count, complete record) must be disjoint and writable. Invalid
  parameters fail with error 87 without writing or consuming bytes;
  other rejected calls likewise preserve the prior outputs and cursor,
  deliberately unlike Windows' general error-count convention.
  Success preserves last error. No FILE_FLAG_OVERLAPPED opens,
  pending state, event notification, completion port, writable
  backing or asynchronous I/O is implemented.
  [`SetFilePointer`](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-setfilepointer)
  supports begin/current/end using the low DWORD of the origin argument.
  With a null high-part pointer the distance is signed 32-bit and the
  resulting position must fit in a DWORD. Otherwise the checked readable
  and writable four-byte high part combines with the low LONG as a signed
  64-bit distance; success writes the new position's high DWORD and
  returns its low DWORD. Both forms allow seeking past EOF without
  extending the file. Invalid pointers, negative positions, overflow and
  invalid handles/origins leave the cursor and output unchanged. In this
  subset a successful low DWORD of 0xffffffff has the same return value
  as failure. With `--win32-threads` the guest can distinguish them:
  successful ambiguous seeks explicitly clear last error, while failed
  seeks report a nonzero error.
  `GetFileSize` returns the low DWORD and, if requested, writes a checked
  high DWORD; invalid output is rejected without a guest memory fault.
  Size and close operate on the virtual handle table.
- `GetFileSizeEx` writes an eight-byte length without moving the file cursor.
  `SetFilePointerEx` takes a 64-bit distance and optionally writes the new
  cursor. This read-only model allows seeking past EOF up to the largest
  signed 64-bit position. Reads there return no bytes and the file size stays
  the same. A failed seek leaves the cursor unchanged.
- `GetFileAttributesW` queries a mapped name before opening it, including
  empty files, and returns `FILE_ATTRIBUTE_READONLY` or
  `INVALID_FILE_ATTRIBUTES`. In tree mode named directories instead
  return [FILE_ATTRIBUTE_DIRECTORY](https://learn.microsoft.com/windows/win32/fileio/file-attribute-constants)
  (0x10) and have zero extent. `GetFileAttributesExW` supports
  `GetFileExInfoStandard` only and writes a 36-byte
  [WIN32_FILE_ATTRIBUTE_DATA](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/ns-fileapi-win32_file_attribute_data)
  record with the length and fixed synthetic timestamps (1970-01-01
  UTC for creation, access and modification; no host metadata). Missing
  names, invalid pointers and unsupported information levels fail without
  changing the output, allocating handles or moving any cursor.
- Named [CreateFileA](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-createfilea),
  [GetFileAttributesA](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getfileattributesa)
  and [GetFileAttributesExA](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getfileattributesexa)
  use the identical read-only virtual lookup, access flags, file and
  directory handles, canonical identities and metadata as the W calls.
  This narrow ABI accepts only a NUL-terminated ASCII byte path of at
  most 260 bytes including the terminator. It reads no bytes beyond
  the first NUL and rejects non-ASCII, unterminated or inaccessible
  input with 87 rather than guessing a native ANSI/OEM code page.
  All seven arguments of CreateFileA are consumed, including the
  three stack arguments. GetFileAttributesExA returns the same
  36-byte record and snapshots its name before writing an overlapping
  output. Repeated named imports bind the same live virtual file table,
  and invalid requests do not allocate handles, write records or
  move existing cursors. No host paths or host code-page translation.
- [`GetFileTime`](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getfiletime)
  accepts a virtual file or directory handle with the modeled
  read-attributes right and three optional eight-byte
  FILETIME output pointers. All requested spans must be writable and
  disjoint before any is written; null outputs are omitted, including
  all three at once. Each result is the same fixed FILETIME
  (116444736000000000, 1970-01-01 UTC), also used by the named
  attribute and search records. Reading, seeking, reopening or elapsed
  virtual time does not change it. With thread services enabled, wrong
  handle types or closed handles report ERROR_INVALID_HANDLE,
  handles without the explicit attribute right ERROR_ACCESS_DENIED, and invalid output spans
  ERROR_INVALID_PARAMETER; success preserves the caller's last error.
  No host file times, access-time updates or SetFileTime are provided.
- [`GetFileInformationByHandle`](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getfileinformationbyhandle)
  writes a 52-byte `BY_HANDLE_FILE_INFORMATION` record for either a
  readable or metadata-only virtual file/directory handle. Attributes and three
  timestamps match the named queries. One synthetic volume (serial 1)
  has a nonzero file index for each canonical name: the one-based
  ordinal in the immutable sorted file inventory. Directories receive
  their own sorted ordinals after all file IDs (root first). Reopening or using
  another spelling/path that normalizes to the same name preserves
  identity; different canonical names retain distinct indexes even if
  the bytes are identical. These IDs are scoped to this guest table,
  not permanent or host disk identities. Link count is 1.
- [`GetFileInformationByHandleEx`](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-getfileinformationbyhandleex)
  supports seven read-only fixed record classes, using their Win64
  layouts: FileBasicInfo (0, 40 bytes: four fixed timestamps including
  change time, file/directory attributes and zero padding), FileStandardInfo
  (1, 24 bytes: allocation and EOF lengths both equal the supplied
  byte count (zero for directories), link count 1, delete-pending zero,
  directory flag 1 for directories and 0 for files, zero padding),
  [FileCompressionInfo](https://learn.microsoft.com/en-us/windows/win32/api/winbase/ns-winbase-file_compression_info)
  (8, 16 bytes: byte extent followed by COMPRESSION_FORMAT_NONE and
  zero unit, chunk, cluster shifts and reserved bytes; zero extent
  for directories), FileAttributeTagInfo (9, eight bytes: attributes
  and zero reparse tag),
  [FileStorageInfo](https://learn.microsoft.com/en-us/windows/win32/api/winbase/ns-winbase-file_storage_info)
  (16, 28 bytes: seven DWORDs, the four descriptive logical/
  physical/effective sector sizes are each 512, flags 3 for aligned
  device and partition, both alignment offsets zero), and
  [FileAlignmentInfo](https://learn.microsoft.com/en-us/windows/win32/api/winbase/ns-winbase-file_alignment_info)
  (17, four bytes: FILE_BYTE_ALIGNMENT zero, consistent with the
  existing unaligned synchronous byte reads), plus
  FileIdInfo (18, 24 bytes: 64-bit volume serial
  and a 128-bit little-endian representation of the same file index).
  The class and buffer size use their low DWORDs. The declared size
  must hold the full record; only that record's span is written, not
  the unused capacity. Invalid output, insufficient size and unsupported
  classes fail with ERROR_INVALID_PARAMETER for fixed records; a nonfile/nondirectory or closed
  handle returns ERROR_INVALID_HANDLE. Both calls return 1 on success,
  0 on failure; success preserves optional last error. Neither changes
  a cursor, allocates a handle nor reads host metadata. Allocation length
  is a property of the byte-backed synthetic file, not a disk layout.
  Sector geometry is descriptive and fixed for the one synthetic
  volume in both flat and tree modes, not a physical device query,
  block allocator, atomic-write promise or uncached-I/O support.
- [GetCompressedFileSizeW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getcompressedfilesizew)
  and its ASCII A alias return the same uncompressed logical byte
  extent as GetFileSize and FileCompressionInfo, without allocating
  a handle. The optional high DWORD is zero for this bounded store.
  All failure routes return 0xffffffff, with no high-DWORD write:
  malformed name/output 87, missing file/parent 2/3, directory 5.
  Name resolution completes before writing an overlapping output.
  Both modes preserve file contents, open positions, handle IDs
  and success last error, with no host lookup, disk clusters,
  compression, links or sparse-file allocation.
- [FileStreamInfo](https://learn.microsoft.com/en-us/windows/win32/api/winbase/ns-winbase-file_stream_info)
  (7) returns a single 38-byte record for each regular file in flat
  or tree mode, including metadata-only and empty files. The 24-byte
  header contains a zero next offset, name byte length 14, and
  identical 64-bit stream and allocation lengths; the UTF-16LE
  name `::$DATA` follows without a terminator. The guest output must
  be eight-byte aligned. A short capacity fails with
  ERROR_INSUFFICIENT_BUFFER without publishing a partial record;
  an invalid aligned span or misaligned output fails with
  ERROR_INVALID_PARAMETER. Directories have no byte stream in this
  model and return ERROR_NO_MORE_FILES. The unnamed stream describes
  existing bytes, not a new path spelling; alternate named streams,
  physical allocation and compression are absent.
- In explicit tree mode only, eight volume-discovery imports describe
  the one synthetic C: drive: [GetLogicalDrives](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getlogicaldrives)
  returns mask 4 and [GetLogicalDriveStringsW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getlogicaldrivestringsw)
  writes five WCHARs (`C:\` followed by two NULs), returning four on
  success and five required units on a short/zero capacity without a write.
  [GetDriveTypeW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getdrivetypew)
  accepts a null root (current synthetic drive), case-insensitive
  `C:\` or the explicit extended DOS volume-root alias, with slash
  normalization. It returns DRIVE_FIXED (3) for that descriptive
  drive, DRIVE_NO_ROOT_DIR (1) for other roots, or DRIVE_UNKNOWN (0)
  for an unreadable/malformed string. GetLogicalDriveStringsA writes
  the same five-unit multi-string as five ASCII bytes rather than ten
  UTF-16 bytes. GetDriveTypeA accepts the same root aliases through
  the existing 260-byte ASCII-only path reader, not a host code page.
  Non-ASCII or unterminated input fails with DRIVE_UNKNOWN and error 87.
  No directory above the explicit `C:\Xpider` tree becomes accessible.
- [GetVolumeInformationW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getvolumeinformationw)
  accepts that same volume root; the
  [by-handle variant](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getvolumeinformationbyhandlew)
  accepts any live file or directory handle in the tree, including
  metadata-only or list-only handles. Both consume all eight Win64
  arguments. Optional outputs are the UTF-16 NUL-terminated label
  `Xpider` (7 WCHARs), filesystem name `XpiderVFS` (10),
  DWORD serial 1 matching the existing identity records, maximum
  component length 259 UTF-16 units (the actual admitted bound), and
  flags FILE_UNICODE_ON_DISK | FILE_READ_ONLY_VOLUME (0x80004).
  No case preservation, write capability, persistent disk layout,
  host metadata or filesystem type is claimed. Buffer capacities use
  their low DWORD, omitted pointers ignore their capacity, and only
  the actual output spans are written. Check all requested lengths
  and nonoverlapping writable spans before any change, including at
  the end of the 64-bit address space. The root is read before writes,
  permitting input/output aliasing. Short string outputs fail with
  ERROR_INSUFFICIENT_BUFFER (122), unknown roots with 3, invalid
  pointers/overlaps with 87 and wrong/closed handles with 6; success
  preserves last error. Queries allocate no handles and change neither
  byte nor directory cursors. GetVolumeInformationA shares the
  root and eight-argument validation, DWORD fields and error behavior;
  its two strings occupy seven and ten ASCII bytes, including NULs.
  Root input can alias an output because it is snapshotted first.
  There is no narrow by-handle variant; the defined W entry is retained.
  No physical capacity is implied.
- Tree-only [GetVolumeNameForVolumeMountPointW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getvolumenameforvolumemountpointw)
  and its ASCII A alias map the explicit `C:\` / `\\?\C:\` root and the
  fixed identity itself to `\\?\Volume{00000000-0000-0000-0000-000000000001}\`.
  This 50-code-unit NUL-terminated synthetic name is constant across
  supplied trees, not a host UUID or a permanent disk identifier.
  Matching is case-insensitive, requires the trailing backslash, and
  does not accept directory names or other GUIDs. Capacity uses the
  low DWORD, including NUL; shorter capacities fail with 122 and no write.
  [GetVolumePathNamesForVolumeNameW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getvolumepathnamesforvolumenamew)
  and A accept only the fixed GUID and return the single mount
  MULTI_SZ `C:\\0\0` (five code units including both NULs), plus
  the required/copy count 5 in a mandatory writable DWORD. A short
  capacity including null output/zero capacity writes only this count
  and fails with 234; deliberately no partial mount strings are written.
  Check the actual or short declared output span and the count span for
  writable, disjoint storage before either write. Both APIs read the
  complete name before publishing so input storage may be reused.
  Unknown names fail with 3, malformed pointers or spans with 87,
  and success leaves last error. The GUID is a descriptive identity
  accepted only by these two query pairs, not a new CreateFile namespace
  or a handle to an underlying device. No mount mutation, host
  enumeration, allocation, or raw device access is introduced.
- Tree-only [FindFirstVolumeW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-findfirstvolumew)
  and its ASCII A alias enumerate that same one descriptive volume,
  even for an empty tree. The first call validates a low-DWORD
  character capacity of at least 50 and a complete writable
  terminated GUID span before issuing a search reference from the
  non-recycling handle namespace; it publishes only the actual
  50 character units. Success returns the typed reference and
  preserves last error. Short capacity fails with 122, invalid
  argument/span with 87, full shared search quota with 4, and
  exhausted handle namespace with 8; failure returns
  INVALID_HANDLE_VALUE and leaves output and allocation unchanged.
  [FindNextVolumeW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-findnextvolumew)
  and A validate the same output arguments but a live volume search
  is already exhausted, returning zero and error 18 without writing.
  [FindVolumeClose](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-findvolumeclose)
  alone releases that reference, returning 1 without changing last
  error. Wrong/stale search handles fail with 6, and volume searches
  cannot be used with file/stream enumeration, FindClose, CloseHandle
  or DuplicateHandle. File, stream and volume searches share the
  same 32-reference quota and contribute to live process handle
  accounting. No additional volume, host disk or mount enumeration,
  device access, file mutation or storage allocation is introduced.
- Tree-only [GetVolumePathNameW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getvolumepathnamew)
  and its A alias classify a bounded lexical path on the single
  descriptive volume, independently of whether that file or directory
  exists. Accept the bare C: specifier, C: root, the explicit extended
  DOS root, and relative or rooted paths allowed by the same tree
  resolver, including one trailing separator. W uses at most 260
  UTF-16 units including the terminator; A uses the existing 260-byte
  ASCII subset; resolved absolute lexical paths retain their existing
  limit. The result is the fixed uppercase `C:\\` or
  `\\\\?\\C:\\` for an extended input. Capacities use the low DWORD:
  four or eight characters including NUL are sufficient, respectively;
  exactly one character less omits the trailing separator, while
  smaller capacities fail with 122. Empty input fails with last error
  zero, other invalid inputs or writes with 87. Snapshot the input,
  then write only the actual complete result (permitting aliasing);
  success returns 1 and preserves last error. Missing lexical tails
  do not imply accessible files. No parent traversal, foreign drive,
  remote mount, junction, generic DOS device, or host lookup is added.
- Tree-only [GetDiskFreeSpaceExW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getdiskfreespaceexw)
  and its A alias report the fixed logical capacity of the supplied
  immutable volume. The directory can be null (current synthetic
  drive), the same C: volume-root alias or an existing directory
  within the explicit tree, including a relative directory under the
  current directory. One trailing directory separator is accepted;
  the same path restrictions apply, with the narrow 260-byte ASCII
  subset for A. This is a byte-level description: total capacity is
  the sum of every canonical file's immutable logical length once
  (including equal bytes at distinct paths), and free/available bytes
  are both zero. Handles, mappings, private views and the selected
  subdirectory do not change the volume's total. Empty volumes have
  zero capacity. Up to three optional eight-byte ULARGE_INTEGER
  outputs are validated together for writable and disjoint spans
  before any write, including the case where a result reuses the
  snapshotted path storage. Success returns 1 and preserves last
  error; missing directories report 3, file names 267, invalid
  paths or outputs 87. No host storage, per-user quota, physical
  disk geometry or writable allocation mechanism is exposed.
- Tree-only [GetDiskFreeSpaceW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getdiskfreespacew)
  and its ASCII A alias project that same immutable volume into
  descriptive legacy geometry. Null selects the synthetic current
  drive; only the same C: root aliases (including the trailing separator
  and supported extended spelling) are accepted, not subdirectories.
  Four mandatory DWORD outputs report one sector per cluster, 512 bytes
  per sector (matching FileStorageInfo), zero free clusters and the
  ceiling of aggregate logical bytes divided by 512. The empty volume
  therefore reports zero clusters. This rounded extent is not per-file
  physical allocation; GetDiskFreeSpaceEx retains exact byte lengths.
  Read the root before validating all four exact disjoint writable
  spans, including the fifth guest argument on the stack; permit root
  storage reuse and preserve last error on success. Invalid pointers,
  overlapping outputs or undecodable input report 87; unknown roots
  report 3, with no partial output. No host disk or allocation is added.
- Tree-only [GetDiskSpaceInformationW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getdiskspaceinformationw)
  and its ASCII A alias use the same root validation and aggregate
  sector ceiling as GetDiskFreeSpace. The mandatory 96-byte
  [DISK_SPACE_INFORMATION](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/ns-fileapi-disk_space_information)
  record contains eleven QWORDs followed by two DWORDs. Actual total,
  caller total and used allocation units are all the rounded aggregate
  logical extent; all available, pool-unavailable, reserve, committed
  and pool fields are zero. The final fields give one sector per unit
  and 512 bytes per sector. An empty tree has zero units. No quota,
  storage pool, writable allocation or physical disk exists in this
  model. The root is fully read before publication, permitting overlap
  with the exact writable output. Success returns S_OK (0) and leaves
  last error unchanged; unknown roots return 0x80070003 (last error 3),
  invalid pointers or spans return 0x80070057 (last error 87); no partial
  publication. These are HRESULTs, not the legacy BOOL results.
- FileNameInfo (2) is available for live file/directory handles in the
  explicit tree, including metadata-only handles. Its
  [FILE_NAME_INFO](https://learn.microsoft.com/en-us/windows/win32/api/winbase/ns-winbase-file_name_info)
  record is a DWORD giving the UTF-16 byte length followed by that exact
  nonterminated name. It uses the same canonical driveless value as
  GetFinalPathNameByHandleW volume-name-none, e.g. `\Xpider\asset`.
  It remains valid across cwd changes and supports the full bounded
  tree depth rather than the 260-WCHAR lexical path limit. On a
  capacity of at least four bytes but less than the whole record, it
  writes only the required name byte length, returns zero and sets
  ERROR_MORE_DATA (234). Shorter capacity or an inaccessible actual
  write span fails with 87 without writing anything. A successful
  call leaves last error, unused capacity, file positions and
  enumeration cursors unchanged. Flat mode has no canonical parent
  namespace and does not provide this class.
- FileNormalizedNameInfo (24) uses the same bounded FILE_NAME_INFO
  record as class 2, including the four-byte required-length-only
  response on short capacity. The
  [Win32 class enumeration](https://learn.microsoft.com/en-us/windows/win32/api/minwinbase/ne-minwinbase-file_info_by_handle_class)
  and [normalized name information](https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-fsa/3d5c68f8-fbc5-4f94-a51d-3600a319fd45)
  describe the canonical volume-relative name; the synthetic tree
  already uses a single casefolded name per identity, without short
  names or a separate on-disk case spelling. This subset therefore
  returns the exact same name for both classes and retains its
  existing checked-buffer and metadata-only access conventions.
- FileCaseSensitiveInfo (23) returns exactly one zero DWORD for
  directory handles with read-attributes access, representing the
  fixed case-insensitive lookup policy. See
  [FILE_CASE_SENSITIVE_INFORMATION](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/ntifs/ns-ntifs-_file_case_sensitive_information)
  and [query access requirements](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/ntifs/nf-ntifs-ntqueryinformationfile).
  Ordinary file handles and shorter or inaccessible outputs fail
  with 87, directories lacking read-attributes access with 5, and
  invalid or nonfile handles with 6. Both classes use low DWORD
  class and capacity arguments and preserve last error on success;
  they do not consume enumeration entries or change file offsets.
  No host lookup, alternate short name, case-preservation claim,
  or changeable directory policy is added.
- The same extended information API accepts FileFullDirectoryInfo (14)
  and FileFullDirectoryRestartInfo (15) on listable handles in the explicit
  immutable tree. It returns as many complete immediate child records in
  canonical sorted order as fit in the low DWORD buffer capacity, starting
  at that handle's independent enumeration cursor (or zero for restart).
  The [FILE_FULL_DIR_INFO](https://learn.microsoft.com/en-us/windows/win32/api/winbase/ns-winbase-file_full_dir_info)
  layout has a 68-byte fixed prefix: next offset, zero FileIndex, four
  fixed timestamps, EOF/allocation lengths, attributes, UTF-16 byte
  length and zero EaSize. Directory lengths are zero; file lengths are
  the supplied byte counts. The name follows without a terminator.
  Intermediate entries are padded with zeros to an eight-byte relative
  boundary; the last next offset is zero and its name ends the output.
  This subset accepts unaligned guest buffer addresses and writes only
  the complete selected record span, not the unused capacity. Invalid
  address or ordinary file use returns error 87, missing/wrong handle
  type 6, insufficient listing access 5, too little space for one record
  122 or exhausted/empty enumeration 18. No error consumes entries or
  rewinds an existing cursor, even for a failed restart; on success the
  cursor commits after the entire output write and last error is preserved.
  Other handles, current directory changes, fixed metadata queries and
  FindFirstFile searches are independent. No dot entries, allocation
  geometry, extended attributes, file ID in the FileIndex field, mutable
  tree, host listing or backup privilege is introduced.
- FileIdExtdDirectoryInfo (19) and FileIdExtdDirectoryRestartInfo (20)
  follow the same checked directory batching, but use the
  [FILE_ID_EXTD_DIR_INFO](https://learn.microsoft.com/en-us/windows/win32/api/winbase/ns-winbase-file_id_extd_dir_info)
  layout. Its 88-byte prefix is the full directory prefix plus a
  zero DWORD reparse tag and a 16-byte identity matching FileIdInfo
  for the named child. The UTF-16 leaf immediately follows, with
  the same relative eight-byte record alignment and final exact end.
  All directory record layouts use one cursor per open directory
  object, so switching classes continues at the next child and any
  restart class rewinds that shared cursor only after a successful
  publication. Duplicate handles share it; independent opens do not.
  No layout creates child handles or reveals host identity.
  See also the [record alignment specification](https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-fscc/36172f0b-8dce-435a-8748-859978d632f8).
- FileIdBothDirectoryInfo (10) and FileIdBothDirectoryRestartInfo
  (11) use the same checked batching and shared cursor with the
  [FILE_ID_BOTH_DIR_INFO](https://learn.microsoft.com/en-us/windows/win32/api/winbase/ns-winbase-file_id_both_dir_info)
  layout. The 104-byte prefix contains the same 68-byte full
  directory header followed by zero ShortNameLength, alignment
  byte, twelve zero WCHAR short-name units, two zero alignment bytes
  and a QWORD FileId at offset 96. This ID matches the synthetic
  legacy file index and low QWORD of the 128-bit FileIdInfo identity.
  No 8.3 alias is invented. UTF-16 leaf names begin at offset 104
  without a terminator. Relative alignment, complete-prefix
  selection, exact output span, access/lifetime checks, and
  commit-after-publication rules are identical to the existing
  directory classes, including failed restart and duplicate handles.
- `GetFileType` reports FILE_TYPE_DISK (1) for the virtual file and
  directory handle types, including metadata-only handles. Unknown,
  closed, search and mapping handles return FILE_TYPE_UNKNOWN (0)
  with optional last error 6; success preserves last error. This
  is a type label only, not a physical disk or volume query.
- `FindFirstFileW(pattern, output)`, `FindNextFileW(search, output)`
  and `FindClose(search)` enumerate the same virtual contents without
  opening any data file. The base-name pattern is case-folded and supports
  `*` (zero or more characters), `?` (one case-folded character except
  that it consumes nothing at a period or end of name), and `*.*`
  (all files); brackets are literal. A period immediately before a
  wildcard may match end of name, so `readme.*` also finds `readme`
  and `file.t??` finds `file.t`, `file.tx` and `file.txt`.
  Matching uses bounded iterative reachability, not shell globs or
  regex backtracking. This is a subset of the documented
  [Win32 DOS matching rules](https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-fsa/0b034646-4e23-4874-8488-2adac231ff23):
  case-folded Unicode code points are retained, raw DOS wildcard
  operators and trailing-period tree paths are not admitted, and flat
  paths still collapse to a base name. Tree mode resolves the parent exactly and applies
  the pattern only to immediate child names, including directories with
  directory attributes and zero extent. No recursive glob or implicit
  dot entries are created; `dir/*` lists that directory, `dir` matches
  the directory entry in the root. See
  [FindFirstFileW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-findfirstfilew). Patterns and returned canonical names must fit a
  NUL-terminated 260-WCHAR field; longer or unrepresentable names are
  omitted from enumeration, not truncated. Results are ordered by
  canonical name and written to a 592-byte Win64
  [WIN32_FIND_DATAW](https://learn.microsoft.com/en-us/windows/win32/api/minwinbase/ns-minwinbase-win32_find_dataw)
  record with file or directory attributes, length, the same fixed timestamps, zero reserved
  fields and no alternate name. Each search keeps an independent cursor.
  The first call returns a search handle or INVALID_HANDLE; the next
  call returns 1 for a match or 0 for exhaustion/rejection without writing
  or advancing on rejection. With `--win32-threads`, a valid exhausted
  search reports ERROR_NO_MORE_FILES rather than an invalid-handle error.
  Up to 32 filename/stream searches combined may be live, including exhausted searches until
  FindClose. FindClose, not CloseHandle, releases them; ordinary file
  operations reject search handles. No host paths or metadata are read.
- `FindFirstFileA` and `FindNextFileA` share the same search
  table, case-folded canonical names, ordering, and cursor. Narrow input
  is restricted to ASCII with a 260-byte bound including NUL. The exact
  320-byte Win64 [WIN32_FIND_DATAA](https://learn.microsoft.com/en-us/windows/win32/api/minwinbase/ns-minwinbase-win32_find_dataa)
  layout includes the fixed 44-byte header, 260-byte name, 14-byte
  alternate name and two zero alignment bytes. Canonical Unicode names
  that cannot be represented in ASCII return error 1113, without
  allocating a first-search handle or advancing an existing cursor;
  the caller can retrieve that pending entry using FindNextFileW.
  Invalid or short output spans return 87 without consuming a match.
  No native code-page conversion, substitution or host enumeration is
  performed. All names retain the earlier canonicalization rules.

- [`FindFirstFileExW`](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-findfirstfileexw)
  and its ASCII A counterpart accept the six Win64 arguments, including
  the fifth search-filter pointer (must be null) and sixth flags DWORD.
  Info levels FindExInfoStandard (0) and FindExInfoBasic (1) return
  identical full records because this namespace has no short names.
  Search operations FindExSearchNameMatch (0) and
  [FindExSearchLimitToDirectories (1)](https://learn.microsoft.com/en-us/windows/win32/api/minwinbase/ne-minwinbase-findex_search_ops)
  select all matching entries or only matching immediate directories
  respectively. The directory filter is actually applied in the explicit
  tree, and yields no match in flat mode. Additional flags may be zero
  or FIND_FIRST_EX_LARGE_FETCH (2), an advisory hint with no effect on
  the already-bounded captured queue. The case-sensitive, physical-only
  and device-search options are unsupported and rejected with 87.
  Invalid enumerations/flags/filter pointers fail before allocating a
  handle or writing output. The same shared FindNextFileA/W and FindClose
  paths preserve ordering, error rules, quota, and canonical Unicode records.

- [FindFirstStreamW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-findfirststreamw)
  accepts a bounded, terminated UTF-16 virtual file name in flat or
  tree mode, FindStreamInfoStandard (low DWORD 0), a full writable
  [WIN32_FIND_STREAM_DATA](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/ns-fileapi-win32_find_stream_data)
  span and low DWORD flags 0. It resolves the same explicit named
  file identities as the other queries, excluding wildcard/alternate
  stream selectors. Every regular file, even one containing zero bytes,
  has exactly one default data stream. The complete 600-byte record
  contains the signed 64-bit nonnegative file size and 296 WCHARs:
  the UTF-16LE name `::$DATA` with terminating NUL and zero padding.
  The input is snapshotted before publishing even to aliased storage;
  a malformed name, split or invalid output, unsupported info
  level or flags returns INVALID_HANDLE/87 without allocation.
  Missing file or parent preserves the existing 2/3 distinction.
  Directories have no data streams and return INVALID_HANDLE/38.
  [FindNextStreamW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-findnextstreamw)
  on the issued reference returns 0/38 (ERROR_HANDLE_EOF) with no output,
  because the only stream was already reported. It checks the complete
  output span, and closed or other handle types return 0/6 with
  valid output. Filename search APIs cannot consume stream references.
  Both search types share the 32-reference quota and non-recycling
  handle allocator; exhausted references count until FindClose but
  are not file handles, mapping handles or duplicable objects.
  The default stream is metadata consistent with FileStreamInfo,
  not a new stream path or alternate stream facility. No host paths,
  streams, file reads, or read counters are involved.

- [`SearchPathW`](https://learn.microsoft.com/en-us/windows/win32/api/processenv/nf-processenv-searchpathw)
  and its ASCII A counterpart are available only in the explicit tree.
  They accept a bounded semicolon-separated ordered list of virtual
  directories (relative to the current directory or rooted under
  `C:\Xpider`); a null list means only the current virtual directory.
  The filename must be a single ordinary leaf. An optional dot-prefixed
  extension is appended only to a leaf without a dot. Empty list
  components, invalid names, foreign roots and traversal are rejected
  even if an earlier directory would contain the file. Missing
  directories are skipped; the first existing ordinary file wins.
  A list with no existing directories yields error 3 and a search
  with no matching file in an existing directory yields error 2.
  All three inputs use the bounded 260-character convention. The result
  is the canonical absolute path, with an optional QWORD pointer to its
  leaf. Insufficient capacity returns the required units including NUL,
  without publishing either output; success excludes NUL. Both output
  spans are checked before either write, and aliased inputs are captured
  first. ASCII projection rejects an unrepresentable result with 1113.
  This is a guest-only file lookup, not a system/registry/PATH search
  or a DLL loading mechanism; no handle or host access is involved.

- [`CreateFileMappingW`](https://learn.microsoft.com/windows/win32/api/memoryapi/nf-memoryapi-createfilemappingw)
  accepts a readable virtual file handle, PAGE_READONLY (2) or PAGE_WRITECOPY (8), null security
  and name pointers, and a high/low DWORD maximum size (zero means the
  whole file). It consumes both extra Win64 stack arguments. A
  nonzero maximum must fit within the immutable file; empty files fail.
  [`MapViewOfFile`](https://learn.microsoft.com/windows/win32/api/memoryapi/nf-memoryapi-mapviewoffile)
  accepts FILE_MAP_READ (4) or FILE_MAP_COPY (1), a 64 KiB-aligned unsigned file offset
  (two DWORDs), and a fifth stack argument containing the 64-bit byte
  length; zero extends to the mapping's end. The whole requested span
  must fit within the mapping. The first available aligned address in a
  separate synthetic 64 MiB arena is chosen, avoiding other guest
  mappings. Both supported creation protections describe the same
  immutable backing object. Each FILE_MAP_READ view is an exact
  read-only guest memory snapshot. FILE_MAP_COPY creates an independent
  exact writable copy of the selected bytes, eagerly charged in full
  against the guest memory quotas. Writes are private to that one view;
  simultaneously mapped siblings, the mapping object, original file
  and subsequent views retain their original bytes. Unmap discards the
  copy. Both view kinds are non-executable. No native page-fault-driven
  copy-on-write, page rounding, host mapping, named/shared writable
  memory, writeback or paging-file backing is modeled. Up to 32 mapping
  handles and 32 views may be live, subject
  to the existing guest memory quotas. Closing the source file does
  not invalidate its mapping; closing the mapping does not invalidate
  any existing view. [`UnmapViewOfFile`](https://learn.microsoft.com/windows/win32/api/memoryapi/nf-memoryapi-unmapviewoffile)
  requires the exact still-owned view base, returns 1 on success and
  releases the guest region. Unmapped addresses can be reused; mapping
  handles share the monotonic file/search namespace and are not recycled.
  [MapViewOfFileEx](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-mapviewoffileex)
  consumes the same five arguments plus a full 64-bit requested base
  in the sixth Win64 position. A null base uses the existing first-fit
  path. A nonzero address must be 64 KiB-aligned, inside the same
  synthetic view arena, with the entire selected byte extent available.
  It succeeds only at that exact base; it does not replace occupied
  regions, move another mapping, or silently fall back to first fit.
  A live owned view record remains reserved even after trusted setup
  removes or replaces its memory region. Misalignment returns 1132;
  an aligned address outside the arena or colliding with an existing
  span returns 487. Quotas, per-process isolation, read-only/private-copy
  permissions, and source/handle lifetime rules are unchanged.
  Views do not move file cursors or make any new file accessible.
  Invalid or unsupported mapping calls return zero; optional last-error
  codes include 5 for access, 6 for wrong handles, 8 for capacity,
  87 for invalid arguments/ranges, 487 for invalid view pointers,
  1006 for empty files and 1132 for misaligned in-range offsets.
- With both the virtual files and `--win32-threads` enabled, file services
  use the calling thread's TEB-backed last-error slot. The existing
  synthetic return values, checked pointers and immutable data remain:
  missing names or unmatched patterns report 2 (FILE_NOT_FOUND);
  tree mode missing parents report 3 (PATH_NOT_FOUND), malformed paths
  report 87, and directory opens without the explicit flag report 5;
  a full search or directory-handle table reports 4 (TOO_MANY_OPEN_FILES);
  metadata-only reads/seeks and directory byte-stream operations report 5 (ACCESS_DENIED); unknown, closed or wrong-kind
  handles report 6 (INVALID_HANDLE); exhaustion of the monotonic handle
  namespace reports 8 (NOT_ENOUGH_MEMORY); an exhausted search reports
  18 (NO_MORE_FILES); conflicting read-share opens report 32;
  byte-range conflicts report 33 and exact unlock misses report 158;
  unsupported arguments, bad output spans or
  unrepresentable cursor positions report 87 (INVALID_PARAMETER);
  negative resulting positions report 131 (NEGATIVE_SEEK). Successful
  calls, including a zero-byte EOF read, preserve last error except for
  the explicitly ambiguous SetFilePointer result above. Closing a file
  through the combined handle dispatcher also reports 6 if no matching
  object exists. These are bounded synthetic errors, not a complete
  Windows filesystem or security model. Other runtime configurations
  retain the previous return-only behaviour.
- Limits: 32 files, 16 MiB each and 64 MiB in total. The explicit tree
  has at most 481 directories including its root (225 without explicit
  declarations). The CLI
  remains flat. No writes, deletion or cross-process sharing; only the
  bounded guest-local read-share and exclusive range rules above apply.

## Synthetic services

- Imports are resolved only from the explicit registry passed to
  `create_pe_cpu`; the runtime never guesses a symbol and the default
  command-line mode registers nothing.
- `--experimental-kernelx` registers one reference-derived KernelX experiment
  (`GetConsoleType`), and `--win32-tls` registers synthetic `TlsAlloc`,
  `TlsFree`, `TlsSetValue` and `TlsGetValue` implementations plus
  the four callback-free FLS counterparts.
- The TLS services keep their values in a runtime-side table with 64 indexes,
  so `TlsAlloc` returns `0` upwards and `TLS_OUT_OF_INDEXES` when exhausted.
  Allocation is process-wide; each cooperative thread reads and writes its
  own full-width pointer value. New threads read zero for unset indexes.
  Freeing an index discards values for all threads; recycling it starts
  with zero again. Index arguments use the low DWORD. The
  [Win32 TLS reference](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-tlsalloc)
  describes this allocation and slot model. Python callers can opt in with
  `create_pe_cpu(..., win32_tls=True)`; standalone `tls_services(table)`
  uses thread zero unless given a thread-index callback. These are separate
  from the module TLS block published through `ThreadLocalStoragePointer`,
  which models `__declspec(thread)` data. When `--win32-threads` is also
  enabled, the services use the calling thread's TEB-backed last-error
  slot. In particular, a successful
  [TlsGetValue](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-tlsgetvalue)
  clears last error to zero, whether the retrieved pointer is null or
  nonzero. A rejected index returns zero and sets the synthetic
  ERROR_INVALID_PARAMETER (87); this bounded model requires a live
  allocation, rather than accepting arbitrary indexes in range.
  TlsSetValue and TlsFree similarly report 87 for rejected indexes;
  TlsAlloc exhaustion sets ERROR_NOT_ENOUGH_MEMORY (8). Successful
  allocation, free and set preserve last error. Without the thread
  services (or an explicit Python `set_last_error` callback), no error
  slot is exposed by TLS alone. There is no per-worker static TLS
  or TLS destructor support.
- The same `--win32-tls` opt-in enables
  [FlsAlloc](https://learn.microsoft.com/en-us/windows/win32/api/fibersapi/nf-fibersapi-flsalloc),
  [FlsFree](https://learn.microsoft.com/en-us/windows/win32/api/fibersapi/nf-fibersapi-flsfree),
  [FlsSetValue](https://learn.microsoft.com/en-us/windows/win32/api/fibersapi/nf-fibersapi-flssetvalue)
  and [FlsGetValue](https://learn.microsoft.com/en-us/windows/win32/api/fibersapi/nf-fibersapi-flsgetvalue).
  Each synthetic thread has one implicit fiber, consistent with the
  no-fiber-switching case. A separate process-wide FLS table has 64
  indices (0..63), independent of every TLS index, including numerically
  equal ones. Slot arguments use the low DWORD, values are opaque QWORDs.
  FlsAlloc accepts only a null callback pointer: non-null callbacks
  return FLS_OUT_OF_INDEXES (0xffffffff) and error 87 without allocating.
  Exhaustion returns the same sentinel and error 8. Invalid or freed
  indices return zero with error 87; successful gets clear last error
  even for a null value, and other successful operations preserve it
  when thread services are enabled. Free clears the index for all
  threads without freeing guest memory; reallocation begins unset.
  The scheduler discards only the exiting implicit fiber's values
  before notifying thread completion, leaving allocated process indices
  and other threads unchanged. No real fiber objects, stack switching
  or destructor callbacks are executed. The standalone
  `fls_services(table)` helper accepts its own table and optional
  current-thread and last-error callbacks just like TLS.

## Synthetic GPU device

- `--gpu` maps 1 MiB of guest-visible video memory at `0x7FFA00000000`. The
  first 16 KiB are the 64x64 RGBA display target; the rest can hold guest
  buffers, textures and off-screen colour targets.
- `gpu.dll!SubmitCommands(buffer, words, event_handle)` runs this project's own
  command encoding: `0` NOP, `1` CLEAR(color), `2` FILL_RECT(x, y, w, h,
  color), `3` FENCE(value), `4` SET_VIEWPORT(x, y, w, h), `5`
  DRAW_TRIANGLE(x0, y0, x1, y1, x2, y2, color), `6` DRAW_INDEXED(vertex
  offset, index offset, index count, color), `7` SET_TEXTURE(offset, width,
  height), `8` DRAW_TEXTURED_QUAD(x, y, width, height), `9` SET_BLEND(mode),
  `10` SET_FILTER(mode), `11` DRAW_SHADED_TRIANGLE(x0, y0, color0, x1, y1,
  color1, x2, y2, color2), `12` SET_SCISSOR(x, y, w, h), `13` SET_CULL(mode),
  `14` CLEAR_DEPTH(value), `15` DRAW_TRIANGLE_Z(x0, y0, z0, x1, y1, z1, x2,
  y2, z2, color), `16` DRAW_TEXTURED_TRIANGLES(vertex offset, index offset,
  index count), `17` SET_WRAP(mode), `18` SET_DEPTH_STATE(comparison, write),
  `19` CLEAR_STENCIL(value), `20` SET_STENCIL_STATE(enabled, comparison,
  reference, read mask, write mask, fail, depth fail, pass),
  `21` SET_RENDER_TARGET(offset), `22` SET_COLOR_MASK(channels),
  `23` SET_TEXTURE_PITCH(offset, width, height, pitch),
  `24` RUN_SCALAR(code offset, word count, output offset),
  `25` RUN_WAVE32(code offset, word count, output offset),
  `26` RUN_WAVE32_BUFFER(code offset, word count, output offset,
  data offset, data size in bytes),
  `27` RUN_WAVE32_MUTABLE(code offset, word count, data offset,
  data size in bytes), `28` SET_DEPTH_STENCIL_ATTACHMENT(slot),
  `29` SET_TEXTURE_MIPS(offset, width, height, levels),
  `30` SET_TEXTURE_LEVEL(level), `31` COPY_COLOR_RECT(source offset,
  sx, sy, dx, dy, width, height), `32` READ_DEPTH_STENCIL(output offset),
  `33` GENERATE_TEXTURE_MIPS(offset, width, height, levels),
  `34` SET_TEXTURE_LOD(lod in 1/256 level units),
  `35` SET_WRAP_AXES(u mode, v mode),
  `36` SET_TEXTURE_FORMAT(offset, width, height, pitch, format),
  `37` SET_TEXTURE_FORMAT_MIPS(offset, width, height, levels, format),
  `38` SET_TEXTURE_SWIZZLE(red, green, blue, alpha),
  `39` SET_DEPTH_BIAS(constant, slope factor),
  `40` SET_BORDER_COLOR(rgba), `41` SET_ALPHA_STATE(compare, reference),
  `42` SET_INDEX_FORMAT(bytes), `43` SET_PRIMITIVE_TOPOLOGY(mode, restart),
  `44` SET_BLEND_EQUATION(rgb op, rgb source, rgb dest, alpha op, alpha source, alpha dest),
  `45` SET_DEPTH_TEXTURE_COMPARE(enable, comparison, reference, border depth),
  `46` DRAW_INDEXED_INSTANCED(vertex offset, index offset, index count,
  instance offset, instance count, color),
  `47` DRAW_TEXTURED_INSTANCED(vertex offset, index offset, index count,
  instance offset, instance count),
  `48` DRAW_VERTICES(vertex offset, first vertex, vertex count, color),
  `49` DRAW_TEXTURED_VERTICES(vertex offset, first vertex, vertex count),
  `50` DRAW_INDEXED_SHADED(vertex offset, index offset, index count),
  `51` SET_BASE_VERTEX(signed DWORD offset),
  `52` DRAW_TEXTURED_SHADED(vertex offset, index offset, index count),
  `53` SET_STENCIL_FACE(face, enabled, comparison, reference, read mask,
  write mask, fail, depth fail, pass),
  `54` SET_LOGIC_OP(truth table),
  `55` DRAW_SHADED_VERTICES(vertex offset, first vertex, vertex count),
  `56` DRAW_TEXTURED_SHADED_VERTICES(vertex offset, first vertex, vertex count),
  `57` DRAW_INDEXED_SHADED_INSTANCED(vertex offset, index offset, index count,
  instance offset, instance count),
  `58` DRAW_TEXTURED_SHADED_INSTANCED(vertex offset, index offset, index count,
  instance offset, instance count),
  `59` SET_TEXTURE_ARRAY(offset, width, height, levels, format, layer count),
  `60` SET_TEXTURE_LAYER(layer),
  `61` DRAW_TEXTURED_ARRAY_INSTANCED(vertex offset, index offset, index count,
  instance offset, instance count),
  `62` DRAW_TEXTURED_ARRAY_SHADED_INSTANCED(vertex offset, index offset, index count,
  instance offset, instance count),
  `63` RESOLVE_COLOR_RECT(source offset, sample count, sx, sy, dx, dy, width, height),
  `64` DRAW_MULTISAMPLE_TRIANGLE(plane offset, sample count, x0, y0, x1, y1, x2, y2, color),
  `65` CLEAR_MULTISAMPLE_DEPTH_STENCIL(depth offset, sample count, depth, stencil),
  `66` DRAW_MULTISAMPLE_TRIANGLE_Z(colour offset, depth offset, sample count, x0, y0, z0, x1, y1, z1, x2, y2, z2, color),
  `67` DRAW_MULTISAMPLE_TEXTURED_TRIANGLE(colour offset, depth offset, sample count, vertex offset, shaded),
  `68` DRAW_MULTISAMPLE_TEXTURED_INDEXED(colour offset, depth offset, sample count,
  vertex offset, index offset, index count, shaded),
  `69` RESOLVE_DEPTH_STENCIL(source offset, sample count, destination offset,
  depth mode, stencil mode),
  `70` DRAW_MULTISAMPLE_TEXTURED_ARRAY_INSTANCED(colour offset, depth offset,
  sample count, vertex offset, index offset, index count, instance offset,
  instance count, shaded),
  `71` DRAW_MULTISAMPLE_SHADED_INDEXED(colour offset, depth offset, sample count,
  vertex offset, index offset, index count),
  `72` SET_MULTISAMPLE_COVERAGE(sample mask, alpha-to-coverage enable),
  `73` DRAW_MULTISAMPLE_SHADED_INSTANCED(colour offset, depth offset, sample count,
  vertex offset, index offset, index count, instance offset, instance count),
  `74` SET_MULTISAMPLE_POSITIONS(sample count, pattern offset),
  `75` DRAW_MULTISAMPLE_SHADED_POINTS_LINES(colour offset, depth offset,
  sample count, vertex offset, index offset, index count),
  `76` DRAW_MULTISAMPLE_TEXTURED_POINTS_LINES(colour offset, depth offset,
  sample count, vertex offset, index offset, index count, shaded),
  `77` SET_DEPTH_BOUNDS(enable, minimum, maximum),
  `78` SET_BLEND_CONSTANT(rgba),
  `79` SET_COLOR_TRANSFER(mode),
  `80` RESOLVE_COLOR_RECT_SRGB(source offset, sample count, sx, sy, dx, dy, width, height),
  `81` SET_DEPTH_RANGE(minimum, maximum),
  `82` GENERATE_TEXTURE_MIPS_SRGB(offset, width, height, levels),
  `83` SET_FILL_MODE(mode),
  `84` DRAW_INDEXED_INDIRECT(vertex offset, index offset, instance offset, argument offset, mode, color),
  `85` DRAW_MULTISAMPLE_INDEXED_INDIRECT(colour offset, depth offset, sample count,
  vertex offset, index offset, instance offset, argument offset, mode),
  `86` RUN_WAVE32_GRID(code offset, word count, output offset, groups x, groups y, groups z),
  `87` RUN_WAVE32_GRID_BUFFER(code offset, word count, output offset, groups x, groups y, groups z,
  data offset, data size),
  `88` RUN_WAVE32_GRID_MUTABLE(code offset, word count, groups x, groups y, groups z,
  data offset, data size),
  `89` RUN_WAVE32_GRID_INDIRECT(code offset, word count, output offset, argument offset),
  `90` RUN_WAVE32_GRID_BUFFER_INDIRECT(code offset, word count, output offset, argument offset,
  data offset, data size),
  `91` RUN_WAVE32_GRID_MUTABLE_INDIRECT(code offset, word count, argument offset,
  data offset, data size),
  `92` RUN_WAVE32_WORKGROUPS(code offset, word count, output offset, groups x, groups y, groups z,
  waves per group),
  `93` RUN_WAVE32_WORKGROUPS_BUFFER(code offset, word count, output offset, groups x, groups y, groups z,
  waves per group, data offset, data size),
  `94` RUN_WAVE32_WORKGROUPS_MUTABLE(code offset, word count, groups x, groups y, groups z,
  waves per group, data offset, data size),
  `95` RUN_WAVE32_WORKGROUPS_INDIRECT(code offset, word count, output offset, argument offset,
  waves per group),
  `96` RUN_WAVE32_WORKGROUPS_BUFFER_INDIRECT(code offset, word count, output offset, argument offset,
  waves per group, data offset, data size),
  `97` RUN_WAVE32_WORKGROUPS_MUTABLE_INDIRECT(code offset, word count, argument offset,
  waves per group, data offset, data size),
  `98` PROJECT_VERTICES(source offset, destination offset, count, record bytes,
  viewport x, viewport y, width, height),
  `99` CLIP_PROJECT_TRIANGLES(source offset, destination offset, input vertex count,
  output vertex capacity, count offset, viewport x, viewport y, width, height),
  `100` DRAW_VERTICES_INDIRECT(vertex offset, instance offset, argument offset, mode, color),
  `101` CLIP_PROJECT_DEPTH_TRIANGLES(source offset, destination offset, input vertex count,
  output vertex capacity, count offset, viewport x, viewport y, width, height, color),
  `102` CLIP_PROJECT_COLOR_TRIANGLES(source offset, destination offset, input vertex count,
  output vertex capacity, count offset, viewport x, viewport y, width, height),
  `103` CLIP_PROJECT_TEXTURE_TRIANGLES(source offset, destination offset, input vertex count,
  output vertex capacity, count offset, viewport x, viewport y, width, height),
  `104` CLIP_PROJECT_TINTED_TRIANGLES(source offset, destination offset, input vertex count,
  output vertex capacity, count offset, viewport x, viewport y, width, height),
  `105` CLIP_PROJECT_GUARDED_TRIANGLES(source offset, destination offset, input vertex count,
  output vertex capacity, count offset, viewport x, viewport y, width, height, minimum W, color),
  `106` CLIP_PROJECT_GUARDED_TEXTURE_TRIANGLES(source offset, destination offset, input vertex count,
  output vertex capacity, count offset, viewport x, viewport y, width, height, minimum W),
  `107` CLIP_PROJECT_GUARDED_TINTED_TRIANGLES(source offset, destination offset, input vertex count,
  output vertex capacity, count offset, viewport x, viewport y, width, height, minimum W),
  `108` DRAW_MULTISAMPLE_VERTICES_INDIRECT(colour offset, depth offset, sample count,
  vertex offset, instance offset, argument offset, mode),
  `109` CLIP_PROJECT_GUARDED_LINES(source offset, destination offset, input vertex count,
  output vertex capacity, count offset, viewport x, viewport y, width, height, minimum W, color),
  `110` CLIP_PROJECT_GUARDED_TEXTURE_LINES(source offset, destination offset, input vertex count,
  output vertex capacity, count offset, viewport x, viewport y, width, height, minimum W),
  `111` CLIP_PROJECT_GUARDED_TINTED_LINES(source offset, destination offset, input vertex count,
  output vertex capacity, count offset, viewport x, viewport y, width, height, minimum W),
  `112` CLIP_PROJECT_GUARDED_POINTS(source offset, destination offset, input vertex count,
  output vertex capacity, count offset, viewport x, viewport y, width, height, minimum W, color),
  `113` CLIP_PROJECT_GUARDED_TEXTURE_POINTS(source offset, destination offset, input vertex count,
  output vertex capacity, count offset, viewport x, viewport y, width, height, minimum W),
  `114` CLIP_PROJECT_GUARDED_TINTED_POINTS(source offset, destination offset, input vertex count,
  output vertex capacity, count offset, viewport x, viewport y, width, height, minimum W),
  `115` DRAW_MULTISAMPLE_POINT_LINE_VERTICES_INDIRECT(colour offset, depth offset, sample count,
  vertex offset, instance offset, argument offset, mode),
  `116` DRAW_MULTISAMPLE_POINT_LINE_INDEXED_INDIRECT(colour offset, depth offset, sample count,
  vertex offset, index offset, instance offset, argument offset, mode),
  `117` UPLOAD_DEPTH_STENCIL_RECT(offset, pitch, x, y, width, height, aspects),
  `118` DOWNLOAD_DEPTH_STENCIL_RECT(offset, pitch, x, y, width, height),
  `119` EXPAND_COLOR_RECT(source offset, destination offset, sample count, sx, sy, dx, dy, width, height),
  `120` EXPAND_DEPTH_STENCIL_RECT(source offset, destination offset, sample count, sx, sy, dx, dy, width, height)
  and `0xFFFFFFFF` END.
- Packet 109 prepares an ordered line list rather than a triangle fan. Its
  signed little-endian XYZ/W input and flat XY/D32/RGBA output each use
  16 bytes per vertex. Count and capacity are even, between 2 and 4096.
  Intersect the original segment parameter interval with the positive W
  guard, four lateral planes and two depth planes; retain endpoint order.
  Divide only after clipping, round once, and discard empty or XY-collapsed
  pairs. Output cannot exceed the input vertex count. The entire input is
  snapshotted, destination capacity and count are checked and disjoint, and
  both publish only after every pair fits. It does not change topology or
  raster state; the count can feed ordinary indirect mode 1 with line-list
  topology selected explicitly. No hardware line clipping is implied.
- Packets 110 and 111 retain the same checked pairs and positive guard,
  but interpolate signed UV and (111) four unpacked RGBA8 channels in the
  original homogeneous segment parameter. Inputs use the 24/28-byte
  signed XYZ/W/UV(/RGBA) layouts of 106/107; outputs use the existing
  24/28-byte screen XY/D32/UV/relative-W(/RGBA) layouts. Quantize the
  attributes once at output, retaining the exact endpoint W ratio as two
  reduced positive DWORDs. A surviving unrepresentable ratio fails the
  whole packet; discarded pairs need no encoding. Each pair can use its
  own common W scale. Select line-list topology and ordinary indirect
  mode 2 or 3 explicitly; texture and raster state remain unchanged.
- Packets 112–114 independently filter signed XYZ/W points with the
  same seven inclusive homogeneous planes and explicitly positive W
  guard. Unlike lines and triangles, a point outside any plane is
  discarded without generating an intersection. Retained points are
  projected once to XY and D32 in input order; coincident points are
  not deduplicated. Inputs and outputs use the matching 16/24/28-byte
  layouts of 109–111, except the textured variants retain the exact
  original positive W, signed UV and optional RGBA, since no relative
  weight or interpolation is needed for one vertex. Counts and
  capacities are any integer from 1 through 4096. Checked source
  snapshots, full destination capacity and independent count output,
  overlap constraints and late capacity rollback use the existing
  geometry preparation contract. The count can feed ordinary indirect
  modes 1/2/3 with point-list topology selected explicitly. The commands
  do not change raster state or claim hardware clipper behavior.
- `RUN_SCALAR` is a synthetic dispatch for a narrow slice of the
  [public RDNA 2 scalar ISA](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna2-shader-instruction-set-architecture.pdf).
  It reads at most 64 little-endian words in VRAM and starts with `s0` to
  `s31` and the scalar condition code (SCC) clear. The subset includes `S_MOV_B32`,
  `S_ADD_U32`, `S_ADDC_U32`, `S_SUB_U32`, `S_SUBB_U32`,
  `S_ADD_I32`, `S_SUB_I32`, `S_MIN_I32/U32`, `S_MAX_I32/U32`,
  `S_MUL_I32`, `S_ABSDIFF_I32`, the six `S_CMP_*` predicates for each of
  signed and unsigned 32-bit operands, `S_CSELECT_B32`, `S_AND_B32`,
  `S_OR_B32`, `S_XOR_B32`, `S_LSHL_B32`, `S_LSHR_B32`, `S_ASHR_I32`,
  and terminal `S_ENDPGM`. Comparisons set SCC; select reads it without
  changing it. The bitwise operations and shifts set SCC when their 32-bit
  result is nonzero. Shift counts use the low five bits.
  ADD/ADDC report unsigned carry, SUB/SUBB report unsigned borrow;
  ADDC/SUBB consume the previous SCC. Signed ADD/SUB report signed
  overflow, while MIN/MAX set it exactly when the first operand wins
  (ties clear it). MUL keeps the low dword and preserves SCC.
  ABSDIFF takes the absolute value of the wrapped signed difference
  (INT_MIN remains 0x80000000) and sets SCC for nonzero results.
  Fifteen additional public dword SOP2 forms use the same checked
  scalar operands. ANDN2, ORN2, NAND, NOR and XNOR truncate their
  bitwise results to 32 bits and set SCC on nonzero. S_BFM_B32
  takes the low five bits of its width and offset operands and
  truncates the shifted mask. S_LSHL1/2/3/4_ADD_U32 reports a
  Boolean unsigned overflow from the full shifted sum, not carry
  from an intermediate truncated shift. S_PACK_LL/LH/HH_B32_B16
  takes the specified source halves, first source in the low
  destination half. S_MUL_HI_U32 and S_MUL_HI_I32 return the high
  dword of the full unsigned or signed product respectively.
  BFM, PACK and MUL_HI preserve SCC. Both sources are read before
  writing the destination; no additional special-register destination
  or literal rule is introduced. Encodings match the public RDNA 2
  SOP2 table and [LLVM's GFX10 assembly fixtures](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/llvm/test/MC/AMDGPU/gfx10_asm_sop.s).
  S_BFE_U32/I32 and S_BFE_U64/I64 extract a contiguous field:
  the second dword's low five or six bits select the offset and
  bits 22:16 select the width. This bounded subset accepts width
  zero (zero result) and any complete in-source field, including
  full-width and cross-dword qword fields; a width beyond the
  remaining source bits fails the dispatch without output.
  Other selector bits are ignored. Signed forms extend from the
  extracted sign bit; unsigned forms zero-extend. All four set
  SCC from the complete result. S_BFM_B64 takes two ordinary
  dword operands (low six bits of width and offset), truncates
  its shifted mask to the qword destination and preserves SCC.
  Qword BFE uses an ordinary even source pair and dword selector;
  BFM uses no source pair. The dword sources in these qword
  forms may use an ordinary SGPR, integer inline constant or
  one following literal. Both source words and any aliased
  selectors are read before publication. No qword literal,
  special-register pair or new EXEC/VCC side effect is added.
  Sixteen ordinary-register SOPK arithmetic/comparison forms share
  the scalar and wave decoders. They occupy one dword: bits 27:23
  select the operation, 22:16 the ordinary SGPR and 15:0 the
  embedded immediate. S_MOVK_I32 and S_CMOVK_I32 sign-extend the
  immediate, with CMOVK retaining the old destination unless SCC is
  set. The six signed and six unsigned S_CMPK predicates compare the
  addressed SGPR without changing it: the signed variants extend
  the sign and the unsigned variants extend with zero bits.
  S_ADDK_I32 adds a signed immediate with wrapping dword result
  and signed-overflow SCC; S_MULK_I32 retains the low dword of the
  signed product and preserves SCC. MOVK/CMOVK also preserve SCC.
  No following literal, special-register destination, hardware
  register access, version marker, call or wait encoding is added.
  Encodings match the [RDNA 2 ISA](https://docs.amd.com/v/u/en-US/rdna2-shader-instruction-set-architecture)
  SOPK table and [LLVM's GFX10 assembly fixtures](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/llvm/test/MC/AMDGPU/gfx10_asm_sop.s).
  The dword SOP1 subset also includes `S_CMOV_B32`, `S_NOT_B32`,
  `S_WQM_B32`, `S_BREV_B32`, `S_BCNT0_I32_B32`, `S_BCNT1_I32_B32`,
  `S_FF0_I32_B32`, `S_FF1_I32_B32`, `S_FLBIT_I32_B32` and `S_FLBIT_I32`.
  CMOV preserves the destination unless SCC is set. NOT and WQM set
  SCC from their result; WQM expands every nonempty group of four bits
  independently and does not change EXEC. The count, reversal and search
  rules below apply at the dword width as well. Five additional dword
  SOP1 forms extend a signed low byte or halfword (S_SEXT_I32_I8/I16),
  set or clear a selected bit of the old destination (S_BITSET0/1_B32,
  using the low five bits of the source), or take the wrapped signed
  absolute value (S_ABS_I32, including INT_MIN). Sign extension and
  bit updates preserve SCC; absolute value sets SCC for nonzero
  results. S_BITCMP0/1_B32 compare the selected bit of the first
  source with zero or one, using the low five bits of the second
  source, updating only SCC. Ordinary destinations and source
  snapshots, including source/destination aliases, use the same
  checked dword operand rules in both dispatches.
  The first 64-bit scalar subset shares the same SCC rules:
  SOP1 `S_MOV_B64`, `S_CMOV_B64`, `S_NOT_B64`, `S_WQM_B64`, `S_BREV_B64`; SOP2
  `S_CSELECT_B64`, `S_AND_B64`, `S_OR_B64`, `S_XOR_B64`,
  `S_ANDN2_B64`, `S_ORN2_B64`, `S_NAND_B64`, `S_NOR_B64`,
  `S_XNOR_B64`, `S_LSHL_B64`, `S_LSHR_B64`, `S_ASHR_I64`;
  SOPC `S_CMP_EQ_U64`, `S_CMP_LG_U64`, `S_BITCMP0_B64` and
  `S_BITCMP1_B64`. A qword operand must be an ordinary even-aligned
  pair s[0:1] through s[30:31], low word first. All operands are
  snapshotted before either destination word is written. MOV/CMOV
  and CSELECT preserve SCC; CMOV with clear SCC preserves both
  destination words. Logical and shift results are truncated to
  64 bits before setting SCC from nonzero; comparisons and bit
  tests set only SCC. Shift and bit-test counts are dwords (low
  six bits), provided by an ordinary SGPR, integer inline constant
  or a single following literal word. Qword literals, qword
  inline constants and special register pairs are not supported.
  Odd or incomplete pairs are rejected at decode time.
  S_BITSET0/1_B64 use an ordinary even pair as a read/modify/write
  destination and one dword index (ordinary SGPR, integer inline
  constant or following literal word). Only the low six index bits
  select a bit to clear/set; both old destination words and the
  index are read before publication, including either-half aliases.
  These operations preserve SCC and do not write EXEC or VCC.
  Six additional SOP1 forms reduce a qword to a single ordinary
  SGPR (including an odd register or either word of the source).
  `S_BCNT0_I32_B64` and `S_BCNT1_I32_B64` count zero and one bits,
  respectively, setting SCC iff the count is nonzero.
  `S_FF0_I32_B64` and `S_FF1_I32_B64` search from the least
  significant bit; `S_FLBIT_I32_B64` finds the first one from
  the most significant bit and `S_FLBIT_I32_I64` finds the
  first bit unlike the sign. Searches return the zero-based
  distance from the indicated end, or 0xffffffff when no
  matching bit exists. BREV reverses all 64 bits; BREV and
  the searches preserve SCC. Reductions snapshot both input
  words and only write the named destination dword.
  The 32-bit sources can be an ordinary scalar register, an inline integer, or one
  literal operand per instruction. `S_BRANCH` and `S_CBRANCH_SCC0/1` use a
  signed word displacement relative to the next instruction. Targets must
  be decoded instruction starts, not literal words. The synthetic runner
  stops after at most 256 executed instructions, including branches and
  `S_ENDPGM`. Only successful termination writes `s0` to a separate aligned
  VRAM word.
  A synthetic PE dispatches a program that generates a texel. This is not
  a hardware command stream or shader container.
- `RUN_WAVE32` uses the same aligned, bounded code window. It supports
  `V_MOV_B32`, `V_ADD_NC_U32`, `V_CNDMASK_B32`, `V_CMP_*` and `V_CMPX_*`
  predicates for U32, I32 and F32, scalar mask save/restore, and terminal
  `S_ENDPGM`. All 32 lanes start
  active; VCC and SCC start clear. Vector comparisons only count active lanes.
  `V_CMP` replaces VCC, whose bits select an operand in `V_CNDMASK_B32`;
  `V_CMPX` narrows EXEC without writing VCC. Inactive lanes keep their vector
  register values. `S_AND_SAVEEXEC_B32` and `S_XOR_SAVEEXEC_B32` save
  the old mask into an SGPR before combining EXEC with the source mask.
  Both set SCC according to whether the new EXEC is nonzero.
  `S_MOV_B32` writes an SGPR or EXEC_LO from an SGPR, EXEC_LO, VCC_LO,
  inline integer or literal. The 32 SGPRs start zero; scalar operations
  continue with empty EXEC. The wave executes the standalone scalar
  subset's thirty-six SOP2 arithmetic/bitwise/select operations and fourteen
  signed/unsigned and bit-test SOPC predicates against the same SGPR file, plus
  fifteen dword SOP1 forms, sixteen ordinary-register SOPK forms and
  the thirty-two qword scalar forms above with ordinary even SGPR pairs
  for qword operands. SOPK performs the same embedded-immediate operations
  even with empty EXEC, preserving EXEC and VCC.
  SCC has the same carry, borrow, signed-overflow, selection and
  nonzero-result rules as the scalar dispatch. SOPC sets it to the
  predicate result. CSELECT reads but does not change it; MUL, MUL_HI, BFM and PACK preserve it. The two scalar sources may be SGPRs,
  EXEC_LO, VCC_LO, inline values or at most one literal for the dword
  forms; the qword forms keep the same narrower source rules as
  standalone scalar dispatch. SOP2 writes
  only ordinary SGPRs. The existing scalar MOV and vector instructions
  preserve SCC. No special-register arithmetic destination is added.
  `V_READFIRSTLANE_B32` copies the value of the
  lowest active lane from a VGPR to an SGPR, or lane zero when EXEC is
  empty. Vector instructions with a general first source can broadcast an
  SGPR to all lanes; the VOP2 second source is still a VGPR.
  The first explicit register-lane transfers use the public RDNA 2
  [VOP3A READLANE/WRITELANE opcodes 864/865](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=191).
  READLANE copies one ordinary VGPR's selected lane to an ordinary SGPR;
  WRITELANE replaces exactly one lane of the destination VGPR with a
  uniform scalar value. Both use the low five bits of the uniform selector
  (wave32 modulo 32), ignore EXEC even when it is empty, and preserve
  EXEC, VCC and SCC themselves. Read snapshots its selector before
  overwriting an aliased SGPR; write leaves every other lane unchanged,
  even those active in EXEC. The bounded unmodified two-word subset
  accepts ordinary SGPR, VCC_LO and existing inline selectors for the
  lane index; write data also accepts EXEC_LO. Read's source must be an
  ordinary VGPR. Unused SRC2, modifiers, trailing literals, M0/LDS-direct,
  special destinations and other unsupported registers are rejected.
  The two opcodes and published ordinary/inline/mask examples match
  [LLVM 19.1.7 GFX10 assembly bytes](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/llvm/test/MC/AMDGPU/gfx10_asm_vop3.s).
  Each synthetic workgroup wave retains its private register transfers
  across barriers; this does not add wave64 or inter-wave register access.
  `V_AND_B32`, `V_OR_B32`, `V_XOR_B32`, `V_XNOR_B32`, `V_LSHLREV_B32`, `V_LSHRREV_B32`
  and `V_ASHRREV_I32` operate independently on active lanes without changing
  VCC. The reverse shifts take the low five bits of their first source as
  the count. `V_SUB_NC_U32` and `V_SUBREV_NC_U32` wrap at 32 bits and
  leave VCC unchanged. `V_MIN_{I32,U32}` and `V_MAX_{I32,U32}` compare
  either signed or unsigned values and return the selected 32-bit operand.
  Single-source VOP1 bit operations include `V_NOT_B32`, `V_BFREV_B32`
  (reverse all 32 bit positions), `V_FFBH_U32` (leading zero count),
  `V_FFBL_B32` (index of the lowest set bit) and `V_FFBH_I32` (leading
  bits equal to the sign bit). A scan without a matching bit returns
  0xffffffff, including all ones for the signed high scan. The four
  `V_CVT_F32_UBYTE{0,1,2,3}` forms extract one little-endian byte from a
  packed word and convert its unsigned value exactly to FP32, not a
  normalized 0..1 value. These use the public RDNA 2 VOP1 encodings
  (AMD reference, section 12.8; checked using LLVM gfx1030). They preserve
  VCC and inactive destinations, accept supported scalar, VGPR, inline
  and literal sources, and reject out-of-subset operands. No modifiers,
  DPP or SDWA are added.
  All twenty ordinary vector-writing VOP1 operations now also accept
  the unmodified promoted VOP3A encoding (VOP1 opcode + 384): move,
  four FP32/integer conversions, two half conversions, four unsigned
  byte-to-FP32 conversions, four FP32 rounding modes and five bit
  operations. The two unused source selectors must be zero, and clamp,
  ABS, NEG, OP_SEL and output modifiers remain unsupported. The e64
  source can be an ordinary VGPR/SGPR, EXEC_LO/VCC_LO, an inline
  constant or one trailing literal. Both encodings share the same lane
  ALU, respecting precise source typing, destination aliases and
  inactive lanes while preserving SCC/VCC. No promoted scalar
  READFIRSTLANE is admitted. The eighteen newly admitted byte forms
  are checked against [LLVM 19.1.7 GFX10 fixtures](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/llvm/test/MC/AMDGPU/gfx10_asm_vop1.s);
  no physical GPU or programmable FP mode is exercised.
  Nineteen existing two-source operations also accept their public
  gfx1030 e64 VOP3A encodings (VOP2 opcode + 256): FP32 add, subtract,
  reverse subtract, multiply, minimum and maximum; signed/unsigned
  dword minimum/maximum; three reverse shifts, AND/OR/XOR, and the
  three no-carry add/subtract forms. Either operand independently
  selects a supported VGPR, SGPR, EXEC_LO/VCC_LO, inline constant or
  one shared literal dword. The unused third source field must be
  zero in this subset, and all modifiers remain rejected. Both
  encodings use the same lane ALU and preserve EXEC, VCC, SCC and
  inactive destinations.
  The unmodified e64 VOP3A comparisons also cover the same sixteen
  FP32 and eight signed/eight unsigned dword predicates (the VOPC
  opcode is unchanged). Either data source uses the bounded scalar,
  vector, inline or shared literal selector space. SRC2 must be zero.
  The destination is a supported SGPR or VCC_LO, not a vector register:
  the new 32-bit mask contains only matching **active** lanes and clears
  inactive bits. A compare writing an SGPR preserves VCC, EXEC and SCC;
  an explicit VCC destination replaces VCC only. FP16 and short integer CMPX e64 also
  accepts the exact EXEC_LO destination as described below; other
  CMPX e64 forms, other EXEC destinations and all comparison
  modifiers remain outside this subset.
  `V_CNDMASK_B32_e64` (opcode 257) takes two independently selected
  data operands and a third mask source naming a supported SGPR or
  VCC_LO (not EXEC, an immediate or a VGPR). It selects the second
  value on each set mask bit, updates active destinations only, and
  preserves VCC, EXEC and SCC. The same two-distinct-scalar-source
  limit applies across all three selectors and repeated literal use
  consumes one dword. Independent masks can be retained across later
  comparisons and EXEC changes, then consumed without replacing VCC.
  These are the public gfx1030 encodings described in the AMD ISA,
  sections 12.7 and 12.9.1, checked against LLVM disassembly.
  The first VOP3B subset adds `V_ADD_CO_U32`, `V_SUB_CO_U32` and
  `V_SUBREV_CO_U32` (opcodes 783, 784 and 793), plus the three
  `V_{ADD,SUB,SUBREV}_CO_CI_U32` forms (VOP2 opcodes 40–42,
  VOP3B opcodes 296–298). The VOP3B word has a vector destination
  and a seven-bit scalar destination (supported SGPR or VCC_LO).
  The carry-input variants read an explicit supported SGPR/VCC_LO
  mask in SRC2; the other three require SRC2 zero. Add emits
  the carry past bit 31; subtract emits an unsigned borrow from
  the actual minuend, including reverse order. Results wrap to
  dwords, active vector lanes alone change, and the new scalar
  mask contains only active carry/borrow lanes. Source registers
  and the entire incoming mask are read before publication, so
  either destination may alias its corresponding source.
  EXEC and SCC stay unchanged; VCC only changes when selected.
  The three VOP2 forms implicitly read and replace VCC_LO,
  with the existing VOP2 scalar/vector/inline/literal selector
  subset and VGPR second data operand. All six VOP3B forms share
  the two-distinct-scalar-source limit and single shared literal
  rule. Reject CLAMP, OMOD, NEG and unsupported destinations
  or mask sources. These public gfx1030 encodings were checked
  against LLVM; no physical GPU or wave64 behavior is established.
  Two more unmodified VOP3B forms, `V_MAD_U64_U32` (374) and
  `V_MAD_I64_I32` (375), multiply two dwords and add one qword
  to produce a 64-bit vector result and an explicit scalar mask.
  SRC0 and SRC1 independently select supported dword VGPR, SGPR,
  inline, EXEC/VCC data or shared literal operands; the two-scalar
  read budget still applies. SRC2 is restricted to a consecutive
  VGPR pair in this subset, low dword first. Both accumulator and
  destination must fit in v0..v31 (last possible pair v30:v31),
  with no scalar or literal qword accumulator. Unsigned operands
  are zero-extended, signed operands sign-extended according to
  [AMD RDNA 2 ISA §12.12](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna2-shader-instruction-set-architecture.pdf);
  the concatenated result includes bit 64, which becomes the
  lane's scalar result bit, not a signed-overflow predicate.
  This interpretation is also explicit in the
  [RDNA 4 ISA widening MAD pseudocode](https://docs.amd.com/api/khub/documents/uQpkEvk3pv~kfAb2x~j4uw/content#page=509).
  Low and high destination words wrap modulo 2^64. Both words
  and the mask publish from complete input snapshots, including
  overlapping pairs and aliased scalar operands. Inactive lane
  words are preserved, inactive mask bits cleared, and EXEC/SCC
  and unselected VCC preserved. Reject CLAMP, OMOD, NEG and
  unsupported operand groups. LLVM gfx1030 confirms both public
  encodings; no physical GPU or hardware execution is assumed.
  Three unmodified VOP3A paired-word shifts extend the integer lane
  subset: `V_LSHLREV_B64` (767), `V_LSHRREV_B64` (768) and
  `V_ASHRREV_I64` (769). The first source supplies a dword shift
  count (only the low six bits are used); the second is a complete
  consecutive VGPR pair, low word first, as is the destination.
  The count may be an existing scalar, vector, inline or literal
  selector, but scalar/literal qword data is not supported. Logical
  left shifts discard bits above bit 63; logical right shifts fill
  with zero and arithmetic right shifts preserve the high-word sign.
  Snapshot both source words and all counts before writing either
  destination word, including overlapping pairs. Inactive lane words
  and EXEC, SCC and VCC are unchanged. Reject nonzero SRC2, modifiers
  and incomplete pairs. The public gfx1030 encodings were checked
  against LLVM 19 and AMD's RDNA 2 ISA §12.12.
  The first three-source VOP3A subset uses 64-bit instruction words with
  up to one following literal dword. It includes `V_MAD_I32_I24`,
  `V_MAD_U32_U24` (multiply low signed/unsigned 24-bit values, add a
  dword and wrap), `V_BFE_U32` and `V_BFE_I32` (extract five-bit
  offset/width, zero width gives zero; I32 sign-extends the highest
  selected source bit, including bit 31 for fields crossing the end
  of the dword), `V_BFI_B32` (select bits using a mask), `V_LERP_U8`
  (average four independent unsigned byte pairs using the corresponding
  third-source low bit for rounding), `V_ALIGNBIT_B32` and
  `V_ALIGNBYTE_B32` (shift the concatenated high:low source pair by the
  masked count in bits or bytes), and signed/unsigned `V_MIN3`,
  `V_MAX3` and `V_MED3` for dwords.
  The signed extraction's opcode 329 and ordinary register encoding
  are specified in [RDNA 2 ISA §12.12](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=177)
  and checked against the [LLVM 19.1.7 GFX10 assembly fixture](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/llvm/test/MC/AMDGPU/gfx10_asm_vop3.s).
  The vector sign extension, including the end-of-word case, follows
  the [LLVM AMDGPU constant-folding semantics](https://www.llvm.org/doxygen/AMDGPUISelLowering_8cpp_source.html#l04048).
  This is a fixed wave interpreter result, not a physical GPU measurement.
  `V_SAD_U8`, `V_SAD_U16` and `V_SAD_U32` sum the unsigned absolute
  differences of four byte pairs, two halfword pairs or one dword
  pair, respectively, and add the entire third-source dword.
  `V_SAD_HI_U8` shifts the byte-difference sum left by 16 before
  adding the third source. The result always wraps at 32 bits:
  there is no per-halfword saturation or separate low-half carry mask.
  Three VOP3A-only full-width products (361/362/364) select the
  unsigned low/high or signed high dword of the exact 64-bit product.
  These are not promoted VOP2 encodings and require unused SRC2 zero.
  Four [RDNA 2 VOP2 product operations](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=140)
  V_MUL_I32_I24, V_MUL_HI_I32_I24, V_MUL_U32_U24 and
  V_MUL_HI_U32_U24 (9–12, promoted VOP3A 265–268) use only the
  low 24 bits of each source, treated as signed or unsigned as
  indicated. They return the low dword or the high dword of the
  widened product, sign-extending the high signed product; the
  high source byte does not contribute. The compact-only
  V_DOT4C_I32_I8 (13) multiplies the four corresponding signed
  bytes and adds their sum to the prior destination dword,
  wrapping modulo 2^32. No promoted dot accumulator is accepted.
  The compact first source supports the modeled SGPR/VGPR,
  EXEC_LO/VCC_LO, integer inline and raw literal selectors, with
  the second source an ordinary VGPR. Promoted products allow
  independently selected sources, the shared literal and scalar-slot
  rules, and require unused SRC2 zero. Typed floating inline selectors,
  CLAMP, OP_SEL and operand modifiers are excluded for these integer
  forms. Both sources and the accumulator are read before any write,
  which is masked by EXEC; SCC and VCC remain independent.
  The eight product encodings match the pinned
  [LLVM GFX10 assembler fixtures](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/llvm/test/MC/AMDGPU/gfx10_asm_vop2.s);
  the dot instruction's compact-only encoding is defined in
  [LLVM's GFX10 VOP2 table](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/llvm/lib/Target/AMDGPU/VOP2Instructions.td).
  No physical GPU execution is claimed.
  Eight additional three-source integer encodings include
  V_LSHL_ADD_U32 (838), V_ADD_LSHL_U32 (839), V_ADD3_U32 (877),
  V_LSHL_OR_B32 (879), V_AND_OR_B32 (881), V_OR3_B32 (882),
  V_MAD_U32_U16 (883) and V_MAD_I32_I16 (885). Shift counts use
  their low five bits. The two halfword MAD forms use the low
  unsigned/signed 16 bits of the first two sources and the whole
  third dword. Each result is reduced modulo 2^32 with no carry
  output. Only unmodified encodings are accepted. The shared
  source snapshot, literal, scalar-slot and EXEC publication
  rules apply, preserving SCC and VCC and inactive lanes.
  V_XOR3_B32 (376) computes the bitwise parity of three dwords.
  V_PERM_B32 (836) chooses each output byte independently from
  {SRC0,SRC1}, least-significant SRC1 byte first, using the full
  corresponding byte of SRC2. Selectors 0–7 choose the eight
  source bytes, 8–11 expand the sign of consecutive low-to-high
  signed halfwords, 12 produces zero, and every selector 13–255
  produces all ones. It does not truncate selectors to four bits.
  Both are unmodified VOP3A forms with the shared source snapshot,
  EXEC-masked publication, literals and scalar-slot checks; neither
  changes SCC or VCC. See the [AMD RDNA 2 reference, VOP3](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content)
  and [LLVM 19.1.7 GFX10 instruction bytes](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/llvm/test/MC/AMDGPU/gfx10_asm_vop3.s).
  Three additional unmodified VOP3A-only packs combine SRC0 into
  the low halfword and SRC1 into the high halfword. V_CVT_PK_U16_U32
  (874) saturates each complete unsigned input to 0..65535 before
  packing; V_CVT_PK_I16_I32 (875) interprets each input as signed
  two's complement and saturates to -32768..32767. V_PACK_B32_F16
  (785) transfers the raw low half of each source, including NaN
  payload and signed-zero bits, without floating-point arithmetic.
  FP inline constants for the latter are interpreted at binary16
  precision; ordinary registers and literals are treated as raw
  words. No output modifiers or nonzero unused SRC2 are accepted.
  The shared snapshot, EXEC and scalar-slot rules preserve inactive
  lanes, SCC and VCC. Integer saturation is triangulated by the
  [Mesa NIR pack semantics](https://docs.mesa3d.org/nir/alu.html)
  and its [ACO selection of the two exact opcodes](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.3.4/src/amd/compiler/aco_instruction_selection.cpp),
  alongside the AMD and LLVM references above; no physical GPU run.
  V_SUB_NC_I32 (886) and V_ADD_NC_I32 (895) are two further
  VOP3A-only dword operations. Interpret both words as signed
  two's complement, subtract or add without a carry input or
  output, and reduce modulo 2^32 if CLAMP is clear. With CLAMP
  set, saturate the widened mathematical result to
  -2147483648..2147483647 before publication. No other modifiers
  or unused SRC2 are accepted for these forms. Ordinary sourced
  words, inline constants, literals, aliases, scalar slots and
  EXEC are handled by the shared vector path; SCC and VCC remain
  unchanged. AMD RDNA 2 section 6.5 and the two opcode descriptions
  specify signed saturation; the pinned LLVM fixture includes
  both forms and their CLAMP bit. No physical GPU execution.
  V_ADD_NC_U16 (771) and V_SUB_NC_U16 (772) extend the VOP3A
  ALU with unsigned halfword addition and subtraction. OP_SEL bits
  11, 12 and 14 select each source half and the destination half
  independently; bit 13 and the unused third source are rejected.
  The mathematical result wraps modulo 65536 when CLAMP is clear;
  with CLAMP set, values outside 0..65535 saturate before reduction.
  Only the selected half of each EXEC-active destination changes,
  with the opposite half preserved; both inputs and the old
  destination are snapshotted. SCC and VCC are unchanged. High
  source halves require ordinary scalar or vector registers.
  The existing low-half source selectors accept raw registers,
  masks, integers and literals; float inline selectors use their
  binary16 bits. ABS, NEG, OMOD and other unsupported modifiers
  remain rejected. AMD RDNA 2 sections 6.2.5/6.5 and the opcode
  descriptions, plus the pinned LLVM GFX10 instruction bytes and
  [unsigned saturation selection patterns](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/llvm/lib/Target/AMDGPU/VOP3Instructions.td),
  inform this bounded model. No signed short add/sub, hardware
  execution or unverified modifier behavior is claimed.
  Six signed/unsigned short ternary extrema (V_MIN3_I16/U16
  850/851, V_MAX3_I16/U16 853/854 and V_MED3_I16/U16 856/857)
  independently select three source halfwords and the destination
  half via all four OP_SEL bits. Signed forms compare two's-complement
  values while unsigned forms compare raw magnitudes; minimum,
  maximum and median each select the exact halfword, including ties.
  Only the selected active half is published. High-half selection
  requires ordinary scalar/vector registers, while low-half inline
  float selectors supply binary16 bits, ordinary integer selectors
  and literals retain their low 16 raw bits. The shared two-distinct-
  scalar-source limit, source snapshots and EXEC publication preserve
  SCC/VCC and the opposite destination half. Other modifiers including
  CLAMP, ABS, NEG and OMOD are rejected. AMD RDNA 2 section 6.2.5
  and the six opcode descriptions plus the pinned LLVM GFX10
  instruction bytes (including OP_SEL) inform the bounded model,
  not a physical GPU test.
  V_MAD_U16 (832) and V_MAD_I16 (862) use the same four independent
  OP_SEL fields for three halfword sources and one destination half.
  Their full unsigned or signed integer product plus addend is
  calculated before any narrowing: CLAMP clear wraps modulo 65536,
  CLAMP set limits the final result to the respective 0..65535 or
  -32768..32767 range. The product is never separately saturated.
  Preserve the opposite destination half and inactive lanes; read
  sources before publication and leave SCC/VCC unchanged. High-half
  selections require ordinary SGPR/VGPR sources; low halves accept
  integer inline sources, masks and raw literals in the existing
  two-scalar-source subset. Typed float inline selectors remain outside
  the integer MAD subset, as do ABS/NEG/OMOD. Verified against AMD RDNA2
  section 12.12 and pinned [LLVM GFX10 fixtures](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/llvm/test/MC/AMDGPU/gfx10_asm_vop3.s).
  No physical execution is asserted.
  V_XNOR_B32 uses VOP2 opcode 30 or promoted VOP3A opcode 286.
  Four further VOP3A-only encodings construct a dword bit mask
  (V_BFM_B32, 867), add the population count of SRC0 to SRC1
  (V_BCNT_U32_B32, 868), or count bits preceding the current lane
  in the low/high half of the wave (V_MBCNT_LO/HI_U32_B32, 869/870).
  Mask widths and offsets use their low five bits, with truncation
  at bit 32. The low masked count uses the lane's fixed position,
  not its rank in EXEC; the high count in wave32 simply copies
  SRC1. Addition wraps at 32 bits. All six encodings preserve
  SCC, VCC and inactive lanes, and VOP3A requires zero unused SRC2
  and no modifiers. Public AMD RDNA 2 sections 12.7 and 12.12
  and LLVM 19.1.7 GFX10 encodings provide the reference.
  `V_FMA_F32` (opcode 331) is the first floating three-source operation.
  It forms the exact finite product and addend at a common integer
  binary scale and rounds the final value once to FP32, not through an
  intermediate binary32 or binary64 product/sum. The existing synthetic
  round-to-nearest-even mode retains subnormals, canonicalizes NaNs,
  preserves the correct zero sign and handles infinities and overflow.
  It does not expose programmable hardware FP modes or exception flags.
  The unmodified `V_MIN3_F32`, `V_MAX3_F32` and `V_MED3_F32`
  (opcodes 337, 340 and 343) share the bit-selecting FP32 min/max
  rules of VOP2 (below). The three-source minima and maxima compose
  the two-source operations in source order. The median takes the
  nested minimum when any source is NaN, otherwise removes the first
  numerically equal maximum and takes the maximum of the other two.
  Opposite zero signs compare equal in that median tie test.
  All three source fields can select
  the bounded VGPR/SGPR file, EXEC_LO/VCC_LO, supported inline constants
  or a shared literal dword; at most two distinct scalar values can be
  read (inline constants are exempt). Only the listed unmodified integer
  and FP32 forms are decoded; ABS, OP_SEL, CLAMP, OMOD and NEG are rejected. Both operand
  and literal words are not branch targets. EXEC and VCC/SCC behavior is
  unchanged; aliased sources are read before writing active lanes.
  The opcodes follow the [AMD RDNA 2 ISA, sections 6.2 and 12.12](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna2-shader-instruction-set-architecture.pdf)
  and have been checked with LLVM's gfx1030 disassembler. Other VOP3B forms, floating
  VOP3 modifiers and hardware scheduling remain absent.
  The first FP32 subset adds `V_CVT_F32_{I32,U32}`,
  `V_CVT_{I32,U32}_F32`, `V_ADD_F32`, `V_SUB_F32`,
  `V_SUBREV_F32` and `V_MUL_F32`. Float inline selectors 240–247
  supply signed 0.5, 1, 2 and 4 as their raw binary32 bits. Arithmetic
  uses a fixed synthetic mode: nearest-even rounding, preserved subnormals,
  canonical quiet NaN and signed infinity on overflow. The bit-selection
  instructions `V_MIN_F32` and `V_MAX_F32` (VOP2 opcodes 15 and 16)
  are an explicit exception to arithmetic NaN canonicalization. They
  follow the IEEE_MODE selection branches in the public
  [RDNA 2 ISA §12.7](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna2-shader-instruction-set-architecture.pdf):
  a signalling NaN is selected and quieted, preserving its payload
  and sign (first source wins if both signal); otherwise a quiet NaN
  loses to a numeric value and two quiet NaNs select the second.
  Minimum selects negative zero and maximum positive zero when their
  signs differ. Non-NaN values are compared by exact encoded order,
  retaining subnormals and the chosen source word. This fixed synthetic
  selection rule does not expose a programmable IEEE_MODE register or
  FP exceptions. Integer conversions
  from FP32 truncate toward zero, saturate to the destination range and
  map NaN to zero. The VOP1 `V_TRUNC_F32`, `V_CEIL_F32`,
  `V_RNDNE_F32` and `V_FLOOR_F32` forms return integral FP32
  values with toward-zero, toward-positive-infinity, nearest-even
  or toward-negative-infinity rounding respectively. In this fixed
  synthetic mode, a zero result retains the input sign, infinities
  remain unchanged, and NaNs become 0x7fc00000. Subnormals are not
  flushed before rounding. EXEC still controls writes and VCC is unchanged.
  The public encodings were checked with LLVM's gfx1030 disassembler;
  tests include a PE generating a float-scaled RGBA gradient. Hardware
  rounding-mode controls, FP exception flags and NaN payloads are not
  implemented.
  Three further unmodified [VOP1 conversions (opcodes 12–14)](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=147)
  and their promoted VOP3A forms (396–398) share the same ordinary
  source decoding and EXEC-masked dword publication.
  V_CVT_RPI_I32_F32 rounds to the nearest integer with a halfway
  result toward positive infinity, not the nearest-even rule of
  V_RNDNE_F32. V_CVT_FLR_I32_F32 rounds toward negative infinity.
  In the fixed synthetic conversion policy both saturate to signed
  32-bit endpoints (including infinities) and map NaN to zero;
  negative finite subnormals round to -1 with FLR and 0 with RPI.
  V_CVT_OFF_F32_I4 uses the low four raw bits as a two's-complement
  integer and divides by sixteen to yield the exact binary32
  interpolation offset; the high 28 bits are ignored. No FP flags,
  output modifiers or programmable modes are implemented. The six
  encodings are checked against the public LLVM 19.1.7 GFX10 VOP1
  assembly fixtures, including authored draws combining the two
  signed conversions and the offset.
  Three additional unmodified FP32 decomposition operations follow
  [RDNA 2 VOP1 opcode 32](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=148)
  and [opcodes 63–64](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=153):
  V_FRACT_F32, V_FREXP_EXP_I32_F32 and V_FREXP_MANT_F32,
  with the promoted VOP3A forms 416, 447 and 448. The six ordinary
  encodings match the LLVM 19.1.7 GFX10 assembly fixtures.
  FRACT subtracts the exact integral floor with one nearest-even
  binary32 rounding, producing a nonnegative fractional part (including
  positive zero for either signed zero or whole numbers), bounded
  below unity at 0x3f7fffff when rounding would reach 1. Infinities
  and NaNs use the existing canonical arithmetic NaN. FREXP splits
  nonzero finite values into signed normalized binary32 significands
  with magnitude in [0.5, 1) and a signed integer power-of-two exponent
  word. Subnormals are normalized from their exact bits, not flushed.
  Both signed zeros, infinities and NaNs yield exponent zero with
  the original mantissa word unchanged, an explicit bit-selection
  exception to arithmetic NaN canonicalization. EXEC masks destination
  publication, VCC and SCC remain unchanged and aliasing uses the
  old source word. No modifiers, programmable MODE or FP exceptions;
  this is the preserved-subnormal synthetic mode, not hardware parity.
  The first FP16 value-level operations implement public
  [VOP1 opcodes 10/11](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=146)
  and [VOP2 opcode 47](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=143):
  `V_CVT_F16_F32`, `V_CVT_F32_F16` and
  `V_CVT_PKRTZ_F16_F32`. The unmodified e32 and VOP3A forms
  are supported (VOP3 opcodes 394/395/303). Widening reads the low
  binary16 bits and expands exactly, including denormals; float
  inline constants use their input precision. Narrowing rounds once
  nearest-even with gradual underflow and signed infinity on overflow;
  its unused upper half is zero in this synthetic model. Packed
  narrowing independently rounds both FP32 sources toward zero,
  placing the first in the low half and second in the high half,
  with finite overflow to the signed maximum finite value. In both
  directions signed zero and infinities are preserved; NaNs become
  canonical quiet NaN (0x7e00 or 0x7fc00000). EXEC controls publication
  and VCC/SCC are not changed. The e64 decoder rejects all modifiers
  and nonzero unused sources; SDWA/DPP, hardware MODE/exception state,
  and FP64 remain outside this conversion subset.
  The six ordinary encodings match the LLVM 19.1.7 GFX10 assembly
  fixtures (`gfx10_asm_vop1.s` and `gfx10_asm_vop2.s`).
  Four ordinary [VOP1 short/FP16 conversion opcodes 80–83](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=154)
  and promoted VOP3A 464–467 match the LLVM 19.1.7 GFX10 assembly fixture.
  V_CVT_F16_U16/I16 interpret only the source low WORD as unsigned/signed,
  then round the exact integer once to nearest-even binary16 (overflow
  produces infinity in the fixed synthetic mode). V_CVT_U16/I16_F16
  read the low half; finite inputs truncate toward zero and clamp to
  [0,65535] or [-32768,32767], infinities choose the respective endpoint
  and NaN maps to zero. Signed results occupy the low WORD rather than
  sign-extending; every active destination clears its upper half.
  FP inline constants on the half-input side use binary16 precision;
  integer-input forms admit integer constants and raw literals, not
  ambiguous FP inline selectors. Inactive dwords, VCC and SCC remain
  unchanged. No modifiers, programmable rounding/exception mode or
  physical GPU parity is claimed.
  Ordinary [V_SQRT_F32](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=150)
  and [V_SQRT_F16](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=155)
  use VOP1 opcodes 51 and 85 and promoted VOP3A 435 and 469;
  the four encodings match the [LLVM 19.1.7 GFX10 assembly fixture](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/llvm/test/MC/AMDGPU/gfx10_asm_vop1.s).
  Compute positive finite roots directly on the destination
  significand grid using an integer square root and exact squared
  midpoint comparison; round once nearest-even. As described by
  the ordinary FP32 instruction, binary32 subnormal inputs flush
  to their signed zero (an instruction-specific exception to the
  general gradual-underflow model); binary16 subnormal inputs
  remain supported. Signed zeros and positive infinity are
  preserved, negative nonzero values and NaNs produce the model's
  canonical arithmetic NaN. Half inline constants use binary16
  values and low-half operands; active half destinations clear
  their high halves. Other lanes and VCC/SCC are unchanged;
  modifiers and unused fields are rejected. This deterministic
  result is not a claim about hardware approximation bits,
  programmable FP mode, exception flags or a physical GPU.
  Ordinary [V_RCP_F32](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=149)
  and [V_RCP_F16](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=155)
  use VOP1 opcodes 42 and 84, promoted VOP3A 426 and 468. The
  unmodified encodings match the [LLVM 19.1.7 GFX10 assembly fixture](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/llvm/test/MC/AMDGPU/gfx10_asm_vop1.s).
  The synthetic reciprocal of each finite nonzero lane is computed
  by dividing exact integers on the destination significand grid,
  with a single nearest-even rounding, including overflow and
  the normal/subnormal boundary. FP32 flushes subnormal operands
  and results to signed zero (a flushed input reciprocates to
  signed infinity); FP16 retains subnormals in both directions.
  Signed zeros and infinities exchange with signs preserved, and
  NaNs give the canonical arithmetic NaN. Binary16 takes the low
  source half, converts typed inline constants at half precision,
  and clears the high half only in active destinations. The
  ordinary forms preserve inactive lanes and VCC/SCC and reject
  input/output modifiers. Deterministic reference values are not a
  claim of hardware approximation bit parity or FP exception modes.
  Ordinary [V_RSQ_F32](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=150)
  and V_RSQ_F16 use VOP1 opcodes 46 and 86 and promoted VOP3A
  430 and 470. Both unmodified encodings match the same
  [LLVM 19.1.7 GFX10 assembly fixture](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/llvm/test/MC/AMDGPU/gfx10_asm_vop1.s).
  For positive finite inputs compute the reciprocal square root
  directly: represent its squared destination-grid magnitude as
  an integer ratio, take the floor root and compare the squared
  midpoint exactly before one nearest-even rounding. Both result
  formats are normal for admitted positive finite inputs. FP32
  flushes subnormal operands to their signed zero; FP16 retains
  subnormal inputs. A signed zero gives a signed infinity,
  positive infinity gives positive zero, and negative nonzero
  values and NaNs give the canonical arithmetic NaN. Binary16
  consumes the low half, uses half-typed inline constants and
  clears high halves of active destinations. Other EXEC lanes and
  VCC/SCC remain unchanged; source/output modifiers are rejected.
  The deterministic mathematical result is not a hardware
  approximation, configurable exception or physical GPU claim.
  Four unmodified [VOP2 FP16 arithmetic forms](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=143)
  (`V_ADD_F16`, `V_SUB_F16`, `V_SUBREV_F16`, `V_MUL_F16`,
  opcodes 50–53 and corresponding VOP3A 306–309) evaluate the
  low binary16 halves and round once directly to nearest-even.
  Exact finite sums use integer multiples of 2**-24 and products
  multiples of 2**-48, with gradual underflow and signed overflow
  to infinity, without an intermediate rounded FP32 result.
  The fixed synthetic policy canonicalizes all NaNs, preserves
  the signed zero of a product, and returns +0 for exact
  cancellation except negative zero plus negative zero (after
  applying the selected subtraction). Both e64 float inline
  operands and the e32 first source use binary16 constant values.
  Only selected EXEC lanes write; the unused high destination
  half is deterministically zero in those lanes, other lanes
  retain all 32 bits, and VCC/SCC are unchanged. The eight
  encodings match the [LLVM 19.1.7 GFX10 fixture](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/llvm/test/MC/AMDGPU/gfx10_asm_vop2.s).
  No modifiers, selectable FP mode, exception flags, payload
  guarantees or physical GPU validation are added by these ordinary
  arithmetic forms.
  Five ordinary [FP16 VOP1 rounding opcodes 91–95](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=157)
  and their promoted VOP3A forms 475–479 match the public
  LLVM 19.1.7 GFX10 assembly fixture: V_FLOOR_F16, V_CEIL_F16,
  V_TRUNC_F16, V_RNDNE_F16 and V_FRACT_F16. Use the exact
  binary16 fixed-point grid for integral rounding toward negative
  infinity, positive infinity, zero or nearest-even. Retain the
  sign of zero and infinity for integral rounding and use canonical
  arithmetic NaN. FRACT computes the nonnegative signed modulus,
  rounds once nearest-even and caps at 0x3bff below unity, like
  the existing F32 operation; zero is positive and infinity/NaN
  produce canonical NaN. Float inline constants use half precision;
  ordinary operands are low-half words. The fixed ordinary model
  clears the active destination high half, leaves inactive dwords
  and VCC/SCC unchanged and rejects modifiers and unused fields.
  No programmable FP mode or hardware parity is asserted.
  The ordinary [V_FREXP_MANT_F16 and V_FREXP_EXP_I16_F16](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=156)
  opcodes 89 and 90 (promoted VOP3A 473 and 474) split each finite
  nonzero binary16 operand exactly into a normalized signed
  significand of magnitude [0.5, 1) and a signed low-WORD exponent.
  Subnormals are normalized from the highest set fraction bit. Both
  signed zeros, infinities and all NaN payloads select the original
  low word and exponent zero, matching the existing FP32 selection
  rule rather than the canonical arithmetic NaN rule. Typed constants,
  low-word operands, active high-half clearing, unchanged inactive
  lanes and VCC/SCC, and rejection of modifiers follow the existing
  ordinary half model. Reassembly using V_LDEXP_F16 reconstructs
  every finite binary16 word and infinities; it canonicalizes NaNs
  because scaling is arithmetic. No programmable FP mode or physical
  GPU validation is implied.
  Unmodified [V_LDEXP_F16](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=144)
  (VOP2 59, promoted VOP3A 315) and
  [V_LDEXP_F32](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=192)
  (VOP3A 866) scale binary16 or binary32 by an exact power of two
  selected by the signed low WORD or signed DWORD of the second
  operand, respectively. The three encodings match the LLVM 19.1.7
  GFX10 assembly fixtures. Round once to nearest-even, with gradual
  underflow, signed zero/infinity preservation and canonical
  arithmetic NaN. Extreme powers are classified before shifting,
  without a huge intermediate integer or host floating exponentiation.
  Low-half source and constant interpretation, active-lane high-half
  clearing for F16, unchanged inactive lanes and VCC/SCC, and rejection
  of modifiers/unused fields follow the existing ordinary forms.
  No programmable FP mode or hardware validation is implied.
  The unmodified [V_FMA_F16](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=189)
  (VOP3A opcode 843) computes an exact product-plus-sum in integer
  units of 2^-48 and rounds once directly to binary16 in the fixed
  nearest-even mode, with gradual underflow and signed overflow.
  Exact cancellation produces +0 except for two negative zero terms;
  any NaN input or invalid infinity operation produces canonical
  quiet half NaN. All inputs are low-half values, with typed half
  float inline constants in any source field. Unlike the earlier
  ordinary synthetic half arithmetic's zero-high destination policy,
  this instruction preserves the previous upper 16 bits of each
  active destination (documented OP_SEL[3]=0 behavior). Inactive
  lanes retain the whole word; VCC and SCC are unchanged. The
  unmodified word pair matches the pinned LLVM GFX10 VOP3 fixture.
  ABS, NEG, OMOD, CLAMP and nonzero OP_SEL remain rejected; no
  configurable mode, exception flags, payload or hardware claims.
  The ordinary [FP16 min/max forms](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=144)
  (VOP2 57/58 and VOP3A 313/314), and VOP3A
  [min3/max3](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=189)
  and [med3](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=190)
  (849/852/855), select low-half encodings rather than evaluating
  arithmetic. In the fixed IEEE-style selection policy, the first
  signaling NaN is quieted while retaining its sign and payload;
  quiet NaNs defer to the other operand, including a second quiet
  NaN. Minimum selects negative zero over positive zero, maximum
  the reverse. Min3/Max3 compose the corresponding binary selection
  in source order. Med3 uses Min3 when any input is NaN, otherwise
  removes the numerically equal maximum in documented source order
  and takes the maximum of the other pair (opposite zero signs are
  numerically equal). This matches the bounded FP32 selection policy
  independently of FP16 arithmetic's canonical NaN rule. All float
  inline sources use half-precision encodings; the full selected
  payload and zero upper destination half are published only for
  active lanes. VCC/SCC are unchanged and unmodified operand-only
  encodings are required. The seven forms were checked against
  LLVM 19.1.7 GFX10's `gfx10_asm_vop2.s` and `gfx10_asm_vop3.s`
  fixtures, not a physical GPU.
  The register-only [VOP3P packed-short forms](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=171)
  now cover the nineteen base opcodes 0–18. Fourteen integer forms
  multiply/add, multiply low, add/subtract, reverse logical/arithmetic
  shifts and select signed/unsigned extrema. Each half computes
  separately modulo 2^16 by default, without carry between halves;
  the six signed/unsigned MAD, ADD and SUB opcodes also accept CLAMP
  and saturate the exact widened integer result once, before
  truncation, to [-32768,32767] or [0,65535]. Signed multiply-add
  uses the signed values of all three selected operands, including
  the addend, with no intermediate saturation. This follows the
  [RDNA 2 clamp rules](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=56)
  and the six supported integer clamp encodings listed by
  [LLVM for GFX1030](https://releases.llvm.org/18.1.0/docs/AMDGPU/AMDGPUAsmGFX1030.html).
  Reverse shift counts use only the selected half's low four bits. Signed
  extrema and arithmetic right shift interpret the selected half
  as two's complement. The five FP16 forms FMA, add, multiply,
  minimum and maximum independently use the existing half arithmetic
  and raw-payload selection rules for each half.
  The two output halves independently choose each source word's
  high or low half (OP_SEL low and high), and FP16 supports the
  corresponding independent input sign flips. The field positions
  match the pinned [LLVM GFX10 definitions](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/llvm/lib/Target/AMDGPU/VOP3PInstructions.td):
  high selectors for src0/1/2 are bits 59/60/14, respectively.
  Sources are ordinary SGPRs or VGPRs, at most two distinct scalar
  words; binary operations require zero unused source and low
  selector/negation fields (the unused high selector may be set).
  Snapshot both input halves before writing the complete destination
  word in active lanes; inactive words and EXEC/VCC/SCC remain
  unchanged. For the packed-short operations, reject clamp outside
  those six integer forms (including the FP16 clamp field), integer
  negation, nonregister sources, SDWA/DPP and hardware mode or
  exception-state semantics.
  Six additional [VOP3P integer dot products](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=173)
  (20–25) use two packed dwords containing matched 16-, 8- or 4-bit
  signed or unsigned elements and one explicit full-dword addend.
  Unlike the packed-short forms, these produce one complete dword.
  Accumulate every matched product and the sign- or zero-extended
  addend at widened precision before wrapping modulo 2^32, or
  saturating once to the signed or unsigned dword range with CLAMP.
  The compact V_DOT4C_I32_I8 uses the same wrapping arithmetic with
  the old destination as its addend. Only the canonical selection
  fields (OP_SEL low 0, high 7, no negation) and ordinary
  register sources are accepted; nondefault DOT2 short selections,
  literals, special scalar sources, typed inline constants and more
  than two distinct scalar registers are outside this subset.
  Read all three complete sources before publication, preserving
  inactive lanes and EXEC/VCC/SCC. The canonical bytes match the
  [pinned LLVM GFX1030 assembler test](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/llvm/test/MC/AMDGPU/gfx1011_dlops.s),
  and the clamp field follows the integer result rule above.
  The floating dot and mixed-precision opcodes remain unsupported.
  No physical GPU execution is established.
  The first wave32 [floating class predicates](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=164)
  use V_CMP_CLASS_F32 (136) and V_CMPX_CLASS_F32/F16 (152/159),
  in compact VOPC and unmodified VOP3A encodings. Interpret the raw
  value (low 16 bits for F16), not host floating arithmetic: mask
  bits 0..9 select signaling NaN, quiet NaN, negative infinity,
  negative normal, negative subnormal, negative zero, positive zero,
  positive subnormal, positive normal and positive infinity respectively.
  The other mask bits have no effect. Integer inline and raw literal
  masks are accepted in supported source positions; typed floating
  inline constants are accepted on the value side only. Ordinary F32
  writes the complete active VCC/SGPR mask; CMPX intersects EXEC and
  preserves VCC and SCC, with exact EXEC_LO destination for e64.
  Ordinary F16 class destinations remain outside this subset because
  the pinned LLVM GFX10 fixtures confirm only the wave64 ordinary
  encoding, whereas both CMPX widths are confirmed in wave32.
  No modifiers, FP64 classes, MODE/denormal flush control or hardware
  exception behavior are implied.
  Twelve [short integer relational predicates](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=164)
  (LT/EQ/LE/GT/NE/GE for I16 and U16) use VOPC and unmodified
  VOP3A opcodes 137–142/169–174, with CMPX 153–158/185–190.
  The low 16 raw bits are compared after signed or unsigned
  interpretation, independent of the high word. Integer inline
  constants, ordinary registers and full raw literals retain the
  existing checked selector semantics; floating inline selectors
  are deliberately not accepted for short integer compares.
  No adjacent CLASS/reserved opcode is claimed. Explicit e64
  comparison destinations are ordinary SGPRs or VCC_LO, while
  CMPX e64 requires EXEC_LO and intersects the previous EXEC;
  no modifier, unused third source, VCC modification by CMPX or
  SCC change is allowed. All 48 encodings are checked against the
  pinned LLVM fixtures below. A synthetic texture distinguishes
  signed negative and unsigned small values.
  The VOPC opcode selects the comparison outcomes: less, equal, greater
  (and unordered for FP32/FP16). Signed I32 compares the interpreted signed
  values, not the raw dwords. FP32 equality includes either signed zero,
  and NaN selects only the unordered outcome, so e.g. ordered inequality
  and not-equal differ on NaN. Both always-false and always-true predicates
  still honor EXEC. The sixteen [FP16 predicates](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=169)
  use VOPC/VOP3A opcodes 200–207 (false through ordered) and
  232–239 (unordered through true), and CMPX 216–223/248–255.
  They interpret the low binary16 halves, including gradual
  subnormal values, signed-zero equality and both kinds of NaN
  as unordered. Inline floating constants are encoded in FP16;
  integer constants, literals and register words supply their
  low 16 raw bits. Narrow CMP/CMPX use the existing bounded
  source selectors; unmodified e64 CMP supports the checked
  scalar/VCC destination and e64 CMPX requires EXEC_LO (126),
  with SRC2 and all modifier fields zero. The full predicate
  mask is calculated from pre-instruction sources and EXEC;
  CMPX can only narrow EXEC and never writes VCC or SCC.
  All 64 forms match [LLVM 19.1.7 VOPC](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/llvm/test/MC/AMDGPU/gfx10_asm_vopc.s),
  [VOPC e64](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/llvm/test/MC/AMDGPU/gfx10_asm_vopc_e64.s)
  and [VOPCX](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/llvm/test/MC/AMDGPU/gfx10_asm_vopcx.s)
  encoding fixtures, not a physical GPU. FP64 comparisons, class
  tests and configurable FP exceptions/modes remain unsupported.
  Synthetic PEs select colors using fractional and half-precision thresholds.
  In this synthetic ABI `v0` starts with each lane's index and `v1` through
  `v31` start at zero. Successful completion writes all 32 final `v0`
  values to a separate aligned 128-byte VRAM span, lowest lane first.
  `S_BRANCH`, `S_CBRANCH_EXECZ/EXECNZ` and
  `S_CBRANCH_SCC0/SCC1` branch to decoded instruction
  boundaries using a signed displacement in words from the next instruction.
  A 256-instruction budget also applies to wave32. A synthetic PE draws the
  results of a loop whose lanes exit at different iterations. A separate
  guest renders a gradient advanced by a uniform scalar-controlled loop
  while retaining all per-lane values. All encodings were checked with
  LLVM gfx1030; this is still a bounded synthetic single wave.
- `RUN_WAVE32_GRID` (86) and `RUN_WAVE32_GRID_BUFFER` (87) run an
  explicitly bounded three-dimensional grid, one independent wave32
  per group. All three group counts are positive and their mathematical
  product is at most 64. The program is decoded and validated once;
  each group has its own 256-instruction budget, zeroed LDS, fresh
  EXEC/VCC/SCC and VGPR state with the original lane ID in v0.
  In this new synthetic entry ABI, s0/s1/s2 are the zero-based group
  coordinates, s3/s4/s5 the grid dimensions, and s6 the flat group
  index. Other SGPRs start zero. Groups execute x-fastest, then y,
  then z, and each publishes its 32 final v0 words in lane order to
  a single checked aligned output span, 128 bytes per group, only
  after every group succeeds. The existing individual-wave entry
  ABI remains unchanged (all initial SGPRs zero).
  Command 87 snapshots one read-only data window under the existing
  size/alignment rules, disjoint from both complete code and output
  spans, and every group sees the same bytes. Global stores and
  atomics are not allowed, even on an unreachable path. A late
  out-of-window access or budget failure leaves the entire output
  unchanged. These are isolated sequential invocations: there is
  no cross-wave LDS, barrier, inter-group mutable memory in 86/87,
  hardware workgroup descriptor/register assignment, or asynchronous scheduler.
- `RUN_WAVE32_GRID_MUTABLE` (88) uses the same group ABI, order,
  decode-once validation, isolated registers/LDS and per-group budget.
  Like the individual mutable dispatch (27), it returns no separate
  v0 span. One aligned, readable and writable window of 4 to 65,536
  bytes, a multiple of four and disjoint from the complete program,
  is copied once. Each group sees prior completed groups' writes
  through the existing checked global loads, stores and atomics
  (including scalar and raw buffer loads). The same per-instruction
  active-lane and overlapping-store restrictions apply; successive
  groups may intentionally address the same bytes. Only when every
  group completes is the entire window written back in one operation.
  Any late access or instruction-budget failure leaves the original
  bytes intact. This is a deterministic serial pipeline, not a model
  of GPU memory ordering, concurrent groups, caches or barriers.
- The three indirect grid commands (89–91) fetch exactly three aligned
  little-endian DWORD group counts (x, y, z) from VRAM at execution time,
  in the shape of the public
  [D3D12 dispatch arguments](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_dispatch_arguments)
  record. This is a synthetic packet, not D3D12 ExecuteIndirect.
  Each count must be at most 64 and a nonempty product must be at most
  64. If any count is zero the command succeeds without reading code
  or data or writing output, after validating fixed packet offsets,
  alignment, code word count and data-window length and reading the
  complete argument record. Positive counts reuse the respective
  direct dispatch checks and staged publication, including all
  code/data/output span and permission rules. The record is snapshotted
  before execution, so it may overlap an output or mutable window without
  changing the number of groups already selected. A prior command may
  generate or clear this record: a shader-written nonzero count can
  launch later groups or zero can suppress them, without a guest CPU
  readback. A failed indirect command writes nothing; a ring retry
  fetches the argument record again. No native command signature,
  resource transitions, asynchronous dispatch or hardware scheduler.
- The three direct multi-wave workgroup commands (92–94) keep the
  checked grid dimensions and add a positive 1..32 waves per group;
  the mathematical product of groups and waves per group is at most
  64. Each group allocates one zeroed 4 KiB LDS array. Its waves execute
  in ascending ordinal order until a barrier or termination, sharing
  this array including local reads, writes and atomics. Without a barrier
  each wave still executes to completion before the next begins.
  The next group gets a fresh array. Every wave still starts with fresh
  VGPR/SGPR state and EXEC/VCC/SCC and an independent 256-instruction
  budget. The program is decoded once; s0..6 retain the grid ABI, s7
  is the wave ordinal, s8 the wave count, s9 the local invocation base
  (32 times the wave ordinal), and v0 still starts at the lane ID.
  This supplies a synthetic flattened group index as s9 plus v0,
  analogous in purpose to [SV_GroupIndex](https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/sv-groupindex).
  The public [thread-group shared storage concept](https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/dx-graphics-hlsl-variable-syntax)
  motivates the separate allocation; there is no hardware register
  assignment. Commands 92 and 93 publish
  all final v0 words group-major, then wave-major, then lane-major
  (128 bytes per wave), after all waves succeed. Command 93 shares
  the checked immutable global window; 94 shares one private mutable
  global snapshot across waves and groups with the same checked
  loads/stores/atomics and single final write as command 88. No
  separate v0 output for 94. Late failures leave destination bytes
  unchanged. Commands 86–91 keep their original one-wave-per-group
  entry ABI and independent LDS.
- The indirect workgroup commands (95–97) combine the existing
  [D3D12 dispatch argument record shape](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_dispatch_arguments)
  (three aligned little-endian DWORD group counts) with a fixed packet
  field of 1..32 waves per group. The wave count is not stored in the
  argument record and is validated even for an empty dispatch. Each
  dimension must be at most 64; positive dimensions times the fixed
  wave count must not exceed 64 total waves. Zero in any dimension
  suppresses the complete dispatch after fixed packet validation and
  the exact record read, without touching code/data/output. A successful
  positive dispatch uses the corresponding direct workgroup path,
  including group-local LDS, cooperative barriers, and complete checked
  output or staged mutable global window. Argument bytes may alias the
  output or global window, because the dimensions are captured first;
  a ring retry reads the current record again. A preceding single-
  or multi-wave shader may generate or clear the record. No actual
  D3D12 ExecuteIndirect signatures, driver or hardware scheduling.
- In commands 92–97, the exact public gfx1030 `S_BARRIER` encoding
  `BF8A0000` suspends the current wave until the remaining live waves
  in that group have arrived. By the
  [RDNA 2 ISA workgroup rule](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=37),
  a wave reaching the terminal `S_ENDPGM` no longer participates;
  even a wave with empty EXEC must rendezvous while it is live.
  Each phase advances live waves in ascending ordinal order to their
  next barrier or terminal instruction. The supported synchronized
  subset requires all remaining live waves to reach the same decoded
  barrier PC; incompatible PCs fail the entire dispatch, rather than
  speculate about divergent hardware behavior. The wave's registers,
  flags, next instruction and remaining 256-instruction lifetime budget
  survive each suspension; a barrier consumes an instruction and never
  resets the budget. Repeated visits to the same PC form distinct phases.
  LDS and the optional mutable global snapshot are immediately visible
  to subsequently executing waves in this synchronous model. There is
  no asynchronous hardware memory ordering, independent scheduling
  within a phase, or inter-group barrier. All three commands retain
  whole-dispatch rollback and ordinal output order, including when
  waves finish out of order. Nonzero reserved encoding bits and the
  barrier in any older isolated dispatch are rejected, even if not reached.
- The local data share (LDS) subset accepts public 64-bit encodings for
  `DS_WRITE_B8/B16/B32` and `DS_READ_U8/I8/U16/I16/B32`. The two instruction
  words count once against the instruction budget, and branch targets
  cannot land in the operand word. Single-wave and original grid commands
  start each wave with a private zeroed 4 KiB scratch area; commands 92–97
  instead share that area within a group as described above;
  active lanes supply byte addresses in VGPRs plus the unsigned 16-bit
  instruction offset. Byte, halfword and dword operations share the same
  little-endian bytes: stores truncate their input to the requested width,
  narrow loads sign- or zero-extend to a dword. Every active access must be
  naturally aligned and entirely inside the scratch area. Adjacent aligned
  narrow stores can occupy the same dword; conflicting lane writes are
  rejected rather than guessing hardware arbitration. Inactive lanes do
  not access memory and keep their destinations; VCC is unchanged. The access is synchronous,
  so the exact `S_WAITCNT lgkmcnt(0)` encoding retires as a no-op. An invalid
  operation publishes no partial wave output to VRAM. A synthetic PE writes
  then reads reversed lane indices to render a reversed gradient; another
  mixes byte, halfword and dword stores to assemble RGBA texels. This is
  bounded local communication only: no GDS, asynchronous counters,
  simultaneous waves or hardware scheduling.
- Six contiguous wide LDS encodings, `DS_WRITE_B64/B96/B128`
  and `DS_READ_B64/B96/B128`, transfer two, three or four adjacent
  dwords between the same scratch bytes and consecutive VGPRs,
  low dword first. The unsigned 16-bit offset is in bytes.
  The bounded model requires dword alignment for these records
  and checks the entire record of every active lane before access.
  Stores reject any overlapping byte ranges, including different
  starts; overlapping reads are allowed. Destination groups publish
  only after all reads, so address aliases and inactive lanes are safe.
  GDS, reserved and unused fields must be clear and all register
  groups fit within 32 VGPRs. The six encodings were checked with
  LLVM gfx1030; a synthetic PE reads the final dword of a 128-bit
  record into a 32-texel texture. There is no hardware timing claim.
- Eight public LDS pair encodings, `DS_READ2_B32/B64`,
  `DS_WRITE2_B32/B64` and their `READ2ST64`/`WRITE2ST64` variants,
  split the offset field into two unsigned bytes. For each of the
  two addresses add its offset times the element width (4 or 8);
  the ST64 variants multiply by another 64. Stores use the two
  explicit data register groups, reads produce consecutive groups
  in offset0 then offset1 order. Qwords occupy two VGPRs each, low
  dword first. Decode requires every register group to fit 32 VGPRs,
  unused fields zero, and GDS/reserved bits clear. Both addresses
  of every active lane must be naturally aligned and wholly within
  LDS (the synthetic model uses strict alignment rather than
  hardware-specific address adjustment). Ordinary stores reject
  coincident elements even within one lane; repeated reads are
  allowed. Reads publish both groups together so address aliases
  are safe; inactive destinations and EXEC/VCC/SCC are unchanged.
  The same shared bytes are accessible through single and narrow
  operations. LLVM gfx1030 confirmed all eight encodings. No GDS
  or cross-wave scheduling is implemented.
- The same LDS area accepts 29 public dword atomic encodings:
  `DS_ADD/SUB/RSUB/INC/DEC_U32`, `DS_MIN/MAX_I32`,
  `DS_MIN/MAX_U32` and `DS_AND/OR/XOR_B32`, plus their
  corresponding `_RTN_` forms (opcodes 0–11 and 32–43).
  Masked OR (12/44) clears the bits selected by DATA0 in the old
  dword and ORs the entire DATA1, including bits outside that mask.
  Compare/store (16/48) compares the old bits against DATA0 and
  replaces them with DATA1 only on equality. Exchange (45)
  writes DATA0 and always returns the old dword. Both source
  VGPRs are checked and snapshotted for the two-source forms;
  unused DATA1 must be zero on single-source forms.
  The public [RDNA 2 ISA, §12.13](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna2-shader-instruction-set-architecture.pdf)
  specifies their dword updates; LLVM gfx1030 disassembly confirms
  the two operand layouts. Arithmetic wraps modulo 2^32, signed
  extrema compare two's-complement values, INC resets to zero at
  or beyond the unsigned bound, and DEC resets to that bound
  when zero or beyond it. Every active address and operand is
  validated before updating any word. Unlike ordinary stores,
  multiple active lanes may target one word: the synthetic wave
  serializes their read/modify/write operations in ascending
  lane order. Each returning operation writes the immediately
  preceding memory value into that lane's destination, including
  aliases with address or input VGPRs. The nonreturning form
  requires the unused destination field to be zero. Inactive
  lanes retain registers and never access LDS; EXEC, VCC and
  SCC stay unchanged. These synchronous operations share bytes
  with the narrow loads and stores, and a new dispatch starts
  with zeroed LDS. The fixed lane order is a deterministic model,
  not a claim about physical GPU arbitration. No GDS, cross-wave
  atomics or hardware counters.
- `RUN_WAVE32_BUFFER` adds a disjoint, aligned read-only VRAM data span
  (4 bytes to 64 KiB, a multiple of four) to the normal bounded dispatch.
  The device copies the span before running the wave. The public gfx1030
  `GLOBAL_LOAD_DWORD`, `GLOBAL_LOAD_UBYTE`, `GLOBAL_LOAD_SBYTE`,
  `GLOBAL_LOAD_USHORT`, `GLOBAL_LOAD_SSHORT` and
  `GLOBAL_LOAD_DWORDX2/X3/X4` encodings support two address modes:
  SADDR=off uses both source VGPRs as a 64-bit byte offset into
  that snapshot; an ordinary even-aligned SGPR base pair
  s[0:1] through s[30:31] instead provides the 64-bit base
  and VADDR names a single unsigned 32-bit byte offset (including
  v31). Both add the signed 12-bit instruction displacement to the
  full address, without truncation. This follows the public
  [gfx10 address operands](https://rocmdocs.amd.com/projects/llvm-project/en/latest/reference/AMDGPU/gfx10/gfx10_vaddr_9aeece.html). Reads are little-endian, with the narrow values
  zero- or sign-extended to a dword. Multi-dword reads use consecutive VGPRs
  in memory order, require four-byte alignment and validate the entire
  record before publishing any destination, even when destinations overlap
  the address pair. Narrow reads require their natural alignment.
  Inactive lanes retain every destination. All active reads must fit in the
  window; arithmetic does not wrap into it.
  For this read-only dispatch, global stores and atomics are rejected even if unreachable.
  Special scalar pairs, cache/coherency flags and accesses outside
  the supplied span are unsupported. The previous
  `RUN_WAVE32` cannot use window loads. `S_WAITCNT vmcnt(0)` is a no-op
  because loads complete synchronously. As with LDS, a failure leaves the
  output untouched and branches cannot target an operand word. A synthetic
  PE reverses a row of input colors using lane-addressed loads and draws
  the resulting texture; another constructs RGBA texels using packed byte
  and halfword reads; a third combines color channels from two-dword
  records. The ring path also checks incomplete commands.
  These offsets are a synthetic ABI, not hardware virtual addresses or
  unrestricted VRAM access.
- Both explicit data-window dispatches also implement the public
  gfx1030 SMEM `S_LOAD_DWORD`, `S_LOAD_DWORDX2/X4/X8/X16`
  forms for uniform constants. The eight-byte instruction supplies
  an even-aligned ordinary SGPR base pair, a signed 21-bit byte
  displacement and either an ordinary SGPR containing an unsigned
  byte offset or NULL (125). Each address component loses its low
  two bits independently, as specified by
  [RDNA 2 ISA section 7.2](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna2-shader-instruction-set-architecture.pdf).
  Reject a negative combined displacement/offset or a complete
  record outside the window, without wrapping. Destinations are
  one, two (even-aligned), or four/eight/sixteen (four-aligned)
  consecutive ordinary SGPRs, and the complete little-endian data
  is fetched before any destination changes, including base/offset
  aliases. Scalar loads run once even with empty EXEC, preserving
  EXEC, VCC and SCC; the mutable dispatch sees earlier stores in
  the same private snapshot. `S_WAITCNT lgkmcnt(0)` remains a
  synchronous no-op. No data-window binding means the form is
  rejected even if unreachable. Reserved fields, GLC/DLC and special
  register offsets other than NULL are rejected. There is no physical
  scalar cache, out-of-order completion or address translation.
- Both window dispatches also accept public gfx1030
  `S_BUFFER_LOAD_DWORD/X2/X4/X8/X16` with a raw V# resource.
  SBASE specifies a four-aligned group of four ordinary SGPRs.
  Bits 47:0 of the descriptor provide a byte base; bits 63:48
  must be zero (no stride or swizzle); word 2 supplies the byte
  extent; word 3 is ignored by SMEM. The immediate is unsigned
  20-bit, unlike plain S_LOAD's signed immediate, and SOFFSET is
  an unsigned ordinary SGPR or NULL. The raw subset requires
  each base/offset component to be dword-aligned and the entire
  declared resource to fit inside the explicit data window.
  The complete requested group must then fit within that resource;
  read at base + immediate + scalar offset, without wrapping.
  This uses the public field layout in RDNA 2 ISA sections 7.1/7.2
  and Table 37. The bounded model rejects misaligned, structured or
  swizzled descriptors and out-of-resource requests instead of claiming
  hardware clamping or per-component OOB return behaviour. Destinations,
  synchronous mask-independent execution, aliases, earlier writes to
  the mutable snapshot and all-or-nothing publication follow the
  plain scalar load path. No driver descriptor heaps or physical
  resource translation are implemented.
- Both window dispatches accept gfx1030 untyped MUBUF
  `BUFFER_LOAD_UBYTE/SBYTE/USHORT/SSHORT` and
  `BUFFER_LOAD_DWORD/X2/X3/X4` from an independently bounded raw
  V# resource. SRSRC selects four consecutive four-aligned ordinary
  SGPRs; the first three words hold the same 48-bit window-relative
  base, zero stride/swizzle and byte extent. Word 3 must be the
  canonical RDNA raw flag word `0x31014000` (resource level 1,
  raw OOB mode 3). The public field layout is in RDNA 2 ISA
  section 8.1 and Tables 29, 32–37. With OFFEN set, each active lane
  supplies an unsigned VGPR byte offset; without OFFEN, VADDR must
  be zero and contributes no offset. SOFFSET is an unsigned ordinary
  SGPR or inline zero. The unsigned 12-bit instruction displacement
  is added to those offsets and the base without wrapping. Base,
  displacement, scalar and active lane offsets must each be
  naturally aligned for the operation (byte: unrestricted, short: two
  bytes, dword and wider: four bytes). The whole advertised resource
  must lie in the window, and each active lane's complete record must
  fit in the resource. Narrow loads read exactly one or two bytes in
  little-endian order and zero- or sign-extend to a complete VGPR;
  they do not require a readable surrounding dword.
  All active reads finish before the destination VGPR group is
  published, even when it aliases VADDR. Inactive lanes preserve all
  destination words; EXEC, VCC and SCC are unchanged. Earlier writes
  to a private mutable window are visible, and vmcnt(0) is synchronous.
  The subset rejects unsupported flags, formats, IDXEN, swizzle,
  structured resources, cache/coherency modifiers and out-of-resource
  accesses; it does not implement native OOB zero-fill, formatted
  access or driver descriptors. The mutable dispatch additionally
  supports `BUFFER_STORE_BYTE/SHORT` and `BUFFER_STORE_DWORD/X2/X3/X4`
  using the same raw resource layout, OFFEN and scalar/immediate offset
  rules, with VDATA naming consecutive source VGPRs. The narrow stores
  write only the low eight or sixteen bits, preserving neighboring
  bytes. Half-VGPR D16 variants remain unsupported. The full span of every active record is
  checked before any write, and overlapping ordinary stores (even
  partially overlapping records) are rejected. Adjacent spans are
  allowed. The source VGPR group, descriptor and all masks/flags
  remain unchanged, including address/data aliases. A descriptor can
  be fetched via SMEM from the same private window, and later MUBUF
  loads observe writes immediately. Stores are rejected by the
  read-only dispatch, even if unreachable. No partial data from a
  wave that fails after an earlier store is published.
- `RUN_WAVE32_MUTABLE` binds a disjoint, aligned read/write VRAM window of
  4 bytes to 64 KiB, a multiple of four; unlike the previous command there
  is no v0 output span. It executes against a private copy of that window
  and publishes exactly that span once, only on successful termination.
  `GLOBAL_STORE_DWORD`, `GLOBAL_STORE_BYTE`, `GLOBAL_STORE_SHORT` and
  `GLOBAL_STORE_DWORDX2/X3/X4` write one narrow value or a group of
  consecutive data VGPRs in little-endian memory order, at the active
  lane's 64-bit window-relative offset plus a signed 12-bit displacement.
  The same two address modes as GLOBAL_LOAD are accepted, including
  the shared scalar base plus one unsigned offset VGPR per lane.
  Narrow stores truncate the low 8 or 16 bits and require natural alignment;
  dword records require four-byte alignment. All active records must fit
  entirely inside the window and be disjoint within each instruction;
  adjacent narrow writes can share a dword, but even partially overlapping
  lane records are rejected.
  Inactive lanes do not touch data; EXEC and VCC are unchanged. Later loads
  from that same window see earlier stores, and `S_WAITCNT vmcnt(0)` remains
  synchronous. If any instruction fails, times out or cannot be decoded,
  the original VRAM remains unchanged. A synthetic PE writes 32 texels
  directly through the global stores and draws from the completed window;
  another mixes dword, byte and halfword writes to pack RGBA texels,
  and a third renders 64 pixels from two-dword stores, two texels per lane.
  Ring tests cover partial commands. There is still no hardware address
  translation, coherency, multiple waves or hardware scheduling.
- The mutable dispatch additionally supports thirteen public gfx1030 integer
  global atomic operations in both dword and qword (`_X2`) widths:
  SWAP, CMPSWAP, ADD, SUB, SMIN, UMIN, SMAX, UMAX, AND, OR, XOR, INC and DEC.
  The returning form sets GLC and writes the immediately preceding memory
  value to VDST;
  the nonreturning form requires zero in that unused field. Both use a
  two-VGPR 64-bit window-relative address with SADDR=off, or an ordinary
  even SGPR base pair and one unsigned per-lane VGPR byte offset.
  Both add a signed 12-bit displacement without wrapping; the same address
  validation and calculation serve global loads, stores and atomics.
  The dword form uses one data VGPR and the qword form uses two
  consecutive VGPRs, low word first, for both data and optional return.
  CMPSWAP and CMPSWAP_X2 instead consume two or four consecutive data
  VGPRs: replacement first, comparison second (each qword low first),
  the opposite ordering from LDS compare/store. Compare all bits of the
  old word to the comparison; on equality replace the whole word,
  otherwise keep it unchanged. Either way, GLC returns the immediately
  preceding word, with the same one- or two-register destination extent.
  This operand order follows the global atomic description in
  [AMD's CDNA2 ISA §12.16](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/instinct-mi200-cdna2-instruction-set-architecture.pdf)
  and the RDNA 2 ISA's corresponding global/buffer and LDS distinction.
  Complete register groups are checked. Other cache flags, special scalar
  address selectors and all unsupported opcodes are rejected during decoding, including
  unreachable instructions. All active complete word spans must be in range
  and naturally aligned (4 or 8 bytes in this synthetic model) before any
  update. Unlike ordinary stores, repeated addresses are legal;
  as with the private LDS model, lane updates occur in ascending active
  lane order. Returns are collected before publishing either destination
  word, including register aliases. Integer arithmetic wraps to 32 or 64
  bits and signed extrema compare whole two's-complement values. INC and DEC
  treat the full data word as an unsigned inclusive limit. INC advances by
  one below the limit and resets to zero at or above it. DEC subtracts one
  within the nonzero range up through the limit; from zero or above the
  limit it resets to the limit. Both widths reuse the checked atomic path,
  with the integer behavior described in the linked CDNA2 global ISA.
  Inactive lanes, EXEC, VCC and SCC retain their state. The updated word
  shares bytes
  with ordinary global reads and stores and other supported atomic widths;
  a later failure still discards the whole mutable snapshot. Self-authored
  PEs construct textures from the preceding values of a shared incremented
  dword and qword (both returned halves).
  The encodings follow [RDNA 2 ISA §9](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna2-shader-instruction-set-architecture.pdf)
  and have been checked with LLVM gfx1030 disassembly, not executed on
  a physical GPU. No cross-wave arbitration, cache coherence,
  conditional subtract or floating-point atomic family is claimed.
- `SET_RENDER_TARGET(offset)` binds the display at zero or a disjoint 64x64
  RGBA colour target at a four-byte-aligned offset inside readable, writable
  video memory.
  Clear, colour draws and destination reads for blending use the selected
  target. Switching colour targets does not reset viewport, scissor, depth
  or stencil bindings; PNG capture always reads the display target.
- `COPY_COLOR_RECT` copies a same-size rectangle of exact RGBA8888 bytes
  from an explicit 64x64 source surface to the currently bound colour target.
  The source uses the same aligned VRAM offsets as colour targets, and both
  complete surfaces must be mapped (readable source, writable destination).
  Both rectangles must fit entirely inside their surfaces and have positive
  dimensions. A source snapshot taken before the first write makes overlap,
  including a move within one target, deterministic. Invalid or incomplete
  commands do not copy any bytes. The transfer ignores viewport, scissor,
  blend, texture and colour-mask state, including transparent source pixels;
  depth and stencil arrays are untouched. It is a synthetic colour copy,
  not a multisample resolve or a hardware DMA command.
- `RESOLVE_COLOR_RECT` resolves a same-size rectangle from two, four or
  eight consecutive 64x64 RGBA8 sample planes at an explicit aligned VRAM
  offset into the current colour target. The layout is sample-major: every
  plane is exactly 16 KiB, with the same row-major pixel coordinates as a
  normal target. Each output component is the equally weighted mean of the
  corresponding sample bytes, rounded to the nearest byte (half up),
  including alpha. No implicit alpha weighting or sRGB transfer occurs.
  Both rectangles must fit entirely; the complete source span must be
  readable and the full destination target writable before any bytes are
  written. Source snapshots permit in-place and partially overlapping
  resolves; pixels outside the rectangle and all draw/depth/stencil state
  remain unchanged. As with colour copy, viewport, scissor, colour mask,
  alpha testing and blend state do not affect the transfer. Guest code may
  fill the planes directly or bind and draw to them separately. It also
  consumes the planes written by DRAW_MULTISAMPLE_TRIANGLE.
- `RESOLVE_COLOR_RECT_SRGB` uses the same explicit planes, rectangle,
  full-span checks and overlap snapshot, but interprets each stored
  R, G and B byte as sRGB. Decode each sample to a linear UNORM16
  integer (round half up), average the equally weighted linear
  integers (round half up), and encode to the nearest sRGB byte
  using the same integer threshold curves as the existing byte
  transfer. Alpha is averaged directly as a byte, independently of
  RGB, with no premultiplication or alpha weighting. The wider
  resolve grid retains all 256 identical-sample encoded byte values,
  including dark colours. For example, equally weighted black and
  white resolve to RGB 188 rather than the byte mean 128. This is
  an explicit deterministic quantized resolve, not native hardware
  attachment precision. It neither depends on nor changes fragment
  transfer, logic, sample mask, depth/stencil or other draw state.
  The original byte resolve remains bit-for-bit unchanged.
- `EXPAND_COLOR_RECT` and `EXPAND_DEPTH_STENCIL_RECT` initialize
  selected rectangles of explicit two-, four- or eight-sample surfaces
  from an ordinary 64x64 source at a separate explicit VRAM offset.
  Source and destination use the existing tightly packed 16 KiB
  RGBA8 or 32 KiB little-endian D32/zero-extended S8 plane layout.
  Each selected source pixel is broadcast byte-for-byte to the
  corresponding pixel in every destination sample, with no transfer,
  averaging, coverage, mask, depth/stencil or blend processing.
  Both rectangles must be nonempty and wholly contained; complete
  source readability and full destination writability are checked
  before any update. D32/S8 source validation checks every stencil
  word in the entire source, even outside the rectangle. Both
  depth/stencil spans must avoid display and bound ordinary colour.
  Source snapshots permit in-place/partially overlapping copies
  without feedback; untouched destination pixels are never read or
  modified, so a write-only destination is sufficient. No target,
  private attachment or draw state is changed. Initialized records
  participate in existing multisample tests and can be resolved
  back to ordinary storage. These are synthetic copy operations,
  not a hardware sample layout, replication command or barrier.
- `DRAW_MULTISAMPLE_TRIANGLE` draws a solid triangle into the same
  explicit two-, four- or eight-plane layout. Its six coordinates are
  signed DWORDs in integer pixel units; the color is a raw RGBA word.
  For each plane the shared top-left rasterizer tests coverage at a
  default sample position in eighths of a pixel: two samples (2,2),(6,6);
  four samples (2,2),(6,2),(2,6),(6,6); eight samples x=1,3,5,7 for y=2
  followed by y=6. Plane order follows those positions. Winding, culling,
  viewport/scissor clipping and channel masks use the ordinary solid
  triangle rules. Degenerate triangles draw nothing. All sample planes
  must be readable and writable before rasterization, even with zero
  color mask. Uncovered samples and masked channels retain their bytes;
  no implicit clearing or resolving occurs. The regular target selection,
  depth and stencil planes and other draw state stay unchanged. These are
  bounded synthetic solid-color sample positions, not hardware patterns.
- `CLEAR_MULTISAMPLE_DEPTH_STENCIL` initializes explicit sample-major
  D32/S8 planes in VRAM. Like READ_DEPTH_STENCIL, each record is two
  little-endian DWORDs, the unsigned depth and zero-extended stencil byte,
  so one 64x64 plane occupies 32 KiB. It fills all two, four or eight
  planes at the supplied four-byte-aligned offset using the supplied
  depth and stencil, independently of colour and draw state. The whole
  span must be writable and disjoint from the display and ordinary
  bound colour target.
- `DRAW_MULTISAMPLE_TRIANGLE_Z` uses the same selected positions, signed
  integer coordinates, culling, clipping and colour mask as
  DRAW_MULTISAMPLE_TRIANGLE. Each covered sample interpolates its unsigned
  depth with the eighth-pixel barycentric weights, rounds once, applies
  the existing constant/slope bias and clamps to D32. The configured
  depth comparison/write and independent front/back stencil tests,
  masks and fail/depth-fail/pass operations run separately for each
  sample. A zero colour mask still permits depth/stencil updates. Both
  complete colour and D32/S8 spans must be readable, writable and
  disjoint; malformed stencil DWORDs anywhere in the input reject the
  draw before publication. The depth span excludes the display and
  ordinary bound colour target. Both surfaces are staged before writes;
  uncovered samples and masked channels remain unchanged. The ordinary
  private depth/stencil attachments and colour target binding are never
  modified. Guest code may read the explicit records directly and use
  RESOLVE_COLOR_RECT for colour output. There is no implicit
  depth/stencil resolve, hardware pattern/descriptor, standard
  multisample resource binding or GPU scheduling.
- `DRAW_MULTISAMPLE_TEXTURED_TRIANGLE` uses that same explicit colour and
  D32/S8 layout, with three consecutive textured-vertex records at a
  four-byte-aligned VRAM offset. The shaded DWORD is 0 for 24-byte
  (x,y,z,u,v,w) records or 1 for 28-byte records with a final RGBA8 tint.
  All three records are read before drawing (including if they alias a
  destination), and every homogeneous w must be positive. Coverage,
  linearly interpolated depth and perspective-correct UV and optional
  tint are evaluated independently at each selected sample position.
  Use the selected texture layer and LOD pair, encoded format and
  pitch, depth-texture comparison, swizzle, addressing and filtering
  as for the ordinary textured triangle. Complete selected mip spans
  must be readable and must not overlap any colour or D32/S8 sample
  plane, even when clipped; unused layers do not enter this check.
  Filtered/tinted alpha is tested before depth/stencil side effects;
  passing samples use their own destination word for blending or logic,
  followed by the colour mask. The complete disjoint destination
  surfaces are staged exactly as in the solid depth route. The explicit
  colour resolve can then average the shaded samples. This is a
  synthetic single-triangle route, not multisample texture descriptors,
  executable shaders or driver integration.
- `DRAW_MULTISAMPLE_TEXTURED_INDEXED` draws a batch through the same
  sample fragment path. It accepts triangle lists, triangle strips and
  triangle fans (no points or lines in this route), both packed index
  widths, signed base vertex and strip/fan restart cuts. List counts
  must be divisible by three; the explicit sample work has a smaller
  limit of 256 index words (including cuts) per draw, with the existing
  4,096-vertex limit and four-byte-aligned vertex offset. The complete
  index stream and vertex prefix through the highest effective index
  are snapshotted and checked, including positive w on unused prefix
  records. Degenerate strip records still advance strip parity; a cut
  restarts the primitive sequence. Texture and both sample spans are
  checked even for an empty or clipped assembled sequence. All assembled
  triangles run in primitive order against the same staged colour and
  D32/S8 planes: later fragments see prior depth, stencil and blend
  results. No input aliases can change subsequently read vertices or
  indices, and no part of an invalid batch is published. This does not
  add indexed point/line multisampling, hardware resource binding,
  shader execution or scheduling.
- `DRAW_MULTISAMPLE_TEXTURED_ARRAY_INSTANCED` uses that same indexed
  triangle list/strip/fan path with the existing packed 12-byte
  instance record (signed DWORD dx, signed DWORD dy, unsigned DWORD layer).
  The shaded flag selects the existing 24/28-byte textured vertex
  format. One to 64 instances share the same index stream; the product
  of instance count and index count (including restart cuts) is bounded
  by 256. The complete instance and index tables and loaded vertex
  prefix are snapshotted. Each translation must keep every loaded
  screen coordinate within signed DWORD bounds. Every referenced layer
  and selected mip span must be readable and disjoint from both complete
  sample attachments, including clipped instances and empty primitive
  sequences. Unreferenced layers do not participate in the feedback
  check. Instances draw in table order, with triangles in primitive
  order, against the same staged colour and D32/S8 planes. Per-instance
  layer selection does not change the bound layer or LOD; fragments
  use that layer's selected levels, with the same perspective UV/tint
  and alpha, depth, stencil and blend rules. No input aliases or late
  invalid records can partially publish the batch. The explicit sample
  model remains bounded and synthetic, not a hardware instanced draw.
- `DRAW_MULTISAMPLE_SHADED_INDEXED` uses the same explicit sample
  attachments and indexed list/strip/fan assembly for untextured affine
  RGBA/depth triangles. Its 16-byte vertex record is signed DWORD x/y,
  unsigned DWORD depth and packed RGBA8. Each covered sample interpolates
  all four colour channels and depth with integer barycentric weights
  and nearest, half-up rounding, then applies depth bias, alpha comparison
  before depth/stencil effects, front/back stencil, depth testing/writes,
  blending or logic operation and colour write mask. No bound texture
  participates (even one aliasing an attachment). The full index stream,
  checked loaded vertex prefix and both complete disjoint sample spans
  are validated before publication, including all stencil DWORDs.
  It accepts 16/32-bit indices, signed base vertex and restart cuts with
  the same 256-index work budget and 4,096-vertex prefix limit. Vertex
  offsets are four-byte aligned, packed indices may be unaligned, and
  input tables may alias either output because they are snapshotted.
  Primitive order shares staged sample records; ordinary framebuffer and
  private depth/stencil remain separate. This command is triangle-only;
  it does not add hardware descriptors or shader execution.
- `DRAW_MULTISAMPLE_SHADED_INSTANCED` extends the untextured affine
  indexed route with packed eight-byte instance records of signed
  DWORD dx/dy (unaligned tables are permitted). There are 1..64 instances;
  index count times instance count must not exceed 256, including restart
  cuts. Every translated coordinate in the loaded vertex prefix must fit
  a signed DWORD even if the vertex is unused or the instance is clipped.
  All tables are snapshotted before output, including aliases; invalid
  translations or attachment records reject the entire batch. Draws
  follow instance order, then primitive order on shared staged samples,
  with the same affine interpolation, depth/stencil, coverage and colour
  operations as the non-instanced shaded route. Texture state is ignored.
  This is bounded screen-space translation, not hardware instancing.
- `DRAW_MULTISAMPLE_SHADED_POINTS_LINES` uses the same explicit sample
  spans and 16-byte affine vertices for indexed point lists, line lists
  and line strips (cuts allowed only in strips). The existing index
  widths, signed base vertex, 256-index budget, 4,096-vertex prefix and
  checked input snapshots apply; triangle topologies are rejected.
  Integer positions denote pixel centres. A point or coincident pair
  emits the first vertex once in each eligible sample plane of its
  containing pixel. For a nondegenerate line, walk the inclusive
  integer major-axis pixel range (x on a tie); evaluate the original
  segment at that plane's major-axis position displaced from the pixel
  centre by its sample offset minus four eighths. Clamp interpolation
  to both endpoints. Choose the closest minor-axis sample on that
  plane's grid, ties toward the larger pixel index. Interpolated depth
  and all RGBA channels use the same clamped rational weight and
  half-up rounding. Clipping to viewport and scissor bounds the walk
  even at opposite signed-DWORD endpoints, without changing weights.
  Non-triangle fragments ignore culling and slope-scaled bias and use
  constant depth bias and front stencil state. Alpha comparison,
  sample mask, alpha-to-coverage, depth/stencil effects, blend and
  colour write mask follow the same staged sample-fragment rules as
  affine triangles. Shared endpoints in line strips may be visited
  twice in primitive order, as in the ordinary inclusive line rule.
  Both complete attachments and every stencil word are validated
  before publication, including empty coverage or cut-only batches;
  no bound texture or private display/depth state is touched.
  This is a fixed synthetic nearest-sample line rule, not a hardware
  diamond-exit rule, configurable point size, wide line or line shader.
- `DRAW_MULTISAMPLE_TEXTURED_POINTS_LINES` applies that same
  non-triangle sample coverage rule to 24-byte textured or 28-byte
  textured-and-tinted records (`shaded` 0 or 1). The triangle-only
  textured indexed command retains its existing topology restriction.
  Depth is affine in the original clamped segment weight; UV and
  optional RGBA tint are perspective-correct using weights
  proportional to (1 − t) / w0 and t / w1. A point or coincident pair
  uses its first vertex. All loaded homogeneous weights must be
  positive, including unused vertices. Selected layer and mip levels
  use the existing decoded, filtered, swizzled sampler and optional
  tint before alpha comparison, sample coverage, depth/stencil,
  blend and write mask. Both selected encoded mip spans must be
  readable and disjoint from both complete sample attachments even
  for clipped, cut-only or masked batches. Input snapshots may alias
  either output, but there is no texture feedback or private
  framebuffer mutation. No additional hardware line rules are implied.
- `SET_MULTISAMPLE_POSITIONS` changes the ordered sample pattern for
  exactly one of the supported counts (2, 4 or 8). The VRAM byte
  offset points to exactly N packed pairs of unsigned bytes (x,y),
  interpreted as eighths inside the pixel: each coordinate is 0..7,
  and all pairs must be distinct. No table alignment is required.
  The entire table must be readable before publication; it is copied
  into device state, so later memory changes (including drawing onto
  that table) do not change the pattern. Offset 0xffffffff resets
  only that count to its default positions, with no memory access.
  Invalid or incomplete records retain every previous pattern.
  Plane order is exactly table order for all nine explicit sample
  draw paths, including coverage mask bits and the alpha-to-coverage
  prefix. Positions affect geometric coverage and interpolated
  depth, colour and texture coordinates; ordinary centred draws,
  clears, copies, equal-weight colour resolves and explicit depth/stencil
  resolves do not consult them. This is a bounded subpixel pattern per sample count,
  not a hardware sample-pattern descriptor or per-pixel grid.
- `SET_MULTISAMPLE_COVERAGE` changes the shared mask for all nine
  explicit sample draw commands. The mask is a DWORD in 0..255; bit i
  enables sample plane i (bits beyond the current sample count are
  ignored, not lost from state). The second DWORD is strictly 0 or 1.
  Default state is mask 255, alpha-to-coverage off. When enabled, the
  final source alpha byte A selects a deterministic prefix of
  floor((A*N+127)/255) planes for sample count N, independently at
  each sample. Intersect that prefix with geometric coverage and the
  explicit mask. Solid paths use the raw colour's alpha; shaded and
  textured paths use the interpolated or filtered/tinted alpha after
  the ordinary alpha comparison. The decision precedes depth/stencil
  tests and any colour blend or channel mask, so suppressed samples
  cannot change even stencil fail/depth-fail counters. Mask zero
  still checks full input and destination spans and existing stencil
  records. Invalid fields leave the coverage state unchanged. This
  affects neither ordinary single-centre draws nor clears, copies,
  colour or depth/stencil resolves. Resolved samples remain equally
  weighted, including untouched planes. The fixed prefix is a
  deliberately synthetic rule, not a hardware alpha-to-coverage
  pattern, sample-mask shader output or standard GPU API.
- `RESOLVE_DEPTH_STENCIL` exports the complete two/four/eight
  sample-major D32/S8 planes to one row-major 64x64 snapshot (32 KiB,
  the same eight-byte record layout used by READ_DEPTH_STENCIL).
  Depth mode 0 selects sample zero, 1 selects the minimum unsigned
  D32, and 2 selects the maximum D32; equal extrema retain the
  earliest sample. Stencil mode 0 selects sample zero, 1 selects the
  stencil paired with the selected depth, 2 bitwise ORs all samples
  and 3 bitwise ANDs all samples. These are explicit synthetic modes,
  not an implicit hardware or API resolve. The entire source is
  readable and every stencil DWORD must hold only its low byte,
  even in planes unused by a selection. The complete destination
  span must be writable (not readable); both offsets are four-byte
  aligned and exclude the display and ordinary bound colour target.
  Source/destination aliases are allowed: the complete source is
  snapshotted before publishing one resolved record plane. Draw
  state, ordinary private depth/stencil attachments and colour target
  binding are unchanged. The resulting snapshot can be bound as a
  D32/S8 texture for grayscale or raw per-tap depth comparisons.
- `SET_DEPTH_STENCIL_ATTACHMENT(slot)` selects one of four persistent
  64x64 pairs of private synthetic depth/stencil planes (slots 0–3).
  Slot 0 is bound by default, preserving the original shared-plane behavior.
  A slot starts with far depth and zero stencil on first use; subsequent
  binds retain its contents. `CLEAR_DEPTH` and `CLEAR_STENCIL` affect only
  the selected pair, as do the depth/stencil tests and updates of solid
  depth and indexed textured primitives. Color targets and attachment bindings are
  independent, and depth/stencil comparison and write states persist across
  both changes. Invalid slot indices or incomplete commands leave the
  binding alone. These are private emulator arrays, not RDNA 2 surface
  descriptors, guest-addressable planes or multisample targets.
- `READ_DEPTH_STENCIL(offset)` exports the currently bound 64x64 pair to
  one 32 KiB writable VRAM span at a four-byte-aligned offset outside both
  the display and the current colour target. Each row-major eight-byte
  record contains a little-endian uint32 depth followed by a uint32 holding
  the zero-extended stencil byte. The whole export is committed with one
  checked write; invalid spans and incomplete packets publish nothing.
  The export is a snapshot, not an alias of the live planes. A self-authored
  guest uses `RUN_WAVE32_BUFFER` to read two dwords per lane from the
  exported rasterized data, even after clearing the attachment, and displays
  the result as a two-colour texture. No real depth surface descriptors,
  direct sampling of live planes, stencil writes from shaders or hardware
  barriers are modeled.
- `UPLOAD_DEPTH_STENCIL_RECT` and `DOWNLOAD_DEPTH_STENCIL_RECT`
  transfer a nonempty, fully contained rectangle of the bound private
  single-sample D32/S8 pair to or from a pitched linear VRAM image.
  Every row contains the same eight-byte little-endian D32 plus
  zero-extended S8 record as READ_DEPTH_STENCIL, with no trailing-row
  padding requirement. Offset and pitch are DWORD-aligned; pitch is
  at least width*8 and the full extent (height-1)*pitch+width*8 must
  be mapped and outside display and active colour target. Coordinates
  and extent are checked before any plane changes or output writes.
  Upload accepts aspect mask 1 (depth), 2 (stencil) or 3 (both);
  it snapshots the entire source extent and validates all logical
  stencil words, even on a depth-only load. A late malformed record
  leaves the attachment unchanged, and padding is not interpreted.
  Download writes both components, preflights the entire writable
  extent and snapshots selected rows before publishing only their
  records, leaving inter-row padding untouched. Neither path changes
  attachment selection, colour, viewport, scissor, depth/stencil
  test state or draw masks. The newly loaded data participates in
  subsequent ordinary depth and stencil tests, including reloading
  a resolved multisample snapshot at another position. These packets
  are shared by command buffers and rings, with truncation and
  rejection retaining the existing consumption rules. No hardware
  attachment layout, live VRAM alias, multisample import or barriers.
- `SET_COLOR_MASK(channels)` selects which colour bytes a draw can change:
  bits 0 through 3 enable R, G, B and A, respectively. All four are enabled by
  default. Disabled bytes retain their destination values even after blending.
  A zero mask disables colour writes without disabling depth or stencil
  updates. The mask persists across target changes; `CLEAR` ignores it.
- Textures are pixel arrays inside video memory, at most 256x256.
  The legacy texture commands bind RGBA8888.
  `SET_TEXTURE` uses tightly packed rows. With `SET_TEXTURE_PITCH`, the byte
  distance between row starts must be a multiple of four and at least
  `width * 4`. Filtering and wrapping still use the visible dimensions, not
  the pitch. An off-screen target can be bound as a texture after switching
  the draw target. A textured draw rejects overlap between the active colour
  target and the source span from its first byte through its last visible
  row, including any padding between rows.
  Drawing samples them with the current filter: nearest-neighbour by default,
  or bilinear with integer 1/256 weights so the result is exact and
  deterministic. The default alpha test leaves the destination untouched
  for samples with zero alpha.
- `SET_TEXTURE_MIPS` binds a tightly packed RGBA8888 chain at an aligned
  VRAM offset. Level zero has the specified dimensions; each following level
  halves both dimensions by integer division, clamped to at least one.
  There may be fewer levels than a full chain, but none after 1x1.
  The entire chain must fit in readable VRAM; levels follow one another
  without padding. A successful bind selects level zero, as do the older
  single-level texture commands. `SET_TEXTURE_LEVEL` selects a zero-based
  level without inferring one from geometry. Invalid binds and selections
  leave the previous binding intact. Quads map pixel centres into the
  selected level; triangles express their UVs in 1/256 of its texels.
  The existing filter, wrap and target-overlap checks apply to that level
  alone. An integer selection clears the fractional LOD weight.
- `SET_TEXTURE_FORMAT` binds a pitched single level, and
  `SET_TEXTURE_FORMAT_MIPS` binds a packed chain with the same level
  dimensions as the older command. Both accept synthetic format IDs:
  0 RGBA8 (R,G,B,A), 1 BGRA8 (B,G,R,A), 2 R8 (R), and
  3 RG8 (R,G), 4 D32/S8 (a READ_DEPTH_STENCIL snapshot record),
  with 4, 4, 1, 2 and 8 bytes per texel respectively, and 5 BC1
  (eight bytes per 4x4 color block), 6 BC2 and 7 BC3
  (sixteen bytes per 4x4 color-and-alpha block), 8 BC4_UNORM
  (eight bytes per 4x4 red block) and 9 BC5_UNORM (sixteen bytes per
  4x4 red-and-green block). IDs 10 RGBA8_SRGB, 11 BGRA8_SRGB,
  12 BC1_SRGB, 13 BC2_SRGB and 14 BC3_SRGB have the same encoded
  layouts as their corresponding non-sRGB formats.
  IDs 15 R16_UNORM, 16 RG16_UNORM, 17 RGBA16_UNORM and 18
  RGB10A2_UNORM add ordinary linear wide-component views (2, 4, 8
  and 4 bytes per texel). The word-channel views require two-byte
  alignment rather than full-texel alignment; the packed DWORD requires
  four-byte alignment. IDs 19 B5G6R5_UNORM, 20 B5G5R5A1_UNORM and
  21 B4G4R4A4_UNORM add ordinary packed two-byte linear views, with
  two-byte alignment for both offset and pitch. IDs 22 R16_FLOAT,
  23 RG16_FLOAT, 24 RGBA16_FLOAT, 25 R32_FLOAT, 26 RG32_FLOAT,
  27 RGB32_FLOAT and 28 RGBA32_FLOAT add linear IEEE floating-channel
  views, respectively 2, 4, 8, 4, 8, 12 and 16 bytes per texel.
  These require natural channel alignment (2 or 4 bytes), not full
  texel alignment. IDs 29 BC4_SNORM and 30 BC5_SNORM share the eight-
  and sixteen-byte 4x4 block geometry of the unsigned component views.
  IDs 31 R8_SNORM, 32 RG8_SNORM and 33 RGBA8_SNORM add signed byte
  channels (one, two and four bytes respectively, with corresponding
  texel alignment). IDs 34 R16_SNORM, 35 RG16_SNORM and 36 RGBA16_SNORM
  add signed little-endian word channels (two, four and eight bytes,
  all with two-byte alignment). IDs 37 R11G11B10_FLOAT and 38
  R9G9B9E5_SHAREDEXP add two packed unsigned-float DWORD views with
  four-byte alignment. ID 39 A8_UNORM has one alpha byte with
  byte alignment; IDs 40 BGRX8 and 41 BGRX8_SRGB have four stored
  bytes (B,G,R,X) and four-byte alignment. These are local synthetic format IDs,
  not DXGI enum values.
  Other uncompressed colour offsets and pitches
  must be multiples of the texel size;
  D32/S8 offsets and pitches require DWORD alignment (the snapshot
  command uses this alignment). For uncompressed formats, each visible row
  occupies width times the encoded texel size. The complete pitched
  span (including inter-row padding but not trailing padding) or packed
  chain must be readable. Each tap is decoded to RGBA before filtering:
  BGRA exchanges red and blue, R8 supplies zero green and blue and
  opaque alpha, RG8 supplies zero blue and opaque alpha. This works
  with both raster paths, all address modes, fractional levels and
  blend modes. Feedback checks use the actual encoded byte sizes.
  Invalid packets leave format, levels and fractional selection intact;
  an older texture bind restores RGBA8. Render targets and mip generation use packed RGBA8 bytes.
  Explicit sRGB output and mip-generation commands do not introduce
  compressed render targets, compressed mip generation, hardware layouts
  or native surface descriptors.
- A8_UNORM supplies zero RGB and the stored alpha byte; BGRX8
  supplies the three reordered colour bytes and opaque alpha regardless
  of the stored X byte. BGRX8_SRGB applies the existing inverse transfer
  to RGB alone, leaving alpha at 255. These synthetic views follow the
  public [DXGI format descriptions](https://learn.microsoft.com/en-us/windows/win32/api/dxgiformat/ne-dxgiformat-dxgi_format)
  (B8G8R8X8_UNORM and its sRGB variant). All stored bytes, including X,
  must be readable and count toward pitched, mip, array and feedback spans.
  Swizzle, filtering, alpha tests and blending use the decoded channels;
  the underlying bytes are not changed. No new render-target format.
- The wide linear views decode little-endian R, RG or RGBA words,
  or a single little-endian 10:10:10:2 DWORD with R in bits 0..9, G in
  10..19, B in 20..29 and A in 30..31, based on the public
  [DXGI format descriptions](https://learn.microsoft.com/en-us/windows/win32/api/dxgiformat/ne-dxgiformat-dxgi_format).
  The IDs above are local synthetic command values, **not DXGI enum
  values**. Each normalized component is projected to the nearest byte
  using integer arithmetic, with 65535, 1023 or 3 as its maximum. Missing
  RGB components are zero and missing alpha is opaque. This projection
  occurs before swizzle, byte-domain filtering, mip selection and
  fragment operations, including explicit multisample draws.
  It is not full-precision hardware sampling, an HDR render target, or
  a resource/container parser. Encoded pitched/mip/array spans and
  feedback checks use the full original texel size; bytes remain unchanged.
- The compact packed words have blue in the least-significant field:
  B5G6R5 uses B bits 0..4, G 5..10 and R 11..15, with opaque alpha;
  B5G5R5A1 uses B 0..4, G 5..9, R 10..14 and A 15;
  B4G4R4A4 uses B 0..3, G 4..7, R 8..11 and A 12..15.
  These ordinary little-endian layouts follow the public
  [DXGI format descriptions](https://learn.microsoft.com/en-us/windows/win32/api/dxgiformat/ne-dxgiformat-dxgi_format)
  and [DDS layout masks](https://learn.microsoft.com/en-us/windows/win32/direct3ddds/dx-graphics-dds-pguide).
  The projected byte is the nearest integer to 255 times the normalized
  field value (maxima 31, 63, 1 or 15); this is distinct from BC endpoint
  bit replication. Alpha participates in swizzle, filtering and fragment
  tests just as for other byte views. Encoded pitched, mip and array spans
  remain two bytes per texel, checked before binding and drawing. The
  sampler reads live bytes; it does not unpack or modify VRAM in place.
- The two packed unsigned-float layouts use little-endian DWORDs
  (R least significant) as described by the public
  [Khronos Data Format specification](https://registry.khronos.org/DataFormat/specs/1.4/dataformat.1.4.html)
  and DXGI format descriptions. R11G11B10 has independent five-bit
  exponents, bias 15, with six fraction bits for R/G and five for B,
  implicit leading one only for normal values. Exponent zero uses
  gradual underflow; exponent 31 denotes positive infinity for a
  zero fraction and NaN otherwise. R9G9B9E5 has consecutive unsigned
  nine-bit significands and one shared five-bit exponent in bits 27..31.
  Every shared exponent is finite; each component equals its stored
  significand times 2^(E-24), without an implicit bit. Decode each
  component exactly, clamp to [0,1] and project to nearest byte with
  upward ties, infinity to 255 and NaNs to zero. Missing alpha is 255.
  This projection precedes swizzle and the existing RGBA8 filters,
  including mip, array and sample-plane draws. It is not a
  precision-preserving HDR sampler, encoder, float render target or
  hardware descriptor.
- The floating-channel layouts follow the component order and
  binary16/binary32 encodings of the public
  [DXGI format descriptions](https://learn.microsoft.com/en-us/windows/win32/api/dxgiformat/ne-dxgiformat-dxgi_format),
  with synthetic local IDs, not DXGI enums. Project each present
  component by clamping to [0, 1] and rounding the exact scaled
  value (255 times the clamped value) to the nearest byte, ties
  upward. Negative values (including negative zero and infinity)
  and all NaNs become zero; positive infinity becomes 255. Missing
  RGB are zero, missing alpha opaque. Decode complete live encoded
  texels before swizzle, filtering, mip selection or fragment tests;
  feedback checks use the original encoded spans. This deterministic
  byte-domain projection is not a full floating-point sampler, HDR
  output, hardware rounding guarantee or floating-point render target.
- BC1 stores an eight-byte little-endian block per 4x4 logical texels:
  two RGB565 endpoints followed by sixteen two-bit selectors, low bits
  first in row-major order. Expand endpoints by repeating the high bits
  to fill eight bits. If the first endpoint is numerically greater, the
  remaining colors use 2:1 and 1:2 integer interpolation (floor per channel)
  with opaque alpha. Otherwise the third color is the floor midpoint and
  the fourth is transparent black, including equal endpoints. This is a
  deterministic byte-palette model informed by the public
  [BC1 format description](https://learn.microsoft.com/en-us/windows/uwp/graphics-concepts/opaque-and-1-bit-alpha-textures),
  not a claim about physical GPU interpolation precision. Each addressed
  logical texel reads its entire compressed block before swizzling, filtering,
  alpha testing or blending. Odd logical dimensions and lower mips use
  ceil(width/4) blocks per row and ceil(height/4) stored rows, at least one
  block for a 1x1 level. Offset and block-row pitch are eight-byte aligned.
  The pitched extent ends at the last encoded block (no trailing padding);
  packed mips advance by their stored block rows. Wrap addresses in logical
  texels, not padding texels. Feedback checks use the complete encoded span
  of each selected level. No DDS/container parser, BC1 encoder or real
  hardware texture descriptor is provided.
- BC2 and BC3 place an eight-byte alpha block before the eight-byte
  RGB565 color block. Both always use the four-color RGB palette even
  when the endpoints are equal or in ascending order; alpha is independent
  and RGB is not premultiplied. BC2 stores sixteen explicit four-bit alpha
  entries, expanded by multiplication by 17. BC3 stores two eight-bit
  endpoints followed by sixteen three-bit selectors, low bits first in
  row-major order. If alpha0 > alpha1, derive six intermediate alpha
  values in sevenths; otherwise derive four in fifths and reserve the last
  two selectors for 0 and 255 (including equal endpoints). Alpha
  interpolation rounds to the nearest byte, independently of the RGB
  floor palette. These are deterministic straight-alpha views following
  the public [BC2/BC3 format description](https://learn.microsoft.com/en-us/windows/uwp/graphics-concepts/textures-with-alpha-channels).
  They use the same logical block addressing, exact encoded spans and
  packed mip rules as BC1, with sixteen-byte aligned offsets and pitches.
  All decoded components reach the shared sampler and fragment tests;
  there is no hardware descriptor, encoder, premultiplied variant or
  claim about physical sampler precision.
- BC4_UNORM uses the same eight-byte endpoint and selector layout as the
  BC3 alpha block for red. BC5_UNORM places a second independent block
  for green immediately after red. Each component chooses its own
  interpolation mode based on the endpoint order and rounds to the
  nearest byte as above. See the public
  [BC4/BC5 format description](https://learn.microsoft.com/en-us/windows/win32/direct3d10/d3d10-graphics-programming-guide-resources-block-compression).
  The decoded tap is (R,0,0,255) or (R,G,0,255); there is no normal-map
  reconstruction or reinterpretation of signed data. Both accept the
  same odd logical dimensions and packed mip chains, using offset and
  pitch alignment of eight or sixteen bytes respectively. Each tap
  consumes the entire encoded block, including both BC5 components
  before swizzling. No sRGB, hardware descriptor or actual GPU
  interpolation precision is implied.
- BC4_SNORM and BC5_SNORM read signed two's-complement byte endpoints,
  with -128 and -127 both representing -1 and +127 representing +1.
  Each component independently chooses the seven-step or five-step
  interpolation mode using the stored signed endpoint order; the
  five-step mode adds explicit -1 and +1 entries. This intentionally
  resolves the otherwise implementation-dependent -127/-128 ordering
  by comparing raw signed bytes. See the [Khronos Data Format
  Specification, section 19.2](https://registry.khronos.org/DataFormat/specs/1.4/dataformat.1.4.inline.html)
  and the public [BC4/BC5 format description](https://learn.microsoft.com/en-us/windows/win32/direct3d10/d3d10-graphics-programming-guide-resources-block-compression).
  Interpolate exact rational normalized values, including negative
  endpoints, then project to the ordinary linear byte domain: clamp
  values at or below zero to zero, round positive values times 255 to
  the nearest byte (half upward). Thus signed values are not preserved
  by this synthetic sampler. Missing components and opaque alpha,
  encoded pitches, odd edges, full checked block spans, feedback,
  live bytes, packed mips and arrays follow the UNORM component views.
  Swizzle and filtering still operate on projected RGBA8 taps. No
  signed render target, normal-map reconstruction, encoder, hardware
  sampler precision or native descriptor is implied.
- The six uncompressed SNORM views use the
  [DXGI channel layouts](https://learn.microsoft.com/en-us/windows/win32/api/dxgiformat/ne-dxgiformat-dxgi_format)
  and [signed normalization rule](https://learn.microsoft.com/en-us/windows/win32/direct3d10/d3d10-graphics-programming-guide-resources-data-conversion):
  interpret each stored byte or word as two's complement, divide by
  127 or 32767 respectively, and clamp to [-1,1]. In the synthetic
  unsigned RGBA8 sampler, project nonpositive values to zero, and
  round the positive normalized value times 255 to the nearest byte.
  Compute this projection exactly with integer arithmetic; both negative
  endpoints map to zero, maximum positive maps to 255. Unstored green
  and blue are zero and absent alpha is 255; signed stored alpha follows
  the same rule as RGB. Full live encoded rows and packed array/mip
  spans, feedback, swizzle, filtering, alpha tests and ordinary or
  explicit per-sample rasterization use the existing paths. This is
  a byte-domain projection before filtering, not interpolation in a
  signed domain, signed render targets, normal-map reconstruction,
  encoding, hardware descriptors or native precision.
- The five sRGB variants first decode each tap using its ordinary byte
  or block palette. Each decoded R/G/B byte c is normalized by 255,
  then converted using the inverse [sRGB transfer function](https://www.w3.org/Graphics/Color/srgb):
  divide the normalized component by 12.92 up to 0.04045, otherwise
  raise (c/255 + 0.055)/1.055 to the power 2.4. Quantize the resulting
  linear channel to the nearest byte (half rounds upward) before swizzle,
  bilinear/trilinear interpolation, vertex modulation and fragment
  tests. The 256-value lookup table uses exact integer comparisons
  against half-byte thresholds, rather than host floating point. Alpha
  is unchanged; the synthetic border is already a linear RGBA value.
  Thus, blending black and white taps equally with the existing bilinear
  floor produces linear byte 127, not an sRGB midtone decoded afterwards.
  Pitch, mip and array layouts, full encoded-span checks, live contents
  and feedback rules remain identical to the base formats. This is a
  quantized synthetic linear-byte sampler: it does not model hardware
  BC decode or filter precision, encode framebuffer output to sRGB,
  generate gamma-correct mips, or support an sRGB display pipeline.
- A D32/S8 texture reads the full eight-byte little-endian record and uses
  its first DWORD as an unsigned normalized depth; the stencil DWORD
  is ignored. The default unfiltered tap quantizes depth to the nearest
  grayscale byte (RGB equal, alpha 255). `SET_DEPTH_TEXTURE_COMPARE`
  accepts enable 0 or 1, the existing depth comparison codes 0..7, and
  unsigned DWORD reference and border depth. When enabled it compares
  the reference to the raw stored depth at **each** tap, producing RGB
  255 on success or 0 on failure and alpha 255; no quantization occurs
  before the comparison. The border-depth value supplies out-of-range
  taps, separate from the colour border. The existing component swizzle
  follows this operation, then nearest or bilinear filtering and
  fractional mip blending; linear comparison sampling thus averages
  comparisons rather than comparing an averaged depth. The comparison
  state persists across binds, but draws with comparison enabled require
  a D32/S8 view; disable it for ordinary colour draws. It is independent
  of the destination's depth/stencil tests. Snapshots can be rebound
  directly and remain unchanged by subsequent attachment writes.
  The depth/stencil sampling view is synthetic, not a hardware texture
  descriptor or a hardware shadow sampler; there is no automatic depth
  mip generation or direct sampling of an attached plane.
- `SET_TEXTURE_SWIZZLE(red, green, blue, alpha)` selects one of six
  inputs for each output component: 0 red, 1 green, 2 blue, 3 alpha
  from the decoded format, 4 zero or 5 one (255 in unorm8). The default
  mapping (0,1,2,3) leaves older draws unchanged; repeated components
  can expose a single channel as greyscale or use a channel as alpha.
  This is persistent sampling state, independent of binds, mip level,
  fractional LOD, wrap and filtering. A bad selector rejects the whole
  command without changing the mapping. Each encoded texel is read
  and decoded before the swizzle, then filtered normally; the remapped
  alpha controls discard, depth/stencil writes and blending. Constant
  mappings do not relax source or feedback checks. Mip generation,
  surface copies and the native RGBA target bytes are unchanged.
  The command is synthetic, not a hardware texture descriptor.
- `SET_TEXTURE_ARRAY(offset, width, height, levels, format, layer count)`
  binds 1 to 16 identically shaped packed mip chains. Storage is
  layer-major: every encoded level of layer zero precedes every level
  of layer one, and so on, without gaps. The stride of a layer is the
  complete encoded byte size of one chain, including whole blocks for
  compressed levels. All supported texture formats are accepted;
  the entire array must be in readable VRAM before the binding changes.
  The bind starts at layer zero, integer level zero. `SET_TEXTURE_LAYER`
  selects an explicit zero-based layer, retains the selected integer
  mip and fractional weight, and never interpolates between layers.
  Regular draws use the current layer in both quad and textured geometry paths;
  feedback checks cover only that layer's selected level or pair.
  Texture bytes remain live. The single-level and older mip-chain binds
  replace the array with a one-layer binding and clear the LOD fraction.
  Invalid array binds and layer selections retain every prior field.
  This is a synthetic resource view; there is no per-vertex or shader
  layer addressing, cubemap sampling or hardware texture descriptor.
- `SET_TEXTURE_LOD(lod)` selects an explicit fractional level with eight
  fractional bits, from 0 through (levels - 1) * 256 inclusive. The
  integer part is the first level; a nonzero fraction samples the next
  coarser level as well. Nearest or bilinear filtering applies independently
  per level (bilinear plus fractional LOD gives trilinear sampling). The
  four filtered RGBA bytes are blended with weights 256-fraction and
  fraction, divided by 256 and rounded nearest, half up. Alpha discard,
  framebuffer blending and colour masks apply to that combined sample.
  Quads independently map their original unclipped pixel centres into each
  level. Triangles keep the existing UV convention in the first level's
  texel-centre units; to map into the coarser level, each fixed-point
  coordinate c becomes floor((c + 128) * coarser_size / first_size) - 128.
  This preserves normalized placement even for odd dimensions and negative
  coordinates. Wrap is resolved within each level. Either sampled span
  overlapping the active colour target rejects a draw before rasterizing;
  a zero fraction reads only the selected integer level. Invalid LODs
  leave the current binding and fraction unchanged. Rebinding or
  SET_TEXTURE_LEVEL clears the fraction; mip generation preserves it.
  No automatic derivatives, anisotropy or RDNA hardware texture
  descriptors are implemented.
- `GENERATE_TEXTURE_MIPS(offset, width, height, levels)` uses the RGBA8
  packed layout with at least two levels. Each lower level is produced
  from the previous one with an exact area-weighted box filter, including
  fractional coverage where a destination boundary cuts a source texel,
  without dropping edge texels at odd sizes.
  All four RGBA bytes are averaged independently with nearest rounding
  (half up); no gamma or premultiplied-alpha conversion is implied.
  There is no padding, and the complete readable chain must fit outside
  both the display and the currently bound colour target. The lower span
  must be writable: the command stages all of it before a single write
  and never rewrites level zero. It does not bind or select levels, nor
  consult the active filter, blend, wrap or colour mask.
  `GENERATE_TEXTURE_MIPS_SRGB` (82) has exactly the same packet shape,
  layout, span checks and one-write publication. It decodes the previous
  level's RGB bytes to linear UNORM16 using the standard sRGB transfer
  curve, integrates the same rational areas, rounds each linear mean
  half up, then encodes it to the nearest sRGB byte. Alpha is averaged
  as raw bytes, with no premultiplication or alpha weighting. Every
  level consumes the previous level's newly encoded bytes; this is
  intentionally quantized, not a single direct integral from level zero.
  The explicit selection is independent of texture binding, output
  transfer and all other draw state. It supports the packed byte
  layout only (including identical treatment of the three colour
  channels in BGRA order), not compressed, pitched or native surfaces.
- `SET_WRAP(0)` clamps sampling to the texel at the edge and `SET_WRAP(1)`
  repeats the texture, addressing every fetched texel modulo its size, so
  bilinear samples blend across the seam. Clamping is the default and applies
  to both quads and triangles. The legacy command sets both axes at once.
  `SET_WRAP_AXES(u_mode, v_mode)` independently selects clamp (0), repeat
  (1), [mirrored repeat (2)](https://learn.microsoft.com/en-us/windows/win32/api/d3d11/ne-d3d11-d3d11_texture_address_mode)
  or border (3) on each axis. These are synthetic command values, not
  Direct3D enums.
  For an axis of length n, the mirrored integer indices follow
  0, 1, ..., n-1, n-1, ..., 1, 0 and repeat with period 2n, including
  negative indices. Each fetched tap is separately addressed within its
  mip level, so bilinear filtering duplicates the edge at a reflection
  seam rather than blending across to the opposite edge. The state applies
  to nearest, bilinear and explicit fractional LOD in quads and triangles.
  Invalid modes leave both axes unchanged; binding or selecting a texture
  level retains them. Border mode substitutes the current border colour
  when either border-addressed axis is outside the level. It does not read
  or alias an out-of-range texel. `SET_BORDER_COLOR(rgba)` sets the packed
  little-endian RGBA8 colour (default transparent black); the other wrap
  modes ignore it. The colour is already decoded, independent of the
  texture's storage format, and is swizzled like a decoded texel before
  filtering. Each bilinear tap and each mip independently chooses texel
  or border, so edges can blend smoothly into the border. Rebinding and
  level changes retain the colour, as does the legacy SET_WRAP command.
  A valid nonoverlapping texture is still required even if every tap
  would use the border. Existing alpha discard, depth, stencil and
  blending rules apply to the filtered result.
- `SET_ALPHA_STATE(compare, reference)` selects a fixed alpha test for
  both textured paths. The comparison codes are 0 never, 1 less,
  2 equal, 3 less-or-equal, 4 greater, 5 not-equal, 6 greater-or-equal,
  7 always, comparing the final filtered alpha byte to the reference
  byte (0 through 255). The initial state (4, 0) exactly preserves the
  earlier nonzero-alpha rule. Explicit comparisons can keep a zero-alpha
  sample; it then participates in the selected blend equation and, for
  triangles, depth/stencil processing. Rejected samples cause no colour,
  depth or stencil writes, including stencil fail/depth-fail operations.
  The test follows format expansion, swizzle, within-level filtering and
  fractional-mip interpolation, before any fragment writes or blending.
  Like other sampling state it persists across binds, render targets and
  level changes. Invalid values leave both settings unchanged. Solid
  draws, clears and copies are unaffected; this is a synthetic fixed
  predicate, not a programmable fragment shader or hardware encoding.
- `SET_BLEND(mode)` selects one of four fixed equations for textured
  quads and triangles. Let S and D be corresponding source and destination
  bytes and a the source alpha divided by 255:
  - 0 (copy, default): copy the source RGBA.
  - 1 (legacy straight alpha-over): RGB = S*a + D*(1-a); alpha = 255.
  - 2 (additive): RGB = S*a + D; alpha = source alpha + destination alpha.
  - 3 (premultiplied alpha-over): RGB = S + D*(1-a); alpha = source
    alpha + destination alpha*(1-a). The guest supplies premultiplied RGB.
  Round each result to the nearest byte and saturate to 255. By default
  zero-alpha samples are discarded even if their RGB is nonzero; an
  explicit alpha test may admit them. Filtering (including mip
  interpolation) and the alpha test happen before blending; colour masks
  apply afterwards.
  Unsupported modes leave the previous state unchanged.
- `SET_BLEND_EQUATION(rgb op, rgb source, rgb dest, alpha op,
  alpha source, alpha dest)` instead selects independent equations
  for RGB and alpha. Operations are 0 add, 1 source minus destination,
  2 destination minus source, 3 component minimum, 4 component maximum.
  Each equation takes two factor selectors: 0 zero, 1 one, 2 source
  component, 3 inverse source component, 4 destination component,
  5 inverse destination component, 6 source alpha, 7 inverse source
  alpha, 8 destination alpha, 9 inverse destination alpha,
  10 constant component, 11 inverse constant component, 12 constant
  alpha, 13 inverse constant alpha. Component factors use the
  current component (including alpha for the alpha equation);
  inverse factors are 255 minus the byte. Divide factor
  bytes by 255, multiply the corresponding source/destination values,
  combine the signed terms, then round the sum once to the nearest
  integer and clamp to 0..255. Minimum and maximum ignore factors
  and select the unscaled corresponding byte. Invalid op/factor
  selectors reject the entire command without changing state.
  A valid legacy SET_BLEND restores its fixed equation and clears
  custom state; mode 4 is still invalid for SET_BLEND. Custom state
  persists across rebinds. Filtering, alpha discard, and applicable
  depth/stencil tests still precede blending; the colour mask applies
  after it. Solid draws, clears and copies retain their previous
  semantics. These are synthetic byte equations, not hardware blend
  registers; there is no automatic conversion to premultiplied colour.
  The optional output transfer below wraps these existing equations.
- `SET_BLEND_CONSTANT(rgba)` stores a single packed little-endian RGBA8
  value, initially all 255. This independent dynamic state is retained
  across fixed/custom/logic equation selections and texture/target
  rebinds; setting it neither enables blending nor changes the equation.
  Custom factors 10–13 choose the stored component, its inverse,
  the stored alpha for every channel, or its inverse respectively.
  The same shared fragment path applies these factors to textured
  and depth-tested shaded primitives and each explicit multisample
  destination independently. MIN/MAX ignore all factors as before.
  Raw solid draws, clears, copies and resolves ignore this state.
  Invalid values leave the state intact; a truncated command is not
  consumed. The public blend-factor model follows
  [Vulkan's factor definitions](https://registry.khronos.org/VulkanSC/specs/1.0-extensions/man/html/VkBlendFactor.html)
  with the all-one default described by
  [D3D12 OMSetBlendFactor](https://learn.microsoft.com/en-us/windows/desktop/api/d3d12/nf-d3d12-id3d12graphicscommandlist-omsetblendfactor).
  The command and byte arithmetic are synthetic, not a graphics API or
  physical hardware register.
- `SET_COLOR_TRANSFER(mode)` selects 0 (default linear/raw bytes) or
  1 (sRGB output) for the shared textured and depth-tested shaded
  fragment path, including every explicit multisample destination.
  The state is independent of texture format and target binding and
  does not alter existing memory. In mode 1, incoming fragment colour
  is already linear RGBA8; stored destination RGB is decoded through
  the inverse sRGB table (quantized to linear bytes), the existing
  fixed or custom blend equation runs in that linear byte space, and
  the resulting RGB is encoded to sRGB bytes. COPY encodes the source
  RGB directly, without reading the destination. Alpha never enters
  either transfer curve, and alpha/discard, sample coverage and
  depth/stencil tests still precede the merger. The channel write mask
  preserves untouched encoded destination bytes after conversion.
  The forward curve uses exact integer half-byte threshold comparisons
  for the standard [sRGB curve](https://www.w3.org/Graphics/Color/srgb),
  following [D3D's linear-space blending principle](https://learn.microsoft.com/en-us/windows/desktop/direct3d11/d3d10-graphics-programming-guide-output-merger-stage).
  This is a deliberately quantized synthetic path, not physical
  floating-point blend precision or a native attachment format.
  Raw solid and legacy Gouraud draws, clears, colour copies, byte
  resolves and presentation remain byte operations; no implicit
  retagging or gamma-aware resolve is performed; command 80 explicitly
  selects the separate sRGB resolve. sRGB output and
  bitwise logic combination are intentionally unsupported together:
  either setter rejects an incompatible selection without changing
  state. Select linear output before enabling logic, or a fixed/custom
  equation before enabling sRGB. Invalid or truncated commands do
  not publish new transfer state.
- `SET_LOGIC_OP(table)` selects bitwise colour combination instead
  of fixed or custom blending in the textured quad and shared
  depth-tested indexed RGBA/textured fragment paths. The table
  is a four-bit integer: for each source bit `s` and destination bit
  `d`, the result is bit `2*s+d` of the table. Thus 0 clears,
  6 XORs, 8 ANDs, 10 preserves the destination, 12 copies the source,
  14 ORs and 15 sets every bit; all sixteen tables are supported
  over the complete RGBA8 word. Invalid selectors leave state
  unchanged. A valid fixed or custom blend selection exits logic
  mode; logic selection clears the custom equation. State persists
  across target and texture rebinds. Filtering, alpha discard and
  any applicable depth/stencil tests precede logic; the colour write
  mask applies afterwards. The legacy unshaded solid operations,
  raw Gouraud draws, clears and copies retain their previous
  semantics. This is a synthetic truth table, not a hardware ROP
  encoding or a change to the GPU command stream.
- Indexed draws read vertex and index buffers from video memory using offsets
  from `VRAM_BASE` (so one command word carries each address). Vertices are
  pairs of little-endian int32. `SET_INDEX_FORMAT(bytes)` selects unsigned
  little-endian indices of either two or four bytes (default four).
  `SET_PRIMITIVE_TOPOLOGY(mode, restart)` sets topology 0 for triangle lists
  (default), 1 for triangle strips, 2 for point lists, 3 for line lists,
  4 for line strips or 5 for triangle fans. Restart must be 0 or 1
  and is valid only for the three connected modes (1, 4 and 5).
  With restart enabled, the all-ones index (0xffff or 0xffffffff by
  width) ends the current group, discarding incomplete prefixes.
  Triangle strips reverse the first two vertices of every odd-numbered
  triangle, including advancement on degenerates, so culling sees
  consistent winding. A fan retains its first vertex as the anchor
  and emits (anchor, previous, next) without parity swapping.
  A line strip emits (previous, next), with the same inclusive
  endpoints as independent lines: shared endpoints are rasterized
  twice and fragment state observes both invocations. Each cut
  restarts the anchor, adjacency and strip parity, even for empty
  groups. Triangle groups shorter than three indices and line strips
  shorter than two emit nothing. Triangle lists require a count
  divisible by three, line lists require pairs,
  and point lists consume one index per point. All draws require a positive count
  of at most 4096. `SET_BASE_VERTEX(offset)` interprets one command word
  as a signed 32-bit offset (initially zero) and adds it to each unsigned
  **non-restart** index in mathematical integers, without DWORD wrapping.
  The raw restart marker is recognized before addition. Every effective
  index must be in [0, 4095], even in an incomplete segment.
  Both byte spans must fit and be readable inside VRAM; unaligned offsets
  are permitted in the synthetic model. The entire index span and vertex
  prefix through the highest effective index are snapshotted and validated
  before drawing any primitives. Rejected state commands preserve the
  previous state, which persists across draws, binds and render targets.
  Solid, textured, both shaded and both instanced indexed paths use the
  same rebasing and assembler. Consecutive nonindexed draws ignore base vertex.
  The command values are synthetic, not a hardware input-assembly API.
- CLEAR covers the whole target, as a D3D clear does; every other draw clips to
  the framebuffer intersected with the viewport and with the scissor rectangle
  set by `SET_SCISSOR`, and a viewport or scissor that lands entirely outside
  the target draws nothing. Triangles are rasterised with integer edge
  functions sampled at pixel centres, so coverage is exact and deterministic:
  the [top-left rule](https://learn.microsoft.com/en-us/windows/win32/direct3d11/d3d10-graphics-programming-guide-rasterizer-stage-rules)
  assigns a pixel centre on a shared edge to exactly one of two adjacent
  triangles. Winding does not change coverage when culling is off, and
  degenerate triangles draw nothing.
- Indexed points emit one pixel at the signed integer coordinate. Lines
  emit one sample per integer major-axis coordinate between both
  endpoints inclusive, choosing the nearest minor coordinate with ties
  toward positive infinity. The major axis is x when absolute deltas
  are equal. Clip the major iteration to the viewport/scissor/framebuffer
  first, then test the minor coordinate; at most 64 candidate samples
  are visited even for full signed-DWORD endpoints. Interpolation retains
  its original unclipped weights. Coincident endpoints emit the first
  vertex once; separate primitives may share a pixel and execute in
  index order. Points and lines ignore face culling. Solid ones use only
  the colour mask like solid triangles, while textured ones use the
  full existing fragment state. There is no line width, antialiasing,
  subpixel point size, line strip or claim of hardware raster rules.
- `SET_CULL(mode)` selects no culling (`0`), back-face culling (`1`) or
  front-face culling (`2`). A positive signed area is front facing in this
  y-down framebuffer, so the mode discards the opposite winding for solid,
  shaded and depth-tested triangles; an unknown mode rejects the buffer.
- The two indirect indexed draw packets fetch a single 20-byte
  [draw argument record](https://learn.microsoft.com/en-us/windows/win32/api/d3d11/ns-d3d11-d3d11_draw_indexed_instanced_indirect_args)
  from a checked, four-byte-aligned VRAM offset when the packet executes.
  Its little-endian fields are index count per instance, instance
  count, first index, signed base vertex, and first instance (`<IIIiI`).
  First index selects the packed 16/32-bit index range, and first
  instance selects the 8-byte translation or 12-byte layered instance
  range, using nonwrapping arithmetic. The record's signed base
  overrides the bound base vertex only for this batch; the previous
  binding is restored even on failure. Restart cuts are recognized
  before rebasing, as in the direct draw.
  Command 84 mode 0 selects solid instanced geometry (with its explicit
  RGBA word), 1 affine RGBA/depth, 2 textured, 3 modulated textured,
  4 layered textured and 5 layered modulated textured. Command 85
  accepts modes 1, 4 and 5 for explicit multisample triangles, retaining
  the corresponding direct path's valid topology, vertex alignment,
  attachment ranges and non-overlap rules. Each count is independently
  limited to the direct budget (4096 indices, or 256 with samples;
  64 instances), and their product cannot exceed the index budget.
  A zero count is a successful no-draw after packet, base-offset and
  record checks, with no geometry, texture, instance or attachment
  memory access. Nonzero draws use the checked direct paths: only
  the selected index and instance ranges are read, the vertex prefix
  and all translations are validated, and staged fragment behavior
  is unchanged. The argument bytes are snapshotted before any draw,
  including when they alias an output. A preceding synthetic shader
  may produce the arguments; there is no native indirect buffer
  descriptor, count-buffer execution, command-list generation or
  asynchronous GPU scheduling.
- `SET_FILL_MODE(mode)` (83) selects the original filled triangles (0,
  default) or a synthetic wireframe outline (1). Cull and reject
  degenerate triangles before constructing the outline. Each of the
  three inclusive edges follows the existing sampled line rule: integer
  vertices are pixel centres, each visible major-axis pixel selects the
  nearest minor-axis grid sample (ties toward the greater coordinate),
  and interpolation clamps to the original endpoints. Ordinary draws
  use centre samples; explicit sample planes use their selected
  eighth-pixel positions. Normalize to positive winding and start
  at the lexicographically smallest (x,y) vertex; the first covering
  edge owns a sample, so even overlapping rounded edges and corners
  run fragment tests and writes at most once per triangle per sample.
  The exact edge weights feed the ordinary triangle path, retaining
  affine and perspective-correct attributes, original face stencil,
  transformed depth and triangle slope bias, and all existing alpha,
  sample coverage, blending and mask rules. This applies to every
  triangle geometry route, not point/line topologies, quads, clears,
  copies or resolves. State persists independently of target/texture
  binding, cull and topology; invalid modes preserve the state.
  This is a bounded screen-space outline, not native hardware
  wireframe, clipping-generated edges, or a hardware line rule.
- `DRAW_TRIANGLE_Z` interpolates unsigned 32-bit depth with the same integer
  barycentric numerators as the shaded triangles and rounds once. By default,
  a fragment passes if its depth is strictly smaller than the stored depth;
  a passing fragment stores both colour and depth.
- `SET_DEPTH_STATE(comparison, write)` applies to solid depth-tested and
  indexed textured primitives. Comparison codes `0` through `7` are never, less,
  equal, less-or-equal, greater, not-equal, greater-or-equal and always.
  The incoming depth is the left operand. Write `0` retains the stored depth
  even on a passing fragment; write `1` stores the new depth. Other values
  reject the command without changing depth state. The default is `(1, 1)`.
- `PROJECT_VERTICES` converts an explicit authored vertex stream to the
  existing screen-space layouts before a later draw. The input and output
  have the same record width: 8 (XY), 16 (XY/D32/RGBA8), 24 (textured),
  or 28 (textured and tinted) bytes. The two signed input position words
  use 1/256 units; the textured layouts supply their existing positive
  unsigned W word in the same units, while the other two imply W=256.
  The command writes integer screen coordinates by applying the
  [viewport scaling](https://learn.microsoft.com/en-us/windows/win32/direct3d11/d3d10-graphics-programming-guide-rasterizer-stage-getting-started)
  to the exact ratios X/W and Y/W, flipping Y. Per axis this is one
  rational evaluation, rounded to the closest integer (ties toward
  positive infinity): x + (W+X) * width/(2W) and y + (W-Y) * height/(2W).
  The packet origin is a signed DWORD; width and height are positive
  signed-DWORD magnitudes. The viewport endpoint and every resulting
  position must fit a signed DWORD. Off-viewport vertices are not
  clamped. The depth is already normalized D32 and is copied unchanged,
  along with UV, W and colour fields. Count is 1..4096; complete
  DWORD-aligned source and destination spans must be in VRAM beyond
  the display surface, readable/writable respectively. Snapshot the
  full source and stage all projected vertices before a single write
  (in-place or partially overlapping buffers are permitted). A zero W,
  overflow or invalid span leaves the output unchanged, including on
  a ring retry. This command neither reads nor changes current viewport,
  scissor, attachment, texture or fragment state; draw-time clipping
  and depth range remain separate. It is an initial synthetic XY/W
  transformation, not general homogeneous clipping, vertex shaders,
  subpixel vertex coordinates or a physical graphics pipeline.
- `CLIP_PROJECT_TRIANGLES` prepares an explicit solid triangle list
  with packed 12-byte `<iiI` signed X/Y and positive unsigned W records
  in 1/256 units. It clips each triangle in input order to the four
  inclusive homogeneous lateral planes (-W <= X <= W and -W <= Y <= W)
  with exact rational intersections. The surviving polygon is then
  viewport-mapped as above (Y reversal and a single half-up rounding)
  and emitted as a consecutive fan of existing 8-byte integer screen XY
  records, at most 5 triangles per source triangle. Exact zero-area
  polygons and quantized zero-area or winding-reversed fan triangles
  are omitted. This is separate from the viewport/scissor state; there
  is no Z, nonpositive-W clipping, varying attribute interpolation or
  native graphics pipeline. Input and output capacity are each a
  positive multiple of three vertices, at most 4096. All three offsets
  are DWORD-aligned, beyond the display, and their full input,
  advertised output capacity and 4-byte count spans must be accessible
  (read for input, write for outputs). The count slot cannot overlap
  the advertised output span; input can alias either output because it
  is snapshotted. A zero W or insufficient capacity anywhere fails
  without changing either output. A fully clipped list succeeds with
  zero count, leaves the vertex buffer untouched, and all unused output
  bytes are preserved. No other GPU state is changed.

- `CLIP_PROJECT_DEPTH_TRIANGLES` extends the explicit preparation stage
  with signed XYZ and positive unsigned W in packed 16-byte `<iiiI`
  records, all in the same fixed-point units. The four lateral planes
  are followed by the two inclusive depth planes (0 <= Z <= W) as in
  the public [D3D rasterizer clip volume](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_rasterizer_desc).
  Each generated clip-space vertex retains its exact rational Z and W;
  depth is quantized once after division, as Z/W scaled to unsigned D32
  with half-up rounding. Output is the existing 16-byte `<iiII` XY,
  normalized D32 and packed RGBA layout, using one constant color word
  for the whole packet. Up to seven triangles can survive per input
  triangle. If adjacent vertices round to identical screen XY, the first
  vertex and its normalized depth are retained, and collapsed/reversed
  integer triangles are omitted as before. Depth-range mapping, depth
  bias and fragment comparison still occur at draw time, not during
  this preparation. The same count, alignment, capacity, snapshot and
  commit-on-success rules apply, with the respective 16-byte strides.
  This is an explicit six-plane, positive-W subset (not clipping W<=0,
  varying color/texture interpolation, subpixel geometry or a native
  graphics pipeline). The earlier XY-only packet is unchanged.

- `CLIP_PROJECT_COLOR_TRIANGLES` uses packed 20-byte `<iiiII`
  XYZ/W/RGBA8 input records with the same six inclusive planes and
  strictly positive unsigned W. It adds explicitly **screen-affine**
  (noperspective) vertex color to the same integer XY/D32/RGBA output.
  Each color component C is carried as the exact rational quantity
  C·W through homogeneous intersections. At a crossing with parameter t,
  interpolating this quantity and dividing by the new W gives the
  affine interpolation at the divided point, not the homogeneous
  parameter applied directly to C. Each component is rounded half-up
  to a byte only when emitting the screen record; depth and integer
  XY use the previous projection rules. The subsequent ordinary
  affine rasterizer interpolates those byte vertices, so quantization
  at geometry output is intentionally visible. Adjacent projected XY
  collapse retains the first full attribute record, and zero-area
  or reversed integer fan fragments are omitted. Source size uses
  20-byte records, destination capacity 16-byte records, and the same
  separate checked count, complete span, alias snapshot and all-or-nothing
  publication as packets 99 and 101. Neither packet is changed.
  This adds a bounded varying attribute preparation stage, not
  perspective-correct color/texture interpolation, vertex shaders,
  subpixel geometry or hardware rasterization.

- `CLIP_PROJECT_TEXTURE_TRIANGLES` takes 24-byte `<iiiIii`
  XYZ/W/UV records (signed XYZ and 1/256-texel UV, unsigned positive W).
  Same six planes and exact rational intersection order as packet 101.
  Unlike the screen-affine color of packet 102, UV is interpolated
  linearly in homogeneous edge space; after division this agrees with
  perspective interpolation of U/W, V/W and 1/W in the original divided
  triangle. The output uses the existing 24-byte `<iiIiiI` XY/D32/UV/W
  record, with signed UV rounded half toward positive infinity once
  after clipping. XY and depth use their existing quantization.
  For each surviving integer fan triangle, the three exact positive
  rational W values are scaled by a common denominator then divided
  by their integer gcd. Only their ratios matter for the draw shader:
  this minimal positive integer triple preserves them exactly.
  If a reduced weight is greater than 0xffffffff, the whole packet
  fails before publishing either vertices or count, rather than
  approximating perspective. Dropped or fully clipped triangles do
  not need representable weights. Each fan triangle can have its own
  common scale; this is not the original absolute W value and must
  not be interpreted as a replacement clip-space position. The
  previously declared complete-span, input-snapshot, count disjointness,
  capacity, zero-W and unused-byte rules apply with 24-byte strides.
  No texture access or raster state changes occur until a later
  draw. This is a bounded perspective-UV preparation stage with
  explicit integer output quantization, not textured tint clipping,
  nonpositive-W clipping or a hardware vertex pipeline.

- `CLIP_PROJECT_TINTED_TRIANGLES` composes the perspective-texture
  preparation with four perspective-correct RGBA channels. Packed
  `<iiiIiiI` source records contain signed XYZ, positive unsigned W,
  signed UV and packed RGBA8. The 28-byte `<iiIiiII` destination
  is the existing textured-modulated screen vertex. At an exact
  homogeneous intersection each RGBA channel is interpolated directly,
  alongside UV; this differs from the C·W encoding of screen-affine
  color (packet 102). The channels are rounded half-up to bytes once
  at output. All varying attributes then use the same normalized
  positive W ratios in textured fragment interpolation. As in packet
  103, an unrepresentable weight triple fails the whole packet without
  publishing vertices or count; W is a relative weight, not an absolute
  homogeneous coordinate. Existing projection, quantization, count,
  overlap, capacity and state-isolation rules apply with 28-byte strides.
  No texture access or sampling occurs until draw time; this adds no
  native vertex shader, nonpositive-W clipping or new hardware state.

- `CLIP_PROJECT_GUARDED_TRIANGLES` accepts four **signed** 32-bit
  homogeneous coordinates in packed `<iiii` records. The packet supplies
  a strictly positive minimum W in the same fixed-point units
  (1 through 0x7fffffff), and one packed RGBA8 color. Before the
  usual four lateral and two depth planes, it clips against the explicit
  inclusive halfspace W >= minimum W. All seven intersections use exact
  rational arithmetic. Zero/negative input W is permitted: geometry
  behind the guard may be discarded, and no division is attempted
  before every surviving point has strictly positive W. The threshold
  is an explicit synthetic guard, not a hardware near-plane register
  or a projection of the singular W=0 plane. Output uses the same
  integer XY/D32/constant RGBA layout as packet 101, with up to eight
  fan triangles per source triangle before integer collapse. Fully
  clipped or projected-degenerate geometry succeeds with count zero,
  including when all input W is nonpositive. Invalid threshold/record
  spans, insufficient capacity or overlapping count and vertex outputs
  reject the packet before publication. Source/output strides are
  16 bytes; input may overlap either output. No change to prior unsigned
  positive-W packets or draw state. This packet emits flat-colored
  geometry only.

- `CLIP_PROJECT_GUARDED_TEXTURE_TRIANGLES` composes that seven-plane
  guard with perspective UV preparation. Its 24-byte `<iiiiii` records
  carry signed XYZ/W/UV, allowing zero or negative input W; the
  threshold is strictly positive in the same fixed-point units
  (1 through 0x7fffffff). Both UV components follow the same exact
  homogeneous edge parameters through all seven planes, including
  the guard, and no division occurs until each surviving W is positive.
  The output uses packet 103's existing `<iiIiiI` layout: XY/D32,
  signed UV quantized once and exact relative W per surviving fan
  triangle, reduced to positive DWORD ratios. An unrepresentable
  ratio or insufficient complete destination capacity rejects the
  whole packet without publishing the count or any vertex bytes.
  Up to eight fan triangles can survive per source triangle before
  integer collapse; an empty result publishes zero vertices. The
  same input snapshot, disjoint count, full-span and state-isolation
  requirements apply. Guarded clipping changes no texture, attachment
  or raster state, and subsequent draws consume the existing screen
  records. Packet 103 still requires strictly positive unsigned input W;
  this packet provides no tint or native hardware clipping.

- `CLIP_PROJECT_GUARDED_TINTED_TRIANGLES` extends the guarded
  textured path with perspective RGBA attributes. The 28-byte
  `<iiiiiiI` source record carries signed XYZ/W/UV and packed RGBA8;
  the same explicit positive threshold and six homogeneous planes
  apply. All six varying channels (UV and unpacked RGBA) are
  interpolated directly with the exact edge parameter, including
  across the W guard. This is not the screen-affine C·W encoding.
  No division occurs until each surviving W is positive. Quantize
  UV and each color channel once and emit the existing 28-byte
  `<iiIiiII` XY/D32/UV/W/RGBA screen record. The same reduced
  positive DWORD W ratios serve all varyings in each emitted fan
  triangle, and an unrepresentable weight triple fails the whole
  packet. The input snapshot, complete span, guard/capacity checks,
  disjoint count, success with count zero and unchanged unused bytes
  apply as before. No texture sample or raster state mutation occurs
  until drawing. Packet 104 retains its earlier positive-W-only
  contract and there is no native vertex pipeline.

- `DRAW_VERTICES_INDIRECT` executes a bounded consecutive vertex batch
  with translated instances. A complete four-DWORD aligned argument
  record uses the [D3D12_DRAW_ARGUMENTS](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_draw_arguments)
  shape: vertex count per instance, instance count, first vertex, first
  instance. The six modes and 8/12-byte instance layouts match ordinary
  indexed indirect draws (solid, affine, textured, modulated, layered,
  layered-modulated); the index buffer, base vertex and restart cuts are
  ignored. All existing topologies remain available. Only the selected
  consecutive vertex and instance records are read, and a complete
  snapshot permits overwriting the argument or geometry buffers during
  drawing. Counts are bounded to 4096 vertices, 64 instances and 4096
  total vertex invocations. Either count zero suppresses work after
  validating the packet and full argument record, with no geometry,
  texture or attachment access. Positive counts check selected spans,
  translations, W, sampled texture spans/layers and feedback before
  rasterizing. Unselected prefixes/suffixes need not be mapped.
  Instance order and texture-layer restoration match the direct routes.
  The output count of either clip/project command can be written directly
  into the first argument DWORD (solid mode for XY, affine mode for XY/D32/RGBA): a fully clipped list then suppresses its
  draw without guest CPU readback. This is a synthetic packet only,
  not a D3D driver or hardware indirect command signature.

- `DRAW_MULTISAMPLE_VERTICES_INDIRECT` uses that same aligned
  four-DWORD argument record to draw directly into the explicit
  colour and D32/S8 sample planes. Modes 1, 4 and 5 use the same
  affine, layered-textured and layered-modulated layouts as packet
  85; only triangle lists, strips and fans are accepted. The
  selected consecutive vertex range starts a fresh primitive
  sequence, ignoring index width, base vertex and restart cuts.
  The sample count, aligned vertex base and complete non-overlapping
  sample spans are checked structurally before reading the arguments;
  either zero count suppresses all other memory accesses. Positive
  counts are limited to 256 total vertex invocations across at most
  64 instances; selected vertices may start anywhere in the
  4096-record range. Only the complete selected vertex and instance
  spans are read, and selected texture layers, W and translations
  are validated before staging colour/depth output. Arguments and
  geometry may alias either sample attachment; all inputs are
  snapshotted before the existing staged batch publishes either
  plane. A clip/project packet's result count can populate the
  first DWORD directly, with no intermediate index buffer.
  The ordinary target and attachment contents are unaffected.
  No new hardware multisample or indirect-command format is implied.

- `DRAW_MULTISAMPLE_POINT_LINE_VERTICES_INDIRECT` extends the
  same four-DWORD record and modes 1, 4 and 5 to point lists,
  line lists and line strips, while packets 85 and 108 remain
  triangle-only. A line-list count must be even; a selected
  line strip starts a fresh sequence with no restart cuts.
  All selected translations and texture layers are validated
  together before either sample attachment is staged. The
  point/line sample rule, perspective UV/tint interpolation,
  independent sample mask, depth/stencil and blend state are
  those of the existing indexed point/line routes. The count
  from guarded point or line clipping can feed this packet
  directly, with zero suppression after structural checks.
  The same 256-vertex-invocation budget, checked selected spans,
  complete snapshots and all-instance publication apply.
  No new hardware rasterization rule is introduced.

- `DRAW_MULTISAMPLE_POINT_LINE_INDEXED_INDIRECT` combines the
  point/line topologies of packet 115 with the five-DWORD indexed
  argument record of packet 85: index count, instance count,
  first index, signed base vertex, first instance. Modes 1, 4 and
  5 select the same affine and layered texture layouts. The
  selected index span uses the bound 16- or 32-bit format;
  first-index and first-instance arithmetic never wraps. Restart
  on line strips recognizes the raw cut marker before signed
  rebasing, resets the strip, and permits empty segments. A line
  list requires an even index count. The existing indexed geometry
  contract snapshots the vertex prefix through the highest effective
  index, not just its individual referenced records. The record's
  base vertex overrides the bound value only for the batch, including
  on failure. Structural validation, zero-count suppression, the
  256-index-invocation budget, checked translation/layer validation
  and whole-batch sample-plane publication stay the same as packet 85.
  Packets 85 and 108 remain triangle-only, and 115 remains nonindexed.

- `SET_DEPTH_RANGE(minimum, maximum)` independently maps incoming
  normalized vertex depth into a viewport D32 interval. The two words
  are unsigned 32-bit integers, minimum <= maximum; the default
  (0, 0xFFFFFFFF) is identity, and equal endpoints flatten the incoming
  depth plane. If the exact interpolant is total/scale in unsigned D32
  units, the mapped value is minimum plus the half-up rounded ratio
  total * (maximum - minimum) / (scale * 0xFFFFFFFF). Round only after
  scaling, not at each vertex or before the transform. Triangle
  slope-scaled bias uses the gradient of this transformed plane;
  constant bias is still in final D32 units. After bias, saturation is
  to the full D32 range, not the viewport interval. Applies to every
  depth-bearing ordinary and explicit per-sample draw, including
  indexed geometry, translated instances, points and inclusive lines.
  It does not change screen-space coverage, texture interpolation,
  previously stored depth, stored-depth bounds, clears, depth snapshots
  or resolves. Target/attachment, viewport rectangle and depth-state
  changes leave the range intact. Invalid or incomplete commands
  do not install a new range. This follows the depth-range mapping
  principle of the public
  [Direct3D rasterizer viewport](https://learn.microsoft.com/windows/win32/direct3d11/d3d10-graphics-programming-guide-rasterizer-stage-getting-started)
  using a synthetic integer D32 model, not an actual clip-space transform,
  floating-point viewport or hardware register.
- `SET_DEPTH_BOUNDS(enable, minimum, maximum)` adds an independent
  inclusive test on the depth *currently stored* at each covered pixel or
  sample, rather than the incoming interpolated or biased depth. The
  minimum and maximum are unsigned D32 units with minimum <= maximum;
  enable must be 0 or 1. Invalid state words leave the prior state unchanged.
  Disabled by default, this gate precedes all stencil and ordinary depth
  effects in the synthetic model; on rejection neither stencil, depth
  nor colour changes, even when the ordinary depth comparison would
  pass. Passing fragments still take the selected stencil and depth
  comparisons and depth-write/blend/colour-mask path. Each successive
  primitive observes the depth written by earlier passing primitives
  (including per-instance and per-sample draws). Attachment binds,
  clears and ordinary depth state changes do not reset the bounds.
  Non-depth draws, clears, copies, resolves and texture-depth comparisons
  are unaffected. This follows the stored-depth criterion of the public
  [Direct3D depth-bounds operation](https://learn.microsoft.com/windows/win32/api/d3d12/nf-d3d12-id3d12graphicscommandlist1-omsetdepthbounds)
  in an integer synthetic model, not an actual D3D12 driver or RDNA register.
- `SET_DEPTH_BIAS(constant, slope factor)` offsets incoming depth for
  both solid depth-tested and textured triangles. Both words are signed
  two's-complement 32-bit integers. The constant is in D32 depth units;
  the multiplier is in units of 1/256. For each nondegenerate triangle,
  compute the maximum of the absolute screen-space depth gradients
  `|dz/dx|` and `|dz/dy|` from the three vertices, after scaling by the
  selected depth range's exact width divided by 0xFFFFFFFF. Multiply by the
  signed factor divided by 256, round to nearest with ties away from
  zero, and add the constant. Then add this per-triangle bias to each
  rounded, viewport-mapped interpolated depth and saturate to 0..0xFFFFFFFF, before depth
  comparison or storage. The calculation uses exact integer ratios
  and is independent of winding and clipping. A comparison failure
  takes the usual stencil depth-fail path; disabling depth writes
  retains the stored depth. Textured points and lines apply only the
  constant component (they have no triangle depth plane). The default `(0, 0)` is unchanged legacy
  behaviour; clear, non-depth draws, coverage, texture coordinates and
  transparent-fragment discard are unaffected. The bias persists
  across target/attachment binds and depth-state changes. This is a
  synthetic D32 model, not an RDNA 2 register or floating-depth bias.
- `CLEAR_DEPTH(value)` always fills the whole 64x64 depth buffer, regardless
  of the current comparison and write setting. Its default far plane is
  `0xFFFFFFFF`. The live buffer is not part of video memory;
  READ_DEPTH_STENCIL can copy the bound depth/stencil pair into VRAM.
- The 64x64 8-bit stencil buffer starts at zero and is disabled by default.
  `CLEAR_STENCIL(value)` fills it with a byte regardless of the current
  masks. `SET_STENCIL_STATE` enables or disables it with `1` or `0`.
  It uses the same eight comparisons as depth, with the masked reference
  on the left and the masked stored value on the right. Stencil runs before
  depth on solid depth-tested triangles and the affine-colour/depth and
  textured primitive paths (after alpha discard where applicable).
- Stencil operation codes `0` through `7` are keep, zero, replace with
  reference, saturating increment, saturating decrement, invert, wrapping
  increment and wrapping decrement. Select an operation for stencil
  rejection, depth rejection or both tests passing. The write mask merges
  only selected bits back into the stored byte; a zero write mask leaves it
  unchanged. Invalid state words reject the command without changing the
  previous state. `SET_STENCIL_STATE` continues to set both faces
  identically, including disabling both. `SET_STENCIL_FACE` accepts
  face 0 (front) or 1 (back) and the same eight integer state words,
  independently enabling/disabling the selected face without changing
  the other. The signed screen-space area of the assembled triangle
  selects the state before any winding normalization or attribute
  swap; positive area is front-facing in this y-down model, consistent
  with culling. Triangle-strip parity and restart determine the
  assembled winding. Culled and degenerate triangles never touch
  either state. Depth-tested points and lines use the front state;
  the colour-only solid, Gouraud, textured-quad, clear and copy paths
  still ignore depth/stencil. Both states persist across attachment
  and target binds. The texture path may skip a depth-failing fragment
  early only when stencil is disabled for that face, so back-facing
  stencil depth-fail operations are not lost. State words are
  validated before updating either face. This is synthetic two-sided
  stencil state, not native hardware registers.
- Shaded triangles interpolate one colour per vertex (Gouraud): each channel is
  weighted by the integer barycentric numerators and rounded once, and colours
  follow the vertex swap the rasteriser performs for clockwise input. An unknown or truncated
  buffer is rejected without side effects, and a successful submission can
  signal an event so a waiter wakes.
- `DRAW_TEXTURED_TRIANGLES` reads vertices and indices from video memory
  like an indexed draw, including the selected index width, topology
  and restart state, with six 32-bit words per vertex: `x`, `y`, `z`,
  `u`, `v` and `w`. The coordinates x, y, u and v are signed; z and w
  are unsigned. `u` and `v` are texture coordinates in 1/256 texel units and
  `w` is a homogeneous distance in 1/256 units that must be positive.
  Despite the legacy command name, all six topologies use the same
  vertex records. Triangle coverage uses the edge functions above,
  while lines use the original major-axis weights and points use their
  vertex attributes directly. `u/w`, `v/w` and `1/w` are interpolated and divided
  per pixel, so the texture is perspective correct, and `z` is
  interpolated linearly and tested as in `DRAW_TRIANGLE_Z`. Pixels rejected by the alpha test write neither colour
  nor depth or stencil. Culling, scissor and blending apply as they do elsewhere.
- DRAW_INDEXED_SHADED uses 16-byte vertex records (signed DWORD x and y,
  unsigned DWORD depth and packed RGBA8). It shares the checked indexed
  geometry snapshot, width, topology, restart and clipping rules, but
  interpolates the four colour channels and depth directly with affine
  integer weights, rounding each once to nearest (ties upward). Triangle
  attribute weights follow winding, line weights refer to original
  unclipped endpoints and a point or coincident pair uses its first vertex.
  Constant and slope-scaled depth bias apply to triangles; points and lines
  use only constant bias. Interpolated alpha is tested before depth/stencil
  effects, followed by blending, optional depth store and the colour write
  mask, using the same fragment writer as textured geometry. A bound texture
  is not sampled and cannot cause texture feedback rejection. Existing
  solid and standalone shaded commands retain their previous semantics.
- DRAW_TEXTURED_SHADED adds one packed RGBA8 word to the six existing
  textured vertex words (28 bytes per record). It uses the same checked
  indexed vertex-prefix snapshot, base vertex, topology, raster clipping,
  positive homogeneous distance and texture feedback rules. The four
  vertex colour channels follow the same perspective-correct weights as
  texture coordinates (including winding swaps and the original unclipped
  line weights), each rounded to the nearest byte, ties upward; depth
  remains affine. Each swizzled and fully filtered sample channel is
  multiplied by the corresponding interpolated colour byte and divided by
  255, rounded to nearest, including alpha. Modulation occurs after
  filtering and mip blending, before the alpha test and fragment writes.
  White RGBA8 is an identity; zero interpolated alpha uses the selected
  alpha predicate. Depth/stencil, blend equations and colour write masks
  retain the existing order. The new command is synthetic and leaves
  the six-word textured layout and untextured shading unchanged.
- The four consecutive-vertex draws use their respective solid, textured,
  affine RGBA/depth and perspective-textured RGBA layouts
  and all six topologies without an index buffer. First vertex and count are
  unsigned; count must be positive and first + count at most 4096.
  Triangle lists require a count divisible by three, line lists by two.
  Only the selected contiguous complete range is read and snapshotted from
  VRAM; an unmapped or invalid unused prefix does not invalidate the draw.
  Connected draws start a fresh group and ignore the index width and restart flag;
  a short group reads its selected records but emits no primitives.
  The entire selected range is checked before any drawing, including
  positive homogeneous distances for textured vertices. All existing
  raster state and texture feedback rules apply.
- The four original instanced draws reuse their respective indexed geometry and current
  topology (including restart), rendering it once for each translation
  record in order. Each record is two signed little-endian DWORDs
  (screen-space dx and dy), with 1..64 records and at most 4096 total
  index invocations, including restart cuts. Vertices, indices and the
  complete instance table are snapshotted from checked VRAM spans
  before any drawing. The translated x/y of every loaded vertex must
  remain representable as signed DWORDs for every instance; overflow
  or any invalid geometry rejects the entire draw. Texture inputs,
  depth, stencil, blending, culling and clipping retain their existing
  meaning, and only x/y change: all other vertex attributes and the
  shared draw state remain intact. The coloured forms retain the 16-byte
  or 28-byte shaded vertex records, not an extra instance colour; both
  use the same alpha/depth/stencil and blend/logic/channel-mask order as
  the original indexed shaded draw. There is no instance shader,
  arbitrary instance vertex layout or hardware command encoding.
- The two layered instanced commands reuse the 24-byte textured or
  28-byte modulated textured vertices. Each instance record is exactly
  12 bytes: signed little-endian dx and dy followed by an unsigned
  zero-based layer DWORD. The 64-instance and 4096-total-index bounds,
  topology, restart and signed base vertex are unchanged. The complete
  table and indexed geometry are snapshotted. Before any rasterization,
  every layer named by the table must be valid and its selected mip
  span(s) readable and disjoint from the active colour target, even
  if that instance is clipped. The globally selected layer need not
  be one of them. A late invalid layer, feedback span, geometry or
  translation rejects the whole draw before changing pixels, depth
  or stencil. Instances render in table order using their own layer
  and the common integer/fractional LOD; the prior layer selection is
  restored when the draw finishes. Other attributes and raster state
  stay unchanged. Legacy instance records remain eight bytes.
  There is no layer interpolation or programmable instance shader.
- `scripts/render_gpu_sample.py` renders [gpu-sample.png](gpu-sample.png), the
  frame the documentation shows: a gradient, a tiled texture drawn as a quad
  with nearest sampling, a perspective-correct textured triangle with repeat
  addressing and bilinear filtering, a depth-tested solid triangle and a
  translucent bar. A test re-renders it and requires byte-identical output.
- `--framebuffer out.png` presents the image after a successful run: the
  64x64 framebuffer is written as an 8-bit RGBA PNG by this project's own
  encoder (one zlib-compressed `IDAT`, filter 0, level 9), so identical frames
  produce byte-identical files. There is no window, no display output and no
  other image format.
- `gpu.dll!GetFenceValue()` returns the last fence value, and the guest reads
  pixels straight out of video memory.
- `gpu.dll!CreateQueue()` adds a command queue (four in total, queue 0 is the
  default), `SubmitCommandsToQueue(queue, buffer, words, event)` runs a buffer
  on it and `GetQueueFence(queue)` reports that queue's own fence. Submissions
  within a queue run in order and every queue has an independent fence; there
  is no overlap between queues because the interpreter executes one buffer at a
  time.
- Submission has two paths that share one command table. `SubmitCommands` runs
  a flat buffer; the ring path models how a driver actually feeds a GPU: the
  guest appends command words at a write pointer, rings a doorbell, and the
  device consumes whole commands up to that pointer, advancing a read pointer.
  A command whose words straddle the end of the ring is assembled across the
  wrap, and one that is not fully written yet waits for the next doorbell
  rather than being dropped or half-executed.
- The command stream is specific to this project. The instruction subsets above
  are not a full RDNA 2 shader pipeline, graphics API, display driver, or
  console interface.

## Repeated synthetic device imports

- When the corresponding service family is enabled, every named IAT
  entry for the same audio, graphics/ring, clock or synchronization
  function is bound to the same callback, including occurrences in
  separate descriptors with differently cased DLL names.
- Stub addresses remain distinct; this does not change symbol matching,
  overlapping IAT validation, the explicit opt-ins or shared handle
  dispatch. Stack-argument wrappers remain attached to every occurrence.
  Without the opt-in, explicitly registered trusted callbacks retain
  their original meaning.

## Synthetic audio device

- `--audio` enables an `audio.dll` endpoint with up to eight voices. Each voice
  holds a current PCM buffer and up to four pending buffers. Each contains at
  most 48,000 frames of unsigned 8-bit, signed 16/24/32-bit or finite
  binary32/64 mono or interleaved stereo PCM. Voices default to a
  48 kHz source rate; the stereo mixer and capture always run at 48 kHz. The
  voice has a master volume, independent left/right output gains in
  1/65536 units and a source-frame read position.
- Playback time comes from the guest instruction counter (one instruction is
  one microsecond) and never from the host, so `FramesRendered` and
  `VoicePosition` only move when the guest executes.
- `CreateVoice()` returns a handle from 1 to 8 or 0 when all are in use,
  `ReleaseVoice(handle)` frees one, `SubmitBuffer(handle, address, frames,
  loop)` copies the guest buffer out of memory so later guest writes cannot
  change it, and `SetVoiceVolume(handle, volume)` clamps to the unity range.
  An invalid handle, an empty or oversized buffer or unreadable guest memory
  rejects the call. Submitting a replacement discards pending buffers.
- `SetVoiceChannelVolumes(handle, left, right)` sets two independent
  gain values while leaving the voice master volume unchanged. Both use
  the low DWORD clamped to 0..65536, with unity defaults on creation.
  The mixer multiplies the interpolated channel sample by the master and
  its channel gain, divides once by 65536² and rounds to nearest with
  ties away from zero. Thus composing gains cannot introduce a second
  rounding step. Changes first render up to the current guest time;
  paused voices, buffer replacements and queued transitions retain their
  gains. Muting a channel does not stop the source cursor. The capture
  remains stereo and different voices can set different gains. An invalid
  handle returns 0; a successful change returns 1.
- `SetVoiceOutputMatrix(handle, address, size)` and
  `GetVoiceOutputMatrix(handle, address, size)` use an exact 16-byte
  little-endian record of four signed 32-bit Q16.16 coefficients in
  output-row order (LL, LR, RL, RR), each in -65536..65536. The low
  DWORD of size must be 16. The creation default is (65536, 0, 0,
  65536), preserving the existing stereo mix. After source normalization
  (including mono duplication) and resampling, compute L*LL + R*LR
  and L*RL + R*RR, multiply each row by the master and corresponding
  output gain, divide once by 65536³ and round ties away from zero.
  Do not round or clip the individual products or matrix row before
  gain composition, and clip only after summing voices. Successful
  changes first render elapsed frames using the old matrix; the new
  matrix persists through replacement, queue transitions, pause and
  stop, but handle reuse resets it. A zero matrix still consumes PCM.
  The setter snapshots the entire record before synchronization; the
  getter checks the complete writable span before synchronization and
  writes exactly 16 bytes. Invalid handles, sizes, coefficients or
  spans return 0 without advancing the clock or modifying state;
  success returns 1. The immediate setter also cancels only the
  matrix envelope. This is synthetic stereo routing, not a
  multichannel spatial processor or a native audio API.
- `SetVoiceOutputMatrixRamp(handle, address, size, frames)` uses the
  same signed four-coefficient record as the immediate setter. Size
  (16) and duration (0..480,000 output frames) are low DWORDs.
  After synchronization the next output frame uses the reached
  matrix; the frame at the end of the duration uses the target.
  Each of the four intermediate signed Q16.16 coefficients is
  interpolated from the original endpoints and rounded to nearest,
  ties away from zero (including negative midpoints). Rounding a
  coefficient never feeds back into the slope. The resulting matrix
  is used with the independently evaluated master/channel gains,
  with the same single sample rounding and final mix clipping as
  immediate routing. The envelope follows the output clock even
  during idle, pause, start delay, stop or buffer transition; bulk
  capture skips advance it directly. Re-targeting starts at the
  current quantized matrix, a zero duration or equal target settles
  immediately, and release discards the envelope. GetVoiceOutputMatrix
  observes the current coefficients. Invalid pointer, handle, size,
  coefficient or duration fails before synchronization; valid
  requests snapshot the complete input and return one.
- `SetDeviceVolume(target)`, `SetDeviceVolumeRamp(target, frames)`,
  and `GetDeviceVolume()` control the independent device-wide output
  gain (initially 65536). The low DWORD gain is clamped to 0..65536;
  ramp duration is the low DWORD in 0..480,000 output frames. Invalid
  duration returns zero before synchronizing. A valid setter returns
  one; the query synchronizes and returns the gain of the next frame.
  After each voice has been routed and rounded, the mixer sums
  still-unclipped contributions within their mix buses, applies each
  bus matrix and gain before one rounding, and sums those results. It multiplies both final sums by
  the device gain and divides by 65536 with signed nearest rounding,
  ties away from zero. Only then does it saturate to s16, so attenuation can
  prevent clipping rather than merely reduce clipped samples. Unity
  leaves the earlier mixing path unchanged. The ramp uses the same
  endpoint interpolation as a voice gain, advances with the output
  clock even with no active voices, and jumps directly over omitted
  capture frames. Retargeting starts from the reached gain; a zero
  duration or immediate setter cancels the ramp. No voice state,
  source consumption or completions depend on device gain, and it
  survives voice release/reuse. These are synthetic imports, not
  control over the host audio endpoint.
- Four fixed synthetic stereo mix buses (indices 0–3) start with
  unity gain. Each new voice routes to bus 0; `SetVoiceBus(handle, bus)`
  assigns one exclusive primary bus after synchronizing all elapsed frames
  under the old route, clearing any auxiliary sends even if the primary
  is unchanged. This assignment persists through replacement, queued
  buffers, pause, delay and stop; release removes it and reuse starts
  at bus 0. No cursor, loop, delay, completion or voice envelope
  changes as a result of routing. `GetVoiceBus(handle)` synchronizes
  and returns the primary bus index, or QWORD all-ones for an invalid handle.
  `SetMixBusVolume(bus, target)` and
  `SetMixBusVolumeRamp(bus, target, frames)` adjust each bus's
  independent Q16 gain, with the low DWORD target clamped to
  0..65536 and duration bounded to 0..480,000 output frames.
  Retarget at the reached gain; a zero duration or equal target
  settles immediately. Bus envelopes follow the output-frame
  clock even without assigned or active voices, including skipped
  capture frames, and neither voice release nor a silent bus resets
  them. Bus selection, gain and duration use checked low DWORDs.
  Invalid handles, indices or durations fail before synchronization.
  At each frame, route and round each voice using the existing
  master/channel/matrix equation; sum its routed samples in the
  primary bus without saturation and any independently scaled auxiliary
  sends in their destination buses. Apply its bus matrix and gain
  before one rounding (nearest, ties away from zero), sum all
  unclipped bus results, then apply the device matrix and gain together
  and saturate once to s16. Identity matrices and unity bus gains are bit-exact with the
  previous mixer.
  `GetMixBusState(bus, address, size)` checks the complete writable
  24-byte record before synchronization. Its exact layout is a
  QWORD absolute frame boundary and four DWORDs: next-frame gain,
  target gain, remaining ramp frames and live routed voice count
  (primary or nonzero auxiliary send, including idle and paused voices). Do not publish a boundary
  outside QWORD range. Valid setters and snapshot return 1, invalid
  return 0. This introduces a single bounded submix layer, not
  arbitrary routing graphs, effects, native XAudio2 or host output.
- `SetVoiceAuxSends(handle, address, size)` replaces the independent
  auxiliary fan-out vector of one voice at the synchronized output
  boundary. Read exactly 16 bytes (four little-endian unsigned Q16
  gain DWORDs, one per bus, each 0..65536); the primary-bus entry
  must be zero because the primary connection remains unity. An
  invalid handle, span, size or coefficient fails before sync.
  Every source frame is evaluated, routed by the voice's existing
  master/channel/matrix settings and advanced exactly once.
  Each nonzero auxiliary gain scales the already-rounded stereo
  pair (nearest, ties away from zero) into its destination's
  unclipped sum, before that bus's own matrix/gain stage. This
  allows the same voice to reach several independently processed
  buses without extra source consumption or duplicate completion
  records. An immediate SetVoiceAuxSends cancels all previous send
  envelopes; SetVoiceBus (even the same primary) clears them and
  restores exclusive routing. Sends persist across queued/replacement
  buffers, pause, delay and stop, and are cleared by release/handle reuse.
  `GetVoiceAuxSendState(handle, address, size)` returns one exact
  32-byte snapshot: QWORD output boundary, DWORD primary index,
  DWORD reserved zero and four unsigned Q16 auxiliary gains.
  It validates the complete writable span before synchronization
  and rejects boundaries outside QWORD range. Both calls return
  one on success, zero on failure; size follows the existing checked
  low-DWORD convention. Bus snapshots count each routed voice once
  per destination using its current nonzero auxiliary gain or
  primary connection, even if its other gains currently silence it.
  `SetVoiceAuxSendRamps(handle, address, size)` reads exactly
  32 bytes as four target Q16 DWORDs then four independent output-frame
  duration DWORDs (0..480,000). Both primary entries must be zero.
  All eight fields and the entire readable span are checked before
  syncing, then the four envelopes are installed together at the
  reached boundary; duration zero or equal target settles immediately.
  The next output frame uses the reached current value; the envelope
  advances afterward using nearest integer interpolation of the original
  start and target, with ties upward. Different sends can finish at
  different frames without altering the primary route or source cursor.
  Ramps follow output time even while paused, delayed, idle, stopped
  or skipping capture frames. `GetVoiceAuxSendAutomationState`
  returns exactly 64 bytes: QWORD output boundary, DWORD primary index,
  DWORD zero, four current gains, four targets and four remaining
  durations. Completed/disabled envelopes report target=current and
  remaining zero. It checks writable span and handle before sync,
  rejecting an unrepresentable QWORD boundary. The original 32-byte
  snapshot still reports only reached current gains. Bus voice counts
  therefore rise when a ramp first reaches a nonzero gain, not at
  its installation, and fall when it arrives at zero.
  `SetVoiceRoutingProfile(handle, address, size)` installs a new
  unity primary and all auxiliary targets/durations in one operation.
  Its exact 40-byte little-endian record contains DWORD primary (0..3),
  DWORD reserved zero, four Q16 target gains and four durations in
  the same bounds as SetVoiceAuxSendRamps. Both entries for the new
  primary must be zero. After complete source and field checks it
  synchronizes once. The promoted bus becomes unity immediately and
  its auxiliary state is cleared; any demoted primary starts its
  requested envelope at unity. Other auxiliary ramps start from
  their reached gain, not the old target. Duration zero or equal
  endpoints settle immediately, and keeping the same primary has
  the existing ramp setter semantics. No intermediate routing state
  or duplicate primary send is published. Returns one on success,
  zero with no synchronization on invalid admission. The existing
  automation snapshot reports the resulting primary and auxiliaries;
  legacy SetVoiceBus still cancels all sends, and no source, queue,
  playback or completion controls change.
  `SetVoiceRoutingGroup(address, count)` extends the same operation
  to one through eight distinct live voice handles. The low DWORD
  count selects contiguous 44-byte little-endian records, each a
  handle DWORD followed by the exact 40-byte routing profile above.
  The entire input and every profile are checked and frozen before
  one synchronization; duplicate/absent handles, reserved bits and
  invalid final fields leave every route unmodified and do not sync.
  At the common output boundary each selected voice promotes/demotes
  its own primary and retargets from its own reached gains; unselected
  routes and other controls are not directly changed.
  `GetVoiceRoutingGroupState(output, size)` writes exactly 464 bytes:
  QWORD next output-frame index, DWORD live-slot mask (bits 0..7
  for handles 1..8), reserved DWORD zero, followed by eight 56-byte
  records in handle order. Each record is the individual 64-byte
  auxiliary automation state without its initial QWORD frame.
  Missing slots are all zero, while live idle voices retain their
  configured routes; the live mask distinguishes them. Validate the
  full writable span before one sync and reject a boundary outside
  QWORD range without writing. Both group calls return 1 or 0.
  They share the original handle reuse, envelope and mixing semantics.
  No recursive routing, effects, native API or host endpoint.
- Each bus starts with its own signed Q16.16 identity stereo
  matrix. `SetMixBusMatrix(bus, address, size)` and
  `SetMixBusMatrixRamp(bus, address, size, frames)` read exactly
  sixteen bytes as four signed DWORDs LL/LR/RL/RR, each in
  -65536..65536. Durations use the low DWORD, 0..480,000 frames.
  Valid calls synchronize prior frames and then settle or retarget
  from the reached coefficients; invalid source spans, values,
  bus or duration fail before synchronization. Signed interpolation
  uses the original endpoints, nearest with ties away from zero.
  The sum of already-rounded routed voices in each bus is transformed
  by its matrix and bus gain together: for left output,
  round((sumL*LL + sumR*LR)*gain/65536²), and analogously for right,
  without intermediate rounding or clipping. Identity matrices
  exactly preserve the existing bus-gain computation. The four
  matrices and gain envelopes advance even when buses are empty,
  including skipped capture frames and after voice release.
  `GetMixBusAutomationState(bus, address, size)` checks the exact
  writable 60-byte record before synchronization; little-endian
  layout is QWORD frame, three DWORDs next/target/remaining gain,
  four signed next matrix coefficients, four signed target
  coefficients, DWORD remaining matrix frames and DWORD routed
  voice count (primary or nonzero auxiliary send). It rejects a frame beyond QWORD and preserves the
  separate 24-byte GetMixBusState layout. Matrix setters and
  snapshot return one on success, zero on failure. There is no
  change to source consumption, voice controls or device state.
- `SetMixBusAutomationProfile(address, size)` installs all four
  bus gain/matrix pairs at one output boundary. Read exactly 112 bytes
  in bus-index order, four 28-byte `<II4iI>` records: Q16 gain target
  0..65536, gain duration, four signed matrix target coefficients
  -65536..65536, matrix duration. Both durations are independently
  bounded to 0..480,000 output frames. Unlike the legacy scalar gain
  setter, an oversized target is rejected, not clamped. Validate
  all records before synchronizing once; each envelope then settles
  immediately or retargets from the actual reached value using
  the existing ramp rules. No partial profile, voice routing or
  device-envelope changes. `GetMixBusAutomationProfileState(address,
  size)` writes a checked exact 216-byte record: one QWORD frame,
  followed by four 52-byte `<3I8i2I>` records in bus-index order,
  with the same fields as the existing per-bus snapshot after its
  frame number. Capture one reached boundary for all four buses;
  invalid spans/sizes return zero before synchronization; a frame
  beyond QWORD returns zero with no output. Both APIs return one
  on success, preserve existing single-bus setter/snapshot semantics
  and operate only on synthetic numeric PCM, not a host audio endpoint.
- The final device starts with its own signed Q16.16 identity stereo
  matrix after all unclipped bus sums. `SetDeviceMatrix(address, size)`
  and `SetDeviceMatrixRamp(address, size, frames)` read exactly sixteen
  bytes as signed DWORDs LL/LR/RL/RR in -65536..65536. The checked low
  DWORD duration is 0..480,000 output frames. Invalid spans, sizes,
  coefficients or durations fail before synchronization. A valid setter
  synchronizes prior frames, then settles or retargets from the reached
  coefficients, independently of device gain and all voice/bus controls.
  The four original endpoints interpolate on the output clock, including
  idle frames and arithmetic capture-window skips. Apply matrix and device
  gain together to the unclipped sum of the rounded bus outputs, with
  one rounding per channel before final s16 saturation. An identity
  matrix is bit-exact with the original device-gain path.
  `GetDeviceMatrixAutomationState(address, size)` checks an exact
  writable 56-byte record before synchronization: QWORD frame, three
  DWORDs next/target/remaining gain, four signed next coefficients,
  four signed target coefficients, DWORD remaining matrix frames.
  It rejects frame boundaries beyond QWORD; the separate 24-byte
  GetDeviceAutomationState layout is unchanged. Setters and combined
  snapshot return one on success, zero on failure. No native device,
  host audio, effect graph, or changes to source cursor are introduced.
- `SetVoiceVolumeRamp(handle, target, frames)` schedules one linear
  master-gain transition over 0..480,000 output frames (up to ten seconds).
  Target and duration use the low DWORD; the target is clamped as for
  SetVoiceVolume. After synchronizing, the next frame uses the current
  gain and the frame at the end of the duration uses the target. Each
  intermediate gain is the rounded nonnegative weighted sum of the
  original endpoints, in 1/65536 units, not an accumulation of rounded
  increments. The mixer applies the usual sample and channel gain
  equation to that gain. The ramp follows the output clock even when a
  voice is paused, idle or replacing a buffer; it is not a source-frame
  envelope. A new ramp begins from the gain reached at the current guest
  time, zero duration sets the target immediately, and SetVoiceVolume
  cancels the ramp. Invalid handles or durations return 0 before
  synchronization; valid requests return 1. Release discards the ramp.
  The elapsed-frame calculation also handles bulk clock jumps and
  capture-window skips without walking every omitted frame.
- `SetVoiceChannelVolumeRamp(handle, left, right, frames)` applies the
  same bounded output-clock interpolation to the two channel gains,
  with separate endpoints and one duration. All three values are low
  DWORDs. Each channel rounds its own interpolated gain before the
  single sample scaling step. Master and channel envelopes coexist;
  setting or retargeting one does not cancel the other. The channel
  ramp starts from both reached gains, advances while idle, paused or
  delayed, and survives buffer replacement, but release discards it.
  `SetVoiceChannelVolumes` cancels only the channel envelope. Zero
  duration changes both gains immediately. A bad handle or duration
  returns 0 before synchronization; valid requests return 1.
- `QueueBuffer(handle, address, frames)` copies a one-shot buffer, returning 1
  on success or 0 for an invalid buffer, full queue or unbounded looping voice.
  A finite loop accepts pending buffers; they play after its tail. It
  places the buffer on an idle voice (playback respects pause and any start
  delay). Otherwise buffers play in order without
  a silent frame between them. `VoicePosition` resets to zero when playback
  advances to the next buffer and stays at the final buffer's length after
  the queue is exhausted.
- `FlushVoiceQueue(handle)` synchronizes to the current guest clock, then
  discards only buffers still pending behind the current one. It returns the
  number discarded (0–4); an invalid handle returns `0xffffffff` without
  synchronizing. A pending buffer that became current during synchronization
  is not discarded. Removing pending data also removes future interpolation
  and area-filter lookahead into it, without changing samples already
  rendered. The current rational cursor, loop and playback controls remain.
- `CancelVoiceQueuedRange(handle, first, count)` discards exactly a
  contiguous interval of pending records, with a zero-based first index
  (0 is the first record behind the current one), positive count and
  first+count at most four. The fields are full bounded integers, not
  truncated DWORDs. Malformed bounds or an invalid handle return
  `0xffffffff` without synchronizing. A well-formed range is evaluated
  after elapsed playback is synchronized; if it no longer fits, it fails
  without removing any pending record. Success returns the removed count.
  `CancelVoiceQueuedTag(handle, tag)` removes every still-pending record
  whose exact unsigned QWORD tag matches, returning the removed count
  (0–4); duplicate tags and tag zero are valid. Invalid handle or tag
  returns `0xffffffff` without synchronizing. A matching current buffer
  is never affected, even if it was promoted during synchronization.
  Either operation preserves the remaining FIFO order, original format
  and play region, finite loop plans and PCM snapshots. Future linear and
  area lookahead bypass removed records, but earlier output, cursor,
  controls and completion history are not rewritten. Removed records do
  not produce completions or increment lifetime consumption counters.
  Other voices remain unchanged apart from ordinary elapsed playback.
- `MoveVoiceQueuedRange(handle, first, count, destination)` relocates a
  contiguous interval of pending records. The destination is a zero-based
  insertion index **after removing the selected interval**, so zero moves
  it to the front of the pending FIFO and the remaining length appends it.
  The three full-width bounded integer fields require
  `0 <= first < 4`, `1 <= count <= 4-first` and
  `0 <= destination <= 4-count`. Invalid syntax or handle returns 0
  before synchronization. Otherwise evaluate both the selected range
  and insertion index at the actual synchronized pending length; if either
  is invalid, return 0 without changing the order. Success returns 1
  (including a no-op). Preserve complete owned PCM records, tags, original
  source format and selected geometry, and finite loop plans. No promoted
  current buffer is moved; cursor, gains, rate and completion state are not
  rewritten. Linear and area lookahead observe the new order only for
  future frames. No PCM is added, removed or generated by the operation.
- `TrimVoiceQueuedRegion(handle, index, first, last)` narrows one
  still-pending normalized PCM record using absolute coordinates in
  its original source extent. All three full-width integers require
  `0 <= index < 4` and `0 <= first < last <= 48000` before synchronization.
  At the synchronized boundary, require a live pending index and a
  half-open interval wholly within the previously retained region.
  Expansion is never allowed because discarded PCM is not retained.
  If a finite loop exists, its entire original-coordinate interval
  must remain included; rebase its relative indices without changing
  its repeat count. A caller can explicitly clear the loop separately.
  Return 1 on success (including an unchanged interval), 0 on failure.
  Keep the original extent, format, tag and FIFO position; only the
  selected PCM, length, geometry and relative loop indices change.
  Current playback, earlier output and completion counters are not
  rewritten; future lookahead and promotion use the narrower record.
- `StopVoice(handle)` synchronizes first and cancels both current and
  pending PCM, including a loop. The voice remains allocated and inactive;
  it retains the last buffer length and rational cursor for state queries,
  but releases the PCM bytes and clears the loop flag. Gains, gain ramps,
  rate, resampling, pause and start delay retain their existing settings
  and clock behavior. A subsequent queue or submit starts a fresh buffer.
  The call returns 1 for a valid handle (including an already idle voice),
  or 0 without synchronization for an invalid handle. Neither cancellation
  invents completions or adds unconsumed source frames to counters; existing
  unread completions, overflow counts and elapsed playback remain intact.
  Both calls are synthetic opt-in imports, not native audio APIs.
- `SetVoicePosition(handle, position, phase)` explicitly repositions
  the current active buffer. The integer source-frame position
  and fractional numerator (0..47999, denominator 48000) are full
  unsigned bounded values, not truncated DWORDs. Invalid handle or
  impossible field values return 0 before synchronization. Otherwise
  elapsed playback is rendered first; the request applies to whichever
  buffer is current at that boundary. It fails if no buffer remains
  active or the requested position is at or beyond its endpoint
  (the selected loop end for looping buffers). Seeking back into a
  loop's intro is allowed. A failed dynamic check leaves the cursor
  reached by elapsed playback alone. Success returns 1 and changes
  only the rational source cursor, not the queue, tag, loop region or repeat count,
  pause, delay, rate, resampling, gain automation or unread records.
  No completion or consumption is fabricated by seeking; subsequent
  playback counts actual whole source-frame crossings, including
  repeated playback after a rewind. Linear and box lookahead use the
  selected phase immediately. There is no cross-buffer seek,
  resurrection of a finished/stopped buffer or native audio API.
- `SetVoicePositionGroup(address, count)` applies the same seek
  semantics to one to eight distinct live handles. Low DWORD count
  selects contiguous 16-byte little-endian records: DWORD handle,
  source position, fractional numerator (0..47999) and reserved
  zero. Reject a bad complete readable span, repeated or absent
  handle, reserved field, or impossible cursor before synchronizing.
  Render elapsed time once, then check every current active buffer
  and exclusive endpoint (including loop ends) before writing any
  cursor. If a buffer finishes or promotes to a shorter buffer, a
  failed dynamic check changes no requested cursor; natural elapsed
  playback and completions remain. On success only selected cursors
  are changed, without counting skipped source frames, advancing
  time, reviving a stopped voice or touching queued buffers.
  Returns 1 on success, otherwise 0; no physical audio device.
- `SetVoicePlaybackGates(address, count)` installs pause and delay
  controls across one to eight distinct live voices at the same
  reached output-frame boundary. The low DWORD count selects
  contiguous 16-byte little-endian records: DWORD handle, paused
  (exactly 0 or 1), delay (0..480000 output frames), reserved zero.
  Validate every live handle, unique selection, complete readable
  record span and final constituent before synchronizing once.
  Each selected voice receives both controls without intermediate
  playback; other voices are untouched except ordinary elapsed
  playback. Delay still elapses even during pause, and no source
  cursor, queue, rate, routing or completion is directly edited.
  This permits coordinated starts/resumes despite separate guest
  instruction times; no physical audio device is involved.
- `GetVoiceGroupState(output, size)` reports all eight possible
  voice handles at one reached boundary. Low DWORD size is exactly
  400 bytes: a QWORD absolute next output-frame index, DWORD live
  mask (bits 0..7 represent handles 1..8), reserved DWORD zero,
  then eight consecutive 48-byte VoiceState records in handle
  order. Missing slots are entirely zero; idle live slots retain
  their ordinary state (including rate and pause/delay). Reuse
  the same state layout as the individual getter and do not consume
  completions. Validate the entire writable span before one sync;
  if the absolute frame cannot fit a QWORD, write nothing. Both
  group calls return 1 for success or 0 for invalid arguments.
  Handles retain their existing reuse semantics, not generations.
- `GetVoiceState(handle, output, size)` supplies one coherent
  snapshot after synchronizing to the current guest clock. The low
  DWORD of size must equal 48; the output is a little-endian record
  of eight DWORDs followed by two QWORDs:

  | Offset | Field |
  | ---: | --- |
  | 0 | flags: active (1), paused (2), looping (4), delayed (8) |
  | 4 | pending buffers, not counting the current buffer |
  | 8 | current or most recently finished/stopped buffer length in source frames |
  | 12 | whole source-frame position in that buffer |
  | 16 | fractional phase with denominator 48000 |
  | 20 | source rate in Hz |
  | 24 | remaining start delay in output frames |
  | 28 | resampling mode |
  | 32 | lifetime source frames consumed (uint64) |
  | 40 | lifetime finite buffers completed (uint64) |

  A newly created voice has zero position, queue and counters. The
  lifetime consumed count accumulates whole source-frame crossings
  including loop wraps and skipped capture frames. It does not count
  muted delay/pause time, interpolation lookahead, discarded buffers
  or a loop-region position reset or explicit seek. One-shot playback clips consumption
  at the actual queue end even if the output interval oversteps it;
  every completed finite buffer (including the end of a finite loop's tail)
  increments the second counter, even if a
  single output frame consumed multiple short buffers. Loop wraps do
  not complete a buffer. Both uint64 totals saturate rather than
  wrap, persist through buffer replacements and are reset by
  releasing/recreating the voice. VoicePosition reports the whole
  cursor, not the lifetime consumed count. FramesRendered remains
  the mixer output-clock position. Invalid handles, sizes and
  unwritable full output spans return 0 without synchronizing or
  modifying the record; success returns 1. This is a synthetic ABI,
  not an XAudio voice-state structure.
- `SubmitTaggedBuffer(handle, address, frames, tag)` and
  `QueueTaggedBuffer(handle, address, frames, tag)` use the existing
  stereo s16 one-shot submission and queue semantics, with an opaque
  unsigned 64-bit tag. The same one-shot ABI is available for every PCM
  layout: both `Submit<suffix>TaggedBuffer` and
  `Queue<suffix>TaggedBuffer` accept suffixes `Mono`, `U8`,
  `MonoU8`, `S24`, `MonoS24`, `S32`, `MonoS32`, `F32`,
  `MonoF32`, `F64`, `MonoF64`, `Surround51`, `Surround71`,
  `Planar`, `PlanarSurround51`, `PlanarSurround71`, `PlanarU8`,
  `PlanarS24`, `PlanarS32`, `PlanarF32` and `PlanarF64`
  (empty suffix selects the original stereo s16; the planar suffixes
  take a plane-pointer table rather than an interleaved byte span).
  The full fourth argument is always the tag, not a loop flag, and
  untagged calls retain their prior ABI and tag zero. Complete input
  spans and format validation precede synchronization, including
  nonfinite floating-point rejection; source bytes are snapshotted. Mixed
  formats use the same normalized s16 queue and completion boundaries.
  A voice retains up to 256 unread finite-buffer completion records, in order;
  overflow discards the oldest and increments a saturating loss count.
  `ReadVoiceCompletion(handle, output)` reads and dequeues the oldest
  into four little-endian QWORDs: one-based lifetime completion ordinal,
  tag, absolute 48 kHz output-frame boundary (number of rendered frames
  when consumption reaches the end), and lifetime whole source frames
  consumed at that completion. The ordinal, boundary and consumed
  count saturate at the maximum uint64. Multiple short buffers can
  finish on the same boundary. A bulk clock jump computes the exact
  earlier boundary rather than reporting the later polling time.
  Paused/delayed frames, interpolation lookahead, loop wraps and
  discarded buffers create no completion. Unread records and loss
  survive replacement and reset on releasing/recreating the voice.
  `ReadVoiceCompletions(handle, output, capacity)` drains up to
  1–256 records of the same layout in one contiguous write, returning
  the actual count. The entire declared `capacity * 32`-byte output
  span must be writable before synchronization, even when fewer
  records are pending. Only the returned prefix changes; a failed
  write does not dequeue records. Single and batch reads can be
  interleaved without resetting lifetime counters or the loss count.
  `PeekVoiceCompletions(handle, output, capacity)` uses the same full
  span check and returned count but leaves the unread FIFO intact.
  `AcknowledgeVoiceCompletions(handle, records, count)` snapshots exactly
  1–256 complete readable records before synchronizing. It returns 1 and
  removes exactly that prefix only when all four QWORDs of every
  record match the current unread prefix; otherwise it returns 0 and
  removes nothing. This allows a guest to inspect, process, then
  acknowledge records without accidentally consuming a different prefix
  after overflow or another read. Comparisons are of the published
  values, not unique tokens (saturated counters can coincide). Invalid
  spans do not synchronize audio; a valid stale comparison still
  synchronizes and may naturally produce new events or overflow.
  Acknowledgement never changes the input span, clocks, playback
  controls or lifetime counters beyond ordinary synchronization.
  `GetVoiceCompletionStats(handle, output)` writes pending count (u32),
  zero reserved DWORD, and cumulative overflow loss (u64).
  Single reads and statistics return 1 on success, 0 on invalid handle
  or output span; invalid capacities/outputs do not synchronize audio
  or drain records, and any empty read returns 0 without modifying
  output. This is a pollable synthetic FIFO, not a native callback or
  asynchronous audio device.
- `SubmitMonoBuffer(handle, address, frames, loop)` and
  `QueueMonoBuffer(handle, address, frames)` have the same behavior and
  limits as the stereo calls, but read exactly two little-endian bytes per
  source frame instead of four. Each mono sample is copied to both channels
  when submitted, at unity before the voice volume. A queue can mix mono and
  stereo buffers; interpolation across either kind of boundary uses the same
  source cursor. The capture remains stereo. Existing stereo calls are unchanged.
- `SubmitU8Buffer(handle, address, frames, loop)` and
  `QueueU8Buffer(handle, address, frames)` read two unsigned bytes per
  stereo source frame, left then right. Their mono counterparts,
  `SubmitMonoU8Buffer` and `QueueMonoU8Buffer`, read one byte per frame
  and duplicate the normalized sample. PCM u8 uses 128 for silence
  ([waveform PCM data formats](https://learn.microsoft.com/en-us/windows/win32/multimedia/devices-and-data-types)).
  Each sample maps exactly to `(sample - 128) * 256` in signed s16,
  including 0 → −32768 and 255 → 32512. The conversion snapshots the
  full checked source before synchronization; an invalid source span,
  count or Python format does not modify the voice or advance time.
  The existing frame/queue limits and loop rules apply without change.
  These synthetic imports are opt-in and may be mixed with the s16
  imports in arbitrary queue order. The capture remains s16 stereo,
  regardless of input format; this is not a WAV parser or hardware API.
- `SubmitS24Buffer` / `QueueS24Buffer` and
  `SubmitS32Buffer` / `QueueS32Buffer` use the same arguments as the s16
  stereo calls, but read packed little-endian signed 24-bit or 32-bit
  samples (6 or 8 bytes per stereo frame). The `SubmitMonoS24Buffer`,
  `QueueMonoS24Buffer`, `SubmitMonoS32Buffer` and
  `QueueMonoS32Buffer` forms read one sample per frame and duplicate it.
  Each sample is reduced to signed s16 by retaining its two most
  significant bytes, equivalent to arithmetic division by 256 or 65536
  rounding toward negative infinity. Thus negative values just below
  zero normalize to -1 rather than zero, and exact endpoints normalize
  to -32768 and 32767. There is no dithering or extra mixer precision.
  The whole checked source is snapshotted before synchronization,
  normalized before resampling, and may alternate with any earlier PCM
  format in a queue. Existing frame/queue limits, loops, gains, counters
  and signed stereo WAV output remain unchanged.
- `SubmitF32Buffer` / `QueueF32Buffer` accept interleaved little-endian
  IEEE-754 binary32 (8 bytes per stereo frame); `SubmitMonoF32Buffer`
  and `QueueMonoF32Buffer` read 4 bytes per frame and duplicate the
  normalized sample. Finite values are multiplied by 32768, rounded
  to nearest with ties to even, then clamped to [-32768, 32767].
  This scale is exact in binary64, even for binary32 subnormals.
  Both signed zeros become silence, finite values outside [-1, 1]
  clip, and any NaN or infinity rejects the entire buffer, including
  a nonfinite last sample. The entire input span is read and converted
  before synchronization or changing the voice/queue, so malformed
  data cannot discard pending buffers or advance the timeline.
  Python callers use `sample_bytes=4, float32=True`; integer s32
  remains the default at width 4. Float and integer buffers may be
  interleaved; interpolation, loop behavior, counters and capture
  still use the normalized s16 storage. This is not a float mixer.
- `SubmitF64Buffer` / `QueueF64Buffer` accept little-endian binary64
  (16 bytes per stereo frame); `SubmitMonoF64Buffer` /
  `QueueMonoF64Buffer` accept 8 bytes per mono frame. The tagged
  variants follow the same full-QWORD tag convention as other PCM
  layouts. The mathematical conversion is identical to binary32:
  nearest-even at the s16 scale, then clamp. Finite values outside
  [-1, 1] are clamped before multiplication to avoid overflow even
  at the largest finite binary64 magnitude; both signed zeros and
  subnormals round to silence. NaNs and infinities reject the complete
  buffer before synchronization. Python callers use
  `sample_bytes=8, float64=True`; width 8 is not an integer format
  and the two float flags are mutually exclusive. No mixer precision
  or codec changes accompany this input conversion.
- `SubmitSurround51Buffer` / `QueueSurround51Buffer` and
  `SubmitSurround71Buffer` / `QueueSurround71Buffer` accept signed
  little-endian 16-bit source samples (12 or 16 bytes per frame).
  Append U8, S24, S32, F32 or F64 to either Surround51 or Surround71
  suffix to admit the other five existing encodings; each source
  sample is normalized independently to signed 16-bit by the same
  byte/integer/finite-float rules above **before** the fixed surround
  projection. All channels, including omitted LFE, must validate;
  even nonfinite excluded or inaudible float samples reject before
  synchronization.
  Tagged counterparts take the same full-QWORD tag as other formats;
  untagged submission retains the loop flag. Python callers select
  `channels=6` or `channels=8` with the corresponding sample width and float flags.
  Source order is FL, FR, FC, LFE, BL, BR and, for eight channels,
  SL, SR, matching ascending speaker-bit order in the
  [Windows channel-mask description](https://learn.microsoft.com/en-us/windows-hardware/drivers/audio/channel-mask).
  This synthetic interface uses its own explicit fixed stereo projection:
  each front channel at Q16 unity (65536), center at 46341 into both
  outputs; six-channel rear channels at 46341 into their respective
  output, eight-channel rear and side channels at 32768 each into
  their respective output. LFE contributes zero. Sum the signed
  contributions, round once to the nearest integer (ties away from
  zero), then saturate to signed 16-bit. No independent channel state
  or configurable downmix is implied. The full source frame span,
  including omitted LFE, must be readable before admission.
  Queues may mix these normalized buffers with mono/stereo formats
  at their original frame counts; loops, resampling, gain/matrix
  automation, completion tags and capture operate on the stereo
  projection. This is not a WAVEFORMATEXTENSIBLE parser, a
  multichannel output device or a codec.
- `SubmitPlanarBuffer` / `QueuePlanarBuffer`,
  `SubmitPlanarSurround51Buffer` / `QueuePlanarSurround51Buffer`, and
  `SubmitPlanarSurround71Buffer` / `QueuePlanarSurround71Buffer`
  admit the same s16 stereo, six- and eight-channel layouts from
  independently stored planes. The matching submit/queue suffixes
  PlanarU8, PlanarS24, PlanarS32, PlanarF32 and PlanarF64 admit stereo
  unsigned 8-bit, signed 24/32-bit and finite binary32/64 samples.
  The PlanarSurround51 and PlanarSurround71 prefixes also take those
  five suffixes, preserving the six/eight-plane source order.
  The second argument is a pointer to an exact array of 2, 6 or 8
  little-endian QWORD guest addresses; each nonzero address names a
  readable span of exactly frames × original bytes per sample
  (1..48,000 frames per plane). Unaligned and aliased read-only
  inputs are accepted; a split mapping, invalid table, an invalid
  plane (including LFE), or a nonfinite float rejects admission before sync.
  All 72 tagged/untagged submit/queue imports snapshot the planes
  before normalizing through the existing stereo projection and FIFO;
  tagged variants use the full fourth QWORD tag and untagged submits
  use bit 0 as the loop flag. Python callers can use
  `submit_planar(handle, tuple_of_planes, frames, loop=False, tag=0)`
  or `queue_planar(handle, tuple_of_planes, frames, tag=0)`.
  The optional sample_bytes, float32 and float64 keywords select
  the same widths and encodings as interleaved PCM.
  Each complete plane is interleaved in frame order before applying the
  existing normalization, so the recorded original format still describes
  the source planes. This adds source layouts, not a new output stage.
- `SetVoiceStartDelay(handle, frames)` defers source playback for the next
  0..480,000 mixer output frames (up to ten seconds). The low DWORD
  specifies a duration relative to the synchronized current output
  frame. During that interval the voice contributes no samples and its
  source cursor (including fractional phase) is unchanged. The delay
  counts down on the output clock even if the voice is idle or paused;
  gain ramps and other voices continue. Submissions, replacements and
  queue transitions do not reset the gate. Multiple voices can align
  their playback to the same output frame with suitable delays. A new
  request replaces the remaining delay, zero opens the gate immediately,
  and releasing the voice forgets the delay. Pause still holds the
  cursor after the delay expires. Invalid handles or durations return
  0 without synchronizing; valid requests return 1. Bulk clock jumps
  count only the frames after the delay towards source consumption.
  This is a synthetic frame-clock gate, not hardware scheduling.
- `SetVoicePaused(handle, paused)` returns 1 for an existing voice and 0 for
  an unknown handle. A nonzero 32-bit value pauses that voice; zero resumes it
  at its current position. It contributes silence while paused without
  consuming any samples, even across a clock jump. Other voices and capture
  keep running. A replacement buffer starts at frame zero without changing
  the pause state.
- `SetVoiceSampleRate(handle, rate)` accepts integer source rates of 8,000
  through 96,000 Hz for an existing voice, returning 1, or 0 on rejection.
  By default the mixer uses a zero-order hold: at each output frame it reads
  the source frame at the integer part of a rational cursor and advances by
  `rate / 48000` source frames. The fractional part survives rate changes,
  pauses, loop wraps and queued buffer transitions. A replacement buffer
  resets the cursor; `VoicePosition` reports its whole source-frame position. The
  rate applies to every queued buffer on its voice; a direct rate
  change cancels any rate envelope.
- `SetVoiceSampleRateRamp(handle, target, frames)` independently
  automates the integer source rate between 8,000 and 96,000 Hz
  across 0..480,000 output-clock frames. The frame count is the low
  DWORD, the target is a full integer rate. A valid request first
  synchronizes to the current time; zero duration or an identical
  target settles immediately, otherwise the new envelope starts
  at the integer rate already reached. At boundary k of N, the
  rate is nearest integer (half up) to the linear interpolation of
  the two fixed endpoints. The output frame at k uses that rate for
  its resampler and subsequent cursor advance; the target is reached
  exactly at boundary N. The fractional cursor is never reset.
  Envelopes advance even while the voice is idle, delayed or paused,
  but those frames consume no PCM. The rate automation survives
  buffer replacement, loop/queue transitions and stop; release
  resets it, independently of other gain envelopes or voices.
  `GetVoiceState` reports the reached rate without changing the
  fixed record layout. Invalid handles, targets or durations return
  zero before synchronization. A bulk clock jump integrates the
  same rounded per-frame rates with a Euclidean floor sum, and
  locates each completion by searching the strictly increasing
  integrated source units, not by walking the skipped frames.
  This changes source playback speed, not an independent time-stretch
  or hardware pitch effect.
- `SetVoiceResamplingMode(handle, mode)` selects zero-order hold (0, the
  default), linear interpolation (1) or area-filtered downsampling (2),
  returning 1 on success and 0 for an
  unknown handle or mode. Linear mode uses the exact fractional cursor to
  blend between adjacent signed samples per channel, with integer rounding
  to nearest and ties away from zero, before volume and mixing. The next
  sample may be in the next queued buffer or across a loop wrap; one-shot
  endpoints hold the last value. Lookahead does not advance playback or
  dequeue a buffer. Changes take effect after rendering up to the current
  virtual time and preserve the cursor. A new voice starts in hold mode;
  replacement buffers keep the selected mode. Mode 2 uses linear
  interpolation at source rates up to 48 kHz. Above 48 kHz it averages
  the held source PCM over the next output interval: in rational cursor
  units each contributing frame is weighted by its overlap with the
  interval of length source_rate (denominator 48000), then the weighted
  sum is divided by source_rate and rounded nearest, ties away from
  zero, independently for each channel before gains. Because the maximum
  rate is 96 kHz, at most three source frames contribute, even with a
  nonzero phase after a rate change. Lookahead can cross two short
  queued buffers or a partial-loop seam without altering playback;
  the final one-shot sample holds through the last interval. At 96 kHz
  the box cancels an alternating source component while retaining DC.
  This is a bounded box prefilter, not a band-limited converter; it
  does not remove all aliases.
- `SetVoiceLoopRegion(handle, start, end)` selects a half-open interval of
  source frames in the current looping buffer (0 <= start < end <= frames).
  A newly submitted looping buffer defaults to the full extent. An intro
  before start plays once, then the cursor wraps from end to start. An
  unbounded loop never plays the tail after end. Filter lookahead uses
  start at each actual wrap.
  A valid change renders up to the current guest time using the old region;
  if the cursor is already at or beyond the new end, it moves to start and
  resets the fractional phase, otherwise its position and phase are retained.
  Changes can be made while paused. An invalid handle, non-looping voice or
  invalid interval returns 0 without rendering; a finite loop that runs out
  of wraps during synchronization also rejects the change. Success returns 1.
  Replacement resets the region.
- `Submit{format}LoopedBuffer(handle, address, frames, descriptor)`
  and `Queue{format}LoopedBuffer` accept an independent finite loop plan
  for every supported original PCM format: the empty suffix for signed-16
  stereo, Mono, U8, MonoU8, S24, MonoS24, S32, MonoS32, F32, MonoF32,
  F64, MonoF64, Surround51, Surround71, Planar, PlanarSurround51,
  PlanarSurround71, PlanarU8, PlanarS24, PlanarS32, PlanarF32 and PlanarF64,
  plus the five U8/S24/S32/F32/F64 variants of each of the four
  Surround51, Surround71, PlanarSurround51 and PlanarSurround71 prefixes.
  Planar forms take the existing channel-pointer table
  instead of an interleaved PCM pointer. The exact 24-byte descriptor
  (`<Q4I`) is tag, inclusive source start, exclusive source end,
  future wrap count and reserved zero. Require 0 <= start < end <=
  frames and 1 <= count < 0xffffffff. The checked descriptor and
  complete source (all planes, if planar) are captured and normalized
  before synchronization; no caller-owned pointer is retained.
  Submit replaces current and pending buffers after rendering to the
  current clock boundary, retaining voice controls and completion history
  without reporting cancelled buffers as completed. Queue follows the
  existing FIFO bound and unbounded-current rejection, with its plan
  following the buffer on promotion (or starting immediately when idle).
  The intro and tail play once. Finite wrap arithmetic and lookahead
  apply across pending loops, preserving fractional phase and completion
  boundaries. Current-loop controls affect only the current buffer.
  The original two signed-16 queue import names and descriptor ABI are
  unchanged. Python submit/queue (including planar) take an optional
  finite `loop_region` tuple; a submit cannot combine a finite plan
  with the legacy unbounded-loop flag.
- `SubmitPCMRegion(handle, address, frames, descriptor)` and
  `QueuePCMRegion` select an independent playback interval in any of
  the forty-two supported PCM layouts. The exact 48-byte descriptor
  (`<Q10I`) contains the QWORD tag and ten DWORDs: channels, bytes per
  sample, encoding (1 unsigned byte, 2 signed integer, 3 finite float),
  layout (1 interleaved, 2 planar), inclusive play start,
  exclusive play end, relative loop start, relative loop end, future wrap
  count and reserved zero. Only existing format combinations are valid;
  planar addresses point to the existing complete channel-pointer table.
  Require 0 <= play start < play end <= frames. For no loop all three
  loop fields must be zero; otherwise require 0 <= loop start < loop end
  <= play end - play start and 1 <= wraps < 0xffffffff. Loop positions
  are relative to the selected interval, not the supplied source start.
  The entire supplied PCM and every plane must be readable and valid,
  including excluded samples and omitted LFE. Normalize before slicing
  the owned stereo interval, before clock synchronization; no caller
  pointer or discarded samples are retained. The selected frame count,
  zero-based cursor/seek, queue metadata and lookahead all use the
  interval as a new independent buffer, retaining its original channel
  format and tag. Only the original extent and selected bounds are
  retained as metadata (see GetVoicePlayRegions below). The
  selected intro and tail play once, and each finite repeat traverses
  only the selected loop. Success returns 1; malformed admission returns
  0 without syncing or altering existing playback. A valid queue attempt
  still obeys the bounded FIFO and unbounded-current rule after sync.
  The Python interleaved and planar submit/queue methods accept optional
  `play_region=(first,last)`; no argument preserves the old complete
  source behavior. The existing named imports, query sizes and loop ABI
  are unchanged. This is a synthetic playback-window facility only.
- `GetVoicePlayRegions(handle, output, size)` reports immutable
  admission geometry for every live buffer, even after promotion,
  seeking or loop traversal. Require the exact full size 128 bytes,
  including zero upper size bits, and a complete writable span before
  one synchronization. Two DWORDs identify current presence and
  pending count (0..4), followed by five 24-byte `<Q4I` records:
  tag, original supplied frame count, inclusive original play start,
  exclusive original play end and reserved zero. Ordinary full-buffer
  admission records [0, original frame count); absent and unused
  records are zero. Duplicate or zero tags are valid. The selected
  length remains end minus start; other snapshots and cursor/loop
  coordinates remain relative to that interval. Pending records follow
  the FIFO, disappear on flush or replacement, and the current record
  disappears on completion or stop. Invalid calls return 0 without
  synchronization or publication; valid calls return 1, never consume
  completions and expose no original PCM bytes or pointers.
- `GetVoiceLoopPlan(handle, output, size)` requires the exact
  low-DWORD size 128. It checks the complete writable span and
  handle before a single synchronization. The 8-byte header
  (`<II`) contains current presence and pending count, followed
  by five 24-byte `<Q4I` records in current-then-FIFO order:
  tag, source frames, loop start, loop end, future wraps.
  A non-looping live record has zero start/end/wraps, an unbounded
  active loop uses 0xffffffff, and absent records are all zero.
  This neither changes playback nor consumes completion records.
  The older queue and source-format snapshot layouts are unchanged.

- `SetVoiceQueuedLoopPlan(handle, index, descriptor)` edits just one
  zero-based pending record at the synchronized output-clock boundary.
  The descriptor is an exact readable 16-byte `<4I` record: relative
  loop start, exclusive end, finite additional wraps and reserved zero.
  All three loop fields zero clear the plan; otherwise start < end,
  end within the retained selected frame extent, and wraps 1..0xfffffffe
  are required. The index is a full-width value 0..3, not a byte or
  DWORD truncation. Invalid handles, descriptors, reserved values and
  syntactically invalid plans do not synchronize. A valid syntax
  synchronizes once, then checks the exact pending index and its
  selected length; failure after synchronization leaves all remaining
  records unchanged. A record already promoted to current is never
  edited. Normalized PCM, tag, original format and play region, order,
  active playback controls and completion history are preserved except
  for ordinary elapsed playback. Future lookahead uses the edited plan;
  return 1 for success or 0 for failure. This is a synthetic queue API.

- `SetVoiceQueuedPlaybackPlan(handle, pointer, count)` atomically narrows
  and replaces the finite loop plans of 1..4 distinct still-pending
  records. The input is a contiguous readable array of exact 32-byte
  `<8I` records: zero-based pending index, original-source first and
  exclusive last frame, new relative loop start/end, finite additional
  wraps, and two reserved zero DWORDs. Three zero loop fields clear the
  loop; otherwise the new loop must fit the newly selected interval and
  wraps must be 1..0xfffffffe. Full-width count and complete descriptor
  array, distinct indices, reserved fields and syntax are validated
  before synchronizing. At the one reached boundary, each addressed
  record must still be pending and the new interval must lie within its
  retained source interval; even the final invalid record rejects the
  whole edit. Ordinary elapsed playback (including promotion) is not
  undone. Old loops may be replaced or cleared even if they would
  prevent separate trimming. PCM slices, original format and extent,
  tag and FIFO order are retained; current playback and unrelated
  records are not edited. Return 1 on success, 0 on failure; no partial
  publication or restoration of previously trimmed samples.

- `GetVoiceQueueState(handle, output, size)` synchronizes once and
  returns a non-consuming, fixed 96-byte metadata snapshot. The low
  DWORD of size must be 96. The complete writable range and voice handle
  are validated before synchronization. The 16-byte header contains
  four little-endian DWORDs: active (0 or 1), pending count (0..4,
  excluding current), active loop start and exclusive loop end
  (both zero when not wrapping). At offset 16 the current-buffer record
  contains QWORD tag, DWORD source-frame length, DWORD remaining wraps
  (0xffffffff unbounded, zero without wrapping). It is all zero while
  idle, even when GetVoiceState still describes a completed or stopped
  buffer. Four 16-byte records at offsets 32, 48, 64 and 80 contain
  QWORD tag, DWORD source-frame length, and reserved DWORD zero for
  pending buffers in FIFO order. Unused records are zero-filled. A
  zero tag is not an absence sentinel; the active and count fields
  disambiguate it. Completion, flush, replacement and cancellation
  update the snapshot at the same clock boundary as the existing
  voice state. The query neither consumes completion records nor
  modifies playback beyond the normal elapsed-time synchronization.
  It returns 1 on success, 0 with no output or synchronization on
  invalid arguments. No PCM payload or native audio API is exposed.
- `GetVoiceSourceFormats(handle, output, size)` exposes the original
  admission metadata of the current and pending PCM buffers without
  retaining original source sample bytes. The mixer still stores stereo
  signed-16 PCM. The low DWORD size is exactly 168 bytes: two little-endian
  DWORDs (current present 0/1, pending count 0..4), followed by five
  32-byte records (current, then four pending FIFO slots). Each record
  contains QWORD tag, DWORD source-frame length, DWORD original channel
  count, DWORD original sample bytes, DWORD encoding (1 unsigned 8-bit,
  2 signed integer, 3 IEEE binary32/64), DWORD layout (1 interleaved,
  2 planar), DWORD reserved zero. Absent and unused slots are all zero.
  Each validated admission attaches one immutable format; lookahead,
  resampling and loop traversal leave it intact and promotion carries
  the pending record into the current slot. Flush, replacement, stop,
  completion and release remove the corresponding live records. Sample
  rate remains a voice-wide control, not a per-buffer field. The
  query validates the complete writable span and handle before one
  synchronization; invalid requests return 0 without output or sync.
  Success returns 1 without consuming completion records. This is
  synthetic metadata, not a native audio descriptor or codec API.
- `SetVoiceAutomationProfile(handle, address, size)` replaces the
  four independent voice envelope targets at one reached output-frame
  boundary. The low DWORD size is exactly 48 bytes: five unsigned
  DWORDs (master Q16 target, duration, left and right Q16 targets,
  channel duration), four signed DWORDs (LL, LR, RL, RR coefficients),
  then three unsigned DWORDs (matrix duration, source rate Hz, rate
  duration). Gains must be 0..65536, coefficients -65536..65536, rate
  8000..96000 and each duration 0..480000. Unlike legacy scalar gain
  clamping, out-of-range profile constituents are rejected. Validate
  the live handle and complete readable record and freeze all four
  targets before synchronizing once. Each starts from its reached
  value, settles immediately for zero duration or an equal target,
  and otherwise retains its independent output-frame ramp. Returns
  1 on success, 0 on invalid handle, span or constituent without
  synchronization or partial change. The existing 88-byte automation
  snapshot observes the result; scalar setters can still retarget
  their individual envelope. Do not edit the queue, routing, device
  envelope, source format, position or pause state except for ordinary
  elapsed playback. No physical audio endpoint is involved.
- `GetVoiceAutomationState(handle, output, size)` reports the
  four independent voice envelopes at a single output-clock boundary.
  The low DWORD size is exactly 88 bytes. The first QWORD is the
  absolute number of output frames rendered (the index of the next
  frame). At offset 8 are three DWORDs: current master gain, target
  gain and remaining output frames. At offset 20 are five DWORDs:
  current left/right gains, target left/right gains, remaining frames.
  At offset 40 are eight signed DWORDs (current LL, LR, RL, RR
  followed by their four targets) and an unsigned remaining-frame
  DWORD. At offset 76 are the current source rate, target rate and
  remaining output frames as three DWORDs. Gains and coefficients
  retain their Q16.16 units, rates are in Hz. Inactive envelopes
  report target equal to current and zero remaining frames.
- `GetVoicePlaybackHorizon(handle, output, size)` observes the
  complete admitted current/pending source distance and the earliest
  drain boundary if the captured playback controls remain unchanged.
  The size is exactly 40 bytes (full-width argument). The little-endian
  layout is QWORD next output-frame index, DWORD flags (bits 0–3 as
  in VoiceState: active, paused, looping, delayed; bit 4 = unbounded
  source, bit 5 = unbounded output), DWORD pending count, DWORD
  fractional remaining-source numerator, DWORD denominator (48000),
  QWORD whole remaining source frames, QWORD remaining output frames.
  Subtract the current rational cursor from the retained play length,
  add each finite future loop traversal and entire pending interval
  including its loop plan. An idle/stopped voice reports zero
  distances regardless of retained controls. Infinite current loops
  report all-one QWORD source and output distances and zero fractional
  numerator; a paused active finite voice reports its exact source
  distance but an all-one output distance. Finite source distance is
  split into quotient/remainder rather than packed into a potentially
  overflowing source-unit QWORD. The finite output distance includes
  the remaining start gate and integrates the quantized rate ramp
  as it elapses during that gate. An arithmetic upper bound and
  monotone search find the first sufficient interval, even for maximum
  finite repeat counts; no simulation of future PCM is performed.
  Validate the handle, exact size and complete nonwrapping writable
  span before synchronizing once. Return 1 without consuming completion
  records, 0 on invalid arguments without sync, or 0 without publication
  if the synchronized frame index is outside the QWORD domain. The
  prediction is relative to that instant, not an absolute deadline
  across future queue edits, seeks, pauses or rate changes. No host
  audio or wall-clock data is used.
- `GetDeviceAutomationState(output, size)` returns a 24-byte record:
  QWORD output boundary, DWORD current gain, target gain, remaining
  output frames and reserved zero DWORD. It works even with no
  voices. Both queries check the exact writable guest span (including
  an unaligned span) before synchronizing once; the voice query also
  checks the handle. Success returns 1. Invalid arguments return 0
  with no synchronization or output; a synchronized boundary
  outside the QWORD domain returns 0 without publishing a record.
  These snapshots reflect immediate setters, retargets, completion
  and idle/paused/delayed/bulk clock advances. They neither consume
  completions nor alter automation or playback beyond ordinary clock
  synchronization; no hardware endpoint or audio API is added.
- `SetVoiceLoopCount(handle, repeats)` limits the number of future
  end-to-start wraps in an active looping buffer. Counts are full
  integers from 0 to 0xfffffffe; invalid handles/counts fail before
  synchronization. After rendering to the current guest time, the voice
  must still be active and have wraps enabled. A valid change returns 1
  without moving the cursor or phase. Zero disables future wraps
  immediately: playback continues from the current cursor through the
  full remaining buffer, without a false completion or rewind. Positive
  counts decrement once per actual wrap. After the last wrap the loop
  flag clears and playback continues from loop start through the original
  suffix, completing the buffer only at its true end. Pending buffers
  can be added behind a finite loop. The synchronous linear and box
  filters look ahead across the same finite sequence, including the
  final tail and next queued buffer, without consuming wraps.
  `VoiceLoopCount(handle)` synchronizes and returns the remaining wraps
  (0 while unlooped or idle, 0xffffffff for the original unbounded loop,
  0xffffffffffffffff for an unknown handle without synchronization).
  A finite count may be retargeted while wrapping remains enabled;
  zero cannot be changed back without submitting a new looping buffer.
  Seeking or region changes do not consume wraps. A replacement or
  stop clears the old count; pausing or delaying playback does not.
  Whole source crossings, including repeated frames, contribute to the
  lifetime consumed count. A bulk clock jump computes wrap consumption
  arithmetically and still reports the exact output-clock completion
  boundary. Both imports are opt-in synthetic services.
- The mixer sums active, unpaused voices with symmetric integer rounding and
  saturates to the 16-bit range instead of wrapping; frames with no playing
  voice are silent. While wraps remain enabled, a looping voice wraps to the
  start of its selected interval and its position stays inside the buffer.
- The capture buffer keeps the latest two seconds of mixed frames. Frames older
  than that are counted but not produced, so a large jump in guest time does
  not require mixing one frame per elapsed sample.
- `GetDeviceCaptureRange(pointer, size)` synchronizes and writes
  exactly two little-endian QWORDs (size low DWORD must be 16):
  the inclusive absolute first retained frame and exclusive
  rendered-end frame. Empty capture is (0,0). Absolute positions
  do not wrap with the older DWORD FramesRendered import.
  `ReadDeviceCapture(first, frames, pointer)` takes an absolute
  QWORD start and low DWORD count of 1..96,000 frames. It writes
  exactly count*4 bytes of the interleaved stereo s16 mixed
  capture, including silence, using the existing output gain and
  saturation. Both return one on success, zero on failure.
  Invalid/overflowing arguments and incomplete writable spans are
  rejected before synchronization; an expired or future interval
  after synchronization fails without writing. The full requested
  interval must be retained, never silently truncated, and repeated
  reads do not consume frames or completion records. The query
  does not reserve the range: time advancing between calls can
  expire the old prefix. No host recording or playback is accessed.

- `SetMixBusCaptureEnabled(bus, enabled)` enables or disables an
  independent observation history for one of the four existing buses.
  Both arguments are low DWORDs, the bus is 0..3, and enabled is exactly
  0 or 1. Synchronize before changing the setting; the first enable
  begins with an empty range at the current absolute frame boundary.
  Repeated enable is idempotent; disable discards that bus history.
  All buses are disabled initially. Neither routing, envelope progression,
  source consumption nor the device capture changes with observation.
  `GetMixBusCaptureRange(bus, pointer, size)` uses the same exact
  16-byte inclusive/exclusive QWORD range as the device capture.
  `ReadMixBusCapture(bus, first, frames, pointer)` takes an absolute
  QWORD first frame and a low DWORD count of 1..96,000. Each output
  frame is two signed little-endian DWORDs (8 bytes), the actual
  rounded but **unclipped** post-bus-matrix/gain contributions before
  device routing/gain/saturation, including silence. Each enabled bus
  retains at most 96,000 frames (768,000 bytes), with the same bulk
  clock-skip policy as device capture. The query/read fails on disabled
  buses; invalid arguments and incomplete writable spans are rejected
  before synchronization. Expired/future intervals fail without writing.
  These synthetic observations are non-consuming and are not a host audio
  input, monitoring device or new mixing route.

- `--audio-wav out.wav` writes the capture as 16-bit PCM WAV with the project's
  own writer in `xpider_emu/wav.py`. There is no codec other than PCM, no
  band-limited resampling, no effects, no device enumeration and no hardware.

## Synthetic controller device

- `--input` enables an `input.dll` endpoint with four controllers; controller 0
  starts connected and the others start disconnected. Each has a 32-bit button mask, two
  8-bit triggers and four signed 16-bit stick axes.
- The state is driven by a timeline keyed on guest time, not on host events:
  `--input-script FILE` reads lines of `tick controller key=value ...` where
  `tick` is in microseconds, `buttons` accepts names such as `a+b` or a numeric
  mask, `lt`/`rt` are triggers and `lx`/`ly`/`rx`/`ry` are stick axes. Lines
  are sorted by tick and applied in order as the guest executes; ties preserve
  file order. `connected=1` connects that controller and `connected=0`
  disconnects it. While disconnected, its state is hidden from the guest;
  updates still latch, so reconnecting reveals the latest scripted state.
  For example, `1000 1 connected=1 buttons=b` connects controller 1 with
  the B button held at guest microsecond 1000.
- `GetControllerCount()` reports connected controllers,
  `GetControllerState(index, pointer)` writes the 16-byte state (u32 buttons,
  u8 triggers, four s16 axes, two reserved bytes) and returns 1, and
  `GetControllerButtons(index)` returns the mask alone. An unknown or
  disconnected controller and unreadable guest memory return 0.
- The same explicit `--input` opt-in now accepts the named
  [XInputGetState](https://learn.microsoft.com/windows/win32/api/xinput/nf-xinput-xinputgetstate)
  import from `xinput1_4.dll`, `xinput1_3.dll` and `xinput9_1_0.dll`.
  It exposes the existing four synthetic slots through the public
  [XINPUT_STATE](https://learn.microsoft.com/windows/win32/api/xinput/ns-xinput-xinput_state)
  shape: exact 16-byte `<IHBBhhhh` record with a DWORD packet number,
  WORD buttons, independent byte triggers and four signed stick axes
  (no synthetic pad or extra bytes). Only the documented XInput
  button bits are reported; reserved/high bits are zero. Axes are
  the raw values, not the optional filtered view. The independent
  32-bit packet number starts at zero per slot and increments once
  per scripted or explicit update that changes the projected visible
  state, including connection/disconnection; it wraps modulo 2^32.
  Hidden/reserved-button changes, calibration, repeated polls and
  motor changes do not advance it. The entire writable output and
  low-DWORD slot 0–3 are checked before timeline synchronization.
  The return is a DWORD status, 0 on success, 1167 for disconnected
  slots and 87 for invalid arguments in this checked subset.
  Failure leaves the output untouched, and neither success nor failure
  changes the thread's last error. Queries do not drain any FIFO.
  All three import names (and repeated IAT entries) share the same
  virtual device and packet numbers.
- The same three DLL names also accept the named
  [XInputSetState](https://learn.microsoft.com/windows/win32/api/xinput/nf-xinput-xinputsetstate)
  import. Its input record is exactly two little-endian WORD motor
  levels (left, right), as in XINPUT_VIBRATION. The complete readable
  four-byte span and low-DWORD slot 0–3 are checked before the timeline
  advances. The record is snapshotted without writing it, including
  when read-only or unaligned. The call returns 0 for a connected slot,
  1167 for a disconnected slot and 87 for invalid arguments. It shares
  the existing virtual motor state and transition capture/FIFO with
  SetControllerVibration; either ordinary setter cancels a prior
  one-shot motor deadline, disconnect resets both levels, duplicates
  produce no extra transition, and motor writes do not themselves
  advance input packet revisions (due scripted changes still apply).
  No return path changes last error.
- The same aliases accept the named
  [XInputGetCapabilities](https://learn.microsoft.com/windows/win32/api/xinput/nf-xinput-xinputgetcapabilities)
  query for a connected slot. Its flags argument is a DWORD: zero
  or XINPUT_FLAG_GAMEPAD (1) are accepted; other low-DWORD values
  return 87. The slot and complete writable output are validated
  before synchronizing. A connected slot receives exactly 20 bytes
  in the public [XINPUT_CAPABILITIES](https://learn.microsoft.com/windows/win32/api/xinput/ns-xinput-xinput_capabilities)
  layout: type and subtype 1 (gamepad), optional feature flags zero,
  supported buttons 0xf3ff, both trigger capability bytes 0xff and
  four stick and two motor resolution masks 0xffff. These are fixed
  capability masks for the synthetic gamepad, not live readings or
  physical force-feedback, wireless, audio or accessory declarations.
  The record is independent of raw readings, calibration, packet
  number and current motor levels. The query returns 0 on success,
  1167 for disconnected slots and 87 for invalid arguments.
  Failure leaves the output untouched, and the query neither drains
  queues nor changes last error.
- Named [XInputEnable](https://learn.microsoft.com/windows/win32/api/xinput/nf-xinput-xinputenable)
  is supported only through 1.3 and 1.4, not the [reduced 9.1.0 API](https://learn.microsoft.com/windows/win32/xinput/xinput-versions).
  The shared virtual device begins enabled; its low-DWORD BOOL argument
  gates the named state projection for all aliases and the shared virtual
  motor output. Disabling synchronizes the script first, then neutralizes
  connected XInput states and stops effective motors in slot order. While
  disabled, both named and synthetic virtual motor setters retain only
  the latest requested levels, without producing output transitions.
  Reenabling exposes current raw inputs and restores the latest connected
  slot requests, including zero; disconnect clears pending requests.
  Repeated enable calls are idempotent and only actual visible XInput
  changes increment its independent DWORD number. Raw/calibrated packets
  and button queues continue independently; capabilities and connection
  status remain available. No native focus integration, physical vibration,
  HID driver, ordinal imports or full XInput support is claimed.
- Named [XInputGetKeystroke](https://learn.microsoft.com/windows/win32/api/xinput/nf-xinput-xinputgetkeystroke)
  is likewise limited to 1.3 and 1.4. The subset reports digital
  button, trigger and discrete stick-direction transitions via the public
  [eight-byte record](https://learn.microsoft.com/windows/win32/api/xinput/ns-xinput-xinput_keystroke)
  (WORD virtual key, zero WORD Unicode, WORD flags 1/2 or opt-in 5, BYTE user,
  zero HID byte). Public VK_PAD values follow the
  [SDK header](https://github.com/microsoft/win32metadata/blob/main/generation/WinSDK/RecompiledIdlHeaders/um/Xinput.h).
  A shared 256-record FIFO orders by actual timeline application;
  within one change releases precede presses in ascending virtual-key
  order. Oldest records are dropped on overflow, with a saturating host
  loss count. A specific slot consumes its oldest record without
  disturbing intervening records from other slots; low DWORD 0xff
  consumes the oldest available from any slot. A complete writable
  eight-byte span and reserved low DWORD zero are required before
  synchronization; success consumes only after writing. Invalid
  arguments return 87, disconnected specific slots 1167, and empty
  queues (including wildcard with no connected slots) 4306.
  All failures preserve output and thread last error. Disconnect drops
  that slot's unread records; disable clears pending keystrokes and
  suppresses further ones until reenable reports current active keys
  as fresh presses. The raw synthetic FIFOs remain independent.
  The two trigger keys are active above raw byte value 30. Each stick
  contributes at most one cardinal or diagonal key, classified by
  independently comparing signed X/Y against its symmetric raw threshold
  (left 7849, right 8689); exact threshold values are neutral and
  positive Y is up. These are deterministic synthetic per-axis regions
  using SDK threshold magnitudes, not a claim about native radial or
  device-specific behavior. Direction changes release the previous key
  before pressing the new one; changes within one region do not create
  new edges or restart the held-key timer. Optional calibration affects
  neither the thresholds nor the key FIFO.
- The synthetic `input.dll!SetXInputKeyRepeat(delay, period)` opt-in
  accepts two low DWORD virtual microsecond durations, each 1..10,000,000,
  or zero/zero to disable repeat generation (the default). Returns 1
  on success and 0 for invalid values without advancing the timeline.
  `GetXInputKeyRepeat(output)` writes the exact two DWORD configuration
  without synchronization; a bad output returns 0. Changing a valid
  configuration first processes due events with the previous policy,
  then restarts timers for currently visible held keys without creating
  any new edge; setting the same policy does not restart them. Each
  subsequent held key gets its first repeat at press tick + delay and
  further repeats at period intervals. Repeats use public KEYDOWN|REPEAT
  flags (5) with zero Unicode/HID. The scripted transitions at a tick
  precede repeats at that same tick; simultaneous repeats order by
  slot and ascending virtual key. A direct update takes effect after
  synchronization to its current tick. Release/disable/disconnect
  cancel pending timers; reenable/reconnect treat visible keys as newly
  pressed. No already-due repeat is replayed if the virtual clock moves
  backward. The FIFO retains only its newest 256 events and counts
  all dropped events using arithmetic catch-up, without walking a huge
  time jump. Repeats do not change raw or calibrated packet, button or
  named XInput state revisions. This is purely a synthetic timing
  policy, not native timing, real HID input, host hooks or physical
  controller interaction.
- Synthetic `input.dll!GetXInputRepeatSchedule(address, size)` writes
  one exact 1,176-byte observation of the virtual held-key schedule.
  The low DWORD size must equal that extent; the entire writable span
  is checked before observing the clock or processing due events. A
  24-byte `<Q4I>` header contains the observed virtual tick, repeat
  delay, repeat period, active entry count and XInput enabled flag.
  Up to 72 packed `<IHHQ>` records contain slot, VK_PAD key, reserved
  zero and next absolute virtual microsecond deadline, sorted by slot
  and key; unused records are entirely zero. A successful observation
  returns one after one synchronization and never dequeues the FIFO,
  changes requested timers or alters packet revisions except for normal
  due events. Disabled repeat or XInput yields an empty schedule; a
  clock or outstanding deadline outside unsigned QWORD range returns
  zero without publishing a partial record. Already processed virtual
  events are not rolled back. This is diagnostic synthetic metadata,
  not access to a physical controller or host input timing.
- Synthetic `input.dll!ReadXInputKeystrokes(index, address, capacity)`
  and `PeekXInputKeystrokes(index, address, capacity)` use the same
  shared cross-slot FIFO as named XInputGetKeystroke. Checked low DWORD
  index selects slot 0–3 or wildcard 0xff; capacity is 1..256 records.
  The entire requested writable span (eight bytes per record) is
  validated before synchronization. Return the number of oldest matching
  records published, zero for invalid arguments, empty FIFO or a
  disconnected specific slot. A peek never consumes; a read removes
  only the delivered matching positions after the complete write, so
  intervening records from other slots and unused tail bytes are
  unchanged. A rejected sink leaves the FIFO intact. Both process the
  virtual timeline once and leave raw/calibrated packet and button
  events, revisions and repeat timers independent except for due events
  produced by normal synchronization.
  `GetXInputKeystrokeStats(address, size)` requires an exact checked
  32-byte writable record: six DWORDs for total unread, unread counts
  for slots 0–3 and enabled flag, followed by QWORD lifetime dropped
  records (saturating, global). Returns one on success, zero on failure;
  synchronization precedes the snapshot and it never consumes. The
  existing disconnect/disable flushes do not count as overflow losses.
  No changes to named XInputGetKeystroke's record, errors, or hardware
  semantics; synthetic FIFO observation only.
- Named [XInputGetBatteryInformation](https://learn.microsoft.com/windows/win32/api/xinput/nf-xinput-xinputgetbatteryinformation)
  is available only through the 1.3 and 1.4 DLL aliases. The slot is
  a DWORD (0–3), and devType is a BYTE (0 gamepad, 1 headset).
  Before synchronizing the timeline the callback checks both arguments
  and the complete two-byte writable [XINPUT_BATTERY_INFORMATION](https://learn.microsoft.com/windows/win32/api/xinput/ns-xinput-xinput_battery_information)
  record. A connected slot reports type 1 (wired) for its synthetic
  gamepad or type 0 (disconnected) for its absent headset. In both
  records the level byte is deterministically zero, not a valid charge
  reading. Success is 0, disconnected controller 1167 and invalid
  arguments 87. Failures leave output untouched. This metadata is
  independent of enable, calibration and motor state; no battery
  hardware, physical headset, FIFO consumption or last-error change.


- Named [XInputGetAudioDeviceIds](https://learn.microsoft.com/en-us/windows/win32/api/xinput/nf-xinput-xinputgetaudiodeviceids)
  is provided only by the 1.4 DLL, with the fifth Win64 argument
  (capture count pointer) read from the guest stack. The synthetic
  gamepad never has a headset. On a connected slot, each supplied
  render/capture DWORD count is written as zero (no device ID);
  a nonnull buffer with positive capacity receives exactly one
  zero WCHAR. A null buffer or zero capacity is not dereferenced,
  and a nonnull buffer requires its count pointer. A count-only
  query needs a writable DWORD, not a readable capacity; an
  omitted pair needs neither pointer. These empty-output details
  are explicit synthetic conventions, not host device discovery.
- Named [XInputGetDSoundAudioDeviceGuids](https://learn.microsoft.com/en-us/windows/win32/api/xinput/nf-xinput-xinputgetdsoundaudiodeviceguids)
  is provided by the 1.3 and 9.1.0 aliases, not 1.4. The two
  required GUID outputs receive 16 zero bytes each (GUID_NULL)
  for a connected slot. Both headset queries use the low DWORD
  controller index 0–3, check complete selected readable/writable
  spans and reject overlapping output records before applying the
  timeline. Invalid arguments return 87, disconnected controllers
  1167, with outputs untouched; success returns 0. No queries
  change last error, consume events, or depend on enable, motor
  or calibration state. No actual headset, microphone, DirectSound
  or WASAPI endpoint is created, and no host identifiers are read.

- `GetControllerPacket(index, pointer)` writes a coherent 40-byte
  raw snapshot: little-endian u64 revision, u64 last-change guest tick,
  u32 connected flag (0 or 1), reserved zero DWORD, and the existing
  16-byte raw state layout (all zero while disconnected). All four
  slots start at revision and tick zero; slot zero starts connected.
  A script line or explicit device update increments the slot's
  revision once when its visible raw state or connection changes,
  even if a later line changes it back before the next poll.
  Duplicate updates, hidden changes during disconnection, dead-zone
  configuration, motor output and button-event draining do not
  advance it. The revision and original event timestamp wrap to
  their low 64 bits. Same-tick lines are distinct updates in file
  order. Successful queries return 1 for any valid slot, including
  disconnected slots, and do not consume button or packet records. Invalid
  index or unwritable full output returns 0 before advancing the
  timeline. This is a synthetic packet, not an XInput packet.
- `ReadControllerPacketEvent(index, pointer)` dequeues the oldest unread
  immutable 40-byte raw packet snapshot for a slot, with exactly the
  layout above. An event is recorded only when the revision changes,
  not for the initial state, and uses the original revision/tick and
  state after the whole update. Analog-only motion, connection changes
  and reversals at the same tick remain individually observable. A
  disconnected snapshot carries zero input data; hidden latched changes
  appear on reconnection, not as separate events. Each slot retains at
  most 256 records, dropping the oldest and incrementing a saturating
  uint64 loss counter on overflow. `GetControllerPacketEventStats(index,
  pointer)` writes a 16-byte record: u32 unread count, zero reserved
  DWORD and u64 cumulative loss. Both imports accept disconnected slots
  and validate the full writable output and slot before synchronizing.
  They return 1 on success, 0 on invalid arguments (or empty event read);
  failure does not consume any record or modify output. The packet and
  button FIFOs are independent; draining one does not drain the other
  or change the current packet. Direct change sets reject out-of-range
  raw fields before merging them, as required by the script layout.
  This is bounded guest-visible history, not host input capture.
- `SetControllerDeadZones(index, left, right, trigger)` configures an
  optional calibrated view for one of the four slots: left/right stick
  thresholds are 0..32766, and the shared trigger threshold is 0..254.
  All three start at zero and the configuration persists across disconnects.
  An invalid index or threshold returns 0 without changing configuration
  or advancing the timeline; a valid configuration returns 1 even for
  a disconnected slot. Due scripted changes are applied using the old
  configuration before recording a new calibration at the current tick.
  `GetControllerFilteredState(index, pointer)` writes a separate 16-byte
  snapshot in the existing state layout, or returns 0 for a disconnected
  slot or invalid index/output span. Values at or inside each threshold
  become zero. Outside it, the remaining interval is linearly rescaled
  to the full range, rounding magnitudes to the nearest integer (ties
  upward). The axial stage treats stick axes independently: negative magnitudes
  use endpoint 32768 and positive magnitudes 32767; triggers use 255.
  Zero thresholds reproduce raw axis values exactly. Button masks, raw
  `GetControllerState` results, raw packet and button queues and virtual
  motors are unchanged by calibration itself. Invalid output validation does not advance the timeline.
  These are synthetic endpoints, not hardware calibration or XInput.
- `SetControllerAxisCalibration(index, pointer, size)` replaces the
  calibrated view with six independent threshold/saturation pairs. The
  24-byte little-endian record is twelve u16 values (threshold, saturation
  for LT, RT, LX, LY, RX, RY, in that order). For triggers, saturation is
  1..255 and threshold is less than saturation. For sticks, saturation
  is 1..32768 and threshold is less than the smaller of saturation and
  32767. All magnitudes at/below threshold become zero; magnitudes at/above
  saturation (clamped to the signed endpoint for the current sign) reach
  the full output endpoint. In between, the remaining interval is
  linearly rescaled, rounding magnitudes nearest with ties upward.
  The default pairs are (0,255) for triggers, (0,32768) for sticks;
  the latter preserves the asymmetric signed endpoints. The legacy
  three-threshold setter replaces all six pairs and restores default
  saturation. `GetControllerAxisCalibration(index, pointer, size)`
  returns the exact current record even when disconnected, without
  synchronizing the timeline. Both require size exactly 24, a valid
  slot and the complete unaligned accessible record, and return 1 for
  success or 0 on failure; invalid records do not advance guest time.
  The setter snapshots and validates every pair before applying due
  script events and replacing the configuration. Only changes to the
  visible calibrated bytes can publish a new filtered packet; raw
  history, buttons and motors are unaffected. An optional subsequent
  radial stage is described below; neither uses host calibration.
- `SetControllerButtonMap(index, pointer, size)` replaces the filtered
  view's fourteen digital routes for one slot. The exact 28-byte
  little-endian record contains one u16 destination bit (or zero) for
  each source in increasing bit order: D-pad up/down/left/right,
  Start, Back, left/right thumb, left/right shoulder, A, B, X, Y.
  The identity map is the default. Each held source contributes its
  destination once; several sources routed to the same destination
  combine by OR, zero suppresses a source, and nonstandard raw bits
  pass through unchanged. Routing is a single projection, not recursive.
  There is no generation of button actions or change to the named
  XInput state, key FIFO, raw button history, analog calibration or
  motor requests. It affects only the existing synthetic filtered
  state/packet view. A valid setter snapshots the entire record,
  applies due script events under the previous map, then installs
  the new map and records one filtered transition if visible bytes
  changed. Disconnected slots retain the map without visible events
  until connection. `GetControllerButtonMap(index, pointer, size)`
  returns the exact configuration without advancing the timeline.
  Both require size exactly 28 and a complete checked guest span,
  returning 1 on success or 0 without publication for invalid arguments.
  No host hardware or input hook is involved.
- `SetControllerAnalogMap(index, pointer, size)` installs a six-byte
  `<2B4b` per-slot filtered analog map. The two unsigned selectors
  choose the calibrated input triggers LT=1, RT=2 or disabled=0.
  The four signed selectors independently choose calibrated LX=1,
  LY=2, RX=3, RY=4, with zero disabling an output. A negative stick
  selector negates that selected value, saturating -32768 to +32767
  instead of wrapping. Each mapped destination reads the same source
  snapshot after source-specific axial and optional radial calibration, so duplication, swapping
  and crossing stick axes do not feed back into other routes. Identity
  (1,2,1,2,3,4) is the default. `GetControllerAnalogMap` reads the
  immutable record without polling, even while disconnected. Both
  require the whole checked span and size exactly six; malformed
  records, sizes or slots fail without synchronizing. A valid setter
  applies due script events under the old map before installing the new
  one, publishing only a change to visible filtered bytes. The raw
  packet, raw XInput thresholds and key FIFO, digital mapping and motor
  state remain unchanged. No host input control or action generation.
- `SetControllerFilterProfile(index, pointer, size)` and
  `GetControllerFilterProfile(index, pointer, size)` expose a combined
  60-byte little-endian configuration record: the existing 24-byte
  calibration, 28-byte digital route map, six-byte analog map and
  a final zero u16 reserved field. Every constituent uses exactly
  the constraints and default values of the individual APIs. Size
  must be exactly 60 with no upper-bit truncation and the full span
  accessible; invalid fields (including nonzero reserved), slots
  or sizes return 0 without synchronizing or installing any field.
  A valid setter snapshots the entire configuration, applies already
  due script events under the old configuration, then replaces all
  three constituents at once, leaving the optional radial configuration
  unchanged. Only a change to the final visible
  filtered state publishes a packet; no intermediate projections
  appear, even if sequential individual setters would have emitted
  transitions. The getter returns a coherent immutable configuration
  snapshot including disconnected slots without polling. Both return
  1 on success. Existing individual setters and getters share the
  same validators and state. No raw input, XInput key/state history
  or virtual motor behavior changes; no host input or action generation.
- `SetControllerRadialCalibration(index, pointer, size)` installs
  two independent optional radial curves (left/right) on the already
  axially calibrated source stick pairs, before the analog destination
  map. The exact eight-byte little-endian record is four u16s: left
  threshold/saturation followed by right threshold/saturation. (0,0)
  disables that curve and retains every signed input value, including
  -32768; otherwise 0 <= threshold < saturation <= 32767. Triggers
  and buttons do not participate. For an enabled pair (x,y), compute
  radius R = floor(sqrt(x²+y²)*65536) using an integer square root.
  If R <= threshold*65536 the pair is zero. Otherwise the output
  magnitude increases linearly to 32767 at saturation and remains
  capped there. Each component is obtained by multiplying its original
  direction by that magnitude, composing the ratio before rounding
  nearest with ties away from zero and clamping to ±32767. In-between
  component ratio is 32767*(R-threshold*65536)/((saturation-threshold)*R);
  saturated ratio is 32767*65536/R. This is a fixed-point paired
  projection, not a physical controller response. Independent component
  rounding can quantize the final radius by a small amount.
  The getter returns the immutable record without polling, including
  disconnected slots. Exact size, complete span and both checked
  threshold/saturation pairs are required before synchronization.
  Scripted inputs due earlier use the old configuration, then one
  filtered transition is recorded only if visible bytes change.
  Raw data, raw XInput thresholds and key FIFO, motors and raw events
  remain unchanged.
- `SetControllerFilterProfileEx(index, pointer, size)` and
  `GetControllerFilterProfileEx(index, pointer, size)` add the radial
  record to the end of the existing 60-byte layout (reserved u16
  still zero), for an exact 68 bytes. All four constituents are
  validated/snapshotted before applying due events and publishing
  one final filtered projection, never intermediate changes.
  The getter is non-polling; the legacy 60-byte profile and individual
  setters retain their existing layouts and leave the radial stage
  unchanged. All four new APIs return 1 for success or 0 for invalid
  arguments; no host input hooks or action generation.
- `SetControllerAxisButtonMap(index, pointer, size)` and
  `GetControllerAxisButtonMap(index, pointer, size)` operate on ten
  little-endian pairs of unsigned WORDs (inclusive threshold, one
  standard destination button bit), exactly 40 bytes. In order:
  left/right triggers, then positive/negative directions of left X,
  left Y, right X, right Y. (0,0) disables a route; otherwise thresholds
  are 1..255 for triggers, 1..32767 for positive sticks and 1..32768
  for negative sticks. Evaluate the final calibrated, radial and
  routed analog outputs, not the raw sources. All active destinations
  are ORed into the already mapped digital buttons; no second digital
  remap or separate generated device event; without supplemental
  release thresholds this is a single-boundary comparison. Multiple
  sources holding one bit produce one edge when it first appears or
  finally disappears. The state and associated filtered packet/edge
  FIFOs reflect the result. Raw inputs, named XInput, opaque bits and
  motor requests remain independent. All routes default disabled.
  The getter is non-polling; validation precedes synchronization, and
  due samples use the prior map. Disconnection hides the result but
  retains the configuration and latched raw inputs.
- `SetControllerFilterProfileV3(index, pointer, size)` and
  `GetControllerFilterProfileV3(index, pointer, size)` append the
  40-byte axis-button map to the 68-byte extended profile for exactly
  108 bytes. Validate all five constituents before synchronizing and
  publish at most one final projected transition; both older profiles
  and their setters leave this new map unchanged. The new getters
  return immutable configuration even for disconnected slots.
- `SetControllerResponseCurves(index, pointer, size)` and
  `GetControllerResponseCurves(index, pointer, size)` operate on a
  72-byte little-endian array of 18 DWORDs: three Q16 output magnitude
  knots per source axis in LT, RT, LX, LY, RX, RY order. The knots
  correspond to normalized input magnitudes 1/4, 1/2 and 3/4; endpoint
  knots are fixed at 0 and 65536. Each triple must be nondecreasing
  and within 0..65536. Default (16384,32768,49152) is bit-exact identity.
  Apply the curve after individual axial and paired stick radial
  calibration but before analog routing, and before final axis-to-button
  projection. For magnitude m and sign-dependent limit L (255, 32767
  or 32768), take segment j=min(3,floor(4m/L)), remainder r=4m-jL.
  With endpoint-extended knots K, output magnitude is the nearest
  integer to (K[j]*(L-r)+K[j+1]*r)/65536 (ties upward); retain
  the original sign. No host input, time smoothing or additional
  event generation; raw/XInput state and motor history are independent.
  Exact spans, all six curves and index are validated before polling;
  due scripted updates use old settings, then a single final filtered
  transition is published if the bytes changed. The getter is non-polling.
- `SetControllerFilterProfileV4` and `GetControllerFilterProfileV4`
  append that 72-byte record to V3 for exactly 180 bytes. All six
  constituents validate before one installation; previous profiles
  and individual setters leave the new stage unchanged. All four
  APIs return 1 on success, 0 on invalid arguments.
- `SetControllerAxisButtonReleaseThresholds(index, pointer, size)`
  and `GetControllerAxisButtonReleaseThresholds` admit exactly 20
  bytes (ten little-endian WORDs in the axis-button map order).
  Zero selects the existing inclusive press threshold for release,
  and a nonzero value must be at most that route's press threshold
  (disabled routes require zero). An inactive direction activates
  at or above its press threshold. An active direction stays held
  at or above its selected release threshold and clears below it.
  Track each of the ten independent directions, not the combined
  button bit; a second route or digital button can hide an edge
  without losing that direction's own state. The routed calibrated
  magnitudes are used, not raw input. Latches update once per
  scripted or configuration transition, not during repeated reads.
  Disconnection clears them but retains configuration and raw
  latched values; reconnection uses the press threshold. A changed
  route or release threshold resets only its latch before the
  final projection. Legacy map or V3/V4 profile updates clear the
  supplemental release value for changed routes and keep it for
  identical routes; earlier profiles preserve the axis map and its
  supplemental thresholds. Other calibration stages evaluate the
  existing latch against the newly projected magnitude.
- `SetControllerFilterProfileV5` and `GetControllerFilterProfileV5`
  append those 20 bytes to the 180-byte V4 for exactly 200 bytes.
  Validate all seven configuration constituents together (release
  thresholds against the new map) before polling. Due script
  changes see the old configuration, then publish at most one
  final filtered packet/merged edge. Both new getters are
  non-polling and valid for disconnected slots; setters and
  getters return 1 for success or 0 for invalid index, size, span
  or configuration. This is solely a synthetic filtered projection;
  raw packets, raw buttons, named XInput and motors are unaffected.
- `SetControllerFilterBank(mask, pointer, size)` installs any nonempty
  subset of four V5 profiles at one shared guest tick. The exact
  800-byte array contains four 200-byte records in slot order.
  The mask is strictly 1..15; all 800 source bytes must be readable
  even if only one slot is selected. Validate and freeze all seven
  constituents of every selected profile, including reserved fields,
  before polling; unselected record contents are ignored. Advance
  due script changes under the old bank at one tick, replace every
  selected configuration, then publish at most one final filtered
  packet and merged edge per selected slot in slot order. Legacy
  latch reset/retention rules apply; unselected configuration and
  independent raw/XInput/motor histories are not edited.
  `GetControllerFilterBank(pointer, size)` writes the exact 800-byte
  bank (all four slots, including disconnected ones) without polling
  and with no modification on invalid output. Both calls return 1
  for success and 0 for invalid mask, size, span or selected profile.
  No host input or action generation is introduced.
- `GetControllerFilteredPacket(index, pointer)` returns a separate
  coherent 40-byte calibrated snapshot in the same header and payload
  layout as the raw packet. Its revision and last-change tick start at
  zero and advance only when visible **calibrated** bytes or connection
  change. Raw motion within a dead zone can therefore advance only
  the raw revision; changing calibration can advance only the
  calibrated revision. Duplicate or no-effect changes and hidden
  latches do not emit events; reconnection uses the current calibration.
  Every scripted update and valid calibration (axial or radial), response-curve, analog-map, button-map, axis-button-map, release-threshold or profile change records at most
  one filtered transition at its original or current guest tick.
  `ReadControllerFilteredPacketEvent(index, pointer)`,
  `ReadControllerFilteredPacketEvents(index, pointer, capacity)` and
  `GetControllerFilteredPacketEventStats(index, pointer)` drain or
  inspect an independent per-slot FIFO of up to 256 immutable snapshots.
  The same uint64 revision/tick wrapping, saturating overflow counts,
  checked complete writable spans, batch capacity and no-dequeue-on-
  failed-write rules apply. Disconnected snapshots and queues can be
  queried. Raw packets, button events and motor output are unaffected
  by draining the filtered stream; later calibration never changes
  previously recorded bytes. The filtered stream remains independent
  from the raw XInput state projection.
- `ReadControllerFilteredButtonEvent(index, pointer)`,
  `ReadControllerFilteredButtonEvents(index, pointer, capacity)` and
  `GetControllerFilteredButtonEventStats(index, pointer)` mirror the
  raw button edge ABI below for the **mapped** digital mask only.
  Each slot has a separate 256-record FIFO and saturating lifetime
  loss count. A valid script/update, connection change or complete
  filter installation emits one edge only if the visible mapped
  mask changes; pressing another source routed to an already held
  destination does not duplicate that edge. Opaque raw bits pass
  through, disconnected masks are zero and hidden latches reappear
  under the current map on reconnect. Due script lines precede a
  guest map change at the same tick. Analog motion emits a digital
  edge only when the opt-in axis-button routes change the final mask;
  unchanged maps and XInput output gating do not emit digital edges.
  Identical 16-byte `<QII>` records and `<IIQ>` stats, checked
  complete capacities and exact prefix writes preserve independent
  raw button, raw/filtered packet and XInput keystroke queues.
  The Python device exposes `filtered_button_events(index)` and
  `filtered_button_event_stats(index)`; this is not host input.
- `GetControllerDeviceSnapshot(pointer, size)` is a synthetic
  input.dll query for all four controller slots and their three
  existing projections at one observation boundary. Its exact
  400-byte little-endian record starts with a 16-byte header:
  QWORD observation tick (wrapped to uint64), DWORD connected-slot
  mask (bits 0–3), DWORD XInput enabled flag (0 or 1). Then four
  96-byte records in slot order each contain the unchanged 40-byte
  raw packet, 40-byte filtered packet and 16-byte XINPUT_STATE
  projection. Disconnected slots retain the respective packet
  identities with zero state bytes and receive a zero XINPUT_STATE;
  connected slots use the named XInput semantics, including the
  neutral state when disabled and its separate DWORD revision.
  Validate the low DWORD size (exactly 400) and complete writable
  span before reading the clock or applying due script events.
  The clock is sampled once, every due transition is applied at its
  original tick, and the snapshots are assembled without another
  poll or dequeue. Returns 1 on success, 0 on invalid arguments/span;
  neighboring bytes remain untouched. This is a guest-only coherent
  observation, not host input sampling or a hardware driver.
- `ReadControllerButtonEvent(index, pointer)` dequeues the oldest unread
  effective button transition into a checked writable 16-byte record
  (little-endian u64 guest tick, u32 newly pressed bits, u32 newly released
  bits). The initial visible mask is zero. Each script line or explicit
  device update produces at most one transition, after merging its fields;
  same-tick script lines retain file order. Releasing and pressing between
  polls is not lost merely because the final state is unchanged. Duplicate
  masks and analogue-only updates produce no record. While disconnected the
  visible mask is zero: a disconnect releases held buttons and a reconnect
  presses the currently latched buttons. The queue is still readable while
  disconnected. Records use the low 64 bits of the original event tick.
  Each of the four controllers retains up to 256 unread records. On overflow
  the oldest is discarded; a per-controller lifetime counter saturates at
  the largest u64. `GetControllerButtonEventStats(index, pointer)` writes
  pending count (u32), zero reserved DWORD, and cumulative overflow loss
  (u64), without consuming an event. Both calls return 1 on success,
  0 for an invalid index or output span; an empty event read also returns
  0. Failed output validation neither advances the timeline nor consumes
  records, and an empty read leaves the output untouched. The Python
  device can inspect unread records using `button_events(index)` and
  overflow loss using `button_events_dropped(index)`. The queue is
  synthetic and independent of virtual motor output.
- `ReadControllerPacketEvents(index, pointer, capacity)` and
  `ReadControllerButtonEvents(index, pointer, capacity)` drain up to
  the requested capacity (1..256 records) from the respective FIFO.
  The output uses the exact single-record layout, consecutively without
  padding (40 or 16 bytes per record). Both calls return the number of
  records delivered, from 0 to capacity. The entire requested writable
  capacity is checked before synchronizing the timeline, even if the
  queue is empty or contains fewer records. Only the returned prefix is
  written, in one write before any dequeue. Invalid arguments or an
  empty queue return 0 and do not write or dequeue; unused capacity is
  untouched. Previously due scripted updates can still be applied on a
  valid empty read. Overflow counters and current raw snapshots are not
  reset, and both FIFOs remain readable for disconnected slots.
- For each of the raw and filtered packet and button FIFOs, the matching
  `PeekController[Filtered]PacketEvents` and
  `PeekController[Filtered]ButtonEvents(index, pointer, capacity)`
  use the same checked 1..256-record layout and return count as the
  consuming operations, but never dequeue. The corresponding
  `AcknowledgeController[Filtered]PacketEvents` and
  `AcknowledgeController[Filtered]ButtonEvents(index, pointer, count)`
  snapshot the entire readable expected prefix (1..256 records, including
  reserved bytes) before synchronizing. They return 1 and consume exactly
  that prefix only if every record equals the current unread prefix;
  otherwise return 0 and consume nothing. A newly appended tail is fine,
  but an unmatched or missing prefix is rejected. Valid requests may
  synchronize scripted changes and cause the normal overflow accounting.
  The supplied record bytes are never modified. The comparison is by
  value, not a unique persistent event token after wrap or repetition.
  Slots and the four projections remain independent, including while
  disconnected; no change to XInput or motor queues.
- `SetControllerVibration(index, left, right)` sets two virtual motor
  levels, each a full integer from 0 to 65535. `GetControllerVibration(index,
  pointer)` writes both levels as two consecutive little-endian u16
  values, left then right, to a checked writable four-byte span. Both calls
  return 1 on success, 0 on invalid or disconnected controllers, out-of-range
  levels or invalid output pointers. All motors start at zero. Disconnecting
  stops the motors at the scripted disconnect tick; reconnecting never
  resumes them, even though the input state remains latched.
- `SetControllerVibrationFor(index, left, right, duration)` introduces
  a bounded one-shot virtual motor request. Each controller independently
  stores an absolute expiration tick (`request_tick + duration`),
  where the full duration is 1..10,000,000 guest microseconds; the
  full motor arguments retain the 0..65535 bounds, and the slot
  must be 0..3. Validate malformed arguments and nonwrapping QWORD
  deadline before synchronization. A valid request replaces its
  previous deadline at the synchronized boundary; renewing the
  same levels does not generate an extra transition. A zero pair
  is a valid timed silent request. Ordinary synthetic and named
  XInputSetState calls cancel the deadline and set an indefinite
  request, and disconnection clears both request and deadline.
  XInputEnable gates only the effective motor outputs; timed
  requests continue to expire while disabled, so reenabling
  cannot restore an expired request. Expiration clears request
  and effective levels, producing a stop transition only if
  the effective pair changes. Bulk polls apply expirations at
  the exact deadlines in deadline/slot order, before same-tick
  scripted changes and current guest actions. No input revisions
  or button/keystroke histories are altered by motor expiration.
- `GetControllerVibrationSchedule(index, pointer, size)` checks the
  exact 32-byte writable span and low-DWORD size before polling.
  A connected slot receives `<QQ4H2I`: observation tick, absolute
  deadline (zero if indefinite), requested left/right and
  effective left/right, flags (bit 0 timed, bit 1 XInput enabled),
  and reserved zero. A valid query synchronizes once, never
  dequeues the transition capture, and accepts only QWORD
  observation ticks. Both new synthetic calls return 1 on
  success and 0 on invalid or disconnected slots, with no
  partial record on failure. No physical motors are driven.
- `SetControllerVibrationSequence(index, pointer, count)` replaces
  one slot's request with a finite sequence of 1..32 consecutive
  eight-byte `<IHH` records (duration in guest microseconds, left
  and right motor levels). Each duration is 1..10,000,000; the entire
  readable span, low-DWORD count and nonwrapping cumulative QWORD
  deadline are checked before synchronization, and future records
  are copied rather than referenced. A zero pair is a silent segment.
  The first starts at the synchronized tick. At each boundary the next
  pair takes effect, or the request stops at the final boundary.
  Bulk polls process every due boundary in chronological/slot order
  before same-tick script changes; identical effective levels do not
  produce duplicate events. XInputEnable gates output, not sequence
  time; reenable exposes only the then-current segment. A replacement
  sequence, ordinary/timed motor request or disconnect clears the
  previous sequence. No loops, host timers or physical output.
- `GetControllerVibrationSequenceState(index, pointer, size)` checks
  an exact writable 48-byte record and low-DWORD size before one
  synchronization. The `<3Q2I4H2I` layout is observation tick,
  next and final absolute boundaries, zero-based segment ordinal
  and original count, requested and effective left/right pairs,
  flags (bit 0 active sequence, bit 1 XInput enabled), reserved zero.
  The four sequence-only fields are zero when inactive; current
  motor pairs still describe legacy requests. The existing 32-byte
  schedule reports the current segment deadline and is unchanged
  for ordinary requests. Both calls return 1 on success, 0 for
  invalid/disconnected slots; observation does not consume events.
- `SetControllerVibrationBank(mask, pointer, size)` is a synthetic
  four-slot one-shot/indefinite request interface. A nonzero four-bit
  selection mask and exact full 32-byte size select four fixed slot
  records of eight bytes each (`<IHH`: duration in guest microseconds
  and left/right motor words). Unselected records must be all zero.
  Zero duration selects an indefinite request; 1..10,000,000
  selects a bounded one-shot. The complete readable source, all
  selected records and nonwrapping QWORD deadlines are validated
  before one synchronization. After due script and motor transitions,
  all selected slots must be connected; otherwise no direct request
  is changed. Successful publication replaces every selected request
  and cancels its old sequence/deadline at the same tick, installing
  requests before emitting changed effective levels in slot order.
  Unselected slots retain their own requests and sequences apart from
  ordinary elapsed virtual time. Disabled XInput gates only output,
  not the shared request boundary or deadline progression.
- `GetControllerVibrationBank(pointer, size)` checks the complete
  writable 176-byte span and exact size before one synchronization.
  The `<QII` header is observation tick, connected mask and enabled
  (0 or 1). Four 40-byte `<2Q2I4H2I` records in slot order contain
  next/final deadlines, sequence ordinal/count, requested left/right,
  effective left/right, flags (bit 0 timed, bit 2 sequence), and a
  reserved zero. A one-shot repeats its deadline in both fields and
  has zero ordinal/count. An indefinite or inactive request has both
  deadlines and ordinal/count zero. Disconnected slots are all-zero
  records; the header distinguishes them from connected idle slots.
  Neither operation consumes event captures or alters input revisions.
  Both return 1 on success, 0 on invalid records/spans or tick range;
  no partial request or output publication. No physical motors.
- The Python device's `vibration_events()` returns an immutable snapshot of the
  latest 256 effective transitions as (guest tick, index, left, right);
  `vibration_dropped` counts older discarded entries. Duplicate levels do not
  produce events. The capture records explicit stops and disconnects, even
  if the guest only polls the device later. This is a deterministic record
  of virtual output commands, not physical force feedback.
- `ReadControllerVibrationEvent(pointer)` and
  `ReadControllerVibrationEvents(pointer, capacity)` consume an independent
  global guest FIFO of motor transitions across all four slots, in occurrence
  order (including same-tick script order). Each 16-byte little-endian record
  is `<QIHH`: tick modulo 2^64, u32 controller index, u16 left and right.
  Single reads return 1 or 0; batches accept capacities 1–256 and return the
  actual number copied, or 0 on invalid or empty reads. The entire requested
  writable span is checked before synchronizing; only the returned prefix is
  written, and records are dequeued only after the write succeeds.
  `GetControllerVibrationEventStats(pointer)` writes a 16-byte `<IIQ` record
  (unread count, reserved zero, cumulative dropped-oldest count saturated at
  u64 max), returning 1 or 0. No initial event is emitted. Reads also work
  after disconnect and never alter motor levels, button/packet FIFOs, or the
  original nondestructive Python capture and its separate loss counter.
- `PeekControllerVibrationEvents(pointer, capacity)` uses the same global
  record format, full writable-capacity check and returned count without
  consuming any records. `AcknowledgeControllerVibrationEvents(pointer, count)`
  snapshots exactly 1–256 complete readable records before synchronizing.
  It returns 1 and removes exactly that prefix only if every tick, slot
  and motor value agrees with the current unread FIFO; otherwise it returns
  0 without consuming or modifying the input bytes. New tail records do
  not invalidate a matching prefix, but an overflow-discarded or already
  consumed prefix fails unless the remaining record values match exactly.
  This is a value comparison, not a unique token. Invalid spans and counts
  fail before advancing the guest timeline. A well-formed stale request
  may still advance due transitions and loss counters before comparison.
  Neither operation affects the separate Python capture, motor settings,
  schedules or other input FIFOs beyond normal elapsed virtual time.
- There is no host gamepad, keyboard or mouse hook, no hardware output,
  wireless protocol or full XInput compatibility layer.

## Synthetic identification and time

- CPUID leaf 0 reports the `Xpider` vendor and a maximum basic leaf of 1.
- Leaf 1 reports family 6/model 15 with a deliberately conservative feature
  set: TSC, CMPXCHG8B, CMOV, SSE, SSE2, CX16 and POPCNT. AVX, FMA and the
  SSE3/SSSE3/SSE4 feature bits are not advertised.
- Extended leaf `0x80000001` reports long mode, RDTSCP, LAHF/SAHF in 64-bit mode and
  LZCNT/TZCNT; leaves `0x80000002`–`0x80000004` return the
  `Xpider Virtual CPU` brand string.
- RDTSC and the exact RDTSCP encoding 0F 01 F9 return the same
  deterministic counter that advances once per attempted instruction
  step, split into zero-extended EAX/EDX. RDTSCP additionally writes
  ECX zero (the fixed synthetic logical processor), preserving other
  registers and flags. No host auxiliary MSR or timing, privilege,
  serialization or other 0F 01 instruction is introduced.
  RDTSCP runs in the direct native core; the Python JIT and block
  engine delegate at an instruction boundary so a block-level clock
  update cannot shift its timestamp. The counter is unrelated to
  wall-clock time or physical cycles.
- Register-only RDPID (F3 0F C7 /7) reads the same fixed zero auxiliary
  value without returning the timestamp. All sixteen destinations get
  a complete 64-bit zero, including with ignored 66 and REX.W operand
  sizes; only REX.B extends the encoded register. Flags, memory and
  other registers are unchanged. The ordinary instruction tick still
  advances. Memory forms and LOCK are rejected; the other 0F C7
  encodings are unchanged. The interpreter, decoded Python JIT and
  direct native core implement the operation; the compiled block
  boundary delegates to the interpreter. No host instruction or
  auxiliary register is read, and the conservative CPUID contract
  does not add a new basic leaf. See Intel's [instruction reference](https://cdrdv2-public.intel.com/825743/325462-sdm-vol-1-2abcd-3abcd-4.pdf#page=1753).

These values identify this research runtime. They are not a claim about Xbox
hardware and must not be used to infer compatibility with commercial titles.

## Termination and faults

- HLT stops execution successfully.
- UD2, INT3 and INT n raise typed terminal traps. There is no IDT, so vectors
  are recorded but never delivered.
- An unsupported encoding, a memory fault, a divide error or a trap latches the
  CPU as terminally faulted. Partial architectural state remains observable, but
  `step`, `run` and tracing cannot resume that instance. There is no rollback;
  create a new CPU or restore an explicit snapshot.
- A synthetic host service can raise `GuestExit` to stop a test program with a
  recorded status.

## Bounded execution

- `run(max_steps)` and the CLI step limits bound instruction execution.
- REP, REPE and REPNE string instructions execute exactly one element per step
  and rewind RIP while repetitions remain. A large count is therefore bounded
  by the step limit instead of blocking inside one step.
- Tracing is capped and writes one line per attempted step.

## Explicit non-goals

The interpreter is not a security sandbox and does not implement interrupts,
privileged modes, a thread or process model, paging, x87 or MXCSR state,
general Xbox services, GPU, audio or input. Exception-directory metadata is
validated but never used to deliver exceptions, and no stack unwinding is
implemented.
