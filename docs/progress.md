# Estimated progress toward a functional Xbox Series X emulator

**This is a planning estimate, not a compatibility measure.** Xpider runs
synthetic programs and small compiler-built fixtures. No commercial Xbox One
or Xbox Series X title runs, and the project is not an emulator of either
console. The number below exists so that work can be prioritised, not so that
it can be compared with other projects.

## How the estimate is built

Every subsystem a working emulator needs gets:

- a **weight**: its share of the total effort, in percent, and
- a **completion**: how much of that subsystem this repository implements.

The estimate is the weighted sum, `Σ weight × completion / 100`. Weights are
judgement calls and completions are self-assessed, so treat the result as
accurate to roughly ±5 points. A subsystem at 0% is not "someday"; it is
missing code that a title would execute immediately.

| Subsystem | Weight | Done | Points | Notes |
| --- | ---: | ---: | ---: | --- |
| x86-64 execution (scalar, SSE/AVX subsets) | 12% | 41% | 4.9 | broad interpreter with the string, bit-string and double-shift families, XLATB implicit byte table lookup with bounded address32/FS/GS forms and synthetic RDTSCP timestamp plus fixed processor index and register-only RDPID of that same index across interpreter, decoded Python JIT and native execution, exact-width MOVBE and raw CRC32 accumulator with byte/high-byte and word/dword/qword sources in Python JIT and direct native execution, independent unsigned ADCX/ADOX carry chains at both 32/64-bit widths with checked memory and exact live carry/status flags across interpreter, decoded JIT and native execution, structured handlers, cooperative threads and partial SSE, AVX and AVX2 semantics including all six VEX register-only byte/dword/qword sign-mask extractions at both widths with exact zero-extended DWORD results and preserved vector/flag state in decoded Python JIT and direct native execution and all eight uniform-count VEX word/dword/qword shifts with exact XMM/m128 counts and five per-element AVX2 dword/qword shifts with full-width independent counts at both vector widths in the interpreter, Python JIT and direct native core plus legacy and VEX.128 horizontal unsigned word minimum/first-position reduction and checked legacy/VEX non-temporal aligned vector loads and stores plus implicit RDI selective byte-mask stores plus all four SSE4.2 packed string fragment compare forms and VEX.128 counterparts with explicit/implicit lengths, all aggregation and polarity modes, implicit index/mask outputs and exact modeled status flags plus all nine legacy and nine VEX.128 narrow 0F3A element transfer forms including corrected byte/word extraction and qword lane indexing, first INSERTPS/VINSERTPS with source/destination selectors and final zero mask, exact register/guest memory spans in the interpreter, Python JIT and direct native core plus all four legacy and six VEX integral floating-point rounding forms with fixed default nearest-even selection, independent precision-exception suppression, signed zero, quieted NaNs, exact scalar/packed source spans and decoded Python JIT/direct native execution plus legacy/VEX scalar and packed FP32/FP64 value-mask comparisons with the complete three/five-bit predicate tables, exact memory widths, independent merge sources and decoded Python JIT/direct native execution plus both F16C binary16/binary32 conversion directions at both vector widths with exact source/destination spans, explicit four rounding directions, gradual underflow and directed overflow and decoded Python JIT/direct native execution; AVX/F16C not advertised, no x87 |
| Recompiler / performance engine | 12% | 98% | 11.8 | a segmented native core and a block engine that compiles a real program completely, loops included, at over 60x the interpreter; initial packed XMM moves and checked qword half transfers and three SSE3 duplicate moves and six SSSE3 horizontal packed integer operations and mixed-sign byte multiply-add with saturation and full-lane SSSE3 byte permutations and packed byte/word/dword magnitudes and sign selection and rounded signed-word multiplication, word insert/extract, byte/dword/qword sign masks and packed PS/PD interleaves, logical masks, wrapping add/subtract across 8/16/32/64-bit lanes, equality and signed greater-than masks, unsigned-byte and signed-word extrema plus the eight SSE4.1 signed-byte/dword and unsigned-word/dword extrema and low dword products, signed widening dword products and qword equality/signed-order masks and signed-dword-to-unsigned-word packs and twelve low-element sign/zero-extending moves with exact narrow spans and legacy PTEST with live condition flags and checked aligned m128, rounded unsigned byte/word averages, low and high word products, grouped multiply-add, widened products and byte difference sums, signed/unsigned saturating narrowing packs, immediate word/dword/qword/byte shifts with checked register-only VEX groups and decoded Python JIT operands, full-qword register/memory-count lane shifts and packed PS/PD and word/dword shuffles plus all six legacy SSE4.1 immediate and XMM0-sign-mask blends with exact m128 spans, alias snapshots and emitted execution plus legacy horizontal minimum/position reduction and memory-only aligned MOVNTDQA loads and MOVNTPS/PD/DQ stores in legacy emitted code with checked VEX streaming stores and byte-mask writes in the direct core; thirteen scalar BMI1/BMI2 forms with decoded GPR operands and defined flag updates in Python JIT and portable direct native execution, including exact-width memory and identical MULX destinations; wider SIMD and register allocation remain |
| GPU (RDNA2 command processing and shaders) | 25% | 89% | 22.2 | synthetic rasteriser and ordinary GFX10 FP32/FP16 reciprocal support in compact/promoted forms with exact integer rounding, signed zero/infinity, FP32 denormal flushing and FP16 gradual underflow plus reciprocal square roots in both precisions and both encodings with exact squared-ratio midpoint rounding and no intermediate root, plus independently selectable filled and sampled wireframe triangles retaining per-face fragment state, 16/32-bit indexed triangle lists, strips and fans with restart and signed base vertex, clipped point and line lists and line strips with perspective-correct textured fragments, indexed affine RGBA/depth primitives and perspective-correct vertex-colour modulation of filtered textures with shared fragment tests and blending, bounded indexed instancing including memory-sourced draw arguments with per-batch index/instance starts and signed base and checked screen-space translations and consecutive vertex ranges for all four solid/textured and shaded layouts, first ordinary nonindexed indirect instancing in all six modes with selected vertex/instance starts, complete snapshots and clipping-generated count consumption plus explicit sample-plane nonindexed indirect instancing in three triangular modes with selected spans, bounded staged publication and clipping-generated counts plus composed point/line-list and line-strip indirect instancing with the same three sample-plane layouts and per-instance texture layers, plus explicit checked fixed-point XY/W projection into those four screen-space records with rational viewport mapping and unchanged D32/UV/W/colour attributes, first explicit positive-W homogeneous lateral clipping of authored solid triangle lists against four planes with exact rational intersections before viewport division, ordered bounded screen-space fan output and independent checked vertex count, plus positive-W six-plane homogeneous depth clipping with rational Z/W normalization to existing D32/constant-colour vertices and depth-tested indirect draws plus first explicit screen-affine RGBA varying clipping with exact weighted homogeneous intersections, one byte quantization at geometry output and a verified depth-tested gradient plus first perspective UV clipping with rational homogeneous attributes and exact per-triangle relative W encoded as reduced positive integers (checked overflow), one signed UV quantization and depth-tested indirect texture draws plus integrated perspective UV/RGBA tint clipping with shared relative W and quantized output and first signed-W homogeneous flat-color clipping through an explicit positive fixed-point guard before lateral/depth planes, with exact intersections and depth-tested output for mixed-sign input geometry plus composed guarded perspective UV clipping with exact seven-plane varying interpolation, per-fan relative W and checked weight overflow and composed guarded perspective UV/RGBA clipping with shared W and independent byte-channel quantization plus exact seven-plane homogeneous clipping of ordered signed-W line pairs with checked compacted flat depth/color output and indirect count consumption plus perspective UV and RGBA line clipping with exact reduced endpoint W ratios and checked overflow and explicit point-list homogeneous filtering for flat, textured and tinted layouts preserving original W and attributes, input order and coincident points, explicit filtered-alpha comparisons and independently programmable viewport D32 depth range with a single exact mapped interpolation and transformed gradient before constant and slope-scaled depth bias and independent inclusive stored-depth bounds before stencil/depth effects, independently bound depth/stencil attachments with shader-readable snapshots and checked pitched rectangular bidirectional D32/S8 transfers including selective depth/stencil upload and resolved-snapshot reload into live ordinary depth tests, independent front/back stencil fragment state, explicit raw RGBA8 and UNORM16 linear-light sRGB area-filtered mip generation, RGBA8/BGRA8/R8/RG8, wider R16/RG16/RGBA16/RGB10A2 UNORM views with explicit nearest RGBA8 projection and D32/S8 snapshot texture views with exact per-tap depth comparisons plus BC1/BC2/BC3 block-compressed color and independent alpha views plus BC4/BC5 UNORM red and red/green views with encoded pitch and mip spans and bounded layer-major texture arrays with independent explicit layer and checked per-instance layer selection, first inverse sRGB colour transfer for five byte/block views quantized to linear RGBA8 taps before swizzle and filtering, explicit component swizzles and fractional/trilinear sampling with independent mirror/border texture axes, fixed additive and premultiplied blending plus separate configurable RGB/alpha equations with independently programmable RGBA8 component/alpha constants and sixteen bitwise colour logic tables, plus an independent sRGB output transfer for the shared shaded and per-sample merger (linear-byte destination decode, blend and RGB re-encode, alpha and masked bytes preserved), colour copies and explicit equal-weight raw-byte or sRGB linear-UNORM16 resolves of two, four or eight RGBA8 sample planes (alpha averaged as bytes) with solid-triangle subpixel coverage at independent default or checked programmable eighth-pixel positions per sample count and explicit sample-major D32/S8 records with independent interpolated depth/bias and two-sided stencil tests, and per-sample perspective texture/tint and filtered-alpha/blend processing with checked indexed triangle list, strip and fan batches sharing staged colour and depth/stencil samples in primitive order with checked translated instances and per-instance texture-array layer selection sharing the same staged samples in instance order, and untextured indexed affine RGBA/depth triangle batches and checked translated instances using the same sample fragment tests and blend with no texture binding, and indexed affine point lists, inclusive line lists and restartable line strips with per-plane nearest minor-axis coverage and clamped major-axis interpolation, including perspective-correct UV and optional vertex tint through the existing per-sample texture and fragment path, and explicit sample masks with deterministic alpha-to-coverage before depth/stencil effects across all nine sample draw paths, and explicit D32/S8 sample resolution (first/min/max depth and first/paired/OR/AND stencil) to shader-readable snapshots and checked exact ordinary RGBA8/D32/S8 rectangular broadcast into all explicit sample planes with overlap snapshots and subsequent draw/resolve, and queues; bounded public RDNA 2 scalar and masked wave32 integer and FP32 subsets including exact fixed-mode FP32 fractional part and binary significand/exponent decomposition in compact and promoted unmodified forms plus first FP16 conversion family (exact widening, fixed nearest-even narrowing and packed two-source toward-zero conversion, unmodified e32/e64, typed inline constants and canonical quiet NaNs) plus first unmodified FP16 add/subtract/reverse-subtract/multiply arithmetic in both widths with exact single-rounded finite results, gradual underflow, typed inline constants and EXEC-only publication plus exact fused FP16 multiply-add with independent low/high ordinary register source selection and non-destructive selected-half destination writes, typed low constants and EXEC-only publication plus all nineteen base register-only VOP3P packed-short opcodes (signed/unsigned integer arithmetic, shifts, extrema and FP16 add/multiply/fused-multiply-add/extrema) with independent half selection, FP16 sign negation, modulo short arithmetic and optional widened-result signed/unsigned saturation for six MAD/ADD/SUB forms and simultaneous EXEC-masked packed destination writes plus first sixteen FP16 ordered/unordered predicates in VOPC and VOP3A with independent SGPR/VCC masks and CMPX intersection in both encodings, typed constants and signed-zero equality plus all twelve signed and unsigned low-half integer relational predicates in both VOPC/VOP3A and CMPX encodings with checked integer selectors, full active mask publication, scalar aliases and a signed/unsigned threshold texture plus raw ten-class FP32 and FP16 wave32 classification predicates with compact and unmodified VOP3A CMPX and ordinary FP32 mask destinations, signed zeros, subnormals, infinities and signaling/quiet NaNs, with first explicit isolated x-fastest compute grid of up to 64 waves and group-coordinate/shape inputs, independent per-wave registers and LDS, whole-grid read-only dispatch publication and a checked shared mutable global snapshot with sequential group-visible writes/atomics and whole-grid rollback, and explicit cooperative multi-wave workgroups with bounded 32-wave group shape and 64 total waves, independent fresh register files and per-group shared 4 KiB LDS with isolated lifetimes and group/wave/local invocation inputs and all three checked global-window modes plus first S_BARRIER rendezvous phases with retained per-wave registers and lifetime budget, checked matching live-wave PCs including empty EXEC and early wave termination, and indirect compute dispatch of all three isolated grid kinds and all three cooperative multi-wave workgroup kinds from checked memory-sourced group counts generated or cleared by an earlier shader with zero-group suppression and argument snapshots plus a separately checked fixed wave count for workgroups (including four explicit integral rounding modes, all twenty ordinary vector-writing VOP1 operations in both compact and unmodified promoted VOP3A form with shared lane semantics and checked sources and first explicit arbitrary indexed VGPR-to-SGPR/SGPR-to-VGPR wave32 lane transfers ignoring EXEC while preserving other lanes and flags and twenty unmodified three-source VOP3A integer operations including signed bitfield extraction with five-bit selectors and terminal-bit sign extension, four unsigned difference accumulators, three-input XOR and arbitrary per-byte selection from two dwords with sign expansion and constant fill, plus first exact single-rounded FP32 fused multiply-add and IEEE-style bit-selecting FP32 minima/maxima/median with signed zero and NaN handling, with shared literal decoding, and nineteen unmodified binary VOP3A e64 forms with independent scalar/vector sources and first full-width unsigned vector low/high and signed high dword products plus eight unmodified mixed integer VOP3A shift/add/OR, three-input add/AND-OR/OR and low signed/unsigned halfword multiply-add to a full wrapping dword plus 32 explicit-destination comparison predicates and independent SGPR/VCC lane-mask conditional selection, and six dual-destination VOP3B carry/borrow forms with three VOP2 carry-in forms and checked multi-dword lane arithmetic plus signed and unsigned 32-bit multiply/64-bit accumulation with a checked vector pair and explicit bit-64 mask plus three paired-word logical/arithmetic 64-bit shifts with low-six-bit counts) with uniform SCC carry/borrow, signed overflow and selection inside the wave plus fifteen additional dword SOP2 inverted logical, bitfield mask, shifted-sum, halfword pack and high-product forms shared by both scalar dispatches plus sixteen ordinary-register single-word SOPK move, conditional move, signed/unsigned comparison, signed addition and multiply forms with sign/zero extension, exact SCC rules and shared scalar/wave execution plus bounded signed and unsigned 32/64-bit scalar field extraction with complete in-source widths, cross-dword qword fields and checked rejection of overlong fields, and qword bitfield masks with two independent dword selectors and preserved SCC plus fifteen dword SOP1 conditional move, negation, whole-quad mask, reversal/count/search, sign extension, bit updates and signed absolute-value forms with two dword SOPC bit predicates and thirty-two paired-SGPR 64-bit scalar move, select, logical, shift, predicate, whole-quad mask, bitfield mask/extract, selected-bit update and reversal/count/search forms shared with the standalone scalar dispatch plus bounded LDS with contiguous 64/96/128-bit records and dword/qword paired transfers at independent scaled offsets and deterministic single-wave dword atomic updates (fourteen operations with returning and nonreturning forms plus returning exchange) and first uniform SMEM one/two/four/eight/sixteen-dword reads from the explicit global data window with checked scalar base/offset and synchronous SGPR group publication plus raw scalar buffer-resource descriptors with independently bounded byte extent and masked MUBUF signed and unsigned byte/short reads, truncating byte/short mutable writes and dword/x2/x3/x4 reads and mutable writes from a canonical raw V# resource with optional per-lane vector offset, complete resource and lane bounds, nonoverlapping store spans and shader-loaded descriptor visibility, and explicit bounded global byte/halfword and multi-dword reads and writes with either a full vector address pair or ordinary scalar base pair plus unsigned per-lane vector offset plus thirteen deterministic global atomic operations in dword and qword widths in both address modes with optional prior-value returns including full-word compare/exchange and unsigned bounded counters, verified with guest-generated textures; no hardware command stream, full shader pipeline or driver |
| Audio | 3% | 36% | 1.1 | deterministic mixer with queued unsigned 8-bit, signed 16/24/32-bit and finite binary32/64 mono/stereo PCM normalized to s16, including all six stereo encodings from separate planes, plus explicit 5.1/7.1 interleaved or planar admission of all six encodings with per-channel s16 normalization before fixed stereo projection, one rounded/saturated result per output, exact source spans and mixed tagged/untagged FIFO, bounded loop regions with finite wrap counts, final tail and pending-buffer continuation, independent per-channel gains and signed 2×2 stereo output routing, four fixed independent stereo mix buses with per-voice primary assignment and simultaneous independent Q16 auxiliary sends to other buses from one source timeline with individually timed output-clock gain envelopes and checked joint current/target/remaining snapshots, unclipped per-bus sums and independently clocked Q16 gain and signed 2×2 matrix ramps composed before one rounding per bus output plus checked combined output-boundary and assigned-voice snapshots, and independently enveloped signed device matrix composed with device gain on the unclipped bus sum before one rounded final saturation, with a checked combined output-boundary snapshot, timed master, stereo channel-gain and signed four-coefficient matrix ramps and output-frame start delays, plus first transactional pause and delay gates across up to eight distinct voices and a coherent all-slot snapshot of their transport states at one output boundary, source-rate conversion with hold, linear and area-filtered downsampling and independent output-clock rate ramps with exact bulk source-cursor integration and completion boundaries, coherent voice state with lifetime consumption/completion counters and output-boundary-tagged current/target/remaining snapshots of the four independent voice envelopes and device gain envelope and checked non-consuming active/pending FIFO metadata including tags, source lengths and effective loop bounds/count plus immutable original channel/sample-width/encoding/interleaved-or-planar metadata for current and queued normalized buffers, bounded tagged completion records for every supported PCM layout with exact output-frame boundaries, explicit pending-only flush and current/queue cancellation and exact rational cursor seeks without false completions including coordinated checked seeks across up to eight distinct live voices at one reached boundary, and WAV capture with non-consuming absolute QWORD retained-range queries and exact guest-readable mixed PCM slices plus independent finite loop regions and future wrap counts on replacement and queued admission for all forty-two PCM layouts plus descriptor-selected independent playback windows with bounded complete-source normalization, relative finite loops and selected zero-based buffer accounting, arithmetic multi-buffer promotion and loop-aware resampling lookahead, and checked current/pending loop plan snapshots; no codecs, band-limited resampler, hardware or XAudio2 |
| Kernel and OS services | 15% | 50% | 7.5 | KernelX experiment, bounded process-local named event, mutex, semaphore and timer namespace with distinct reference handles, shared state and last-close removal, ASCII A/W name interoperability and checked A/W Ex creation flags/full modeled access plus checked same-process DuplicateHandle aliases of named and unnamed ordinary wait objects with unified virtual file/ordinary wait-object routing, cooperative threads with page-rounded bounded requested worker stack backing, initial Win64 home slots and checked current-stack extent queries, rollback of failed backing, consistent TEB and process identity queries, independent frozen process/thread and opt-in main-module Toolhelp inventories with exact x64 ANSI/W and thread records, live thread membership and relocated main image extent, independent category cursors, checked lifetimes and no host enumeration, current-process live handle counting across thread, wait, snapshot and virtual file tables with separate reference aliases and no double-counted thread registrations, process-wide lifetime accounting of actually published synchronous ReadFile operation/byte counts with independent saturation and checked exact IO_COUNTERS queries plus a zero-pending-I/O query over issued thread identities, explicit exit/status queries and per-thread and aggregate process timing accounting independent of virtual idle time, including raw synthetic dispatch-cycle queries with independent uint64 saturation, counted guest suspension/resume, checked thread-relative priority metadata frozen into Toolhelp records and fixed single-processor ideal-processor queries and hints without changing scheduling, bounded per-thread WCHAR descriptions with independent caller-owned fixed local-memory snapshots, sync with finite waits including checked nonalertable Ex variants and checked nonalertable SignalObjectAndWait (one signal/release across cooperative wait retries with original deadline), abandoned-mutex recovery and relative and fixed-UTC absolute one-shot and periodic waitable timers with bounded checked SetWaitableTimerEx, immediate overdue signals and exact synthetic period phase, opaque recursive critical sections and shared/exclusive SRW locks with cooperative contention, critical-section and shared/exclusive SRW condition waits with notification/expiry and untimed mode-preserving reacquisition, value-based address waits with FIFO single/all notification and fixed virtual deadlines, typed handle closure and first same-process same-access duplication of read-only file, directory and mapping objects with shared open positions and separate alias lifetimes, per-thread last-error for thread queries, dynamic TLS (including successful null retrieval) and independent implicit-fiber FLS slots with callback-free allocation and exit cleanup, and checked event, mutex, semaphore, timer, wait and read-only file operations (including distinct enumeration exhaustion, ambiguous seek results, fixed-time metadata queries with distinct ordinary file data/attribute and directory list/attribute read rights preserved through same-access duplicate handles and stable canonical file/directory identity with legacy and extended handle metadata, typed file queries and bounded variable-length immediate-child directory batches including stable 64-bit and 128-bit child identifiers, zero short-name aliases with shared layout continuation and restart and checked volume-relative name records with required-byte queries and attribute tags, plus single unnamed data-stream and uncompressed extent records, named ASCII/UTF-16 extent queries and descriptive fixed storage/alignment records, and explicit tree-only synthetic drive discovery, volume metadata and read-only flags consistent with existing serial and path bounds), heap with distinct unbacked whole reservations, commit/decommit/release and checked x64 reserved/committed/free page queries restricted to its own fixed arena with whole-committed-allocation read-only/read-write data protection and live native mirror refresh, plus independent default process heap with an opaque PEB handle, aligned allocation, exact requested sizes, checked reallocation and free, bounded private heap creation/destruction with nonrecycled handles and checked enumeration, independently owned fixed and movable local and global memory objects with LocalAlloc/GlobalAlloc families, size/handle/lock/flags, distinct fixed unlock conventions and nonrecycled opaque identities separate from backing pointers, checked counted locks, in-place or permitted relocating growth, discarded identity retention and revival, exact ownership and final-unlock last-error semantics, fixed synthetic Windows/system directory A/W path and exact capacity queries plus fixed system info and one-processor topology with processor/group counts and checked affinity and variable-size core/node/package/group records coherent with synthetic CPUID and allocation geometry, bounded flat or explicit-tree enumeration and immutable virtual file mapping with independent read-only and eager private writable copy views, checked quotas and view lifetime without file mutation or shared writable backing, MapViewOfFileEx exact aligned arena placement with checked collisions and unchanged null-base first fit, dual-opt-in VirtualQuery of owned view extents and actual data protections preserving MEM_MAPPED identity across private writes and handle closure, plus bounded ASCII CreateFileA/GetFileAttributesA/GetFileAttributesExA with the same virtual identities, checked exact narrow paths and repeated named import binding, plus process-wide current directory selection, checked canonical lexical and handle-relative full-path queries (including a reopenable synthetic DOS alias) and PEB metadata within the explicit synthetic root, and a deterministic relative clock with fixed-epoch UTC FILETIME and Gregorian calendar snapshots with checked bidirectional guest-record conversion and a fixed UTC local-time facade with exact basic/dynamic zone records and lossless bounded FILETIME projection, and explicit process environment lookup, percent expansion, owned block enumeration and bounded mutation with a coherent PEB pointer, UTF-16 sizing and no host inheritance plus guest-only TMP/TEMP/USERPROFILE selection and fixed fallback A/W temporary-directory path metadata with exact capacity and no filesystem access, plus fixed headless A/W startup records and three process-wide guest-only standard handle slots with checked replacement and previous-value output and read-only virtual input redirection, and non-owning main module identity and ANSI/UTF-16 name/address queries with checked byte/code-unit output and last error, plus explicit UTF-8/UTF-16LE conversion imports with bounded counted or NUL-terminated source, exact capacity probes, strict or deterministic replacement, checked disjoint output and six/eight-argument guest binding without host code pages plus explicit invariant locale-name/LCID round trips and validity and nine-argument LCMapStringEx with bounded ASCII UTF-16LE mapping and checked full stack span |
| Loader, PE runtime metadata and process model | 6% | 66% | 4.0 | PE mapping, imports, TLS, unwind records and opt-in main-image non-owning GetProcAddress by exact ASCII name or WORD ordinal with validated lexical export table and relocated mapped code/data targets, bounded resource tree validation and admission plus frozen module-local resource lookup/size/load/lock with checked mapped spans and first bounded guest-local counted RT_STRING A/W copies and W non-owning string-pointer queries, TEB/PEB, module list and process parameters |
| Storage and content formats | 6% | 7% | 0.4 | explicit immutable flat files and bounded relative directory trees with optional finite empty-directory manifests and distinct path identities and two-way data-read/directory-list sharing compatibility over canonical A/W opens, metadata-only independence and retained share mode until last duplicate-reference close, bounded immediate shared/exclusive byte-range arbitration of synchronous reads across independent opens with exact unlock, shared overlays and last-alias cleanup, immediate-child search and directory metadata with shared W/ASCII A search cursors and exact 592/320-byte result records and narrow current-directory/full-path/final-path projections over the shared Unicode process and handle identities plus checked lexical volume mount-point identity via GetVolumePathNameA/W including absent leaves and extended DOS aliases, and first explicit read-only virtual volume logical capacity via GetDiskFreeSpaceExA/W, independent of handles and current directory, with no free bytes or host storage, plus checked legacy GetDiskFreeSpaceA/W fixed descriptive sector/cluster geometry and rounded aggregate extent without allocation; no XVD, packaging or virtual disks |
| Input and peripherals | 3% | 33% | 1.0 | scripted controllers with buttons, triggers, sticks, jointly checked independent threshold/saturation calibration for six axes and exact readable configuration with independent optional paired fixed-point radial stick curves before analog routing and a jointly checked extended profile plus first independent per-slot fourteen-button filtered projection with single destinations or suppression and many-to-one merging, preserving opaque raw bits and raw/XInput history plus independent six-output post-calibration analog routing with stick signed saturation on inversion, cross-stick routing, trigger selection, suppression and duplication, independently configurable ten final analog-to-button threshold routes merged with mapped digital outputs and a checked five-part atomic profile plus first six independent monotone piecewise-linear Q16 response curves applied after axial/radial calibration and before routing, exact signed endpoints and one rounded magnitude with six-part atomic profile, and first independent per-route analog-button hysteresis with separate press/release thresholds and latch lifetime, checked seven-part atomic profile and independent raw history, coherent independently revision-tagged raw and calibrated connection snapshots and bounded guest-readable raw/filtered full-packet and timestamped press/release FIFOs with checked single and batch reads and overflow accounting, virtual dual-motor output with independent bounded host capture and guest-readable transition FIFO, per-slot one-shot deadlines and finite 32-segment motor timelines with chronological boundary advancement through disabled XInput and checked requested/effective output and sequence snapshots plus coordinated four-slot virtual timed/indefinite request replacement and single-boundary bank observation including existing sequence metadata plus first named XInputGetState ABI for three DLL aliases using an independent masked DWORD revision, checked exact 16-byte raw snapshots and disconnected/error returns, and named XInputSetState using exact four-byte motor records and shared virtual capture across the same three DLL aliases, plus named XInputGetCapabilities with exact 20-byte fixed synthetic gamepad capability records, checked flags and slot availability, plus process-local XInputEnable on 1.3/1.4 with independent neutral reporting revisions and shared virtual motor request/effective state, checked disconnect reset and restoration, first named XInputGetKeystroke digital edge retrieval with eight-byte records and bounded ordered cross-slot FIFO, exact slot/wildcard selection, disconnect/disable cleanup and checked dequeue independent of raw history plus both trigger keys and all sixteen stick-direction keys with exact raw threshold boundaries, one key per stick and release-before-press transitions independent of optional calibration plus first opt-in timed synthetic held-key repeats with independent checked delay/period, bounded arithmetic catch-up and exact FIFO loss counting across scripted transitions, without changes to state revisions, plus checked fixed 72-entry held-key deadline schedule observations with exact zero-padded records and one synchronization without dequeuing, plus checked selective consuming and non-consuming bounded XInput keystroke FIFO batches, shared occupancy and saturating loss snapshot independent of raw packet history, plus named two-byte XInput battery metadata for a connected wired virtual gamepad and absent headset, without a valid charge reading, plus version-specific absent-headset metadata via XInputGetAudioDeviceIds (checked optional WCHAR output and counts with the fifth guest argument) and XInputGetDSoundAudioDeviceGuids (two exact GUID_NULL records); no host hooks or physical force feedback |
| Boot, hypervisor and platform security | 8% | 0% | 0.0 | explicitly out of scope for this research project |
| Tooling, tests and documentation | 10% | 51% | 5.1 | inspector, preflight, tracing, differential fixtures and CI |

Total estimated progress: 58.0% (no commercial title runs yet)

## Keeping it honest

The eight-point boot, hypervisor and platform-security track is explicitly
outside this research project's scope and remains zero. Under the unchanged
weights, the theoretical ceiling is therefore 92%, even if all other tracks
were scored complete. This is a ceiling, not a forecast or a compatibility
claim. The remaining in-scope work is still substantial.

- The weights live in [`xpider_emu/progress.py`](../xpider_emu/progress.py),
  which is the single source of truth; `scripts/progress.py` is a thin wrapper.
  Regenerate this table with `xpider progress --markdown`.
- `tests/test_progress.py` fails if the weights stop summing to 100, if the
  table in this file drifts from the computed total, or if the README badge
  disagrees with it.
- Raising a completion figure requires code and tests, not optimism. A
  subsystem still counts as incomplete while a title would fault on it.
- The estimate never replaces the statement that this project cannot run
  Xbox One or Xbox Series X games.

## Review: 22 December 2026

The GPU estimate moves from 12% to 15% for three related capabilities that
were not in the old baseline: bounded execution of public scalar encodings,
a 32-lane vector subset with masks and divergent loops, and an end-to-end
guest dispatch that renders the generated texture. The supporting tests are
[scalar](../tests/test_rdna_scalar.py), [wave32](../tests/test_rdna_wave.py) and
[guest GPU](../tests/test_gpu.py). This remains an early synthetic subset:
it lacks the hardware command stream, shader memory operations, the full
graphics pipeline and the driver/runtime interface. The change contributes
0.75 points to the total; it does not count individual opcodes or games.

CPU block coverage, queued PCM and read-only file services also improved.
Their existing scores are unchanged: the latest evidence broadens the
current paths but does not close their major remaining subsystem gaps.
Review the affected entries after each verified advance, recording why a
score changes or stays the same. Keep the weights fixed.

### Audio review

Audio moves from 14% to 16% because a voice is no longer restricted to
48 kHz PCM. The new source-rate control and rational cursor allow basic
8–96 kHz playback, including queued buffers, pauses, rate changes and bulk
clock jumps. [Device and synthetic PE tests](../tests/test_audio.py) check
the samples, timeline, exposed import and 48 kHz WAV output. This adds
0.06 weighted points; interpolation, anti-aliasing, codecs, device APIs
and real hardware output remain absent.

### File metadata review

The read-only file services now support queries by name without opening a
handle: basic attributes and a standard length record.
[Direct and synthetic PE tests](../tests/test_vfs.py) establish the record
layout, empty-file handling and failure behavior. Kernel and storage remain
at 6% and 3% respectively: this is a refinement of the existing virtual file
model, not a new filesystem or content format. Directories, host metadata,
writes and sharing are still absent. The weighted estimate stays at 30.75%
(30.8% rounded).

### Wave FP32 review

GPU moves from 15% to 16%: wave programs now convert signed and unsigned
integers to binary32, apply basic FP32 arithmetic, and convert the results
back to integer channels. [Wave tests](../tests/test_rdna_wave.py) exercise
masking, rounding, saturation and special values. A
[synthetic PE](../tests/test_gpu.py) generates a scaled gradient and draws
it as a texture, checking all 32 output pixels. This opens a previously
absent numeric path, worth 0.25 weighted points, not a general shader
pipeline. Programmable FP controls, memory instructions, hardware command
processing and graphics drivers remain absent. Other scores are unchanged.

### Wave predicate review

Signed integer and ordered/unordered FP32 comparisons now feed VCC and
EXEC, with a guest-generated two-color texture chosen by a floating-point
threshold. [Tests](../tests/test_rdna_wave.py) exercise every FP32
predicate, NaN and signed zero, signed integer extremes and inactive
lanes; [the GPU fixture](../tests/test_gpu.py) checks the selected pixels.
The GPU score stays at 16%: this extends the existing numeric path rather
than adding a new pipeline or memory model. The weighted estimate remains
31.0%.

### Local data share review

GPU moves from 16% to 17% for the first shader-memory path: a wave can
store dwords in bounded local scratch, read from a different lane's
address and then render the result. [Wave tests](../tests/test_rdna_wave.py)
check alignment, bounds, conflicting stores, masks and per-dispatch reset;
[device and guest tests](../tests/test_gpu.py) verify the reversed gradient
and unchanged VRAM output on faults. This adds 0.25 weighted points, taking
the exact total to 31.25% (31.2% displayed). Global memory, multi-wave
sharing, hardware scheduling and the graphics driver remain absent.

### Wait-object review

Multi-object waits now read the pointer-sized x64 handle array, reject
duplicate handles before acquisition and clear stale waiter registrations
after completion. [Object and PE tests](../tests/test_sync.py) establish
wait-any ordering, all-or-nothing consumption and invalid-array behavior.
The kernel track remains at 6% and the total at 31.25% (31.2% displayed):
this corrects existing services, while finite timeouts, richer thread
semantics and a full kernel remain absent.

### Finite wait review

Kernel moves from 6% to 7%: finite waits now retain a deadline across
partial wakes. The cooperative scheduler wakes timed threads at instruction
boundaries and advances only virtual time when all unfinished threads are
blocked. [Synthetic PE and table tests](../tests/test_sync.py) establish
single-thread and multi-thread timeout, success before expiry, no partial
acquisition and instruction-budget preservation. This adds 0.15 points
(31.4% total); it is still an experimental wait model, not a general OS
scheduler or real kernel. Other tracks remain unchanged.

### Sleep and yield review

Finite sleeps now advance virtual time even when there is no other thread;
zero-time sleeps and SwitchToThread voluntarily yield at a completed host
call. [Clock and guest PE tests](../tests/test_clock.py) check elapsed
milliseconds, unchanged instruction budgets, explicit yield ordering and
indefinite idle deadlock. Kernel stays at 7% and the weighted total at
31.4%: the services extend the already counted deterministic scheduler,
rather than adding another kernel subsystem.

### Dynamic TLS review

The four opt-in TLS services now share allocation indexes across the
synthetic process while selecting values by the calling thread. A
[guest PE fixture](../tests/test_win32_tls.py) alternates two threads,
checks independent values, and frees and reallocates an index while
the worker is suspended. Kernel remains at 7% and the total at 31.4%:
this completes an important detail of the existing TLS and cooperative
thread model, but does not add a new kernel subsystem, static TLS for
workers or general process/thread lifecycle support.

### Narrow local data share review

The byte and halfword LDS instructions now operate on the same little-endian
storage as dwords. [Wave tests](../tests/test_rdna_wave.py) exercise truncation,
signed and unsigned loads, adjacent lane stores and width-specific bounds;
[device and guest tests](../tests/test_gpu.py) check all 32 packed RGBA texels
and reject failed accesses without publishing output. GPU stays at 17% and
the weighted total at 31.4%: these operations extend the existing local-memory
path without adding global memory, workgroup sharing or a hardware pipeline.

### Linear PCM resampling review

The source cursor can now be sampled with an opt-in linear interpolator.
[Device tests](../tests/test_audio.py) check signed rounding, queue and loop
seams, pause/rate changes and identical retained capture after a bulk clock
jump; a synthetic PE requests the mode and renders an exact stereo WAV ramp.
Audio stays at 16% and the total at 31.4%: interpolation improves the
existing PCM conversion without adding anti-aliasing, codecs or a general sound API.

### Read-only global shader input review

GPU moves from 17% to 18% for the first global input path: wave32 can read
lane-selected dwords from an explicit, read-only VRAM snapshot, rather than
relying only on registers and private LDS. [Wave tests](../tests/test_rdna_wave.py)
check 64-bit address pairs, signed displacements, EXEC, alignment and bounds;
[device and guest tests](../tests/test_gpu.py) verify rejection without output,
ring command completion and all 32 reordered input texels. This adds 0.25
weighted points, taking the exact total to 31.65% (31.6% displayed).
Global writes, hardware address translation, cache behavior, workgroup
scheduling and the graphics driver remain absent.

### Narrow global shader input review

The read-only window now supports unsigned and signed byte and halfword
loads alongside dwords. [Wave tests](../tests/test_rdna_wave.py) check
extension, width-specific alignment and boundary cases, masked lanes and
encoding restrictions. [Device and guest tests](../tests/test_gpu.py)
verify that a failed lane leaves the output unchanged, and render all 32
texels from packed input records. GPU remains at 18% and the weighted total
at 31.65% (31.6% displayed): these are additional formats on the existing
input path, not global writes, address translation or hardware scheduling.

### Multi-dword global shader input review

The same bounded input snapshot can supply two, three or four adjacent
dwords to a group of consecutive VGPRs. [Wave tests](../tests/test_rdna_wave.py)
check each component, dword alignment, destination ranges and aliasing,
masked lanes and complete-record bounds.
[Device and guest tests](../tests/test_gpu.py) reject truncated records
without publishing output and combine channel pairs into a 32-pixel texture.
GPU remains at 18% and the weighted total at 31.65% (31.6% displayed):
wider reads extend the existing input path, without adding global writes,
address translation or a hardware pipeline.

### Mutable global shader window review

GPU moves from 18% to 19% for the first global write path. A separate
synthetic command executes public gfx1030 dword stores and existing loads
inside an explicitly bounded mutable VRAM snapshot, with a single publish
on successful termination. [Wave tests](../tests/test_rdna_wave.py) check
read-after-write, masked lanes, displacements, collisions and refusal of
stores in read-only programs. [Device and guest tests](../tests/test_gpu.py)
verify that late faults and exhausted steps leave the bound window unchanged,
check ring completion and draw a full 32-pixel texture from stored data.
This adds 0.25 weighted points, taking the exact total to 31.9%.
Other write widths, atomics, hardware address translation, cache behavior,
workgroup scheduling and the graphics driver remain absent.

### Narrow global shader write review

The mutable window now supports little-endian byte and halfword stores.
[Wave tests](../tests/test_rdna_wave.py) verify truncation, adjacent
lane writes, shared storage with dwords, alignment, masks and readback.
[Device and guest tests](../tests/test_gpu.py) check that a failed narrow store
discards earlier writes and render 32 texels assembled from mixed-width stores.
GPU stays at 19% and the weighted total at 31.9%: these are additional
formats on the existing write path, not atomics, address translation or
workgroup scheduling.

### Multi-dword global shader write review

The mutable window now accepts two-, three- and four-dword records from
consecutive VGPRs. [Wave tests](../tests/test_rdna_wave.py) check component
order, dword alignment, full source ranges, aliasing and inactive lanes;
distinct starting addresses with overlapping records are rejected.
[Device and guest tests](../tests/test_gpu.py) verify that overlapped or
truncated records discard previous stores, and draw a 64-pixel row from
two-dword stores. GPU stays at 19% and the weighted total at 31.9%:
wider records extend the existing write path without introducing atomics,
hardware addresses, workgroup scheduling or a driver.

### Thread identity and exit-status review

Kernel and OS services move from 7% to 8%: the cooperative thread model
now exposes stable synthetic identifiers, current-thread pseudo-handle
queries and DWORD termination status. The completion object can be waited
on but cannot be signaled by an ordinary event service; handle exhaustion
fails before starting an unjoinable worker.
[Thread tests](../tests/test_threads.py) verify separate identities, running
and finished exit codes, invalid output pointers and repeatable joins in
a self-authored PE. This adds 0.15 weighted points, taking the exact total
to 32.05% (32.0% displayed). Explicit thread termination, handle lifecycle,
access rights, process services and native parallelism remain absent.

### Explicit cooperative thread exit review

The non-returning `ExitThread` service records an explicit DWORD and stops
only the calling guest thread. [Synthetic PE tests](../tests/test_threads.py)
verify that the caller cannot resume after exit, waits observe the completion,
a main-thread exit leaves a worker runnable, and even an exit code of 259
does not prevent a join. Kernel remains at 8% and the weighted total at
32.05% (32.0% displayed): this extends the existing termination/status
path, without adding handle reclamation, thread-detach callbacks, process
services or native parallelism.

### Synthetic handle lifecycle review

Kernel moves from 8% to 9%: `CloseHandle` now dispatches to distinct file,
wait-object and worker handle ranges, returns wait-object capacity, and
invalidates a worker handle without terminating the worker. Closing during
an active registered wait is rejected; stale handles are never reissued.
[Thread tests](../tests/test_threads.py) cover combined file/event/thread
services in a synthetic PE, and [sync tests](../tests/test_sync.py) verify
capacity reclamation and stale-handle rejection. This adds 0.15 weighted
points, taking the exact total to 32.2%. Record/stack reclamation, duplicate
handles, process services and native parallelism remain absent.

### Mixed PCM channel format review

Mono signed 16-bit guest buffers can now be submitted and queued alongside
stereo buffers; the device copies each mono sample to both channels before
mixing. [Audio tests](../tests/test_audio.py) check signed extrema, guest
memory bounds and snapshots, mixed-format interpolation in both directions
and an exact stereo WAV from a self-authored PE.
Audio stays at 16% and the weighted total at 32.2%: mono input removes a
format restriction on the existing PCM path but adds no codec, anti-aliasing
filter, effects, real audio API or hardware behavior.

### Per-thread last-error review

The cooperative thread service set now has a DWORD last-error slot in each
synthetic TEB. The query services set a documented synthetic error for
invalid handles and unwritable exit-code pointers and leave it alone on
success. [Thread tests](../tests/test_threads.py) verify initial zero,
DWORD truncation, independent values across scheduling and a self-authored
PE that reads and writes the same field directly via GS before and after a
join. Kernel stays at 9% and the weighted total at 32.2%: the error path
covers only the two thread queries, not the general Win32 service set,
process services or native parallelism.

### Packed logical block review

The native decoder and compiled block engine now accept AND, AND NOT and
OR across all 128 bits, in packed single, double and SSE2 integer forms.
[Block tests](../tests/test_jit.py) verify register/checked memory sources,
distinct operands, self-aliasing, preserved flags and YMM upper halves and
faulting reads; [native tests](../tests/test_native.py) check exact stored
masks and refusal of unprefixed MMX encodings. The packed ALU path still
uses relaxed alignment, matching the interpreter rather than modeling
hardware alignment exceptions. CPU execution stays at 37%, recompiler
at 98%, and the weighted total at 32.2%: additional legacy logical forms
do not establish wider SIMD, register allocation or new hardware coverage.

### Independent render-pass attachments review

GPU moves from 19% to 20%: a synthetic command binds one of four bounded
depth/stencil pairs independently of the colour target. Independently
cleared and rasterized planes survive later passes without aliasing or
requiring a clear when the earlier pair is rebound.
[Device tests](../tests/test_gpu.py) verify depth and stencil operations,
invalid/truncated binds, fresh slots, persistent values and ring completion.
A guest PE draws a nearer display triangle, draws a farther triangle to a
separate colour/depth pair, and returns to the original pair where the
nearer display triangle still rejects a later draw. This adds 0.25 weighted
points, taking the exact total to 32.45% (32.5% displayed).
Guest-addressable depth/stencil images, multisampling, hardware surface
descriptors, workgroup scheduling and a graphics driver remain absent.

### Explicit texture mip selection review

The synthetic texture binding now accepts a contiguous, bounded RGBA8888
mip chain and an explicit level index. [Device tests](../tests/test_gpu.py)
check odd dimensions, level-local nearest and bilinear sampling,
perspective triangles, feedback rejection, invalid bindings and split ring
commands. A self-authored PE draws four adjacent pairs of pixels using
three distinct mip levels, then returns to level zero with the expected
colours. GPU stays at 20% and the weighted total at 32.45% (32.5% displayed):
explicit level selection extends the existing synthetic sampler, but
automatic LOD, mip generation, trilinear filtering, hardware descriptors
and the real graphics pipeline remain absent.

### Explicit colour surface transfer review

The device now copies a checked rectangle of raw RGBA bytes between bounded
colour surfaces, without routing the transfer through the texture sampler
or fragment state. [Device tests](../tests/test_gpu.py) verify transparent
pixels, exact clipping rejection, source/destination permissions, aliased
surface moves and incomplete ring packets. A synthetic PE transfers a
two-row offscreen pattern into the display and reaches the next fence.
GPU stays at 20%, total 32.45% (32.5% displayed): this is a useful addition
to the synthetic pass model, not multisampling, hardware DMA, guest
depth/stencil surfaces or an RDNA command stream.

### Depth/stencil readback and shader input review

GPU moves from 20% to 21% for a new path between the synthetic graphics
and shader execution stages. A command snapshots the selected rasterized
depth/stencil pair into a bounded VRAM window, which a later wave can read
independently of the live attachment. [Device tests](../tests/test_gpu.py)
verify exact little-endian depth and zero-extended stencil records,
independent slots, unchanged snapshots after later clears, permission and
bounds rejection and split ring packets. A guest PE rasterizes one half of
a row at a nearer depth with a different stencil value, exports the pair,
clears the live planes, then reads the export in a wave and displays the
two expected colours. This adds 0.25 weighted points, taking the exact
total to 32.7%. Directly addressable depth surfaces, real texture
descriptors, automatic barriers, multisampling and a driver remain absent.

### Synthetic process identity review

Kernel moves from 9% to 10%: the current-process pseudo-handle and PID
queries now have explicit synthetic semantics, including process identity
queried through an issued thread handle. The main and worker TEB ClientId
fields match the service results. [Thread tests](../tests/test_threads.py)
verify both query namespaces, rejected or closed handles, last-error
preservation and a self-authored PE that compares both threads' GS-relative
fields with the returned identities before and after a join. This is the
first process identity query path in the Win32 thread service set (not the
separate KernelX experiment); it adds 0.15 weighted points, taking the
exact total to 32.85% (32.9% displayed).
Real process creation, termination, handles, access checks and host
process information remain absent.

### Initially suspended thread creation review

Kernel moves from 10% to 11% for a separate, tested scheduling state
and the ability to release a worker from it without confusing suspension
with a wait or termination. The opt-in integer stack-argument path also
allows the real fifth and sixth CreateThread arguments to carry flags
and a checked DWORD output pointer. [Host service tests](../tests/test_host_services.py)
verify exact 64-bit slots and no invocation on unreadable stack arguments;
[thread tests](../tests/test_threads.py) verify rejection before allocation,
an initially suspended worker's finite wait timing out, resume returning
1 then 0, and a guest join observing the worker's exit code. This adds
0.15 weighted points, taking the exact total to 33.00%.
The loader estimate is unchanged; floating-point arguments, general
suspend counts, native scheduling and process creation remain absent.

### Packed integer lane-width review

Legacy SSE2 wrapping adds and subtracts at byte, word, dword and qword
widths, and equality at byte, word and dword widths, now stay in native
blocks and the direct native decoder. The Python recompiler understands the
same encodings. [Block tests](../tests/test_jit.py) check every width and
register, unaligned checked memory and self-aliasing form, scalar flags,
upper YMM halves and faulting reads. [Native tests](../tests/test_native.py)
compare exact stored lanes and reject unprefixed MMX or wrong mandatory
prefixes. CPU execution remains 37% and recompiler 98%, so the weighted
total stays 33.0%: these operations already existed in the byte interpreter,
and this extends compiled coverage without establishing wider SIMD,
register allocation or new hardware compatibility.

### Independent stereo channel gain review

A synthetic voice now has separate left and right output gains in
addition to its master volume. The product is applied to an interpolated
sample with one symmetric rounding step, before summing and saturating
the voices. [Audio tests](../tests/test_audio.py) check signed rounding
against a double-rounding counterexample, time-local changes, mono/stereo
queue boundaries, pauses and voice reuse. A self-authored PE sets both
channel gains and the master and produces an exact interpolated stereo
WAV. Audio stays at 16% and the weighted total at 33.0%: this improves
the existing PCM mixer, not codecs, spatial audio, real audio APIs,
anti-aliasing or hardware behavior.

### Packed mip generation review

The synthetic command processor generates lower RGBA levels directly from
level zero, successively area-filtering the previous level. Odd dimensions
use exact fractional texel coverage; all four channels are averaged and
rounded independently. [GPU tests](../tests/test_gpu.py) verify odd and
single-axis chains, halfway rounding, a full 256x256 chain ending exactly
at the VRAM boundary, target overlap and read-only rejection without
partial writes, preservation of the base and selected level, and a
wrapped ring command. A self-authored PE generates a 5x3 chain and draws
the exact 2x1 and 1x1 texels without guest-uploaded lower levels.
GPU stays at 21% and the weighted total at 33.0%: this adds a synthetic
texture preparation operation, not real GPU dispatch, automatic level
selection, trilinear filtering, hardware formats or a driver.

### Counted synthetic thread suspension review

The cooperative scheduler now has an independent bounded suspend count
rather than the initial-suspension flag. A synthetic thread can stop
itself after a service return and continue only after the final resume;
wait and sleep wakeups cannot remove suspension. [Thread tests](../tests/test_threads.py)
check the count limit and error returns, last-error preservation, wait
and resume in both orders, a lone suspended thread, and an idle scheduler
that must advance beyond a suspended thread's earlier deadline. A
self-authored PE starts a worker, suspends it twice, observes a timed
join failing after one resume, then lets the worker suspend itself and
checks the preserved return value and exit code after another resume.
Kernel stays at 11% and the weighted total at 33.0%: this extends the
existing cooperative thread model, not native preemption, priorities,
host handles or process isolation.

### AVX cross-lane permutation review

The interpreter and native core now honor the independent low/high zero
controls of VPERM2F128 and VPERM2I128, and reject reserved vector width
and W encodings. The entire m256 operand is read before a destination
update. [CPU tests](../tests/test_cpu.py) exhaust all 256 immediates per
instruction, [native tests](../tests/test_native.py) check register and
unaligned memory sources plus faults, and [block tests](../tests/test_jit.py)
verify high-register aliasing and YMM state across emitted SSE blocks.
The [Linux GCC oracle](../tests/test_gcc_workload.py) executes both
instructions on an AVX2-capable host for all 512 control bytes and
compares their exact results with guest interpretation.

The CPU note in the table previously said AVX was absent; the existing
VEX decoder, native core and documented AVX/AVX2 subset show otherwise.
Correct that stale description without treating existing implementation
as new progress. CPU stays at 37%, recompiler at 98%, and the weighted
total at 33.0%: these are corrections inside an existing instruction
family, not full AVX, feature advertisement, x87 or complete vector
compilation.

### Bounded PCM loop region review

Looping synthetic voices support a half-open frame interval rather than
repeating only the entire buffer. The initial intro can play once; both
hold and linear playback wrap at the chosen endpoint. The mixer advances
large clock jumps arithmetically, and a time-local change retains the
cursor unless the new endpoint is already behind it. [Audio tests](../tests/test_audio.py)
check exact samples, mono input, replacement, invalid intervals, the
interpolated seam, pause, and fractional/multi-frame bulk advances
against incremental rendering and an absolute-time oracle. A synthetic
PE selects a loop through the guest import and captures its exact
repeated stereo WAV samples. Audio stays at 16% and the weighted total
at 33.0%: this extends the PCM playback cursor, not finite loop counts,
codecs, spatial sound, real APIs or hardware.

### Flat virtual file enumeration review

A guest can now discover the caller-mapped files without knowing each name
in advance. `FindFirstFileW`, `FindNextFileW` and `FindClose` return
deterministically ordered, read-only file records and use search handles
that cannot be read, sought or closed as ordinary files. The iteration
never consults a host path. [VFS tests](../tests/test_vfs.py) cover exact
592-byte records, extensionless files, literal brackets and bounded
wildcards, UTF-16 name limits, independent searches, exhaustion, bad
output pointers, and handle type separation. A self-authored PE finds
two assets through actual imports and closes the search after exhaustion;
the test checks both returned records and the opt-in flag.

Kernel/OS services move from 11% to 12% because the guest can now discover
and iterate the mapped file namespace, a new service family rather than
another query on a known file. Storage stays at 3%: the backing model is
still flat and read-only, with no volumes or container formats. The total
is now 33.1%. This is not a full Win32 directory search:
no real directory tree, DOS wildcard rules, host metadata or last-error
reporting are implemented.

### Explicit fractional LOD review

The packed mip sampler now mixes adjacent levels at a guest-selected
fractional LOD. Bilinear per-level sampling followed by the RGBA blend
supports explicit trilinear sampling; nearest also works per level.
Quads map the original pixel centres into both levels and triangles
rescale lower-index texel-centred UVs to the coarser dimensions. The
[device tests](../tests/test_gpu.py) cover all 257 weights between two
levels, old integer state, invalid selections, odd-size sampling,
clipping, repeated addressing, alpha blending, scaled triangle UVs,
feedback rejection from either level and a split ring. A self-authored
PE draws exact mixed and integer-level colour bands.

GPU moves from 21% to 22% because the existing mip preparation and
selection now support cross-level filtering in both raster paths, a
complete new sampler operation. The weighted total is 33.4%. This remains
explicit synthetic LOD, not automatic derivatives, anisotropic sampling,
hardware descriptors or a complete shader pipeline.

### Packed immediate shift review

All ten legacy SSE2 immediate shift forms now execute in the direct
native core and both block recompilers. The byte shifts cross 64-bit
halves; oversized counts saturate instead of being masked, and the
legacy operation preserves the upper YMM half and scalar flags.
Reserved memory encodings are rejected in all engines rather than
being treated as writes. [Shift tests](../tests/test_sse_immediate.py)
exercise all 2,560 immediate/instruction pairs in each execution
engine, compare their complete output with an independent arithmetic
oracle and check that native blocks interpret only the terminating HLT.
An optional Linux GNU assembly case verifies the same 2,560 results on
the actual host SSE2 CPU. The GCC histogram still matches the Linux
result with five interpreted instructions for both optimization levels.
CPU stays at 37% and recompiler at 98%, so
the total stays at 33.4%: the shift semantics already existed in the
interpreter; this is compiled coverage, not new wider SIMD or register
allocation.

### VPALIGNR byte-count review

The native decoder used a modulo-256 bit shift for VPALIGNR, wrapping
the eight-bit byte immediate instead of shifting the concatenation out
of each 128-bit lane. Both VEX widths now keep the whole count, including
the zero-result range 32–255. The [alignment tests](../tests/test_vpalignr.py)
reproduced 896 wrong native results across register and memory forms.
After the correction, all 1,024 form/count combinations agree with
an independent byte-slice oracle in the four execution engines and on
actual AVX2 hardware. A memory source still requires the entire operand
even if the result is zero. Aliasing, upper-half clearing and flags are
checked as well.

CPU remains at 37% and recompiler at 98%, keeping the weighted estimate
at 33.4%: the correct operation already existed in the interpreter.
This repairs native semantics, not an additional instruction family or
broader guest compatibility.

### Seven-argument file-open review

The read-only file endpoint now consumes CreateFileW's actual seven
integer arguments, including the three stack slots. Only OPEN_EXISTING,
read or metadata-only access and supported synchronous options allocate
a handle; rejected modes do not touch the table. Metadata-only handles
may query the synthetic size but cannot read or seek. The
[file tests](../tests/test_vfs.py) cover rejected options, invalid pointers,
DWORD truncation, independent handles and unchanged memory. A synthetic
PE supplies all three stack arguments, checks rejection of each
unsupported option and exercises the accepted form; the mixed thread,
event and file fixture also uses the full calling convention.

Kernel/OS services stay at 12% and storage at 3%, so the weighted total
remains 33.4%. This improves the ABI and refines the existing flat
read-only file model, not a new storage system. Sharing rules, security
attributes, writes, asynchronous I/O and VFS last-error remain absent.

### Independent sampler axes review

A new synthetic command independently selects clamp, repeat or mirrored
repeat for U and V. Each nearest or bilinear tap uses the corresponding
axis, including negative indices, single-texel axes and independently
rescaled mip levels. The [GPU tests](../tests/test_gpu.py) check 10,368
samples against an explicit sequence and exact rational interpolation
oracle over all nine mode pairs and both filters. Fractional-LOD quads
and triangles test the combined sample; a split ring validates atomic
state changes, and a synthetic PE draws exact pixels using both mixed
axis combinations and the legacy shared command.

GPU stays at 22%, leaving the total at 33.4%: the addressing options
extend the existing synthetic sampler, but do not add a new hardware
shader stage, native descriptors, automatic derivatives or anisotropy.

### Synthetic controller output review

The input endpoint previously only exposed guest input. It now accepts
two independent 16-bit virtual motor levels, provides checked readback
and records actual state transitions in a bounded capture. Disconnecting
stops both motors at the original scripted tick even when synchronization
is delayed; reconnecting reveals the latest input but not old vibration.
The [input tests](../tests/test_input.py) cover independent devices,
invalid levels and output spans, chronological disconnects, unchanged
levels, and eviction of 44 older transitions from a 300-change sequence.
A synthetic PE sets both motors, reads the exact four-byte result and
exercises the same opt-in through the CLI.

Input/peripherals moves from 12% to 14% because a first independent
guest-to-device output path is now implemented and observable, rather
than another read of scripted state. The total is 33.46% (33.5% displayed).
This is synthetic output; physical haptics, device drivers and actual
XInput remain absent.

### Synchronous virtual file read review

ReadFile now uses the fifth Win64 stack argument and rejects non-null
OVERLAPPED requests in that initial revision. The requested length uses its low DWORD; the actual
payload is previewed from the mapped asset without moving the cursor.
Both disjoint writable output spans are checked before either changes.
Zero-length, short and EOF reads report the actual count. The
[file tests](../tests/test_vfs.py) cover rejected pointers and aliased
outputs, unchanged memory and cursor, large requests, low-DWORD
truncation, empty files and seeks past EOF. A synthetic PE first submits
an unsupported overlapped read, then retries synchronously and obtains
the original bytes.

Kernel/OS services stay at 12% and storage at 3%, so the weighted total
stays at 33.46% (33.5% displayed). This corrects the synchronous ABI and
makes failures atomic within the existing mapped-file endpoint; there is
still no asynchronous I/O, host filesystem or VFS last-error.

### Fixed textured blend equations review

The synthetic rasterizer now shares a fragment blend path between
quads and triangles. Additive mode scales source RGB by its own alpha,
adds to the destination and saturates; premultiplied alpha-over uses
the guest-provided premultiplied RGB and preserves the composed alpha.
The original copy and opaque-output alpha-over equations are unchanged.
The [blend tests](../tests/test_gpu_blend.py) compare both raster paths
against an independent rational oracle over 2,048 source/destination
and mode combinations (4,096 draws), including all 256 alpha values.
Filtered samples, masked bytes, depth/stencil, rejected zero-alpha
fragments, split ring commands and a synthetic PE exercise the actual
command path.

GPU stays at 22%, leaving the weighted total at 33.46% (33.5% displayed).
These are two useful fixed equations in the existing synthetic
rasterizer, not programmable blend factors, hardware formats or a
complete hardware graphics pipeline.

### Legacy split-DWORD file seek review

The four-argument legacy seek now handles signed 32-bit distances and
signed 64-bit distances built from both guest DWORDs. The checked
in/out high part receives the new position's upper half, with the low
half returned separately. Both forms allow past-EOF positions within
their result width without extending the asset. Negative/overflowing
results, invalid handles/origins and inaccessible high parts preserve
the cursor and output. Legacy file-size queries also reject inaccessible
high-part output. The [regression tests](../tests/test_vfs_legacy_seek.py)
cover both forms, carry/borrow, the largest signed 64-bit cursor, the
ambiguous low result 0xffffffff and a synthetic PE that moves past
4 GiB, then seeks backward from EOF and reads the last three bytes.

Kernel/OS services stay at 12% and storage at 3%, so the weighted total
stays at 33.46% (33.5% displayed). This aligns another entry point of the
existing read-only virtual file model; VFS last-error, asynchronous I/O
and real content formats remain absent.

### Guest-clock audio gain automation review

The synthetic mixer previously accepted only instantaneous gain changes.
A guest can now schedule a bounded linear master-gain transition in
output frames, retarget from the current gain or cancel it by setting
the immediate volume. Endpoints and elapsed frames determine each
fixed-point gain without cumulative error. The transition advances
independently of the source cursor, including while paused or idle,
and across source-rate changes, queue boundaries and capture-window skips.
The [ramp tests](../tests/test_audio_ramp.py) use exact rational gain
and sample references for a nonintegral ramp and channel gains, retarget
and cancellation, pause/idle/queue behaviour and a 180,000-frame jump.
A synthetic PE passes import preflight and captures the exact fade
8000, 6000, 4000, 2000, 0 with opposite-sign right-channel samples.

Audio moves from 16% to 18% for the first clocked gain automation
rather than another static gain parameter. The weighted total moves
from 33.46% to 33.52% (both display as 33.5%). This remains a synthetic
fixed-point mixer: general envelope curves, filtering, codecs, hardware
and real XAudio2 integration are absent.

### Wave32 single-source arithmetic review

Nine public VOP1 encodings add bit negation, reversal and three bit
scans, plus four packed byte-to-FP32 conversions. The
[AMD RDNA 2 ISA reference](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna2-shader-instruction-set-architecture.pdf)
(section 12.8) defines the operations; LLVM gfx1030 disassembly confirms
the encodings, including literals. The [unary tests](../tests/test_rdna_unary.py)
compare 4,032 lane results against independent string/packing references
on all byte values, single-bit and inverted single-bit words, extremes
and seeded mixed words. Additional checks exercise scalar and literal
sources, empty and alternating EXEC, preserved VCC and malformed operands.
A synthetic PE reads packed colour from the bounded global window,
halves its blue component in FP32, writes green and bit-reversed red lane
indices, and draws the exact 32 resulting texels.

GPU remains 22%, weighted total 33.52% (33.5% displayed): these
instructions expand an existing wave arithmetic subset rather than
implementing a new shader stage, native surfaces or hardware scheduling.

### Legacy SSE2 signed packed comparison review

`PCMPGTB/W/D` now produce lane masks in all four engines for register
and m128 operands. The signed order is distinct from unsigned order,
equality is false, and both legacy YMM upper halves and scalar flags are
preserved. The generated block path retains its existing checked load
and memory-mode bit; extended operation kinds do not alias earlier
kinds. The [comparison tests](../tests/test_sse_compare.py) exercise
all pairs from nine signed boundary values in each of the three lane
widths, registers above XMM7, self-comparison, short reads and reserved
prefixes/kinds. The GNU assembly oracle runs the same 114 vector
comparisons (including memory and self-aliasing) on actual x86-64 SSE2.
See the [Intel SDM](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
for the instruction definitions.

CPU execution stays at 37%, recompiler at 98%, so the weighted total
stays at 33.52% (33.5% displayed): these three encodings improve
the current packed integer subset without adding a wider ISA family.
The existing relaxed alignment model for packed ALU reads is unchanged.

### Abandoned mutex ownership review

Thread termination now notifies the wait-object table independently of
the thread's open handle. It abandons every mutex owned by the terminating
thread, discards recursion and wakes registered waiters before publishing
completion. The successful acquiring thread observes WAIT_ABANDONED
(single wait), the selected index (wait-any), or the base abandonment
result when all objects can be acquired (wait-all). A failed or expired
wait does not consume ownership or the abandoned flag. The
[mutex tests](../tests/test_abandoned_mutex.py) cover recursive and multiple
ownership, wait-any/all with ordinary events and semaphores, deadlines,
suspension, and a worker whose completion handle was closed.
A synthetic PE makes another thread block on a recursively owned mutex,
then terminates the owning main thread by HLT and ExitThread; the worker
resumes, observes abandonment and exercises normal acquire/release again.

Kernel/OS services move from 12% to 13% for the newly modeled ownership
transition on thread death, rather than a new alias for existing waits.
The weighted estimate moves from 33.52% to 33.67% (33.7% displayed).
This is cooperative synthetic execution only, not host thread
termination, real-time scheduling or persistent-state repair.

### Explicit texture byte-format review

The sampler now binds pitched rows or packed mip chains of RGBA8,
BGRA8, R8 and RG8. It decodes each tap before any filter, blend or
alpha-discard decision. One- and two-channel texels supply zero missing
colour components and opaque alpha. Allocation and framebuffer feedback
checks use the encoded texel size, not the colour target's four-byte
stride. The [format tests](../tests/test_gpu_formats.py) compare both
raster paths to expanded RGBA textures across 144 combinations of
formats, filters, level selections and wrap modes, exercise exact
end-of-memory bounds and invalid-state preservation, and submit a
split ring command. A self-authored PE draws BGRA and fractional RG8
mip samples and rebinds the same bytes as legacy RGBA, verifying
all three exact output pixels.

GPU moves from 22% to 23% for a first family of non-RGBA source
layouts integrated with the existing sampler, not for the number
of tests. The weighted estimate goes from 33.67% to 33.92% (33.9%
displayed). These are synthetic unorm byte views only; generated
mips and colour targets remain RGBA8, and native surface descriptors,
compressed formats, hardware resource scheduling and commercial
titles remain unsupported.

### Semaphore ABI and failed-post review

The unnamed semaphore path now validates signed LONG count bounds,
accepts the low DWORD irrespective of high register bits, and checks
the optional previous-count output before posting or waking a waiter.
The [semaphore tests](../tests/test_semaphore_abi.py) cover maximum
counts, wrong kinds and closed handles, table exhaustion, exact
four-byte writes, read-only and short outputs, and preservation of
finite deadlines and registrations after failures. A synthetic PE
previously failed to create a semaphore when its upper register
halves were nonzero. It now creates the object, rejects an invalid
post pointer without making a permit available, returns the earlier
count on a successful post, rejects an excessive post and consumes
exactly two permits. The guest observes the synthetic last-error
codes on failed posts and preservation on success.

Kernel/OS services remains 13%; total 33.92% (33.9% visible).
This repairs an existing semaphore model and connects its error
reporting, not a new wait-object family or native kernel scheduling.
Named objects and security attributes remain unsupported.

### Scalar control within wave32 review

The wave interpreter now accepts the standalone scalar subset's nine
SOP2 operations, twelve SOPC comparisons and SCC branches. Both paths
share arithmetic and comparison semantics. The wave keeps SCC separate
from EXEC and VCC, updates SCC for the two SAVEEXEC forms, and continues
scalar instructions even when every vector lane is inactive. The
[wave scalar tests](../tests/test_rdna_wave_scalar.py) contrast 432
comparisons and 882 binary input cases (both result and SCC), plus
mask preservation, empty EXEC, exact instruction budget and malformed
literal/branch rejection. LLVM gfx1030 disassembly confirms all public
encodings in the [RDNA 2 reference](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna2-shader-instruction-set-architecture.pdf).
A synthetic PE carries out a uniform three-iteration scalar loop while
adding 3, 2 and 1 to each distinct vector lane, then renders exactly
32 opaque texels.

GPU moves from 23% to 24% for integrating uniform scalar arithmetic
and flow into the per-lane program, previously separate runtimes.
The weighted estimate moves from 33.92% to 34.17% (34.2% displayed).
This remains one bounded synthetic wave; no scalar memory loads,
wave scheduling, hardware descriptors, driver or commercial title
execution are implemented.

### Area-filtered PCM downsampling review

Mode 2 averages the held PCM over an output interval when the source
rate exceeds 48 kHz; at lower rates it uses the linear path. The
rational cursor is unchanged, with at most three exact overlap weights
per sample. Lookahead can cross two queued buffers, loop boundaries or
hold the final sample without consuming the queue. The
[box-filter tests](../tests/test_audio_box.py) use independent Fraction
integrals at five above-output rates and three loop regions, test
rate/phase changes, mono/stereo queue seams, signed rounding before
gain, and compare a bulk 96,137-frame jump with incremental rendering.
A 96 kHz alternating component cancels exactly, preserving a nonzero
DC offset. A self-authored PE selects mode 2 and captures the exact
two downsampled stereo frames in a WAV.

Audio moves from 18% to 20% for the first explicit downsampling
prefilter (rather than a new interpolation alias). The weighted
estimate goes from 34.17% to 34.23% (both display as 34.2%).
This is an elementary box filter, not a general band-limited
resampler, and effects, codecs, hardware and XAudio2 remain absent.

### Relative waitable timer review

The cooperative wait table now has a distinct one-shot timer object.
The virtual scheduler observes pending deadlines even when all live
threads are blocked. The timer accepts a signed negative relative
delay in 100 ns units, rounded up to a synthetic microsecond, with a
checked six-argument Win64 call. The
[timer tests](../tests/test_waitable_timer.py) exercise manual/auto-reset,
fractional ticks, an active worker waking a blocked waiter, atomic
wait-all, finite-timeout precedence, rearm/cancel, closed handles,
unsupported arguments and overflow rejection. A synthetic PE rejects
a non-null fifth argument, then arms a five-millisecond timer,
first times out a one-millisecond wait and later acquires its signal
through an infinite wait; it consumes the auto-reset signal only
once. The idle clock advances without retiring waiting instructions.

Kernel/OS services moves from 13% to 14% for the first clock-driven
wait-object family. The weighted estimate goes from 34.23% to 34.38%
(34.4% displayed). This is a relative one-shot model only: no UTC
time, periodic timers, APCs, real-time scheduling or host integration.

### Wait-object ABI and failure review

Event and mutex creation now reject non-null name/security pointers and
interpret BOOLs as low DWORDs. Failure codes cover those constructors,
typed event operations, non-owner mutex release and invalid waits.
Five [ABI tests](../tests/test_sync_abi.py) exercise full-width handle
and pointer checks, object capacity, low-DWORD arguments, unchanged
semaphore count on invalid wait-any/all inputs, and cleanup when a
blocked wait retries with invalid arguments. A self-authored PE creates
an event with nonzero upper register bits, observes two polls and one
successful acquisition, checks that a successful timeout preserves
the previous last error, then checks invalid-handle and non-owner
errors through GetLastError.

Kernel/OS services was reviewed and remains at 14%, giving the
same weighted estimate of 34.38% (34.4% displayed). This is an ABI and
error-path correction within already counted wait-object families,
not a new kernel subsystem, naming/security model or title compatibility.

### VEX packed shuffle review

The native word permutations previously disagreed with the real
instruction, and the interpreter did not implement the VEX high/low
word forms at all. The three forms (VPSHUFD, VPSHUFHW, VPSHUFLW) now
select four elements from the appropriate dword lane or word half,
without crossing a 128-bit lane. Both backends require all four encoded
VEX.vvvv bits to be ones before reading the operand. The Python block
delegate shares the interpreter semantics. The native block engine
continues to use its existing fallback path for these instructions.

The [shuffle tests](../tests/test_vpshuf.py) compare all 3,072
instruction/length/source/control combinations across the four engines
against a byte-selection oracle, independently confirmed by GNU assembly
on a real AVX2 CPU. Separate cases cover the three-byte W-ignored
prefix, high registers, self-aliasing, RIP-relative addressing, complete
memory reads even for repeated selectors, invalid vvvv values, the upper
YMM half and preserved flags. See the
[Intel instruction set reference](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html),
volume 2, for these instruction semantics.

CPU and recompiler coverage were reviewed. CPU remains 37% and
recompiler 98%, so the weighted estimate stays 34.38% (34.4% displayed).
This is a correction and extension within an existing SIMD family,
not full AVX2 coverage or additional commercial-title compatibility.

### Decoded texture component swizzle review

The synthetic sampler now accepts independent selectors for the four
decoded RGBA channels, including constant zero and opaque one. It
keeps the selection across binds, applies it to every addressed tap
before filtering, and uses the resulting alpha for fragment discard,
blend and depth/stencil updates. It never rewrites the encoded source
or mip data, and constant mappings still require valid, non-feedback
sources. The legacy identity mapping remains the default.

Six [swizzle tests](../tests/test_gpu_swizzle.py) check all 5,184
selector/format combinations (6 to the fourth power times four
formats). They compare explicit swizzles to independently expanded RGBA
mips across 192 combinations of format, swizzle, fractional level,
filter and wrap modes, using both the quad and perspective triangle
paths. They also verify alpha, blend and depth/stencil order, mip
storage and bind state, rejected and split ring packets, and a
self-authored PE rendering grayscale, component selection and restored
identity as exact RGBA pixels.

GPU coverage was reviewed and remains 24% (34.38% weighted total,
34.4% displayed). This improves the existing texture sampler, not the
hardware resource descriptors or a complete graphics pipeline, and
does not establish any commercial-title compatibility.

### Periodic waitable timer review

Relative timers now support a positive signed LONG period in
milliseconds. The clock retains the phase from the initial rounded
deadline, coalescing any missed periods into a single signal.
Auto-reset timers can be acquired on later periods, one acquisition
per delivered signal; manual-reset timers stay signaled until rearmed.
A repeat beyond the virtual clock range stops the timer without
losing its final signal. Cancellation preserves a delivered signal,
and a one-shot rearm clears both period and signal. Timer deadlines
never force an idle jump when a periodic object is already signaled
or has no unsuspended blocked waiter.

The six added [timer tests](../tests/test_waitable_timer.py) cover
missed periods and exact phase, manual/auto reset, two simultaneous
waiters consuming signals once per period, atomic wait-all and
suppression of unproductive repeat wakes, suspended waiters, period
argument validation, cancellation and overflow. A self-authored PE
waits for two successive signals exactly 2,000 virtual microseconds
apart, with an immediate poll timing out between them. The idle clock
advances without retiring waiting instructions; after cancellation,
the next poll times out. The existing relative one-shot tests remain.

Kernel/OS services moves from 14% to 15% for repeatable virtual-clock
notifications, including a bounded idle-scheduler model for recurring
objects. The weighted estimate goes from 34.38% to 34.53% (34.5%
displayed). These are deterministic relative timers, not real-time
scheduling, UTC timers, APCs or host/hardware timer integration.

### Deferred PCM playback review

The mixer can gate a voice for a bounded number of output frames.
Several separately submitted voices can therefore begin playing at
the same output frame, regardless of source rate or queue structure.
A pending delay freezes the source cursor but not gain automation,
other voices or the guest clock. The six [delay tests](../tests/test_audio_delay.py)
check simultaneous starts, idle and paused expiry, replacement
and queue transitions, retargeting and cancellation, fractional
cursor preservation, a bulk jump across the delay and a partial
loop, bounded arguments and a self-authored PE whose WAV begins
with exactly four silent frames followed by three known samples.

Audio coverage remains 20% after review: the gate adds scheduling
within the existing synthetic PCM mixer, not a new codec, audio
library or device implementation. The weighted estimate remains
34.53% (34.5% displayed), not a commercial-title compatibility rate.

### Constant and slope-scaled depth bias review

Depth-tested solid and textured triangles can apply a signed constant
offset plus a fixed-point multiplier of the maximum absolute depth
gradient. The offset is computed once from the triangle plane
using integer ratios, independent of vertex order and clipping.
Rounded interpolated depth is offset and saturated before the
usual comparison and optional write; stencil, transparency, clear,
non-depth draws and coverage retain their prior rules.

Six [depth-bias tests](../tests/test_gpu_depth_bias.py) compare 216
combinations of affine depth planes, vertex permutations, bias
and both drawing paths against a separately evaluated rational
plane (12,960 covered depth values), with an independent screen
coverage predicate. They exercise coplanar ordering, stencil
fail/pass, write-disable, signed extremes, saturation, clipping,
attachment state, split rings and degenerate and transparent
triangles. A self-authored PE draws three coplanar coloured
triangles; the closer biased pass wins, the farther one fails, and
the display surface and depth match the expected values.

GPU coverage remains 24% after review: this extends depth-state
control within the same synthetic rasterizer, not a new hardware
pipeline or graphics API. The weighted estimate remains 34.53%
(34.5% displayed), not a commercial-title compatibility rate.

### Legacy SSE2 packed shuffle review

PSHUFD, PSHUFHW and PSHUFLW are emitted for register and memory
sources. The word forms also gain direct C and Python JIT execution;
all three leave scalar flags and the upper YMM half unchanged.
The native implementation shares the pure 128-bit permutation with
the VEX forms and retains their distinct upper-half semantics.
The complete 16-byte source is read before a destination update;
RIP-relative addressing includes the immediate, and the block
decoder's F2/F3 handling stays limited to these two word shuffles.

Eight [legacy shuffle tests](../tests/test_pshuf.py) exercise all
2,304 combinations (three instructions, register alias, separate
register or memory, and every control byte) across the four engines.
The native blocks retire all 768 operations in each test program,
with only HLT interpreted. An independent GNU x86-64 assembly
oracle executes all 2,304 combinations on actual SSE2 hardware.
High XMM registers, REX.W, scaled addresses, RIP-relative addressing,
memory faults, upper YMM state and malformed operation words are
checked; the six VEX shuffle regressions still pass. The GCC histogram
fixtures at -O2 and -Os match the Linux oracle (11,745 and 11,678
steps, respectively, with five interpreter fallbacks apiece).

CPU 37% and recompiler 98% remain unchanged after reviewing
the new implementation: the interpreter already supported these
three instructions, and emitting them removes fallbacks within
the existing SIMD subset, rather than adding a broad instruction
family. The weighted estimate remains 34.53% (34.5% displayed).

### Virtual file last-error review

When the thread-service option is active, every virtual-file service
now reports failures through the existing per-thread last-error slot.
Missing names, search exhaustion, wrong-kind/closed handles, denied
metadata-only access, invalid arguments and negative seeks have
distinct codes; normal successes preserve the value. In particular
a valid legacy seek with an all-ones low DWORD explicitly sets
NO_ERROR, so it is distinguishable from failure. Size, cursor,
search state and checked guest outputs retain their earlier rules.
This follows the documented [SetFilePointer](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-setfilepointer)
and [FindNextFileW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-findnextfilew)
distinctions within the synthetic API; no actual host files or
access-control semantics are added.

Seven [file-error tests](../tests/test_vfs_errors.py) distinguish
these outcomes, including successful EOF and the ambiguous seek
with or without the high pointer. They check atomic failure of
guest output spans and search cursors, bounded handles, two
cooperative threads reporting different values, and a self-authored
PE observing its last-error slot after a successful ambiguous seek
and a repeated CloseHandle through the combined dispatcher.

Kernel/OS coverage moves from 15% to 16% because guest code can now
recover and branch on file-service outcomes rather than receiving
only an ambiguous sentinel. The weighted estimate goes from 34.53%
to 34.68% (34.7% displayed). Storage remains 3%: the file namespace
is still immutable, flat and explicitly supplied by the caller.

### Texture border addressing review

The synthetic sampler now accepts a fourth independent address mode.
A tap outside a border-addressed axis resolves to a configurable
decoded RGBA8 colour, rather than a clamped, repeated or mirrored
texel. That colour participates in the existing component swizzle,
nearest/bilinear filtering and the explicit fractional mip selection.
In-bounds texels still use the original format and pitch decoding;
the valid nonoverlapping source requirement remains in force.

Six [border tests](../tests/test_gpu_border.py) compare 20,736
individual samples with an independently specified tap oracle across
the four supported formats, pitched rows, small and single-texel
dimensions, both filters, all 16 axis-mode pairs and signed coordinates.
They also verify fractional mip results in quads and perspective-correct
triangles, transparent border discard before depth/stencil writes,
persistent and invalid state, split ring packets, and exact pixels from
a self-authored PE.

GPU coverage remains 24% after reassessment: configurable border
addressing completes another part of the existing synthetic
sampler, but does not add a new hardware rendering stage or real
surface descriptor support. The weighted estimate stays 34.68%
(34.7% displayed); no evidence of commercial-title compatibility.

### Legacy packed extrema review

Four legacy SSE2 instructions select the unsigned-byte or signed-word
minimum or maximum of two packed operands: `PMINUB/PMAXUB` and
`PMINSW/PMAXSW`. The interpreter already had them; the Python JIT
now calls the same lane-selection helper. Native direct and emitted
execution share an unsigned comparison with a sign-bit transform for
signed words. They read the full 16-byte source before writing and
leave scalar flags and the upper YMM half unchanged. Existing relaxed
alignment applies; mandatory 66 and invalid kind checks remain.

Six [extrema tests](../tests/test_sse_minmax.py) compare 9,392 lane
pairs (including padding) across both selections: every unsigned
byte against sixteen representative values, all signed boundary pairs
and seeded signed words. Register, memory and self-aliasing are
checked on all four engines and on real SSE2 hardware using GNU
assembly with aligned memory. RIP-relative and scaled-index sources,
full-span faults and reserved prefixes have separate fixtures. The
freestanding GCC histogram still matches Linux at both optimization
levels: 11,745 and 11,678 guest steps, each with five block fallbacks.

CPU coverage remains 37% and the block recompiler remains 98% after
reassessment. Removing fallbacks for four operations within the
existing SSE2 subset improves parity, but adds no broader ISA family.
The weighted estimate remains 34.68% (34.7% displayed).

### Critical-section review

The opt-in Win64 sync services now include recursive, address-keyed
critical sections in a separate bounded table, not a HANDLE object.
The guest provides aligned 40-byte opaque storage. The three
initialization variants validate lifetime and span, TryEnter is a
nonblocking poll, and Enter suspends the caller until a final release
lets it retry. Woken but pending retries prevent deletion and
suspension does not grant ownership. Invalid operations and owner
termination yield deterministic diagnostics rather than pretending to
acquire an abandoned critical section. This follows the documented
[critical-section model](https://learn.microsoft.com/en-us/windows/win32/sync/critical-section-objects)
within the cooperative interpreter's constraints: no host critical
sections, spin loops, guest structure internals or exception delivery.

Seven [tests](../tests/test_critical_sections.py) verify bounded
nonoverlapping storage, exact initialization and capacity, recursive
ownership and contention, wake/retry and suspension, poisoned owners
invalid lifetime operations and that imports remain opt-in. A self-authored PE creates a worker,
observes its failed TryEnter, releases the owner's two recursive
acquisitions, then joins the worker and checks exact recorded values.
It completes in fewer than 200 retired instructions.

Kernel/OS coverage moves from 16% to 17% because guest code can now
use process-local address-keyed recursive locks independently of
kernel handles. The weighted estimate goes from 34.68% to 34.83%
(34.8% displayed). Full OS synchronization and hardware scheduling
remain absent.

### Scalar arithmetic and condition-code review

Ten public RDNA 2 SOP2 arithmetic instructions now share the
standalone and wave32 scalar interpreter. The unsigned subtract forms
propagate borrow between words; signed add/subtract compute overflow.
Signed and unsigned extrema report whether the first operand wins
strictly. Low-word multiplication preserves SCC, and absolute difference
first wraps the difference to a signed dword, including INT_MIN.
The public [RDNA 2 ISA](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna2-shader-instruction-set-architecture.pdf),
sections 5.4 and 12.1, defines these encodings and SCC results. LLVM
gfx1030 disassembly independently confirms all ten opcode values.
Only the existing ordinary SGPR destination and bounded source/branch
rules are accepted.

Six [arithmetic tests](../tests/test_rdna_scalar_arithmetic.py)
compare 3,620 operation/input/initial-SCC combinations against a
separate integer oracle in both interpreters, observing both the result
and SCC. They check multiword borrow chains, overflow-controlled
branches, equality ties, empty EXEC and bad encodings. A self-authored
PE generates an opaque texel and a 32-lane gradient using the new
scalar arithmetic and displays both.

GPU stays at 24% after reassessment. These operations enrich the
existing uniform arithmetic/control subset but do not add another
shader pipeline stage or hardware scheduling model. The weighted
estimate remains 34.83% (34.8% displayed).

### PCM voice-state review

A new checked synthetic guest query exposes the current buffer, pending
count, active/paused/looping/delayed flags, source rate, fractional
cursor, delay and resampling mode in a fixed 48-byte record. Separate
saturating 64-bit lifetime counters distinguish whole source-frame
consumption from completed one-shot buffers. They retain their totals
across replacements, count multiple short-buffer transitions in one
output interval, and clip at the actual end instead of counting silent
overrun. Loops count consumption without falsely reporting completion.
The existing sample output and clock semantics are unchanged.

Six [voice-state tests](../tests/test_audio_state.py) check exact
queue crossings at twice the mixer rate, fractional paused and delayed
loops, bulk and incremental clock jumps, end-of-queue clipping, saturating
totals and rejection before synchronization/output writes. A self-authored
PE queues two PCM buffers and checks its state after both have been
consumed, with the exact five audible stereo frames also verified.

Audio coverage moves from 20% to 21% because a guest can now manage
streaming refill and distinguish queue exhaustion from cursor reset.
The weighted estimate moves from 34.83% to 34.86% (34.9% displayed).
This still does not implement XAudio API compatibility, host audio
devices, codecs or a hardware mixer.

### Filtered alpha-test review

Both synthetic textured paths now expose eight comparisons of the final
sampled alpha byte against a reference byte. The original nonzero-alpha
discard is the initial greater-than-zero state, rather than a separate
unconditional rule. Explicit comparisons can therefore retain a transparent
sample, whose colour and depth/stencil effects follow the selected existing
states. Rejected samples have no colour, depth or stencil effects, even
with nontrivial stencil failure operations. The test sees the decoded,
swizzled, filtered and mip-interpolated result, not a raw texture byte.

Six [alpha tests](../tests/test_gpu_alpha.py) verify 12,288 combinations
of reference, comparison and alpha across both raster paths, the four
blend equations when zero alpha is explicitly retained, fractional mips
with swizzled alpha, stencil failure/depth failure ordering and split
ring validation. A self-authored PE produces exact cutout and restored
legacy pixels. Existing guests keep the default behavior.

GPU remains 24% after reassessment: the new fixed predicate improves
fragment-state coverage but adds no hardware command stream, programmable
fragment stage or GPU scheduling. The weighted estimate stays 34.86%
(34.9% displayed), not a measurement of commercial game compatibility.

### Dynamic TLS last-error review

The four opt-in dynamic TLS calls now share the caller's existing
TEB-backed last-error machinery when thread services are enabled.
A valid slot containing zero is distinguishable from a rejected index:
successful TlsGetValue clears the error even for a nonzero pointer, as
specified by the public [TlsGetValue documentation](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-tlsgetvalue).
The synthetic table requires a live allocation; invalid indexes set 87,
allocation exhaustion sets 8, and successful allocate/free/set preserve
the error. TLS alone remains opt-in without exposing thread imports.

Six [TLS error tests](../tests/test_tls_errors.py) distinguish valid zero,
full-width pointers, dirty high DWORD index bits, freed and unallocated
indexes, exhaustion and reuse. Two actual cooperative threads verify
independent last-error slots and cleared recycled values. A self-authored
PE records twelve values from interleaved calls and proves that a
worker's failed lookup does not affect the owner's error. The old
runtime left both successful and failed lookups' errors unchanged.

Kernel coverage remains 17% after reassessment. This fixes an important
contract of an already supported dynamic TLS family, not static module
TLS for workers, FLS or actual OS threading. The weighted estimate stays
34.86% (34.9% displayed).

### Legacy packed average review

The native decoder, emitted blocks and Python JIT now keep the
legacy SSE2 PAVGB/PAVGW operations in their fast paths. Each unsigned
byte/word lane adds its operands with sufficient width, then rounds the
average upward independently; memory forms check the entire 16-byte
operand before committing any lane. The original relaxed memory
alignment model, preserved scalar flags and untouched upper YMM halves
are unchanged. The public
[Intel instruction set reference](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
defines the encodings and rounding rule.

Six [average tests](../tests/test_sse_average.py) check every ordered
byte pair (65,536), another 1,168 word pairs including boundaries and
seeded values, register and memory aliases in all four engines, extended
registers, RIP-relative and scaled-index operands, invalid prefixes and
short memory reads. The independent integer oracle splits the input
halves before computing the rounded result. GNU x86-64 SSE2 assembly
also checks the exact same inputs on the host. The three fast paths
previously fell back for these instructions. The existing GCC histogram
fixtures still match native Linux at both optimization levels, with
11,745 / 11,678 guest steps and five block fallbacks each.

CPU remains 37% and recompiler 98% after reassessment. The reference
interpreter already supported these operations; the fast paths no
longer need to leave their blocks for them, but wider SIMD and register
allocation remain incomplete. The weighted estimate stays 34.86%
(34.9% displayed).

### Indexed geometry assembly review

The solid and textured indexed draw paths now share a bounded primitive
assembler. The guest selects two- or four-byte indices, triangle lists
or triangle strips and optional restart for strips using the all-ones
index of the selected width. Odd strip triangles reverse their first
two vertices, including parity advancement on degenerate triangles;
each restart resets parity. The legacy 32-bit list stays the default.
Whole index/vertex spans and the original vertex bounds are checked before
any draw; the zero-length and invalid-offset cases cannot read beyond VRAM.

Seven [geometry tests](../tests/test_gpu_geometry.py) check exact front-
and back-culled rectangles with degenerate prefixes, consecutive cuts,
short segments and shared edges, both index widths and raster paths.
They exercise the highest valid vertex and a 16-bit index buffer ending
exactly at VRAM's boundary, invalid late indices, invalid textured
vertices, state rejection and partial ring commands. Ninety-six seeded
strip batches are compared with explicit triangle list assembly, including
depth and stencil. A self-authored PE draws one solid and one textured
rectangle using the new strip path and checks every pixel.

GPU coverage moves from 24% to 25%: the synthetic geometry stage now
supports a second primitive topology with restart as well as compact
index streams, rather than only fixed-width lists. The weighted estimate
moves from 34.86% to 35.11% (35.1% displayed). This still is not an RDNA
command processor, a programmable vertex stage or evidence of game
compatibility.

### Buffered controller button review

A guest can now drain each synthetic controller's bounded FIFO of
timestamped button presses and releases. Effective changes are recorded
at their scripted time rather than the next poll. The set of visible
buttons falls to zero on disconnect and returns to the latched mask on
reconnect; each scripted line is one coherent update. Duplicate masks
and analogue-only changes do not create button events. The guest can
query pending records and cumulative saturating overflow loss. Checked
output spans prevent rejected or empty reads from consuming records or
overwriting the output. The original controller state and virtual motor
semantics are unchanged.

Seven [button-event tests](../tests/test_input_events.py) check same-tick
ordering, delayed observation, simultaneous connection and button
updates, per-channel FIFO overflow, exact timestamp and little-endian
record layouts, invalid pointers and imports, and count saturation.
A self-authored PE reads four complete changes at the same tick even
though the current mask is zero, drains the FIFO and checks its stats.

Input coverage moves from 14% to 16% because guest software can now
receive asynchronous button transitions and detect lost records instead
of relying solely on snapshots. The weighted estimate moves from
35.11% to 35.17% (35.2% displayed). This still is not XInput, host
controller access, wireless protocols or hardware output.

### Legacy packed word multiplication review

The native decoder, emitted blocks and Python JIT now keep the three
legacy SSE2 word products in their fast paths: PMULLW retains the low
16 bits, PMULHUW the high word of an unsigned product, and PMULHW the
high word of a signed product. Each product fits in 32 bits; signed
high-word extraction converts the full product to unsigned before
shifting in the C core. The full checked 16-byte source is captured
before any destination writes, with the existing relaxed alignment
model. Scalar flags and upper YMM halves remain unchanged. The public
[Intel instruction set reference](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
defines these encodings and results.

Six [multiply tests](../tests/test_sse_multiply.py) cover 4,240 word
pairs per operation (all boundary combinations and 4,096 seeded pairs),
register, memory and self-aliasing forms in all four engines, extended
registers, RIP-relative and scaled-index operands, invalid prefixes
and short memory reads. The independent oracle selects bytes of the
full product, and GNU x86-64 SSE2 assembly checks the same inputs.
All three fast paths previously fell back for these forms. The mixed
fallback fixture now uses PSADBW to retain its original coverage.

CPU remains 37% and recompiler 98% after reassessment. The reference
interpreter already supported the operations; the fast paths close a
specific SIMD gap rather than adding a broad new CPU capability.
The weighted estimate stays 35.17% (35.2% displayed).

### Unsigned 8-bit PCM review

The synthetic source format is no longer limited to signed 16-bit
samples. Four opt-in guest imports accept unsigned 8-bit mono or
interleaved stereo for submissions and queues. Each buffer is
normalized into the existing signed 16-bit stereo snapshot before
playback: zero maps to −32768, midpoint 128 maps to zero, and 255
maps to 32512. No additional precision is invented. Input byte counts
are checked according to the source format, and normalized storage
remains bounded by the existing frame and queue limits.

Six [PCM format tests](../tests/test_audio_pcm8.py) check all 256
unsigned values in mono and stereo, source snapshot immutability,
linear interpolation across mixed-format queues, box sampling at
96 kHz with loop boundaries and independent gains, rejected formats,
counts and truncated/unreadable memory, and exact maximum-frame and
pending-buffer bounds. A self-authored PE queues mono and stereo u8
buffers and verifies five signed stereo frames and the completed
source counters. The capture and existing s16 APIs remain unchanged.

Audio coverage moves from 21% to 22% for the first additional input
sample representation, proven through the same guest, mixer and
capture path. The weighted estimate moves from 35.17% to 35.20%
(35.2% displayed). This adds no codec, external device, multichannel
speaker configuration or hardware audio engine.

### Shared/exclusive lock review

Synthetic Win64 SRW locks are distinct from recursive critical
sections and waitable mutex handles. Explicit initialization and
static zeroed eight-byte storage are supported. Each live record
tracks independent shared readers or a single exclusive writer:
a writer waits until the last reader releases, and readers cannot
acquire during exclusive ownership. Try calls do not block, ownership
and release mode are checked, and a pending retry keeps its record
live after a wake or suspension. Idle records are reclaimed, with
a separate 64-live-lock cap and no overlap with live critical
sections. Invalid usage and owner termination give diagnostics;
there is no abandoned acquisition, recursive conversion or fairness
claim. The model follows the documented
[SRW lock API](https://learn.microsoft.com/en-gb/windows/win32/sync/slim-reader-writer--srw--locks)
for supported operations, not the native in-memory implementation.

Eight [SRW tests](../tests/test_srw_locks.py) verify two simultaneous
readers, exclusive acquisition after the final reader leaves, both
nonblocking paths, matching releases, invalid/overlapping storage,
live-record capacity and reuse, blocked and suspended retries,
reader and writer termination, and import opt-in. A self-authored PE
demonstrates the worker reading during a shared lock, blocking on
exclusive acquisition, and writing only after the main reader
releases. The existing recursive critical-section tests still pass.

Kernel coverage moves from 17% to 18% for a separate, guest-visible
shared/exclusive synchronization primitive proven across cooperative
threads. The weighted estimate moves from 35.20% to 35.35%
(35.4% displayed). This does not implement condition variables,
native thread scheduling, an OS kernel or commercial titles.

### Wave32 integral FP32 rounding review

Four public RDNA 2 VOP1 operations now return integral-valued FP32
results: V_TRUNC_F32 toward zero, V_CEIL_F32 upward, V_RNDNE_F32
nearest with ties to even, and V_FLOOR_F32 downward. The existing
fixed synthetic FP mode preserves subnormal inputs for the rounding
decision and the input sign on zero results, passes infinities
unchanged and canonicalizes NaNs. Active lanes alone update their
destinations, with scalar/inline/literal sources and VCC preserved.
The encodings follow the
[AMD RDNA 2 ISA reference](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna2-shader-instruction-set-architecture.pdf)
(section 12.8); LLVM gfx1030 disassembly confirms register, inline
and literal forms for each operation. No hardware execution is implied.

Six [rounding tests](../tests/test_rdna_round.py) compare 14,336 lane
results (all 256 exponents, both signs, six mantissas and seeded
words per operation) to an exact rational oracle decoded from the
raw FP32 fields, plus signed zeros, ties and adjacent values, active
masks, scalar and high-register sources, invalid encodings and literal
boundaries. A self-authored PE draws a 32-pixel texture whose red,
green and blue bytes encode floor, ceil and nearest-even respectively.

GPU remains 25% after reassessment. These operations fill a narrow
gap in the existing synthetic FP32 arithmetic rather than adding a
new shader stage or hardware floating-point modes. The weighted
estimate remains 35.35% (35.4% displayed).

### Independent colour and alpha blend review

The synthetic textured fragment path can now select separate RGB
and alpha equations rather than only four fixed blend modes. Each
equation chooses add, subtract, reverse subtract, minimum or maximum,
with zero/one, source/destination component and alpha factors and
their inverses. The two weighted terms are combined before rounding
once and saturating to the byte range; minimum/maximum ignore the
factors. The same filtered texture sample and pre-write destination
feed both equations. Alpha test, triangle depth/stencil and final
colour masking keep their existing ordering; legacy mode selection
restores the original fixed equations, and solid draws/clears/copies
remain unchanged.

Six [blend-equation tests](../tests/test_gpu_blend_equation.py) cover
all 500 operation/factor combinations for both independent equations
with four source/destination samples, including zero/full alpha,
for 4,000 draws across the quad and triangle paths with a rational
oracle. They also check invalid-state atomicity, rebind persistence,
legacy reset, filtering and alpha/depth/stencil/mask order, split
ring commands, and two self-authored PE fixtures producing exact
pixels for all five operations.

GPU coverage moves from 25% to 26% because guest software can now
express independent colour and alpha compositing equations beyond
the small set of legacy presets. The weighted estimate moves from
35.35% to 35.60% (35.6% displayed). This still is not programmable
hardware blend state, sRGB conversion, a complete RDNA pipeline or
evidence of game compatibility.

### Grouped packed arithmetic review

Legacy SSE2 PMULUDQ now widens unsigned even dwords into independent
64-bit products; the reference interpreter previously did not decode
this form. PMADDWD sums pairs of signed word products modulo 2^32,
and PSADBW reduces eight absolute unsigned byte differences into
each zero-extended qword. All three are compiled in native blocks
and the Python JIT and execute in the direct native decoder, retaining
checked 16-byte source spans, relaxed ALU alignment, preserved
scalar flags and untouched upper YMM halves. The existing VEX
VPMADDWD helper had saturated the one positive overflow case:
both pairs of words equal to -32768. It now wraps to 0x80000000
in both widths, as defined in the
[Intel instruction set reference](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).
The mixed-fallback fixture uses uncompiled PUNPCKLBW with exact
interleaved-byte output to retain its original coverage.

Eight [grouped arithmetic tests](../tests/test_sse_grouped.py) use
all 289 pairs of independent boundary vectors and 512 seeded pairs
per legacy operation, including the wrap case, ignored odd dwords
and maximum byte differences. All three form variants agree in the
four engines, with extended registers, RIP-relative and scaled-index
operands, invalid prefixes and short source reads. GNU SSE2 assembly
checks the same 2,403 vectors and their register/memory/self forms
on the host. A separate GNU AVX2 oracle and the four guest engines
verify VPMADDWD's wrap in both vector widths and both source forms.
The existing GCC histogram fixtures still match native Linux at both
optimization levels, with 11,745 / 11,678 guest steps and five block
fallbacks each.

CPU remains 37% and recompiler 98% after reassessment. The grouped
arithmetic fills a focused gap and corrects an existing vector corner
case, but does not expand the wider execution model enough for a
coarse subsystem score change. Weighted estimate stays 35.60%.

### Stereo gain automation review

The synthetic audio endpoint can now crossfade independent left and
right gains with one bounded output-clock duration, while the master
envelope follows its own timeline. Both envelopes keep original
endpoints, round absolute interpolation rather than accumulated
increments, and advance across idle, paused, delayed and skipped
capture frames. Retargeting or setting one gain family never cancels
the other. The existing normalized PCM and sample scaling paths are
unchanged.

Six [channel-envelope tests](../tests/test_audio_channel_ramp.py)
check exact Fraction references with simultaneous master and channel
ramps, 44.1 kHz source timing, independent cancellation, queued mono
and stereo buffers, handle reuse, 180,000-frame bulk advances and
validation before synchronization. A self-authored PE resolves the
new four-argument import and produces exact stereo PCM samples,
including the idle tick before submission.

Audio remains 22% on review: per-channel envelopes refine the existing
PCM mixing model without introducing codecs, hardware, a band-limited
resampler or XAudio2. Weighted estimate stays 35.60%.

### Point and line topology review

The indexed assembler accepts point lists and pairs of line endpoints
with either 16- or 32-bit indices. Points shade their integer pixel;
lines select one nearest minor-axis pixel per integer major-axis
coordinate, ties toward positive infinity, with inclusive endpoints.
Clip the iteration to the active raster bounds before visiting samples:
even opposite signed-DWORD endpoints cost at most 64 candidates, and
texture/depth interpolation still uses the original endpoints. A
coincident pair emits the first vertex once, and culling applies only
to triangles. Solid primitives keep the colour-only path, while
textured points and lines share triangle filtering, mip selection,
alpha, depth/stencil, custom blend and mask policy. Perspective weights
and linear depth use exact integer ratios; non-triangles use only the
constant depth bias.

Eight [point/line tests](../tests/test_gpu_points_lines.py) compare
428 draws (107 endpoint pairs, both directions, both solid and
textured paths) to an independent Fraction coverage oracle, check
full signed-coordinate endpoints, duplicate indices and coincident
vertices, positional perspective and alpha, trilinear blending and
feedback rejection, invalid batch atomicity, ring splits and a
self-authored PE drawing exact pixels in both new topologies.

GPU coverage rises from 26% to 27% because the device now accepts
and renders its first non-triangle primitive families through both
indexed paths. The weighted estimate moves from 35.60% to 35.85%
(35.9% displayed). This synthetic one-pixel rasterizer does not implement
hardware line/point rules, multisampling, wide primitives or a real
RDNA command processor; no commercial title has run.

### Critical-section condition wait review

The cooperative runtime now supports InitializeConditionVariable,
SleepConditionVariableCS, WakeConditionVariable and WakeAllConditionVariable.
A bounded per-thread record separates the condition sleep from section
reacquisition. Registration and release occur in one scheduler step;
a selected or expired waiter clears its condition deadline before
retrying the original lock, so it cannot return unlocked or repeatedly
expire during contention. Finite timeouts use the guest clock; the
exact deadline wins over a simultaneous notification and a prior
notification remains successful even across suspension. Wake-one and
wake-all are not sticky and do not reach waiters on other addresses.
Sections with sleepers cannot be deleted, active opaque storage
cannot alias other locks, and an owning thread's termination yields
the existing poison diagnostic.

Eight [condition-variable tests](../tests/test_condition_variables.py)
exercise static and explicit initialization, zero polls, contention on
reacquisition, finite expiry, suspended notifications, wake-one/all,
separate addresses, invalid aliases, and poison. A self-authored PE
releases its owned section while sleeping, observes a worker's value
42 after a notification, preserves last error 99, then re-enters and
times out with 1460 after a three-millisecond virtual clock jump.
The test's two matching Leave calls ensure ownership was regained.

Kernel coverage rises from 18% to 19% for this first condition-variable
protocol and its integrated lock reacquisition. Weighted estimate
35.85% to 36.00% (36.0% displayed); no native concurrency, SRW condition
waits, complete Windows sync or commercial title execution.

### SRW condition wait review

The same condition protocol now accepts SleepConditionVariableSRW.
The wait record distinguishes a critical section from exclusive or
shared SRW ownership, and an SRW record remains live during either
the condition phase or lock reacquisition. The original acquisition
mode is restored after wake or timeout, including after suspension.
Ordinary lock release cannot select a sleeper; it only wakes lock
contenders. A notification remains separate from the ownership test.
Invalid flags or mismatched ownership leave the original lock intact.

Eight additional [condition tests](../tests/test_condition_variables.py)
cover shared/exclusive zero polls, invalid flags and aliases, retained
lock storage, contended reacquisition, expiry while two readers still
hold a lock, wake-all with two shared waiters, mixed modes, owner
termination and a notification during suspension. The independent PE
fixture runs with both SRW modes: a worker acquires the exclusive lock
and publishes 42 while the main thread sleeps; notification preserves
last error 99, and a later three-millisecond timeout returns 1460
with the original lock reacquired in each case.

Kernel coverage remains 19%: this extends the existing condition
protocol to both SRW modes rather than introducing a new independent
subsystem. The weighted estimate after review remains 36.00%.
Native thread scheduling, complete Win32 synchronization, spontaneous
wakes and commercial-game execution are still outside this model.

### Saturating narrowing pack review

Legacy PACKSSWB, PACKUSWB and PACKSSDW now stay in the direct native
decoder, Python JIT and emitted blocks. Both input halves are signed;
saturation bounds depend on the result type. This corrects two VEX
paths: opcode 67 in map 1 selects VPACKUSWB rather than a qword
comparison, and negative inputs to VPACKUSWB/VPACKUSDW clamp at zero.
The shared native helper takes a complete checked 16-byte legacy source
before changing the destination, preserves flags and upper YMM halves,
and computes into a separate result for register aliases. Its compiler
can use aligned vector spills, which exposed the emitter's misaligned
C-call stack. The frame now reserves 72 bytes after six register pushes
to meet the x86-64 calling conventions.

Nine [pack tests](../tests/test_sse_pack.py) exercise 2,448 boundary and
seeded vector pairs across all three legacy operations in the four
engines, high registers, distinct/memory/self forms, RIP-relative and
scaled-index addresses, invalid prefixes, truncated spans and malformed
emitter IR. GNU SSE2 assembly checks the same vectors on the host;
GNU AVX2 assembly checks sixteen combinations of four VEX packs,
two widths and two source forms. The host and Python oracle agree
on signed-input saturation (see the [Intel ISA reference](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)).

CPU remains 37% and recompiler 98% after review: this closes focused
integer-vector correctness and compilation gaps rather than providing
a new execution subsystem. Weighted estimate remains 36.00%;
no commercial title execution has been demonstrated.

### Depth snapshot texture and comparison review

The synthetic rasterizer can now bind exported D32/S8 snapshots as
eight-byte texture records with DWORD alignment. It reads the complete
record, uses the unsigned 32-bit depth and ignores stencil. The
comparison sampler tests a full-precision DWORD reference against each
raw depth tap before swizzle, bilinear filtering or fractional mip
selection. Passing and failing taps become opaque white and black;
when comparison is disabled the sampled depth becomes rounded
grayscale. Independent depth-border state handles out-of-range taps.
Comparison-enabled draws require a depth texture; old colour bindings
and default drawing still retain their previous semantics.

Eight [depth texture tests](../tests/test_gpu_depth_texture.py)
contrast 11,520 comparison samples with a rational reference over
all eight predicates, five references, sixteen address-mode pairs,
two filters and nine coordinate pairs. Adjacent raw depths that
quantize to the same byte remain distinguishable. Further cases
cover exact snapshot export and later attachment changes, pitched
and packed mip spans, overlapping color targets, filtered coverage
before alpha/depth/stencil, invalid and split ring packets, and two
self-authored PE fixtures that produce exact compared and filtered
pixels, including a guest-generated snapshot.

GPU rises from 27% to 28% for the first depth sampling view and
per-tap comparison filtering, closing an attachment-to-sampler gap
in both textured paths. Weighted estimate 36.00% to 36.25%
(36.2% displayed). This is a bounded synthetic view;
hardware surface descriptors, native depth sampling and a complete
shader pipeline are still absent. No commercial title has run.

### Optional controller dead-zone review

A synthetic controller slot can now retain independent left-stick,
right-stick and shared trigger thresholds across disconnection. The
filtered snapshot is separate from the raw state and does not change
the timeline, button transitions or motor capture. Axes are filtered
independently, with linear rescaling and magnitude rounding; both
asymmetric signed endpoints survive. Both new services remain opt-in.

Six [dead-zone tests](../tests/test_input_deadzone.py) sweep all 65,536
signed values at four thresholds and every trigger byte at five
thresholds against an independent rational reference, verify monotonic
output, separate controller configurations, disconnect/reconnect,
invalid output and configuration atomicity, and run a self-authored PE
which reads both calibrated and raw state.

Input remains 16% after review: this refines the existing synthetic
controller polling model without adding a separate hardware or guest
input protocol. Weighted estimate remains 36.25% (36.2% displayed).
No commercial titles or physical controllers have been tested.

### Legacy integer interleave review

All eight SSE2 PUNPCKL/H register and memory forms now compile without
falling back, in addition to the existing reference interpreter.
Matching eight-byte halves are interleaved at byte, word, dword or
qword width; the native helper shares the existing VEX lane routine
and commits a separate result, preserving aliases, scalar flags and
upper YMM halves. The existing model reads the complete memory source
before writing any lane, without emulating the hardware alignment
exception.

Seven [unpack tests](../tests/test_sse_unpack.py) contrast 2,176
boundary and seeded vector pairs (three operand forms each), using
independent byte-slice and GNU SSE2 assembly oracles. They also exercise
extended registers, RIP-relative and scaled-index operands, rejected
prefixes, short memory spans and malformed emitter operations.
The mixed-mode fixture now uses PINSRW to check fallback state transfer.
See the [Intel instruction set reference](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
for hardware semantics.

CPU remains 37% and recompiler 98%: this completes a focused structural
integer-vector group rather than adding a new execution subsystem.
Weighted estimate remains 36.25% (36.2% displayed), without commercial
title execution.

### Indexed instancing review

Both solid and textured indexed draws can reuse a geometry snapshot
with a table of up to 64 signed screen-space translations. The instance
count times the index count is bounded at 4096. Complete input spans,
all translated coordinates and the existing vertex attributes are
validated before the first instance. Rendering is ordered by instance
then primitive; texture coordinates, depth, perspective distance and
the existing raster state do not change between instances.

Eight [instancing tests](../tests/test_gpu_instances.py) compare 128
seeded batches against explicitly translated repeated draws, with both
index widths, all four topologies, restart, scissor, culling, additive
blending and depth/stencil. Other tests cover exact textured attributes,
instance records overwritten by the first draw, bounds at the VRAM
end, the full invocation limit, malformed late geometry and
translation overflow, target feedback, split ring commands and a
self-authored PE rendering both solid and textured instances.

GPU moves from 28% to 29% for the first bounded indexed instanced
draw path, rather than a new variation of a single-primitive draw.
Weighted estimate moves from 36.25% to 36.50%. This remains a
synthetic fixed-function translation model, without hardware
instance vertex streams, vertex shaders or commercial title execution.

### Tagged PCM completion review

The mixer retains a bounded FIFO of one-shot buffer completions per
voice. Each record includes the optional opaque tag from a stereo
s16 one-shot submission, its lifetime ordinal, the absolute
output-frame completion boundary and source frames consumed at that
boundary. Multiple completions in one output frame remain separate.
The exact earliest output boundary is derived from the rational
source phase and rate, including delay and bulk capture skips.
Replacement preserves unread completions, but discarded buffers,
loop wraps and lookahead do not invent completions.

Seven [completion tests](../tests/test_audio_completion.py) cover
96 kHz queue crossings, a 44.1 kHz rational oracle comparing bulk
and incremental synchronization, delay/pause/rate changes, replacement,
looping, bounded overflow and saturating counters, a rejected sink and
invalid spans. A self-authored PE consumes two tagged one-shot buffers,
reads both completion records and the queue statistics, and produces
the unchanged exact stereo samples.

Audio moves from 22% to 23% for the first individual guest-observable
buffer completion stream with its original timing rather than a
lifetime count alone. Weighted estimate moves from 36.50% to 36.53%
(36.5% displayed). This does not implement native asynchronous
callbacks, audio codecs or commercial title execution.

### Cooperative thread timing review

The scheduler retains a creation tick, frozen termination tick and
per-thread dispatch counter. A started interpreter step is charged
before the callback can switch threads; the counter includes service
dispatches and retries, but excludes virtual idle jumps and other
threads' work. GetThreadTimes converts the global timestamps to a
fixed epoch and dispatch counts to saturated 100 ns units. Live exit
time and kernel duration are defined as zero in the synthetic model.
All four disjoint output spans are checked before writing, including
the pointer in the fifth Win64 argument.

Five [thread timing tests](../tests/test_thread_times.py) cover
initial suspension, closed handles, invalid and overlapping spans,
saturation, a full scheduling quantum and two self-authored PE
fixtures. Both fixtures wait for a suspended worker, include five
milliseconds of virtual idle time and show that the worker's eight
dispatches count for only 80 FILETIME units regardless of ordinary
return or explicit thread exit. Combined dispatch counts match the
step count; the virtual clock also includes the idle intervals.

Kernel/service coverage moves from 19% to 20% for the first
per-thread execution accounting and timing query, not for faster
execution or a real kernel/user time split. Weighted estimate
moves from 36.53% to 36.68% (36.7% displayed). No commercial title
execution has been demonstrated.

### Consecutive vertex draw review

The solid and textured raster paths now accept consecutive vertex ranges
without an index stream. Both reuse the primitive assembly rules and draw
state of the indexed paths: a new strip starts at parity zero, and index
width and restart markers do not affect non-indexed geometry. Only the
selected range is snapshotted, preserving draw-local geometry even if it
aliases the render target. An incomplete list, out-of-range span or invalid
selected textured vertex rejects the draw before any writes.

Seven [range tests](../tests/test_gpu_vertices.py) compare 128 seeded
draws with their indexed equivalents across both raster paths and all
four topologies, check a selected range at the exact VRAM end with an
unmapped prefix, reject invalid ranges and late homogeneous-distance
errors, exercise render-target aliasing and ring wrapping, and render
two separate strips without any index data from a self-authored PE.

GPU remains 29%: the vertex submission interface is broader but this
reuses existing rasterization, not a new hardware execution stage.
The weighted estimate remains 36.68% (36.7% displayed); no native
hardware commands, complete vertex shaders or commercial title runs.

### Packed saturating arithmetic review

Eight legacy SSE2 byte and word signed/unsigned saturating add and subtract
forms now stay in all four engines, without changing scalar flags or the
upper YMM half. The native direct decoder and emitter share the existing
VEX saturation routines. The full 16-byte operand is checked before any
write under the core's relaxed alignment model, including register aliases.

Seven [saturation tests](../tests/test_sse_saturate.py) exercise every
ordered pair of byte values for each of the four byte operations and
1,168 boundary/seeded word pairs for each word operation (266,816 lane
pairs), with register, memory and self-alias forms. The GNU SSE2 oracle
executes the same cases on the host. RIP/SIB addresses, wrong mandatory
prefixes, incomplete memory spans and malformed emitted IR also have
explicit regressions.

CPU stays at 37% and recompiler at 98%. These instructions close a
legacy SIMD lane family already represented in VEX, without changing
the broader runtime or compiler boundaries. The weighted estimate
remains 36.68% (36.7% displayed); no commercial title runs.

### Three-source VOP3A review

The wave interpreter now accepts thirteen unmodified three-source integer
VOP3A operations from the public RDNA 2 ISA: signed/unsigned 24-bit
multiply-add, unsigned bitfield extraction and bit insertion, packed
byte average with per-byte rounding, bit/byte alignment, and three-input
signed/unsigned extrema and median. The new decoder checks both words
and any shared literal, rejects unsupported modifiers and more than two
distinct scalar sources, and marks operand/literal words as non-entries
for branches. The existing EXEC rule applies to every vector write,
including destination/source aliases, with VCC and SCC preserved.

Seven [ternary tests](../tests/test_rdna_ternary.py) compare 42,432 lane
results with independent bit-string, byte-slice and integer oracles;
all offset/width combinations, signed 24-bit edges and seeded triples
are exercised. Tests cover aliased VGPRs, scalar/literal operands, mask
preservation, truncated and invalid encodings, branch boundaries and
a self-authored PE rendering a byte-averaged texture. LLVM gfx1030
disassembled all thirteen opcodes in register and shared-literal
forms; the comparisons are software oracles, not an actual GPU run.

GPU moves from 29% to 30% for the first 64/96-bit VOP3A decoder and
three-general-source execution path; wider shader coverage still has no
hardware command streams, vertex/compute pipeline or GPU scheduling.
Weighted estimate is 36.93% (36.9% displayed), not game compatibility.

### Aggregate process timing review

GetProcessTimes uses the same atomic four-output FILETIME writer as
GetThreadTimes, including the fifth Win64 stack argument. Its duration
is the saturated sum of all recorded thread dispatches, including
terminated workers with closed handles. Process creation uses the
first thread's creation tick; exit is zero until all threads terminate,
then the last termination tick. Five
[process timing tests](../tests/test_process_times.py) cover worker
and main-thread exit order, closed handles, invalid spans, saturation
after summing and two self-authored PE fixtures whose aggregate time
matches the instruction count rather than the virtual idle clock.

Kernel/service coverage remains 20%: the aggregate query reuses existing
cooperative accounting and does not introduce another process, native
parallelism, or separate kernel execution. The weighted estimate stays
36.93% (36.9% displayed); no commercial title execution is demonstrated.

### Controller packet revision review

GetControllerPacket returns one checked raw snapshot with a per-slot
64-bit wrapping revision, last-change tick and connection flag. It
counts each effective visible input or connection change once after
merging the update fields. Hidden changes latch for reconnect, but
do not count while disconnected. Same-tick transitions count separately,
even when the next poll sees the original raw state. Filtered views,
motor output and button FIFO consumption are independent.

Six [packet tests](../tests/test_input_packet.py) include a seeded
2,048-update differential trace over all four slots (8,192 checked
snapshots), same-tick reversals, disconnect/reconnect, revision and
timestamp wrap, checked output spans and a self-authored PE reading
three connected/disconnected snapshots in the guest.

Input/peripheral coverage remains 16%: this adds change tracking
to the existing scripted device, not another peripheral or a physical
input interface. The weighted estimate stays 36.93% (36.9% displayed);
no commercial title execution has been demonstrated.

### Indexed RGBA and depth review

DRAW_INDEXED_SHADED combines the existing indexed geometry assembly with
four affine colour channels and a depth attribute in 16-byte vertex
records. It shares the final alpha, depth/stencil, blending and masked
colour writer with textured primitives, while requiring no texture. All
loaded indices and vertices are snapshotted before drawing. Triangle
winding, line clipping and the first vertex of a coincident pair retain
the earlier coverage rules; depth bias is applied before fragment testing.

Seven [indexed colour tests](../tests/test_gpu_indexed_color.py) include
96 triangle draws against independent rational colour and depth weights,
102 clipped lines in both directions, interpolated alpha, depth bias
against the existing solid path, stencil/depth/blend/write-mask ordering,
strip cuts, framebuffer aliasing, invalid spans, split ring submission
and a self-authored PE producing two exact coloured depth-tested points.

GPU coverage moves from 30% to 31% for the first indexed per-vertex RGBA
and depth pipeline with shared fragment state, independent of texture
sampling. The weighted estimate moves from 36.93% to 37.18% (37.2%
displayed). No hardware pipeline or commercial title execution has been
demonstrated.

### Wide PCM input review

Packed signed 24- and 32-bit mono/stereo inputs now normalize to the
existing stereo s16 queue by retaining each sample's high 16 bits.
The conversion is bit-exact and defined for every source code,
including negative values just below zero. The bounded mixer does
not claim 24- or 32-bit internal precision. All eight synthetic
submit/queue imports read the appropriate full source before
synchronizing and share the existing frame and queue limits.

Six [wide PCM tests](../tests/test_audio_pcm_wide.py) contrast endpoints,
quantization boundaries and seeded samples against an integer division
oracle in both channel layouts; check mixed-format fractional resampling,
tagged completion boundaries, looping, downsampling, gains, maximum
frame lengths and rejected spans; and exercise a self-authored PE with
a 24-bit mono buffer followed by a 32-bit stereo buffer. Its five exact
stereo frames and consumed/completed counters agree with the reference.

Audio remains 23%: the expanded input formats are reduced to existing
s16 storage, not a higher-precision mixer, codec or new hardware
interface. The weighted estimate stays 37.18% (37.2% displayed);
no commercial title execution has been demonstrated.

### Packed register/memory count shift review

All eight legacy SSE2 variable-count word/dword/qword shifts now execute
in the interpreter, Python JIT, direct native decoder and emitted
blocks. The count is the unsigned low qword of the full 128-bit source;
oversized counts saturate instead of wrapping to an imm8. The upper
source qword does not affect the result. The memory forms check the
entire 16-byte source; scalar flags and upper YMM halves are untouched.

Seven [count-shift tests](../tests/test_sse_count_shift.py) cover 5,760
instruction/operand pairs (including high count bits) in register,
memory and self-alias forms: 17,280 packed results per engine,
independently checked by integer division/multiplication and also on
a real GNU x86-64 SSE2 host. RIP-relative and scaled-index operands,
prefix rejection, truncated memory and reserved raw block IR are
checked independently. Both GCC histogram builds still match the native
Linux result (11,745 and 11,678 guest steps, five interpreted steps each).
CPU stays 37% and recompiler 98%: these extend
existing packed shift semantics to the missing legacy count encoding,
not a new SIMD width or register allocator. Weighted estimate stays
37.18% (37.2% displayed).

### Read-only virtual file mapping review

The virtual file service now supports unnamed read-only mapping handles
and exact guest views of existing caller-supplied bytes. The view offset
is aligned to 64 KiB, the unsigned length must fit within the mapping,
and both the 32-view cap and the 64 MiB arena are bounded by guest memory
quotas. The copy is readable but not writable or executable. Handles are
typed and non-recycled; closing the original file or mapping handle does
not affect an existing view. Unmapping checks exact base, length and
ownership token, and does not touch any host file or cursor.

Eight [mapping tests](../tests/test_vfs_mapping.py) cover partial and
whole views, empty files, wrong handle types, invalid modes and lengths,
limits, address collisions, exact unmap and ownership, and synthetic last-error
reporting. Self-authored PE fixtures in all four
engines exercise the fifth/sixth Win64 stack arguments and read four
exact bytes from an offset view after closing both handles before
unmapping; named and out-of-extent requests reject without a view.

Kernel coverage moves from 20% to 21% for the first file-backed guest
memory view and independent mapping/descriptor lifetime. Weighted
estimate moves from 37.18% to 37.33% (37.3% displayed). Storage-format
coverage is unchanged: no host mapping, writable sharing, executable
views, packages, virtual disks or commercial titles are implemented.

### Signed base vertex review

A synthetic base-vertex state command now decodes a signed DWORD and
applies it to each unsigned raw index before validating the effective
vertex number. The strip restart marker is recognized in the original
index width before addition, never rebased; invalid negative or
oversized effective values reject the whole batch without wrapping.
The checked vertex-prefix snapshot and all existing texture, fragment
and instancing checks remain in force. Nonindexed draws are unaffected.

Seven [base vertex tests](../tests/test_gpu_base_vertex.py) compare 200
rebased batches with explicit effective index streams across all five
indexed paths, both index widths, and all four topologies. They also
cover signed extrema, raw restart markers, non-wrapping sums, late
invalid indices, the final legal vertex at the VRAM limit, aliased
snapshots, texture prefix and feedback checks, split ring commands
and a self-authored PE exercising negative and reset base state.

GPU remains 31%: this adds a new index-addressing mode to the existing
synthetic assembler, not a hardware command stream, shader stage or
rendering pipeline. Weighted estimate stays 37.33% (37.3% displayed);
no commercial title execution has been demonstrated.

### Explicit PCM queue cancellation review

Two synthetic voice controls distinguish discarding pending buffers from
cancelling both current playback and the pending queue. Both synchronize
before deciding which buffers are still pending or active, preserving
consumption and completion records earned by elapsed playback. A flush
preserves the current rational cursor and removes future lookahead into the
discarded queue. A stop releases sample data and clears active/looping
state without inventing a completion; last-buffer length and cursor, gain
automation, pause, start delay, and lifetime history remain observable.
A new queue or submission can restart the allocated voice.

Eight [queue control tests](../tests/test_audio_queue_control.py) cover
fractional linear and box resampling, cancellation after multiple exact
completion boundaries, capacity reclamation and voice isolation, partial
cursors, loop cancellation, a paused voice and output-clock ramps/delay,
invalid handles before synchronization and a bulk clock jump beyond the
capture window. A self-authored PE in all four engines cancels a queued
buffer and partial current buffer, then completes a new tagged buffer;
its stereo capture and counters exclude the cancelled samples and tags.

Audio coverage moves from 23% to 24% for the first independent queue and
current-playback cancellation lifecycle, with explicit guest operations
and coherent state. Weighted estimate moves from 37.33% to 37.36%
(37.4% displayed); no new hardware or commercial title execution has been
demonstrated.

### Buffered raw controller packet review

A new independent per-slot FIFO retains the exact 40-byte snapshot at
each visible packet revision, including analog-only changes, same-tick
reversals and connection transitions. Disconnected slots expose zero
input bytes; hidden latches appear only on reconnection. Up to 256
records per slot survive late polling; overflow drops the oldest and
counts losses with saturation. Current-packet polling and button-event
draining remain independent. Output spans are validated before timeline
synchronization, and records are consumed only after a successful write.
Direct updates now reject out-of-range fields before merging so every
historical packet is representable.

Seven [packet event tests](../tests/test_input_packet_events.py) include
4,096 seeded four-slot updates compared against an independent state and
FIFO ledger, same-tick reversals, hidden latches, connection changes,
revision/tick wrap, independent overflow and loss saturation, failed
sinks and invalid span or field rejection. A self-authored PE in all
four engines observes four exact historical packets after the timeline
has moved on, then confirms an empty queue while the current snapshot
remains unchanged.

Input coverage moves from 16% to 17% because a guest can now retrieve
intermediate full analog and connection states, rather than only the
latest revision or button edges. The weighted estimate moves from 37.36%
to 37.39% (37.4% displayed); no native XInput interface, host hooks,
physical feedback or commercial title execution has been demonstrated.

### Perspective-correct textured vertex colour review

DRAW_TEXTURED_SHADED adds a checked 28-byte indexed vertex record
with a packed RGBA8 attribute. Its channels follow the same
perspective-correct interpolation as texture coordinates; depth
remains affine. The quantized colour modulates the swizzled and
filtered RGBA texel, including alpha, after mip blending and before
the existing alpha/depth/stencil/blend/write-mask pipeline. White
modulation preserves the original textured output. Existing geometry
bounds, base vertex and restart, feedback rejection and input
snapshots remain in force; legacy 24-byte textured records are unchanged.

Seven [textured colour tests](../tests/test_gpu_textured_shaded.py)
compare 96 triangles and 102 clipped lines with exact rational
perspective and depth references; 32 white-modulated draws match the
existing path across all topologies, both widths, rebasing, restart,
swizzle, filter and mip selection. Additional cases check alpha and
fragment order, invalid batches, final vertex at the VRAM limit,
overlapping vertex data, ring wrap and a self-authored PE producing
two exact modulated colours with depth writes.

GPU coverage moves from 31% to 32% for the first combination of
perspective-correct vertex colour with the filtered-texture fragment
pipeline. Weighted estimate moves from 37.39% to 37.64% (37.6%
displayed). No hardware shader pipeline or commercial title execution
has been demonstrated.

### SSE2 scalar-lane transfers review

Legacy PINSRW and PEXTRW now execute in the Python JIT, direct native
decoder and emitted blocks, in addition to the interpreter. PMOVMSKB
also has an emitted operation, shared with the direct decoder. Word
insertion takes a GPR low word or complete checked m16; the low three
bits of the imm8 select the lane, including the upper XMM half.
Extraction and the sixteen-byte sign mask are register-only and
zero-extend their result into the destination GPR. The source,
remaining vector bits, scalar flags and upper YMM halves are preserved.
The new helper modes keep address and immediate control bits distinct;
RIP-relative insertion includes the final imm8 in the address base.

Seven [scalar lane tests](../tests/test_sse_scalar_lanes.py) compare
1,024 instruction/operand groups spanning every immediate, including
high registers and REX.W forms, across the four engines, with an
independent byte-slice oracle and real GNU SSE2 instructions. Each
group checks GPR insertion, extraction, byte-mask reduction and memory
insertion. Additional cases check unaligned m16 at the exact span
boundary, RIP and SIB addressing, rejected prefixes, memory-only
violations and raw IR. The mixed fallback fixture still checks
bidirectional XMM synchronization using UNPCKLPD.

CPU remains 37% and recompiler 98%: these complete fast-path coverage
for existing transfer semantics, not a new register class or wider
SIMD architecture. Weighted estimate stays 37.64% (37.6% displayed).

### Synthetic absolute UTC clock review

Three opt-in clock imports expose the deterministic microsecond clock
as a UTC time-of-day snapshot, sharing the 1970 epoch and FILETIME
saturation used by thread and process accounting. The regular and
precise FILETIME forms have identical synthetic resolution.
GetSystemTime writes the eight-WORD calendar representation of the
same timestamp, including Gregorian leap/century days, weekday and
whole milliseconds. A 400-year cycle reduction handles saturation
without overflowing Python's date type. Invalid output spans fault
without partial writes; no host time, timezone or adjustable RTC is
introduced.

Six [system clock tests](../tests/test_system_clock.py) check the fixed
epoch, microsecond precision, uint64 saturation, 4,105 dates against
an independent calendar reference, extended years, exact output spans,
and the relationship to the existing idle clock. A self-authored PE
observes two FILETIMEs, a next-day UTC calendar and QPC across all
four engines, with and without the cooperative scheduler.

Kernel coverage moves from 21% to 22% for the first guest-visible
absolute UTC calendar/time-of-day service family consistent with the
relative clock and process accounting. Weighted estimate moves from
37.64% to 37.79% (37.8% displayed). This does not model a physical RTC,
host time or demonstrate commercial title execution.

### Packed unsigned difference accumulation review

The four public RDNA 2 VOP3A SAD forms reduce unsigned byte, halfword
or dword absolute differences and accumulate into a full dword.
V_SAD_HI_U8 shifts the byte sum by 16 first. All four wrap modulo
2^32, rather than saturating or treating the accumulation as
independent halfwords. The existing checked 64/96-bit decoder,
three-source selectors, shared literal, aliasing and EXEC behavior
are unchanged. LLVM's gfx1030 disassembler confirms all twelve
register and shared-literal encoding examples from the public ISA.

The expanded [ternary instruction tests](../tests/test_rdna_ternary.py)
compare 13,056 new seeded/boundary lane results for the four opcodes
against an independent byte-slice oracle, plus 131,072 results across
all ordered byte pairs for both byte forms, including dirty accumulators
and all lane positions. Further checks cover explicit wrap and carry
cases, aliased destinations, masks, scalar/literal selections and
rejected modifiers/branch targets. An authored PE draws a 32-pixel
colour-difference gradient with packed low/high accumulation and
checks the exact shader output and presented pixels.

GPU remains 32%: these extend arithmetic in the existing bounded
VOP3A interpreter; they do not establish another shader stage, native
GPU scheduling or a hardware command stream. The manually reviewed
weighted estimate stays 37.79% (37.8% displayed). No commercial title
execution has been demonstrated.

### Binary32 PCM input review

Four synthetic imports now accept little-endian mono or interleaved
stereo binary32 PCM. Finite values are scaled by 32768 and quantized
once using nearest-even rounding followed by s16 saturation. The
complete source is snapshotted and any NaN/infinity rejects it before
synchronization, even after valid samples. Existing integer-width
imports are unchanged; callers can mix formats in the same bounded
queue, and all resampling, gains, completion accounting and capture
continue to use normalized s16.

Seven [floating PCM tests](../tests/test_audio_pcm_float.py) compare
10,779 finite bit patterns in mono and stereo against an independent
integer IEEE-754 decoder, covering every finite exponent and both
signs, boundary mantissas and seeded patterns. All 65,536 signed
half-step values test ties-to-even and endpoint saturation. Additional
cases check mixed-format interpolation, tagged completion boundaries,
NaN/infinity atomic rejection, all four import spans, queue and buffer
caps, loop/box resampling and a self-authored PE with exact five-frame
numeric PCM capture and buffer counters in all four engines.

Audio stays at 24%: this adds a source format, not a higher-precision
mixer, codec or hardware path. Weighted estimate stays 37.79% (37.8%
displayed). No hardware playback or commercial title execution has
been demonstrated.

### Legacy packed PS/PD transfers review

UNPCKLPS, UNPCKHPS, UNPCKLPD and UNPCKHPD now use the existing
dword/qword interleave helper in the Python JIT, direct native
decoder and emitted blocks. These transfer raw bit patterns, not
floating values, and preserve the upper YMM half and scalar flags.
The complete m128 is checked in the existing relaxed alignment
model and both source halves are read before writeback. MOVMSKPS
and MOVMSKPD collect four dword or two qword sign bits, including
NaN/signed-zero sign bits, into a zero-extended GPR. They use two
new strict register-only operation IDs; the existing byte-mask
operation and its validation are unchanged.

Seven [packed transfer tests](../tests/test_sse_fp_transfer.py)
compare 1,168 unpack pairs (register, memory and self-alias) and
572 sign-mask vectors (with and without REX.W) against independent
byte-slice references and actual GNU SSE2 instructions. They cover
high registers, arbitrary NaN payloads, all sign masks, source and
upper-YMM preservation, RIP-relative and SIB access, invalid
prefixes, faulting spans and malformed IR. The mixed fallback
fixture now uses a real SHUFPS rather than an emittable unpack.

CPU remains 37% and recompiler 98%: this closes fast-path gaps for
existing legacy encodings, not a new floating arithmetic model or
register architecture. Weighted estimate stays 37.79% (37.8%
displayed). No commercial title execution has been demonstrated.

### Independent front/back stencil review

One new command selects the complete stencil state for either
triangle face: independent enable, comparison/reference, masks and
stencil-fail/depth-fail/pass operations. The initial states are
disabled and the legacy command still writes both identically.
The assembled signed area selects the state before winding
normalization, attribute swaps and per-fragment tests. Culled or
degenerate triangles cause no writes; points and lines use the
front state. The independent settings persist across target and
attachment binds. The early depth check in the textured path is
now conditional on stencil being disabled for the selected face,
not on the other face. Alpha discard remains before stencil
effects; colour-only primitives and copies retain legacy behaviour.

Seven [two-sided stencil tests](../tests/test_gpu_stencil_faces.py)
check 4,608 seeded draws against a separate integer comparison,
mask and operation oracle across four fragment paths and both
windings, plus alpha discard, face-specific early depth and
writeback, culling, attachment persistence, strip parity/restart,
front-state points and lines, non-depth paths, invalid state words,
legacy reset and a split ring. A self-authored PE sets both faces
independently and draws two exact coloured depth-tested triangles.

GPU coverage moves from 32% to 33% for the first independent
front/back stencil configuration integrated with the complete
synthetic triangle fragment path, including depth-failure effects.
Weighted estimate moves from 37.79% to 38.04% (38.0% displayed).
No hardware command stream, full shader pipeline or commercial
title execution has been demonstrated.

### Virtual file timestamp review

The previously absent timestamps in the two virtual file metadata
records now use an explicitly synthetic 1970 UTC epoch, shared with
the clock services. GetFileTime accepts the same readable file
handles and returns any requested subset of creation, access and
modification FILETIMEs. It checks the complete disjoint spans before
writing, preserves last error on success, and rejects metadata-only,
closed, search and mapping handles. No virtual clock advance, read,
seek or reopen changes this metadata.

Five [file-time tests](../tests/test_vfs_time.py) cover all eight
optional pointer combinations with sentinel bytes, partial and
overlapping spans, typed handles, empty files, and agreement between
named attributes, search records and independent file handles.
A self-authored PE verifies the actual optional-output import and a
closed-handle rejection under all four engines. Existing enumeration
and attribute fixtures check the revised exact binary layouts.

Kernel/OS coverage remains 22%, storage 3%, and the weighted estimate
remains 38.04% (38.0% displayed): this expands the existing immutable
flat-file metadata service, not a new backing store, filesystem tree,
mutable time model or general OS service family. No commercial title
execution is demonstrated.

### Explicit PCM source cursor review

SetVoicePosition selects an exact source frame and fractional numerator
in the buffer current after synchronization. It neither traverses the
pending queue nor resurrects an exhausted or stopped buffer. The
endpoint is excluded; looping voices may revisit the intro but cannot
seek into the unused suffix. The selected cursor changes without adding
consumption, completing a buffer, modifying a tag or disturbing any
playback control, gain envelope or previously rendered samples. The
usual whole-frame crossing counters and completion boundaries then
resume from that position. Invalid static values fail before rendering;
an out-of-range request at the synchronized boundary leaves only the
natural elapsed playback effects.

Seven [seek tests](../tests/test_audio_seek.py) cover forward and
backward seeks, 1,080 seeded rational-loop cases (all three resampling
modes, six rates, arbitrary valid phase and loop region), queue
promotion and lookahead at the synchronized boundary, pause and
delay, independent gain envelopes and another voice, invalid fields
and exact bulk/incremental equivalence. A self-authored PE seeks while
paused, resumes and reports exactly two remaining source-frame
crossings and one tagged completion on all four engines; only the
expected two nonzero stereo test frames are present.

Audio remains 24% after reassessment. Explicit seeking extends the
existing PCM cursor and playback control model but adds no codec,
new output backend or wider audio API family; the weighted estimate
remains 38.04% (38.0% displayed). No commercial title execution
is demonstrated.

### First LDS atomic read/modify/write review

The previously read/write-only, private 4 KiB scratchpad now supports
twelve dword atomic operations, each with a returning and a
nonreturning encoding. Unsigned arithmetic wraps; bounded increment
and decrement use their unsigned limits; signed and unsigned extrema
remain distinct; bitwise operations preserve raw dwords. The public
RDNA 2 definitions and all 24 corresponding LLVM gfx1030 disassemblies
anchor the opcode and operand layouts. Validate every active lane
before any access, then serialize each lane's update in ascending
order. Returning forms receive the value just before their own
update. This is a deliberately defined synthetic order independent
of hardware arbitration. Ordinary conflicting stores remain invalid.
The same little-endian bytes are visible to existing narrow accesses,
and a new wave starts with zeroed local memory.

Seven [atomic LDS tests](../tests/test_rdna_lds_atomic.py) contrast
13,824 disjoint memory results (576 ordered operand pairs per
operation and both encoding forms), return/no-return behavior,
384 seeded contended wave layouts with masked lanes and an independent
per-address ledger, aliases, flags, alignment and large offsets,
operand validation, branch boundaries and failed dispatch publication.
A self-authored PE uses a contended returning add to render all 32
prefix-sum texels exactly.

GPU coverage rises from 33% to 34% for the first atomic
read/modify/write service in the wave's shared scratchpad, allowing
intentional same-address communication that ordinary stores cannot
express. Weighted total rises from 38.04% to 38.29% (38.3% displayed).
No multiple-wave workgroup sharing, compare-and-swap, GDS, global
atomics, hardware arbitration or commercial title execution has been
demonstrated.

### Packed floating shuffle review

SHUFPS and SHUFPD are no longer interpreter fallbacks in the three
faster paths. They select raw lanes from the original destination and
source, including arbitrary FP payloads, with no arithmetic or flag
changes. The emitted form has two new dedicated IR operations, a
checked imm8 and lane-width bit, and an independently validated
register index or complete memory span. Legacy upper halves are
preserved. The same review found VEX double shuffles incorrectly
sharing selectors across lanes in Python and selecting every other
bit in the native helper. Both now use the one-bit-per-qword rule,
including bits 2–3 for upper-lane results. Native VEX shuffle reads
also resolve RIP-relative memory from after the final control byte.

Seven [shuffle tests](../tests/test_sse_fp_shuffle.py) contrast all
256 control bytes across six legacy and twelve VEX form sets
(4,608 vectors), the independent byte-selection oracle, and actual
GNU-assembled SSE2/AVX hardware instructions. They cover destination
aliases, memory, upper halves, arbitrary FP payloads, extended
register addressing, RIP-relative immediates, incomplete source
spans, rejected prefixes and malformed new IR. The mixed fallback
fixture now uses MOVLHPS to retain the boundary regression.

CPU coverage stays 37% and recompiler 98% after reassessment:
the new legacy emitted operations and corrected VEX semantics
improve parity within an existing SIMD family, not broader ISA
coverage. Weighted estimate remains 38.29% (38.3% displayed).

### Controller event batch review

Both independent synthetic controller FIFOs now accept one checked
request for up to 256 records. The requested capacity is validated
before synchronization; a successful request writes only the available
prefix in FIFO order, once, and dequeues after that write. The count,
record layouts, independent loss counters and current packet make
single-record and batch consumers interchangeable without inventing
another timeline or changing calibration.

Six [batch tests](../tests/test_input_batches.py) include partial
and empty reads with untouched sentinels, rejected spans and capacities,
failed sinks, full 256-record batches after overflow, and 2,048 seeded
updates contrasted with single-record consumers for four slots. An
authored PE drains both FIFOs in all four execution paths and checks
the returned counts and exact bytes.

Input remains 17% on manual reassessment: this improves access to
existing history, not hardware/controller protocol coverage. The
weighted estimate remains 38.29% (38.3% displayed); no native XInput,
physical devices or commercial titles were exercised.

### Stable virtual file identity review

GetFileInformationByHandle adds the first volume/file-index identity
for the flat read-only table. Identities are nonzero ordinals of the
sorted canonical name inventory rather than handle numbers, host
metadata or content hashes. GetFileInformationByHandleEx exposes the
same identity in FileIdInfo, plus basic and standard records with
explicit fixed times, exact byte-backed length, link count and zero
directory/delete flags. Both readable and metadata-only opens can
query the records. The Win64 layouts and supported class values follow
the public Microsoft file information definitions. The returned record
must fit the writable output and declared size, and never modifies a
cursor or unused suffix.

Seven [file information tests](../tests/test_vfs_information.py)
contrast exact records, all 32 distinct names (24 shuffled inventories),
alias paths, identical bytes, reopening, typed/closed handles, invalid
classes and spans, zero-length files and consistent named metadata.
An authored PE in all four engines checks the record bytes from a
metadata-only open, dirty upper DWORDs, a short buffer and a closed
handle. No host files or real volume metadata are involved.

Kernel/services coverage moves from 22% to 23% on reassessment for
stable file identity across handles and the first three extended file
metadata classes, beyond just lengths and timestamps. Weighted
estimate moves from 38.29% to 38.44% (38.4% displayed). Storage remains
3%: no hierarchy, disk allocation, file mutations, links, or content
format was implemented. No commercial title was run.

### Paired LDS transfer review

Dword and qword READ2/WRITE2 plus their ST64 variants implement
eight more public RDNA 2 encodings. Each address uses its own
unsigned offset byte scaled by the element width, with another
factor of 64 for ST64. The eight LLVM gfx1030 disassemblies and
public LDS instruction definitions confirm the opcode and register
layouts. All active addresses and register groups are checked;
overlapping ordinary writes fail, duplicate reads succeed. Both
read groups are published together, including address aliases,
with unchanged inactive destinations and comparison/EXEC masks.

Eight [paired LDS tests](../tests/test_rdna_lds_pairs.py) contrast
24,576 dword lane results from 128 seeded masked wave layouts and
both read orders against an independent byte ledger and single
dword reads. Other cases include exact LDS-end accesses, narrow
load interoperation, unsigned offsets, malformed operands,
alignment, intra/inter-lane collisions, empty EXEC, register
aliases, flags and a failed dispatch that preserves its prior
VRAM result. A self-authored PE renders 32 texels by reversing
the two offset groups.

GPU coverage remains 34% on reassessment: paired access extends
the established synchronous single-wave scratchpad, rather than
adding another memory domain or hardware scheduling. Total remains
38.44% (38.4% displayed); no real GPU or commercial title was run.

### Finite PCM loop lifecycle review

A synthetic looping buffer can now limit its future wraps, retain its
exact rational cursor, and play the final traversal and original
suffix before advancing into queued one-shots. The count and looping
flag change only when actual playback crosses a seam or a valid guest
command changes the count. Setting zero discontinues future wraps
without seeking or completing the buffer. Linear and box lookahead
see the same sequence without consuming wraps; elapsed bulk advances
bound loop arithmetic rather than iterating the omitted repeats.
Completion records include the repeated source consumption and the
exact boundary after the tail.

Seven [finite-loop tests](../tests/test_audio_finite_loop.py) include
360 seeded fractional cases across three resampling modes and six
rates against a separately expanded sequence and rational integrator,
finite retargeting with pause/delay/seek, a multi-billion-wrap bulk
clock jump, incremental versus skipped capture, invalid inputs and
region changes after the last wrap. A self-authored PE observes the
count and exact six numeric stereo frames in all four engines.

Audio coverage increases from 24% to 25% for the first finite loop
lifecycle with queue continuation and completion after the tail,
not merely another sample format. Weighted total moves from 38.44%
to 38.47% (38.5% displayed). No hardware, codec, commercial title
or native audio API has been demonstrated.

### Packed qword half-move review

The previously interpreted legacy MOVLPS/MOVHPS and MOVLPD/MOVHPD
memory moves and MOVHLPS/MOVLHPS register forms now have native,
Python JIT and emitted paths. Three new operation IDs distinguish
register copies, loads and stores, with a single half-selection
bit. The checked memory transaction is eight bytes, not a full
XMM access. Register aliases use the original opposite half. The
Python JIT terminates a block on half stores, and the emitted
helper defers executable writes before changing bytes. This keeps
the next instruction coherent after a local code write.

Eight [half-move tests](../tests/test_sse_half_move.py) contrast
2,920 operand pairs/forms per engine against a byte oracle and
actual GNU-assembled SSE2, including both register directions,
NaN payloads, signed zero, REX addressing, exact m64 spans,
rejected forms/faults, raw IR, and a self-authored stub whose next
instruction changes through a half store. The mixed fallback
fixture uses CVTPD2PS to keep the original engine-boundary regression.

CPU and recompiler coverage remain 37% and 98%: these operations
remove fallbacks for already interpreted semantics without broadening
the supported instruction family beyond the existing CPU model.
Weighted total remains 38.47% (38.5% displayed).

### Contiguous wide LDS transfer review

Six additional public RDNA 2 DS operations transfer contiguous
64-, 96- and 128-bit records with one 16-bit unsigned byte offset.
Each element is a little-endian dword in consecutive VGPRs.
The bounded synthetic model checks dword alignment, register groups,
all active spans and partial-overlap conflicts between ordinary lane
stores. Read groups publish together even when the destination aliases
the address. LLVM gfx1030 confirms all six encodings.

Seven [wide LDS tests](../tests/test_rdna_lds_wide.py) contrast
18,432 dword lane results (96 masked layouts, both wide and single
dword reads) against an independent byte ledger. They also check
narrow access at the exact LDS end, aliasing, partial conflicts,
flags, malformed instructions and failed dispatch publication.
A self-authored PE uses the fourth dword in each lane to draw
32 exact RGBA texels.

GPU remains 34% after reassessment: contiguous wider records extend
the same synchronous private scratchpad, without adding a memory
domain, workgroup coordination or actual GPU execution. Weighted
total remains 38.47% (38.5% displayed); no commercial title was run.

### Value-based address wait review

The cooperative thread model now provides WaitOnAddress and
WakeByAddressSingle/All as opt-in kernel32 services. Exact 1/2/4/8-byte
comparisons and registration occur within the same dispatch; unlike
condition waits, no lock ownership or opaque condition record is
required. Single notifications follow arrival order, not thread index,
and all notifications match an exact address. The original deadline
survives retries, a successful notification remains decided during
suspension, and expired registrations do not consume a single wake.
The guest must recheck the predicate and keep waited storage live.

Seven [address wait tests](../tests/test_address_waits.py) establish
checked readable spans, full SIZE_T and low-DWORD timeout widths,
nonsticky wakeups, overlapping-address isolation, FIFO order,
expiry/wake races, suspension, changed retry cleanup and termination.
A self-authored PE starts a worker that writes and explicitly wakes
its parent, joins the worker, checks the immediate unequal-value
path and then observes a 3 ms virtual timeout with the correct
per-thread error value. All four backend selections exercise the
same cooperative scheduled interpreter.

Kernel and services move from 23% to 24%: this adds a new
value-based synchronization primitive independent of existing
object/condition waits. Weighted estimate increases from 38.47%
to 38.62% (38.6% displayed). No native Windows scheduling,
cross-process synchronization or commercial title was tested.

### Connected line and fan topology review

The bounded geometry assembler now supports line strips and triangle
fans in addition to the prior four modes. The line strip uses adjacent
pairs with inclusive endpoints (a shared sample is invoked twice);
the fan keeps the first vertex as its anchor without alternating
winding. A raw restart marker resets the respective group before
signed index rebasing; consecutive draws always begin a fresh group.
All shared geometry span, homogeneous-distance, feedback and instance
validation still applies before drawing.

Eight [connected topology tests](../tests/test_gpu_connected_topologies.py)
compare 192 indexed draws across all six indexed raster paths and
32 consecutive draws against independently expanded primitive lists,
checking colour, depth and stencil. Additional cases exercise inclusive
line joins, empty/incomplete groups, signed rebasing, exact bounds,
invalid late vertices, texture feedback, a split ring command and a
self-authored PE rendering both modes.

GPU remains 34% after reassessment: this extends the existing
synthetic input assembler and fragment paths, not the underlying
hardware command processor or shader pipeline. Weighted total remains
38.62% (38.6% displayed); no real GPU or commercial title was run.

### Independent calibrated packet history review

The filtered controller view now has an independent revision, last-change
tick and bounded FIFO of immutable full packets. Script updates use the
calibration in force at the time, and changing calibration first applies
due script events before recording a possible visible calibrated change.
Motion suppressed by calibration may change only the raw revision;
calibration may change only the filtered revision. A hidden disconnected
latch becomes visible on connection with the current configuration.
Single and batch reads retain the raw packet ABI and validation rules
but drain only the filtered FIFO.

Seven [filtered packet tests](../tests/test_input_filtered_packets.py)
contrast 4,096 seeded four-slot updates against independent raw and
rational-calibration ledgers, checking every slot in both streams.
They also cover same-tick order, calibration-only revisions, suppressed
motion, hidden latches, overflow and uint64 wrapping, maximum batches,
invalid spans, failed sinks and a self-authored PE that reads current
filtered state and drains three snapshots across all four engines.

Input rises from 17% to 18% on reassessment: calibrated state now
supports its own coherent revision and history, rather than only
a current-state transform. Weighted estimate increases from 38.62%
to 38.65% (38.6% displayed).
No host-device integration, hardware calibration or commercial title
was tested.

### Batched PCM completion reads review

The existing synthetic PCM completion FIFO now exposes bounded batch
reads of up to 256 records, with a checked full-capacity guest output
span before synchronization. The returned prefix is written in one
operation and removed only after the sink succeeds, leaving the suffix,
other voices and lifetime loss counters untouched.

Six [batch tests](../tests/test_audio_completion_batches.py) check
partial and empty reads, invalid capacities and spans before clock
synchronization, failed sinks, a full 256-record drain after overflow,
2,048 seeded four-voice submission/drain steps compared with repeated
single reads, and a self-authored PE using the new import across all
four engines.

Audio remains 25%: this improves access to existing completion telemetry,
not PCM format, mixing or native audio service coverage. The weighted
estimate remains 38.65% (38.6% displayed); no native audio device or
commercial title was tested.

### Dword atomic exchange and two-source LDS review

Five more public gfx1030 dword LDS encodings implement masked OR,
compare/store and returning exchange. Compare/store reads the comparison
from DATA0 and the replacement from DATA1; masked OR includes every bit
of DATA1, not only the selected bits. Returning instructions publish
the old memory word in ascending active lane order. All active spans
are validated first, and both input registers are retained until
destination publication. AMD's RDNA 2 ISA §12.13 documents the
operations and LLVM gfx1030 disassembly confirms the five encodings.

Seven [exchange tests](../tests/test_rdna_lds_atomic_exchange.py) cover
1,024 seeded and boundary triples across all five encodings against a
bitwise oracle, including successful and failed comparisons; 240
contended masked layouts against an independent per-address ledger;
aliases, inactive lanes, exact end of LDS, rejected encodings and a
failed late wave; and a self-authored PE rendering prior exchange values.

GPU remains 34% on reassessment: these are additional operations in the
same private, synchronous single-wave LDS model, not cross-wave or
global-memory atomics. Weighted total remains 38.65% (38.6% displayed);
no hardware arbitration or commercial game execution was tested.

### SSE3 duplicate moves review

MOVSLDUP, MOVSHDUP and MOVDDUP now execute in the interpreter,
Python JIT, direct native core and emitted native blocks. Even/odd
dword duplication reuses fixed packed source selectors; the low
qword form reads only eight bytes from memory. All three are bitwise
transfers, preserving scalar flags and the upper YMM halves. Register
aliases, full bounds checks and strictly validated emitted operation
modes are included.

Seven [duplicate tests](../tests/test_sse_duplicate.py) compare
2,628 results (292 operand pairs across three instructions and
register, memory and self-alias forms) against a byte oracle and
real GNU-assembled SSE3. Extended RIP/SIB operands, invalid prefixes,
short spans, malformed emitted operations and unmodified flags and
upper halves are checked. The CPU estimate remains 37% and the
recompiler 98%: this adds a small legacy SSE3 subset without
advertising the full feature or changing wider SIMD coverage.
Weighted total remains 38.65% (38.6% displayed).

### Bidirectional UTC conversion review

Two opt-in Win32 clock services now convert guest FILETIME and
SYSTEMTIME records independently of the current clock. Forward
conversion validates the high bit and truncates below milliseconds;
reverse conversion validates actual Gregorian dates across the
documented input year range 1601–30827 and ignores the weekday
field. Both snapshot input, check the exact output range and report
invalid arguments without modifying the output. When thread services
are enabled they preserve last error on success and report error 87
on failure.

Six [calendar conversion tests](../tests/test_calendar_conversion.py)
cover 4,104 boundary and seeded date-time records against an
independent Gregorian ordinal formula, sub-millisecond truncation,
the high-bit FILETIME limit, invalid dates and spans, overlapping
records, clock independence, and a self-authored PE exercising
conversion and last-error results across all four backend selections.

Kernel and OS services rise from 24% to 25%: guests can now convert
arbitrary valid UTC records (including historical and far-future
dates) in both directions instead of merely reading the fixed-epoch
clock. Weighted estimate increases from 38.65% to 38.80%
(38.8% displayed). No native Windows implementation, time-zone
database or commercial title execution is claimed.

### Bitwise colour logic output review

The blend-aware fragment output stage now has a distinct logic mode
covering all sixteen Boolean source/destination bit tables over
RGBA8. Logic combines the filtered or interpolated source with the
current target after alpha and applicable depth/stencil tests, before
the channel write mask. Fixed and custom blend selections leave
logic mode, and raw fill/clear/copy and unshaded operations are
unchanged.

Seven [logic tests](../tests/test_gpu_logic.py) compare 4,096 draws
(16 tables, 16 colour masks, four source/destination pairs, four
fragment paths) against a per-bit truth-table oracle. Other cases
cover filtered input and scissor, depth/stencil order, zero masks,
invalid selectors, target rebinding and raw operations, a split ring
command, and self-authored PE rendering of all sixteen tables.

GPU rises from 34% to 35%: fragment output now has an independent
bitwise composition family as well as numeric blending. The weighted
estimate increases from 38.80% to 39.05% (39.0% displayed).
No actual ROP register, physical GPU or commercial title was tested.

### Guest motor transition FIFO review

The four synthetic controllers now expose a global guest-readable FIFO
of effective virtual motor transitions with single and batch consumption
and saturation of the cumulative loss counter. It remains separate from
the existing nondestructive Python capture. Disconnect-induced stops
retain the original script tick and every read preserves motor state and
the input packet and button queues.

Six [vibration event tests](../tests/test_input_vibration_events.py)
cover 4,096 seeded four-slot transitions against an independent ledger,
same-tick ordering, dropped-oldest overflow, timestamp and loss limits,
complete output spans, failed consumers, and the opt-in guest ABI
across the four backend selections.

Input remains at 18% and the weighted estimate remains 39.05%
(39.0% displayed). This adds guest telemetry access to motor output
already modeled; no new physical device, haptics, XInput or commercial
game behavior has been demonstrated.

### Shaded consecutive and instanced geometry review

Four new synthetic draw commands combine the existing affine RGBA/depth
and perspective-textured RGBA vertex layouts with consecutive ranges
and bounded indexed translations. Only the selected consecutive range is
read; indexed instancing checks all geometry, translation bounds and
texture feedback before rendering. Translations affect x/y only. Both
paths share the original shaded raster and fragment operations.

Eight [shaded batch tests](../tests/test_gpu_shaded_batches.py) compare
144 consecutive draws and 144 indexed instance batches with equivalent
indexed draws over all six topologies and both index widths, including
restart, base vertex, depth bias, two-sided stencil, filtering, alpha,
blending and logic output. Boundary and alias checks exercise unmapped
prefixes, invalid homogeneous distances, signed translation overflow,
short connected groups and a split ring; a self-authored PE uses all
four new commands with exact colour and depth checks.

GPU remains 35% and the weighted estimate remains 39.05%
(39.0% displayed). This expands combinations of already modeled
synthetic primitives, not the underlying shader or hardware pipeline.

### Explicit process environment review

Three opt-in kernel32 services now expose the synthetic command-line
pointer, lookup of explicit UTF-16 environment entries, and bounded
single-pass percent expansion. The caller supplies the initial variables
through the PE runtime or CLI; the PEB buffer and service view agree and
never inherit the host environment. Checked size queries, empty/missing
distinction, case-insensitive lookup, exact output spans and optional
thread last-error reporting support guest initialization paths.

Eight [process environment tests](../tests/test_process_environment.py)
cover 1,024 seeded expansions against a token ledger, UTF-16 surrogate
pairs and size limits, nonrecursive replacement, unknown tokens,
overlapping and malformed spans, duplicate names, the reserved startup
string budget and the opt-in self-authored PE across all four backend
selections. Preflight recognizes the new set without executing the guest.

Kernel and OS services rise from 25% to 26%: explicit process environment
queries and expansion provide a new initialization service family.
Weighted progress rises from 39.05% to 39.20% (39.2% displayed).
The environment remains read-only and synthetic; no native Windows
environment or commercial-game compatibility is established.

### Tagged PCM format parity review

Eighteen additional synthetic audio imports expose tagged one-shot
submission and queueing for all mono/stereo PCM layouts, including
unsigned eight-bit, signed 16/24/32-bit and finite binary32 samples.
The original stereo s16 tagged ABI and every untagged ABI remain
unchanged. All tagged forms share checked source snapshots, conversion,
the bounded mixer queue and the full 64-bit completion identity.

Six [tagged format tests](../tests/test_audio_tagged_formats.py) exercise
all twenty imports with exact numerical PCM samples and wide tags,
180 mixed-format schedules across six rates against a rational
completion ledger, full source spans, invalid tags, nonfinite sample
rejection, cancellation and queue limits, and a self-authored PE
across the four backend selections.

Audio remains 25% and weighted progress remains 39.20% (39.2% displayed):
this makes existing PCM and completion capabilities uniformly accessible
without adding a codec, hardware audio path or native audio API.

### Bounded global dword atomics review

The mutable wave dispatch now accepts ten public gfx1030 integer
atomic operations with and without GLC return (20 encodings checked
with LLVM disassembly). Contended lane updates are deterministic in
ascending active lane order over the existing bounded global window.
Address arithmetic, exact dword spans and operand fields are checked
before mutation; returned old words are published together, and
the entire VRAM snapshot still commits only on wave completion.

Eight [global atomic tests](../tests/test_rdna_global_atomic.py)
compare 11,520 disjoint lane updates and 240 contended layouts
against an independent integer ledger in both return modes. Other
cases cover destination aliases, flags, signed offset and full
64-bit address checks, narrow load/store interoperability, malformed
encodings, branch boundaries, late rollback and a self-authored
PE drawing the exact 32 old values from a contended add.

GPU rises from 35% to 36%: the bounded global window now supports read/modify/write
operations in addition to ordinary loads and stores.
Weighted progress rises from 39.20% to 39.45% (39.5% displayed).
There is still no multi-wave hardware execution, coherency or
commercial-title test.

### Owned environment block review

Two opt-in kernel32 services now expose and release separately owned
read-only UTF-16LE environment copies. The shared startup encoder preserves
key order, value bytes and both terminal NUL code units. A bounded slot
arena checks occupied ranges and the guest memory quota; freeing checks
exact ownership and cannot release the PEB or an unrelated replacement.

Six [environment copy tests](../tests/test_environment_copies.py) compare
129 shuffled explicit inventories against an independent Unicode ledger
and the PEB bytes, exercising independent lifetimes, empty and full-sized
blocks, mapping collisions, exhaustion, invalid frees and address reuse.
A self-authored PE obtains and reads two copies, frees each, and preserves
the startup block in all four backend selections.

Kernel and OS services remain 26%; the fixed weighted estimate remains
39.45% (39.5% displayed). This completes more read-only access to the
existing explicit environment, not process creation, environment mutation,
real OS integration or commercial-game compatibility.

### Bounded global qword atomics review

The ten existing integer global atomic operations now also accept their
public gfx1030 `_X2` encodings (twenty encodings with and without GLC,
checked by LLVM gfx1030 disassembly). Both data and returned old values
use complete consecutive VGPR pairs, low dword first. Full naturally aligned
qword spans are checked before mutation, including signed displacements and
whole 64-bit addresses. Arithmetic and signed extrema use the entire qword;
all lanes retain the existing deterministic update order and return snapshot.

Eight [global qword atomic tests](../tests/test_rdna_global_atomic_x2.py)
compare 11,520 disjoint lane updates and 240 contended layouts in both
return modes against an independent 64-bit ledger. Additional cases exercise
carries and wrap, mixed dword and narrow accesses, partial register groups,
aliases, inactive lanes, flags, exact final-byte spans, branch boundaries,
late rollback and a self-authored PE rendering both old halves as 64 texels.

GPU remains 36% and weighted progress remains 39.45% (39.5% displayed):
this widens existing atomic operations but does not add another memory
aperture, physical scheduling, coherency or commercial-title compatibility.

### Mutable synthetic process environment review

The opt-in Unicode setter adds process-local creation, replacement and
removal of explicitly supplied variables. A bounded current-block arena
publishes a newly encoded read-only mapping through ProcessParameters;
lookup and expansion use the same values. The previous current block is
released only under its mapping token, the original command-line mapping
remains, and independently allocated enumeration blocks retain their
original bytes and lengths. Checked inputs, exact spans, quotas and pointer
binding reject failed changes without altering the current values.

Eight [environment mutation tests](../tests/test_environment_mutation.py)
compare 1,024 seeded mutations to an independent case-folded ledger,
query/expansion results and exact PEB bytes. They cover empty versus null,
no-op changes, full entry and byte limits, old copy release, source aliases,
read-only pointer and substituted mapping rejection, allocation failure and
slot reuse. A self-authored PE mutates one variable, reads the old owned
snapshot, queries the new value and follows GS/PEB to the new block in all
four backend selections.

Kernel and OS services rise from 26% to 27%: the explicit process
configuration now supports a coherent writable service rather than only
static read access. Weighted progress rises from 39.45% to 39.60%
(39.6% displayed). This is still one synthetic process with explicit input;
no host environment, native OS environment or commercial-game compatibility.

### SSSE3 horizontal packed integer review

Six previously interpreted legacy XMM horizontal operations now run in
the Python JIT, direct native core and block emitter. The checked packed
ALU IR reuses its register/memory paths with six distinct kinds; the native
helper preserves both source groups and returns a complete local result
before publication. The VEX direct core now handles the same six
operations in both widths, each 128-bit lane independently.

Nine [horizontal arithmetic tests](../tests/test_ssse3_horizontal.py)
compare 5,760 legacy register, memory and self-alias results per engine
and against real SSSE3, plus 1,536 VEX results per engine and 768 against
real AVX2. They check signed saturation, wrapping, different upper halves,
flags, extended and RIP-relative addressing, exact memory spans, invalid
prefixes and reserved IR fields. Native and Python JIT run the legacy
batches without fallbacks; emitted blocks leave only the terminal HLT.

CPU remains 37% and the recompiler remains 98%; weighted progress remains
39.60%. Existing interpreter functionality is accelerated, and the native
VEX subset gains parity, but this does not add a new architectural
instruction family to the interpreter or advertise SSSE3/AVX2 in CPUID.

### First block-compressed texture review

The synthetic texture commands now accept BC1. Full little-endian color
blocks decode their RGB565 endpoints and sixteen selectors using an
explicit deterministic byte palette, including transparent black in the
three-color mode. A shared storage-layout helper distinguishes logical
texels from stored block rows, with exact pitched spans and packed lower
levels even at odd dimensions. The existing per-tap swizzle, filter,
address, alpha and depth/stencil paths receive decoded RGBA; feedback
checks use the encoded spans of both active levels.

Eight [BC1 tests](../tests/test_gpu_bc1.py) compare 8,192 texels from
512 blocks to an independent bit-string and rational palette oracle,
then compare 120 sampler-state combinations in both raster paths with
explicitly expanded RGBA mips. Other fixtures cover padded block rows,
small levels, live source changes, exact last-block bounds, invalid binds,
feedback, swizzle and alpha, a split ring and a self-authored texture PE.

GPU rises from 36% to 37%: this adds the first compressed texture storage
and sampling family rather than another uncompressed view. Weighted
progress rises from 39.60% to 39.85% (39.9% displayed).
This covers explicit synthetic BC1 data only, not hardware surface
layout, commercial content formats, compression on write or title runs.

### Independent compressed alpha review

The pitched and packed texture views now also accept BC2 and BC3.
Both use sixteen-byte blocks with an independent alpha palette and
four-color RGB565 decoding regardless of endpoint order. BC2 expands
explicit alpha nibbles; BC3 decodes both endpoint-order modes with
nearest-byte alpha interpolation. RGB uses the existing floor palette.
This extends the deterministic synthetic sampler, not physical hardware.

Eight [compressed alpha tests](../tests/test_gpu_bc_alpha.py) compare
16,384 texels from 1,024 blocks against bit-string and rational oracles;
240 sampler combinations compare both raster paths with expanded RGBA
mips, and 192 comparison/blend combinations check decoded alpha.
Fixtures include live source changes, odd dimensions, exact final blocks,
misaligned and short spans, fractional-level feedback and self-authored
PE draws for both formats.

GPU remains 37% on reassessment and weighted progress remains 39.85%
(39.9% displayed): the alpha formats extend the existing compressed
texture family. Native surface descriptors, actual GPU execution,
texture encoding and commercial title runs are still absent.

### Mixed-sign packed byte multiply-add review

PMADDUBSW and VPMADDUBSW previously reversed the signedness of the
two input operands in the interpreter. The first is unsigned and the
second is signed; only the final pair sum is saturated to a signed
word. The legacy XMM operation now compiles through the Python JIT and
native block ALU, using the same qword helper as the direct VEX core.

The [SSSE3 oracle suite](../tests/test_ssse3_horizontal.py) now checks
this seventh operation in addition to the six horizontal forms: 960
register, memory and self-alias results per engine and actual SSSE3
hardware, 256 VEX results per engine and 128 real AVX2 results.
A specific regression covers both saturation limits, cancellation
and asymmetric inputs; it failed on the original interpreter.
Other fixtures verify flags, upper halves, exact spans, prefixes and
strict IR fields. Legacy batches run with zero Python JIT/direct
native fallbacks and only the terminal HLT in the block backend.

CPU remains 37% and the recompiler remains 98%; weighted progress
remains 39.85% (39.9% displayed). This corrects and accelerates an
existing instruction family without advertising new CPU features.

### Explicit virtual directory tree review

The optional Python file mapping now supports a bounded hierarchy of
relative names rather than only a flat basename table. Identically named
files under different parents no longer alias. Canonical duplicates and
file/directory collisions are rejected; parent directories are inferred
from explicit byte-backed files. Existing handle and mapping operations
remain file-only, while named attributes and exact-parent enumeration
can describe those directories. The flat default and CLI stay unchanged.

Seven [tree tests](../tests/test_vfs_tree.py) cover 768 identity and
content queries from shuffled inventories and their immediate-child
listings, nested and case-folded names, invalid and ambiguous paths,
UTF-16 and depth limits, distinct missing-parent errors, typed search
lifetimes and checked output records. Self-authored PEs enumerate
children and retrieve distinct file identities on all four engines.

Storage and content formats rises from 3% to 4%: the explicit hierarchical
namespace adds a storage capability distinct from the original flat-file
table, not a new disk format or an actual console filesystem. Kernel
remains 27% because existing services expose the same API subset.
Weighted progress rises from 39.85% to 39.91% (39.9% displayed).
No host tree is exposed, and writable storage, disk formats and actual
commercial data remain unsupported.

### Global conditional atomic exchange review

The mutable-data window now accepts public gfx1030 GLOBAL_ATOMIC_CMPSWAP
and GLOBAL_ATOMIC_CMPSWAP_X2. All four GLC/nonreturning encodings were
confirmed with the LLVM gfx1030 disassembler. Full source groups contain
replacement then comparison, the global ordering (not the opposite
LDS compare/store order). Equality is bit-exact across the complete
dword or qword. A failed comparison retains memory; both successful and
failed comparisons return the previous value when GLC is set. Sources
are snapshotted across destination aliases, with all active spans
prevalidated and ascending lane order unchanged.

Eight [global CAS tests](../tests/test_rdna_global_compare_swap.py)
compare 4,096 disjoint lane cases and 192 contended masked layouts in
both return modes against a byte ledger. They also cover full-width
comparison failures, signed offsets, absent/incomplete register groups,
flags and inactive halves, late faults and self-authored PE textures
from chained comparisons in both widths.

GPU remains 37% and the weighted development estimate remains 39.91%
(39.9% displayed): this extends the existing bounded global atomic
family, not hardware arbitration or a new memory domain. No real GPU
execution or commercial title runs are claimed.

### Main module identity review

Three opt-in kernel32 queries expose the same synthetic module name and
actual image base described in the PEB loader list and process parameters.
GetModuleHandleW resolves null or either fixed case-folded name;
GetModuleHandleExW adds non-owning name and declared-image-address forms;
GetModuleFileNameW writes the fixed synthetic path with checked capacity,
including modern terminated truncation and optional last error. No host
module resolution, reference ownership, dynamic loading or export lookup
is supported.

Nine [module query tests](../tests/test_module_info.py) include 256
case-varied names, invalid Unicode and bounded input, exact capacities,
short or read-only output, valid and invalid addresses and flags, and a
self-authored PE comparing its query results with the PEB at both the
preferred and relocated base. All four backend selections are exercised
with the scheduler for per-thread errors and separately without it.
The CLI checks resolution with the new flag and with win32-all.

Kernel and OS services rises from 27% to 28% for this first explicit
module-query family; the loader remains at 63% because its single-image
model is unchanged. Weighted development progress rises from 39.91%
to 40.06% (40.1% displayed), not a commercial-title compatibility
measure.

### Test result reporting review

An optional reporting runner produces per-run counts for a Markdown
summary directly from one verbose unittest run. The matrix still uses
the original command; the runner can be adopted in its unit-test step.
Seven [runner tests](../tests/test_ci_summary.py) cover successful and
skipped tests, expected and unexpected results, subtest and class
fixture reports, discovery errors, empty discovery and optional summary
output. A failing suite still exits nonzero. See
[the metrics documentation](metrics.md#how-much-is-tested).

All subsystem completion values are unchanged. The weighted estimate
remains 40.06% (40.1% displayed): a reporting change makes validation
easier to inspect but adds no emulated capability. Counts from different
jobs are not a combined compatibility percentage.

### Compressed single- and dual-channel texture review

Format IDs 8 and 9 enable BC4_UNORM and BC5_UNORM. Each full
eight-byte component stores endpoints and sixteen three-bit selectors.
The endpoint-order palette and nearest-byte interpolation now share
the BC3 alpha implementation, with independent red and green palettes
for BC5. Missing components are zero and alpha is opaque. Logical
addressing, padded block rows, packed mip offsets, full encoded-span
checks, swizzles and fragment operations remain shared.

Seven [channel texture tests](../tests/test_gpu_bc_rg.py) compare
16,384 texels from 1,024 encoded blocks against independent rational
palettes and bit-string selector decoding. They compare 240 combinations
of filter, LOD, address mode and swizzle through both raster paths to
expanded RGBA, and 192 comparison/blend combinations after swizzling
red into alpha. Odd edges, live changes, rejected rebinding and feedback
across selected mips are checked. Self-authored PEs draw both formats
and their final mip through all four backend selections with the
native core built.

GPU remains 37% and the weighted development estimate remains 40.06%
(40.1% displayed): this expands the existing block-compressed texture
family, not actual GPU surface layouts or a new raster capability.
No SNORM, hardware sampler precision or commercial title runs are claimed.

### Packed byte shuffle review

PSHUFB now executes without legacy fallbacks in the Python JIT and
native core and with only the final HLT outside an emitted block.
The shared full-lane helper also fixes reversed VPSHUFB data and
control operands in the direct native core. Legacy upper halves stay
untouched and the VEX widths retain their distinct write rules.

The [SSSE3 oracle suite](../tests/test_ssse3_horizontal.py) adds
960 legacy register, memory and self-alias results per backend,
matched to actual GNU SSSE3 instructions, and 768 more legacy
results checking every control byte in each of sixteen positions.
The new VEX coverage contrasts 256 register, memory and destination
alias results per backend at both widths, with 128 GNU AVX2 results.
It also checks RIP/SIB addressing, exact source spans, flags, invalid
prefixes and reserved packed ALU modes. The original implementation
fell back for every legacy shuffle and produced a different native
VEX result for distinct data and masks.

CPU remains 37% and the recompiler remains 98%. Weighted development
progress remains 40.06% (40.1% displayed): this improves coverage and
correctness of the already implemented SSSE3/AVX2 subset, not a new
instruction-set or hardware feature. No commercial games have run.

### Virtual current directory review

The explicit immutable tree now has process-wide directory selection,
queried via GetCurrentDirectoryW and changed via SetCurrentDirectoryW.
The synthetic root is C:\Xpider; relative file opens, attributes and
immediate-child searches resolve against the selected canonical directory.
Only the exact synthetic root prefix is accepted for absolute lookups,
never another drive or host path. Files and existing searches retain
their identity and captured records. The PEB directory record and
bounded UTF-16 buffer are updated only after the new directory and
destination spans have passed validation.

Eight [directory service tests](../tests/test_vfs_current_directory.py)
cover UTF-16 sizing, fixed root and relative aliases, the combined depth
and buffer limits, 128 seeded directory selections against an explicit
ledger, preserved file/search lifetimes, invalid routes, transactional
PEB publication and unchanged flat mode. A self-authored PE obtains
the same path and file information through service calls and the actual
PEB process parameter fields on all four backend selections.

Kernel and OS services rises from 28% to 29% for the first mutable
process-wide directory context within the explicit tree and the two
new services. Storage remains 4% (no new disk formats or writable files).
The weighted development estimate moves from 40.06% to 40.21%
(40.2% displayed), not a commercial-title compatibility percentage.

### Bounded global atomic counter review

The mutable-data window adds GLOBAL_ATOMIC_INC and GLOBAL_ATOMIC_DEC in
both dword and qword widths. LLVM gfx1030 confirms all eight encodings
with and without GLC. The shared integer atomic ALU compares the full
unsigned old value to the limit, including the equality boundary and
resets from outside the limit. The current lane's immediately preceding
value is available with GLC; register groups, span validation, snapshot
publication and ordering remain identical to the existing global atomics.

The extended [dword](../tests/test_rdna_global_atomic.py) and
[qword](../tests/test_rdna_global_atomic_x2.py) suites compare 4,608
additional disjoint lane cases and 192 contended masked layouts across
both return modes, along with a full period at a small limit, exact
carry and borrow across bit 31, inactive aliased returns and a guest
texture whose counter reaches its inclusive limit and wraps to zero.
All 27 global integer atomic tests (including compare/exchange) pass.

GPU remains 37% and the weighted development estimate remains 40.21%
(40.2% displayed). This completes the bounded counter operations inside
the current single-wave memory model, without adding hardware scheduling,
coherent caches or a new memory domain. No hardware or commercial-title
execution is claimed.

### Virtual full-path query review

GetFullPathNameW is now exposed only in the explicit immutable tree.
It resolves relative and exact synthetic-root paths to the same
case-folded identities as other file services, even when the target
or parent is absent. Full results have at most 259 UTF-16 code units;
the optional file-part pointer refers to the final component of the
actual output or is zero for known directories. Input is snapshotted,
both output spans are checked before copying, and short buffers
return the required size without changing either output.

Seven [full-path tests](../tests/test_vfs_full_path.py) cover 256 seeded
directory/name choices against a separate ledger, existing and absent
paths, astral characters and case-fold expansion, capacity and depth
bounds, disallowed routes, adjacent and overlapping output records,
input aliases, and a self-authored PE which queries its new full path
and uses the returned name for metadata on all four backends.

Kernel and OS services remains 29%, storage remains 4%, and the
weighted estimate remains 40.21% (40.2% displayed). This complements
the existing process directory context but does not expand the
underlying namespace, implement writable storage or establish
commercial-title compatibility.

### Layered texture resource review

The synthetic texture binding now accepts 1–16 layers of identically
shaped packed mip chains in every existing format. Layout is layer-major
with encoded byte and block spans, no padding between levels or layers.
The complete array is checked before publishing the binding. The selected
layer can change while retaining the current integer and fractional
LOD; both quad and textured geometry sampling use the selected chain.
Feedback rejection considers the selected level or pair only, and the
bytes stay live. Older texture binds replace the array with one layer.

Eight [layered texture tests](../tests/test_gpu_texture_array.py) check
90 layouts against an independent byte-stride ledger and compare 240
layer, LOD and filter combinations in both raster paths against separate
single-texture binds across all ten formats. Tests also cover exact
compressed spans, invalid rebinds, live bytes, selected-layer feedback,
the split command ring and a self-authored PE selecting two layers on
all four backend selections.

GPU rises from 37% to 38% for the first explicit layered texture
resource and validated layer selection in the common sampling path.
Weighted development progress moves from 40.21% to 40.46% (40.5%
displayed). No per-vertex layer address, shader texture pipeline,
hardware resource descriptor or commercial-title execution is claimed.

### Packed integer magnitude review

The three PABSB/W/D legacy operations now use the same complete-source
packed ALU path in the Python JIT and both native execution engines.
The interpreter shares its magnitude calculation with VEX. The direct
native VEX path shares its qword helper with the new legacy forms.
Unsigned magnitudes preserve the bit pattern of the minimum signed lane;
legacy flags and upper halves are unchanged. Invalid VEX.vvvv values
for this unary-source instruction fail before a memory operand is read.

The extended [SSSE3 oracle suite](../tests/test_ssse3_horizontal.py)
compares 2,880 additional legacy register, memory and self-alias
results per backend with GNU SSSE3 instructions, 768 VEX forms per
backend and 384 GNU AVX2 results. Another 822 legacy cases cover every
byte magnitude in every lane and word/dword sign boundaries. The
180 reserved VEX encoding combinations are rejected per backend;
RIP/SIB and full-span faults, flags, upper halves and strict IR fields
are also checked. Legacy forms no longer fall back in the JIT or
direct native core; only the terminal HLT falls outside emitted blocks.

CPU remains 37%, recompiler remains 98%, and the weighted development
estimate remains 40.46% (40.5% displayed): this improves coverage and
correctness within the existing partial SIMD family rather than adding
a new execution feature. No commercial games have run.

### Layered instancing review

Two synthetic indexed textured instanced commands now accept an explicit
layer in each 12-byte translation record. Both plain and perspective
modulated colour paths select the named layer at the current integer
or fractional mip, draw in instance order and restore the original
binding. The whole table and geometry are read before drawing, and
every referenced layer's sampled spans are checked for readability and
target feedback, even for clipped instances. Invalid late records
cannot produce a partial draw. The older eight-byte tables are unchanged.

Eight [layered instance tests](../tests/test_gpu_layered_instances.py)
compare 144 seeded batches across the six topologies, both index
widths and both shaded layouts to repeated single-layer indexed draws,
including depth, stencil and colour results. They also pin table/target
aliasing, exact 64-record spans, invalid late translations and layers,
unmapped or overlapping mip spans, the split ring and a self-authored
PE executing both commands on all four backend selections.

GPU remains 38% and weighted development remains 40.46% (40.5%
displayed). These commands combine the existing synthetic instancing
and layered resources, not a programmable instance/fragment shader
or hardware descriptor. No commercial games have run.

### Guest heap query review

The opt-in heap gains its first guest-visible region metadata query.
The public x64 record has explicit committed/free state, allocation
identity and remaining extent, rounded to the synthetic 4 KiB query
page. It is scoped to the existing 16 MiB arena; adjacent allocations
remain distinct, partial unrelated mappings cannot be reported as
free, and stale allocation ownership cannot be queried or released.
No general address-space query, physical memory, protection changes
or host information is introduced.

Seven [heap query tests](../tests/test_heap_query.py) cover 8,192
seeded page queries against an independent granule ledger, exact
record fields and buffer spans, unrelated partial pages, stale
ownership, self-aliasing output and a self-authored PE checking
committed and released regions on all four backend selections.

Kernel rises from 29% to 30% for the first checked heap metadata
service, not for the number of tests. The weighted estimate rises
from 40.46% to 40.61% (40.6% displayed); other tracks are unchanged.
No commercial games have run.

### Fused FP32 shader arithmetic review

The first floating VOP3A operation, V_FMA_F32, extends the wave from
two-input floating arithmetic to a fused product-plus-sum. Finite
terms accumulate exactly with integer binary scaling, followed by
one round to FP32, preserving low bits that can be lost through a
binary64 intermediate. The bounded fixed rounding mode preserves
subnormal results and signed zeros; NaNs are canonical and invalid
infinite operations are handled before finite arithmetic.

Seven [FMA tests](../tests/test_rdna_fma.py) contrast 7,973 special,
seeded and exponent-midpoint cases against an independent Fraction
oracle that searches adjacent representable binary32 values, plus
specific double-rounding, cancellation and overflow cases. They
check aliases, scalar/inline/literal sources, EXEC/VCC, rejected
modifiers and instruction boundaries, and a self-authored PE
rendering a fused gradient on all four backend selections. A separate
local comparison with libm fmaf matched 100,000 seeded triples.
LLVM gfx1030 confirmed the public encoding, not physical GPU behavior.

GPU rises from 38% to 39% for the new exact fused floating operation
family. The weighted estimate rises from 40.61% to 40.86% (40.9%
displayed). No programmable FP modes, hardware scheduling, full
shader pipeline or commercial game compatibility are claimed.

### Packed integer sign and rounded multiplication review

Four legacy SSSE3 forms now use the packed ALU in the Python JIT and
both native engines. PSIGNB/W/D select a lane's original value, zero,
or its modular negation using the source sign. PMULHRSW keeps the low
word after rounding a signed product and does not saturate. The
previous direct native VPMULHRSW returned 0x7fff instead of 0x8000
for the signed-minimum pair; the shared native lane operation now
uses explicit floor division and wraps exactly.

The extended [SSSE3 oracle suite](../tests/test_ssse3_horizontal.py)
compares 3,840 additional legacy register, memory and self-alias
results per backend with GNU SSSE3, 1,024 VEX forms per backend and
512 GNU AVX2 results. It exercises every one of the 65,536 ordered
byte sign pairs, expects exact signed word/dword minima and both
directions of half-way rounding, and checks memory spans, aliases,
REX.W, flags, upper halves and strict IR fields. The new legacy
forms take no JIT or direct native fallback; only HLT falls outside
the emitted block. The independent GCC -O2/-Os histogram still
matches native execution (11,745/11,678 steps, five fallbacks each).

CPU remains 37% and recompiler 98%; weighted development remains
40.86% (40.9% displayed). This extends consistency within existing
partial SIMD coverage rather than introducing a new execution
subsystem. No commercial games have run.

### Stereo output matrix review

Two synthetic guest services set and observe a per-voice signed
2×2 routing matrix, initially identity. A voice can swap, crossfeed,
invert or silence its two normalized channels, independently of
the existing gain envelopes. Both row products are combined with
the master and output gains before a single signed rounding, and
voice contributions are summed before the final s16 clip. Checked
record boundaries and snapshot semantics keep invalid calls from
rendering elapsed time. The matrix survives queue/replacement,
pause and stop without changing source cursors or completions.

Seven [numeric matrix regressions](../tests/test_audio_matrix.py)
compare 1,024 seeded two-voice frames against independent rational
routing and final clipping. They exercise cancellation without
premature saturation, exact rounding, simultaneous gain envelopes
and fractional resampling, delay, mono/stereo queue continuation,
handle reuse, invalid record spans and unchanged completion
accounting. A self-authored PE sets and reads the matrix and
checks exact numeric stereo frames on all four backend selections.

Audio rises from 25% to 26% for first signed cross-channel mixing,
bringing weighted development from 40.86% to 40.89% (40.9%
displayed). No physical device, codec, multichannel/spatial
pipeline, XAudio2 or commercial game is demonstrated.

### Virtual directory handle review

The explicit immutable tree now has metadata-only directory handles,
including the root, via the existing seven-argument CreateFileW with
the public directory-open flag. File ordinals remain unchanged;
directories have distinct sorted identities and consistent legacy,
Basic, Standard and Id records. Metadata and type queries do not
advance any byte cursor. Directory byte-stream operations, mapping
and file size queries reject the handle, while its optional attribute
access enables fixed timestamp queries. Closed, search and mapping
objects remain distinct. The flat mode and host paths are untouched.

Seven [directory-handle tests](../tests/test_vfs_directory_handles.py)
exercise 24 shuffled inventories, root/current-directory aliases,
exact record spans and unchanged file IDs, directory capacity and
reopen, permissions/operation rejection and typed handle isolation.
The self-authored Win64 metadata fixture now also opens a directory
and checks its records and close/failure results on all four backend
selections. No actual host directories or backup facilities are used.

Kernel rises from 30% to 31% for the new directory metadata-object
lifetime and typed queries. Storage remains 4%: no new content
formats or writable storage. Weighted development rises from 40.89%
to 41.04% (41.0% displayed). No commercial games have run.

### First nonlinear texture colour-space review

Five new sRGB texture views reuse the checked RGBA/BGRA and BC1/2/3
encoded layouts. Each RGB tap is decoded and linearized with the
published inverse sRGB curve, then rounded to a byte by exact integer
half-byte comparisons. This happens before swizzling, filtering and
fragment operations. Alpha and the already-linear synthetic border
are unchanged. Legacy views and encoded bytes are untouched.

Seven [sRGB tests](../tests/test_gpu_srgb.py) compare all 256 input
bytes in both channel orders against an independent 70-digit decimal
evaluation, 24,192 compressed taps against independently expanded
palettes, and 240 selected layer/LOD/filter/wrap combinations in both
raster paths against pre-linearized RGBA (including blending, alpha
tests and swizzle). Directed checks cover the midpoint, live bytes,
complete spans, fractional-level feedback and the self-authored PE
on all four backend selections. Texture-array layout tests now cover
all fifteen formats independently.

GPU rises from 39% to 40% for the first explicit nonlinear colour
transfer stage, rather than for the count of new format IDs.
Weighted development rises from 41.04% to 41.29% (41.3% displayed).
The result remains a bounded byte-space model, not hardware sampler
precision, an sRGB render target, gamma-correct mip generation or
commercial-game compatibility.

### SSE4.1 packed extrema and low multiply review

Legacy PMINSB/SD/UW/UD, PMAXSB/SD/UW/UD and PMULLD now run
through the Python JIT and both native engines. The shared native
lane arithmetic chooses the original lane or the modular low
dword product, with full source snapshots, unchanged flags and
legacy upper YMM preservation. Native VPMINUW and VPMAXUW now
execute directly at both VEX widths rather than falling back.
The ALU IR extends to exact kinds 129–137; its memory flag remains
separate and all other unsupported kinds remain rejected.

Nine [SSE4.1 oracle tests](../tests/test_sse41_extrema.py)
compare 9,477 legacy register, memory and self-alias results per
engine and against GNU SSE4.1, 2,304 VEX results per engine and
1,152 against GNU AVX2. All 65,536 ordered signed-byte pairs are
also checked for both extrema, plus sign/overflow boundaries,
RIP-relative and SIB operands, truncated spans, unsupported
prefixes and reserved IR fields. No JIT or direct native fallback
is needed for the new legacy forms; emitted blocks fall back only
on the terminal HLT.

CPU remains 37% and recompiler 98%: these were already interpreter
semantics, and coverage does not demonstrate new register
allocation, full SSE4.1/AVX2 or an OS. Weighted development
remains 41.29% (41.3% displayed); no commercial titles have run.

### Whole-reservation memory lifecycle review

The bounded guest heap now distinguishes an unbacked reservation from
committed storage. Reserve claims its address granules, commit maps the
whole reservation with zeroed storage, repeated commit preserves that
storage, decommit drops it without returning the address range, and
release returns the range to the merged free list. The query record
distinguishes reserved, committed and free states and keeps the original
allocation identity. Explicit flags and rounded whole-region sizes are
checked; legacy zero-flag fixtures retain their synthetic convention.
No subregion paging, executable permissions or real OS/host memory
management is added.

Six [reservation tests](../tests/test_heap_reservation.py) contrast
12,288 seeded page queries with an independent allocation/state ledger,
check dirty-byte preservation and zeroed recommit, separate address and
backing quotas, reject partial and invalid requests and stale/foreign
mappings without modifying them, and verify exact query records.
A self-authored PE drives the complete reserve, commit, repeat,
decommit, recommit and release cycle on all four backend selections,
including an actual guest write and read before and after recommit.

Kernel rises from 31% to 32% for the new memory lifetime and distinct
reservation state; the heap remains a fixed 16 MiB whole-region model.
Weighted development rises from 41.29% to 41.44% (41.4% displayed).
No commercial titles have run.

### Explicit colour sample-plane resolve review

A new synthetic command resolves same-size rectangles from two, four or
eight consecutive RGBA8 sample planes. Each component, including alpha,
is averaged independently and rounded half up. The full source snapshot
and complete target write check precede any output, so source/destination
aliasing is deterministic. The transfer ignores all draw state and
preserves depth/stencil and pixels outside the rectangle.

Seven [resolve tests](../tests/test_gpu_resolve.py) compare 51 seeded
rectangles with an independent rational oracle, exercise every possible
component sum in each supported sample count (3,573 sums in total),
including half-byte ties, verify overlapping planes and targets and
complete-span rejection, and check a split command ring. A self-authored
PE draws to two individual sample planes, resolves the rectangle and
signals a fence on all four backend selections.

GPU remains 40% and weighted development remains 41.44% (41.4%
displayed). Explicit resolution is the first step towards a multisample
pipeline, but these are still ordinary single-sample targets drawn
separately, without subpixel coverage or per-sample depth and stencil.
No commercial titles have run.

### Independent solid-triangle sample coverage review

The synthetic solid triangle rasterizer now has an explicit per-sample
route to the two-, four- and eight-plane RGBA8 layout. The fixed positions
are in eighths of a pixel, with signed DWORD vertex coordinates and the
same top-left inclusion, winding, clipping and channel masks as ordinary
centre-sampled draws. Complete plane spans are checked before any sample
write, uncovered samples remain intact, and the original colour target
and single-sample depth/stencil state are preserved. The resolve command
can now consume genuinely different coverage values along a triangle edge.

Six [sample-coverage tests](../tests/test_gpu_multisample.py) compare
144 seeded draws against a determinant-based barycentric oracle with
independent per-plane initial bytes, test shared edges in both draw
orders, check the exact half/quarter coverage resolves of a one-pixel
triangle, signed coordinate extremes, whole-span permissions, invalid
and split packets, and verify a self-authored guest draw/resolve/fence
sequence on all four backend selections. The old centre-sampled route
retains its coverage rule.

GPU rises from 40% to 41% for the first independent subpixel coverage and
resolve pipeline. Weighted development rises from 41.44% to 41.69%
(41.7% displayed). This is still only solid synthetic colour, not shaded
or textured multisample draws, per-sample depth/stencil, hardware
sample patterns/descriptors, or commercial-title compatibility.

### Independent sample depth and stencil review

Two new commands initialize explicit sample-major D32/S8 records and
draw solid triangles into both the colour and depth/stencil sample
planes. Covered samples use the existing independent front/back stencil
rules, depth comparison and depth write setting, with depth interpolated
and rounded at each eighth-pixel sample position before the signed bias
and clamp. Full colour and D32/S8 spans are checked and staged, including
the zero-extended stencil byte in every record, with overlapping surfaces
rejected. Uncovered samples, ordinary target bindings and private
depth/stencil arrays remain intact.

Seven [sample-depth tests](../tests/test_gpu_multisample_depth.py) compare
96 seeded draws against a determinant/rational depth and independent
stencil oracle across all three sample counts, including both faces,
depth/stencil comparisons and operations, write masks and bias. They
verify sample-specific occlusion and colour resolve, zero-colour-mask
depth writes, signed depth bias extremes, exact record spans, invalid
overlap and malformed late records, split packets and a self-authored
guest clear/draw/resolve/fence sequence on all four backend selections.

GPU rises from 41% to 42% for independent per-sample depth/stencil
storage and tests. Weighted development rises from 41.69% to 41.94%
(41.9% displayed). This still does not model shaded/textured sample
coverage, depth/stencil resolves, real hardware descriptors or
commercial-title compatibility.

### Default process heap review

The memory-service opt-in now supplies GetProcessHeap, HeapAlloc,
HeapReAlloc, HeapSize and HeapFree with a distinct synthetic handle
in the PEB. A separate bounded 16-byte-aligned arena tracks requested
sizes, not padded capacity. In-place growth zeroes newly exposed
bytes and a move copies the requested prefix before releasing the
original. Allocation failure, in-place-only failure and stale or
foreign mappings preserve live ownership and contents. The existing
virtual reservation arena and its query semantics are unchanged.

Eight [process-heap tests](../tests/test_process_heap.py) compare
768 seeded allocation/reallocation/free steps against an independent
first-fit ledger, check zero sizes, requested prefixes and padding,
zero-on-growth, move failure, exact blocks, flags and last-error
conventions, count/address/backing quotas, stale mappings and separate
process memory. An authored PE reads the PEB handle, uses the duplicate
GetProcessHeap imports and exercises real Win64 argument registers,
written guest bytes, reallocation, size and free on all four backend
selections. The original guest-arena tests also pass.

Kernel rises from 32% to 33% for the independent default process heap
and its guest API. Weighted development rises from 41.94% to 42.09%
(42.1% displayed). This is a fixed synthetic heap, not real Windows
heap internals, arbitrary process memory or commercial-title compatibility.

### SSE4.1 widening products and SSE4.2 qword comparison review

PMULDQ, PCMPEQQ, PACKUSDW and PCMPGTQ now have compiled legacy
routes through the common Map38 ALU interface, including signed
even-dword products, full-width qword masks and signed-dword to
unsigned-word saturation. Native VPMULDQ and VPCMPGTQ no longer
fall back. Both native widths of the qword masks return directly
before signed-limit calculation, avoiding the signed bit-63 shift
and negation previously performed even for VPCMPEQQ. The interpreter
and JIT share the existing arithmetic helpers and the legacy and
native VEX routes share the native lane/pack helpers.

The [extended SSE4 oracle suite](../tests/test_sse41_extrema.py)
compares 4,722 additional legacy register/memory/self-alias results per
engine and against GNU SSE4.1/4.2 hardware, plus 3,376 VEX results
per engine and 1,688 host AVX2 results for the four new forms.
Signed qword boundaries, saturation and high dword products,
full and short memory spans, W/REX.W, flags, upper halves and
strict emitted IR are checked. The legacy paths need no JIT or
direct-native fallbacks; emitted blocks fall back only on HLT.

CPU remains 37% and recompiler 98%: these instructions already had
interpreter semantics, and do not establish full SSE4.2 or AVX2 support.
Weighted development remains 42.09% (42.1% displayed), not title
compatibility.

### Independent textured sample coverage review

The explicit sample-major colour and D32/S8 path now accepts three
textured vertex records, optionally with perspective-correct RGBA
modulation. Each covered sample evaluates perspective UV, tint,
selected texture/mip filtering and alpha; then independent per-sample
depth/stencil, destination blending/logic and channel masks run.
Texture reads are checked across all selected encoded mip spans and
feedback with any sample colour or D32/S8 plane is rejected before
output. Vertex records may alias the destination because they are
snapshotted and both output surfaces are staged.

Six [textured sample tests](../tests/test_gpu_multisample_texture.py)
compare 36 draws (168 sample planes) against scaled single-sample
reference draws using identical subpixel positions, including RGBA8,
BC3 sRGB and D32/S8 texture views, layering, LODs, wraps, swizzles and
fragment state. A separate rational oracle checks all covered eighth-pixel
positions for perspective UV and tint. Further tests cover mip feedback,
late unreadable texture bytes, invalid vertex records, aliased vertices,
split-ring atomicity and an authored guest draw/resolve/fence through all
four backend selections.

GPU rises from 42% to 43% for independent perspective-textured
multisample fragment processing. Weighted development rises from 42.09%
to 42.34% (42.3% displayed). This is still a bounded synthetic triangle
path without hardware descriptors, a multisample shader or indexed
pipeline, GPU scheduling or commercial-title compatibility.

### FP32 min/max and median selection review

The bounded wave32 decoder now accepts the public gfx1030 VOP2
V_MIN_F32 and V_MAX_F32 and unmodified VOP3A V_MIN3_F32, V_MAX3_F32
and V_MED3_F32 encodings. The fixed IEEE-style selection preserves
chosen source words, quiets signalling NaNs with their sign/payload,
selects the numeric input over quiet NaN, and handles opposite signed
zeros and infinities without host rounding. The three-source operations
compose the two-source extrema and follow the specified median ordering,
including numeric zero equality and the NaN minimum branch. This does
not change arithmetic NaN canonicalization or support programmable modes.

Six [selection tests](../tests/test_rdna_float_extrema.py) compare
31,968 seeded/special pair and triple results and 5,100 additional
adjacent-exponent results with an independent float-order oracle; include
direct NaN payload and zero-tie checks, destination aliases, EXEC/VCC/SCC
preservation, scalar/inline/literal sources and rejected operands and
modifiers. LLVM gfx1030 confirms the five encodings. A self-authored PE
uses all five operations to clamp a colour-gradient texture through all
four backend selections.

GPU remains 43% and weighted development remains 42.34% (42.3%
displayed). These are additional semantics within the existing
single-wave arithmetic subset; no hardware scheduling, full shader
pipeline or commercial-title compatibility has been demonstrated.

### Private heap object lifecycle review

The memory opt-in now supplies HeapCreate, HeapDestroy and
GetProcessHeaps in addition to the default heap. Eight bounded
private slots own separate first-fit block ledgers and opaque
monotonically assigned handles. The maximum size is a checked
page-rounded capacity; backing is mapped only on allocation.
Destroy validates the complete live ownership inventory before
release, invalidates the handle and permits slot reuse without
recycling the handle. GetProcessHeaps writes only the checked
prefix of live QWORD handles and always reports the active count.

Seven [private heap tests](../tests/test_private_heaps.py) compare
512 seeded lifecycle/allocate/free steps with a separate slot,
handle, block and contents ledger. Cross-heap and stale handle
rejection, stale ownership before destroy, exact capacity and
backing quotas, prefix-only enumeration, output bounds, and foreign
mapping preservation are checked. A self-authored PE creates a
private heap, writes a block, queries sizes and handles, destroys it
and checks the stale handle on all four backend selections.

Kernel rises from 33% to 34% for independently created and destroyed
heap objects and process heap enumeration. Weighted development
rises from 42.34% to 42.49% (42.5% displayed). These are synthetic
bounded handles/arenas, not Windows heap internals or title compatibility.

### Multisample comparison evidence

The [reproducible comparison](gpu-multisample.png) shows an identical
perspective-textured triangle with bilinear filtering over an opaque
background, first at pixel centres and then at four explicit sample
positions. The picture contains both entire frames and the same
nearest-neighbour edge crop, not hand-drawn antialiasing. Two
[regressions](../tests/test_multisample_comparison.py) check all 4,096
centre coverage decisions, 16,384 individual sample memberships,
all four resolved channels per pixel and each pixel in the 408×408
comparison. There are 22 pixels with one covered sample, 44 with two,
and 22 with three. Regenerate with
`python scripts/render_multisample_comparison.py`.

GPU remains 43% and weighted development remains 42.49% (42.5%
displayed). This makes existing synthetic coverage inspectable without
adding hardware functionality or demonstrating game compatibility.

### Normalized paths from live virtual handles

The explicit immutable tree retains the canonical relative name of each
live file or directory handle. [GetFinalPathNameByHandleW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getfinalpathnamebyhandlew)
returns the synthetic normalized DOS path (`\\?\C:\Xpider` plus its
canonical suffix) or the driveless VOLUME_NAME_NONE form. The file or
directory's identity does not depend on the current directory or on
reading its data. Required UTF-16 capacity includes the NUL; success
excludes it, writes only the exact span and retains last-error state.
Invalid handles and unsupported flag combinations fail without output.
The exact extended DOS root alias is recognized for tree lookups so a
returned name can be opened again, including paths longer than the
260-unit current-directory limit. Other extended/device/UNC roots and
parent traversal remain rejected; no host filesystem or volume name is
queried. FILE_NAME_OPENED, GUID and NT device paths remain unsupported.

Seven [handle-path tests](../tests/test_vfs_final_path.py) contrast 256
shuffled file identities, same-content distinct names, casefolded and
astral UTF-16 names and both normalized forms; check unchanged handles
across current-directory changes, typed/stale handle rejection,
capacity-only queries, exact output bounds and canonical reopen.
Self-authored PE fixtures query both a file and directory via all four
backend selections, change the working directory and resolve the
returned path back to metadata.

Kernel remains 34%, storage 4%, and weighted development remains
42.49% (42.5% displayed): this extends metadata queries within the
existing synthetic read-only tree, not the content-format or native
filesystem implementation.

### Indexed multisample triangle batches review

The explicit perspective-textured sample path now assembles triangle
lists, strips and fans with the original 16/32-bit index encodings,
signed base vertex and connected-topology restart. The dedicated command
accepts up to 256 index invocations and snapshots the complete index and
vertex spans (24/28-byte records). Each primitive is evaluated in
sequence against the same staged colour and D32/S8 surfaces, so its
depth, stencil and blended colour affect subsequent primitives. All
geometry, texture mip and destination spans are checked before
publication; overlapping vertex/index input bytes are snapshotted and
invalid late vertices cannot commit an earlier triangle.

Eight [indexed sample tests](../tests/test_gpu_multisample_indexed.py)
compare 72 batches (336 sample planes) against explicit triangle
sequences with independent expected assembly, both index widths and
base signs, odd strip parity, restart, tint, mip/format/fragment
settings and 2/4/8 sample counts. An exact repeated-primitive fixture
checks additive colour and stencil pass/depth-fail ordering. Further
tests cover aliased inputs overwritten by fragments, delayed invalid
indices/vertices, clipped mip feedback, complete span validation,
restart-only at the bounded limit and split ring packets. Authored PE
fixtures cover a pixel with two triangles (including resolved tint)
and fence across all four backend selections.

GPU rises from 43% to 44% for indexed assembly feeding shared
independent per-sample fragment state. Weighted development rises
from 42.49% to 42.74% (42.7% displayed). This still does not provide
multisample point/line or instanced geometry, hardware resource
descriptors, shader scheduling, a driver or game compatibility.

### Packed widening moves review

All twelve legacy PMOVSX/PMOVZX encodings now compile as checked
register/memory packed ALU operations in the Python JIT, direct
native core and emitted native blocks. They widen the consecutive
low source lanes into the full XMM and consume precisely the required
m16/m32/m64 span, without affecting flags or the upper YMM half.
The direct native VEX forms now cover all twelve operations at
128/256 bits, fixing the previous VPMOVSXBD oversized memory read.
Both VEX widths read exactly the required 2, 4, 8 or 16 bytes;
encoded vvvv must be all ones before a data access. VEX.128 clears
the upper half and VEX.256 extends the next source lanes into that
half, rather than restarting at a lane boundary. The Python JIT
compiles these VEX forms too. See the [Intel SDM, PMOVSX/PMOVZX](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).

Eight [widening tests](../tests/test_sse41_widen.py) compare 3,072
legacy and 6,144 VEX register/memory/self-alias results per backend,
including every byte value in the narrowest source group. GNU
assembly oracles independently compare 2,304 legacy SSE4.1 and
4,608 AVX2 results on real x86-64. Exact unaligned RIP/SIB spans,
one-byte short faults, W/REX.W handling, reserved VEX encodings
and strict emitted IR fields are checked. Legacy blocks compile
all arithmetic/moves in the fixture; VEX uses the existing block
fallback boundary. No new instruction-family coverage is claimed
for the interpreter.

CPU remains 37%, recompiler 98%, and weighted development remains
42.74% (42.7% displayed). These operations were already represented
in the interpreter; lowering them and fixing native source widths
do not by themselves establish new architectural or game coverage.

### System and logical processor topology review

Ten read-only services in the memory opt-in now expose one coherent
synthetic x64 logical CPU. CPUID leaf 1 and the 48-byte SYSTEM_INFO
records share the signature/count constants, and the reported 4 KiB
pages and 64 KiB allocation granularity agree with VirtualQuery and
VirtualAlloc. Processor/group counts and processor-number queries
use group zero; process/system affinity masks report the same one
processor for the current pseudohandle only. A bounded
GetLogicalProcessorInformationEx supports four modeled core, node,
package and group records and a complete 224-byte inventory of
those relations, with checked in/out DWORD length, insufficient-buffer
negotiation and disjoint transactional writes. Other relations remain
unsupported; no host data or hardware cache/NUMA topology is inferred.

Seven [system topology tests](../tests/test_system_info.py) check
the exact x64 records, every modeled relationship and the variable
length walk, capacity queries, reserved bytes, wrong groups and
handles, overlaps, read-only and short buffers, exact span and
mapping independence. A self-authored PE verifies the actual Win64
calls and last-error results together with CPUID across all four
backend selections. The public Microsoft ABI defines
[SYSTEM_INFO](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/ns-sysinfoapi-system_info)
and [processor relationships](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/nf-sysinfoapi-getlogicalprocessorinformationex).

Kernel rises from 34% to 35% for coherent system and processor
topology discovery beyond memory allocation. Weighted development
rises from 42.74% to 42.89% (42.9% displayed). This describes a
single cooperative processor, not hardware scheduling, host affinity
control or title compatibility.

### Explicit multisample depth/stencil resolution review

The guest-backed D32/S8 sample planes can now be resolved to a single
row-major 64x64 image for subsequent D32/S8 texture use. Depth selection
is sample zero, unsigned minimum or maximum (first sample on ties);
stencil selection is sample zero, the selected depth's stencil,
bitwise OR or bitwise AND across all samples. The complete source
is snapshotted and all stencil DWORDs checked before publishing the
resolved 32 KiB span, allowing overlap without feeding outputs back
into the input. Both spans exclude display and ordinary bound colour
targets. No ordinary private attachment, colour binding or draw state
changes.

Seven [depth resolve tests](../tests/test_gpu_depth_resolve.py) compare
72 complete images (294,912 output records) against a separate
sample-order and reduction oracle. They check unsigned extrema,
ties with distinct stencil bits, overlapping snapshots, a source at
the end of VRAM, exact read/write spans including a write-only
destination, malformed unselected late records, invalid modes and
split-ring retry. Authored PE fixtures render a partially covered
pixel, resolve minimum or maximum depth and bind the resolved
snapshot to a depth-comparison texture; exact black/white results
and fences are checked in all four backend selections.

GPU rises from 44% to 45% for the explicit bridge from per-sample
depth/stencil fragment output to subsequent texture sampling.
Weighted development rises from 42.89% to 43.14% (43.1% displayed).
These are fixed synthetic reductions, not hardware multisample
resources, a native API resolve, a driver or game compatibility.

### Signed stereo matrix envelope review

The four Q16.16 coefficients of the output matrix now support a
bounded output-frame envelope, with signed nearest rounding (ties
away from zero) at each interpolated coefficient. Independent master
and output-channel gain ramps still compose after matrix sampling,
with one final rounding of the scaled row and clip only after
mixing voices. A new ramp starts at the synchronized, quantized
matrix, a zero-duration/equal target settles immediately, and direct
matrix writes cancel only this envelope. Idle, stopped, paused or
delayed voices advance the matrix on the output clock; queue and
source-rate transitions retain it. Bulk capture skips use original
endpoints, not repeated rounded increments. The new guest service
checks and snapshots all 16 coefficient bytes and the DWORD duration
before synchronizing; the existing getter returns the reached matrix.

Seven [matrix-envelope tests](../tests/test_audio_matrix_ramp.py)
compare 1,024 mixed output frames (2,048 voice-frame routes) against
independent rational coefficients/gains, including signed half ties,
retargeting, cancellation, control independence, pause/delay, mono/
stereo queues and lifetime completions. A reduced capture window
contrasts bulk and incremental synchronization and a maximum 480,000
frame envelope. Invalid inputs leave clock/state unchanged; authored
PEs submit numerical PCM and exercise all four Win64 arguments and
the queried matrix through all four backend selections. These are
numeric test fixtures, not a music asset or host playback.

Audio rises from 26% to 27% for time-varying signed stereo routing
independent of the source clock and existing scalar gain automation.
Weighted development rises from 43.14% to 43.17% (43.2% displayed).
This is synthetic PCM mixing, not a codec, spatial audio engine,
native audio device or title compatibility.

### Binary VOP3A encoding review

Nineteen existing VOP2 operations now also decode their unmodified public
gfx1030 e64 forms (opcode + 256). Both source fields use the bounded
scalar/vector/inline/literal selector space, with at most one literal word;
the third source must be zero. The same integer and FP32 lane ALU executes
both encodings. Aliases, inactive lanes, VCC/SCC and instruction boundaries
are covered; modifiers and e64 CNDMASK remain outside this subset.
The 19 eight-byte encodings were independently disassembled using LLVM
19 gfx1030 against the [RDNA 2 ISA, sections 12.7 and 12.12](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna2-shader-instruction-set-architecture.pdf).

Six [binary encoding tests](../tests/test_rdna_binary_e64.py) contrast
31,331 lane results per encoding with independent arithmetic/selection
references, exercise both source slots, all rejected modifier bits,
unused-source bits and operand/literal branch boundaries, and render
a clamped, scaled synthetic colour gradient through all four CPU engine
selections. This extends instruction encoding and source coverage, not
another shader stage or new lane arithmetic; GPU remains 45% and the
weighted estimate remains 43.17%. No commercial title or hardware GPU
execution is implied.

### Whole-allocation guest data protection review

The synthetic allocator now exposes the first protection-changing service:
`VirtualProtect` transitions a complete committed reservation between
PAGE_READONLY and PAGE_READWRITE, with the exact previous DWORD written
to a checked disjoint output. Data and ownership survive transitions,
and VirtualQuery reports initial and current protection separately.
Invalid spans, uncommitted reservations, stale ownership and unsupported
protection flags do not change bytes, mappings or output. Repeated commit
retains protection; decommit/recommit resets it with new zeroed backing.
This is a restricted implementation of the public
[Win32 contract](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtualprotect):
no partial-page, executable, guard, external mapping or host protection.

Seven [protection tests](../tests/test_heap_protection.py) include 768
seeded transitions with 6,144 independently checked page records,
checked output and exact token cases, and authored PE read/write and
denied-store fixtures through all four engines. Native and emitted
mirrors now refresh on mapping identity or permission changes even when
their ranges stay identical; a data replacement between execution
segments verifies the previously stale mirror case. This is the first
read-only protection lifecycle in the reservation model, so kernel
services move from 35% to 36% and the weighted estimate from 43.17% to
43.32%. No platform protection bypass or executable support is added.

### Multisample texture-array instance review

The indexed multisample triangle path now accepts a checked table of
translated instances with an explicit texture-array layer per instance.
The complete vertex prefix, index/instance tables and every selected
mip of each used layer are validated before staging colour and D32/S8
sample planes. The limit is 256 index invocations across at most 64
instances, including restart cuts. Both attachments share sample results
in instance then primitive order. Layer choice is local to each draw
and does not mutate the bound layer or fractional LOD. Input aliases,
invalid late layers or translations, unreadable last mip and incomplete
ring packets cannot partially publish the batch.

Seven [multisample instance tests](../tests/test_gpu_multisample_instanced.py)
compare 72 batches (216 instances, 336 complete sample planes) against
explicit translated triangle sequences, across both index widths, both
vertex layouts, all three triangle topologies, signed base vertices and
three texture formats. Additional independent colour/depth/stencil
checks, exact product limits, alias and feedback cases and a two-layer
authored PE resolve cover all four CPU engine selections. This is the
first ordered instancing path for explicit sample attachments: GPU
moves from 45% to 46%, weighted estimate 43.32% to 43.57%. It is not
native hardware scheduling or commercial-game compatibility.

### AVX read-only vector bit-test review

VPTEST now handles the full 256-bit register or memory operand instead of
rejecting VEX.L=1. VTESTPS/PD add both vector widths and examine only
lane sign bits, not numerical floating-point values. All six forms check
reserved fields before data access (VPTEST accepts either W bit; the
floating forms require W=0), preserve even the upper half of the source
registers, and publish flags only after a successful complete read.
The native core now handles these directly; the flag-changing VEX
encodings still cross a fallback boundary in the two block engines.

The regression uses an independent per-bit set oracle for 1,656
register, memory and aliased tests per engine, with the same 1,656 flag
results checked on real AVX hardware by GNU assembly. Additional cases
check ignored W, rejected vvvv/W, exact unaligned RIP-relative reads,
one-byte-short faults without changed flags, and SETcc after each test.
These are bounded additions to the existing SIMD subset, not a fully
implemented AVX architecture or wider block compilation. CPU remains
37%, recompiler 98%, and the weighted estimate remains 43.57%.

### Independent controller calibration review

The filtered input view now accepts and returns a checked 24-byte record
with independent inner threshold and outer saturation for each trigger
and stick axis. The remaining interval scales to the full output range,
preserving signed stick asymmetry, deterministic rounding and the default
raw-equivalent view. The older three-threshold service restores the standard
outer endpoints. Configuration is independent per controller and readable
while disconnected; a rejected record changes neither state nor the pending
timeline. A valid change applies already due scripted events using the old
calibration, then records only a visible filtered-byte change.

The regression covers 18,432 axis observations against an independent
rational oracle (including every trigger value and extreme signed
thresholds), and 2,048 seeded mixed operations over four slots with
independent raw and filtered packet ledgers. Separate cases check hidden
latches, old/new calibration boundaries, exact record size, read/write
permissions, malformed final pairs, and a guest PE round trip across all
four engines. This adds independent saturation and queryable calibration,
not a new physical controller, radial response, XInput or title support.
Input moves from 18% to 19%, so the weighted estimate moves from 43.57%
to 43.60%.

### Untextured affine multisample batch review

The explicit sample surface now supports indexed affine RGBA/depth
triangles with the existing 16-byte vertex layout, without a texture
binding. Every covered position interpolates the four channel bytes and
depth, runs alpha before depth/stencil, and applies the same per-sample
blend/logic and masks. The earlier raw solid path retains its original
behaviour. Both index widths, signed base vertex, list/strip/fan parity
and restart, full checked input snapshots and staged colour/D32/S8
attachments use the existing bounded batch model.

The regression compares 36 indexed draws (168 complete colour and
depth/stencil sample planes) to scaled ordinary shaded draws assembled
as explicit triangle sequences. A separate rational barycentric oracle
checks all sample counts, both windings, interpolated RGBA and depth,
and alpha rejection. Further cases check shared blend/stencil ordering,
aliased inputs and an ignored overlapping texture binding, malformed late
stencil and index data, exact spans, restart-only bounds, split ring
publication and a synthetic PE without any texture. GPU moves from
46% to 47%, so the weighted estimate moves from 43.60% to 43.85%.
This is a synthetic fixed-function route, not hardware driver support
or compatibility with commercial titles.

### Handle-based full directory information review

The explicit immutable tree now supports independent continuation and
restart through FileFullDirectoryInfo and FileFullDirectoryRestartInfo.
A directory may be opened with listing access independently of metadata
read access. Each successful query writes the complete selected prefix
of canonical immediate child records, with the Win64 layout, exact
UTF-16 lengths, aligned relative next offsets and a zero final offset.
No cursor advances or rewinds until the checked output write succeeds.
Exhausted, invalid, unlistable and insufficient-capacity queries are
distinguished, including failed restarts. Fixed information queries
and independent wildcard searches retain their existing semantics.

Seven regressions check every capacity through a complete four-entry
batch, exact and one-byte-short spans, access/type/lifetime isolation,
sixteen shuffled 32-file trees with long and supplementary Unicode
names, continuation across current-directory changes, and an authored
Win64 guest invoking both information classes on all four engines.
This adds a guest directory enumeration ABI and not host disk access,
mutable storage or broader Win32 implementation. Kernel/services moves
from 36% to 37%, storage stays at 4%; the weighted estimate moves from
43.85% to 44.00%.

### Explicit wave32 predicate register review

The unmodified public VOP3A comparison encodings now write a chosen
supported SGPR or VCC_LO for all 32 existing FP32, signed and unsigned
dword predicates. The result is a fresh mask restricted to active lanes,
rather than an unconditional write to VCC. V_CNDMASK_B32 e64 independently
selects both data sources and reads a chosen SGPR or VCC_LO mask. Neither
selection nor a comparison to an ordinary SGPR mutates VCC, EXEC or SCC.
Source aliases and literal sharing use the checked existing selector
rules; CMPX e64, EXEC destinations and all modifiers remain excluded.
The 33 eight-byte encodings were disassembled with LLVM 19 gfx1030
and checked against the [RDNA 2 ISA](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna2-shader-instruction-set-architecture.pdf).

Seven regressions contrast 33,312 results per encoding (e32 and e64)
against independently specified predicates, including unordered FP32,
signed and unsigned edges and seeded dwords. Directed cases check
independent masks, source/destination aliases, EXEC and VCC separation,
shared literals and invalid source/modifier/boundary rejection.
An authored guest renders three distinct colour bands from two
independent saved masks through all four CPU-engine selections.
GPU rises from 47% to 48% because independently retained predicates
can now be consumed directly without replacing VCC, not merely because
additional instruction encodings were counted. The weighted estimate
moves from 44.00% to 44.25%. No hardware scheduling, full shader
pipeline or commercial title execution is established.

### Binary64 PCM ingestion review

All eight tagged and untagged mono/stereo binary64 submission and
queue imports now normalize to the existing signed 16-bit path.
Finite extrema are clipped before scaling, avoiding overflow, while
each finite in-range value is scaled exactly and rounded nearest-even.
Nonfinite samples reject the entire snapshot before any synchronization.
The [binary64 tests](../tests/test_audio_pcm_float64.py) contrast every
finite exponent with five significands and both signs, seeded bit
patterns, all 32,768 positive and negative half-step boundaries and their
adjacent representable values against a direct integer-field oracle.
They also cover mixed-rate queue completion identity, exact guest
spans, capacity, failure atomicity and an authored guest across four
execution paths; the tagged-format ledger now exercises all 24 imports.
Audio stays at 27% and the weighted estimate stays at 44.25%: this is
an additional input representation, not higher-precision mixing,
a novel codec, band-limited resampling or an audio hardware API.

### Explicit multisample coverage controls review

One checked state command now gates all six sample draw routes by an
eight-bit sample mask and optional alpha-to-coverage. The latter uses
the nearest count of planes to the final pre-blend alpha times the
sample count, in a fixed prefix; it is independent of the colour write
mask and discards fragments before any depth or stencil operation.
Ordinary draws, explicit clears and equal-weight resolves remain
separate. Seven [regressions](../tests/test_gpu_multisample_coverage.py)
contrast 768 alpha/mask combinations and 90 whole draw surfaces
against independent rational counts and unsuppressed plane results.
They include affine per-sample alpha, final texture tint, stencil
depth-fail and pass, zero colour mask, late invalid stencil,
ring packet retry and an authored PE whose resolved pixel and depth
planes are checked through all four CPU-engine selections.
GPU rises from 48% to 49% for selectable sample coverage and a new
alpha-dependent coverage stage, moving the weighted estimate from
44.25% to 44.50%. The fixed, non-rotating mask is synthetic and
does not establish hardware-equivalent patterns, shader sample masks
or commercial-game compatibility.

### Virtual directory identities and handle name records review

The read-only virtual namespace now exposes FileNameInfo with a
checked required-byte header on short buffers, FileAttributeTagInfo,
and the two extended-ID directory batch classes. Directory enumeration
returns the same 128-bit identity as an independently opened child
handle without allocating one. Full and extended layouts share
one per-handle cursor, with transactional continuation and restart,
and both retain the existing complete-record capacity checks.
The [new tests](../tests/test_vfs_identity_batches.py) check every
extended record capacity in a four-entry directory, disjoint handle
cursors, shared-layout continuation, invalid output and access,
16 shuffled 32-file trees with independently assigned child IDs,
long/non-BMP names, required-byte queries, exact output at the
64-bit address-space end and one authored PE using both layouts
through all four execution paths. Kernel/services moves from 37% to
38% for identity-bearing enumeration and bounded length-discovery
queries, not for a new filesystem or host access. Storage stays at
4%. Weighted estimate moves from 44.50% to 44.65%.

### Legacy packed test flag propagation review

SSE4.1 PTEST is now compiled by the Python JIT and the emitted block
engine and executed directly by the native core. Dedicated flag-changing
IR avoids grouping the operation with flag-neutral vector accesses.
The previously relaxed legacy memory read now requires 16-byte alignment
per the [Intel SDM](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html),
Volume 2 PTEST and Type 4 exception rules. New flags publish only
after the complete read; an access fault retains the live flags from
the preceding guest operation. All vector registers remain unchanged.
The [six regressions](../tests/test_sse41_ptest.py) contrast 1,728
register/memory/self-alias operations per execution path and against
real SSE4.1, with every bit position, seeded inputs, REX.W,
RIP-relative and SIB reads, invalid IR fields, exact source spans
and a condition branch consuming the new flags. CPU stays at 37%
and the recompiler at 98%, because this existing interpreter
instruction is now compiled and its alignment is corrected, not a
new instruction family. Weighted estimate stays at 44.65%.

### Wave32 dual-destination carry and borrow review

Six unmodified public VOP3B forms and three VOP2 carry-input forms
now produce both a wrapped dword and a per-lane carry/borrow mask.
VOP3B stores the mask in a supported SGPR or VCC_LO, with explicit
carry-input selection when required. Read all inputs before publishing
either destination, clear inactive mask bits and preserve inactive
vector lanes and scalar SCC/EXEC. Carry chains now allow a true
two-dword add or subtract per lane. The encodings were checked
against LLVM 19 gfx1030 and the
[AMD RDNA 2 ISA](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna2-shader-instruction-set-architecture.pdf),
sections 12.7 and 12.12. Seven
[regressions](../tests/test_rdna_carry.py) contrast 2,235 input/mask
cases for each wide and applicable narrow form against an independent
bytewise carry recurrence, plus 3,072 two-dword chains against
whole-integer arithmetic. Other cases cover explicit carry-mask
and scalar-data aliasing, preservation of VCC/SCC/EXEC, zero/sparse
EXEC, shared literals, invalid fields and an authored guest using
a second carry to select a colour band on four CPU-engine selections.
GPU rises from 49% to 50% for the new lane arithmetic and carry
chains, moving the total weighted estimate from 44.65% to 44.90%.
The GPU subsystem estimate alone is not the global milestone;
this is bounded synthetic wave32, not a complete shader pipeline,
hardware scheduling or commercial-game compatibility.

### Untextured multisample instancing review

Indexed affine RGBA/depth triangles now accept a bounded table of
signed screen-space translations, without consulting the bound texture.
All prefixes, translated coordinates, attachment spans and stencil
records are validated before publication, including aliased tables.
The sample mask and alpha-to-coverage apply independently throughout
the instance-major and primitive-major sequence. Six
[regressions](../tests/test_gpu_multisample_shaded_instances.py)
compare 36 seeded batches (108 instances and 168 sample planes) with
separately translated explicit triangle sequences, exercise late
overflow and invalid stencil rejection, exact restart and instance
budgets, aliased records and a wrapped ring; an authored PE resolves
two translated triangles across the four CPU backends.
GPU remains 50%: this combines already implemented affine sample
fragments with bounded instancing and does not add a new hardware
pipeline stage. Weighted estimate remains 44.90%.

### Explicit synthetic volume discovery review

The explicit tree now describes its existing C: namespace through a
drive mask, a checked multi-string drive list, drive type and two
eight-argument volume metadata calls. The returned synthetic serial
matches existing file/directory identity, the component bound matches
the actual UTF-16 limit and the flags describe read-only Unicode names.
Both volume-information calls validate all requested outputs before
publication and do not move file or directory cursors. Six
[regressions](../tests/test_vfs_volume.py) cover all 32 optional-output
combinations, every short string capacity, overlap pairs, exact memory
spans, aliasing, root/handle rejection, opt-in and an authored PE
using both eight-argument calls through four CPU-engine selections.
Kernel/services moves from 38% to 39% for the first volume discovery
and metadata group. Storage remains 4%: no new storage implementation
or host drive access. Weighted estimate moves from 44.90% to 45.05%.

### Programmable sample-position review

All seven explicit sample draw paths now accept independent ordered
patterns for two, four or eight samples. Each pattern is a snapshot
of distinct eighth-pixel positions, with a reset to the original
defaults per count. Geometry and interpolation use the selected
positions; masks and alpha-to-coverage retain plane order and
resolves retain their previous rules. Six
[regressions](../tests/test_gpu_sample_positions.py) compare 104
seeded patterns covering every point of the 8x8 grid for each sample
count with a separate determinant coverage oracle, plus 63 complete
colour/depth-stencil draws across all seven paths and exact rational
affine interpolation. Other cases verify alias snapshots, independent
patterns, reset, invalid and truncated tables, wrapped-ring retry
and a guest comparison of programmed and default resolves.
GPU rises from 50% to 51% for this first programmable sample
position state affecting all sample fragment routes; weighted
estimate moves from 45.05% to 45.30%. This remains synthetic, with
no hardware descriptor or commercial title execution.

### Widening integer multiply-accumulate review

Two public VOP3B widening MAD operations now combine a 32-bit
signed or unsigned product with a 64-bit vector accumulator and
retire the complete paired result plus a bit-64 lane mask.
The qword pair must fit in the bounded vector register file.
Both source words and scalar operands are read before publication;
inactive vector lanes, EXEC and SCC are preserved. The signed
mask is the high bit of the conceptual 65-bit result rather than
a signed-overflow comparison, consistent with the concatenation in
the [RDNA 2 ISA](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna2-shader-instruction-set-architecture.pdf)
and the explicit 65-bit pseudocode in the RDNA 4 ISA. LLVM 19
gfx1030 confirms both encodings and paired-register boundaries.
Six [regressions](../tests/test_rdna_mad64.py) contrast 3,088
triples per signed/unsigned operation against an independent
byte-signed integer decoding and quotient/remainder oracle for
all three outputs, including product/accumulator sign and
wrap boundaries. Other cases cover overlapping destination and
accumulator pairs, scalar/VDST aliases, sparse/zero EXEC, independent
mask registers, literal boundaries, rejected fields and guest
texture bands. GPU rises from 51% to 52% for first mixed-width
multiply-accumulate lane arithmetic; total weighted estimate
45.30% to 45.55%. No physical GPU execution or wave64 scheduling
is demonstrated.

### Output-clock source-rate automation review

A synthetic voice now independently ramps its integer source rate
across output-clock boundaries. The exact rounded rate determines
both resampling and rational cursor advancement per frame; the
envelope elapses during pause, delay or idle without consuming
PCM. A Euclidean floor sum integrates the same rates over capture
skips and a monotonic search locates exact completion boundaries
even inside finite loops and queued short buffers. Seven
[regressions](../tests/test_audio_rate_ramp.py) contrast 4,096
floor sums and 4,096 subintervals against direct sums, 2,048
numeric stereo frames in all three resampling modes against a
rational cursor, 48 finite-loop and queue histories against
single-frame stepping, plus maximum-duration and long jumps,
independent voices, retarget/reset and authored guest queries.
Audio rises from 27% to 28% for first timed source-rate control
and integrated consumption, changing weighted estimate from
45.55% to 45.58%. Still synthetic PCM, no codecs, hardware,
time-stretch or native audio API.

### Paired-word shift review

The bounded wave32 integer lane subset now implements the public
gfx1030 VOP3A logical left, logical right and arithmetic right
64-bit shifts. A dword count selects its low six bits; both data
words and the count are snapshotted before either result retires.
Complete VGPR pairs, inactive lanes, overlapping destinations and
unchanged EXEC/SCC/VCC are covered. Five
[regressions](../tests/test_rdna_shift64.py) contrast 5,696
inputs per operation (every count, every individual source bit
and seeded high count bits) against a bit-string slicing oracle,
plus scalar/literal count selectors, pair aliases, malformed
words and a guest texture extracted across the word boundary.
LLVM 19 verifies the gfx1030 encodings against the
[RDNA 2 ISA](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna2-shader-instruction-set-architecture.pdf).
GPU remains at 52%: these extend existing multi-dword lane
arithmetic within the same bounded single-wave model, without
a new shader stage or hardware scheduling. Total remains 45.58%.

### Headless startup and standard handle review

The environment opt-in now supplies the exact x64 startup record in
both A and W forms and three initially null process-wide standard
handle slots. Get/SetStdHandle and SetStdHandleEx use the same
ProcessParameters memory and optionally publish the previous value
only after validating both output spans. They never inherit host
handles or create a console. Six
[regressions](../tests/test_process_standard_handles.py) compare
1,024 seeded mutations with an independent three-slot ledger,
check exact startup bytes, output bounds, aliases, invalid selectors,
permissions and snapshot independence. An authored guest redirects
input to an explicit read-only virtual file, reads its bytes, closes it,
then clears the stale standard handle, with both startup queries
unchanged across all four execution selections.
Kernel/services rises from 39% to 40% for the first process-wide
standard handle model integrated with existing guest file operations;
weighted estimate moves from 45.58% to 45.73%. Still synthetic:
no physical console, pipes, process creation or inherited host state.

### Sampled non-triangle geometry review

The explicit sample renderer now covers indexed affine point lists,
line lists and cut-separated line strips. Each sample plane walks
the original inclusive major-axis segment at its own position,
clamps weights at the endpoints and chooses the nearest sample
on the minor grid. Points and coincident pairs retain their first
vertex; clipping, constant depth bias, front stencil and the shared
sample-fragment operations apply without culling or texture state.
Six [regressions](../tests/test_gpu_multisample_lines.py) compare
36 draws (168 complete colour and D32/S8 planes) against a separate
per-pixel rational membership, interpolation and fragment oracle,
plus signed-extreme endpoints, aliased inputs, repeated points,
exact spans and cut-only streams, partial ring submission and an
authored guest's programmed half-coverage resolve on all four
execution selections. GPU rises from 52% to 53% for first
non-triangle sample coverage with interpolated attributes; weighted
estimate 45.73% to 45.98%. Still a bounded synthetic line rule,
not hardware line rasterization or game compatibility.

### AVX immediate shift encoding review

All ten VEX immediate word/dword/qword/byte shift forms now
compile register indices and immediate values directly in the
Python JIT, using the same semantic helper as the interpreter.
The interpreter and direct native core reject memory forms
before data access; the native core also rejects reserved 73 /4
instead of performing a nonexistent VEX arithmetic qword shift.
Six [regressions](../tests/test_vex_immediate_shifts.py) contrast
every imm8 value for each form and both widths (5,120 input
groups, 10,240 shifted vectors per backend) with a signed/unsigned
integer division and multiplication oracle, and the same raw
encodings on real GNU x86-64 AVX2 hardware. Additional cases
cover short VEX prefixes, high and aliased registers, source
preservation, upper-half clearing, flags, invalid memory modes
and group extensions, and direct JIT execution without byte
decoder reentry. Native UBSan and the full suite are exercised.
CPU stays 37%, recompiler 98% and global estimate 45.98%:
these correct and predecode existing AVX semantics, rather than
adding a new ISA family or compiling the remaining VEX forms
in the emitted block engine.

### Unnamed file stream and compression metadata review

The read-only virtual file table exposes FileStreamInfo as one
unnamed data stream and FileCompressionInfo as an uncompressed
extent. Both are derived from the same immutable byte counts as
the standard information record, including metadata-only handles.
Directories have zero compression extent and no data stream.
Six [regressions](../tests/test_vfs_streams.py) compare 768
records across 32 byte lengths, flat and tree modes, both open
access modes and three capacities per record. They cover every
short capacity, exact writable spans and alignment, invalid and
closed handles, directory semantics, independent seek position
and an authored metadata-only PE guest across all four execution
selections. Kernel/services remains 40%, storage 4%, and the
weighted estimate 45.98%: these extend existing file metadata,
not stream creation, compression, physical storage or a new
filesystem facility.

### Textured non-triangle sample coverage review

The explicit sample renderer extends the indexed point and inclusive
line routes with the same perspective-correct texture coordinates and
optional vertex tint as its triangle path. Original clamped segment
weights are used independently at each programmed sample position;
depth remains affine, and points or coincident pairs retain their
first vertex. The texture layer and selected mip spans are checked
against both attachments before staging. Six
[regressions](../tests/test_gpu_multisample_textured_lines.py) compare
36 draws (168 complete colour and D32/S8 planes) against a rational
coverage, texture filtering, tint and fragment ledger, including
nearest, bilinear and fractional mip samples, negative coordinates,
clamp/repeat and layer selection. Additional checks include BC3 sRGB
and D32 comparison views with opposite signed-DWORD endpoints,
unused invalid homogeneous weights, feedback at both attachments,
exact spans and cut-only streams, aliased geometry, a wrapped ring
and an authored line resolve on all four execution selections.
GPU stays 53%, weighted estimate 45.98%: this combines the existing
non-triangle sample rule with the established texture fragment path,
without a new hardware stage or additional physical GPU support.

### Paired scalar register review

Both bounded RDNA 2 execution paths now share nineteen public
gfx1030 qword scalar forms: move, conditional move, complement,
conditional select, eight two-source logical operations, three
shifts, equality/inequality and two bit tests. Ordinary even
SGPR pairs retain low-word/high-word order; shift and bit-test
counts use the low six bits of a dword operand. Whole results
and SCC are computed before pair publication, without changing
EXEC or VCC. Six [regressions](../tests/test_rdna_scalar64.py)
contrast 418 input/condition combinations per logical/select
encoding and every shift count over nine qword boundary values,
along with seeded high count bits, literal and alias cases,
conditional moves, all bit positions, invalid pair/literal
encodings, empty EXEC and authored scalar/wave texture output
across all four guest execution selections. LLVM 19 decodes
all nineteen gfx1030 words consistently with sections 12.1,
12.3 and 12.4 of the
[RDNA 2 ISA](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna2-shader-instruction-set-architecture.pdf).
GPU rises from 53% to 54% for the first native-width uniform
SGPR-pair model shared by the standalone scalar and wave
dispatches; weighted estimate 45.98% to 46.23%. Still a bounded
synthetic wave, with no qword special-register operations,
memory descriptors, hardware scheduling or commercial software.

### Independent implicit-fiber local storage review

The dynamic-slot opt-in now supplies the four FLS services for
one implicit fiber per cooperative thread. FLS and TLS can have
the same numerical index without sharing any value or allocation;
a non-null callback is rejected rather than ignored. Values are
opaque, free/reuse resets all affected fibers, and the scheduler
discards the exiting fiber's values before signaling completion,
without releasing other threads' process indices. Six
[regressions](../tests/test_win32_fls.py) exercise a seeded
2,048-transition eight-thread allocation/value/error ledger,
full exhaustion and independent namespace reuse, actual halt
notification, an authored guest with both index spaces, and a
cooperative worker/reallocation guest across all four execution
selections. CLI preflight and execution remain explicit opt-ins.
Kernel/services rises 40% to 41% for the independent FLS namespace
and per-thread lifetime integrated into the guest scheduler;
weighted estimate 46.23% to 46.38%. No fiber creation, context
switching or callbacks are modeled.

### Uniform scalar memory review

The wave interpreter now accepts five public gfx1030 SMEM load
widths, using ordinary SGPR base/address pairs and unsigned
scalar offsets plus signed 21-bit instruction displacement.
Each address component is aligned down independently, and
undefined negative combined offsets, incomplete records, invalid
register groups and unsupported cache or descriptor fields are
rejected. Scalar loads read the explicit shader data window once
even with empty EXEC, publish the complete SGPR group together
and preserve SCC, EXEC and VCC. Mutable dispatch sees earlier
stores in its private snapshot. Six
[regressions](../tests/test_rdna_smem.py) contrast 100 address
cases per width (3,100 returned dwords) against an independent
dword-index ledger, including negative displacement and ignored
low bits, exact endpoints, address/destination aliases, malformed
words, no-window and operand-boundary rejection, mutable
read-after-write with late-failure rollback and an authored
uniform texture palette across all four guest execution selections.
LLVM 19 verifies the five encodings against sections 7.2 and 12.6
of the [RDNA 2 ISA](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna2-shader-instruction-set-architecture.pdf).
GPU rises from 54% to 55% for the first uniform scalar memory
addressing/SGPR load model independent of vector-lane global
access; weighted estimate 46.38% to 46.63%. The explicit data
window remains bounded, with no physical cache, resource
descriptor, scheduling or hardware address translation.

### Scalar bit reduction review

Seven more public gfx1030 SOP1 forms share the existing qword
scalar decoder in both dispatches: bit reversal, two population
counts and four directional bit searches. The latter six
write exactly one dword, including odd or aliased destinations.
Only population counts update SCC; absent search bits return
0xffffffff. LLVM 19 confirms all seven gfx1030 encodings; the
operations follow AMD's documented scalar bit semantics.
Six [regressions](../tests/test_rdna_scalar_bits64.py) contrast
every single-bit and complemented single-bit position, every
prefix population, seeded words, both incoming SCC values,
odd and aliased destinations, invalid pairs and special registers,
empty EXEC, and authored textures across the four guest
execution selections. GPU stays 55%, weighted estimate 46.63%:
these extend the established paired-SGPR model, without a new
execution stage or additional hardware compatibility.

### Scalar-base global addressing review

All eight existing public gfx1030 GLOBAL_LOAD and six GLOBAL_STORE
encodings now accept ordinary even SGPR base pairs in addition to
SADDR=off. The base is a full 64-bit unsigned value, the single
VADDR register is a per-lane unsigned 32-bit offset (v31 is legal),
and the instruction contributes a signed 12-bit displacement.
Alignment and bounds are checked on the mathematical sum, without
wrapping back into the explicit window. Both address modes share
the existing staged read/write paths, including destination aliases,
inactive lanes, overlapping-store rejection and late-failure rollback.
At this stage atomics retained SADDR=off. LLVM 19 confirms all fourteen scalar-base
encodings and ordinary high register operands; AMD's RDNA 1.0 and RDNA3
format descriptions and the gfx10 operand reference agree on the
unsigned vector offset. Six [regressions](../tests/test_rdna_global_scalar_base.py)
contrast 512 masked load batches and 384 store batches against a
byte ledger, including both signed narrow loads, exact span ends,
every width, high and aliased destinations, signed displacement,
non-wrapping address sums, invalid encodings, empty EXEC, collision
and rollback, mask preservation and a guest-generated palette row
on all four guest execution selections.
GPU rises from 55% to 56% for the independent uniform-base/per-lane
addressing mode integrated into reads and writes; weighted estimate
46.63% to 46.88%. There is no physical memory translation, hardware
coherency or additional commercial software support.

### Fixed local-memory review

Eight Local* imports now provide a distinct bounded fixed-object
ownership model through the existing memory opt-in. The guest pointer
is its handle; LocalSize reports the logical extent, with a one-byte
minimum. Growth in current backing retains the address; exceeding its
capacity requires permission to move, leaves the original intact on
failure and zeroes newly exposed bytes. The fixed handle/lock/flags
queries and unlock error follow the fixed-object contract rather than
inventing movable handles. LocalFree follows its null-on-success and
handle-on-failure convention, and no Local* operation can release a
foreign process heap or virtual reservation mapping. Seven
[regressions](../tests/test_local_memory.py) exercise a seeded
1,024-transition allocation ledger against an independent first-fit
model, lock/flag/error behavior, quota failures, stale mappings,
cross-family ownership, independent processes, opt-in and an
authored Win64 guest exercising all eight imports and GetLastError
across the four execution selections.
Kernel/services rises 41% to 42% for this first distinct local-memory
object lifecycle and ABI; weighted estimate 46.88% to 47.03%.
No movable objects, host allocator or native Windows compatibility
is demonstrated.

### Scalar-base global atomic review

All thirteen integer global atomic operations in both dword and qword
widths now accept the same ordinary SGPR base pairs and unsigned
per-lane VGPR offsets as the global loads and stores. The full address
sum includes the signed immediate and never wraps into the bounded
window. Full-word alignment and every active span are checked before
any update; contention, GLC returns, inactive lanes, register aliases
and private-window rollback retain their existing semantics. The
returning and nonreturning variants (52 encodings) were checked with
LLVM 19 targeting gfx1030 against the public RDNA 2 address format.
Six [regressions](../tests/test_rdna_global_atomic_scalar_base.py)
compare 1,664 masked operation batches with an independent integer and
byte ledger, including contention, exact endpoints, high offsets,
invalid groups, empty EXEC, address/destination aliases and a guest
palette through all four execution selections.
GPU stays at 56% and the weighted estimate at 47.03%: this completes
an existing address mode across an existing atomic stage, not a new
memory or scheduling stage. No physical arbitration, translation,
cross-wave coherence or commercial game execution is implied.

### Thread description ownership review

Two opt-in thread-description imports connect the synthetic thread
records to the fixed local-memory arena. SetThreadDescription snapshots
a bounded NUL-terminated WCHAR sequence; GetThreadDescription returns a
fresh LocalFree-owned copy through a checked pointer slot. Empty,
suspended and terminated-but-open thread records remain independently
queryable; closed handles, invalid buffers and allocation exhaustion
return HRESULT failures without publishing changes or altering last error.
Seven [regressions](../tests/test_thread_description.py) exercise a
1,024-transition independent eight-thread ledger, arbitrary nonzero
WCHAR units, exact string limits, copy mutation/free, thread lifecycle,
foreign processes, allocation exhaustion, pointer boundaries and the
authored Win64 import/LocalFree path on all four execution selections.
Kernel/services remains 42% and the weighted estimate 47.03%:
these imports connect existing thread metadata and allocation mechanisms
rather than adding another lifecycle or scheduling stage.

### Stored-depth bounds review

A new opt-in command installs an inclusive unsigned D32 interval for
the depth already stored in the destination pixel or sample. It is
independent of the incoming depth comparison, bias and writes. The
single gate shared by ordinary and explicit per-sample depth-bearing
fragment paths discards out-of-range fragments before any stencil
failure/pass, depth or colour effects; depthless operations are unchanged.
Eight [regressions](../tests/test_gpu_depth_bounds.py) contrast 81 full
sample batches (378 paired colour/depth planes) across all nine sample
draw routes against an independently applied stored-depth gate,
including exact bounds, both stencil faces and outcomes, alpha rejection,
successive instances with and without depth writes, attachment switches,
malformed spans, split rings and a guest drawing two independently
verified regions across all four execution selections.
GPU rises from 56% to 57% for the independent stored-depth fragment
test integrated into the ordinary and multisampled pipeline, taking the
weighted estimate from 47.03% to 47.28%. No actual driver, hardware
register or commercial title execution is established.

### Raw scalar buffer resource review

Five public gfx1030 S_BUFFER_LOAD widths use four consecutive,
four-aligned ordinary SGPRs to describe a raw byte resource inside
the explicit data window. The checked subset uses a 48-bit base,
zero stride/swizzle, a declared byte extent, unsigned 20-bit immediate
and optional unsigned scalar offset. Every component must be aligned;
the full resource and complete requested group must fit without
integer wrapping. Other descriptor fields are unused by these scalar
reads as specified in RDNA 2 ISA sections 7.1/7.2 and Table 37.
Structured/swizzled resources and hardware OOB return semantics remain
outside the model. LLVM 19 confirms all five encodings with both
NULL and ordinary SGPR offset selectors. Six
[regressions](../tests/test_rdna_smem_buffer.py) contrast 505 resource
cases (3,131 returned dwords), descriptor/offset aliases, empty EXEC,
exact byte extents, unsupported fields, no-window rejection, private
snapshot visibility and rollback, and a guest-generated palette on
all four execution selections.
GPU rises from 57% to 58% for the first shader-visible independently
bounded resource descriptor (not just a global address), taking the
weighted estimate from 47.28% to 47.53%. No native GPU scheduling,
driver or commercial program compatibility is demonstrated.

### Raw vector buffer resource review

Four public gfx1030 untyped MUBUF dword read widths consume an explicit
four-SGPR V# descriptor, zero stride/swizzle, byte extent and canonical
RDNA raw flags (0x31014000). The unsigned scalar and instruction
offsets can be combined with independent active-lane VGPR offsets
using OFFEN, or broadcast with no vector offset. Both the entire
resource and every complete active dword group must be within the
explicit window/resource; this aligned subset rejects OOB requests,
rather than treating malformed resources as hardware zero-fill.
LLVM 19 verifies all four widths with OFFEN and off, inline zero and
ordinary SGPR offsets. Six [regressions](../tests/test_rdna_mubuf.py)
contrast 400 masked batches (32,000 lane/word positions), exact byte
extents, address/destination aliases, independently checked flag and
mask preservation, unsupported modes, late active-lane failure,
earlier writes in mutable snapshots and rollback, and a guest
drawing a lane-dependent palette in all four execution selections.

GPU rises from 58% to 59% for the first independently bounded
descriptor-backed per-lane vector memory reads, taking the weighted
estimate from 47.53% to 47.78%. Native hardware OOB semantics, full
memory scheduling and driver or commercial title execution are absent.

### Raw vector buffer store review

Four public gfx1030 untyped MUBUF dword store widths use the same
canonical descriptor, byte extent and unsigned scalar, instruction
and optional per-lane vector offset as the reads, restricted to the
explicit mutable window. Every active complete record must fit before
the first write, and conflicting ordinary writes (including partly
overlapping records) are rejected. Adjacent spans and address/data
aliases are legal. Source registers and all masks/flags remain intact.
LLVM 19 verifies the four widths with OFFEN and off, inline zero and
ordinary SGPR offsets. Six [regressions](../tests/test_rdna_mubuf_store.py)
contrast 400 masked batches against an independent byte ledger,
and exercise exact extents, unsupported modes, late failures after
earlier stores, SMEM-loaded descriptors, immediate MUBUF readback,
and a guest palette written into the texture window across all four
execution selections. The shared read regressions remain intact.

GPU rises from 59% to 60% for the first independently bounded
descriptor-backed vector write path and round-trip data flow from
SMEM descriptor fetch to MUBUF stores and loads, taking the weighted
estimate from 47.78% to 48.03%. This is a synchronous checked model,
not native OOB handling, resource scheduling, drivers or commercial
game execution.

### Dynamic blend constant review

A new independent RGBA8 blend constant is retained across equation
and attachment transitions. Four new factor selectors choose the
current constant component or constant alpha and their inverse for
either input of the existing RGB/alpha equations. The shared fragment
path retains its signed single-rounding/clamping arithmetic,
unscaled MIN/MAX, alpha/depth/stencil order and channel mask, and
applies factors separately to each explicit sample destination.
Six [regressions](../tests/test_gpu_blend_constant.py) contrast 2,400
constant/factor combinations in both ordinary paths with a rational
oracle, 81 full multisample batches across all nine sample routes
(378 paired planes), invalid state, mode and attachment changes,
filter/discard ordering, wrapped ring and a guest varying the constant
without changing the equation across all four execution selections.

GPU remains 60% and the weighted estimate 48.03%: this extends the
operands of an already represented blend stage rather than establishing
a separate output stage, hardware attachment model or title compatibility.

### sRGB output transfer review

The shared shaded fragment merger has an independent checked sRGB
output mode. Stored destination RGB decodes to linear bytes before
the existing fixed/custom equations, then the resulting RGB encodes
with an exact integer forward sRGB table. The source is already
linear RGBA8, alpha remains linear, COPY need not read the previous
destination, and the final channel mask preserves original encoded
bytes. Each explicit sample uses its own destination. This quantized
synthetic model leaves raw draws, clears, copies and byte resolves
unchanged, and rejects sRGB with bitwise logic operations in either
selection order. Six [regressions](../tests/test_gpu_srgb_output.py)
contrast every linear byte against a high-precision decimal curve,
2,560 blend batches in both ordinary paths including repeated
readback, 81 multisample batches (378 paired planes), sRGB texture
sampling/filter/alpha ordering, invalid state and raw operations,
wrapped ring retry and a guest changing transfer mode across all
four execution selections.

GPU rises from 60% to 61% for the independent destination colour
transfer stage integrated into ordinary and explicit per-sample
blending, taking the weighted estimate from 48.03% to 48.28%.
There is no native render-target descriptor, floating-point
attachment precision, gamma-aware resolve or commercial title run.

### Explicit sRGB resolve review

The separate colour resolve opcode interprets explicit RGBA8 sample
planes as sRGB and averages their decoded RGB on a linear UNORM16
grid, rounding half up on decode and mean, then encoding to the nearest
sRGB byte. Alpha remains an ordinary byte mean. The full-span and
overlap checks are shared with the existing raw-byte resolve; no draw
state or physical attachment format is inferred. All 256 uniform
encoded byte values round-trip, including the dark range. Six
[regressions](../tests/test_gpu_srgb_resolve.py) compare all 65,536
ordered two-sample byte pairs and all 65,536 forward UNORM16 values
against independent high-precision decimal transfer thresholds,
51 rectangles across two/four/eight samples, overlapping surfaces,
full-span failures, wrapped ring retry and a guest demonstrating
encoded RGB 188 versus raw-byte 128 across four execution selections.

GPU remains 61% and the weighted estimate 48.28%: this combines the
already represented colour transfer and explicit resolve stages with
a higher precision intermediate, rather than adding an independent
hardware pipeline, attachment descriptor or title compatibility.

### Narrow raw vector buffer transfer review

Six additional public gfx1030 MUBUF forms extend the checked raw
resource path: unsigned/signed byte and short loads and truncating
byte and short stores. The complete advertised resource must still
fit the explicit window. The base, immediate, scalar offset and
active lane offset follow each element's natural alignment in this
subset; a narrow operation needs no surrounding dword. Reads extend
to a whole VGPR, stores preserve neighboring bytes, and all existing
mask, alias, flag, disjoint-write, private snapshot and failure
semantics remain in force. Half-VGPR D16 encodings, structured or
formatted buffers and native hardware OOB policy remain absent.

Six [regressions](../tests/test_rdna_mubuf_narrow.py) contrast all 256
byte and 65,536 halfword patterns in both extension modes, 768 seeded
masked read/write batches against independent byte ledgers, exact
resource ends and component alignment, store-to-load visibility,
flag and inactive-lane preservation, whole-wave rollback, unsupported
encodings and an authored guest assembling a visible RGBA palette
from narrow stores across four execution selections. LLVM gfx1030
disassembly confirms the six opcode fields in both address modes.

GPU remains 61% and the weighted estimate 48.28%: these add element
widths to an already represented raw resource access stage, not a
new hardware memory stage, descriptor heap or commercial title run.

### Shared virtual file handles review

The read-only virtual file service has its first same-process object
duplication path. The seven-argument Win64 call accepts only the
synthetic current-process pseudo handle at both ends, unchanged
access, noninheritable duplicates and a checked eight-byte output.
New handles retain the original open file/directory object, including
shared byte position or directory continuation and restart state.
Closures remove a numeric reference independently. Mapping aliases
retain the original immutable extent and existing view lifetimes.
The bounded tables count aliases alongside ordinary handles. Search
and view identifiers, stale handles, access conversion, inheritance,
close-source flags and other object families are outside this subset;
no host handles or cross-process facilities exist.

Six [regressions](../tests/test_vfs_duplicate.py) compare 2,048 seeded
open/duplicate/read/seek/close transitions in flat and tree modes with
an independent object-identity ledger, shared directory batches,
metadata access, mapping lifetimes, quota/reuse and exact output
boundaries. An authored guest tests all seven stack/register arguments,
an invalid inheritance request, shared sequential reads and closing
both aliases through all four execution selections.

Kernel/services rises from 42% to 43% for the separate shared-open-object
handle lifecycle (rather than only independently opened single-owner
handles), taking the weighted estimate from 48.28% to 48.43%. This is a
bounded guest-only file/mapping facility, not general Windows handle
inheritance, native object security or commercial-title compatibility.

### Viewport depth range review

The new checked depth-range state transforms the exact incoming D32
interpolant before rounding and bias, rather than rounding vertices
or changing the stored-depth bounds gate. The default retains every
legacy depth result; arbitrary ordered endpoints and a flat range
are supported. The slope component uses the exact transformed depth
gradient, the constant remains in final D32 units and final saturation
is to the full D32 range. All ordinary depth-tested and eight
depth-bearing explicit sample routes use the common transform;
coverage-only draws, clears, stored depths and depth-texture/resolve
operations are independent.

Six [regressions](../tests/test_gpu_depth_range.py) cover 2,048
rational ratio witnesses including double-rounding differences, 72
ordinary triangle draws with varied order/range/bias, 81 multisample
batches across all nine routes, point and line interpolation,
independent bounds/stencil/depth-write state, wrapped retry and an
authored guest changing then resetting the range across all four
execution selections.

GPU rises from 61% to 62% for the independent incoming viewport
depth mapping stage with coherent transformed slope bias, taking
the weighted estimate from 48.43% to 48.68%. This is still a bounded
screen-space synthetic rasterizer, without a clip-space pipeline,
native attachment descriptors or commercial title runs.

### Color-correct mip generation review

Command 82 extends the explicit packed RGBA8 mip builder with the
same deterministic UNORM16 sRGB transfer used by command 80. The
area integration includes odd edge texels and fractional boundaries;
RGB is averaged in quantized linear light, with each new level encoded
before the next reduction. Alpha remains an independent byte average.
The raw builder is unchanged, and both commands preserve binding state,
level zero and bytes outside the checked lower-level span.

[Regressions](../tests/test_gpu_srgb_mips.py) compare full and partial
chains of every width and height from 1 through 9 with a rational
rectangle-integration oracle and independent decimal transfer thresholds,
exercise all 256 constant RGB codes with varying alpha, compare byte and
sRGB black/white reduction, and check one-write publication, exact spans,
the maximum chain, failed and wrapped packets and a self-authored PE
which samples the generated levels under all four backend selections.

GPU remains 62%: this combines the existing area reduction and colour
transfer stages rather than adding an independent pipeline stage.
The weighted estimate remains 48.68%; physical texture descriptors,
hardware execution and commercial-title compatibility are not established.

### Independent triangle fill-mode review

Command 83 adds the first independently selectable filled/wireframe
triangle stage. The synthetic sampled edge walk shares the existing
multisample line geometry, but preserves the triangle's original
face, culling, slope bias, affine depth, and perspective attributes.
Canonical positive-winding edge order and first-edge sample ownership
avoid repeated stencil, depth or blend effects at rounded corners.
Every triangle path uses the same mode; explicit point/line primitives,
rectangles and transfers retain their previous behavior.

[Regressions](../tests/test_gpu_fill_mode.py) compare 36 raw/Gouraud
draws (including all permutations, signed endpoint extremes and
degenerates), 18 ordinary depth draws plus their cull checks, 63
multisample triangle batches covering seven routes and 294 colour
and depth/stencil planes with programmed patterns, and perspective
texture edges against a rational per-pixel membership and attribute
oracle. Invalid and wrapped packets, explicit lines, and a guest
switching filled and outline triangles are exercised through all four
execution paths; previous point/line tests remain unchanged.

GPU moves from 62% to 63% for the first independent rasterizer fill
selection, increasing the weighted estimate from 48.68% to 48.93%.
It remains a synthetic integer screen-space rule, not evidence of
physical rasterizer coverage, clip-space processing or game compatibility.

### Process-local named wait-object review

The four existing wide creation routines now accept checked exact
UTF-16 names in a bounded shared namespace for events, mutexes,
semaphores and timers; four matching open routines return distinct
handles to the same live object. Creation races in the cooperative
model resolve to the original object and error 183 regardless of
new creation parameters. Close removes a name only with its last
handle; multiple waits reject duplicate object identity even when
the numeric handles differ. No host object or cross-process namespace
is exposed. Only full modeled access with no inheritance is accepted.

[Regressions](../tests/test_named_wait_objects.py) contrast 2,048
seeded create/open/close transitions against a distinct name/handle
ledger, covering case-sensitive raw code units, wrong-kind collisions,
shared event consumption, recursive mutex release and abandonment,
semaphore permits, periodic timer state, registered waits, duplicate
aliases, exact readable names, access flags and handle exhaustion.
An authored PE creates, reopens, signals, waits and closes independently
through all four execution paths. Existing synchronization tests
remain green.

Kernel moves from 43% to 44% for the first explicit object-name lookup
and lifetime namespace, distinct from numeric handle operations.
The weighted estimate moves from 48.93% to 49.08%; native object-manager
semantics, security descriptors, cross-process access and commercial
titles remain out of scope of this evidence.

### Memory-sourced indexed draw arguments review

Commands 84 and 85 add the first independently fetched draw arguments:
a checked 20-byte VRAM record supplies counts, first index, signed
base and first instance to the existing six ordinary and three
multisample indexed layouts. The argument snapshot can be written by
a preceding authored shader, and can alias the destination. Checked
nonwrapping offsets, draw budgets and the existing direct validations
remain in force; empty batches do not access geometry. The per-batch
base override never changes the persistent binding.

[Regressions](../tests/test_gpu_indirect.py) contrast 120 ordinary
batches and 108 explicit-sample batches across index widths, topologies,
both signs of base, skipped invalid records and distinct selected
texture layers against independently compacted direct batches.
They also cover programmed sample positions, zero counts, exact
argument spans, overflow and bad modes, an aliased argument record,
wrapped retry, and an authored scalar shader producing a nonzero
index count and then zero in a PE exercising both packets through
all four backend selections.

GPU moves from 63% to 64% for the independent memory-sourced draw
parameter stage, raising the weighted estimate from 49.08% to 49.33%.
The dispatch remains synchronous synthetic command processing; native
indirect-buffer descriptors, real scheduling and game compatibility
are not established.

### Bounded independent wave grid review

Commands 86 and 87 establish the first explicit group-dispatch grid:
up to 64 isolated one-wave groups, with an authored entry ABI for
three group coordinates, three dimensions and flat group index.
Decode and validate the program once, then run each group with a
fresh lane/register/LDS/mask state and its own original instruction
budget. The optional checked read-only window is the same snapshot
for every group, and output is one staged group-major, lane-major
span; a late failure does not publish any earlier result.

[Regressions](../tests/test_rdna_grid.py) independently invert flattened
group indices across all valid dimensions from 1 through 8 plus
three 64-group axes, compare all seven entry registers and lane IDs,
exercise independent LDS/register/condition state, contrast read-only
group-addressed data and late address/budget failures, and distinguish
valid exact output spans from malformed and wrapped packets. An authored
guest builds a two-row texture from a grid and separately checks the
bufferless output through the four backend selections. The old
single-wave dispatch still starts with zero SGPRs.

GPU moves from 64% to 65% for the independent compute group invocation
stage, increasing the weighted estimate from 49.33% to 49.58%.
The result is bounded sequential synthetic execution, not hardware
workgroup scheduling, native register assignment, cross-wave
synchronization or commercial-title compatibility.

### Sequential mutable compute grid review

Command 88 adds the first group-visible mutable global window:
the entire dispatch stages one private byte snapshot, runs independent
groups in x-fastest order, and publishes only the completed window.
Group-local registers, LDS, masks and instruction budgets are unchanged;
the existing checked global stores and atomics now affect subsequent
groups through that shared snapshot. Unlike the read-only grid, this
dispatch has no separate v0 output, keeping publication a single write.

[Regressions](../tests/test_rdna_grid_mutable.py) contrast ordered
per-group data against a separate integer ledger, check isolated LDS
and registers and contended atomics across up to 64 groups, and verify
late bounds and budget rollback after earlier successful writes.
Exact/short/read-only/write-only window mappings, malformed and wrapped
packets, and an authored two-row texture exercise the complete path
through all four backend selections.

GPU moves from 65% to 66% for the independent shared global-memory
stage between compute groups, raising the weighted estimate from
49.58% to 49.83% (49.8% displayed). This is only explicit sequential
visibility, not physical GPU concurrency, cache coherency, memory
ordering, native workgroup barriers or commercial-title compatibility.

### Memory-sourced compute dispatch review

Commands 89–91 add the first GPU-produced compute dispatch dimensions:
one aligned, checked three-DWORD argument record is fetched at execution
time for the bufferless, read-only and mutable grid routes. Nonempty
dispatches retain the original independent group and complete-window
bounds and staging. A zero dimension skips all program/data accesses
and output writes after a structural packet check; it does not change
the positive-only direct grid commands. The record may overlap a result
or a mutable window because the dispatch shape is snapshotted before
execution, and a failed ring command fetches it again when retried.

[Regressions](../tests/test_rdna_grid_indirect.py) contrast all three
routes over bounded 3D shapes against independent group-major byte
ledgers, cover exact and malformed records, aliasing, zero-dimension
permission behavior and late failure with a corrected ring retry.
An authored guest uses a first shader to generate a 12-byte argument
record, launches a mutable grid and a read-only grid from the generated
counts to build a two-row texture, then clears one dimension in another
shader and confirms the following dispatch makes no writes. All four
backend selections run this command chain without CPU readback.

GPU moves from 66% to 67% for the independent GPU-driven compute
dispatch stage, increasing the exact weighted estimate from 49.83%
to 50.08% (50.1% displayed). This marks a planning milestone in the
fixed weighted ledger, not 50% game compatibility. The existing
uncertainty and missing hardware/OS/content/boot/security layers
remain; no commercial title runs.

### Ordinary wait-object duplication review

The existing checked same-process DuplicateHandle ABI now routes to
either the explicit virtual file table or the opt-in cooperative wait
table. Event, mutex, semaphore and timer aliases retain the same
underlying object, including registered waits, original named identity
and final-close lifetime. Thread completions remain unsupported.
All seven original argument, writable-output, same-access and
noninheritance checks are shared rather than duplicated between
service families. A live ordinary object is never retried in an
unrelated table if its quota or source check fails.

[Regressions](../tests/test_sync_duplicate.py) compare 2,048 seeded
handle transitions against a distinct reference ledger, check shared
signals, mutex abandonment, semaphore permits, timer phase and named
lifetime, and reject duplicate-object multiple waits, malformed outputs,
thread handles and exhausted quotas. Authored PE fixtures verify all
seven ABI arguments with sync alone and both sync and VFS enabled
through all four backend selections, including the original file
cursor behavior with both tables present.

Kernel stays at 44%: this connects two already counted object-alias
stages, not a new scheduling or security model. The exact weighted
estimate remains 50.08%.

### Uniform-count VEX packed shift review

All eight VEX uniform register/m128-count packed shifts now have
interpreter, Python JIT and direct native semantics at both vector
widths. ModRM.reg names the destination, VEX.vvvv the data register
and the entire low unsigned qword of the XMM/m128 operand is the
shared saturating count. Even 256-bit shifts read only 16 count
bytes, not 32, and ignore the high count words. The existing
integer lane helper handles oversized counts and all source aliases.
The Python JIT captures the operand and count-read width at decode
time; the emitted block engine still falls back for VEX forms.

[Regressions](../tests/test_vex_count_shift.py) compare 4,320
input/width/operation groups and 17,280 shifted vectors per backend
with an independent integer division/multiplication oracle, including
counts with set high bits, both operand widths and aliases. The real
GNU/AVX2 oracle compares 8,640 register and memory results. Exact
unaligned m128 spans, RIP/SIB addresses, short reads, preserved flags
and the Python JIT's lack of byte-decoder re-entry are also checked.

CPU remains 37% and recompiler 98%: this completes additional
encodings in an already counted integer-shift family, not a new
architectural stage. Weighted estimate remains 50.08%.

### AVX2 per-element variable shift review

All five legal VEX.66.0F38 variable shifts now have decoded Python
JIT operands as well as interpreter and direct native execution.
The interpreter shares the semantic helper with the JIT. The direct
native path previously accepted the reserved W=1 arithmetic shift
as a qword operation; it now rejects it before reading memory, in
agreement with the interpreter and the public Intel encoding table.
Each complete unsigned element in the count vector controls only
its corresponding data element, and the full count vector must be
readable at the selected width. Emitted VEX blocks still fall back.

Seven [regressions](../tests/test_vex_variable_shifts.py) cover 2,560
input/width/operation groups and 10,240 shifted vectors per backend
with independent division/multiplication, and 5,120 register and
memory outputs checked against GNU x86-64 AVX2 execution. They
include varying upper-half counts, whole-width and all-ones counts,
aliased sources, exact unaligned RIP/SIB spans, short memory faults,
reserved W=1 forms, and JIT execution without byte-decoder re-entry.

CPU remains 37% and recompiler 98%: this corrects a reserved
encoding and compiles five already represented arithmetic operations,
not a new register allocator or architectural stage. The weighted
estimate remains 50.08%.

### Multi-wave workgroup review

The three direct workgroup packet variants (92–94) introduce up to
32 sequential wave32 invocations in each group, with at most 64
waves in the entire dispatch. The original grid coordinates and
flat ID stay intact; explicit wave ordinal, wave count and local
invocation base are supplied to each fresh register file. A single
zeroed LDS allocation survives all waves within the group and is
discarded before the next group. Read-only and bufferless final
v0 outputs are ordered by group, wave and lane; the mutable variant
keeps one global allocation private until all groups succeed.
All three retain checked spans, full-output rollback and bounded
per-wave execution. Real asynchronous execution, barriers and
hardware workgroup scheduling are not implemented.

Seven [regressions](../tests/test_rdna_workgroups.py) independently
enumerate group/wave coordinates and local indices, compare local
and global memory ledgers at both small and maximum shapes, verify
shared contended LDS atomics, fresh registers and masks, short and
read-only/write-only spans, rollback after a late wave access or
budget failure, wrapped packet retry and all three commands in a
self-authored PE rendering two rows through all four CPU backends.

GPU moves from 67% to 68% for the first group-local memory lifetime
spanning independently initialized waves. This is a new bounded
synthetic compute stage, not a hardware barrier or scheduler.
The exact weighted total increases from 50.08% to 50.33%.

### Cooperative workgroup barrier review

The three direct workgroup packets now accept the public gfx1030
S_BARRIER encoding BF8A0000, independently checked with LLVM 19.
Within each group, waves advance to a barrier or termination in
ordinal order, keeping their own complete registers, masks, next PC
and remaining instruction budget. All live waves, including those
with empty EXEC, must reach the same decoded barrier; early-terminated
waves do not participate. Distinct visits to the same PC may form
successive phases. Mismatched barriers, memory faults and exhausted
budgets abort without publishing the staged output or mutable window.
The earlier isolated dispatches still reject barriers. Without a
barrier, workgroup execution remains serial to completion.

Seven [regressions](../tests/test_rdna_barrier.py) verify cross-wave
LDS permutations and three-phase exchanges across bounded grid shapes,
read-only palettes, retained masks/flags and an empty-EXEC participant,
early exit before and after a barrier, phase-by-phase mutable global
ledgers, mismatched barriers after earlier groups have stored, exact
256-instruction lifetime limits and a wrapped retry. An authored PE
renders a two-row palette reversed across both waves in all four CPU
backends.

GPU moves from 68% to 69% for the first cooperative synchronization
stage spanning live waves. This remains a deterministic synchronous
subset; hardware scheduling, asynchronous memory ordering and native
driver barriers are absent. The exact weighted total increases from
50.33% to 50.58%.

### Indirect multi-wave dispatch review

The three indirect workgroup packets (95–97) snapshot the existing
12-byte x/y/z argument record and use a separately checked fixed
wave count from the packet. Zero group counts suppress execution
after fixed fields and the entire argument record have been checked.
Positive counts use the same direct workgroup paths, including
their 64-total-wave bound, group-local LDS, cooperative barriers,
immutable or mutable global windows and whole-dispatch rollback.
The argument may alias data or output because its dimensions have
already been captured; failed ring packets read the record again
when retried. Existing isolated grid ABI and packets remain unchanged.

Six [regressions](../tests/test_rdna_workgroups_indirect.py) contrast
all three indirect paths with independent group/wave and phase
ledgers, argument aliases, zero suppression with no code/data mapping,
exact record access, maximum total-wave shapes, and late failure
with corrected wrapped retry. An authored PE first generates its
count record, then launches two cooperative waves to update and
reverse a texture, clears the record and suppresses a subsequent
dispatch, through all four CPU backends without guest CPU readback.

GPU remains 69%: the contribution connects the already counted
indirect-dispatch and cooperative workgroup stages, not a new
native driver or scheduling layer. The exact weighted total remains
50.58%.

### Combined signal and wait review

The nonalertable SignalObjectAndWait service now validates both live
virtual handles before signaling an event, releasing one owned mutex
recursion level or posting one semaphore permit. A per-thread argument
tuple retains the completed signal across blocked service re-entry;
only the target wait is retried, with its original deadline. Success,
timeout, invalid retry and thread termination remove that tuple.
The target can be any supported wait object (including an alias);
a closed source after the initial release does not cause a second
signal, and an invalid target fails through the existing wait path.
No native atomicity or APCs are claimed.

Eight [regressions](../tests/test_signal_and_wait.py) compare 2,048
poll transitions against an independent event/mutex/semaphore ledger,
check one-shot releases through consumed wakeups, finite expiry,
invalid arguments, timer/thread/abandoned targets, mismatched retries
and termination, and exercise an authored PE where a worker consumes
the sole semaphore permit and signals the main thread. All four CPU
backends preserve the expected waits and last errors.

Kernel remains 44%: the service composes already represented wait
and signal operations rather than adding a new scheduler, object class
or host sync model. The exact weighted estimate stays 50.58%.

### Nonalertable extended waits review

WaitForSingleObjectEx and WaitForMultipleObjectsEx reuse the existing
object acquisition and cooperative deadline paths. Both accept only
a false low-DWORD alertable flag; a true flag fails with error 87 before
any acquisition and clears pending wait state. The multiple-object
service takes its fifth argument from the Win64 stack. Existing limits,
alias validation, return indices, abandonment and last-error conventions
remain unchanged. This is not APC or native asynchronous I/O support.

Six [regressions](../tests/test_wait_ex.py) compare 2,048 seeded
polls with an independent event/semaphore ledger, exercise exact handle
array spans and alias rejection, finite wait-all deadlines across
consumed wakeups, unsupported alertable retries, timer/thread/abandoned
objects and an authored PE with a worker, both Ex imports and distinct
high/low stack flag values through all four CPU backends.

Kernel remains 44%: these entry points reuse the already counted
cooperative wait model. The exact weighted estimate remains 50.58%.

### Scalar unary and whole-quad masks review

Ten public gfx1030 dword SOP1 forms complete the ordinary-register
conditional move, negation, reversal and bit count/search counterparts
of the qword subset. WQM also expands independent four-bit groups at
both widths. The shared arithmetic keeps reductions single-word,
snapshots aliased inputs, observes SCC for conditional moves and
sets or preserves it according to the instruction. Wave scalar
execution continues even when EXEC is empty; none of these operations
writes the special mask registers. Qword operands remain restricted to
ordinary even SGPR pairs.

Six [regressions](../tests/test_rdna_scalar_unary.py) compare 12,960
dword operation/condition combinations with a bit-string oracle in
both dispatches, every nibble position and seeded masks at both
widths, inline/literal sources, aliased and high registers, empty
EXEC and VCC observations, rejected register and literal boundaries,
and a synthetic texture generated by an authored PE on all four
CPU backends. LLVM 19 independently decoded all eleven gfx1030 forms;
semantics follow [RDNA 2 ISA §12.3](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content#page=119).
This is an instruction subset, not execution on native graphics hardware.

GPU remains 69%: these forms extend the existing scalar bit
and mask stage. The exact weighted estimate stays 50.58%.

### First authored vertex projection review

PROJECT_VERTICES adds a separate synthetic vertex preparation stage.
Signed fixed-point X/Y and positive W (implicit one for solid and
affine records) produce exact rational viewport coordinates with
Y reversed and one ties-up integer rounding. The explicit viewport
is independent of draw clipping and depth range. All four existing
vertex layouts are preserved, including normalized D32, UV, W and
colour. Full input snapshots allow overlapping streams; zero W,
invalid spans or late position overflow prevent any publication.

Six [regressions](../tests/test_gpu_projection.py) compare 8,192
projected vertices with independent Fraction coordinates, including
signed half ties and extremes, and test 4,096-vertex overlapping
streams for every layout. Forty-eight paired ordinary draws and
their sampled counterparts where applicable compare the complete
outputs to separately projected reference records. Exact memory
permissions, failed wrapped retry and an authored PE projecting
solid and tinted perspective vertices before drawing are checked
through all four CPU backends.

GPU rises from 69% to 70% for the first explicit XY/W vertex
preparation stage. This is a fixed-point screen mapping, not
general homogeneous clipping or a hardware vertex shader. The
weighted total rises from 50.58% to 50.83%.

### Frozen process and thread inventory review

CreateToolhelp32Snapshot now captures the one virtual process and/or
its live cooperative thread identifiers, including blocked, suspended
and closed-handle workers but excluding terminated threads. Snapshot
records are independent of later lifecycle changes. Thread32First/Next
and ANSI/W Process32First/Next validate exact Win64 output records
and advance only on successful publication; process and thread cursors
are independent. A bounded nonrecycled snapshot namespace shares
CloseHandle routing without becoming a waitable or duplicable object.
There is no host enumeration or extra process, and the reported base
priority is descriptive.

Eight [regressions](../tests/test_toolhelp.py) compare 2,048 seeded
cursor transitions to an independent inventory ledger, check frozen
membership, process independence, layout, exact spans, failed restart,
invalid flags and handles, quota and lifetime. An authored PE captures
before and after creating a worker, enumerates both categories, closes
and rechecks the stale handle, through all four CPU backends with and
without sync and with the virtual file table present.

Kernel rises from 44% to 45% for the first checked snapshot/inventory
stage; weighted development goes from 50.83% to 50.98%. This is
synthetic process metadata, not native Toolhelp access.

### Packed precision conversion review

Legacy CVTPS2PD and CVTPD2PS now share the direct native and emitted
packed helper, and both are decoded into Python JIT closures. Widening
reads exactly eight bytes and produces two doubles; narrowing snapshots
the entire sixteen-byte source, converts both lanes and clears the high
64 bits of XMM. Self-aliases, flags and upper YMM state are preserved.
The existing fixed round-to-nearest model and NaN sign/payload quieting
remain unchanged. Like the surrounding packed ALU subset, memory reads
retain the relaxed legacy alignment model; this does not add architectural
MXCSR rounding modes, masks or alignment exceptions.

Four [regressions](../tests/test_sse_precision.py) compare 1,716
source pairs (5,148 destination vectors per engine) across the interpreter,
Python JIT, native decoder and emitted blocks, including every source
exponent, subnormals, infinities, NaNs, midpoint neighbours and seeded
bit patterns. A GNU SSE2 oracle independently executes the same register,
aligned memory and self-alias cases. Exact unaligned spans, every shorter
read, RIP-relative and SIB operands, rejected IR fields and preserved
flags are checked; the mixed-mode fixture now uses SQRTPS as its
deliberate noncompiled instruction.

CPU remains 37% and recompiler 98%: this removes two compilation gaps
for semantics already implemented by the interpreter, not a new
architectural stage. Exact weighted development remains 50.98%.

### Frozen main-module inventory review

With both thread and module opt-ins, SNAPMODULE captures the actual
synthetic PE base and declared image extent, including relocation.
Only a zero or synthetic process ID can request the module category;
process/thread-only flags still ignore PID. ANSI and W Module32First/Next
share an independent third cursor and produce the exact x64 fixed
records, with descriptive counts and the same synthetic name/path as
the non-owning module queries. All three categories retain the bounded
snapshot lifetime and checked write semantics. No DLL loading, 32-bit
module list, heap or host enumeration is introduced.

Six [regressions](../tests/test_toolhelp_module.py) compare 2,048
seeded mixed-category cursor transitions with an independent ledger,
validate exact records, all flag/PID combinations, failed writeback and
restart, full-width addresses, frozen extent and process isolation.
An authored PE exercises both name widths, the shared cursor, main
module handle, stale close and relocation through all four CPU
backends with sync active. Record composition follows
[Microsoft's MODULEENTRY32 description](https://learn.microsoft.com/en-us/windows/win32/api/tlhelp32/ns-tlhelp32-moduleentry32).

Kernel remains 45% because this combines the existing inventory and
main-module identity stages; exact weighted development stays 50.98%.

### First homogeneous lateral triangle clipping review

CLIP_PROJECT_TRIANGLES adds a separate solid-geometry preparation
stage before perspective division. Three packed signed X/Y and positive
unsigned W values are clipped to the four inclusive planes -W <= X,Y <= W
using exact rational intersections in clip space. The surviving polygon
is projected once into the existing integer XY records, Y reversed, and
emitted as a consecutive triangle fan in input order. Exact zero-area
polygons and quantized zero-area or reversed-winding fan fragments are
omitted. Full input snapshot, destination capacity and independent
output-count checks make a failed batch or wrapped retry nonpublishing.
The explicit packet does not change draw state or attachments.

Six [regressions](../tests/test_gpu_clip.py) compare 2,048 seeded
triangles and directed extreme inputs to an independent normalized
edge-intersection/convex-hull oracle. They check exact winding and
projected vertices, maximum-size overlapping streams, short permissions,
late capacity and zero-W failures, a complete clipped frame and a
wrapped command plus an authored PE through all four CPU backends.
The four lateral inequalities follow the public
[Direct3D rasterizer description](https://learn.microsoft.com/en-us/windows/win32/api/d3d11/ns-d3d11-d3d11_rasterizer_desc).
There is no native vertex stage, Z or negative-W clipping, varying
attribute interpolation, subpixel geometry or hardware rasterizer.

GPU rises from 70% to 71% for the first explicit pre-divide geometric
clipping and variable output stage, distinct from screen-space pixel
clipping and the existing pointwise viewport projection. Exact weighted
development rises from 50.98% to 51.23%.

### Nonindexed indirect instancing review

DRAW_VERTICES_INDIRECT fetches a four-DWORD argument record and
draws selected consecutive vertex ranges with translated instances
in all six ordinary draw modes. The bounded nonindexed path does not
consult indices, base vertex or restart cuts. Selected vertices and
instances are snapshotted; unused prefixes/suffixes need not be
mapped. Layered texture selection and feedback checks use the direct
instancing path, with the original layer restored after the draw.
A zero count suppresses all draw memory accesses after checking the
argument record. The clipped vertex count can be written directly
into this record, linking the previous explicit clip stage to the
indirect draw without guest CPU readback.

Six [regressions](../tests/test_gpu_vertices_indirect.py) contrast
144 draws across six modes, six topologies and both index settings
with independent compact indexed reference batches. Exact selected
spans, malformed arguments, late translation/layer/W checks,
argument aliasing and wrapped retries are tested. An authored PE
clips a quadrilateral, draws two instances from the generated count,
then fully clips the next list and suppresses the draw. All four
backends produce the same complete frame. The public
[D3D12 draw argument layout](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_draw_arguments)
provides the four-field shape, not hardware driver support.

GPU remains 71% because nonindexed ranges, instancing, clipping and
indirect execution are already counted stages. Exact weighted
development stays 51.23%.

### Private writable virtual file views review

CreateFileMappingW accepts PAGE_WRITECOPY as a second name for the
existing immutable readable file mapping. MapViewOfFile accepts
FILE_MAP_COPY as well as FILE_MAP_READ; a copy view eagerly allocates
the complete selected slice as independent readable/writable,
non-executable guest memory. Read-only siblings, other copies,
the retained mapping and the original file never see its edits.
Closing or duplicating mapping handles preserves the existing view
lifetime rules. Unmapping discards private writes, and remapping
a released address copies the original bytes. No shared writable
mapping, host access, writeback, native page faults or paging-file
backing is provided.

Six [regressions](../tests/test_vfs_copy_views.py) cover 2,048 seeded
view/write/unmap transitions against independent byte ledgers,
both creation protections, read-only siblings, mapping aliases, stale
ownership, exact extents and eager full-size memory quota charging.
An authored PE maps two writable copies and a read-only sibling,
changes one copy, remaps its address, closes handles and changes the
remaining private bytes on all four CPU backends. These are bounded
per-view snapshots consistent with the private-write behavior of
[MapViewOfFile](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-mapviewoffile)
without implementing physical page-copy mechanics.

Kernel rises from 45% to 46% for the first independently mutable
mapped view stage; storage remains 4% (backing bytes are immutable).
Exact weighted development rises from 51.23% to 51.38%.

### Exact-address virtual file views review

MapViewOfFileEx takes the full sixth Win64 base argument. Null uses
the existing aligned first-fit search; an explicit base must be
64 KiB-aligned and its entire selected byte extent must fit within
the synthetic view arena without intersecting another mapped span
or retained owned view record. On failure it never relocates the
request or overwrites existing memory. Both read-only and private
copy modes retain their exact extents, immutable backing, quotas,
handle aliases and independent view lifetime.

Six [regressions](../tests/test_vfs_mapping_ex.py) compare 2,048
seeded explicit and automatic placement transitions to an independent
interval ledger, including a foreign span crossing two aligned slots,
exact arena edges, failed overlapping views, stale ownership,
quotas, aliases and retained private data. An authored PE checks both
stack arguments, a requested high guest address, a colliding request
with error 487, NULL placement and remapping on all four backends
in both supplied file modes. This is a bounded implementation of
the base-selection contract documented by
[MapViewOfFileEx](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-mapviewoffileex),
not an arbitrary host or cross-process mapping.

Kernel remains 46%: this combines existing view allocation and
private-copy stages. Exact weighted development stays 51.38%.

### Owned file view memory query review

With both explicit virtual files and memory services enabled,
VirtualQuery now describes the live view's original aligned base,
queried 4 KiB page and exact remaining byte extent (including a
partial final page). The address itself must be inside the view and
the mapping token still owned by this guest memory. Both read-only
and eager private writable views report committed MEM_MAPPED memory
with their modeled original and current data protections. Neither a
private write nor closing source/mapping handles changes the view's
identity. Gaps, stale records and unrelated mappings fail without
publishing an output record. The original heap queries and whole-heap
protection/free operations remain separate.

Six [regressions](../tests/test_vfs_view_query.py) cover 2,048 seeded
view placement/removal transitions and 16,384 interval-ledger queries,
partial tails and adjacent allocations, handle closure and private
writes, stale and foreign memory, exact output permissions and spans,
and the existing heap query contract. An authored PE checks both
view kinds after closing their mapping, a subsequent unmapped address,
and thread last error on all four backends in both file modes.
The explicit MEM_MAPPED identity agrees with the public
[VirtualQuery contract](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtualquery);
the exact byte extent and eager read/write protection are deliberately
synthetic, not hardware page-copy semantics.

Kernel stays 46%, storage stays 4%: the view query combines existing
allocation metadata and mapped-file lifetime stages, rather than a
new storage or virtual-memory implementation. Exact weighted
development remains 51.38%.

### Homogeneous depth clipping review

Packet 101 extends authored positive-W triangle preparation to all six
inclusive clip planes: four lateral planes, then 0 <= Z <= W. Exact
homogeneous rational intersections retain Z and W until division,
producing existing integer XY and normalized D32 vertices with one
constant RGBA. No clipping against nonpositive W or varying attributes
is modeled. Rounded consecutive XY duplicates retain the first vertex;
collapsed or reversed integer fan triangles are omitted. Source and
capacity are checked as 16-byte records; the count and vertex writes
remain staged until the entire batch succeeds.

Six [regressions](../tests/test_gpu_depth_clip.py) compare 2,048 seeded
triangles and directed extreme/boundary cases to an independent
divided-barycentric halfspace-intersection oracle, including affine
normalized depth, projected winding, capacity, aliasing and exact
record spans. A clipped rectangular depth gradient is rendered and
tested against a second constant-depth layer. The authored PE feeds
the generated vertex count to an indirect affine draw and suppresses
a later fully clipped batch on all four backends. Viewport/range,
stencil and framebuffer state remain independent of preparation.
The lateral-only packet retains its previous ABI. This adds the near
and far planes and normalized clip depth of the public
[D3D rasterizer contract](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_rasterizer_desc),
not hardware vertex execution or commercial-title compatibility.

GPU rises from 71% to 72% for the independent clip-depth/normalized
depth stage demonstrated through depth-tested rasterization. Exact
weighted development rises from 51.38% to 51.63%.

### Decoded flag-neutral BMI2 review

Seven existing scalar BMI2 forms now run from decoded operands in the
Python JIT and directly in the portable C core: SHLX, SARX, SHRX,
PEXT, PDEP, MULX and RORX. These are ordinary 32- or 64-bit GPR
operations, retain modeled flags and vector registers, and require
no BMI2 feature on the host. Both input operands are captured before
writing MULX's low and high halves; identical destinations now retain
the high half (previously the interpreter wrote the low half last).
RORX enforces encoded VEX.vvvv=1111b and includes its imm8 in the
RIP-relative address calculation. Invalid prefix/length forms fail
before accessing data. Exact m32/m64 inputs are checked before
publishing registers. The [Intel SDM](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
specifies the operand roles and identical-destination result. Emitted
blocks still fall back for these VEX forms; CPUID is unchanged.

Six [regressions](../tests/test_bmi2_neutral.py) contrast 7,168 seeded
register/unaligned-memory results per backend (both widths and all
seven forms), input/destination aliases including RDX, faulting spans,
RIP/SIB addressing, invalid fields, truncated immediates and decoded
JIT dispatch. A GNU BMI2 host oracle checks 4,096 native result groups
including identical MULX destinations and masked flag preservation.
The previously noncanonical 32-bit RORX fixture now uses the required
reserved field.

CPU stays 37%, recompiler 98%: the existing bit operations are now
corrected and decoded in two paths, not a new ISA family or emitted
block implementation. Exact weighted development remains 51.63%.

### Thread-relative priority metadata review

The thread service opt-in now includes GetThreadPriority and
SetThreadPriority for the fixed normal process class. A signed
low-DWORD value selects one of seven supported relative priorities;
the descriptive base level follows the public
[Windows priority table](https://learn.microsoft.com/windows/win32/procthread/scheduling-priorities).
Each worker starts at normal independently of its creator. Priority
is attached to the synthetic thread record, not its handle, and frozen
base levels are captured with thread IDs by Toolhelp. Suspended and
blocked threads remain queryable. Exited workers retain queryable
metadata through open handles, but setters reject them. Invalid
handles and values have distinct error behavior; no native
priority changes, process class changes, background mode or dynamic
priority scheduling are simulated.

Six [regressions](../tests/test_thread_priority.py) cover all seven
values with high DWORD garbage, default initialization, invalid
values and handles, independent worker metadata, frozen old and new
snapshots with unchanged process class, unchanged round-robin order,
2,048 seeded ledger transitions, and authored PE calls across all
four execution selections with and without synchronization enabled.

Kernel remains 46%: this adds metadata to the existing cooperative
thread and frozen-inventory stages, not priority scheduling or a new
kernel execution model. Exact weighted development remains 51.63%.

### Decoded flag-changing scalar BMI review

Six existing scalar forms, ANDN, BEXTR, BLSR, BLSMSK, BLSI and
BZHI, now execute with decoded operands in Python JIT and directly in
the portable C core. The interpreter and JIT share the checked scalar
helper. Ordinary 32- and 64-bit register or exact-width memory
operands are captured before publishing the destination and defined
flags; BLS uses the low ModRM opcode extension and VEX.vvvv destination.
The C implementation bounds every mask/shift count, including control
bytes beyond the operand width. PF and the undefined SF of BEXTR retain
their deterministic prior values. Other defined flag results match
the [Intel instruction reference](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).
Invalid VEX.L and unsupported BLS extensions are rejected before data
access. This is still a decoded block and direct-core implementation,
not emitted VEX blocks or a change to feature enumeration.

Six [regressions](../tests/test_bmi_flags.py) contrast 6,144 seeded
register/unaligned-memory results and flags per execution selection
across both widths and all six forms, with every unsigned control
index byte. They also cover aliases, group extensions, faulting spans,
RIP/SIB addressing, unchanged vector state and invalid encodings.
GNU host BMI1/BMI2 independently checks 3,072 result/defined-flag
pairs; decoded Python JIT does not re-enter the interpreter decoder.

CPU stays 37%, recompiler 98%: this extends direct execution of
existing scalar ISA semantics, not an additional instruction family
or emitted block stage. Exact weighted development remains 51.63%.

### Screen-affine varying-color clip review

Packet 102 introduces a varying attribute in the six-plane positive-W
preparation stage. The input is packed XYZ/W/RGBA8 and the output is
the existing XY/D32/RGBA8 affine vertex. For each channel the
homogeneous clipper carries C·W, interpolates it through all exact
intersections alongside position and depth, and divides by W only
at projection. This is equivalent to interpolating color at the
divided screen point (noperspective), not using the clip-space edge
parameter on unweighted color. Color is then rounded once to RGBA8;
later screen-space interpolation uses those quantized vertices.
The previous flat-color and XY-only packets and their ABI are unchanged.
All selected input and output spans, including the independent emitted
count, are checked before either output is published.

Six [regressions](../tests/test_gpu_color_clip.py) compare 2,048 seeded
six-plane triangles against independently solved divided-space
halfspace intersections and affine barycentric attributes, with
mixed W, extreme coordinates, exact depth and half-byte ties.
They exercise maximum overlapping batches, exact spans/permissions,
late failure and wrapped-ring retry. A complete depth-tested gradient
rectangle with varying W is checked against its screen-space affine
equations at every pixel, including an authored PE whose clipping
count flows into indirect drawing in all four execution selections.

GPU rises from 72% to 73% for the independent, tested varying-color
clipping stage. Exact weighted development rises from 51.63% to
51.88%. Perspective-correct varying clipping, nonpositive-W clipping
and actual hardware vertex execution remain absent.

### Perspective UV clip review

Packet 103 prepares the existing perspective-textured vertex layout
from XYZ/W/UV input. UV is retained as a rational homogeneous varying
through the six clip planes, unlike the C·W interpolation of the
screen-affine color packet. Divided-space interpolation of U/W, V/W
and inverse W therefore recovers the generated attributes exactly
before quantization. Integer screen coordinates, normalized D32 and
signed UV are rounded once at output. Each surviving fan triangle
normalizes its three rational W values to their minimal positive
integer ratio, since common scaling cancels in perspective weights.
An unrepresentable ratio rejects the entire packet before any output
rather than replacing it with approximate weights. Absolute W is
not preserved; dropped triangles need no encoding. All previous
packets and draw-state semantics remain unchanged.

Six [regressions](../tests/test_gpu_texture_clip.py) compare 2,048 seeded
triangles with independently solved divided-space halfspaces and
perspective barycentric attributes, plus at least 700 independently
checked rounded fan projections including accepted and unrepresentable
weight ratios. They include signed extrema, full u32 weight range,
maximum overlapping batches, exact spans, rollback on late ratio
overflow, wrapped retry, and a complete perspective gradient texture
contrasted at every pixel with the original unclipped rational
interpolation. The same fixture runs through an authored PE whose
clipped count feeds indirect drawing in all four execution selections.

GPU rises from 73% to 74% for the independent perspective-varying
preparation stage. Exact weighted development rises from 51.88% to
52.13%. No textured-tint clipping, full vertex shader stage or
hardware pipeline is claimed.

### Perspective textured tint clip review

Packet 104 combines homogeneous UV and perspective RGBA attributes
in a packed 28-byte XYZ/W/UV/RGBA record. At each six-plane
intersection, the four color channels are interpolated as ordinary
rational varyings, not the C·W representation used for screen-affine
color by packet 102. The surviving fan emits the existing
XY/D32/UV/W/RGBA layout, with half-up RGBA quantization and the same
exact reduced relative W encoding as packet 103. The subsequent
textured-modulated draw interpolates both UV and tint with the same
perspective weights. Unrepresentable weight ratios, zero W, invalid
spans or insufficient capacity fail before either output is written.
The existing unmodulated texture and screen-affine color packets
remain unchanged.

Six [regressions](../tests/test_gpu_tinted_clip.py) compare 2,048 seeded
triangles with independently solved divided-space intersections and
perspective barycentrics for all six varying components, plus more
than 700 rounded emitted vertices, mixed W, signed UV and exact byte
bounds. They exercise maximal overlapping batches, exact memory spans,
late ratio overflow, wrapped retry and a complete depth-tested gradient
texture with an independently calculated four-channel perspective
tint including alpha. An authored guest consumes the emitted count
through indirect drawing in all four execution selections.

GPU remains 74%: the packet composes the existing rational perspective
and color preparation with the established textured fragment path.
Exact weighted development remains 52.13%; no new hardware stage is
claimed.

### Signed-W guarded clip review

Packet 105 accepts signed XYZ/W and an explicit positive minimum W
in fixed-point input units. It adds the guard halfspace before the
six lateral/depth planes, so authored triangles can contain zero or
negative W without ever dividing through the singular plane. Surviving
vertices are projected exactly as before into the flat-colored XY/D32/RGBA
layout. Up to eight fan triangles can survive before integer collapse,
and fully guarded-out or projected-degenerate batches publish a zero
count. Entire input and output spans, including the independent count,
are checked before publication. Existing unsigned positive-W packets
remain unchanged. The guard is a synthetic finite threshold, not a
claim that the hardware near plane or W=0 behavior is modelled.

Six [regressions](../tests/test_gpu_guarded_clip.py) compare 2,048 seeded
mixed-sign triangles against an independent enumeration of boundary-pair
intersections in original undivided barycentric coordinates (three
domain boundaries and seven clip planes). They verify exact feasible
vertices, projected hulls and winding, signed extremes, positive-path
equivalence, threshold and degenerate cases, maximum overlapping
batches, exact permissions and late rollback. A triangle crossing
W=0 is clipped into a full depth-tested rectangle, a shorter rectangle
under a higher guard, and no geometry under a guard at its maximum W.
An authored guest uses the emitted count in indirect drawing in all
four execution selections, with wrapped-ring retry.

GPU rises from 74% to 75% for the independent signed-W guard stage,
demonstrated with mixed-sign input and rasterized output. Exact weighted
development rises from 52.13% to 52.38%. Guarded varying attributes,
unrestricted W=0 geometry and native vertex execution remain absent.

### ANSI main-module query review

The module-service opt-in now includes GetModuleHandleA,
GetModuleHandleExA and GetModuleFileNameA. The original W services
share their identity, non-owning flag handling, declared image extent,
and checked output path. The ANSI subset reads at most 260 bytes,
including NUL, and compares the two fixed names by ASCII case folding;
non-ASCII bytes do not match and no host locale or code page is used.
The file-name capacity is counted in bytes and writes only the
terminated prefix actually returned, with the same truncation
sentinel and last-error convention as W. GetModuleHandleExA snapshots
the name before publishing a checked output handle, even on aliasing.
FROM_ADDRESS uses the same full image extent in either form. This
does not add module loading, export lookup or native path access.

Six [regressions](../tests/test_module_ansi.py) include 2,048 seeded
case variants, exact one-byte terminating spans including the top of
guest address space, high-byte unknown names, every relevant
output capacity, unaligned/aliased handle outputs and last error,
and consistency with the ANSI Toolhelp record. An authored PE runs
at both preferred and relocated bases on all four execution
selections, with and without the thread service opt-in. The CLI
preflight and aggregate opt-in are also checked.

Kernel and loader remain at 46% and 63%, respectively: this adds a
second encoding to the existing synthetic module query stage, not
a new loader capability. Exact weighted development remains 52.38%.

### First named XInput state-reader review

The input opt-in now binds XInputGetState by name from the 1.4, 1.3
and 9.1.0 DLL names, with repeated IAT entries routed to the same
synthetic device. The public 16-byte XINPUT_STATE layout is distinct
from the project's 40-byte raw/filtered packets. It masks reserved
button bits, reports the raw signed axes and both triggers, and uses
an independent 32-bit packet revision of the projected visible state.
Changing only reserved bits, filtering, motor output or repeated
polls does not advance this number. Connection transitions and
intermediate scripted changes are observed even between polls, with
DWORD wrap. All four slots share the virtual timeline; a disconnected
slot returns 1167 without writing, bad arguments return 87 before
synchronizing, and success returns 0. No last-error updates or queue
draining are introduced. The
[public ABI](https://learn.microsoft.com/windows/win32/api/xinput/ns-xinput-xinput_state)
defines the record and packet number; the explicit revision policy
above belongs to this deterministic synthetic implementation.

Six [regressions](../tests/test_xinput_state.py) compare 2,048 seeded
updates over four slots and 8,192 projected queries against an
independent ledger, including reserved bits, disconnect/reconnect,
DWORD wrap, raw versus calibrated values, complete output permissions
and top-of-address-space bounds. One authored PE imports all three
DLL names, two IAT entries for the same name, the original raw-button
service and last-error services; the complete records agree across
all four execution selections. CLI preflight still requires input
opt-in.

Input rises from 19% to 20% for the independent, tested guest-facing
XInput state ABI. Exact weighted development rises from 52.38% to
52.41% (both display as 52.4%). No other XInput API, physical
controller, hardware haptics or commercial compatibility is claimed.

### Named XInput virtual motor-output review

XInputSetState joins the named state reader in the same three opt-in
DLL aliases. It snapshots exactly two little-endian WORD motor
levels from readable guest memory before applying the virtual
timeline. The function returns 0 for a connected slot, 1167 for a
disconnected slot, and 87 for an invalid index or incomplete
readable record in this subset. The input record is never written
and last error is untouched. Both named and original synthetic
motor calls use one capture and unread FIFO, so duplicate writes,
disconnect resets and reconnections keep their existing semantics.
Motor output is independent of every input packet revision. The
[public function contract](https://learn.microsoft.com/windows/win32/api/xinput/nf-xinput-xinputsetstate)
defines the slot and return convention; no native device is used.

Six [regressions](../tests/test_xinput_vibration.py) check exact
four-byte read-only and unaligned records, top-of-address-space
spans, incomplete and write-only inputs before synchronization,
disconnect/reconnect, and 2,048 seeded four-slot transitions
against an independent ledger of both motor values and capture
records. One authored PE covers all three DLL aliases, repeated
IAT entries, the original motor reader and last-error services
across the four execution selections. CLI preflight still requires
the explicit input opt-in.

Input rises from 20% to 21% for the newly verified guest-facing
XInput motor-write ABI, not a second credit for the existing motor
capture stage. Exact weighted development rises from 52.41% to
52.44% (both display as 52.4%). This remains virtual output only,
not physical haptics, full XInput support or game compatibility.

### Named XInput capability-query review

XInputGetCapabilities is now bound by name through each of the
three existing opt-in DLL aliases. The checked subset accepts
low-DWORD flags 0 and GAMEPAD (1), validates the complete writable
20-byte record before applying the timeline, and reports a fixed
synthetic gamepad capability profile whenever the selected slot is
connected. Type and subtype are GAMEPAD; optional feature flags
are zero, button support is 0xf3ff, trigger masks are 0xff and
all stick and virtual motor resolution masks are 0xffff.
These masks describe the synthetic representation, not current
input or motor levels, host hardware or physical features.
A disconnected slot returns 1167 without writing, bad arguments
return 87 without synchronizing, and success returns 0. Capability
queries neither drain any event FIFO nor change last error.
The [public structure](https://learn.microsoft.com/windows/win32/api/xinput/ns-xinput-xinput_capabilities)
defines the fields and resolution-mask interpretation.

Six [regressions](../tests/test_xinput_capabilities.py) verify the
exact byte layout through every slot, alias and allowed flag,
including both DWORD arguments with ignored high halves, complete
permissions and top-of-address-space bounds. A 2,048-transition
four-slot ledger contrasts 8,192 capability queries with independent
connection states, raw input, calibration and virtual motor changes.
Repeated polls leave event queues, input revisions and capture
unchanged. An authored PE tests repeated imports, all aliases,
both valid flags, disconnection and invalid flags across all four
execution selections; CLI preflight still requires input opt-in.

Input rises from 21% to 22% for the newly verified, separate
capability-discovery ABI. Exact weighted development rises from
52.44% to 52.47% (displayed 52.5%). This adds no host enumeration,
native controller features or demonstrated commercial compatibility.

### Guarded perspective texture-clip review

Packet 106 combines the explicit positive-W guard of packet 105 with
the homogeneous UV preparation of packet 103. Its source layout is
six signed DWORDs, XYZ/W/UV; it clips against W >= minimum W before
the remaining six homogeneous planes. Both UV attributes follow the
same exact rational intersections even when an original vertex has
zero or negative W. After the guard, each surviving integer fan
triangle has positive, normalized relative W ratios, or the whole
packet fails if those ratios cannot fit DWORDs. Quantization, capacity,
complete memory spans, overlap, count publication and unused output
bytes follow the existing textured-record contract. This packet does
not change the unsigned positive-W path or access any texture until a
separate draw; there is no guarded tint or hardware clip register.

Six [regressions](../tests/test_gpu_guarded_texture_clip.py) compare
2,048 seeded mixed-sign triangles with independent boundary-pair
solutions in original barycentric coordinates, including signed
UV limits, 384 additional ratio and rounding cases in both windings,
legacy positive-only equivalence, maximum aliasing batches and
late ratio-overflow rollback. Guards of 256, 384 and 512 on a
mixed-sign authored triangle produce respectively a 16-row, 5-row
and empty depth-tested textured result; every pixel is compared with
a separate reciprocal-weight reference. Wrapped ring retry and a
self-authored PE consuming the clipped count through indirect mode 2
exercise all four execution selections.

GPU remains 75%: composing the existing guarded geometry and
perspective-varying stages adds a useful tested path without claiming
a separate hardware stage. Exact weighted development remains 52.47%.

### Guarded perspective texture-tint review

Packet 107 combines the existing signed-W guarded texture clip with
perspective RGBA varying preparation. Its seven-DWORD source record
carries signed XYZ/W/UV and packed RGBA8; the same seven inclusive
planes are applied to all six unpacked varying channels using
rational homogeneous edge parameters. No division precedes the
positive W guard. Each surviving integer triangle encodes its
relative W ratios in the same textured-modulated record as packet
104, with one signed UV and one byte-channel rounding at output.
An unrepresentable reduced weight triple rejects the batch before
publishing any vertices or count. The existing snapshot/alias,
complete permissions, capacity, disjoint count and empty-result
rules remain in effect. The unsigned positive-W path is unchanged.

Six [regressions](../tests/test_gpu_guarded_tinted_clip.py) compare
2,048 mixed-sign triangles with independent boundary-pair solutions
in original barycentric coordinates, exercising the four unpacked
color channels as well as both signed UVs. Another 384 seeded cases
in both windings check the quantized record, reduced weight ratios
and agreement of its noncolor fields with the unmodulated guarded
path. Tests cover signed UV limits, maximum aliases, full spans,
late weight overflow and clipping to an empty result. Every pixel
of depth-tested perspective texture-and-tint gradients is checked
against independent reciprocal-weight and byte-modulation arithmetic
at guard thresholds 256, 384 and 512. A wrapped ring retry and an
authored PE consume the emitted count via indirect mode 3 across
all four execution selections.

GPU remains 75%: this combines already measured guarded geometry,
perspective UV and tint stages. Exact weighted development remains
52.47%; no new hardware clipping or commercial compatibility is claimed.

### Nonindexed indirect sample-plane draw review

Packet 108 consumes the same four-DWORD argument record as the
ordinary nonindexed indirect draw, but targets explicit multisample
colour and D32/S8 planes. Modes 1, 4 and 5 share the established
affine and layered textured/tinted translated-instance paths.
Triangle lists, strips and fans start a fresh consecutive vertex
sequence, with no index buffer or impact on index size/base/restart.
The complete argument and structural sample spans are validated
before zero-count suppression; positive batches are bounded to 256
total vertex invocations and 64 instances within the existing range.
Only selected vertex/instance records are snapshotted, including
when they overlap either attachment. Every selected layer, W and
translation is validated before the existing staged sample batch
publishes either surface. No ordinary target or attachment is changed.

Six [regressions](../tests/test_gpu_multisample_vertices_indirect.py)
contrast 108 selected-range batches against compact indexed
references for all three layouts, triangle topologies, three sample
counts, both index sizes and programmable sample positions.
Complete colour/depth planes, untouched ordinary targets and
unchanged state are compared. Additional cases check zero-count
structural validation, exact selected spans with unmapped prefixes,
late instance/layer/W/stencil failures, aliased argument/geometry/
instance records and wrapped ring retry. A self-authored PE consumes
a guarded clip-generated count at nonzero vertex and instance offsets
and then a zero-count result directly into both sample planes, verified
across the four execution selections.

GPU remains 75%: the new route composes established nonindexed
geometry and sample-plane instancing rather than counting a new
hardware stage. Exact weighted development remains 52.47%.

### Guarded homogeneous line-list review

Packet 109 intersects an ordered segment with the seven inclusive
half-spaces in its original parameter interval, with signed XYZ/W
and a positive fixed-point guard. Only retained endpoints are divided,
with the same viewport and D32 rounding as the triangle paths.
Empty or rounded XY-collapsed segments emit no vertices; surviving
pairs retain their original order and constant RGBA. Even input and
capacity counts are bounded by 4096; the entire input is snapshotted,
full output spans and a disjoint count are validated, and late
capacity failure does not publish an earlier pair. The packet does
not change primitive topology or other raster state.

Six [regressions](../tests/test_gpu_guarded_line_clip.py) compare
2,048 seeded segments in both endpoint orders against independent
enumeration and filtering of all seven boundary parameters, plus
signed extremes, corners and guard/depth/lateral crossings.
They cover exact spans, maximum aliases, compacted empty pairs,
late capacity failure, full depth/color planes and a wrapped retry.
A self-authored PE uses the output count in an ordinary indirect
line-list draw in all four execution selections.

GPU 75% -> 76%: a distinct pre-division line primitive path is now
available, rather than clipping only triangles in homogeneous space
and lines in divided screen space. Exact weighted development
52.47% -> 52.72%; still a bounded synthetic graphics pipeline.

### Guarded perspective line-list review

Packets 110 and 111 combine the ordered homogeneous segment clip
with UV and optional RGBA interpolation. Signed XYZ/W/UV and four
unpacked tint channels share the original exact parameter interval.
Only retained XY endpoints are projected, with one D32/UV/byte
rounding at output and exact relative W as two reduced DWORDs.
Unrepresentable retained weights fail before any output; empty
or XY-collapsed pairs need no weight encoding. Each pair has its
own common W scale. Capacity, alias, permission and count checks
are unchanged, and the original flat and triangular paths are retained.

Six [regressions](../tests/test_gpu_guarded_texture_line_clip.py)
compare 2,048 seeded segments and 256 full signed-width segments
in both endpoint orders and both layouts against independent boundary
enumeration, reconstruction of the original parameter and reduced
two-weight ratios. They verify maximum aliased batches, late overflow,
exact spans, compacted empty pairs and full perspective line color/depth
planes at three guard thresholds. Wrapped retries and authored PE
fixtures consume both formats with ordinary indirect modes 2/3 and
explicit line-list topology across all four execution selections.

GPU remains 76%: this combines already measured perspective varying
and homogeneous line preparation stages, not a new hardware pipeline.
Weighted development remains exactly 52.72%.

### XInput reporting and virtual output gate review

The documented XInputEnable contract is now available from named
1.3/1.4 imports (not 9.1.0). The explicit synthetic device synchronizes
its timeline before a transition. A disabled connected slot exposes
neutral XInput data, retaining connection status and capability
metadata. Its independent DWORD revision advances only for changes
in this projection, including enable and connection transitions.
Raw/calibrated state and historical button events are not gated.
The shared virtual motor state now distinguishes requested and
effective levels. Disabling stops effective output; new named or
synthetic requests are retained while disabled and the latest is
restored on enabling, unless disconnected in the interim. Only
actual effective transitions enter the existing capture and FIFO.
No native focus events or device hardware are involved.

Six [regressions](../tests/test_xinput_enable.py) cover 2,048 seeded
four-slot state changes and 8,192 checked projections with independent
motor ledger, low DWORD BOOL, wrap, invalid reads, disconnect/reset,
raw and filtered state independence, same-tick script ordering,
alias availability and last-error preservation. Authored PE and CLI
fixtures verify the named imports across all four execution choices
and the opt-in boundary, including rejection of the reduced DLL.

Input 22% -> 23% for the newly modeled independent reporting/output
gate. Exact weighted development 52.72% -> 52.75%; this is still
explicitly synthetic, not a physical controller or commercial title.

### XInput digital keystroke review

The first XInputGetKeystroke subset uses the public eight-byte key
record and the fourteen digital VK_PAD codes, on named 1.3/1.4 imports
only. A single bounded 256-record FIFO preserves applied script order;
same-update releases precede presses, with virtual-key order inside
each set. A per-slot read selects its oldest record, while 0xff reads
the global oldest. Slot, reserved DWORD and the complete writable
span are checked before synchronization, and consumption follows
successful delivery. Disconnect drops only that slot's unread events;
disable discards unread records, suppressing new edges until reenable
reports the current held buttons from neutral. The raw/history
interfaces remain independent. No analog virtual keys, repeats,
native timing or physical input is modeled.

Six [regressions](../tests/test_xinput_keystroke.py) cover every digital
key, chronological same-tick script records, wildcard and filtered
reads, independent full raw histories, disconnect/reconnect, enable
gating, invalid spans, sink failure, 2,048 seeded four-slot transitions
and exact FIFO overflow retention. Authored PE/CLI fixtures verify
all four execution selections, repeated IAT imports, version-specific
availability, input opt-in and unchanged guest last error.

Input 23% -> 24% for the independent named event retrieval stage,
weighted development 52.75% -> 52.78%. Still synthetic; no hardware
or commercial-game results are claimed.

### XInput analog keystroke review

The named event subset now projects the two raw trigger values into
threshold keys and each stick into one of eight directional keys or
neutral. The trigger comparison is >30; the independent signed axes
use symmetric SDK threshold magnitudes of 7849 and 8689, with exact
boundaries neutral. Positive Y is up; simultaneous horizontal and
vertical activity selects a single diagonal, not two cardinals.
These are explicit synthetic per-axis regions, not native radial
classification. A change emits the old key release then any new key
press, sorted with digital edges under the existing FIFO policy.
Raw changes within one active region do not emit another key, and
optional calibration, disconnect/enable semantics and all checked
read properties remain independent. No timed repeats or host input.

Six [regressions](../tests/test_xinput_analog_keystroke.py) compare
both sticks at nine signed boundary values on each axis, all 81
ordered region transitions per stick, both triggers at six boundary
values, mixed digital/analog release ordering, calibration and
enable/reconnect independence, and 2,048 seeded four-slot transitions
with a separate region/queue ledger. An authored PE consumes
diagonal and trigger edges across the four execution choices.

Input 24% -> 25% for the newly modeled analog virtual-key projection;
weighted development 52.78% -> 52.81%. Still synthetic; no hardware
or commercial-game support is demonstrated.

### XInput fixed battery metadata review

The named 1.3/1.4 battery-information call returns the two public
BYTE fields for a connected virtual slot: a wired gamepad or a
disconnected headset, both with deterministic zero in the unused
charge field. A disconnected controller fails instead. Low-DWORD
slot and low-BYTE device-type checks and the complete writable
record are validated before the timeline advances; no successful
or failed query changes thread last error or drains any FIFO.
No physical battery reading, wireless device or headset is modeled.

Six [regressions](../tests/test_xinput_battery.py) cover all 254
invalid type-byte values, upper register bits, exact and invalid
guest spans, both versions, enable/calibration/motor independence,
2,048 seeded transitions and 16,384 slot/device-type queries,
plus authored PE and CLI opt-in and version checks across all
four execution selections.

Input remains 25%: fixed accessory metadata extends the named
ABI but is not a new input or hardware stage. Exact weighted
development remains 52.81%.

### Guarded homogeneous point-list review

Packets 112–114 complete the explicit point/line/triangle preparation
family by checking each point independently against the seven
homogeneous planes before division. Outside points are discarded,
while valid points retain their input order, including duplicates at
one pixel. The flat packet writes XY/D32 and constant RGBA. Textured
and tinted packets preserve exact original positive W, signed UV and
optional RGBA; a single point requires no relative-weight encoding.
The checked full source snapshot, output capacity, independent
count and late-failure rollback apply to all three layouts.

Six [regressions](../tests/test_gpu_guarded_point_clip.py) compare
4,096 seeded full-width points and explicit signed boundary cases
in three layouts against a rational NDC oracle, maximum aliased
batches, exact permissions, capacity rollback, compaction and state
independence. They contrast complete ordinary color/depth planes
at three guard thresholds, wrapped retries and authored PE indirect
point draws in all four execution choices.

GPU remains 76%: this combines the measured seven-plane guard,
projection and point raster path, without adding a distinct hardware
or varying-interpolation stage. Exact weighted development remains
52.81%.

### ASCII pathname ABI review

CreateFileA, GetFileAttributesA and GetFileAttributesExA now use
the same virtual lookup, canonical identities, flags and immutable
file or directory records as their W counterparts. The checked
narrow input is ASCII only, bounded to 260 bytes including its
first terminator; unsupported bytes, inaccessible or unterminated
paths fail with 87 without native code-page conversion. The A open
reads all seven arguments, including the three stack slots.
Names are snapshotted before writing metadata, including aliased
output buffers. Every repeated named virtual file IAT entry now
binds the live shared table instead of leaving earlier entries at
their preflight placeholders.

Six [regressions](../tests/test_vfs_ansi.py) cover all 128
non-ASCII bytes, exact end-of-address-space and 260-byte path
limits, access/metadata span failures, separate cursors, tree-root
restrictions and current-directory lookup, and 2,048 seeded
flat-path aliases with an independent file/handle ledger.
Authored PE fixtures check repeated IAT opens, stack arguments,
last-error preservation and failure, all four execution choices
in both virtual file modes, and CLI opt-in.

Kernel remains 46% and storage 4%: the narrow entry points and
binding repair extend an already measured immutable-file stage,
not a new storage or operating-system mechanism. Exact weighted
development remains 52.81%.

### Immutable volume capacity review

GetDiskFreeSpaceExW/A in explicit tree mode now describes the
logical byte budget of the supplied immutable contents. A null
directory, the synthetic drive-root aliases and every existing
virtual directory report the sum of canonical file lengths,
including identical payloads at distinct paths; free and available
bytes are zero because allocation is not modeled. Handles, mappings
and current directory changes cannot affect that total. The three
optional QWORD output spans are preflighted together after resolving
the path, so aliasing the name buffer is safe and malformed outputs
leave all fields unchanged. No physical disk geometry, host free
space or write storage is exposed.

Six [regressions](../tests/test_vfs_capacity.py) cover every optional
field combination in both encodings, exact/invalid output spans,
overlap and input aliasing, all directory aliases and errors,
empty and maximum 64 MiB trees, 2,048 seeded file-size inventories
and independence from current directories, handles and mappings.
An authored PE checks both names and repeated imports across all
four execution selections, explicit tree opt-in and last error.

Storage 4% -> 5% for the newly modeled independent volume-capacity
query and exact logical byte accounting. Kernel remains 46%;
weighted development 52.81% -> 52.87%. This is still metadata over
explicit immutable bytes, not a virtual disk or commercial format.

### Horizontal word minimum and position review

Legacy PHMINPOSUW and VPHMINPOSUW now reduce all eight unsigned
words before publishing the minimum value and the first matching
index. All remaining XMM bits are cleared; the legacy high YMM
half is preserved and VEX.128 clears it. Both retain modeled flags,
read exactly one complete source and reject unsupported VEX fields
before operand access. The Python JIT uses decoded operands for
both forms and the native helper shares one reduction; emitted
legacy blocks use packed ALU kind 175.

Seven [regressions](../tests/test_sse_minpos.py) contrast 2,309
source vectors, including every nonempty subset of tied lanes and
2,048 seeded vectors, with three register/memory/self-alias forms
in each encoding and execution selection. They check exact RIP/SIB
memory spans, WIG and reserved encodings, strict IR records and
independent GNU SSE4.1 and AVX assembly results where supported.

CPU remains 37% and recompiler 98%: this is a bounded addition
to the existing SSE4.1/AVX subset, not a complete feature family
or a new native register-allocation mechanism. Exact weighted
development remains 52.87%.

### Narrow virtual enumeration review

FindFirstFileA and FindNextFileA use the existing bounded
virtual search and preserve its ordering and shared cursor.
The new exact 320-byte Win64 record retains the 44-byte
metadata header, uses a 260-byte ASCII name and zero alternate
name/padding. Input is bounded to 260 bytes including NUL.
A canonical name without an ASCII representation returns 1113
before allocating a first-search handle or consuming an existing
match; the pending entry remains available through FindNextFileW.
No match is substituted, truncated, or silently skipped due
to narrow output conversion. Invalid output spans preserve records
and cursors, and neither mode uses the host filesystem or code page.

Six [regressions](../tests/test_vfs_find_ansi.py) contrast complete
records and mixed A/W retrieval, Unicode retry behavior, all
128 non-ASCII input bytes, maximum names and exact address-space
end spans, independent search quotas and 2,048 seeded ledger
transitions. Authored PE fixtures cover repeated named imports
and last-error preservation/failure in both flat and tree modes
across all four execution choices.

Storage remains 5% and kernel 46%; this extends the existing
immutable enumeration stage, without a new storage model or
allocation mechanism. Exact weighted development remains 52.87%.

### Independent device output gain review

A new device-wide gain stage operates on the summed, unclipped
voice contributions before the final signed-16 saturation.
SetDeviceVolume, SetDeviceVolumeRamp and GetDeviceVolume expose
the current gain and bounded output-frame automation. Unity
preserves the previous output byte for byte; attenuation can
prevent clipping instead of scaling an already clipped value.
Signed samples round once at this separate stage. The envelope
advances even while every voice is idle or paused, and over
bulk capture skips without modifying the per-voice envelopes,
source cursors or completion state.

Six [regressions](../tests/test_audio_device_volume.py) compare
pre-saturation mixing and signed rounding, independent voice
routing/envelopes, retargeting and voice release/reuse, a 2,048-frame
seeded gain ledger, a 180,000-frame bulk/incremental comparison
against exact rational arithmetic with the retained capture window,
and authored PE imports on all four execution choices.

Audio 28% -> 29% for the independent device output stage and its
clocked automation, rather than a new variant of a voice gain.
Exact weighted development 52.87% -> 52.90%. No host sound endpoint,
codec, music playback compatibility or XAudio2 implementation is
claimed.

### Nonindexed indirect sampled point and line review

Packet 115 consumes the existing four-DWORD indirect argument
record for consecutive point lists, line lists and line strips,
with affine RGBA/depth or either layered texture layout. Selected
vertex/instance ranges, translations, texture layers, positive W
and complete sample spans are checked before the entire batch
publishes either sample plane. Index width, base vertex and restart
cuts do not affect consecutive geometry. Zero counts skip geometry
and attachment access after structural checks. Existing packets 85
and 108 retain their triangle-only contracts.

Six [regressions](../tests/test_gpu_multisample_point_line_indirect.py)
compare 108 complete color and depth/stencil batches against separate
indexed point/line draws expanded per instance, varying topology,
layout, layer, programmed sample positions, instance/vertex starts
and index size. They check exact selected spans, odd line counts,
late faults, argument/attachment aliases, wrapped retry and an
authored PE using the count emitted by guarded point filtering
across all four execution choices, including an empty second draw.

GPU remains 76%: this combines already measured nonindexed
indirection and synthetic sample-plane point/line rasterization,
not a new hardware stage. Exact weighted development remains 52.90%.

### Non-temporal aligned vector load review

MOVNTDQA and both VMOVNTDQA widths now use checked aligned
memory-only loads in the interpreter, decoded Python JIT and
portable native core. Legacy shares the emitted aligned XMM
load record. The destination changes only after the entire
16- or 32-byte source in one readable span succeeds; register
sources and reserved VEX fields are rejected, flags preserved,
and upper YMM is preserved, cleared or replaced respectively.
The non-temporal hint has no synthetic cache or memory-type effect.

Six [regressions](../tests/test_movntdqa.py) contrast 2,051
byte vectors in each of the three forms across four execution
choices, with independent GNU SSE4.1/AVX/AVX2 hardware witnesses,
WIG, exact RIP-relative and scaled-index operands, unaligned,
short, execute-only and split mapping failures, and reserved
encodings that must not touch the destination.

CPU remains 37% and recompiler 98%: these loads extend existing
vector movement, not a new cache model or a complete instruction
family. Exact weighted development remains 52.90%.

### Narrow virtual path projection review

Tree mode adds SetCurrentDirectoryA, GetCurrentDirectoryA,
GetFullPathNameA and GetFinalPathNameByHandleA on the existing
shared Unicode tree state. ASCII input is bounded to 260 bytes
including NUL; output counts and the optional full-path leaf
pointer use exact byte offsets. Non-ASCII canonical results
return 1113 before any output publication or required-length
reply. Relative ASCII setters can select children of an existing
Unicode directory without changing the UTF-16 process-parameters
representation. Handle paths remain tied to canonical identity
across directory changes, aliases and closure of another handle.

Six [regressions](../tests/test_vfs_paths_ansi.py) verify the
actual PEB directory record, short/exact capacities, maximum
names and exact top-of-address-space spans, pointer/output aliases
and failure rollback, Unicode rejection, long handle paths,
all 128 non-ASCII input bytes, and 2,048 seeded path transitions.
An authored PE compares a narrow directory, full and final path
with the UTF-16 process parameters across all four execution choices.

Storage remains 5% and kernel 46%; this exposes existing lexical
path and identity mechanisms through a narrow ABI, not a new
storage model or native code-page implementation. Exact weighted
development remains 52.90%.

### Absolute retained mixer capture review

GetDeviceCaptureRange describes the inclusive first and exclusive
end of the latest bounded synthetic stereo capture, in absolute
QWORD frame positions. ReadDeviceCapture returns a complete
selected interval of the already mixed signed-16 bytes. Checked
arguments and output spans precede synchronization; a valid
range that has expired or has not yet rendered rejects without
writing. Queries and repeated reads neither consume the capture
nor change voice completion history. This does not open a host
recording or guarantee retention between separate guest calls.

Six [regressions](../tests/test_audio_capture_range.py) cover
silence, queued PCM and post-sum gain, a 180,007-frame bulk and
incremental clock comparison at the exact 96,000-frame window,
2,048 seeded slices against an independent frame ledger, exact
and denied output spans including the top of the address space,
QWORD positions above a DWORD wrap and a backward clock, plus
authored PE reads on all four execution choices.

Audio remains 29%: the guest can now observe the existing capture
directly, rather than a new playback or hardware stage. Exact
weighted development remains 52.90%.

### Extended dword scalar combination review

The shared public gfx1030 dword SOP2 subset adds fifteen
forms: five inverted bitwise operations, width/offset bitfield
mask, four shift-add operations, three halfword packs and signed
and unsigned high-dword multiplication. Logical results set SCC
from the truncated value; shift-add reports overflow of the
full mathematical sum, while BFM, PACK and MUL_HI preserve SCC.
Ordinary source snapshots, aliases, single literal decoding,
register limits and wave EXEC/VCC behavior remain unchanged.

Six [regressions](../tests/test_rdna_scalar_combine.py) contrast
6,270 operation/condition combinations with independent bit
truth tables and byte/signed-integer ledgers, all 1,024 mask
width/offset pairs, shifted-sum boundaries, inline/literal
operands, empty EXEC and malformed encodings. Each encoding is
cross-checked against the published LLVM 19.1.7 GFX10 assembly
fixture; authored scalar and wave dispatches produce the same
verified guest texture pixels across all four CPU selections.

GPU 76% -> 77% for fifteen newly executable public scalar forms
with distinct mask, shifted-add, packing and multiply-high
semantics in both bounded dispatch paths, not hardware scheduling.
Exact weighted development 52.90% -> 53.15%.

### Fixed thread affinity review

The cooperative thread opt-in now accepts GetThreadGroupAffinity,
SetThreadGroupAffinity and SetThreadAffinityMask. The full mask
and the sixteen-byte x64 group record agree with the synthetic
CPUID and system topology's single processor; unsupported groups,
masks and nonzero reserved words fail without output. Previous
affinity is an optional checked output, with source snapshot before
overlapping writes. Current-thread and worker handles retain the
existing lifetime, per-thread last-error and round-robin rules.

Six [regressions](../tests/test_thread_affinity.py) exercise every
single-bit deviation from the canonical record, full-width invalid
masks, exact and denied spans including the top of guest address
space, partial aliasing, process topology coherence, 2,048 seeded
record operations, worker exit/closure and repeated authored PE
imports on all four execution selections.

Kernel and OS services remain 46%: these APIs expose and validate
the existing fixed processor topology rather than adding a new
scheduler or multiprocessor stage. Exact weighted development
remains 53.15%.

### Indexed indirect point and line sample-plane review

Packet 116 uses the five-DWORD indexed argument record, bound
index format and restart rule for point lists, line lists and
line strips. It shares the existing bounded indexed instance
route and staged colour/depth batch with the triangle packet,
and the point/line rasterizer with the nonindexed packet.
Signed rebasing is temporary, cuts are recognized before
rebasing, and zero counts suppress geometry and attachment reads
after structural checks. The triangle-only contracts are unchanged.

Six [regressions](../tests/test_gpu_multisample_point_line_indexed_indirect.py)
contrast 108 complete sample-plane batches with independently
expanded primitive and instance sequences, including raw strip
cuts, both index widths, signed bases and programmed sample positions.
Selected spans, unmapped prefixes, aliased tables, malformed layers
and stencil records, all-cut strips, wrapped ring retry and authored
scalar-generated counts on each execution selection are checked.

GPU remains 77%: this composes existing indexed arguments,
instancing and point/line sample coverage rather than introducing
a new rasterization stage. Exact weighted development remains 53.15%.

### Scalar field extraction and qword mask review

The public gfx1030 SOP2 subset now implements signed and unsigned
dword/qword extraction of complete in-source fields, including
zero-width, full-width and cross-dword fields, and qword masks
from two independent dword operands. BFE sets SCC from the result;
BFM preserves SCC. Values whose requested field extends past the
source are explicitly rejected rather than assuming a hardware
overflow convention. Qword pair, dword selector and single-literal
checks preserve source aliases and EXEC/VCC.

Six [regressions](../tests/test_rdna_scalar_fields.py) contrast all
5,408 signed/unsigned in-source offset/width combinations with a
bit-string oracle, all 4,096 qword mask selector pairs at two
destination aliases, sign boundaries, literal and invalid-pair
checks, empty EXEC and unchanged published outputs on failure.
Five encodings match the LLVM 19.1.7 GFX10 assembly fixture and
authored scalar/wave textures agree across four execution selections.

GPU 77% -> 78% for distinct scalar field extraction at both
widths and two-dword-to-qword mask construction in the shared
dispatches, not hardware scheduling or unrestricted ISA coverage.
Exact weighted development 53.15% -> 53.40%.

### Legacy processor and NUMA topology review

Seven memory-opt-in queries expose the existing single-processor
topology through legacy x64 relationship records, process group
affinity and both narrow and extended NUMA mask/processor queries.
The legacy capacity is counted in bytes and the group capacity in
WORD elements; both share checked complete output and required-size
publication with the existing Ex route. Unknown processors produce
the documented absent-node sentinels with a synthetic error;
bad pointers and reserved bytes preserve output. The extended
processor record is snapshotted before writing an aliased result.

Six [regressions](../tests/test_system_topology_legacy.py) check
all 255 unknown narrow processors, 2,048 seeded extended records,
legacy/Ex layout agreement, exact upper-address spans, overlapping
outputs, short capacities and repeated imports on every execution
selection. Kernel and OS services remain 46%: the guest has more
ways to query the same topology, not a new hardware or scheduling
stage. Exact weighted development remains 53.40%.

### F16C half-precision widening review

VCVTPH2PS introduces exact binary16-to-binary32 expansion in
both VEX widths. Four or eight low XMM half values are read
from a register or complete m64/m128 span before destination
publication; sign, signed zero, subnormal normalization, infinities
and quieted NaN payloads are explicit integer conversions rather
than host rounding-mode effects. Scalar flags remain unchanged
and upper YMM follows the destination width.

Six [regressions](../tests/test_f16c_widen.py) compare every one
of the 65,536 half patterns at each width with a separate
binary16 decoder (twice per engine, register and memory forms),
including extended registers and destination aliases. GNU F16C
hardware independently agrees for both widths when available.
RIP/SIB, exact unaligned spans, split/short/execute-only memory
and reserved prefix rejection are covered. Python JIT and direct
native execution use the new path; emitted blocks delegate VEX.

CPU remains 37% and recompiler 98%: this adds the widening
direction, not full F16C conversion or new emitted-block coverage.
The reverse direction and MXCSR remain unimplemented; CPUID is
unchanged. Exact weighted development remains 53.40%.

### F16C half-precision narrowing review

VCVTPS2PH completes the value-level binary32/binary16 conversion
pair at both VEX widths, using the reversed ModRM roles and exact
m64/m128 output. Four immediate rounding directions and the fixed
nearest-even synthetic MXCSR selection are handled by integer
significand arithmetic, including gradual underflow, directed
overflow, signed zero, infinity and quieted NaN payloads. Register
destination aliases snapshot the full source; unused register
bytes are zeroed. Memory checks the entire destination before
publishing, with RIP-relative access following imm8.

Six [regressions](../tests/test_f16c_narrow.py) compare every half
pattern after widening, all 256 immediate bytes, stratified
adjacent binary16 midpoint boundaries and seeded binary32 words
against an independent sorted half-value oracle. GNU F16C hardware
also checks the binary32 midpoint and adjacent patterns for every
positive finite half interval and their negative counterparts, at
both widths and all four rounding directions plus fixed MXCSR
selection. Exact unaligned output, split/short/read-only spans,
aliases and reserved prefix failures are verified across all four
execution selections.

CPU 37% -> 38% for the two complete value-level binary16 conversion
directions, a previously absent numeric format, with the reverse
direction now executable in the interpreter, Python JIT and direct
native core. The recompiler remains 98% (emitted blocks delegate
VEX); MXCSR status/exceptions and EVEX remain outside this subset,
and CPUID does not advertise F16C. Exact weighted development
53.40% -> 53.52%.

### Repeated synthetic service binding review

Audio, GPU/ring, clock and synchronization import address maps now
retain every distinct IAT slot instead of only the last occurrence of
each named service. Both repeated symbols within one descriptor and
separate descriptors with case-insensitive DLL names receive the same
stateful callback. Stack-argument wrappers and shared handle routing
remain intact; generic trusted callbacks are unchanged without opt-in.

Six [regressions](../tests/test_repeated_device_imports.py) cover all
143 named entries in both layouts, wrapper argument counts, disabled
devices, and authored PE calls that allocate successive voices,
graphics queues, wait objects and read the same clock frequency
through both import addresses in all four execution selections.
The previous implementation left the earlier entries at their stubs.

The loader (63%), audio (29%), GPU (78%) and kernel/services (46%)
estimates remain unchanged: this corrects access to already modeled
services rather than adding new facilities. Exact weighted development
remains 53.52%.

### Sliding-window packed byte difference review

MPSADBW and both VMPSADBW widths add eight unsigned four-byte
absolute-difference sums per independent 128-bit lane. An immediate
selects a distinct sliding source offset and fixed second-source
block, with separate upper-lane fields for VEX.256. Exact full-width
reads precede all aliased destination writes, preserve scalar flags,
and retain the legacy versus VEX upper-YMM rules. The Python JIT
decodes these operands and immediate once; portable direct native
execution handles each encoding without interpreting it.

Six [regressions](../tests/test_mpsadbw.py) exercise every immediate,
656 boundary/seeded vector pairs, all register aliases, WIG variants,
exact unaligned RIP and scaled-index operands, short/split/execute-only
spans, and invalid mandatory prefixes. GNU hardware checks 8,208
results across legacy, VEX.128 and VEX.256. Emitted blocks still
delegate these forms; the synthetic packed-arithmetic alignment
policy and CPUID remain unchanged.

CPU 38% and recompiler 98% remain unchanged: this fills one packed
arithmetic family without completing the broader SIMD or emitted
block coverage. Exact weighted development remains 53.52%.

### Narrow virtual-volume discovery review

The explicit immutable tree now binds GetLogicalDriveStringsA,
GetDriveTypeA and GetVolumeInformationA to the same single virtual
volume as their W counterparts. The drive multi-string and label/FS
name are written as five, seven and ten ASCII bytes respectively;
DWORD identity fields and the eight-argument ABI are unchanged.
The bounded ASCII root is read before writing any checked output
and invalid inputs or overlapping/short spans cannot publish partial
metadata. No host code page, volume, file or directory is exposed.

Six [regressions](../tests/test_vfs_volume_ansi.py) compare 2,048
seeded root spellings with the W callbacks, exercise all optional
fields and invalid high bytes, exact capacities and address-space
ends, cursor/identity independence, repeated IAT entries and every
execution selection. Storage remains 5% and kernel/services 46%:
these are additional entry points for the existing descriptive
volume, not expanded storage functionality. Exact weighted
development remains 53.52%.

### Compact scalar immediate instruction review

Sixteen public gfx1030 SOPK forms add the first embedded 16-bit
scalar arithmetic/comparison encoding family. MOVK and CMOVK select
a sign-extended value; all twelve CMPK predicates distinguish signed
extension from unsigned zero extension and preserve the source SGPR.
ADDK sets SCC for signed dword overflow and MULK retains the low
dword without modifying SCC. MOVK/CMOVK also preserve SCC. Both
dispatches decode a single word, without consuming a following literal.

Six [regressions](../tests/test_rdna_scalar_immediates.py) check all
65,536 MOVK immediates in both dispatches and 4,864 directed/seeded
operation/condition witnesses, including both signed endpoints and
unsigned comparison differences, one-word branches, empty EXEC and
retained VCC, malformed registers/unsupported SOPK forms with output
rollback, and authored PE texture generation across all four CPU
execution selections. Sixteen encodings agree with LLVM 19.1.7's
public GFX10 assembly fixtures.

GPU moves from 78% to 79% for the previously absent compact scalar
immediate encoding family, rather than a new hardware command stream,
register access or scheduling mechanism. Exact weighted development
53.52% -> 53.77%. No commercial title compatibility is implied.

### Dword sign extension and selected-bit review

Five additional gfx1030 dword SOP1 forms implement signed byte and
halfword extension, selected-bit clear/set of the previous destination,
and wrapping signed absolute value. Two SOPC predicates inspect a
selected bit without writing either source. Both dispatches share the
same arithmetic, read source aliases before publication and retain
SCC for extension/bit updates. Absolute value and bit predicates
write SCC; EXEC and VCC remain independent.

Six [regressions](../tests/test_rdna_scalar_signed_bits.py) check every
eight- and sixteen-bit field, signed extrema including INT_MIN,
512 seeded absolute-value inputs, all 32 bit positions with ignored
index bits, exact opcodes, flag and source retention, literal and alias
operands, empty EXEC, malformed encodings and authored pixel output
across the four CPU execution selections. Encodings and value/flag
rules were checked against AMD's public RDNA 2 ISA and LLVM 19.1.7's
GFX10 assembly fixtures, not a physical GPU. GPU remains 79%:
these forms fill gaps within the existing scalar encoding families;
no new pipeline or scheduling stage is introduced. Exact weighted
development remains 53.77%.

### Lexical virtual volume path review

The tree-only GetVolumePathNameA/W aliases resolve the fixed synthetic
volume independently of an existing file or directory. The explicit
extended DOS spelling retains its prefix; relative and rooted lexical
paths use the same path restrictions as the existing virtual tree.
The checked capacity includes the terminating character and implements
the one-character-short case by omitting the trailing separator.
Input snapshots permit overlap, and failures leave the destination
unchanged. No host paths, mount table or writable disk are involved.

Six [regressions](../tests/test_vfs_volume_path.py) exercise 2,048
seeded lexical path spellings in both encodings, present and absent
leaves, exact capacities and composition with the drive/capacity
queries, forbidden namespaces, Unicode and ASCII bounds, input aliases,
short/disjoint/read-only/output-end spans and authored repeated imports
across all four CPU execution selections. Storage remains 5% and
kernel/services 46%: this adds a new descriptive query over the fixed
volume but no new storage mechanism. Exact weighted development
remains 53.77%.

### Legacy SSE4.1 blend execution review

All three immediate lane-selection and three implicit XMM0 sign-mask
legacy blend forms now have decoded Python JIT and direct native
execution and checked native block IR. They share the interpreter's
bit-pattern semantics and the direct and emitted native helper;
complete source and mask snapshots handle either operand aliasing XMM0
or each other. Flags and upper YMM are unchanged. The entire m128
source is validated even for an all-zero selector, with RIP-relative
immediate operands resolved after imm8.

Six [regressions](../tests/test_sse_blend.py) compare 4,664
directed and seeded input groups through register, memory and
self-alias routes for all four CPU selections. All 13,992
GNU x86-64 SSE4.1 hardware results match the independent byte-slice
oracle, including bit patterns representing NaNs and signed zeros.
Further tests cover XMM0 aliasing, exact unaligned synthetic memory
reads, RIP/SIB encodings, unused-source faults, flags and invalid
IR/prefixes. Native emitted batches only delegate the terminal HLT.
CPU remains 38% and recompiler 98%: these forms were already
interpreted and are now compiled, without a new instruction family
or broader architectural state. Exact weighted development remains
53.77%.

### Qword selected-bit update review

The two public gfx1030 SOP1 forms S_BITSET0_B64 and S_BITSET1_B64
use the low six bits of a dword index to clear or set a selected
bit of the old even-aligned SGPR pair. The shared decoder checks
the index separately from the destination pair, and both scalar
dispatches snapshot the dword index and old qword before either
half changes. SCC, EXEC and VCC are unchanged. Encoding bytes
were checked against the public LLVM 19.1.7 gfx10 assembler
fixtures and the RDNA 2 ISA guide.

Six [regressions](../tests/test_rdna_scalar_bitset64.py) contrast
3,840 directed and seeded index/value/condition groups against
an independent bit-string oracle in both dispatches, all 81
integer inline selectors, literal boundaries, both destination-half
aliases, empty EXEC and authored scalar/wave pixels in all four
CPU execution selections. GPU remains 79%: this completes two
more forms in the existing scalar bit-operation family rather
than adding a new pipeline or execution stage. Exact weighted
development remains 53.77%.

### Fixed ideal processor review

The cooperative thread service now exposes three ideal-processor
queries/hints matching the already fixed group zero, processor zero.
The Ex forms share checked four-byte PROCESSOR_NUMBER snapshots,
including reserved byte validation and optional aliased old-value
output. The legacy form consumes the low DWORD and recognizes the
Win64 MAXIMUM_PROCESSORS query sentinel 64 (distinct from the guest
processor count). Queries on retained exited-worker handles remain
available but setters require a live thread. The scheduler quantum,
runnable order, processor count and affinity are unchanged.

Six [regressions](../tests/test_thread_ideal_processor.py)
include 2,048 seeded handle/record and legacy-number groups,
every single-bit malformed record, exact permission/span and
alias checks, topology agreement, lifecycle and repeated authored
IAT imports across all four CPU execution selections. Kernel/services
remains 46%: these are additional descriptive interfaces to the
same topology and cooperative scheduler, not a new scheduling
mechanism. Exact weighted development remains 53.77%.

### PCM queue metadata review

GetVoiceQueueState returns a fixed 96-byte snapshot of active and
pending buffer tags and source lengths, with the current effective loop
bounds and remaining wraps. The active flag and pending count distinguish
valid zero tags from absent buffers. The complete output span is checked
before synchronizing once, and unused fields are explicitly zeroed.
Stopped and completed buffers are absent from this view, unlike the
historical cursor in GetVoiceState. Existing queue, mixer and completion
history semantics are unchanged.

Six [regressions](../tests/test_audio_queue_state.py) compare 2,048 seeded
queue/control transitions against an independent metadata ledger and
exercise exact spans, duplicate/full-width tags, pause/delay, cancellation
and a 200,006-frame finite-loop boundary in bulk and incremental delivery.
Repeated authored imports verify identical snapshots across all four CPU
execution selections. Audio remains 29%: observability improves without
adding a new audio pipeline or native device API. Exact weighted
development remains 53.77%.

### Packed string fragment comparison review

The four SSE4.2 packed string compares and their VEX.128 forms
now execute in the interpreter, decoded Python JIT and direct native
core. Explicit lengths use saturated signed 32/64-bit magnitudes;
implicit lengths end at the first zero element. All byte/word
formats, four aggregation and polarity modes, compact/expanded masks,
least/greatest indices and modeled status flags are implemented.
Complete source reads, including XMM0 aliases, precede output;
legacy mask writes preserve upper YMM0, VEX clears it. Emitted
blocks delegate these instructions.

Six [regressions](../tests/test_pcmpstr.py) contrast every control byte,
1,090 seeded and length-boundary groups and alias/span/encoding tests
across all four CPU selections. All 10,768 GNU x86-64 hardware
results agree with an independent Boolean comparison matrix, including
signed-length extrema, partial ordered matches and masked negation.
CPU rises from 38% to 39% for the first vector-string compare family
with new implicit result/flag semantics, not merely recompilation
of an existing family. The weighted estimate rises by 0.12 points
to 53.89%. This is still a bounded arithmetic/ISA subset, without
full architectural state, operating system or commercial titles.

### Both-directory identity layout review

FileIdBothDirectoryInfo and FileIdBothDirectoryRestartInfo add the
64-bit FILE_ID_BOTH_DIR_INFO layout to the existing immutable
directory enumeration service. The 104-byte header includes a
zeroed short-name section and a QWORD child identity matching both
older and 128-bit handle metadata. The existing relative record
alignment, partial batch capacity selection and checked publication
apply unchanged; full, both and extended records share the same
open-object cursor, including duplicate handles. No short names
or host identity are synthesized.

Six [regressions](../tests/test_vfs_both_directory.py) cover every
capacity through a four-entry batch, Unicode and maximum-length
leaves in sixteen shuffled namespaces, all three record layouts,
duplicate/open independence, failed restart and exact output spans,
and authored mixed/repeated imports in all four CPU selections.
Storage remains 5% and kernel/services 46%: this projects the
existing read-only identity model into an additional ABI layout,
without new disk behavior or writes. Exact weighted development
remains 53.89%.

### Fixed UTC local-time facade review

Five additional named clock imports expose local calendar snapshots,
both bounded FILETIME directions and exact basic/dynamic timezone
records. The fixed local UTC zone has no daylight transitions,
registry key or host localization. Explicit FILETIME projections
preserve every 100 ns unit below 2^63, reject identical pointers and
snapshot distinct overlapping records; the checked 172- and 432-byte
zone outputs distinguish successful TIME_ZONE_ID_UNKNOWN from
TIME_ZONE_ID_INVALID without partial publication.

Six [regressions](../tests/test_local_clock.py) contrast 2,048 seeded
calendar snapshots and 4,096 full-precision round trips, exact zone
layouts, overlap, bounds, permissions and repeated named imports
across the four CPU selections. Kernel/services remains 46%:
these interfaces expose the existing fixed UTC clock without new
timezone rules, adjustment or scheduling behavior. Exact weighted
development remains 53.89%.

### RDNA 2 first FP16 conversion review

Three public operations (six unmodified e32/e64 encodings) add
binary16 as a numeric input/output format to the synthetic wave32
engine. V_CVT_F32_F16 expands the low half exactly, V_CVT_F16_F32
narrows with nearest-even rounding, and V_CVT_PKRTZ_F16_F32 packs
two independently toward-zero-rounded values. Both CPU F16C and
GPU conversion paths now use the same integer value-level conversion
helpers, preserving the existing CPU NaN payload semantics and the
GPU's separate canonical NaN policy. Typed inline constants,
subnormals, signed zero, finite overflow, literal boundaries,
aliases and EXEC-only publication are covered. No hardware floating
point mode or exception state is exposed.

Six [regressions](../tests/test_rdna_fp16.py) contrast all 65,536
binary16 input patterns (including dirty high bits) and 5,656 seeded/
boundary binary32 witnesses in both encodings against independent
finite-value and adjacent-representable-value oracles. A guest shader
packs and unpacks two color channels across all four CPU selections.
GPU rises from 79% to 80% for the first new floating-point format,
not the number of encodings; weighted development rises 0.25 points
to 54.14%. These are conversions only, not full FP16 arithmetic,
packed math, real shader loading or hardware execution.

### Audio automation snapshot review

GetVoiceAutomationState and GetDeviceAutomationState publish fixed
88- and 24-byte metadata records with the same absolute QWORD
output boundary as all enclosed gains, matrix coefficients and
rates. Each envelope supplies current and target values and remaining
output frames; a settled envelope targets its current value with
zero remaining duration. Signed matrix values retain their exact
representation. Complete spans, record sizes and live voice handles
are checked before the single synchronization. No ramp, PCM data or
completion records are consumed, and no new playback rule is added.

Six [regressions](../tests/test_audio_automation_state.py) contrast
2,048 seeded retargets against an independent absolute-frame
rational ledger, exercise bulk/incremental advances beyond the
96,000-frame capture window, pause, delay, idle, cancellation,
reused handles, exact spans and repeated authored guest imports
across the four CPU selections. Audio remains 29%: the queries
observe existing synthetic envelopes rather than adding a new
audio processing stage. Exact weighted development remains 54.14%.

### XInput absent-headset identity review

XInputGetAudioDeviceIds and XInputGetDSoundAudioDeviceGuids add
version-specific named headset queries to the synthetic input service.
The 1.4 version checks optional input/output DWORD counts and emits
only an empty WCHAR when capacity is positive; the 1.3 and 9.1.0
versions return two required GUID_NULL records. All selected spans
are checked before the timeline advances, with no overlapping outputs
or partial publication on errors. The modern version consumes the
fifth Win64 stack argument on every repeated named import. Both
report absence only: no headset, host endpoint or native audio
identity is simulated.

Six [regressions](../tests/test_xinput_audio_ids.py) cover all
optional pair combinations in four slots, exact records and
address boundaries, 2,048 seeded connection/control operations
with unchanged event snapshots, version gating and repeated
authored imports in all four CPU selections. Input remains 25%:
the interfaces expose the already documented absent-headset
model without new peripheral behavior. Exact weighted development
remains 54.14%.

### Legacy PALIGNR execution review

The previously interpreted XMM PALIGNR now has decoded Python JIT,
direct native and emitted block execution. A common native lane
helper also serves VPALIGNR. All unsigned byte counts, complete source
reads (even for zero results), register aliases, flags and legacy
upper-half preservation agree on the supported synthetic forms.

Six [regressions](../tests/test_palignr.py) cover all 256 counts in
three operand routes across the four engines, 768 independently
checked host SSSE3 results, RIP/SIB addressing, exact and invalid
spans, and malformed block IR. The existing five VPALIGNR
regressions continue to check VEX lane behavior. CPU remains 39%
and recompiler coverage remains 98%: this adds execution paths for
an existing interpreted instruction, not a new instruction family.
Exact weighted development remains 54.14%.

### Canonical name and directory case policy review

FileNormalizedNameInfo projects the existing canonical driveless
name into the same checked FILE_NAME_INFO record as FileNameInfo.
FileCaseSensitiveInfo reports a fixed zero DWORD on a directory
with read-attributes access. Duplicate handles and independent
enumerations retain their existing identity and cursor behavior;
no path spelling, case policy or host data is changed.

Six [regressions](../tests/test_vfs_normalized_name.py) check
1,536 seeded name/alias opens, deeply nested UTF-16 names, short
header-only results, exact and rejected spans, directory access,
duplicate handles, unchanged cursors and both repeated Win64
imports across all four CPU selections. Storage remains 5% and
kernel/services 46%: these interfaces describe already-modeled
read-only tree metadata, not a new disk or allocation mechanism.
Exact weighted development remains 54.14%.

### RDNA 2 first FP16 arithmetic review

Four nonpacked arithmetic operations (add, subtract, reverse
subtract and multiply) now run in the unmodified e32 and e64
forms. Finite half operands are converted to exact integer
magnitudes on a 2**-24 grid; their exact sums or 2**-48
products round once to binary16 with nearest-even ties, gradual
underflow, signed zero, infinity overflow and the existing
canonical quiet NaN policy. Typed float inline constants and
aliased operands work in the low half. Active lanes zero the
unused high half in the synthetic model; inactive lanes and
VCC/SCC are preserved.

Six [regressions](../tests/test_rdna_fp16_arithmetic.py) compare
every one of 65,536 half patterns against a bijective partner
and dirty upper halves, 4,516 directed exponent/special-value
pairs and eight checked public encodings. The independent
binary64/struct oracle is exact before binary16 rounding; a
separate one-million-result seeded local contrast also agreed.
An authored shader adds and multiplies two color channels
across the four CPU selections. GPU rises from 80% to 81%
for the first FP16 arithmetic family rather than opcode count;
exact weighted development increases to 54.39%. Packed math,
FP mode and exceptions, modifiers, other arithmetic families
and physical shader execution remain outside the bounded subset.

### DOS calendar conversion review

FileTimeToDosDateTime and DosDateTimeToFileTime expose explicit
DOS date/time WORD records in the fixed UTC model. The forward
conversion truncates to two-second precision and checks both
disjoint outputs together; the reverse conversion uses the
low WORDs and validates the real Gregorian calendar fields.
Neither consumes virtual clock ticks or consults the host.

Six [regressions](../tests/test_dos_clock.py) contrast every
day in 1980–2107, all 65,536 date words and all 65,536 time
words against an independent datetime calendar, 2,048 seeded
timestamp/precision witnesses, input aliases, exact and invalid
spans, and repeated authored guest imports in all four CPU
selections. Kernel/services remains 46%: these are additional
representations of the existing fixed clock, not a new time
source, scheduler or timezone mechanism. Exact weighted
development remains 54.39%.

### RDNA 2 FP16 extrema review

Min/max in e32/e64 and min3/max3/med3 in VOP3A now select the
raw low-half encoding in the existing synthetic IEEE-style
policy. Signaling NaNs are quieted with their original sign and
payload, quiet NaNs defer to the other operand, and signed zero
uses the directed extremum or numerical-equality median rules.
All float inline operands have half-precision values; masked
destination lanes and scalar condition state are unchanged.

Six [regressions](../tests/test_rdna_fp16_extrema.py) compare
65,536 pairs with permuted half partners and dirty high words,
16,316 directed and seeded triples against an independent
floating-point selection oracle, seven public encodings,
typed constants, aliases, condition masks and a guest shader
clamping an RGBA gradient across all four CPU selections.
The previous FP16 arithmetic and FP32 extrema suites also pass.
GPU remains 81%: the five operations extend the already-modeled
nonpacked half numeric family, rather than introducing packed
math, FP mode, modifiers or a new pipeline. Exact weighted
development remains 54.39%.

### Elapsed interrupt-time and FILETIME ordering review

All four named interrupt-time queries expose the same saturated
100 ns counter in the permanently working synthetic system. Idle
scheduler jumps count as elapsed working-state time, not system
suspend; there is no bias, hardware interpolation or timer-resolution
control. CompareFileTime compares the raw unsigned eight-byte records
without calendar conversion or virtual clock access. Its signed LONG
ordering result is encoded in the low DWORD, including -1.

Six [regressions](../tests/test_interrupt_clock.py) check 4,096 seeded
elapsed counter witnesses, more than 12,000 ordered full-width pairs
using independent high/low DWORD comparisons, sleep and idle jumps,
exact and invalid spans, input aliases and repeated authored imports
across all four CPU selections. Kernel/services remains 46%:
these accessors extend the existing deterministic clock rather than
introducing a new source or scheduler. Exact weighted development
remains 54.39%.

### SSE4.1 and AVX dot-product review

The previous VDPPS path produced a mask-dependent partial sum
rather than the specified broadcast. DPPS, DPPD and VDPPD now
join corrected VDPPS.128/.256 in one value-level family with
independent multiply/broadcast selectors, separately rounded
products and pairwise addition, and independent 128-bit halves.
Both direct engines decode the forms; emitted blocks can still
delegate to the native implementation.

Six [regressions](../tests/test_dot_product.py) exercise every
immediate, 542 directed/seeded finite groups per precision, all four
CPU selections, register aliases, complete memory reads even with
a zero mask, RIP-relative addressing, selected/masked NaNs and
reserved encodings. An independently rounded numerical oracle
matches 11,970 GNU x86-64 hardware results. CPU remains 39% and
recompiler 98%: this corrects and extends an existing packed
floating-point family without new architectural state, configurable
MXCSR behavior or complete AVX support. Exact weighted development
remains 54.39%.

### RDNA 2 FP16 comparison and EXEC review

All sixteen ordered, unordered and complementary FP16 predicates
now execute in both VOPC and unmodified VOP3A forms, with matching
CMPX variants. The split GFX10 opcode ranges are distinct from
FP32 and unsigned integer comparisons. Comparisons consume low
half values and typed FP16 inline constants, treat either signed
zero as equal and map any NaN to the unordered outcome. Regular
comparisons replace only the chosen SGPR/VCC mask; CMPX intersects
the current EXEC without affecting VCC or SCC, including the first
explicit e64 EXEC destination in this subset.

Six [regressions](../tests/test_rdna_fp16_compare.py) contrast all
65,536 half patterns against permuted partners and themselves
(2,097,152 predicate decisions) using an independent binary64
comparison oracle. All 64 public encodings match pinned LLVM
GFX10 fixtures, and 4,496 directed/seeded pairs exercise decoded
forms, active masks, typed constants, shared literals, aliases,
invalid fields and a three-band authored texture across all four
CPU selections. GPU moves from 81% to 82% because the existing
half numeric family can now participate in lane conditions, saved
predicates and explicit exec control. No physical GPU, FP64/class
comparison, modifier or FP status support is claimed. Exact weighted
development rises from 54.39% to 54.64% (0.25 points).

### Synchronous positioned virtual-file read review

ReadFile accepts a complete x64 OVERLAPPED record on an already
synchronous immutable virtual-file handle. The bounded explicit
offset selects the beginning of the transfer; success returns
the immediate status, exact count, advanced offset and matching
shared cursor with a null event. Optional count and actual
payload spans must fit and cannot alias the record or each other.
Positive positioned EOF is rejected without publication, whereas
ordinary sequential EOF retains its successful zero-byte behavior.
Zero-length positioned calls select the supplied offset without
consuming file data. No asynchronous open, event signaling, pending
operation, host access, storage mutation or new disk format is added.

Six [regressions](../tests/test_vfs_positional_read.py) exercise
4,096 seeded positioned and matching sequential reads in flat/tree
namespaces, duplicate and independent cursors, short/zero/EOF
transfers, full-width offsets and exact/invalid output spans,
wrong handle kinds and the fifth Win64 argument through repeated
authored IAT slots in all four CPU selections. Prior read tests
continue to reject malformed OVERLAPPED pointers. Storage remains
5% and kernel/services 46%: this adds a new read entry path atop
the existing immutable asset model, not storage backing or async
I/O. Exact weighted development remains 54.64%.

### RDNA 2 fused half arithmetic review

V_FMA_F16 (VOP3A 843) performs the finite product-plus-sum exactly
on the half subnormal product grid before one nearest-even rounding.
Cancellation, signed zero, gradual underflow, overflow and canonical
invalid/NaN results are independent of a host intermediate float.
The selected low half is published with the old high half preserved,
as the public instruction specifies when OP_SEL[3] is zero.
All sources are snapshotted, including destination aliases, and
inactive lanes and condition state remain unchanged.

Six [regressions](../tests/test_rdna_fp16_fma.py) contrast 65,536
half patterns with permuted partners, 16,192 directed and seeded
triples against an independent Fraction/binary16 lookup oracle, and
fused-only cancellation/overflow witnesses, typed inline constants,
shared literals, aliases, masks, rejected modifiers and one authored
fused gradient across all four CPU selections. The public unmodified
encoding matches the pinned LLVM fixture; no physical GPU is claimed.
GPU remains 82%: the new operation completes another part of the
already-modeled scalar half numeric family, without new packed data
selection, FP mode, exceptions or hardware dispatch. Exact weighted
development remains 54.64%.

### System timing and scheduler idle-accounting review

GetSystemTimes now queries the actual positive scheduler clock jumps
separately from accumulated per-thread dispatch counts. The single
synthetic processor's kernel duration equals its idle duration;
there is no separate kernel execution state. Each elapsed counter
uses 100 ns units with independent saturation. Closed worker history
still contributes to user time, and external clock edits or wrapping
do not synthesize idle time. All three output records are independently
optional and preflighted before publication.

Six [regressions](../tests/test_system_times.py) cover 4,096 seeded
idle/dispatch ledger steps, external clock edits, saturation, all
optional output combinations, invalid and overlapping spans, closed
worker history, real cooperative sleep/wait and repeated authored
GetSystemTimes imports across all four CPU selections. System user
time matches existing process-time accounting. Kernel/services
remains 46%: new observation of the existing scheduler does not
introduce real kernel/user execution modes, additional processors
or new scheduling policy. Exact weighted development remains 54.64%.

### RDNA 2 fused half selection review

V_FMA_F16 now interprets the four OP_SEL bits rather than treating
them as an unsupported modifier. The three source bits independently
select the low or high half of ordinary VGPR/SGPR words; the fourth
selects the destination half, preserving the other half exactly.
The exact fused result and inactive-lane preservation are unchanged.
All sources and the old destination are snapshotted before retirement.
Low-half inline constants and literals retain their previous meaning;
high-half selection of those selectors and special mask sources is
explicitly rejected. ABS, CLAMP, OMOD and NEG remain unsupported.
The encoding and half-write rules follow the
[RDNA 2 ISA](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content)
(section 6.2.5, VOP3A OPSEL field and opcode 843).

Six [regressions](../tests/test_rdna_fp16_opsel.py) cross all sixteen
controls with 32,768 seeded register triples, and 10,240 masked/aliased
lane results. They also cover consecutive writes to opposite halves,
ordinary scalar sources, low typed constants and literal input,
condition state, rejected encodings and a high-half authored gradient
through all four CPU selections. The arithmetic comparison uses the
existing independent rational binary16 oracle. GPU remains 82%:
the first selected-half write is bounded to a single existing fused
operation, not general packed operations, modifiers or hardware
dispatch. Exact weighted development remains 54.64%.

### Integral floating-point rounding review

ROUNDPS/PD/SS/SD and VROUNDPS/PD/SS/SD now have one decoded
value-level operation in the interpreter and Python JIT and a
complete port in the portable direct native core. The four
legacy encodings preserve upper YMM bits; the two scalar forms
merge the old XMM destination. Packed VEX.128/256 and scalar
VEX.128 clear or replace the upper half as appropriate; scalar
VEX merges its explicit first source. The unused packed vvvv
and scalar L=1 encodings are rejected, and every memory operand
must be one complete readable scalar or packed span. RIP-relative
addresses use the end of the immediate.

The immediate's bit 2 selects the fixed nearest-even synthetic
MXCSR mode, not bit 3. Bit 3 affects precision exception reporting
only, which remains unmodeled. All four explicit directions
preserve signed zero, round subnormal values correctly and quiet
signaling NaNs without losing their sign/payload. The native
implementation uses bounded integer significand rounding instead
of relying on the host's current rounding mode. No floating-point
status, exception or configurable MXCSR support is advertised.

Six [regressions](../tests/test_fp_round.py) contrast every
imm8, directed boundaries and seeded raw bit patterns in all ten
forms and three register/memory/alias routes across the four CPU
selections. An independent exact integer-ratio oracle agrees
with the GNU x86-64 AVX hardware results, including special values.
Tests cover exact unaligned guest memory, RIP-relative addressing,
split/short/unreadable operands, reserved encodings and untouched
status flags. CPU remains 39% and recompiler 98%: this corrects
and extends the existing rounding family across engines, without
general MXCSR or another execution stage. Exact weighted
development remains 54.64%.

### Movable global-memory object review

The eight GlobalAlloc-family imports add a separately owned bounded
global object ledger. Fixed handles remain pointers, while movable
handles retain a nonrecycled identity even when their backing relocates
or is discarded. Discarded zero-byte objects hold no mapping and can
be revived by reallocation; positive locks forbid discard. Checked
lock counters are distinct from backing ownership. GlobalUnlock
returns true for a fixed object and for a still-locked movable
object; the last movable unlock returns false and clears last error.
Foreign, interior and stale mappings cannot be freed or claimed by
this family. The deterministic backing allocator preserves the
logical prefix, zeros growth and retains original objects on failure.

Six [regressions](../tests/test_global_memory.py) exercise a 2,048-step
independent object/first-fit ledger, every lock count through 255,
512-object exhaustion including discarded objects, fixed/relocated
and revived memory, cross-family and stale replacement failures,
and repeated actual Win64 IAT slots across all four CPU selections.
See the [bounded ABI and explicit exclusions](execution-model.md#global-memory-objects).
Kernel/services rises from 46% to 47%: this is the first modeled
allocation class whose stable handle is independent of its backing
pointer, including counted locking and discard/revival lifetimes.
It does not implement a host clipboard, shared memory or all
Win32 allocators. Exact weighted development rises from 54.64%
to 54.79% (0.15 points).

### Surround PCM source admission review

The synthetic audio endpoint now admits interleaved six- and eight-
channel signed-16 PCM. A fixed documented channel matrix folds
front, center and same-side rear/side inputs into the existing stereo
storage, omitting LFE. Sum in Q16, round once per stereo component
(ties away from zero), then saturate to s16 before resampling or
voice routing. Four new untagged and four tagged imports snapshot
the full source spans, retaining the existing loop or full-QWORD tag
conventions and mixed-format FIFO/completion accounting.

Six [regressions](../tests/test_audio_surround.py) contrast 8,392
seeded/directed mixed-channel numeric frames plus isolated channel
boundaries with an independent rational matrix; compare mixed
1/2/6/8-channel queues through all three resampling modes at six
rates against preprojected stereo data; check exact and failed
source spans, limits, tag/loop behavior and authored guest calls
on all four CPU selections. No host output or protected audio
content is used. Audio rises from 29% to 30% for the first
multichannel source layout. The endpoint remains stereo, not a
surround renderer, sound-card implementation, codec or native
XAudio2 device. Exact weighted development rises from 54.79%
to 54.82% (0.03 points).

### First packed RDNA 2 half arithmetic review

V_PK_FMA_F16, V_PK_ADD_F16 and V_PK_MUL_F16 now decode the actual
GFX10 VOP3P encoding and execute independent half operations on
both halves of each active vector lane. Each output chooses its
own register source halves and input sign flips. The existing
exact half arithmetic and single-rounded fused operation supply
the two packed results; all input words are snapshotted before
the simultaneous destination write. Inactive lane words and
VCC/SCC remain unchanged. The bounded decoder accepts ordinary
VGPR/SGPR selectors with at most two distinct scalar sources.
Literal/inline/special operands, clamp, other packed opcodes
and nonzero unused source/negation fields remain unsupported.

The field mapping follows LLVM 19.1.7's
[VOP3Pe and VOP3Pe_gfx10 definitions](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/llvm/lib/Target/AMDGPU/VOPInstructions.td)
and [GFX10 opcode definitions](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/llvm/lib/Target/AMDGPU/VOP3PInstructions.td),
cross-checked against the [RDNA 2 ISA](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content).
In particular, the high-source selectors are instruction bits
59, 60 and 14 for sources 0, 1 and 2, respectively, consistent
with the inherited LLVM encoding fixtures. No physical GPU
execution is claimed.

Six [regressions](../tests/test_rdna_packed_half.py) contrast all
65,536 half patterns in both halves for each opcode and every
one of 4,608 relevant source-selection/negation combinations
(147,456 packed lane results), including exact fused-only
cancellation, aliases, independent masks, scalar words, invalid
formats, instruction boundaries and an authored two-channel
packed gradient on all four CPU selections. GPU rises from
82% to 83% for the first independently routed packed math
format; this is not full FP16 mode, hardware scheduling or a
complete shader pipeline. Exact weighted development rises
from 54.82% to 55.07% (0.25 points).

### Explicit virtual file read-rights review

CreateFileA/W now accept the modeled FILE_READ_DATA and
FILE_READ_ATTRIBUTES bits independently or combined with each
other or GENERIC_READ. Read, seek and immutable mapping
require the data right; GetFileTime requires the independent
attribute right. Zero access retains the existing synthetic
metadata/size queries without data access. On directories the
same low bit grants listing, not stream reads, and the explicit
BACKUP_SEMANTICS opt-in is still required. Same-access aliases
retain both rights and shared cursor identity. Unsupported
access bits fail before allocating; this does not add a host
permission model, sharing locks, write access or security
descriptors.

Six [regressions](../tests/test_vfs_access.py) cross all eight
accepted masks in flat/tree and A/W paths, 4,096 seeded
open/alias/read/seek/close ledger steps, exact output spans,
directory listing/attribute separation, unsupported access
bits and repeated actual Win64 imports in all four CPU
selections. Storage remains 5% and kernel/services 47%:
this refines read rights on existing immutable virtual files
rather than introducing a new backed storage format. Exact
weighted development remains 55.07%.

### Narrow element transfer review

The complete legacy and VEX.128 66 0F3A element-transfer subset
(PEXTRB/W/D/Q, EXTRACTPS, PINSRB/D/Q and INSERTPS) now has shared
decoded interpreter/Python JIT behavior and direct native execution.
The new INSERTPS selects a source dword only for a register operand,
always reads exactly m32 for a memory operand, selects its destination
lane, then applies the four zero-mask bits. Extraction zero-extends
the GPR destination at the correct width while memory receives just
the lane bytes. Correct native qword indexing uses the low immediate
bit and never shifts by 64. Legacy insertion preserves the upper
YMM half; VEX.128 merges its explicit first source and clears the
upper half. Read or write spans are complete and checked, including
RIP-relative after imm8. Flags are unchanged.

The former nonstandard VEX aliases for variable blends at 0F3A 10/14/15
are removed: the real 14/15 map entries are VPEXTRB/W, and variable
blends use 4A/4B/4C. A former incorrect native VEX.128 19 extraction
is rejected instead of masquerading as EXTRACTPS (real opcode 17).
All narrow transfers reject VEX.L=1 and extraction requires encoded
vvvv=1111. The existing interpreter blend tests now use the public
opcodes.

Six [regressions](../tests/test_lane_transfer_3a.py) contrast all 256
controls and 64 seeded raw-word groups for each of the eighteen
forms with separate byte-level reference, including 11,520 GNU
x86-64 hardware results on the exact guest instruction bytes.
They exercise register/memory operands, exact RIP-relative and
invalid spans, GPR extension, INSERTPS source/destination aliases,
nonstandard/reserved encodings, and all four CPU selections.
The targeted native suite also passes undefined-behavior sanitization.
CPU rises from 39% to 40% for the newly modeled INSERTPS pair and
corrected/completed public extraction/insertion family; recompiler
remains 98% and no new full AVX, x87, allocation stage or MXCSR
support is claimed. Exact weighted development rises from 55.07%
to 55.19% (0.12 points).

### Movable local-memory object review

The existing LocalAlloc family now admits movable and discarded
objects through the same bounded allocation mechanics as GlobalAlloc,
but with a separate arena, identity range and live quota. Fixed local
objects, including thread-description snapshots, still use their
backing pointer as handle and retain the original fixed unlock error.
Movable handles survive permitted reallocation, explicit unlocked
discard and revival; counted locks, exact live pointer conversion,
old-payload retention on failure and cross-family rejection are shared
without sharing object state.

Six [regressions](../tests/test_local_movable.py) check 2,048 seeded
ledger steps, all 255 lock counts, the mixed fixed/discarded local
quota, independent global objects, stale/foreign mappings and failure
retention, plus repeated authored Win64 IAT slots on all four CPU
selections. Existing fixed local, global and thread-description tests
remain in the suite. Kernel/services remains 47%: this extends the
already modeled stable-handle allocation class to the second Win32
family, rather than adding a new allocation mechanism or host heap.
Exact weighted development remains 55.19%.

### Packed-short arithmetic and extrema review

Expand the register-only GFX10 VOP3P subset from three half arithmetic
operations to all nineteen base packed-short opcodes 0–18. Fourteen
integer forms independently wrap each half, including signed/unsigned
MAD, MUL_LO, ADD/SUB, reverse logical and arithmetic shifts with
low-nibble counts, and signed/unsigned MIN/MAX. The two FP16 extrema
apply the existing signed-zero and NaN payload selection policy.
Each output half retains independent source routing, and FP16
extrema honor independent input sign flips. Full register snapshots
keep aliasing deterministic; only EXEC-active whole words publish.
Integer negation and clamp remain explicitly rejected instead of
being interpreted as FP16 sign or saturation. No dot/mixed precision
or native GPU execution is claimed.

Six [regressions](../tests/test_rdna_packed_short.py) compare 10,752
directed and seeded input groups for each integer opcode, all 65,536
half patterns and directed NaN pairs for each new FP16 extrema opcode,
832 relevant selection/negation combinations, destination aliases,
masks, scalar sources, rejected encodings and actual synthetic PE
gradient output across all four CPU selections. The AMD RDNA 2 ISA
and pinned LLVM GFX10 TableGen agree on the opcode assignments.
GPU rises from 83% to 84% for the newly modeled packed integer
arithmetic and full base opcode coverage within the explicitly
register-only, unclamped envelope. No full hardware instruction
coverage, scheduler or commercial title is demonstrated.
Exact weighted development rises from 55.19% to 55.44%.

### Named virtual extent and descriptive storage geometry review

The read-only virtual namespace now exposes GetCompressedFileSizeA/W
for existing files without opening a new handle. The reported extent
matches FileCompressionInfo and the existing logical file size, with
a zero high DWORD and checked optional output. Name resolution is
complete before any write, even to the name itself. Invalid paths,
directories, absent leaves/parents and invalid outputs retain the
failure sentinel and precise synthetic last-error conventions.
FileStorageInfo (16) and FileAlignmentInfo (17) add exact fixed
28- and 4-byte records for live file/directory handles. The former
declares one fixed aligned 512-byte descriptive geometry; the latter
declares byte-buffer alignment, consistent with the existing
unaligned buffered reads. Neither introduces actual disk sectors,
cluster allocation, writes, compression or host access.

Six [regressions](../tests/test_vfs_storage_metadata.py) exercise
4,096 seeded named lookups across flat and tree namespaces,
metadata/data access masks, shared handles, exact records and
invalid spans including split mappings and the address-space end,
alias-safe name buffers, failure retention, and repeated authored
Win64 IAT calls across all four CPU selections. Kernel/services
remains 47% and storage 5%: these are additional queries over the
already modeled immutable store, not new media or storage semantics.
Exact weighted development remains 55.44%.

### Whole-lane AVX transfer consistency review

The six existing VINSERTF128/VINSERTI128, VEXTRACTF128/VEXTRACTI128
and VPERM2F128/VPERM2I128 forms now share one decoded Python JIT
helper and one direct native handler. Inserts read exactly m128,
permutes m256 (even for both zero controls), and extracts preflight
the entire m128 destination before writing either qword. All require
L=1 and W=0; extraction requires encoded vvvv=1111b. Register
source aliases are snapshotted before publication, extraction to XMM
clears its upper YMM half, and flags remain unchanged. The six
[regressions](../tests/test_vex_lane128.py) check every immediate,
64 seeded raw-value groups per form, both register and memory routes,
destination/source aliases, exact unaligned RIP-relative operands,
short, split and wrong-permission spans, reserved encodings and
3,840 exact AVX2 hardware results on GNU x86-64.
CPU remains 40% and recompiler 98%: this corrects already modeled
forms and avoids re-decoding them in the Python JIT, rather than
adding a new architectural family. Emitted blocks still delegate.
Exact weighted development remains 55.44%.

### Planar signed-16 source layout review

The synthetic audio endpoint now accepts independent signed-16 stereo,
5.1 and 7.1 planes through twelve named tagged/untagged submit and
queue imports. The pointer table and each nonzero channel address
must describe one complete readable span. Unaligned and aliased
planes are supported; a short, split, inaccessible or overflowing
plane, including the omitted LFE, rejects submission before the
clock or FIFO changes. The admitted data is snapshotted, interleaved
and passed to the existing single-round stereo projection. Source
frame counts, loop rules and tag/completion semantics are unchanged.

Six [regressions](../tests/test_audio_planar.py) check 12,288 seeded
numeric source frames and directed channel boundaries, mixed planar
and interleaved queues across six rates and three resampling modes,
all twelve imports and tag/loop behavior, source aliases and mutation,
invalid table and channel spans even when adjacent, maximum capacity,
and authored Win64 imports across all four CPU selections.
Audio remains 30%: the independent source layout is new, but the
normalization, mixer and output model are unchanged. No hardware
or codec support is introduced. Exact weighted development remains
55.44%.

### Extended virtual search review

FindFirstFileExA/W now route both standard and basic information levels
through the existing exact 320-/592-byte records. The name-match
operation shares the existing wildcard and path rules, while the
directory-only operation selects immediate directory entries before
narrow conversion. The optional large-fetch advice does not change
the bounded snapshot or cursor. The fifth filter pointer must be null,
and the sixth low-DWORD flag slot is checked; unsupported info levels,
search modes and flags fail before handle allocation or output writes.

Six [regressions](../tests/test_vfs_find_ex.py) exercise every supported
combination in flat/tree and ASCII/UTF-16 mode, directory-only ordering,
unrepresentable narrow entries and shared continuation, rejected flags
and filter pointers, exact and invalid record spans including split
mappings and address-space end, 4,096 seeded interleaved search ledger
operations, and repeated authored Win64 IAT entries with both stack slots
across all four CPU selections. The kernel/services estimate remains 47%
and storage 5%: this extends enumeration of the same immutable namespace,
not a new storage model or physical disk. Exact weighted development
remains 55.44%.

### Packed integer saturation modifier review

Six existing register-only packed-short integer forms now also
accept CLAMP: V_PK_MAD_I16/U16, V_PK_ADD_I16/U16 and
V_PK_SUB_I16/U16. The exact widened result of the selected halves is
saturated once to the relevant signed or unsigned 16-bit range
before truncation. No product-only saturation or carry between
halves is introduced; unclamped encodings retain modulo arithmetic.
Independent half selectors, scalar source budgets, aliases, EXEC
and unchanged SCC/VCC follow the existing packed-word rules. Other
clamp forms (including FP16), integer sign modifiers and nonregister
inputs remain outside the modeled subset.

Six [regressions](../tests/test_rdna_packed_clamp.py) exercise every
65,536 short pattern per opcode with permuted partners, 8,195
directed and seeded input groups, signed multiply-add cancellation,
all 192 live selection combinations across the six opcodes, scalar
inputs, masks and destination aliases, reserved encodings and a
synthetic saturated two-channel gradient across all four CPU
selections. AMD RDNA 2 sections 6.5/6.7 and the LLVM GFX1030
instruction syntax describe the saturation behavior and accepted
forms respectively. GPU remains 84%: this adds a modifier to an
already modeled arithmetic family, without physical GPU execution
or another pipeline stage. Exact weighted development remains 55.44%.

### AVX element permutation consistency review

The twelve VEX element permutation forms now use decoded Python JIT
operands and direct native execution. VPERMILPD corrects two
selector mistakes: its 256-bit immediate contains four separate
qword controls, and variable selection uses bit 1 of each qword.
VPERMILPS still selects lane-local dwords with two bits per element.
VPERMQ/VPERMPD select full-width qwords and VPERMD/VPERMPS use full
dword indices; the latter two obtain their index vector from vvvv.
Reject reserved L/W and immediate vvvv fields; preflight the complete
m128/m256 source before publication, including split mappings.
Register aliases are snapshotted, VEX.128 clears the upper YMM half
and flags remain unchanged.

Six [regressions](../tests/test_vex_permute.py) cover all 256 immediate
and variable-control groups, 64 additional seeded groups per form,
register and memory routes, source aliases, unaligned exact RIP-relative
spans, rejected prefix fields and 7,680 exact GNU x86-64 AVX2 hardware
results. Twelve targeted UBSan tests include the whole-half transfers.
CPU remains 40% and recompiler 98%: this corrects and consolidates
an existing architectural family, not a new ISA or emitted-block
compiler stage. Exact weighted development remains 55.44%.

### Synthetic held-key repetition review

The named XInput keystroke FIFO now has an explicit, initially disabled
virtual repeat policy. Two synthetic input imports configure and read
the checked initial delay and subsequent period. Timers belong to
each currently visible held key, and the same-key analog region does
not restart them. Script transitions precede same-tick repeats;
simultaneous repeats are ordered by slot and virtual key. Release,
disconnect and disable cancel timers; reenable starts a fresh delay.
Changing configuration synchronizes with the old policy before
restarting timers, while setting the identical policy preserves phase.
KEYDOWN|REPEAT records have the usual eight-byte layout; raw packets,
button edges and XInput state revisions are unaffected.

Six [regressions](../tests/test_xinput_repeat.py) compare exact edge
and repeat timing, independent analog and packet state, bulk jumps
including beyond the uint64 boundary and a saturating overflow count,
2,048 seeded scripted transitions across four slots with an independent
4,100-tick ledger, checked configuration and output spans, and authored
PE imports across all four CPU selections. The arithmetic catch-up
retains only the last FIFO-capacity events per key before merging,
not a proportional number of events for elapsed time. The input estimate
rises from 25% to 26% for the newly modeled timed event stage.
No native repeat timing, host input, physical controller or commercial
game is demonstrated. Exact weighted development rises from 55.44%
to 55.47%.

### SSE/AVX floating-point mask comparison review

The four legacy and six VEX scalar/packed single/double comparison
forms now share the complete value-level predicate table. Previously
VCMPPS/PD masked the immediate to three bits, silently selecting the
wrong predicate for upper AVX modes. Legacy CMPPS/PD retain their
three-bit selection; CMPSS/SD and VCMPSS/SD add the exact scalar mask
and merge semantics. VEX bit 4 selects the signaling variant, whose
value matches the corresponding quiet variant when exceptions are
not modeled. Both engines distinguish unordered inputs from less,
equal and greater before selecting a mask, including signed zeros,
infinities and either quiet or signaling NaNs.

Six [regressions](../tests/test_fp_mask_compare.py) cover all 256
immediates with all four relation classes in the scalar position,
seeded raw bits and subnormal/NaN/zero/infinity boundaries, distinct
and aliasing merge operands, exact RIP-relative source spans including
short, split and unreadable mappings, and rejection of scalar L=1.
The tests compare 34,560 register and memory vector results by
executing the same authored bytes on GNU x86-64 AVX hardware.
Decoded Python JIT and direct native execution cover all ten forms;
emitted blocks retain their existing delegation path. This completes
another value-level family within the existing SSE/AVX subset rather
than adding MXCSR, exception delivery, full SIMD or a new emitted
compiler stage. CPU remains 40%; exact weighted development remains
55.47%.

### Original PCM format metadata review

The synthetic mixer previously discarded the original admission format
when normalizing every buffer into stereo signed-16. Each checked
admission now attaches an immutable channel count, sample byte width,
integer/float encoding and interleaved/planar layout. These fields
travel with the buffer across the pending FIFO and promotion; they
are not keyed by tag and cannot be confused by duplicate tags.
Lookahead still reads normalized samples, and the original source
bytes are not retained. The source rate stays voice-wide.

A new 168-byte `GetVoiceSourceFormats` snapshot contains current
presence and pending count, followed by five checked records including
tag and frame length. Idle/unused records have all-zero bytes. The
query validates its handle and entire output before synchronization
and never consumes completion records. Six [regressions](../tests/test_audio_source_formats.py)
check all 17 source formats through tagged and untagged imports,
2,048 seeded mixed-format FIFO transitions, a long finite-loop
bulk/incremental comparison with pause and delay, invalid admission,
release and reuse, exact output spans and repeated authored PE imports
across the four CPU selections. Existing queue, rate and PCM tests
remain applicable. This enriches observation of the existing
normalized source pipeline without adding a mixer or hardware stage.
Audio remains 30%; exact weighted development remains 55.47%.

### Ordered virtual path lookup review

The read-only tree now supports checked SearchPathA/W with explicit
ordered virtual directory lists or a null list selecting only the
virtual current directory. Each candidate is an ordinary leaf with an
optional extension; complete path-list validation precedes lookup.
The result is a canonical, reopenable absolute file name with a checked
optional leaf pointer, shared with the existing lexical-path publisher.
Missing files and directories remain distinguishable; no directory
can match as a file, and no host search, registry/PATH lookup or module
loading is involved. Six [regressions](../tests/test_vfs_search_path.py)
exercise precedence, extension rules, 2,048 seeded lookup histories,
Unicode and narrow projection, NUL-inclusive capacity probes, exact
and faulting spans, aliased inputs and six-argument repeated PE imports
across the four CPU selections. This adds a lookup interface over the
existing immutable namespace rather than a new storage or kernel
execution stage. Kernel remains 47%, storage remains 5%, and exact
weighted development remains 55.47%.

### Masked vector memory access review

The native masked load previously read an entire operand before applying
a dword mask, and could not distinguish the integer qword encoding.
All sixteen VMASKMOVPS/PD and VPMASKMOVD/Q forms now use checked,
sign-selected element spans at both vector widths in decoded Python JIT
and direct native execution. Loads publish after all selected reads;
stores preflight all selected writes under the same deterministic guest
fault policy. Masked-off spans are never accessed; memory-only operands,
the floating W=0 restriction, independent integer W width selection,
aliases, upper-lane retirement, RIP-relative addressing and address
overflow are checked. Six [regressions](../tests/test_vex_masked_move.py)
cover every lane mask, 64 additional seeded raw groups per encoding,
sparse and invalid mappings, zero masks, aliased operands and reserved
forms. The exact guest bytes for 2,192 cases were also executed on
GNU x86-64 AVX2 hardware for valid mapped operands. Targeted UBSan
checks passed. This corrects the existing masked-memory family and
removes decoded/native delegation gaps, but does not add a new
architectural stage or full AVX exception/cache semantics. CPU remains
40%; exact weighted development remains 55.47%.

### Full-width vector products and mixed integer review

Three VOP3A-only dword product encodings now expose a full unsigned
low product and unsigned/signed high products. Eight additional
three-source forms provide shift-then-add, add-then-shift, shift-then-OR,
three-input addition, AND-OR, three-input OR and signed/unsigned low
halfword multiply-add into a full dword. Results wrap at 32 bits; shift
counts use the low five bits, and halfword MAD ignores the upper source
halves. The shared decoder checks both binary unused fields and all
unimplemented modifiers, scalar source slots, operand/literal boundaries
and active-lane publication. Six [regressions](../tests/test_rdna_integer_mix.py)
check the eleven byte encodings against LLVM 19.1.7 GFX10 fixtures and
AMD's public ISA, 6,120 mixed integer groups per opcode, every low
halfword pattern per MAD form, masks, aliases, scalar/inline/shared
literal selectors, invalid encodings and a two-channel authored texture
across the four CPU selections. No physical GPU execution is claimed.
GPU rises from 84% to 85% for the newly available independent low/high
full-width vector products and fused integer compositions, not for the
number of tests. Exact weighted development is now 55.72%; hardware
command streams, full shader execution and commercial titles remain
outside the demonstrated subset.

### Queued finite loop plans review

Previously every pending buffer became a one-shot at promotion, even
though the current buffer could have a finite source loop. Queue
admission can now attach an immutable half-open loop region and a
positive finite wrap count to the new buffer. Existing one-shot
admissions and the current-buffer control ABI retain their meanings.
The stereo and mono signed-16 guest imports consume an exact 24-byte
descriptor; a checked 128-byte observation exposes current remaining
wraps and each pending plan without consuming completion records.
Promotion transfers the plan with its own tag and original format.
Both resampling lookahead and bulk source traversal account for the
pending loop before crossing its tail, with arithmetic wrap counting
and unchanged rational phase/completion-boundary rules. Six
[regressions](../tests/test_audio_queued_loops.py) compare 2,048
seeded FIFO transitions with a frame ledger, independently expanded
finite sequences at five rates and three filtering modes, long bulk
and incremental advances spanning multiple planned loops and a rate
ramp, cancellation and repeated guest imports across four CPU
selections. Only inert numeric PCM test vectors are used. Audio rises
from 30% to 31% for this newly supported per-buffer scheduled playback
behavior; exact weighted development is 55.75%. No native audio API,
codec, sound card or commercial title is demonstrated.

### Process heap busy-inventory review

HeapValidate and HeapWalk are now opt-in queries of the existing
guest process/private heap tables. Validation checks the logical
size and exact owned backing of a single block or the whole ledger.
The busy-only walk produces a checked 40-byte Win64 record in
ascending guest address order, with requested size, no exposed
control structures and no hidden cursor. Independent callers can
continue from an exact currently live record; exhaustion, invalid
continuations and detected replaced backing are distinguishable.
It preserves the validation API's no-last-error rule and never
walks host heap metadata. Six [regressions](../tests/test_process_heap_walk.py)
cover independent cursors, zero-byte/shrunk allocations, stale and
replaced blocks, exact spans, 2,048 seeded allocation/reallocation/
free operations across three heaps and repeated PE imports across
four CPU selections. This is a diagnostic interface for an existing
allocator, not a new allocation or scheduling stage. Kernel remains
47%; exact weighted development remains 55.75%.

### Exact AVX/AVX2 broadcast family review

The previously partial broadcast implementation now includes
VBROADCASTI128 and all thirteen VBROADCASTSS/SD/F128 and
VPBROADCASTB/W/D/Q, VBROADCASTI128 widths in decoded Python JIT
and direct native execution. Scalar operations capture the exact
low lane and tuple operations require a complete m128 source;
all reject reserved W/vvvv fields and inappropriate vector widths
or tuple register sources. Both aliasing and floating special values
use raw bits, without conversion or flag changes. Six
[regressions](../tests/test_vex_broadcast.py) cover all low-byte
values, additional seeded vectors, aliases, exact unaligned RIP/SIB
memory spans, split/short/execute-only mappings and reserved encodings.
The same guest bytes for 7,680 register/memory cases were executed
on GNU x86-64 AVX2 hardware; targeted UBSan passed. This completes
another bounded vector-layout family and corrects backend coverage,
but does not add a new architectural stage or full AVX exception
support. CPU stays 40%; exact weighted development stays 55.75%.

### RDNA 2 bit-mask and wave32 population-count review

Six unmodified VALU encodings now cover XNOR, bit-mask construction,
population count and both wave-prefix count operations. The two
masked forms use fixed lane positions independently of EXEC, with
the high half empty in wave32; all results wrap at 32 bits and
preserve SCC, VCC and inactive lanes. Six
[regressions](../tests/test_rdna_bit_counts.py) use published GFX10
bytes, 4,160 seeded/directed pairs per encoding, all 1,024 mask
width/offset pairs, every single-bit prefix position with sparse
masks, scalar and alias sources, reserved encodings and a 32-pixel
guest texture across four CPU selections. This extends the existing
integer wave subset, without adding a hardware scheduling or wave64
stage. GPU stays 85%; exact weighted development stays 55.75%.

### Format-complete finite loop admission review

The existing finite-loop admission descriptor now applies to replacement
and queueing for all seventeen PCM source layouts, including planar stereo
and surround. Thirty-four named imports share the exact 24-byte plan and
complete source snapshots; the original two queue names retain their ABI.
Replacement synchronizes old playback, discards pending/current work without
false completions, and preserves controls and history. Queue plans and
source metadata move with their own buffers. Six
[regressions](../tests/test_audio_loop_formats.py) exercise every import,
204 expanded numeric playback comparisons (17 layouts, four rates, three
resampling modes), 2,048 seeded mixed-format replacement/FIFO transitions,
nonfinite samples and invalid descriptor/plane spans, and repeated authored
PE imports across four CPU selections. This completes admission coverage
within the existing mixer and finite-loop stage rather than adding a new
audio pipeline stage. Audio remains 31%; exact weighted development remains
55.75%. No codecs, sound hardware, native audio or commercial titles are
demonstrated.

### Packed VEX shuffle span and backend review

The twelve packed VEX shuffle forms now share one direct decoded
Python JIT operation and a single native dispatcher. Native memory
sources require a complete m128/m256 span in one readable mapping,
rather than accepting qwords from distinct adjacent mappings.
Raw selection, independent 128-bit groups, reserved unary vvvv,
ignored W, upper-half clearing and source aliases remain explicit.
Six [regressions](../tests/test_vex_shuffle_exact.py) cover all
256 control patterns and 64 seeded cases per form, register/memory
routes, raw floating special values, high registers, direct JIT
execution without re-decoding, exact unaligned RIP/SIB and invalid
short/split/execute-only operands. The same bytes executed 7,680
shuffle instructions on GNU x86-64 AVX2 hardware; targeted UBSan
also passed. This improves backend and memory semantics inside
an existing vector layout family, not a new ISA stage. CPU remains
40%; exact weighted development stays 55.75%.

### Process-local handle count review

GetProcessHandleCount now publishes a checked DWORD for the current
synthetic process, counting live issued thread, ordinary wait-object,
Toolhelp, file/directory, mapping and search references across the enabled
tables. Aliases count separately, thread completion registrations do not,
and a mapped view or pseudo-handle is not another issued reference.
Exiting a worker does not close its handle. Six
[regressions](../tests/test_process_handle_count.py) cover an independent
4,096-step mixed reference ledger, named aliases, close and exit
lifetimes, exact output spans, optional tables and repeated named PE
imports across four CPU selections. This adds an accounting query over
existing object families, not a wider object manager or host enumeration.
Kernel remains 47%; exact weighted development stays 55.75%.

### Promoted single-source wave operations review

Eighteen additional unmodified VOP3A encodings accept the existing
ordinary VOP1 move, integer/FP32 and byte conversions, FP32 rounding
and dword bit operations. The two previously supported half conversions
share this decoder and the existing lane ALU. Unused sources and
modifiers remain rejected; e64 accepts the checked mask, scalar,
vector, inline and literal selectors, with inactive destinations
and SCC/VCC preserved. Six
[regressions](../tests/test_rdna_unary_e64.py) contrast the published
LLVM 19.1.7 bytes, 4,096 directed/seeded words per new form in each
encoding (147,456 lane results), flags, high registers, aliases,
literal/operand boundaries and a two-channel guest texture across
four CPU selections. This extends binary encoding coverage within
existing arithmetic rather than adding a shader scheduling stage.
GPU stays 85%; exact weighted development stays 55.75%.

### Scalar MOVBE and CRC32 review

The six MOVBE memory load/store widths and the F2 CRC32 byte,
word, dword and qword sources now execute directly in the Python
JIT and native dispatcher. MOVBE includes real 16-bit writes;
CRC32 no longer complements the raw instruction accumulator and
handles the independent 66 override, high-byte registers without
REX, zero-extending destination and aliased sources. Six
[regressions](../tests/test_movbe_crc32.py) cover 5,760 directed/seeded
results (18 encoding/routes), also executed as exact instruction
bytes on GNU x86-64 hardware, raw and conventional complemented
CRC witnesses, flags, high registers, RIP/SIB addresses and exact,
short, split and permission-constrained operands. The emitter
delegates these scalar instructions. This corrects and extends
two existing operation families, not a new architectural stage.
CPU remains 40%; exact weighted development stays 55.75%.

### Independent PCM playback-window review

Two checked generic imports now select an independent half-open
playback interval from any of the seventeen original source layouts,
with an optional finite loop relative to that interval. The complete
source and descriptor are validated and copied before sync; discarded
samples are not carried into the selected buffer's cursor, seek,
lookahead, completion accounting or queue queries. The shared
mixer and old descriptor/query layouts do not change. Six
[regressions](../tests/test_audio_play_regions.py) compare all seventeen
layouts, 204 raw expanded playback references (four rates, three
resamplers), 2,048 seeded mixed-format histories against explicitly cut
buffers, nonfinite excluded samples and malformed source/descriptor
spans, alias and queue lifetime behavior and repeated authored PE
imports across four CPU selections. This adds explicit per-buffer
playback-window admission, rather than only looping over a whole
submitted source, so audio moves 31% to 32%, adding 0.03 weighted points.
Exact development becomes 55.78%; no hardware, codecs, native audio or
commercial titles are demonstrated.

### Process virtual-I/O accounting review

The read-only virtual file table now records successful guest
ReadFile completions and the actual published byte count, after
output/cursor publication. Both counters persist across aliases,
reopening files and worker exit, and saturate independently.
GetProcessIoCounters returns the exact six-QWORD layout; the other
four fields stay zero without invented host or asynchronous I/O.
GetThreadIOPendingFlag validates the issued thread identity and
returns a DWORD false for synchronous I/O. Six
[regressions](../tests/test_process_io_counters.py) exercise 8,192
seeded flat/tree read/seek transitions against an independent ledger,
failed publication, metadata and mapped-view exclusions, zero-byte
completions, saturation, process-wide worker accounting, exact output
spans and repeated authored PE imports across four CPU selections.
This introduces measured lifetime I/O accounting, not just another
static identity query. Kernel moves 47% to 48%, adding 0.15 weighted
points; storage remains read-only. Exact development becomes 55.93%.
No external files, asynchronous I/O or commercial titles are shown.

### Explicit wave32 register-lane transfer review

V_READLANE_B32 and V_WRITELANE_B32 now choose a fixed physical
lane using the low five selector bits, independently of EXEC
(including zero EXEC). The former transfers a VGPR lane into an
ordinary SGPR, the latter replaces only one lane with a uniform
scalar value. Both preserve SCC/VCC/EXEC; read snapshots an
aliased selector, write retains all other lanes. The bounded
two-word subset rejects unused fields, modifiers, literals and
unsupported special registers. Six
[regressions](../tests/test_rdna_lane_transfer.py) cover published
LLVM instruction bytes, 4,096 seeded reads and 4,096 writes with
dirty selectors and sparse masks, inline constants, high registers,
aliasing and invalid encodings, isolated grid and barrier-separated
workgroup registers, and a 32-pixel authored texture across four
CPU selections. This introduces direct arbitrary register-to-register
cross-lane transfer beyond first-active-lane selection and LDS memory
communication. GPU moves 85% to 86%, adding 0.25 weighted points.
Exact development reaches 56.18%; no physical GPU or wave64 scheduler
is demonstrated.

### Independent ADX carry-chain review

The four scalar ADCX/ADOX width forms now execute through the
interpreter, decoded Python JIT and direct native core. Both calculate
unsigned carries, with separate input/output CF or OF and all other
modeled flags preserved. ADOX is not the signed overflow of ADD.
66 is the ADCX opcode selector, not a word width; exact register or
memory source widths, aliases, high-register writes, final RIP/SIB
addresses and conflicting/LOCK prefixes are checked. Six
[regressions](../tests/test_adx_carry.py) compare 20,480 seeded/directed
register/memory results and flag records against the same GNU x86-64
hardware instruction bytes, independent interleaved chains, fault
retirement and invalid prefix handling. Targeted UBSan also passed.
The code emitter delegates these forms. This adds the distinct ADX
carry-chain family to the modeled scalar ISA without adding a CPUID
claim. CPU moves 40% to 41%, adding 0.12 weighted points. Exact
development becomes 56.30%.

### Raw synthetic dispatch cycle review

QueryThreadCycleTime and QueryProcessCycleTime now publish an exact
QWORD from existing independent thread dispatch histories, including
retained exited workers and closed-worker process totals. They exclude
idle jumps and external clock changes, and raw cycle counts saturate
independently of the scaled FILETIME records. Six
[regressions](../tests/test_cycle_time.py) exercise 4,096 seeded
scheduling/clock transitions, suspended and exited worker lifetimes,
counter saturation, exact/invalid output spans, time-accounting
coherence and repeated authored imports around a cooperative sleep
across all four CPU selections. The unit is a synthetic dispatch,
not a physical CPU cycle. This complements existing thread/process
accounting without adding scheduler behavior or a new resource model;
kernel remains 48%, CPU 41%, and exact weighted development 56.30%.

### VOP3A byte permutation and parity review

Two more unmodified GFX10 VOP3A encodings, V_PERM_B32 and V_XOR3_B32,
route arbitrary full-byte selection from two source dwords, sign-expand
any of their four halfwords, insert zero/ones, or compute three-input
bitwise parity. Six [regressions](../tests/test_rdna_byte_permute.py)
match the published LLVM encodings; all 256 selector values in each
position across all 16 sign patterns, all 38,416 combinations of
14 semantic selector classes, 4,096 seeded triples per form, directed
parity cases, source aliasing, sparse masks, reserved encodings and
a 32-pixel authored channel-reordering texture across four CPU
selections. Results use independent byte-table and parity oracles;
no physical GPU is claimed. These complement the existing integer
VALU and texture swizzle support without a new execution or resource
model. GPU stays 86%; exact weighted development stays 56.30%.

### Independent digital filtered projection review

The previously analog-only filtered controller view now has an
independent per-slot fourteen-button configuration with an exact
28-byte record. Each standard source independently routes to a
single standard destination or suppression; simultaneous sources
merge by OR and opaque raw bits pass through. The full map is
validated before the timeline advances; due script changes use the
old map and only changed visible filtered bytes generate a revision.
Raw/XInput state and history, key repeats, axis calibration and
motor output are untouched. Six
[regressions](../tests/test_input_button_map.py) cover all 16,384
digital source subsets under four configurations, many-to-one
transitions, 4,096 seeded four-slot changes against independent
packet ledgers, exact and invalid spans, and repeated authored
imports across four CPU selections. This adds an independent
digital projection alongside the existing analog calibration
without host controls or action generation. Input rises 26% to
27%, adding 0.03 weighted points; exact development is 56.33%.

### Original PCM region metadata review

The independent playback-window facility now preserves the original
source extent and selected half-open bounds as immutable metadata,
without storing discarded PCM or caller pointers. The checked
128-byte GetVoicePlayRegions record observes the current and four
pending slots at one output boundary, including ordinary full-buffer
admissions and repeated tags. Six
[regressions](../tests/test_audio_region_metadata.py) cover all
seventeen layouts, 4,096 seeded independent FIFO histories,
loop/rate/seek interactions, retirement, exact and invalid spans,
and repeated authored imports across four CPU selections.
This completes the metadata view of existing selected playback
intervals without a new mixer or device capability. Audio stays
32%; exact weighted development stays 56.33%.

### VEX sign-mask extraction review

The previously legacy-only register sign extraction now supports all
six VMOVMSKPS/PD and VPMOVMSKB AVX/AVX2 forms at both vector widths,
including extended registers and both legal prefix lengths. Only
the raw selected sign bits contribute to the zero-extended DWORD;
the source and all flags remain unchanged. The JIT handles decoded
operands directly and the native core rejects reserved vvvv and
memory forms without accessing data. Six
[regressions](../tests/test_vex_sign_mask.py) cover every source bit,
every low-byte mask, 64 additional seeded vectors per form, raw
floating encodings and 3,480 executions of the exact guest bytes
on x86-64 AVX2 hardware. Targeted UBSan is clean. This extends an
existing SIMD family without a new execution model; CPU remains
41%, exact weighted development stays 56.33%.

### Descriptive priority-boost control review

Four new opt-in Win32 queries/setters expose process-default and
per-thread disable-boost flags. Process changes replace all live
thread flags and initialize future workers; individual changes leave
the process default intact. Exited workers retain their prior value,
and closing a reference does not remove a live thread from the
process update. Exact DWORD queries, low-DWORD BOOL inputs and
last-error rules are checked. Six
[regressions](../tests/test_priority_boost.py) cover 4,096 seeded
process/thread transitions, lifetime and span boundaries, independent
scheduler state and repeated named imports across four CPU selections.
There is no dynamic priority policy or scheduling change; kernel
remains 48%, exact weighted development stays 56.33%.

### Independent narrow conversion and raw halfword pack review

Three more ordinary GFX10 VOP3A forms pack two full dwords to
saturated signed or unsigned shorts, or transfer two raw halfwords
without arithmetic. The integer conversion rule is consistent with
Mesa's documented NIR clamping and its pinned ACO selection, in
addition to AMD RDNA 2 and LLVM machine encodings. Six
[regressions](../tests/test_rdna_narrow_packs.py) cover all 65,536
representable patterns per form, boundary and 4,096 seeded pairs,
typed constants, literal and register aliases, masked retirement,
invalid encodings and three authored textures across four CPU
selections. No physical GPU execution is claimed. This extends
existing conversion and lane-packing behavior without a new
resource or execution model; GPU stays 86%, exact weighted
development stays 56.33%.

### Independent VEX bit-test execution review

All six VPTEST/VTESTPS/VTESTPD forms now share a decoded Python
JIT reduction with the interpreter. Native memory reads preflight
the entire m128/m256 in one readable mapping. Both complete vectors
and DF are unchanged; flags retire only after a checked read.
Six additional [regressions](../tests/test_vex_test.py) cover exact
register and memory encodings, both widths, aliases, flag consumers,
every physical bit, seeded operands, and short, split and
execute-only spans. The same 3,840 instruction encodings are exercised
with the GNU x86-64 AVX oracle. Emitted blocks still delegate.
This closes an existing path and memory-consistency gap, not a new
CPU execution class; CPU remains 41%, weighted development 56.33%.

### Independent signed dword saturation review

Two VOP3A-only signed add/sub operations extend the ordinary
integer ALU with optional widened-result saturation to the signed
dword range. The public AMD RDNA 2 descriptions and section 6.5
specify the signed saturation rule; exact unmodified and CLAMP
encodings match the pinned LLVM GFX10 instruction fixture.
Six [regressions](../tests/test_rdna_signed_clamp.py) cover 324
directed boundary pairs and 4,096 seeded pairs per form, additional
constructed endpoint cases, scalar and literal sources, aliases,
EXEC/flag preservation, reserved fields and authored textures on
four CPU selections. No physical GPU test is claimed.
This extends existing integer arithmetic without a new resource
or execution model; GPU remains 86%, exact weighted development
stays 56.33%.

### Independent ASCII environment projection review

Three A-suffixed environment calls now share the opt-in synthetic
wide environment. Strict ASCII input and output use byte counts;
unrepresentable results fail rather than replacing characters.
The same current-block transaction and earlier wide-copy lifetime
rules apply to both setters. Six [regressions](../tests/test_environment_ansi.py)
cover 2,048 seeded mixed A/W mutations, 1,024 seeded expansions,
exact byte spans and probes, invalid inputs, quota and pointer checks,
and repeated named imports across four CPU selections.
This extends an existing synthetic data service without a native
code page, ANSI block ownership, host access or process creation;
kernel remains 48%, exact weighted development stays 56.33%.

### Independent selective pending-buffer cancellation review

Two synthetic calls cancel an exact contiguous pending range or all
pending records matching a full-width tag. The synchronized current
record is excluded and survivors retain PCM, format, play bounds,
loop plan and FIFO order. Cancellation changes only future lookahead
and admission capacity, not prior rendered frames or completions.
Six [regressions](../tests/test_audio_selective_cancel.py) cover all
bounded ranges and matching subsets, 4,096 seeded mixed-format
histories against an independent retirement ledger, fractional and
area-filter lookahead, promotion at the clock boundary, malformed
requests, voice lifetime and repeated imports across four backends.
This is selective control of the existing synthetic queue, not a
new playback model, hardware or native audio API. Audio stays 32%,
exact weighted development stays 56.33%.

### Independent unsigned halfword add/sub review

Two VOP3A unsigned short arithmetic forms now use independently
selected operand/destination halves with wrapping or saturation
before truncation. AMD's OPSEL and CLAMP descriptions and the pinned
LLVM GFX10 byte fixtures and unsigned-saturation selection patterns
agree on these forms. Six [regressions](../tests/test_rdna_short_add_sub.py)
exercise all 65,536 halfword patterns per wrapping/clamping form,
all eight allowed selection controls with 4,096 seeded triples,
aliases, sparse EXEC, SCC/VCC preservation, scalar/inline/literal
sources, invalid fields and authored RGBA output through four
CPU selections. This is additional integer arithmetic within the
existing wave model, without physical GPU execution; GPU remains
86%, exact weighted development stays 56.33%.

### Independent scalar AVX arithmetic review

All fourteen scalar SS/SD arithmetic and square-root forms now use
the vvvv source's remaining XMM bits, and exact m32/m64 reads before
retirement rather than a full native vector read. Native scalar
square root and direct decoded JIT are included. Six
[regressions](../tests/test_vex_scalar_fp.py) cover 8,960 GNU x86-64
AVX byte executions against finite value and raw merge witnesses,
register aliases, exact unaligned RIP/SIB reads, missing/split/execute-
only spans, special-value policy, reserved length and preserved flags.
The existing deterministic arithmetic policy and emitted delegation
remain; no MXCSR model is added. This closes a correctness gap in
an existing CPU class, so CPU remains 41%, weighted development 56.33%.

### Independent no-alias path-name query review

Four A/W long/short name queries validate an existing virtual tree
identity and return its supplied spelling; no 8.3 aliases are made.
The documented no-alias fallback uses bounded exact byte/code-unit
counts, preserving directory context, cursors and handle inventory.
Six [regressions](../tests/test_vfs_path_names.py) cover 4,096 seeded
relative/rooted/current-directory lookups, Unicode and literal tilde
names, missing leaves/parents, malformed namespaces, exact output
spans and overlapping inputs, and repeated authored imports across
four CPU selections. This is further naming metadata in the existing
read-only tree, not additional storage allocation or native filesystem
behavior. Kernel stays 48%, storage 5%, weighted development 56.33%.

### Independent filtered analog routing review

A new exact six-byte configuration routes the calibrated source
axes into two trigger and four signed stick outputs, with clear
suppression, duplication and cross-stick selection. Negative selectors
perform saturating negation without wrapping the negative endpoint.
The projection only affects the optional filtered view; raw packets,
XInput state and keys, digital mapping and motors remain unchanged.
Six [regressions](../tests/test_input_analog_map.py) cover all 59,049
possible route records, every signed halfword inversion, source
calibration, 4,096 seeded four-slot transitions and packet histories,
due scripts and disconnected slots, exact checked records, and repeated
authored imports on four CPU selections. This adds an independent
analog configuration family, so input moves from 27% to 28% (0.03
weighted points); exact weighted development is 56.36%. No host input
hooks, physical hardware or commercial titles are involved.

### Independent packed AVX arithmetic review

All twenty-eight packed PS/PD arithmetic forms share a decoded
Python arithmetic helper. Native reads now require a single full
m128/m256 readable span, and packed square root requires encoded
vvvv=1111b with no independent first source. Exact aliases and
upper-half retirement remain intact. Six
[regressions](../tests/test_vex_packed_fp.py) cover 17,920 GNU x86-64
AVX byte executions against finite values, both vector widths,
W-ignored and short prefixes, alias snapshots, exact RIP/SIB
operands, short/split/execute-only memory and special-value policy.
No new configurable MXCSR or arithmetic execution class is claimed;
CPU remains 41%, weighted development 56.36%.

### Independent heap metadata review

Two Win32-shaped heap queries now expose descriptive standard-mode
information and exact Win64 summary records. The summary distinguishes
logical requested bytes from the actual owned padded backing; only
mapped backing counts as reserved in this synthetic arena. It is not
native page commitment. Corrupt ownership is rejected and the length
probe uses the real fifth guest argument. Six
[regressions](../tests/test_process_heap_summary.py) cover 2,048
seeded allocation/reallocation/free transitions across three heaps,
independent caps, zero-size allocations, retained shrink capacity,
bad record sizes and exact disjoint spans, stale ownership and repeated
guest calls on four CPU selections. This adds metadata within the
existing heap model and no allocator mode, host access or page
reservation; kernel stays 48%, weighted development 56.36%.

### Independent short integer extrema review

Six VOP3A signed and unsigned short min3/max3/med3 forms use
independent source half selection and a non-destructive destination
half write. AMD's documented opcode and OPSEL rules and the pinned
LLVM GFX10 byte fixtures include all six. Six
[regressions](../tests/test_rdna_short_extrema.py) cover all 65,536
halfword patterns per form, directed rank boundaries and 4,096 seeded
triples across all sixteen selection controls, aliases, sparse EXEC,
flag preservation, scalar/inline/literal sources, invalid fields
and authored RGBA output through four CPU selections. No new resource
or execution model and no physical GPU run; GPU remains 86%, exact
weighted development remains 56.36%.

### Independent scalar move review

Four scalar AVX opcode/prefix combinations cover register merge
in both encoding directions and exact m32/m64 loads and stores.
The independent merge source is used for both register forms; memory
loads clear all higher bits and memory forms reject reserved vvvv.
Six [regressions](../tests/test_vex_scalar_move.py) compare 2,560
raw transfers against exact GNU AVX guest bytes, including independent
sources, aliases, RIP/SIB addresses and short/split/permission spans.
Decoded Python JIT now handles these directly. No new instruction
class, resource or hardware model is claimed: CPU remains 41% and
weighted development remains 56.36%.

### Independent ASCII environment enumeration review

Two additional environment imports allocate and release exact,
read-only ASCII snapshots of the same live explicit environment.
All names and values must be representable, including for empty
blocks with two terminal bytes. The encoding-specific release
checks and existing 32-slot quota are shared with the wide copies.
Six [regressions](../tests/test_environment_copy_ansi.py) cover
129 block sizes, 2,048 mixed A/W mutations and a retained independent
snapshot ledger, full quotas, mapping replacement, invalid frees and
repeated authored imports on four CPU selections. No OEM code-page,
host environment or process behavior is added. Kernel remains 48%;
weighted development remains 56.36%.

### Independent pending loop edit review

A synthetic pending-only loop edit accepts a finite plan or clears it
using an exact descriptor. Selection follows synchronization and is
relative to the retained trimmed play interval; current playback and
other buffer metadata are not overwritten. Six
[regressions](../tests/test_audio_loop_edit.py) cover 4,096 mixed-format
FIFO transitions with an independent duration/completion ledger, all
short-range boundaries, exact descriptor failures, promotion and
inert numeric resampling against independently expanded sample vectors.
This extends existing finite-loop controls, not a new audio execution
class, codec or physical output. Audio remains 32%, weighted development
56.36%.

### Independent ASCII command-line review

The explicit process creation string has a separate permanent ASCII
projection, mapped lazily at its own exact read-only address. It never
uses a host code page, reparses the command line or consumes environment
copy slots. Six [regressions](../tests/test_command_line_ansi.py) cover
1,024 seeded strings, all nonzero ASCII bytes, the maximum bound, Unicode
rejection, quota and mapping ownership failures, unchanged environment
and PEB state and repeated authored imports across four CPU selections.
Kernel stays at 48%: this is another bounded process-data query, not
broader process creation or execution. Weighted development remains
56.36%.

### Independent packed VEX move review

Twenty-four packed move encodings now share the checked vector transfer
rules, adding the eight VMOVUPD/APD forms. The native engine preflights
one complete memory span before any qword transfers; all three engines
reject nonreserved vvvv. Six [regressions](../tests/test_vex_packed_moves.py)
cover 15,360 raw register/memory cases against independently expected
bytes and the same GNU AVX hardware instruction streams, alignment,
aliases, exact RIP/SIB spans, short and split mappings and unchanged
state on faults. CPU remains 41%, weighted development 56.36%: this
completes and corrects an existing instruction family, not a new
execution class.

### Independent short integer predicate review

The masked wave now has its first signed and unsigned 16-bit relational
comparisons, all six predicates at each signedness in VOPC and VOP3A
including CMPX. Six [regressions](../tests/test_rdna_short_compare.py)
cover 1,572,864 independently checked predicate decisions across every
short bit pattern with a permuted partner and dirty-high equal inputs,
4,265 directed and seeded pairs across both mask destinations and both
CMPX encodings, integer immediates, aliasing and a synthetic PE texture.
The 48 instruction encodings match pinned LLVM fixtures; ambiguous
floating inline selectors for this integer subset remain rejected.
This closes a distinct width gap in the bounded comparison model after
the short extrema, saturation and pack work: GPU 86% → 87%, weighted
development 56.36% → 56.61%. No real shader driver or commercial title
execution is established.

### Independent pending interval relocation review

A synthetic pending-only relocation permutes complete buffer records at
the synchronized boundary. Destination is the index in the remaining
FIFO after removal; original format, selected play geometry, finite loops
and tags travel with their PCM. Six
[regressions](../tests/test_audio_queue_move.py) cover all small ranges
and destinations, 4,096 seeded mixed-format histories with an independent
duration/completion ledger, five rates and three resampling modes against
independently preordered admissions, fractional lookahead after rendering,
promotion and repeated authored guest imports. This is a bounded queue
control, not a new audio execution class or physical output. Audio remains
32%, weighted development 56.61%.

### Independent packed wrapping and logical lane review

Fifty-two map-1 VEX forms at 128 and 256 bits share decoded Python
semantics, with native packed-double logical operations and complete
source-span preflight added. Six
[regressions](../tests/test_vex_packed_lanes.py) check 6,656 actual GNU
AVX2 hardware register/memory executions, wrapping and signed lane
comparisons, aliases, both prefix lengths, exact unaligned RIP/SIB
sources, rejected split spans and unchanged flags. This strengthens
existing vector families and backend agreement rather than a new broad
execution class. CPU stays at 41%, weighted development 56.61%.

### Independent synthetic memory status review

GlobalMemoryStatusEx now reports the bounded guest backing budget and
the clipped union of the mapped and reserved virtual-address inventory
as separate quantities. Six
[regressions](../tests/test_memory_status.py) cover exact 64-byte output,
full and very large configured quotas, 2,048 seeded reservation/mapping
ledger transitions, reserve/commit/decommit/release, clipped and
overlapping extents, padded heap/global/local backing and repeated
authored imports through all four engines. This is one descriptive
query within an existing service family; kernel stays 48%, weighted
development 56.61%. No physical memory or paging is emulated.

### Independent wave32 floating class review

The shader model can now select any of the ten IEEE-style floating
classes directly from raw bits, without using the relational ordering
path. Six [regressions](../tests/test_rdna_float_class.py) cover every
binary16 encoding with dirty upper bits, 65,536 seeded binary32 values,
all 1,024 class masks on representative edges, all six confirmed
wave32 instruction forms, alias and EXEC behavior, and an authored
class-selected texture across all four engines. The pinned LLVM GFX10
fixtures confirm ordinary FP32 and FP32/FP16 CMPX; ordinary FP16
destinations, FP64 classes and unverified modifiers stay out.
This new classification operation family closes a distinct scalar-mask
gap: GPU 87% → 88%, weighted 56.61% → 56.86%. No driver, physical GPU
or commercial title execution is established.

### Independent pending-region trim review

Pending PCM records may now be narrowed within their retained original
coordinates, preserving a contained finite loop and its repeat count.
Six [regressions](../tests/test_audio_queue_trim.py) cover short intervals,
all seventeen formats, five rates and three resampling modes, 4,096
seeded mixed-format ledger transitions, promotion and fractional
lookahead, invalid full-width arguments and repeated authored imports
through four engines. This extends an existing queue control family,
not a new audio execution class. Audio stays 32%, weighted development
56.86%. Previously discarded source bytes remain unavailable.

### Independent packed saturation and average review

Twenty VEX.66 forms for signed and unsigned saturated addition and
subtraction and upward-rounded unsigned averages now use direct decoded
Python execution; native integer lane-table memory operands require the
complete vector and the correct mandatory prefix. Seven
[regressions](../tests/test_vex_saturating_lanes.py) cover 5,120 actual GNU
AVX2 hardware register/memory executions, both vector widths and prefix
lengths, byte and word boundaries, randomized input, aliasing, exact
unaligned RIP/SIB sources, split spans throughout the native lane-table
inventory and invalid prefixes. This improves backend agreement in
existing arithmetic families rather than adding a broad execution class.
CPU remains 41%, weighted development 56.86%.

### Independent process-class metadata review

The current synthetic process can select six descriptive priority
classes. Toolhelp snapshots freeze the class base and each live thread's
base derived from its conventional relative level. Six
[regressions](../tests/test_process_priority_class.py) cover all 42
class/relative pairs, 4,096 seeded class and thread transitions, frozen
ANSI/W and thread records, closed/suspended/exited workers, rejected
arguments, independent processes, unchanged round-robin scheduling and
repeated authored imports through four engines with and without sync.
This extends existing descriptive thread metadata, not a preemptive
scheduler. Kernel remains 48%, weighted development 56.86%.

### Independent short multiply-add review

Two VOP3A short integer MAD instructions select each source half and the
destination independently, with optional saturation of the widened
sum after multiplication. Six [regressions](../tests/test_rdna_short_mad.py)
cover every 16-bit input pattern with independently permuted partners,
all sixteen selection controls and both clamp states, directed edges
and 4,096 seeded triples, aliases, EXEC and SCC/VCC preservation,
integer selectors, exact encodings and malformed modifiers, and
authored texture output through all four guest engines. This extends
existing integer multiply-accumulate and halfword-selection families
rather than a new broad GPU execution class. GPU stays 88%, weighted
development 56.86%. No hardware or commercial title execution.

### Independent controller filter-profile review

A combined per-slot profile atomically replaces the three existing
filter configurations at a synchronized boundary, with no intermediate
filtered packet. Six [regressions](../tests/test_input_filter_profile.py)
cover exact immutable records, individual API coherence, no-effect and
changed projections, due/disconnected scripts, 4,096 seeded four-slot
raw/filtered ledger transitions, invalid fields and spans before polling,
and repeated authored imports through four engines. This builds on the
existing synthetic calibration and routing family, not a new input
execution class. Input stays 28%, weighted development 56.86%.
No host input or action generation is introduced.

### Independent packed integer product and extremum review

Fifty VEX.66 forms for packed low/high/rounded and widening products,
signed word multiply-add, extrema, sign application and qword masks
now use direct decoded Python execution with shared interpreter helpers.
Native signed high-word multiplication extracts the product bits
without a signed right shift. Seven
[regressions](../tests/test_vex_products_extrema.py) cover 12,800 actual
GNU AVX2 hardware register/memory executions, both vector widths,
both map-1 prefix lengths, signed extrema and wrapping boundaries,
seeded inputs, aliases, exact unaligned RIP/SIB operands, rejected
spans and mandatory prefixes. Emitted VEX blocks still delegate.
This verifies backend agreement in existing arithmetic families, not
a new broad execution class. CPU stays 41%, weighted development 56.86%.

### Independent PSAPI main-module review

Three PSAPI module information/enumeration calls and three K32 aliases
expose the same single synthetic PE identity already used by the loader
list and Toolhelp. Six [regressions](../tests/test_psapi_module.py)
cover exact 24-byte MODULEINFO and eight-byte module handle layouts,
every supported filter and capacity boundary, mandatory size output,
disjoint complete spans, invalid process/module identities, 4,096
seeded bound image extents and entry RVAs, and actual named imports
repeated through all four guest engines at preferred and relocated
bases with and without the scheduler. No host or additional module
inventory is introduced. This is a new API view of existing loader
metadata, not a new loading mechanism. Loader stays 63%, kernel 48%,
weighted development 56.86%.

### Independent PCM playback-horizon review

A non-consuming snapshot provides the exact remaining rational source
distance and earliest output-clock drain boundary with current controls,
including the current cursor phase, finite queued loops, start gate and
quantized rate ramp. Paused and infinite outputs are explicitly unbounded.
Six [regressions](../tests/test_audio_playback_horizon.py) cover 1,024 seeded
mixed-format histories with independently integrated rate sequences and
actual terminal boundaries, maximum finite repeated queues whose source
units exceed a QWORD, idle/paused/infinite/fractional cases, edits of live
pending metadata, complete output spans and repeated authored imports
through four engines. This is a new observation of the existing synthetic
PCM playback model, not codec or native device support. Audio remains
32%, weighted development 56.86%.

### Independent narrow product and compact accumulator review

Eight signed/unsigned low/high 24-bit product encodings and the
compact signed-byte dot accumulator extend the existing integer
lane ALU. Six [regressions](../tests/test_rdna_product24.py) cover
65,536 low-half patterns with independently varying upper input
bits in each product form, every ordered byte pair in the signed
dot accumulator, 4,096 seeded full-word triples, exact encodings,
integer selectors and raw literals, destination aliases and
EXEC/SCC/VCC preservation, malformed modifiers and instruction
boundaries, and authored textures across all four guest engines.
This extends existing integer multiply and packed-lane arithmetic,
not a broad new GPU execution class; GPU stays 88%, weighted
development 56.86%. No hardware or commercial titles ran.

### Independent explicit UTF-8 conversion review

Two named CP_UTF8 conversion services permit direct counted and
NUL-terminated UTF-8/UTF-16LE conversions over the bounded guest
memory, including strict errors and deterministic replacement,
explicit UTF-16 code-unit counts, and checked size probes. Six
[regressions](../tests/test_text_conversion.py) round-trip every
1,112,064 Unicode scalar value with independent encoding arithmetic,
check malformed byte and surrogate sequences, size and flag errors,
exact spans and overlap, and use both the six- and eight-argument
entries through all four guest engines with and without thread services.
This is the first general text-codec API family (separate from
the existing ASCII environment and path projections). Kernel and OS
services advance 48% → 49%, lifting the fixed weighted estimate
from 56.86% to 57.01%. No host locale or additional code page is modeled.

### Independent packed interleaving and narrowing review

Thirty-two VEX packed interleave/narrow forms now share checked
interpreter and directly decoded Python JIT execution, including the
first eight VUNPCKL/HPS and VUNPCKL/HPD forms. The native structural
path preflights every complete readable vector span. Seven
[regressions](../tests/test_vex_pack_unpack.py) cover 8,192 actual GNU
AVX2 hardware register/memory executions with both vector widths,
both map-1 prefix lengths, unaligned sources, signed saturation
edges and raw floating bits, randomized inputs, aliases, exact
RIP/SIB and rejected spans/prefixes. Emitted VEX blocks still delegate.
This extends existing interleaving and saturation families rather
than a new broad execution class. CPU stays 41%, weighted development
57.01%.

### Independent virtual stream-search review

Two named Win32 stream-search imports expose the sole immutable
unnamed data stream without opening a file. Six
[regressions](../tests/test_vfs_find_stream.py) cover exact 600-byte
records and size/name agreement with handle metadata, empty files and
directories, Unicode tree identities, disjoint filename/stream
search types, shared bounded reference quota and nonrecycled handles,
4,096 seeded mixed search transitions, invalid pointer spans and
aliased input, and repeated authored imports through four engines
with guest process handle counting. This extends the existing
read-only stream metadata, not the storage model or alternate stream
support. Storage remains 5%, kernel 49%, weighted development 57.01%.

### Independent horizontal integer and magnitude review

Twenty VEX forms for pairwise horizontal word/dword sums and
differences, signed-word saturation, unsigned-by-signed byte
multiply-add and byte/word/dword absolute values use direct decoded
Python JIT with shared interpreter semantics. The native structural
path preflights the complete vector span, including unary operands.
Seven [regressions](../tests/test_vex_horizontal_integer.py) cover
5,120 actual GNU AVX2 register/memory executions across both vector
widths, signed minima and saturation, seeded lane patterns,
register aliases, exact unaligned RIP/SIB operands, rejected split
and short spans, and reserved mandatory-prefix and unary vvvv
encodings. Emitted VEX blocks still delegate. This extends
verification within existing arithmetic families, not a new
broad execution class. CPU stays 41%, weighted development 57.01%.


### Independent packed integer dot-product review

Six VOP3P signed/unsigned dot reductions at 16-, 8- and 4-bit
element widths use explicit dword addends and optional final dword
saturation, with canonical packed selectors. Six
[regressions](../tests/test_rdna_integer_dot.py) cover 65,536 short
patterns with varying partners, every ordered byte pair and every
ordered nibble pair at every nibble position, 4,096 seeded triples,
wide accumulation/cancellation, alias and EXEC/SCC/VCC behavior,
ordinary register slots, rejected modifiers and instruction
boundaries, and authored textures across all four guest engines.
This broadens the existing integer product/accumulator family,
not hardware execution or a new GPU subsystem. GPU stays 88%;
weighted development stays 57.01%. No physical GPU or commercial
title ran.


### Independent ordinal guest-text review

Four named length/comparison/search services extend the bounded
text API with raw byte and WCHAR lengths, literal numeric code-unit
ordering, first/last/prefix/suffix search and ASCII-only uppercase
projection. Six [regressions](../tests/test_text_ordinal.py)
cover every 65,536 raw WCHAR pattern, all 16,384 ordered ASCII
unit pairs, 4,096 seeded searches and exact unaligned code-unit
positions, embedded NULs/surrogates, maximum and split spans,
invalid input, and verified fifth/sixth-argument imports across four
guest engines with and without thread last error. No host code page,
full Unicode casing table, linguistic comparison or host strings
are introduced. This broadens the existing text family rather than
a new OS service class; kernel remains 49%, weighted development
57.01%.


### Independent synthetic mix-bus review

Four fixed stereo mix buses introduce the first intermediate routing
layer: each voice has an independent bus assignment, each bus has
an output-clock gain envelope, and the per-bus sum is attenuated
before the device-wide gain and one final saturation. Six
[regressions](../tests/test_audio_mix_buses.py) cover exact signed
rounding and cancellation, existing matrix/channel/master
composition, 1,024 seeded independent bus/voice/device ledger
transitions, route changes with queued/paused/delayed PCM,
release/reuse, absolute capture-window bulk advancement even on
empty buses, checked 24-byte snapshots and repeat named imports
across four engines. This is a new bounded mixing topology rather
than another observation of the previous single sum. Audio advances
32% → 33%, adding 0.03 points to the unchanged weighted estimate,
57.01% → 57.04%. No graph of arbitrary effects, codecs, physical
audio endpoint or real XAudio2 is introduced.


### Independent timed virtual motor review

A one-shot output request now has an independent absolute
microsecond deadline per controller, with exact chronological
expiration even over a bulk poll or while XInput output is gated.
Ordinary requests and disconnection cancel a deadline; the bounded
snapshot exposes the requested/effective pair together. Six
[regressions](../tests/test_input_vibration_schedule.py) cover
deadline/slot and script ties, gating and retargeting, disconnected
and silent requests, 4,096 seeded four-slot ledger transitions
including FIFO overflow and non-consuming capture, checked spans
and QWORD deadline boundaries, and authored named imports across
four engines. This is the first timed haptic-output control model,
separate from the immediate motor-level operations. Input advances
28% → 29%, lifting the unchanged weighted estimate from 57.04%
to 57.07%. No host input hook, physical feedback or hardware
capability is introduced.


### Independent virtual read-sharing review

Named A/W file and directory opens now enforce two-way read
sharing at their canonical identities. Attribute-only and
zero-rights opens remain independent; conflicting data/list opens
fail before allocation, and duplicate references retain the
original share restriction until last close. Six
[regressions](../tests/test_vfs_sharing.py) cover 4,800 combinations
of ordinary/metadata/list access and all two-open share masks,
canonical path aliases, independent child identities, one open
cursor shared by duplicates, surviving immutable mapping snapshots,
8,192 seeded flat/tree open/alias/read/seek/close ledger transitions,
and four guest engines with thread last-error reporting.
Two existing simultaneous-open path fixtures now request explicit
read sharing. This introduces the first read-share open-arbitration
model rather than another metadata projection; storage advances
5% → 6%, adding 0.06 points (57.07% → 57.13%). Kernel remains
49%. No write/delete opens, host filesystem or byte-range locking,
cross-process sharing or content-container format support is added.


### Independent horizontal floating-point AVX review

All twelve VEX HADD/HSUB/ADDSUB PS/PD forms now use direct decoded
Python JIT operands and one checked native lane-pair path, including
the previously missing native HSUB forms. Seven
[regressions](../tests/test_vex_horizontal_fp.py) exercise each width,
independent halves, register aliases, WIG and short prefixes,
exact RIP-relative/SIB readable spans, rejected split mappings and
reserved prefixes, and the existing deterministic special-value
policy. The 8,448 real AVX register/memory executions cover finite
directed and seeded cases, signed zero, subnormals and rounding ties.
This closes a direct execution gap inside the already modeled SIMD
subset; CPU remains 41%, recompiler 98%, and the weighted total
57.13%. No new MXCSR state, floating-point exception model or
hardware feature advertisement is introduced.

### Independent virtual file reopen review

The read-share model now supports independent regular-file reopens
at a live synthetic handle's immutable identity rather than resolving
a path against the current directory again. Six
[regressions](../tests/test_vfs_reopen.py) check all 3,200 combinations
of original/requested read rights and two share masks in flat/tree
mode, cursor independence across duplicates and changed directories,
rights reduction and mapping lifetime, invalid flags/typed handles,
shared capacity and monotonic allocation, and repeated authored
named imports across four engines. The scope is a deliberately
restricted subset of ReOpenFile (zero flags and no additional
rights). This extends the existing immutable read-sharing model
without new write, delete, directory-reopen or host storage
capability: storage remains 6%, kernel 49%, weighted total 57.13%.

### Independent fixed-zone calendar conversion review

Two named Win32 clock conversions now support caller-supplied fixed
minute offsets instead of only the permanently UTC local facade.
Six [regressions](../tests/test_fixed_zone_clock.py) compare all
2,879 allowed biases in both directions at two leap/century boundaries
(11,516 conversions), 4,096 seeded four-century calendar roundtrips,
minimum/maximum calendar boundaries, exact and aliased records,
disabled-transition semantics and repeated authored imports in all
four engines. The active synthetic time zone and elapsed clock
are unchanged. This adds an explicit conversion subset within the
existing clock model; kernel remains 49%, weighted total 57.13%.
No host localization, year-dependent/DST transitions or zone
database is modeled.

### Independent signed mix-bus matrix review

Every fixed stereo bus now has an independent signed 2×2 matrix
and output-frame envelope, composed with its gain before a single
rounding of each unclipped bus output. Six
[regressions](../tests/test_audio_bus_matrix.py) check signed
cross-mixing, distinct pre/post-sum rounding witnesses, 1,024 seeded
four-bus histories against rational arithmetic, the retained
96,000-frame numerical capture under bulk and incremental clocks,
checked exact records and repeated authored imports in all four
engines. The new combined snapshot does not change the existing
gain-only record. This extends the already modeled submix layer,
not a new audio backend; Audio remains 33%, weighted total 57.13%.
No music reconstruction, codec, host output or arbitrary effect graph
is introduced.

### Independent device matrix review

The complete synthetic stereo device mix can now be routed by an
independent signed 2×2 matrix envelope, composed with device gain
before one rounding of each unclipped bus sum. Five
[regressions](../tests/test_audio_device_matrix.py) cover post-sum
cross-mixing and single-round witnesses, 1,024 seeded independent
matrix/gain histories, exact 96,000-frame numerical capture under bulk
and incremental clocks, invalid record/argument atomicity and repeated
named imports across available guest engines. The combined 56-byte
snapshot preserves the existing 24-byte gain-only record. This extends
the already modeled synthetic stereo output layer; Audio remains 33%
and the weighted estimate remains 57.13%. No native device, codec,
host output, arbitrary effect graph or music reconstruction is added.

### Independent virtual keystroke batch review

The shared synthetic XInput FIFO now supports checked bounded selective
read and peek batches plus a non-consuming 32-byte occupancy and global
saturating loss snapshot. Five [regressions](../tests/test_xinput_keystroke_batches.py)
cover selective cross-slot removal and unchanged raw observations,
repeat overflow and disconnect/disable handling, 2,048 seeded ledger
transitions, rejected memory spans and sinks, and repeated authored
imports across all four execution engines. The named single-record API
and its errors are unchanged. This exposes existing virtual input
state rather than a new device model: Input remains 29%, weighted total
57.13%. No physical input or host hooks are introduced.

### Legacy virtual volume geometry review

GetDiskFreeSpaceW/A now projects the existing read-only volume into
one 512-byte sector per cluster, zero free clusters and a checked
rounded aggregate extent; the exact logical-byte capacity API is
unchanged. Four [regressions](../tests/test_vfs_cluster_geometry.py)
cover root-only aliases and tree opt-in, atomic four-DWORD writes,
overlap and rejected spans, empty and maximum trees, sector boundaries,
1,024 seeded inventories and a fifth guest argument across all four
execution engines. This is another description of the existing
logical volume, not a new disk or allocation model. Storage stays 6%
and weighted development 57.13%.

### Signed vector field review

The unmodified V_BFE_I32 form completes the existing unsigned/signed
three-source bitfield pair. The lane result uses the low five bits of
both selectors and extends the sign of the last actual source bit,
returning zero for zero width. The existing V_BFE_U32 behavior is
unchanged. [Ternary regressions](../tests/test_rdna_ternary.py) follow
an independent bit-string reference and cover 65,536 directed lane
results (every offset/width pair with one-hot/complement input),
dirty high bits, aliasing, masks, constants, malformed encodings and
an authored guest across the four engines. This extends an existing
ALU family rather than a new GPU stage. GPU remains 88%; weighted
development 57.13%. No physical GPU result or new scheduler.

### Bounded PE resource metadata review

The parser, inspector, preflight and execution admission now understand
the conventional three-level resource hierarchy. A bounded metadata
walker validates name/ID ordering and relative offsets, counts,
alignment, nonoverlapping structural records and file-backed leaf spans.
Five [regressions](../tests/test_pe_resources.py) cover exact descriptors,
shared UTF-16 name records, malformed ranges and hierarchy, inert authored
resources with ordinary entry execution across all four engines, and a
metadata-only CLI; no resource payloads are exported. This is the first
resource-directory admission, not a resource service or payload decoder.
Loader 63% → 64%, adding 0.06 weighted points (57.13% → 57.19%).
Boot/security remains out of scope; no compatibility claim.

### Module-local resource lookup review

The opt-in module service set now makes the validated authored PE
resource hierarchy queryable by numeric, exact string or `#ID` names.
Explicit language selection and deterministic module-local default
selection yield stable relocated descriptor handles. SizeofResource
reads frozen lengths, LoadResource and LockResource check already
mapped readable bytes without allocation, decoding or copying.
Five [regressions](../tests/test_resource_info.py) cover A/W and ID
aliases, independent language selection, zero-size and missing entries,
rejected names/handles/spans, stable metadata and authored guest calls
on all four engines at both preferred and relocated bases.
This is the first checked module-local resource service family.
Loader 64% → 65%, adding 0.06 weighted points (57.19% → 57.25%).
The one-decimal CLI and badge still display 57.2% under the existing
formatting rule; no host files or commercial compatibility.

### PSAPI name projection review

The previously admitted single-image module inventory is now also
queryable by four named PSAPI A/W calls and their K32 aliases. The
bounded synthetic names, current-process identity, null or exact
module handle, low-DWORD capacity and exact terminated prefixes are
checked independently of host files and processes.
Four [regressions](../tests/test_psapi_names.py) cover all aliases,
truncation, invalid handles and spans, the address ceiling, and
authored imports at both preferred and relocated bases.
This extends existing single-module metadata, not another loader or
kernel capability: loader stays 65%, exact weighted progress remains
57.25% (57.2% displayed).

### Coherent four-slot input observation review

The new synthetic device snapshot samples the guest clock once,
applies due scripted changes, and publishes all four slots' raw,
filtered and XInput state projections in one checked 400-byte record.
Independent packet revisions and last-transition ticks are retained,
including disconnected identities; the header describes the observation
tick, connection mask and XInput enable state. No history is consumed.
Five [regressions](../tests/test_input_device_snapshot.py) cover an
advancing clock, independent calibration/gating and disconnects,
1,024 seeded four-slot transitions, exact guest spans and repeated
authored imports on the four execution engines. This extends observation
of the existing scripted device, not a new peripheral or host driver:
input stays 29%, exact weighted progress remains 57.25% (57.2% displayed).

### Directed vector conversion and interpolation offset review

Three more ordinary vector conversion operations are available in
compact and promoted VOP3A form: signed FP32-to-I32 nearest with
ties toward positive infinity, signed floor conversion and the
signed four-bit interpolation offset to exact binary32. They retain
the synthetic saturation/NaN policy and EXEC-only publication.
Five [regressions](../tests/test_rdna_directed_convert.py) cover
public encoding bytes, 24,576 directed lane results with an
independent rational reference, boundary/tie and nibble witnesses,
alias and mask effects, invalid decodes and authored textured draws
in all four engines. This fills existing arithmetic coverage, not
another hardware pipeline: GPU stays 88%, exact weighted progress
remains 57.25% (57.2% displayed).

### Explicit empty-directory manifests

The opt-in Python tree now accepts a finite manifest of up to 32
relative directory names, including leaves with no file payload.
All implied prefixes participate in the existing immutable namespace.
Explicit canonical duplicates, root declarations, file/ancestor
collisions and malformed/deep paths fail before guest execution.
File IDs are unchanged; directory IDs are deterministic over the
combined sorted namespace. Empty directories have metadata and
current-directory identity, but no file stream or child records.
The volume still counts only supplied file bytes; no host traversal,
writes, filesystem format or virtual disk is added.
Four [regressions](../tests/test_vfs_explicit_directories.py) cover
metadata, empty enumeration, the depth and count limits, stable IDs
over maximum-size permuted manifests, and authored imports on all four
engines with and without file payloads. Storage remains 6% and total
57.25% (57.2% displayed): this extends the existing immutable tree,
not a new storage system.

### Additional stereo planar PCM widths

The independently stored stereo planes now accept unsigned 8-bit,
signed 24-/32-bit and finite binary32/64 samples, as well as the
existing s16 format. The same 30 named submit/queue, tagged and finite
loop imports and the generic region descriptors admit those five
layouts, retaining the original width, encoding and planar metadata.
All complete source spans and float samples are checked before
synchronizing, even outside a selected playback interval. Source
bytes are snapshotted and interleaved exactly before the existing
s16 projection; surround remains signed-16.
Four [new regressions](../tests/test_audio_planar_widths.py) compare
20,480 seeded stereo frames and directed float rounding/clipping,
verify rejected full-plane spans and nonfinite tails, and exercise
generic region and named looped authored PE imports on all four engines. The shared
22-format regression ledger also covers named imports, mixed queues,
finite loops, trim and resampling horizons. Audio remains 33% and
the weighted estimate 57.25% (57.2% displayed): new admission layouts,
not a new mixer, codec or physical audio device.

### Wider normalized texture views

Four synthetic texture formats add little-endian R16, RG16, RGBA16
and RGB10A2 UNORM input. Their complete 2/4/8/4-byte texels are
projected to nearest byte components before the shared sampler,
with zero missing colour channels and opaque missing alpha.
Word-aligned and packed DWORD pitches, packed mip/array spans and
encoded target feedback are checked; source bytes stay unchanged.
Six [regressions](../tests/test_gpu_wide_unorm.py) exhaust the
16-bit values in every present lane and each 10-bit field with all
four alpha codes, compare independently projected rasters under
pitched, layered, fractional LOD and filter/wrap/swizzle conditions,
check sample planes, exact source spans and authored guest commands
on all four engines. GPU stays 88%, overall development estimate
57.25% (57.2% displayed): wider input views still feed the same
synthetic byte-domain renderer, not full-precision hardware or a new pipeline.

### Requested worker-stack backing and limits

Worker creation formerly ignored the SIZE_T stack size and placed the
initial return slot at the very top of a fixed mapping, leaving no
home space above it. Nonzero bounded requests now round up to a 4 KiB
page, with a 1 MiB cap; zero retains the 256 KiB synthetic default.
Distinct allocation extents, initial return plus four argument-home
slots, TEB stack boundaries and GetCurrentThreadStackLimits agree.
The new VOID query checks both disjoint output spans before writing.
Quota or TEB collision failure publishes no thread or handle and
does not consume its addresses; only exact staged backing is released.
Four [regressions](../tests/test_thread_stack_limits.py) verify all
seven worker records with varied sizes, invalid full-width requests
and output overlaps, backing rollback and repeated authored worker
calls with home-slot spills and limits on all four backend selections
(the scheduled path still interprets instructions).
This is a new bounded worker-stack allocation capability, not just
a query on the prior fixed stack. Kernel/OS services move 49→50%;
the weighted estimate rises 57.25→57.40% (57.4% displayed).
No grow-on-demand, reserve/commit distinction, platform stack policy,
host scheduling or commercial compatibility is claimed.

### Byte-selected and full-width streaming stores

MASKMOVDQU and its VEX.128 form now write selected bytes at the
implicit RDI destination, preflighting only the active one-byte
spans before publication. Source, mask, upper YMM halves, flags and
RDI are retained; all-zero masks do not access memory. The six
128/256-bit VEX MOVNTPS/PD/DQ store forms require aligned complete
memory spans and reserved vvvv, and the original legacy stores now
also reject impossible register destinations. Legacy full-width
stores decode directly in the emitted engine; the byte-mask and VEX
paths have decoded Python JIT and direct native core coverage.
Six [regressions](../tests/test_simd_streaming_stores.py) exercise
704 masked numeric vector pairs, each raw byte in each mask lane,
aliases, sparse and write-only spans, late failure and overflow,
alignment and disputed encodings, and hardware comparison on
704 mask operations plus 144 full-width stores. This is a bounded
extension of existing SIMD memory operations, with cache/ordering
semantics absent; x86-64 stays 41%, weighted progress remains 57.40%
(57.4% displayed).

### Counted strings in the synthetic resource module

LoadStringA/W now interpret the selected, explicitly mapped RT_STRING
block in the existing one-module resource tree. All sixteen records
must fit exactly before publication. W copies counted UTF-16 units with
an explicit terminator or returns a non-owning guest pointer and length;
A projects only ASCII and requires positive capacity. The complete block,
ID and exact output spans are bounded. Four [regressions](../tests/test_resource_strings.py)
check all sixteen slots, embedded zeros, code-unit truncation,
language preference, the maximum ordinary ID and WORD length,
malformed/unmapped suffixes, and relocated authored calls in all four
engines. Loader stays 65%, weighted estimate 57.40% (57.4% displayed):
this extends existing resource lookup, not dynamic loading, external
language modules or a new process model.

### Simultaneous voice auxiliary sends

An individual voice used to feed only one bus. It can now fan out
the same already-routed stereo frame with independent Q16 send gains
to the other three buses while retaining a unity primary connection.
The destination bus matrices/gains still operate on unclipped sums;
source advancement, looping and completion publication happen only
once. SetVoiceBus restores an exclusive route, and a checked
32-byte snapshot describes the primary and sends at one output
boundary. Five [regressions](../tests/test_audio_aux_sends.py)
verify a seeded 320-frame, six-voice rational reference with all four
bus and device processing stages, exact queued-buffer completions
through pause/delay and route changes, the full retained 96,000-frame
capture after a bulk clock jump, invalid spans/gains without
synchronization, lifetime reset and authored PE calls on all engines.
This adds a distinct simultaneous signal-routing stage rather than
another PCM layout. Audio moves 33→34%; weighted estimate
57.40→57.43% (57.4% displayed). No effects, recursive routing or
physical audio endpoint.

### Paired radial controller calibration

The existing independent axis calibration can now feed two optional
radial threshold/saturation curves, one per source stick, before the
analog output map. The direction is retained through a bounded Q16
radius and one component rounding; disabled pairs preserve signed
endpoints bit-exactly. The legacy 60-byte profile remains unchanged;
the 68-byte variant jointly installs all filter fields including
the radial values, and the independent eight-byte record can be
read without polling. Five [regressions](../tests/test_input_radial.py)
exercise all 65,536 signed axis inputs, more than 20,000 directed and
seeded pair projections against an independent Decimal/Fraction
oracle, a 1,024-step four-slot history ledger, joint profile events
and rejected spans without polling, and repeated authored guest calls
on all four engines. This adds a genuinely paired direction-dependent
filter distinct from the existing axial maps: input 29→30%, weighted
57.43→57.46% (57.5% displayed). No raw XInput change, host hook,
physical device or generated input action.

### Exclusive virtual file ranges review

First bounded exclusive byte-range coordination for immutable files:
LockFile and UnlockFile compose the two DWORD pairs, check positive
signed-position-bounded ranges (including beyond EOF), retain ownership
through numeric aliases, release on last close and reject overlapping
acquisition. Exact unlocks do not merge adjacent ranges. Synchronous
sequential and positioned reads reject conflicting actual byte spans
without changing guest output, cursor or I/O accounting; immutable
mapping views are deliberately unaffected.
Six [regressions](../tests/test_vfs_range_locks.py) cover exact ranges,
reopen/alias lifetime, quota, 64-bit bounds, 4,096 seeded interval
operations, rejected read publication and repeated authored guest imports
on four engines. Storage advances 6→7%, weighted 57.46→57.52% (57.5%
displayed); kernel remains 50%. This is new range coordination, not
another metadata query. No host files, writes, shared or blocking locks,
async I/O, cross-process file model or content-container support.

### FP32 fractional part and decomposition review

Three unmodified GPU operations, V_FRACT_F32 and both FREXP projections,
now work in compact VOP1 and promoted VOP3A. FRACT uses one exact
nearest-even rounding of x minus floor(x), with a below-unity bound
and canonical arithmetic NaNs. FREXP preserves sign and normalizes
all finite nonzero binary32 values including subnormals, with exponent
zero and unchanged significand word for zero, infinity and NaN.
Four [regressions](../tests/test_rdna_float_decompose.py) compare
34,752 directed/seeded lanes against independent rational and frexp
oracles, reconstruct original finite values, check masks, source
selectors, rejected encodings and render an authored mixed-result
texture across four engines. GPU stays 88%, weighted 57.52%:
incremental fixed-mode shader instructions, no new pipeline,
programmable FP mode, hardware benchmark or commercial compatibility.

### Fixed UTC timer deadlines review

Waitable timers can now also arm against the virtual UTC FILETIME
from the existing clock. Future instants round upward to a representable
tick, even at signed-64-bit extremes; equal or overdue instants signal
immediately and any new periodic phase starts at the arm boundary.
SetWaitableTimerEx shares the checked ordinary timer path with
the complete seven-slot ABI, null wake context and no coalescing or
callback simulation. Five [regressions](../tests/test_absolute_waitable_timer.py)
cover 1,024 seeded absolute/relative deadline pairs against the clock,
past/now and alias/period transitions, live blocked wait-all wake,
signed deadline and unsigned clock limits, rejected Ex options and
authored periodic guests with both imports on four backend selections.
The previous rejection fixture now checks out-of-domain signed values
instead of valid absolute instants. Kernel stays 50%, weighted 57.52%:
new coupling to the virtual UTC clock, but no new scheduling machinery,
host time or hardware timer, APC or power-state model.

### Independent auxiliary send envelopes review

One voice can now retarget all three possible auxiliary sends together
with independent output-frame durations, preserving the reached values,
the primary unity connection and the single source timeline. Each
envelope follows original-endpoint interpolation through pauses, delays,
stop, idle and bulk capture skips. The exact combined automation record
reports current/target/remaining values at one boundary; legacy
setters/snapshots keep their old layouts and instant routing semantics.
Five [regressions](../tests/test_audio_aux_send_ramps.py) cover a
512-frame four-voice rational reference with independent bus matrices
and route retargets, exact completion/paused/delayed timeline and
release/reset, the full retained 96,000-frame bulk capture against
chunked execution and rational oracle, rejected complete spans and
fields without syncing, and repeated authored guest imports on four
engines. Audio remains 34%, weighted 57.52%: automation extends the
existing bounded fan-out layer, not a new mixing stage or a hardware
endpoint.

### Main-image local exported symbols review

The previously inspect-only export directory now has an explicit local
execution opt-in via win32-module. The parser checks lexical ordering of
referenced names rather than their storage offsets and rejects ordinal
overflow. GetProcAddress freezes mapped-section ordinary exports and
returns relocated code/data addresses for exact names or nonzero WORD
ordinals. Gaps, headers, sparse entries, forwarders, missing or unmapped
targets never yield a pointer. No module is loaded or invoked by the
lookup itself. Five [regressions](../tests/test_module_exports.py)
check names, case, maximum names and ordinals, live mapping and
bound metadata, seeded 256-export lookup, malformed admission and
authored relocated code/data use across all four engines, plus the
new lexical-order parser regression. Loader advances 65→66%,
weighted 57.52→57.58% (57.6% displayed), because ordinary local
runtime symbol resolution was formerly absent. No external DLL
loading, forwarded symbols, protected content or title compatibility.

### Bidirectional private depth/stencil attachment transfers review

Two synthetic packets now import selected depth or stencil aspects and
download both aspects from a contained pitched rectangle of the live
private pair. Full extent and record validation precede mutation,
downloads preserve row padding, and transfer operations ignore drawing
state while subsequent tests see the loaded values. A resolved
multisample VRAM snapshot can now initialize a different ordinary
attachment rectangle instead of merely being sampled/read.
Six [regressions](../tests/test_gpu_depth_transfers.py) cover 160 seeded
four-attachment rectangle updates with full truth ledger, byte-exact
pitched readback, rejected late malformed records and memory spans,
write-only output, wrapping/partial ring consumption, resolved
multisample reload and authored depth/stencil-tested rendering on
all four engines. GPU advances 88→89%, weighted 57.58→57.83%
(57.8% displayed): the first bidirectional transfer into private
depth/stencil state, not another raster flavour. No real GPU command
stream, native attachment layout, live alias or commercial title runs.

### Byte translation and synthetic timestamp review

XLATB now uses exact one-byte table reads with unsigned AL indexing.
The optional address32 form wraps EBX+AL at 32 bits and zero extends
before the guest FS/GS base; normal and address32 forms use direct
native and decoded Python JIT execution. RDTSCP now reads the same
virtual step counter as RDTSC and sets ECX zero for the single
synthetic processor, with a matching CPUID bit; direct native
execution and interpreter boundary fallback preserve exact timing.
Seven [regressions](../tests/test_xlat_rdtscp.py) cover all 256
indexes and seeded upper register bits, real x86-64 XLAT comparison,
wrapped address and segment combinations, exact-span and permission
faults including direct native, unsupported prefixes, virtual tick
carry/wrap and preserved flags across four engines. CPU stays 41%,
weighted 57.83%: incremental scalar operations, not general
address-size decoding, host timing or additional machine state.

### Portable XLAT reference output review

The first XLAT hardware-reference job passed on Linux but failed on
both Windows Python versions (CI run 53101394420) because the C
runtime's text-mode stdout translated a binary 0x0A to CRLF.
The oracle now prints exactly 256 fixed-width hexadecimal uint64
words; the strict decoder checks every word and count, with an
additional LF/CRLF and malformed-output regression. Instruction
implementation and expected register values are unchanged. This is
a portable fixture transport correction, not new CPU functionality;
the weighted estimate remains 57.83%.

### Immediate shared virtual range locks

LockFileEx and UnlockFileEx use the same bounded range table as
LockFile/UnlockFile, with explicitly nonblocking shared or exclusive
requests and checked Win64 offset records. Shared acquisitions coexist
with other shared ranges and permit reads by independent opens;
same-object shared overlays of exclusive ranges are admitted, exact
unlock releases exclusive before shared, and closing the last alias
cleans up both kinds. No host files, writes, waiting or asynchronous
completion is introduced. Six [regressions](../tests/test_vfs_shared_locks.py)
cover independent read publication, a 4,096-operation per-byte reference
ledger, quota/legacy interoperation, malformed spans, and authored
Win64 fifth/sixth argument slots on four engines. Storage stays 7%,
weighted 57.83%: expanded existing range arbitration, not a new
filesystem, mutable storage or content format.

### Bounded virtual motor sequences

A controller now accepts a validated finite sequence of up to 32
timed motor pairs. Each owns its immutable future boundaries; the
shared clock delivers transitions in deadline/slot order, including
silent segments, disabled output and large clock jumps. Legacy
requests and disconnect cancel it. A new exact 48-byte observation
reports current segment and final boundary without consuming events.
Six [regressions](../tests/test_input_vibration_sequence.py) cover
independent per-tick four-slot reference execution, loss accounting,
legacy cancellation, malformed input/output and QWORD limits,
maximum duration and repeated named guest imports on four engines.
Input stays 30%, weighted 57.83%: expanded existing synthetic motor
timing, not a physical controller or force-feedback driver.

### Narrow and extended wait-object creation

The four named synthetic wait-object families admit ASCII A aliases
and checked A/W Ex creation, preserving exact UTF-16 identity,
case, independent reference lifetime and shared object state. Extended
flags and full modeled access are validated before publication, including
the real fifth/sixth arguments of CreateSemaphoreEx; unnamed objects
remain independent. Five [regressions](../tests/test_named_wait_object_variants.py)
cover 4,096 seeded cross-encoding operations, flags/state, exact name
bounds and malformed arguments, plus authored repeated guest imports
and shared semaphore consumption on four engines. Kernel stays 50%,
weighted 57.83%: expanded guest ABI for existing wait objects, not a
new scheduler, security/host object model or interprocess namespace.

### Ordinary surface expansion to explicit multisample planes

Two checked synthetic packets now broadcast a selected ordinary
RGBA8 or D32/S8 rectangle into corresponding pixels in each of two,
four or eight sample-major planes. Entire source and destination
spans are checked, source records are snapshotted for overlapping
copies, and all source stencil words are validated before publication.
The transfer preserves draw state, writes only selected rows and
requires no destination read. Six [regressions](../tests/test_gpu_sample_expansion.py)
cover 96 seeded rectangle transfers, aliases, byte-exact resolves
(including sRGB and every depth/stencil mode), source/destination
permissions, late invalid records, partial ring submissions and
authored sample depth/stencil-tested rendering on four engines.
GPU stays 89%, weighted 57.83%: expanded existing explicit
attachment transfers, not new hardware scheduling or surface layout.

## Related work: decomp.dev

[decomp.dev](https://decomp.dev/) tracks **matching decompilation** projects:
efforts to write source code that compiles back to the original binary. It is
a different activity from emulation, and its percentages count reconstructed
code, not emulator completeness, so the two numbers are not comparable.

- [Halo: Combat Evolved (original Xbox)](https://decomp.dev/punpckhdq/halo)
- [Xbox 360 Kernel](https://decomp.dev/AleBello7276/xkrnl-decomp)
- [Project index](https://decomp.dev/projects)

There is no Xbox Series X decompilation entry, and decomp.dev is winding down:
project pages and history stay online, but the index and new project
submissions are closed. Xpider links those pages as related research only and
does not consume their data, host any game code, or claim any of their results.


### Independent post-bus sample observation

Each of the four synthetic stereo buses can independently retain an
opt-in bounded absolute frame history of its rounded, still-unclipped
contribution before the final device matrix and saturation. A repeated
enable preserves that interval; disabling discards it. Exact QWORD
range queries and signed stereo DWORD reads share the device's output
clock, bulk retention limit and checked non-consuming publication.
[Six regressions](../tests/test_audio_bus_capture.py) cover an
independent seeded four-bus sample ledger, output equivalence, separate
activation, full retained windows, exact spans and repeated authored
imports through the four execution selections. The audio estimate
remains 34% (weighted total 57.83%): this is observability for the
existing mixer, not a new codec, physical device or XAudio2 service.


### Immutable manifest identity opens

The published ordinary file and explicit-directory IDs now support
a checked OpenFileById subset with a live synthetic table hint,
64-bit or 128-bit descriptors, and independent open objects. A fresh
open shares the ordinary path-open identity, two-way data/list sharing,
range-lock arbitration, quota and lifetime rules without consulting
current-directory state. [Six regressions](../tests/test_vfs_open_by_id.py)
cover ID roundtrips and equal-content distinct names, 1,024 exhaustive
access/share combinations, directory continuation and explicit empty
directories, complete descriptor spans, quotas and aliases, and all
four engines with genuine fifth and sixth argument slots. Storage
remains 7% (weighted 57.83%): a new identity-based entry to the
existing immutable storage model, not a mutable filesystem, disk
format, host access or title compatibility.


### Compact packed linear texture views

Three ordinary little-endian packed two-byte views use existing
pitched, mip and array binding with word alignment: B5G6R5 opaque
alpha, B5G5R5A1 independent single-bit alpha, and B4G4R4A4 four
normalized nibbles. Project each field by nearest integer to the
byte-domain sampler, preserving exact encoded bytes and feedback
spans before filtering. The [format regressions](../tests/test_gpu_wide_unorm.py)
exhaust all 196,608 encoded words against an independent channel
enumeration and extend pitched live bytes, array/mip, wrap/swizzle,
raster, multisample and authored four-engine boundary checks to
all three views. The GPU estimate remains 89% (weighted 57.83%):
additional views within existing byte-domain sampling, not hardware
formats, scheduling or new render targets.


### Descriptive process and thread memory priority

The four Get/Set{Process,Thread}Information imports now accept only
the public class-zero four-byte memory-priority record (1..5). The
process default updates inherited live values and new workers;
explicit thread overrides, closed-reference lifetime and exited
history remain independently coherent. [Six regressions](../tests/test_memory_priority.py)
cover inheritance and a 4,096-operation independent ledger, exit
history, exact input/output permissions and malformed records,
round-robin/accounting invariance, and repeated authored imports
through all execution selections. Kernel50%, weighted57.83% stay
unchanged: descriptive service coverage, not a working-set manager,
page trimming, scheduling, host priority or platform policy.


### Independently captured mapped button edges

Filtered digital transitions now have their own bounded per-slot
FIFO, single and batch consumers and exact lifetime loss statistics.
Configuration changes and scripted/button/connection transitions
publish the difference of the old and new mapped masks, including
many-to-one routing, opaque bits and hidden latch restoration.
[Five regressions](../tests/test_input_filtered_buttons.py) cover
same-tick ordering, a 4,096-operation independent four-slot ledger,
combined profile changes, saturating loss, checked output spans and
sink failures, and repeated authored imports in all four engines.
Input remains 30% (weighted 57.83%): an independent observation
of the existing digital projection, not a physical device or new
input driver.


### Explicit structural debug-directory inspection

The optional metadata-only PE inspector checks a bounded table of
up to 1,024 ordinary IMAGE_DEBUG_DIRECTORY records. It uses the
same backing-coordinate resolver as ordinary RVA reads, checks
reserved fields and complete corresponding mapped or unmapped file
extents, and reports only numeric descriptors. [Five regressions](../tests/test_pe_debug.py)
cover empty/mapped/file-only records, malformed tables and locations,
exact record and CLI output caps, unchanged payload-independent
metadata and prior ordinary inspection/runtime behavior. Loader
66%, tooling 51%, weighted 57.83% stay unchanged: an inspection
diagnostic, not new runtime or debugger support.


### Wide six/eight-channel PCM admission

All five previously missing source encodings (U8, S24, S32, finite
F32 and F64) now work with both 5.1 and 7.1 in both interleaved and
planar storage. Each source sample is individually normalized by the
existing s16 rules; the fixed signed Q16 matrix then rounds and
saturates the stereo sum. Admission validates the complete source
before sync, including omitted LFE and excluded playback samples.
The named submit/queue, tagged and finite-loop imports and existing
region descriptors cover 42 source layouts. [Four regressions](../tests/test_audio_surround_widths.py)
compare seeded and directed exact numeric projections, malformed
spans and nonfinite omitted channels, mixed queues through resampling,
and repeated authored imports in all four engines. The existing
source-format, finite-loop and region ledgers now cover the larger
inventory. Audio 34→35%, weighted 57.83→57.86% (57.9% displayed):
the first wide-format multichannel admission, not hardware surround
output, a new downmix matrix or a codec.


### Linear IEEE floating texture views

Seven local formats admit ordinary little-endian R/RG/RGBA binary16
or R/RG/RGB/RGBA binary32 channels. The exact bit-level conversion
clamps to [0,1] and rounds to the nearest byte, ties upward; negative
values and NaNs become zero, positive infinity becomes 255
for the selected component. Missing components, pitch alignment and
complete encoded feedback spans remain explicit. [Six regressions](../tests/test_gpu_float_textures.py)
exhaust all 65,536 half patterns through every present half lane,
compare single-precision quantization thresholds and adjacent
encodings plus seeded raw words, and check live pitched bytes,
array/mip and raster equivalence, all three sample counts, exact
span rejection and authored command streams in four engines.
GPU stays 89% (weighted 57.86%): additional source representations
within a byte-domain sampler, not full floating-point shader
sampling, native formats or HDR render targets.


### Checked unaligned LDDQU family

LDDQU, VLDDQU.128 and VLDDQU.256 transfer the exact scalar-byte
extent into the destination vector, preserving or zeroing its upper
half according to the legacy/VEX form. Memory-only, reserved source
selector and legacy mandatory-prefix rules prevent invalid transfers.
[Six regressions](../tests/test_lddqu.py) cover all 32 byte offsets,
dirty upper halves, RIP/SIB and segment addressing, incomplete,
split or nonreadable source spans, malformed encodings and direct
native span validation. An independent GNU x86-64 oracle compares
192 authored legacy/VEX loads and complete raw vectors. CPU41%,
weighted 57.86% remain unchanged: an additional load family within
the existing SIMD model, not cache behavior or new CPUID coverage.


### Nominal installed and node-available backing

GetPhysicallyInstalledSystemMemory reports the clamped guest
backing capacity rounded up to KiB, while both NUMA available-memory
queries report the exact remaining bytes for the sole node. The
shared calculation with GlobalMemoryStatusEx distinguishes mapped
backing from reserved virtual addresses; valid zero availability
is success. [Five regressions](../tests/test_numa_memory.py) cover
small/odd and saturated capacities, reserve/commit/decommit,
all heap arenas, an independent 2,048-operation backing ledger,
exact output and node selectors, and repeated authored imports
through four engines. Kernel50%, weighted57.86% stay unchanged:
descriptive queries for existing guest capacity, not physical NUMA
memory management, host RAM or a new allocator.


### Final analog-to-digital routes

Ten individually checked inclusive thresholds route the two final
trigger magnitudes and both signs of each of the four final stick axes
to standard filtered button bits after axial/radial calibration and
analog routing. Merge with the existing mapped digital mask, including
many-to-one destinations, and publish at most one final state or edge
per profile installation. A five-part 108-byte profile admits all
configuration together; old profiles preserve the new map.
[Five regressions](../tests/test_input_axis_buttons.py) include exact
asymmetric endpoints, an independent 2,048-operation four-slot packet
and digital-edge ledger, same-tick script ordering, disconnected
latches, complete span checks and authored imports in all four engines.
Input moves from 30% to 31% for the new cross-domain projection stage,
not the number of imports or tests. Weighted 57.86% to 57.89%
(57.9% displayed); no native input hooks, physical hardware or change
to the raw XInput ABI.


### Fixed-offset dynamic-zone records

The two Ex calendar conversions and annual basic-zone query
now accept the exact 432-byte dynamic description returned by
the synthetic clock, or an explicit fixed offset with empty key
and disabled dynamic DST. Annual queries retain the 172-byte
basic record across the supported calendar years; both conversion
directions keep their checked Gregorian domain and snapshot
semantics. [Five regressions](../tests/test_dynamic_fixed_zone.py)
cover every signed bounded minute bias with an independent calendar
reference, year and calendar boundaries, exact record spans, aliases,
invalid dynamic fields and repeated imports across four engines.
Kernel50%, weighted57.89% (57.9% displayed) remain unchanged:
this extends fixed-zone API coverage, not registry, historical or
seasonal time-zone rules.


### Ordinary half-precision rounding

The compact and promoted encodings of floor, ceiling, truncation,
nearest-even and DX fractional part now operate on exact binary16
units, including subnormal operands, signed integral zeros,
infinities and canonical NaNs. The fractional result is nonnegative
and bounded below unity under the fixed model. [Five regressions](../tests/test_rdna_half_round.py)
compare all 65,536 half patterns for each instruction and encoding
against independent binary64/struct arithmetic, check directed
ties, predicates, source/target aliases and typed constants,
reject unsupported operand fields and render an authored
two-channel texture through all four engines. GPU89%, weighted
57.89% (57.9% displayed) remain unchanged: broader unary arithmetic
coverage, not a new execution pipeline or physical GPU validation.


### Atomic primary and auxiliary routing profiles

SetVoiceRoutingProfile installs the unity primary and all four
auxiliary target/duration pairs in one checked 40-byte admission.
A demoted primary begins at its previous effective unity gain;
a promoted send clears its auxiliary state and becomes the primary.
Other ramps start from the reached gain, preserving output-clock
progress and queue semantics. [Five regressions](../tests/test_audio_routing_profile.py)
cover same-boundary retargeting, an independent 768-frame/four-voice
routing and output ledger, invalid complete-span admission,
pause/delay/source completions, and repeated imports across four
engines. Audio35%, weighted57.89% (57.9% displayed) remain unchanged:
this improves route transitions within the existing mixer, not
device or endpoint emulation.


### Confirming inspected controller events

Eight synthetic imports expose non-consuming bounded batch inspection
and exact-prefix acknowledgement for the two packet and two button
queues. A valid acknowledgement snapshots the supplied bytes before
advancing the guest timeline, then compares the entire current prefix
before removing any record. A stale prefix does not consume newer
records, while a newly appended tail does not invalidate a matching
prefix. [Six regressions](../tests/test_input_confirmation.py)
cover every byte of both layouts, overflow and new tails, checked
input/output spans, disconnected and divergent projections, independent
four-slot seeded ledgers, and repeated imports across four engines.
Input31%, weighted57.89% (57.9% displayed) remain unchanged: richer
consumption of the existing synthetic input queues, not a new input
source or host controller integration.


### Half-precision significand and exponent

The ordinary V_FREXP_MANT_F16 and V_FREXP_EXP_I16_F16 compact and
promoted forms now split binary16 words exactly, normalizing every
subnormal without flushing it. Signed zeros, infinities and NaN
payloads retain their original significand word and exponent zero.
[Five regressions](../tests/test_rdna_half_decompose.py) compare all
65,536 half patterns against the independent math.frexp/struct
reference in both encodings and reassemble all patterns using the
existing scaling operation, test signed exponent endpoints, typed
constants, EXEC masking and aliases, reject reserved fields, and
render an authored two-channel texture through all four engines.
GPU89%, weighted57.89% (57.9% displayed) remain unchanged: complete
decomposition within the existing fixed half-precision subset,
not hardware parity.


### Full descriptive disk-space record

GetDiskSpaceInformationA/W now report the same immutable root geometry
as the legacy free-space query in an exact 96-byte HRESULT record.
Actual total, caller total and used allocation units match the
aggregate logical byte ceiling; remaining allocation fields are zero,
with one 512-byte sector per unit. [Five regressions](../tests/test_vfs_disk_space_information.py)
cover root aliases, exact field layout and legacy/byte-capacity
agreement, error HRESULT and last-error semantics, checked output spans
including root overlap, empty/maximum and 1,024 seeded trees, and
repeated named imports through all four engines. Storage7%, weighted
57.89% (57.9% displayed) remain unchanged: another read-only geometry
projection, not physical allocation, quotas or host storage.


### Whole environment replacement

SetEnvironmentStringsW now accepts one bounded contiguous double-NUL
UTF-16 block, validates every entry and case-folded identity, and
replaces the full synthetic environment through the same transaction
as individual setters. New spelling, empty values and empty blocks
are supported; snapshots survive and malformed or over-budget inputs
leave the current mapping and ProcessParameters pointer unchanged.
[Six regressions](../tests/test_environment_replace.py) cover 1,024 seeded
replacements and independent lookup/expansion/PEB ledgers, malformed
UTF-16, duplicate names, exact byte/entry limits, owned-copy and
current-block sources, allocation and ownership rollback, and
repeated authored imports through all four engines. Kernel50%,
weighted57.89% (57.9% displayed) remain unchanged: broader environment
mutation, not host or cross-process environment access.


### Transactional pending playback plans

The synthetic audio queue now accepts a checked batch of one to four
distinct pending playback edits. New retained source regions and
relative finite loop plans publish together at one output boundary,
including replacement or clearing of a previously incompatible loop.
Late target validation rejects every edit without undoing ordinary
elapsed playback. [Five regressions](../tests/test_audio_playback_plan.py)
cover independent 1,024 seeded four-record ledgers, exact descriptors
and promotion, late rollback, numeric lookahead against expanded
sequences at five rates and three modes, and repeated authored imports
through all four engines. Audio stays 35%, weighted 57.89% (57.9%
displayed): richer control of existing synthetic PCM, not new physical
audio support.


### Signed compressed texture components

The byte-domain texture sampler now accepts BC4_SNORM and BC5_SNORM
encoded component blocks (synthetic IDs 29–30). Signed raw endpoints
select the interpolation palette, -128 clamps to -127 for normalized
value calculation, and the complete interpolated rational value
projects to the nonnegative linear byte domain before swizzling and
filtering. [Five regressions](../tests/test_gpu_bc_signed.py) cover all
65,536 signed endpoint pairs and eight selectors (524,288 comparisons),
pitched oddly sized blocks and live bytes, independent components,
array/mip/filter and raster agreement, span/feedback rejection, and
two-level authored draws through all four engines. GPU stays 89%,
weighted 57.89% (57.9% displayed): wider compressed texture coverage,
not a signed-precision or physical GPU sampler.


### Monotone analog response curves

Each virtual slot now has six independently configurable Q16
piecewise-linear magnitude response curves, applied after axial and
radial calibration and before analog routing and final analog-to-button
thresholds. Three interior quarter-position knots admit monotone
nonlinear response with exact signed endpoints and one final rounding.
The six-part V4 profile publishes the combined change without
intermediate filtered transitions. [Five regressions](../tests/test_input_response.py)
cover scalar domains against a rational oracle, 1,536 seeded four-slot
projection/packet/edge transitions, same-tick script ordering and raw
XInput independence, complete descriptors and rollback, and repeated
authored imports through all four engines. Input advances 31% → 32%,
weighted 57.89% → 57.92% (57.9% displayed), for the first configurable
nonlinear analog response stage; no host input or physical devices.


### Transactional voice envelope profiles

The synthetic voice mixer now accepts one exact 48-byte descriptor
covering the four independent master, channel, matrix and rate
envelopes at a single reached output boundary. Each duration remains
independent; a malformed final constituent aborts before any elapsed
playback synchronization. Existing scalar setters share the same
retarget operation and the 88-byte snapshot remains unchanged.
[Five regressions](../tests/test_audio_voice_profile.py) check 1,024
seeded profiles against independent rational envelope ledgers,
numerical playback equivalence to scalar controls, spans and strict
bounds, paused bulk endpoints and repeated named imports through all
four engines. Audio stays 35%, weighted 57.92% (57.9% displayed):
coherent control of an existing synthetic mixer, not a new codec,
device or physical audio path.


### Ordinary binary16 and binary32 square roots

The bounded wave model now admits ordinary V_SQRT_F32 and V_SQRT_F16
in compact and promoted GFX10 encodings. Compute exact roots on the
target significand grid with a single nearest-even rounding; binary32
denormal inputs flush to signed zero while binary16 denormals are
retained, following the documented ordinary instruction distinction.
Signed zero, positive infinity and canonical arithmetic NaN have
defined results, with EXEC lane publication and unchanged VCC/SCC.
[Five regressions](../tests/test_rdna_sqrt.py) cover every binary16
word in both encodings, all binary32 exponent classes and seeded
boundary/square cases against squared rational midpoints, special
values, masks/constants/modifier rejection and a synthetic guest
texture through all four engines. GPU stays 89%, weighted 57.92%
(57.9% displayed): wider bounded shader arithmetic, not hardware
approximation parity or programmable FP state.


### Typed synthetic volume enumeration

The explicit immutable tree now enumerates its one descriptive GUID
through tree-only FindFirstVolumeA/W, FindNextVolumeA/W and
FindVolumeClose. The first call checks the complete output before
allocating an independent nonrecycled search reference; further calls
report exhaustion without a write. Volume, file and stream searches
share the 32-reference quota, while volume searches require their own
typed close operation and participate in process handle accounting.
[Five regressions](../tests/test_vfs_volume_search.py) cover exact
A/W identity and reverse mount queries, empty trees, mixed quotas and
typed handles, complete spans and exhaustion, 2,048 seeded lifetimes
and repeated named imports across all four engines. Storage remains
7%, weighted 57.92% (57.9% displayed): a search lifecycle for an
existing read-only virtual volume, not additional storage, a device
namespace or host enumeration.


### Stateful analog-button release thresholds

Each virtual slot now has ten independent configurable release
thresholds for already mapped analog directions. A press threshold
activates a route and its release threshold retains that route until
the magnitude falls below it, even when another route holds the
same destination bit. Latches are updated on publications, reset on
disconnect or changed rules, and do not alter raw/XInput state.
The exact 200-byte V5 profile validates all seven constituents before
one installation. [Five regressions](../tests/test_input_hysteresis.py)
cover every direction and signed endpoint, hidden overlapping latches
and reconnect, 2,048 seeded four-slot transitions against an
independent state/packet/edge ledger, late invalid descriptors and
same-tick legacy interaction, and repeated authored imports through
all four engines. Input advances 32% → 33%, weighted 57.92% →
57.95% (58.0% displayed): the first
stateful analog threshold projection, not host input or physical devices.


### Direct legacy SSE square roots and floating extrema

All twelve legacy SQRT/MIN/MAX PS/PD/SS/SD variants now execute via
direct decoded Python JIT and native paths, reusing the interpreter's
numeric behavior and the existing VEX arithmetic in the portable
core. Scalar reads retain unaffected XMM lanes; the packed source
is checked in full, with legacy upper YMM halves and flags unchanged.
[Five regressions](../tests/test_legacy_fp_direct.py) compare 7,680
authored register/memory operations against a numeric oracle and
the host instruction bytes, check independent registers and aliases,
signed zeros, NaN and infinity rules, complete memory spans and
prefix rejection. CPU stays 41%, recompiler 98%, weighted 57.95%
(58.0% displayed): direct execution of already modeled instructions,
not a new CPU mode or complete FP exception environment.


### Fixed invariant ASCII string mapping

The environment opt-in now includes LCMapStringA/W for the explicit
invariant LCID and ordinary ASCII uppercase/lowercase operations.
Counted input and any signed negative terminated count retain all
consumed units, with exact sizing, checked in-place mapping or
disjoint output and no partial writes on failure. No host locale,
linguistic transformation or ANSI code-page lookup.
[Five regressions](../tests/test_text_invariant_map.py) cover all
ASCII units and seeded sequences, every rejected non-ASCII BMP/byte
input, terminated and in-place transformations, exact spans and
64-KiB bounds, and repeated authored six-argument imports through
all four engines. Kernel stays 50%, weighted 57.95% (58.0%
displayed): a bounded case transformation adjoining existing
ASCII ordinal text and explicit UTF-8 conversion, not general NLS.


### Coordinated multi-voice transport

A bounded one-to-eight-record gate profile now publishes pause/resume
and start delay together across selected distinct live voices at a
single reached output frame, rather than at separate guest-call
boundaries. The exact 400-byte global transport snapshot includes
that frame, live mask and all eight ordinary voice-state records.
[Five regressions](../tests/test_audio_voice_group.py) cover 1,024 seeded
profiles against an independent eight-voice numeric frame ledger,
fractional cursor/queue and coincident starts, sparse/reused slots
and saturated counters, complete span/late-record rollback and
repeated named imports through all four engines. Audio advances
35% → 36%, weighted 57.95% → 57.98% (58.0%
displayed): the first cross-voice transport boundary, not a physical
audio device, codec or general API.


### Coordinated source cursor review

SetVoicePositionGroup snapshots up to eight distinct live handles and
their rational source cursors, checks the complete input before one
synchronization, and checks every reached active buffer and loop
endpoint before applying any requested cursor. Queue promotions,
natural elapsed completion records and unused voices remain ordinary
mixer state, even when a dynamic validation rejects the group.
Single-voice seeking uses the same validation.

Five [regressions](../tests/test_audio_seek_group.py) cover an
independent seeded eight-voice cursor/PCM ledger, queue promotion
and natural completion on dynamic failure, pause/delay and loop
bounds, malformed spans and fields, and repeated authored PE
imports across the four CPU engines. Audio stays at 36%: coordinated
cursor controls extend existing synthetic PCM playback without a
new codec, physical output or XAudio2 service. Weighted progress
remains 57.98% (58.0% displayed); no commercial title compatibility
is demonstrated.


### Fixed installation directory review

The three named Win32 A/W system-directory query pairs provide
descriptive paths on the same virtual C: drive as the authored
module. Their low-DWORD capacity is in characters, including the
terminator on a shortage; short requests leave the output unchanged.
Successful exact writes return the length excluding the terminator.
Malformed arguments or non-writable or short mapped spans produce
a deterministic invalid-parameter result without writing.

Five [regressions](../tests/test_system_directories.py) check every
short capacity, exact writes and untouched sentinels, high-register
capacity bits, malformed values, split and read-only spans, write-only
and last-address outputs, independent guest mappings and repeated
named imports through all four CPU engines. These paths do not
admit any files or create directories. Kernel/OS stays at 50% and
weighted progress at 57.98% (58.0% displayed): this expands the
existing read-only system information family, not a new backing
store, OS or loader. No commercial title runs yet.


### Ordinary reciprocal square root review

GFX10 V_RSQ_F32 and V_RSQ_F16 now evaluate positive finite values
directly on the destination grid. Compute the integer floor root
of a squared ratio and compare its exact squared midpoint before
one nearest-even round, never a rounded square root followed by a
rounded divide. Both compact and promoted unmodified forms preserve
inactive lanes and modeled predicate state. FP32 input denormals
flush to signed zero; FP16 retains them. Signed zero produces signed
infinity; positive infinity produces positive zero. Negative
nonzero operands and NaNs return the fixed canonical arithmetic
NaN. These are deterministic mathematical results, not hardware
approximation bits.

Five [regressions](../tests/test_rdna_rsqrt.py) verify the public
LLVM GFX10 encodings and every binary16 word through both, every
binary32 exponent and seeded boundary words against independent
rational monotone search of squared candidates and midpoints,
special cases, typed constants and EXEC/register aliases, invalid
fields, and authored texture output across all four CPU engines.
GPU stays at 89% and weighted progress at 57.98% (58.0% displayed):
ordinary bounded arithmetic extends existing synthetic wave
processing, without a new scheduling or physical-GPU capability.
No commercial title runs yet.


### Explicit invariant locale identity review

LocaleNameToLCID, LCIDToLocaleName and IsValidLocaleName expose
only the one explicit invariant locale. The empty WCHAR name is
not the null pointer that denotes a host/user default. LCMapStringEx
resolves the name and shares the existing bounded UTF-16LE ASCII
case mapping, with all three additional full-width arguments
required to be zero. Five extra stack slots are admitted by the
trusted integer-only dispatcher and checked as a complete span;
the missing ninth argument prevents any callback or return.

Five [regressions](../tests/test_text_locale_name.py) cover exact
one-unit name conversion, high DWORD bits and malformed spans,
bounded seeded case mapping, all reserved arguments and repeated
named PE imports through all four CPU engines, including a rejected
nonzero ninth argument. A separate [ABI regression](../tests/test_host_services.py)
checks that four readable extra slots cannot stand in for five.
Kernel/OS stays at 50%, weighted progress at 57.98% (58.0%
displayed): the existing invariant text family gains a modern
named query and call shape, not host localization or a new OS
subsystem. No commercial title compatibility is demonstrated.


### Guest-only temporary-directory metadata review

GetTempPathA/W observe the current accepted explicit environment
and choose TMP, TEMP, USERPROFILE or the same fixed Windows
directory reported by the system-information service. Absolute
ordinary C: paths keep their spelling and receive one final
backslash; malformed selected paths do not fall through. The
checked character count includes NUL on a shortage and excludes
it on success. UTF-16LE accepts the bounded valid Unicode path;
ANSI remains ASCII only. No directory is tested, created or
made accessible by this descriptive query.

Five [regressions](../tests/test_environment_temp_path.py) cover
priority/empty/deletion and live mutation, seeded whole-block
replacements with retained copies, exact Unicode/code-unit and
maximum size behavior, invalid inputs and output span atomicity,
and repeated named imports across all four CPU engines. Kernel/OS
stays at 50%, weighted progress at 57.98% (58.0% displayed): this
extends existing explicit environment and path metadata, not
filesystem write access or a new storage system. No commercial
title compatibility is demonstrated.
