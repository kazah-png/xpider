"""Estimate how far Xpider is from a functional Xbox Series X emulator.

The estimate is a weighted sum over the subsystems a working emulator needs.
Weights are judgement calls about relative effort and completions are
self-assessed against what this runtime can do today. The result is a planning
aid, not a compatibility measure: no commercial title runs, and the project is
not an Xbox One or Xbox Series X emulator.

Usage:
    xpider progress
    xpider progress --markdown
    xpider progress --json
"""

import argparse
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Track:
    """One subsystem, with its share of the work and its completion."""

    name: str
    weight: int
    completion: int
    note: str


TRACKS = (
    Track("x86-64 execution (scalar, SSE/AVX subsets)", 12, 37,
          "broad interpreter with the string, bit-string and double-shift families, structured handlers, cooperative threads and partial SSE, AVX and AVX2 semantics including all eight uniform-count VEX word/dword/qword shifts with exact XMM/m128 counts and five per-element AVX2 dword/qword shifts with full-width independent counts at both vector widths in the interpreter, Python JIT and direct native core; AVX not advertised, no x87"),
    Track("Recompiler / performance engine", 12, 98,
          "a segmented native core and a block engine that compiles a real program completely, loops included, at over 60x the interpreter; initial packed XMM moves and checked qword half transfers and three SSE3 duplicate moves and six SSSE3 horizontal packed integer operations and mixed-sign byte multiply-add with saturation and full-lane SSSE3 byte permutations and packed byte/word/dword magnitudes and sign selection and rounded signed-word multiplication, word insert/extract, byte/dword/qword sign masks and packed PS/PD interleaves, logical masks, wrapping add/subtract across 8/16/32/64-bit lanes, equality and signed greater-than masks, unsigned-byte and signed-word extrema plus the eight SSE4.1 signed-byte/dword and unsigned-word/dword extrema and low dword products, signed widening dword products and qword equality/signed-order masks and signed-dword-to-unsigned-word packs and twelve low-element sign/zero-extending moves with exact narrow spans and legacy PTEST with live condition flags and checked aligned m128, rounded unsigned byte/word averages, low and high word products, grouped multiply-add, widened products and byte difference sums, signed/unsigned saturating narrowing packs, immediate word/dword/qword/byte shifts with checked register-only VEX groups and decoded Python JIT operands, full-qword register/memory-count lane shifts and packed PS/PD and word/dword shuffles; thirteen scalar BMI1/BMI2 forms with decoded GPR operands and defined flag updates in Python JIT and portable direct native execution, including exact-width memory and identical MULX destinations; wider SIMD and register allocation remain"),
    Track("GPU (RDNA2 command processing and shaders)", 25, 76,
          "synthetic rasteriser with independently selectable filled and sampled wireframe triangles retaining per-face fragment state, 16/32-bit indexed triangle lists, strips and fans with restart and signed base vertex, clipped point and line lists and line strips with perspective-correct textured fragments, indexed affine RGBA/depth primitives and perspective-correct vertex-colour modulation of filtered textures with shared fragment tests and blending, bounded indexed instancing including memory-sourced draw arguments with per-batch index/instance starts and signed base and checked screen-space translations and consecutive vertex ranges for all four solid/textured and shaded layouts, first ordinary nonindexed indirect instancing in all six modes with selected vertex/instance starts, complete snapshots and clipping-generated count consumption plus explicit sample-plane nonindexed indirect instancing in three triangular modes with selected spans, bounded staged publication and clipping-generated counts, plus explicit checked fixed-point XY/W projection into those four screen-space records with rational viewport mapping and unchanged D32/UV/W/colour attributes, first explicit positive-W homogeneous lateral clipping of authored solid triangle lists against four planes with exact rational intersections before viewport division, ordered bounded screen-space fan output and independent checked vertex count, plus positive-W six-plane homogeneous depth clipping with rational Z/W normalization to existing D32/constant-colour vertices and depth-tested indirect draws plus first explicit screen-affine RGBA varying clipping with exact weighted homogeneous intersections, one byte quantization at geometry output and a verified depth-tested gradient plus first perspective UV clipping with rational homogeneous attributes and exact per-triangle relative W encoded as reduced positive integers (checked overflow), one signed UV quantization and depth-tested indirect texture draws plus integrated perspective UV/RGBA tint clipping with shared relative W and quantized output and first signed-W homogeneous flat-color clipping through an explicit positive fixed-point guard before lateral/depth planes, with exact intersections and depth-tested output for mixed-sign input geometry plus composed guarded perspective UV clipping with exact seven-plane varying interpolation, per-fan relative W and checked weight overflow and composed guarded perspective UV/RGBA clipping with shared W and independent byte-channel quantization plus exact seven-plane homogeneous clipping of ordered signed-W line pairs with checked compacted flat depth/color output and indirect count consumption plus perspective UV and RGBA line clipping with exact reduced endpoint W ratios and checked overflow, explicit filtered-alpha comparisons and independently programmable viewport D32 depth range with a single exact mapped interpolation and transformed gradient before constant and slope-scaled depth bias and independent inclusive stored-depth bounds before stencil/depth effects, independently bound depth/stencil attachments with shader-readable snapshots and independent front/back stencil fragment state, explicit raw RGBA8 and UNORM16 linear-light sRGB area-filtered mip generation, RGBA8/BGRA8/R8/RG8 and D32/S8 snapshot texture views with exact per-tap depth comparisons plus BC1/BC2/BC3 block-compressed color and independent alpha views plus BC4/BC5 UNORM red and red/green views with encoded pitch and mip spans and bounded layer-major texture arrays with independent explicit layer and checked per-instance layer selection, first inverse sRGB colour transfer for five byte/block views quantized to linear RGBA8 taps before swizzle and filtering, explicit component swizzles and fractional/trilinear sampling with independent mirror/border texture axes, fixed additive and premultiplied blending plus separate configurable RGB/alpha equations with independently programmable RGBA8 component/alpha constants and sixteen bitwise colour logic tables, plus an independent sRGB output transfer for the shared shaded and per-sample merger (linear-byte destination decode, blend and RGB re-encode, alpha and masked bytes preserved), colour copies and explicit equal-weight raw-byte or sRGB linear-UNORM16 resolves of two, four or eight RGBA8 sample planes (alpha averaged as bytes) with solid-triangle subpixel coverage at independent default or checked programmable eighth-pixel positions per sample count and explicit sample-major D32/S8 records with independent interpolated depth/bias and two-sided stencil tests, and per-sample perspective texture/tint and filtered-alpha/blend processing with checked indexed triangle list, strip and fan batches sharing staged colour and depth/stencil samples in primitive order with checked translated instances and per-instance texture-array layer selection sharing the same staged samples in instance order, and untextured indexed affine RGBA/depth triangle batches and checked translated instances using the same sample fragment tests and blend with no texture binding, and indexed affine point lists, inclusive line lists and restartable line strips with per-plane nearest minor-axis coverage and clamped major-axis interpolation, including perspective-correct UV and optional vertex tint through the existing per-sample texture and fragment path, and explicit sample masks with deterministic alpha-to-coverage before depth/stencil effects across all nine sample draw paths, and explicit D32/S8 sample resolution (first/min/max depth and first/paired/OR/AND stencil) to shader-readable snapshots, and queues; bounded public RDNA 2 scalar and masked wave32 integer and FP32 subsets with first explicit isolated x-fastest compute grid of up to 64 waves and group-coordinate/shape inputs, independent per-wave registers and LDS, whole-grid read-only dispatch publication and a checked shared mutable global snapshot with sequential group-visible writes/atomics and whole-grid rollback, and explicit cooperative multi-wave workgroups with bounded 32-wave group shape and 64 total waves, independent fresh register files and per-group shared 4 KiB LDS with isolated lifetimes and group/wave/local invocation inputs and all three checked global-window modes plus first S_BARRIER rendezvous phases with retained per-wave registers and lifetime budget, checked matching live-wave PCs including empty EXEC and early wave termination, and indirect compute dispatch of all three isolated grid kinds and all three cooperative multi-wave workgroup kinds from checked memory-sourced group counts generated or cleared by an earlier shader with zero-group suppression and argument snapshots plus a separately checked fixed wave count for workgroups (including four explicit integral rounding modes and seventeen unmodified three-source VOP3A integer operations including four unsigned difference accumulators, plus first exact single-rounded FP32 fused multiply-add and IEEE-style bit-selecting FP32 minima/maxima/median with signed zero and NaN handling, with shared literal decoding, and nineteen unmodified binary VOP3A e64 forms with independent scalar/vector sources plus 32 explicit-destination comparison predicates and independent SGPR/VCC lane-mask conditional selection, and six dual-destination VOP3B carry/borrow forms with three VOP2 carry-in forms and checked multi-dword lane arithmetic plus signed and unsigned 32-bit multiply/64-bit accumulation with a checked vector pair and explicit bit-64 mask plus three paired-word logical/arithmetic 64-bit shifts with low-six-bit counts) with uniform SCC carry/borrow, signed overflow and selection inside the wave plus ten dword SOP1 conditional move, negation, whole-quad mask, reversal/count/search forms and twenty-seven paired-SGPR 64-bit scalar move, select, logical, shift, predicate, whole-quad mask and bit reversal/count/search forms shared with the standalone scalar dispatch plus bounded LDS with contiguous 64/96/128-bit records and dword/qword paired transfers at independent scaled offsets and deterministic single-wave dword atomic updates (fourteen operations with returning and nonreturning forms plus returning exchange) and first uniform SMEM one/two/four/eight/sixteen-dword reads from the explicit global data window with checked scalar base/offset and synchronous SGPR group publication plus raw scalar buffer-resource descriptors with independently bounded byte extent and masked MUBUF signed and unsigned byte/short reads, truncating byte/short mutable writes and dword/x2/x3/x4 reads and mutable writes from a canonical raw V# resource with optional per-lane vector offset, complete resource and lane bounds, nonoverlapping store spans and shader-loaded descriptor visibility, and explicit bounded global byte/halfword and multi-dword reads and writes with either a full vector address pair or ordinary scalar base pair plus unsigned per-lane vector offset plus thirteen deterministic global atomic operations in dword and qword widths in both address modes with optional prior-value returns including full-word compare/exchange and unsigned bounded counters, verified with guest-generated textures; no hardware command stream, full shader pipeline or driver"),
    Track("Audio", 3, 28,
          "deterministic mixer with queued unsigned 8-bit, signed 16/24/32-bit and finite binary32/64 mono/stereo PCM normalized to s16, bounded loop regions with finite wrap counts, final tail and pending-buffer continuation, independent per-channel gains and signed 2×2 stereo output routing, timed master, stereo channel-gain and signed four-coefficient matrix ramps and output-frame start delays, source-rate conversion with hold, linear and area-filtered downsampling and independent output-clock rate ramps with exact bulk source-cursor integration and completion boundaries, coherent voice state with lifetime consumption/completion counters, bounded tagged completion records for every supported PCM layout with exact output-frame boundaries, explicit pending-only flush and current/queue cancellation and exact rational cursor seeks without false completions, and WAV capture; no codecs, band-limited resampler, hardware or XAudio2"),
    Track("Kernel and OS services", 15, 46,
          "KernelX experiment, bounded process-local named event, mutex, semaphore and timer namespace with distinct reference handles, shared state and last-close removal plus checked same-process DuplicateHandle aliases of named and unnamed ordinary wait objects with unified virtual file/ordinary wait-object routing, cooperative threads with consistent TEB and process identity queries, independent frozen process/thread and opt-in main-module Toolhelp inventories with exact x64 ANSI/W and thread records, live thread membership and relocated main image extent, independent category cursors, checked lifetimes and no host enumeration, explicit exit/status queries and per-thread and aggregate process timing accounting independent of virtual idle time, counted guest suspension/resume, checked thread-relative priority metadata frozen into Toolhelp records without changing scheduling, bounded per-thread WCHAR descriptions with independent caller-owned fixed local-memory snapshots, sync with finite waits including checked nonalertable Ex variants and checked nonalertable SignalObjectAndWait (one signal/release across cooperative wait retries with original deadline), abandoned-mutex recovery and relative one-shot and periodic waitable timers, opaque recursive critical sections and shared/exclusive SRW locks with cooperative contention, critical-section and shared/exclusive SRW condition waits with notification/expiry and untimed mode-preserving reacquisition, value-based address waits with FIFO single/all notification and fixed virtual deadlines, typed handle closure and first same-process same-access duplication of read-only file, directory and mapping objects with shared open positions and separate alias lifetimes, per-thread last-error for thread queries, dynamic TLS (including successful null retrieval) and independent implicit-fiber FLS slots with callback-free allocation and exit cleanup, and checked event, mutex, semaphore, timer, wait and read-only file operations (including distinct enumeration exhaustion, ambiguous seek results, fixed-time metadata queries and stable canonical file/directory identity with legacy and extended handle metadata, typed file queries and bounded variable-length immediate-child directory batches including stable 128-bit child identifiers with shared layout continuation and restart and checked volume-relative name records with required-byte queries and attribute tags, plus single unnamed data-stream and uncompressed extent records, and explicit tree-only synthetic drive discovery, volume metadata and read-only flags consistent with existing serial and path bounds), heap with distinct unbacked whole reservations, commit/decommit/release and checked x64 reserved/committed/free page queries restricted to its own fixed arena with whole-committed-allocation read-only/read-write data protection and live native mirror refresh, plus independent default process heap with an opaque PEB handle, aligned allocation, exact requested sizes, checked reallocation and free, bounded private heap creation/destruction with nonrecycled handles and checked enumeration, independent fixed local-memory object ownership with LocalAlloc/LocalReAlloc/LocalFree, size/handle/lock/flags and exact failure conventions, fixed system info and one-processor topology with processor/group counts and checked affinity and variable-size core/node/package/group records coherent with synthetic CPUID and allocation geometry, bounded flat or explicit-tree enumeration and immutable virtual file mapping with independent read-only and eager private writable copy views, checked quotas and view lifetime without file mutation or shared writable backing, MapViewOfFileEx exact aligned arena placement with checked collisions and unchanged null-base first fit, dual-opt-in VirtualQuery of owned view extents and actual data protections preserving MEM_MAPPED identity across private writes and handle closure, plus process-wide current directory selection, checked canonical lexical and handle-relative full-path queries (including a reopenable synthetic DOS alias) and PEB metadata within the explicit synthetic root, and a deterministic relative clock with fixed-epoch UTC FILETIME and Gregorian calendar snapshots with checked bidirectional guest-record conversion, and explicit process environment lookup, percent expansion, owned block enumeration and bounded mutation with a coherent PEB pointer, UTF-16 sizing and no host inheritance, plus fixed headless A/W startup records and three process-wide guest-only standard handle slots with checked replacement and previous-value output and read-only virtual input redirection, and non-owning main module identity and ANSI/UTF-16 name/address queries with checked byte/code-unit output and last error"),
    Track("Loader, PE runtime metadata and process model", 6, 63,
          "PE mapping, imports, TLS, unwind records, TEB/PEB, module list and process parameters"),
    Track("Storage and content formats", 6, 4,
          "explicit immutable flat files and bounded relative directory trees with distinct path identities, immediate-child search and directory metadata; no XVD, packaging or virtual disks"),
    Track("Input and peripherals", 3, 24,
          "scripted controllers with buttons, triggers, sticks, jointly checked independent threshold/saturation calibration for six axes and exact readable configuration, coherent independently revision-tagged raw and calibrated connection snapshots and bounded guest-readable raw/filtered full-packet and timestamped press/release FIFOs with checked single and batch reads and overflow accounting, virtual dual-motor output with independent bounded host capture and guest-readable transition FIFO plus first named XInputGetState ABI for three DLL aliases using an independent masked DWORD revision, checked exact 16-byte raw snapshots and disconnected/error returns, and named XInputSetState using exact four-byte motor records and shared virtual capture across the same three DLL aliases, plus named XInputGetCapabilities with exact 20-byte fixed synthetic gamepad capability records, checked flags and slot availability, plus process-local XInputEnable on 1.3/1.4 with independent neutral reporting revisions and shared virtual motor request/effective state, checked disconnect reset and restoration, first named XInputGetKeystroke digital edge retrieval with eight-byte records and bounded ordered cross-slot FIFO, exact slot/wildcard selection, disconnect/disable cleanup and checked dequeue independent of raw history; no host hooks or physical force feedback"),
    Track("Boot, hypervisor and platform security", 8, 0,
          "explicitly out of scope for this research project"),
    Track("Tooling, tests and documentation", 10, 51,
          "inspector, preflight, tracing, differential fixtures and CI"),
)


def total_percent(tracks=TRACKS) -> float:
    """Return the weighted completion percentage over all tracks."""
    weight = sum(track.weight for track in tracks)
    if weight != 100:
        raise ValueError(f"track weights must sum to 100, not {weight}")
    for track in tracks:
        if not 0 <= track.completion <= 100:
            raise ValueError(f"invalid completion for {track.name!r}")
    return sum(track.weight * track.completion for track in tracks) / 100


def render_table(tracks=TRACKS) -> str:
    """Return a plain-text table and the total line."""
    lines = [f"{'Track':50s} {'Weight':>6s} {'Done':>5s} {'Points':>7s}"]
    for track in tracks:
        points = track.weight * track.completion / 100
        lines.append(f"{track.name:50s} {track.weight:5d}% {track.completion:4d}% "
                     f"{points:7.1f}")
    lines.append(f"Total estimated progress: {total_percent(tracks):.1f}% "
                 "(no commercial title runs yet)")
    return "\n".join(lines)


def render_markdown(tracks=TRACKS) -> str:
    """Return the table used in docs/progress.md."""
    lines = ["| Subsystem | Weight | Done | Points | Notes |",
             "| --- | ---: | ---: | ---: | --- |"]
    for track in tracks:
        points = track.weight * track.completion / 100
        lines.append(f"| {track.name} | {track.weight}% | {track.completion}% | "
                     f"{points:.1f} | {track.note} |")
    total = total_percent(tracks)
    lines.append("")
    lines.append(f"Total estimated progress: {total:.1f}% "
                 "(no commercial title runs yet)")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--markdown", action="store_true",
                       help="emit the table used in docs/progress.md")
    group.add_argument("--json", action="store_true", help="emit machine-readable data")
    args = parser.parse_args(argv)
    if args.json:
        print(json.dumps({
            "total_percent": round(total_percent(), 1),
            "tracks": [{"name": track.name, "weight": track.weight,
                        "completion": track.completion, "note": track.note}
                       for track in TRACKS],
        }, indent=2))
    elif args.markdown:
        print(render_markdown())
    else:
        print(render_table())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
