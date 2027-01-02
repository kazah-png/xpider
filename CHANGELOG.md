# Changelog

All notable changes to Xpider are documented here.

## [Unreleased]

### Added

- Observe the bounded synthetic XInput held-key repeat schedule in
  one checked fixed-size record, with sorted next virtual deadlines,
  current configuration and zero-filled unused entries. Process the
  virtual timeline once without draining keystrokes.

- Query the temporary directory through GetTempPathA/W using the
  current explicit guest TMP, TEMP, USERPROFILE order and synthetic
  Windows-directory fallback. Return exact character counts and
  terminated paths without any host filesystem or environment query.

- Admit the explicit invariant locale name in the named locale ID
  conversions, validity predicate and LCMapStringEx. Reuse bounded
  ASCII UTF-16LE case mapping, check the three reserved arguments
  and read all five Win64 stack slots for the nine-argument import.

- Execute ordinary GFX10 binary32 and binary16 reciprocal square
  roots in compact and promoted forms, with one nearest-even rounding
  from exact integer squared-grid comparisons rather than a rounded
  intermediate root. Preserve the fixed signed-zero and denormal
  conventions and the inactive lanes.

- Report fixed synthetic Windows and system directory paths through
  the three A/W system-directory query pairs. Count characters, not
  bytes, and return the required capacity without truncating output;
  no host discovery or directory creation.

- Reposition the rational source cursors of up to eight live PCM
  voices at one output-frame boundary. Check the entire request before
  synchronization and all reached buffer bounds before changing a
  cursor; ordinary elapsed playback survives a failed dynamic check.

- Replace one-shot or indefinite motor requests for a selected subset
  of the four virtual controllers at a shared tick, with one checked
  four-slot observation covering existing sequence boundaries and
  requested/effective motor values.

- Execute ordinary GFX10 binary32 and binary16 reciprocals using
  exact integer division and one nearest-even rounding. Both
  compact and promoted unmodified encodings handle signed zero,
  infinity, NaNs, precision-specific denormals and masked lanes.

- Read the fixed virtual processor index through register-only RDPID
  across the interpreter, decoded JIT and native core. The whole
  destination is cleared independently of operand size; no host
  identity or counter is queried, and unsupported encodings remain
  rejected.

- Switch the primary bus and all auxiliary send envelopes for up to
  eight distinct voices at one output boundary, with complete
  validation before synchronization. Observe the shared frame and
  all live routing slots in one fixed snapshot.

- Sample alpha-only A8 and opaque BGRX8 linear/sRGB views,
  keeping complete encoded spans, stored-X independence, decoded
  swizzles and ordinary byte-domain filtering and blending.

- Open existing immutable virtual files or explicit tree directories
  through CreateFile2, with a checked optional 32-byte x64 parameter
  record and fifth Win64 argument. Reuse existing named-open rights,
  sharing, cursor and identity semantics; do not introduce host access.

- Install selected controller V5 filter profiles as one checked bank
  at a shared guest tick, with due script events under the old bank,
  independent latch rules and one final publication per selected slot.
  Read the complete four-slot configuration without polling.

- Execute legacy packed CVTPS2DQ/CVTTPS2DQ and CVTDQ2PD/CVTPD2DQ/CVTTPD2DQ
  directly in decoded Python and the portable native core. Retain the
  fixed conversion mode, exact m64/m128 sources, integer indefinite
  values, cleared narrow-result lanes and preserved upper YMM halves.

- Sample packed unsigned R11G11B10 and shared-exponent R9G9B9E5
  texture views with exact linear-byte projection, including subnormal,
  infinity and NaN handling for independent exponents. Preserve four-byte
  storage geometry, alpha defaults, mip/array spans and existing filters.

- Enumerate the single synthetic CPU set through
  GetSystemCpuSetInformation, with an exact 32-byte record, separate
  writable length, checked fifth argument and explicit size queries.
  No host topology lookup or CPU-set assignment.

- Coordinate synthetic pause and start-delay gates across up to
  eight distinct live voices at one output boundary, validating
  every record before synchronization. Observe the shared frame,
  live mask and all eight transport-state slots in one exact
  snapshot; retain the individual controls, queues and counters.

- Map explicit invariant ASCII strings to uppercase or lowercase
  through LCMapStringA/W, retaining counted NULs and supporting
  exact length probes and in-place snapshots. Validate source,
  flags, capacity and complete output before publication; reject
  partial overlaps, other locales and non-ASCII text.

- Decode twelve legacy SSE SQRT/MIN/MAX PS/PD/SS/SD forms directly
  in the Python JIT and portable native core. Reuse existing
  arithmetic and checked scalar/packed reads; preserve old scalar
  upper lanes, YMM high halves and flags, and reject incompatible
  prefixes before publication.

- Configure independent release thresholds and latches for ten final
  synthetic analog-to-button routes. Preserve each latch even when
  merged destinations obscure a transition; clear on disconnect or
  changed rule. A V5 filter profile installs all seven constituents
  together, preserving raw input and legacy single-threshold defaults.

- Enumerate the single descriptive virtual volume with tree-only
  FindFirstVolumeA/W, FindNextVolumeA/W and FindVolumeClose.
  Validate the complete GUID output before issuing a typed reference,
  share the existing search quota, preserve distinct close and
  exhausted-handle semantics and never enumerate host storage.

- Execute ordinary GFX10 binary32 and binary16 square roots in
  compact and promoted encodings. Compute integer-grid roots
  rounded once nearest-even; preserve signed zero and positive
  infinity, canonicalize invalid values, flush FP32 subnormal
  inputs while retaining FP16 subnormals. Keep masks and flags.

- Install all four synthetic voice automation targets with one checked
  profile: master and channels, signed stereo matrix and source rate.
  Validate every constituent before synchronization and retarget
  independently from the reached boundary. Keep the existing snapshot
  and scalar setters; no partial profile or unrelated control change.

- Decode the 32/64-bit memory-only MOVNTI forms directly in the
  Python JIT and portable native core. Preserve the interpreter's
  exact unaligned scalar stores and flags; reject register
  destinations and unsupported mandatory/LOCK prefixes consistently.

- Retarget the four independent virtual mix-bus gains and signed
  matrices as one checked output-boundary profile, with independent
  durations. Snapshot all four reached/target/remaining states and
  routed-voice counts under one frame number; reject malformed
  profile spans and late invalid constituents before synchronization.

- Query the absolute DOS projection of the single synthetic process
  image with QueryFullProcessImageNameA/W. Validate the in/out count
  and terminated path together, preserve both on a short or inaccessible
  buffer, and admit that one exact absolute alias in module lookup.

- Execute the four ordinary signed/unsigned short and FP16 conversions
  in compact VOP1 and promoted VOP3A. Round exact integer inputs once
  nearest-even; truncate finite half inputs toward zero with defined
  saturation and NaN handling. Retain the low WORD, clear active high
  halves and preserve inactive lanes and scalar flags.

- Query the one explicit UTF-8 code page through IsValidCodePage,
  GetCPInfo and both GetCPInfoEx layouts. Report fixed descriptive
  metadata and a bounded nonlocalized name, with complete checked
  output spans and no implicit ANSI/OEM or host code-page resolution.

- Configure independent monotone analog response curves for six
  virtual controller axes after axial/radial calibration. Preserve
  exact endpoints and raw/XInput state, then route the projected values
  through the existing maps. A V4 profile installs all six constituents
  together before emitting a filtered transition.

- Sample signed BC4 and BC5 component blocks through synthetic texture
  IDs 29 and 30. Interpolate signed normalized endpoints exactly before
  projecting to the existing linear byte sampler; retain full block
  spans, live data, mip/array addressing and swizzle/filter order.

- Atomically narrow and replace loop plans of up to four distinct
  pending PCM records at the same virtual output boundary. Check the
  complete guest descriptor array and all retained intervals before
  publishing any edit; promoted buffers remain outside the transaction.

- Switch the synthetic voice primary and four auxiliary targets
  atomically at one output boundary. A demoted primary starts at
  unity, other sends retarget from their reached gains, and the
  promoted primary clears its auxiliary envelope.

- Execute five ordinary FP16 integral and fractional rounding
  operations in compact VOP1 and promoted VOP3A. Round on the exact
  binary16 grid with signed zero and bounded nonnegative FRACT,
  preserving the existing typed constants and EXEC mask semantics.

- Admit the fixed-offset subset of dynamic time-zone calendar
  conversions and annual basic zone queries. Validate the entire
  432-byte record with empty registry key and disabled dynamic DST;
  snapshot overlapping inputs and retain the permanent UTC zone.

- Execute the six legacy SSE3 horizontal and alternating FP32/FP64
  arithmetic forms with exact aligned m128 operands and unchanged
  upper YMM halves. Share lane computation with the VEX path in
  the direct native core and decode ordinary forms in the Python JIT.

- Route ten calibrated analog directions into the synthetic filtered
  controller's digital mask with individually checked thresholds and
  destination bits. Preserve raw/XInput state; publish merged digital
  edges and extend the atomic filter profile without changing earlier
  layouts or default mappings.

- Execute the low-half V_LDEXP_F16 (compact/promoted) and VOP3A
  V_LDEXP_F32 scaling forms. Signed WORD/DWORD powers adjust the
  exact binary significand with one nearest-even rounding, gradual
  underflow, signed zeros/infinities and bounded extreme exponents.

- Peek at the unread synthetic PCM completion prefix and acknowledge
  it later by exact record comparison. Check complete guest spans
  before synchronization and consume all or none of the matched
  prefix; stale observations cannot acknowledge a different prefix
  after ordinary overflow or interleaved reads.

- Match more Win32-style filename patterns against the immutable
  virtual namespace: question marks collapse at periods/end of name,
  and a dot before a wildcard can match end of name. Keep literal
  brackets, checked leaf bounds and shared A/W enumeration; use
  iterative matching rather than translating patterns into regexes.

- Report nominal installed capacity in rounded-up KiB and available
  bytes for the single synthetic NUMA node through three checked
  Win32 memory queries. Share the existing backing-budget ledger,
  not host memory or reservation-only address space.

- Execute memory-only LDDQU and both VLDDQU widths with an exact
  unaligned guest span, unchanged flags and the legacy/VEX upper-half
  rules. Decode ordinary forms in the Python JIT and direct native
  core; reject reserved register and VEX.vvvv forms.

- Sample seven linear IEEE binary16/binary32 texture channel layouts.
  Project each exact clamped component to a byte before swizzle and
  filtering, with deterministic NaN/infinity handling. Preserve
  natural channel alignment and complete live encoded pitched,
  mip, array and multisample spans.

- Admit all six original PCM encodings in both interleaved and planar
  5.1/7.1 layouts. Normalize every channel (even excluded LFE and
  out-of-region samples) before the existing fixed s16 stereo
  projection; preserve original format metadata, finite loop plans,
  tagged queueing and complete-span checks for 20 additional layouts.

- Inspect bounded PE debug-directory descriptors on explicit request.
  Validate reserved fields, complete mapped/file-only extents and
  matching RVA/file coordinates without interpreting data contents.
  Show numeric metadata only; ordinary execution still ignores it.

- Capture independent mapped digital button edges, including held-button
  remapping, many-to-one routes and disconnect/reconnect. Read one
  transition or a checked batch with a separate per-slot overflow count;
  raw buttons, packet queues and named XInput remain independent.

- Admit class-zero process/thread memory-priority information as
  descriptive guest metadata: checked four-byte values, process default
  and independent explicit thread overrides, retained exit history.
  No working-set, permission, scheduling or host memory changes.

- Sample three packed linear two-byte texture views: blue-low B5G6R5,
  B5G5R5A1 and B4G4R4A4. Project exact normalized fields to RGBA8 before
  swizzle and filtering, with complete encoded spans in pitched, mip,
  array and multisample draws.

- Open existing immutable virtual files or explicit directories by
  their published 64/128-bit identities. Validate the complete
  descriptor and both stack arguments, use the common sharing and
  allocation rules and start a fresh position/continuation without
  consulting the current path or any host volume.

- Retain opt-in non-consuming absolute sample histories separately for
  each synthetic mix bus. Observe signed unclipped post-bus stereo samples
  before device routing, preserving the original mixed PCM and clocks;
  checked reads retain no more than two seconds per enabled bus.

- Broadcast ordinary RGBA8 and D32/S8 rectangles to every explicit
  multisample plane using checked complete spans, source snapshots
  and exact row writes. Keep draw state and untouched bytes unchanged,
  and validate all source stencil words before publication.

- Admit ASCII A variants and checked A/W Ex creation for private
  synthetic events, mutexes, semaphores and waitable timers. Share
  the existing case-sensitive namespace; reject unsupported flags
  and access masks before publication.

- Sequence up to 32 finite virtual motor pairs per controller.
  Freeze the validated duration/level records, advance exact boundaries
  in chronological slot order and expose one checked sequence snapshot.
  Preserve legacy request cancellation and output gating.

- Extend private read-only file range arbitration with nonblocking
  LockFileEx/UnlockFileEx shared and exclusive requests, checked
  Win64 offset records, exact one-record unlock and last-alias
  cleanup. Shared ranges allow reads; no host or asynchronous locks.

- Add optional independent paired radial threshold/saturation curves
  after axial stick calibration and before analog routing. Preserve
  the legacy profile and raw input; an extended 68-byte profile
  installs all filter fields atomically, with checked individual
  eight-byte radial records.

- Route a single synthetic PCM voice simultaneously to its primary
  stereo bus and up to three independent Q16 auxiliary destinations.
  Keep source advancement and completion accounting singular; checked
  snapshots report one output boundary and each static send gain.

- Admit user32 LoadStringA/W in the one synthetic guest module: exact
  sixteen-record counted UTF-16 blocks, bounded ordinary IDs and output
  spans, ASCII-only A copies and non-owning W pointers without requiring
  terminators in the source. No external files or locale services.

- Admit the unmodified V_CVT_RPI_I32_F32, V_CVT_FLR_I32_F32
  and V_CVT_OFF_F32_I4 in both wave32 encodings. Distinguish
  half-up ties from nearest-even, use exact signed saturation, and
  map signed low-nibble interpolation offsets to binary fractions.

- Observe all four virtual controllers at a single guest tick through
  GetControllerDeviceSnapshot: independent raw and filtered packet
  identities and the named XInput state, with a connection mask and
  explicit enable flag. One checked 400-byte non-consuming record.

- Project the one synthetic PE module through PSAPI GetModuleBaseNameA/W
  and GetModuleFileNameExA/W and their K32 aliases. Use checked exact
  byte/code-unit prefixes with a terminator, the existing fixture names
  and current-process identity only; no host process inspection.

- Expose the validated resource tree through opt-in module-local
  FindResourceA/W, FindResourceExA/W, SizeofResource, LoadResource and
  LockResource. Retain frozen descriptors and exact relocated
  identities, with bounded names, deterministic languages and no
  copied payload, host resources or allocation.

- Admit ordinary resource-bearing PE fixtures after checking a bounded
  three-level type/name/language resource tree, UTF-16 and numeric keys,
  metadata intervals and file-backed leaf spans. Add metadata-only
  inspect-pe --resources; no resource lookup or payload decoding.

- Complete the signed/unsigned vector bitfield pair with V_BFE_I32.
  Mask both selectors to five bits and extend the last real
  source bit, including end-of-word fields. Reuse the checked
  VOP3A decode, EXEC-masked publication and shared literal.

- Project the supplied read-only virtual volume into legacy
  GetDiskFreeSpaceW/A geometry with fixed 512-byte sectors and
  checked four-DWORD outputs. Preserve exact byte capacity and
  root-only aliases; no allocation or host storage added.

- Add checked selective read and peek batches to the shared synthetic
  XInput keystroke FIFO, preserving other slots and untouched tail
  bytes. Publish a non-consuming 32-byte occupancy and saturating global
  loss snapshot. Retain the named single-record API and raw histories.


- Give the final synthetic device an independent signed stereo matrix
  and frame-clock envelope. Transform the unclipped sum of bus outputs
  with the matrix and device gain before one rounding and final s16
  saturation. Preserve the existing gain-only record and expose a
  checked combined device matrix/gain snapshot.


- Give each synthetic stereo mix bus an independent signed 2×2
  matrix and output-clock ramp. Apply the matrix and bus gain to
  the unclipped sum with one rounded result per channel; retain
  identity-matrix compatibility. Publish a checked combined gain,
  matrix and assignment snapshot without changing the existing
  bus-state record.


- Add bounded SystemTimeToTzSpecificLocalTime and
  TzSpecificLocalTimeToSystemTime conversions for explicit fixed
  minute biases or the null synthetic UTC zone. Require disabled
  transition months and checked complete input/output records,
  recompute Gregorian weekdays and reject domain overflow before
  publication. Do not change the active synthetic zone or clock.


- Add a bounded ReOpenFile service for existing immutable regular-file
  identities. Fresh handles have independent positions and read-share
  state, select only a subset of the source's modeled read rights,
  and participate in the regular open quota and sharing checks. Zero
  flags only; no host filesystem, privilege or write/delete behavior.


- Enforce two-way FILE_SHARE_READ compatibility for immutable data
  and directory-list opens at a canonical file identity. Metadata
  opens remain independent; duplicate references retain the original
  sharing mode until last close. Conflicts return error 32 before
  handle allocation. No write/delete sharing, host locks or cross-
  process file table is introduced.


- Add independent one-shot virtual motor requests with checked
  guest-clock deadlines and exact requested/effective state snapshots.
  Expire in chronological slot order before same-tick scripts, including
  while XInput is disabled; ordinary setters and disconnection cancel
  deadlines. Preserve transition FIFO semantics and input revisions.


- Route synthetic voices to four fixed stereo mix buses with
  independent output-clock Q16 gain ramps. Sum routed voice
  contributions per bus without clipping, apply the bus gain once,
  sum bus outputs, then apply device gain and final saturation.
  Publish route and exact bus-envelope/assignment snapshots; retain
  source cursors, queues and completions through route changes.


- Expose bounded lstrlenA/W, CompareStringOrdinal and FindStringOrdinal
  under the explicit guest environment opt-in. Preserve raw WCHAR
  ordering and indexes, counted NULs and exact readable spans; limit
  ignore-case mapping to ASCII and search to four explicit directions
  with nonempty values. Bind the fifth/sixth Win64 arguments and
  distinguish no match from invalid arguments through last error.


- Decode six register-only GFX10 VOP3P signed and unsigned 16-, 8-
  and 4-bit dot products with explicit dword addends, wrapping or
  optional final signed/unsigned dword saturation. Require canonical
  selection fields and preserve EXEC/VCC/SCC, aliases and inactive
  lanes. Six regressions compare independently unpacked products,
  exact assembler bytes and authored texture output.


- Add FindFirstStreamW and FindNextStreamW for the sole immutable
  unnamed data stream in the explicit virtual file store. Publish the
  fixed 600-byte stream record, distinguish directory/stream exhaustion
  from invalid handles, share the bounded search-reference quota and
  close through FindClose. No named alternate streams or host I/O.


- Add explicit CP_UTF8 MultiByteToWideChar and WideCharToMultiByte
  imports under the environment opt-in. Accept checked counted or
  terminated input, size-only probes, strict or deterministic U+FFFD
  replacement and complete disjoint outputs. Consume the six- and
  eight-argument Win64 calls; no host code page or locale is used.


- Decode signed and unsigned 24-bit low/high product operations in both
  ordinary GFX10 VOP2 and unmodified promoted VOP3A forms, plus the
  compact signed-byte V_DOT4C_I32_I8 accumulator. Read the old vector
  destination before writing the dot result; preserve inactive lanes
  and scalar masks. Six regressions cover independent integer products,
  packed signed bytes, exact encodings and authored texture output.


- Add a checked non-consuming GetVoicePlaybackHorizon snapshot for
  finite and unbounded PCM playback. Report exact rational remaining
  source distance across admitted loops and pending buffers, and the
  earliest output-frame drain boundary with the current gate and
  remaining rate ramp. Paused and infinite voices use explicit
  unbounded-output markers; no future controls or host time are assumed.


- Expose the sole synthetic PE's relocated MODULEINFO and module
  inventory through the three PSAPI names and their K32 aliases.
  Require the current process pseudo-handle, bounded complete
  outputs and checked filters; consume the fifth guest argument of
  EnumProcessModulesEx. No host process or DLL is enumerated.

### Fixed

- Complete direct native VHSUBPS/PD and route all twelve VEX horizontal
  and alternating floating-point forms through decoded Python JIT and
  checked native operands. Preserve each 128-bit half, aliases, flags
  and upper-half semantics. Seven regressions compare real AVX guest
  bytes, rounding ties, synthetic NaN witnesses and exact memory spans.


- Route twenty VEX horizontal integer, unsigned-by-signed byte
  multiply-add and absolute-value forms through shared interpreter and
  direct decoded Python JIT semantics. The native structural path
  now checks the entire unaligned m128/m256 operand before a write,
  including rejected split mappings and reserved unary source fields.
  Seven regressions compare real AVX2 guest bytes, signed boundaries,
  alias snapshots and exact spans.


- Complete the packed AVX interleaves with VUNPCKL/HPS and VUNPCKL/HPD
  at both vector widths. Route all thirty-two integer/FP unpack and
  signed/unsigned saturating pack forms through shared interpreter and
  direct decoded Python JIT semantics. Require a complete readable
  native vector span and preserve raw FP bits, alias snapshots and
  the correct independent 128-bit halves. Seven regressions compare
  real AVX2 guest bytes and exact spans.


- Route the remaining fifty VEX integer lane-table forms (products,
  multiply-add, signed/unsigned extrema, signs and qword comparisons)
  through direct decoded Python JIT and shared interpreter semantics.
  Extract high signed product bits in native C without implementation-
  defined signed shifts. Seven regressions compare real AVX2 guest
  bytes, exact spans, aliases, wrapping edges and rejected prefixes.


- Decode all twenty VEX signed/unsigned saturating add/subtract and
  rounded unsigned average forms directly in Python JIT, using the
  existing interpreter helpers. Native integer lane-table forms now
  require the mandatory prefix and a complete readable vector span,
  including widening products. Seven regressions compare real AVX2
  guest bytes, aliasing, exact spans, and invalid prefixes.


- Route all fifty-two map-1 packed wrapping arithmetic, equality, signed
  greater-than and logical VEX forms through shared interpreter and
  decoded Python JIT semantics. Add the packed-double bitwise forms to
  the native path and preflight full native source spans. Preserve
  aliases, flags and inactive upper halves as specified by vector width.
  Six regressions compare real AVX2 bytes and exact memory boundaries.


- Complete the twenty-four packed VEX move forms, including the missing
  VMOVUPD/APD load and store encodings at both widths. Reserve vvvv on
  all packed moves and preflight complete native spans before reads or
  stores. Preserve raw bits, alignment checks, flags and alias behavior.
  Six regressions compare actual guest bytes against AVX hardware.

- Correct both VMOVSS/SD register encodings to use the independent
  merge source and zero the unused XMM bits on memory loads. Require
  reserved vvvv on memory forms, preserve exact scalar store spans
  and decode the four opcode/prefix combinations directly in Python
  JIT. Six regressions compare real AVX bytes and fault boundaries.

- Make all twenty-eight packed AVX arithmetic forms require the complete
  source in a single readable span, and reject reserved vvvv for packed
  square root. Share the interpreter and decoded JIT arithmetic helper;
  keep alias snapshots, raw source values and modeled flags. Six
  regressions compare real AVX bytes, both widths and memory boundaries.

- Correct the scalar AVX arithmetic merge, add the scalar square-root
  forms to the direct native path, and decode all fourteen SS/SD forms
  directly in Python JIT. Read exactly m32/m64, preserve the first
  source's unused XMM bits and clear only the upper YMM half. Six
  regressions compare real AVX bytes, aliases and fault boundaries.

- Route all six VPTEST/VTESTPS/VTESTPD forms through decoded Python
  JIT, and require a single full readable native vector span before
  changing flags. Preserve DF and both entire vector registers.
  Six additional regressions exercise exact bytes, flag consumers,
  unaligned RIP/SIB operands and fault atomicity.

- Route all twelve packed VEX shuffles (VPSHUFD/HW/LW, VSHUFPS/PD
  and VPSHUFB at both vector widths) through decoded Python JIT and
  a single native handler. Require a complete readable vector span
  in one mapping, keep ignored W/control bits and operand aliases,
  and preserve flags. Six regressions compare actual AVX2 bytes.

- Route all thirteen scalar and 128-bit tuple AVX/AVX2 broadcasts
  through decoded JIT and direct native execution, including the
  missing VBROADCASTI128. Check exact operand widths before retirement,
  reject reserved W/vvvv and tuple register/width encodings, and
  preserve raw floating bits and aliases. Six regressions compare
  the same instruction bytes with hardware.

- Make all sixteen AVX/AVX2 masked memory move forms use only selected
  element spans. Native qword and store forms now share the checked
  path with floating and dword loads; the Python JIT decodes them all.
  Load publication and store preflight are deterministic on faults,
  zero masks do not access memory, and reserved W/register encodings
  are rejected. Six regressions compare all masks and actual AVX2 bytes.

- Use the full five-bit AVX floating-point comparison predicate rather
  than aliasing it to the three-bit SSE predicate. Add scalar mask
  comparisons in both encodings and direct decoded/native execution
  for all ten forms, with exact memory widths and source snapshots.
  Six regressions compare all immediate bytes, ordered/unordered
  relations, special values, aliases, faults and actual AVX bytes.

- Correct variable VPERMILPD's bit-1 selector and the independent
  256-bit immediate qword controls. Route all twelve in-lane and
  full-width AVX/AVX2 element permutation forms through decoded
  Python JIT and direct native execution. Reject reserved L/W and
  immediate vvvv fields, check complete memory operands and preserve
  alias snapshots. Six regressions compare real AVX2 bytes, every
  immediate, variable controls and invalid spans.


- Route all six AVX/AVX2 whole-128-bit lane transfer forms through
  decoded Python JIT operands and one native handler. Require L=1,
  W=0, and reserved vvvv on extraction. Check the entire m128/m256
  source or m128 destination before publishing either half; even a
  zeroing permute must read its complete operand. Six regressions
  cover every immediate, seeded raw vectors, aliasing, exact unaligned
  RIP-relative spans, reserved fields, and real AVX2 byte execution.

### Added

- Add one checked per-slot controller filter profile containing all
  six calibration pairs, fourteen digital routes and six analog routes.
  Validated replacements apply due script changes under the old
  configuration and publish only the final filtered state. Queries
  remain independent of polling; raw state, keys and motors are untouched.


- Add V_MAD_U16 and V_MAD_I16 with independent source/destination
  halfword selection and optional final integer saturation. Use the
  full product-plus-addend before wrapping or clamping, preserve the
  opposite destination half and honor the active lane mask. Six
  regressions exercise exact GFX10 encodings and both domains.


- Add descriptive current-process GetPriorityClass and SetPriorityClass
  with six checked classes. New Toolhelp snapshots freeze the process
  base and class-relative thread base priorities; existing snapshots,
  independent thread levels and boost flags stay unchanged. No native
  priority, scheduler or background resource modes are introduced.


- Narrow a still-pending PCM region with `TrimVoiceQueuedRegion` in
  original source coordinates. Keep the original format and extent,
  preserve a contained finite loop by rebasing its local indices, and
  reject expansion or a trim that cuts the loop. Six regressions cover
  exact bounds, all source formats, mixed histories and guest imports.


- Add the first wave32 floating-point class masks: V_CMP_CLASS_F32 and
  V_CMPX_CLASS_F32/F16 in compact and unmodified VOP3A encodings.
  Classify raw signaling/quiet NaNs, signed infinities, normal values,
  subnormals and zeros without conversion, and intersect EXEC only for
  CMPX. Keep ordinary F16 destinations and ambiguous typed mask inline
  selectors outside this verified subset.


- Add the opt-in GlobalMemoryStatusEx query: the 64-byte x64 record
  describes the configured guest backing budget and the union of mapped
  and reserved virtual addresses. Reserve/commit/decommit transitions,
  other memory arenas and clipped address boundaries remain distinct.
  No host memory, paging or allocation guarantee is inferred.


- Relocate a contiguous still-pending PCM interval with
  `MoveVoiceQueuedRange`, interpreting the destination after removal.
  Check the full bounded arguments before synchronization and the
  actual pending indices afterwards. Move complete records without
  editing current playback or fabricating completions. Six regressions
  cover FIFO permutations, mixed source formats, loops and lookahead.

- Add the twelve signed and unsigned short relational predicates in
  GFX10 VOPC and unmodified VOP3A (including both CMPX encodings).
  Interpret only the low 16 input bits, snapshot aliased scalar sources,
  respect EXEC and keep SCC unchanged. Refuse adjacent CLASS/reserved
  opcodes and float inline selectors for this integer subset. Six
  regressions cover all short patterns, explicit predicates and masks.

- Expose the explicit creation string through `GetCommandLineA` as a
  permanent exact ASCII projection, independent of the wide PEB string
  and owned environment copies. Map only on demand, refuse unrepresentable
  text and check ownership on repeated calls. Six regressions cover
  exact bytes, quotas, mutation isolation and repeated guest imports.

- Allow a finite loop plan to be replaced or cleared for one pending
  PCM record after synchronizing the output clock. Validate the exact
  descriptor and selected play extent, preserve the current buffer,
  retained metadata and FIFO order. Six regressions cover mixed queues,
  edited lookahead, promotions and checked guest imports.

- Add GetEnvironmentStringsA and FreeEnvironmentStringsA over the
  same explicit environment as their wide counterparts. Exact read-only
  ASCII snapshots share the existing 32-slot quota and require their
  matching release function; non-ASCII entries fail without allocating.
  Six regressions cover mixed mutations, lifetimes and guest imports.


- Add six signed and unsigned 16-bit VOP3A minimum, maximum and
  median forms with all four independent OP_SEL bits. Preserve the
  other destination half and inactive lanes. Six regressions compare
  full short patterns, rank ties, modifiers, aliases and authored textures.

- Add descriptive HeapQueryInformation and HeapSummary for live default
  and private guest heaps. Report standard compatibility, exact size
  probes and logical/owned-backed extents without consulting host memory.
  Six regressions cover independent heaps, retained capacity, exact span
  checks, seeded allocation histories and the fifth guest argument.

- Add per-slot filtered analog routing after calibration, with exact
  six-byte Set/GetControllerAnalogMap records. Allow trigger selection,
  signed stick routing, suppression and duplication with saturating
  inversion. Six regressions cover all configuration combinations,
  complete signed inversion, timeline histories and guest imports.

- Supply GetLongPathNameA/W and GetShortPathNameA/W for the explicit
  immutable tree. In the absence of an alias table, preserve the
  spelling of an existing name with exact bounded output. Six tests
  cover case/relative paths, Unicode, missing names, aliases, sizes
  and repeated imported calls.

- Implement VOP3A unsigned short V_ADD_NC_U16 and V_SUB_NC_U16,
  including independent source/destination half selection and optional
  widened-result saturation. Keep the opposite destination half and
  inactive lanes unchanged. Six regressions cover all halfword patterns,
  modifier combinations, masks, aliases, selectors and authored textures.

- Allow cancellation of an exact pending PCM interval or all queued
  records with a matching QWORD tag. Decide against the synchronized
  FIFO, leave the current record and surviving metadata intact, and
  never fabricate completion records. Six regressions cover partial
  cancellation, duplicate tags, mixed formats, lookahead and guest imports.

- Add ASCII GetEnvironmentVariableA, ExpandEnvironmentStringsA and
  SetEnvironmentVariableA to the explicit process environment. Share
  the wide lookup, expansion and checked mutation transaction; return
  byte counts and reject unrepresentable output without publishing.
  Six regressions cover mixed A/W state, bounded spans, immutable wide
  snapshots and repeated named imports.

- Add the VOP3A-only signed dword add/sub forms V_ADD_NC_I32
  and V_SUB_NC_I32 with wrapping or optional signed saturation.
  Widen before limiting the result and retain ordinary EXEC masks,
  source snapshots, literals and SCC/VCC. Six regressions cover
  exact encodings, overflow boundaries and authored textures.


- Implement three unmodified VOP3A packs: unsigned and signed dword
  inputs saturate independently to 16 bits, and V_PACK_B32_F16
  copies raw halfwords without arithmetic or NaN rewriting.
  Six regressions cover all representable short/half patterns,
  out-of-range values, typed inline constants, aliases, masks,
  reserved encodings and authored RGBA output.

- Add four descriptive process/thread priority-boost controls. A process
  update replaces live thread flags and sets the default for new workers;
  thread-specific overrides do not change the process default. Exact
  DWORD BOOL snapshots preserve last error on success; retained exited
  worker metadata is frozen. Six regressions cover seeded histories,
  handle lifetime, output spans, scheduling and repeated guest imports.

- Implement all six VMOVMSKPS/PD and VPMOVMSKB register-only AVX/AVX2
  forms with both vector widths. Raw sign extraction zero-extends the
  GPR result without altering vector data or flags. Decoded JIT and
  direct native execution reserve vvvv and ignore W. Six regressions
  cover every physical source bit, raw floating encodings, extended
  registers, rejected forms and actual hardware byte execution.

- Retain the original supplied frame extent and selected half-open
  play bounds for every admitted PCM buffer. GetVoicePlayRegions
  exposes the current and pending regions in an exact 128-byte
  snapshot; promotion, repeats, seeks, replacement and cancellation
  preserve or retire the correct records. Playback and existing
  query layouts are unchanged. Six regressions cover all formats,
  seeded FIFO histories, exact spans and repeated guest imports.

- Add per-slot SetControllerButtonMap and GetControllerButtonMap for
  the existing synthetic filtered controller view. Fourteen checked
  digital routes preserve opaque raw bits and merge duplicate
  destinations; only visible filtered changes advance its revision.
  Six regressions cover all digital combinations, independent raw
  and XInput history, timeline ordering, exact spans and repeated imports.

- Add V_PERM_B32 and V_XOR3_B32 to the unmodified VOP3A wave32
  subset. Each byte permutation selector covers all 256 values,
  including signed-halfword expansion, zero and ones. Six regressions
  cover complete selector/sign classes, independent parity, aliases,
  sparse EXEC and a guest-rendered channel-reordering texture.

- Expose QueryThreadCycleTime and QueryProcessCycleTime as checked
  QWORD snapshots of raw synthetic dispatch counts, independent of
  FILETIME scaling and idle clock jumps. Retained exited workers are
  queryable and the total includes closed workers. Six regressions
  cover seeded scheduling history, saturation, exact spans, lifetime
  and repeated Win64 imports.

- Admit finite loop descriptors when replacing or appending any of the
  seventeen supported PCM source formats, including planar surround.
  Reuse exact interleaved/plane snapshot and normalization checks;
  preserve source metadata, voice controls and completion history.
  Six regressions compare expanded numeric paths, seeded mixed-format
  FIFO transitions, failure atomicity and repeated guest imports.

- Add V_XNOR_B32 in both compact and extended encodings, plus
  V_BFM_B32, V_BCNT_U32_B32 and both masked bit counts in VOP3A.
  The low prefix count uses physical lane position even with sparse
  EXEC; the high form copies its accumulator in wave32. Six
  regressions cover published bytes, all mask widths and offsets,
  every bit position, seeded inputs, aliasing and a guest texture.

- Add HeapValidate and a busy-only HeapWalk over the existing synthetic
  process/private heap ledger. Check exact owned logical extents and
  caller-owned 40-byte walk records, distinguish exhaustion from invalid
  cursors or inconsistent backing, and preserve last-error conventions.
  Six regressions cover independent cursors, stale mappings, exact spans,
  seeded allocations and repeated Win64 imports.

- Admit finite per-buffer loop plans to the synthetic PCM FIFO through
  checked mono/stereo descriptors and observe current/pending plans in
  a fixed non-consuming snapshot. Promotion, lookahead and bulk cursor
  traversal include every pending loop without walking individual wraps.
  Six regressions compare independent frame ledgers, filters, long
  clock advances, cancellation, exact spans and repeated guest imports.

- Add the three VOP3A full-width integer low/high product forms and
  eight mixed three-source integer shift/add/OR/AND and halfword
  multiply-add forms. Use complete scalar/vector source snapshots,
  exact low-five-bit counts and wrapping dword results. Six regressions
  cover published bytes, seeded groups, every halfword pattern, aliases,
  masks and a two-channel guest texture.

- SearchPathA/W now find the first ordinary file in an explicit ordered
  virtual directory list (or the virtual current directory), including
  optional extension selection and exact canonical file-part pointers.
  Validate all input paths and both output spans, including aliased
  inputs and insufficient-buffer probes. Six regressions cover ordered
  search, seeded histories and repeated six-argument guest imports.
  No host, registry or module search participates.

- Preserve original admitted PCM channel count, sample width, encoding
  and interleaved/planar layout alongside each normalized buffer. The
  new GetVoiceSourceFormats snapshot identifies live current and
  pending records even with repeated or zero tags, with exact checked
  output and no raw data retention or mixer changes. Six regressions
  cover every format import, mixed FIFO timelines and authored imports.

- Add opt-in synthetic held-key timing to the shared XInput keystroke
  FIFO. Checked delay/period configuration is independent of button
  and packet revisions; repeat flags, per-key deadlines, disconnect
  and enable transitions, bounded arithmetic catch-up and saturating
  loss accounting preserve deterministic order. Six regressions compare
  exact boundaries, seeded event histories, huge clock jumps and
  authored PE imports. No host input or native timing is involved.


- Accept the integer VOP3P CLAMP modifier on signed/unsigned packed
  multiply-add, add and subtract. Saturate each exact widened result
  once before truncation, keeping unclamped wrap behavior, independent
  half routing and EXEC masks. Six regressions cover all short
  patterns, overflow/cancellation, selectors, aliases, reserved
  modifiers and an authored saturated two-channel texture.


- Accept six-argument FindFirstFileExA/W with both standard and
  basic record levels, name matching or immediate-directory-only
  filtering, null search-filter pointer and the advisory large-fetch
  flag. Reuse the bounded shared search cursor, applying directory
  filtering before narrow projection. Six regressions check supported
  combinations, reserved arguments, exact output spans, Unicode cursor
  continuation, a seeded independent search ledger and repeated PE imports.


- Admit independently mapped signed-16 stereo, 5.1 and 7.1 PCM
  planes through twelve explicit tagged/untagged submit and queue
  imports. Snapshot the complete QWORD pointer table and every
  complete nonzero plane before synchronization, including omitted
  LFE, then normalize through the existing stereo FIFO. Six
  regressions compare numeric frame projections, mixed queues,
  source aliases and mutation, exact/invalid spans, capacities and
  actual authored PE imports.


- Count actual scheduler idle jumps separately from thread dispatches,
  and expose checked optional FILETIME records via GetSystemTimes.
  In the synthetic single-processor model kernel duration includes
  idle time, and user duration includes all recorded dispatches.
  Six regressions cover clock edits, retained worker history,
  saturation, optional/invalid outputs and authored timed sleeps.


- Execute the unmodified VOP3A V_FMA_F16 opcode with exact finite
  product-plus-sum on the binary16 subnormal product grid, rounded
  once. Retain the old upper destination half as specified for low
  OP_SEL, preserve inactive lanes and use typed inline inputs. Six
  regressions compare all half encodings, exact rational rounding,
  special values, aliases, masks and an authored fused gradient.


- Read a virtual file synchronously from the explicit 64-bit offset in
  a checked x64 OVERLAPPED record, with immediate success/status/count
  and updated shared file cursor and offset. Require a null event,
  reject positive positioned EOF without publication and allow the
  optional count output. Six regressions cover shared/independent
  cursors, 4,096 seeded reads, short and zero-length reads, full-width
  offsets, malformed spans and repeated authored imports.


- Execute all sixteen FP16 ordered/unordered predicate pairs in
  VOPC and VOP3A, including CMPX forms with the checked e64 EXEC
  destination. Read typed half inline constants, ignore high source
  halves, equate signed zeros and keep VCC/SCC independent of EXEC
  intersections. Six regressions compare all half encodings, 64
  public instruction forms, mask lifetimes and an authored texture.


- Add legacy DPPS/DPPD and VEX.128 VDPPD, and correct the existing
  VDPPS.128/.256 product/broadcast masks and pairwise rounded sum.
  Decode all five forms directly in the Python JIT and native core;
  preserve legacy upper YMM, zero VEX.128 upper YMM, and preflight
  complete memory operands. Six regressions compare all 256 masks,
  directed and seeded finite results, selected/masked NaNs, invalid
  spans and 11,970 GNU host hardware results.


- Query elapsed 100 ns interrupt time via all four named methods in
  the deterministic working-state clock, and compare complete FILETIME
  records as unsigned values with a Win64 LONG result. Six regressions
  cover units, saturation, scheduler idle time, full-width ordering,
  invalid spans and repeated authored imports in all four CPU modes.


- Select raw FP16 minima, maxima and medians using the ordinary
  e32/e64 min/max and three-source VOP3A min3/max3/med3 encodings,
  with the fixed IEEE-style NaN payload and signed-zero rules.
  Six regressions compare all half patterns, directed and seeded
  triples, typed constants, aliases, masks and an authored gradient.


- Convert between FILETIME and DOS date/time WORDs within the fixed
  UTC clock. Check every calendar field, use deterministic two-second
  truncation, validate both output spans before publishing and consume
  the low WORDs of the reverse Win64 arguments. Six regressions cover
  all calendar days and both 16-bit field spaces, precision boundaries,
  aliases and repeated authored imports.


- Execute four unmodified RDNA 2 FP16 binary arithmetic operations
  in e32 and e64 forms: add, subtract, reverse subtract and multiply.
  Round exact fixed-point sums/products directly to binary16 in the
  existing nearest-even synthetic mode; preserve signed zeros,
  gradual underflow and canonical NaNs. Six regressions compare all
  half patterns and exponent boundaries, typed constants, aliases,
  masks and authored pixel output.


- Return the existing canonical FILE_NAME_INFO record through
  FileNormalizedNameInfo (24), and query the immutable directory
  case policy through FileCaseSensitiveInfo (23) with read-attributes
  access. Six regressions cover UTF-16 names and aliases, exact and
  short spans, handle lifetime, enumeration cursors and repeated
  authored imports; the flat namespace remains unsupported.


- Compile legacy XMM PALIGNR directly in the Python JIT, native
  interpreter and emitted blocks. Share the native lane helper with
  VPALIGNR without changing its lane boundaries or destination width.
  Six regressions compare all 256 immediate values, register aliases,
  complete memory operands, RIP/SIB addresses and 768 SSSE3 hardware
  results; flags and the legacy upper YMM half remain unchanged.


- FileIdBothDirectoryInfo and FileIdBothDirectoryRestartInfo return
  complete synthetic directory entries with the 64-bit file ID at
  offset 96, zero short-name fields and UTF-16 names at offset 104.
  Both share continuation and restart with the existing directory
  layouts, including duplicate handles. Six regressions cover exact
  capacities, identities, failed restarts and authored mixed queries.

- Execute all four SSE4.2 packed string compare forms and their
  VEX.128 encodings. Support explicit signed 32/64-bit and
  implicit zero-terminated fragment lengths, byte/word signed
  or unsigned predicates, all aggregations and polarities,
  implicit index/mask outputs and modeled status flags.
  Six regressions compare all control bytes, seeded fragments,
  signed length extrema and 10,768 GNU x86-64 hardware results.

- GetVoiceQueueState observes active and pending PCM metadata in a fixed
  96-byte record with QWORD tags, source lengths, and the current loop
  region/count. Empty and unused records are cleared; the query checks
  the full writable span before synchronizing and consumes neither
  queued buffers nor completion records. Six regressions cover FIFO
  crossings, exact spans/limits, loop tails, cancellation, and repeated
  authored imports.

- Expose the fixed ideal processor through GetThreadIdealProcessorEx,
  SetThreadIdealProcessorEx and SetThreadIdealProcessor. Check the
  full four-byte PROCESSOR_NUMBER and optional aliased output;
  distinguish the low-DWORD zero preference and Win64 query sentinel
  64 from unsupported processors. Six regressions cover lifetimes,
  topology, exact spans, seeded queries and repeated authored imports.

- Execute S_BITSET0_B64 and S_BITSET1_B64 in both bounded scalar
  dispatches. Select any bit of the old ordinary SGPR pair using a
  dword index, including either-half aliases, inline integers and
  literals, with unchanged SCC, EXEC and VCC. Six regressions cover
  all 64 positions, exact encodings, aliases, invalid operands and
  authored texture output.

- Execute the sixteen ordinary-register RDNA 2 SOPK immediate
  arithmetic/comparison forms in both the scalar and wave32 dispatches.
  MOVK/CMOVK and ADDK/MULK use signed immediates, CMPK distinguishes
  signed and unsigned extensions, and the single-word format requires
  no literal. Six regressions cover all 65,536 move immediates and
  4,864 arithmetic/predicate witnesses, empty EXEC and authored
  texture generation without hardware register or mask changes.

### Fixed

- Bind three narrow volume-discovery imports in the explicit virtual
  tree: GetLogicalDriveStringsA, GetDriveTypeA and GetVolumeInformationA.
  Reuse the W volume identity and checked eight-argument writer;
  ASCII multi-strings and labels use byte capacities, with exact
  spans and no host code page or host drive discovery. Six regressions
  exercise optional outputs, 2,048 root aliases, malformed narrow
  inputs, span/alias failures and repeated authored PE imports.

- Support MPSADBW and both VMPSADBW widths in the interpreter, decoded
  Python JIT and direct native core. The immediate selects separate
  fixed and sliding four-byte blocks in each lane. Full-span reads
  precede aliased register writes; legacy preserves upper YMM, VEX.128
  clears it and VEX.256 replaces it. Six regressions compare all
  immediate bytes, seeded inputs, exact spans and 8,208 GNU hardware
  results. Emitted blocks still delegate these forms.

- Repeated audio, graphics/ring, clock and synchronization imports now
  all bind to their opted-in synthetic device or service table. The IAT
  slots remain distinct, but each named function shares its callback
  (including stack-argument wrappers) across repeated descriptors.
  All 143 named entries are covered in both repeated-slot layouts;
  authored PE programs verify shared state in all four engines.

- CVTPS2PD and CVTPD2PS now compile in all four execution paths.
  The shared native helper takes the exact m64/m128 source, snapshots
  both lanes before writeback, and preserves scalar flags and upper YMM
  halves. Four regressions include an actual SSE2 oracle and short reads.

- All twelve legacy PMOVSX/PMOVZX widening operations now compile in
  the Python JIT and both native execution engines. The direct VEX
  core handles the twelve operations at both vector widths, and
  VPMOVSXBD now reads its exact m32/m64 source instead of m128.
  VEX reserved vvvv encodings fail before any data access; the Python
  JIT also compiles the valid VEX forms. Eight tests cover real
  SSE4.1/AVX2 results, narrow memory bounds and register aliases.

- Legacy PSIGNB/W/D and PMULHRSW now compile in the Python JIT and
  both native engines. Native VPMULHRSW no longer saturates the
  signed-minimum pair: the rounded result wraps to 0x8000, matching
  the interpreter and actual SSSE3/AVX2 instructions. Explicit floor
  division gives the same positive-direction midpoint rule for
  negative products without relying on signed right shifts.

- Guest heap release now retains ownership records and does not unmap a
  replacement region if trusted setup removed or replaced the original
  mapping. Duplicate memory-service imports are all bound.


- PABSB/W/D now compile in the Python JIT and both native engines.
  Legacy forms share the existing VEX magnitude helper and retain
  unsigned signed-minimum magnitudes. VPABSB/W/D reject reserved
  VEX.vvvv encodings before attempting to read their source.

- Direct native VPSHUFB now treats VEX.vvvv as data and ModRM r/m as
  the mask in both vector widths. Legacy PSHUFB register and memory
  forms also run in the Python JIT and both native execution engines.
  Every mask byte is covered; GNU SSSE3/AVX2 oracles verify operand order.

- PMADDUBSW and VPMADDUBSW now interpret the first operand as unsigned
  bytes and the second as signed, matching the native VEX path and
  actual SSSE3/AVX2 hardware. Legacy register and memory forms are now
  covered by the Python JIT and both native execution engines.

- VSHUFPD now uses one immediate bit per output qword, including
  the two independent high-lane selectors at 256 bits. Native
  VSHUFPS/PD RIP-relative reads now include the trailing imm8 when
  resolving their memory address.

- VEX VPMADDWD wraps the unique positive overflow case (both pairs
  of signed words equal to -32768) to 0x80000000 rather than saturating.
  Register and memory forms now agree in both vector widths.

- The thread-enabled TLS services now distinguish a valid null slot from
  an invalid index through the calling thread's last-error value.
  TlsGetValue clears it on every successful retrieval; rejected indexes
  and allocation exhaustion report distinct synthetic errors. Successful
  allocation, free and set preserve it.

- Semaphore creation and release now consume signed low-DWORD LONG counts.
  Invalid or zero maxima, nonpositive releases, overflow, unsupported
  creation arguments and unwritable previous-count pointers fail before
  changing permits or registrations. The thread-enabled path records
  synthetic last-error codes; successful posts preserve last error.

- Legacy virtual `SetFilePointer` now sign-extends a lone LONG or combines
  the checked high and low DWORDs as a signed 64-bit distance. The new
  position is bounded and returned in the correct halves, including
  read-only seeks beyond EOF. Failed seeks change neither the cursor nor
  the high part. `GetFileSize` rejects invalid optional output pointers.

- Virtual `ReadFile` consumes the fifth Win64 argument and rejects
  overlapped requests. Low-DWORD lengths, short reads and EOF are handled
  without partial writes: the actual payload and count spans are checked
  before either changes or the cursor advances.

- Virtual `CreateFileW` consumes all seven Win64 arguments rather than
  ignoring the requested disposition and access. Only synchronous reads
  of already mapped files and metadata-only opens are accepted; rejected
  options allocate no handle. Metadata-only handles cannot read or seek.

- Native `VPALIGNR` no longer wraps byte counts modulo 32. Both VEX
  widths zero the destination for counts of 32 or more, while retaining
  full memory-source checks. All 256 counts agree across the four engines
  and actual AVX2 hardware for register and memory forms.

- The block runner stops at the exact guest instruction budget. It no longer
  runs the rest of a cached block when the budget ends inside it.

- Adjacent synthetic GPU triangles now cover their shared edge once. The
  top-left coverage rule makes a tessellated rectangle independent of draw
  order without changing its interior interpolation.

- The VEX per-lane shift groups (`VPSLLW/D/Q`, `VPSRLW/D/Q`, `VPSRAW/D`,
  `VPSLLDQ`/`VPSRLDQ`) wrote their result back into the ModRM r/m operand
  instead of VEX.vvvv. Every fixture used the same register on both sides, so
  nothing noticed; a hardware-anchored MSVC fixture with distinct volatile
  inputs now checks the encodings, and `tests/test_cpu.py` pins the register
  roles.

### Added

- VCVTPS2PH implements the reverse binary32-to-binary16 conversion
  in both VEX widths with four explicit rounding directions, fixed
  nearest-even MXCSR selection, gradual underflow and directed
  overflow. Checked m64/m128 destinations are written as one complete
  span; XMM results clear unused bytes and the upper YMM half.

- VCVTPH2PS widens all binary16 patterns exactly through VEX.128
  and VEX.256 with m64/m128 sources, preserving signed zero,
  subnormals and quieted NaN payloads. The Python JIT and direct
  native core handle both widths, with checked aliasing and no
  partial output on a memory fault.

- Seven additional fixed-topology Win32 queries expose legacy processor
  relationships, process group affinity and single-node NUMA identities.
  Checked byte and element lengths, exact x64 records and absent-node
  sentinels agree with the existing guest-only topology.

- Public scalar BFE_U32/I32 and BFE_U64/I64 extract complete
  in-source fields with checked selector bounds, sign extension
  and nonzero SCC. BFM_B64 accepts two dword selectors, truncates
  the mask to a qword and preserves SCC. Both scalar dispatches
  share the implementation, including empty EXEC execution.

- Packet 116 draws indirect indexed points, lines and restart-aware
  line strips into explicit sample planes, preserving signed per-draw
  rebasing, selected index/instance spans, and whole-batch publication.
  The triangle-only and nonindexed packet contracts are unchanged.

- Three opt-in thread affinity services agree with the fixed one-
  processor topology. Checked GROUP_AFFINITY records and full-width
  affinity masks accept only group zero/mask one, support an optional
  previous-affinity output, and do not change cooperative scheduling.

- XInputGetKeystroke now includes the two raw trigger threshold keys
  and all eight cardinal/diagonal directions per stick using fixed
  synthetic per-axis regions. Releases precede new presses; movement
  within a region, optional calibration and repeated polls emit none.

- Named XInputGetKeystroke on 1.3/1.4 exposes digital button edges
  as eight-byte records with independent bounded FIFO, exact slot
  or wildcard selection and checked dequeue. Disconnect and disable
  discard stale edges; no physical input, analog events or repeats.

- Named XInputEnable for 1.3/1.4 gates all shared synthetic XInput
  projections and motor output. Disabled reads remain neutral while
  raw packets continue; the latest connected motor request resumes
  on enabling, and disconnect discards it. No hardware side effects.

- Guarded homogeneous textured and tinted lines (commands 110/111)
  interpolate UV and optional RGBA before division, preserving the
  exact reduced endpoint W ratio and checked whole-batch publication.

- Ordered homogeneous line clipping (command 109) uses an exact
  segment interval through the positive W guard and all six clip
  planes, then emits flat XY/D32/RGBA pairs with one rounding.
  Empty and XY-collapsed pairs are omitted; capacity failure leaves
  both the vertex stream and count unchanged.

- MapViewOfFileEx supports exact 64 KiB-aligned guest placements
  within the existing view arena, with checked collisions, a null-base
  first-fit path and both read-only/private-copy access modes.

- PAGE_WRITECOPY and FILE_MAP_COPY virtual file views. Each copy is
  independently writable, eagerly allocated under existing quotas and
  discarded on unmap. The original data and read-only views remain
  immutable; no shared writable mapping or host writeback.

- Nonindexed indirect instancing (command 100) reads a four-DWORD
  argument record for all six ordinary vertex modes. Clipping can
  generate the count directly, including zero-work suppression
  without guest CPU readback.

- Explicit positive-W lateral clipping of authored solid triangles
  before viewport projection (command 99). Exact rational intersections,
  bounded variable-length screen XY output and a separate count slot;
  failed capacity or source checks leave both outputs unchanged.

- Dual thread/module opt-in Toolhelp snapshots can include the one
  synthetic main PE, including a relocated image. ANSI/W Module32First
  and Module32Next share an independent cursor and checked fixed-size
  records, without host modules or cross-process enumeration.

- The interpreter, Python JIT and direct native core now handle all
  eight uniform-count VPSRLW/D/Q, VPSRAW/D and VPSLLW/D/Q forms.
  Both data widths consume an exact XMM or m128 count source, with
  the unsigned low qword applied to every lane. Source aliases,
  saturated counts and short-span faults preserve the defined state.

- Same-process DuplicateHandle now also aliases live ordinary events,
  mutexes, semaphores and waitable timers under the sync opt-in.
  Named and unnamed objects keep shared state and last-close identity.
  The virtual file path and sync path share argument validation and
  route by object table even when both families are enabled.

- Indirect compute grid commands 89–91 read the x/y/z counts from a
  checked 12-byte VRAM snapshot. A prior shader can produce the
  dimensions or suppress a grid with a zero count. Positive counts
  share the existing direct dispatch paths and all staged-publication
  checks; zero counts do not access the code or data window.

- Synthetic mutable compute grids (command 88) execute up to 64 fresh
  wave32 groups in x-fastest order against one private global window.
  Existing checked memory operations can see prior groups' writes;
  a late group failure discards every change. The window is published
  only once, without a separate v0 output or hardware scheduling.

- SET_COLOR_TRANSFER (79) provides a checked sRGB output mode for
  ordinary and explicit per-sample shaded fragments. It decodes stored
  RGB to linear bytes, blends in the existing linear byte model, and
  encodes the result while preserving alpha and masked channels.
  Six regressions cover the complete transfer table, 2,560 blend
  batches in both ordinary paths, 81 multisample batches, nonlinear
  sampling/alpha order, raw byte operations, rings and a guest fixture.

- SET_BLEND_CONSTANT (78) stores independent RGBA8 blend factor bytes;
  four new custom factor selectors use its component or alpha and
  their inverses. The constant persists across equation/attachment
  changes and is applied independently to each shaded destination
  sample without changing raw draws or MIN/MAX. Six regressions
  contrast 2,400 combinations in two ordinary paths and 81 full
  multisample batches, plus invalid state, rings and a guest fixture.

- Four untyped gfx1030 MUBUF dword store widths now share the checked
  raw resource addressing of the reads. Only the mutable window can
  use stores; every active complete record must fit and ordinary
  lane writes cannot overlap. Six regressions compare 400 masked
  batches against a byte ledger, test SMEM descriptor fetch and
  subsequent MUBUF reads, and confirm complete rollback on late faults.

- Four untyped gfx1030 MUBUF dword read widths consume a canonical raw
  descriptor in four SGPRs, with optional per-lane unsigned byte offsets.
  Six regressions compare 400 masked batches and 32,000 destination
  lane/word positions against an independent byte ledger, retaining
  inactive values and flags and rejecting malformed or out-of-resource
  accesses. Both window dispatches retain all-or-nothing publication.

- Five scalar S_BUFFER_LOAD widths accept aligned, raw byte descriptors
  within the explicit wave data window. Resource extent and full load
  extent are checked separately; no stride/swizzle or hardware OOB
  return behaviour is claimed. Ordinary scalar load semantics remain.

- SET_DEPTH_BOUNDS checks the depth already stored at each pixel or
  sample against a checked inclusive D32 interval before any stencil,
  depth or colour effects. Ordinary and per-sample depth-bearing draws
  share the gate; depthless operations and default behaviour stay intact.

- GetThreadDescription and SetThreadDescription now bind when both
  thread and memory services are enabled. Descriptions belong to each
  synthetic thread, and every query returns a distinct fixed LocalFree
  allocation through the guest pointer slot. HRESULT failures retain
  the original metadata and output; neither call modifies last error.

- The thirteen bounded global integer atomic operations, at both dword
  and qword widths, accept ordinary scalar base pairs plus unsigned
  lane offsets in addition to the existing full vector addresses.
  They share address checks with loads and stores and retain staged
  returns, deterministic lane order and private-window rollback.

- Ramp a voice's integer sample rate across output-clock frames
  without resetting the rational cursor. Exact floor sums integrate
  the quantized rates across skipped capture frames and recover
  completion boundaries, including finite loops and queues.
  Seven numerical PCM tests cover all resamplers, independent voices,
  retargeting, delays and huge clock jumps.

- Decode the unmodified V_MAD_U64_U32 and V_MAD_I64_I32 VOP3B
  forms with a consecutive VGPR accumulator and destination pair.
  Both 64-bit result words and the bit-64 lane mask publish from
  snapshotted operands. Six tests compare independent arithmetic,
  overlapping pairs, scalar aliases, rejected fields and a guest
  texture across the four CPU execution paths.

- Set independent ordered two/four/eight-sample patterns from a
  checked packed VRAM table of distinct eighth-pixel positions.
  The snapshot and reset affect all seven multisample draw paths,
  without altering ordinary pixel-centre draws or resolve rules.
  Six regressions compare determinant coverage, complete colour
  and depth/stencil planes, exact interpolation and a guest resolve.

- The explicit virtual tree now reports one synthetic C: drive through
  GetLogicalDrives, GetLogicalDriveStringsW, GetDriveTypeW and both
  eight-argument volume-information queries. The label, filesystem
  name, readonly flags, serial and component limit describe only
  the immutable namespace. All requested output spans are validated
  together; no host drive, disk capacity or new file access is exposed.
  Six tests cover optional outputs, short buffers, aliases, handle
  identity and the Win64 guest calls.

- Untextured multisample indexed triangles can now use a packed table
  of signed translations, with at most 64 instances and 256 total
  index invocations. The full batch shares staged colour and D32/S8
  sample planes and honours affine RGBA, depth, stencil and sample
  coverage without texture feedback. Six tests compare translated
  batches with separate draws and cover aliases, overflow and the
  guest command ring.

- Multisample indexed texture-array instances with per-instance signed
  translation and layer selection. Validate the complete tables, vertex
  prefix, all selected mip spans and both staged sample attachments.
  Draw in instance/primitive order without changing the bound layer or
  LOD; seven tests cover shared fragment history, late errors, aliases,
  ring retry and authored synthetic guests.

- Whole-allocation VirtualProtect under the synthetic memory flag supports
  read-only/read-write data transitions with exact old-protection DWORD
  output. VirtualQuery distinguishes original allocation protection from
  current protection. Native and emitted engines refresh their mirrors on
  allocation identity/permission changes, including same-sized replacements.
  Seven tests cover permissions, lifetimes, checked outputs, page records
  and actual guest stores through all four execution paths.

- The wave decoder accepts nineteen unmodified binary VOP3A e64 forms
  with independently selected sources, including two scalar sources
  or a shared literal. Integer and FP32 results use the same lane
  ALU as e32; unused SRC2, modifiers and invalid branch boundaries
  are rejected. Six tests include independent lane comparisons and
  a synthetic guest-rendered gradient through all four CPU backends.

- Signed stereo output-matrix envelopes through SetVoiceOutputMatrixRamp.
  Four Q16.16 coefficients interpolate in output-frame time from the
  original endpoints, with exact signed midpoint rounding, independent
  master/channel envelopes and checked snapshot import.
  Seven numerical tests compare two-voice mixes, retargeting, pauses,
  bulk capture skips, exact guest records and authored PE calls.

- Explicit multisample D32/S8 resolution into a shader-readable
  64x64 snapshot. Select sample-zero, minimum or maximum depth, and
  independently select first/paired stencil or bitwise OR/AND.
  Full-span validation and source snapshots cover aliases, unreadable
  /unwritable surfaces and malformed late stencil words. Seven tests
  compare 72 whole images and guest depth-texture comparisons.

- The Win32 memory opt-in now exposes ten fixed system and topology
  queries, consistent with the guest CPUID and heap page/granularity
  constants. Exact x64 SYSTEM_INFO, PROCESSOR_NUMBER, affinity and
  variable-size core/NUMA/package/group relationship records report
  one synthetic logical CPU with checked output and length negotiation.
  No host topology, affinity changes or physical memory queries.

- Indexed perspective-textured multisampling for triangle lists, strips
  and fans, with both index widths, signed base vertex, restart cuts and
  optional vertex tint. Complete batch staging shares colour and D32/S8
  sample state across primitives. Eight tests compare 72 assembled batches
  (336 sample planes), ordered blend/stencil, input aliases, late errors,
  ring splits and a two-triangle guest resolve.

- Explicit virtual files and directory handles now retain their canonical
  names for GetFinalPathNameByHandleW, independently of access and current
  directory. The normalized DOS and driveless forms have checked UTF-16
  sizing; only the exact synthetic extended DOS root alias can be reopened.
  Seven tests cover typed handles, long paths, 256 shuffled identities,
  exact output spans and both file/directory guest calls.

- Reproducible centre-sampled versus four-sample textured triangle
  comparison. Both complete frames and exact nearest-neighbour crops
  come from the synthetic GPU; the regression checks every sample's
  coverage, all resolved RGBA components and every display pixel.

- Explicit virtual trees now support a bounded metadata-only directory
  handle using CreateFileW with FILE_FLAG_BACKUP_SEMANTICS and OPEN_EXISTING.
  Directory identities follow file IDs without renumbering them; legacy,
  Basic, Standard and Id records agree with named attributes. Read, seek,
  byte-size and mapping requests reject directory handles. GetFileType
  recognises virtual files/directories and rejects searches, mappings and
  closed handles. No host paths, access-control or backup operations.

- Synthetic `SetVoiceOutputMatrix` and `GetVoiceOutputMatrix` expose
  a checked four-coefficient stereo output matrix (signed Q16.16,
  identity by default). Route the normalized and resampled inputs
  through both output rows, compose with the existing master and
  output gains, then round each row once. Sum voices before s16
  clipping. Zero or negative routing values do not change playback
  cursors or completion accounting. Seven numeric regression tests
  include exact guest record round trips on all four engines.

- First floating three-source RDNA 2 VOP3A operation, `V_FMA_F32`.
  Exact integer accumulation followed by one FP32 round-to-nearest-even
  handles cancellation, subnormals, signed zeros, infinities and canonical
  NaNs without double rounding. Register aliases, inline/scalar/shared
  literals, EXEC and VCC use the existing bounded wave model. No modifiers
  or hardware FP modes. Seven new tests include 7,973 rational-oracle
  triples and a guest-rendered gradient on all four backend selections.

- The opt-in guest heap exposes `VirtualQuery` for its own committed
  regions and unmapped pages inside the fixed arena. It returns the
  48-byte x64 record, with 4 KiB query-page rounding, remaining region
  length, allocation identity and checked guest output. No host memory
  or general process address-space queries are supported.

- Two layered textured instanced draws accept 12-byte dx/dy/layer
  records, retaining the current LOD and original layer selection.
  The entire table, geometry and every used mip span are validated
  before the first instance; legacy eight-byte records are unchanged.

- Synthetic layer-major texture arrays bind up to sixteen complete mip
  chains in any supported format. Explicit layer changes preserve LOD
  and select only that layer for sampling and feedback checks. The
  existing one-layer texture binds retain their original semantics.

- Tree-only GetFullPathNameW merges the selected synthetic directory
  with accepted relative paths, including missing targets. It returns
  a bounded canonical UTF-16 path and optional file-part pointer,
  checking both output spans before copying and leaving them intact
  on a short capacity or invalid input.

- Public gfx1030 global INC and DEC atomics now accept both dword
  and qword forms with optional prior-value returns. An unsigned
  inclusive limit controls wrapping, including full-width carry and
  borrow and resets from out-of-range values. The bounded single-wave
  order and checked mutable snapshot remain unchanged.

- Explicit virtual trees share a process-wide current directory within
  `C:\Xpider`. GetCurrentDirectoryW and SetCurrentDirectoryW implement
  checked UTF-16 queries and changes; relative lookups and PEB directory
  metadata agree, with no host path or writable-storage access.

- BC4_UNORM and BC5_UNORM extend synthetic block-compressed views with
  independently selected red and green palettes. They share the BC3
  byte interpolation, preserve zero missing components and opaque
  alpha, and retain exact pitched and packed-mip spans.

- An optional unittest runner appends per-run Markdown results when
  GITHUB_STEP_SUMMARY is set, including successes, skips, failures and
  errors. A failing suite, unexpected success or empty discovery exits
  nonzero. The existing CI command remains unchanged.

- Opt-in synthetic main-module identity services: GetModuleHandleW,
  non-owning GetModuleHandleExW and GetModuleFileNameW use the same
  fixed names and actual mapped base as the PEB. Checked UTF-16 names,
  exact output records and truncation/last-error behavior are tested
  at preferred and relocated bases without any real module loading.

- Public gfx1030 GLOBAL_ATOMIC_CMPSWAP and its X2 form consume complete
  replacement and comparison groups in the bounded mutable window.
  They conditionally replace a full word and optionally return the prior
  value, even on comparison failure. Eight tests cover both widths,
  aliases, contended comparisons, bounds and guest texture construction.

- Opt-in explicit virtual file trees retain relative path identities and
  infer directories from caller-supplied bytes. Named attributes and
  immediate-child searches distinguish directories and files. Reject
  ambiguous canonical paths and bound depth, component lengths and
  inventory size; the legacy flat CLI and API defaults remain unchanged.

- BC2 and BC3 extend compressed textures with independent explicit and
  interpolated alpha, mandatory four-color RGB palettes, sixteen-byte
  block layouts and the existing shared sampler and fragment tests.
  Eight tests compare 16,384 texels, expanded RGBA raster paths, alpha
  comparisons and blends, memory spans and self-authored PE draws.

- First block-compressed texture view: BC1 decodes complete RGB565 blocks
  with opaque or transparent palettes, logical texel addressing, checked
  block-row pitches and packed mip extents. Eight tests cover independent
  palettes, filtering, swizzling, feedback, alpha and a self-authored PE.

- Six legacy SSSE3 horizontal packed integer operations now execute in
  the Python JIT, direct native core and block emitter. The shared native
  ALU also covers all six VEX horizontal forms in both vector widths.
  Nine tests compare wrapping and saturated results, aliases, exact
  memory spans, flags and real SSSE3/AVX2 hardware oracles.

- The explicit process environment supports synthetic create, replace and
  delete through `SetEnvironmentVariableW`. Checked new blocks update the
  PEB pointer, lookup and expansion together, preserving the permanent
  command line and old enumeration copies. Eight tests cover ownership,
  limits, rollback and guest-visible updates across all four backends.

- Ten public gfx1030 qword global atomic operations (`_X2`) extend
  the same bounded mutable wave. Checked consecutive data and return
  pairs, exact aligned eight-byte spans and full-width integer arithmetic
  preserve active-lane ordering, alias semantics and snapshot rollback.
  Eight tests cover both widths sharing bytes and a guest-built texture.

- The explicit environment services now return independently owned,
  read-only UTF-16 environment blocks through `GetEnvironmentStringsW` and
  release exact copy bases through `FreeEnvironmentStringsW`. The bounded
  arena and guest memory quota apply; neither operation mutates the PEB or
  inherits host variables. Six tests cover enumeration and lifetime.

- First ten public gfx1030 dword global atomics inside the bounded
  mutable wave, with optional GLC prior-value returns and deterministic
  active-lane update order. Eight tests cover independent integer
  comparisons, aliasing, spans, flags, rollback and a guest texture.

- Eighteen additional tagged PCM submission/queue imports cover all
  supported mono/stereo formats with full 64-bit tags. Six numerical
  tests cover every tagged entry point, 180 mixed-rate queue histories,
  invalid input, unchanged legacy behavior and a self-authored PE.

- Opt-in command-line and read-only environment queries and expansion
  from explicitly supplied guest variables, with UTF-16 size conventions,
  bounded expansion, checked spans and optional thread last error.
  Eight tests include 1,024 seeded expansions and the authored PE ABI
  across four backends; the host environment is never inherited.

- Consecutive and indexed-instanced draws for both shaded vertex
  layouts, sharing existing affine colour/depth and perspective
  texture-modulation paths. Eight tests compare 288 seeded ranges and
  instance batches, validate snapshots and bounds, and exercise all
  four command encodings in a self-authored PE.

- Guest-readable virtual motor transition FIFO with checked single and
  batch reads, global four-controller ordering and independent overflow
  accounting. Host capture remains nondestructive; six tests cover
  exact records, disconnect stops, bounds and the opt-in PE ABI.

- Select any of sixteen bitwise RGBA8 source/destination truth tables
  in blend-aware synthetic fragment paths, preserving alpha and
  depth/stencil ordering and channel masks. Valid blend selection
  restores numeric blending; seven tests compare 4,096 draws and
  exercise rebinds, checked ring commands and a self-authored PE.

- Opt-in bidirectional UTC FILETIME/SYSTEMTIME conversions validate
  Gregorian dates, precision, high-bit bounds and complete guest
  spans without consulting the clock. Invalid results leave output
  untouched and report optional thread last error. Six tests include
  4,104 dates against an independent ordinal formula and a synthetic PE.

- Legacy SSE3 MOVSLDUP, MOVSHDUP and MOVDDUP across all four engines,
  with complete m128 or exact m64 reads, preserved flags and upper
  YMM bits and checked register/memory emission. Seven tests compare
  raw bit patterns with a byte oracle and GNU SSE3 hardware.

- Five gfx1030 dword LDS atomic encodings: masked OR and compare/store
  with or without the prior-value return, and returning exchange.
  Check both data operands and full LDS spans, preserve inactive lanes
  and retain deterministic ascending lane order. Seven tests contrast
  a bit oracle, contended histories, bounds and a synthetic PE.

- Drain up to 256 PCM completion records with one checked guest write.
  Batch reads share the single-record FIFO and preserve unused output,
  other voices and lifetime loss counts; invalid full spans do not
  advance the clock. Six tests cover overflow, failed sinks, seeded
  single/batch comparisons and a self-authored PE.

- Independent filtered controller packet revisions, timestamps and
  bounded transition FIFOs for each slot. Apply due scripted changes
  under the previous calibration, record visible calibration changes
  without affecting raw revisions, and expose checked current, single,
  batch and statistics endpoints. Seven regression tests include
  rational comparison and a synthetic PE.

- Synthetic line strips and triangle fans use the existing bounded
  geometry assembler, including raw restart cuts, signed base vertex
  and checked indexed/instanced/consecutive draws. Fans preserve the
  anchor and winding, while line strips retain inclusive endpoints.
  Eight tests compare expanded lists, reject incomplete invalid spans,
  and render both modes from a self-authored PE.

- Opt-in Win64 WaitOnAddress and WakeByAddressSingle/All compare
  full 1/2/4/8-byte values and register cooperative waits without
  handles or locks. FIFO single wakes, exact address matching,
  nonsticky notification and original virtual deadlines survive
  retries and suspension; seven tests include a PE worker and timeout.

- Decode and execute public RDNA 2 contiguous `DS_READ/WRITE_B64/B96/B128`
  in the bounded wave32 scratchpad. Check whole register groups, dword
  alignment, all active spans and overlapping store intervals; preserve
  inactive lanes and publish load groups together. Seven tests compare
  wide and narrow results and render a self-authored 32-texel PE fixture.

- Legacy MOVLPS/MOVHPS, MOVLPD/MOVHPD memory forms and
  MOVHLPS/MOVLHPS register forms now execute in all four engines.
  Exact eight-byte spans, opposite-half register copies, preserved
  flags/upper YMM halves and executable-store fallbacks are checked.

- Bound a looping PCM buffer by its remaining number of wraps, then
  play the final traversal and tail and continue pending one-shots.
  The loop count query follows the guest clock; interpolation and box
  lookahead see the same finite sequence. Exact completion records and
  bulk advancement count repeats without iterating skipped wraps.

- Wave32 LDS pair transfers support both dword and qword
  READ2/WRITE2 and READ2ST64/WRITE2ST64 encodings. Each instruction
  uses two unsigned scaled offsets, checks complete register
  groups and active memory spans, and preserves masked destinations.
  Duplicate reads are allowed; overlapping ordinary stores fail.

- Virtual files expose stable per-name identities through
  GetFileInformationByHandle and three GetFileInformationByHandleEx
  classes (basic, standard and file ID). Readable and metadata-only
  opens agree across aliases and reopenings; the records share the
  fixed timestamps and exact virtual file lengths, never host metadata.

- Controller packet and button FIFOs support checked batch reads of
  up to 256 records, with a returned record count, untouched unused
  capacity and no dequeue until the complete batch write succeeds.
  Single-record reads, current snapshots and overflow accounting
  remain independent.

- Legacy SHUFPS and SHUFPD run in all four engines, preserving
  arbitrary source bits, flags and upper YMM halves. Both support
  checked register or complete m128 sources and every imm8.

- The wave32 LDS subset supports twelve unsigned/signed arithmetic
  and bitwise dword atomic updates, with or without returning the
  previous value. Contending active lanes serialize in a defined
  ascending order inside the private scratchpad; ordinary conflicting
  stores remain rejected and no hardware arbitration is inferred.

- SetVoicePosition seeks the current synthetic PCM buffer to an exact
  integer/fractional source cursor after synchronization, retaining
  the live queue, playback settings and completion history. Forward
  and backward seeks never add fictitious consumption or completions.

- Virtual GetFileTime returns three independently optional, checked
  FILETIME outputs. Named attributes, enumeration and readable file
  handles now share a fixed 1970 UTC timestamp for each field; no
  host metadata or access-time updates are involved.

- Read-only virtual files support unnamed CreateFileMappingW handles
  and bounded MapViewOfFile snapshots with exact unmap ownership.
  Mapping and view lifetimes are independent of source file closure;
  views are neither writable nor executable and never access host paths.

- Eight legacy SSE2 PSRLW/D/Q, PSRAW/D and PSLLW/D/Q register or memory
  count forms now execute in all four engines. The full low qword is
  the unsigned count, without immediate-style truncation; source aliases,
  scalar flags and upper YMM halves are preserved.

- Packed signed 24-bit and 32-bit PCM inputs, in mono and stereo forms,
  normalize the high 16 bits of each sample before queuing or resampling.
  Existing bounded buffers, completion accounting and s16 capture
  remain unchanged.

- Indexed shaded primitives combine affine per-vertex RGBA and depth
  with the existing alpha, stencil, depth-bias, blend and write-mask
  state. The same validated snapshots support lists, strips, points
  and lines without any texture binding.

- Synthetic controller packets report connection, raw input, a
  per-slot wrapping revision and original last-change tick in one
  checked snapshot. Transient analogue changes and disconnect/
  reconnect cycles remain detectable between polls.

- Cooperative GetProcessTimes snapshots sum dispatch time of every
  synthetic thread, including closed workers, with the same checked
  FILETIME outputs as GetThreadTimes. Process exit is recorded only
  once all threads have terminated.

- Cooperative threads expose synthetic GetThreadTimes snapshots with
  creation/termination FILETIMEs and per-thread dispatch duration.
  Blocked, suspended and idle time is not charged to a thread; checked
  output spans and the fifth Win64 stack argument preserve atomicity.

- Synthetic audio voices now expose bounded one-shot completion queues,
  optional opaque 64-bit tags on stereo s16 submissions, and exact
  output-frame completion boundaries even across bulk clock jumps.
  Polling retains records between calls and reports overflow loss.

- The solid and textured indexed draw paths accept bounded instancing
  with signed screen-space translations. One validated geometry
  snapshot is reused in instance order, with the current topology and
  raster state; invalid spans or coordinate overflow reject the batch
  before any pixels change.

- Eight legacy SSE2 PUNPCKL/H byte, word, dword and qword interleaves
  execute in the Python JIT, direct native decoder and emitted blocks.
  Source aliases, scalar flags and the upper YMM halves are preserved.

- Synthetic controllers expose optional per-slot axial dead zones for
  both sticks and the triggers. The filtered state rescales remaining
  travel to the exact signed or unsigned endpoints, leaving scripted
  raw state, button events and virtual motor commands unchanged.

- Legacy PMULUDQ (even unsigned dwords widened to qwords), PMADDWD
  (paired signed word products) and PSADBW (byte difference sums per
  qword) execute in all four engines. Legacy flags and upper YMM
  halves are preserved; the VEX product-sum shares the wrap rule.

- Textured draws can select independent RGB/alpha blend equations with
  add, subtract, reverse subtract, min/max and ten source/destination
  factors. Results use one rounded, saturated byte calculation;
  existing fixed blend modes remain unchanged and restore their own state.

- The bounded RDNA 2 wave32 subset now accepts V_TRUNC_F32,
  V_CEIL_F32, V_RNDNE_F32 and V_FLOOR_F32. Integral FP32 results,
  signed zeros, infinities and canonical NaNs use the fixed synthetic
  floating-point mode; active lanes alone are written.

- Synthetic Win64 SRW locks can be initialized explicitly or statically
  with zero storage. Multiple readers share a lock; a writer waits
  for the last reader, and readers wait for its release. Nonblocking
  acquisition, ownership/mode checks, bounded live records and
  deterministic termination diagnostics use the cooperative scheduler.

- The synthetic audio endpoint accepts unsigned 8-bit mono and stereo
  PCM, normalizing each input snapshot to signed 16-bit stereo before
  queueing. Mixed-format queues, loops, gain and resampling use the
  same frame cursor and capture format as the existing s16 path.

- The legacy SSE2 PMULLW, PMULHUW and PMULHW word products execute in
  the native decoder, emitted blocks and Python JIT. Each lane keeps
  the low or appropriate high word of its 32-bit product; flags and
  upper YMM halves stay unchanged. Register, memory and self-aliasing
  forms agree with an independent oracle and real SSE2 hardware.

- Synthetic controllers retain a bounded FIFO of timestamped pressed and
  released button bits with a guest-readable pending/loss record. Changes
  between polls and connection transitions remain observable, and invalid
  output spans do not consume records. Analogue-only changes and repeated
  masks produce no event.

- The synthetic GPU now assembles triangle strips as well as lists, with
  16- or 32-bit indices and optional strip restart at the all-ones index.
  Both indexed raster paths share checked batch decoding, alternating
  winding (including degenerates) and segment restart. Legacy 32-bit lists
  remain the default; malformed batches write no fragments.

- Legacy SSE2 PAVGB/PAVGW now execute in the native core, emitted blocks
  and Python JIT rather than falling back to the interpreter. Both unsigned
  lane widths use an extended sum and round up without cross-lane carry.
  The register and checked memory paths preserve scalar flags and upper
  YMM halves; all byte pairs agree with an actual SSE2 CPU.

- The synthetic textured rasterizer now accepts `SET_ALPHA_STATE`
  with eight comparisons against an eight-bit reference. The default
  greater-than-zero test retains the old transparency behavior; explicit
  predicates can also admit zero-alpha samples. Rejection uses the
  filtered and swizzled sample before any colour, stencil or depth write.

- GetVoiceState exposes a checked 48-byte PCM voice snapshot: active,
  paused, looping and delayed flags, pending count, current buffer
  length, exact fractional cursor, rate, delay and resampling mode.
  Lifetime whole-source-frame and one-shot completion totals saturate
  at uint64 and remain exact across queue transitions, loops, pauses
  and capture-window skips. Invalid queries neither synchronize nor
  write partial output. A synthetic PE checks the completed queue and
  exact captured samples.


- The scalar and wave32 RDNA 2 interpreters share ten additional
  public SOP2 arithmetic operations: unsigned subtraction with borrow,
  signed addition/subtraction with overflow, signed/unsigned extrema,
  low-word multiplication and wrapped signed absolute difference.
  The SCC outcomes are checked with an independent integer oracle,
  multiword borrow chains, branches and exact PE-generated texels.


- The opt-in Win64 sync model now supports opaque address-keyed critical
  sections with recursive ownership, nonblocking try-enter, cooperative
  blocking enter and final-release wakes. Initialization and deletion
  validate guest storage and lifetime, with a separate bounded table
  and explicit diagnostics for invalid use or owner termination.
  A synthetic two-thread PE verifies recursive contention and retry;
  direct tests cover capacity, suspended contenders and failed operations.


- Legacy SSE2 unsigned-byte and signed-word minima/maxima now execute
  directly in the native core, in emitted blocks and in the Python JIT.
  The four forms preserve flags and the upper YMM half, check the whole
  memory operand and reject unprefixed MMX encodings. Register aliasing,
  signed boundaries, all unsigned byte values and real SSE2 hardware
  are covered.


- Independent texture axes now accept border addressing with an explicit
  decoded RGBA8 border colour, transparent black by default. Each
  filtered tap and mip resolves the border independently before channel
  swizzle, filtering and the existing fragment operations. Pitched
  textures, all four formats, mixed addressing, transparent fragments
  and a guest command buffer are covered.


- The read-only virtual file API now reports bounded Win32 last-error
  codes into the calling thread's TEB when the thread services are
  enabled. Missing names, exhausted searches, invalid handles, denied
  reads/seeks, negative positions and invalid arguments are distinct.
  A successful legacy seek whose low DWORD is all ones clears last
  error so it can be distinguished from failure. Normal successes
  preserve last error, and failed outputs/cursors retain prior state.

- The three legacy SSE2 packed immediate shuffles now run in the native
  block engine. PSHUFHW/LW also run directly in C and the Python JIT.
  The native legacy and VEX paths share their lane permutation while
  retaining upper-YMM preservation/clearing rules. Register aliasing,
  REX/SIB and RIP-relative memory, faults and every control byte are
  checked against independent results and real SSE2 hardware.

- Solid depth-tested and textured triangles accept a deterministic
  constant plus slope-scaled bias. The signed depth offset is calculated
  once from the screen-space depth plane, rounds symmetrically and
  saturates before the existing depth/stencil tests. Coplanar passes,
  both windings, clipping, transparent fragments and exact guest pixels
  are covered.

- Synthetic PCM voices can defer their next consumption with
  `SetVoiceStartDelay`, a bounded output-frame gate independent of
  pause, source rate and gain ramps. Separate submissions can start
  at the same mixer frame. Delay expiry, fractional cursors, bulk
  capture skips and exact guest-generated WAV samples are tested.

- Relative one-shot waitable timers join the cooperative wait table and
  virtual-clock scheduler. Manual/auto reset, rearm, cancel, atomic waits
  and idle jumps are supported, with checked signed 100 ns delays and all
  six SetWaitableTimer ABI arguments. A lone guest waits without busy
  looping; absolute times, periods, APCs and host timers are out of scope.

- Resampling mode 2 uses an exact area average of held PCM when the source
  rate exceeds 48 kHz, with linear interpolation otherwise. It reads at
  most three source frames, including queued and partial-loop boundaries,
  before gains. A 96 kHz alternating component cancels without losing
  its DC offset; this is a basic box filter, not band-limited resampling.

- Wave32 now executes nine public scalar SOP2 operations and twelve SOPC
  comparisons with shared scalar semantics, independent SCC, and SCC0/1
  branches. Scalar work continues with empty EXEC; mask-save operations
  set SCC from the new EXEC. Uniform loop control is verified in a
  guest that adds three successive uniform values to each lane.

- Two synthetic texture binding commands accept RGBA8, BGRA8, R8 and
  RG8, including pitched rows and packed mip chains. Each tap expands
  to RGBA before filtering and blending; feedback checks use the actual
  encoded span. Old binds still select RGBA8 and mip generation remains
  RGBA8-only. Tested through both raster paths, split ring packets and
  exact guest-generated framebuffer bytes.

- Owned synthetic mutexes are abandoned when their thread terminates.
  The scheduler clears all recursion and wakes waiters independently of
  the worker completion handle. Single and multi-waits return the
  abandonment result only on successful acquisition, granting ownership
  to the caller; incomplete waits, timeouts and suspension preserve state.

- Legacy SSE2 `PCMPGTB/W/D` signed lane comparisons execute in the
  interpreter, Python JIT, native core and block emitter. Register and
  checked memory operands produce all-ones or zero lane masks without
  changing flags or upper YMM halves; native SSE2 assembly verifies the
  boundary cases and aliases.

- The wave32 VOP1 subset supports bit negation/reversal, unsigned high/low
  bit scans, signed high bit scan and all four packed unsigned-byte to
  FP32 conversions. The guest texture fixture extracts and scales a packed
  colour component and reverses the lane index independently.

- Synthetic audio voices can schedule a bounded linear master-gain
  transition in mixer frames with `SetVoiceVolumeRamp`. A new ramp starts
  at the current gain; immediate volume changes cancel it. The exact
  endpoint calculation follows guest output time through pauses, queues,
  source-rate changes and skipped capture frames.

- Textured quads and triangles share the same fixed blend equations.
  `SET_BLEND` now supports saturated additive and premultiplied alpha-over
  in addition to the existing copy and opaque-output straight alpha-over.
  Filtering, zero-alpha discard, depth/stencil and colour masks retain
  their ordering; alpha is accumulated by the two new modes.

- The synthetic controller endpoint supports independent virtual vibration
  motor levels and a bounded guest-time transition capture. Disconnects
  stop both motors at the scheduled tick, readback writes two checked u16
  values and reconnection does not resume output. No host device is used.

- The synthetic sampler can independently clamp, repeat or mirror each U/V
  axis through `SET_WRAP_AXES`. Mirrored texel periods include duplicate
  edges at reflection seams and support negative coordinates with nearest,
  bilinear and fractional mip sampling. The old shared wrap command remains.

- The direct native core and block emitters execute legacy immediate
  SSE2 word/dword/qword lane shifts and whole-XMM byte shifts. They
  preserve flags and upper YMM halves, reject reserved memory forms and
  saturate counts at the lane or register width. The 2,560 control cases
  match actual SSE2 execution on the Linux GNU oracle.

- The synthetic texture sampler accepts explicit fractional LOD through
  `SET_TEXTURE_LOD`. Quads and perspective-correct triangles sample both
  selected levels before blending their RGBA values; bilinear filtering
  at each level gives trilinear sampling. Both spans are checked against
  the active target; integer level selection and rebinding reset the weight.

- The virtual file endpoint enumerates caller-mapped assets with
  `FindFirstFileW`, `FindNextFileW` and `FindClose`. Bounded wildcard
  searches write complete Win64 file records in canonical name order,
  with independent typed handles and no host directory access.

- Looping synthetic PCM voices can select a bounded source-frame region
  through `SetVoiceLoopRegion`. The intro plays once, the tail is skipped,
  and linear resampling looks across the chosen seam. Bulk clock jumps,
  region changes, mono input and replacement retain deterministic results.

- The synthetic GPU exposes four persistent depth/stencil attachment
  slots, independently bound from colour targets. A second render pass
  can now retain its own depth and stencil values and return to the
  display pass without clearing or sharing those planes.

- Native blocks and the direct decoder handle packed AND, AND NOT and OR
  across both 64-bit halves of an XMM register, in PS, PD and SSE2 integer
  forms. Checked memory operands, source aliasing and unchanged flags
  agree with the interpreter; unprefixed MMX encodings are rejected.

- The cooperative thread services expose `GetLastError` and
  `SetLastError` through a DWORD in each synthetic TEB. The two thread
  query calls now record invalid handles and invalid exit-code pointers
  without changing another thread's error value.

- Synthetic audio accepts mono s16 via `SubmitMonoBuffer` and
  `QueueMonoBuffer`. Mono samples are copied to both channels at submission,
  so mixed mono/stereo queues use the existing interpolation and volume
  path without changing source-frame counts or stereo WAV capture.

- The block emitter handles direct relative `CALL`. It writes the full
  return address to the guest stack before committing the new stack pointer
  and instruction address. Indirect calls and returns remain fallbacks.

- The block emitter handles 32-bit and 64-bit register `TEST` with an
  immediate mask, including the accumulator encoding. The 64-bit form
  sign-extends the mask, and neither form writes back to the register.

- The block emitter handles 32-bit and 64-bit `CMP` with memory as the
  left operand and a register as the right. Both signed and unsigned
  conditions now stay in a compiled block for this encoding.

- The block emitter handles 32-bit and 64-bit `TEST` on memory with a
  register or immediate mask. It updates flags without writing the memory
  operand, including on read-only data.

- Synthetic wave32 programs can subtract and take signed or unsigned
  minima and maxima. A guest shader uses these operations to draw a
  gradient clipped at both ends.

- Synthetic wave32 programs can mask and shift channels independently
  per lane. A guest shader packs two channels from the lane index and
  draws all 32 texels in one row.

- Synthetic wave32 programs can read the first active lane into a scalar
  register and broadcast it in later vector instructions. A guest shader
  uses the selected lane to bias every texel in a row.

- Synthetic wave32 programs can branch on whether EXEC is empty. A guest
  draws a row with a different loop count in each lane. The interpreter
  rejects branches into literal operands and bounds execution at 256 steps.

- Synthetic wave32 programs can save, intersect, flip and restore execution
  masks using scalar registers. A guest shader takes both sides of a
  lane-dependent choice and then resumes work across all 32 lanes.

- Synthetic wave32 programs can control EXEC. Vector writes leave inactive
  lanes alone, and a guest draws two independently written halves of a row
  without losing the values produced by the other lanes.

- Synthetic wave32 programs can compare unsigned values independently in
  each lane and select results using VCC. A self-authored PE uses this to
  draw two colors on one row, without changing the execution mask.

- A synthetic GPU command runs two RDNA 2 vector instructions across 32
  active lanes. A self-authored PE turns all 32 results into a texture row;
  no hardware scheduling or lane masking is modeled.

- The synthetic scalar GPU runner can mask and shift 32-bit values. A guest
  packs separate RGBA channels into a texel, and arithmetic versus logical
  shifts and the resulting SCC are tested.

- The synthetic scalar GPU runner can branch on SCC and run bounded loops.
  Branch targets cannot land on a literal, and exhausting the instruction
  budget leaves the previous VRAM result intact.

- The synthetic scalar GPU runner can compare signed and unsigned 32-bit
  values and select a result without branching. A self-authored PE checks
  both outcomes while generating a texel.

- A synthetic GPU command runs a bounded RDNA 2 scalar program and writes
  its result to VRAM. A self-authored PE uses it to generate a texel; this
  does not add wavefront, shader container or hardware dispatch support.

- The block emitter executes register `SETcc`, including legacy high bytes
  and the low bytes selected by REX. It leaves every other byte and all flags
  unchanged; a synthetic PE checks both outcomes on all three engines.

- The block emitter executes 32-bit and 64-bit register conditional moves
  without changing flags. The interpreter and native core also now clear
  the high half of a 32-bit destination when the condition is false.

- Synthetic GPU textures can use a row pitch larger than their visible width.
  Both quad and triangle sampling skip padding; a self-authored PE samples
  a two-by-two view of an off-screen target.

- The read-only virtual file API resolves `GetFileSizeEx` and
  `SetFilePointerEx`. An opt-in guest fixture queries the length, seeks back
  from EOF and reads the last word.

- The block decoder compiles GCC's longer alignment NOPs with an ignored CS
  prefix. Like the shorter forms, they preserve flags and never read the
  operand encoded in their padding.

- Linux checks a GCC-built histogram at two optimization levels against an
  executable running on the host. The interpreter, native core and block
  engine must match the score and all 16 histogram bins.

- Synthetic audio voices can queue up to four copied PCM buffers behind an
  active one-shot. Playback crosses the boundary without a silent frame; a
  guest fixture checks the resulting WAV.

- Synthetic GPU draws can mask individual RGBA writes or disable colour
  entirely. A self-authored PE verifies a depth-only prepass and the
  resulting display pixels.

- A block can compare a 32-bit or 64-bit guest memory value with an immediate
  without falling back or writing memory. Memory ALU operations now leave their
  result flags live even when followed by a plain load or store.

- The native core and block compiler now execute 32-bit and 64-bit `BSWAP`
  without falling back to Python. A synthetic PE compares all three backends,
  and the emitted-block tests check zero extension and unchanged flags.

- The synthetic GPU can render to an off-screen colour target, then sample
  it into the display in a second pass. A self-authored PE verifies the
  resulting PNG; a draw rejects overlap between source and destination.

- Depth-tested triangles can mark and test an 8-bit stencil buffer with
  masked writes and distinct operations for each test outcome. A synthetic
  command buffer draws only the overlap of two passes; transparent texels
  leave stencil unchanged.

- Synthetic GPU depth-tested draws can choose the comparison and keep the
  depth buffer read-only. Solid and textured triangles share the same state;
  their previous less-than comparison and depth writes remain the default.

- Controller timelines can connect and disconnect a device at guest ticks.
  State changes latch while it is disconnected and become visible when it
  reconnects. A synthetic PE checks both sides of the guest-facing behavior.

- Synthetic audio voices can pause and resume without losing their buffer
  position; other voices and capture continue to follow guest time. A
  self-authored PE fixture exercises the pause and resume in a WAV capture.

- The synthetic clock also resolves `GetTickCount` when enabled. It reads
  the same guest milliseconds as `GetTickCount64` and wraps at 32 bits;
  synthetic PE and rollover tests exercise the opt-in path and the boundary.

- Multi-byte nops (`0F 1F /0`, sometimes behind an operand-size prefix) and the
  byte store from a register are decoded. They were 133 of the 136 instructions
  the fixture still interpreted, and because they sat inside loops they cost
  more than half the run: the block engine now interprets three instructions out
  of 78 779, and its speed is bounded by Python's own overhead rather than by
  the guest.

- `--backend block` is a choice the command line accepts. The README had
  described it since the block engine was wired, but the argument parser still
  refused it, so the documented command failed; an end-to-end test now runs the
  same image through both backends and compares the output.

- The last two shapes with real weight are compiled: `mov r/m8, imm8` and the
  six arithmetic operations with a memory source. The memory form turned out
  not to need the scratch register the plan expected — the value is read into a
  host register and the operation runs there, so it is the inlined load with an
  arithmetic step instead of a store. The fixture executes 99.8% of its
  instructions in compiled blocks: 136 fallbacks out of 78 779, down from 1150,
  and the engine runs at 71x the interpreter instead of 11x. Those two shapes
  were worth far more than their share because both were inside the loop.

- The one-operand multiply and divide forms are compiled: `mul`, `imul`, `div`
  and `idiv`. Their cases were extracted from the core's decoder into
  `group3_wide`, which the block calls through `xpider_group3`, so there is one
  implementation and a block faults exactly where an interpreted instruction
  does. The fixture goes from 6.5% interpreted to 1.5%, and the block engine
  from 3.0x to 11x the interpreter.

  Two bugs found on the way, both recorded in `docs/code-generation.md`: the
  emitted call passed its arguments in the order the values are used rather
  than the order the function declares, and the operation was grouped with the
  memory accesses, so the caller's flag restore undid what `mul` had just set.

- Widening moves are compiled: `movsxd`, `movzx` and `movsx` from a register
  or from memory. A scan of the fixture's fallbacks said they were two thirds of
  what was left, so both shapes went in together: 9.2% interpreted becomes 6.5%,
  and the block engine goes from 2.2x to 3.0x the interpreter. The subtle part
  is that a signed widening into a 32-bit destination does not sign-extend to
  64 bits, so the emitted sequence truncates after it widens; and the inlined
  path reads the source width, not the destination's, both for the access and
  for the window check that guards it.

- `imul` in its three forms is compiled instead of falling back, which takes
  the fixture from 15.0% interpreted to 9.2% and the block engine from 1.38x to
  2.2x the interpreter. Its flags are the interesting part: the host sets sign,
  zero and parity from the product, the guest calls them undefined and the core
  leaves them alone, so the emitted sequence builds one flags image from two —
  carry and overflow from after the multiply, the other three from before.

- `scripts/build_native.py` deletes the object files before it compiles. A
  build had linked a previous `xpider_emit.obj` and the library behaved like
  the code before the last fix, which cost an afternoon and taught the tests a
  case they were missing: the immediate multiply with a source different from
  its destination.

- The block engine is faster than the interpreter on a real program for the
  first time: 383 ms against 548 ms for the same 78 779 instructions and the
  same result, 1.38x, after 0.19x two commits ago. Most of it came from a
  counter: the core now counts the stores that reach guest memory, from its own
  instructions and from a block's inlined path, so a runner that mirrors memory
  asks instead of comparing every mapped region. That comparison was 804 ms of
  the run, and 10 279 of its calls found a change once.

- Blocks that fall back to the interpreter no longer copy the vector file back
  out of the core, which they cannot have touched, and the memory mirror is
  rebuilt once per fallback instead of twice.

- The block engine chains: the core keeps a dispatch table from guest address
  to compiled block and `xpider_run_blocks` runs one after another without
  returning to Python, which is reached only for an address nothing has been
  compiled for, a fault, or an instruction outside the subset. On the fixture
  that is 25 compiled blocks for 67 000 instructions, against 17 370 before,
  and 0.41x the interpreter instead of 0.19x. The remaining cost is the state
  sync at each of the 11 779 fallbacks, which the next slice attacks.

- Blocks can end in a jump, and a new `block` backend runs real programs with
  them. The emitted terminator writes the next guest address through a fourth
  argument, and it can read the guest's condition directly because a block keeps
  the guest's flags in the flags register in the guest's positions. The decoder
  learned `jcc`/`jmp` in both displacement sizes and stops a block at one.
  `xpider_emu.native_runner.BlockRunner` reuses the native runner's mirror and
  fallback, and `create_pe_cpu(backend="block")` selects it.

- Measured on the optimised fixture: 67 000 of 78 779 instructions run as
  compiled host code (85.0%) in 17 370 blocks, with the same final state as the
  interpreter. The measurement also says what the next step is, because the
  engine is 5x slower than the interpreter: 17 370 crossings into Python cost
  more than the four instructions an average block holds. Chaining is the fix
  and is now first on the list in `docs/code-generation.md`.

- `scripts/block_coverage.py` measures a real program instead of a decoder
  table: it runs the fixture three ways, checks they agree, and prints the
  bytes it fell back on. CI runs it on Windows as a gate.

- `xpider_emu/blockcompiler.py` decodes guest bytes into the operations a block
  runs, so a block can come from a real function instead of from a test. It
  decodes whole instructions and stops at the first byte it cannot express,
  reporting the offset of each so a driver can advance RIP after a partial
  block. The subset covers the register and immediate arithmetic forms, `mov`
  in both directions, `mov` of an immediate, a store of one, `lea`, `inc`,
  `dec`, `not`, `test`, the three literal shifts, `nop`, and RIP-relative
  operands resolved to absolute addresses at decode time. `tests/test_blocks.py`
  checks two things: a program written by the test assembler decodes back into
  the same list of operations, and a decoded block ends where the core ends,
  fault included.

- `scripts/block_coverage.py` measures the decoder against a real optimised
  fixture: it takes 74.0% of the instructions executed. The bytes it stops on
  are the next work list, which is now written into
  `docs/code-generation.md`: the short jumps first (8.5% of the program on
  their own), then the `0F` family, then multiply.

- Three operations the decoder needed: `nop`, `test`, and a store of a 32-bit
  immediate, which is the only store-immediate form the guest has.

- `memory_operation` put the base register into the address word, where it
  collided with the index; a base of zero hid it in every earlier test. A block
  that read `[r15 + rcx*4]` was reading `[r15 + r15*4]`. Caught by the decoder
  differential the moment a test used a nonzero base and an index together.

- A store into executable memory is noticed and invalidated. The block's
  inlined store path also asks the window for the execute right, so a store
  that would land in code goes through the core instead; there
  `xpider_take_code_written` reports it and `xpider_emu.codegen` drops the
  block cache, so the next block is compiled from the bytes that are really
  there. A block still runs to the end when one of its own stores rewrites
  instructions it has not reached, which is the rule compiled code already
  follows: patch, then jump.

- The block benchmark builds blocks of about five hundred operations now,
  because a hundred-operation block measured the ctypes call rather than the
  emitted code: the same engine reads 980 M register operations and 281 M
  memory operations per second once the call disappears into the block.

- A block reaches guest memory without calling back into the core. The core
  publishes `xpider_window`, a description of the data segment its last checked
  access used, and the block checks it inline: valid, address inside, width
  inside, permission present, and then reads or writes the host bytes itself.
  Anything else branches to the accessor, which stays the only place a fault is
  reported. The guest's flags leave the flags register once per run of memory
  operations instead of once per access, since a load or a store changes none.
  A memory-shaped block went from 57 to 249 M operations per second, against
  44 M for the core.

- The core compiles clean at `-Wall -Wextra` on both toolchains. The warnings
  were worth following: `fp_operation` could reach its packing step with the
  result unassigned, which is now an explicit division because that is the only
  operation the decoder sends it, and a handful of unused declarations in the
  VEX handlers are gone.

- Blocks can load and store guest memory. The address is
  `base + index*scale + displacement` built with `lea`, so computing it never
  disturbs the guest's flags, and the access itself goes through the core's
  checked accessors: a fault is reported exactly as the interpreter reports it,
  the block stops at that operation and returns the count of the ones before
  it. `xpider_emu/codegen.py` grows `load()`, `store()` and `lea()`. The
  differential now compares the data region as well as the registers, and
  covers faulting reads and writes. Two things it found: the frame has to be a
  multiple of sixteen bytes or the accessor runs with a misaligned stack, and
  the caller's flags have to live in the frame rather than at the top of the
  stack. A store into the guest's own code still diverges, which is the
  invalidation work that comes next.

- The core builds with the system compiler on POSIX, so CI now compiles and
  runs the suite on Linux as well as Windows, and the emitted blocks are
  checked against the same differential under both calling conventions. The
  first Linux build failed for two reasons worth recording: `xpider_save_state`
  declared its cpu `const` in the definition and not in the header, which MSVC
  reports as C4028 and clang rejects, and the memory accessors called the
  static helpers before their definitions, which newer compilers treat as an
  error rather than a warning.

- Blocks of register operations are now compiled into host machine code.
  `native/xpider_emit.c` emits an entry that installs the guest's five flags,
  the operations themselves and an exit that translates the flags back, so a
  compiled block is invisible to its caller. `xpider_block_compile` refuses a
  block as a whole when it names an operation outside the covered subset, and
  `xpider_emu/codegen.py` is the Python face with a per-block cache. The
  covered operations are the register and immediate forms of add, sub, and, or,
  xor and cmp, the moves, the three shifts by a literal count, and inc, dec and
  not, at 32 and 64 bits. Measured at 356 M operations per second against 59 M
  for the core on the same machine. The differential runs one operation list
  through the core's decoder and through a block and compares registers and
  flags, which caught three semantic errors before they could ship: a 32-bit
  store does not zero the upper half of a register in memory, a shift leaves
  the overflow flag alone unless its count is one, and the guest's 32-bit
  immediates are the signed ones the 0x81 group carries.

- The first slice of code generation: `native/xpider_emit.c` allocates
  executable memory (`VirtualAlloc` or `mmap`) and emits a small function that
  operates on the emulator's own register file, with the argument register
  handled for both calling conventions. `xpider_codegen_selfcheck()` runs it and
  verifies the result; `xpider_emu.native.codegen_available()` exposes that, and
  a test asserts it, so a platform without executable memory is reported instead
  of failing later. `scripts/build_native.py` now compiles both sources and goes
  through the shared toolchain runner.

- A command ring for the synthetic GPU: `CreateRing`, `SetWritePointer`,
  `GetReadPointer` and `RingDoorbell` in the synthetic `gpu.dll`. The guest
  appends command words at the write pointer and rings the doorbell; the device
  consumes whole commands up to that pointer and advances the read pointer, so
  a command split across the end of the ring waits for its remaining words
  instead of being dropped. `GpuDevice.submit` and the ring share one command
  table, so a command cannot be one length in one path and another in the other.
  `examples/msvc_gpu_ring_demo.py` compiles a fixture that drives the ring from
  guest code, and `tests/test_msvc_gpu_ring.py` checks the frame, the fence and
  the command count it produces.

- VSIB gathers in the native core: the decoder now reads an index vector out of
  the SIB byte, sign-extends each index and clears the mask lanes as they load,
  which is what `VPGATHERDD/DQ/QD/QQ` need. Every intrinsic fixture in the
  sweep now runs entirely in the core.

### Fixed

- A gather whose mask register is also its destination (`vpgatherdd ymm1,
  [rax+ymm2*4], ymm1`, which compilers emit) lost the loaded values: the mask
  write erased them. Both engines now write the mask only when it is a
  different register, and `tests/test_native.py` pins the aliased form.

- The rest of the VEX instruction set in the native core: unpacks, `VPHADDD`,
  `VPERMD`/`VPERMPS`, the per-lane variable shifts, `VBLENDPS/PD/W`,
  `VPBLENDVB`, `VBROADCASTSS`, `VPMOVSXBD`, `VINSERTF128`/`VINSERTI128`,
  `VEXTRACTPS`, `VPERM2F128`/`VPERM2I128`, `VPERMQ`, `VPALIGNR`,
  `VCMPPS`/`VCMPPD`, `VROUNDPS`, `VCVTDQ2PS`, `VCVTPS2DQ`, `VCVTTPS2DQ`,
  `VCVTPS2PD`, `VCVTPD2PS`, `VCVTPD2DQ`, `VCVTTPD2DQ`, `VADDSUBPS/PD`,
  `VHADDPS/PD`, `VDPPS`, `VRCPPS`, `VRSQRTPS`, `VPMADDUBSW`, the packed FMA
  forms and `VPMASKMOVD`. 91 of the 92 intrinsic fixtures now run entirely in
  the core; the VSIB gather is the only one left.

- `xpider_emu/toolchain.py` reads the Visual Studio environment once instead
  of opening a vcvars shell per command, which takes `scripts/avx2_sweep.py`
  from about 200 s to 15 s and stops the intermittent "cannot open include
  file" failures halfway through a batch.

- The byte, word, dword and qword add, subtract and compare lanes, `VPSHUFB`,
  `VPABSB/W/D`, `VPACKSSWB/DW` and `VPACKUSWB/DW` in the native core, at 128
  and 256 bits. 37 of the 92 intrinsic fixtures now run entirely in the core
  and the other 55 hand back exactly one instruction each, the intrinsic that
  fixture tests.

- `VADDSUBPS/PD`, `VHADDPS/PD`, `VHSUBPS/PD`, `VDPPS`, `VRCpps`/`VRSQRTPS`
  (as documented exact approximations), `VCVTPS2PD`, `VCVTPD2PS`,
  `VCVTDQ2PD`, `VCVTPD2DQ`/`VCVTTPD2DQ`, `VPEXTRD/Q` and `VPINSRD/Q`
  in the interpreter, and `VPEXTRD/Q`, `VPINSRD/Q` and `VPSHUFD/HW/LW` in the
  native core. The intrinsic sweep grew to 92 cases and reports 91 exact
  matches, one documented approximation and nothing unsupported; 25 of the 92
  fixtures now run entirely in the core.

- The rest of the VEX subset in the native core: `VMOVD`/`VMOVQ` between XMM
  and general-purpose registers, the shift-immediate group, `VSHUFPS`/
  `VSHUFPD`, `VCVTSI2SS`/`VCVTTSS2SI`, `VEXTRACTF128`/`VEXTRACTI128`, and
  `SQRT`/`MIN`/`MAX` in `fp_operation`, which until now fell through to the
  division branch and produced wrong answers. The AVX2 fixture drops from 27
  fallback sites to zero, so every program in the measurement suite runs
  entirely in the core.

- `scripts/avx2_sweep.py` runs both engines by default and names them in the
  report; `xpider_emu/toolchain.py` gained `build_fixture` and `run_binary`,
  which retry the launcher flake that used to abort a build or a run.

- `scripts/avx2_sweep.py` compiles one fixture per AVX2 intrinsic and compares
  each engine with the binary Windows runs. The first run found eight
  unsupported instructions out of 56; all 56 now match the machine exactly in
  the interpreter and in the native core.

- `VPCMPGTB/W/D/Q`, the saturating `VPADDS*`/`VPADDUS*`/`VPSUBS*`/`VPSUBUS*`
  forms, `VPAVGB`/`VPAVGW`, `VPMADDWD`, `VPMULUDQ`, `VCVTDQ2PS`,
  `VCVTPS2DQ`/`VCVTTPS2DQ` and `VPERMQ`/`VPERMPD` in the interpreter, with
  per-128-bit-lane helpers so the 256-bit forms share the 128-bit rules.

- `BSF`/`BSR`, `POPCNT`/`TZCNT`/`LZCNT`, the four `BT` variants and
  `SHLD`/`SHRD` in the native core, and `SHLD`/`SHRD` in the block recompiler.
  The `0xBA` immediate form picks the operation from its ModRM extension, so
  `BT`, `BTS`, `BTR` and `BTC` no longer decode as one another.

- `MOVS`, `STOS`, `LODS`, `SCAS` and `CMPS` with `REP`/`REPE`/`REPNE` in the
  native core, one element per instruction with RIP rewound, exactly like the
  interpreter, so a step limit still bounds the work. The direction flag is
  handed to the core with `xpider_set_df` on every state load because it is
  not part of the flag word the runtime syncs.

- `scripts/gap_suite.py` now compiles nine programs (bit scans, string copies,
  128-bit shifts added) and, for each, compares registers, flags, RIP, the
  direction flag and every mapped region across the interpreter, the
  recompiler and the core. All nine end in the same state with zero fallbacks.

- The block recompiler gained the same families: `BSF`/`BSR`,
  `POPCNT`/`TZCNT`/`LZCNT`, the `BT` group and `SHLD`/`SHRD`, plus
  `MOVS`/`STOS`/`LODS`/`SCAS`/`CMPS` with `REP`/`REPE`/`REPNE`. A repeated
  form runs one element and rewinds RIP, so step counts, timestamps and faults
  stay identical to the interpreter.

- `BlockJit.fallback_sites` lists every address that reached the interpreter.
  The published coverage figure used `rejected`, which only holds addresses no
  block could start with, so an instruction that merely ended a block early
  looked covered. With the honest list the nine-program suite showed eight
  gaps and now shows none.

- VEX decoding in the block recompiler, with direct handlers for the hot
  forms (256- and 128-bit vector moves, packed float arithmetic, integer lanes
  and `VZEROUPPER`) and delegation to `CPU._step_vex` for the rest of the `0F`
  and `0F 3A` maps. An AVX2 fixture now runs in the recompiler with zero
  fallbacks, where it previously broke the block at every vector instruction.
  The C core still has no VEX decode: the same fixture reports 84 fallback
  sites there, which is the next measured gap.

- VEX execution in the native core: `C5`/`C4` decoding, the 128-bit YMM upper
  halves with `xpider_set_ymm`/`xpider_get_ymm`/`xpider_load_ymm`/
  `xpider_save_ymm`, vector moves at 128 and 256 bits, packed and scalar
  floating-point arithmetic, the bitwise forms, `VPADDD`/`VPADDQ`/`VPSUBD`/
  `VPSUBQ` and `VZEROUPPER`/`VZEROALL`. The AVX2 fixture drops from 84 to 27
  fallback sites; the conversions, `VSHUFPS`, the shift-immediate group and
  `VEXTRACTF128` are still interpreted.

- The toolchain wrapper now also checks INCLUDE: a runner that puts `cl.exe`
  on PATH without the Visual Studio environment fails every fixture that
  includes a header, so those commands are wrapped in `vcvars64` too. CI builds
  the native core before running the suite, which stops the 36 differential
  tests that need the DLL from being skipped there.

- `xpider_emu/toolchain.py` locates the MSVC toolchain through `vswhere` and
  sources `vcvars64` for every command, with a retry for the occasional
  `WinError 5` from the launcher. The 41 differential tests that compare a
  compiled fixture against the same binary run by Windows are no longer
  skipped outside a developer prompt, so a plain `python -m unittest` exercises
  them: all 513 tests now run and pass on this host.

- `scripts/msvc.py` wraps `cl.exe`/`link.exe` calls through vcvars64, so the
  measurement scripts work from a plain shell instead of only from a developer
  prompt.

- XMM state in the native core, with `xpider_set_xmm`, `xpider_get_xmm` and
  bulk `xpider_load_xmm`/`xpider_save_xmm`; the runner mirrors the guest's
  vector file in both directions.

- Vector data movement in both the block recompiler and the core: `MOVUPS`,
  `MOVUPD`, `MOVAPS`, `MOVAPD`, `MOVDQA`, `MOVDQU`, `MOVSS`, `MOVSD`,
  `XORPS` and `XORPD`, with the interpreter's scalar lane merge, the "memory
  source zeroes the upper lanes" rule and the same unaligned-access faults.

- `scripts/native_bench.py` uses the per-region memory API, which it had
  missed when the core moved from one flat buffer to segments.

- Integer vector operations in both engines: `PXOR`, `PADDD`, `PCMPEQD`,
  `PSHUFD`, `MOVD`/`MOVQ` (both directions) and `PMOVMSKB`. They are lanewise
  and touch no flags, which is what a vectorised integer loop is built from.

- `ROL`/`ROR` (0xC0/0xC1/0xD0/0xD1/0xD2/0xD3 with /0 and /1) in both engines,
  with the interpreter's flag rule: only CF changes, plus OF for a count of
  one, and ZF/SF/PF keep their previous values. `TEST r/m8, imm8` (0xF6 /0)
  in the block recompiler, which the core already had.

- `scripts/gap_suite.py` compiles six programs of different shape (byte
  loops, switches, bit tricks, 64-bit arithmetic, sorting, struct copies) and
  reports where each backend gives up. All six now run with zero fallbacks in
  both engines.

- Floating-point conversions in both engines: `CVTPS2PD`, `CVTSD2SS`,
  `CVTSS2SD`, `CVTDQ2PS`, `CVTSI2SD`/`CVTSI2SS` and
  `CVTTSD2SI`/`CVTTSS2SI`, with the interpreter's NaN canonicalization and its
  indefinite value for out-of-range and unordered inputs. A floating-point
  fixture now runs with no interpreted instructions at all: 17 753
  instructions, 133 ms interpreted, 29 ms recompiled and 0.6 ms on the core,
  all three agreeing on registers, flags and timestamp.

- Floating-point `ADD`/`MUL`/`SUB`/`DIV` in the packed single, packed double,
  scalar single and scalar double forms, plus `COMISS`/`COMISD` and their
  unordered variants. The native core computes in host doubles and rounds once
  when it packs, which is the interpreter's documented rule, and reproduces its
  NaN propagation, quieting and indefinite result. The block recompiler reuses
  the interpreter's own helpers so the two cannot drift apart.

### Added

- Long conditional branches (`Jcc rel32`, 0x0F 0x80-0x8F) in both the block
  recompiler and the native core. Compilers emit them for every loop or
  branch whose target is more than 127 bytes away, so the subset previously
  fell back once per iteration on ordinary code.

- `MOV r/m8, imm8` (0xC6 /0) and the alignment no-ops that carry a legacy
  prefix (`66 90`, `66 0F 1F ...`). A legacy prefix still declines the
  instruction everywhere operand or address size would matter.

- The native runner records `fallback_sites`, the addresses it handed back,
  so a caller can see which instructions are outside the subset instead of
  guessing.

- `scripts/opcode_gap.py` runs an image (or the coverage fixture) through both
  backends and prints every instruction it had to hand back, with its address
  and bytes. A floating-point fixture shows the next gap is SIMD: 60 sites,
  all SSE moves, arithmetic, shuffles and conversions.

### Changed

- The coverage fixture is now a whole `-O2` program with two byte-buffer
  loops, an array of structs, a helper call, division by a volatile global, a
  modulo and a four-way switch: 78 779 instructions, **zero** interpreted in
  both engines, 2.7 ms on the core against 500 ms on the interpreter.

## [0.1.0a13] - 2026-12-14

### Added

- `--backend native` runs guest code on the C core, with the Python runtime
  underneath it: the native runner mirrors every mapped region into its own
  host buffer, pushes guest writes across with the memory write hook, and hands
  unsupported instructions and faults back to the interpreter one step at a
  time. Covered by `tests/test_native_runner.py` on a real PE image.

- The native core reaches parity with the block recompiler: memory operands
  (base, index, scale, displacement, RIP-relative), byte forms, PUSH/POP,
  CALL/RET, the 0x80/0x81/0x83 immediate groups, IMUL, shifts, NOT/NEG,
  MOVZX/MOVSX/MOVSXD, SETcc/CMOVcc, indirect CALL/JMP/PUSH, the 0x0F escape and
  the accumulator-immediate forms. `tests/test_native.py` runs every program
  through the interpreter, the Python recompiler and the core.

- Segmented guest memory in the core: one host buffer per region, checked
  against per-region read/write/execute permissions, so the image, the stack
  and the heap no longer have to be contiguous. `Memory.permissions_at()`
  exposes the permission letter the runner needs.

- The block recompiler and the native core both handle the accumulator
  immediate forms (0x04/0x05, 0x0C/0x0D, 0x24/0x25, 0x2C/0x2D, 0x34/0x35,
  0x3C/0x3D). The MSVC coverage fixture now runs with **zero** interpreted
  instructions in either engine, and `scripts/jit_coverage.py` reports both.

- XCHG, CBW/CWDE/CDQE, CWD/CDQ/CQO, TEST with an immediate (including the
  0xA8/0xA9 accumulator forms), the one-operand MUL/IMUL and DIV/IDIV in both
  the block recompiler and the native core, with the interpreter's
  quotient-fit checks and `DivideError`. A divide error reaches the Python
  error path with the same `rip` and timestamp.

- `xpider_load_state` and `xpider_save_state` move the whole register file,
  RIP, timestamp and flags across the ABI in one call, which keeps a short
  native segment from paying one `ctypes` call per register.

The coverage fixture is now a whole `-O2` loop with a helper call, division by
a volatile global, a modulo and a magic-number multiply: 86 936 instructions,
**zero** interpreted in both engines, 2.0 ms on the core against 515 ms on the
interpreter (about 250x).

### Changed

- `scripts/native_bench.py` compares the interpreter, the recompiler and the
  native core on the same two programs.

- Estimated progress moves to 23.0%: the performance-engine track goes from
  32% to 45% now that compiled guest code runs without falling back.

## [0.1.0a12] - 2026-12-14

### Added

- The block recompiler handles the 32-bit immediate group (0x81), and
  `scripts/jit_coverage.py` measures coverage on a compiler-built program:
  a scalar MSVC integer loop now runs 94% of its instructions compiled.

- Indirect control flow and stack operands in the block recompiler:
  `CALL r/m64`, `JMP r/m64`, `PUSH r/m64` and `POP r/m64`.

- 8-bit operand forms in the block recompiler: MOV, the integer operations,
  the imm8 group, INC/DEC, NOT/NEG, shifts and MOV from an immediate, including
  the AH/BH/CH/DH encodings used without a REX prefix.

- --jit-stats reports how many instructions ran from compiled blocks and
  how many fell back to the interpreter.

- The block recompiler covers more integer instructions: SHL/SHR/SAR by
  immediate, 1 or CL, two- and three-operand IMUL, NOT, NEG, SETcc, CMOVcc and
  MOVSXD, all reusing the interpreter's flag helpers.

- The block recompiler handles memory: base, index, scale and displacement
  addressing, RIP-relative operands, MOV/LEA/MOVZX/MOVSX, the memory forms of
  the integer operations, PUSH/POP, CALL rel32, RET and multi-byte NOPs.

- Faults raised inside a compiled block reproduce the interpreter exactly:
  `rip`, `last_instruction_address`, the timestamp counter and the latched
  error all match, which the differential tests check.

- An opt-in block recompiler (`--jit`): supported integer
  straight-line blocks are decoded once into closures and executed without the
  interpreter's dispatch, with identical registers, flags, timestamp counter and
  step counts, falling back to the interpreter elsewhere. A memory write hook
  invalidates cached blocks so self-modifying code stays correct.

- `scripts/jit_bench.py` measures the interpreter against the recompiler.

### Fixed

- The interpreter accepts CLC, STC and CMC (opcodes F8, F9 and F5), which
  previously raised an unsupported-instruction error.

### Added

- Export directory parsing in the PE reader: the loader validates the module
  name, address table, sorted name table and ordinals, marks forwarded entries
  and exposes the table through `PEImage.exports()`.

- `inspect-pe --exports` lists exports, and `check-pe` validates an export
  directory instead of reporting it as unsupported.

### Added

- A synthetic controller device behind `--input`: four controllers with a
  32-bit button mask, triggers and stick axes, plus `GetControllerCount`,
  `GetControllerState` and `GetControllerButtons` services.

- `--input-script FILE` drives those controllers from a `tick controller
  key=value` timeline keyed on the guest instruction clock, so input replays
  deterministically.

### Added

- A synthetic audio device behind `--audio`: up to eight voices holding guest
  PCM buffers, per-voice volume, a mixer that rounds symmetrically and
  saturates instead of wrapping, playback driven by the instruction counter
  and a two-second capture buffer.

- `--audio-wav out.wav` writes the capture with the new dependency-free
  16-bit PCM WAV writer in `xpider_emu/wav.py`.

## [0.1.0a11] - 2026-12-14

### Added

- Perspective-correct textured triangles: `DRAW_TEXTURED_TRIANGLES` reads
  `(x, y, z, u, v, w)` vertex buffers and interpolates `u/w`, `v/w` and `1/w`
  with integer arithmetic, so textures stay correct under perspective, with a
  depth test, culling, scissor and the existing blend modes.

- Texture wrap modes: `SET_WRAP` selects clamped or repeating addressing for
  both quads and triangles, including wrapping bilinear taps across the seam.

- A documented sample frame rendered by `scripts/render_gpu_sample.py`, with a
  test that re-renders it and requires byte-identical PNG output.

- Framebuffer presentation: `GpuDevice.present()` returns the image as RGBA
  rows and `xpider run-pe --gpu --framebuffer frame.png` writes it with the
  new dependency-free PNG encoder in `xpider_emu/image.py` (8-bit RGBA, one
  zlib `IDAT`, filter 0, deterministic output).

- Scissor rectangles in the synthetic GPU: `SET_SCISSOR` intersects the
  viewport for fills and triangles, and an empty intersection draws nothing.

- Face culling: `SET_CULL` selects none, back or front facing triangles using
  the sign of the signed area in the y-down framebuffer.

- A depth buffer: `DRAW_TRIANGLE_Z` interpolates 32-bit depth with integer
  barycentric weights and applies a strict less test, and `CLEAR_DEPTH` resets
  the 64x64 depth buffer to the far plane (or to any value).

## [0.1.0a10] - 2026-12-14

### Added

- `DRAW_SHADED_TRIANGLE` interpolates one colour per vertex (Gouraud)
  with integer barycentric weights, a single rounding per channel and
  winding-independent results.

- Command queues for the synthetic GPU: `CreateQueue`, 
  `SubmitCommandsToQueue` and `GetQueueFence`, up to four queues with
  independent fences and in-order submissions.

- `--win32-all` enables every synthetic Windows service set at once, and the
  README now documents each opt-in flag with its limits in one table.

- A deterministic synthetic clock behind `--win32-clock`:
  `GetTickCount64`, `QueryPerformanceCounter`/`Frequency` and `Sleep`
  derive from the instruction counter (one instruction per microsecond),
  never read the host clock, and a lone thread never sleeps forever.

- A bounded guest heap behind `--win32-memory`: `VirtualAlloc` and
  `VirtualFree` allocate from a 16 MiB reserve with 64 KiB granularity,
  reuse and merge freed ranges, and never exceed 256 live regions.
  Protection flags are accepted but every page is read/write.

- Alpha blending and bilinear filtering in the synthetic GPU:
  `SET_BLEND(1)` selects straight-channel alpha-over with integer
  rounding, `SET_FILTER(1)` selects bilinear sampling with 1/256 integer
  weights, and copy mode stays the default.

- Textures in the synthetic GPU: `SET_TEXTURE` binds an RGBA8888 pixel
  array inside video memory (up to 256x256) and `DRAW_TEXTURED_QUAD`
  samples it with nearest-neighbour addressing; zero-alpha texels leave
  the destination untouched and there is no blending or filtering.

- `DRAW_INDEXED` in the synthetic GPU: vertex and index buffers in video
  memory addressed by offsets from `VRAM_BASE`, with the index count and
  every index validated before anything is drawn. Invalid batches drop
  the whole submission.

## [0.1.0a9] - 2026-12-11

### Added

- The synthetic GPU gains render state and a rasteriser:
  `SET_VIEWPORT` clips later draws, `DRAW_TRIANGLE` fills a solid
  triangle with exact integer edge functions (winding-independent,
  inclusive edges, degenerate triangles draw nothing) and CLEAR covers
  the whole target like the D3D clear.

- `CreateThread` now returns a waitable handle: the scheduler signals a
  manual-reset event when that thread halts, so `WaitForSingleObject` on a
  thread handle blocks until the thread finishes. `CloseHandle` still only
  closes file handles.

- Mutexes and semaphores for the thread model: `CreateMutexW` with
  ownership and recursion, `CreateSemaphoreW`/`ReleaseSemaphore` with a
  maximum, and `WaitForMultipleObjects` with any/all semantics over up to
  16 handles. Non-owner releases fail and blocked waiters wake through the
  same re-check loop as events.

## [0.1.0a8] - 2026-12-11

### Added

- A read-only virtual file system: `--vfs-dir` loads the regular files of
  an explicitly chosen directory, `CreateFileW`/`ReadFile`/`SetFilePointer`/
  `GetFileSize`/`CloseHandle` operate on bounded in-memory contents, and the
  runtime never reads a path by itself or writes anything back.

- `--gpu` maps synthetic video memory and a deterministic command
  processor: a 64x64 RGBA framebuffer, `SubmitCommands` with NOP/CLEAR/
  FILL_RECT/FENCE/END commands, `GetFenceValue`, and event signalling on
  submission. It is explicitly not RDNA2, a shader pipeline or a graphics
  API.

- `--win32-sync` adds synthetic `CreateEventW`, `SetEvent`, `ResetEvent`
  and `WaitForSingleObject`. A wait that cannot proceed blocks the
  calling thread and switches away at once; the woken thread re-runs the
  call, auto-reset events are consumed by a waiter, and a run where every
  thread is blocked reports a deadlock instead of spinning to the step
  limit.

- Cooperative synthetic threads: `--win32-threads` enables
  `kernel32!CreateThread`, each thread gets its own 256 KiB stack and TEB
  (GS base swapped on every switch), and a 2000-instruction quantum
  round-robins the interpreter deterministically between up to eight
  threads. There is no parallelism, priority or synchronisation primitive.

- The guest stack is now the 1 MiB reserve Windows uses, so deep
  recursion runs; accesses just below it are reported as a stack
  overflow, and memory faults reach the exception dispatcher as
  `STATUS_ACCESS_VIOLATION`. `MemoryFault` now carries the address and
  size, and `run-pe` prints a stack-overflow hint.

- Structured exception dispatch for guest traps: x64 CONTEXT and
  EXCEPTION_RECORD buffers, handlers called with the documented arguments,
  `ExceptionContinueExecution` resuming from an edited CONTEXT and
  `ExceptionContinueSearch` walking to the next handler. Nested exceptions
  and dispatcher-context contents remain unmodelled.

- Differential workloads compiled with MSVC and compared with native
  execution: 4x4 float matrix maths, hash mixing, insertion sort, a
  function-pointer state machine, bit tricks, a polynomial float loop and a
  C++ fixture with vtables, virtual calls, templates and constructors. The
  differential harness is now a reusable module-level helper.

- The guest is now entered with `RSP` at `8 mod 16` even without a
  synthetic caller, matching how a loader calls the entry point; the
  fixtures that call services reserve `0x28` bytes so their calls are
  ABI-aligned.

- Opt-in synthetic `TlsAlloc`, `TlsFree`, `TlsSetValue` and `TlsGetValue`
  services (`--win32-tls`) backed by a runtime-side table with 64 indexes,
  separate from the module TLS block, with an imported-service fixture and
  CLI coverage. Nothing is registered by default.

## [0.1.0a7] - 2026-12-11

### Added

- [docs/progress.md](docs/progress.md), [scripts/progress.py](scripts/progress.py)
  and a README badge record a weighted estimate of what remains toward a
  functional Xbox Series X emulator (currently 12.0%). Tests keep the
  script, the document and the badge consistent, and the document explains
  why decomp.dev percentages measure a different thing.


## [0.1.0a6] - 2026-12-10

### Added

- The TLS directory is parsed and validated (template range, index slot in a
  writable section, terminated callback array pointing into code) and the
  runner copies the template into a synthetic per-thread block, writes the TLS
  index and publishes the block through the TEB, so compiled
  `__declspec(thread)` access works. TLS callbacks run through generated
  loader stubs: `(image base, DLL_PROCESS_ATTACH, 0)` before the entry point
  and `(image base, DLL_PROCESS_DETACH, 0)` after the guest halts normally,
  restoring registers afterwards so the reported result is the program's.

- `PEB.ProcessParameters` is a synthetic `RTL_USER_PROCESS_PARAMETERS` block
  with UTF-16 `CommandLine`, `ImagePathName`, `CurrentDirectory.DosPath` and
  `Environment`, settable through `create_pe_cpu(command_line=...)` and
  `run-pe --command-line`; the host command line is never read.
- `PEB.Ldr` exposes a one-entry loader list for the main image (DllBase,
  EntryPoint, SizeOfImage and UTF-16 module names) with circular load, memory
  and initialization order lists, so code that walks modules finds the image.
- `FS`/`GS` segment bases for memory operands and a synthetic TEB/PEB pair
  installed by the PE runner: the GS base points at a one-page TEB with the
  self pointer, stack limits, client IDs and the PEB pointer, and the PEB
  carries the image base. Test code can read them with `gs:[...]` accesses;
  no real thread or process exists.
- The fault unwinder now restores saved non-volatile registers and follows
  `UWOP_SET_FPREG` frames using the frame register, so stack traces work for
  functions compiled with a frame pointer.
- `run-pe` prints an approximate call stack when a step faults, walking the
  return addresses with the validated unwind records (prolog codes at or
  below the faulting instruction; frame-pointer frames are not followed).
- Bounded parsing and validation of the PE exception directory: every
  RUNTIME_FUNCTION and UNWIND_INFO record is checked for range, version,
  flags, operand slots, prolog offsets, descending order and chained entries,
  reported by `inspect-pe` (with `--unwind` for per-function detail) and
  `check-pe`, and accepted for execution instead of being rejected. Exception
  delivery and stack unwinding remain unimplemented.

## [0.1.0a5] - 2026-12-09

### Added

- BMI1 (ANDN, BEXTR, BLSI/BLSMSK/BLSR, BZHI) and BMI2 (SHLX/SARX/SHRX,
  PEXT/PDEP, MULX, RORX) scalar forms in their VEX.L=0 encodings, with the
  documented flag behavior (including the BLSI/BLSR CF difference and the
  MULX high/low destination order) verified against native execution, plus an
  `/arch:AVX2` compiler differential fixture.
- FMA3 scalar and packed MADD/MSUB/NMADD/NMSUB in the 132, 213 and 231
  operand orders, plus the packed ADDSUB/SUBADD lane variants, with exact
  single-rounding arithmetic, native comparison probes and an `/fp:fast`
  compiler differential fixture.
- AVX2 VSIB gathers and masked moves, with per-lane fault behavior and mask
  clearing for successfully gathered elements.
- 16-bit operand-size forms of the integer instructions (MOV, ALU, TEST,
  CMP, INC/DEC, shifts, NEG/NOT, MOV imm16) selected by a lone `66` prefix,
  with 16-bit writes preserving the upper register bits, plus a compiled
  `unsigned short` array fixture.
- VEX bitwise AND/ANDN/OR/XOR families (packed and scalar XOR), VMOVD/VMOVQ,
  VPHADD/VPHSUB, VPMADDUBSW, VPSIGN, VPMULHRSW and the is4-masked
  VPBLENDVB/VBLENDVPS/VBLENDVPD, with `/arch:AVX2` vectorized-loop fixtures.

### Fixed

- AVX2 variable shifts (VPSLLVD/VPSRLVD/VPSRAVD and the qword variants) read
  the data and the per-lane counts from the wrong operands. The data now comes
  from vvvv and the counts from r/m, as the ISA specifies.
- Alignment is now checked only where the ISA requires it: MOVAPS/MOVAPD/
  MOVDQA, their VEX forms and the non-temporal stores. Arithmetic, logical,
  shuffle, packing and conversion memory operands accept unaligned addresses,
  so compiler-generated vector code no longer faults.

## [0.1.0a4] - 2026-12-09

### Added

- AVX/VEX support for 128- and 256-bit moves, packed and scalar floating
  point, comparisons, conversions, packed integer lane operations,
  lane-local shuffles/unpack/pack/shifts, broadcasts, 128-bit lane
  insert/extract, VEX 0F 38/3A integer widening/min/max/multiply/compare
  forms, rounding, permutes and variable blends, with `/arch:AVX` compiler
  fixtures and native comparison probes.
- AVX2 subset: VPBROADCASTB/W/D/Q, VPERMD/VPERMPS, VPSLLVD/VPSRLVD/VPSRAVD,
  VPBLENDD, VPERM2I128, VINSERTI128/VEXTRACTI128, plus an `/arch:AVX2`
  compiler differential fixture.
- Broader compiler differential coverage for switch tables, stack arguments,
  bitfields, recursion and byte-copy loops.

### Limits

- AVX2 gather/mask-move forms, FMA, x87, exception delivery, paging and a
  process/thread model remain unimplemented.

## [0.1.0a3] - 2026-12-09

### Added

- Synthetic CPUID identity (`Xpider`) with a conservative feature set and a
  deterministic per-instruction RDTSC counter, documented as runtime data
  rather than hardware measurements.
- `CLD`/`STD` and the `MOVS`, `STOS`, `LODS`, `SCAS` and `CMPS` string
  instructions in byte, dword and qword forms, with REP/REPE/REPNE
  repetition executed one element per step so step limits bound the work.
  DF is now included in PUSHFQ/POPFQ.
- SSE2 integer support for MOVAPS/MOVUPS, MOVD/MOVQ, PSRLDQ/PSLLDQ,
  PAND/PANDN/POR, packed add/subtract, PCMPEQ compares and PSHUFD, together
  with a compiler-built struct-copy differential fixture.
- Saturating pack/unpack operations (PACKSSWB, PACKUSWB, PACKSSDW, PUNPCKL/H),
  word multiplies (PMULLW, PMULHUW, PMULHW), per-lane shifts (PSRL/PSRA/PSLL)
  and ANDPS/ANDNPS/ORPS/XORPS, plus an auto-vectorized compiler fixture.
- Accumulator-immediate ALU forms (`04`/`05` through `3C`/`3D`) with REX.W
  sign extension, used by recent MSVC vectorized loops.
- Bitwise MOVSS/MOVSD, MOVUPD/MOVAPD and the MOVLPS/MOVHPS/MOVHLPS/MOVLHPS
  and MOVLPD/MOVHPD half-register moves. These transfer bits only; floating
  point arithmetic and conversion remain unimplemented.
- `PUSH`/`POP r/m64` and the `LOOP`/`LOOPE`/`LOOPNE`/`JRCXZ` count branches,
  with source-before-stack ordering, post-increment RSP-based POP addressing
  and unchanged status flags.
- Level-0 `ENTER`, `WAIT`, and memory-form `LFENCE`/`MFENCE`/`CLFLUSH` hints
  that decode their operand without accessing memory.
- SSE/SSE2 floating point: scalar and packed ADD/SUB/MUL/DIV/SQRT/MIN/MAX in
  single and double precision, COMISS/UCOMISS/COMISD/UCOMISD, integer and
  precision conversions, and packed dword/float conversions. NaN, indefinite
  and rounding behavior is documented and was verified bit-for-bit against
  native executions, with compiler scalar-float, double and vectorized-loop
  differential fixtures.
- SSE2 sign masks (PMOVMSKB, MOVMSKPS/MOVMSKPD), word shuffles
  (PSHUFLW/PSHUFHW), lane min/max, rounded averages and PSADBW.
- XMM-to-XMM/memory `MOVQ` (F3 0F 7E and 66 0F D6) and the qword interleaves
  `PUNPCKLQDQ`/`PUNPCKHQDQ`.
- Packed dword/double conversions (CVTDQ2PD, CVTPD2DQ, CVTTPD2DQ) and the
  SHUFPS/SHUFPD lane selects.
- `CMPPS`/`CMPPD` with the eight legacy predicates and `CVTPS2PD`/`CVTPD2PS`
  packed precision conversions, including the m64 forms that do not require
  16-byte alignment.
- UNPCKL/HPS/PD dword and qword aliases plus PINSRW/PEXTRW word-lane
  insert and extract.
- SSSE3 horizontal PHADD/PHSUB (word, dword and saturating word), PMADDUBSW,
  PSIGNB/W/D, PMULHRSW and the two-byte PMADDWD.
- SSE4.2 `CRC32` (CRC-32C) in byte, dword and qword source sizes, and the
  non-temporal MOVNTPS/MOVNTPD/MOVNTDQ aligned stores.
- Three-byte `0F 38`/`0F 3A` maps: PSHUFB, PTEST, PABSB/W/D, PMOVSX/PMOVZX,
  SSE4.1 min/max, PMULDQ, PMULLD, PCMPEQQ/PCMPGTQ, PACKUSDW, PEXTRB/W/D/Q,
  PINSRB/D/Q, PALIGNR, ROUNDPS/PD/SS/SD, BLENDPS/BLENDPD/PBLENDW,
  PBLENDVB/BLENDVPS/BLENDVPD, PCLMULQDQ and MOVBE.
- `CMPXCHG8B` (m64) and `CMPXCHG16B` (m128, REX.W) with RDX:RAX comparison,
  RCX:RBX replacement, ZF-only defined flags and locked write checks.
- `MOVNTI` non-temporal integer stores and `INT n` software-interrupt traps
  that carry the requested vector without delivering it.

### Changed

- The project is now named **Xpider**. The distribution, command-line entry
  point and import package are `xpider`, `xpider` and `xpider_emu`
  respectively; the previous `serio-x`/`serio_emu` names are gone.

### Limits

- This release remains a constrained research interpreter for self-authored
  binaries; it does not run Xbox One games or provide Xbox services, GPU,
  audio or input.
- AVX2/FMA/gather, x87, exception delivery, paging and a process/thread
  model remain unimplemented.

## [0.1.0a2] - 2026-12-09

### Added

- `BT`, `BTS`, `BTR` and `BTC` with register or immediate bit offsets,
  including signed multi-word memory bit-string addressing, CF-only defined
  flags and write checks for the modifying forms.
- `CMPXCHG` and `XADD` in byte, 32- and 64-bit register/memory forms,
  including accumulator exchange semantics, comparison flags and locked-style
  write checks on memory destinations.
- `PAUSE` (`F3 90`), operand-size `NOP` (`66 90`) and register-form
  `LFENCE`/`MFENCE`/`SFENCE` hints, which have no architectural effect here.
- Byte-width ALU forms (`ADD`, `OR`, `ADC`, `SBB`, `AND`, `SUB`, `XOR`,
  `CMP`) in register and immediate (`80`) encodings, including AH..BH versus
  SPL..DIL selection and write-permission coverage.
- Byte `INC`/`DEC`, `NOT`/`NEG` and the byte shift/rotate group, with count
  masking and deterministic handling of counts beyond the byte width.
- `SHLD`/`SHRD` for 32- and 64-bit register/memory destinations with
  immediate and CL counts, including their defined CF/OF/ZF/SF/PF rules and
  zero-count write checks.
- `ROL`, `ROR`, `RCL` and `RCR` for 32- and 64-bit register/memory
  destinations, with masked counts, documented carry/overflow flags and
  zero-count permission checks.
- Byte `MOV r8, imm8` short forms (`B0`-`B7`), including AH..BH and
  SPL..DIL selection with and without REX, completing the comparison fixture
  emitted by recent MSVC versions.
- `BSF`/`BSR` bit scans with only ZF defined, plus `POPCNT`, `TZCNT` and
  `LZCNT` (including their `F3` hint forms) for 32- and 64-bit operands.
- One-operand `MUL`/`IMUL` (`F6`/`F7` `/4` and `/5`) for byte, 32- and
  64-bit widths, covering implicit accumulator halves, signed overflow and
  deterministic preservation of architecturally undefined flags.
- `BSWAP` for 32- and 64-bit registers, including REX.B selection and
  zero-extension of a 32-bit result.
- `XCHG` register/memory byte, 32-bit and 64-bit forms plus the short
  accumulator encodings, with AH/SPL selection and write-permission tests.
- `PUSHFQ`/`POPFQ` and `LAHF`/`SAHF` over the explicitly modeled status
  flags, including documented handling of unmodeled RFLAGS bits.
- `LEAVE` frame teardown for controlled function epilogues.
- 32- and 64-bit unary `NOT` and `NEG` instruction support, including
  deterministic flag, memory-permission, and terminal-fault tests.
- Signed immediate forms of two-operand `IMUL` (`6B` and `69`), with
  explicit overflow and sign-extension coverage.
- 32- and 64-bit `ADC` and `SBB` register/memory and immediate forms, with
  carry/borrow boundaries and permission-fault coverage.
- Long-mode `PUSH imm8` and `PUSH imm32` with sign-extension and stack-fault
  coverage.
- Bounded 32- and 64-bit `DIV`/`IDIV`, including zero/overflow faults and
  deterministic preservation of architecturally undefined status flags.
- `CWDE`/`CDQE` and `CDQ`/`CQO` sign-extension setup for controlled signed
  division fixtures.
- 8-, 32-, and 64-bit immediate `TEST` forms (`A8`/`A9` and
  `F6 /0`/`F7 /0`) with RIP-relative and read-only-memory coverage.
- Controlled MSVC runtime-division and bit-predicate fixtures alongside
  byte-level instruction coverage.
- An isolated source/wheel distribution build and installed-wheel smoke test in
  CI, plus contribution conduct and pull-request guidance.

### Changed

- `UD2` and `INT3` now raise distinct terminal traps (`InvalidOpcodeTrap`,
  `BreakpointTrap`) instead of being reported as undecodable instructions.
  Exception delivery remains unimplemented.

### Limits

- This release still runs only constrained, self-authored test programs.
- It does not run Xbox One games or implement Xbox firmware, keys, protected
  content, general Xbox services, GPU, audio, or input support.
- 16-bit operand-size forms, string instructions, exception delivery and most
  SIMD instructions remain unimplemented.


## [0.1.0a1] - 2026-11-20

### Added

- Installable `xpider` command and CI verification from outside the source tree.
- Original project icon, root MIT license, and third-party license attribution.
- Support for byte `TEST`, all `SETcc` forms, signed two-operand `IMUL`,
  and 32/64-bit `CMOVcc`.
- Controlled MSVC differential fixtures for comparisons, multiplication, and
  minimum-like expressions.
- Configurable guest-memory quotas and validated PE alignment/layout checks.
- Bounded command-line execution and trace limits.
- Terminal fault state for instruction and synthetic-service errors.

### Changed

- Instruction faults leave partial state observable but make that CPU instance
  non-resumable.
- PE parsing rejects inconsistent section/file alignment before image mapping.

### Limits

- This release runs only constrained, self-authored test programs.
- It does not run Xbox One games or implement Xbox firmware, keys, protected
  content, general Xbox services, GPU, audio, or input support.
