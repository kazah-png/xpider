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
| x86-64 execution (scalar, SSE/AVX subsets) | 12% | 37% | 4.4 | broad interpreter with the string, bit-string and double-shift families, structured handlers, cooperative threads; no AVX or x87 |
| Recompiler / performance engine | 12% | 57% | 6.8 | block recompiler and a segmented native core that both run the integer, string and AVX2 shapes with zero fallbacks; no register allocation or code generation |
| GPU (RDNA2 command processing and shaders) | 25% | 12% | 3.0 | synthetic device with rasteriser, scissor, culling, depth buffer, perspective texturing, shading, queues and a command ring driven by a doorbell |
| Audio | 3% | 14% | 0.4 | deterministic mixer with voices, volume and WAV capture; no codecs, hardware or XAudio2 |
| Kernel and OS services | 15% | 6% | 0.9 | KernelX experiment, threads, sync, heap, files and a deterministic clock |
| Loader, PE runtime metadata and process model | 6% | 63% | 3.8 | PE mapping, imports, TLS, unwind records, TEB/PEB, module list and process parameters |
| Storage and content formats | 6% | 3% | 0.2 | explicit read-only virtual files; no XVD, packaging or virtual disks |
| Input and peripherals | 3% | 12% | 0.4 | scripted controllers with buttons, triggers and sticks; no host hooks or force feedback |
| Boot, hypervisor and platform security | 8% | 0% | 0.0 | explicitly out of scope for this research project |
| Tooling, tests and documentation | 10% | 51% | 5.1 | inspector, preflight, tracing, differential fixtures and CI |

Total estimated progress: 25.0% (no commercial title runs yet)

Total estimated progress: 25.0% (no commercial title runs yet)

Total estimated progress: 24.8% (no commercial title runs yet)

Total estimated progress: 24.5% (no commercial title runs yet)

Total estimated progress: 24.4% (no commercial title runs yet)

Total estimated progress: 24.2% (no commercial title runs yet)

Total estimated progress: 24.1% (no commercial title runs yet)

Total estimated progress: 23.9% (no commercial title runs yet)

Total estimated progress: 23.7% (no commercial title runs yet)

## Keeping it honest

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
