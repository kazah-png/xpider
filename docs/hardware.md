# The machine we are modelling

What the Xbox Series X is, what this runtime models of it today, and what it
does not. The numbers come from Microsoft's own published specification and
from Digital Foundry's deep dive, which is the source Microsoft's engineers
spoke to; both are linked at the end. Nothing here is measured by us, and
nothing here is a claim about compatibility.

## Published specification

| Part | Value |
| --- | --- |
| SoC | custom AMD, TSMC 7 nm enhanced, 360.45 mm² |
| CPU | 8 cores / 16 threads, Zen 2, two four-core clusters |
| CPU clock | 3.8 GHz with SMT off, 3.6 to 3.66 GHz with SMT on (sources differ, both are Microsoft's), locked |
| CPU cache | 32 KB L1I + 32 KB L1D + 512 KB L2 per core, 4 MB L3 per cluster |
| GPU | custom RDNA 2, 56 compute units on silicon with 4 disabled for yield, 3328 shaders |
| GPU clock | 1.825 GHz, locked, identical on every console |
| GPU throughput | 12.155 TFLOPS FP32 |
| GPU memory | 5 MB L2 |
| Memory | 16 GB GDDR6 on a 320-bit bus, ten 14 Gbps devices |
| Memory split | 10 GB at 560 GB/s ("GPU optimal"), 6 GB at 336 GB/s |
| Memory to titles | 13.5 GB (the 10 GB pool plus 3.5 GB of the slower one) |
| Storage | 1 TB custom NVMe, 2.4 GB/s raw, 4.8 GB/s at a 2:1 compression ratio |
| Decompression block | over 6 GB/s of output, zlib and BCPack for textures |
| Optical | 4K UHD Blu-ray |
| Video out | HDMI 2.1, up to 8K60 |

The same die ships, with the GPU disabled, in the AMD 4800S desktop kit, which
is why a retail dump of that board's firmware is a legitimate way to study the
platform's boot firmware without a console.

## What this runtime models today

Honest state, subsystem by subsystem:

| Part | In this repository |
| --- | --- |
| CPU | x86-64 subset, interpreted, block-recompiled and compiled to host code. No SMT, no cache model, no frequency |
| Clock | synthetic and deterministic: one retired instruction is one microsecond. The real core retires on the order of one instruction per cycle at 3.8 GHz |
| GPU | a synthetic device: command buffer, rasteriser, depth, texturing, queues and a doorbell ring. Separate demos of RDNA 2 scalar operations and vector arithmetic and selection on 32 lanes with execution masking; no compute units, wave scheduling or full shader pipeline |
| Memory | flat host buffers per mapped span, with permission checks. No split pools, no bandwidth, no GDDR timing |
| Storage | explicit read-only virtual files. No NVMe, no XVD, no decompression |
| Security, boot, hypervisor | explicitly out of scope (see `ROADMAP.md`) |

## What the numbers are for

They are not decoration: each one is a ceiling that a model has to be checked
against when it exists.

- **3.8 GHz.** The guest's timestamp counter is the one place where a clock
  shows up in guest-visible behaviour. Today it is one tick per instruction,
  which is a documented synthetic choice; a cycle model would have to tick at
  3.8 GHz and be told what one instruction costs.
- **52 compute units at 1.825 GHz.** A wavefront model can be checked without
  running a game: 52 units times 1.825 GHz times the FLOPs each unit retires
  per clock has to come out at 12.155 TFLOPS, which is how a shader core's
  width and issue rate get validated.
- **10 GB at 560 GB/s and 6 GB at 336 GB/s.** A memory model that ignores the
  split will let a title's GPU-side allocation land in the slow pool, which no
  real console does. The boundary is worth having in the map from the start.
- **2.4 GB/s raw, 4.8 GB/s at 2:1.** The storage model's ceiling, and the
  reason the decompression block exists rather than being done in software.

## Sources

- Microsoft, "Xbox Series X: A closer look at the technology powering the next
  generation" (16 March 2020), which carries the specification table:
  https://news.xbox.com/en-us/2020/03/16/xbox-series-x-tech
- Microsoft, "Xbox Velocity Architecture" (14 July 2020), for the storage and
  decompression figures: https://news.xbox.com/en-us/2020/07/14/a-closer-look-at-xbox-velocity-architecture
- Microsoft, "Xbox retail and development kit hardware specifications", the
  current support page: https://docs.xbox.com/home/setup-install/devkits/console-comparison
- Digital Foundry, "Inside Xbox Series X: the full specs" (16 March 2020), for
  the disabled compute units, the memory split as titles see it, and the
  decompression block's output rate: https://www.digitalfoundry.net/articles/digitalfoundry-2020-inside-xbox-series-x-full-specs

## What this document is not

It is not a description of how to bypass anything. The console's boot chain,
its fuses, its security processor and its hypervisor are documented elsewhere
by people who have studied them, and this project does not model them or try to
defeat them: `ROADMAP.md` puts them out of scope on purpose, and the estimate in
`docs/progress.md` scores them at zero.
