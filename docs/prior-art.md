# Prior art, and what may be taken from it

Other projects work on the same console. Several are excellent, and what they
have learned is worth reading. None of it is a code donor for this repository
unless its licence allows it, so the licence column is the first thing that
matters, not the last. Checked on 15 December 2026; a licence is a fact about a
commit, so re-check before copying anything.

## The map

| Project | Licence | What it actually is | What it is good for here |
| --- | --- | --- | --- |
| [R0Y00/Xbox2Windows](https://github.com/R0Y00/Xbox2Windows) | **MIT** | Static recompilation research: selected x64 machine code to C++, selected gfx1013 shaders to DXIL, BC7 and GFX10 `SW_4K_S` tiling | The only clearly MIT project of the group. Ideas and, with attribution, code |
| [baummarder/xHoly](https://github.com/baummarder/xHoly) | **Apache-2.0** | Evidence-driven HLE research: synthetic PE32+ guests through a bounded x86-64 interpreter, one dispatcher | A model for how to document and test an HLE surface without retail binaries |
| [drycheetah84/TomBox](https://github.com/drycheetah84/TomBox) | GPL-3.0-or-later since 22 Nov 2026, MIT/Apache-2.0 before | A compatibility runtime for Windows: console DLLs reimplemented in Rust, RDNA 2 shaders translated to HLSL | Reading only. Its shape is the opposite of an emulator's |
| [omonkeyz/xbox-emulator](https://github.com/omonkeyz/xbox-emulator) | GPL-3.0-or-later | Continuation of TomBox | Reading only |
| [LooperSalty/AnyXboxX](https://github.com/LooperSalty/AnyXboxX) | GPL-3.0 (LGPL-2.1 until 21 Nov 2026) | GDK executables run under Unicorn with a Python HLE layer, targeting one build | Reading only. Its RDNA 2 tables are generated from LLVM's public encoding tests, which is the part worth imitating rather than copying |
| [ihaterockstargames/sixth-star](https://github.com/ihaterockstargames/sixth-star) | GPL-3.0-or-later | A fork of VIctory: Windows compatibility layer for GDK titles | Reading only |

Two corrections to the common summary of this scene, both verified above:
TomBox is no longer MIT — it moved to GPL-3.0-or-later on 22 November 2026, and
what is MIT is a pinned older commit. AnyXboxX was LGPL-2.1 and is now GPL-3.0.
So an MIT project cannot take code from either, whatever an older README says.

## The licence rule this repository follows

This project is MIT, and it stays MIT. That means:

- **Copyable, with attribution:** MIT and Apache-2.0 code, and anything under
  the Apache-2.0-with-LLVM-exception licence.
- **Readable, not copyable:** GPL-3.0-or-later code. Reading it to understand a
  behaviour is fine and is done in the open; pasting it would relicense this
  repository, so it does not happen.
- **Facts are not copyrightable.** A clock frequency, a register layout, a
  tiling rule or the width of a wavefront can be learned from anywhere,
  including a GPL project, and then implemented here from the specification.
  That is the line: take the fact, write the code.

The cleanest example of the second and third rules together: the RDNA 2
instruction encoding is defined by AMD and exercised by LLVM's public tests,
which are Apache-2.0 with the LLVM exception. A decoder generated from those
tests is both lawful and independent of any GPL shader translator. That is the
path for GPU work here.

## What is deliberately not taken from anyone

The scene's centre of gravity is a compatibility layer: reimplement the
console's DLLs, translate its shaders to DXIL, and let the title's x86-64 code
run natively. Three of the five projects say so in their first sentence. That
is a legitimate and hard engineering problem, and it is not this one. Xpider
models the machine: its CPU, its memory map, its faults and timestamps, and
eventually its GPU and its storage. A wrapper around D3D12 answers a question
this repository does not ask.

Which is also why the security research is out of scope. The boot chain, the
fuses, the security processor and the hypervisor are interesting and are
documented by others; this project does not model them, does not defeat them,
and needs none of it to do what it does. `ROADMAP.md` says the same thing in
fewer words.
