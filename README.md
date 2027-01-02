<p align="center">
  <img src="assets/xpider-mark.svg" width="144" alt="Xpider mark">
</p>

# Xpider: experimental x86-64 foundation

[![Tests](https://github.com/kazah-png/xpider/actions/workflows/tests.yml/badge.svg)](https://github.com/kazah-png/xpider/actions/workflows/tests.yml)
[![Estimated progress](https://img.shields.io/badge/Xbox%20Series%20X%20emulation-58.0%25%20estimated-orange)](docs/progress.md)

This project is an early research foundation for a future emulator. **It is not yet a functional Xbox One or Xbox Series X emulator and cannot run games for either console.** It runs synthetic programs and a minimal compiler-built test and can inspect certain 64-bit PE32+ files. Successfully inspecting a file does not mean it can be executed.

Only run PE files that you wrote or are authorized to test in a controlled environment. This interpreter is **not** a security sandbox for untrusted binaries. Xpider is an independent research project and is not affiliated with or endorsed by Microsoft or Xbox.

The badge shows a weighted planning estimate, not a compatibility measure. See [docs/progress.md](docs/progress.md) for the method and current gaps, or run `xpider progress` to calculate the estimate from [xpider_emu/progress.py](xpider_emu/progress.py). The engineering numbers behind the estimate — how much of a compiler-built program runs natively, how fast, and how many tests check it — are published with their reproduction commands in [docs/metrics.md](docs/metrics.md). Related work on [decomp.dev](https://decomp.dev/) tracks matching decompilation (for example [Halo: Combat Evolved](https://decomp.dev/punpckhdq/halo) and the [Xbox 360 kernel](https://decomp.dev/AleBello7276/xkrnl-decomp)); it measures reconstructed source, not emulation, and has no Xbox Series X entry.

### Opt-in synthetic services

Nothing below is enabled by default: a flag only makes the runtime resolve the
imports a fixture actually uses, and every service keeps its own limits.
`--win32-all` turns on the seven `--win32-*` sets together; the KernelX
experiment, the GPU and the virtual file system stay separate.

| Flag | Enables | Limits |
| --- | --- | --- |
| `--experimental-kernelx` | `kernelx.dll!GetConsoleType` | one reference-derived experiment |
| `--win32-tls` | `TlsAlloc`, `TlsFree`, `TlsSetValue`, `TlsGetValue`, `FlsAlloc`, `FlsFree`, `FlsSetValue`, `FlsGetValue` | independent 64-index TLS and implicit-fiber FLS tables; no FLS callbacks, values private to each synthetic thread; last-error reporting with thread services |
| `--win32-threads` | cooperative threads, identity/status, thread/process/system timing, fixed single-processor affinity, frozen process/thread inventories and per-thread last-error; thread descriptions with `--win32-memory` | 8 threads, page-rounded requested worker stacks up to 1 MiB, 2000-instruction quantum, no parallelism |
| `--win32-sync` | events, mutexes, semaphores, relative and fixed-UTC absolute one-shot/periodic timers, single/multiple waits (including nonalertable Ex variants), critical sections, SRW locks and condition variables (critical-section and SRW modes) | 24 wait objects, 16 handles per wait, 64 opaque sections and 64 live SRW locks, synthetic finite timeouts |
| `--win32-memory` | `VirtualAlloc`, `VirtualFree`, `VirtualQuery`, `VirtualProtect`, `GetProcessHeap`, `HeapAlloc`, `HeapReAlloc`, `HeapSize`, `HeapFree`, `HeapCreate`, `HeapDestroy`, `GetProcessHeaps`, fixed and movable local-memory object services (`LocalAlloc`, `LocalReAlloc`, `LocalFree`, size/handle/lock/flags), fixed and movable global-memory object services (`GlobalAlloc`, `GlobalReAlloc`, `GlobalFree`, size/handle/lock/flags); `GetSystemInfo`, `GetNativeSystemInfo`, processor/group counts, affinity, topology and nominal backing-budget queries | 16 MiB reservation arena with whole-allocation data protections, checked queries of owned file views when virtual files are also enabled, default and private heaps, fixed allocations and counted movable local/global objects with discard/revival; one synthetic logical processor, 4 KiB pages and 64 KiB allocation granularity; no host queries |
| `--win32-clock` | `GetTickCount`, `GetTickCount64`, `QueryPerformanceCounter`/`Frequency`, `GetSystemTime[AsFileTime/PreciseAsFileTime]`, `Sleep` | fixed-epoch UTC/local calendar, fixed UTC zone records, FILETIME comparison and elapsed interrupt time derived from the instruction counter |
| `--win32-environment` | `GetCommandLineA/W`, `GetEnvironmentVariableA/W`, `ExpandEnvironmentStringsA/W`, `GetEnvironmentStringsA/W`, `FreeEnvironmentStringsA/W`, `SetEnvironmentVariableA/W`, `GetStartupInfoA/W`, `GetStdHandle`, `SetStdHandle`, `SetStdHandleEx`, `MultiByteToWideChar`, `WideCharToMultiByte`, `lstrlenA/W`, `CompareStringOrdinal`, `FindStringOrdinal`, `IsValidCodePage`, `GetCPInfo`, `GetCPInfoExA/W` | bounded synthetic process data, explicit UTF-8/UTF-16 conversion, bounded ordinal text queries and standard handles; no host environment or console |
| `--win32-module` | `GetModuleHandleA/W`, `GetModuleHandleExA/W`, `GetModuleFileNameA/W`, `QueryFullProcessImageNameA/W`, `GetProcAddress` (main-image local exports), PSAPI module names, information and enumeration, resource lookup/size/load/lock, LoadStringA/W | non-owning identity, relocated extent and validated resource references of the single synthetic main PE; frozen module inventory with `--win32-threads`; no DLL loading or external resource files |
| `--env NAME=VALUE` | initial guest environment entry (repeatable) | combined startup strings fit 4 KiB; no inheritance |
| `--gpu` | video memory and the device API | synthetic 2D device with points, lines, triangles and byte-domain sampling of integer, compressed and floating texture views, not RDNA2 |
| `--framebuffer PNG` | the rendered frame as an RGBA PNG file | needs `--gpu`; 64x64, no window |
| `--audio` | voices, a saturating mixer and a capture buffer | 8 voices routed to four stereo mix buses with independent frame-clock gains and signed matrix ramps, unsigned 8-bit, signed 16/24/32-bit or finite binary32/64 mono/stereo PCM plus 5.1/7.1 source downmix in all six encodings (stereo and surround also planar), at 8–96 kHz source / 48 kHz stereo capture, hold, linear or area-filtered sampling, signed 2×2 stereo output routing with independent voice, bus and final device matrix/gain ramps, start delays and selective pending-buffer cancellation, no hardware |
| `--audio-wav WAV` | the captured mix as a PCM WAV file | needs `--audio`; latest two seconds only |
| `--input` | four controllers with buttons, triggers, sticks, virtual vibration and named XInputGetState/SetState/GetCapabilities | scripted input, coherent four-slot snapshots, filtered analog/digital routing, independent raw and mapped button histories, timed virtual motor requests and captured transitions, never host hardware |
| `--input-script FILE` | a `tick controller key=value` timeline | needs the device flag; ticks are guest microseconds |
| `--vfs-dir DIR` | read-only guest files from an explicit directory, with independent data/attribute rights, bounded read sharing and immediate shared/exclusive byte-range locks | 32 files, 16 MiB each, 64 MiB total |
| `--jit` | the block recompiler for integer code | falls back to the interpreter for everything else |
| `--backend native` | the C core for integer code | needs `scripts/build_native.py`; everything else stays in Python |
| `--backend block` | the block engine: guest bytes compiled to host code and chained | needs the core built; an instruction it cannot decode is interpreted one at a time |
| `--jit-stats` | how many instructions ran compiled | needs the recompiler flag |

## Native execution core (experimental)

Python hosts the tooling, devices and tests, but the instruction loop is meant to be compiled. `native/xpider_core.c` runs the same integer subset as the block recompiler over a segmented guest memory model; `python scripts/build_native.py` builds it with the MSVC toolchain, `xpider_emu/native.py` loads it through `ctypes` and `xpider_emu/native_runner.py` drives it behind `--backend native`, handing every unsupported instruction back to the interpreter.

A complete `-O2` MSVC program (78 779 instructions: byte-buffer loops, an array of structs, a helper call, division by a volatile global, a modulo and a switch) runs entirely in the core, with the same registers, flags and timestamp as the interpreter, about 185x faster than the interpreter and 33x faster than the Python recompiler on the same image. `scripts/native_bench.py` and `scripts/jit_coverage.py` reproduce those numbers. `tests/test_native.py` and `tests/test_native_runner.py` keep all three backends in agreement. See [docs/native-core.md](docs/native-core.md) for the contract and what is still missing.

The specification this models, and what of it the runtime actually models today, is in [docs/hardware.md](docs/hardware.md). What other projects on the same console are, what licence each one carries, and what this repository will and will not take from them, is in [docs/prior-art.md](docs/prior-art.md).
`native/xpider_emit.c` turns a block of register operations into host machine code, which is the direction the execution engine is moving in: `xpider_emu/codegen.py` compiles a block once and runs it against a core, at about 950 M register operations and 260 M memory operations per second on the same machine where the core runs 44 to 61 M. Blocks cover register arithmetic, checked memory access, branches, initial packed XMM moves and integer vector operations, `xpider_emu/blockcompiler.py` decodes guest bytes into them, and `--backend block` compiles 85% of a real optimised fixture into 25 chained blocks at over 60x the interpreter, with three instructions of 78 779 left to fall back; chaining and register allocation are the next slices, and [docs/code-generation.md](docs/code-generation.md) explains the contract and what the differential tests enforce.


## Requirements and usage

Python 3.10 or later is required; no additional packages are needed. From a checkout, install the project and use the installed command:

```powershell
python -m pip install .
xpider demo
xpider progress
xpider inspect-pe path\file.exe
xpider inspect-pe path\file.exe --imports
xpider inspect-pe path\file.exe --unwind
xpider inspect-pe path\file.exe --exports
xpider inspect-pe path\file.exe --resources
xpider inspect-pe path\file.exe --debug
xpider check-pe path\file.exe
xpider run-pe path\test.exe --max-steps 100000
xpider run-pe path\test.exe --trace
xpider run-pe path\relocatable.exe --load-base 0x150000000
xpider run-pe path\test.exe --return-from-entry
python -m examples.import_service_demo
python -m unittest discover -s tests -v
```

From a checkout, `python -m xpider_emu` remains equivalent to `xpider`.

The runtime reports a synthetic CPUID identity (`Xpider`) with a conservative feature set and exposes a deterministic per-instruction timestamp counter through RDTSC/RDTSCP, with the fixed auxiliary processor index readable through RDPID. These values describe this research runtime; they are not Xbox hardware data and RDTSC does not measure real time.

The demo runs x86-64 instructions that compute `40 + 2`; it should display `RAX: 42` and three instructions. The `inspect-pe` command examines the headers and sections of AMD64 PE32+ files up to 64 MiB. Add `--imports` to list imported modules, symbols and IAT addresses, `--exports` to list exported names, ordinals, RVAs and forwarders, `--resources` for validated resource descriptors, and `--debug` for checked numeric debug-directory metadata without payload extraction. Inspection does not execute the file or resolve its dependencies.

The import-service example builds a synthetic PE in memory and calls an invented service which writes `hello` to guest memory. It is not an Xbox executable or API.

With Microsoft x64 `cl.exe` and `link.exe` available on `PATH`, `python -m examples.msvc_compiler_demo` compiles a minimal no-CRT C program into a temporary PE and runs it. Its optional tests also build controlled signed runtime-division and bit-predicate fixtures. Generated binaries stay local and are not Xbox executables. The corresponding tests are skipped when the toolchain is unavailable; `xpider_emu/toolchain.py` finds an installed Visual Studio through `vswhere` and sources `vcvars64`, so they also run from a plain shell.

`python -m examples.msvc_gpu_ring_demo` compiles a fixture that imports the
synthetic `gpu.dll`, writes a command ring in its own data section and rings
the doorbell, so the path from guest code to the emulated device is exercised
end to end.

`python -m examples.msvc_kernelx_demo` additionally uses `lib.exe` to build a temporary import library and compile a PE importing `kernelx.dll!GetConsoleType`. An optional test also runs a separate compiler-built fixture natively on Windows and compares its exit status with the emulated result. Generated binaries remain in temporary directories.

`python -m examples.msvc_cmdline_demo` builds a separate fixture that imports `GetCommandLineW`, reads explicitly supplied UTF-16 guest data and returns a value derived from it. This controlled example opts out of exception-directory validation; exception dispatch and unwinding remain unsupported.

`check-pe` reports known loader restrictions and unresolved imports without executing the file. It is a partial diagnostic: a clean result does not check the instructions the program uses or establish Xbox compatibility. `run-pe` accepts at most 1,000,000 instructions; `run-pe --trace` writes the instruction address, RAX and RSP before each step to standard error and is capped at 10,000 trace lines.

The exception directory (`.pdata`/`UNWIND_INFO`) is parsed and validated by default: images whose unwind metadata is well formed run normally, and `inspect-pe` and `check-pe` report a summary. When a step faults, `run-pe` also prints an approximate call stack derived from those records. Malformed metadata is reported as an error. `--ignore-exception-directory` skips that validation for controlled fixtures. Neither path implements exception dispatch or stack unwinding.

`run-pe` is intended for test programs that end with `HLT` and use only implemented instructions. Guest traps are offered to the image's structured exception handlers, which can resume from a CONTEXT they edit. It maps the image at its preferred base, respects section permissions, creates a stack, installs a synthetic TEB/PEB reachable through the GS base (stack limits, client IDs, the image base, a one-entry `PEB.Ldr` module list and `ProcessParameters` with the command line, which `--command-line` overrides, and initial environment from repeated `--env NAME=VALUE`; no real thread or process exists) and limits the number of instructions. `--return-from-entry` sets up a synthetic caller and stops on return from the entry point; it is not real process startup or exit. `--load-base` requests a different base for an image with a supported relocation table; only AMD64 `DIR64` fixups and `ABSOLUTE` padding are supported. Debug-directory metadata is ignored. Imports must be explicitly resolved; the default command-line mode registers no services and cannot run general-purpose applications.

The synthetic GPU can also render a frame outside the guest:
`python scripts/render_gpu_sample.py` writes the deterministic sample frame in
[docs/gpu-sample.png](docs/gpu-sample.png) with the same command encoding the
guest uses.

`python scripts/render_multisample_comparison.py` renders the same synthetic
perspective-textured triangle twice (identical texture, bilinear filtering
and background), using pixel centres on the left and four independently
evaluated samples with equal-weight RGBA resolution on the right. The top
row shows both complete 64×64 frames enlarged 3×; the bottom row shows the
same 16×16 crop enlarged 12× with no display interpolation.

![Centre-sampled and four-sample synthetic texture comparison](docs/gpu-multisample.png)

The 88 partially covered pixels in the right frame are checked independently
against the subpixel coverage oracle. This is a deterministic synthetic
rasterization fixture, not a game screenshot or a hardware capture.

`--experimental-kernelx` opts into `kernelx.dll!GetConsoleType` for both `check-pe` and `run-pe`. `--win32-tls` likewise opts into synthetic `TlsAlloc`, `TlsFree`, `TlsSetValue` and `TlsGetValue` services and their independent, callback-free FLS counterparts, and `--win32-threads` enables cooperative synthetic threads behind `CreateThread`, with `--win32-sync` adding synthetic events, critical sections, SRW locks, condition variables and blocking waits and `--gpu` mapping a synthetic 2D video device, while `--vfs-dir` exposes an explicitly chosen directory as read-only guest files and `--win32-memory` adds bounded virtual-memory and default/private process-heap services, while `--win32-clock` provides a deterministic timer built on the instruction counter; values, threads, video memory and files live in the runtime; neither flag is enabled by default and neither adds general Windows or Xbox API support. It follows the behavior of the [SlimEra reference](https://github.com/XWine1/SlimEra) and returns the Xbox One console-type constant. The Python service registry also supports an explicitly bound `GetCommandLineW` with synthetic guest data; it never exposes the host command line. These experiments do not implement the rest of KernelX or establish Xbox compatibility. The reference's license is included in `third_party/SlimEra.LICENSE`.

For controlled Python callers, `create_pe_cpu(image, files={"left/a": b"one", "right/a": b"two"}, file_tree=True)`
retains a bounded, explicit relative directory tree instead of collapsing
basenames. Named metadata and immediate-child enumeration include inferred
directories; a caller may also supply up to 32 relative directory names via
`file_directories=("empty", "scratch/cache")`, including empty leaves and
their prefixes. File handles still expose only the supplied read-only bytes.
A directory can be opened for metadata with FILE_FLAG_BACKUP_SEMANTICS;
its identity is distinct from file identities and it has no byte stream.
In tree mode, GetCurrentDirectoryW and SetCurrentDirectoryW query or change
the process's virtual directory within `C:\Xpider`, with consistent relative
path lookup and PEB metadata. GetFullPathNameW resolves those same canonical
paths (including missing leaves) with checked UTF-16 output and an optional
file-part pointer. GetLongPathNameA/W and GetShortPathNameA/W check existing
names and retain their supplied spelling (no generated 8.3 aliases).
GetFinalPathNameByHandleW returns the normalized synthetic path
of a live file or directory independently of the current directory; the
default form begins with `\\?\C:\Xpider` and can be reopened in the same
tree, and VOLUME_NAME_NONE returns the driveless form. Only these two
normalized forms are supported, never host volume or device names.
The CLI's `--vfs-dir` remains flat and the tree does not traverse the host.

With `--win32-environment` the guest can read the command line and query or expand explicitly supplied environment entries (for example `--env MODE=test`). It can also enumerate the explicit variables through independently owned, read-only UTF-16 or strict ASCII blocks (up to 32 live copies shared across encodings, released with the matching `FreeEnvironmentStringsA/W`). `SetEnvironmentVariableA/W` creates, replaces or deletes only synthetic variables, updating lookup, expansion and the PEB pointer while preserving earlier owned copies. The A variants use a bounded, strict ASCII projection of the same UTF-16 environment, not a host code page. Explicit CP_UTF8 conversion is available via MultiByteToWideChar and WideCharToMultiByte with counted or NUL-terminated inputs, exact capacity queries, and strict or replacement-code-point handling. The same opt-in admits bounded raw byte/WCHAR lengths and UTF-16 ordinal comparison and search; case-insensitive comparison is deliberately restricted to ASCII. No variables are inherited. `GetStartupInfoA/W` returns the fixed headless creation record, and `GetStdHandle`, `SetStdHandle` and `SetStdHandleEx` read or replace the three guest-only standard handle slots shared with ProcessParameters. Redirecting input to an open virtual file works with the existing read-only file services; no host console, descriptors, pipes or inherited handles are exposed. For a manually registered standalone service instead, create a `CommandLineW` binding and pass it as `kernelx_services(command_line=binding)` when creating the CPU. Before running the CPU, map the desired data with `map_startup_data(cpu.memory, address, command_line=...)` and call `binding.bind(startup, cpu.memory)` with the returned descriptor. The data is read-only and belongs to the guest; this does not create a Windows or Xbox process environment block.

For tests of `GetLastError` and `SetLastError`, pass an explicit `LastError` context as `kernelx_services(last_error=context)`. Each context represents one simulated thread and starts at a synthetic zero. There is no thread or TEB implementation, and other services do not update this value.

To test `GetCurrentProcessId` and `GetCurrentThreadId`, pass a `GuestIdentity(process_id, thread_id)` context as `kernelx_services(identity=context)`. Both IDs are explicitly supplied by the caller, not copied from the host. This does not implement process or thread lifecycles, scheduling, or automatic ID uniqueness.

For controlled Python tests, `create_pe_cpu(image, services)` accepts a dictionary whose keys are `(dll_name, name_or_ordinal)` and whose values are trusted Python functions. They receive the four integer arguments in RCX, RDX, R8 and R9, and return a 64-bit integer in RAX. Floating-point arguments are not supported. A trusted integer callback wrapped in `StackArgumentService(callback, count)` may opt into one to five additional eight-byte stack argument slots beyond the home area. The guest program must reserve the appropriate call space, initialize any stack arguments, and align the stack according to the Windows x64 calling convention.

To let a trusted service read or write guest memory, wrap its callback in `GuestMemoryService` from `xpider_emu.host_services`. The callback receives a guest-memory view before the four integer arguments. Accesses respect guest memory permissions and are limited to 1 MiB each. Callbacks run as trusted Python code, so this interface is not a security sandbox; their writes are not rolled back if they fail.

A trusted callback can raise `GuestExit(code)` from the same module to halt a test program and record its unsigned 32-bit status in `cpu.exit_code`. This is a synthetic termination signal, not an implementation of a Windows or Xbox process API. A program that halts using `HLT` leaves `exit_code` as `None`.

## Components

- `xpider_emu/cpu.py`: educational interpreter for a limited subset of x86-64, including basic operations, jumps and stack operations. Execution stops on HLT, a defined processor trap such as UD2, or an unsupported instruction.
- `xpider_emu/memory.py`: address space with bounded regions and read, write and execute permissions.
- `xpider_emu/allocator.py`: bounded, explicitly configured guest arena for tests. It is not an Xbox or Windows allocation API.
- `xpider_emu/pe_runner.py`: mapping and CPU setup for supported test PE files.
- `xpider_emu/host_services.py`: explicit calls to synthetic test services.
- `xpider_emu/preflight.py`: non-executing reports of known loader restrictions and unresolved imports.
- `xpider_emu/unwind.py`: bounded parsing and validation of `.pdata` RUNTIME_FUNCTION and UNWIND_INFO records. It describes metadata only; exceptions are never delivered.
- `xpider_emu/win32_tls.py`: opt-in synthetic TLS and implicit-fiber FLS services with independent index namespaces and per-thread values.
- `xpider_emu/tls.py`: bounded parsing and validation of the TLS directory. The runner installs the template as a synthetic per-thread block and runs the callbacks through generated loader stubs, before the entry point and again on process detach.
- `xpider_emu/environment.py`: opt-in bounded command-line and environment services.
- `xpider_emu/startup_data.py`: explicitly supplied synthetic command-line and environment buffers, not a Windows or Xbox process structure.
- `xpider_emu/experimental_kernelx.py`: one opt-in, reference-derived Xbox ERA service experiment.
- `pe_loader.py`: basic parsing and mapping of AMD64 PE32+ headers and sections, limited import parsing, and `DIR64` base relocation support.
- `tests/`: automated tests using synthetic programs and files; no games or console files are included. Differential fixtures compiled with MSVC in C and C++ are compared against native execution.

## Scope and next steps

The interpreter does not implement the complete instruction set, every addressing mode, most SIMD instructions, interrupts or privileged modes. Missing components include most Xbox services and libraries, startup, GPU support, and input and audio integration. Game compatibility will also require research into each title's formats and execution environment. Protected or encrypted files are not supported. This foundation contains no firmware, keys or games.

The register, flag, memory and termination model—including the deterministic handling of architecturally undefined results—is described in [docs/execution-model.md](docs/execution-model.md).

Each memory access must fit completely within a single region, even when two regions are adjacent. An instruction error makes that CPU instance terminal: the partial state remains observable, but `step`, `run` and tracing cannot resume it. There is no rollback; create a new CPU or restore an explicit snapshot after a failure.


## Roadmap

The staged research plan and explicit compatibility boundaries are in
[ROADMAP.md](ROADMAP.md).

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md) for development and test expectations
and the [Code of Conduct](CODE_OF_CONDUCT.md) for project participation.
Use [SECURITY.md](SECURITY.md) for vulnerability-reporting guidance. Please do
not submit games, firmware, keys, protected content, or other proprietary
binaries.

## License

Xpider's original source is available under the [MIT License](LICENSE). Third-party attribution and licensing are retained in [third_party/SlimEra.LICENSE](third_party/SlimEra.LICENSE).
