<p align="center">
  <img src="assets/xpider-mark.svg" width="144" alt="Xpider mark">
</p>

# Xpider: experimental x86-64 foundation

[![Tests](https://github.com/kazah-png/xpider/actions/workflows/tests.yml/badge.svg)](https://github.com/kazah-png/xpider/actions/workflows/tests.yml)

This project is an early research foundation for a future emulator. **It is not yet a functional Xbox One emulator and cannot run Xbox One games.** It runs synthetic programs and a minimal compiler-built test and can inspect certain 64-bit PE32+ files. Successfully inspecting a file does not mean it can be executed.

Only run PE files that you wrote or are authorized to test in a controlled environment. This interpreter is **not** a security sandbox for untrusted binaries. Xpider is an independent research project and is not affiliated with or endorsed by Microsoft or Xbox.

## Requirements and usage

Python 3.10 or later is required; no additional packages are needed. From a checkout, install the project and use the installed command:

```powershell
python -m pip install .
xpider demo
xpider inspect-pe path\file.exe
xpider inspect-pe path\file.exe --imports
xpider inspect-pe path\file.exe --unwind
xpider check-pe path\file.exe
xpider run-pe path\test.exe --max-steps 100000
xpider run-pe path\test.exe --trace
xpider run-pe path\relocatable.exe --load-base 0x150000000
xpider run-pe path\test.exe --return-from-entry
python -m examples.import_service_demo
python -m unittest discover -s tests -v
```

From a checkout, `python -m xpider_emu` remains equivalent to `xpider`.

The runtime reports a synthetic CPUID identity (`Xpider`) with a conservative feature set and exposes a deterministic per-instruction timestamp counter through RDTSC. These values describe this research runtime; they are not Xbox hardware data and RDTSC does not measure real time.

The demo runs x86-64 instructions that compute `40 + 2`; it should display `RAX: 42` and three instructions. The `inspect-pe` command examines the headers and sections of AMD64 PE32+ files up to 64 MiB. Add `--imports` to list imported modules, symbols and IAT addresses. Inspection does not execute the file or resolve its dependencies.

The import-service example builds a synthetic PE in memory and calls an invented service which writes `hello` to guest memory. It is not an Xbox executable or API.

With Microsoft x64 `cl.exe` and `link.exe` available on `PATH`, `python -m examples.msvc_compiler_demo` compiles a minimal no-CRT C program into a temporary PE and runs it. Its optional tests also build controlled signed runtime-division and bit-predicate fixtures. Generated binaries stay local and are not Xbox executables. The corresponding tests are skipped when the toolchain is unavailable.

`python -m examples.msvc_kernelx_demo` additionally uses `lib.exe` to build a temporary import library and compile a PE importing `kernelx.dll!GetConsoleType`. An optional test also runs a separate compiler-built fixture natively on Windows and compares its exit status with the emulated result. Generated binaries remain in temporary directories.

`python -m examples.msvc_cmdline_demo` builds a separate fixture that imports `GetCommandLineW`, reads explicitly supplied UTF-16 guest data and returns a value derived from it. This controlled example opts out of exception-directory validation; exception dispatch and unwinding remain unsupported.

`check-pe` reports known loader restrictions and unresolved imports without executing the file. It is a partial diagnostic: a clean result does not check the instructions the program uses or establish Xbox compatibility. `run-pe` accepts at most 1,000,000 instructions; `run-pe --trace` writes the instruction address, RAX and RSP before each step to standard error and is capped at 10,000 trace lines.

The exception directory (`.pdata`/`UNWIND_INFO`) is parsed and validated by default: images whose unwind metadata is well formed run normally, and `inspect-pe` and `check-pe` report a summary. When a step faults, `run-pe` also prints an approximate call stack derived from those records. Malformed metadata is reported as an error. `--ignore-exception-directory` skips that validation for controlled fixtures. Neither path implements exception dispatch or stack unwinding.

`run-pe` is intended for test programs that end with `HLT` and use only implemented instructions. It maps the image at its preferred base, respects section permissions, creates a stack, installs a synthetic TEB/PEB reachable through the GS base (stack limits, client IDs, the image base and a one-entry `PEB.Ldr` module list; no real thread or process exists) and limits the number of instructions. `--return-from-entry` sets up a synthetic caller and stops on return from the entry point; it is not real process startup or exit. `--load-base` requests a different base for an image with a supported relocation table; only AMD64 `DIR64` fixups and `ABSOLUTE` padding are supported. Debug-directory metadata is ignored. Imports must be explicitly resolved; the default command-line mode registers no services and cannot run general-purpose applications.

`--experimental-kernelx` opts into `kernelx.dll!GetConsoleType` for both `check-pe` and `run-pe`. It follows the behavior of the [SlimEra reference](https://github.com/XWine1/SlimEra) and returns the Xbox One console-type constant. The Python service registry also supports an explicitly bound `GetCommandLineW` with synthetic guest data; it never exposes the host command line. These experiments do not implement the rest of KernelX or establish Xbox compatibility. The reference's license is included in `third_party/SlimEra.LICENSE`.

To supply a synthetic command line to `GetCommandLineW`, create a `CommandLineW` binding and pass it as `kernelx_services(command_line=binding)` when creating the CPU. Before running the CPU, map the desired data with `map_startup_data(cpu.memory, address, command_line=...)` and call `binding.bind(startup, cpu.memory)` with the returned descriptor. The data is read-only and belongs to the guest; this does not create a Windows or Xbox process environment block.

For tests of `GetLastError` and `SetLastError`, pass an explicit `LastError` context as `kernelx_services(last_error=context)`. Each context represents one simulated thread and starts at a synthetic zero. There is no thread or TEB implementation, and other services do not update this value.

To test `GetCurrentProcessId` and `GetCurrentThreadId`, pass a `GuestIdentity(process_id, thread_id)` context as `kernelx_services(identity=context)`. Both IDs are explicitly supplied by the caller, not copied from the host. This does not implement process or thread lifecycles, scheduling, or automatic ID uniqueness.

For controlled Python tests, `create_pe_cpu(image, services)` accepts a dictionary whose keys are `(dll_name, name_or_ordinal)` and whose values are trusted Python functions. They receive the four integer arguments in RCX, RDX, R8 and R9, and return a 64-bit integer in RAX. Stack arguments and floating-point arguments are not supported. The guest program must reserve the call space and align the stack according to the Windows x64 calling convention.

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
- `xpider_emu/tls.py`: bounded parsing and validation of the TLS directory. The runner installs the template as a synthetic per-thread block and runs the callbacks through generated loader stubs, before the entry point and again on process detach.
- `xpider_emu/startup_data.py`: explicitly supplied synthetic command-line and environment buffers, not a Windows or Xbox process structure.
- `xpider_emu/experimental_kernelx.py`: one opt-in, reference-derived Xbox ERA service experiment.
- `pe_loader.py`: basic parsing and mapping of AMD64 PE32+ headers and sections, limited import parsing, and `DIR64` base relocation support.
- `tests/`: automated tests using synthetic programs and files; no games or console files are included.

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
