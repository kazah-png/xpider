"""Command-line interface for the experimental CPU and PE inspector."""

import argparse
from pathlib import Path
import sys

from pe_loader import PEFormatError, parse_pe
from .cpu import CPU, CPUError
from .experimental_kernelx import kernelx_services
from .memory import Memory, MemoryFault
from .pe_runner import STACK_BASE, create_pe_cpu
from .preflight import preflight
from .progress import main as progress_main
from .tracing import MAX_TRACE_STEPS, run_with_trace
from .tls import describe_tls, parse_tls
from .clock import clock_service_placeholders
from .module_info import module_service_placeholders
from .environment import environment_service_placeholders, explicit_environment
from .audio import (BYTES_PER_FRAME, CHANNELS, SAMPLE_RATE,
                    audio_service_placeholders)
from .gpu import FRAMEBUFFER_HEIGHT, FRAMEBUFFER_WIDTH, gpu_service_placeholders
from .image import encode_png
from .input import input_service_placeholders, parse_script
from .wav import encode_wav
from .heap import memory_service_placeholders
from .sync import sync_service_placeholders
from .vfs import file_service_placeholders, load_directory
from .threads import thread_services
from .toolhelp import toolhelp_services
from .thread_description import thread_description_services
from .win32_tls import fls_services as win32_fls_services
from .win32_tls import tls_services as win32_tls_services
from .unwind import (describe_unwind, summarize_unwind, unwind_directory,
                     unwind_frames, unwind_functions)


DEFAULT_MAX_STEPS = 100_000
MAX_CLI_STEPS = 1_000_000


def run_demo() -> int:
    # mov eax, 40; add eax, 2; hlt. All bytes are part of this project.
    program = bytes.fromhex("b8 28 00 00 00 83 c0 02 f4")
    memory = Memory()
    memory.map(0x1000, len(program), permissions="rx", data=program)
    cpu = CPU(memory, rip=0x1000)
    steps = cpu.run(max_steps=100)
    print("Synthetic x86-64 demo completed")
    print(f"Instructions: {steps}")
    print(f"RAX: {cpu.regs['rax']} (expected: 42)")
    return 0 if cpu.regs["rax"] == 42 else 1


def read_pe(path: Path):
    # Inspection is limited to avoid loading arbitrarily large files into memory.
    with path.open("rb") as file:
        data = file.read(64 * 1024 * 1024 + 1)
    if len(data) > 64 * 1024 * 1024:
        raise ValueError("file exceeds the 64 MiB inspection limit")
    return parse_pe(data)


def print_unwind_function(function) -> None:
    """Print one validated RUNTIME_FUNCTION and its unwind codes."""
    info = function.info
    frame = (f", frame r{info.frame_register} at offset {info.frame_offset * 16}"
             if info.frame_register else "")
    print(f"  0x{function.begin_address:x}-0x{function.end_address:x}: "
          f"prolog {info.prolog_size} bytes, version {info.version}, "
          f"flags {info.flags:#x}{frame}")
    for code in info.codes:
        operands = "".join(f" 0x{operand:x}" for operand in code.operands)
        print(f"    +{code.offset}: {code.name} info {code.info}{operands}")
    if info.chained is not None:
        print(f"    chained: 0x{info.chained.begin_address:x}-"
              f"0x{info.chained.end_address:x}")


def inspect_pe(path: Path, show_imports: bool = False,
               show_unwind: bool = False, show_exports: bool = False,
               show_resources: bool = False, show_debug: bool = False) -> int:
    image = read_pe(path)
    # Parse before producing output so malformed tables fail cleanly.
    imports = image.imports() if show_imports else ()
    exports = image.exports() if show_exports else None
    resources = image.resources() if show_resources else ()
    debug = image.debug_entries() if show_debug else ()
    functions = unwind_functions(image) if unwind_directory(image)[0] else ()
    tls = parse_tls(image)
    print("PE32+ AMD64 valid for the supported inspection subset")
    print(f"Image base: 0x{image.image_base:x}")
    print(f"Entry point: 0x{image.entry_point:x} (RVA 0x{image.entry_point_rva:x})")
    print(f"Image size: {image.size_of_image} bytes")
    print(f"Sections: {len(image.sections)}")
    for section in image.sections:
        print(f"  {safe_name(section.name)}: RVA 0x{section.virtual_address:x}, "
              f"virtual {section.virtual_size} bytes, file {section.raw_size} bytes, "
              f"executable {'yes' if section.executable else 'no'}")
    if tls is not None:
        print(f"TLS: {describe_tls(image)}")
    if functions:
        print(f"Unwind metadata: {summarize_unwind(functions)}")
        if show_unwind:
            for function in functions:
                print_unwind_function(function)
    if exports is not None:
        module = exports.module or "(unnamed)"
        print(f"Export module: {safe_name(module)}")
        print(f"Exports: {len(exports.symbols)}")
        for symbol in exports.symbols[:64]:
            name = symbol.name if symbol.name is not None else "(no name)"
            target = (f"forwarder {safe_name(symbol.forwarder)}"
                      if symbol.forwarder is not None
                      else f"RVA 0x{symbol.rva:x}")
            print(f"  {safe_name(name)} (ordinal {symbol.ordinal}, {target})")
        if len(exports.symbols) > 64:
            print(f"  ... {len(exports.symbols) - 64} more")
    if show_resources:
        print(f"Resources: {len(resources)}")
        for entry in resources[:64]:
            def label(value):
                return str(value) if isinstance(value, int) else safe_name(repr(value))
            print(f"  type {label(entry.type)}, name {label(entry.name)}, "
                  f"language {entry.language}: RVA 0x{entry.rva:x}, "
                  f"{entry.size} bytes, codepage {entry.codepage}")
        if len(resources) > 64:
            print(f"  ... {len(resources)-64} more")
    if show_debug:
        print(f"Debug directory entries: {len(debug)}")
        for entry in debug[:64]:
            location = f"RVA 0x{entry.rva:x}" if entry.rva else "unmapped"
            if not entry.size:
                location = "empty"
            print(f"  type {entry.type}, version {entry.major_version}.{entry.minor_version}, "
                  f"timestamp 0x{entry.timestamp:08x}: {entry.size} bytes, "
                  f"{location}, file offset 0x{entry.file_offset:x}")
        if len(debug) > 64:
            print(f"  ... {len(debug)-64} more")
    if show_imports:
        print(f"Import modules: {len(imports)}")
        for module in imports:
            print(f"  {safe_name(module.name)}:")
            for symbol in module.symbols:
                name = symbol.name if symbol.name is not None else f"ordinal {symbol.ordinal}"
                print(f"    {safe_name(name)} (IAT RVA 0x{symbol.iat_rva:x})")
    print("Inspection does not imply that the executable can run.")
    return 0


def safe_name(name: str) -> str:
    """Escape file-controlled text before writing it to a terminal."""
    return name.encode("unicode_escape").decode("ascii")


def check_pe(path: Path, load_base: int | None = None, *,
             return_from_entry: bool = False, experimental_kernelx: bool = False,
             ignore_exception_directory: bool = False,
             win32_tls: bool = False, win32_threads: bool = False,
             win32_sync: bool = False, gpu: bool = False,
             vfs_dir: Path | None = None, win32_memory: bool = False,
             win32_clock: bool = False, audio: bool = False,
             input_device: bool = False, win32_environment: bool = False,
             win32_module: bool = False) -> int:
    services = resolve_services(experimental_kernelx, win32_tls, win32_threads,
                                win32_sync, gpu, vfs_dir is not None, win32_memory,
                                win32_clock, audio, input_device, win32_environment, win32_module)
    image = read_pe(path)
    report = preflight(image, services, load_base=load_base,
                       return_from_entry=return_from_entry,
                       ignore_exception_directory=ignore_exception_directory)
    if report.issues:
        print(f"Known loader issues: {len(report.issues)}")
        for issue in report.issues:
            print(f"  [{issue.code}] {safe_name(issue.message)}")
    else:
        print("No known loader issues found by the partial check.")
    if ignore_exception_directory:
        print("Warning: exception metadata is not validated; guest exception handling is unsupported.")
    elif unwind_directory(image)[0]:
        print(f"Unwind metadata validated: {describe_unwind(image)}")
    print("This check does not verify instruction coverage or Xbox compatibility.")
    return 1 if report.issues else 0



def expand_win32(args) -> None:
    """Let --win32-all turn on every synthetic Windows service set."""
    if getattr(args, "win32_all", False):
        args.win32_tls = True
        args.win32_threads = True
        args.win32_sync = True
        args.win32_memory = True
        args.win32_clock = True
        args.win32_environment = True
        args.win32_module = True


def validate_run_limit(max_steps: int, trace: bool) -> None:
    """Reject CLI execution quotas before reading or mapping a guest file."""
    if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps <= 0:
        raise ValueError("instruction limit must be a positive integer")
    if max_steps > MAX_CLI_STEPS:
        raise ValueError(f"instruction limit exceeds {MAX_CLI_STEPS}")
    if not isinstance(trace, bool):
        raise ValueError("trace must be a boolean")
    if trace and max_steps > MAX_TRACE_STEPS:
        raise ValueError(f"trace limit exceeds {MAX_TRACE_STEPS}")


def resolve_services(experimental_kernelx: bool, win32_tls: bool,
                     win32_threads: bool = False,
                     win32_sync: bool = False, gpu: bool = False,
                     files: bool = False, win32_memory: bool = False,
                     win32_clock: bool = False, audio: bool = False,
                     input_device: bool = False, win32_environment: bool = False,
                     win32_module: bool = False):
    """Merge the explicitly requested synthetic service sets."""
    services = {}
    if experimental_kernelx:
        services.update(kernelx_services())
    if win32_tls:
        services.update(win32_tls_services())
        services.update(win32_fls_services())
    if win32_threads:
        services.update(thread_services())
        services.update(toolhelp_services(include_module=win32_module))
    if win32_threads and win32_memory:
        services.update(thread_description_services())
    if win32_sync:
        services.update(sync_service_placeholders())
    if gpu:
        services.update(gpu_service_placeholders())
    if files:
        services.update(file_service_placeholders())
    if win32_memory:
        services.update(memory_service_placeholders())
    if win32_clock:
        services.update(clock_service_placeholders())
    if audio:
        services.update(audio_service_placeholders())
    if input_device:
        services.update(input_service_placeholders())
    if win32_environment:
        services.update(environment_service_placeholders())
    if win32_module:
        services.update(module_service_placeholders())
    return services or None


def run_pe(path: Path, max_steps: int, load_base: int | None = None,
           trace: bool = False, *, return_from_entry: bool = False,
           experimental_kernelx: bool = False,
           ignore_exception_directory: bool = False,
           command_line: str | None = None, win32_tls: bool = False,
           win32_threads: bool = False, win32_sync: bool = False,
           gpu: bool = False, vfs_dir: Path | None = None,
           win32_memory: bool = False, win32_clock: bool = False,
           audio: bool = False, framebuffer: Path | None = None,
           audio_wav: Path | None = None, input_device: bool = False,
           input_script: Path | None = None, jit: bool = False,
           jit_stats: bool = False, backend: str = "interpreter",
           win32_environment: bool = False, environment=None,
           win32_module: bool = False) -> int:
    validate_run_limit(max_steps, trace)
    if framebuffer is not None and not gpu:
        raise ValueError("--framebuffer requires --gpu")
    if audio_wav is not None and not audio:
        raise ValueError("--audio-wav requires --audio")
    if input_script is not None and not input_device:
        raise ValueError("--input-script requires --input")
    input_events = (parse_script(input_script.read_text(encoding="utf-8"))
                    if input_script is not None else None)
    files = load_directory(vfs_dir) if vfs_dir is not None else None
    services = resolve_services(experimental_kernelx, False, win32_threads,
                                win32_sync, gpu, files is not None, win32_memory,
                                win32_clock, audio, input_device, win32_environment, win32_module)
    image = read_pe(path)
    cpu = create_pe_cpu(image, services, load_base=load_base,
                        return_from_entry=return_from_entry,
                        ignore_exception_directory=ignore_exception_directory,
                        command_line=command_line, win32_tls=win32_tls,
                        win32_threads=win32_threads,
                        win32_sync=win32_sync, gpu=gpu, files=files,
                        win32_memory=win32_memory, win32_clock=win32_clock,
                        win32_environment=win32_environment, environment=environment,
                        win32_module=win32_module,
                        audio=audio, input_device=input_device,
                        input_script=input_events, jit=jit,
                        backend=backend)
    if ignore_exception_directory:
        print("Warning: exception metadata is not validated; guest exception "
              "handling is unsupported.", file=sys.stderr)
    elif unwind_directory(image)[0]:
        print(f"Note: unwind metadata validated ({describe_unwind(image)}); "
              "exception delivery is unsupported.", file=sys.stderr)
    try:
        steps = (run_with_trace(cpu, max_steps, sys.stderr) if trace
                 else cpu.run(max_steps=max_steps))
    except (CPUError, MemoryFault) as exc:
        base = load_base if load_base is not None else image.image_base
        print(f"Fault: {exc}", file=sys.stderr)
        if (isinstance(exc, MemoryFault) and exc.address is not None
                and STACK_BASE - 0x1000 <= exc.address < STACK_BASE):
            print("Hint: the guest stack is exhausted (stack overflow).",
                  file=sys.stderr)
        print_fault_backtrace(image, base, cpu)
        return 1
    print("Test PE executed until HLT")
    print(f"Instructions: {steps}")
    print(f"RAX: {cpu.regs['rax']}")
    if framebuffer is not None:
        write_framebuffer(cpu, framebuffer)
    if audio_wav is not None:
        write_audio(cpu, audio_wav)
    if jit_stats:
        runner = getattr(cpu, "native_runner", None) or getattr(cpu, "jit_runner", None)
        if runner is not None:
            print(runner.summary())
    return 0


def write_audio(cpu, path: Path) -> None:
    """Write the captured synthetic audio to a 16-bit PCM WAV file."""
    device = getattr(cpu, "audio", None)
    if device is None:
        raise ValueError("--audio-wav requires --audio")
    device.sync()
    pcm = device.capture_pcm()
    path.write_bytes(encode_wav(pcm, SAMPLE_RATE, CHANNELS))
    print(f"Audio: {path} ({len(pcm) // BYTES_PER_FRAME} frames at {SAMPLE_RATE} Hz)")


def write_framebuffer(cpu, path: Path) -> None:
    """Write the synthetic framebuffer to a PNG file after a successful run."""
    device = getattr(cpu, "gpu", None)
    if device is None:
        raise ValueError("--framebuffer requires --gpu")
    path.write_bytes(encode_png(FRAMEBUFFER_WIDTH, FRAMEBUFFER_HEIGHT,
                                device.present()))
    print(f"Framebuffer: {path} ({FRAMEBUFFER_WIDTH}x{FRAMEBUFFER_HEIGHT} RGBA)")


def print_fault_backtrace(image, load_base: int, cpu) -> None:
    """Print a call stack built from the image's unwind metadata, if any."""
    if not unwind_directory(image)[0]:
        return
    try:
        functions = unwind_functions(image)
    except PEFormatError:
        return
    if not functions:
        return

    def read_qword(address):
        try:
            return int.from_bytes(cpu.memory.read(address, 8), "little")
        except MemoryFault:
            return None

    frames = unwind_frames(functions, load_base=load_base,
                           image_size=image.size_of_image,
                           rip=cpu.last_instruction_address,
                           rsp=cpu.regs["rsp"], read_qword=read_qword,
                           registers=dict(cpu.regs))
    print("Call stack (unwind metadata, approximated):", file=sys.stderr)
    for index, frame in enumerate(frames):
        print(f"  #{index} 0x{frame.address:x} in {frame.range}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Experimental x86-64 foundation; does not yet run Xbox One games."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="run the included synthetic program")
    progress = commands.add_parser(
        "progress", help="estimate what remains toward a Series X emulator")
    progress.add_argument("--markdown", action="store_true",
                          help="emit the table used in docs/progress.md")
    progress.add_argument("--json", action="store_true",
                          help="emit machine-readable data")
    inspect = commands.add_parser("inspect-pe", help="inspect an AMD64 PE32+ file")
    inspect.add_argument("path", type=Path, help="path to the PE file")
    inspect.add_argument("--imports", action="store_true", help="list imported symbols")
    inspect.add_argument("--exports", action="store_true", help="list exported symbols")
    inspect.add_argument("--resources", action="store_true", help="list resource metadata, not content")
    inspect.add_argument("--debug", action="store_true", help="validate and list debug-directory metadata, not content")
    inspect.add_argument("--unwind", action="store_true",
                         help="list validated unwind records")
    check = commands.add_parser("check-pe", help="report known loader restrictions without executing")
    check.add_argument("path", type=Path, help="path to the PE file")
    check.add_argument("--load-base", type=lambda value: int(value, 0),
                       help="experimental PE load address (decimal or 0x-prefixed hex)")
    check.add_argument("--return-from-entry", action="store_true", help="check synthetic entry return setup")
    check.add_argument("--experimental-kernelx", action="store_true", help="enable experimental GetConsoleType service")
    check.add_argument("--win32-all", action="store_true",
                       help="enable every synthetic Windows service set")
    check.add_argument("--win32-threads", action="store_true",
                       help="enable cooperative synthetic threads and CreateThread")
    check.add_argument("--win32-sync", action="store_true",
                       help="enable synthetic wait objects and critical sections")
    check.add_argument("--win32-clock", action="store_true",
                       help="enable deterministic GetTickCount/GetTickCount64/QPC/Sleep")
    check.add_argument("--win32-environment", action="store_true",
                       help="enable explicit process environment and GetCommandLineA/W")
    check.add_argument("--win32-module", action="store_true",
                       help="enable queries of the synthetic main PE module")
    check.add_argument("--win32-memory", action="store_true",
                       help="enable synthetic virtual memory, process heaps and fixed system topology")
    check.add_argument("--vfs-dir", type=Path, metavar="DIR",
                       help="expose the regular files in DIR to the guest as read-only files")
    check.add_argument("--gpu", action="store_true",
                       help="map synthetic video memory and enable the device API")
    check.add_argument("--audio", action="store_true",
                       help="enable the synthetic audio device with voices and a mixer")
    check.add_argument("--input", action="store_true",
                       help="enable the synthetic controller device")
    check.add_argument("--win32-tls", action="store_true",
                       help="enable synthetic TLS and implicit-fiber FLS slot services")
    check.add_argument("--ignore-exception-directory", action="store_true", help="ignore exception metadata for controlled tests")
    run = commands.add_parser("run-pe", help="run a self-contained test PE")
    run.add_argument("path", type=Path, help="path to the PE file")
    run.add_argument("--max-steps", type=int,
                     help=f"instruction limit (default {DEFAULT_MAX_STEPS}; "
                          f"with --trace, default {MAX_TRACE_STEPS}; maximum {MAX_CLI_STEPS})")
    run.add_argument("--load-base", type=lambda value: int(value, 0),
                     help="experimental PE load address (decimal or 0x-prefixed hex)")
    run.add_argument("--trace", action="store_true", help="print pre-step register state to stderr")
    run.add_argument("--return-from-entry", action="store_true", help="stop when entry point returns to a synthetic caller")
    run.add_argument("--experimental-kernelx", action="store_true", help="enable experimental GetConsoleType service")
    run.add_argument("--win32-all", action="store_true",
                       help="enable every synthetic Windows service set")
    run.add_argument("--win32-threads", action="store_true",
                     help="enable cooperative synthetic threads and CreateThread")
    run.add_argument("--win32-sync", action="store_true",
                     help="enable synthetic wait objects and critical sections")
    run.add_argument("--win32-clock", action="store_true",
                       help="enable deterministic GetTickCount/GetTickCount64/QPC/Sleep")
    run.add_argument("--win32-environment", action="store_true",
                       help="enable explicit process environment and GetCommandLineA/W")
    run.add_argument("--win32-module", action="store_true",
                       help="enable queries of the synthetic main PE module")
    run.add_argument("--win32-memory", action="store_true",
                       help="enable synthetic virtual memory, process heaps and fixed system topology")
    run.add_argument("--vfs-dir", type=Path, metavar="DIR",
                       help="expose the regular files in DIR to the guest as read-only files")
    run.add_argument("--gpu", action="store_true",
                     help="map synthetic video memory and enable the device API")
    run.add_argument("--win32-tls", action="store_true",
                     help="enable synthetic TLS and implicit-fiber FLS slot services")
    run.add_argument("--framebuffer", type=Path, metavar="PNG",
                     help="write the 64x64 synthetic framebuffer to a PNG after the run (needs --gpu)")
    run.add_argument("--input", action="store_true",
                     help="enable the synthetic controller device")
    run.add_argument("--input-script", type=Path, metavar="FILE",
                     help="apply a 'tick controller key=value' timeline (needs --input)")
    run.add_argument("--audio", action="store_true",
                     help="enable the synthetic audio device with voices and a mixer")
    run.add_argument("--jit", action="store_true",
                     help="run supported integer blocks through the block recompiler")
    run.add_argument("--backend",
                     choices=("interpreter", "jit", "native", "block"),
                     default="interpreter",
                     help="execution engine: interpreter, Python recompiler, "
                          "the native core, or the block engine")
    run.add_argument("--jit-stats", action="store_true",
                     help="report how many instructions ran compiled")
    run.add_argument("--audio-wav", type=Path, metavar="WAV",
                     help="write the captured synthetic audio to a WAV after the run (needs --audio)")
    run.add_argument("--ignore-exception-directory", action="store_true", help="ignore exception metadata for controlled tests")
    run.add_argument("--command-line", metavar="TEXT", default=None,
                     help="synthetic command line exposed through PEB.ProcessParameters")
    run.add_argument("--env", action="append", default=[], metavar="NAME=VALUE",
                     help="explicit guest environment entry; never inherited from host")
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            return run_demo()
        if args.command == "progress":
            flags = ["--markdown"] if args.markdown else (["--json"] if args.json else [])
            return progress_main(flags)
        if args.command in ("run-pe", "check-pe"):
            expand_win32(args)
        if args.command == "run-pe":
            max_steps = args.max_steps
            if max_steps is None:
                max_steps = MAX_TRACE_STEPS if args.trace else DEFAULT_MAX_STEPS
            supplied = {}
            names = set()
            for entry in args.env:
                name, separator, value = entry.partition("=")
                if not separator or name.casefold() in names:
                    raise ValueError("--env requires unique NAME=VALUE entries")
                names.add(name.casefold())
                supplied[name] = value
            supplied = explicit_environment(supplied)
            return run_pe(args.path, max_steps, args.load_base, args.trace,
                          return_from_entry=args.return_from_entry,
                          experimental_kernelx=args.experimental_kernelx,
                          ignore_exception_directory=args.ignore_exception_directory,
                          command_line=args.command_line, environment=supplied,
                          win32_tls=args.win32_tls,
                          win32_threads=args.win32_threads,
                          win32_sync=args.win32_sync,
                          gpu=args.gpu,
                          vfs_dir=args.vfs_dir,
                          win32_memory=args.win32_memory,
                          win32_clock=args.win32_clock,
                          win32_environment=args.win32_environment,
                          win32_module=args.win32_module,
                          audio=args.audio,
                          framebuffer=args.framebuffer,
                          audio_wav=args.audio_wav,
                          input_device=args.input,
                          input_script=args.input_script,
                          jit=getattr(args, "jit", False),
                          jit_stats=getattr(args, "jit_stats", False),
                          backend=getattr(args, "backend", "interpreter"))
        if args.command == "check-pe":
            return check_pe(args.path, args.load_base, return_from_entry=args.return_from_entry,
                            experimental_kernelx=args.experimental_kernelx,
                            ignore_exception_directory=args.ignore_exception_directory,
                            win32_tls=args.win32_tls,
                            win32_threads=args.win32_threads,
                            win32_sync=args.win32_sync,
                            gpu=args.gpu,
                            vfs_dir=args.vfs_dir,
                            win32_memory=args.win32_memory,
                          win32_clock=args.win32_clock,
                          win32_environment=args.win32_environment,
                          win32_module=args.win32_module,
                          audio=args.audio,
                          input_device=args.input)
        return inspect_pe(args.path, args.imports, args.unwind, args.exports, args.resources, args.debug)
    except (OSError, ValueError, PEFormatError, CPUError, MemoryFault) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
