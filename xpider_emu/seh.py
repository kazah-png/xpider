"""Structured exception dispatch for guest faults.

When the guest faults, the runtime offers the error to the exception handlers
declared in the image's UNWIND_INFO records. Each handler is called with
(ExceptionRecord, EstablisherFrame, Context, DispatcherContext); a handler
returning 1 resumes from the CONTEXT it may have edited, anything else keeps
the search going. Nested exceptions, unwinding side effects and the dispatcher
context are not modelled, and the runtime never delivers exceptions raised by
the OS or by other threads.
"""

from .context import (write_context, write_exception_record, restore_context)
from .cpu import (BreakpointTrap, CPUError, DivideError, InvalidOpcodeTrap,
                  SoftwareInterruptTrap, MASK64)
from .memory import MemoryFault
from .unwind import unwind_frames


SEH_BASE = 0x7FFC80000000
SEH_SIZE = 0x1000
SEH_RECORD_OFFSET = 0x000
SEH_CONTEXT_OFFSET = 0x100
SEH_DISPATCHER_OFFSET = 0x600
SEH_RESULT_OFFSET = 0x700
SEH_STUB_OFFSET = 0x800
MAX_HANDLER_STEPS = 200_000

EXCEPTION_CODES = {
    InvalidOpcodeTrap: 0xC000001D,   # STATUS_ILLEGAL_INSTRUCTION
    BreakpointTrap: 0x80000003,      # STATUS_BREAKPOINT
    DivideError: 0xC0000094,         # STATUS_INTEGER_DIVIDE_BY_ZERO
    MemoryFault: 0xC0000005,         # STATUS_ACCESS_VIOLATION
}


def fault_code(error: BaseException) -> int:
    """Map a runtime error to the status code a handler would receive."""
    for kind, code in EXCEPTION_CODES.items():
        if isinstance(error, kind):
            return code
    if isinstance(error, SoftwareInterruptTrap):
        return 0xE0000000 | (error.vector & 0xFF)
    return 0xE0000001


def build_handler_stub(stub: int, record: int, frame: int, context: int,
                       dispatcher: int, handler: int, result: int) -> bytes:
    """Return a stub that calls one exception handler and records its result."""
    code = bytearray(b"\x48\x83\xec\x28")             # sub rsp, 0x28
    for prefix, value in ((b"\x48\xb9", record),      # mov rcx, record
                          (b"\x48\xba", frame),       # mov rdx, frame
                          (b"\x49\xb8", context),     # mov r8, context
                          (b"\x49\xb9", dispatcher)):  # mov r9, dispatcher
        code += prefix + value.to_bytes(8, "little")
    code += b"\x48\xb8" + handler.to_bytes(8, "little")   # mov rax, handler
    code += b"\xff\xd0"                                    # call rax
    code += b"\x48\x89\x05"                                # mov [rip+disp], rax
    code += (result - (stub + len(code) + 4)).to_bytes(4, "little", signed=True)
    code += b"\x48\x83\xc4\x28"                            # add rsp, 0x28
    code += b"\xf4"                                        # hlt
    return bytes(code)


def _safe_qword(cpu, address: int):
    try:
        return int.from_bytes(cpu.memory.read(address, 8), "little")
    except MemoryFault:
        return None


def dispatch_fault(image, load_base: int, cpu, functions, error: BaseException) -> bool:
    """Offer a guest fault to the image's exception handlers.

    Returns True when a handler resumed execution from its CONTEXT.
    """
    if not functions:
        return False
    frames = unwind_frames(
        functions, load_base=load_base, image_size=image.size_of_image,
        rip=cpu.last_instruction_address, rsp=cpu.regs["rsp"],
        read_qword=lambda address: _safe_qword(cpu, address),
        registers=dict(cpu.regs))
    handlers = [frame for frame in frames
                if frame.function is not None and frame.function.info is not None
                and frame.function.info.has_handler]
    if not handlers:
        return False

    memory = cpu.memory
    record = SEH_BASE + SEH_RECORD_OFFSET
    context = SEH_BASE + SEH_CONTEXT_OFFSET
    write_exception_record(memory, record, fault_code(error),
                           cpu.last_instruction_address)
    write_context(memory, context, cpu)
    memory.write(SEH_BASE + SEH_DISPATCHER_OFFSET, bytes(0x100))
    result_slot = SEH_BASE + SEH_RESULT_OFFSET
    stub_address = SEH_BASE + SEH_STUB_OFFSET

    saved = dict(cpu.regs)
    saved_rip = cpu.rip
    saved_halted = cpu.halted

    def give_up() -> bool:
        cpu.regs.update(saved)
        cpu.rip = saved_rip
        cpu.halted = saved_halted
        cpu.latch_fault(error)
        return False

    for frame in handlers:
        info = frame.function.info
        frame_stack = frame.stack_pointer or saved["rsp"]
        stub = build_handler_stub(stub_address, record, frame_stack, context,
                                  SEH_BASE + SEH_DISPATCHER_OFFSET,
                                  load_base + info.handler_address, result_slot)
        memory.write(stub_address, stub)
        memory.write(result_slot, bytes(8))
        cpu.regs.update(saved)
        cpu.regs["rsp"] = (frame_stack - 0x100) & MASK64
        cpu.halted = False
        cpu.clear_fault()
        cpu.rip = stub_address
        try:
            for _ in range(MAX_HANDLER_STEPS):
                cpu.step()
                if cpu.halted:
                    break
            else:
                raise CPUError("exception handler did not return")
        except (CPUError, MemoryFault):
            return give_up()
        result = int.from_bytes(memory.read(result_slot, 8), "little")
        if result == 1:                       # ExceptionContinueExecution
            restore_context(memory, context, cpu)
            cpu.clear_fault()
            cpu.halted = False
            return True
        if result not in (0, 3):              # keep searching only for these
            return give_up()
    return give_up()
