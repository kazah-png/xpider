"""Bounded, opt-in execution tracing for the experimental interpreter."""

from typing import TextIO

from .cpu import CPU, StepLimitExceeded


MAX_TRACE_STEPS = 10_000


def run_with_trace(cpu: CPU, max_steps: int, output: TextIO) -> int:
    """Run at most max_steps and print register state before each attempted step.

    A host-service dispatch is one step, just as in CPU.run(). Trace logging
    never reads guest memory, so it cannot introduce an execute-permission or
    unmapped-memory fault before the instruction itself is attempted.
    """
    if (not isinstance(max_steps, int) or isinstance(max_steps, bool)
            or max_steps <= 0):
        raise ValueError("max_steps must be positive")
    if max_steps > MAX_TRACE_STEPS:
        raise ValueError(f"max_steps exceeds trace limit of {MAX_TRACE_STEPS}")
    # Let CPU.step raise its standardized chained CPUFaulted error before
    # emitting another line for a state that cannot execute.
    if cpu.faulted:
        cpu.step()
    steps = 0
    while not cpu.halted and steps < max_steps:
        print(f"trace step={steps + 1} rip={cpu.rip:#x} "
              f"rax={cpu.regs['rax']:#x} rsp={cpu.regs['rsp']:#x}", file=output)
        cpu.step()
        steps += 1
    if not cpu.halted:
        raise StepLimitExceeded(f"execution exceeded {max_steps} instructions")
    return steps
