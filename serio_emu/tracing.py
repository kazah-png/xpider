"""Bounded, opt-in execution tracing for the experimental interpreter."""

from typing import TextIO

from .cpu import CPU, StepLimitExceeded


def run_with_trace(cpu: CPU, max_steps: int, output: TextIO) -> int:
    """Run at most max_steps and print register state before each attempted step.

    A host-service dispatch is one step, just as in CPU.run(). Trace logging
    never reads guest memory, so it cannot introduce an execute-permission or
    unmapped-memory fault before the instruction itself is attempted.
    """
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")
    steps = 0
    while not cpu.halted and steps < max_steps:
        print(f"trace step={steps + 1} rip={cpu.rip:#x} "
              f"rax={cpu.regs['rax']:#x} rsp={cpu.regs['rsp']:#x}", file=output)
        cpu.step()
        steps += 1
    if not cpu.halted:
        raise StepLimitExceeded(f"execution exceeded {max_steps} instructions")
    return steps
