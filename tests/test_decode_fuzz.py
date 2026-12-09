"""Deterministic decoder robustness checks over random instruction streams.

The interpreter is not a sandbox: these tests only assert that arbitrary byte
streams terminate in a modeled CPU or memory error instead of leaking an
unexpected Python exception. They are not a security boundary.
"""

import random
import unittest

from xpider_emu.cpu import CPU, CPUError
from xpider_emu.memory import Memory, MemoryFault


class DecoderRobustnessTests(unittest.TestCase):
    def test_random_streams_only_raise_modeled_errors(self):
        rng = random.Random(20261209)
        for case in range(250):
            code = bytes(rng.getrandbits(8) for _ in range(64))
            memory = Memory()
            memory.map(0x1000, len(code), "rx", code)
            memory.map(0x2000, 0x2000, "rw")
            cpu = CPU(memory, 0x1000)
            cpu.regs.update(
                rax=rng.getrandbits(64), rbx=0x2000, rcx=rng.getrandbits(8),
                rdx=rng.getrandbits(64), rsi=0x2400, rdi=0x2800,
                rbp=0x3000, rsp=0x3F00, r8=rng.getrandbits(64),
                r9=0x2000, r10=rng.getrandbits(64), r11=0x2400,
            )
            cpu.xmm["xmm0"] = rng.getrandbits(128)
            cpu.xmm["xmm1"] = rng.getrandbits(128)
            for _ in range(60):
                try:
                    cpu.step()
                except (CPUError, MemoryFault):
                    break
                if cpu.halted:
                    break

    def test_each_opcode_with_random_operands(self):
        rng = random.Random(99)
        prefixes = (b"", b"\x66", b"\xf2", b"\xf3", b"\x48",
                    b"\x66\x48", b"\xf3\x48", b"\xf2\x48")
        for opcode in range(256):
            for _ in range(4):
                code = (rng.choice(prefixes) + bytes((opcode,))
                        + bytes(rng.getrandbits(8) for _ in range(12)))
                memory = Memory()
                memory.map(0x1000, len(code), "rx", code)
                memory.map(0x2000, 0x2000, "rw")
                cpu = CPU(memory, 0x1000)
                cpu.regs.update(
                    rax=rng.getrandbits(64), rbx=0x2000, rcx=rng.getrandbits(8),
                    rdx=rng.getrandbits(64), rsi=0x2400, rdi=0x2800,
                    rbp=0x3000, rsp=0x3F00, r8=rng.getrandbits(64),
                    r9=0x2000, r10=rng.getrandbits(64), r11=0x2400,
                )
                cpu.xmm["xmm0"] = rng.getrandbits(128)
                cpu.xmm["xmm1"] = rng.getrandbits(128)
                for _ in range(12):
                    try:
                        cpu.step()
                    except (CPUError, MemoryFault):
                        break
                    if cpu.halted:
                        break

    def test_three_byte_maps_with_random_operands(self):
        rng = random.Random(11)
        for map_byte in (0x38, 0x3A):
            for prefix in (b"\x66", b"\xf2", b""):
                for opcode in range(256):
                    for _ in range(2):
                        code = (prefix + bytes((0x0F, map_byte, opcode))
                                + bytes(rng.getrandbits(8) for _ in range(10)))
                        memory = Memory()
                        memory.map(0x1000, len(code), "rx", code)
                        memory.map(0x2000, 0x2000, "rw")
                        cpu = CPU(memory, 0x1000)
                        cpu.regs.update(
                            rax=rng.getrandbits(64), rbx=0x2000,
                            rcx=rng.getrandbits(8), rdx=rng.getrandbits(64),
                            rsi=0x2400, rdi=0x2800, rbp=0x3000, rsp=0x3F00,
                        )
                        cpu.xmm["xmm0"] = rng.getrandbits(128)
                        cpu.xmm["xmm1"] = rng.getrandbits(128)
                        for _ in range(6):
                            try:
                                cpu.step()
                            except (CPUError, MemoryFault):
                                break
                            if cpu.halted:
                                break

    def test_vex_streams_with_random_operands(self):
        rng = random.Random(31)
        for _ in range(4000):
            code = (bytes((rng.choice((0xC4, 0xC5)),))
                    + bytes(rng.getrandbits(8) for _ in range(14)))
            memory = Memory()
            memory.map(0x1000, len(code), "rx", code)
            memory.map(0x2000, 0x2000, "rw")
            cpu = CPU(memory, 0x1000)
            cpu.regs.update(rax=rng.getrandbits(64), rbx=0x2000,
                            rcx=rng.getrandbits(8), rdx=rng.getrandbits(64),
                            rsi=0x2400, rdi=0x2800, rbp=0x3000, rsp=0x3F00)
            cpu.xmm["xmm0"] = rng.getrandbits(128)
            cpu.xmm["xmm1"] = rng.getrandbits(128)
            cpu.ymm_high[0] = rng.getrandbits(128)
            cpu.ymm_high[1] = rng.getrandbits(128)
            for _ in range(4):
                try:
                    cpu.step()
                except (CPUError, MemoryFault):
                    break
                if cpu.halted:
                    break


if __name__ == "__main__":
    unittest.main()
