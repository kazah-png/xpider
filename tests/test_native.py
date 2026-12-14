import struct
import unittest

from xpider_emu.cpu import CPU
from xpider_emu.memory import Memory
from xpider_emu.native import DLL_PATH, load_core


@unittest.skipUnless(DLL_PATH.is_file(), "run scripts/build_native.py first")
class NativeCoreTests(unittest.TestCase):
    def compare(self, code, steps=10_000):
        memory = Memory()
        memory.map(0x1000, 0x100, "rwx", code)
        cpu = CPU(memory, rip=0x1000)
        plain = cpu.run(steps)
        buffer = bytearray(0x100)
        buffer[:len(code)] = code
        core = load_core(buffer)
        ran = core.run(steps)
        self.assertEqual(ran, plain)
        self.assertEqual(core.get_reg(1), cpu.regs["rcx"])
        self.assertEqual(core.get_reg(0), cpu.regs["rax"])
        self.assertEqual(core.flags(), cpu.flags)
        self.assertEqual(core.get_tsc(), cpu.tsc)
        self.assertEqual(core.halted(), cpu.halted)
        return cpu

    def test_counting_loop_matches_the_interpreter(self):
        code = (bytes([0xB9]) + (500).to_bytes(4, "little")
                + bytes([0xFF, 0xC9, 0x75, 0xFC, 0xF4]))
        cpu = self.compare(code)
        self.assertEqual(cpu.regs["rcx"], 0)
