"""Fixed virtual processor identity, independent of host instructions/time."""
import random
import unittest

from tests.test_sse_compare import CODE, DATA, OUTPUT, cpu_for, select
from tests.test_sse41_extrema import backends
from tests.test_vex_permute import close
from xpider_emu.cpu import CPU, UnsupportedInstruction
from xpider_emu.jit import _decode
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.native import NativeCore, FAULT_NONE, load_library

MASK = (1 << 64) - 1
PREFIXES = (b"\xf3", b"\x66\xf3", b"\xf3\x66")


def instruction(prefix, rex, register):
    return prefix + (bytes([rex]) if rex else b"") + bytes((0x0f, 0xc7, 0xf8 | register))


class RdpidTests(unittest.TestCase):
    def test_all_registers_and_ignored_operand_size_bits(self):
        rng = random.Random(0xf30fc7)
        for backend in backends():
            for prefix in PREFIXES:
                for rex in (0, 0x40, 0x41, 0x44, 0x47, 0x48, 0x49, 0x4f):
                    for low in range(8):
                        raw = instruction(prefix, rex, low)
                        cpu = cpu_for(raw+b"\xf4", b"table")
                        before = {name: rng.getrandbits(64)|1 for name in cpu.regs}
                        cpu.regs.update(before)
                        cpu.tsc = rng.getrandbits(64)
                        tick = cpu.tsc
                        flags = dict(cpu.flags);cpu.df=True
                        select(cpu, backend)
                        try:
                            self.assertEqual(cpu.run(2), 2)
                            index = low | (8 if rex & 1 else 0)
                            before[list(cpu.regs)[index]] = 0
                            self.assertEqual(cpu.regs, before, (prefix, rex, low, backend))
                            self.assertEqual(cpu.flags, flags)
                            self.assertTrue(cpu.df)
                            self.assertEqual(cpu.tsc, (tick+2)&MASK)
                            self.assertEqual(cpu.memory.read(DATA,5), b"table")
                            self.assertEqual(cpu.memory.read(OUTPUT,8), bytes(8))
                            if backend == "jit":
                                self.assertEqual(cpu.jit_runner.fallbacks, 0)
                            if backend == "native":
                                self.assertEqual(cpu.native_runner.fallbacks, 0)
                        finally:
                            close(cpu)

    def test_rdtscp_and_rdpid_agree_but_rdpid_preserves_timestamp_registers(self):
        code=bytes.fromhex("0f 01 f9 f3 41 0f c7 fb f4")
        for backend in backends():
            for tick in (0, 0xffffffff, MASK-1, MASK):
                cpu=cpu_for(code);cpu.tsc=tick;cpu.regs["r11"]=MASK
                flags=dict(cpu.flags);select(cpu,backend)
                try:
                    self.assertEqual(cpu.run(3),3)
                    sample=(tick+1)&MASK
                    self.assertEqual((cpu.regs["rax"],cpu.regs["rdx"]),
                                     (sample&0xffffffff,sample>>32))
                    self.assertEqual((cpu.regs["rcx"],cpu.regs["r11"]),(0,0))
                    self.assertEqual(cpu.flags,flags)
                    self.assertEqual(cpu.tsc,(tick+3)&MASK)
                finally:close(cpu)

    def test_memory_siblings_and_lock_fail_without_changes(self):
        rejected=(b"\xf3\x0f\xc7\x38", b"\xf3\x0f\xc7\x7c\x24\x01",
                  b"\xf3\x0f\xc7\xf0", b"\xf0\xf3\x0f\xc7\xff",
                  b"\xf3\xf2\x0f\xc7\xf8", b"\x0f\xc7\xff")
        for backend in backends():
            for raw in rejected:
                cpu=cpu_for(raw+b"\xf4",b"data")
                before=dict(cpu.regs);flags=dict(cpu.flags);select(cpu,backend)
                try:
                    with self.assertRaises(UnsupportedInstruction):
                        cpu.run(10)
                    self.assertEqual(cpu.regs,before)
                    self.assertEqual(cpu.flags,flags)
                    self.assertEqual(cpu.memory.read(DATA,4),b"data")
                finally:close(cpu)

    def test_decoder_uses_exact_register_form_and_complete_encoding(self):
        for prefix in PREFIXES:
            raw=instruction(prefix,0x4f,7)
            decoded=_decode(raw,CODE)
            self.assertEqual(decoded[0],len(raw))
            self.assertFalse(decoded[2])
            for i in range(len(raw)):
                self.assertIsNone(_decode(raw[:i],CODE))
            for modrm in range(248):
                self.assertIsNone(_decode(raw[:-1]+bytes([modrm]),CODE))
            m=Memory();m.map(CODE,len(raw),"rx",raw)
            cpu=CPU(m,rip=CODE);cpu.regs["r15"]=MASK
            cpu.step()
            self.assertEqual(cpu.rip,CODE+len(raw))
            self.assertEqual(cpu.regs["r15"],0)
            m=Memory();m.map(CODE,len(raw)-1,"rx",raw[:-1])
            cpu=CPU(m,rip=CODE);cpu.regs["r15"]=MASK
            with self.assertRaises(MemoryFault):cpu.step()
            self.assertEqual(cpu.regs["r15"],MASK)

    @unittest.skipIf(load_library() is None,"native core not built")
    def test_native_register_form_needs_no_memory_or_host_feature(self):
        for prefix in PREFIXES:
            raw=instruction(prefix,0x49,7)+b"\xf4"
            core=NativeCore(load_library())
            try:
                self.assertTrue(core.map_span(CODE,CODE+len(raw),bytearray(raw),"rx"))
                core.set_rip(CODE);core.set_reg(15,MASK)
                core.set_reg(0,MASK);core.set_reg(2,MASK)
                core.run(2)
                self.assertEqual(core.fault(),FAULT_NONE)
                self.assertEqual(core.get_reg(15),0)
                self.assertEqual(core.get_reg(0),MASK)
                self.assertEqual(core.get_reg(2),MASK)
            finally:core.close()
