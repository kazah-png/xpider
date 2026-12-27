"""Checked SSE4.1/AVX2 memory-only aligned vector loads."""
import platform
import random
import shutil
import struct
import sys
import unittest

from tests import test_ssse3_horizontal
from tests.test_sse_compare import CODE, DATA, OUTPUT, HIGH, cpu_for, select
from xpider_emu import codegen
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault
from xpider_emu.native import load_library


def backends():
    yield "interpreter"
    yield "jit"
    if load_library() is not None:
        yield "native"
    if codegen.available():
        yield "block"


def vectors(width):
    yield bytes(width)
    yield bytes([255])*width
    yield bytes(range(width))
    rng = random.Random(0x2a38+width)
    for _ in range(2048):
        yield rng.randbytes(width)


def prefix(vex, width, w=0, rex=0x44):
    if not vex:
        return bytes((0x66, rex, 0x0F, 0x38, 0x2A))
    map_byte = 0x02 | (0 if rex & 4 else 0x80) | (0 if rex & 2 else 0x40) | (0 if rex & 1 else 0x20)
    return bytes((0xC4, map_byte, 0x79 | (4 if width == 32 else 0) | w, 0x2A))


def batch_program(batch, vex, width):
    code = bytearray()
    for i in range(len(batch)):
        code += prefix(vex, width, 0x80 if vex and i%2 else 0)
        code += b"\x88"+struct.pack("<i", i*width)
        code += bytes.fromhex("c57c118a" if width == 32 else "440f118a")
        code += struct.pack("<i", i*width)
    return code+b"\xf4"


class NonTemporalLoadTests(unittest.TestCase):
    def check_batches(self, backend, vex, width):
        data = list(vectors(width))
        for start in range(0, len(data), 64):
            batch = data[start:start+64]
            payload = b"".join(batch)
            cpu = cpu_for(batch_program(batch, vex, width), payload)
            flags = dict(cpu.flags)
            select(cpu, backend)
            try:
                steps = len(batch)*2+1
                self.assertEqual(cpu.run(1000), steps)
                self.assertEqual(cpu.memory.read(OUTPUT, len(payload)), payload)
                self.assertEqual(cpu.memory.read(DATA, len(payload)), payload)
                self.assertEqual(cpu.flags, flags)
                upper = (int.from_bytes(batch[-1][16:], "little") if width == 32
                         else 0 if vex else HIGH)
                self.assertEqual(cpu.ymm_high[9], upper)
                if backend == "jit":
                    self.assertEqual(cpu.jit_runner.fallbacks, 0)
                elif backend == "native":
                    self.assertEqual(cpu.native_runner.fallbacks, 0)
                elif backend == "block" and not vex:
                    self.assertEqual(cpu.native_runner.executed, steps-1)
                    self.assertEqual(cpu.native_runner.fallbacks, 1)
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()

    def test_interpreter_and_python_jit(self):
        for backend in ("interpreter", "jit"):
            for vex, width in ((False,16),(True,16),(True,32)):
                self.check_batches(backend, vex, width)

    @unittest.skipIf(load_library() is None, "native core not built")
    def test_direct_native(self):
        for vex, width in ((False,16),(True,16),(True,32)):
            self.check_batches("native", vex, width)

    @unittest.skipUnless(codegen.available(), "native block emitter unavailable")
    def test_emitted_legacy_and_vex_fallback(self):
        for vex, width in ((False,16),(True,16),(True,32)):
            self.check_batches("block", vex, width)

    def test_exact_rip_and_scaled_index_with_span_alignment_and_permissions(self):
        for vex, width in ((False,16),(True,16),(True,32)):
            source = bytes(range(width))
            for w in (0,0x80) if vex else (0,):
                rip = prefix(vex,width,w)+b"\x0d"
                # DATA+32, including high-half alignment for the wide form.
                rip += struct.pack("<i",DATA+32-(CODE+len(rip)+4))
                # [rax + r8*4 + 0x10], r8=4 -> DATA+32.
                sib = prefix(vex,width,w,rex=0x46)+b"\x4c\x80\x10"
                for instr in (rip, sib):
                    for mode in ("exact","short","executeonly","unaligned","split"):
                        for backend in backends():
                            cpu = cpu_for(instr+b"\xf4", b"", 1)
                            cpu.memory.unmap(DATA,1)
                            base = DATA+32
                            if mode == "split":
                                cpu.memory.map(base,width//2,"r",source[:width//2])
                                cpu.memory.map(base+width//2,width//2,"r",source[width//2:])
                            elif mode == "unaligned":
                                # Provide the entire span but shift its effective address.
                                cpu.memory.map(base-1,width+1,"r",b"!"+source)
                                if instr == rip:
                                    offset = struct.unpack("<i",instr[-4:])[0]
                                    code = instr[:-4]+struct.pack("<i",offset-1)+b"\xf4"
                                    cpu.memory.unmap(CODE,0x4000)
                                    cpu.memory.map(CODE,0x4000,"rx",code)
                                else:
                                    cpu.regs["rax"] = DATA-1
                            else:
                                size = width-1 if mode == "short" else width
                                cpu.memory.map(base,size,"x" if mode == "executeonly" else "r",source[:size])
                            cpu.regs["r8"] = 4
                            cpu.xmm["xmm9"] = HIGH
                            flags = dict(cpu.flags)
                            select(cpu,backend)
                            try:
                                if mode == "exact":
                                    self.assertEqual(cpu.run(10),2)
                                    self.assertEqual(cpu.xmm["xmm9"],int.from_bytes(source[:16],"little"))
                                    self.assertEqual(cpu.ymm_high[9],
                                                     int.from_bytes(source[16:],"little") if width==32 else 0 if vex else HIGH)
                                else:
                                    with self.assertRaises(MemoryFault):
                                        cpu.run(10)
                                    self.assertEqual(cpu.xmm["xmm9"],HIGH)
                                    self.assertEqual(cpu.ymm_high[9],HIGH)
                                self.assertEqual(cpu.flags,flags)
                            finally:
                                if cpu.native_runner is not None:
                                    cpu.native_runner.close()

    def test_reserved_prefix_register_and_vvvv_reject_before_data_read(self):
        instructions = [bytes.fromhex(s) for s in (
            "66440f382ac8", "440f382a08", "f2440f382a08", "f3440f382a08",
            "c462792ac8", "c4627d2ac8", "c462712a08", "c462752a08",
            "c462782a08", "c4627a2a08", "c4627b2a08")]
        for instr in instructions:
            for backend in backends():
                cpu = cpu_for(instr+b"\xf4")
                cpu.regs["rax"] = 0xDEADBEEF
                cpu.xmm["xmm9"] = HIGH
                flags = dict(cpu.flags)
                select(cpu,backend)
                try:
                    with self.assertRaises(UnsupportedInstruction):
                        cpu.run(10)
                    self.assertEqual(cpu.xmm["xmm9"],HIGH)
                    self.assertEqual(cpu.ymm_high[9],HIGH)
                    self.assertEqual(cpu.flags,flags)
                finally:
                    if cpu.native_runner is not None:
                        cpu.native_runner.close()

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64", "amd64") and
                         shutil.which("gcc"), "GNU x86-64 oracle unavailable")
    def test_host_aligned_loads(self):
        for mnemonic, feature, width in (("movntdqa","sse4.1",16),
                                         ("vmovntdqa","avx",16),
                                         ("vmovntdqa","avx2",32)):
            asm = [".text", ".globl products", "products:", "sub $64,%rsp",
                   "lea 31(%rsp),%rax", "and $-32,%rax"]
            data = bytearray()
            for source in vectors(width):
                at = len(data)
                data += source
                vector = "ymm" if width == 32 else "xmm"
                move = "vmovups" if width == 32 else "movups"
                asm.extend((f"{move} {at}(%rdi), %{vector}15",
                            f"{move} %{vector}15, (%rax)",
                            f"{mnemonic} (%rax), %{vector}9",
                            f"{move} %{vector}9, {at}(%rsi)"))
            if width == 32:
                asm.append("vzeroupper")
            asm.extend(("add $64,%rsp", "ret", '.section .note.GNU-stack,"",@progbits'))
            test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(
                self, asm, data, data, feature)
