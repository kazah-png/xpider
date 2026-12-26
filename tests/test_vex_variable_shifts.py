"""AVX2 per-element counts differ from the uniform XMM/m128 forms."""
import itertools
import platform
import random
import shutil
import struct
import sys
import unittest

from tests.test_sse_compare import CODE, DATA, OUTPUT, HIGH, cpu_for, select
from tests.test_sse41_extrema import backends
from tests import test_ssse3_horizontal
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault


FORMS = ((0x45, 32, "right"), (0x45, 64, "right"),
         (0x46, 32, "arith"), (0x47, 32, "left"), (0x47, 64, "left"))


def encode(form, width, dest, src, count, *, mod=3, disp=b""):
    opcode, bits, _ = form
    first = (0 if dest & 8 else 0x80) | 0x40 | (0 if count & 8 else 0x20) | 2
    second = ((bits == 64) << 7) | ((~src & 15) << 3) | (4 if width == 32 else 0) | 1
    return bytes((0xC4, first, second, opcode, (mod << 6) | ((dest & 7) << 3) |
                  (count & 7))) + disp


def reference(form, width, a, b):
    _, bits, kind = form
    step = bits // 8
    values = []
    for i in range(0, width, step):
        value = int.from_bytes(a[i:i+step], "little", signed=kind == "arith")
        count = min(int.from_bytes(b[i:i+step], "little"), bits)
        shifted = value * 2**count if kind == "left" else value // 2**count
        values.append((shifted % 2**bits).to_bytes(step, "little"))
    return b"".join(values) + bytes(32-width)


def inputs(bits):
    rng = random.Random(0x454647 + bits)
    step = bits // 8
    edges = (0, 1, (1 << (bits-1))-1, 1 << (bits-1),
             (1 << (bits-1))+1, (1 << bits)-1)
    counts = tuple(range(bits+2)) + (127, 255, 256, 257, 65536,
                                      1 << (bits-1), (1 << bits)-1)
    if bits == 64:
        counts += (1 << 32, (1 << 32)+1)
    for i in range(256):
        a = (rng.randbytes(32) if i % 3 == 0 else
             b"".join(edges[(i+j) % len(edges)].to_bytes(step, "little")
                      for j in range(32//step)))
        b = b"".join(counts[(i+j*13) % len(counts)].to_bytes(step, "little")
                     for j in range(32//step))
        yield a, b


def program(form, width, batch):
    code = bytearray()
    for i, _ in enumerate(batch):
        a, b, d = i*64, i*64+32, i*128
        code += bytes.fromhex("c4617c10b8") + struct.pack("<I", a)
        code += bytes.fromhex("c4617c10b0") + struct.pack("<I", b)
        code += encode(form, width, 9, 15, 14)
        code += bytes.fromhex("c4617c118a") + struct.pack("<I", d)
        code += encode(form, width, 9, 15, 0, mod=2, disp=struct.pack("<I", b))
        code += bytes.fromhex("c4617c118a") + struct.pack("<I", d+32)
        code += encode(form, width, 14, 15, 14)
        code += bytes.fromhex("c4617c11b2") + struct.pack("<I", d+64)
        code += encode(form, width, 15, 15, 0, mod=2, disp=struct.pack("<I", b))
        code += bytes.fromhex("c4617c11ba") + struct.pack("<I", d+96)
    return bytes(code) + b"\xf4"


def set_vector(cpu, reg, data):
    cpu.xmm[f"xmm{reg}"] = int.from_bytes(data[:16], "little")
    cpu.ymm_high[reg] = int.from_bytes(data[16:], "little")


def vector(cpu, reg):
    return (cpu.xmm[f"xmm{reg}"].to_bytes(16, "little") +
            cpu.ymm_high[reg].to_bytes(16, "little"))


class VexVariableShiftTests(unittest.TestCase):
    def test_all_forms_register_memory_and_aliases(self):
        for backend, form, width in itertools.product(backends(), FORMS, (16, 32)):
            cases = list(inputs(form[1]))
            for start in range(0, len(cases), 24):
                batch = cases[start:start+24]
                cpu = cpu_for(program(form, width, batch), b"".join(a+b for a,b in batch))
                flags = dict(cpu.flags)
                select(cpu, backend)
                try:
                    self.assertEqual(cpu.run(1000), 10*len(batch)+1)
                    expected = b"".join(reference(form, width, a, b)*4 for a,b in batch)
                    self.assertEqual(cpu.memory.read(OUTPUT, len(expected)), expected,
                                     (backend, form, width, start))
                    self.assertEqual(cpu.flags, flags)
                    if backend == "jit":
                        self.assertEqual(cpu.jit_runner.fallbacks, 0)
                    elif backend == "native":
                        self.assertEqual(cpu.native_runner.fallbacks, 0)
                finally:
                    if cpu.native_runner is not None:
                        cpu.native_runner.close()

    def test_all_aliased_and_nonaliased_sources(self):
        raw = bytes(range(32))
        for backend, form, width in itertools.product(backends(), FORMS, (16, 32)):
            for dest, src, cnt in ((9, 15, 14), (3, 3, 3)):
                a, b = raw, raw if src == cnt else bytes(reversed(raw))
                cpu = cpu_for(encode(form, width, dest, src, cnt)+b"\xf4")
                set_vector(cpu, src, a)
                set_vector(cpu, cnt, b)
                flags = dict(cpu.flags)
                select(cpu, backend)
                try:
                    self.assertEqual(cpu.run(10), 2)
                    self.assertEqual(vector(cpu, dest), reference(form, width, a,b))
                    if dest != src:
                        self.assertEqual(vector(cpu, src), a)
                        self.assertEqual(vector(cpu, cnt), b)
                    self.assertEqual(cpu.flags, flags)
                finally:
                    if cpu.native_runner is not None:
                        cpu.native_runner.close()

    def test_exact_unaligned_counts_rip_relative_and_sib(self):
        for backend, form, width in itertools.product(backends(), FORMS, (16,32)):
            a,b = list(inputs(form[1]))[2]
            rip = encode(form, width, 9,15,5,mod=0,
                         disp=struct.pack("<i", DATA+1-(CODE+9)))
            sib = encode(form, width, 9,15,4,mod=1,disp=b"\x80\x02")
            for ins,rax in ((rip,DATA),(sib,DATA//5)):
                cpu = cpu_for(ins+b"\xf4", b"\0"+b[:width], width+1)
                cpu.regs["rax"] = rax
                set_vector(cpu,15,a)
                select(cpu,backend)
                try:
                    self.assertEqual(cpu.run(10),2)
                    self.assertEqual(vector(cpu,9),reference(form,width,a,b))
                finally:
                    if cpu.native_runner is not None:
                        cpu.native_runner.close()

    def test_short_memory_fault_preserves_vectors_and_flags(self):
        for backend,form,width in itertools.product(backends(),FORMS,(16,32)):
            for length in (width//2,width-1):
                cpu = cpu_for(encode(form,width,9,15,0,mod=0)+b"\xf4", bytes(length),length)
                cpu.xmm["xmm9"] = cpu.xmm["xmm15"] = HIGH
                before = dict(cpu.xmm),dict(cpu.ymm_high),dict(cpu.flags)
                select(cpu,backend)
                try:
                    with self.assertRaises(MemoryFault):
                        cpu.run(10)
                    self.assertEqual((dict(cpu.xmm),dict(cpu.ymm_high),dict(cpu.flags)),before)
                finally:
                    if cpu.native_runner is not None:
                        cpu.native_runner.close()

    def test_reserved_arithmetic_qword_rejected_before_memory_access(self):
        form = (0x46,64,"arith")
        for backend,width,mapped in itertools.product(backends(),(16,32),(False,True)):
            for mod in (0,3):
                cpu = cpu_for(encode(form,width,9,15,0,mod=mod)+b"\xf4")
                if not mapped:
                    cpu.regs["rax"] = 0xDEAD0000
                before = dict(cpu.xmm),dict(cpu.ymm_high),dict(cpu.flags)
                select(cpu,backend)
                try:
                    with self.assertRaises(UnsupportedInstruction):
                        cpu.run(10)
                    self.assertEqual((dict(cpu.xmm),dict(cpu.ymm_high),dict(cpu.flags)),before)
                finally:
                    if cpu.native_runner is not None:
                        cpu.native_runner.close()

    def test_python_jit_does_not_reenter_vex_byte_decoder(self):
        for form,width in itertools.product(FORMS,(16,32)):
            a,b = list(inputs(form[1]))[2]
            cpu = cpu_for(encode(form,width,9,15,0,mod=0)+b"\xf4",b[:width],width)
            set_vector(cpu,15,a)
            select(cpu,"jit")
            def forbidden(*_args):
                self.fail("compiled per-element shift reentered the VEX byte decoder")
            cpu._step_vex = forbidden
            self.assertEqual(cpu.run(10),2)
            self.assertEqual(cpu.jit_runner.fallbacks,0)
            self.assertEqual(vector(cpu,9),reference(form,width,a,b))

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 AVX2 oracle unavailable")
    def test_real_avx2_encodings_and_memory_counts(self):
        asm = [".text",".globl products","products:"]
        data,expected = bytearray(),bytearray()
        for form,width in itertools.product(FORMS,(16,32)):
            for a,b in inputs(form[1]):
                offset,d = len(data),len(expected)
                data += a+b
                expected += reference(form,width,a,b)*2
                reg = encode(form,width,9,15,14)
                mem = encode(form,width,9,15,7,mod=2,disp=struct.pack("<I",offset+32))
                asm.extend((f"vmovups {offset}(%rdi), %ymm15",
                            f"vmovups {offset+32}(%rdi), %ymm14",
                            ".byte "+",".join(hex(v) for v in reg),f"vmovups %ymm9,{d}(%rsi)",
                            ".byte "+",".join(hex(v) for v in mem),f"vmovups %ymm9,{d+32}(%rsi)"))
        asm.extend(("vzeroupper","ret",'.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,expected,"avx2")


if __name__ == "__main__":
    unittest.main()
