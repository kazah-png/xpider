"""Value-level SSE and AVX comparison predicates, with a byte-level host oracle."""
import math
import platform
import random
import shutil
import struct
import sys
import unittest

from tests import test_ssse3_horizontal
from tests.test_sse_compare import CODE, DATA, OUTPUT, cpu_for, select
from tests.test_sse41_extrema import backends
from tests.test_vex_permute import set_vector, vector, close
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault

FORMS = tuple((form, width, scalar) for width in (32, 64) for scalar in (False, True)
              for form in (("legacy", "vex128") if scalar else ("legacy", "vex128", "vex256")))


def insn(form, width, scalar, control, route="reg", offset=0, first=8):
    pp = (2 if width == 32 else 3) if scalar else int(width == 64)
    if form == "legacy":
        prefix = (b"", b"\x66", b"\xf3", b"\xf2")[pp]
        prefix += bytes((0x44 if route == "mem" else 0x45, 0x0f, 0xc2))
    else:
        vex = ((~first & 15) << 3) | pp | (4 if form == "vex256" else 0)
        prefix = bytes((0xc4, 0x61 if route == "mem" else 0x41, vex, 0xc2))
    operand = b"\x88" + struct.pack("<i", offset) if route == "mem" else (
        b"\xc9" if route == "alias" else b"\xcf")
    return prefix + operand + bytes((control,))


def oracle(form, width, scalar, left, right, control):
    n = width // 8
    fmt = "<f" if width == 32 else "<d"
    size = 32 if form == "vex256" else 16
    p = control % (8 if form == "legacy" else 16)
    out = bytearray(left[:size] if scalar else bytes(size))
    for i in range(0, n if scalar else size, n):
        a, b = struct.unpack(fmt, left[i:i+n])[0], struct.unpack(fmt, right[i:i+n])[0]
        u = math.isnan(a) or math.isnan(b)
        outcomes = (not u and a == b, not u and a < b, not u and a <= b, u,
                    u or a != b, u or a >= b, u or a > b, not u,
                    u or a == b, u or a < b, u or a <= b, False,
                    not u and a != b, not u and a >= b, not u and a > b, True)
        out[i:i+n] = bytes([255 if outcomes[p] else 0]) * n
    return bytes(out) + (left[16:] if form == "legacy" else bytes(32-size))


def cases(width, seeded=False):
    n = width // 8
    fmt = "<f" if width == 32 else "<d"
    def pack(values):
        return b"".join(struct.pack(fmt, values[i % len(values)]) for i in range(32 // n))
    if not seeded:
        # Rotate all four relation classes through the scalar position as well.
        pairs = ((1., 2.), (0., -0.), (3., -2.), (float("nan"), 1.))
        return [(pack([pairs[(c+j)%4][0] for j in range(8)]),
                 pack([pairs[(c+j)%4][1] for j in range(8)]), k)
                for k in range(256) for c in range(4)]
    frac, exp = (23, 8) if width == 32 else (52, 11)
    inf = ((1 << exp)-1) << frac
    vals = [0, 1, (1 << frac)-1, 1 << frac, inf-1, inf, inf+1,
            inf+(1 << (frac-1)), inf+(1 << (frac-1))+123]
    vals += [v | (1 << (width-1)) for v in vals]
    rng = random.Random(0xc2+width)
    result = []
    for i in range(len(vals)):
        a = b"".join(vals[(i+j)%len(vals)].to_bytes(n, "little") for j in range(32//n))
        b = b"".join(vals[(2*i+3*j)%len(vals)].to_bytes(n, "little") for j in range(32//n))
        result.extend((a, b, c) for c in range(32))
    result += [(rng.randbytes(32), rng.randbytes(32), rng.randrange(256)) for _ in range(128)]
    return result


def program(form, width, scalar, batch, base=0, out_base=0):
    data = bytearray(); code = bytearray(); want = bytearray()
    for left, right, control in batch:
        a, b = base+len(data), base+len(data)+32
        data += left+right
        for route in ("reg", "mem"):
            # VEX's independent first source is deliberately not the destination.
            code += bytes.fromhex("c57c1088") + struct.pack("<i", a if form == "legacy" else b)
            code += bytes.fromhex("c57c1080") + struct.pack("<i", a)
            code += bytes.fromhex("c57c10b8") + struct.pack("<i", b)
            code += insn(form, width, scalar, control, route, b)
            code += bytes.fromhex("c57c118a") + struct.pack("<i", out_base+len(want))
            want += oracle(form, width, scalar, left, right, control)
    return bytes(code), bytes(data), bytes(want)


class MaskCompareTests(unittest.TestCase):
    def compare(self, seeded):
        for backend in backends():
            for form, width, scalar in FORMS:
                batch = cases(width, seeded)
                for start in range(0, len(batch), 32):
                    code, data, want = program(form, width, scalar, batch[start:start+32])
                    cpu = cpu_for(code+b"\xf4", data)
                    flags = dict(cpu.flags)
                    select(cpu, backend)
                    try:
                        cpu.run(1000)
                        self.assertEqual(cpu.memory.read(OUTPUT, len(want)), want,
                                         (backend, form, width, scalar, start))
                        self.assertEqual(cpu.memory.read(DATA, len(data)), data)
                        self.assertEqual(cpu.flags, flags)
                        if backend == "jit": self.assertEqual(cpu.jit_runner.fallbacks, 0)
                        if backend == "native": self.assertEqual(cpu.native_runner.fallbacks, 0)
                    finally: close(cpu)

    def test_all_controls_and_four_relations(self): self.compare(False)

    def test_special_values_and_seeded_raw_bits(self): self.compare(True)

    def test_aliases_and_independent_merge(self):
        for backend in backends():
            for form, width, scalar in FORMS:
                a, b, _ = cases(width)[-4]
                for ctrl in range(32):
                    for first in ((9,) if form == "legacy" else (8, 9)):
                        cpu = cpu_for(insn(form,width,scalar,ctrl,"alias",first=first)+b"\xf4")
                        set_vector(cpu,8,a);set_vector(cpu,9,b)
                        flags = dict(cpu.flags)
                        select(cpu,backend)
                        try:
                            cpu.run(10)
                            self.assertEqual(vector(cpu,9),oracle(form,width,scalar,b if first==9 else a,b,ctrl))
                            self.assertEqual(vector(cpu,8),a)
                            self.assertEqual(cpu.flags,flags)
                        finally: close(cpu)

    def test_exact_rip_relative_and_fault_before_publication(self):
        address = DATA+17
        for form,width,scalar in FORMS:
            a,b,_=cases(width)[-4]
            n=width//8 if scalar else 32 if form=="vex256" else 16
            # Constant-false VEX predicates still require the complete operand.
            raw=insn(form,width,scalar,11,"mem")
            prefix=raw[:-6]+b"\x0d"
            code=prefix+struct.pack("<i",address-(CODE+len(prefix)+5))+b"\x0b\xf4"
            for mode in ("exact","short","split","permission"):
                for backend in backends():
                    cpu=cpu_for(code,b"",1);cpu.memory.unmap(DATA,1)
                    if mode=="split":
                        cpu.memory.map(address,n//2,"r",b[:n//2])
                        cpu.memory.map(address+n//2,n//2,"r",b[n//2:n])
                    else:
                        length=n-1 if mode=="short" else n
                        cpu.memory.map(address,length,"x" if mode=="permission" else "r",b[:length])
                    set_vector(cpu,8,a);set_vector(cpu,9,a)
                    flags=dict(cpu.flags);select(cpu,backend)
                    try:
                        if mode=="exact":
                            cpu.run(10)
                            self.assertEqual(vector(cpu,9),oracle(form,width,scalar,a,b,11))
                        else:
                            with self.assertRaises(MemoryFault):cpu.run(10)
                            self.assertEqual(vector(cpu,9),a)
                        self.assertEqual(vector(cpu,8),a);self.assertEqual(cpu.flags,flags)
                    finally:close(cpu)

    def test_scalar_l1_rejected(self):
        for width in (32,64):
            raw=insn("vex256",width,True,0)
            for backend in backends():
                cpu=cpu_for(raw+b"\xf4")
                before=(vector(cpu,9),dict(cpu.flags));select(cpu,backend)
                try:
                    with self.assertRaises(UnsupportedInstruction):cpu.run(10)
                    self.assertEqual((vector(cpu,9),cpu.flags),before)
                finally:close(cpu)

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 oracle unavailable")
    def test_real_hardware_all_forms(self):
        asm=[".text",".globl products","products:","mov %rdi,%rax","mov %rsi,%rdx"]
        data=bytearray();want=bytearray()
        for form,width,scalar in FORMS:
            source=cases(width)+cases(width,True)
            code,payload,result=program(form,width,scalar,source,len(data),len(want))
            data+=payload;want+=result
            for off in range(0,len(code),24):
                asm.append(".byte "+",".join(str(x) for x in code[off:off+24]))
        asm.extend(("vzeroupper","ret",'.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,want,"avx")
