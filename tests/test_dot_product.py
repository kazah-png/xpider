"""SSE4.1/AVX dot products: independent product and broadcast selectors."""
import math
import platform
import random
import shutil
import struct
import sys
import unittest

from tests import test_ssse3_horizontal
from tests.test_mpsadbw import instruction as sad_instruction
from tests.test_sse_compare import CODE, DATA, OUTPUT, HIGH, cpu_for, select
from tests.test_sse41_extrema import backends
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault

FORMS = (("legacy", 32), ("vex128", 32), ("vex256", 32),
         ("legacy", 64), ("vex128", 64))


def rounded(value, width):
    fmt = "<f" if width == 32 else "<d"
    try:
        return struct.unpack(fmt, struct.pack(fmt, value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def oracle(form, width, left, right, ctrl):
    fmt = "<4f" if width == 32 else "<2d"
    out = bytearray()
    for start in range(0, 32 if form == "vex256" else 16, 16):
        a, b = (struct.unpack(fmt, raw[start:start+16]) for raw in (left, right))
        products = [rounded(x*y, width) if ctrl & (16 << i) else 0.0
                    for i, (x, y) in enumerate(zip(a, b))]
        pair = rounded(products[0]+products[1], width)
        if width == 32:
            pair = rounded(pair+rounded(products[2]+products[3], width), width)
        out += struct.pack(fmt, *(pair if ctrl & (1 << i) else 0.0 for i in range(len(a))))
    return bytes(out)+(left[16:] if form == "legacy" else bytes(16) if form == "vex128" else b"")


def instruction(form, width, ctrl, route, *, w=0):
    raw = bytearray(sad_instruction(form, ctrl, route, w=w))
    raw[3 if form != "legacy" else 4] = 0x40 if width == 32 else 0x41
    return bytes(raw)


def vectors(width, seeded):
    fmt = "<8f" if width == 32 else "<4d"
    lanes = 256//width
    def pack(seq):
        return struct.pack(fmt, *(seq[i % len(seq)] for i in range(lanes)))
    if not seeded:
        a = pack([1.5, 2.0, -3.0, 5.25, 0.25, -9.0, 4.0, -0.5])
        b = pack([-2.0, 3.0, 4.0, 0.5, -12.0, 1.0, -5.0, 8.0])
        return [(a,b,c) for c in range(256)]
    big = 2.0**(25 if width == 32 else 54)
    pairs = [(pack([big, 1.0, -big, 1.0]), pack([1.0])),
             (pack([-0.0]), pack([1.0])),
             (pack([0.0, -0.0, 1.0, -1.0]), pack([-1.0])),
             (pack([2.0**(-149 if width == 32 else -1074)]), pack([1.0])),
             (pack([big, -big, 1.0, 2.0]), pack([1.0]))]
    cases = [(a,b,c) for a,b in pairs for c in (0, 0x11, 0x33, 0xf0, 0xff, 0x5a)]
    rng = random.Random(0x401+width)
    for _ in range(512):
        seq = lambda: [math.ldexp(rng.uniform(-2,2), rng.randrange(-30,31)) for _ in range(lanes)]
        cases.append((pack(seq()), pack(seq()), rng.randrange(256)))
    return cases


def program(form, width, batch):
    code = bytearray()
    for i, (_, _, ctrl) in enumerate(batch):
        a,b,out=64*i,64*i+32,96*i
        for j,route in enumerate(("left","mem","right")):
            code+=bytes.fromhex("c57c1088")+struct.pack("<i",a)
            code+=bytes.fromhex("c57c10b8")+struct.pack("<i",b)
            code+=instruction(form,width,ctrl,route,w=0x80 if ctrl&1 else 0)
            if route=="mem":
                code+=struct.pack("<i",b)+bytes((ctrl,))
            code+=bytes.fromhex("c57c11ba" if route=="right" else "c57c118a")+struct.pack("<i",out+32*j)
    return bytes(code)+b"\xf4"


class DotProductTests(unittest.TestCase):
    def compare(self, seeded):
        for backend in backends():
            for form,width in FORMS:
                cases=vectors(width,seeded)
                for start in range(0,len(cases),32):
                    batch=cases[start:start+32]
                    payload=b"".join(a+b for a,b,_ in batch)
                    cpu=cpu_for(program(form,width,batch),payload)
                    flags=dict(cpu.flags)
                    select(cpu,backend)
                    want=b"".join(oracle(form,width,a,b,c)*2+
                                  oracle(form,width,b if form=="legacy" else a,b,c)
                                  for a,b,c in batch)
                    try:
                        self.assertEqual(cpu.run(1000),12*len(batch)+1)
                        self.assertEqual(cpu.memory.read(OUTPUT,len(want)),want,(backend,form,width,start))
                        self.assertEqual(cpu.flags,flags)
                        self.assertEqual(cpu.memory.read(DATA,len(payload)),payload)
                        if backend=="jit":self.assertEqual(cpu.jit_runner.fallbacks,0)
                        if backend=="native":self.assertEqual(cpu.native_runner.fallbacks,0)
                    finally:
                        if cpu.native_runner is not None:cpu.native_runner.close()

    def test_all_control_values(self):
        self.compare(False)

    def test_pairwise_rounding_and_seeded_finite_inputs(self):
        self.compare(True)

    def test_nan_selection_and_masked_products(self):
        for form,width in FORMS:
            size=32 if form=="vex256" else 16
            n=width//8
            quiet=0x7fc00123 if width==32 else 0x7ff8000000000123
            snan=0x7f800123 if width==32 else 0x7ff0000000000123
            one=0x3f800000 if width==32 else 0x3ff0000000000000
            raw=(snan.to_bytes(n,"little")+one.to_bytes(n,"little")*(16//n-1))*2
            rhs=one.to_bytes(n,"little")*(32//n)
            for ctrl,val in ((0x11,quiet),(0x21,one),(0x01,0),(0x10,0)):
                low=val.to_bytes(n,"little")+bytes(16-n)
                expected=low*(size//16)+(raw[16:] if form=="legacy" else bytes(16) if form=="vex128" else b"")
                for backend in backends():
                    cpu=cpu_for(instruction(form,width,ctrl,"left")+b"\xf4")
                    cpu.xmm["xmm9"]=int.from_bytes(raw[:16],"little")
                    cpu.xmm["xmm15"]=int.from_bytes(rhs[:16],"little")
                    cpu.ymm_high[9]=int.from_bytes(raw[16:],"little")
                    cpu.ymm_high[15]=int.from_bytes(rhs[16:],"little")
                    select(cpu,backend)
                    try:
                        cpu.run(10)
                        actual=cpu.xmm["xmm9"].to_bytes(16,"little")+cpu.ymm_high[9].to_bytes(16,"little")
                        self.assertEqual(actual,expected,(backend,form,width,ctrl))
                    finally:
                        if cpu.native_runner is not None:cpu.native_runner.close()

    def test_complete_memory_even_with_zero_mask(self):
        for form,width in FORMS:
            a,b,_=vectors(width,False)[0]
            size=32 if form=="vex256" else 16
            address=DATA+17
            prefix=instruction(form,width,0,"mem")[:-1]
            rip=prefix+b"\x0d"
            rip+=struct.pack("<i",address-(CODE+len(rip)+5))+b"\x00"
            for mode in ("exact","short","split","execute"):
                for backend in backends():
                    cpu=cpu_for(rip+b"\xf4",b"",1)
                    cpu.memory.unmap(DATA,1)
                    if mode=="split":
                        cpu.memory.map(address,size//2,"r",b[:size//2])
                        cpu.memory.map(address+size//2,size//2,"r",b[size//2:size])
                    else:
                        count=size-1 if mode=="short" else size
                        cpu.memory.map(address,count,"x" if mode=="execute" else "r",b[:count])
                    cpu.xmm["xmm9"]=int.from_bytes(a[:16],"little")
                    cpu.ymm_high[9]=int.from_bytes(a[16:],"little")
                    before=(cpu.xmm["xmm9"],cpu.ymm_high[9],dict(cpu.flags))
                    select(cpu,backend)
                    try:
                        if mode=="exact":
                            self.assertEqual(cpu.run(10),2)
                            actual=cpu.xmm["xmm9"].to_bytes(16,"little")+cpu.ymm_high[9].to_bytes(16,"little")
                            self.assertEqual(actual,oracle(form,width,a,b,0))
                        else:
                            with self.assertRaises(MemoryFault):cpu.run(10)
                            self.assertEqual((cpu.xmm["xmm9"],cpu.ymm_high[9],cpu.flags),before)
                    finally:
                        if cpu.native_runner is not None:cpu.native_runner.close()

    def test_reserved_vex256_double_and_missing_prefix(self):
        for raw in (bytes.fromhex("c4433541cfff"),bytes.fromhex("450f3a40cfff")):
            for backend in backends():
                cpu=cpu_for(raw+b"\xf4")
                before=(cpu.xmm["xmm9"],cpu.ymm_high[9],dict(cpu.flags))
                select(cpu,backend)
                try:
                    with self.assertRaises(UnsupportedInstruction):cpu.run(10)
                    self.assertEqual((cpu.xmm["xmm9"],cpu.ymm_high[9],cpu.flags),before)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 oracle unavailable")
    def test_hardware_all_controls_and_rounded_finite_results(self):
        asm=[".text",".globl products","products:"]
        data=bytearray();want=bytearray()
        for form,width in FORMS:
            kind="ymm" if form=="vex256" else "xmm"
            mnemonic="dpps" if width==32 else "dppd"
            for a,b,c in vectors(width,False)+vectors(width,True):
                at=len(data);data+=a+b
                for route in ("left","mem","right"):
                    out=len(want)
                    asm.extend((f"vmovups {at}(%rdi), %ymm9",f"vmovups {at+32}(%rdi), %ymm15"))
                    source=f"{at+32}(%rdi)" if route=="mem" else f"%{kind}15"
                    dest=f"%{kind}{15 if route=='right' else 9}"
                    if form=="legacy":
                        asm.append(f"{mnemonic} ${c}, {source}, {dest}")
                    else:
                        asm.append(f"v{mnemonic} ${c}, {source}, %{kind}9, {dest}")
                    asm.append(f"vmovups %ymm{15 if route=='right' else 9}, {out}(%rsi)")
                    want+=oracle(form,width,b if route=="right" and form=="legacy" else a,b,c)
        asm.extend(("vzeroupper","ret",'.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,want,"avx")
