"""SSE4.1/AVX integral FP rounding, fixed synthetic MXCSR and exact spans."""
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
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault

FORMS = tuple((form, width, scalar) for width in (32,64) for scalar in (False,True)
              for form in (("legacy","vex128") if scalar else ("legacy","vex128","vex256")))


def oracle(form,width,scalar,left,source,control,alias=False):
    n=width//8
    fmt="<f" if width==32 else "<d"
    quiet=1<<(22 if width==32 else 51)
    mode=0 if control&4 else control&3
    size=32 if form=="vex256" else 16
    def lane(raw):
        b=int.from_bytes(raw,"little")
        v=struct.unpack(fmt,raw)[0]
        if math.isnan(v):return (b|quiet).to_bytes(n,"little")
        if not math.isfinite(v) or not v:return raw
        # The independent reference uses exact integer ratios and quotient
        # parity, not the C exponent/significand truncation.
        a,d=abs(v).as_integer_ratio()
        q,r=divmod(a,d)
        if r and (mode==1 and v<0 or mode==2 and v>0 or
                  mode==0 and (2*r>d or 2*r==d and q%2)):
            q+=1
        return struct.pack(fmt,math.copysign(float(q),v))
    low=lane(source[:n])+(source if alias and form=="legacy" else left)[n:16] if scalar else b"".join(
        lane(source[i:i+n]) for i in range(0,size,n))
    return low+((source if alias else left)[16:] if form=="legacy" else
                bytes(16) if form=="vex128" else b"")


def instruction(form,width,scalar,control,route,w=0):
    op=0x08+(width==64)+2*scalar
    if form=="legacy":
        start=bytes((0x66,0x44 if route=="mem" else 0x45,0x0f,0x3a,op))
    else:
        p=(0x31 if scalar else 0x79)|(4 if form=="vex256" else 0)|w
        start=bytes((0xc4,0x63 if route=="mem" else 0x43,p,op))
    modrm=b"\x88" if route=="mem" else b"\xff" if route=="alias" else b"\xcf"
    return start+modrm+(b"" if route=="mem" else bytes((control,)))


def cases(width,seeded):
    n=width//8
    fmt="<f" if width==32 else "<d"
    lanes=32//n
    pack=lambda values:b"".join(struct.pack(fmt,values[i%len(values)]) for i in range(lanes))
    a=pack([9.25,-3.5,17.0,12.5,-1.5,5.0,0.5,-0.25])
    b=pack([1.5,-2.5,0.5,-0.5,2.25,-7.75,3.5,-1.25])
    if not seeded:return [(a,b,c) for c in range(256)]
    frac=23 if width==32 else 52
    exp=8 if width==32 else 11
    sign=1<<(width-1)
    inf=((1<<exp)-1)<<frac
    vals=[0,1,2,(1<<frac)-1,1<<frac,inf,inf|1,inf|(1<<(frac-1))|123,inf-1]
    vals += [int.from_bytes(struct.pack(fmt,v),"little") for v in
             (0.25,0.49999997,0.5,0.50000006,0.75,1,1.5,2.5,3.5,2**(frac-1)+0.5,2**frac)]
    vals += [v|sign for v in vals]
    rng=random.Random(0x080b+width)
    result=[]
    for i in range(len(vals)):
        raw=b"".join(vals[(i+j)%len(vals)].to_bytes(n,"little") for j in range(lanes))
        result.extend((a,raw,ctrl) for ctrl in range(16))
    for _ in range(256):
        raw=b"".join(rng.getrandbits(width).to_bytes(n,"little") for _ in range(lanes))
        result.append((a,raw,rng.randrange(256)))
    return result


def program(form,width,scalar,batch):
    code=bytearray()
    for i,(_,_,ctrl) in enumerate(batch):
        a,b,out=64*i,64*i+32,96*i
        for j,route in enumerate(("reg","mem","alias")):
            code+=bytes.fromhex("c57c1088")+struct.pack("<i",a)
            code+=bytes.fromhex("c57c10b8")+struct.pack("<i",b)
            code+=instruction(form,width,scalar,ctrl,route,w=0x80 if ctrl&1 else 0)
            if route=="mem":code+=struct.pack("<i",b)+bytes((ctrl,))
            code+=bytes.fromhex("c57c11ba" if route=="alias" else "c57c118a")+struct.pack("<i",out+32*j)
    return bytes(code)+b"\xf4"


class RoundingTests(unittest.TestCase):
    def compare(self,seeded):
        for backend in backends():
            for form,width,scalar in FORMS:
                values=cases(width,seeded)
                for start in range(0,len(values),32):
                    batch=values[start:start+32]
                    payload=b"".join(a+b for a,b,_ in batch)
                    cpu=cpu_for(program(form,width,scalar,batch),payload)
                    flags=dict(cpu.flags)
                    select(cpu,backend)
                    want=b"".join(oracle(form,width,scalar,a,b,c)*2+
                                  oracle(form,width,scalar,a,b,c,True) for a,b,c in batch)
                    try:
                        self.assertEqual(cpu.run(1000),12*len(batch)+1)
                        self.assertEqual(cpu.memory.read(OUTPUT,len(want)),want,
                                         (backend,form,width,scalar,start))
                        self.assertEqual(cpu.flags,flags)
                        self.assertEqual(cpu.memory.read(DATA,len(payload)),payload)
                        if backend=="jit":self.assertEqual(cpu.jit_runner.fallbacks,0)
                        if backend=="native":self.assertEqual(cpu.native_runner.fallbacks,0)
                    finally:
                        if cpu.native_runner is not None:cpu.native_runner.close()

    def test_all_256_controls(self):self.compare(False)

    def test_special_values_and_seeded_raw_bits(self):self.compare(True)

    def test_partial_memory_faults_and_exact_rip_relative_spans(self):
        for form,width,scalar in FORMS:
            a,b,_=cases(width,False)[0]
            size=width//8 if scalar else 32 if form=="vex256" else 16
            address=DATA+17
            prefix=instruction(form,width,scalar,9,"mem")[:-1]
            rip=prefix+b"\x0d"
            rip+=struct.pack("<i",address-(CODE+len(rip)+5))+b"\x09"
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
                            self.assertEqual(actual,oracle(form,width,scalar,a,b,9))
                        else:
                            with self.assertRaises(MemoryFault):cpu.run(10)
                            self.assertEqual((cpu.xmm["xmm9"],cpu.ymm_high[9],cpu.flags),before)
                    finally:
                        if cpu.native_runner is not None:cpu.native_runner.close()

    def test_reserved_prefix_fields(self):
        for raw in (bytes.fromhex("c4433108cf00"), bytes.fromhex("c443350acf00"),
                    bytes.fromhex("450f3a09cf00"), bytes.fromhex("c4437809cf00")):
            for backend in backends():
                cpu=cpu_for(raw+b"\xf4")
                before=(cpu.xmm["xmm9"],cpu.ymm_high[9],dict(cpu.flags))
                select(cpu,backend)
                try:
                    with self.assertRaises(UnsupportedInstruction):cpu.run(10)
                    self.assertEqual((cpu.xmm["xmm9"],cpu.ymm_high[9],cpu.flags),before)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()

    def test_fixed_nearest_mode_and_exception_suppression_are_independent(self):
        a,b,_=cases(32,False)[0]
        for form in ("legacy","vex128","vex256"):
            self.assertNotEqual(oracle(form,32,False,a,b,1),oracle(form,32,False,a,b,0))
            self.assertEqual(oracle(form,32,False,a,b,9),oracle(form,32,False,a,b,1))
            self.assertEqual(oracle(form,32,False,a,b,5),oracle(form,32,False,a,b,0))

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 oracle unavailable")
    def test_hardware_all_controls_and_value_classes(self):
        asm=[".text",".globl products","products:"]
        data=bytearray();want=bytearray()
        for form,width,scalar in FORMS:
            kind="ymm" if form=="vex256" else "xmm"
            mnemonic="round"+("ss" if width==32 else "sd") if scalar else "round"+("ps" if width==32 else "pd")
            for a,b,c in cases(width,False)+cases(width,True):
                at=len(data);data+=a+b
                out=len(want)
                asm.extend((f"vmovups {at}(%rdi), %ymm9",f"vmovups {at+32}(%rdi), %ymm15"))
                if form=="legacy":
                    asm.append(f"{mnemonic} ${c}, %{kind}15, %{kind}9")
                else:
                    merge=", %xmm9" if scalar else ""
                    asm.append(f"v{mnemonic} ${c}, %{kind}15{merge}, %{kind}9")
                asm.append(f"vmovups %ymm9, {out}(%rsi)")
                want+=oracle(form,width,scalar,a,b,c)
        asm.extend(("vzeroupper","ret",'.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,want,"avx")
