"""Flag-neutral scalar BMI2 through decoded JIT, native, and fallback paths."""
import itertools
import platform
import random
import shutil
import struct
import sys
import unittest

from tests.test_sse_compare import CODE, DATA, cpu_for, select
from tests.test_sse41_extrema import backends
from tests import test_ssse3_horizontal
from xpider_emu.cpu import CPU, REGISTERS, UnsupportedInstruction
from xpider_emu.memory import Memory, MemoryFault

FORMS = ((2,1,0xf7,"shlx"),(2,2,0xf7,"sarx"),(2,3,0xf7,"shrx"),
         (2,2,0xf5,"pext"),(2,3,0xf5,"pdep"),(2,3,0xf6,"mulx"),
         (3,3,0xf0,"rorx"))


def encode(form,width,dest,other,rm,*,mod=3,disp=b"",imm=0,length=0,index=0):
    m,pp,op,kind=form
    first=m|(0 if dest&8 else 0x80)|(0 if index&8 else 0x40)|(0 if rm&8 else 0x20)
    second=(0x80 if width==64 else 0)|((~other&15)<<3)|(length<<2)|pp
    return bytes((0xc4,first,second,op,mod*64+(dest&7)*8+(rm&7)))+disp+(
        bytes((imm,)) if kind=="rorx" else b"")


def reference(kind,width,a,b,implicit,imm):
    """Independent bit-string and long-integer reference, a=data from r/m."""
    mod=2**width;a%=mod;b%=mod;implicit%=mod
    lo=None
    if kind=="mulx":
        hi,lo=divmod(a*implicit,mod)
        return hi,lo
    if kind=="rorx":
        digits=f"{a:0{width}b}"
        shift=imm%width
        return int(digits[-shift:]+digits[:-shift] if shift else digits,2),None
    if kind in ("shlx","shrx","sarx"):
        shift=b%width
        if kind=="shlx":
            result=a*2**shift
        else:
            signed=a-mod if kind=="sarx" and a>=mod//2 else a
            result=signed//2**shift
    else:
        mask=f"{a:0{width}b}"[::-1]
        data=f"{b:0{width}b}"[::-1]
        positions=[i for i,bit in enumerate(mask) if bit=="1"]
        if kind=="pext":
            result=sum(int(data[p])*2**i for i,p in enumerate(positions))
        else:
            result=sum(int(data[i])*2**p for i,p in enumerate(positions))
    return result%mod,lo


def inputs(width):
    rng=random.Random(0xb212+width)
    maxv=2**width-1
    edges=(0,1,2,3,maxv//2,maxv//2+1,maxv-1,maxv,0x5555555555555555,0xaaaaaaaaaaaaaaaa)
    for i in range(256):
        a,b,c=(rng.getrandbits(64),rng.getrandbits(64),rng.getrandbits(64))
        if i%2==0:
            a=edges[i%len(edges)]
            c=edges[(i//2+3)%len(edges)]
        if i%3==0:
            b=i%width+width*(i//width)
        elif i%3==1:
            b=edges[(i//3+1)%len(edges)]
        yield a,b,c,i


def expected_registers(initial,kind,width,dest,other,source,imm):
    hi,lo=reference(kind,width,source,initial[REGISTERS[other]],initial["rdx"],imm)
    result=dict(initial)
    if lo is not None:
        result[REGISTERS[other]]=lo
    result[REGISTERS[dest]]=hi
    return result


class Bmi2NeutralTests(unittest.TestCase):
    def run_case(self,backend,form,width,dest,other,rm,initial,*,mem=False,imm=0):
        data=initial[REGISTERS[rm]]
        instruction=encode(form,width,dest,other,0 if mem else rm,
                           mod=1 if mem else 3,disp=b"\x03" if mem else b"",imm=imm)
        cpu=cpu_for(instruction+b"\xf4",b"xyz"+data.to_bytes(8,"little"))
        cpu.regs.update(initial)
        if mem:
            cpu.regs["rax"]=DATA
        before=dict(cpu.regs)
        cpu.flags.update({k:bool((imm>>i)&1) for i,k in enumerate(cpu.flags)})
        flags=dict(cpu.flags)
        vectors=(dict(cpu.xmm),list(cpu.ymm_high))
        select(cpu,backend)
        try:
            self.assertEqual(cpu.run(10),2)
            self.assertEqual(cpu.regs,expected_registers(before,form[3],width,dest,other,data,imm),
                             (backend,form,width,dest,other,rm,mem))
            self.assertEqual(cpu.flags,flags)
            self.assertEqual((dict(cpu.xmm),list(cpu.ymm_high)),vectors)
            if backend=="jit":self.assertEqual(cpu.jit_runner.fallbacks,0)
            if backend=="native":self.assertEqual(cpu.native_runner.fallbacks,0)
        finally:
            if cpu.native_runner is not None:cpu.native_runner.close()

    def test_seeded_register_and_unaligned_memory_all_forms(self):
        for backend,form,width in itertools.product(backends(),FORMS,(32,64)):
            for a,b,c,imm in inputs(width):
                initial={"r9":0xcafe0123456789ab,"r10":b,"r11":a,"rdx":c}
                other=0 if form[3]=="rorx" else 10
                for mem in (False,True):
                    self.run_case(backend,form,width,9,other,11,initial,mem=mem,imm=imm)

    def test_aliases_and_implicit_rdx_snapshot(self):
        rng=random.Random(0x6f6)
        for backend,form,width in itertools.product(backends(),FORMS,(32,64)):
            for dest,other,rm in ((9,9,11),(9,10,9),(9,9,9),(2,10,11),
                                  (9,2,2),(2,2,2),(2,10,2),(9,10,10)):
                if form[3]=="rorx":other=0
                initial={r:rng.getrandbits(64) for r in ("rdx","r9","r10","r11")}
                self.run_case(backend,form,width,dest,other,rm,initial,imm=71)
        # Identical MULX destinations retain high, not low (including W=0).
        for backend,width in itertools.product(backends(),(32,64)):
            self.run_case(backend,FORMS[5],width,9,9,11,
                          {"rdx":2**64-1,"r9":0,"r11":2**64-1})

    def test_exact_rip_relative_and_sib_spans_before_publication(self):
        for backend,form,width in itertools.product(backends(),FORMS,(32,64)):
            other=0 if form[3]=="rorx" else 10
            size=width//8
            prefix=encode(form,width,9,other,5,mod=0,disp=bytes(4),imm=173)
            rip=encode(form,width,9,other,5,mod=0,
                       disp=struct.pack("<i",DATA+5-CODE-len(prefix)),imm=173)
            sib=encode(form,width,9,other,4,mod=1,disp=b"\x88\x01",imm=173)
            for insn in (rip,sib):
                for missing in range(size+1):
                    data=b"\xff"*size
                    cpu=cpu_for(insn+b"\xf4",b"abcde"+data[:size-missing],5+size-missing)
                    cpu.regs.update(rcx=1,r9=0xdeadbeefdeadbeef,r10=0x1122334455667788,rdx=0xffffffffffffffff)
                    before=dict(cpu.regs);flags=dict(cpu.flags)
                    select(cpu,backend)
                    try:
                        if missing:
                            with self.assertRaises(MemoryFault):cpu.run(10)
                            self.assertEqual(cpu.regs,before)
                        else:
                            self.assertEqual(cpu.run(10),2)
                            self.assertEqual(cpu.regs,expected_registers(before,form[3],width,9,other,
                                                                            int.from_bytes(data,"little"),173))
                        self.assertEqual(cpu.flags,flags)
                    finally:
                        if cpu.native_runner is not None:cpu.native_runner.close()

    def test_reserved_fields_and_truncated_immediate(self):
        for backend,width in itertools.product(backends(),(32,64)):
            invalid=[]
            for form in FORMS:
                other=0 if form[3]=="rorx" else 10
                invalid.append(encode(form,width,9,other,0,mod=0,length=1))
            for other in range(1,16):
                invalid.append(encode(FORMS[-1],width,9,other,0,mod=0))
            for op,pp in ((0xf5,1),(0xf6,1),(0xf6,2)):
                invalid.append(encode((2,pp,op,"reserved"),width,9,10,0,mod=0))
            for insn in invalid:
                cpu=cpu_for(insn+b"\xf4");cpu.regs["rax"]=0xdead0000
                before=dict(cpu.regs);flags=dict(cpu.flags)
                select(cpu,backend)
                try:
                    with self.assertRaises(UnsupportedInstruction):cpu.run(10)
                    self.assertEqual(cpu.regs,before)
                    self.assertEqual(cpu.flags,flags)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
            insn=encode(FORMS[-1],width,9,0,11,imm=7)[:-1]
            mem=Memory();mem.map(CODE,len(insn),"rx",insn)
            cpu=CPU(mem,rip=CODE);before=dict(cpu.regs);flags=dict(cpu.flags)
            select(cpu,backend)
            try:
                with self.assertRaises(MemoryFault):cpu.run(10)
                self.assertEqual(cpu.regs,before);self.assertEqual(cpu.flags,flags)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()

    def test_python_jit_never_reenters_vex_decoder(self):
        for form,width in itertools.product(FORMS,(32,64)):
            other=0 if form[3]=="rorx" else 10
            cpu=cpu_for(encode(form,width,9,other,11,imm=255)+b"\xf4")
            cpu.regs.update(r11=0x81ff00fedcba9876,r10=33,rdx=5)
            before=dict(cpu.regs)
            select(cpu,"jit")
            def forbidden(*args):
                self.fail("BMI2 operands were not decoded into the block")
            cpu._step_vex=forbidden
            cpu.run(10)
            self.assertEqual(cpu.regs,expected_registers(before,form[3],width,9,other,before["r11"],255))
            self.assertEqual(cpu.jit_runner.fallbacks,0)

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 BMI2 oracle unavailable")
    def test_real_bmi2_registers_and_flags(self):
        asm=[".text",".globl products","products:"]
        data,expected=bytearray(),bytearray()
        for form,width in itertools.product(FORMS,(32,64)):
            kind=form[3]
            for a,b,c,imm in inputs(width):
                for alias in ((False,True) if kind=="mulx" else (False,)):
                    other=0 if kind=="rorx" else 9 if alias else 10
                    at=len(data);data+=struct.pack("<4Q",a,b,c,0xcafe0123456789ab)
                    initial={r:v for r,v in (("r9",0xcafe0123456789ab),("r10",b),("r11",a),
                                              ("rdx",c),("rax",0))}
                    want=expected_registers(initial,kind,width,9,other,a,imm)
                    out=len(expected);expected+=struct.pack("<QQQ",want["r9"],want["r10"],0)
                    insn=encode(form,width,9,other,11,imm=imm)
                    asm.extend((f"mov {at}(%rdi), %r11",f"mov {at+8}(%rdi), %r10",
                                f"mov {at+16}(%rdi), %rdx",f"mov {at+24}(%rdi), %r9",
                                "cmp %r11, %r10","pushfq","pop %r8",
                                ".byte "+",".join(str(v) for v in insn),
                                "pushfq","pop %rax","xor %r8, %rax","and $0x8c5, %eax",
                                f"mov %r9, {out}(%rsi)",f"mov %r10, {out+8}(%rsi)",
                                f"mov %rax, {out+16}(%rsi)"))
        asm.extend(("ret",'.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,expected,"bmi2")
