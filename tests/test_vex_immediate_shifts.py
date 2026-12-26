"""AVX/AVX2 shift groups use a register source and VEX.vvvv destination."""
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

FORMS = ((0x71,2,16,"right"),(0x71,4,16,"arith"),(0x71,6,16,"left"),
         (0x72,2,32,"right"),(0x72,4,32,"arith"),(0x72,6,32,"left"),
         (0x73,2,64,"right"),(0x73,6,64,"left"),(0x73,3,128,"right"),(0x73,7,128,"left"))


def reference(form, source, width, count):
    _,_,bits,kind=form
    count=count*8 if bits==128 else count
    step=bits//8
    out=[]
    for i in range(0,width,step):
        n=int.from_bytes(source[i:i+step],"little",signed=kind=="arith")
        value=n*2**count if kind=="left" else n//2**count
        out.append((value%2**bits).to_bytes(step,"little"))
    return b"".join(out)+bytes(32-width)


def encode(form,width,dst,src,count,*,w=0,short=False):
    opcode,extension,*_=form
    second=(w<<7)|((~dst&15)<<3)|(4 if width==32 else 0)|1
    if short:
        assert src<8 and not w
        prefix=bytes((0xc5,second|0x80))
    else:
        prefix=bytes((0xc4,0xe1 if src<8 else 0xc1,second))
    return prefix+bytes((opcode,0xc0|(extension<<3)|(src&7),count))


def inputs(form):
    rng=random.Random(form[0]*16+form[1])
    bits=form[2];step=bits//8
    edge=(0,1,(1<<(bits-1))-1,1<<(bits-1),(1<<(bits-1))+1,(1<<bits)-1)
    for count in range(256):
        if count%3:
            raw=b"".join(edge[(count+i*3)%len(edge)].to_bytes(step,"little")
                         for i in range(32//step))
        else:
            raw=rng.randbytes(32)
        yield count,raw


def program(form,width,batch):
    code=bytearray()
    for i,(count,_) in enumerate(batch):
        offset=struct.pack("<I",i*32)
        code+=bytes.fromhex("c4617c10b8")+offset # vmovups ymm15,[rax+i]
        code+=bytes.fromhex("c4617c1088")+offset # vmovups ymm9,[rax+i]
        code+=encode(form,width,9,15,count,w=count%2)
        code+=bytes.fromhex("c4617c118a")+struct.pack("<I",i*96)
        code+=bytes.fromhex("c4617c11ba")+struct.pack("<I",i*96+32)
        code+=encode(form,width,15,15,count,w=(count+1)%2)
        code+=bytes.fromhex("c4617c11ba")+struct.pack("<I",i*96+64)
    return bytes(code)+b"\xf4"


class VexImmediateShiftsTests(unittest.TestCase):
    def test_all_counts_both_widths_aliases_and_preserved_source(self):
        for backend in backends():
            for form in FORMS:
                cases=list(inputs(form))
                for width in (16,32):
                    for start in range(0,len(cases),32):
                        batch=cases[start:start+32]
                        cpu=cpu_for(program(form,width,batch),b"".join(raw for _,raw in batch))
                        flags=dict(cpu.flags)
                        select(cpu,backend)
                        try:
                            self.assertEqual(cpu.run(1000),7*len(batch)+1)
                            expected=b"".join(reference(form,raw,width,n)+raw+reference(form,raw,width,n)
                                              for n,raw in batch)
                            self.assertEqual(cpu.memory.read(OUTPUT,len(expected)),expected,
                                             (backend,form,width,start))
                            self.assertEqual(cpu.flags,flags)
                            if backend=="jit":self.assertEqual(cpu.jit_runner.fallbacks,0)
                            elif backend=="native":self.assertEqual(cpu.native_runner.fallbacks,0)
                        finally:
                            if cpu.native_runner is not None:cpu.native_runner.close()

    def test_short_prefix_and_nonalias_high_destination(self):
        raw=bytes(range(32))
        for backend,form,width,dst in itertools.product(backends(),FORMS,(16,32),(0,15)):
            cpu=cpu_for(encode(form,width,dst,3,7,short=True)+b"\xf4")
            cpu.xmm["xmm3"]=int.from_bytes(raw[:16],"little")
            cpu.ymm_high[3]=int.from_bytes(raw[16:],"little")
            cpu.xmm[f"xmm{dst}"]=HIGH;cpu.ymm_high[dst]=HIGH
            flags=dict(cpu.flags)
            select(cpu,backend)
            try:
                self.assertEqual(cpu.run(10),2)
                self.assertEqual(cpu.xmm[f"xmm{dst}"].to_bytes(16,"little")+
                                 cpu.ymm_high[dst].to_bytes(16,"little"),
                                 reference(form,raw,width,7))
                self.assertEqual(cpu.xmm["xmm3"].to_bytes(16,"little")+
                                 cpu.ymm_high[3].to_bytes(16,"little"),raw)
                self.assertEqual(cpu.flags,flags)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()

    def reject(self,backend,code,*,mapped):
        cpu=cpu_for(code+b"\xf4",bytes(range(32)))
        cpu.regs["rax"]=DATA if mapped else 0xdead0000
        cpu.xmm["xmm9"]=HIGH;cpu.ymm_high[9]=HIGH
        cpu.xmm["xmm15"]=HIGH;cpu.ymm_high[15]=HIGH
        before=dict(cpu.xmm),dict(cpu.ymm_high),dict(cpu.flags)
        select(cpu,backend)
        try:
            with self.assertRaises(UnsupportedInstruction):
                cpu.run(10)
            self.assertEqual((dict(cpu.xmm),dict(cpu.ymm_high),dict(cpu.flags)),before)
        finally:
            if cpu.native_runner is not None:cpu.native_runner.close()

    def test_all_memory_forms_are_invalid_before_data_access(self):
        for backend,form,width,mapped in itertools.product(backends(),FORMS,(16,32),(False,True)):
            ins=encode(form,width,9,0,1)
            ext=form[1]<<3
            # All three memory ModRM modes plus SIB and RIP-relative.
            for rm,disp in ((ext,b""),(ext|0x40,b"\0"),(ext|0x80,bytes(4)),
                           (ext|4,b"\x20"),(ext|5,struct.pack("<i",DATA-(CODE+10)))):
                self.reject(backend,ins[:4]+bytes((rm,))+disp+b"\x01",mapped=mapped)

    def test_reserved_group_extensions(self):
        accepted={(op,ext) for op,ext,_,_ in FORMS}
        for backend,op,ext,width in itertools.product(backends(),(0x71,0x72,0x73),range(8),(16,32)):
            if (op,ext) in accepted:continue
            for w in (0,1):
                form=(op,ext,64,"arith")
                self.reject(backend,encode(form,width,9,15,7,w=w),mapped=True)

    def test_python_jit_valid_groups_do_not_reenter_byte_decoder(self):
        for form,width in itertools.product(FORMS,(16,32)):
            raw=bytes(range(32))
            cpu=cpu_for(encode(form,width,9,15,15)+b"\xf4")
            cpu.xmm["xmm15"]=int.from_bytes(raw[:16],"little")
            cpu.ymm_high[15]=int.from_bytes(raw[16:],"little")
            select(cpu,"jit")
            def forbidden(*_args):
                self.fail("compiled immediate shift reentered the VEX byte decoder")
            cpu._step_vex=forbidden
            try:
                self.assertEqual(cpu.run(10),2)
                self.assertEqual(cpu.jit_runner.fallbacks,0)
                self.assertEqual(cpu.xmm["xmm9"].to_bytes(16,"little")+
                                 cpu.ymm_high[9].to_bytes(16,"little"),
                                 reference(form,raw,width,15))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 AVX2 oracle unavailable")
    def test_real_avx2_encodings_for_every_count(self):
        asm=[".text",".globl products","products:"]
        data,expected=bytearray(),bytearray()
        for form,width in itertools.product(FORMS,(16,32)):
            for count,raw in inputs(form):
                a,b=len(data),len(expected)
                data+=raw
                want=reference(form,raw,width,count)
                expected+=want+raw+want
                first=encode(form,width,9,15,count,w=count%2)
                alias=encode(form,width,15,15,count,w=(count+1)%2)
                asm.extend((f"vmovups {a}(%rdi), %ymm15",f"vmovups {a}(%rdi), %ymm9",
                            ".byte "+",".join(hex(v) for v in first),f"vmovups %ymm9,{b}(%rsi)",
                            f"vmovups %ymm15,{b+32}(%rsi)",".byte "+",".join(hex(v) for v in alias),
                            f"vmovups %ymm15,{b+64}(%rsi)"))
        asm.extend(("vzeroupper","ret",'.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,expected,"avx2")
