"""SSE4.1/4.2 arithmetic, comparisons and narrowing through four paths."""
import itertools
import platform
import shutil
import struct
import sys
import unittest

from tests.test_sse_compare import CODE, DATA, OUTPUT, HIGH, cpu_for, select
from tests.test_ssse3_horizontal import encoded, pairs, vex_vectors
from tests import test_ssse3_horizontal
from xpider_emu import codegen
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault
from xpider_emu.native import load_library

FORMS = (
    (0x38,8,True,False,"pminsb"), (0x39,32,True,False,"pminsd"),
    (0x3a,16,False,False,"pminuw"), (0x3b,32,False,False,"pminud"),
    (0x3c,8,True,True,"pmaxsb"), (0x3d,32,True,True,"pmaxsd"),
    (0x3e,16,False,True,"pmaxuw"), (0x3f,32,False,True,"pmaxud"),
    (0x40,32,False,False,"pmulld"),
    (0x28,32,True,False,"pmuldq"), (0x29,64,False,False,"pcmpeqq"),
    (0x37,64,True,False,"pcmpgtq"), (0x2b,32,True,False,"packusdw"),
)


def result(form,a,b):
    opcode,bits,signed,maximum,_ = form
    if opcode==0x28:
        return b"".join((int.from_bytes(a[i:i+4],"little",signed=True)
                         *int.from_bytes(b[i:i+4],"little",signed=True)).to_bytes(8,"little",signed=True)
                        for i in (0,8))
    if opcode==0x2b:
        return b"".join(max(0,min(65535,int.from_bytes(v[i:i+4],"little",signed=True))).to_bytes(2,"little")
                        for v in (a,b) for i in range(0,16,4))
    width=bits//8
    out=[]
    for i in range(0,16,width):
        x=int.from_bytes(a[i:i+width],"little",signed=signed)
        y=int.from_bytes(b[i:i+width],"little",signed=signed)
        if opcode in (0x29,0x37):
            value=(1<<bits)-1 if (x==y if opcode==0x29 else x>y) else 0
        else:
            value=x*y if opcode==0x40 else (max(x,y) if maximum else min(x,y))
        out.append((value % (1<<bits)).to_bytes(width,"little"))
    return b"".join(out)


def backends():
    yield "interpreter"
    yield "jit"
    if load_library() is not None: yield "native"
    if codegen.available(): yield "block"


def directed_vectors(bits):
    # All cross-pairs of sign-boundary and low-product carry patterns,
    # including distinct lanes around the edge instead of splatted vectors.
    width=bits//8
    sign=1<<(bits-1); mask=(1<<bits)-1
    edge=[0,1,2,sign-2,sign-1,sign,sign+1,mask-1,mask]
    if bits==32:
        edge.extend((0xffff,0x10000,0x10001,0x10000001,0xfffeffff))
    if bits==64:
        edge.extend((0xffffffff,0x100000000,0x100000001,
                     0xffffffff00000000,0x80000000ffffffff))
    values=list(itertools.product(edge,repeat=2))
    values += [(0,0)]*(-len(values)%(16//width))
    return [(b"".join(a.to_bytes(width,"little") for a,b in batch),
             b"".join(b.to_bytes(width,"little") for a,b in batch))
            for i in range(0,len(values),16//width)
            for batch in (values[i:i+16//width],)]


def vex_cases(form):
    vectors=vex_vectors()
    if form[0] in (0x28,0x29,0x2b,0x37):
        directed=directed_vectors(form[1])
        vectors += [(a+directed[-i-1][1],b+directed[-i-1][0])
                    for i,(a,b) in enumerate(directed)]
    return vectors


class SSE41ExtremaTests(unittest.TestCase):
    def check_batch(self,backend,form,batch):
        expected=b"".join(result(form,a,b)*2+result(form,b,b) for a,b in batch)
        cpu=cpu_for(encoded(form[0],batch),b"".join(a+b for a,b in batch))
        flags=dict(cpu.flags); select(cpu,backend)
        try:
            steps=len(batch)*9+1
            self.assertEqual(cpu.run(1000),steps)
            self.assertEqual(cpu.memory.read(OUTPUT,len(expected)),expected,(backend,form))
            self.assertEqual(cpu.flags,flags)
            self.assertEqual((cpu.ymm_high[9],cpu.ymm_high[15]),(HIGH,HIGH))
            if backend=="jit": self.assertEqual(cpu.jit_runner.fallbacks,0)
            elif backend=="native": self.assertEqual(cpu.native_runner.fallbacks,0)
            elif backend=="block":
                self.assertEqual(cpu.native_runner.fallbacks,1)
                self.assertEqual(cpu.native_runner.executed,steps-1)
        finally:
            if cpu.native_runner is not None: cpu.native_runner.close()

    def check_backend(self,backend):
        for form in FORMS:
            vectors=pairs()+directed_vectors(form[1])
            for i in range(0,len(vectors),64):
                self.check_batch(backend,form,vectors[i:i+64])

    def test_interpreter_and_python_jit(self):
        for backend in ("interpreter","jit"): self.check_backend(backend)

    @unittest.skipIf(load_library() is None,"native core not built")
    def test_direct_native(self):
        self.check_backend("native")

    @unittest.skipUnless(codegen.available(),"native block emitter unavailable")
    def test_emitted_blocks(self):
        self.check_backend("block")

    def test_every_signed_byte_pair(self):
        vectors=[(bytes([a])*16,bytes(range(b,b+16)))
                 for a in range(256) for b in range(0,256,16)]
        for form in (FORMS[0],FORMS[4]):
            for backend in backends():
                for i in range(0,len(vectors),64):
                    self.check_batch(backend,form,vectors[i:i+64])

    def test_rip_sib_short_memory_and_reserved_prefix(self):
        for form in FORMS:
            opcode=form[0]
            a,b=pairs()[53]
            rip=bytes((0x66,0x4c,0x0f,0x38,opcode,0x0d))+struct.pack("<i",DATA+3-(CODE+10))
            sib=bytes((0x66,0x4e,0x0f,0x38,opcode,0x4c,0x80,0x10))
            for backend in backends():
                for code,pad in ((rip,3),(sib,28)):
                    for missing in (0,1):
                        cpu=cpu_for(code+b"\xf4",bytes(pad)+b[:16-missing],pad+16-missing)
                        cpu.regs["r8"]=3; cpu.xmm["xmm9"]=int.from_bytes(a,"little")
                        flags=dict(cpu.flags); select(cpu,backend)
                        try:
                            if missing:
                                with self.assertRaises(MemoryFault): cpu.run(10)
                            else:
                                self.assertEqual(cpu.run(10),2)
                            self.assertEqual(cpu.xmm["xmm9"].to_bytes(16,"little"),
                                             a if missing else result(form,a,b))
                            self.assertEqual(cpu.ymm_high[9],HIGH)
                            self.assertEqual(cpu.flags,flags)
                        finally:
                            if cpu.native_runner is not None: cpu.native_runner.close()
                for prefix in (b"",b"\xf2",b"\xf3"):
                    cpu=cpu_for(prefix+bytes((0x45,0x0f,0x38,opcode,0xcf,0xf4)),b"")
                    cpu.xmm["xmm9"]=HIGH; select(cpu,backend)
                    try:
                        with self.assertRaises(UnsupportedInstruction): cpu.run(10)
                        self.assertEqual(cpu.xmm["xmm9"],HIGH)
                    finally:
                        if cpu.native_runner is not None: cpu.native_runner.close()

    def test_vex_register_memory_alias_and_upper_lane(self):
        for form in FORMS:
            for a,b in vex_cases(form):
                full=result(form,a[:16],b[:16])+result(form,a[16:],b[16:])
                for width,rm in itertools.product((16,32),(0xc2,0x00,0xd2,0xca)):
                    dst=(rm>>3)&7
                    code=bytes((0xc4,0xe2,0x71|(4 if width==32 else 0),form[0],rm,0xf4))
                    for backend in backends():
                        cpu=cpu_for(code,b)
                        for i,value in ((1,a),(2,b)):
                            cpu.xmm[f"xmm{i}"]=int.from_bytes(value[:16],"little")
                            cpu.ymm_high[i]=int.from_bytes(value[16:],"little")
                        cpu.ymm_high[0]=HIGH
                        flags=dict(cpu.flags); select(cpu,backend)
                        try:
                            self.assertEqual(cpu.run(10),2)
                            got=cpu.xmm[f"xmm{dst}"].to_bytes(16,"little")+cpu.ymm_high[dst].to_bytes(16,"little")
                            self.assertEqual(got,full if width==32 else full[:16]+bytes(16))
                            self.assertEqual(cpu.flags,flags)
                            if backend=="native": self.assertEqual(cpu.native_runner.fallbacks,0)
                        finally:
                            if cpu.native_runner is not None: cpu.native_runner.close()

    def test_new_vex_forms_check_full_span_and_ignore_w(self):
        for form in FORMS[-4:]:
            a,b=vex_cases(form)[-1]
            for width,w,missing in itertools.product((16,32),(0,128),(0,1)):
                code=bytes((0xc4,0xe2,0x71|w|(4 if width==32 else 0),form[0],0x00,0xf4))
                full=result(form,a[:16],b[:16])+result(form,a[16:],b[16:])
                for backend in backends():
                    cpu=cpu_for(code,b[:width-missing],width-missing)
                    cpu.xmm["xmm1"]=int.from_bytes(a[:16],"little")
                    cpu.ymm_high[1]=int.from_bytes(a[16:],"little")
                    cpu.xmm["xmm0"]=HIGH
                    cpu.ymm_high[0]=HIGH
                    flags=dict(cpu.flags); select(cpu,backend)
                    try:
                        if missing:
                            with self.assertRaises(MemoryFault): cpu.run(10)
                            wanted=HIGH.to_bytes(16,"little")*2
                        else:
                            self.assertEqual(cpu.run(10),2)
                            wanted=full if width==32 else full[:16]+bytes(16)
                        self.assertEqual(cpu.xmm["xmm0"].to_bytes(16,"little")
                                         +cpu.ymm_high[0].to_bytes(16,"little"),wanted)
                        self.assertEqual(cpu.flags,flags)
                    finally:
                        if cpu.native_runner is not None: cpu.native_runner.close()

    @unittest.skipUnless(codegen.available(),"native block emitter unavailable")
    def test_ir_strict_kind_and_operand_fields(self):
        for kind in range(129,142):
            raw=codegen.xmm_alu(kind,9,src=15)
            mem=codegen.xmm_alu(kind,9,base=0)
            for bad in ((*raw[:4],128<<16),(*raw[:4],142<<16),(*raw[:4],144<<16),
                        (*raw[:4],257<<16),(raw[0],16,*raw[2:]),
                        (raw[0],raw[1],16,*raw[3:]),(raw[0]|codegen.WIDTH_32,*raw[1:]),
                        (*raw[:3],1,raw[4]),(*mem[:4],mem[4]|0x4000)):
                with self.assertRaises(codegen.BlockRejected): codegen.compile_block([bad])

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 SSE4.1 oracle unavailable")
    def test_host_sse41(self):
        self.host_legacy(tuple(f for f in FORMS if f[0]!=0x37),"sse4.1")

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 SSE4.2 oracle unavailable")
    def test_host_sse42_qword(self):
        self.host_legacy(tuple(f for f in FORMS if f[0]==0x37),"sse4.2")

    def host_legacy(self,forms,feature):
        asm=[".text",".globl products","products:"]
        data,expected=bytearray(),bytearray()
        for form in forms:
            mnemonic=form[-1]
            for a,b in pairs()+directed_vectors(form[1]):
                at,out=len(data),len(expected); data+=a+b
                expected+=result(form,a,b)*2+result(form,b,b)
                asm.extend((f"movups {at}(%rdi), %xmm9",f"movups {at+16}(%rdi), %xmm15",
                            f"{mnemonic} %xmm15, %xmm9",f"movups %xmm9, {out}(%rsi)",
                            f"movups {at}(%rdi), %xmm9",f"{mnemonic} {at+16}(%rdi), %xmm9",
                            f"movups %xmm9, {out+16}(%rsi)",
                            f"{mnemonic} %xmm15, %xmm15",f"movups %xmm15, {out+32}(%rsi)"))
        asm.extend(("ret",'.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,expected,feature)

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 AVX2 oracle unavailable")
    def test_host_avx2(self):
        asm=[".text",".globl products","products:"]
        data,expected=bytearray(),bytearray()
        for form in FORMS:
            mnemonic="v"+form[-1]
            for a,b in vex_cases(form):
                at,out=len(data),len(expected); data+=a+b
                full=result(form,a[:16],b[:16])+result(form,a[16:],b[16:])
                expected+=(full[:16]+bytes(16))*2+full*2
                asm.extend((f"vmovups {at}(%rdi), %ymm1",f"vmovups {at+32}(%rdi), %ymm2",
                            f"{mnemonic} %xmm2, %xmm1, %xmm0",f"vmovups %ymm0, {out}(%rsi)",
                            f"{mnemonic} {at+32}(%rdi), %xmm1, %xmm0",f"vmovups %ymm0, {out+32}(%rsi)",
                            f"{mnemonic} %ymm2, %ymm1, %ymm0",f"vmovups %ymm0, {out+64}(%rsi)",
                            f"{mnemonic} {at+32}(%rdi), %ymm1, %ymm0",f"vmovups %ymm0, {out+96}(%rsi)"))
        asm.extend(("vzeroupper","ret",'.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,expected,"avx2")


if __name__=="__main__": unittest.main()
