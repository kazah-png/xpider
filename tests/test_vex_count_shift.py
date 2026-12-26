"""AVX/AVX2 uniform packed counts are always unsigned XMM or m128."""
import itertools
import platform
import random
import shutil
import struct
import sys
import unittest

from tests.test_sse_compare import CODE, DATA, OUTPUT, HIGH, cpu_for, select
from tests.test_sse_count_shift import CASES, U64, reference as ref128
from tests.test_sse41_extrema import backends
from tests import test_ssse3_horizontal
from xpider_emu.memory import MemoryFault


def reference(bits,kind,a,b,width):
    return b"".join(ref128(bits,kind,a[i:i+16],b) for i in range(0,width,16))+bytes(32-width)


def encode(op,width,dst,src,count,*,w=0,mod=3,disp=b"",short=False):
    first=(0 if dst&8 else 0x80)|0x40|(0 if count&8 else 0x20)|1
    second=(w<<7)|((~src&15)<<3)|(4 if width==32 else 0)|1
    if short:
        assert count<8 and not w
        prefix=bytes((0xc5,(first&0x80)|second))
    else:
        prefix=bytes((0xc4,first,second))
    return prefix+bytes((op,(mod<<6)|((dst&7)<<3)|(count&7)))+disp


def inputs(bits):
    rng=random.Random(0xD1300+bits)
    counts=list(range(81))+[127,255,256,257,65536,1<<32,(1<<32)+1,1<<63,U64]
    edge=(0,1,(1<<(bits-1))-1,1<<(bits-1),(1<<bits)-1)
    for count,pattern in itertools.product(counts,range(3)):
        step=bits//8
        data=(b"".join(edge[(pattern+i)%len(edge)].to_bytes(step,"little")
                       for i in range(32//step)) if pattern<2 else rng.randbytes(32))
        raw_count=count.to_bytes(8,"little")+rng.randbytes(24)
        yield data,raw_count


def program(op,width,batch):
    code=bytearray()
    for i,(_,_) in enumerate(batch):
        a,b=i*64,i*64+32
        d=i*128
        # Independent vector source & count, with both upper halves dirty.
        code+=bytes.fromhex("c4617c10b8")+struct.pack("<I",a) # ymm15
        code+=bytes.fromhex("c4617c10b0")+struct.pack("<I",b) # ymm14
        code+=encode(op,width,9,15,14,w=i%2)
        code+=bytes.fromhex("c4617c118a")+struct.pack("<I",d)
        code+=encode(op,width,9,15,0,mod=2,disp=struct.pack("<I",b),w=(i+1)%2)
        code+=bytes.fromhex("c4617c118a")+struct.pack("<I",d+32)
        # Destination aliases count, then destination aliases source.
        code+=encode(op,width,14,15,14)
        code+=bytes.fromhex("c4617c11b2")+struct.pack("<I",d+64)
        code+=encode(op,width,15,15,0,mod=2,disp=struct.pack("<I",b))
        code+=bytes.fromhex("c4617c11ba")+struct.pack("<I",d+96)
    return bytes(code)+b"\xf4"


class VexCountShiftTests(unittest.TestCase):
    def test_all_forms_both_widths_register_memory_and_aliases(self):
        for backend,(op,bits,kind,_),width in itertools.product(backends(),CASES,(16,32)):
            cases=list(inputs(bits))
            for start in range(0,len(cases),24):
                batch=cases[start:start+24]
                cpu=cpu_for(program(op,width,batch),b"".join(a+b for a,b in batch))
                flags=dict(cpu.flags)
                select(cpu,backend)
                try:
                    self.assertEqual(cpu.run(1000),10*len(batch)+1)
                    expected=b"".join(reference(bits,kind,a,b,width)*4 for a,b in batch)
                    self.assertEqual(cpu.memory.read(OUTPUT,len(expected)),expected,(backend,op,width,start))
                    self.assertEqual(cpu.flags,flags)
                    if backend=="jit":self.assertEqual(cpu.jit_runner.fallbacks,0)
                    elif backend=="native":self.assertEqual(cpu.native_runner.fallbacks,0)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()

    def test_short_prefix_all_aliased_and_nonaliased_source(self):
        raw=bytes(range(32))
        count=bytes(8)+b"!"*24
        for backend,(op,bits,kind,_),width in itertools.product(backends(),CASES,(16,32)):
            for dst,src,cnt in ((15,3,2),(3,3,3)):
                cpu=cpu_for(encode(op,width,dst,src,cnt,short=True)+b"\xf4")
                for reg,a in ((src,raw),(cnt,count if cnt!=src else raw)):
                    cpu.xmm[f"xmm{reg}"]=int.from_bytes(a[:16],"little")
                    cpu.ymm_high[reg]=int.from_bytes(a[16:],"little")
                flags=dict(cpu.flags)
                select(cpu,backend)
                try:
                    self.assertEqual(cpu.run(10),2)
                    actual=cpu.xmm[f"xmm{dst}"].to_bytes(16,"little")+cpu.ymm_high[dst].to_bytes(16,"little")
                    self.assertEqual(actual,reference(bits,kind,raw,count if cnt!=src else raw,width))
                    if dst!=src:
                        self.assertEqual(cpu.xmm[f"xmm{src}"].to_bytes(16,"little")+
                                         cpu.ymm_high[src].to_bytes(16,"little"),raw)
                        self.assertEqual(cpu.xmm[f"xmm{cnt}"].to_bytes(16,"little")+
                                         cpu.ymm_high[cnt].to_bytes(16,"little"),count)
                    self.assertEqual(cpu.flags,flags)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()

    def test_exact_m128_count_unaligned_rip_relative_and_sib(self):
        raw=bytes(range(32))
        count=(5).to_bytes(8,"little")+b"!"*8
        for backend,(op,bits,kind,_),width in itertools.product(backends(),CASES,(16,32)):
            rip=encode(op,width,9,15,5,mod=0,disp=struct.pack("<i",DATA+1-(CODE+9)))
            sib=encode(op,width,9,15,4,mod=1,disp=b"\x80\x02") # [rax+rax*4+2]
            for ins,pad,rax in ((rip,1,DATA),(sib,1,DATA//5)):
                cpu=cpu_for(ins+b"\xf4",bytes(pad)+count,pad+16)
                cpu.regs["rax"]=rax
                cpu.xmm["xmm15"]=int.from_bytes(raw[:16],"little")
                cpu.ymm_high[15]=int.from_bytes(raw[16:],"little")
                select(cpu,backend)
                try:
                    self.assertEqual(cpu.run(10),2)
                    self.assertEqual(cpu.xmm["xmm9"].to_bytes(16,"little")+
                                     cpu.ymm_high[9].to_bytes(16,"little"),reference(bits,kind,raw,count,width))
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()

    def test_short_count_fault_preserves_vectors_and_flags(self):
        for backend,(op,_,_,_),width in itertools.product(backends(),CASES,(16,32)):
            for length in (8,15):
                cpu=cpu_for(encode(op,width,9,15,0,mod=0)+b"\xf4",bytes(length),length)
                cpu.xmm["xmm9"]=HIGH;cpu.xmm["xmm15"]=HIGH
                before=dict(cpu.xmm),dict(cpu.ymm_high),dict(cpu.flags)
                select(cpu,backend)
                try:
                    with self.assertRaises(MemoryFault):cpu.run(10)
                    self.assertEqual((dict(cpu.xmm),dict(cpu.ymm_high),dict(cpu.flags)),before)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()

    def test_python_jit_compiles_without_vex_byte_decoder(self):
        for (op,bits,kind,_),width in itertools.product(CASES,(16,32)):
            raw=bytes(range(32));count=(3).to_bytes(8,"little")+bytes(8)
            cpu=cpu_for(encode(op,width,9,15,0,mod=0)+b"\xf4",count,16)
            cpu.xmm["xmm15"]=int.from_bytes(raw[:16],"little")
            cpu.ymm_high[15]=int.from_bytes(raw[16:],"little")
            select(cpu,"jit")
            def forbidden(*_args):
                self.fail("compiled count shift reentered the VEX byte decoder")
            cpu._step_vex=forbidden
            self.assertEqual(cpu.run(10),2)
            self.assertEqual(cpu.jit_runner.fallbacks,0)
            self.assertEqual(cpu.xmm["xmm9"].to_bytes(16,"little")+
                             cpu.ymm_high[9].to_bytes(16,"little"),reference(bits,kind,raw,count,width))

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 AVX2 oracle unavailable")
    def test_real_avx2_encodings_and_memory_counts(self):
        asm=[".text",".globl products","products:"]
        data,expected=bytearray(),bytearray()
        for (op,bits,kind,_),width in itertools.product(CASES,(16,32)):
            for a,b in inputs(bits):
                offset,d=len(data),len(expected)
                data+=a+b
                expected+=reference(bits,kind,a,b,width)*2
                reg=encode(op,width,9,15,14,w=offset//64%2)
                mem=encode(op,width,9,15,7,mod=2,disp=struct.pack("<I",offset+32))
                asm.extend((f"vmovups {offset}(%rdi), %ymm15",
                            f"vmovups {offset+32}(%rdi), %ymm14",
                            ".byte "+",".join(hex(v) for v in reg),f"vmovups %ymm9,{d}(%rsi)",
                            ".byte "+",".join(hex(v) for v in mem),f"vmovups %ymm9,{d+32}(%rsi)"))
        asm.extend(("vzeroupper","ret",'.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,expected,"avx2")


if __name__=="__main__":
    unittest.main()
