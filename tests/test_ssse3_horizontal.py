"""Horizontal and mixed-sign SSSE3 arithmetic and byte shuffles with host oracles."""
import itertools
import platform
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_sse_compare import CODE, DATA, OUTPUT, HIGH, cpu_for, select
from xpider_emu import codegen
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault
from xpider_emu.native import load_library

FORMS = ((1,16,False,False,"phaddw"), (2,32,False,False,"phaddd"),
         (3,16,False,True,"phaddsw"), (5,16,True,False,"phsubw"),
         (6,32,True,False,"phsubd"), (7,16,True,True,"phsubsw"),
         (0,8,False,False,"pshufb"), (0x1c,8,False,False,"pabsb"),
         (0x1d,16,False,False,"pabsw"), (0x1e,32,False,False,"pabsd"),
         (8,8,False,False,"psignb"), (9,16,False,False,"psignw"),
         (10,32,False,False,"psignd"), (11,16,False,False,"pmulhrsw"),
         (4,16,False,True,"pmaddubsw"))


def result(form,a,b):
    opcode,bits,subtract,saturate,_ = form
    if opcode in (0x1c,0x1d,0x1e):
        width=bits//8
        return b"".join(abs(int.from_bytes(b[i:i+width],"little",signed=True)).to_bytes(width,"little")
                        for i in range(0,16,width))
    if opcode in (8,9,10,11):
        width=bits//8
        values=[]
        for i in range(0,16,width):
            left=int.from_bytes(a[i:i+width],"little",signed=True)
            right=int.from_bytes(b[i:i+width],"little",signed=True)
            if opcode==11:
                value=(left*right+16384)//32768
            else:
                value=left if right>0 else -left if right<0 else 0
            values.append((value % (1<<bits)).to_bytes(width,"little"))
        return b"".join(values)
    if opcode == 0:
        return bytes(0 if selector >= 128 else a[selector % 16]
                     for selector in b)
    if opcode == 4:
        # First operand unsigned; second signed (never reversed). Sum
        # adjacent products before saturation, without saturating products.
        signed = [int.from_bytes(bytes([v]),"little",signed=True) for v in b]
        products = [x*y for x,y in zip(a,signed)]
        return b"".join(max(-32768,min(32767,x+y)).to_bytes(2,"little",signed=True)
                        for x,y in zip(products[::2],products[1::2]))
    width=bits//8
    out=bytearray()
    for vector in (a,b):
        lanes=[int.from_bytes(vector[i:i+width],"little",signed=True)
               for i in range(0,16,width)]
        for left,right in zip(lanes[::2],lanes[1::2]):
            value=left-right if subtract else left+right
            if saturate: value=min((1<<(bits-1))-1,max(-(1<<(bits-1)),value))
            out.extend((value % (1<<bits)).to_bytes(width,"little"))
    return bytes(out)


def pairs():
    patterns=[bytes(16),bytes([255])*16,bytes(range(16)),bytes(range(255,239,-1)),
              bytes.fromhex("ff7f0100ff7fff7f0080ffff00800080"),
              bytes.fromhex("00800100ff7fffff010000800080ff7f"),
              bytes.fromhex("ffffff7f0100000000000080ffffffff"),
              bytes.fromhex("0000008001000000ffffff7fffffffff")]
    vectors=list(itertools.product(patterns,repeat=2))
    rng=random.Random(38403)
    vectors.extend((rng.getrandbits(128).to_bytes(16,"little"),
                    rng.getrandbits(128).to_bytes(16,"little")) for _ in range(256))
    return vectors


def encoded(opcode,batch):
    code=bytearray()
    for i,_ in enumerate(batch):
        a,b,out=32*i,32*i+16,48*i
        code+=bytes.fromhex("440f1088")+struct.pack("<i",a)
        code+=bytes.fromhex("440f10b8")+struct.pack("<i",b)
        code+=bytes((0x66,0x45,0x0f,0x38,opcode,0xcf))
        code+=bytes.fromhex("440f118a")+struct.pack("<i",out)
        code+=bytes.fromhex("440f1088")+struct.pack("<i",a)
        code+=bytes((0x66,0x44,0x0f,0x38,opcode,0x88))+struct.pack("<i",b)
        code+=bytes.fromhex("440f118a")+struct.pack("<i",out+16)
        code+=bytes((0x66,0x4d,0x0f,0x38,opcode,0xff))
        code+=bytes.fromhex("440f11ba")+struct.pack("<i",out+32)
    return code+b"\xf4"


def vex_vectors():
    vectors=pairs()
    # Distinct independently chosen upper halves exercise lane locality.
    return [(a+vectors[-i-1][1],b+vectors[-i-1][0]) for i,(a,b) in enumerate(vectors[:32])]


class HorizontalArithmeticTests(unittest.TestCase):
    def check_backend(self,backend):
        vectors=pairs()
        for form in FORMS:
            for start in range(0,len(vectors),64):
                batch=vectors[start:start+64]
                expected=b"".join(result(form,a,b)*2+result(form,b,b) for a,b in batch)
                cpu=cpu_for(encoded(form[0],batch),b"".join(a+b for a,b in batch))
                flags=dict(cpu.flags)
                select(cpu,backend)
                try:
                    steps=len(batch)*9+1
                    self.assertEqual(cpu.run(1000),steps)
                    self.assertEqual(cpu.memory.read(OUTPUT,len(expected)),expected,(backend,form,start))
                    self.assertEqual(cpu.flags,flags)
                    self.assertEqual((cpu.ymm_high[9],cpu.ymm_high[15]),(HIGH,HIGH))
                    if backend=="jit": self.assertEqual(cpu.jit_runner.fallbacks,0)
                    elif backend=="native": self.assertEqual(cpu.native_runner.fallbacks,0)
                    elif backend=="block":
                        self.assertEqual(cpu.native_runner.fallbacks,1)
                        self.assertEqual(cpu.native_runner.executed,steps-1)
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()

    def test_mixed_sign_boundary_products(self):
        a=bytes([255,255,255,255,255,255,255,255,255,1,128,1,0,255,1,255])
        b=bytes([127,127,128,128,127,128,128,127,128,128,128,127,255,255,255,127])
        expected=struct.pack("<8h",32767,-32768,-255,-255,-32768,-16257,-255,32384)
        self.assertEqual(result(FORMS[-1],a,b),expected)
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            cpu=cpu_for(encoded(4,[(a,b)]),a+b)
            select(cpu,backend)
            try:
                self.assertEqual(cpu.run(100),10)
                self.assertEqual(cpu.memory.read(OUTPUT,32),expected*2)
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()

    def test_pshufb_all_mask_bytes_in_every_position(self):
        # Rotating all 256 controls across every output position exercises
        # each ignored bit, high-bit zeroing and both source qwords.
        data = bytes(range(17, 33))
        vectors = [(data, bytes((control + 23*i) % 256 for i in range(16)))
                   for control in range(256)]
        form = next(f for f in FORMS if f[0] == 0)
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            for start in range(0,len(vectors),64):
                batch = vectors[start:start+64]
                expected = b"".join(result(form,a,b)*2+result(form,b,b) for a,b in batch)
                cpu = cpu_for(encoded(0,batch),b"".join(a+b for a,b in batch))
                flags = dict(cpu.flags)
                select(cpu,backend)
                try:
                    self.assertEqual(cpu.run(1000),len(batch)*9+1)
                    self.assertEqual(cpu.memory.read(OUTPUT,len(expected)),expected)
                    self.assertEqual(cpu.flags,flags)
                    self.assertEqual((cpu.ymm_high[9],cpu.ymm_high[15]),(HIGH,HIGH))
                    if backend=="jit": self.assertEqual(cpu.jit_runner.fallbacks,0)
                    elif backend=="native": self.assertEqual(cpu.native_runner.fallbacks,0)
                    elif backend=="block": self.assertEqual(cpu.native_runner.fallbacks,1)
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()

    def test_interpreter_and_python_jit(self):
        for backend in ("interpreter","jit"): self.check_backend(backend)

    @unittest.skipIf(load_library() is None,"native core not built")
    def test_native(self): self.check_backend("native")

    @unittest.skipUnless(codegen.available(),"native block emitter unavailable")
    def test_blocks(self): self.check_backend("block")

    def test_rip_sib_checked_spans_and_unmodified_state_on_fault(self):
        a,b=pairs()[35]
        for form in FORMS:
            opcode=form[0]
            rip=bytes((0x66,0x4c,0x0f,0x38,opcode,0x0d))
            rip+=struct.pack("<i",DATA+3-(CODE+len(rip)+4))
            sib=bytes((0x66,0x4e,0x0f,0x38,opcode,0x4c,0x80,0x10))
            for backend in ("interpreter","jit","native","block"):
                if backend=="native" and load_library() is None: continue
                if backend=="block" and not codegen.available(): continue
                for code,pad in ((rip,3),(sib,28)):
                    for missing in (0,1):
                        cpu=cpu_for(code+b"\xf4",bytes(pad)+b[:16-missing],pad+16-missing)
                        cpu.regs["r8"]=3
                        cpu.xmm["xmm9"]=int.from_bytes(a,"little")
                        flags=dict(cpu.flags)
                        select(cpu,backend)
                        try:
                            if missing:
                                with self.assertRaises(MemoryFault): cpu.run(10)
                            else: self.assertEqual(cpu.run(10),2)
                            self.assertEqual(cpu.xmm["xmm9"].to_bytes(16,"little"),
                                             a if missing else result(form,a,b))
                            self.assertEqual(cpu.ymm_high[9],HIGH)
                            self.assertEqual(cpu.flags,flags)
                        finally:
                            if cpu.native_runner is not None: cpu.native_runner.close()

    def test_unprefixed_mmx_and_other_prefixes_are_not_xmm_operations(self):
        for form in FORMS:
            for prefix in (b"",b"\xf2",b"\xf3"):
                code=prefix+bytes((0x45,0x0f,0x38,form[0],0xcf,0xf4))
                for backend in ("interpreter","jit","native","block"):
                    if backend=="native" and load_library() is None: continue
                    if backend=="block" and not codegen.available(): continue
                    cpu=cpu_for(code,b"")
                    cpu.xmm["xmm9"]=HIGH
                    select(cpu,backend)
                    try:
                        with self.assertRaises(UnsupportedInstruction): cpu.run(10)
                        self.assertEqual(cpu.xmm["xmm9"],HIGH)
                    finally:
                        if cpu.native_runner is not None: cpu.native_runner.close()

    @unittest.skipUnless(codegen.available(),"native block emitter unavailable")
    def test_ir_strict_horizontal_kind_and_operand_fields(self):
        for kind in range(96,111):
            raw=codegen.xmm_alu(kind,9,src=15)
            mem=codegen.xmm_alu(kind,9,base=0)
            for bad in ((*raw[:4],95<<16),(*raw[:4],111<<16),(*raw[:4],112<<16),
                        (raw[0],16,*raw[2:]),(raw[0],raw[1],16,*raw[3:]),
                        (raw[0]|codegen.WIDTH_32,*raw[1:]),(*raw[:3],1,raw[4]),
                        (*mem[:4],mem[4]|0x4000)):
                with self.assertRaises(codegen.BlockRejected): codegen.compile_block([bad])

    def test_vex_lane_local_register_memory_and_alias(self):
        for form in FORMS:
            for a,b in vex_vectors():
                full=result(form,a[:16],b[:16])+result(form,a[16:],b[16:])
                for width in (16,32):
                    for rm in (0xc2,0x00,0xd2,0xca):
                        dst=(rm>>3)&7
                        prefix=0x79 if form[0] in (0x1c,0x1d,0x1e) else 0x71
                        code=bytes((0xc4,0xe2,prefix|(4 if width==32 else 0),form[0],rm,0xf4))
                        for backend in ("interpreter","jit","native","block"):
                            if backend=="native" and load_library() is None: continue
                            if backend=="block" and not codegen.available(): continue
                            cpu=cpu_for(code,b)
                            for i,value in ((1,a),(2,b)):
                                cpu.xmm[f"xmm{i}"]=int.from_bytes(value[:16],"little")
                                cpu.ymm_high[i]=int.from_bytes(value[16:],"little")
                            cpu.ymm_high[0]=HIGH
                            flags=dict(cpu.flags)
                            select(cpu,backend)
                            try:
                                self.assertEqual(cpu.run(10),2)
                                got=cpu.xmm[f"xmm{dst}"].to_bytes(16,"little")+cpu.ymm_high[dst].to_bytes(16,"little")
                                self.assertEqual(got,full if width==32 else full[:16]+bytes(16))
                                self.assertEqual(cpu.flags,flags)
                                if backend=="native": self.assertEqual(cpu.native_runner.fallbacks,0)
                            finally:
                                if cpu.native_runner is not None: cpu.native_runner.close()

    def test_pabs_signed_minimum_and_every_byte_value(self):
        for form in (f for f in FORMS if f[0] in (0x1c,0x1d,0x1e)):
            bits=form[1]; width=bits//8
            mask=(1<<bits)-1; sign=1<<(bits-1)
            values=list(range(256)) if bits==8 else [0,1,2,sign-2,sign-1,sign,sign+1,mask-1,mask]
            vectors=[b"".join(values[(i+j)%len(values)].to_bytes(width,"little")
                              for j in range(16//width)) for i in range(len(values))]
            pairs_abs=[(bytes([0xa5])*16,b) for b in vectors]
            for backend in ("interpreter","jit","native","block"):
                if backend=="native" and load_library() is None: continue
                if backend=="block" and not codegen.available(): continue
                for start in range(0,len(vectors),64):
                    batch=pairs_abs[start:start+64]
                    cpu=cpu_for(encoded(form[0],batch),b"".join(a+b for a,b in batch))
                    flags=dict(cpu.flags); select(cpu,backend)
                    try:
                        self.assertEqual(cpu.run(1000),len(batch)*9+1)
                        self.assertEqual(cpu.memory.read(OUTPUT,len(batch)*48),
                                         b"".join(result(form,a,b)*3 for a,b in batch))
                        self.assertEqual(cpu.flags,flags)
                    finally:
                        if cpu.native_runner is not None: cpu.native_runner.close()

    def test_psign_every_byte_pair(self):
        form=next(f for f in FORMS if f[0]==8)
        vectors=[(bytes([a])*16,bytes(range(b,b+16)))
                 for a in range(256) for b in range(0,256,16)]
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            for start in range(0,len(vectors),64):
                batch=vectors[start:start+64]
                cpu=cpu_for(encoded(8,batch),b"".join(a+b for a,b in batch))
                flags=dict(cpu.flags); select(cpu,backend)
                try:
                    self.assertEqual(cpu.run(1000),len(batch)*9+1)
                    self.assertEqual(cpu.memory.read(OUTPUT,len(batch)*48),
                                     b"".join(result(form,a,b)*2+result(form,b,b) for a,b in batch))
                    self.assertEqual(cpu.flags,flags)
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()

    def test_signed_minima_and_rounded_multiply_boundaries(self):
        cases=[
            (9,struct.pack("<8h",-32768,32767,1,-1,2,-2,7,-7),
             struct.pack("<8h",-1,-32768,0,0,1,-1,-1,32767),
             struct.pack("<8h",-32768,-32767,0,0,2,2,-7,-7)),
            (10,struct.pack("<4i",-2147483648,2147483647,-1,2),
             struct.pack("<4i",-1,-2147483648,0,1),
             struct.pack("<4i",-2147483648,-2147483647,0,2)),
            (11,struct.pack("<8h",-32768,1,-1,3,-3,-32768,32767,0),
             struct.pack("<8h",-32768,16384,16384,16384,16384,32767,32767,-32768),
             struct.pack("<8h",-32768,1,0,2,-1,-32767,32766,0)),
        ]
        for opcode,a,b,expected in cases:
            form=next(f for f in FORMS if f[0]==opcode)
            self.assertEqual(result(form,a,b),expected)
            for backend in ("interpreter","jit","native","block"):
                if backend=="native" and load_library() is None: continue
                if backend=="block" and not codegen.available(): continue
                for wide in (False,True):
                    # Check the three-source VEX form as well as the new
                    # two-source legacy operation, including the upper lane.
                    code=(bytes((0xc4,0xe2,0x71|4,opcode,0xc2,0xf4))
                          if wide else bytes((0x66,0x0f,0x38,opcode,0xc2,0xf4)))
                    cpu=cpu_for(code,b"")
                    for i,value in ((0,a),(1,a),(2,b)):
                        cpu.xmm[f"xmm{i}"]=int.from_bytes(value,"little")
                        cpu.ymm_high[i]=int.from_bytes(value,"little")
                    flags=dict(cpu.flags); select(cpu,backend)
                    try:
                        self.assertEqual(cpu.run(10),2)
                        self.assertEqual(cpu.xmm["xmm0"].to_bytes(16,"little"),expected)
                        self.assertEqual(cpu.ymm_high[0].to_bytes(16,"little"),expected if wide else a)
                        self.assertEqual(cpu.flags,flags)
                    finally:
                        if cpu.native_runner is not None: cpu.native_runner.close()

    def test_vex_absolute_reserved_vvvv_rejected_before_source_read(self):
        for opcode,decoded_v,wide,rm in itertools.product((0x1c,0x1d,0x1e),range(1,16),
                                                            (0,4),(0xc2,0x00)):
            prefix=0x01|((15-decoded_v)<<3)|wide
            code=bytes((0xc4,0xe2,prefix,opcode,rm,0xf4))
            for backend in ("interpreter","jit","native","block"):
                if backend=="native" and load_library() is None: continue
                if backend=="block" and not codegen.available(): continue
                cpu=cpu_for(code,b"")
                cpu.xmm["xmm0"]=HIGH; cpu.ymm_high[0]=HIGH
                flags=dict(cpu.flags); select(cpu,backend)
                try:
                    with self.assertRaises(UnsupportedInstruction): cpu.run(10)
                    self.assertEqual((cpu.xmm["xmm0"],cpu.ymm_high[0]),(HIGH,HIGH))
                    self.assertEqual(cpu.flags,flags)
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 SSSE3 oracle unavailable")
    def test_host_ssse3(self):
        asm=[".text",".globl products","products:"]
        data,expected=bytearray(),bytearray()
        for form in FORMS:
            mnemonic=form[-1]
            for a,b in pairs():
                at,out=len(data),len(expected)
                data+=a+b
                expected+=result(form,a,b)*2+result(form,b,b)
                asm.extend((f"movups {at}(%rdi), %xmm9",f"movups {at+16}(%rdi), %xmm15",
                            f"{mnemonic} %xmm15, %xmm9",f"movups %xmm9, {out}(%rsi)",
                            f"movups {at}(%rdi), %xmm9",f"{mnemonic} {at+16}(%rdi), %xmm9",
                            f"movups %xmm9, {out+16}(%rsi)",f"{mnemonic} %xmm15, %xmm15",
                            f"movups %xmm15, {out+32}(%rsi)"))
        asm.extend(("ret",'.section .note.GNU-stack,"",@progbits'))
        self.host_oracle(asm,data,expected,"ssse3")

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 AVX2 oracle unavailable")
    def test_host_avx2(self):
        asm=[".text",".globl products","products:"]
        data,expected=bytearray(),bytearray()
        for form in FORMS:
            mnemonic="v"+form[-1]
            xm="" if form[0] in (0x1c,0x1d,0x1e) else ", %xmm1"
            ym="" if form[0] in (0x1c,0x1d,0x1e) else ", %ymm1"
            for a,b in vex_vectors():
                at,out=len(data),len(expected)
                data+=a+b
                full=result(form,a[:16],b[:16])+result(form,a[16:],b[16:])
                expected+=(full[:16]+bytes(16))*2+full*2
                asm.extend((f"vmovups {at}(%rdi), %ymm1",f"vmovups {at+32}(%rdi), %ymm2",
                            f"{mnemonic} %xmm2{xm}, %xmm0",f"vmovups %ymm0, {out}(%rsi)",
                            f"{mnemonic} {at+32}(%rdi){xm}, %xmm0",f"vmovups %ymm0, {out+32}(%rsi)",
                            f"{mnemonic} %ymm2{ym}, %ymm0",f"vmovups %ymm0, {out+64}(%rsi)",
                            f"{mnemonic} {at+32}(%rdi){ym}, %ymm0",f"vmovups %ymm0, {out+96}(%rsi)"))
        asm.extend(("vzeroupper","ret",'.section .note.GNU-stack,"",@progbits'))
        self.host_oracle(asm,data,expected,"avx2")

    def host_oracle(self,asm,data,expected,feature):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/"products.S").write_text("\n".join(asm)+"\n")
            (root/"main.c").write_text(
                '#include <stdio.h>\nextern void products(const unsigned char*, unsigned char*);\n'
                f'_Alignas(32) static unsigned char data[{len(data)}];\n'
                f'static unsigned char output[{len(expected)}];\n'
                f'int main(void) {{ if(!__builtin_cpu_supports("{feature}")) return 77;'
                'if(fread(data,1,sizeof data,stdin)!=sizeof data) return 1;'
                'products(data,output); return fwrite(output,1,sizeof output,stdout)!=sizeof output; }\n')
            subprocess.run(["gcc","-march=x86-64",str(root/"main.c"),str(root/"products.S"),
                            "-o",str(root/"products")],check=True)
            actual=subprocess.run([str(root/"products")],input=bytes(data),capture_output=True)
            if actual.returncode==77: self.skipTest(f"host lacks {feature}")
            actual.check_returncode()
        self.assertEqual(actual.stdout,bytes(expected))


if __name__=="__main__": unittest.main()
