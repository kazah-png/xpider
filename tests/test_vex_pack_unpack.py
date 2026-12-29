"""Exact 128/256-bit VEX packing and interleaving across the guest engines."""
import platform
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.test_sse_compare import CODE, DATA, OUTPUT, cpu_for, select
from tests.test_sse41_extrema import backends
from tests.test_vex_permute import set_vector, vector, close
from tests.test_vex_packed_moves import insn
from xpider_emu.memory import MemoryFault
from xpider_emu.cpu import UnsupportedInstruction

FORMS = (
    (1,1,0x60,1,"low"), (1,1,0x61,2,"low"),
    (1,1,0x62,4,"low"), (1,1,0x6c,8,"low"),
    (1,1,0x68,1,"high"), (1,1,0x69,2,"high"),
    (1,1,0x6a,4,"high"), (1,1,0x6d,8,"high"),
    (1,0,0x14,4,"low"), (1,0,0x15,4,"high"),
    (1,1,0x14,8,"low"), (1,1,0x15,8,"high"),
    (1,1,0x63,2,"pack_s"), (1,1,0x67,2,"pack_u"),
    (1,1,0x6b,4,"pack_s"), (2,1,0x2b,4,"pack_u"),
)


def encode(form,n,reg,rm,**kw):
    map_id,pp,op,_,_=form
    code=bytearray(insn(pp,op,n,reg,rm,**kw))
    code[1]=(code[1]&0xe0)|map_id
    return bytes(code)


def compact(code,pp,first,n):
    return bytes((0xc5,0x80|((~first&15)<<3)|((n==32)<<2)|pp))+code[3:]


def expected(form,n,a,b):
    _,_,_,w,kind=form
    out=bytearray()
    for base in range(0,n,16):
        if kind.startswith("pack"):
            target=w//2; signed=kind=="pack_s"
            lo=-(1<<(target*8-1)) if signed else 0
            hi=(1<<(target*8-int(signed)))-1
            for source in (a,b):
                for i in range(base,base+16,w):
                    value=int.from_bytes(source[i:i+w],"little",signed=True)
                    out+=max(lo,min(hi,value)).to_bytes(target,"little",signed=signed)
        else:
            start=base+(8 if kind=="high" else 0)
            for i in range(start,start+8,w):
                out+=a[i:i+w]+b[i:i+w]
    return bytes(out)+bytes(32-n)


def cases(form):
    rng=random.Random(920517)
    w,kind=form[3:]
    if kind.startswith("pack"):
        bits=w*8
        edges=[-(1<<(bits-1)), -32768, -129, -128,-1,0,1,126,127,128,
               254,255,256,32766,32767,(1<<(bits-1))-1]
        if w==4:edges += [-32769,32768,65534,65535,65536]
        for i in range(64):
            yield tuple(b"".join(edges[(i*scale+j*stride)%len(edges)].to_bytes(
                w,"little",signed=True) for j in range(32//w))
                for scale,stride in ((1,1),(3,5)))
    else:
        # Distinguish both 128-bit halves and every byte position,
        # including arbitrary raw NaN, infinity and signed-zero bits.
        patterns=[bytes(32),bytes([255])*32,bytes(range(32)),bytes(range(224,256)),
                  struct.pack("<8I",0x7f800000,0xff800000,0x7fc00100,0x7fa00200,
                              0,0x80000000,0x00000001,0xffffffff),
                  struct.pack("<4Q",0x7ff0000000000000,0x7ff8123456789abc,
                              0xfff0000000000000,0x8000000000000000),
                  bytes([0x55,0xaa])*16,bytes([0x80,0x7f])*16]
        for a in patterns:
            for b in patterns:yield a,b
    for _ in range(64):yield rng.randbytes(32),rng.randbytes(32)


def program(form,n,batch,base=0,out_base=0):
    map_id,pp,_,_,_=form
    code,data,want=bytearray(),bytearray(b"!"),bytearray()
    for i,(a,b) in enumerate(batch):
        x,y=base+len(data),base+len(data)+32
        data+=a+b
        short=map_id==1 and i%2==0
        dst,first,src=(5,3,4) if short else (9,14,15)
        code+=insn(0,0x10,32,first,0,mem=True,offset=x)
        code+=insn(0,0x10,32,src,0,mem=True,offset=y)
        reg=encode(form,n,dst,src,first=first,w=i%2)
        mem=encode(form,n,dst,0,first=first,mem=True,offset=y,w=i%2)
        if short:
            reg=compact(reg,pp,first,n);mem=compact(mem,pp,first,n)
        code+=reg
        code+=insn(0,0x11,32,dst,2,mem=True,offset=out_base+len(want))
        want+=expected(form,n,a,b)
        code+=mem
        code+=insn(0,0x11,32,dst,2,mem=True,offset=out_base+len(want))
        want+=expected(form,n,a,b)
    return bytes(code),bytes(data),bytes(want)


class PackUnpackTests(unittest.TestCase):
    def compare_batches(self, begin, end):
        for form in FORMS:
            for n in (16,32):
                inputs = list(cases(form))[begin:end]
                for i in range(0,len(inputs),16):
                    code,data,want = program(form,n,inputs[i:i+16])
                    for backend in backends():
                        cpu=cpu_for(code+b"\xf4",data)
                        flags=dict(cpu.flags); select(cpu,backend)
                        try:
                            cpu.run(1000)
                            self.assertEqual(cpu.memory.read(OUTPUT,len(want)),want)
                            self.assertEqual(vector(cpu,14),data[-64:-32])
                            self.assertEqual(vector(cpu,15),data[-32:])
                            self.assertEqual(cpu.flags,flags)
                            if backend=="jit": self.assertEqual(cpu.jit_runner.fallbacks,0)
                            if backend=="native": self.assertEqual(cpu.native_runner.fallbacks,0)
                        finally:
                            close(cpu)

    def test_directed_lanes(self):
        self.compare_batches(0,64)

    def test_seeded_lanes(self):
        self.compare_batches(64,128)

    def test_aliases_and_both_prefix_lengths(self):
        for form in FORMS:
            map_id,pp,op,_,_=form
            for n in (16,32):
                for dest,first,src in ((9,14,15),(14,14,15),(15,14,15),(2,3,3),(3,3,3)):
                    code=encode(form,n,dest,src,first=first)
                    if dest<8 and map_id==1:
                        code=compact(code,pp,first,n)
                    for backend in backends():
                        cpu=cpu_for(code+b"\xf4")
                        for index in {dest,first,src}:
                            set_vector(cpu,index,bytes((index*37+j*17)%256 for j in range(32)))
                        state={i:vector(cpu,i) for i in range(16)}
                        state[dest]=expected(form,n,state[first],state[src])
                        flags=dict(cpu.flags); select(cpu,backend)
                        try:
                            cpu.run(10)
                            self.assertEqual({i:vector(cpu,i) for i in range(16)},state)
                            self.assertEqual(cpu.flags,flags)
                        finally:
                            close(cpu)

    def test_decoded_path_never_redecodes(self):
        for form in FORMS:
            a,b=list(cases(form))[-1]
            for n in (16,32):
                code=encode(form,n,9,15,first=14)
                cpu=cpu_for(code+b"\xf4")
                set_vector(cpu,14,a);set_vector(cpu,15,b)
                select(cpu,"jit")
                try:
                    with patch.object(cpu,"_step_vex",side_effect=AssertionError("redecode")):
                        cpu.run(10)
                    self.assertEqual(vector(cpu,9),expected(form,n,a,b))
                finally:
                    close(cpu)

    def test_exact_unaligned_rip_sib_and_faults(self):
        for form in FORMS:
            a,b=list(cases(form))[-1]
            for n in (16,32):
                for mode in ("exact","short","split","permission"):
                    address=DATA+1
                    prefix=encode(form,n,9,0,mem=True,first=14)[:-5]
                    rip=prefix+b"\x0d"+struct.pack("<i",address-(CODE+len(prefix)+5))
                    sib=prefix+b"\x4c\x88\x05"
                    for code in (rip,sib):
                        for backend in backends():
                            cpu=cpu_for(code+b"\xf4",b"",1)
                            cpu.memory.unmap(DATA,1)
                            cpu.regs["rax"]=address-17
                            cpu.regs["rcx"]=3
                            if mode=="split":
                                cpu.memory.map(address,n//2,"r",b[:n//2])
                                cpu.memory.map(address+n//2,n//2,"r",b[n//2:n])
                            else:
                                length=n-1 if mode=="short" else n
                                cpu.memory.map(address,length,"x" if mode=="permission" else "r",b[:length])
                            set_vector(cpu,9,b);set_vector(cpu,14,a)
                            flags=dict(cpu.flags);select(cpu,backend)
                            try:
                                if mode=="exact":
                                    cpu.run(10)
                                    self.assertEqual(vector(cpu,9),expected(form,n,a,b))
                                else:
                                    with self.assertRaises(MemoryFault):
                                        cpu.run(10)
                                    self.assertEqual(vector(cpu,9),b)
                                self.assertEqual(vector(cpu,14),a)
                                self.assertEqual(cpu.flags,flags)
                            finally:
                                close(cpu)

    def test_invalid_prefixes(self):
        for form in FORMS:
            map_id,valid_pp,op,_,_=form
            for n in (16,32):
                for pp in (0,1,2,3):
                    if pp==valid_pp or (map_id==1 and op in (0x14,0x15) and pp<=1):
                        continue
                    code=bytearray(encode(form,n,9,15,first=14))
                    code[2]=(code[2]&0xfc)|pp
                    for backend in backends():
                        cpu=cpu_for(bytes(code)+b"\xf4")
                        set_vector(cpu,9,bytes(range(32)))
                        before=vector(cpu,9);flags=dict(cpu.flags);select(cpu,backend)
                        try:
                            with self.assertRaises(UnsupportedInstruction):
                                cpu.run(10)
                            self.assertEqual(vector(cpu,9),before)
                            self.assertEqual(cpu.flags,flags)
                        finally:
                            close(cpu)

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 oracle unavailable")
    def test_hardware_exact_guest_bytes(self):
        asm=[".text",".globl products","products:","mov %rdi,%rax","mov %rsi,%rdx"]
        data=bytearray(); want=bytearray()
        for form in FORMS:
            for n in (16,32):
                code,payload,result=program(form,n,list(cases(form)),len(data),len(want))
                data+=payload;want+=result
                for off in range(0,len(code),24):
                    asm.append(".byte "+",".join(str(x) for x in code[off:off+24]))
        asm.extend(("vzeroupper","ret",'.section .note.GNU-stack,"",@progbits'))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/"products.S").write_text("\n".join(asm)+"\n")
            (root/"main.c").write_text(
                '#include <stdio.h>\nextern void products(const unsigned char*, unsigned char*);\n'
                f'_Alignas(32) static unsigned char data[{len(data)}];\n'
                f'_Alignas(32) static unsigned char output[{len(want)}];\n'
                'int main(void) { if(!__builtin_cpu_supports("avx2")) return 77;'
                'if(fread(data,1,sizeof data,stdin)!=sizeof data) return 1;'
                'products(data,output); return fwrite(output,1,sizeof output,stdout)!=sizeof output; }')
            subprocess.run(["gcc","-march=x86-64",str(root/"main.c"),str(root/"products.S"),
                            "-o",str(root/"products")],check=True)
            actual=subprocess.run([str(root/"products")],input=bytes(data),capture_output=True)
            if actual.returncode==77: self.skipTest("host lacks AVX2")
            actual.check_returncode()
        self.assertEqual(actual.stdout,bytes(want))
