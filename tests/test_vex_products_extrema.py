"""Packed extrema, products, signs and qword comparisons across engines."""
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
    (1, 0xd5, 2, "mul"), (1, 0xe4, 2, "hi_u"), (1, 0xe5, 2, "hi_s"),
    (1, 0xf5, 2, "madd"), (1, 0xf4, 4, "widen_u"),
    (1, 0xda, 1, "min_u"), (1, 0xde, 1, "max_u"),
    (1, 0xea, 2, "min_s"), (1, 0xee, 2, "max_s"),
    (2, 0x08, 1, "sign"), (2, 0x09, 2, "sign"), (2, 0x0a, 4, "sign"),
    (2, 0x0b, 2, "round"), (2, 0x28, 4, "widen_s"),
    (2, 0x29, 8, "eq"), (2, 0x37, 8, "gt"), (2, 0x40, 4, "mul"),
    (2, 0x38, 1, "min_s"), (2, 0x39, 4, "min_s"),
    (2, 0x3a, 2, "min_u"), (2, 0x3b, 4, "min_u"),
    (2, 0x3c, 1, "max_s"), (2, 0x3d, 4, "max_s"),
    (2, 0x3e, 2, "max_u"), (2, 0x3f, 4, "max_u"),
)


def encode(map_id, op, n, reg, rm, **kw):
    code = bytearray(insn(1, op, n, reg, rm, **kw))
    code[1] = (code[1] & 0xe0) | map_id
    return bytes(code)


def expected(form, n, a, b):
    _, _, w, kind = form
    signed = kind.endswith("_s") or kind in ("sign", "round", "madd", "gt")
    x = [int.from_bytes(a[i:i+w], "little", signed=signed) for i in range(0,n,w)]
    y = [int.from_bytes(b[i:i+w], "little", signed=signed) for i in range(0,n,w)]
    out = []
    step = w
    if kind == "madd":
        step = 4
        out = [x[i]*y[i]+x[i+1]*y[i+1] for i in range(0,len(x),2)]
    elif kind.startswith("widen"):
        step = 8
        out = [x[i]*y[i] for i in range(0,len(x),2)]
    else:
        for left,right in zip(x,y):
            if kind.startswith("min"):
                value = min(left,right)
            elif kind.startswith("max"):
                value = max(left,right)
            elif kind.startswith("hi"):
                value = (left*right)//65536
            elif kind == "round":
                value = (left*right+16384)//32768
            elif kind == "sign":
                value = left*((right>0)-(right<0))
            elif kind == "eq":
                value = -int(left==right)
            elif kind == "gt":
                value = -int(left>right)
            else:
                value = left*right
            out.append(value)
    mask = (256**step)-1
    return b"".join((v&mask).to_bytes(step,"little") for v in out)+bytes(32-n)


def cases(form):
    rng = random.Random(389175)
    w = form[2]
    sign = 1 << (8*w-1)
    edges = (0,1,2,sign-1,sign,sign+1,2*sign-2,2*sign-1)
    # All ordered pairs, along with uneven neighboring lanes and
    # identical signed minima for the wrapping multiply-add boundary.
    for i in range(64):
        if i%8 == i//8:
            a = b = edges[i%8].to_bytes(w,"little")*(32//w)
        else:
            a = b"".join(edges[(i//8+j)%8].to_bytes(w,"little") for j in range(32//w))
            b = b"".join(edges[(i%8+j//3)%8].to_bytes(w,"little") for j in range(32//w))
        yield a,b
    for _ in range(64):
        yield rng.randbytes(32),rng.randbytes(32)


def program(form, n, batch, base=0, out_base=0):
    map_id, op, _, _ = form
    code, data, want = bytearray(), bytearray(), bytearray()
    for i, (a, b) in enumerate(batch):
        x, y = base+len(data), base+len(data)+32
        data += a+b
        code += insn(0,0x10,32,14,0,mem=True,offset=x)
        code += insn(0,0x10,32,15,0,mem=True,offset=y)
        code += encode(map_id,op,n,9,15,first=14,w=i%2)
        code += insn(0,0x11,32,9,2,mem=True,offset=out_base+len(want))
        want += expected(form,n,a,b)
        code += encode(map_id,op,n,9,0,first=14,mem=True,offset=y,w=i%2)
        code += insn(0,0x11,32,9,2,mem=True,offset=out_base+len(want))
        want += expected(form,n,a,b)
    return bytes(code), bytes(data), bytes(want)


class ProductLaneTests(unittest.TestCase):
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
            map_id,op,_,_=form
            for n in (16,32):
                for dest,first,src in ((9,14,15),(14,14,15),(15,14,15),(2,3,3),(3,3,3)):
                    code=encode(map_id,op,n,dest,src,first=first)
                    if dest<8 and map_id==1:
                        code=bytes((0xc5,0x80|((~first&15)<<3)|((n==32)<<2)|1))+code[3:]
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
                code=encode(form[0],form[1],n,9,15,first=14)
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
                    prefix=encode(form[0],form[1],n,9,0,mem=True,first=14)[:-5]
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
        for map_id,op,_,_ in FORMS:
            for n in (16,32):
                for pp in (0,2,3):
                    code=bytearray(encode(map_id,op,n,9,15,first=14))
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
