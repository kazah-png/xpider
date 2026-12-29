"""Exact packed wrapping, comparison and raw logical AVX/AVX2 lanes."""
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

FORMS = tuple((1, op, width, kind) for kind, ops, widths in (
    ("add", (0xfc, 0xfd, 0xfe, 0xd4), (1, 2, 4, 8)),
    ("sub", (0xf8, 0xf9, 0xfa, 0xfb), (1, 2, 4, 8)),
    ("eq", (0x74, 0x75, 0x76), (1, 2, 4)),
    ("gt", (0x64, 0x65, 0x66), (1, 2, 4)),
    ("and", (0xdb,), (1,)), ("andn", (0xdf,), (1,)),
    ("or", (0xeb,), (1,)), ("xor", (0xef,), (1,)),
) for op, width in zip(ops, widths)) + tuple(
    (pp, op, 1, kind) for pp in (0, 1)
    for op, kind in zip((0x54, 0x55, 0x56, 0x57), ("and", "andn", "or", "xor")))


def expected(form, n, a, b):
    _, _, w, kind = form
    mask = (256 ** w) - 1
    out = bytearray()
    for i in range(0, n, w):
        x = int.from_bytes(a[i:i+w], "little", signed=kind == "gt")
        y = int.from_bytes(b[i:i+w], "little", signed=kind == "gt")
        if kind == "add": z = x + y
        elif kind == "sub": z = x - y
        elif kind == "eq": z = mask if x == y else 0
        elif kind == "gt": z = mask if x > y else 0
        elif kind == "and": z = x & y
        elif kind == "andn": z = (mask ^ x) & y
        elif kind == "or": z = x | y
        else: z = x ^ y
        out += (z & mask).to_bytes(w, "little")
    return bytes(out) + bytes(32-n)


def cases():
    rng = random.Random(389174)
    for i in range(64):
        if i < 32:
            a = bytes((0, 1, 127, 128, 254, 255)[(i+j)%6] for j in range(32))
            b = a if i%4 == 0 else bytes((0, 255, 128, 127, 1, 254)[(i+j)%6] for j in range(32))
        else:
            a, b = rng.randbytes(32), rng.randbytes(32)
        yield a, b


def program(form, n, batch, base=0, out_base=0):
    pp, op, _, _ = form
    code, data, want = bytearray(), bytearray(), bytearray()
    for i, (a, b) in enumerate(batch):
        x, y = base+len(data), base+len(data)+32
        data += a+b
        code += insn(0,0x10,32,14,0,mem=True,offset=x)
        code += insn(0,0x10,32,15,0,mem=True,offset=y)
        code += insn(pp,op,n,9,15,first=14,w=i%2)
        code += insn(0,0x11,32,9,2,mem=True,offset=out_base+len(want))
        want += expected(form,n,a,b)
        code += insn(pp,op,n,9,0,first=14,mem=True,offset=y,w=i%2)
        code += insn(0,0x11,32,9,2,mem=True,offset=out_base+len(want))
        want += expected(form,n,a,b)
    return bytes(code), bytes(data), bytes(want)


class PackedLaneTests(unittest.TestCase):
    def compare_batches(self, begin, end):
        for form in FORMS:
            for n in (16,32):
                inputs = list(cases())[begin:end]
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
        self.compare_batches(0,32)

    def test_seeded_lanes(self):
        self.compare_batches(32,64)

    def test_aliases_and_both_prefix_lengths(self):
        for form in FORMS:
            pp,op,_,_=form
            for n in (16,32):
                for dest,first,src in ((9,14,15),(14,14,15),(15,14,15),(2,3,3),(3,3,3)):
                    code=insn(pp,op,n,dest,src,first=first)
                    if dest<8:
                        code=bytes((0xc5,0x80|((~first&15)<<3)|((n==32)<<2)|pp))+code[3:]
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
        a,b=list(cases())[-1]
        for form in FORMS:
            for n in (16,32):
                code=insn(form[0],form[1],n,9,15,first=14)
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
        a,b=list(cases())[-1]
        for form in FORMS:
            for n in (16,32):
                for mode in ("exact","short","split","permission"):
                    address=DATA+1
                    prefix=insn(form[0],form[1],n,9,0,mem=True,first=14)[:-5]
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

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 oracle unavailable")
    def test_hardware_exact_guest_bytes(self):
        asm=[".text",".globl products","products:","mov %rdi,%rax","mov %rsi,%rdx"]
        data=bytearray(); want=bytearray()
        for form in FORMS:
            for n in (16,32):
                code,payload,result=program(form,n,list(cases()),len(data),len(want))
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
