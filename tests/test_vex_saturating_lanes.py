"""Exact packed saturating arithmetic and rounded averages in AVX/AVX2."""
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

FORMS = tuple((1, op, width, kind) for kind, ops in (
    ("add_s", (0xec, 0xed)), ("add_u", (0xdc, 0xdd)),
    ("sub_s", (0xe8, 0xe9)), ("sub_u", (0xd8, 0xd9)),
    ("avg", (0xe0, 0xe3)),
) for op, width in zip(ops, (1, 2)))


def expected(form, n, a, b):
    _, _, w, kind = form
    signed = kind.endswith("_s")
    lo = -(1 << (8*w-1)) if signed else 0
    hi = (1 << (8*w-int(signed))) - 1
    mask = (256 ** w) - 1
    out = bytearray()
    for i in range(0, n, w):
        x = int.from_bytes(a[i:i+w], "little", signed=signed)
        y = int.from_bytes(b[i:i+w], "little", signed=signed)
        if kind == "avg":
            value = (x+y)//2 + (x+y)%2
        else:
            result = x+y if kind.startswith("add") else x-y
            value = lo if result < lo else hi if result > hi else result
        out += (value & mask).to_bytes(w, "little")
    return bytes(out) + bytes(32-n)


def cases():
    rng = random.Random(389175)
    # Independent byte and word boundary combinations, including both
    # extremes, opposite signs and odd sums at unsigned full scale.
    for i in range(64):
        if i < 32:
            edges=(0,1,2,126,127,128,129,254,255)
            a=bytes(edges[(i+j)%len(edges)] for j in range(32))
            b=bytes(edges[(i*3+j//3)%len(edges)] for j in range(32))
        else:
            edges=(0,1,2,32766,32767,32768,32769,65534,65535)
            a=b"".join(edges[(i+j)%len(edges)].to_bytes(2,"little") for j in range(16))
            b=b"".join(edges[(i*3+j//3)%len(edges)].to_bytes(2,"little") for j in range(16))
        yield a,b
    for _ in range(64):
        yield rng.randbytes(32),rng.randbytes(32)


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


class SaturatingLaneTests(unittest.TestCase):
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
        self.compare_batches(0,64)

    def test_seeded_lanes(self):
        self.compare_batches(64,128)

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

    def test_inventory_prefix_and_full_span(self):
        # The native lane table contains other per-lane operations too.
        # All consume a complete operand, even widening products.
        tables={1:(0xd5,0xe5,0xe4,0xf5,0xf4,0xec,0xed,0xdc,0xdd,
                   0xe8,0xe9,0xd8,0xd9,0xe0,0xe3,0xda,0xde,0xea,0xee),
                2:(0x39,0x3d,0x38,0x3c,0x3a,0x3e,0x3b,0x3f,
                   0x0a,0x08,0x09,0x0b,0x28,0x29,0x37,0x40)}
        for map_id,ops in tables.items():
            for op in ops:
                for n in (16,32):
                    code=bytearray(insn(1,op,n,9,0,first=14,mem=True))
                    code[1]=(code[1]&0xe0)|map_id
                    for backend in backends():
                        cpu=cpu_for(bytes(code)+b"\xf4",b"",1)
                        cpu.memory.unmap(DATA,1)
                        cpu.memory.map(DATA,n//2,"r",bytes(n//2))
                        cpu.memory.map(DATA+n//2,n//2,"r",bytes(n//2))
                        set_vector(cpu,9,bytes(range(32)))
                        before=vector(cpu,9);flags=dict(cpu.flags);select(cpu,backend)
                        try:
                            with self.assertRaises(MemoryFault):
                                cpu.run(10)
                            self.assertEqual(vector(cpu,9),before)
                            self.assertEqual(cpu.flags,flags)
                        finally:
                            close(cpu)
        for _,op,_,_ in FORMS:
            for n in (16,32):
                for pp in (0,2,3):
                    code=insn(pp,op,n,9,15,first=14)
                    for backend in backends():
                        cpu=cpu_for(code+b"\xf4")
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
