"""All packed AVX moves transfer exact raw vectors across the four engines."""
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
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault

FORMS = tuple((pp, op, aligned, load) for pp, ops, aligned in (
    (0, (0x10, 0x11), False), (1, (0x10, 0x11), False),
    (0, (0x28, 0x29), True), (1, (0x28, 0x29), True),
    (1, (0x6F, 0x7F), True), (2, (0x6F, 0x7F), False),
) for op, load in zip(ops, (True, False)))


def insn(pp, op, n, reg, rm, *, mem=False, offset=0, w=0, first=0):
    r = 0 if reg >= 8 else 0x80
    b = 0 if rm >= 8 and not mem else 0x20
    prefix = bytes((0xC4, r | 0x40 | b | 1,
                    (w << 7) | ((~first & 15) << 3) | ((n == 32) << 2) | pp, op))
    if mem:
        return prefix + bytes((0x80 | ((reg & 7) << 3) | rm,)) + struct.pack("<i", offset)
    return prefix + bytes((0xC0 | ((reg & 7) << 3) | (rm & 7),))


def cases():
    rng = random.Random(33111)
    for i in range(320):
        yield (bytes([i])*32 if i < 256 else rng.randbytes(32)), rng.randbytes(32)


def program(form, n, batch, base=0, out_base=0):
    pp, op, aligned, load = form
    code, data, want = bytearray(), bytearray(), bytearray()
    for i, (raw, dirty) in enumerate(batch):
        a,b = base+len(data),base+len(data)+32
        data += raw + dirty
        code += insn(0,0x10,32,15,0,mem=True,offset=a)
        code += insn(0,0x10,32,9,0,mem=True,offset=b)
        reg,rm = (9,15) if load else (15,9)
        code += insn(pp,op,n,reg,rm,w=i%2)
        out = out_base + len(want)
        code += insn(0,0x11,32,9,2,mem=True,offset=out)
        want += raw[:n]+bytes(32-n)
        if load:
            code += insn(0,0x10,32,9,0,mem=True,offset=b)
            code += insn(pp,op,n,9,0,mem=True,offset=a,w=i%2)
            code += insn(0,0x11,32,9,2,mem=True,offset=out+32)
        else:
            code += insn(pp,op,n,15,2,mem=True,offset=out+32,w=i%2)
        want += raw[:n]+bytes(32-n)
    return bytes(code), bytes(data), bytes(want)


class PackedMoveTests(unittest.TestCase):
    def compare_batches(self, start, end):
        for form in FORMS:
            for n in (16,32):
                inputs = list(cases())[start:end]
                for i in range(0,len(inputs),16):
                    code,data,want = program(form,n,inputs[i:i+16])
                    for backend in backends():
                        cpu=cpu_for(code+b"\xf4",data)
                        flags=dict(cpu.flags); select(cpu,backend)
                        try:
                            cpu.run(1000)
                            self.assertEqual(cpu.memory.read(OUTPUT,len(want)),want)
                            self.assertEqual(vector(cpu,15),data[-64:-32])
                            self.assertEqual(cpu.flags,flags)
                            if backend=="jit": self.assertEqual(cpu.jit_runner.fallbacks,0)
                            if backend=="native": self.assertEqual(cpu.native_runner.fallbacks,0)
                        finally:
                            close(cpu)

    def test_all_byte_patterns(self):
        self.compare_batches(0,256)

    def test_seeded_raw_words(self):
        self.compare_batches(256,320)

    def test_aliases_both_prefix_lengths_and_decoded_handler(self):
        for pp,op,_,load in FORMS:
            for n in (16,32):
                for dest,src in ((9,15),(15,15),(2,3),(3,3)):
                    reg,rm = (dest,src) if load else (src,dest)
                    for backend in backends():
                        code=insn(pp,op,n,reg,rm)
                        if reg<8 and rm<8:
                            code=bytes((0xc5,0xf8|((n==32)<<2)|pp))+code[3:]
                        cpu=cpu_for(code+b"\xf4")
                        for index in {dest,src}:
                            set_vector(cpu,index,bytes((index*17+j)%256 for j in range(32)))
                        expected={i:vector(cpu,i) for i in range(16)}
                        expected[dest]=expected[src][:n]+bytes(32-n)
                        flags=dict(cpu.flags); select(cpu,backend)
                        try:
                            if backend=="jit":
                                with patch.object(cpu,"_step_vex",side_effect=AssertionError("redecode")):
                                    cpu.run(10)
                            else:
                                cpu.run(10)
                            self.assertEqual({i:vector(cpu,i) for i in range(16)},expected)
                            self.assertEqual(cpu.flags,flags)
                        finally:
                            close(cpu)

    def test_exact_rip_sib_spans_and_fault_atomicity(self):
        raw=bytes(range(1,33))
        for pp,op,aligned,load in FORMS:
            for n in (16,32):
                for mode in ("exact","unaligned","short","split","permission"):
                    address=DATA+1 if mode=="unaligned" else DATA
                    prefix=insn(pp,op,n,9,0,mem=True)[:-5]
                    rip=prefix+b"\x0d"+struct.pack("<i",address-(CODE+len(prefix)+5))
                    sib=prefix+b"\x4c\x88\x05"
                    for code in (rip,sib):
                        for backend in backends():
                            cpu=cpu_for(code+b"\xf4",b"",1)
                            cpu.memory.unmap(DATA,1)
                            cpu.regs["rax"]=address-17
                            cpu.regs["rcx"]=3
                            initial=b"j"*n
                            perms="r" if load else "rw"
                            if mode=="split":
                                cpu.memory.map(address,n//2,perms,initial[:n//2])
                                cpu.memory.map(address+n//2,n//2,perms,initial[n//2:])
                            else:
                                length=n-1 if mode=="short" else n
                                cpu.memory.map(address,length,
                                               ("x" if load else "r") if mode=="permission" else perms,
                                               initial[:length])
                            set_vector(cpu,9,raw)
                            flags=dict(cpu.flags); select(cpu,backend)
                            try:
                                if mode=="exact" or (mode=="unaligned" and not aligned):
                                    cpu.run(10)
                                    if load:
                                        self.assertEqual(vector(cpu,9),initial+bytes(32-n))
                                    else:
                                        self.assertEqual(vector(cpu,9),raw)
                                        self.assertEqual(cpu.memory.read(address,n),raw[:n])
                                else:
                                    with self.assertRaises(MemoryFault):
                                        cpu.run(10)
                                    self.assertEqual(vector(cpu,9),raw)
                                    if not load:
                                        if mode=="split":
                                            self.assertEqual(cpu.memory.read(address,n//2),initial[:n//2])
                                            self.assertEqual(cpu.memory.read(address+n//2,n//2),initial[n//2:])
                                        else:
                                            self.assertEqual(cpu.memory.read(address,length),initial[:length])
                                self.assertEqual(cpu.flags,flags)
                            finally:
                                close(cpu)

    def test_all_reserved_vvvv_before_transfer(self):
        for pp,op,_,_ in FORMS:
            for n in (16,32):
                for first in range(1,16):
                    for mem in (False,True):
                        for backend in backends():
                            code=insn(pp,op,n,9,2 if mem else 15,mem=mem,first=first)
                            cpu=cpu_for(code+b"\xf4")
                            set_vector(cpu,9,bytes(range(32)))
                            before={i:vector(cpu,i) for i in range(16)}
                            flags=dict(cpu.flags);select(cpu,backend)
                            try:
                                with self.assertRaises(UnsupportedInstruction):
                                    cpu.run(10)
                                self.assertEqual({i:vector(cpu,i) for i in range(16)},before)
                                self.assertEqual(cpu.memory.read(OUTPUT,32),bytes(32))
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
                'int main(void) { if(!__builtin_cpu_supports("avx")) return 77;'
                'if(fread(data,1,sizeof data,stdin)!=sizeof data) return 1;'
                'products(data,output); return fwrite(output,1,sizeof output,stdout)!=sizeof output; }')
            subprocess.run(["gcc","-march=x86-64",str(root/"main.c"),str(root/"products.S"),
                            "-o",str(root/"products")],check=True)
            actual=subprocess.run([str(root/"products")],input=bytes(data),capture_output=True)
            if actual.returncode==77: self.skipTest("host lacks AVX")
            actual.check_returncode()
        self.assertEqual(actual.stdout,bytes(want))
