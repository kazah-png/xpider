"""Legacy PTEST: checked aligned m128 and live flags through emitted blocks."""
import platform
import random
import shutil
import struct
import sys
import unittest

from tests.test_sse_compare import CODE, DATA, cpu_for, select
from tests.test_sse41_extrema import backends
from tests.test_vex_test import flags, load, oracle
from tests import test_ssse3_horizontal
from xpider_emu import blockcompiler, codegen
from xpider_emu.memory import MemoryFault


def vectors():
    rng=random.Random(0x17128)
    for bit in range(128):
        one=(1<<bit).to_bytes(16,"little")
        rest=((1<<128)-1-(1<<bit)).to_bytes(16,"little")
        for a,b in ((one,one),(rest,one),(one,bytes(16)),(one,b"\xff"*16)):
            yield a+rng.randbytes(16),b+rng.randbytes(16)
    for _ in range(64):
        yield rng.randbytes(32),rng.randbytes(32)


def encoded(operand,w=0):
    rex=0x44|(8 if w else 0)
    if operand=="register":
        return bytes((0x66,rex|1,0x0f,0x38,0x17,0xcf))
    if operand=="alias":
        return bytes((0x66,rex|1,0x0f,0x38,0x17,0xc9))
    return bytes((0x66,rex,0x0f,0x38,0x17,0x08))


class PtestTests(unittest.TestCase):
    def exercise(self,backend,a,b,operand,w=0):
        insn=encoded(operand,w)
        if operand=="alias":b=a
        # A previous flag writer, PTEST, neutral vector move and both
        # condition consumers must all see the correct order in one block.
        prefix=bytes.fromhex("48 83 fb 00")
        suffix=bytes.fromhex("45 0f 10 c9 0f 94 c3 0f 92 c1 f4")
        cpu=cpu_for(prefix+insn+suffix,b[:16],16)
        load(cpu,9,a);load(cpu,15,b)
        cpu.flags.update({k:True for k in cpu.flags})
        before=(dict(cpu.xmm),dict(cpu.ymm_high))
        select(cpu,backend)
        try:
            self.assertEqual(cpu.run(20),6)
            expected=oracle(a,b,16,1)
            self.assertEqual(flags(cpu),expected,(backend,operand,w))
            self.assertEqual(cpu.regs["rbx"]&255,bool(expected&64))
            self.assertEqual(cpu.regs["rcx"]&255,bool(expected&1))
            self.assertEqual((dict(cpu.xmm),dict(cpu.ymm_high)),before)
            if backend=="jit":self.assertEqual(cpu.jit_runner.fallbacks,0)
            elif backend=="native":self.assertEqual(cpu.native_runner.fallbacks,0)
            elif backend=="block":
                self.assertEqual(cpu.native_runner.fallbacks,1)
                self.assertEqual(cpu.native_runner.executed,5)
        finally:
            if cpu.native_runner is not None:cpu.native_runner.close()

    def test_all_bit_positions_and_operand_forms_across_engines(self):
        for backend in backends():
            for n,(a,b) in enumerate(vectors()):
                for operand in ("register","memory","alias"):
                    self.exercise(backend,a,b,operand,w=n%2)

    def test_rip_relative_and_scaled_index_aligned_exact_spans(self):
        a,b=next(vectors())
        rip=bytes.fromhex("66 4c 0f 38 17 0d")
        rip+=struct.pack("<i",DATA-(CODE+len(rip)+4))
        sib=bytes.fromhex("66 44 0f 38 17 4c 88 08") # [rax+rcx*4+8]
        for backend in backends():
            for insn in (rip,sib):
                cpu=cpu_for(insn+b"\xf4",b[:16],16)
                load(cpu,9,a);load(cpu,15,b)
                cpu.regs["rax"]=DATA-16;cpu.regs["rcx"]=2
                select(cpu,backend)
                try:
                    self.assertEqual(cpu.run(10),2)
                    self.assertEqual(flags(cpu),oracle(a,b,16,1))
                    if backend=="block":self.assertEqual(cpu.native_runner.executed,1)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()

    def test_alignment_and_short_read_do_not_publish_flags(self):
        a,b=next(vectors())
        for backend in backends():
            for offset,span in ((0,15),(1,32),(15,32)):
                # CMP sets ZF/PF and clears CF/SF/OF. Failure must keep those
                # live flags, not the pre-block flags or a partial reduction.
                cpu=cpu_for(bytes.fromhex("48 83 fb 00")+encoded("memory")+b"\xf4",
                            b[:min(16,span)],span)
                cpu.regs["rax"]=DATA+offset
                load(cpu,9,a);load(cpu,15,b)
                before=(dict(cpu.xmm),dict(cpu.ymm_high))
                cpu.flags.update({k:True for k in cpu.flags})
                select(cpu,backend)
                try:
                    with self.assertRaises(MemoryFault):
                        cpu.run(10)
                    self.assertEqual(flags(cpu),0x44)
                    self.assertEqual((dict(cpu.xmm),dict(cpu.ymm_high)),before)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()

    def test_branch_immediately_consumes_new_flags(self):
        for backend in backends():
            for value,expected in ((bytes(16),1),(b"\xff"*16,2)):
                # JZ skips the first mov and unconditional jump; flags
                # are consumed at the end of the PTEST compiled block.
                code=encoded("register")+bytes.fromhex("74 07 b8 02 00 00 00 eb 05 b8 01 00 00 00 f4")
                cpu=cpu_for(code);load(cpu,9,value+bytes(16));load(cpu,15,b"\xff"*32)
                select(cpu,backend)
                try:
                    cpu.run(10)
                    self.assertEqual(cpu.regs["rax"],expected)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()

    @unittest.skipUnless(codegen.available(),"native block emitter unavailable")
    def test_strict_new_ir_and_decoded_form(self):
        reg=codegen.xmm_ptest(9,src=15);mem=codegen.xmm_ptest(9,base=0)
        for operand,operation in (("register",reg),("memory",mem)):
            cpu=cpu_for(encoded(operand)+b"\xf4")
            decoded=blockcompiler.decode_block(cpu.memory,CODE)
            self.assertEqual(decoded.operations,(operation,))
            codegen.compile_block([operation]).close()
        for bad in ((reg[0]|codegen.WIDTH_32,*reg[1:]),(reg[0],16,*reg[2:]),
                    (reg[0],reg[1],16,*reg[3:]),(*reg[:3],1,reg[4]),
                    (*reg[:4],1),(*mem[:4],mem[4]|0x4000)):
            with self.assertRaises(codegen.BlockRejected):codegen.compile_block([bad])

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 SSE4.1 oracle unavailable")
    def test_real_sse41_flags(self):
        asm=[".text",".globl products","products:"]
        data,expected=bytearray(),bytearray()
        for a,b in vectors():
            at=len(data);data+=a[:16]+b[:16]
            asm.extend((f"movups {at}(%rdi), %xmm9",f"movups {at+16}(%rdi), %xmm15"))
            for source,other in (("%xmm15",b),(f"{at+16}(%rdi)",b),("%xmm9",a)):
                out=len(expected);expected+=struct.pack("<H",oracle(a,other,16,1))
                asm.extend((f"ptest {source}, %xmm9","pushfq","pop %rax",
                            "and $0x8c5, %eax",f"mov %ax, {out}(%rsi)"))
        asm.extend(("ret",'.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,expected,"sse4.1")
