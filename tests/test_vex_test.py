"""Read-only VPTEST and sign-only VTESTPS/PD, at both vector widths."""
import platform
import random
import shutil
import struct
import sys
import unittest
from unittest.mock import patch

from tests.test_sse_compare import CODE, DATA, cpu_for, select
from tests.test_sse41_extrema import backends
from tests import test_ssse3_horizontal
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault

FORMS = ((0x17, "vptest", 1), (0x0E, "vtestps", 32), (0x0F, "vtestpd", 64))


def pairs():
    rng = random.Random(73041)
    zero, ones = bytes(32), b"\xff"*32
    # Distinguish both halves, sign bits from payloads, and both reductions.
    for bit in (0, 30, 31, 32, 63, 64, 95, 127, 128, 159, 191, 255):
        single = (1 << bit).to_bytes(32, "little")
        other = ((1 << bit) ^ ((1<<256)-1)).to_bytes(32, "little")
        yield zero, single
        yield single, single
        yield other, single
        yield single, ones
        yield ones, zero
    for _ in range(32):
        yield rng.randbytes(32), rng.randbytes(32)


def oracle(a, b, width, lane):
    # Enumerate selected individual bits, not whole vector masks.
    left = {i for i in range(lane-1, width*8, lane) if (a[i//8] >> (i%8)) & 1}
    right = {i for i in range(lane-1, width*8, lane) if (b[i//8] >> (i%8)) & 1}
    return (0x40 if left.isdisjoint(right) else 0) | (1 if right <= left else 0)


def code(op, width, modrm, w=0, decoded=0, second=0x42):
    return bytes((0xC4, second, (((~decoded)&15)<<3) | (4 if width==32 else 0)
                  | (0x80 if w else 0) | 1, op, modrm))


def load(cpu, index, value):
    cpu.xmm[f"xmm{index}"] = int.from_bytes(value[:16], "little")
    cpu.ymm_high[index] = int.from_bytes(value[16:], "little")


def flags(cpu):
    return sum(int(cpu.flags[k])*bit for k,bit in
               (("cf",1),("pf",4),("zf",64),("sf",128),("of",2048)))


class VexTestTests(unittest.TestCase):
    def exercise(self, backend, op, width, lane, a,b, operand, w=0):
        # REX.R and REX.B select xmm/ymm9 and 15; memory is unaligned.
        if operand == "register":
            insn, data = code(op,width,0xCF,w), b"x"
        elif operand == "alias":
            insn, data = code(op,width,0xC9,w), b"x"
            b=a
        else:
            insn, data = code(op,width,0x48,w,second=0x62)+b"\x03", b"xyz"+b
        # SETcc exposes both flags to the next instruction, including fallback
        # transitions. SETcc leaves flags intact.
        cpu=cpu_for(insn+bytes.fromhex("0f94c30f92c1f4"),data)
        load(cpu,9,a); load(cpu,15,b)
        cpu.flags.update({k:True for k in cpu.flags})
        before=(dict(cpu.xmm),dict(cpu.ymm_high))
        select(cpu,backend)
        try:
            self.assertEqual(cpu.run(10),4)
            expected=oracle(a,b,width,lane)
            self.assertEqual(flags(cpu),expected,(backend,op,width,operand))
            self.assertEqual(cpu.regs["rbx"]&255, bool(expected&64))
            self.assertEqual(cpu.regs["rcx"]&255, bool(expected&1))
            self.assertEqual((dict(cpu.xmm),dict(cpu.ymm_high)),before)
            if backend=="native":
                self.assertEqual(cpu.native_runner.fallbacks,0)
        finally:
            if cpu.native_runner is not None: cpu.native_runner.close()

    def test_register_memory_and_alias_across_engines(self):
        for backend in backends():
            for op,_,lane in FORMS:
                for width in (16,32):
                    for a,b in pairs():
                        for operand in ("register","memory","alias"):
                            self.exercise(backend,op,width,lane,a,b,operand)

    def test_vptest_w_is_ignored(self):
        for backend in backends():
            for width in (16,32):
                for a,b in list(pairs())[:12]:
                    self.exercise(backend,0x17,width,1,a,b,"register",w=1)

    def test_exact_unaligned_rip_memory_and_short_span(self):
        a,b=list(pairs())[23]
        for backend in backends():
            for op,_,lane in FORMS:
                for width in (16,32):
                    prefix=code(op,width,0x0D,second=0x62)
                    insn=prefix+struct.pack("<i",DATA+3-(CODE+len(prefix)+4))
                    for missing in (0,1):
                        data=b"xyz"+b[:width-missing]
                        cpu=cpu_for(insn+b"\xf4",data,len(data))
                        load(cpu,9,a);load(cpu,15,b)
                        cpu.flags.update({k:True for k in cpu.flags})
                        before=(dict(cpu.xmm),dict(cpu.ymm_high),flags(cpu))
                        select(cpu,backend)
                        try:
                            if missing:
                                with self.assertRaises(MemoryFault): cpu.run(10)
                                self.assertEqual(flags(cpu),before[2])
                            else:
                                self.assertEqual(cpu.run(10),2)
                                self.assertEqual(flags(cpu),oracle(a,b,width,lane))
                            self.assertEqual((dict(cpu.xmm),dict(cpu.ymm_high)),before[:2])
                        finally:
                            if cpu.native_runner is not None: cpu.native_runner.close()

    def test_reserved_fields_precede_data_access(self):
        for backend in backends():
            for op,_,_ in FORMS:
                for width in (16,32):
                    invalid=[(0,v) for v in range(1,16)]
                    if op!=0x17: invalid.append((1,0))
                    for w,v in invalid:
                        cpu=cpu_for(code(op,width,0x08,w,v,second=0x62)+b"\xf4",b"x")
                        cpu.regs["rax"]=0xdead0000
                        cpu.flags.update({k:True for k in cpu.flags})
                        before=(dict(cpu.xmm),dict(cpu.ymm_high),flags(cpu))
                        select(cpu,backend)
                        try:
                            with self.assertRaises(UnsupportedInstruction): cpu.run(10)
                            self.assertEqual((dict(cpu.xmm),dict(cpu.ymm_high),flags(cpu)),before)
                        finally:
                            if cpu.native_runner is not None: cpu.native_runner.close()

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 AVX oracle unavailable")
    def test_real_avx_flags(self):
        asm=[".text",".globl products","products:"]
        data,expected=bytearray(),bytearray()
        for op,mnemonic,lane in FORMS:
            for a,b in pairs():
                at=len(data);data+=a+b
                asm.extend((f"vmovups {at}(%rdi), %ymm9",f"vmovups {at+32}(%rdi), %ymm15"))
                for width,reg in ((16,"xmm"),(32,"ymm")):
                    for source,other in ((f"%{reg}15",b),(f"{at+32}(%rdi)",b),(f"%{reg}9",a)):
                        out=len(expected)
                        expected+=struct.pack("<H",oracle(a,other,width,lane))
                        asm.extend((f"{mnemonic} {source}, %{reg}9","pushfq","pop %rax",
                                    "and $0x8c5, %eax",f"mov %ax, {out}(%rsi)"))
        asm.extend(("vzeroupper","ret",'.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,expected,"avx")


def exact_pairs():
    rng = random.Random(0xB17)
    for position in range(256):
        one = (1 << position).to_bytes(32, "little")
        # Cycle all three useful result classes; every physical bit is
        # exercised across the operands, including discarded VEX.128 bits.
        if position % 3 == 0:
            yield one, one
        elif position % 3 == 1:
            yield bytes(32), one
        else:
            yield one, bytes(32)
    for _ in range(64):
        # Sparse independently selected bits make CF/ZF meaningful.
        a = rng.getrandbits(256) & rng.getrandbits(256)
        b = rng.getrandbits(256) & rng.getrandbits(256)
        yield a.to_bytes(32, "little"), b.to_bytes(32, "little")


class VexTestDecodedTests(unittest.TestCase):
    def assert_result(self, backend, insn, a, b, width, lane, *, df=True):
        cpu = cpu_for(insn + bytes.fromhex("0f94c30f92c1f4"), b"xyz"+b)
        load(cpu,9,a); load(cpu,15,b)
        cpu.df = df
        cpu.flags.update({k:True for k in cpu.flags})
        before = dict(cpu.xmm), dict(cpu.ymm_high)
        select(cpu,backend)
        try:
            if backend == "jit":
                with patch.object(cpu,"_step_vex",side_effect=AssertionError("redecoded VEX")):
                    cpu.run(10)
                self.assertEqual(cpu.jit_runner.fallbacks,0)
            else:
                cpu.run(10)
            want = oracle(a,b,width,lane)
            self.assertEqual(flags(cpu),want)
            self.assertEqual(cpu.regs["rbx"]&255, bool(want&64))
            self.assertEqual(cpu.regs["rcx"]&255, bool(want&1))
            self.assertEqual((cpu.xmm,cpu.ymm_high),before)
            self.assertEqual(cpu.df,df)
            if backend == "native":
                self.assertEqual(cpu.native_runner.fallbacks,0)
        finally:
            if cpu.native_runner is not None: cpu.native_runner.close()

    def test_direct_jit_register_alias_and_flag_consumers(self):
        for backend in backends():
            for op,_,lane in FORMS:
                for width in (16,32):
                    for a,b in list(pairs())[:24]:
                        self.assert_result(backend,code(op,width,0xCF),a,b,width,lane)
                        self.assert_result(backend,code(op,width,0xC9),a,a,width,lane,df=False)

    def test_direct_jit_unaligned_memory_and_wig(self):
        for backend in backends():
            for op,_,lane in FORMS:
                for width in (16,32):
                    for i,(a,b) in enumerate(list(pairs())[:24]):
                        w = i%2 if op==0x17 else 0
                        self.assert_result(backend,code(op,width,0x48,w,second=0x62)+b"\x03",
                                           a,b,width,lane,df=bool(i%2))

    def test_exact_rip_relative_and_sib_spans(self):
        a,b = list(pairs())[23]
        for backend in backends():
            for op,_,lane in FORMS:
                for width in (16,32):
                    prefix = code(op,width,0x0D,second=0x62)
                    addr=DATA+17
                    rip=prefix+struct.pack("<i",addr-CODE-len(prefix)-4)
                    sib=code(op,width,0x8c,second=0x62)+b"\x88"+struct.pack("<i",5)
                    for insn in (rip,sib):
                        cpu=cpu_for(insn+b"\xf4",b"",1);cpu.memory.unmap(DATA,1)
                        cpu.memory.map(addr,width,"r",b[:width])
                        cpu.regs["rcx"]=3
                        load(cpu,9,a);load(cpu,15,b)
                        cpu.df=True
                        before=dict(cpu.xmm),dict(cpu.ymm_high)
                        select(cpu,backend)
                        try:
                            cpu.run(10)
                            self.assertEqual(flags(cpu),oracle(a,b,width,lane))
                            self.assertEqual((cpu.xmm,cpu.ymm_high),before)
                            self.assertTrue(cpu.df)
                        finally:
                            if cpu.native_runner is not None: cpu.native_runner.close()

    def test_split_short_and_execute_only_spans_leave_flags_untouched(self):
        for backend in backends():
            for op,_,lane in FORMS:
                for width in (16,32):
                    for mode in ("split","short","execute"):
                        cpu=cpu_for(code(op,width,0x48,second=0x62)+b"\x03\xf4",b"",1)
                        cpu.memory.unmap(DATA,1)
                        addr=DATA+3
                        if mode=="split":
                            cpu.memory.map(addr,width//2,"r",bytes(width//2))
                            cpu.memory.map(addr+width//2,width//2,"r",bytes(width//2))
                        else:
                            n=width-1 if mode=="short" else width
                            cpu.memory.map(addr,n,"x" if mode=="execute" else "r",bytes(n))
                        cpu.flags.update({k:True for k in cpu.flags})
                        cpu.df=True
                        before=dict(cpu.xmm),dict(cpu.ymm_high),dict(cpu.flags)
                        select(cpu,backend)
                        try:
                            with self.assertRaises(MemoryFault):cpu.run(10)
                            self.assertEqual((cpu.xmm,cpu.ymm_high,cpu.flags),before)
                            self.assertTrue(cpu.df)
                        finally:
                            if cpu.native_runner is not None:cpu.native_runner.close()

    def test_every_physical_bit_and_seeded_pairs(self):
        for backend in backends():
            for op,_,lane in FORMS:
                for width in (16,32):
                    for i,(a,b) in enumerate(exact_pairs()):
                        self.assert_result(backend,code(op,width,0xCF,w=i%2 if op==0x17 else 0),
                                           a,b,width,lane,df=bool(i%2))

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 AVX oracle unavailable")
    def test_hardware_exact_guest_register_and_memory_bytes(self):
        asm=[".text",".globl products","products:"]
        data,want=bytearray(),bytearray()
        for op,_,lane in FORMS:
            for width in (16,32):
                for i,(a,b) in enumerate(exact_pairs()):
                    at=len(data);data+=a+b"xyz"+b
                    asm.extend((f"vmovups {at}(%rdi), %ymm9",
                                f"vmovups {at+35}(%rdi), %ymm15",
                                f"lea {at+32}(%rdi), %rax"))
                    w=i%2 if op==0x17 else 0
                    for raw in (code(op,width,0xCF,w),
                                code(op,width,0x48,w,second=0x62)+b"\x03"):
                        out=len(want)
                        want+=struct.pack("<H",oracle(a,b,width,lane)|(1024 if i%2 else 0))
                        asm.extend(("std" if i%2 else "cld",
                                    ".byte "+",".join(str(x) for x in raw),
                                    "pushfq","pop %r8","cld","and $0xcc5,%r8d",
                                    f"mov %r8w,{out}(%rsi)"))
        asm.extend(("vzeroupper","ret",'.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,want,"avx")


if __name__=="__main__": unittest.main()
