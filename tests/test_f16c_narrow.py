"""VCVTPS2PH four rounding modes, binary16 boundaries and exact destinations."""
import bisect
import platform
import random
import shutil
import struct
import sys
import unittest

from tests import test_ssse3_horizontal
from tests.test_f16c_widen import oracle as widen
from tests.test_sse_compare import CODE, DATA, OUTPUT, HIGH, cpu_for, select
from tests.test_sse41_extrema import backends
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault

HALVES=tuple(struct.unpack("<e",struct.pack("<H",i))[0] for i in range(0x7c00))


def oracle(raw, immediate):
    sign=(raw>>16)&0x8000
    fp=struct.unpack("<f",struct.pack("<I",raw))[0]
    if raw&0x7f800000==0x7f800000:
        payload=raw&0x7fffff
        return sign|0x7c00|((payload>>13)|0x200 if payload else 0)
    mode=0 if immediate&4 else immediate&3
    x=abs(fp)
    above=bisect.bisect_left(HALVES,x)
    if above<len(HALVES) and HALVES[above]==x:
        return sign|above
    away=mode==1 and sign or mode==2 and not sign
    if mode==0:
        if above==len(HALVES):
            return sign|(0x7c00 if x>=65520.0 else 0x7bff)
        lo=above-1
        lower,upper=x-HALVES[lo],HALVES[above]-x
        if lower<upper or (lower==upper and not lo&1):
            return sign|lo
        return sign|above
    return sign|(above if away else above-1)


def bits32(value):
    return struct.unpack("<I",struct.pack("<f",value))[0]


def witnesses():
    # Around every 127th adjacent positive binary16 pair, test the exact
    # midpoint and both adjacent binary32 patterns. Include every exponent
    # boundary and the zero/min-subnormal and finite/infinite thresholds.
    values=set()
    pairs=set(range(0,0x7bff,127))
    pairs.update(i for boundary in range(0,0x7c00,1024)
                 for i in (boundary-2,boundary-1,boundary,boundary+1)
                 if 0<=i<0x7bff)
    for i in sorted(pairs):
        midpoint=bits32((HALVES[i]+HALVES[i+1])/2)
        values.update((midpoint-1,midpoint,midpoint+1,bits32(HALVES[i]),bits32(HALVES[i+1])))
    for boundary in (0x00000000,0x00800000,0x33000000,0x33800000,0x38800000,
                     0x477fe000,0x477ff000,0x47800000,0x7f800000,0x7fc00000,0x7fffffff):
        values.update(boundary+d for d in (-2,-1,0,1,2) if 0<=boundary+d<=0x7fffffff)
    signed=[value|sign for value in sorted(values) for sign in (0,0x80000000)]
    rng=random.Random(0x16c1d)
    signed.extend(rng.getrandbits(32) for _ in range(2048))
    return signed


def vex(bits,map_byte=0x63,flags=0):
    return bytes((0xc4,map_byte,0x79|(4 if bits==256 else 0)|flags,0x1d))


def group_program(bits,batch,immediate):
    code=bytearray()
    for i in range(len(batch)):
        at=i*(bits//8)
        out=i*48
        code+=bytes.fromhex("c57c10b8" if bits==256 else "440f10b8")+struct.pack("<i",at)
        code+=vex(bits)+b"\xba"+struct.pack("<i",out)+bytes((immediate,))  # narrow memory destination
        code+=vex(bits,0x43)+b"\xf9"+bytes((immediate,))  # XMM9 from XMM/YMM15
        code+=bytes.fromhex("440f118a")+struct.pack("<i",out+16)
        code+=vex(bits,0x43)+b"\xff"+bytes((immediate,))  # alias dest XMM15
        code+=bytes.fromhex("440f11ba")+struct.pack("<i",out+32)
    return bytes(code)+b"\xf4"


class SingleToHalfTests(unittest.TestCase):
    def check_batches(self,backend,bits,immediate,values):
        lanes=bits//32
        padded=list(values)+[0]*(-len(values)%lanes)
        groups=[padded[i:i+lanes] for i in range(0,len(padded),lanes)]
        for start in range(0,len(groups),64):
            batch=groups[start:start+64]
            payload=b"".join(struct.pack(f"<{lanes}I",*g) for g in batch)
            narrow=[struct.pack(f"<{lanes}H",*(oracle(raw,immediate) for raw in g)) for g in batch]
            expected=b"".join(n+b"!"*(16-len(n))+(n+bytes(16-len(n)))*2 for n in narrow)
            cpu=cpu_for(group_program(bits,batch,immediate),payload)
            cpu.memory.write(OUTPUT,b"!"*4096)
            flags=dict(cpu.flags)
            select(cpu,backend)
            try:
                self.assertEqual(cpu.run(1000),len(batch)*6+1)
                self.assertEqual(cpu.memory.read(OUTPUT,len(expected)),expected,(backend,bits,immediate,start))
                self.assertEqual(cpu.memory.read(DATA,len(payload)),payload)
                self.assertEqual(cpu.flags,flags)
                for reg in (9,15):
                    self.assertEqual(cpu.xmm[f"xmm{reg}"],int.from_bytes(narrow[-1],"little"))
                    self.assertEqual(cpu.ymm_high[reg],0)
                if backend=="jit": self.assertEqual(cpu.jit_runner.fallbacks,0)
                elif backend=="native": self.assertEqual(cpu.native_runner.fallbacks,0)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()

    def test_roundtrip_every_half_pattern(self):
        values=[int.from_bytes(widen(i.to_bytes(2,"little")),"little") for i in range(65536)]
        for backend in backends():
            for bits in (128,256):
                self.check_batches(backend,bits,0,values)

    def test_directed_rounding_midpoints_boundaries_and_seeded_words(self):
        values=witnesses()
        for backend in backends():
            for bits in (128,256):
                for immediate in (0,1,2,3,7):
                    self.check_batches(backend,bits,immediate,values)

    def test_all_immediate_bytes_and_fixed_mxcsr_direction(self):
        values=(0x33000000,0xb3000000,0x477ff000,0xc77ff000,1,0x80000001,0x7f800001,0xff800001)
        for backend in backends():
            for bits in (128,256):
                for immediate in range(256):
                    self.check_batches(backend,bits,immediate,values)

    def test_exact_unaligned_rip_and_scaled_index_destinations(self):
        values=(0,0x80000000,0x33000001,0x7f800001,0xff800000,0x3f800000,0x477ff000,0x35555555)
        for bits in (128,256):
            width=bits//16
            source=struct.pack(f"<{bits//32}I",*values[:bits//32])
            want=struct.pack(f"<{bits//32}H",*(oracle(v,0) for v in values[:bits//32]))
            address=DATA+17
            rip=vex(bits)+b"\x0d"
            rip+=struct.pack("<i",address-(CODE+len(rip)+5))+b"\0"
            sib=vex(bits,0x23)+b"\x4c\x80\x00\x00"
            for instr in (rip,sib):
                for mode in ("exact","short","readonly","split"):
                    for backend in backends():
                        cpu=cpu_for(instr+b"\xf4",b"",1)
                        cpu.memory.unmap(DATA,1)
                        if mode=="split":
                            cpu.memory.map(address,width//2,"rw",b"!"*(width//2))
                            cpu.memory.map(address+width//2,width//2,"rw",b"!"*(width//2))
                        else:
                            size=width-1 if mode=="short" else width
                            cpu.memory.map(address,size,"r" if mode=="readonly" else "rw",b"!"*size)
                        cpu.regs["rax"]=DATA+1
                        cpu.regs["r8"]=4
                        cpu.xmm["xmm9"]=int.from_bytes(source[:16],"little")
                        cpu.ymm_high[9]=int.from_bytes(source[16:],"little")
                        prior=(cpu.xmm["xmm9"],cpu.ymm_high[9],dict(cpu.flags))
                        select(cpu,backend)
                        try:
                            if mode=="exact":
                                self.assertEqual(cpu.run(10),2)
                                self.assertEqual(cpu.memory.read(address,width),want)
                            else:
                                with self.assertRaises(MemoryFault):cpu.run(10)
                                if mode=="split":
                                    self.assertEqual(cpu.memory.read(address,width//2),b"!"*(width//2))
                                    self.assertEqual(cpu.memory.read(address+width//2,width//2),b"!"*(width//2))
                                else:
                                    self.assertEqual(cpu.memory.read(address,size),b"!"*size)
                            self.assertEqual((cpu.xmm["xmm9"],cpu.ymm_high[9],cpu.flags),prior)
                        finally:
                            if cpu.native_runner is not None:cpu.native_runner.close()

    def test_reserved_encodings_before_any_destination_write(self):
        for bits in (128,256):
            for third in (0xf9,0x71,0x78,0x7a,0x7b):
                instr=bytes((0xc4,0x63,third|(4 if bits==256 else 0),0x1d,0x08,0,0xf4))
                for backend in backends():
                    cpu=cpu_for(instr)
                    cpu.regs["rax"]=0xdeadbeef
                    cpu.xmm["xmm9"]=HIGH
                    before=dict(cpu.flags)
                    select(cpu,backend)
                    try:
                        with self.assertRaises(UnsupportedInstruction):cpu.run(10)
                        self.assertEqual(cpu.xmm["xmm9"],HIGH)
                        self.assertEqual(cpu.ymm_high[9],HIGH)
                        self.assertEqual(cpu.flags,before)
                    finally:
                        if cpu.native_runner is not None:cpu.native_runner.close()

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 oracle unavailable")
    def test_host_f16c_all_half_midpoints_and_rounding_directions(self):
        values=[]
        for i in range(0x7bff):
            middle=bits32((HALVES[i]+HALVES[i+1])/2)
            values.extend((middle-1,middle,middle+1,(middle-1)|0x80000000,
                           middle|0x80000000,(middle+1)|0x80000000))
        values+=witnesses()
        # Round to eight lanes for the larger VEX width.
        values+=[0]*(-len(values)%8)
        data=struct.pack(f"<{len(values)}I",*values)
        for bits in (128,256):
            width=bits//8
            vector="ymm" if bits==256 else "xmm"
            for immediate in (0,1,2,3,7):
                want=struct.pack(f"<{len(values)}H",*(oracle(v,immediate) for v in values))
                asm=[".text",".globl products","products:",
                     "xor %eax,%eax","xor %ecx,%ecx","1:",
                     f"vmovups (%rdi,%rax), %{vector}9",
                     f"vcvtps2ph ${immediate}, %{vector}9, (%rsi,%rcx)",
                     f"add ${width},%rax",f"add ${width//2},%rcx",
                     f"cmp ${len(data)},%rax","jb 1b","vzeroupper","ret",
                     '.section .note.GNU-stack,"",@progbits']
                test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,want,"f16c")
