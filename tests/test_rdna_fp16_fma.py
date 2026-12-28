"""One exact GFX10 half FMA; low destination half with preserved high bits."""
from bisect import bisect_left
from fractions import Fraction
import itertools
import math
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END, MASK
from tests.test_rdna_round import vop2
from tests.test_rdna_ternary import ternary, LOAD_TRIPLES, data_for
from tests.test_rdna_fp16_arithmetic import half_bits, half_value
from tests.test_rdna_fp16_extrema import EDGES
from tests.test_rdna_fp16 import convert, WIDEN
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

FMA=843
# Independent rational table of positive finite binary16 values.
GRID=tuple(Fraction.from_float(half_value(i)) for i in range(0x7c00))


def reference(a,b,c):
    x,y,z=map(half_value,(a,b,c))
    if not all(map(math.isfinite,(x,y,z))):
        result=x*y+z
        if math.isnan(result):return 0x7e00
        return 0xfc00 if result<0 else 0x7c00
    value=Fraction.from_float(x)*Fraction.from_float(y)+Fraction.from_float(z)
    if not value:
        # Distinguish exact cancellation from two signed zero terms.
        product_negative=math.copysign(1.0,x)!=math.copysign(1.0,y)
        return 0x8000 if (not x or not y) and not z and product_negative and math.copysign(1.0,z)<0 else 0
    sign=0x8000 if value<0 else 0
    value=abs(value)
    if value>=65520:return sign|0x7c00
    index=bisect_left(GRID,value)
    if index==len(GRID):return sign|0x7bff
    if not index or GRID[index]==value:return sign|index
    left,right=value-GRID[index-1],GRID[index]-value
    if left<right or (left==right and index&1):index-=1
    return sign|index


def instruction(dst=0,a=260,b=261,c=262):
    return ternary(FMA,dst,a,b,c)


def run(triples,dst=0):
    code=[*LOAD_TRIPLES]
    if dst not in (4,5,6):
        code.append(unary(1,dst,262))
    code.extend(instruction(dst))
    if dst:code.append(unary(1,0,256+dst))
    code.append(END)
    data=data_for(list(triples)+[(0,0,0)]*(32-len(triples)))
    return execute_wave32(words(*code),global_data=data)[:len(triples)]


def expected(triple,dst=0):
    old=triple[dst-4] if dst in (4,5,6) else triple[2]
    return (old&0xffff0000)|reference(*triple)


class HalfFmaTests(unittest.TestCase):
    def test_all_half_patterns_and_permuted_partners(self):
        rng=random.Random(843)
        for start in range(0,65536,32):
            batch=[(a|rng.getrandbits(16)<<16,
                    ((a*25173+13849)&0xffff)|rng.getrandbits(16)<<16,
                    ((a*109+0x8001)&0xffff)|rng.getrandbits(16)<<16)
                   for a in range(start,start+32)]
            self.assertEqual(run(batch),tuple(expected(v) for v in batch),start)

    def test_directed_triples_and_exact_fraction_rounding(self):
        rng=random.Random(0xf843)
        triples=list(itertools.product(EDGES,repeat=3))
        triples += [tuple(rng.getrandbits(32) for _ in range(3)) for _ in range(8192)]
        for start in range(0,len(triples),32):
            batch=triples[start:start+32]
            self.assertEqual(run(batch),tuple(expected(v) for v in batch),start)

    def test_fusion_cancellation_and_signed_zero(self):
        examples=(
            ((0x3c01,0x3c01,0xbc02),0x0010),
            ((0x0001,0x3800,0),0), # half of minimum subnormal ties down
            ((0x8001,0x3800,0),0x8000),
            ((0x0003,0x3800,0),0x0002),
            ((0x3c00,0x3c00,0xbc00),0),
            ((0x8000,0x3c00,0x8000),0x8000),
            ((0,0xbc00,0),0),
            ((0x7bff,0x4000,0xfbff),0x7bff), # unrounded product overflows if not fused
            ((0x7c00,0,0),0x7e00),
            ((0x7c00,0x3c00,0xfc00),0x7e00),
            ((0x7c01,0x3c00,0),0x7e00),
            ((0xfc00,0xbc00,0x3c00),0x7c00),
        )
        for triple,want in examples:
            dirty=tuple(v|0xabcd0000 for v in triple)
            self.assertEqual(reference(*dirty),want)
            self.assertEqual(run([dirty]*32),(0xabcd0000|want,)*32)

    def test_aliases_masks_typed_constants_and_scalar_literals(self):
        triples=[(EDGES[i%len(EDGES)]|0xdead0000,half_bits(i-16)|0xabcd0000,
                  half_bits(32-i)|0xfedc0000) for i in range(32)]
        for dst in (0,4,5,6,31):
            self.assertEqual(run(triples,dst),tuple(expected(t,dst) for t in triples))
        for mask in (0,0xaaaaaaaa,0x80000001,MASK):
            code=words(*LOAD_TRIPLES,unary(1,0,262),
                       0x7d8c00c1,0xbf008080,0xbefe03ff,mask,
                       *instruction(),0xbefe03c1,
                       0xbf850001,unary(1,0,128),0x02000080,END)
            self.assertEqual(execute_wave32(code,global_data=data_for(triples)),
                             tuple(expected(t) if mask&1<<i else t[2] for i,t in enumerate(triples)))
        for selector,v in enumerate((0.5,-0.5,1.0,-1.0,2.0,-2.0,4.0,-4.0),240):
            for side in range(3):
                raw=[0x3c01,0x4000,0xbc00]
                raw[side]=half_bits(v)
                sources=[257,258,259];sources[side]=selector
                code=words(unary(1,1,255),0xdead3c01,unary(1,2,255),0xabcd4000,
                           unary(1,3,255),0x7654bc00,unary(1,0,259),
                           *instruction(0,*sources),END)
                self.assertEqual(execute_wave32(code),(0x76540000|reference(*raw),)*32)
        # One shared literal and one scalar register plus typed inline.
        code=words(0xbe9f03ff,0xdead4000,unary(1,0,255),0xfedc0000,
                   *instruction(0,255,31,242),0xabcd3c01,END)
        self.assertEqual(execute_wave32(code),(0xfedc0000|reference(0x3c01,0x4000,0x3c00),)*32)

    def test_encoding_reserved_fields_and_literal_boundary(self):
        self.assertEqual(words(*instruction(5,257,258,259)),
                         bytes((5,0,0x4b,0xd7,1,5,14,4)))
        first,second=instruction()
        for bit in (8,9,10,15):
            with self.assertRaises(WaveProgramError):execute_wave32(words(first|1<<bit,second,END))
        for bit in range(27,32):
            with self.assertRaises(WaveProgramError):execute_wave32(words(first,second|1<<bit,END))
        for dst,a,b,c in ((32,256,257,258),(0,288,257,258),(0,256,249,258),
                          (0,256,257,32),(0,1,2,3)):
            with self.assertRaises(WaveProgramError):execute_wave32(words(*instruction(dst,a,b,c),END))
        with self.assertRaisesRegex(WaveProgramError,"literal"):
            execute_wave32(words(*instruction(0,255,257,258)))
        with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
            execute_wave32(words(0xbf820002,*instruction(0,255,257,258),0,END))

    def test_authored_fused_gradient_four_backends(self):
        output,data_offset=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        shader=[*LOAD_TRIPLES,*instruction(3,260,261,262),
                *convert(WIDEN,3,259,True),unary(7,3,259),
                vop2(28,0,255,3),0xff000000,END]
        values=[(half_bits(i)|0xdead0000,half_bits(3),half_bits(7)) for i in range(32)]
        commands=[CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,data_offset,512,
                  CMD_SET_TEXTURE,output,32,1,CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        want=words(*(0xff000000|i*3+7 for i in range(32)))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                write_commands(cpu.memory,shader,TEXTURE_ADDRESS)
                cpu.memory.write(VRAM_BASE+data_offset,data_for(values))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.memory.read(VRAM_BASE+output,128),want)
                self.assertEqual(cpu.gpu.present()[:128],want)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
