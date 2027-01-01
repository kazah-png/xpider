"""Public GFX10 scaling operations in the fixed wave FP32/FP16 mode."""
import itertools
import math
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END, MASK
from tests.test_rdna_round import vop2
from tests.test_rdna_ternary import LOAD_TRIPLES, data_for
from tests.test_rdna_binary_e64 import binary
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

F16, F32 = 59, 866


def encode(op, dst, a, b, wide=True):
    if op == F32:
        assert wide
        return (0xD4000000 | op<<16 | dst, a | b<<9)
    return binary(op,dst,a,b) if wide else (vop2(op,dst,a,b-256),)


def bits(x, half=False):
    return int.from_bytes(struct.pack("<e" if half else "<f",x),"little")


def reference(op, a, b):
    # Binary64 is exact for a binary16/32 number scaled by a power
    # of two throughout the entire output rounding interval. Bound
    # the oracle exponent outside that interval before calling libm.
    half=op==F16
    width=16 if half else 32
    mask=(1<<width)-1
    sign=1<<(width-1)
    value=struct.unpack("<e" if half else "<f",(a&mask).to_bytes(width//8,"little"))[0]
    power=int.from_bytes((b&mask).to_bytes(width//8,"little"),"little",signed=True)
    if math.isnan(value):
        return 0x7e00 if half else 0x7fc00000
    if not value or math.isinf(value):
        return a&mask
    power=max(-512,min(512,power))
    scaled=math.ldexp(value,power)
    try:
        return bits(scaled,half)
    except OverflowError:
        return (0x7c00 if half else 0x7f800000) | (a&sign)


def compare(test, op, pairs, wides):
    for wide in wides:
        code=words(*LOAD_TRIPLES,*encode(op,0,260,261,wide),END)
        for start in range(0,len(pairs),32):
            batch=list(pairs[start:start+32])
            data=data_for([(a,b,0) for a,b in batch]+[(0,0,0)]*(32-len(batch)))
            expected=tuple(reference(op,a,b) for a,b in batch)
            test.assertEqual(execute_wave32(code,global_data=data)[:len(batch)],expected,
                             (op,wide,start))


class LdexpTests(unittest.TestCase):
    def test_exact_public_encodings_and_half_all_words(self):
        for op,wide,raw in ((F16,False,(1,5,10,0x76)),
                            (F16,True,(5,0,0x3b,0xd5,1,5,2,0)),
                            (F32,True,(5,0,0x62,0xd7,1,5,2,0))):
            self.assertEqual(words(*encode(op,5,257,258,wide)),bytes(raw))
        rng=random.Random(0x1de16)
        # All half words, near underflow/normal/overflow transitions,
        # and a second independent signed power sequence. High halves
        # are deliberately dirty, including the exponent's high word.
        pairs=[]
        for a in range(65536):
            value=struct.unpack("<e",(a&0x7fff).to_bytes(2,"little"))[0]
            exponent=math.frexp(value)[1] if math.isfinite(value) and value else 0
            power=rng.choice((-24-exponent,-23-exponent,-13-exponent,16-exponent,
                              17-exponent,-1,0,1,-32768,32767))
            pairs.append((a|rng.getrandbits(16)<<16,(power&0xffff)|rng.getrandbits(16)<<16))
        compare(self,F16,pairs,(False,True))

    def test_single_all_exponents_and_extreme_powers(self):
        values=[sign<<31|e<<23|m for sign in (0,1) for e in range(256)
                for m in (0,1,0x3fffff,0x400000,0x7ffffe,0x7fffff)]
        rng=random.Random(0x1de32)
        pairs=[]
        for a in values:
            number=struct.unpack("<f",(a&0x7fffffff).to_bytes(4,"little"))[0]
            exponent=math.frexp(number)[1] if math.isfinite(number) and number else 0
            for power in (-149-exponent,-148-exponent,-125-exponent,128-exponent,
                          129-exponent,-1,0,1,-2**31,2**31-1):
                pairs.append((a,power&MASK))
        pairs.extend((rng.getrandbits(32),rng.choice((rng.getrandbits(32),rng.randrange(-300,301)&MASK)))
                     for _ in range(4096))
        compare(self,F32,pairs,(True,))

    def test_directed_ties_signed_zero_and_inverse(self):
        for op,one,minimum,normal,maximum,sign in (
                (F16,0x3c00,1,0x400,0x7bff,0x8000),
                (F32,0x3f800000,1,0x800000,0x7f7fffff,0x80000000)):
            mask=0xffff if op==F16 else MASK
            pairs=list(itertools.product((0,sign,1,sign|1,3,sign|3,normal-1,normal,
                                          normal+1,one,maximum,sign|maximum,maximum+1,
                                          (sign|maximum)+1,maximum+2,sign|maximum+2),
                                         tuple(x&mask for x in (-2,-1,0,1,2,-512,512,-32768,32767))))
            compare(self,op,pairs,(False,True) if op==F16 else (True,))
            self.assertEqual(reference(op,1,-1),0)
            self.assertEqual(reference(op,sign|1,-1),sign)
            self.assertEqual(reference(op,3,-1),2)
            self.assertEqual(reference(op,normal-1,1),2*(normal-1))
        # Decompose then reassemble finite binary32, including subnormals.
        rng=random.Random(21)
        raw=[0,0x80000000,1,0x80000001,0x7fffff,0x800000,0x7f7fffff]
        raw.extend(rng.randrange(0x7f800000)|(rng.randrange(2)<<31) for _ in range(1017))
        for i in range(0,len(raw),32):
            batch=raw[i:i+32]
            code=words(*LOAD_TRIPLES,unary(63,5,260),unary(64,6,260),
                       *encode(F32,0,262,261),END)
            self.assertEqual(execute_wave32(code,global_data=data_for([(a,0,0) for a in batch])),tuple(batch))

    def test_constants_aliases_masks_and_invalid_encodings(self):
        for op,one in ((F16,0x3c00),(F32,0x3f800000)):
            for wide in (False,True) if op==F16 else (True,):
                pairs=[(one|0xdead0000 if op==F16 else one,(i-16)&MASK,0x80000000+i)
                       for i in range(32)]
                for dst in (4,5,31):
                    code=words(*LOAD_TRIPLES,*encode(op,dst,260,261,wide),unary(1,0,256+dst),END)
                    self.assertEqual(execute_wave32(code,global_data=data_for(pairs)),
                                     tuple(reference(op,a,b) for a,b,_ in pairs))
                for mask in (0,0xaaaaaaaa,0x80000001,MASK):
                    code=words(*LOAD_TRIPLES,unary(1,0,262),0x7d8c00c1,0xbf008080,
                               0xbefe03ff,mask,*encode(op,0,260,261,wide),
                               0xbefe03c1,0xbf850001,unary(1,0,128),0x02000080,END)
                    self.assertEqual(execute_wave32(code,global_data=data_for(pairs)),
                                     tuple(reference(op,a,b) if mask&1<<i else c
                                           for i,(a,b,c) in enumerate(pairs)))
                for a,setup,suffix in ((255,(),(one,)),(31,(0xbe9f03ff,one),()),(242,(),())):
                    code=words(*setup,unary(1,2,255),MASK,*encode(op,0,a,258,wide),*suffix,END)
                    self.assertEqual(execute_wave32(code),(reference(op,one,MASK),)*32)
                if wide:
                    for selector,power,suffix,prefix in ((193,MASK,(),()),(255,17,(17,),()),
                                                        (31,3,(),(0xbe9f03ff,3)),(240,0x3800 if op==F16 else 0x3f000000,(),())):
                        code=words(*prefix,unary(1,2,255),one,*encode(op,0,258,selector),*suffix,END)
                        self.assertEqual(execute_wave32(code),(reference(op,one,power),)*32)
                    first,second=encode(op,0,256,257)
                    for a,b in ((first|0x100,second),(first|0x8000,second),
                                (first,second|1<<18),(first,second|1<<31)):
                        with self.assertRaises(WaveProgramError):
                            execute_wave32(words(a,b,END))
                    with self.assertRaises(WaveProgramError):
                        execute_wave32(words(first))
                    with self.assertRaises(WaveProgramError):
                        execute_wave32(words(*encode(op,0,256,255)))
                for dst,a,b in ((32,256,257),(0,288,257),(0,256,288),(0,249,257)):
                    with self.assertRaises(WaveProgramError):
                        execute_wave32(words(*encode(op,dst,a,b,wide),END))

    def test_authored_guest_scaling_texture(self):
        output,data=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        shader=[*LOAD_TRIPLES,*encode(F16,7,260,261,False),unary(11,7,263),
                *encode(F32,0,263,262),unary(7,0,256),
                vop2(28,0,255,0),0xff000000,END]
        # Distinct half values and mixed powers, all integral after scaling.
        inputs=[(bits(float(i),True),(-1)&MASK,1) for i in range(32)]
        payload=data_for(inputs)
        commands=[CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,
                  data,len(payload),CMD_SET_TEXTURE,output,32,1,
                  CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        expected=words(*(0xff000000|i for i in range(32)))
        for backend in backends():
            cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,gpu=True,backend=backend)
            try:
                write_commands(cpu.memory,shader,TEXTURE_ADDRESS)
                cpu.memory.write(VRAM_BASE+data,payload)
                cpu.run(max_steps=100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.memory.read(VRAM_BASE+output,128),expected)
                self.assertEqual(cpu.gpu.present()[:128],expected)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
