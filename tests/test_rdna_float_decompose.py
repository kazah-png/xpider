"""Public GFX10 float decomposition, in the fixed wave FP32 mode."""
import math
import random
import struct
import unittest
from fractions import Fraction

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END, MASK
from tests.test_rdna_unary_e64 import encode, LOAD
from tests.test_rdna_round import vop2
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

FRACT, EXPONENT, MANTISSA = 32, 63, 64
OPS = (FRACT, EXPONENT, MANTISSA)


def float_bits(x):
    return struct.unpack("<I", struct.pack("<f",x))[0]


def value(word):
    return struct.unpack("<f",struct.pack("<I",word))[0]


def reference(op,word):
    number = value(word)
    if op != FRACT:
        if not math.isfinite(number) or number == 0:
            return 0 if op==EXPONENT else word
        mantissa, exponent = math.frexp(number)
        return exponent & MASK if op==EXPONENT else float_bits(mantissa)
    if not math.isfinite(number):
        return 0x7fc00000
    exact = Fraction(number) % 1
    # Compare exact rational distances against the neighboring binary32
    # candidates independently of the production significand/FMA path.
    guess = float_bits(float(exact))
    candidates = range(max(0, guess-1), min(0x3f800000,guess+1)+1)
    closest = min(candidates, key=lambda x:(abs(Fraction(value(x))-exact),x&1))
    return min(0x3f7fffff, closest)


class FloatDecomposeTests(unittest.TestCase):
    def test_public_encodings_and_reference_values(self):
        for op,compact,wide in ((FRACT,0x41,0xa0),(EXPONENT,0x7f,0xbf),(MANTISSA,0x81,0xc0)):
            self.assertEqual(words(*encode(op,5,257,False)),bytes((1,compact,10,0x7e)))
            self.assertEqual(words(*encode(op,5,257,True)),bytes((5,0,wide,0xd5,1,1,0,0)))
        samples = [sign<<31|e<<23|m for sign in (0,1) for e in range(256)
                   for m in (0,1,0x3fffff,0x400000,0x400001,0x7ffffe,0x7fffff)]
        # Every subnormal leading-bit position and both directions across
        # exact normalization/rounding boundaries.
        samples.extend(sign<<31|m for sign in (0,1) for i in range(23)
                       for m in (1<<i,(1<<i)-1,(1<<i)|1))
        rng=random.Random(30156)
        samples.extend(rng.getrandbits(32) for _ in range(2048))
        samples.extend([0]*((-len(samples))%32))
        for op in OPS:
            for wide in (False,True):
                shader=words(*LOAD,*encode(op,0,256,wide),END)
                for i in range(0,len(samples),32):
                    lane=samples[i:i+32]
                    got=execute_wave32(shader,global_data=words(*lane))
                    self.assertEqual(got,tuple(reference(op,x) for x in lane),(op,wide,i))

    def test_exact_special_values_and_reconstruction(self):
        raw=[0,0x80000000,1,0x80000001,0x7fffff,0x807fffff,
             0x00800000,0x80800000,0x3f800000,0xbf800000,0x3f000000,0xbf000000,
             0x7f7fffff,0xff7fffff,0x7f800000,0xff800000,0x7fc00123,0xff800001,
             float_bits(-1.25),float_bits(1.25),float_bits(-2**-26),float_bits(2**-26),
             float_bits(-2**-25),float_bits(-(2**-25+2**-48)),float_bits(-2**-24)]
        raw.extend([0]*(32-len(raw)))
        for wide in (False,True):
            result={op:execute_wave32(words(*LOAD,*encode(op,0,256,wide),END),
                                      global_data=words(*raw)) for op in OPS}
            self.assertEqual(result[FRACT][:6],(0,0,1,0x3f7fffff,0x7fffff,0x3f7fffff))
            self.assertEqual(result[EXPONENT][:6],(0,0,-148&MASK,-148&MASK,-126&MASK,-126&MASK))
            self.assertEqual(result[MANTISSA][14:18],tuple(raw[14:18]))
            self.assertEqual(result[FRACT][14:18],(0x7fc00000,)*4)
            self.assertEqual(result[FRACT][18:25],
                             (0x3f400000,0x3e800000,0x3f7fffff,float_bits(2**-26),
                              0x3f7fffff,0x3f7fffff,0x3f7fffff))
            for word,mant,ex in zip(raw,result[MANTISSA],result[EXPONENT]):
                if math.isfinite(value(word)):
                    signed=ex if ex<2**31 else ex-2**32
                    self.assertEqual(float_bits(math.ldexp(value(mant),signed)),word)

    def test_mask_scalar_inline_alias_and_bad_encodings(self):
        raw=[float_bits((i-16)/2) for i in range(32)]
        for op in OPS:
            for wide in (False,True):
                for mask in (0,0xa5000081,MASK):
                    code=words(*LOAD,0x7d8c00c1,0xbf008080,0xbefe03ff,mask,
                               *encode(op,0,256,wide),0xbefe03c1,0xbf850001,
                               unary(1,0,128),0x02000080,END)
                    self.assertEqual(execute_wave32(code,global_data=words(*raw)),
                        tuple(reference(op,v) if mask&1<<i else v for i,v in enumerate(raw)))
                for selector,prefix,word,suffix in (
                    (255,(),0xbf000001,(0xbf000001,)),
                    (31,(0xbe9f03ff,0xbf000001),0xbf000001,()),
                    (287,(unary(1,31,255),0xbf000001),0xbf000001,()),
                    (193,(),MASK,()),(241,(),float_bits(-0.5),())):
                    code=words(*prefix,*encode(op,31,selector,wide),*suffix,unary(1,0,287),END)
                    self.assertEqual(execute_wave32(code),(reference(op,word),)*32)
                for dst,source in ((32,256),(0,288),(0,249)):
                    with self.assertRaises(WaveProgramError):
                        execute_wave32(words(*encode(op,dst,source,wide),END))
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*encode(op,0,255,wide)))
            first,second=encode(op,0,256,True)
            for a,b in ((first|0x8000,second),(first|0x100,second),
                        (first,second|(1<<9)),(first,second|(1<<18)),(first,second|(1<<31))):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(a,b,END))

    def test_authored_guest_gradient(self):
        output,data=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        shader=[0x34020082,0xDC308000,0x037D0001,
                *encode(EXPONENT,4,259,False),*encode(MANTISSA,5,259,True),
                *encode(FRACT,6,259,False),
                vop2(8,5,255,5),float_bits(128.0),unary(7,5,261),
                vop2(8,6,255,6),float_bits(256.0),unary(7,6,262),
                vop2(26,5,136,5),vop2(26,6,144,6),
                vop2(28,0,260,5),vop2(28,0,262,0),0x380000FF,0xFF000000,END]
        values=[float_bits(i+0.5) for i in range(32)]
        commands=[CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,
                  data,128,CMD_SET_TEXTURE,output,32,1,
                  CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        expected=words(*(0xff800000 | int(math.frexp(i+0.5)[0]*128)<<8
                         | math.frexp(i+0.5)[1] for i in range(32)))
        for backend in backends():
            cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,gpu=True,backend=backend)
            try:
                write_commands(cpu.memory,shader,TEXTURE_ADDRESS)
                cpu.memory.write(VRAM_BASE+data,words(*values))
                cpu.run(max_steps=100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.memory.read(VRAM_BASE+output,128),expected)
                self.assertEqual(cpu.gpu.present()[:128],expected)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
