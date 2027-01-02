"""Public GFX10 ordinary reciprocals, exact synthetic numeric results."""
import math
import random
import struct
import unittest
from fractions import Fraction
from functools import lru_cache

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

SINGLE, HALF = 42, 84
OPS = (SINGLE, HALF)


def as_number(raw, half):
    return struct.unpack("<e" if half else "<f",
                         struct.pack("<H" if half else "<I",raw))[0]


def as_bits(number, half):
    return struct.unpack("<H" if half else "<I",
                         struct.pack("<e" if half else "<f",number))[0]


@lru_cache(maxsize=131072)
def exact_value(raw, half):
    return Fraction(as_number(raw, half))


@lru_cache(maxsize=131072)
def expected_raw(op, raw):
    half=op==HALF
    sign=0x8000 if half else 0x80000000
    infinity=0x7c00 if half else 0x7f800000
    signbit=raw&sign
    magnitude=raw&~sign
    if magnitude>infinity:
        return infinity|(0x200 if half else 0x400000)
    if magnitude==infinity:
        return signbit
    smallest_normal=0x0400 if half else 0x00800000
    if not magnitude or (not half and magnitude<smallest_normal):
        return signbit|infinity
    exact=1/exact_value(magnitude,half)
    largest=infinity-1
    max_finite=exact_value(largest,half)
    overflow_midpoint=max_finite+(max_finite-exact_value(largest-1,half))/2
    if exact>=overflow_midpoint:
        return signbit|infinity
    if exact>=max_finite:
        return signbit|largest
    # Search the monotone positive finite bit patterns independently.
    # Choose the nearer exact rational value; on ties choose even.
    lo,hi=0,largest
    while hi-lo>1:
        mid=(lo+hi)//2
        if exact_value(mid,half)<=exact:
            lo=mid
        else:
            hi=mid
    a,b=exact-exact_value(lo,half),exact_value(hi,half)-exact
    rounded=hi if b<a or (a==b and lo&1) else lo
    if not half and rounded<smallest_normal:
        rounded=0
    return signbit|rounded


def reference(op,word):
    return expected_raw(op,word&65535 if op==HALF else word)


class WaveReciprocalTests(unittest.TestCase):
    def test_public_encodings_and_every_half_word(self):
        # LLVM 19.1.7 gfx10_asm_vop1.s, ordinary v5, v1 forms.
        for op,compact,promoted in ((SINGLE,0x55,0xaa),(HALF,0xa9,0xd4)):
            self.assertEqual(words(*encode(op,5,257,False)),bytes((1,compact,10,0x7e)))
            self.assertEqual(words(*encode(op,5,257,True)),bytes((5,0,promoted,0xd5,1,1,0,0)))
        for wide in (False,True):
            code=words(*LOAD,*encode(HALF,0,256,wide),END)
            for start in range(0,65536,32):
                data=[x|((x^0xa5ef)<<16) for x in range(start,start+32)]
                self.assertEqual(execute_wave32(code,global_data=words(*data)),
                                 tuple(reference(HALF,v) for v in data),(wide,start))

    def test_single_every_exponent_seeded_boundaries_and_exact_powers(self):
        samples=[sign<<31|e<<23|m for sign in (0,1) for e in range(256)
                 for m in (0,1,0x3fffff,0x400000,0x400001,0x7ffffe,0x7fffff)]
        rng=random.Random(42084);samples.extend(rng.getrandbits(32) for _ in range(8192))
        for n in range(-126,128):
            q=as_bits(math.ldexp(1.0,n),False)
            samples.extend((q-1,q,q+1))
        samples.extend((0,)*((-len(samples))%32))
        for wide in (False,True):
            code=words(*LOAD,*encode(SINGLE,0,256,wide),END)
            for start in range(0,len(samples),32):
                data=samples[start:start+32]
                self.assertEqual(execute_wave32(code,global_data=words(*data)),
                                 tuple(reference(SINGLE,v) for v in data),(wide,start))

    def test_special_values_and_precision_specific_denormals(self):
        for op,raw,want in (
                (SINGLE,0,0x7f800000),(SINGLE,0x80000000,0xff800000),
                (SINGLE,1,0x7f800000),(SINGLE,0x807fffff,0xff800000),
                (SINGLE,0x00800000,0x7e800000),(SINGLE,0x40800000,0x3e800000),
                (SINGLE,0xff800000,0x80000000),(SINGLE,0xc0000000,0xbf000000),
                (SINGLE,0x7f800000,0),(SINGLE,0xff800001,0x7fc00000),
                (SINGLE,0x7e800000,0x00800000),(SINGLE,0x7e800001,0),
                (SINGLE,0x7f7fffff,0),(SINGLE,0xff7fffff,0x80000000),
                (HALF,0xdead0000,0x7c00),(HALF,0xdead8000,0xfc00),
                (HALF,0xdead0001,0x7c00),(HALF,0xdead8001,0xfc00),
                (HALF,0xdead0400,0x7400),(HALF,0xdead4400,0x3400),
                (HALF,0xdead7c00,0),(HALF,0xdeadfc00,0x8000),
                (HALF,0xdead7c01,0x7e00),(HALF,0xdead7bff,0x0100),
                (HALF,0xdeadfbff,0x8100)):
            for wide in (False,True):
                self.assertEqual(execute_wave32(words(*encode(op,0,255,wide),raw,END)),(want,)*32)

    def test_sparse_exec_aliases_inline_constants_and_invalid_modifiers(self):
        for op in OPS:
            half=op==HALF
            data=[as_bits(math.ldexp(1.,-(i%8)),half) | (0xa5ef0000 if half else 0) for i in range(32)]
            for wide in (False,True):
                for mask in (0,0x80303001,MASK):
                    code=words(*LOAD,0x7d8c00c1,0xbf008080,
                               unary(1,31,256),0xbefe03ff,mask,
                               *encode(op,31,287,wide),0xbefe03c1,
                               unary(1,0,287),0xbf850001,unary(1,0,128),
                               0x02000080,END)
                    self.assertEqual(execute_wave32(code,global_data=words(*data)),
                                     tuple(reference(op,v) if mask&1<<i else v
                                           for i,v in enumerate(data)))
                raw=as_bits(4.,half)
                for selector,prefix,word,suffix in (
                    (255,(),raw,(raw,)),(31,(0xbe9f03ff,raw),raw,()),
                    (287,(unary(1,31,255),raw),raw,()),
                    (240,(),as_bits(.5,half),()),(241,(),as_bits(-.5,half),()),
                    (243,(),as_bits(-1.,half),()),(246,(),as_bits(4.,half),()),
                    (193,(),MASK,())):
                    code=words(*prefix,*encode(op,31,selector,wide),*suffix,unary(1,0,287),END)
                    self.assertEqual(execute_wave32(code),(reference(op,word),)*32)
                for dst,source in ((32,256),(0,32),(0,288),(0,249)):
                    with self.assertRaises(WaveProgramError):
                        execute_wave32(words(*encode(op,dst,source,wide),END))
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*encode(op,0,255,wide)))
            first,second=encode(op,0,256,True)
            for bit in range(8,16):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first|1<<bit,second,END))
            for bit in range(9,32):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first,second|1<<bit,END))
            with self.assertRaises(WaveProgramError):
                execute_wave32(words(first))

    def test_authored_guest_both_reciprocals_texture(self):
        output,data=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        shader=[*LOAD,*encode(SINGLE,4,256,False),unary(10,5,256),
                *encode(HALF,5,261,True),unary(11,5,261),
                unary(7,4,260),unary(7,5,261),vop2(26,5,136,5),
                vop2(28,0,260,5),vop2(28,0,255,0),0xff000000,END]
        values=[as_bits(math.ldexp(1.,-(i%8)),False) for i in range(32)]
        payload=words(*values)
        commands=[CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,
                  data,len(payload),CMD_SET_TEXTURE,output,32,1,
                  CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        expected=words(*(0xff000000|1<<(i%8)|1<<((i%8)+8) for i in range(32)))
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
