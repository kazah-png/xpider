"""Public GFX10 ordinary square roots, exact synthetic numeric results."""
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

SINGLE, HALF = 51, 85
OPS = (SINGLE, HALF)


def as_number(raw, half):
    return struct.unpack("<e" if half else "<f",
                         struct.pack("<H" if half else "<I",raw))[0]


def as_bits(number, half):
    return struct.unpack("<H" if half else "<I",
                         struct.pack("<e" if half else "<f",number))[0]


def reference(op,word):
    half=op==HALF
    raw=word&65535 if half else word
    sign=0x8000 if half else 0x80000000
    exponent=0x7c00 if half else 0x7f800000
    if not raw&~sign or (not half and not raw&exponent):
        return raw&sign
    number=as_number(raw,half)
    if math.isnan(number) or number<0:
        return 0x7e00 if half else 0x7fc00000
    if math.isinf(number):
        return exponent
    # Start with a library estimate, then independently compare exact
    # rational squared midpoints of adjacent representable numbers.
    exact=Fraction(number)
    guess=as_bits(math.sqrt(number),half)
    prev,mid,nxt=(Fraction(as_number(i,half)) for i in (guess-1,guess,guess+1))
    below=((prev+mid)/2)**2
    above=((mid+nxt)/2)**2
    if exact<below or (exact==below and guess&1):
        return guess-1
    if exact>above or (exact==above and guess&1):
        return guess+1
    return guess


class WaveSquareRootTests(unittest.TestCase):
    def test_public_encodings_and_every_half_word(self):
        for op,compact,promoted in ((SINGLE,0x67,0xb3),(HALF,0xab,0xd5)):
            self.assertEqual(words(*encode(op,5,257,False)),bytes((1,compact,10,0x7e)))
            self.assertEqual(words(*encode(op,5,257,True)),bytes((5,0,promoted,0xd5,1,1,0,0)))
        for wide in (False,True):
            code=words(*LOAD,*encode(HALF,0,256,wide),END)
            for start in range(0,65536,32):
                data=[x|((x^0xa5ef)<<16) for x in range(start,start+32)]
                self.assertEqual(execute_wave32(code,global_data=words(*data)),
                                 tuple(reference(HALF,v) for v in data),(wide,start))

    def test_single_every_exponent_seeded_boundaries_and_exact_squares(self):
        samples=[sign<<31|e<<23|m for sign in (0,1) for e in range(256)
                 for m in (0,1,0x3fffff,0x400000,0x400001,0x7ffffe,0x7fffff)]
        rng=random.Random(51085);samples.extend(rng.getrandbits(32) for _ in range(8192))
        for n in range(1,1024):
            q=as_bits(float(n*n),False)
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
                (SINGLE,0,0),(SINGLE,0x80000000,0x80000000),
                (SINGLE,1,0),(SINGLE,0x807fffff,0x80000000),
                (SINGLE,0x00800000,0x20000000),(SINGLE,0x40800000,0x40000000),
                (SINGLE,0xff800000,0x7fc00000),(SINGLE,0xbf800000,0x7fc00000),
                (SINGLE,0x7f800000,0x7f800000),(SINGLE,0xff800001,0x7fc00000),
                (HALF,0xdead0000,0),(HALF,0xdead8000,0x8000),
                (HALF,0xdead0001,0x0c00),(HALF,0xdead8001,0x7e00),
                (HALF,0xdead4400,0x4000),(HALF,0xdead7c00,0x7c00),
                (HALF,0xdeadfc00,0x7e00),(HALF,0xdead7c01,0x7e00)):
            for wide in (False,True):
                self.assertEqual(execute_wave32(words(*encode(op,0,255,wide),raw,END)),(want,)*32)

    def test_sparse_exec_aliases_inline_constants_and_invalid_modifiers(self):
        for op in OPS:
            half=op==HALF
            data=[as_bits(float(i*i),half) | (0xa5ef0000 if half else 0) for i in range(32)]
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

    def test_authored_guest_both_square_roots_texture(self):
        output,data=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        shader=[*LOAD,*encode(SINGLE,4,256,False),unary(10,5,256),
                *encode(HALF,5,261,True),unary(11,5,261),
                unary(7,4,260),unary(7,5,261),vop2(26,5,136,5),
                vop2(28,0,260,5),vop2(28,0,255,0),0xff000000,END]
        values=[as_bits(float(i*i),False) for i in range(32)]
        payload=words(*values)
        commands=[CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,
                  data,len(payload),CMD_SET_TEXTURE,output,32,1,
                  CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        expected=words(*(0xff000000|i|i<<8 for i in range(32)))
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
