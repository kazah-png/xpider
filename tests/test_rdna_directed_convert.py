"""Public gfx1030 directed integer conversions and signed interpolation offsets."""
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

RPI, FLR, OFF = 12, 13, 14


def float_bits(x):
    return struct.unpack("<I",struct.pack("<f",x))[0]


def reference(op,word):
    if op==OFF:
        nibble=word%16
        signed=nibble if nibble<8 else nibble-16
        return float_bits(signed/16)
    sign=word>>31
    exponent=(word>>23)&255
    mantissa=word&0x7fffff
    low,high=-(1<<31),(1<<31)-1
    if exponent==255:
        return (0 if mantissa else low if sign else high)&MASK
    magnitude=Fraction(mantissa+(1<<23 if exponent else 0))*Fraction(2)**(max(exponent,1)-150)
    if sign:magnitude=-magnitude
    if op==RPI:magnitude+=Fraction(1,2)
    result=magnitude.numerator//magnitude.denominator
    return max(low,min(high,result))&MASK


class DirectedConvertTests(unittest.TestCase):
    def test_public_encodings_and_exact_fraction_oracle(self):
        # LLVM 19.1.7 gfx10_asm_vop1.s, "v... v5,v1" and e64.
        for op,compact,wide in ((RPI,0x19,0x8c),(FLR,0x1b,0x8d),(OFF,0x1d,0x8e)):
            self.assertEqual(words(*encode(op,5,257,False)),bytes((1,compact,10,0x7e)))
            self.assertEqual(words(*encode(op,5,257,True)),bytes((5,0,wide,0xd5,1,1,0,0)))
        values=[sign<<31|e<<23|m for sign in (0,1) for e in range(256)
                for m in (0,1,0x3fffff,0x400000,0x400001,0x7fffff)]
        rng=random.Random(92154);values.extend(rng.getrandbits(32) for _ in range(1024))
        for op in (RPI,FLR,OFF):
            for wide in (False,True):
                code=words(*LOAD,*encode(op,0,256,wide),END)
                for start in range(0,len(values),32):
                    data=values[start:start+32]
                    self.assertEqual(execute_wave32(code,global_data=words(*data)),
                        tuple(reference(op,v) for v in data),(op,wide,start))

    def test_interpolation_nibble_and_directed_ties(self):
        values=[0x3f000000,0xbf000000,0x3effffff,0xbeffffff,
                0x3f000001,0xbf000001,0x3fc00000,0xbfc00000,
                0x80000001,0x00000001,0x80000000,0,
                0x4effffff,0x4f000000,0xcf000000,0xcf000001]
        expected_rpi=(1,0,0,0,1,MASK,2,MASK,0,0,0,0,
                      2147483520,2147483647,0x80000000,0x80000000)
        expected_flr=(0,MASK,0,MASK,0,MASK,1,MASK-1,MASK,0,0,0,
                      2147483520,2147483647,0x80000000,0x80000000)
        for wide in (False,True):
            for op,expected in ((RPI,expected_rpi),(FLR,expected_flr)):
                self.assertEqual(execute_wave32(words(*LOAD,*encode(op,0,256,wide),END),
                    global_data=words(*(values*2))),expected*2)
            for high in (0,0xfffffff0,0xa5bc93e0):
                data=[high|i for i in range(16)]*2
                self.assertEqual(execute_wave32(words(*LOAD,*encode(OFF,0,256,wide),END),
                    global_data=words(*data)),tuple(float_bits(i/16) for i in (*range(8),*range(-8,0)))*2)

    def test_exec_aliases_scalar_inline_and_preserved_masks(self):
        raw=[float_bits((i-16)/2) for i in range(32)]
        for op in (RPI,FLR,OFF):
            for wide in (False,True):
                for mask in (0,0x80303001,MASK):
                    code=words(*LOAD,0x7d8c00c1,0xbf008080,0xbefe03ff,mask,
                               *encode(op,0,256,wide),0xbefe03c1,0xbf850001,
                               unary(1,0,128),0x02000080,END)
                    self.assertEqual(execute_wave32(code,global_data=words(*raw)),
                        tuple(reference(op,v) if mask&1<<i else v for i,v in enumerate(raw)))
                for selector,prefix,value,suffix in (
                    (255,(),0xbf000001,(0xbf000001,)),
                    (31,(0xbe9f03ff,0xbf000001),0xbf000001,()),
                    (287,(unary(1,31,255),0xbf000001),0xbf000001,()),
                    (193,(),MASK,()),(241,(),float_bits(-0.5),())):
                    code=words(*prefix,*encode(op,31,selector,wide),*suffix,unary(1,0,287),END)
                    self.assertEqual(execute_wave32(code),(reference(op,value),)*32)

    def test_rejects_bad_modifiers_unused_operands_and_truncated_literals(self):
        for op in (RPI,FLR,OFF):
            for wide in (False,True):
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


class DirectedConvertGuestTests(unittest.TestCase):
    def test_draws_independent_roundings_and_signed_offsets(self):
        output, data=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        shader=[0x34020082,0xDC308000,0x037D0001,
                *encode(RPI,4,259,False),*encode(FLR,5,259,True),
                *encode(OFF,6,256,True),
                vop2(3,6,240,6), # offset + 0.5: 0 .. 15/16
                vop2(8,6,255,6),float_bits(16.0),
                unary(7,6,262),
                vop2(26,5,136,5),vop2(26,6,144,6),
                vop2(28,0,260,5),vop2(28,0,262,0),
                0x380000FF,0xFF000000,END]
        values=[float_bits(i/2) for i in range(32)]
        commands=[CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,
                  data,128,CMD_SET_TEXTURE,output,32,1,
                  CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        for backend in backends():
            cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,gpu=True,backend=backend)
            try:
                write_commands(cpu.memory,shader,TEXTURE_ADDRESS)
                cpu.memory.write(VRAM_BASE+data,words(*values))
                cpu.run(max_steps=100)
                expected=words(*(0xff000000|((i+1)//2)|((i//2)<<8)|(((i+8)%16)<<16) for i in range(32)))
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.memory.read(VRAM_BASE+output,128),expected)
                self.assertEqual(cpu.gpu.present()[:128],expected)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
