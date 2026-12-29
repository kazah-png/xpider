"""Promoted GFX10 VOP1 operations using the same fixed wave semantics."""
import math
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END, MASK, reference as bits_reference
from tests.test_rdna_round import reference as round_reference, vop2
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

OPS = (1,5,6,7,8,17,18,19,20,33,34,35,36,55,56,57,58,59)
HALF = (10,11)
LOAD = (0x34020082,0xDC308000,0x007D0001)


def e64(op,dst,src):
    return 0xD4000000 | ((384+op)<<16) | dst,src


def encode(op,dst,src,wide):
    return e64(op,dst,src) if wide else (unary(op,dst,src),)


def float_bits(x):
    return struct.unpack("<I",struct.pack("<f",x))[0]


def reference(op,word):
    if op==1:
        return word
    if op==5:
        return float_bits(word if word<2**31 else word-2**32)
    if op==6:
        return float_bits(word)
    if op in (7,8):
        value=struct.unpack("<f",struct.pack("<I",word))[0]
        if math.isnan(value):
            return 0
        low,high=(0,MASK) if op==7 else (-2**31,2**31-1)
        if value<=low:return low & MASK
        if value>=high:return high & MASK
        return math.trunc(value) & MASK
    if op in (33,34,35,36):
        return round_reference(op,word)
    return bits_reference(op,word)


class UnaryE64Tests(unittest.TestCase):
    def test_published_bytes_and_all_exponents_seeded_words(self):
        # LLVM 19.1.7 gfx10_asm_vop1.s, "v..._e64 v5, v1".
        actual_first=(0x81,0x85,0x86,0x87,0x88,0x91,0x92,0x93,0x94,
                      0xa1,0xa2,0xa3,0xa4,0xb7,0xb8,0xb9,0xba,0xbb)
        for op,byte in zip(OPS,actual_first):
            self.assertEqual(words(*e64(op,5,257)),bytes((5,0,byte,0xd5,1,1,0,0)))
        values=[sign<<31|exponent<<23|mantissa for sign in (0,1)
                for exponent in range(256) for mantissa in (0,1,0x3fffff,0x400000,0x7ffffe,0x7fffff)]
        rng=random.Random(0x12934)
        values.extend(rng.getrandbits(32) for _ in range(1024))
        for op in OPS:
            for wide in (False,True):
                code=words(*LOAD,*encode(op,0,256,wide),END)
                for start in range(0,len(values),32):
                    data=values[start:start+32]
                    got=execute_wave32(code,global_data=words(*data))
                    self.assertEqual(got,tuple(reference(op,v) for v in data),(op,wide,start))

    def test_aliases_sparse_exec_flags_and_high_registers(self):
        inputs=[0x3f800000+0x10000*i if i%2 else 0xc0000000+0x10000*i for i in range(32)]
        for op in OPS:
            for wide in (False,True):
                for mask in (0,0x80303001,MASK):
                    # Set VCC=all lanes and SCC=1, use them after the
                    # operation to witness independent predicate state.
                    code=words(*LOAD,0x7d8c00c1,0xbf008080,
                               0xbefe03ff,mask,*encode(op,0,256,wide),
                               0xbefe03c1,0xbf850001,unary(1,0,128),
                               0x02000080,END)
                    self.assertEqual(execute_wave32(code,global_data=words(*inputs)),
                                     tuple(reference(op,v) if mask & 1<<i else v
                                           for i,v in enumerate(inputs)))
                code=words(*LOAD,*encode(1,31,256,wide),*encode(op,31,287,wide),
                           unary(1,0,287),END)
                self.assertEqual(execute_wave32(code,global_data=words(*inputs)),
                                 tuple(reference(op,v) for v in inputs))

    def test_literal_scalar_typed_inline_and_mask_sources(self):
        for op in OPS:
            for src,value,prefix,suffix in (
                    (255,0xdeadbeef,(),(0xdeadbeef,)),
                    (31,0xc0200000,(0xbe9f03ff,0xc0200000),()),
                    (192,64,(),()),(208,0xfffffff0,(),()),
                    (240,0x3f000000,(),()),(243,0xbf800000,(),()),
                    (106,MASK,(0x7d8c00c1,),()),(126,MASK,(),())):
                code=words(*prefix,*e64(op,31,src),*suffix,unary(1,0,287),END)
                self.assertEqual(execute_wave32(code),(reference(op,value),)*32,(op,src))
        # The previous pair of promoted half conversions still uses
        # input-precision inline constants, not truncated FP32 words.
        for wide in (False,True):
            self.assertEqual(execute_wave32(words(*encode(10,0,241,wide),END)),(0xb800,)*32)
            self.assertEqual(execute_wave32(words(*encode(11,0,241,wide),END)),(0xbf000000,)*32)

    def test_nonzero_unused_fields_and_operand_boundaries(self):
        for op in OPS+HALF:
            first,second=e64(op,0,256)
            for bit in range(8,16):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first|1<<bit,second,END))
            for bit in range(9,32):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first,second|1<<bit,END))
            for dst,src in ((32,256),(0,32),(0,288),(0,249)):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*e64(op,dst,src),END))
            with self.assertRaisesRegex(WaveProgramError,"operand word"):
                execute_wave32(words(first))
            with self.assertRaisesRegex(WaveProgramError,"literal"):
                execute_wave32(words(*e64(op,0,255)))
            with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                execute_wave32(words(0xbf820001,first,second,END))
            with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                execute_wave32(words(0xbf820002,*e64(op,0,255),123,END))
        # READFIRSTLANE remains a separate compact scalar operation.
        with self.assertRaises(WaveProgramError):
            execute_wave32(words(*e64(2,0,256),END))

    def test_integer_conversion_boundaries_and_partial_destination_retention(self):
        inputs=[0,1,2**24-1,2**24,2**24+1,2**24+2,2**31-1,2**31,
                2**31+1,MASK-2,MASK-1,MASK,
                0x4effffff,0x4f000000,0x4f000001,0x4f7fffff,0x4f800000,
                0xcf000000,0xcf000001,0xceffffff,0x7f800000,0xff800000,
                0x7f800001,0xffc00001,0x80000000,0x3f000000,0xbf000000,
                0x3f800001,0xbf800001,0x00000001,0x80000001,0x3f800000]
        for op in (5,6,7,8):
            code=words(*LOAD,unary(1,31,256),0xbefe03ff,0x55555555,
                       *e64(op,31,287),0xbefe03c1,unary(1,0,287),END)
            self.assertEqual(execute_wave32(code,global_data=words(*inputs)),
                             tuple(reference(op,v) if i%2==0 else v for i,v in enumerate(inputs)))


class UnaryE64GuestTests(unittest.TestCase):
    def test_guest_draws_two_channels_from_promoted_unary_operations(self):
        output,data_offset=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        shader=[0x34020082,0xDC308000,0x037D0001,
                *e64(19,4,259),0x100808F0,*e64(7,4,260),
                vop2(26,4,136,4),*e64(56,5,256),vop2(22,5,155,5),
                vop2(28,0,260,5),0x380000FF,0xFF000000,END]
        raw=[0x80112233&0xff00ffff | ((i*6)<<16) for i in range(32)]
        expected=words(*(0xff000000|((i*3)<<8)|int(f"{i:05b}"[::-1],2) for i in range(32)))
        commands=[CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,
                  data_offset,128,CMD_SET_TEXTURE,output,32,1,
                  CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        for backend in backends():
            cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                              return_from_entry=True,gpu=True,backend=backend)
            try:
                write_commands(cpu.memory,shader,TEXTURE_ADDRESS)
                cpu.memory.write(VRAM_BASE+data_offset,words(*raw))
                cpu.run(max_steps=100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.memory.read(VRAM_BASE+output,128),expected)
                self.assertEqual(cpu.gpu.present()[:128],expected)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
