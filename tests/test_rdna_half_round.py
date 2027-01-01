"""Five unmodified GFX10 half integral/fractional rounding operations."""
import math
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END, MASK
from tests.test_rdna_round import vop2
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

OPS = (91, 92, 93, 94, 95)
LOAD = (0x34020082, 0xDC308000, 0x007D0001)


def encode(op, dst, src, wide):
    if wide:
        return (0xD4000000 | ((384+op)<<16) | dst, src)
    return (unary(op, dst, src),)


def half_word(x):
    return struct.unpack("<H", struct.pack("<e", x))[0]


def reference(op, word):
    raw = word & 65535
    x = struct.unpack("<e", struct.pack("<H", raw))[0]
    if math.isnan(x):
        return 0x7e00
    if math.isinf(x):
        return 0x7e00 if op == 95 else raw
    if op == 95:
        # All binary16 operands and their floor-differences are exact
        # binary64 values; use an independent float/struct oracle.
        return min(0x3bff, half_word(abs(x-math.floor(x))))
    integral = (math.floor, math.ceil, math.trunc, round)[op-91](x)
    return half_word(float(integral)) if integral else raw & 0x8000


class HalfRoundTests(unittest.TestCase):
    def test_published_encodings_and_all_binary16_patterns(self):
        # LLVM 19.1.7 gfx10_asm_vop1.s, ordinary v5, v1 forms.
        for op, b32, b64 in zip(OPS, (0xb7,0xb9,0xbb,0xbd,0xbf),
                                (0xdb,0xdc,0xdd,0xde,0xdf)):
            self.assertEqual(words(*encode(op,5,257,False)), bytes((1,b32,10,0x7e)))
            self.assertEqual(words(*encode(op,5,257,True)), bytes((5,0,b64,0xd5,1,1,0,0)))
            for wide in (False, True):
                code = words(*LOAD, *encode(op,0,256,wide), END)
                for start in range(0,65536,32):
                    data = [x | ((x ^ 0xabcd)<<16) for x in range(start,start+32)]
                    expected = tuple(reference(op,x) for x in data)
                    self.assertEqual(execute_wave32(code,global_data=words(*data)),expected,
                                     (op,wide,start))

    def test_signed_zeros_ties_and_fraction_cap(self):
        for x, trunc, ceil, floor, nearest, frac in (
                (-0.0,0x8000,0x8000,0x8000,0x8000,0),
                (-0.5,0x8000,0x8000,0xbc00,0x8000,0x3800),
                (0.5,0,0x3c00,0,0,0x3800),
                (-1.5,0xbc00,0xbc00,0xc000,0xc000,0x3800),
                (2.5,0x4000,0x4200,0x4000,0x4000,0x3800),
                (-2**-24,0x8000,0x8000,0xbc00,0x8000,0x3bff),
                (2**-24,0,0x3c00,0,0,1)):
            for op,want in zip(OPS,(floor,ceil,trunc,nearest,frac)):
                for wide in (False,True):
                    self.assertEqual(execute_wave32(words(*encode(op,0,255,wide),
                                                           half_word(x),END)),(want,)*32)

    def test_aliases_sparse_exec_predicates_constants_and_high_registers(self):
        data = [0xdead0000 | half_word((i-16)/2) for i in range(32)]
        for op in OPS:
            for wide in (False,True):
                for mask in (0,0x80303001,MASK):
                    code = words(*LOAD,0x7d8c00c1,0xbf008080,
                                 unary(1,31,256),0xbefe03ff,mask,
                                 *encode(op,31,287,wide),0xbefe03c1,
                                 unary(1,0,287),0xbf850001,unary(1,0,128),
                                 0x02000080,END)
                    self.assertEqual(execute_wave32(code,global_data=words(*data)),
                        tuple(reference(op,v) if mask & 1<<i else v for i,v in enumerate(data)))
                for src,value,prefix,suffix in (
                        (255,0xdeadbeef,(),(0xdeadbeef,)),
                        (31,0xc0203c01,(0xbe9f03ff,0xc0203c01),()),
                        (192,64,(),()),(208,0xfffffff0,(),()),
                        (240,0x3800,(),()),(241,0xb800,(),()),
                        (243,0xbc00,(),()),(106,MASK,(0x7d8c00c1,),()),
                        (126,MASK,(),())):
                    if not wide and src in (106,126):
                        continue  # named mask words are admitted only by the promoted decoder
                    code=words(*prefix,*encode(op,31,src,wide),*suffix,unary(1,0,287),END)
                    self.assertEqual(execute_wave32(code),(reference(op,value),)*32)

    def test_invalid_operands_fields_and_instruction_boundaries(self):
        for op in OPS:
            first,second=encode(op,0,256,True)
            for bit in range(8,16):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first|1<<bit,second,END))
            for bit in range(9,32):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first,second|1<<bit,END))
            for wide in (False,True):
                for dst,source in ((32,256),(0,32),(0,288),(0,249)):
                    with self.assertRaises(WaveProgramError):
                        execute_wave32(words(*encode(op,dst,source,wide),END))
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*encode(op,0,255,wide)))
            with self.assertRaises(WaveProgramError):
                execute_wave32(words(first))
            with self.assertRaises(WaveProgramError):
                execute_wave32(words(0xbf820001,first,second,END))

    def test_authored_guest_rounds_half_texture(self):
        output,data=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        shader=[*LOAD,*encode(91,4,256,False),*encode(94,5,256,True),
                unary(11,4,260),unary(11,5,261),
                unary(7,4,260),unary(7,5,261),
                vop2(26,5,136,5),vop2(28,0,260,5),
                vop2(28,0,255,0),0xff000000,END]
        values=[i+0.5 for i in range(32)]
        payload=words(*(half_word(x)|0xabcd0000 for x in values))
        commands=[CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,
                  data,len(payload),CMD_SET_TEXTURE,output,32,1,
                  CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        expected=words(*(0xff000000|math.floor(x)|round(x)<<8 for x in values))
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
