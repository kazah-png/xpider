"""Four ordinary GFX10 binary16 and signed/unsigned short conversions."""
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

OPS = (80,81,82,83)
LOAD = (0x34020082,0xDC308000,0x007D0001)


def encode(op,dst,src,wide):
    return ((0xD4000000|((384+op)<<16)|dst,src) if wide else (unary(op,dst,src),))


def half_word(x):
    try:
        return struct.unpack("<H",struct.pack("<e",float(x)))[0]
    except OverflowError:
        return 0xfc00 if x < 0 else 0x7c00


def reference(op,word):
    raw=word&65535
    if op in (80,81):
        # Every 16-bit integral value is exact in binary64, and the struct
        # conversion is independent of the emulator's fixed-point rounding.
        value=raw-65536 if op==81 and raw>=32768 else raw
        return half_word(value)
    value=struct.unpack("<e",struct.pack("<H",raw))[0]
    low,high=(0,65535) if op==82 else (-32768,32767)
    if math.isnan(value):
        return 0
    return math.trunc(max(low,min(high,value)))&65535


class HalfShortConvertTests(unittest.TestCase):
    def test_public_encodings_and_every_low_word(self):
        for op,compact,promoted in zip(OPS,(0xa1,0xa3,0xa5,0xa7),(0xd0,0xd1,0xd2,0xd3)):
            self.assertEqual(words(*encode(op,5,257,False)),bytes((1,compact,10,0x7e)))
            self.assertEqual(words(*encode(op,5,257,True)),bytes((5,0,promoted,0xd5,1,1,0,0)))
            for wide in (False,True):
                code=words(*LOAD,*encode(op,0,256,wide),END)
                for start in range(0,65536,32):
                    data=[x|((x^0xa5ef)<<16) for x in range(start,start+32)]
                    self.assertEqual(execute_wave32(code,global_data=words(*data)),
                        tuple(reference(op,v) for v in data),(op,wide,start))

    def test_nearest_even_saturation_truncation_and_specials(self):
        for op,raw,want in (
                (80,2049,0x6800),(80,2051,0x6802),(80,65519,0x7bff),
                (80,65520,0x7c00),(80,65535,0x7c00),
                (81,0x8000,0xf800),(81,0xffff,0xbc00),
                (82,0x0001,0),(82,0x8001,0),(82,0x8000,0),
                (82,0x3e00,1),(82,0xbe00,0),(82,0x7bff,65504),
                (82,0x7c00,65535),(82,0xfc00,0),(82,0x7e01,0),
                (83,0x3e00,1),(83,0xbe00,65535),(83,0x7800,32767),
                (83,0xf800,32768),(83,0x7c00,32767),(83,0xfc00,32768),
                (83,0x7c01,0),(83,0xfe01,0)):
            for wide in (False,True):
                self.assertEqual(execute_wave32(words(*encode(op,0,255,wide),
                                                       0xdead0000|raw,END)),(want,)*32)

    def test_sparse_exec_aliases_scalar_and_typed_constants(self):
        data=[0xdead0000|((i*4093+17)&65535) for i in range(32)]
        for op in OPS:
            for wide in (False,True):
                for mask in (0,0x80303001,MASK):
                    code=words(*LOAD,0x7d8c00c1,0xbf008080,
                               unary(1,31,256),0xbefe03ff,mask,
                               *encode(op,31,287,wide),0xbefe03c1,
                               unary(1,0,287),0xbf850001,unary(1,0,128),
                               0x02000080,END)
                    self.assertEqual(execute_wave32(code,global_data=words(*data)),
                        tuple(reference(op,v) if mask&1<<i else v for i,v in enumerate(data)))
                selectors=[(255,0xdeadaffe,(),(0xdeadaffe,)),
                           (31,0xc0203c01,(0xbe9f03ff,0xc0203c01),()),
                           (192,64,(),()),(208,0xfffffff0,(),()),
                           (106,MASK,(0x7d8c00c1,),()),(126,MASK,(),())]
                if op in (82,83):
                    selectors.extend((src,value,(),()) for src,value in
                                     ((240,0x3800),(241,0xb800),(242,0x3c00),(243,0xbc00)))
                for src,value,prefix,suffix in selectors:
                    if not wide and src in (106,126):
                        continue
                    code=words(*prefix,*encode(op,31,src,wide),*suffix,unary(1,0,287),END)
                    self.assertEqual(execute_wave32(code),(reference(op,value),)*32)

    def test_reject_modifiers_unused_operands_and_ambiguous_inline_values(self):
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
                if op in (80,81):
                    for selector in (240,241,242,243,244,245,246,247,248):
                        with self.assertRaises(WaveProgramError):
                            execute_wave32(words(*encode(op,0,selector,wide),END))
            with self.assertRaises(WaveProgramError):
                execute_wave32(words(first))
            with self.assertRaises(WaveProgramError):
                execute_wave32(words(0xbf820001,first,second,END))

    def test_authored_guest_converts_short_texture(self):
        output,data=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        shader=[*LOAD,*encode(80,4,256,False),*encode(81,5,256,True),
                *encode(82,4,260,True),*encode(83,5,261,False),
                vop2(26,5,136,5),vop2(28,0,260,5),
                vop2(28,0,255,0),0xff000000,END]
        values=list(range(32))
        payload=words(*(x|0xabcd0000 for x in values))
        commands=[CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,
                  data,len(payload),CMD_SET_TEXTURE,output,32,1,
                  CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        expected=words(*(0xff000000|x|x<<8 for x in values))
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
