"""Public unmodified GFX10 half significand/exponent operations."""
import math
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END, MASK
from tests.test_rdna_half_round import encode, LOAD, half_word
from tests.test_rdna_ldexp import encode as scale
from tests.test_rdna_round import vop2
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

MANT, EXP = 89, 90


def reference(op, word):
    raw = word & 65535
    x = struct.unpack("<e", struct.pack("<H",raw))[0]
    if not math.isfinite(x) or not x:
        return raw if op == MANT else 0
    mantissa, power = math.frexp(x)
    return half_word(mantissa) if op == MANT else power & 65535


class HalfDecomposeTests(unittest.TestCase):
    def test_exact_published_encodings_and_all_binary16_patterns(self):
        for op, b32, b64 in ((MANT,0xb3,0xd9),(EXP,0xb5,0xda)):
            self.assertEqual(words(*encode(op,5,257,False)),bytes((1,b32,10,0x7e)))
            self.assertEqual(words(*encode(op,5,257,True)),bytes((5,0,b64,0xd5,1,1,0,0)))
            for wide in (False,True):
                shader = words(*LOAD,*encode(op,0,256,wide),END)
                for start in range(0,65536,32):
                    data = [x|((x^0xa7cd)<<16) for x in range(start,start+32)]
                    expected = tuple(reference(op,x) for x in data)
                    self.assertEqual(execute_wave32(shader,global_data=words(*data)),expected,
                                     (op,wide,start))

    def test_special_payloads_subnormal_endpoints_and_exact_low_word(self):
        samples = (0,0x8000,1,0x8001,2,0x8002,0x3ff,0x83ff,0x400,0x8400,
                   0x3800,0xb800,0x3c00,0xbc00,0x7bff,0xfbff,0x7c00,0xfc00,
                   0x7c01,0xfc01,0x7fff,0xffff,0x7e12,0xfe12)
        explicit_mant = (0,0x8000,0x3800,0xb800,0x3800,0xb800,0x3bfe,0xbbfe,
                         0x3800,0xb800,0x3800,0xb800,0x3800,0xb800,0x3bff,0xbbff,
                         *samples[16:])
        explicit_exp = tuple(e&65535 for e in (0,0,-23,-23,-22,-22,-14,-14,
                                               -13,-13,0,0,1,1,16,16,*([0]*8)))
        for wide in (False,True):
            for op, expected in ((MANT,explicit_mant),(EXP,explicit_exp)):
                code=words(*LOAD,*encode(op,0,256,wide),END)
                data=words(*(x|0xa5a50000 for x in samples),*([0]*8))
                self.assertEqual(execute_wave32(code,global_data=data)[:len(samples)],expected)

    def test_full_reconstruction_through_existing_half_ldexp(self):
        # Both signed zeros and infinities preserve their exact words.
        # LDEXP is arithmetic, so its established canonical NaN differs
        # deliberately from FREXP's payload-preserving selection.
        for wide in (False,True):
            shader=words(*LOAD,*encode(MANT,4,256,wide),*encode(EXP,5,256,not wide),
                         *scale(59,0,260,261,wide),END)
            for start in range(0,65536,32):
                data=[x|0xdead0000 for x in range(start,start+32)]
                expected=tuple(0x7e00 if (x&0x7fff)>0x7c00 else x
                               for x in range(start,start+32))
                self.assertEqual(execute_wave32(shader,global_data=words(*data)),expected,
                                 (wide,start))

    def test_masks_aliases_typed_inline_constants_and_invalid_fields(self):
        data=[0xdead0000|half_word((i-16)/2) for i in range(32)]
        for op in (MANT,EXP):
            for wide in (False,True):
                for mask in (0,0xa5000081,MASK):
                    code=words(*LOAD,0x7d8c00c1,0xbf008080,unary(1,31,256),
                               0xbefe03ff,mask,*encode(op,31,287,wide),0xbefe03c1,
                               unary(1,0,287),0xbf850001,unary(1,0,128),0x02000080,END)
                    self.assertEqual(execute_wave32(code,global_data=words(*data)),
                        tuple(reference(op,x) if mask&1<<i else x for i,x in enumerate(data)))
                for src,val,prefix,suffix in ((255,0xdead7c01,(),(0xdead7c01,)),
                    (31,0xbca53c01,(0xbe9f03ff,0xbca53c01),()),(192,64,(),()),
                    (208,0xfffffff0,(),()),(240,0x3800,(),()),(241,0xb800,(),()),
                    (243,0xbc00,(),()),(106,MASK,(0x7d8c00c1,),()),(126,MASK,(),())):
                    if not wide and src in (106,126):
                        continue
                    code=words(*prefix,*encode(op,31,src,wide),*suffix,unary(1,0,287),END)
                    self.assertEqual(execute_wave32(code),(reference(op,val),)*32)
                for dst,src in ((32,256),(0,32),(0,288),(0,249)):
                    with self.assertRaises(WaveProgramError):
                        execute_wave32(words(*encode(op,dst,src,wide),END))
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

    def test_authored_guest_significand_exponent_texture(self):
        output,data=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        shader=[*LOAD,*encode(EXP,4,256,False),*encode(MANT,5,256,True),
                unary(11,5,261),vop2(8,5,255,5),0x43000000,unary(7,5,261),
                vop2(26,5,136,5),vop2(28,0,260,5),vop2(28,0,255,0),0xff000000,END]
        values=[i+0.5 for i in range(32)]
        commands=[CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,data,128,
                  CMD_SET_TEXTURE,output,32,1,CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        expected=words(*(0xff000000|int(math.frexp(x)[0]*128)<<8|math.frexp(x)[1] for x in values))
        for backend in backends():
            cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,gpu=True,backend=backend)
            try:
                write_commands(cpu.memory,shader,TEXTURE_ADDRESS)
                cpu.memory.write(VRAM_BASE+data,words(*(half_word(x)|0xabcd0000 for x in values)))
                cpu.run(max_steps=100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.memory.read(VRAM_BASE+output,128),expected)
                self.assertEqual(cpu.gpu.present()[:128],expected)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
