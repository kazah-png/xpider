"""Fixed low-half binary arithmetic using public GFX10 encodings."""
import math
import operator
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END
from tests.test_rdna_round import vop2
from tests.test_rdna_ternary import LOAD_TRIPLES, data_for
from tests.test_rdna_binary_e64 import binary
from tests.test_rdna_fp16 import convert, WIDEN
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

ADD, SUB, REVERSE, MUL = 50, 51, 52, 53
OPS = {ADD: operator.add, SUB: operator.sub,
       REVERSE: lambda a, b: b-a, MUL: operator.mul}


def half_bits(value):
    return struct.unpack("<H", struct.pack("<e", value))[0]


def half_value(raw):
    return struct.unpack("<e", struct.pack("<H", raw & 0xffff))[0]


def oracle(op, a, b):
    # A finite half sum/difference uses at most 41 significant binary
    # digits on a 2**-24 grid; a product uses at most 22. Binary64
    # therefore computes the exact real result before struct's direct
    # round to binary16. It does not share the integer rounding helper.
    value = OPS[op](half_value(a), half_value(b))
    if math.isnan(value):
        return 0x7e00
    try:
        return half_bits(value)
    except OverflowError:
        return 0xfc00 if value < 0 else 0x7c00


def arithmetic(op, dst, a, b, wide):
    return binary(op, dst, a, b) if wide else (vop2(op, dst, a, b-256),)


class HalfArithmeticTests(unittest.TestCase):
    def compare_pairs(self, pairs):
        programs = [(op, wide, words(*LOAD_TRIPLES, *arithmetic(op, 0, 260, 261, wide), END))
                    for op in OPS for wide in (False, True)]
        for start in range(0, len(pairs), 32):
            batch = pairs[start:start+32]
            data = data_for([(a, b, 0) for a, b in batch]+[(0, 0, 0)]*(32-len(batch)))
            for op, wide, code in programs:
                expected = tuple(oracle(op, a, b) for a, b in batch)
                self.assertEqual(execute_wave32(code, global_data=data)[:len(batch)],
                                 expected, (op, wide, start))

    def test_all_half_patterns_and_dirty_high_halves(self):
        # The odd multiplier permutes all 65,536 low-half patterns.
        rng = random.Random(0xF1650)
        pairs = [(a | (rng.getrandbits(16)<<16),
                  ((a*25173+13849)&0xffff) | (rng.getrandbits(16)<<16))
                 for a in range(65536)]
        self.compare_pairs(pairs)

    def test_directed_rounding_infinities_and_signed_zero(self):
        values = (0, 1, 2, 0x200, 0x3fe, 0x3ff, 0x400, 0x401,
                  0x1000, 0x1001, 0x3555, 0x3800, 0x3bff, 0x3c00,
                  0x3c01, 0x4000, 0x4c00, 0x7bfe, 0x7bff, 0x7c00,
                  0x7c01, 0x7e00, 0x7fff)
        signed = tuple(v | sign for v in values for sign in (0, 0x8000))
        pairs = [(a,b) for a in signed for b in signed]
        # All exponent transitions, nearby odd/even tie cases, both signs.
        for boundary in range(0x400, 0x7c00, 0x400):
            pairs.extend((a | sign, b | other)
                         for a in range(boundary-2, boundary+3)
                         for b in (1, 0x3800, 0x1000, 0x7bff)
                         for sign in (0, 0x8000) for other in (0, 0x8000))
        self.compare_pairs(pairs)
        self.assertEqual(oracle(ADD, 0x3c00, 0x1000), 0x3c00)  # even midpoint
        self.assertEqual(oracle(ADD, 0x3c01, 0x1000), 0x3c02)  # odd midpoint
        self.assertEqual(oracle(MUL, 1, 0x3800), 0)
        self.assertEqual(oracle(MUL, 0x8001, 0x3800), 0x8000)
        self.assertEqual(oracle(ADD, 0x7bff, 0x4c00), 0x7c00)
        self.assertEqual(oracle(SUB, 0x8000, 0), 0x8000)

    def test_typed_inline_literals_sgprs_and_destination_aliases(self):
        inline = (0.5,-0.5,1.0,-1.0,2.0,-2.0,4.0,-4.0)
        pairs = [(half_bits(i+0.75) | 0xdead0000,
                  half_bits(31-i+0.25) | 0xabcd0000, 0) for i in range(32)]
        for wide in (False, True):
            for op in OPS:
                for dst in (4,5,31):
                    code = words(*LOAD_TRIPLES, *arithmetic(op,dst,260,261,wide),
                                 unary(1,0,256+dst),END)
                    self.assertEqual(execute_wave32(code,global_data=data_for(pairs)),
                                     tuple(oracle(op,a,b) for a,b,_ in pairs))
                for selector, value in enumerate(inline, 240):
                    raw = half_bits(value)
                    code = words(unary(1,1,255),0xdead3c00,
                                 *arithmetic(op,0,selector,257,wide),END)
                    self.assertEqual(execute_wave32(code),(oracle(op,raw,0x3c00),)*32)
                    if wide:
                        code = words(unary(1,1,255),0xdead3c00,
                                     *arithmetic(op,0,257,selector,True),END)
                        self.assertEqual(execute_wave32(code),(oracle(op,0x3c00,raw),)*32)
                for src in (31,255):
                    code = words(0xbe9f03ff,0xabcd3e00,unary(1,1,255),0xffff4000,
                                 *arithmetic(op,0,src,257,wide),
                                 *((0xabcd3e00,) if src==255 else ()),END)
                    self.assertEqual(execute_wave32(code),(oracle(op,0x3e00,0x4000),)*32)
                if wide:
                    for a,b in ((31,30),(255,31),(255,255)):
                        code = words(0xbe9f03ff,0xdead3c00,0xbe9e03ff,0xdead4000,
                                     *arithmetic(op,0,a,b,True),
                                     *((0xabcd4000,) if 255 in (a,b) else ()),END)
                        self.assertEqual(execute_wave32(code),
                                         (oracle(op,0x3c00 if a==31 else 0x4000,
                                                 0x3c00 if b==31 else 0x4000),)*32)

    def test_exec_vcc_scc_and_inactive_destination_halves(self):
        pairs = [(half_bits(i+0.75),half_bits(31-i+0.25),0x80000000+i)
                 for i in range(32)]
        for op in OPS:
            for wide in (False,True):
                for mask in (0,0xaaaaaaaa,0x80000001,0xffffffff):
                    # Save a dirty old destination, set VCC and SCC, and
                    # restore EXEC before checking both condition values.
                    code = words(*LOAD_TRIPLES,unary(1,0,262),
                                 0x7d8c00c1,0xbf008080,
                                 0xbefe03ff,mask,*arithmetic(op,0,260,261,wide),
                                 0xbefe03c1,0xbf850001,unary(1,0,128),0x02000080,END)
                    self.assertEqual(execute_wave32(code,global_data=data_for(pairs)),
                                     tuple(oracle(op,a,b) if mask & 1<<i else c
                                           for i,(a,b,c) in enumerate(pairs)))

    def test_public_encodings_and_rejected_modifiers_sources_and_literals(self):
        for op, low, high in ((ADD,0x64,0x32),(SUB,0x66,0x33),
                              (REVERSE,0x68,0x34),(MUL,0x6a,0x35)):
            self.assertEqual(words(*arithmetic(op,5,257,258,False)),
                             bytes((1,5,10,low)))
            self.assertEqual(words(*arithmetic(op,5,257,258,True)),
                             bytes((5,0,high,0xd5,1,5,2,0)))
            first, second = arithmetic(op,0,256,257,True)
            for bit in range(8,16):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first|1<<bit,second,END))
            for bit in range(18,32):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first,second|1<<bit,END))
            for wide in (False,True):
                for dst,a,b in ((32,256,257),(0,288,257),(0,249,257),(0,256,288)):
                    with self.assertRaises(WaveProgramError):
                        execute_wave32(words(*arithmetic(op,dst,a,b,wide),END))
                with self.assertRaisesRegex(WaveProgramError,"literal"):
                    execute_wave32(words(*arithmetic(op,0,255,257,wide)))
                with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                    execute_wave32(words(0xbf820000+(2 if wide else 1),
                                         *arithmetic(op,0,255,257,wide),123,END))
            with self.assertRaises(WaveProgramError):
                execute_wave32(words(*arithmetic(op,0,256,249,True),END))

    def test_authored_shader_adds_and_multiplies_two_colour_channels(self):
        output, data_offset = TEXTURE_OFFSET+128, TEXTURE_OFFSET+512
        raw = [(half_bits(i),half_bits(2),0) for i in range(32)]
        expected = words(*(0xff000000 | (i+2) | ((i*2)<<8) for i in range(32)))
        for wide in (False, True):
            shader = [*LOAD_TRIPLES,*arithmetic(ADD,3,260,261,wide),
                      *arithmetic(MUL,4,260,261,wide),*convert(WIDEN,3,259,wide),
                      *convert(WIDEN,4,260,wide),unary(7,3,259),unary(7,4,260),
                      vop2(26,4,136,4),vop2(28,0,259,4),
                      vop2(28,0,255,0),0xff000000,END]
            commands = [CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,
                        data_offset,512,CMD_SET_TEXTURE,output,32,1,
                        CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
            image = parse_pe(make_gpu_pe(commands))
            for backend in backends():
                cpu = create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
                try:
                    write_commands(cpu.memory,shader,TEXTURE_ADDRESS)
                    cpu.memory.write(VRAM_BASE+data_offset,data_for(raw))
                    cpu.run(100)
                    self.assertEqual(cpu.regs["rax"],1)
                    self.assertEqual(cpu.memory.read(VRAM_BASE+output,128),expected)
                    self.assertEqual(cpu.gpu.present()[:128],expected)
                finally:
                    if cpu.native_runner is not None:
                        cpu.native_runner.close()
