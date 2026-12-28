"""Public GFX10 half extrema and median with raw payload selection."""
import itertools
import math
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END
from tests.test_rdna_round import vop2
from tests.test_rdna_ternary import ternary, LOAD_TRIPLES, data_for
from tests.test_rdna_binary_e64 import binary
from tests.test_rdna_fp16_arithmetic import half_bits, half_value
from tests.test_rdna_fp16 import convert, WIDEN
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

MAX, MIN, MIN3, MAX3, MED3 = 57, 58, 849, 852, 855
BINARY, TERNARY = (MAX, MIN), (MIN3, MAX3, MED3)
SIGN, QUIET = 0x8000, 0x200
EDGES = (0, SIGN, 1, SIGN|1, 0x3ff, 0x83ff, 0x400, 0x8400,
         0x3c00, 0xbc00, 0x3c01, 0x7bff, 0xfbff, 0x7c00, 0xfc00,
         0x7e00, 0xfe55, 0x7fff, 0x7c01, 0xfc55)


def nan(bits):
    exponent = bits//1024 % 32
    fraction = bits%1024
    return exponent == 31 and fraction != 0


def choose(a, b, high):
    a,b = a%65536,b%65536
    for value in (a,b):
        if nan(value) and value%1024 < QUIET:
            return value+QUIET
    if nan(a): return b
    if nan(b): return a
    x,y = half_value(a),half_value(b)
    if x == 0.0 and y == 0.0:
        signs = (math.copysign(1.0,x), math.copysign(1.0,y))
        return half_bits(math.copysign(0.0,max(signs) if high else min(signs)))
    return (a if x>=y else b) if high else (a if x<y else b)


def reference(op,a,b,c=0):
    a,b,c = a%65536,b%65536,c%65536
    if op in BINARY:
        return choose(a,b,op==MAX)
    if op == MIN3 or (op == MED3 and any(nan(v) for v in (a,b,c))):
        return choose(choose(a,b,False),c,False)
    top = choose(choose(a,b,True),c,True)
    if op == MAX3:
        return top
    if half_value(top)==half_value(a): return choose(b,c,True)
    if half_value(top)==half_value(b): return choose(a,c,True)
    return choose(a,b,True)


def instruction(op,dst=0,a=260,b=261,c=262,wide=True):
    if op in BINARY:
        return binary(op,dst,a,b) if wide else (vop2(op,dst,a,b-256),)
    return ternary(op,dst,a,b,c)


def run(op,triples,dst=0,wide=True):
    code = [*LOAD_TRIPLES,*instruction(op,dst,wide=wide)]
    if dst:
        code.append(unary(1,0,256+dst))
    code.append(END)
    padded = list(triples)+[(0,0,0)]*(32-len(triples))
    return execute_wave32(words(*code),global_data=data_for(padded))[:len(triples)]


class HalfExtremaTests(unittest.TestCase):
    def test_all_half_patterns_and_dirty_words(self):
        rng=random.Random(0xE16)
        # Odd multiplier permutes all binary16 source encodings.
        for start in range(0,65536,32):
            batch=[(a|rng.getrandbits(16)<<16,
                    ((a*25173+13849)&0xffff)|rng.getrandbits(16)<<16,
                    0) for a in range(start,start+32)]
            for op in BINARY:
                expected=tuple(reference(op,*t) for t in batch)
                for wide in (False,True):
                    self.assertEqual(run(op,batch,wide=wide),expected,(op,wide,start))

    def test_directed_triplets_and_independent_random_selection(self):
        rng=random.Random(0xD751)
        triples=list(itertools.product(EDGES,repeat=3))
        triples += [tuple(rng.getrandbits(32) for _ in range(3)) for _ in range(8192)]
        for exp in range(31):
            edge=(exp<<10)|1023
            for sign in (0,SIGN):
                triples.extend(((edge|sign,(edge+1)|sign,sign),
                                ((edge+1)|sign,edge|sign,sign)))
        for start in range(0,len(triples),32):
            batch=triples[start:start+32]
            for op in TERNARY:
                self.assertEqual(run(op,batch),tuple(reference(op,*t) for t in batch),(op,start))

    def test_signed_zero_and_nan_payload_precedence(self):
        snan=0xfc55; quiet=0xfe55; qnan=0x7e12
        cases=[
            (MIN,(0,SIGN,0),SIGN),(MAX,(SIGN,0,0),0),
            (MIN,(snan,0x3c00,0),quiet),(MAX,(0x3c00,snan,0),quiet),
            (MAX,(snan,0x7c01,0),quiet),(MIN,(qnan,0x4000,0),0x4000),
            (MAX,(qnan,quiet,0),quiet),(MIN,(quiet,qnan,0),qnan),
            (MIN3,(snan,0x3c00,0x4000),0x4000),
            (MAX3,(qnan,0x3c00,snan),quiet),
            (MED3,(snan,0x3c00,0x4000),0x4000),
            (MED3,(SIGN,SIGN,0),0),(MED3,(0,SIGN,SIGN),SIGN),
        ]
        for op,triple,wanted in cases:
            self.assertEqual(reference(op,*triple),wanted)
            for wide in ((False,True) if op in BINARY else (True,)):
                self.assertEqual(run(op,[triple]*32,wide=wide),(wanted,)*32)

    def test_aliases_typed_inline_sgpr_literal_exec_vcc_scc(self):
        triples=[(EDGES[i%len(EDGES)]|0xdead0000,half_bits(i-16)|0xabcd0000,
                  half_bits(32-i)|0xfedc0000) for i in range(32)]
        for op in (*BINARY,*TERNARY):
            expected=tuple(reference(op,*t) for t in triples)
            for wide in ((False,True) if op in BINARY else (True,)):
                for dst in (4,5,6,31):
                    self.assertEqual(run(op,triples,dst,wide),expected)
                for mask in (0,0xaaaaaaaa,0x80000001,0xffffffff):
                    code=words(*LOAD_TRIPLES,unary(1,0,262),
                               0x7d8c00c1,0xbf008080,0xbefe03ff,mask,
                               *instruction(op,wide=wide),0xbefe03c1,
                               0xbf850001,unary(1,0,128),0x02000080,END)
                    self.assertEqual(execute_wave32(code,global_data=data_for(triples)),
                                     tuple(v if mask&1<<i else triples[i][2] for i,v in enumerate(expected)))
                for selector,value in enumerate((0.5,-0.5,1.0,-1.0,2.0,-2.0,4.0,-4.0),240):
                    raw=half_bits(value)
                    code=words(unary(1,1,255),0xdead3c00,unary(1,2,255),0x12344000,
                               *instruction(op,a=selector,b=257,c=258,wide=wide),END)
                    self.assertEqual(execute_wave32(code),(reference(op,raw,0x3c00,0x4000),)*32)
                    if wide:
                        code=words(unary(1,1,255),0xdead3c00,unary(1,2,255),0x12344000,
                                   *instruction(op,a=257,b=selector,c=258,wide=True),END)
                        self.assertEqual(execute_wave32(code),(reference(op,0x3c00,raw,0x4000),)*32)
                    if op in TERNARY:
                        code=words(unary(1,1,255),0xdead3c00,unary(1,2,255),0x12344000,
                                   *instruction(op,a=257,b=258,c=selector,wide=True),END)
                        self.assertEqual(execute_wave32(code),(reference(op,0x3c00,0x4000,raw),)*32)
                for src in (31,255):
                    code=words(0xbe9f03ff,0xfffffc55,unary(1,1,255),0xdead3c00,
                               unary(1,2,255),0xdead4000,
                               *instruction(op,a=src,b=257,c=258,wide=wide),
                               *((0xfffffc55,) if src==255 else ()),END)
                    self.assertEqual(execute_wave32(code),(reference(op,0xfc55,0x3c00,0x4000),)*32)
            if op in TERNARY:
                code=words(0xbe9f03ff,0xfffffc55,*instruction(op,a=255,b=31,c=242),
                           0xdead7c01,END)
                self.assertEqual(execute_wave32(code),(reference(op,0x7c01,0xfc55,0x3c00),)*32)

    def test_encodings_and_rejected_modifiers_sources_and_literal_targets(self):
        for op,low,high in ((MAX,0x72,0x39),(MIN,0x74,0x3a)):
            self.assertEqual(words(*instruction(op,5,257,258,wide=False)),bytes((1,5,10,low)))
            self.assertEqual(words(*instruction(op,5,257,258)),bytes((5,0,high,0xd5,1,5,2,0)))
        for op,high in ((MIN3,0x51),(MAX3,0x54),(MED3,0x57)):
            self.assertEqual(words(*instruction(op,5,257,258,259)),bytes((5,0,high,0xd7,1,5,14,4)))
        for op in (*BINARY,*TERNARY):
            first,second=instruction(op,a=256,b=257,c=258)
            for bit in range(8,16):
                with self.assertRaises(WaveProgramError):execute_wave32(words(first|1<<bit,second,END))
            for bit in range(18 if op in BINARY else 27,32):
                with self.assertRaises(WaveProgramError):execute_wave32(words(first,second|1<<bit,END))
            for dst,a,b,c in ((32,256,257,258),(0,288,257,258),(0,256,249,258),
                              (0,32,257,258)):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*instruction(op,dst,a,b,c),END))
            if op in TERNARY:
                for sels in ((256,257,249),(1,2,3)):
                    with self.assertRaises(WaveProgramError):
                        execute_wave32(words(*instruction(op,a=sels[0],b=sels[1],c=sels[2]),END))
            for wide in ((False,True) if op in BINARY else (True,)):
                with self.assertRaisesRegex(WaveProgramError,"literal"):
                    execute_wave32(words(*instruction(op,a=255,wide=wide)))
                with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                    execute_wave32(words(0xbf820000+(2 if wide else 1),
                                             *instruction(op,a=255,wide=wide),123,END))
            with self.assertRaisesRegex(WaveProgramError,"operand word"):
                execute_wave32(words(first))

    def test_authored_shader_selects_clamped_half_gradient(self):
        output,data_offset=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        shader=[*LOAD_TRIPLES,*instruction(MED3,3,260,128,255),half_bits(16),
                *instruction(MAX3,3,259,128,244),
                *instruction(MIN3,3,259,255,255),half_bits(14),
                *instruction(MAX,3,255,259,wide=False),half_bits(3),
                *instruction(MIN,3,259,255),half_bits(12),
                *convert(WIDEN,3,259,True),unary(7,0,259),
                vop2(28,0,255,0),0xff000000,END]
        raw=[(half_bits(i-8),0,0) for i in range(32)]
        expected=words(*(0xff000000|min(12,max(3,i-8)) for i in range(32)))
        commands=[CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,
                  data_offset,512,CMD_SET_TEXTURE,output,32,1,
                  CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                write_commands(cpu.memory,shader,TEXTURE_ADDRESS)
                cpu.memory.write(VRAM_BASE+data_offset,data_for(raw))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.memory.read(VRAM_BASE+output,128),expected)
                self.assertEqual(cpu.gpu.present()[:128],expected)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
