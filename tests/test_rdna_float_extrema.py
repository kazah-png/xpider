"""Public gfx1030 FP32 min/max/median with raw NaN and signed-zero cases."""
import itertools
import math
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END, MASK
from tests.test_rdna_round import vop2
from tests.test_rdna_ternary import ternary, LOAD_TRIPLES, data_for
from xpider_emu import codegen
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

BINARY=(15,16)
TERNARY=(337,340,343)
SIGN=1<<31
QUIET=1<<22


def f32(bits):
    return struct.unpack("<f",struct.pack("<I",bits))[0]


def fbits(value):
    return struct.unpack("<I",struct.pack("<f",value))[0]


def nan(bits):
    # Inspect exponent and fraction independently rather than depending on
    # a host conversion of the signalling NaN to a Python float.
    exponent=(bits//(1<<23))%256
    fraction=bits%(1<<23)
    return exponent==255 and fraction!=0


def choose(a,b,high):
    # IEEE-mode-style rules of the published RDNA2 min/max operations.
    for value in (a,b):
        if nan(value) and value%(1<<23)<QUIET:
            return value+QUIET
    if nan(a): return b
    if nan(b): return a
    x,y=f32(a),f32(b)
    if x==0.0 and y==0.0:
        signs=(math.copysign(1.0,x),math.copysign(1.0,y))
        return fbits(math.copysign(0.0,max(signs) if high else min(signs)))
    if high:
        return a if x>=y else b
    return a if x<y else b


def reference(op,a,b,c=0):
    if op in BINARY:
        return choose(a,b,op==16)
    if op==337 or (op==343 and any(nan(v) for v in (a,b,c))):
        return choose(choose(a,b,False),c,False)
    top=choose(choose(a,b,True),c,True)
    if op==340:
        return top
    if f32(top)==f32(a): return choose(b,c,True)
    if f32(top)==f32(b): return choose(a,c,True)
    return choose(a,b,True)


def instruction(op,dst=0):
    if op in BINARY:
        return (vop2(op,dst,260,5),)
    return ternary(op,dst,260,261,262)


def run(op,triples,dst=0,suffix=()):
    code=[*LOAD_TRIPLES,*instruction(op,dst),*suffix]
    if dst:
        code.append(unary(1,0,256+dst))
    code.append(END)
    padded=list(triples)+[(0,0,0)]*(32-len(triples))
    return execute_wave32(words(*code),global_data=data_for(padded))[:len(triples)]


EDGES=(0,SIGN,1,SIGN|1,0x007fffff,0x807fffff,0x00800000,0x80800000,
       0x3f800000,0xbf800000,0x3f800001,0x7f7fffff,0xff7fffff,
       0x7f800000,0xff800000,0x7fc00000,0xffc12345,0x7fffffff,
       0x7f800001,0xff812345)


class ExtremaWaveTests(unittest.TestCase):
    def test_seeded_pairs_and_triplets_against_independent_selection(self):
        rng=random.Random(0xD551)
        pairs=[(a,b,0) for a,b in itertools.product(EDGES,repeat=2)]
        pairs += [(rng.getrandbits(32),rng.getrandbits(32),0) for _ in range(2048)]
        triples=list(itertools.product(EDGES,repeat=3))
        triples += [tuple(rng.getrandbits(32) for _ in range(3)) for _ in range(1024)]
        for op in (*BINARY,*TERNARY):
            cases=pairs if op in BINARY else triples
            for i in range(0,len(cases),32):
                batch=cases[i:i+32]
                expected=tuple(reference(op,*t) for t in batch)
                self.assertEqual(run(op,batch),expected,(op,i))

    def test_neighbours_and_exponent_boundaries(self):
        triples=[]
        for exp in range(255):
            # Adjacent encoded values across every finite exponent,
            # including the subnormal/normal boundary and signs.
            edge=(exp<<23)|0x7fffff
            for sign in (0,SIGN):
                triples.extend(((edge|sign,(edge+1)|sign,sign),
                                ((edge+1)|sign,edge|sign,sign)))
        for op in (*BINARY,*TERNARY):
            for i in range(0,len(triples),32):
                batch=triples[i:i+32]
                self.assertEqual(run(op,batch),tuple(reference(op,*t) for t in batch))

    def test_signed_zero_and_nan_selection_order(self):
        snan=0xff812345; quiet=0xffc12345; qnan=0x7fc54321
        cases=[
            (15,(0,SIGN,0),SIGN),(16,(SIGN,0,0),0),
            (15,(snan,0x3f800000,0),quiet),(16,(0x3f800000,snan,0),quiet),
            (15,(qnan,0x3f800000,0),0x3f800000),
            (16,(qnan,quiet,0),quiet),(15,(quiet,qnan,0),qnan),
            (16,(snan,0x7f800001,0),quiet),
            (337,(snan,0x3f800000,0x40000000),0x40000000),
            (340,(qnan,0x3f800000,snan),quiet),
            (343,(snan,0x3f800000,0x40000000),0x40000000),
            (343,(SIGN,SIGN,0),0),(343,(0,SIGN,SIGN),SIGN),
        ]
        for op,triple,wanted in cases:
            self.assertEqual(reference(op,*triple),wanted)
            self.assertEqual(run(op,[triple]*32),(wanted,)*32)

    def test_aliases_exec_vcc_and_scc(self):
        triples=[(EDGES[i%len(EDGES)],fbits(float(i-16)),fbits(float(32-i))) for i in range(32)]
        for op in (*BINARY,*TERNARY):
            expected=tuple(reference(op,*t) for t in triples)
            for dst in (4,5,6,31):
                self.assertEqual(run(op,triples,dst),expected,(op,dst))
            for mask in (0xaaaaaaaa,0,0x80000001):
                code=words(*LOAD_TRIPLES,0x7D8C00C1,
                           0xBEFE03FF,mask,*instruction(op),
                           0xBEFE03C1,0x02000080,END)
                self.assertEqual(execute_wave32(code,global_data=data_for(triples)),
                                 tuple(v if mask&(1<<i) else i for i,v in enumerate(expected)))
            # The scalar equality sets SCC; the branch after the extrema
            # skips the overwrite if the selected SCC is still set.
            code=words(*LOAD_TRIPLES,0xBF008080,*instruction(op),
                       0xBF850001,unary(1,0,128),END)
            self.assertEqual(execute_wave32(code,global_data=data_for(triples)),expected)

    def test_scalar_inline_literal_sources_and_boundaries(self):
        snan=0xff812345
        for op in BINARY:
            for selector,prefix,actual,suffix in (
                    (255,(),snan,(snan,)),(31,(0xBE9F03FF,snan),snan,()),
                    (242,(),0x3f800000,()),(243,(),0xbf800000,())):
                code=words(*prefix,unary(1,5,244),vop2(op,31,selector,5),*suffix,
                           unary(1,0,287),END)
                self.assertEqual(execute_wave32(code),(reference(op,actual,0x40000000),)*32)
            for bad in (vop2(op,32,260,5),vop2(op,0,288,5),
                        vop2(op,0,260,32),vop2(op,0,249,5)):
                with self.assertRaises(WaveProgramError): execute_wave32(words(bad,END))
            with self.assertRaisesRegex(WaveProgramError,"literal"):
                execute_wave32(words(vop2(op,0,255,5)))
            with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                execute_wave32(words(0xBF820001,vop2(op,0,255,5),snan,END))
        for op in TERNARY:
            code=words(0xBE9F03FF,snan,*ternary(op,31,255,31,242),snan,
                       unary(1,0,287),END)
            self.assertEqual(execute_wave32(code),(reference(op,snan,snan,0x3f800000),)*32)
            first,second=ternary(op,0,256,257,258)
            for bit in range(8,16):
                with self.assertRaises(WaveProgramError): execute_wave32(words(first|1<<bit,second,END))
            for bit in range(27,32):
                with self.assertRaises(WaveProgramError): execute_wave32(words(first,second|1<<bit,END))
            for dst,sels in ((32,(256,257,258)),(0,(288,257,258)),
                             (0,(1,2,3)),(0,(256,249,258))):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*ternary(op,dst,*sels),END))
            with self.assertRaisesRegex(WaveProgramError,"operand word"):
                execute_wave32(words(first))
            with self.assertRaisesRegex(WaveProgramError,"literal"):
                execute_wave32(words(*ternary(op,0,255,256,257)))
            with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                execute_wave32(words(0xBF820001,first,second,END))


class FloatExtremaGuestTests(unittest.TestCase):
    def test_guest_draws_clamped_gradient_all_backend_selections(self):
        output,data_offset=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        shader=[*LOAD_TRIPLES,*ternary(343,3,260,128,255),fbits(16.0),
                *ternary(340,3,259,128,244),
                *ternary(337,3,259,255,255),fbits(14.0),
                vop2(15,3,255,3),fbits(12.0),
                vop2(16,3,255,3),fbits(3.0),
                unary(7,0,259),0x380000FF,0xFF000000,END]
        inputs=[(fbits(float(i-8)),0,0) for i in range(32)]
        commands=[CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,
                  data_offset,512,CMD_SET_TEXTURE,output,32,1,
                  CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        expected=words(*(0xff000000|min(12,max(3,i-8)) for i in range(32)))
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                write_commands(cpu.memory,shader,TEXTURE_ADDRESS)
                cpu.memory.write(VRAM_BASE+data_offset,data_for(inputs))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.memory.read(VRAM_BASE+output,128),expected)
                self.assertEqual(cpu.gpu.present()[:128],expected)
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()


if __name__=="__main__": unittest.main()
