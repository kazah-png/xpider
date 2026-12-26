"""Public gfx1030 widening MAD into a paired VGPR and independent lane mask."""
import itertools
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_carry import carry as mad, s_mov
from tests.test_rdna_unary import unary, words, END, MASK
from tests.test_rdna_ternary import LOAD_TRIPLES
from tests.test_rdna_mask_e64 import select
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

OPS=(374,375)
LOAD_QUADS=(LOAD_TRIPLES[0],0xDC388000,LOAD_TRIPLES[2])
U64=(1<<64)-1


def data_for(rows):
    return words(*(word for a,b,c in rows for word in (a,b,c&MASK,c>>32)))


def reference(op,a,b,c):
    # Independent byte-signed integer decoding and quotient/remainder.
    # Bit 64 is part of the mathematical 65-bit result, not a comparison
    # against the signed 64-bit range.
    signed=op==375
    x=int.from_bytes(a.to_bytes(4,"little"),"little",signed=signed)
    y=int.from_bytes(b.to_bytes(4,"little"),"little",signed=signed)
    z=int.from_bytes(c.to_bytes(8,"little"),"little",signed=signed)
    quotient,remainder=divmod(x*y+z,2**64)
    high,low=divmod(remainder,2**32)
    return low,high,quotient%2


def observe(prefix,instruction,sd,vd,literal=()):
    for suffix in ((unary(1,0,256+vd),),(unary(1,0,257+vd),),select(0,128,129,sd)):
        yield words(*prefix,*instruction,*literal,*suffix,END)


class Mad64Tests(unittest.TestCase):
    def test_corner_products_accumulators_and_seeded_crossings(self):
        edges=(0,1,2,127,128,255,65535,65536,0x7fffffff,0x80000000,
               0xfffffffe,0xffffffff)
        wide=(0,1,MASK,1<<32,(1<<63)-1,1<<63,0xffffffff00000000,U64-1,U64)
        rng=random.Random(374375)
        common=list(itertools.product(edges,edges,wide))
        common.extend((rng.getrandbits(32),rng.getrandbits(32),rng.getrandbits(64))
                      for _ in range(1024))
        for op in OPS:
            cases=list(common)
            for _ in range(128):
                a,b=rng.getrandbits(32),rng.getrandbits(32)
                # Center each group on zero and the sign boundary.
                x=int.from_bytes(a.to_bytes(4,"little"),"little",signed=op==375)
                y=int.from_bytes(b.to_bytes(4,"little"),"little",signed=op==375)
                cases.extend((a,b,(boundary-x*y+delta)&U64)
                             for boundary in (0,1<<63) for delta in (-1,0,1))
            self.assertEqual(len(cases),3088)
            for start in range(0,len(cases),32):
                inputs=cases[start:start+32]
                data=data_for(inputs+[(0,0,0)]*(32-len(inputs)))
                expected=tuple(reference(op,a,b,c) for a,b,c in inputs)
                for column,code in enumerate(observe(LOAD_QUADS,mad(op,0,31,260,261,262),31,0)):
                    self.assertEqual(execute_wave32(code,global_data=data)[:len(inputs)],
                                     tuple(v[column] for v in expected),(op,start,column))

    def test_pair_aliases_inactive_lanes_scc_exec_and_vcc(self):
        rng=random.Random(375)
        inputs=[(MASK-i,i+1,rng.getrandbits(64)) for i in range(32)]
        data=data_for(inputs)
        for op in OPS:
            for active in (0,MASK,0xaaaaaaaa,0x80000001):
                for sd in (0,31,106):
                    for vd in (0,3,4,5,6,7,30):
                        prefix=(*LOAD_QUADS,0xBF008080,0x7d8c00c1,*s_mov(126,active))
                        instruction=mad(op,vd,sd,260,261,262)
                        expected=[reference(op,*v) for v in inputs]
                        def old(reg,i):
                            a,b,c=inputs[i]
                            return {0:i,1:i*16,4:a,5:b,6:c&MASK,7:c>>32}.get(reg,0)
                        for column,suffix in enumerate(((unary(1,0,256+vd),),
                                (unary(1,0,257+vd),),select(0,128,129,sd))):
                            want=tuple(v[column] if active&1<<i else
                                       0 if column==2 else old(vd+column,i)
                                       for i,v in enumerate(expected))
                            code=words(*prefix,*instruction,0xBEFE03C1,*suffix,END)
                            self.assertEqual(execute_wave32(code,global_data=data),want)
                        # EXEC still has the original sparse mask. A move
                        # to a spare VGPR only changes those active lanes.
                        code=words(*prefix,*instruction,unary(1,2,129),0xBEFE03C1,
                                   unary(1,0,258),END)
                        self.assertEqual(execute_wave32(code,global_data=data),
                                         tuple(int(bool(active&1<<i)) for i in range(32)))
                        # SCC survives and branches over a zeroing move.
                        code=words(*prefix,*instruction,0xBEFE03C1,unary(1,0,256+vd),
                                   0xBF850001,unary(1,0,128),END)
                        self.assertEqual(execute_wave32(code,global_data=data),
                            tuple(v[0] if active&1<<i else old(vd,i) for i,v in enumerate(expected)))
                        if sd!=106:
                            code=words(*prefix,*instruction,0xBEFE03C1,
                                       *select(0,128,129,106),END)
                            self.assertEqual(execute_wave32(code,global_data=data),(1,)*32)

    def test_independent_scalar_inputs_shared_literal_and_high_accumulator_pair(self):
        c=0x8000000000000001
        data=data_for([(0,0,c)]*32)
        for op in OPS:
            for sd in (0,31,106):
                prefix=(*LOAD_QUADS,unary(1,30,262),unary(1,31,263),
                        *s_mov(0,MASK),*s_mov(31,0x80000000),0x7d8c00c1)
                for a,b,va,vb,lit in ((0,31,MASK,0x80000000,()),
                        (31,128,0x80000000,0,()),(255,255,0x87654321,0x87654321,(0x87654321,)),
                        (126,106,MASK,MASK,()),(106,0,MASK,MASK,()),
                        (192,129,64,1,())):
                    wanted=reference(op,va,vb,c)
                    for column,code in enumerate(observe(
                            prefix,mad(op,30,sd,a,b,286),sd,30,lit)):
                        self.assertEqual(execute_wave32(code,global_data=data),(wanted[column],)*32,
                                         (op,sd,a,b,column))

    def test_signed_concatenation_is_not_overflow_predicate(self):
        cases=((0xffffffff,1,0),(1,1,(1<<63)-1),(0x80000000,1,1<<63),
               (0xffffffff,0xffffffff,U64),(0x80000000,0x80000000,(1<<63)-1))
        expected=((MASK,MASK,1),(0,0x80000000,0),(0x80000000,0x7fffffff,1),
                  (0,0,0),(MASK,0xbfffffff,0))
        data=data_for(list(cases)+[(0,0,0)]*(32-len(cases)))
        self.assertEqual(tuple(reference(375,*c) for c in cases),expected)
        for column,code in enumerate(observe(LOAD_QUADS,mad(375,0,31,260,261,262),31,0)):
            self.assertEqual(execute_wave32(code,global_data=data)[:len(cases)],
                             tuple(v[column] for v in expected))

    def test_reserved_selectors_modifiers_and_branch_boundaries(self):
        for op in OPS:
            first,second=mad(op,0,31,256,257,260)
            for bit in (27,28,29,30,31):
                with self.assertRaises(WaveProgramError):execute_wave32(words(first,second|1<<bit,END))
            with self.assertRaises(WaveProgramError):execute_wave32(words(first|0x8000,second,END))
            for vd,sd,a,b,c in ((31,31,256,257,260),(32,31,256,257,260),
                                (0,32,256,257,260),(0,126,256,257,260),
                                (0,31,288,257,260),(0,31,256,249,260),
                                (0,31,256,257,287),(0,31,256,257,288),
                                (0,31,256,257,0),(0,31,256,257,106),
                                (0,31,256,257,128),(0,31,256,257,255)):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*mad(op,vd,sd,a,b,c),END))
            ins=mad(op,0,31,255,255,260)
            for disp in (1,2):
                with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                    execute_wave32(words(0xBF820000|disp,*ins,42,END))
            self.assertEqual(execute_wave32(words(0xBF820003,*ins,42,END)),tuple(range(32)))
            with self.assertRaisesRegex(WaveProgramError,"literal"):
                execute_wave32(words(*ins))
            with self.assertRaisesRegex(WaveProgramError,"operand word"):
                execute_wave32(words(first))


class Mad64GuestTests(unittest.TestCase):
    def test_guest_two_masked_multiply_accumulates_select_color_all_engines(self):
        out,data_offset=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        shader=[*LOAD_QUADS,*mad(374,8,31,260,261,262),
                *mad(375,10,30,260,261,262),
                *select(0,128,255,31),0xff0000ff,
                *select(0,256,255,30),0xff00ff00,END]
        # Three bands: unsigned high carry, signed high bit, neither.
        cases=[(MASK,MASK,U64)]*10+[(MASK,1,0)]*11+[(1,1,0)]*11
        # First band has unsigned carry but signed sum is zero.
        data=data_for(cases)
        commands=[CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),out,data_offset,512,
                  CMD_SET_TEXTURE,out,32,1,CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        expected=words(*([0xff0000ff]*10+[0xff00ff00]*11+[0]*11))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                write_commands(cpu.memory,shader,TEXTURE_ADDRESS)
                cpu.memory.write(VRAM_BASE+data_offset,data)
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.memory.read(VRAM_BASE+out,128),expected)
                self.assertEqual(cpu.gpu.present()[:128],expected)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
