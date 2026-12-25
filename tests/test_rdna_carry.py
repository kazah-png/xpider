"""Public gfx1030 carry/borrow encodings with dual destinations."""
import itertools
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END, MASK
from tests.test_rdna_ternary import LOAD_TRIPLES, data_for
from tests.test_rdna_mask_e64 import select
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

OPS=(783,784,793,296,297,298)
CI=(296,297,298)
MOD=1<<32


def carry(op,vdst,sdst,a,b,cin=0):
    return 0xD4000000|op<<16|sdst<<8|vdst,a|b<<9|cin<<18


def narrow(op,vdst,a,b):
    return (op-256)<<25|vdst<<17|b<<9|a


def s_mov(dst,value):
    return 0xBE8003FF|dst<<16,value


def reference(op,a,b,bit):
    # Independent bytewise addition or borrow recurrence.
    if op not in CI:bit=0
    if op in (793,298):a,b=b,a
    result=[]
    add=op in (783,296)
    for x,y in zip(a.to_bytes(4,"little"),b.to_bytes(4,"little")):
        q,r=divmod(x+y+bit if add else x-y-bit,256)
        result.append(r)
        bit=abs(q)
    return int.from_bytes(bytes(result),"little"),bit


class CarryTests(unittest.TestCase):
    def test_six_wide_three_narrow_forms_all_corner_pairs_and_seeded_words(self):
        edges=(0,1,2,127,128,255,256,65535,65536,0x7fffffff,0x80000000,
               0xfffffffe,0xffffffff)
        rng=random.Random(297)
        cases=list(itertools.product(edges,repeat=2))
        cases += [(rng.getrandbits(32),rng.getrandbits(32)) for _ in range(512)]
        cases += [(MASK-i,i) for i in range(32)]+[(i,i) for i in range(32)]
        for op in OPS:
            for start in range(0,len(cases),32):
                inputs=cases[start:start+32]
                data=data_for([(a,b,0) for a,b in inputs]+[(0,0,0)]*(32-len(inputs)))
                for mask in (0,MASK,0xa53c5a96):
                    ins=carry(op,0,31,260,261,30 if op in CI else 0)
                    prefix=(*LOAD_TRIPLES,*s_mov(30,mask))
                    expected=tuple(reference(op,a,b,(mask>>i)&1) for i,(a,b) in enumerate(inputs))
                    for suffix,column in (((),0),(select(0,128,129,31),1)):
                        actual=execute_wave32(words(*prefix,*ins,*suffix,END),global_data=data)
                        self.assertEqual(actual[:len(inputs)],tuple(v[column] for v in expected),(op,start,mask,column))
                    if op in CI:
                        # Generate exactly the mask with one compare; VCC is
                        # initialized via active lanes then EXEC restored.
                        p=(*LOAD_TRIPLES,*s_mov(126,mask),0x7d8c00c1,0xBEFE03C1)
                        for suffix,column in (((),0),(select(0,128,129,106),1)):
                            actual=execute_wave32(words(*p,narrow(op,0,260,5),*suffix,END),global_data=data)
                            self.assertEqual(actual[:len(inputs)],tuple(v[column] for v in expected))

    def test_active_lanes_and_aliases_of_both_destinations(self):
        data=data_for([(MASK-i,i+1,0) for i in range(32)])
        for op in OPS:
            for active in (0,MASK,0xaaaaaaaa,0x80000001):
                for sd in (0,31,106):
                    for vd in (0,4,5):
                        prefix=(*LOAD_TRIPLES,*s_mov(0,MASK),*s_mov(31,MASK),0x7d8c00c1,*s_mov(126,active))
                        instr=carry(op,vd,sd,260,261,sd if op in CI else 0)
                        expected=[reference(op,MASK-i,i+1,1) for i in range(32)]
                        old=lambda i: i if vd==0 else MASK-i if vd==4 else i+1
                        result=tuple(v[0] if active&1<<i else old(i) for i,v in enumerate(expected))
                        carries=tuple(v[1] if active&1<<i else 0 for i,v in enumerate(expected))
                        self.assertEqual(execute_wave32(words(*prefix,*instr,0xBEFE03C1,
                            unary(1,0,256+vd),END),global_data=data),result)
                        self.assertEqual(execute_wave32(words(*prefix,*instr,0xBEFE03C1,
                            *select(0,128,129,sd),END),global_data=data),carries)
                        # If output is an ordinary SGPR, old VCC survives.
                        if sd!=106:
                            self.assertEqual(execute_wave32(words(*prefix,*instr,0xBEFE03C1,
                                *select(0,128,129,106),END),global_data=data),(1,)*32)

    def test_independent_scalar_inputs_shared_literal_and_scc(self):
        for op in OPS:
            for sd in (0,31):
                prefix=(*s_mov(sd,0xffffffff),0xBF008080,0x7d8c00c1)
                # Scalar destination aliases data and incoming mask.
                for a,b,va,vb,suffix in ((sd,129,MASK,1,()),(129,sd,1,MASK,()),
                        (255,255,0x80000000,0x80000000,(0x80000000,)),
                        (126,106,MASK,MASK,()) if op not in CI else (sd,255,MASK,0,(0,))):
                    ins=carry(op,0,sd,a,b,sd if op in CI else 0)
                    val,bit=reference(op,va,vb,1)
                    self.assertEqual(execute_wave32(words(*prefix,*ins,*suffix,END)),(val,)*32)
                    self.assertEqual(execute_wave32(words(*prefix,*ins,*suffix,
                        *select(0,128,129,sd),END)),(bit,)*32)
                    # SCC was set and must stay set; a conditional branch
                    # skips the following zeroing move.
                    self.assertEqual(execute_wave32(words(*prefix,*ins,*suffix,
                        0xBF850001,unary(1,0,128),END)),(val,)*32)

    def test_e32_literal_mask_alias_and_inactive_destination(self):
        for op in CI:
            for active in (0,0xaaaaaaaa,0x80000001,MASK):
                # Incoming VCC is all ones; vector result aliases its
                # second operand, and the same VCC is replaced on retire.
                code=words(0x7d8c00c1,*s_mov(126,active),
                           narrow(op,0,255,0),MASK,0xBEFE03C1,END)
                self.assertEqual(execute_wave32(code),tuple(
                    reference(op,MASK,i,1)[0] if active&1<<i else i for i in range(32)))
                code=words(
                    0x7d8c00c1,*s_mov(126,active),narrow(op,0,255,0),MASK,
                    0xBEFE03C1,*select(0,128,129,106),END)
                self.assertEqual(execute_wave32(code),tuple(
                    reference(op,MASK,i,1)[1] if active&1<<i else 0 for i in range(32)))
            with self.assertRaisesRegex(WaveProgramError,"literal"):
                execute_wave32(words(narrow(op,0,255,0)))

    def test_true_two_dword_arithmetic_chains(self):
        rng=random.Random(783)
        for low,high in ((783,296),(784,297),(793,298)):
            for _ in range(32):
                pairs=[(rng.getrandbits(64),rng.getrandbits(64)) for _ in range(32)]
                # Deliberately force word crossings, overflow and borrow.
                pairs[:4]=[(0,1),(MASK,1),((1<<64)-1,1),(0,(1<<64)-1)]
                data=words(*(p for a,b in pairs for p in (a&MASK,b&MASK,a>>32,b>>32)))
                prefix=(LOAD_TRIPLES[0],0xDC388000,LOAD_TRIPLES[2],*carry(low,0,31,260,261),
                        *carry(high,3,31,262,263,31))
                results=[a+b if low==783 else a-b if low==784 else b-a for a,b in pairs]
                self.assertEqual(execute_wave32(words(*prefix,END),global_data=data),
                                 tuple(v&MASK for v in results))
                self.assertEqual(execute_wave32(words(*prefix,unary(1,0,259),END),global_data=data),
                                 tuple((v>>32)&MASK for v in results))
                self.assertEqual(execute_wave32(words(*prefix,*select(0,128,129,31),END),global_data=data),
                                 tuple(int(v<0 or v>=(1<<64)) for v in results))

    def test_reserved_selectors_modifiers_and_branch_boundaries(self):
        for op in OPS:
            first,second=carry(op,0,31,256,257,31 if op in CI else 0)
            for bit in (27,28,29,30,31):
                with self.assertRaises(WaveProgramError):execute_wave32(words(first,second|1<<bit,END))
            with self.assertRaises(WaveProgramError):execute_wave32(words(first|0x8000,second,END))
            for vd,sd,a,b,c in ((32,31,256,257,0),(0,32,256,257,0),(0,126,256,257,0),
                                (0,31,288,257,0),(0,31,256,249,0),(0,31,256,257,288)):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*carry(op,vd,sd,a,b,c),END))
            if op in CI:
                for c in (32,126,128,255,256):
                    with self.assertRaises(WaveProgramError):
                        execute_wave32(words(*carry(op,0,31,256,257,c),END))
                with self.assertRaisesRegex(WaveProgramError,"scalar sources"):
                    execute_wave32(words(*carry(op,0,31,0,1,2),END))
            else:
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*carry(op,0,31,256,257,31),END))
            ins=carry(op,0,31,255,255,31 if op in CI else 0)
            for disp in (1,2):
                with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                    execute_wave32(words(0xBF820000|disp,*ins,42,END))
            self.assertEqual(execute_wave32(words(0xBF820003,*ins,42,END)),tuple(range(32)))
            with self.assertRaisesRegex(WaveProgramError,"literal"):
                execute_wave32(words(*ins))


class CarryGuestTests(unittest.TestCase):
    def test_guest_two_word_carry_gradient_all_engines(self):
        out,data_offset=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        shader=[*LOAD_TRIPLES,*carry(783,0,31,260,261),
                *carry(296,3,30,262,128,31),
                *select(0,255,255,31),0xff0000ff,
                *select(0,256,255,30),0xff00ff00,END]
        # First 16 lanes carry from the low addition into the all-ones
        # high word, and generate a second carry; the last 16 do not.
        data=data_for([(MASK if i<16 else 0,1,MASK) for i in range(32)])
        commands=[CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),out,data_offset,512,
                  CMD_SET_TEXTURE,out,32,1,CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        expected=words(*([0xff00ff00]*16+[0xff0000ff]*16))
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
