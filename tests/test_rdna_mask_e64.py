"""Public gfx1030 VOP3A comparison destinations and explicit lane masks."""
import itertools
import math
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END, MASK
from tests.test_rdna_ternary import LOAD_TRIPLES, data_for
from tests.test_rdna_float_extrema import EDGES, f32
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

OPS=tuple(range(16))+tuple(range(128,136))+tuple(range(192,200))


def compare(op,dst,a,b):
    return 0xD4000000|op<<16|dst,a|b<<9


def select(dst,a,b,mask):
    return 0xD5010000|dst,a|b<<9|mask<<18


def reference(op,a,b):
    if op<16:
        a,b=f32(a),f32(b)
        ordered=not (math.isnan(a) or math.isnan(b))
        tests=(False,a<b,a==b,a<=b,a>b,ordered and a!=b,a>=b,ordered,
               not ordered,not a>=b,not (ordered and a!=b),not a>b,not a<=b,
               not a==b,not a<b,True)
        return tests[op]
    if op<192:
        a,b=(int.from_bytes(v.to_bytes(4,"little"),"little",signed=True) for v in (a,b))
    return (False,a<b,a==b,a<=b,a>b,a!=b,a>=b,True)[op%8]


class MaskE64Tests(unittest.TestCase):
    def test_all_predicates_against_independent_oracle_and_e32(self):
        edges=tuple(dict.fromkeys((*EDGES,0,1,31,32,0xffffffff,0x80000000,0x7fffffff)))
        rng=random.Random(257)
        pairs=list(itertools.product(edges,repeat=2))
        pairs += [(rng.getrandbits(32),rng.getrandbits(32)) for _ in range(512)]
        for op in OPS:
            narrow=words(*LOAD_TRIPLES,0x7C000000|op<<17|5<<9|260,
                         unary(1,1,129),0x02000280,END)
            wide=words(*LOAD_TRIPLES,*compare(op,31,260,261),*select(0,128,129,31),END)
            for start in range(0,len(pairs),32):
                inputs=pairs[start:start+32]
                data=data_for([(a,b,0) for a,b in inputs]+[(0,0,0)]*(32-len(inputs)))
                expected=tuple(int(reference(op,a,b)) for a,b in inputs)
                self.assertEqual(execute_wave32(narrow,global_data=data)[:len(inputs)],expected,(op,start))
                self.assertEqual(execute_wave32(wide,global_data=data)[:len(inputs)],expected,(op,start))

    def test_distinct_saved_masks_survive_vcc_and_exec_changes(self):
        # First record lanes < 10 in s29, then lanes >= 20 in s30.
        # A separate VCC predicate is overwritten in between. Neither saved
        # mask, nor SCC, nor the inactive destination lanes may be affected.
        for active in (MASK,0xaaaaaaaa,0x80000001,0):
            code=words(0xBEFE03FF,active,0xBF008080,0x7D8C00C1,
                       *compare(193,29,256,138),*compare(198,30,256,148),
                       *compare(192,106,256,256),
                       0xBEFE03C1,*select(1,128,129,29),*select(2,128,130,30),
                       *select(3,128,131,106),0xBF850001,unary(1,3,192),
                       0xD5250000,257 | 258<<9,0xD5250000,256 | 259<<9,END)
            self.assertEqual(execute_wave32(code),tuple(
                int(bool(active&1<<i) and i<10)+2*int(bool(active&1<<i) and i>=20)
                for i in range(32)),active)

    def test_scalar_destination_does_not_change_vcc_or_exec(self):
        for active in (0x55555555,0x80000001,0):
            code=words(0x7D8C00C1, 0xBEFE03FF,active,
                       *compare(193,31,256,144),*select(0,128,255,106),123,
                       0xBEFE03C1,END)
            self.assertEqual(execute_wave32(code),tuple(
                123 if active&1<<i else i for i in range(32)))
            # Explicit VCC destination replaces every bit, clearing inactive
            # lanes before EXEC is restored. The saved SGPR does not change.
            code=words(0xBE9F03FF,MASK,0xBEFE03FF,active,
                       *compare(193,106,256,144),0xBEFE03C1,
                       *select(1,128,129,106),*select(2,128,130,31),
                       0xD5250000,257|258<<9,END)
            self.assertEqual(execute_wave32(code),tuple(
                2+int(i<16 and bool(active&1<<i)) for i in range(32)))

    def test_source_selectors_literal_sharing_and_aliases(self):
        a,b=0x12345678,0x80000001
        for dst in (0,1,31):
            prefix=(0xBE8003FF,b,0xBE9F03FF,a,0x7D8C00C1)
            for sa,sb,va,vb,suffix in (
                  (31,128,a,0,()),(255,31,b,a,(b,)),(31,255,a,b,(b,)),
                  (255,255,b,b,(b,)),(126,106,MASK,MASK,()),
                  (242,243,0x3f800000,0xbf800000,()),
                  (256,31,None,a,()),(31,256,a,None,())):
                op=196
                code=words(*prefix,*compare(op,dst,sa,sb),*suffix,*select(0,128,129,dst),END)
                self.assertEqual(execute_wave32(code),tuple(int(reference(op,
                    i if va is None else va,i if vb is None else vb)) for i in range(32)))
            # The compare's destination can alias a scalar input; all lanes
            # see the original uniform word before the mask is published.
            code=words(0xBE8003FF|dst<<16,16,*compare(193,dst,256,dst),
                       *select(0,128,129,dst),END)
            self.assertEqual(execute_wave32(code),(1,)*16+(0,)*16)

        for mask in (0,0xaaaaaaaa,0x80000001,MASK):
            for dest in (0,4,5,31):
                for exec_mask in (0,0x55555555,MASK):
                    data=data_for([(i+100,i+200,0) for i in range(32)])
                    code=words(*LOAD_TRIPLES,0xBE9F03FF,mask,0xBEFE03FF,exec_mask,
                               *select(dest,260,261,31),0xBEFE03C1,unary(1,0,256+dest),END)
                    old=lambda i: i if dest==0 else i+100 if dest==4 else i+200 if dest==5 else 0
                    self.assertEqual(execute_wave32(code,global_data=data),tuple(
                        (i+200 if mask&1<<i else i+100) if exec_mask&1<<i else old(i)
                        for i in range(32)))

    def test_mask_is_explicit_and_shared_literal_is_consumed_once(self):
        for mask in (0,1,0x80000000,MASK):
            for s in (0,31):
                for a,b,suffix,expected in ((128,255,(123,),lambda i:123 if mask&1<<i else 0),
                                         (255,255,(123,),lambda i:123),
                                         (s,128,(),lambda i:0 if mask&1<<i else mask),
                                         (256,128,(),lambda i:0 if mask&1<<i else i)):
                    code=words(0xBE8003FF|s<<16,mask,*select(0,a,b,s),*suffix,END)
                    self.assertEqual(execute_wave32(code),tuple(expected(i) for i in range(32)))
        # Explicit VCC selection with independently saved SGPR predicate.
        code=words(*compare(193,31,256,144),*compare(198,106,256,144),
                   *select(1,128,129,31),*select(2,128,130,106),
                   0xD5250000,257|258<<9,END)
        self.assertEqual(execute_wave32(code),(1,)*16+(2,)*16)

    def test_reserved_fields_and_scalar_budget_and_instruction_boundaries(self):
        for op in OPS:
            first,second=compare(op,0,256,257)
            for bit in range(8,16):
                with self.assertRaises(WaveProgramError):execute_wave32(words(first|1<<bit,second,END))
            for bit in range(18,32):
                with self.assertRaises(WaveProgramError):execute_wave32(words(first,second|1<<bit,END))
            for dst,a,b in ((32,256,257),(126,256,257),(127,256,257),(0,288,257),(0,256,249)):
                with self.assertRaises(WaveProgramError):execute_wave32(words(*compare(op,dst,a,b),END))
        first,second=select(0,256,257,31)
        for bit in range(8,16):
            with self.assertRaises(WaveProgramError):execute_wave32(words(first|1<<bit,second,END))
        for bit in range(27,32):
            with self.assertRaises(WaveProgramError):execute_wave32(words(first,second|1<<bit,END))
        for mask in (32,107,126,127,128,192,242,255,256,288):
            with self.assertRaises(WaveProgramError):execute_wave32(words(*select(0,256,257,mask),END))
        for a,b,m in ((1,2,3),(126,106,31),(255,106,31)):
            with self.assertRaisesRegex(WaveProgramError,"scalar sources"):
                execute_wave32(words(*select(0,a,b,m),123,END))
        for ins in (compare(193,0,255,255),select(0,255,255,31)):
            with self.assertRaisesRegex(WaveProgramError,"literal"):
                execute_wave32(words(*ins))
            for displacement in (1,2):
                with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                    execute_wave32(words(0xBF820000|displacement,*ins,123,END))
            self.assertEqual(execute_wave32(words(0xBF820003,*ins,123,END)),tuple(range(32)))


class MaskE64GuestTests(unittest.TestCase):
    def test_guest_two_predicate_masks_produce_three_color_bands(self):
        output,data_offset=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        shader=[*LOAD_TRIPLES,*compare(193,29,256,138),*compare(198,30,256,148),
                *select(3,255,255,29),0xff0000ff, # same shared literal
                *select(3,259,255,30),0xffff0000,
                *select(0,259,255,29),0xff00ff00,END]
        # Middle red, lower green, upper blue. Band masks survive a data
        # instruction reading one while the other is still live.
        commands=[CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,data_offset,512,
                  CMD_SET_TEXTURE,output,32,1,CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        expected=words(*([0xff00ff00]*10+[0xff0000ff]*10+[0xffff0000]*12))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                write_commands(cpu.memory,shader,TEXTURE_ADDRESS)
                cpu.memory.write(VRAM_BASE+data_offset,data_for([(0,0,0)]*32))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.memory.read(VRAM_BASE+output,128),expected)
                self.assertEqual(cpu.gpu.present()[:128],expected)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
