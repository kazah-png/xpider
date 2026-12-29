"""GFX10 signed and unsigned 16-bit relational predicates."""
import itertools
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END, MASK
from tests.test_rdna_ternary import LOAD_TRIPLES, data_for
from tests.test_rdna_mask_e64 import compare, select
from tests.test_rdna_fp16_compare import instruction, run, FORMS
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError, _compare

OPS = (*range(137, 143), *range(169, 175))
EDGES = (0, 1, 2, 0x7ffe, 0x7fff, 0x8000, 0x8001, 0xfffe, 0xffff,
         0xa5a50000, 0xffff7fff, 0x12348000, 0x1234ffff)


def ref_all(a,b):
    def relations(fmt):
        x,y=(struct.unpack(fmt,struct.pack("<H",v&0xffff))[0] for v in (a,b))
        return x<y,x==y,x<=y,x>y,x!=y,x>=y
    return relations("<h")+relations("<H")


class ShortCompareTests(unittest.TestCase):
    def test_every_short_pattern_and_equal_inputs(self):
        rng=random.Random(137169)
        for a in range(65536):
            aa=a|rng.getrandbits(16)<<16
            bb=((a*25173+13849)&0xffff)|rng.getrandbits(16)<<16
            self.assertEqual(tuple(_compare(op,aa,bb) for op in OPS),ref_all(aa,bb))
            dirty_equal=a|rng.getrandbits(16)<<16
            self.assertEqual(tuple(_compare(op,aa,dirty_equal) for op in OPS),
                             ref_all(aa,dirty_equal))

    def test_all_encodings_and_active_masks(self):
        rng=random.Random(137170)
        pairs=list(itertools.product(EDGES,repeat=2))
        pairs += [(rng.getrandbits(32),rng.getrandbits(32)) for _ in range(4096)]
        for start in range(0,len(pairs),32):
            batch=pairs[start:start+32]
            refs=[ref_all(*p) for p in batch]
            active=(MASK,0xaaaaaaaa,0x80000001,0)[(start//32)%4]
            for i,op in enumerate(OPS):
                expected=tuple(int(ref[i] and active&(1<<j)!=0) for j,ref in enumerate(refs))
                for wide,cmpx in FORMS:
                    self.assertEqual(run(op,batch,wide,cmpx,active),expected,(op,wide,cmpx,start))
                self.assertEqual(run(op,batch,True,False,active,dst=106),expected)

    def test_integer_inline_and_raw_shared_literals(self):
        for i,op in enumerate(OPS):
            for selector in (*range(128,193),*range(193,209)):
                raw=(selector-128 if selector<=192 else 192-selector)&MASK
                rhs=(0xabcdef00|((selector*127)&0xff))
                for wide,cmpx in FORMS:
                    for side in range(2 if wide else 1):
                        a,b=(selector,257) if not side else (257,selector)
                        prefix=(unary(1,1,255),rhs,unary(1,0,128))
                        suffix=(unary(1,0,129),0xbefe03c1,END) if cmpx else (
                                *select(0,128,129,31 if wide else 106),END)
                        code=words(*prefix,*instruction(op,wide,cmpx,a,b),*suffix)
                        expected=ref_all(raw,rhs)[i] if not side else ref_all(rhs,raw)[i]
                        self.assertEqual(execute_wave32(code),(int(expected),)*32)
            for raw in EDGES:
                for cmpx in (False,True):
                    suffix=(unary(1,0,129),0xbefe03c1,END) if cmpx else (*select(0,128,129,31),END)
                    code=words(unary(1,0,128),*instruction(op,True,cmpx,255,255),
                               raw,*suffix)
                    self.assertEqual(execute_wave32(code),(int(ref_all(raw,raw)[i]),)*32)

    def test_scalar_alias_vcc_scc_and_exec(self):
        # The aliased scalar comparison destination reads the old
        # low half for all lanes. Other masks survive both CMPX encodings.
        for op in (137,169):
            i=OPS.index(op)
            pairs=[((0xbeef0000|((j-16)&0xffff)),(0xcafe0000|j)) for j in range(32)]
            data=data_for([(a,b,0) for a,b in pairs])
            for active in (MASK,0x55555555,0x80000001,0):
                prefix=(*LOAD_TRIPLES,0xbe9f03ff,0xfedc0010,0x7d8c00c1,0xbf008080,
                        unary(1,0,128),0xbefe03ff,active)
                for wide in (False,True):
                    code=words(*prefix,*compare(op,31,260,31),
                               *instruction(op,wide,True),
                               unary(1,0,129),0xbefe03c1,
                               *select(1,128,130,31),*select(2,128,132,106),
                               0xd5250000,256|257<<9,0xd5250000,256|258<<9,
                               0xbf850001,unary(1,0,128),END)
                    expected=tuple(4+int(ref_all(a,b)[i] and bool(active&1<<j))
                                   +2*int(ref_all(a,16)[i] and bool(active&1<<j))
                                   for j,(a,b) in enumerate(pairs))
                    self.assertEqual(execute_wave32(code,global_data=data),expected)

    def test_public_encodings_and_reserved_fields(self):
        # LLVM 19.1.7 GFX10 W32: v1,v2, VCC_LO or s10, CMPX EXEC_LO.
        low=(0x12,0x14,0x16,0x18,0x1a,0x1c,0x52,0x54,0x56,0x58,0x5a,0x5c)
        wideops=(0x89,0x8a,0x8b,0x8c,0x8d,0x8e,0xa9,0xaa,0xab,0xac,0xad,0xae)
        for i,op in enumerate(OPS):
            for wide,cmpx in FORMS:
                actual=words(*instruction(op,wide,cmpx,257,258,10))
                expected=(bytes((0x7e if cmpx else 10,0,wideops[i]+16*cmpx,0xd4,1,5,2,0))
                          if wide else bytes((1,5,low[i]+32*cmpx,0x7d)))
                self.assertEqual(actual,expected)
                for selector in range(240,248):
                    for a,b in ((selector,257),(257,selector)) if wide else ((selector,257),):
                        with self.assertRaises(WaveProgramError):
                            execute_wave32(words(*instruction(op,wide,cmpx,a,b),END))
            for cmpx in (False,True):
                first,second=instruction(op,True,cmpx)
                for bit in range(8,16):
                    with self.assertRaises(WaveProgramError):
                        execute_wave32(words(first|1<<bit,second,END))
                for bit in range(18,32):
                    with self.assertRaises(WaveProgramError):
                        execute_wave32(words(first,second|1<<bit,END))
                for dest in ((0,31,106,127) if cmpx else (32,126,127)):
                    with self.assertRaises(WaveProgramError):
                        execute_wave32(words((first&~255)|dest,second,END))
                for a,b in ((288,257),(256,249),(32,257)):
                    with self.assertRaises(WaveProgramError):
                        execute_wave32(words(*instruction(op,True,cmpx,a,b),END))
                with self.assertRaisesRegex(WaveProgramError,"literal"):
                    execute_wave32(words(*instruction(op,True,cmpx,255,257)))
                with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                    execute_wave32(words(0xbf820002,*instruction(op,True,cmpx,255,257),0,END))

    def test_authored_signed_and_unsigned_short_texture_all_backends(self):
        output,data_offset=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        shader=[*LOAD_TRIPLES,*compare(137,29,260,128),*compare(171,30,260,138),
                *select(3,255,255,29),0xff0000ff,
                *select(3,259,255,30),0xffff0000,
                *select(0,259,255,29),0xff00ff00,END]
        values=[0xffff]*10+[0]*10+[11]*12
        triples=[(v|0xdead0000,0,0) for v in values]
        # Signed negatives green; unsigned <=10 red; remaining blue.
        commands=[CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,data_offset,512,
                  CMD_SET_TEXTURE,output,32,1,CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        expected=words(*([0xff00ff00]*10+[0xffff0000]*10+[0xff0000ff]*12))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                write_commands(cpu.memory,shader,TEXTURE_ADDRESS)
                cpu.memory.write(VRAM_BASE+data_offset,data_for(triples))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.memory.read(VRAM_BASE+output,128),expected)
                self.assertEqual(cpu.gpu.present()[:128],expected)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
