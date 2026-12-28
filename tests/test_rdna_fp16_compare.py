"""GFX10 FP16 compare and compare-exec: split opcodes and typed values."""
import itertools
import math
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END, MASK
from tests.test_rdna_ternary import LOAD_TRIPLES, data_for
from tests.test_rdna_mask_e64 import compare, select
from tests.test_rdna_fp16_arithmetic import half_bits, half_value
from tests.test_rdna_fp16_extrema import EDGES
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError, _compare

OPS = (*range(200, 208), *range(232, 240))
FORMS = ((False, False), (True, False), (False, True), (True, True))


def ref_all(a,b):
    x,y=half_value(a&0xffff),half_value(b&0xffff)
    ordered=not (math.isnan(x) or math.isnan(y))
    return (False,x<y,x==y,x<=y,x>y,ordered and x!=y,x>=y,ordered,
            not ordered,not x>=y,not (ordered and x!=y),not x>y,
            not x<=y,not x==y,not x<y,True)


def instruction(op, wide, cmpx, a=260, b=261, dst=31):
    opcode=op+16*cmpx
    if wide:
        return compare(opcode,126 if cmpx else dst,a,b)
    return (0x7c000000 | opcode<<17 | a | (b-256)<<9,)


def run(op,pairs,wide,cmpx,active=MASK,dst=31):
    # Load before narrowing EXEC, so inactive source lanes still contain
    # their distinct input values; never let a predicate reactivate them.
    prefix=(*LOAD_TRIPLES,unary(1,0,128),0xbefe03ff,active)
    middle=instruction(op,wide,cmpx,dst=dst)
    if cmpx:
        suffix=(unary(1,0,129),0xbefe03c1,END)
    else:
        suffix=(0xbefe03c1,*select(0,128,129,dst if wide else 106),END)
    data=data_for([(a,b,0) for a,b in pairs]+[(0,0,0)]*(32-len(pairs)))
    return execute_wave32(words(*prefix,*middle,*suffix),global_data=data)[:len(pairs)]


class HalfCompareTests(unittest.TestCase):
    def test_every_half_pattern_with_permuted_partners(self):
        rng=random.Random(0xc9)
        for a in range(65536):
            aa=a|rng.getrandbits(16)<<16
            bb=((a*25173+13849)&0xffff)|rng.getrandbits(16)<<16
            expected=ref_all(aa,bb)
            self.assertEqual(tuple(_compare(op,aa,bb) for op in OPS),expected,(a,bb))
            # Every encoding also meets itself, including NaNs and signed zero.
            self.assertEqual(tuple(_compare(op,aa,aa) for op in OPS),ref_all(aa,aa))

    def test_all_decoded_predicates_and_masks(self):
        rng=random.Random(0xd9)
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

    def test_typed_float_constants_and_literal_inputs(self):
        for op in OPS:
            idx=OPS.index(op)
            for selector,num in enumerate((0.5,-0.5,1.0,-1.0,2.0,-2.0,4.0,-4.0),240):
                raw=half_bits(num)
                for wide,cmpx in FORMS:
                    for side in range(2 if wide else 1):
                        a,b=(selector,257) if not side else (257,selector)
                        for rhs in (raw,0x7e01,0x8000,0xbc00):
                            prefix=(unary(1,1,255),0xdead0000|rhs,unary(1,0,128))
                            suffix=(unary(1,0,129),0xbefe03c1,END) if cmpx else (
                                *select(0,128,129,31 if wide else 106),END)
                            code=words(*prefix,*instruction(op,wide,cmpx,a,b),*suffix)
                            expected=ref_all(raw,rhs)[idx] if not side else ref_all(rhs,raw)[idx]
                            self.assertEqual(execute_wave32(code),(int(expected),)*32)
            # Both wide source fields can alias one literal, consumed once.
            for cmpx in (False,True):
                suffix=(unary(1,0,129),0xbefe03c1,END) if cmpx else (*select(0,128,129,31),END)
                code=words(unary(1,0,128),*instruction(op,True,cmpx,255,255),
                           0xdeadfc01,*suffix)
                self.assertEqual(execute_wave32(code),(int(ref_all(0xfc01,0xfc01)[idx]),)*32)

    def test_saved_scalar_masks_vcc_exec_and_scc(self):
        pairs=[(half_bits(i-16)|0xabcd0000,half_bits(1)|0xdcba0000) for i in range(32)]
        data=data_for([(a,b,0) for a,b in pairs])
        for active in (MASK,0x55555555,0x80000001,0):
            # Comparing against s31 while publishing to s31 reads the
            # original half word for every lane. VCC and SCC stay live.
            prefix=(*LOAD_TRIPLES,0xbe9f03ff,0xfedc3c00,0x7d8c00c1,0xbf008080,
                    unary(1,0,128),0xbefe03ff,active)
            for wide in (False,True):
                code=words(*prefix,*compare(201,31,260,31),
                           *instruction(201,wide,True),
                           unary(1,0,129),0xbefe03c1,
                           *select(1,128,130,31),*select(2,128,132,106),
                           0xd5250000,256|257<<9,0xd5250000,256|258<<9,
                           0xbf850001,unary(1,0,128),END)
                expected=tuple(4+3*int(i<17 and bool(active&1<<i)) for i in range(32))
                self.assertEqual(execute_wave32(code,global_data=data),expected)
            # TRUE can only intersect the current EXEC, FALSE clears it.
            for wide in (False,True):
                code=words(*LOAD_TRIPLES,unary(1,0,128),0xbefe03ff,active,
                           *instruction(239,wide,True),unary(1,0,129),
                           *instruction(200,wide,True),unary(1,0,130),
                           0xbefe03c1,END)
                self.assertEqual(execute_wave32(code,global_data=data),
                                 tuple(int(bool(active&1<<i)) for i in range(32)))

    def test_public_encodings_and_rejected_fields(self):
        # Reference words checked against LLVM's gfx10 VOPC, VOPC e64
        # and VOPCX fixtures, using v1/v2 and s10/vcc_lo/EXEC.
        low=(0x90,0x92,0x94,0x96,0x98,0x9a,0x9c,0x9e,
             0xd0,0xd2,0xd4,0xd6,0xd8,0xda,0xdc,0xde)
        wideops=(0xc8,0xc9,0xca,0xcb,0xcc,0xcd,0xce,0xcf,
                 0xe8,0xe9,0xea,0xeb,0xec,0xed,0xee,0xef)
        for i,op in enumerate(OPS):
            for wide,cmpx in FORMS:
                actual=words(*instruction(op,wide,cmpx,257,258,10))
                expected=(bytes((0x7e if cmpx else 10,0,wideops[i]+16*cmpx,0xd4,1,5,2,0))
                          if wide else bytes((1,5,low[i]+32*cmpx,0x7d)))
                self.assertEqual(actual,expected)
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

    def test_authored_half_threshold_texture_across_backends(self):
        output,data_offset=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        shader=[*LOAD_TRIPLES,*compare(201,29,260,243),*compare(206,30,260,242),
                *select(3,255,255,29),0xff0000ff,
                *select(3,259,255,30),0xffff0000,
                *select(0,259,255,29),0xff00ff00,END]
        values=[-2.0]*10+[0.0]*10+[2.0]*12
        triples=[(half_bits(v)|0xdead0000,0,0) for v in values]
        commands=[CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,data_offset,512,
                  CMD_SET_TEXTURE,output,32,1,CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        expected=words(*([0xff00ff00]*10+[0xff0000ff]*10+[0xffff0000]*12))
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
