"""Public GFX10 VOP3P register-only half arithmetic and independent modifiers."""
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END, MASK
from tests.test_rdna_round import vop2
from tests.test_rdna_ternary import LOAD_TRIPLES, data_for
from tests.test_rdna_fp16_arithmetic import oracle, ADD, MUL, half_bits
from tests.test_rdna_fp16_fma import reference as fused
from tests.test_rdna_fp16 import convert, WIDEN
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

PK_FMA,PK_ADD,PK_MUL=14,15,16
OPS=(PK_FMA,PK_ADD,PK_MUL)


def instruction(op,dst=0,a=260,b=261,c=262,*,low=0,high=7,neglo=0,neghi=0,clamp=False):
    # LLVM VOP3Pe_gfx10: bits 59/60/14 select high sources 0/1/2.
    if op not in (0,9,PK_FMA):
        c=0
        high|=4  # assembler's canonical unused high src2 selector
    first=0xcc000000 | op<<16 | dst | low<<11 | (high&4)<<12 | neghi<<8 | int(clamp)<<15
    second=a | b<<9 | c<<18 | (high&3)<<27 | neglo<<29
    return first,second


def expected(op,raw,low=0,high=7,neglo=0,neghi=0):
    n=3 if op==PK_FMA else 2
    data=[value.to_bytes(4,"little") for value in raw[:n]]
    outputs=[]
    for selectors,neg in ((low,neglo),(high,neghi)):
        values=[]
        for i,value in enumerate(data):
            field=int.from_bytes(value[2:] if selectors&(1<<i) else value[:2],"little")
            values.append(field^(0x8000 if neg&(1<<i) else 0))
        outputs.append(fused(*values) if op==PK_FMA else
                       oracle(ADD if op==PK_ADD else MUL,*values))
    return outputs[0] | outputs[1]<<16


def run(op,batch,dst=0,mask=MASK,**controls):
    code=[*LOAD_TRIPLES]
    if dst not in (4,5,6):
        code.append(unary(1,dst,262))
    code.extend((0x7d8c00c1,0xbf008080,0xbefe03ff,mask))
    code.extend(instruction(op,dst,**controls))
    code.extend((0xbefe03c1,0xbf850001,unary(1,dst,128),
                 vop2(1,dst,128,dst)))
    if dst:
        code.append(unary(1,0,256+dst))
    code.append(END)
    data=data_for(list(batch)+[(0,0,0)]*(32-len(batch)))
    return execute_wave32(words(*code),global_data=data)[:len(batch)]


class PackedHalfTests(unittest.TestCase):
    def test_all_half_patterns_in_both_word_halves(self):
        for start in range(0,65536,32):
            batch=[(i|((i*109+0x8001)&0xffff)<<16,
                    ((i*25173+13849)&0xffff)|((i*71+17)&0xffff)<<16,
                    ((i*13+0x3c00)&0xffff)|((i*137+0x4000)&0xffff)<<16)
                   for i in range(start,start+32)]
            for op in OPS:
                self.assertEqual(run(op,batch),tuple(expected(op,v) for v in batch),
                                 (op,start))

    def test_exhaustive_half_routing_and_negation_controls(self):
        rng=random.Random(0xface1430)
        batch=[tuple(rng.getrandbits(32) for _ in range(3)) for _ in range(32)]
        for op in OPS:
            count=8 if op==PK_FMA else 4
            for low in range(count):
                for high in range(count):
                    for neglo in range(count):
                        for neghi in range(count):
                            ctrl=dict(low=low,high=high,neglo=neglo,neghi=neghi)
                            self.assertEqual(run(op,batch,**ctrl),
                                             tuple(expected(op,v,**ctrl) for v in batch),
                                             (op,low,high,neglo,neghi))

    def test_aliases_masks_routing_and_condition_state(self):
        rng=random.Random(0x1430)
        batch=[tuple(rng.getrandbits(32) for _ in range(3)) for _ in range(32)]
        for op in OPS:
            for dst in (0,4,5,6,31):
                for mask in (0,0xaaaaaaaa,0x80000001,MASK):
                    for ctrl in (dict(low=0,high=3,neglo=0,neghi=0),
                                 dict(low=3,high=0,neglo=2,neghi=1)):
                        want=tuple(expected(op,t,**ctrl) if mask&(1<<lane) else
                                   t[dst-4] if dst in (4,5,6) else t[2]
                                   for lane,t in enumerate(batch))
                        self.assertEqual(run(op,batch,dst,mask,**ctrl),want)
        # Exact fusion and overflow cancellation in distinct halves.
        triple=(0x7bff3c01,0x40003c01,0xfbffbc02)
        self.assertEqual(run(PK_FMA,[triple]*32),(0x7bff0010,)*32)

    def test_scalar_sources_snapshot_both_halves(self):
        raw=(0x42003c00,0x4000bc00,0x3800c000)
        for op in OPS:
            n=3 if op==PK_FMA else 2
            for side in range(n):
                selectors=[257,258,259];selectors[side]=31
                ctrl=dict(low=3,high=1,neglo=1,neghi=2)
                code=words(0xbe9f03ff,raw[side],unary(1,1,255),raw[0],
                           unary(1,2,255),raw[1],unary(1,3,255),raw[2],
                           *instruction(op,0,*selectors,**ctrl),END)
                self.assertEqual(execute_wave32(code),(expected(op,raw,**ctrl),)*32)
        # Two independent ordinary SGPR words; repeated scalar reads share slots.
        for selectors,values in (((30,31,257),raw),((30,30,31),(raw[0],raw[0],raw[1]))):
            code=words(0xbe9e03ff,raw[0],0xbe9f03ff,raw[1],unary(1,1,255),raw[2],
                       *instruction(PK_FMA,0,*selectors),END)
            self.assertEqual(execute_wave32(code),(expected(PK_FMA,values),)*32)

    def test_encoding_fields_and_explicit_rejections(self):
        self.assertEqual(words(*instruction(PK_ADD,5,257,258)),
                         bytes.fromhex("05 40 0f cc 01 05 02 18"))
        self.assertEqual(words(*instruction(PK_MUL,5,257,258)),
                         bytes.fromhex("05 40 10 cc 01 05 02 18"))
        self.assertEqual(words(*instruction(PK_FMA,5,257,258,3)),
                         bytes.fromhex("05 40 0e cc 01 05 0e 18"))
        # GFX10 TableGen uses the same VOP3Pe field definition as GFX11;
        # src2's high selector is bit 14, not bit 59.
        self.assertEqual(words(*instruction(PK_FMA,8,256,0,257,low=4,high=4)),
                         bytes.fromhex("08 60 0e cc 00 01 04 04"))
        for op in OPS:
            first,second=instruction(op)
            with self.assertRaisesRegex(WaveProgramError,"clamp"):
                execute_wave32(words(first|0x8000,second,END))
            with self.assertRaisesRegex(WaveProgramError,"missing VOP3P"):
                execute_wave32(words(first))
            with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                execute_wave32(words(0xbf820001,first,second,END))
            for bad in (32,106,126,128,240,255,288):
                for side in range(3 if op==PK_FMA else 2):
                    selectors=[257,258,259];selectors[side]=bad
                    with self.assertRaisesRegex(WaveProgramError,"register source"):
                        execute_wave32(words(*instruction(op,0,*selectors),END))
            if op!=PK_FMA:
                for a,b in ((first|0x2000,second),(first|0x400,second),
                            (first,second|1<<18),(first,second|1<<31)):
                    with self.assertRaisesRegex(WaveProgramError,"unused"):
                        execute_wave32(words(a,b,END))
        with self.assertRaisesRegex(WaveProgramError,"too many"):
            execute_wave32(words(*instruction(PK_FMA,0,1,2,3),END))
        for first in (0xcc130000,0xcc900000,0xcc0f0020):
            with self.assertRaises(WaveProgramError):execute_wave32(words(first,0,END))

    def test_authored_two_channel_packed_gradient_all_backends(self):
        output,data_offset=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        shader=[*LOAD_TRIPLES,*instruction(PK_FMA,3,260,261,262),
                vop2(22,4,144,3),*convert(WIDEN,3,259,True),
                *convert(WIDEN,4,260,True),unary(7,3,259),unary(7,4,260),
                vop2(26,4,136,4),vop2(28,0,259,4),
                vop2(28,0,255,0),0xff000000,END]
        values=[(half_bits(i)|half_bits(31-i)<<16,
                 half_bits(2)|half_bits(3)<<16,
                 half_bits(1)|half_bits(5)<<16) for i in range(32)]
        commands=[CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,data_offset,512,
                  CMD_SET_TEXTURE,output,32,1,CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        want=words(*(0xff000000 | (i*2+1) | ((31-i)*3+5)<<8 for i in range(32)))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                write_commands(cpu.memory,shader,TEXTURE_ADDRESS)
                cpu.memory.write(VRAM_BASE+data_offset,data_for(values))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.memory.read(VRAM_BASE+output,128),want)
                self.assertEqual(cpu.gpu.present()[:128],want)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
