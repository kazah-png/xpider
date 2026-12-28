"""Public GFX10 integer packed CLAMP forms, independent widened reference."""
import itertools
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END, MASK
from tests.test_rdna_round import vop2
from tests.test_rdna_ternary import LOAD_TRIPLES, data_for
from tests.test_rdna_packed_half import instruction, run
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

OPS=(0,2,3,9,10,11)
SIGNED=(0,2,3)
TERNARY=(0,9)


def pack(a,b):
    return int.from_bytes((a%65536).to_bytes(2,"little")+
                          (b%65536).to_bytes(2,"little"),"little")


def reference(op,raw,low=0,high=7):
    results=[]
    for controls in (low,high):
        a,b,c=(int.from_bytes(word.to_bytes(4,"little")[2:4] if controls&(1<<i)
                             else word.to_bytes(4,"little")[0:2],"little",signed=op in SIGNED)
               for i,word in enumerate(raw))
        v=a*b+c if op in TERNARY else a+b if op in (2,10) else a-b
        bound=range(-32768,32768) if op in SIGNED else range(65536)
        results.append(bound.start if v<bound.start else bound.stop-1 if v>=bound.stop else v)
    return pack(*results)


class PackedClampTests(unittest.TestCase):
    def test_every_short_pattern_and_seeded_partner(self):
        for start in range(0,65536,32):
            batch=[(pack(i,i*109+0x8001),pack(i*25173+13849,i*71+17),
                    pack(i*13+0x4000,i*137+0x8000))
                   for i in range(start,start+32)]
            for op in OPS:
                self.assertEqual(run(op,batch,clamp=True),
                                 tuple(reference(op,raw) for raw in batch),(op,start))

    def test_wide_saturation_edges_and_mad_cancellation(self):
        edges=(-32768,-32767,-182,-181,-2,-1,0,1,2,181,182,32766,32767,32768,65534,65535)
        values=[(pack(a,c),pack(b,a),pack(c,b))
                for a,b,c in itertools.product(edges,repeat=3)]
        rng=random.Random(0x800031)
        values += [tuple(rng.getrandbits(32) for _ in range(3)) for _ in range(4096)]
        # Cancellation after an overflowing signed product must occur
        # before the one clamp, rather than wrapping/saturating the product.
        values += [(pack(200,-200),pack(200,200),pack(-10000,10000)),
                   (pack(-32768,-32768),pack(-1,1),pack(-1,-1)),
                   (pack(65535,65535),pack(65535,1),pack(65535,1))]
        for start in range(0,len(values),32):
            batch=values[start:start+32]
            for op in OPS:
                self.assertEqual(run(op,batch,clamp=True),
                                 tuple(reference(op,raw) for raw in batch),(op,start))
        self.assertEqual(run(0,[values[-3]],clamp=True),(pack(30000,-30000),))

    def test_all_live_half_selectors_and_lane_masks(self):
        rng=random.Random(0x800032)
        batch=[tuple(rng.getrandbits(32) for _ in range(3)) for _ in range(32)]
        for op in OPS:
            count=8 if op in TERNARY else 4
            for low,high in itertools.product(range(count),repeat=2):
                self.assertEqual(run(op,batch,clamp=True,low=low,high=high),
                                 tuple(reference(op,raw,low,high) for raw in batch))
            for dst,mask in itertools.product((0,4,5,6,31),(0,0xaaaaaaaa,0x80000001,MASK)):
                low,high=3,4 if op in TERNARY else 0
                actual=run(op,batch,dst,mask,clamp=True,low=low,high=high)
                want=tuple(reference(op,raw,low,high) if mask&(1<<i) else
                           raw[dst-4] if dst in (4,5,6) else raw[2]
                           for i,raw in enumerate(batch))
                self.assertEqual(actual,want,(op,dst,mask))

    def test_scalar_aliases_encodings_and_reserved_modifiers(self):
        a,b,c=0xfff87fff,0x80000002,0x0001ffff
        for op in OPS:
            code=words(0xbe9e03ff,a,0xbe9f03ff,b,unary(1,1,255),c,
                       *instruction(op,0,30,31,257,clamp=True),END)
            self.assertEqual(execute_wave32(code),(reference(op,(a,b,c)),)*32)
            first,second=instruction(op,5,257,258,3,clamp=True)
            self.assertEqual(words(first,second),bytes((5,0xc0,op,0xcc,1,5,14 if op in TERNARY else 2,0x18)))
            for f,s in ((first|0x100,second),(first,second|1<<29)):
                with self.assertRaisesRegex(WaveProgramError,"integer VOP3P negation"):
                    execute_wave32(words(f,s,END))
            for bad in (32,106,126,128,240,255,288):
                with self.assertRaisesRegex(WaveProgramError,"register source"):
                    execute_wave32(words(*instruction(op,0,bad,258,3,clamp=True),END))
        for op in set(range(19))-set(OPS):
            with self.assertRaisesRegex(WaveProgramError,"clamp"):
                execute_wave32(words(*instruction(op,clamp=True),END))
        for op in TERNARY:
            with self.assertRaisesRegex(WaveProgramError,"too many"):
                execute_wave32(words(*instruction(op,0,1,2,3,clamp=True),END))

    def test_clamp_does_not_change_unmodified_following_instruction(self):
        raw=(pack(32767,65535),pack(1,1),pack(0,0))
        data=data_for([raw]*32)
        for op in OPS:
            code=words(*LOAD_TRIPLES,*instruction(op,3,260,261,262,clamp=True),
                       *instruction(op,0,260,261,262),END)
            # The second opcode's ordinary modulo result is independent of
            # the preceding CLAMP bit. Compare an otherwise identical run.
            plain=words(*LOAD_TRIPLES,*instruction(op,0,260,261,262),END)
            self.assertEqual(execute_wave32(code,global_data=data),execute_wave32(plain,global_data=data))

    def test_authored_saturated_two_channel_gradient_all_backends(self):
        output,data_offset=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        shader=[*LOAD_TRIPLES,*instruction(10,3,260,261,262,clamp=True),
                vop2(22,4,144,3),vop2(27,3,255,3),0xff,
                vop2(27,4,255,4),0xff,vop2(26,4,136,4),vop2(28,0,259,4),
                vop2(28,0,255,0),0xff000000,END]
        values=[(pack(65520+i,65515+(31-i)),pack(8,7),0) for i in range(32)]
        results=[reference(10,raw) for raw in values]
        want=words(*(0xff000000|(value&0xff)|((value>>16)&0xff)<<8 for value in results))
        commands=[CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,data_offset,512,
                  CMD_SET_TEXTURE,output,32,1,CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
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
