"""Full-dword products and mixed unmodified GFX10 integer VALU encodings."""
import itertools
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END, MASK
from tests.test_rdna_ternary import LOAD_TRIPLES, data_for, ternary
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

BINARY = (361,362,364)
THREE = (838,839,877,879,881,882,883,885)
OPS = BINARY+THREE


def encode(op,dst,a,b,c=0):
    return ternary(op,dst,a,b,0 if op in BINARY else c)


def reference(op,a,b,c):
    if op in BINARY:
        if op==364:
            def signed(raw): return int.from_bytes(raw.to_bytes(4,"little"),"little",signed=True)
            a,b=signed(a),signed(b)
        product=(a*b)%(1<<64)
        return divmod(product,1<<32)[int(op==361)]
    if op in (838,839):
        result=a*2**(b%32)+c if op==838 else (a+b)*2**(c%32)
    elif op==877:
        result=sum((a,b,c))
    elif op in (879,881,882):
        # Independent per-bit reconstruction of logical combinations.
        aa,bb,cc=[f"{v:032b}" for v in (a,b,c)]
        if op==879:
            aa=(aa+"0"*(b%32))[-32:]
            result=int("".join(str(int(x=="1" or z=="1")) for x,z in zip(aa,cc)),2)
        elif op==881:
            result=int("".join(str(int((x==y=="1") or z=="1")) for x,y,z in zip(aa,bb,cc)),2)
        else:
            result=int("".join(str(int("1" in bits)) for bits in zip(aa,bb,cc)),2)
    else:
        def small(raw):return int.from_bytes(raw.to_bytes(4,"little")[:2],"little",signed=op==885)
        result=small(a)*small(b)+c
    return result%2**32


class IntegerMixWaveTests(unittest.TestCase):
    def test_published_gfx10_encodings_and_seeded_groups(self):
        # LLVM 19.1.7 gfx10_asm_vop3.s: v5, v1, v2[, v3].
        raw_first={361:"050069d5",362:"05006ad5",364:"05006cd5",
                   838:"050046d7",839:"050047d7",877:"05006dd7",
                   879:"05006fd7",881:"050071d7",882:"050072d7",
                   883:"050073d7",885:"050075d7"}
        edges=(0,1,31,32,0xffff,0x8000,0x7fff,0x80000000,0x7fffffff,MASK)
        rng=random.Random(0x563350)
        triples=list(itertools.product(edges,repeat=3))
        triples += [(rng.getrandbits(32),rng.getrandbits(32),rng.getrandbits(32))
                    for _ in range(4096)]
        triples += [(0x89abcdef,0x87654300|i,0xabcd0000|j)
                    for i in range(32) for j in range(32)]
        for op in OPS:
            raw=words(*encode(op,5,257,258,259))
            self.assertEqual(raw.hex(),raw_first[op]+("01050200" if op in BINARY else "01050e04"))
            code=words(*LOAD_TRIPLES,*encode(op,0,260,261,262),END)
            for start in range(0,len(triples),32):
                inputs=triples[start:start+32]
                got=execute_wave32(code,global_data=data_for(inputs+[(0,0,0)]*(32-len(inputs))))
                self.assertEqual(got[:len(inputs)],tuple(reference(op,*t) for t in inputs),(op,start))

    def test_all_low_half_patterns_with_dirty_high_bits(self):
        # Exhaustive low-half patterns in each source (odd multiplier
        # permutes the partner), dirty upper halfwords independently.
        cases=[((i*0x2135&0xffff)<<16|i, (0xffff-i)<<16|((i*40503+1337)&0xffff),
                (i*0x1234567)&MASK) for i in range(65536)]
        for op in (883,885):
            code=words(*LOAD_TRIPLES,*encode(op,0,260,261,262),END)
            for start in range(0,len(cases),32):
                inputs=cases[start:start+32]
                self.assertEqual(execute_wave32(code,global_data=data_for(inputs)),
                                 tuple(reference(op,*t) for t in inputs),(op,start))

    def test_destination_aliases_and_masks_preserve_scc_vcc(self):
        triples=[(0x805fe123+i,0xa06db32f-i,i+13) for i in range(32)]
        data=data_for(triples)
        for op in OPS:
            want=tuple(reference(op,*t) for t in triples)
            for dst in ((4,5,31) if op in BINARY else (4,5,6,31)):
                code=words(*LOAD_TRIPLES,*encode(op,dst,260,261,262),unary(1,0,256+dst),END)
                self.assertEqual(execute_wave32(code,global_data=data),want)
            for mask in (0xaaaaaaaa,0,0x80000001):
                code=words(*LOAD_TRIPLES,0x7d8c00c1,0xbf008080,
                           0xbefe03ff,mask,*encode(op,0,260,261,262),
                           0xbefe03c1,0xbf850001,unary(1,0,128),0x02000080,END)
                self.assertEqual(execute_wave32(code,global_data=data),
                                 tuple(v if mask&1<<i else i for i,v in enumerate(want)),(op,mask))

    def test_scalar_inline_and_shared_literal_sources(self):
        a,b=0x9abc8001,0x1234ffff
        prefix=(0xbe9f03ff,a,0xbe9e03ff,b,0x7d8c00c1)
        for op in OPS:
            for selectors,values,suffix in (
                ((31,30,128),(a,b,0),()),
                ((255,31,255),(b,a,b),(b,)),
                ((31,255,242),(a,b,0x3f800000),(b,)),
                ((126,106,128),(MASK,MASK,0),()),
                ((256,31,208),(None,a,0xfffffff0),()),
                ((192,256,31),(64,None,a),())):
                code=words(*prefix,*encode(op,0,*selectors),*suffix,END)
                self.assertEqual(execute_wave32(code),tuple(reference(op,*(i if v is None else v
                                  for v in values)) for i in range(32)),(op,selectors))

    def test_modifiers_unused_fields_and_operand_boundaries(self):
        for op in OPS:
            first,second=encode(op,0,256,257,258)
            for bit in range(8,16):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first|1<<bit,second,END))
            for bit in range(18 if op in BINARY else 27,32):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first,second|1<<bit,END))
            for args in ((32,256,257,258),(0,288,257,258),(0,256,32,258),(0,256,249,258)):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*encode(op,*args),END))
            if op in THREE:
                for args in ((0,1,2,3),(0,256,257,288)):
                    with self.assertRaises(WaveProgramError):
                        execute_wave32(words(*encode(op,*args),END))
            with self.assertRaisesRegex(WaveProgramError,"operand word"):
                execute_wave32(words(first))
            with self.assertRaisesRegex(WaveProgramError,"literal"):
                execute_wave32(words(*encode(op,0,256,255,258)))
            with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                execute_wave32(words(0xbf820001,first,second,END))
            with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                execute_wave32(words(0xbf820002,*encode(op,0,255,255,255),123,END))
            self.assertEqual(execute_wave32(words(0xbf820003,*encode(op,0,255,255,255),123,END)),
                             tuple(range(32)))


class IntegerMixGuestTests(unittest.TestCase):
    def test_authored_full_product_and_mixed_gradient(self):
        output,data_offset=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        shader=[*LOAD_TRIPLES,*encode(362,3,260,261),
                *encode(883,4,260,261,262),
                *encode(881,3,259,255,128),0xff,
                *encode(881,4,260,255,128),0xff,
                *encode(879,0,259,136,260),
                *encode(882,0,256,128,255),0xff000000,END]
        # Compose the high product's low byte as green and the halfword
        # MAD's low byte as red, independent of signedness or alpha.
        triples=[(0x20304000+i*0x10203,0x90008003+i*0x10001,7) for i in range(32)]
        commands=[CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,
                  data_offset,512,CMD_SET_TEXTURE,output,32,1,
                  CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        want=[0xff000000 | ((reference(362,a,b,c)&255)<<8) | (reference(883,a,b,c)&255)
              for a,b,c in triples]
        self.assertEqual(len(set(want)),32)
        for backend in backends():
            cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,gpu=True,backend=backend)
            try:
                write_commands(cpu.memory,shader,TEXTURE_ADDRESS)
                cpu.memory.write(VRAM_BASE+data_offset,data_for(triples))
                cpu.run(max_steps=100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.memory.read(VRAM_BASE+output,128),words(*want))
                self.assertEqual(cpu.gpu.present()[:128],words(*want))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
