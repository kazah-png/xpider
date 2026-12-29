"""Public GFX10 24-bit products and compact signed-byte accumulator."""
import itertools
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END, MASK
from tests.test_rdna_ternary import LOAD_TRIPLES, data_for, ternary
from tests.test_rdna_round import vop2
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

FORMS = tuple((op,wide) for op in (9,10,11,12) for wide in (False,True))+((13,False),)


def encode(op,wide,dst,a,b):
    if wide:return ternary(op+256,dst,a,b+256,0)
    return (vop2(op,dst,a,b),)


def reference(op,a,b,old):
    av,bv=a.to_bytes(4,"little"),b.to_bytes(4,"little")
    if op==13:
        # Independently unpack each signed byte and sum the exact products.
        dot=sum(int.from_bytes(bytes([x]),"little",signed=True)*
                int.from_bytes(bytes([y]),"little",signed=True) for x,y in zip(av,bv))
        return (old+dot)%2**32
    x=int.from_bytes(av[:3],"little",signed=op in (9,10))
    y=int.from_bytes(bv[:3],"little",signed=op in (9,10))
    product=(x*y)%2**64
    return divmod(product,2**32)[int(op in (9,11))]


def program(op,wide):
    return words(*LOAD_TRIPLES,unary(1,0,262),
                 *encode(op,wide,0,260,5),END)


class Product24Tests(unittest.TestCase):
    def test_published_encodings_directed_and_seeded_words(self):
        # The eight products match LLVM 19.1.7 gfx10_asm_vop2.s.
        # DOT4C is VOP2-only, opcode 0x0d in VOP2Instructions.td.
        raw={9:("01050a12","050009d501050200"),
             10:("01050a14","05000ad501050200"),
             11:("01050a16","05000bd501050200"),
             12:("01050a18","05000cd501050200"),
             13:("01050a1a",)}
        edges=(0,1,0x7f,0x80,0xff,0x7fffff,0x800000,0x800001,0xfffffe,
               0xffffff,0x7fffffff,0x80000000,MASK)
        rng=random.Random(92187)
        triples=[(a,b,rng.choice(edges)) for a,b in itertools.product(edges,repeat=2)]
        triples += [(rng.getrandbits(32),rng.getrandbits(32),rng.getrandbits(32))
                    for _ in range(4096)]
        for op,wide in FORMS:
            self.assertEqual(words(*encode(op,wide,5,257,2)).hex(),raw[op][int(wide)])
            code=program(op,wide)
            for start in range(0,len(triples),32):
                inputs=triples[start:start+32]
                got=execute_wave32(code,global_data=data_for(inputs+[(0,0,0)]*(32-len(inputs))))
                self.assertEqual(got[:len(inputs)],tuple(reference(op,*t) for t in inputs),
                                 (op,wide,start))

    def test_every_low_half_pattern_dirty_upper_byte_and_dot_byte_pairs(self):
        # Cover each low 16-bit pattern with independently varying bits
        # 16..23 and dirty ignored bits 24..31, both signs and partners.
        cases=[((i*0x2135&0xffff)<<16|i, (0xffff-i)<<16|((i*40503+1337)&0xffff),
                (i*0x1234567)&MASK) for i in range(65536)]
        for op,wide in FORMS[:-1]:
            code=program(op,wide)
            for start in range(0,len(cases),32):
                inputs=cases[start:start+32]
                self.assertEqual(execute_wave32(code,global_data=data_for(inputs)),
                                 tuple(reference(op,*t) for t in inputs),(op,wide,start))
        # Every ordered signed byte pair, rotating which of the four
        # lanes contains it; other byte products and accumulator vary.
        cases=[]
        for a,b in itertools.product(range(256),repeat=2):
            lane=(a^b)%4
            aa=[1,128,255,127];bb=[-1&255,2,64,129]
            aa[lane]=a;bb[lane]=b
            cases.append((int.from_bytes(bytes(aa),"little"),int.from_bytes(bytes(bb),"little"),
                          (0x7fffffff+a*257-b)&MASK))
        code=program(13,False)
        for start in range(0,len(cases),32):
            inputs=cases[start:start+32]
            self.assertEqual(execute_wave32(code,global_data=data_for(inputs)),
                             tuple(reference(13,*t) for t in inputs))

    def test_alias_snapshots_and_exec_scc_vcc(self):
        triples=[(0x807f01ff+i,0xa0fe03ff-i,0x7ffffff0+i) for i in range(32)]
        data=data_for(triples)
        for op,wide in FORMS:
            # Write to either source, the original accumulator, or
            # zero-initialized highest ordinary VGPR.
            for dst in (4,5,6,31):
                code=words(*LOAD_TRIPLES,*encode(op,wide,dst,260,5),
                           unary(1,0,256+dst),END)
                want=tuple(reference(op,a,b,{4:a,5:b,6:c,31:0}[dst])
                           for a,b,c in triples)
                self.assertEqual(execute_wave32(code,global_data=data),want)
            for mask in (0xaaaaaaaa,0,0x80000001):
                code=words(*LOAD_TRIPLES,0x7d8c00c1,0xbf008080,
                           0xbefe03ff,mask,*encode(op,wide,0,260,5),
                           0xbefe03c1,0xbf850001,unary(1,0,128),0x02000080,END)
                want=tuple(reference(op,a,b,i) if mask&1<<i else i
                           for i,(a,b,c) in enumerate(triples))
                self.assertEqual(execute_wave32(code,global_data=data),want)

    def test_scalar_inline_literal_and_mask_sources(self):
        b=0x9abc8001
        prefix=(0xbe9f03ff,0xa0f10203,unary(1,2,255),b,0x7d8c00c1)
        for op,wide in FORMS:
            for selector,value,suffix in ((31,0xa0f10203,()),(255,0x8091fe80,(0x8091fe80,)),
                    (106,MASK,()),(126,MASK,()),
                    *((128+i,i,()) for i in range(65)),
                    *((193+i,(MASK-i),()) for i in range(16))):
                code=words(*prefix,*encode(op,wide,0,selector,2),*suffix,END)
                self.assertEqual(execute_wave32(code),tuple(reference(op,value,b,i) for i in range(32)),
                                 (op,wide,selector))
            if wide:
                # Two ordinary scalar slots and one shared raw literal
                # selector for both operands.
                for a,bsel,av,bv,suffix in ((31,31,0xa0f10203,0xa0f10203,()),
                        (31,255,0xa0f10203,b,(b,)),(255,255,b,b,(b,)),
                        (126,106,MASK,MASK,())):
                    code=words(*prefix,*ternary(op+256,0,a,bsel,0),*suffix,END)
                    self.assertEqual(execute_wave32(code),tuple(reference(op,av,bv,i) for i in range(32)))

    def test_reject_modifiers_float_inline_invalid_selectors_and_branch_targets(self):
        for op,wide in FORMS:
            for dst,a,b in ((32,256,1),(0,288,1),(0,256,32),(0,249,1),
                            (0,32,1),(0,240,1),(0,247,1)):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*encode(op,wide,dst,a,b),END))
            if wide:
                first,second=encode(op,wide,0,256,1)
                for bit in range(8,16):
                    with self.assertRaises(WaveProgramError):
                        execute_wave32(words(first|1<<bit,second,END))
                for bit in range(18,32):
                    with self.assertRaises(WaveProgramError):
                        execute_wave32(words(first,second|1<<bit,END))
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*ternary(op+256,0,256,240,0),END))
                with self.assertRaisesRegex(WaveProgramError,"operand word"):
                    execute_wave32(words(first))
                with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                    execute_wave32(words(0xbf820001,first,second,END))
            with self.assertRaisesRegex(WaveProgramError,"literal"):
                execute_wave32(words(*encode(op,wide,0,255,2)))
            code=encode(op,wide,0,255,2)
            with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                execute_wave32(words(0xbf820000+len(code),*code,123,END))
            self.assertEqual(execute_wave32(words(0xbf820001+len(code),*code,123,END)),
                             tuple(range(32)))
        # DOT4C is compact only, not a promoted VOP3A opcode.
        with self.assertRaises(WaveProgramError):
            execute_wave32(words(*ternary(269,0,256,257,0),END))


class Product24GuestTests(unittest.TestCase):
    def test_authored_texture_output_all_forms_and_engines(self):
        output,data_offset=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        triples=[(0x807f0100+i*0x11223,0xa0fe03ff-i*0x11201,0x100000+i*3)
                 for i in range(32)]
        for op,wide in FORMS:
            shader=[*LOAD_TRIPLES,unary(1,0,262),*encode(op,wide,0,260,5),
                    vop2(28,0,255,0),0xff000000,END]
            commands=[CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,
                      data_offset,512,CMD_SET_TEXTURE,output,32,1,
                      CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
            want=words(*(0xff000000|reference(op,*t) for t in triples))
            for backend in backends():
                cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,
                                  gpu=True,backend=backend)
                try:
                    write_commands(cpu.memory,shader,TEXTURE_ADDRESS)
                    cpu.memory.write(VRAM_BASE+data_offset,data_for(triples))
                    cpu.run(max_steps=100)
                    self.assertEqual(cpu.regs["rax"],1)
                    self.assertEqual(cpu.memory.read(VRAM_BASE+output,128),want)
                    self.assertEqual(cpu.gpu.present()[:128],want)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
