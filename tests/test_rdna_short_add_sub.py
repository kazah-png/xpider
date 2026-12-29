"""Public GFX10 unsigned short addition/subtraction, OP_SEL and CLAMP."""
import itertools
import random
import struct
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

ADD, SUB = 771, 772
CONTROLS = (0,1,2,3,8,9,10,11)
FORMS = tuple(itertools.product((ADD,SUB),(False,True)))


def encode(op,dst,a,b,selection=0,clamp=False):
    first,second=ternary(op,dst,a,b,0)
    return first | (selection<<11) | (0x8000 if clamp else 0), second


def reference(op,a,b,old,selection,clamp):
    # Independent byte-slicing oracle. Interpret selected source halves
    # without using the emulator's masks or shifts; overwrite only one
    # destination half, with saturation before modulo reduction.
    a_halves=struct.unpack("<2H",struct.pack("<I",a))
    b_halves=struct.unpack("<2H",struct.pack("<I",b))
    dest=list(struct.unpack("<2H",struct.pack("<I",old)))
    x,y=a_halves[selection%2],b_halves[selection//2%2]
    result=x+y if op==ADD else x-y
    if clamp:
        try:
            raw=struct.pack("<H",result)
        except struct.error:
            raw=b"\0\0" if result<0 else b"\xff\xff"
        dest[selection//8]=struct.unpack("<H",raw)[0]
    else:
        dest[selection//8]=result%65536
    return struct.unpack("<I",struct.pack("<2H",*dest))[0]


class ShortAddSubTests(unittest.TestCase):
    def assert_triples(self,op,clamp,selection,triples,dst=6):
        shader=words(*LOAD_TRIPLES,*encode(op,dst,260,261,selection,clamp),
                     unary(1,0,256+dst),END)
        for start in range(0,len(triples),32):
            batch=triples[start:start+32]
            data=data_for(batch+[(0,0,0)]*(32-len(batch)))
            want=tuple(reference(op,a,b,(a,b,old)[dst-4],selection,clamp)
                       for a,b,old in batch)
            self.assertEqual(execute_wave32(shader,global_data=data)[:len(batch)],want,
                             (op,clamp,selection,start,dst))

    def test_pinned_encodings_and_every_halfword_pattern(self):
        for op,opcode in ((ADD,"03"),(SUB,"04")):
            for sel,mod in ((0,"00"),(1,"08"),(2,"10"),(8,"40"),(11,"58")):
                self.assertEqual(words(*encode(op,5,257,258,sel)).hex(),
                                 "05"+mod+opcode+"d701050200")
            self.assertEqual(words(*encode(op,5,257,247,0,True)).hex(),
                             "0580"+opcode+"d701ef0100")
        triples=[(0xface0000|i,0xbeef0000|((i*40503+7919)%65536),
                  0x1234abcd) for i in range(65536)]
        for op, clamp in FORMS:
            self.assert_triples(op,clamp,0,triples)

    def test_all_selection_controls_and_exact_saturation_boundaries(self):
        rng=random.Random(0xD70304)
        edges=(0,1,2,0x7ffe,0x7fff,0x8000,0x8001,0xfffd,0xfffe,0xffff)
        directed=[(a|(b<<16),b|(a<<16),0x6a2f9ed1) for a,b in itertools.product(edges,repeat=2)]
        seeded=[tuple(rng.getrandbits(32) for _ in range(3)) for _ in range(4096)]
        for op,clamp in FORMS:
            for sel in CONTROLS:
                self.assert_triples(op,clamp,sel,directed+seeded)

    def test_destination_source_aliases_and_masked_retirement_preserve_scc_vcc(self):
        triples=[(0xfffe0000|i,0x00018000|i,0x5a5a1234^i) for i in range(32)]
        data=data_for(triples)
        for op,clamp in FORMS:
            for sel in CONTROLS:
                for dst in (4,5,6):
                    self.assert_triples(op,clamp,sel,triples,dst)
                for mask in (0,0xaaaaaaaa,0x80000001,MASK):
                    # Restore EXEC after writing v6, then read the result.
                    # Branch on earlier true SCC and use unchanged all-ones
                    # VCC as a final witness; neither flag is an output.
                    shader=words(*LOAD_TRIPLES,0x7d8c00c1,0xbf008080,
                                 0xbefe03ff,mask,*encode(op,6,260,261,sel,clamp),
                                 0xbefe03c1,unary(1,0,262),
                                 0xbf850001,unary(1,0,128),0x02000080,END)
                    self.assertEqual(execute_wave32(shader,global_data=data),
                                     tuple(reference(op,a,b,old,sel,clamp) if mask&1<<i else old
                                           for i,(a,b,old) in enumerate(triples)))

    def test_register_sources_typed_inline_and_shared_low_literal(self):
        a,b,old=0x9abc1234,0x8002ffff,0xabcd5678
        prefix=(0xbe9f03ff,a,0xbe9e03ff,b,unary(1,6,255),old,0x7d8c00c1)
        for op,clamp in FORMS:
            for sel in CONTROLS:
                shader=words(*prefix,*encode(op,6,31,30,sel,clamp),unary(1,0,262),END)
                self.assertEqual(execute_wave32(shader),(reference(op,a,b,old,sel,clamp),)*32)
            for sel in (0,8):
                for selectors,values,suffix in (
                    ((31,255),(a,b),(b,)),((255,31),(b,a),(b,)),
                    ((255,255),(a,a),(a,)),((126,106),(MASK,MASK),()),
                    ((208,31),(0xfffffff0,a),()),((31,192),(a,64),()),
                    ((247,31),(0xc400,a),()),((31,240),(a,0x3800),())):
                    shader=words(*prefix,*encode(op,6,*selectors,sel,clamp),
                                 *suffix,unary(1,0,262),END)
                    self.assertEqual(execute_wave32(shader),
                                     (reference(op,*values,old,sel,clamp),)*32)

    def test_invalid_modifiers_sources_and_instruction_boundaries(self):
        for op,clamp in FORMS:
            first,second=encode(op,0,256,257,11,clamp)
            for bit in (8,9,10,13):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first|1<<bit,second,END))
            for bit in range(18,32):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first,second|1<<bit,END))
            for dst,a,b in ((32,256,257),(0,288,257),(0,256,32),(0,249,257),
                            (0,255,257),(0,256,255),(0,126,257),(0,256,106),
                            (0,240,257),(0,256,192)):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*encode(op,dst,a,b,11,clamp),END))
            with self.assertRaisesRegex(WaveProgramError,"operand word"):
                execute_wave32(words(first))
            with self.assertRaisesRegex(WaveProgramError,"literal"):
                execute_wave32(words(*encode(op,0,256,255,0,clamp)))
            with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                execute_wave32(words(0xbf820001,first,second,END))
            with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                execute_wave32(words(0xbf820002,*encode(op,0,255,255,0,clamp),123,END))
            self.assertEqual(execute_wave32(words(0xbf820003,*encode(op,0,255,255,0,clamp),123,END)),
                             tuple(range(32)))

    def test_authored_rgba_witnesses_both_halves_and_clamp(self):
        output,data_offset=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        triples=[(0xfff00000|(i*2000),0x000a0000|((i*1700+0x2000)&0xffff),0x5a5a0000|i) for i in range(32)]
        for op,clamp in FORMS:
            for sel in (0,11):
                shader=[*LOAD_TRIPLES,*encode(op,6,260,261,sel,clamp),unary(1,0,262),END]
                want=[reference(op,a,b,old,sel,clamp) for a,b,old in triples]
                self.assertGreater(len(set(want)),2)
                commands=[CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,
                          data_offset,512,CMD_SET_TEXTURE,output,32,1,
                          CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
                for backend in backends():
                    cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,
                                      gpu=True,backend=backend)
                    try:
                        write_commands(cpu.memory,shader,TEXTURE_ADDRESS)
                        cpu.memory.write(VRAM_BASE+data_offset,data_for(triples))
                        cpu.run(max_steps=100)
                        self.assertEqual(cpu.regs["rax"],1)
                        self.assertEqual(cpu.memory.read(VRAM_BASE+output,128),words(*want))
                        self.assertEqual(cpu.gpu.present()[:128],words(*want))
                    finally:
                        if cpu.native_runner is not None:cpu.native_runner.close()
