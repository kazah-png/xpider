"""Public GFX10 short integer multiply-add, OP_SEL and CLAMP."""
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

OPS=(832,862)
OLD=0xbeef1234


def encode(op,dst,a,b,c,sel=0,clamp=False):
    first,second=ternary(op,dst,a,b,c)
    return first|(sel<<11)|(int(clamp)<<15),second


def reference(op,a,b,c,old,sel,clamp=False):
    fmt="<h" if op==862 else "<H"
    chosen=[]
    for i,word in enumerate((a,b,c)):
        raw=struct.pack("<I",word)
        half=(sel//(2**i))%2
        chosen.append(struct.unpack(fmt,raw[2*half:2*half+2])[0])
    x,y,z=chosen
    value=x*y+z
    if clamp:
        limits=(-32768,32767) if op==862 else (0,65535)
        value=limits[0] if value<limits[0] else limits[1] if value>limits[1] else value
    out=list(struct.unpack("<2H",struct.pack("<I",old)))
    out[sel//8]=value%65536
    return struct.unpack("<I",struct.pack("<2H",*out))[0]


class ShortMadTests(unittest.TestCase):
    def compare(self,op,sel,triples,dst=7,clamp=False):
        shader=words(*LOAD_TRIPLES,unary(1,7,255),OLD,*encode(op,dst,260,261,262,sel,clamp),
                     unary(1,0,256+dst),END)
        for start in range(0,len(triples),32):
            batch=triples[start:start+32]
            data=data_for(batch+[(0,0,0)]*(32-len(batch)))
            want=tuple(reference(op,a,b,c,(a,b,c,OLD)[dst-4],sel,clamp) for a,b,c in batch)
            self.assertEqual(execute_wave32(shader,global_data=data)[:len(batch)],want,
                             (op,sel,start,dst))

    def test_pinned_llvm_encodings_and_all_halfword_patterns(self):
        for op,opcode in zip(OPS,("40","5e")):
            for sel,mod in ((0,"00"),(8,"40"),(15,"78")):
                self.assertEqual(words(*encode(op,5,257,258,259,sel)).hex(),
                                 "05"+mod+opcode+"d701050e04")
            self.assertEqual(words(*encode(op,5,257,258,259,0,True)).hex(),
                             "0580"+opcode+"d701050e04")
            self.assertEqual(words(*encode(op,5,128,258,259)).hex(),
                             "0500"+opcode+"d780040e04")
        triples=[(0xface0000|i,0xbeef0000|((i*40503+7919)%65536),
                  0x32100000|((i*257+123)%65536)) for i in range(65536)]
        for op in OPS:
            for clamp in (False,True):self.compare(op,0,triples,clamp=clamp)

    def test_all_selection_controls_and_signed_unsigned_saturation_boundaries(self):
        r=random.Random(0xD75259)
        edges=(0,1,2,0x7ffe,0x7fff,0x8000,0x8001,0xfffd,0xfffe,0xffff)
        directed=[(a|(b<<16),b|(c<<16),c|(a<<16))
                  for a,b,c in itertools.product(edges,repeat=3)]
        seeded=[tuple(r.getrandbits(32) for _ in range(3)) for _ in range(4096)]
        for op in OPS:
            for sel in range(16):
                for clamp in (False,True):self.compare(op,sel,directed+seeded,clamp=clamp)

    def test_all_aliases_sparse_exec_and_scc_vcc_preserved(self):
        triples=[(0xfffe0000|i,0x00018000|i,0x5a5a1234^i) for i in range(32)]
        data=data_for(triples)
        for op in OPS:
            for sel in range(16):
                for clamp in (False,True):
                    for dst in (4,5,6,7):self.compare(op,sel,triples,dst,clamp)
                for mask in (0,0xaaaaaaaa,0x80000001,MASK):
                    shader=words(*LOAD_TRIPLES,unary(1,7,255),OLD,0x7d8c00c1,0xbf008080,
                                 0xbefe03ff,mask,*encode(op,7,260,261,262,sel,True),
                                 0xbefe03c1,unary(1,0,263),0xbf850001,
                                 unary(1,0,128),0x02000080,END)
                    self.assertEqual(execute_wave32(shader,global_data=data),
                                     tuple(reference(op,a,b,c,OLD,sel,True) if mask&1<<i else OLD
                                           for i,(a,b,c) in enumerate(triples)))

    def test_integer_inline_registers_and_low_literal(self):
        a,b=0x9abc1234,0x8002ffff
        prefix=(0xbe9f03ff,a,0xbe9e03ff,b,unary(1,7,255),OLD,0x7d8c00c1)
        for op in OPS:
            for sel in range(16):
                shader=words(*prefix,*encode(op,7,31,30,256,sel),unary(1,0,263),END)
                self.assertEqual(execute_wave32(shader),tuple(reference(op,a,b,i,OLD,sel)
                                                             for i in range(32)))
            for sel in (0,8):
                for selectors,values,suffix in (
                  ((31,255,256),(a,b,None),(b,)),((255,31,255),(b,a,b),(b,)),
                  ((255,255,255),(a,a,a),(a,)),((126,106,256),(MASK,MASK,None),()),
                  ((208,31,192),(0xfffffff0,a,64),()),((128,31,193),(0,a,0xffffffff),())):
                    shader=words(*prefix,*encode(op,7,*selectors,sel),*suffix,unary(1,0,263),END)
                    self.assertEqual(execute_wave32(shader),
                                     tuple(reference(op,*(i if v is None else v for v in values),OLD,sel)
                                           for i in range(32)))

    def test_invalid_modifiers_sources_and_instruction_boundaries(self):
        for op in OPS:
            first,second=encode(op,0,256,257,258,15)
            for bit in (8,9,10):
                with self.assertRaises(WaveProgramError):execute_wave32(words(first|1<<bit,second,END))
            for bit in range(27,32):
                with self.assertRaises(WaveProgramError):execute_wave32(words(first,second|1<<bit,END))
            for dst,a,b,c in ((32,256,257,258),(0,288,257,258),(0,256,32,258),
                              (0,249,257,258),(0,255,257,258),(0,256,255,258),
                              (0,256,257,255),(0,126,257,258),(0,256,106,258),
                              (0,256,257,240),(0,256,192,258),(0,1,2,3)):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*encode(op,dst,a,b,c,15),END))
            for selector in (240,241,247):
                with self.assertRaisesRegex(WaveProgramError,"float inline"):
                    execute_wave32(words(*encode(op,0,selector,257,258),END))
            with self.assertRaisesRegex(WaveProgramError,"operand word"):execute_wave32(words(first))
            with self.assertRaisesRegex(WaveProgramError,"literal"):
                execute_wave32(words(*encode(op,0,256,257,255)))
            with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                execute_wave32(words(0xbf820001,first,second,END))
            with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                execute_wave32(words(0xbf820002,*encode(op,0,255,255,255),123,END))
            self.assertEqual(execute_wave32(words(0xbf820003,*encode(op,0,255,255,255),123,END)),
                             tuple(range(32)))

    def test_authored_rgba_witnesses_both_halves(self):
        output,data_offset=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        # High halves use a bounded, nonzero-alpha product; the low
        # halves include negative numbers and produce distinct pixels.
        triples=[((16+i)<<16|(0xff00+i), (64<<16)|(i+1),
                  (0x1000<<16)|(0x4000+i)) for i in range(32)]
        for op in OPS:
            for sel in (0,15):
                shader=[*LOAD_TRIPLES,unary(1,7,255),OLD,*encode(op,7,260,261,262,sel),unary(1,0,263),END]
                want=[reference(op,a,b,c,OLD,sel) for a,b,c in triples]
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
