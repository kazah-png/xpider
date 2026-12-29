"""Public unmodified GFX10 dword-to-short and raw FP16 packing."""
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

U16,I16,HALF = 874,875,785
OPS = U16,I16,HALF


def encode(op,dst,a,b):
    return ternary(op,dst,a,b,0)


def reference(op,a,b):
    if op == HALF:
        return int.from_bytes(a.to_bytes(4,"little")[:2]+b.to_bytes(4,"little")[:2],"little")
    clamped = bytearray()
    for raw in (a,b):
        value = int.from_bytes(raw.to_bytes(4,"little"),"little",signed=op==I16)
        lo,hi = (-32768,32767) if op==I16 else (0,65535)
        value = lo if value<lo else hi if value>hi else value
        clamped += value.to_bytes(2,"little",signed=op==I16)
    return int.from_bytes(clamped,"little")


class NarrowPackWaveTests(unittest.TestCase):
    def assert_groups(self,op,pairs):
        code=words(*LOAD_TRIPLES,*encode(op,0,260,261),END)
        for start in range(0,len(pairs),32):
            batch=pairs[start:start+32]
            data=data_for([(a,b,0) for a,b in batch]+[(0,0,0)]*(32-len(batch)))
            self.assertEqual(execute_wave32(code,global_data=data)[:len(batch)],
                             tuple(reference(op,a,b) for a,b in batch),(op,start))

    def test_published_encodings_and_all_integer_boundaries(self):
        for op,raw in ((U16,"05006ad701050200"),(I16,"05006bd701050200"),
                       (HALF,"050011d701050200")):
            self.assertEqual(words(*encode(op,5,257,258)).hex(),raw)
        edges=(0,1,0x7ffe,0x7fff,0x8000,0x8001,0xfffe,0xffff,0x10000,0x10001,
               0x7fffffff,0x80000000,0x80000001,0xffff7ffe,0xffff7fff,0xffff8000,
               0xffff8001,0xfffffffe,0xffffffff)
        rng=random.Random(0xB067)
        pairs=list(itertools.product(edges,repeat=2))
        pairs += [(rng.getrandbits(32),rng.getrandbits(32)) for _ in range(4096)]
        for op in OPS:
            self.assert_groups(op,pairs)

    def test_all_representable_short_patterns_and_dirty_raw_half_words(self):
        # The multiplier is odd, so each low/high operand traverses every
        # 16-bit value. Signed inputs are separately sign extended.
        values=[(i,(i*40503+1337)%65536) for i in range(65536)]
        self.assert_groups(U16,values)
        self.assert_groups(I16,[(a if a<32768 else a|0xffff0000,
                                 b if b<32768 else b|0xffff0000) for a,b in values])
        self.assert_groups(HALF,[(a|((b^0xA55A)<<16),b|((a^0x5AA5)<<16)) for a,b in values])

    def test_destination_alias_and_masks_keep_other_lanes_and_flags(self):
        pairs=[(0x7ff0+i,0xffff8000+i) for i in range(32)]
        data=data_for([(a,b,0) for a,b in pairs])
        for op in OPS:
            want=tuple(reference(op,a,b) for a,b in pairs)
            for dst in (4,5,31):
                code=words(*LOAD_TRIPLES,*encode(op,dst,260,261),unary(1,0,256+dst),END)
                self.assertEqual(execute_wave32(code,global_data=data),want)
            for mask in (0,0xaaaaaaaa,0x80000001):
                code=words(*LOAD_TRIPLES,0x7d8c00c1,0xbf008080,
                           0xbefe03ff,mask,*encode(op,0,260,261),
                           0xbefe03c1,0xbf850001,unary(1,0,128),0x02000080,END)
                self.assertEqual(execute_wave32(code,global_data=data),
                                 tuple(v if mask&1<<i else i for i,v in enumerate(want)))

    def test_scalar_literals_typed_inline_and_raw_nan_payloads(self):
        a,b=0x9abc8001,0x1234ffff
        prefix=(0xbe9f03ff,a,0xbe9e03ff,b,0x7d8c00c1)
        for op in OPS:
            for selectors,values,suffix in (
                ((31,30),(a,b),()),((255,31),(b,a),(b,)),
                ((255,255),(0x7e01fc01,0x7e01fc01),(0x7e01fc01,)),
                ((126,106),(MASK,MASK),()),((256,31),(None,a),()),
                ((192,256),(64,None),())):
                code=words(*prefix,*encode(op,0,*selectors),*suffix,END)
                self.assertEqual(execute_wave32(code),tuple(reference(op,*(i if v is None else v
                                  for v in values)) for i in range(32)))
        for selector,value in enumerate((0.5,-0.5,1.0,-1.0,2.0,-2.0,4.0,-4.0),240):
            half=int.from_bytes(struct.pack("<e",value),"little")
            full=int.from_bytes(struct.pack("<f",value),"little")
            for op in OPS:
                typed=half if op==HALF else full
                for sources,expected in (((selector,31),(typed,a)),((31,selector),(a,typed))):
                    code=words(*prefix,*encode(op,0,*sources),END)
                    self.assertEqual(execute_wave32(code),(reference(op,*expected),)*32)

    def test_reserved_modifiers_sources_and_instruction_boundaries(self):
        for op in OPS:
            first,second=encode(op,0,256,257)
            for bit in range(8,16):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first|1<<bit,second,END))
            for bit in range(18,32):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first,second|1<<bit,END))
            for args in ((32,256,257),(0,288,257),(0,256,32),(0,249,257)):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*encode(op,*args),END))
            with self.assertRaisesRegex(WaveProgramError,"operand word"):
                execute_wave32(words(first))
            with self.assertRaisesRegex(WaveProgramError,"literal"):
                execute_wave32(words(*encode(op,0,256,255)))
            with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                execute_wave32(words(0xbf820001,first,second,END))
            with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                execute_wave32(words(0xbf820002,*encode(op,0,255,255),123,END))
            self.assertEqual(execute_wave32(words(0xbf820003,*encode(op,0,255,255),123,END)),
                             tuple(range(32)))


class NarrowPackGuestTests(unittest.TestCase):
    def test_authored_saturated_and_raw_rgba_textures(self):
        output,data_offset=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        for op in OPS:
            shader=[*LOAD_TRIPLES,*encode(op,0,260,261),END]
            # Both source values are full dwords; low two bytes are
            # distinct red/green and high two are blue/alpha.
            triples=[(0x0100+i*0x203,0xffff0000+0x8000+i*0x207,0) for i in range(32)]
            if op==I16:
                triples=[(0xffff8100+i*0x203,0x7fff-i*0x103,0) for i in range(32)]
            want=[reference(op,a,b) for a,b,_ in triples]
            self.assertEqual(len(set(want)),32)
            commands=[CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,
                      data_offset,512,CMD_SET_TEXTURE,output,32,1,
                      CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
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
