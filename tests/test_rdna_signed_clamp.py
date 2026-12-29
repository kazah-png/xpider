"""Public GFX10 signed dword add/sub, with optional VOP3A saturation."""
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

SUB, ADD = 886, 895
FORMS = tuple(itertools.product((SUB, ADD), (False, True)))


def encode(op, dst, a, b, clamp):
    first, second = ternary(op, dst, a, b, 0)
    return first | (0x8000 if clamp else 0), second


def reference(op, a, b, clamp):
    # Independent byte-level signed decode followed by either checked
    # signed packing or explicit modulo packing of the exact result.
    x, y = struct.unpack("<ii", struct.pack("<II", a, b))
    value = x-y if op == SUB else x+y
    if clamp:
        try:
            raw = struct.pack("<i", value)
        except struct.error:
            raw = b"\x00\x00\x00\x80" if value < 0 else b"\xff\xff\xff\x7f"
        return struct.unpack("<I", raw)[0]
    return value % 4294967296


class SignedClampWaveTests(unittest.TestCase):
    def assert_pairs(self, form, pairs):
        op, clamp = form
        shader = words(*LOAD_TRIPLES, *encode(op, 0, 260, 261, clamp), END)
        for start in range(0, len(pairs), 32):
            batch = pairs[start:start+32]
            data = data_for([(a,b,0) for a,b in batch]+[(0,0,0)]*(32-len(batch)))
            self.assertEqual(execute_wave32(shader, global_data=data)[:len(batch)],
                             tuple(reference(op,a,b,clamp) for a,b in batch),
                             (op,clamp,start))

    def test_pinned_llvm_encodings_and_signed_boundaries(self):
        for op, raw, extended in ((SUB,"050076d701050200","058076d701ef0100"),
                                  (ADD,"05007fd701050200","05807fd701ef0100")):
            self.assertEqual(words(*encode(op,5,257,258,False)).hex(),raw)
            self.assertEqual(words(*encode(op,5,257,247,True)).hex(),extended)
        edges=(0,1,2,0xffff,0x10000,0x3fffffff,0x40000000,0x7ffffffd,
               0x7ffffffe,0x7fffffff,0x80000000,0x80000001,0x80000002,
               0xc0000000,0xffff0000,0xfffffffd,0xfffffffe,0xffffffff)
        for form in FORMS:
            self.assert_pairs(form,list(itertools.product(edges,repeat=2)))

    def test_seeded_full_dwords_and_exact_overflow_thresholds(self):
        rng=random.Random(0xD77F)
        pairs=[(rng.getrandbits(32),rng.getrandbits(32)) for _ in range(4096)]
        for op, clamp in FORMS:
            near=[]
            # Construct operands with exact mathematical results around
            # each signed endpoint, including cancellation and wrap cases.
            for _ in range(2048):
                x=rng.randrange(-(1<<31),1<<31)
                limit=(1<<31)-1 if x>=0 else -(1<<31)
                want=limit+rng.randrange(-4,5)
                y=x-want if op==SUB else want-x
                if -(1<<31)<=y<(1<<31):
                    near.append((x&MASK,y&MASK))
            self.assert_pairs((op,clamp),pairs+near)

    def test_aliases_and_exec_masks_preserve_scc_vcc(self):
        pairs=[(0x7ffffff0+i,0x80000010+i) for i in range(32)]
        data=data_for([(a,b,0) for a,b in pairs])
        for op,clamp in FORMS:
            want=tuple(reference(op,a,b,clamp) for a,b in pairs)
            for dst in (4,5,31):
                shader=words(*LOAD_TRIPLES,*encode(op,dst,260,261,clamp),
                             unary(1,0,256+dst),END)
                self.assertEqual(execute_wave32(shader,global_data=data),want)
            for mask in (0,0xaaaaaaaa,0x80000001,MASK):
                shader=words(*LOAD_TRIPLES,0x7d8c00c1,0xbf008080,
                             0xbefe03ff,mask,*encode(op,0,260,261,clamp),
                             0xbefe03c1,0xbf850001,unary(1,0,128),0x02000080,END)
                self.assertEqual(execute_wave32(shader,global_data=data),
                                 tuple(v if mask&1<<i else i for i,v in enumerate(want)))

    def test_independent_scalar_sources_literals_and_inline_words(self):
        a,b=0x80000000,0x7fffffff
        prefix=(0xbe9f03ff,a,0xbe9e03ff,b,0x7d8c00c1)
        for op,clamp in FORMS:
            for selectors,values,suffix in (
                ((31,30),(a,b),()),((30,31),(b,a),()),
                ((255,31),(b,a),(b,)),((31,255),(a,b),(b,)),
                ((255,255),(a,a),(a,)),((126,106),(MASK,MASK),()),
                ((208,256),(0xfffffff0,None),()),((256,192),(None,64),()),
                ((247,31),(0xc0800000,a),()),((31,240),(a,0x3f000000),())):
                shader=words(*prefix,*encode(op,0,*selectors,clamp),*suffix,END)
                want=tuple(reference(op,*(i if v is None else v for v in values),clamp)
                           for i in range(32))
                self.assertEqual(execute_wave32(shader),want)

    def test_only_clamp_is_permitted_and_boundaries_remain_checked(self):
        for op,clamp in FORMS:
            first,second=encode(op,0,256,257,clamp)
            for bit in range(8,15):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first|1<<bit,second,END))
            for bit in range(18,32):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first,second|1<<bit,END))
            for dst,a,b in ((32,256,257),(0,288,257),(0,256,32),(0,249,257)):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*encode(op,dst,a,b,clamp),END))
            with self.assertRaisesRegex(WaveProgramError,"operand word"):
                execute_wave32(words(first))
            with self.assertRaisesRegex(WaveProgramError,"literal"):
                execute_wave32(words(*encode(op,0,256,255,clamp)))
            with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                execute_wave32(words(0xbf820001,first,second,END))
            with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                execute_wave32(words(0xbf820002,*encode(op,0,255,255,clamp),123,END))
            self.assertEqual(execute_wave32(words(0xbf820003,*encode(op,0,255,255,clamp),123,END)),
                             tuple(range(32)))


class SignedClampGuestTests(unittest.TestCase):
    def test_authored_rgba_witnesses_both_saturation_ends_and_wrap(self):
        output,data_offset=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        for op,clamp in FORMS:
            shader=[*LOAD_TRIPLES,*encode(op,0,260,261,clamp),END]
            # Odd lanes cross the positive signed limit; even lanes cross
            # the negative limit. Different offsets exercise interior too.
            triples=[]
            for i in range(32):
                x=0x7ffffff0 if i%2 else 0x80000010
                y=(i*3-32) if i%2 else (32-i*3)
                if op==SUB:y=-y
                triples.append((x,y&MASK,0))
            want=[reference(op,a,b,clamp) for a,b,_ in triples]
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
