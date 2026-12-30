"""Public gfx1030 packed integer dot products with explicit dword addends."""
import itertools
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END, MASK
from tests.test_rdna_round import vop2
from tests.test_rdna_ternary import LOAD_TRIPLES, data_for
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

OPS = (20, 21, 22, 23, 24, 25)


def instruction(op, dst=0, a=260, b=261, c=262, *, clamp=False):
    # Canonical VOP3P all-subword encoding from LLVM gfx1011_dlops.s,
    # whose RUN lines also check gfx1030. CLAMP is bit 15.
    return (0xcc004000 | op << 16 | dst | int(clamp) << 15,
            a | b << 9 | c << 18 | 3 << 27)


def reference(op, a, b, c, clamp):
    signed = op % 2 == 0
    def unpack(value):
        data = value.to_bytes(4, "little")
        if op in (20,21):
            return struct.unpack("<2h" if signed else "<2H", data)
        if op in (22,23):
            return struct.unpack("<4b" if signed else "<4B", data)
        # Parse hex digits from high to low in both words. Their order
        # does not affect a sum of matched pairs; signed nibbles are
        # parsed by their sign digit rather than production bit shifts.
        digits = [int(x, 16) for x in f"{value:08x}"]
        return [x if not signed or x < 8 else x-16 for x in digits]
    value = int.from_bytes(c.to_bytes(4,"little"),"little",signed=signed)
    value += sum(x*y for x,y in zip(unpack(a),unpack(b)))
    if clamp:
        limits = range(-2**31,2**31) if signed else range(2**32)
        if value < limits.start: value = limits.start
        if value >= limits.stop: value = limits.stop-1
    return value % 2**32


def run(op,batch,dst=0,mask=MASK,*,clamp=False):
    code = [*LOAD_TRIPLES]
    if dst not in (4,5,6):
        code.append(unary(1,dst,262))
    # Seed SCC and VCC, then install EXEC. The post-operation branch and
    # CNDMASK detect unexpected changes to either condition state.
    code.extend((0x7d8c00c1,0xbf008080,0xbefe03ff,mask))
    code.extend(instruction(op,dst,clamp=clamp))
    code.extend((0xbefe03c1,0xbf850001,unary(1,dst,128),
                 vop2(1,dst,128,dst)))
    if dst:
        code.append(unary(1,0,256+dst))
    code.append(END)
    data = data_for(list(batch)+[(0,0,0)]*(32-len(batch)))
    return execute_wave32(words(*code),global_data=data)[:len(batch)]


class PackedIntegerDotTests(unittest.TestCase):
    def compare(self, operations, triples):
        for op,clamp in itertools.product(operations,(False,True)):
            code=words(*LOAD_TRIPLES,*instruction(op,clamp=clamp),END)
            for start in range(0,len(triples),32):
                inputs=triples[start:start+32]
                actual=execute_wave32(code,global_data=data_for(inputs+[(0,0,0)]*(32-len(inputs))))
                self.assertEqual(actual[:len(inputs)],
                                 tuple(reference(op,*t,clamp) for t in inputs),(op,clamp,start))

    def test_published_encodings_seeded_and_widened_boundaries(self):
        # The six byte strings are independently listed in the pinned
        # LLVM 19.1.7 GFX10 MC test for v0, v1, v2, v3.
        raw=("004014cc01050e1c","004015cc01050e1c","004016cc01050e1c",
             "004017cc01050e1c","004018cc01050e1c","004019cc01050e1c")
        for op,expected in zip(OPS,raw):
            self.assertEqual(words(*instruction(op,0,257,258,259)).hex(),expected)
            self.assertEqual(words(*instruction(op,0,257,258,259,clamp=True)).hex(),
                             expected[:2]+"c0"+expected[4:])
        edges=(0,1,7,8,15,0x7f,0x80,0xff,0x7fff,0x8000,0xffff,
               0x7fff7fff,0x80008000,0xffffffff,0x7fffffff,0x80000000,
               0x80007fff,0x7fff8000,0x80808080,0x7f7f7f7f,0x88888888,0x77777777)
        rng=random.Random(92191)
        triples=[(a,b,rng.choice(edges)) for a,b in itertools.product(edges,repeat=2)]
        triples += [(rng.getrandbits(32),rng.getrandbits(32),rng.getrandbits(32))
                    for _ in range(4096)]
        self.compare(OPS,triples)
        # Signed short product sum can exceed INT_MAX before the
        # accumulator cancels it. Clamp only the complete exact sum.
        values=[(0x80008000,0x80008000,0xffffffff),
                (0x80008000,0x7fff7fff,0x80000000),
                (0x80008000,0x80008000,0x80000000),
                (0xffffffff,0xffffffff,0xffffffff)]
        self.compare(OPS,values)
        self.assertEqual(run(20,values[:3],clamp=True),(0x7fffffff,0x80000000,0))
        self.assertEqual(run(21,values[-1:],clamp=True),(MASK,))

    def test_every_short_pattern_and_all_ordered_byte_and_nibble_pairs(self):
        short=[(((i*25173+13849)&0xffff)<<16|i, ((65535-i)<<16)|((i*71+17)&0xffff),
                (i*0x1234567)&MASK) for i in range(65536)]
        self.compare((20,21),short)
        byte=[]
        for a,b in itertools.product(range(256),repeat=2):
            lane=(a^b)%4
            aa=[1,128,255,127];bb=[255,2,64,129]
            aa[lane]=a;bb[lane]=b
            byte.append((int.from_bytes(bytes(aa),"little"),int.from_bytes(bytes(bb),"little"),
                         (0x7fffffff+a*257-b)&MASK))
        self.compare((22,23),byte)
        nibble=[]
        for a,b,lane in itertools.product(range(16),range(16),range(8)):
            aa=list("1870f39b");bb=list("f2081ea7")
            aa[lane]=f"{a:x}";bb[lane]=f"{b:x}"
            nibble.append((int("".join(aa),16),int("".join(bb),16),(0x80000000+a*17-b)&MASK))
        self.compare((24,25),nibble)

    def test_alias_snapshots_active_lanes_and_condition_state(self):
        rng=random.Random(92192)
        triples=[tuple(rng.getrandbits(32) for _ in range(3)) for _ in range(32)]
        for op,clamp,dst,mask in itertools.product(OPS,(False,True),(0,4,5,6,31),
                                                  (0,0xaaaaaaaa,0x80000001,MASK)):
            want=tuple(reference(op,*raw,clamp) if mask&(1<<i) else
                       raw[dst-4] if dst in (4,5,6) else raw[2]
                       for i,raw in enumerate(triples))
            self.assertEqual(run(op,triples,dst,mask,clamp=clamp),want,(op,clamp,dst,mask))

    def test_ordinary_scalar_sources_and_shared_scalar_slots(self):
        raw=(0x8091fe80,0xffff0002,0x80000001)
        prefix=(0xbe9e03ff,raw[0],0xbe9f03ff,raw[1],unary(1,1,255),raw[2])
        for op,clamp in itertools.product(OPS,(False,True)):
            values={30:raw[0],31:raw[1],257:raw[2]}
            for selectors in itertools.product(values,repeat=3):
                actual=execute_wave32(words(*prefix,*instruction(op,0,*selectors,clamp=clamp),END))
                want=reference(op,*(values[sel] for sel in selectors),clamp)
                self.assertEqual(actual,(want,)*32,(op,clamp,selectors))

    def test_explicit_rejections_and_instruction_boundaries(self):
        for op in OPS:
            first,second=instruction(op)
            for bit in range(8,15):
                with self.assertRaisesRegex(WaveProgramError,"dot modifier"):
                    execute_wave32(words(first^1<<bit,second,END))
            for bit in range(27,32):
                with self.assertRaisesRegex(WaveProgramError,"dot modifier"):
                    execute_wave32(words(first,second^1<<bit,END))
            for bad,side in itertools.product((32,106,126,128,192,240,255,288),range(3)):
                selectors=[257,258,259];selectors[side]=bad
                with self.assertRaisesRegex(WaveProgramError,"register source"):
                    execute_wave32(words(*instruction(op,0,*selectors),END))
            with self.assertRaisesRegex(WaveProgramError,"destination"):
                execute_wave32(words(*instruction(op,32),END))
            with self.assertRaisesRegex(WaveProgramError,"too many"):
                execute_wave32(words(*instruction(op,0,1,2,3),END))
            with self.assertRaisesRegex(WaveProgramError,"missing VOP3P"):
                execute_wave32(words(first))
            with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                execute_wave32(words(0xbf820001,first,second,END))
            self.assertEqual(execute_wave32(words(0xbf820002,first,second,END)),tuple(range(32)))
        # FP dot and mix operations are outside this integer subset.
        for op in (19,26,32):
            with self.assertRaisesRegex(WaveProgramError,"VOP3P"):
                execute_wave32(words(*instruction(op),END))

    def test_authored_textures_all_operations_and_engines(self):
        output,data_offset=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        triples=[(0x08070100+i*0x102,0x00010203+i*0x403,0x00001000+i*3)
                 for i in range(32)]
        for op,clamp in itertools.product(OPS,(False,True)):
            shader=[*LOAD_TRIPLES,*instruction(op,clamp=clamp),
                    vop2(28,0,255,0),0xff000000,END]
            commands=[CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,
                      data_offset,512,CMD_SET_TEXTURE,output,32,1,
                      CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
            want=words(*(0xff000000|reference(op,*t,clamp) for t in triples))
            image=parse_pe(make_gpu_pe(commands))
            for backend in backends():
                cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
                try:
                    write_commands(cpu.memory,shader,TEXTURE_ADDRESS)
                    cpu.memory.write(VRAM_BASE+data_offset,data_for(triples))
                    cpu.run(max_steps=100)
                    self.assertEqual(cpu.regs["rax"],1)
                    self.assertEqual(cpu.memory.read(VRAM_BASE+output,128),want)
                    self.assertEqual(cpu.gpu.present()[:128],want)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
