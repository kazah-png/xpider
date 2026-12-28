"""Public GFX10 packed integer and FP16 selection instructions."""

import itertools
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END, MASK
from tests.test_rdna_round import vop2
from tests.test_rdna_ternary import LOAD_TRIPLES, data_for
from tests.test_rdna_packed_half import instruction, run
from tests.test_rdna_fp16_extrema import choose, EDGES as HALF_EDGES
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

INTEGER_OPS = tuple(range(14))
EXTREMA = (17, 18)
TERNARY = (0, 9)
SIGNED = (0, 2, 3, 7, 8)


def pack(a, b):
    return int.from_bytes((a % 65536).to_bytes(2, "little") +
                          (b % 65536).to_bytes(2, "little"), "little")


def reference(op, raw, low=0, high=7, neglo=0, neghi=0):
    src = [x.to_bytes(4, "little") for x in raw]
    result = []
    for select, neg in ((low, neglo), (high, neghi)):
        fields = [v[2:] if (select >> i) & 1 else v[:2] for i, v in enumerate(src)]
        a, b, c = [int.from_bytes(part, "little", signed=op in SIGNED) for part in fields]
        if op in EXTREMA:
            a = a ^ (0x8000 if neg & 1 else 0)
            b = b ^ (0x8000 if neg & 2 else 0)
            out = choose(a, b, op == 18)
        elif op in TERNARY:
            out = a*b+c
        elif op == 1:
            out = a*b
        elif op in (2, 10):
            out = a+b
        elif op in (3, 11):
            out = a-b
        elif op == 4:
            out = b * 2**(a % 16)
        elif op == 5:
            out = b // 2**(a % 16)
        elif op == 6:
            out = int.from_bytes(fields[1], "little", signed=True) // 2**(a % 16)
        else:
            ordered = sorted((a, b))
            out = ordered[1 if op in (7, 12) else 0]
        result.append(out)
    return pack(*result)


class PackedShortTests(unittest.TestCase):
    def test_integer_wrap_shift_edges_and_seeded_words(self):
        rng = random.Random(0x1630)
        edges = (0, 1, 15, 16, 17, 0x7fff, 0x8000, 0xffff)
        values = [(pack(a, c), pack(b, a), pack(c, b))
                  for a, b, c in itertools.product(edges, repeat=3)]
        values += [tuple(rng.getrandbits(32) for _ in range(3)) for _ in range(8192)]
        # Every low-nibble count in each half with every directed value;
        # high count bits are dirty and must never enter the shift.
        values += [(pack(c|0xc3f0, d|0x98b0), pack(v, w), 0)
                   for c, d in itertools.product(range(16), repeat=2)
                   for v, w in zip(edges, reversed(edges))]
        for start in range(0, len(values), 32):
            batch = values[start:start+32]
            for op in INTEGER_OPS:
                self.assertEqual(run(op, batch),
                                 tuple(reference(op, raw) for raw in batch), (op, start))

    def test_half_extrema_every_raw_pattern_and_directed_nan_pairs(self):
        for start in range(0, 65536, 32):
            batch = [(pack(i, i*109+0x8001), pack(i*25173+13849, i*71+17), 0)
                     for i in range(start, start+32)]
            for op in EXTREMA:
                self.assertEqual(run(op, batch), tuple(reference(op, raw) for raw in batch))
        pairs = [(pack(a,b), pack(b,a),0) for a,b in itertools.product(HALF_EDGES, repeat=2)]
        for start in range(0, len(pairs), 32):
            batch = pairs[start:start+32]
            for op in EXTREMA:
                self.assertEqual(run(op, batch), tuple(reference(op, raw) for raw in batch))

    def test_all_live_selection_fields_and_float_sign_controls(self):
        rng = random.Random(0x1631)
        batch = [tuple(rng.getrandbits(32) for _ in range(3)) for _ in range(32)]
        for op in INTEGER_OPS + EXTREMA:
            count = 8 if op in TERNARY else 4
            negs = range(4) if op in EXTREMA else (0,)
            for low, high, neglo, neghi in itertools.product(range(count), range(count), negs, negs):
                ctrl = dict(low=low, high=high, neglo=neglo, neghi=neghi)
                self.assertEqual(run(op,batch,**ctrl),
                                 tuple(reference(op,v,**ctrl) for v in batch),
                                 (op,low,high,neglo,neghi))

    def test_aliases_masks_two_scalar_words_and_condition_state(self):
        rng = random.Random(0x1632)
        batch = [tuple(rng.getrandbits(32) for _ in range(3)) for _ in range(32)]
        for op in INTEGER_OPS + EXTREMA:
            for dst, mask in itertools.product((0,4,5,6,31), (0,0xaaaaaaaa,0x80000001,MASK)):
                ctrl = dict(low=3, high=4 if op in TERNARY else 0)
                if op in EXTREMA:
                    ctrl.update(neglo=1, neghi=2)
                self.assertEqual(run(op,batch,dst,mask,**ctrl),
                                 tuple(reference(op,t,**ctrl) if mask & (1<<i) else
                                       t[dst-4] if dst in (4,5,6) else t[2]
                                       for i,t in enumerate(batch)), (op,dst,mask))
            raw = (0xfff87fff,0x80000002,0x0001ffff)
            code = words(0xbe9e03ff, raw[0], 0xbe9f03ff, raw[1],
                         unary(1,1,255),raw[2],*instruction(op,0,30,31,257),END)
            self.assertEqual(execute_wave32(code), (reference(op,raw),)*32)

    def test_encoding_and_reject_unmodeled_integer_modifiers(self):
        # AMD RDNA2 table 12.10 and LLVM GFX10 definitions 0x00–0x12.
        for op in INTEGER_OPS + EXTREMA:
            first, second = instruction(op,5,257,258,3)
            expected = bytes((5,0x40,op,0xcc,1,5,14 if op in TERNARY else 2,0x18))
            self.assertEqual(words(first,second),expected)
            if op not in (0,2,3,9,10,11):
                with self.assertRaisesRegex(WaveProgramError,"clamp"):
                    execute_wave32(words(first|0x8000,second,END))
            with self.assertRaisesRegex(WaveProgramError,"missing VOP3P"):
                execute_wave32(words(first))
            with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                execute_wave32(words(0xbf820001,first,second,END))
            for bad in (32,106,126,128,240,255,288):
                with self.assertRaisesRegex(WaveProgramError,"register source"):
                    execute_wave32(words(*instruction(op,0,bad,258,3),END))
            if op in INTEGER_OPS:
                for a,b in ((first|0x100,second),(first,second|1<<29)):
                    with self.assertRaisesRegex(WaveProgramError,"integer VOP3P negation"):
                        execute_wave32(words(a,b,END))
            if op not in TERNARY:
                for a,b in ((first|0x2000,second),(first,second|1<<18),
                            (first|0x400,second),(first,second|1<<31)):
                    with self.assertRaisesRegex(WaveProgramError,"unused"):
                        execute_wave32(words(a,b,END))
        for op in TERNARY:
            with self.assertRaisesRegex(WaveProgramError,"too many"):
                execute_wave32(words(*instruction(op,0,1,2,3),END))

    def test_authored_integer_two_channel_gradient_all_backends(self):
        output,data_offset = TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        shader = [*LOAD_TRIPLES,*instruction(9,3,260,261,262),
                  vop2(22,4,144,3),vop2(27,3,255,3),0xff,
                  vop2(26,4,136,4),vop2(28,0,259,4),
                  vop2(28,0,255,0),0xff000000,END]
        values = [(pack(i,31-i),pack(2,3),pack(1,5)) for i in range(32)]
        commands = [CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,data_offset,512,
                    CMD_SET_TEXTURE,output,32,1,CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        want = words(*(0xff000000 | (i*2+1) | ((31-i)*3+5)<<8 for i in range(32)))
        image = parse_pe(make_gpu_pe(commands))
        for backend in backends():
            cpu = create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                write_commands(cpu.memory,shader,TEXTURE_ADDRESS)
                cpu.memory.write(VRAM_BASE+data_offset,data_for(values))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.memory.read(VRAM_BASE+output,128),want)
                self.assertEqual(cpu.gpu.present()[:128],want)
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
