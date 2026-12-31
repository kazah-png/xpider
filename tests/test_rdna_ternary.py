"""Public gfx1030 VOP3A ternary integer encodings in a bounded wave."""
import itertools
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END, MASK
from tests.test_rdna_round import vop2
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

OPS = (322, 323, 328, 329, 330, 333, 334, 335, 338, 339, 341, 342, 344, 345,
       346, 347, 348, 349)
LOAD_TRIPLES = (vop2(26, 1, 132, 0), 0xDC3C8000, 0x047D0001)


def ternary(op, dst, a, b, c):
    return 0xD4000000 | (op << 16) | dst, a | (b << 9) | (c << 18)


def reference(op, a, b, c):
    args = [v.to_bytes(4, "little") for v in (a, b, c)]
    if op in (322, 323):
        x, y = (int.from_bytes(v[:3], "little", signed=op == 322) for v in args[:2])
        return (x*y+c) % 2**32
    if op in (328, 329):
        offset, width = b % 32, c % 32
        bits = f"{a:032b}"[::-1]
        field = bits[offset:offset+width]
        if not field:
            return 0
        # Treat the last bit actually selected as a sign for I32,
        # independently of how many requested bits ran past the source.
        result = int(field[::-1], 2)
        if op == 329 and field[-1] == "1":
            result -= 2**len(field)
        return result % 2**32
    if op == 330:
        return int("".join(y if x == "1" else z
                           for x, y, z in zip(f"{a:032b}", f"{b:032b}", f"{c:032b}")), 2)
    if op == 333:
        result = []
        for x, y, z in zip(*args):
            q, r = divmod(x+y, 2)
            result.append(q + int(r and z % 2))
        return int.from_bytes(bytes(result), "little")
    if op in (334, 335):
        bits = f"{b:032b}"[::-1] + f"{a:032b}"[::-1] + "0"*256
        count = c % 32 if op == 334 else 8*(c % 32)
        return int(bits[count:count+32][::-1], 2)
    if op in (346, 347, 348, 349):
        size = 1 if op in (346, 347) else 2 if op == 348 else 4
        lhs, rhs = [tuple(int.from_bytes(v[i:i+size], "little")
                          for i in range(0, 4, size)) for v in args[:2]]
        difference = sum(max(x, y)-min(x, y) for x, y in zip(lhs, rhs))
        return (c + difference * (65536 if op == 347 else 1)) % 2**32
    result = sorted(int.from_bytes(v, "little", signed=op in (338, 341, 344)) for v in args)
    rank = 0 if op in (338, 339) else 2 if op in (341, 342) else 1
    return result[rank] % 2**32


def data_for(triples):
    # Four-word stride: the last word is padding, not a fourth operand.
    return words(*(v for triple in triples for v in (*triple, 0xDEADBEEF)))


class TernaryWaveTests(unittest.TestCase):
    def test_corner_cases_and_seeded_three_source_operations(self):
        edges = (0, 1, 7, 8, 31, 32, 0x7FFFFF, 0x800000,
                 0xFFFFFF, 0x7FFFFFFF, 0x80000000, MASK)
        triples = list(itertools.product(edges, repeat=3))
        rng = random.Random(0xD4148)
        triples += [(rng.getrandbits(32), rng.getrandbits(32), rng.getrandbits(32))
                    for _ in range(512)]
        # Every offset/width pair, even overflowing the input word; dirty
        # high bits must not change the five-bit offset/width selectors.
        triples += [(0xA549B3CF, 0x65430000|offset, 0xABC08000|width)
                    for offset in range(32) for width in range(32)]
        for op in OPS:
            code = words(*LOAD_TRIPLES, *ternary(op, 0, 260, 261, 262), END)
            for start in range(0, len(triples), 32):
                inputs = triples[start:start+32]
                expected = tuple(reference(op, *triple) for triple in inputs)
                self.assertEqual(execute_wave32(code, global_data=data_for(inputs)), expected,
                                 (op, start))

    def test_signed_field_every_offset_width_and_source_bit(self):
        # Published LLVM 19.1.7 GFX10 assembler fixture, v5, v1, v2, v3.
        self.assertEqual(words(*ternary(329,5,257,258,259)),
                         bytes.fromhex("05 00 49 d5 01 05 0e 04"))
        # Each wave spans all positions of a one-hot source. Complement
        # the same data to witness negative and positive extension with
        # every offset/width pair, even when it crosses bit 31.
        for invert in (0, MASK):
            for offset in range(32):
                for width in range(32):
                    triples = [((1<<lane)^invert, offset|0x8abc0000,
                                width|0xdead0000) for lane in range(32)]
                    code = words(*LOAD_TRIPLES,*ternary(329,0,260,261,262),END)
                    self.assertEqual(execute_wave32(code,global_data=data_for(triples)),
                                     tuple(reference(329,*t) for t in triples),
                                     (invert,offset,width))
        for value, offset, width, expected in (
                (0x80000000,28,8,0xfffffff8),(0x7fffffff,28,8,7),
                (0x8,0,4,0xfffffff8),(0x8,0,32,0),
                (MASK,31,MASK,MASK),(0x80000000,0,31,0)):
            code=words(*LOAD_TRIPLES,*ternary(329,0,260,261,262),END)
            self.assertEqual(execute_wave32(code,global_data=data_for([(value,offset,width)]*32)),
                             (expected,)*32)

    def test_all_byte_differences_with_dirty_accumulators(self):
        # Every ordered byte pair appears in one lane; other bytes are
        # deliberately nonidentical so a single-byte or signed reduction
        # cannot accidentally agree. Cycle lanes and vary the accumulator.
        cases = []
        for a in range(256):
            for b in range(256):
                lane = (a ^ b) % 4
                av = [17, 61, 190, 233]
                bv = [201, 88, 123, 32]
                av[lane], bv[lane] = a, b
                accumulator = (0xffff0000 | (a << 8) | b) if a & 1 else 0xffffffff-b
                cases.append((int.from_bytes(bytes(av), "little"),
                              int.from_bytes(bytes(bv), "little"), accumulator))
        for op in (346, 347):
            code = words(*LOAD_TRIPLES, *ternary(op, 0, 260, 261, 262), END)
            for start in range(0, len(cases), 32):
                inputs = cases[start:start+32]
                self.assertEqual(execute_wave32(code, global_data=data_for(inputs)),
                                 tuple(reference(op, *triple) for triple in inputs),
                                 (op, start))

    def test_sad_accumulators_wrap_as_dwords_not_independent_halves(self):
        triples = [(0xffffffff, 0, 0xfffeffff),
                   (0, 0xffffffff, 0x7fffffff),
                   (0x0000ffff, 0x80000000, 0xffff0001),
                   (0x01000000, 0, 0x0000ffff)]
        expected = {
            346: (0xffff03fb, 0x800003fb, 0xffff027f, 0x00010000),
            347: (0x03faffff, 0x83fbffff, 0x027d0001, 0x0001ffff),
            348: (0x0000fffd, 0x8001fffd, 0x00008000, 0x000100ff),
            349: (0xfffefffe, 0x7ffffffe, 0x7ffe0002, 0x0100ffff),
        }
        for op in expected:
            code = words(*LOAD_TRIPLES, *ternary(op, 0, 260, 261, 262), END)
            self.assertEqual(execute_wave32(code, global_data=data_for(triples*8)), expected[op]*8)
            self.assertEqual(tuple(reference(op, *triple) for triple in triples), expected[op])

    def test_each_destination_may_alias_any_source(self):
        triples = [(0x805F4512+i, 0xABC4A67F-i, i+24) for i in range(32)]
        for op in OPS:
            expected = tuple(reference(op, *triple) for triple in triples)
            for dst in (4, 5, 6, 31):
                code = words(*LOAD_TRIPLES, *ternary(op, dst, 260, 261, 262),
                             unary(1, 0, 256+dst), END)
                self.assertEqual(execute_wave32(code, global_data=data_for(triples)), expected,
                                 (op, dst))

    def test_exec_mask_and_vcc_preserved(self):
        triples = [(i*0x01010101, 0xFFFFFFFF-i, i) for i in range(32)]
        for op in OPS:
            for mask in (0xAAAAAAAA, 0, 0x80000001):
                code = words(*LOAD_TRIPLES, 0x7D8C00C1,  # VCC = all lanes
                             0xBEFE03FF, mask, *ternary(op, 0, 260, 261, 262),
                             0xBEFE03C1, 0x02000080, END)  # restore EXEC, select via VCC
                expected = tuple(reference(op, *triple) if mask & (1 << i) else i
                                 for i, triple in enumerate(triples))
                self.assertEqual(execute_wave32(code, global_data=data_for(triples)), expected,
                                 (op, mask))

    def test_scalar_and_inline_sources_and_shared_literal(self):
        value = 0x12345678
        # Each operation accepts selectors in all three positions. One
        # literal dword can feed more than one operand without a second word.
        for op in OPS:
            for selectors, actual, suffix in (
                    ((31, 128, 255), (value, 0, value), (value,)),
                    ((255, 31, 242), (value, value, 0x3F800000), (value,)),
                    ((255, 255, 256), (value, value, None), (value,)),
                    ((208, 192, 31), (0xFFFFFFF0, 64, value), ()),
                    ((31, 31, 106), (value, value, MASK), ()),
                    ((126, 128, 106), (MASK, 0, MASK), ())):
                code = words(0xBE9F03FF, value, 0x7D8C00C1,
                             *ternary(op, 0, *selectors), *suffix, END)
                expected = tuple(reference(op, *(i if a is None else a for a in actual))
                                 for i in range(32))
                self.assertEqual(execute_wave32(code), expected, (op, selectors))

    def test_forbidden_modifiers_sources_and_target_boundaries(self):
        for op in OPS:
            first, second = ternary(op, 0, 256, 257, 258)
            for bit in range(8, 16):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first | (1 << bit), second, END))
            for bit in range(27, 32):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first, second | (1 << bit), END))
            for selectors in ((288, 257, 258), (256, 32, 258), (256, 257, 249),
                              (1, 2, 3), (0, 106, 255)):
                suffix = (123,) if 255 in selectors else ()
                reason = "scalar sources" if selectors in ((1, 2, 3), (0, 106, 255)) else "VOP3A source"
                with self.assertRaisesRegex(WaveProgramError, reason):
                    execute_wave32(words(*ternary(op, 0, *selectors), *suffix, END))
            with self.assertRaises(WaveProgramError):
                execute_wave32(words(*ternary(op, 32, 256, 257, 258), END))
            with self.assertRaisesRegex(WaveProgramError, "operand word"):
                execute_wave32(words(first))
            with self.assertRaisesRegex(WaveProgramError, "literal"):
                execute_wave32(words(*ternary(op, 0, 256, 257, 255)))
            with self.assertRaisesRegex(WaveProgramError, "instruction boundary"):
                execute_wave32(words(0xBF820001, first, second, END))
            with self.assertRaisesRegex(WaveProgramError, "instruction boundary"):
                execute_wave32(words(0xBF820002, *ternary(op, 0, 256, 257, 255), 123, END))
        with self.assertRaises(WaveProgramError):
            execute_wave32(words(*ternary(332, 0, 256, 257, 258), END))  # FP64 FMA not implemented

    def test_branch_over_complete_96_bit_instruction(self):
        code = words(0xBF820003, *ternary(328, 0, 256, 128, 255), 16, END)
        self.assertEqual(execute_wave32(code), tuple(range(32)))


class TernaryWaveGuestTests(unittest.TestCase):
    def test_guest_signed_vector_field_across_engines(self):
        output, data_offset = TEXTURE_OFFSET+128, TEXTURE_OFFSET+512
        shader = [*LOAD_TRIPLES,*ternary(329,0,260,261,262),END]
        triples = [(0x80000000|i, 0xaaaa0000|i, 0xbbbb001f) for i in range(32)]
        commands = [CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,
                    data_offset,512,CMD_END]
        for backend in backends():
            cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,
                                gpu=True,backend=backend)
            try:
                write_commands(cpu.memory,shader,TEXTURE_ADDRESS)
                cpu.memory.write(VRAM_BASE+data_offset,data_for(triples))
                cpu.run(max_steps=100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.memory.read(VRAM_BASE+output,128),
                                 words(*(reference(329,*t) for t in triples)))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()

    def test_guest_draws_color_difference_gradient(self):
        output, data_offset = TEXTURE_OFFSET + 128, TEXTURE_OFFSET + 512
        shader = [*LOAD_TRIPLES, *ternary(346, 3, 260, 261, 262),
                  *ternary(347, 0, 260, 261, 259),
                  0x380000FF, 0xFF000000, END]
        triples = [(0xff0030f0 | ((i*3)<<16), 0xff0030e0, 0)
                   for i in range(32)]
        commands = [CMD_RUN_WAVE32_BUFFER, TEXTURE_OFFSET, len(shader), output,
                    data_offset, 512, CMD_SET_TEXTURE, output, 32, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 32, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)), return_from_entry=True, gpu=True)
        write_commands(cpu.memory, shader, TEXTURE_ADDRESS)
        cpu.memory.write(VRAM_BASE + data_offset, data_for(triples))
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        expected = [0xff000000 | (16+3*i)*0x10001 for i in range(32)]
        self.assertEqual(cpu.memory.read(VRAM_BASE+output, 128), words(*expected))
        self.assertEqual(cpu.gpu.present()[:128], words(*expected))


    def test_guest_draws_three_source_byte_blend(self):
        output, data_offset = TEXTURE_OFFSET + 128, TEXTURE_OFFSET + 512
        shader = [*LOAD_TRIPLES, *ternary(333, 3, 260, 261, 262),
                  *ternary(330, 0, 255, 259, 255), 0x00FFFFFF,  # shared literal
                  0x380000FF, 0xFF000000, END]
        triples = [(0xFF000000 | i*2 | ((255-i*2)<<8),
                    0xFF102030 | ((i*3)<<16), 0x00010001)
                   for i in range(32)]
        commands = [CMD_RUN_WAVE32_BUFFER, TEXTURE_OFFSET, len(shader), output,
                    data_offset, 512, CMD_SET_TEXTURE, output, 32, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 32, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)), return_from_entry=True, gpu=True)
        write_commands(cpu.memory, shader, TEXTURE_ADDRESS)
        cpu.memory.write(VRAM_BASE + data_offset, data_for(triples))
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        expected = [0xFF000000 | (reference(333, *triple) & 0x00FFFFFF) for triple in triples]
        self.assertEqual(cpu.memory.read(VRAM_BASE+output, 128), words(*expected))
        self.assertEqual(cpu.gpu.present()[:128], words(*expected))


if __name__ == "__main__":
    unittest.main()
