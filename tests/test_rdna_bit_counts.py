"""Public GFX10 bit masks and population counts in the bounded wave32."""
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

OPS = (30, 286, 867, 868, 869, 870)


def encode(op, dst, a, b):
    return (vop2(op, dst, a, b-256),) if op == 30 else ternary(op, dst, a, b, 0)


def reference(op, a, b, lane):
    bits = f"{a:032b}"[::-1]
    if op in (30, 286):
        return int("".join(str(int(x == y)) for x, y in zip(bits, f"{b:032b}"[::-1]))[::-1], 2)
    if op == 867:
        return sum(2**i for i in range(32) if b % 32 <= i < b % 32 + a % 32)
    count = sum(x == "1" for x in bits[:32 if op == 868 else lane if op == 869 else 0])
    return (b + count) % 2**32


class BitCountWaveTests(unittest.TestCase):
    def test_published_bytes_and_seeded_pairs(self):
        # LLVM 19.1.7 gfx10_asm_vop2.s and gfx10_asm_vop3.s.
        first = {286: "05001ed5", 867: "050063d7", 868: "050064d7",
                 869: "050065d7", 870: "050066d7"}
        self.assertEqual(words(*encode(30, 5, 257, 258)).hex(), "01050a3c")
        for op, raw in first.items():
            self.assertEqual(words(*encode(op, 5, 257, 258)).hex(), raw+"01050200")
        rng = random.Random(0xB170032)
        pairs = [(rng.getrandbits(32), rng.getrandbits(32), 0) for _ in range(4096)]
        pairs += [(a, b, 0) for a in (0, MASK, 0x80000000, 0x55555555,
                  0xaaaaaaaa, 1, 0x7fffffff, 0xffff) for b in
                  (0, 1, MASK, MASK-31, 31, 32, 0x80000000, 0xffff0000)]
        for op in OPS:
            code = words(*LOAD_TRIPLES, *encode(op, 0, 260, 261), END)
            for start in range(0, len(pairs), 32):
                inputs = pairs[start:start+32]
                got = execute_wave32(code, global_data=data_for(inputs))
                self.assertEqual(got, tuple(reference(op, a, b, lane)
                                 for lane, (a, b, _) in enumerate(inputs)), (op, start))

    def test_every_mask_width_and_offset(self):
        code = words(*LOAD_TRIPLES, *encode(867, 0, 260, 261), END)
        for width in range(32):
            pairs = [(0xfaceff00 | width, 0xdeadbe00 | offset, 0) for offset in range(32)]
            self.assertEqual(execute_wave32(code, global_data=data_for(pairs)),
                             tuple(reference(867, a, b, lane)
                                   for lane, (a, b, _) in enumerate(pairs)))

    def test_physical_lane_position_and_sparse_exec(self):
        for op in (868, 869, 870):
            for bit in range(32):
                # Each possible bit has a transition at a different lane.
                for mask in (MASK, 0xa5a5a5a5, 0x80000001, 0):
                    code = words(0xbefe03ff, mask, *encode(op, 0, 255, 128),
                                 1 << bit, END)
                    got = execute_wave32(code)
                    self.assertEqual(got, tuple(reference(op, 1 << bit, 0, lane)
                                     if mask & 1 << lane else lane for lane in range(32)))
        # The usual two-instruction position calculation must not
        # compress the lane numbers when EXEC has holes.
        code = words(0xbefe03ff, 0x55555555,
                     *encode(869, 5, 193, 128), *encode(870, 5, 193, 261),
                     0xbefe03c1, unary(1, 0, 261), END)
        self.assertEqual(execute_wave32(code), tuple(i if i % 2 == 0 else 0 for i in range(32)))

    def test_aliases_masks_and_scalar_sources(self):
        inputs = [(0xaabb4000+i, MASK-i, 0) for i in range(32)]
        for op in OPS:
            for dst in (4, 5, 31):
                code = words(*LOAD_TRIPLES, *encode(op, dst, 260, 261), unary(1, 0, dst+256), END)
                self.assertEqual(execute_wave32(code, global_data=data_for(inputs)),
                                 tuple(reference(op, a, b, lane)
                                       for lane, (a, b, _) in enumerate(inputs)))
            # A pre-existing VCC and SCC survive; the comparison and
            # branch after execution jointly witness their preservation.
            mask = 0x80303001
            code = words(*LOAD_TRIPLES, 0x7d8c00c1, 0xbf008080,
                         0xbefe03ff, mask, *encode(op, 0, 260, 261),
                         0xbefe03c1, 0xbf850001, unary(1, 0, 128),
                         0x02000080, END)
            self.assertEqual(execute_wave32(code, global_data=data_for(inputs)),
                             tuple(reference(op, a, b, lane) if mask & 1 << lane else lane
                                   for lane, (a, b, _) in enumerate(inputs)))
            if op == 30:
                for src, value, literal in ((31, 123, ()), (255, MASK, (MASK,)), (128, 0, ())):
                    code = words(0xbe9f03ff, 123, *encode(op, 0, src, 256), *literal, END)
                    self.assertEqual(execute_wave32(code), tuple(reference(op, value, lane, lane)
                                     for lane in range(32)))
            else:
                for a, b, av, bv, literal in ((31, 30, 123, 456, ()),
                                                (255, 255, MASK, MASK, (MASK,)),
                                                (126, 106, MASK, MASK, ())):
                    prefix = (0xbe9f03ff, 123, 0xbe9e03ff, 456, 0x7d8c00c1)
                    code = words(*prefix, *encode(op, 0, a, b), *literal, END)
                    self.assertEqual(execute_wave32(code), tuple(reference(op, av, bv, lane)
                                     for lane in range(32)))

    def test_reserved_fields_and_encoding_boundaries(self):
        for op in OPS[1:]:
            first, second = encode(op, 0, 256, 257)
            for bit in range(8, 16):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first | 1 << bit, second, END))
            for bit in range(18, 32):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first, second | 1 << bit, END))
            for dst, a, b in ((32, 256, 257), (0, 288, 257), (0, 256, 32)):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*encode(op, dst, a, b), END))
            with self.assertRaisesRegex(WaveProgramError, "operand word"):
                execute_wave32(words(first))
            with self.assertRaisesRegex(WaveProgramError, "literal"):
                execute_wave32(words(*encode(op, 0, 255, 257)))
            with self.assertRaisesRegex(WaveProgramError, "instruction boundary"):
                execute_wave32(words(0xbf820001, first, second, END))
        for dst, a, b in ((32, 256, 257), (0, 288, 257), (0, 256, 288)):
            with self.assertRaises(WaveProgramError):
                execute_wave32(words(*encode(30, dst, a, b), END))
        with self.assertRaisesRegex(WaveProgramError, "literal"):
            execute_wave32(words(*encode(30, 0, 255, 257)))


class BitCountGuestTests(unittest.TestCase):
    def test_authored_wave32_bit_count_gradient(self):
        output = TEXTURE_OFFSET + 128
        # Red = physical lane position; green = population of the
        # resulting five-bit lane ID, independent of mask compaction.
        shader = [*encode(869, 1, 193, 128), *encode(870, 1, 193, 257),
                  *encode(868, 2, 257, 128),
                  *ternary(879, 0, 258, 136, 257),
                  *ternary(882, 0, 256, 128, 255), 0xff000000, END]
        commands = [CMD_RUN_WAVE32_BUFFER, TEXTURE_OFFSET, len(shader), output,
                    TEXTURE_OFFSET+512, 512, CMD_SET_TEXTURE, output, 32, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 32, 1, CMD_END]
        want = words(*(0xff000000 | i | (f"{i:b}".count("1") << 8) for i in range(32)))
        for backend in backends():
            cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)), return_from_entry=True,
                                gpu=True, backend=backend)
            try:
                write_commands(cpu.memory, shader, TEXTURE_ADDRESS)
                cpu.run(max_steps=100)
                self.assertEqual(cpu.regs["rax"], 1)
                self.assertEqual(cpu.memory.read(VRAM_BASE+output, 128), want)
                self.assertEqual(cpu.gpu.present()[:128], want)
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
