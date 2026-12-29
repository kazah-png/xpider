"""Public gfx1030 binary VOP3A forms, with two independently selected sources."""
import itertools
import math
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END, MASK
from tests.test_rdna_round import vop2
from tests.test_rdna_ternary import LOAD_TRIPLES, data_for
from tests.test_rdna_float_extrema import EDGES, choose, f32, fbits
from xpider_emu import codegen
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

OPS = (3, 4, 5, 8, 15, 16, 17, 18, 19, 20, 22, 24, 26, 27, 28, 29, 30, 37, 38, 39)


def binary(op, dst, a, b):
    # The first word is 0xd5, then the original VOP2 opcode, zero
    # modifiers and the destination. SRC2 is unused and must be zero.
    return 0xD5000000 | op << 16 | dst, a | b << 9


def reference(op, a, b):
    if op in (3, 4, 5, 8):
        x, y = f32(a), f32(b)
        value = {3: lambda: x+y, 4: lambda: x-y,
                 5: lambda: y-x, 8: lambda: x*y}[op]()
        if math.isnan(value):
            return 0x7FC00000
        try:
            return fbits(value)
        except OverflowError:
            return fbits(math.copysign(math.inf, value))
    if op in (15, 16):
        return choose(a, b, op == 16)
    sa, sb = (int.from_bytes(v.to_bytes(4, "little"), "little", signed=True)
              for v in (a, b))
    return {17: lambda: min(sa, sb), 18: lambda: max(sa, sb),
            19: lambda: min(a, b), 20: lambda: max(a, b),
            22: lambda: b // 2**(a % 32), 24: lambda: sb // 2**(a % 32),
            26: lambda: b * 2**(a % 32), 27: lambda: a & b,
            28: lambda: a | b, 29: lambda: a ^ b, 30: lambda: MASK ^ (a ^ b),
            37: lambda: a + b, 38: lambda: a - b, 39: lambda: b - a}[op]() % 2**32


class BinaryE64Tests(unittest.TestCase):
    def test_seeded_binary_lanes_against_e32_and_independent_reference(self):
        edges = tuple(dict.fromkeys((*EDGES, 31, 32, 63, 64, 0x7FFFFFFF, MASK)))
        rng = random.Random(0xD503)
        pairs = list(itertools.product(edges, repeat=2))
        pairs += [(rng.getrandbits(32), rng.getrandbits(32)) for _ in range(1024)]
        for op in OPS:
            short = words(*LOAD_TRIPLES, vop2(op, 0, 260, 5), END)
            wide = words(*LOAD_TRIPLES, *binary(op, 0, 260, 261), END)
            for start in range(0, len(pairs), 32):
                inputs = pairs[start:start+32]
                data = data_for([(a, b, 0) for a, b in inputs] + [(0, 0, 0)] * (32 - len(inputs)))
                expected = tuple(reference(op, a, b) for a, b in inputs)
                self.assertEqual(execute_wave32(short, global_data=data)[:len(inputs)], expected)
                self.assertEqual(execute_wave32(wide, global_data=data)[:len(inputs)], expected,
                                 (op, start))

    def test_both_sources_accept_registers_and_constants(self):
        value, other = 0x3f800000, 0x40000000
        prefix = (0xBE9F03FF, value, 0xBE9E03FF, other, 0x7D8C00C1)
        for op in OPS:
            for a, b, va, vb, suffix in (
                    (31, 30, value, other, ()),
                    (30, 31, other, value, ()),
                    (255, 31, other, value, (other,)),
                    (31, 255, value, other, (other,)),
                    (255, 255, other, other, (other,)),
                    (126, 106, MASK, MASK, ()),
                    (106, 192, MASK, 64, ()),
                    (242, 243, value, 0xbf800000, ()),
                    (208, 128, 0xfffffff0, 0, ()),
                    (256, 31, None, value, ()),
                    (31, 256, value, None, ())):
                code = words(*prefix, *binary(op, 31, a, b), *suffix,
                             unary(1, 0, 287), END)
                self.assertEqual(execute_wave32(code), tuple(
                    reference(op, i if va is None else va, i if vb is None else vb)
                    for i in range(32)), (op, a, b))

    def test_aliases_masks_and_scalar_branch(self):
        triples = [(EDGES[i % len(EDGES)], fbits(float(i-16)), 0) for i in range(32)]
        data = data_for(triples)
        for op in OPS:
            expected = tuple(reference(op, a, b) for a, b, _ in triples)
            for dst in (4, 5, 31):
                code = words(*LOAD_TRIPLES, *binary(op, dst, 260, 261),
                             unary(1, 0, 256+dst), END)
                self.assertEqual(execute_wave32(code, global_data=data), expected)
            for mask in (0xaaaaaaaa, 0, 0x80000001):
                code = words(*LOAD_TRIPLES, 0x7D8C00C1, 0xBF008080,
                             0xBEFE03FF, mask, *binary(op, 0, 260, 261),
                             0xBEFE03C1, 0xBF850001, unary(1, 0, 128),
                             0x02000080, END)
                self.assertEqual(execute_wave32(code, global_data=data),
                                 tuple(v if mask & 1 << i else i
                                       for i, v in enumerate(expected)), (op, mask))

    def test_unused_field_modifiers_and_bad_selectors(self):
        for op in OPS:
            first, second = binary(op, 0, 256, 257)
            for bit in range(8, 16):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first | 1 << bit, second, END))
            for bit in range(18, 32):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first, second | 1 << bit, END))
            for dst, a, b in ((32, 256, 257), (0, 288, 257), (0, 256, 288),
                              (0, 32, 257), (0, 256, 32), (0, 249, 257),
                              (0, 256, 249)):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*binary(op, dst, a, b), END))
            with self.assertRaisesRegex(WaveProgramError, "operand word"):
                execute_wave32(words(first))
            with self.assertRaisesRegex(WaveProgramError, "literal"):
                execute_wave32(words(*binary(op, 0, 256, 255)))
            with self.assertRaisesRegex(WaveProgramError, "instruction boundary"):
                execute_wave32(words(0xBF820001, first, second, END))
            with self.assertRaisesRegex(WaveProgramError, "instruction boundary"):
                execute_wave32(words(0xBF820002, *binary(op, 0, 255, 255), 123, END))
        # Neighboring operations must not silently enter the supported subset.
        # CNDMASK has its own explicit mask selector tests.
        for op in (2, 6, 13, 21, 23, 25, 36, 43):
            with self.assertRaises(WaveProgramError):
                execute_wave32(words(*binary(op, 0, 256, 257), END))

    def test_branch_over_complete_literal_instruction(self):
        for op in OPS:
            code = words(0xBF820003, *binary(op, 0, 255, 255), 123, END)
            self.assertEqual(execute_wave32(code), tuple(range(32)))


class BinaryE64GuestTests(unittest.TestCase):
    def test_guest_draws_clamped_scaled_gradient(self):
        output, data_offset = TEXTURE_OFFSET+128, TEXTURE_OFFSET+512
        shader = [*LOAD_TRIPLES, *binary(16, 3, 260, 242),
                  *binary(8, 3, 259, 244),
                  *binary(15, 3, 259, 255), fbits(26.0),
                  unary(7, 3, 259), *binary(26, 0, 136, 259),
                  *binary(28, 0, 256, 255), 0xff000000, END]
        inputs = [(fbits(float(i-8)), 0, 0) for i in range(32)]
        commands = [CMD_RUN_WAVE32_BUFFER, TEXTURE_OFFSET, len(shader), output,
                    data_offset, 512, CMD_SET_TEXTURE, output, 32, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 32, 1, CMD_END]
        image = parse_pe(make_gpu_pe(commands))
        expected = words(*(0xff000000 | min(26, 2*max(1, i-8)) << 8 for i in range(32)))
        for backend in ("interpreter", "jit", "native", "block"):
            if backend == "native" and load_library() is None:
                continue
            if backend == "block" and not codegen.available():
                continue
            cpu = create_pe_cpu(image, return_from_entry=True, gpu=True, backend=backend)
            try:
                write_commands(cpu.memory, shader, TEXTURE_ADDRESS)
                cpu.memory.write(VRAM_BASE + data_offset, data_for(inputs))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"], 1)
                self.assertEqual(cpu.memory.read(VRAM_BASE + output, 128), expected)
                self.assertEqual(cpu.gpu.present()[:128], expected)
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
