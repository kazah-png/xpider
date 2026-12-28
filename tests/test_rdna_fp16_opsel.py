"""GFX10 FMA_F16 register-half routing; exact fusion oracle in fp16_fma."""
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END, MASK
from tests.test_rdna_round import vop2
from tests.test_rdna_ternary import ternary, LOAD_TRIPLES, data_for
from tests.test_rdna_fp16_arithmetic import half_bits
from tests.test_rdna_fp16_fma import reference, instruction
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError


def selected(control, dst=0, a=260, b=261, c=262):
    first, second = instruction(dst, a, b, c)
    return first | (control << 11), second


def expected(control, triple, old):
    halves = [value.to_bytes(4, "little") for value in triple]
    fields = [int.from_bytes(v[2:4] if control & (1 << i) else v[:2], "little")
              for i, v in enumerate(halves)]
    result = reference(*fields).to_bytes(2, "little")
    before = old.to_bytes(4, "little")
    return int.from_bytes(before[:2] + result if control & 8 else result + before[2:],
                          "little")


def run(control, triples, dst=0, mask=MASK):
    code = [*LOAD_TRIPLES]
    if dst not in (4, 5, 6):
        code.append(unary(1, dst, 262))
    # Establish nonzero VCC and SCC, then install the EXEC mask.
    code.extend((0x7d8c00c1, 0xbf008080, 0xbefe03ff, mask))
    code.extend(selected(control, dst))
    code.extend((0xbefe03c1, 0xbf850001, unary(1, dst, 128),
                 vop2(1, dst, 128, dst)))
    if dst:
        code.append(unary(1, 0, 256 + dst))
    code.append(END)
    return execute_wave32(words(*code), global_data=data_for(triples))


class HalfSelectTests(unittest.TestCase):
    def test_all_controls_with_seeded_register_words(self):
        rng = random.Random(0x843f)
        for control in range(16):
            for batch in range(64):
                triples = [tuple(rng.getrandbits(32) for _ in range(3)) for _ in range(32)]
                self.assertEqual(run(control, triples),
                                 tuple(expected(control, t, t[2]) for t in triples),
                                 (control, batch))

    def test_aliases_and_sparse_masks_preserve_opposite_half(self):
        triples = [(half_bits(i) | half_bits(31-i) << 16,
                    half_bits(i+1) | half_bits(2) << 16,
                    half_bits(-i) | half_bits(7) << 16) for i in range(32)]
        for control in range(16):
            for dst in (0, 4, 5, 6, 31):
                for mask in (0, 0xaaaaaaaa, 0x80000001, MASK):
                    old = tuple(t[dst-4] if dst in (4, 5, 6) else t[2] for t in triples)
                    want = tuple(expected(control, t, prev) if mask & (1 << lane) else prev
                                 for lane, (t, prev) in enumerate(zip(triples, old)))
                    self.assertEqual(run(control, triples, dst, mask), want,
                                     (control, dst, mask))

    def test_chained_half_writes_use_the_retired_first_word(self):
        # The second operation reads the just-produced high half,
        # then replaces only the low half of the same register.
        a, b, c = 0x40003c00, 0x42004000, 0x44003800
        before = (a, b, c)
        first = expected(15, before, a)
        second = expected(1, (first, b, c), first)
        code = words(unary(1, 0, 255), a, unary(1, 1, 255), b,
                     unary(1, 2, 255), c, *selected(15, 0, 256, 257, 258),
                     *selected(1, 0, 256, 257, 258), END)
        self.assertEqual(execute_wave32(code), (second,) * 32)

    def test_scalar_register_halves_and_low_typed_constants(self):
        old = 0x13572468
        a, b, c = 0x42003c00, 0x40003800, 0x4400bc00
        for control in range(16):
            for scalar_side in range(3):
                sources = [257, 258, 259]
                sources[scalar_side] = 31
                code = words(0xbe9f03ff, (a, b, c)[scalar_side],
                             unary(1, 0, 255), old, unary(1, 1, 255), a,
                             unary(1, 2, 255), b, unary(1, 3, 255), c,
                             *selected(control, 0, *sources), END)
                self.assertEqual(execute_wave32(code),
                                 (expected(control, (a,b,c), old),) * 32)
        # A low typed inline constant and a low shared literal remain valid
        # while another register source and destination select high halves.
        code = words(0xbe9f03ff, b, unary(1, 0, 255), old,
                     *selected(10, 0, 242, 31, 255), c, END)
        self.assertEqual(execute_wave32(code),
                         (expected(10, (0x3c00,b,c), old),) * 32)

    def test_documented_field_bits_and_reject_unmodeled_combinations(self):
        # AMD RDNA2 ISA VOP3A OPSEL [14:11], sources [13:11], dest [14].
        self.assertEqual(words(*selected(15, 5, 257, 258, 259)),
                         bytes.fromhex("05 78 4b d7 01 05 0e 04"))
        for side in range(3):
            for source in (128, 193, 240, 255, 106, 126):
                selectors = [257, 258, 259]
                selectors[side] = source
                with self.assertRaisesRegex(WaveProgramError, "high-half"):
                    execute_wave32(words(*selected(1 << side, 0, *selectors),
                                         *((0,) if source == 255 else ()), END))
        first, second = selected(15)
        for bit in (8,9,10,15):
            with self.assertRaises(WaveProgramError):
                execute_wave32(words(first | 1 << bit, second, END))
        for bit in range(27,32):
            with self.assertRaises(WaveProgramError):
                execute_wave32(words(first, second | 1 << bit, END))
        # Selection is not silently enabled for another VOP3A opcode.
        for op in (849, 852, 855, 306, 394, 322):
            first, second = ternary(op, 0, 257, 258, 259)
            with self.assertRaises(WaveProgramError):
                execute_wave32(words(first | 1 << 14, second, END))

    def test_authored_gradient_high_half_four_backends(self):
        output, data_offset = TEXTURE_OFFSET+128, TEXTURE_OFFSET+512
        # Store a bounded integer-valued fused gradient in the high half.
        # Move it down for the existing unmodified half-widening instruction.
        from tests.test_rdna_fp16 import convert, WIDEN
        shader = [*LOAD_TRIPLES, *selected(15, 3),
                  vop2(22, 3, 144, 3), *convert(WIDEN, 3, 259, True),
                  unary(7, 3, 259), vop2(28, 0, 255, 3), 0xff000000, END]
        data = [(0x7e00 | half_bits(i) << 16,
                 0x7c00 | half_bits(3) << 16,
                 0xfc00 | half_bits(7) << 16) for i in range(32)]
        commands = [CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,data_offset,512,
                    CMD_SET_TEXTURE,output,32,1,CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        image = parse_pe(make_gpu_pe(commands))
        want = words(*(0xff000000 | i*3+7 for i in range(32)))
        for backend in backends():
            cpu = create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                write_commands(cpu.memory, shader, TEXTURE_ADDRESS)
                cpu.memory.write(VRAM_BASE+data_offset, data_for(data))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.memory.read(VRAM_BASE+output,128),want)
                self.assertEqual(cpu.gpu.present()[:128],want)
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
