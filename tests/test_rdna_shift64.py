"""Public gfx1030 paired-register shifts with bounded wave32 execution."""
import itertools
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_carry import s_mov
from tests.test_rdna_mad64 import LOAD_QUADS
from tests.test_rdna_unary import unary, words, END, MASK
from tests.test_rdna_ternary import ternary
from tests.test_rdna_mask_e64 import select
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

OPS = (767, 768, 769)
U64 = (1 << 64) - 1


def data_for(rows):
    return words(*(w for count, value in rows
                   for w in (count, value & MASK, value >> 32, 0xDEADBEEF)))


def reference(op, count, value):
    # String slicing is independent of the interpreter's integer shifts.
    bits = f"{value:064b}"
    n = count % 64
    if op == 767:
        result = bits[n:] + "0" * n
    else:
        fill = bits[0] if op == 769 else "0"
        result = fill * n + bits[:64-n]
    return int(result[32:], 2), int(result[:32], 2)


def observe(prefix, instruction, dst, literal=()):
    for reg in (dst, dst + 1):
        yield words(*prefix, *instruction, *literal, unary(1, 0, 256+reg), END)


class Shift64Tests(unittest.TestCase):
    def test_every_count_and_word_boundary(self):
        edges = (0, 1, MASK, 1 << 32, (1 << 63)-1, 1 << 63, U64,
                 0xaaaaaaaa55555555, 0x55555555aaaaaaaa)
        rng = random.Random(767769)
        cases = list(itertools.product(range(64), edges))
        cases += [(n + 64, 1 << bit) for n in range(64) for bit in range(64)]
        cases += [(rng.getrandbits(32), rng.getrandbits(64)) for _ in range(1024)]
        self.assertEqual(len(cases), 5696)
        for op in OPS:
            for start in range(0, len(cases), 32):
                inputs = cases[start:start+32]
                expected = tuple(reference(op, *row) for row in inputs)
                for col, code in enumerate(observe(LOAD_QUADS,
                        ternary(op, 0, 260, 261, 0), 0)):
                    self.assertEqual(execute_wave32(code, global_data=data_for(inputs)),
                                     tuple(v[col] for v in expected), (op, start, col))

    def test_aliasing_pairs_and_inactive_lanes(self):
        rng = random.Random(64)
        rows = [(n * 7, rng.getrandbits(64)) for n in range(32)]
        data = data_for(rows)
        for op, active, dst in itertools.product(OPS, (0, MASK, 0xaaaaaaaa, 0x80000001),
                                                (0, 3, 4, 5, 6, 30)):
            prefix = (*LOAD_QUADS, 0xBF008080, 0x7d8c00c1, *s_mov(126, active))
            instruction = ternary(op, dst, 260, 261, 0)
            expected = tuple(reference(op, *row) for row in rows)
            def old(reg, i):
                count, value = rows[i]
                return {0:i, 1:i*16, 4:count, 5:value&MASK,
                        6:value>>32, 7:0xDEADBEEF}.get(reg, 0)
            for col in range(2):
                suffix = (0xBEFE03C1, unary(1,0,256+dst+col))
                wanted = tuple(value[col] if active & 1<<i else old(dst+col,i)
                               for i,value in enumerate(expected))
                self.assertEqual(execute_wave32(words(*prefix,*instruction,*suffix,END),
                                                global_data=data),wanted)
            # SCC, EXEC and VCC all survive, with no lane-mask destination.
            code = words(*prefix,*instruction,unary(1,29,129),0xBEFE03C1,
                         unary(1,0,285),0xBF850001,unary(1,0,128),END)
            self.assertEqual(execute_wave32(code,global_data=data),
                             tuple(int(bool(active&1<<i)) for i in range(32)))
            code = words(*prefix,*instruction,0xBEFE03C1,*select(0,128,129,106),END)
            self.assertEqual(execute_wave32(code,global_data=data),(1,)*32)

    def test_broadcast_counts_and_last_pair(self):
        value = 0x8123456789abcdef
        data = data_for([(0,value)]*32)
        prefix = (*LOAD_QUADS,unary(1,30,261),unary(1,31,262),
                  *s_mov(31,0x123456a1),0x7d8c00c1)
        for op in OPS:
            for selector,count,literal in ((31,0x123456a1,()),(126,MASK,()),
                                            (106,MASK,()),(128,0,()),(192,64,()),
                                            (193,MASK,()),(255,0x87654321,(0x87654321,))):
                for col,code in enumerate(observe(prefix,ternary(op,30,selector,286,0),30,literal)):
                    self.assertEqual(execute_wave32(code,global_data=data),
                                     (reference(op,count,value)[col],)*32)

    def test_reject_modifiers_incomplete_pairs_and_unused_operands(self):
        for op in OPS:
            first,second = ternary(op,0,260,261,0)
            for bit in range(8,16):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first|1<<bit,second,END))
            for bit in range(18,32):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first,second|1<<bit,END))
            for dst,a,b in ((31,260,261),(32,260,261),(0,288,261),(0,249,261),
                            (0,260,287),(0,260,288),(0,260,31),(0,260,106),
                            (0,260,128),(0,260,255)):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*ternary(op,dst,a,b,0),END))
            ins = ternary(op,0,255,261,0)
            for disp in (1,2):
                with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                    execute_wave32(words(0xBF820000|disp,*ins,42,END))
            self.assertEqual(execute_wave32(words(0xBF820003,*ins,42,END)),tuple(range(32)))
            with self.assertRaisesRegex(WaveProgramError,"literal"):
                execute_wave32(words(*ins))
            with self.assertRaisesRegex(WaveProgramError,"operand word"):
                execute_wave32(words(first))


class Shift64GuestTests(unittest.TestCase):
    def test_guest_output_extracted_across_word_boundary_all_engines(self):
        out,data_offset = TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        shader = [*LOAD_QUADS,*ternary(768,8,260,261,0),
                  unary(1,0,264),END]
        # Shift the intended RGBA dword across a different split in each lane.
        colours = [0xff0000ff]*10 + [0xff00ff00]*11 + [0xffff0000]*11
        rows = [(i+1,colour << (i+1)) for i,colour in enumerate(colours)]
        commands = [CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),out,data_offset,512,
                    CMD_SET_TEXTURE,out,32,1,CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        image = parse_pe(make_gpu_pe(commands))
        expected = words(*colours)
        for backend in backends():
            cpu = create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                write_commands(cpu.memory,shader,TEXTURE_ADDRESS)
                cpu.memory.write(VRAM_BASE+data_offset,data_for(rows))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.memory.read(VRAM_BASE+out,128),expected)
                self.assertEqual(cpu.gpu.present()[:128],expected)
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()
