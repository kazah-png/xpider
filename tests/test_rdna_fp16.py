"""Public gfx10 FP16 conversion encodings with deterministic numeric policy."""
import random
import unittest

from pe_loader import parse_pe
from tests.test_f16c_narrow import oracle as narrow_oracle, witnesses, bits32
from tests.test_f16c_widen import oracle as widen_oracle
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END, MASK
from tests.test_rdna_round import vop2
from tests.test_rdna_ternary import LOAD_TRIPLES, data_for
from tests.test_rdna_binary_e64 import binary
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

NARROW, WIDEN, PACK = 10, 11, 47
LOAD = (vop2(26, 1, 130, 0), 0xDC308000, 0x007D0001)


def convert(op, dst, src, wide):
    # GFX10 LLVM fixture: v5,v1 bytes 01 15 0a 7e / 01 17 0a 7e;
    # VOP3A: 05 00 8a/8b d5 01 01 00 00.
    return (0xD5800000 | op << 16 | dst, src) if wide else (unary(op, dst, src),)


def pack(dst, a, b, wide):
    return binary(PACK, dst, a, b) if wide else (vop2(PACK, dst, a, b-256),)


def widen(raw):
    raw &= 0xffff
    if raw & 0x7c00 == 0x7c00 and raw & 1023:
        return 0x7fc00000
    return int.from_bytes(widen_oracle(raw.to_bytes(2, "little")), "little")


def narrow(raw, mode=0):
    if raw & 0x7f800000 == 0x7f800000 and raw & 0x7fffff:
        return 0x7e00
    return narrow_oracle(raw, mode)


def packed(a, b):
    return narrow(a, 3) | narrow(b, 3) << 16


class HalfWaveTests(unittest.TestCase):
    def test_every_half_pattern_ignores_high_input_half(self):
        for wide in (False, True):
            code = words(*LOAD, *convert(WIDEN, 0, 256, wide), END)
            for start in range(0, 65536, 32):
                data = [v | ((v ^ 0xa59c) << 16) for v in range(start, start+32)]
                self.assertEqual(execute_wave32(code, global_data=words(*data)),
                                 tuple(widen(v) for v in data), (wide, start))

    def test_nearest_even_and_packed_toward_zero(self):
        # Independent bisected binary16 values, including underflow and
        # overflow thresholds, midpoint neighbors, infinities and NaNs.
        inputs = witnesses()
        code_pairs = [(words(*LOAD_TRIPLES, *convert(NARROW, 0, 260, wide), END),
                       words(*LOAD_TRIPLES, *pack(0, 260, 261, wide), END))
                      for wide in (False, True)]
        count = len(inputs)
        for start in range(0, count, 32):
            a = inputs[start:start+32]
            b = [inputs[(start+i+count//3)%count] for i in range(len(a))]
            data = data_for(list(zip(a,b,[0]*len(a)))+[(0,0,0)]*(32-len(a)))
            expected = tuple(narrow(v) for v in a)
            paired = tuple(packed(x,y) for x,y in zip(a,b))
            for scalar, pair in code_pairs:
                self.assertEqual(execute_wave32(scalar, global_data=data)[:len(a)], expected)
                self.assertEqual(execute_wave32(pair, global_data=data)[:len(a)], paired)
        # Exact boundary where the two rounding modes must disagree.
        self.assertEqual(narrow(0x477ff000), 0x7c00)
        self.assertEqual(narrow(0x477ff000,3), 0x7bff)

    def test_inline_values_and_ordinary_register_aliases(self):
        for wide in (False, True):
            for op, raw, expected in ((WIDEN, 0xdead3c00, 0x3f800000),
                                      (NARROW, 0x3fc00000, 0x3e00)):
                for src in (31, 255, 287):
                    prefix = (0xbe9f03ff, raw) if src == 31 else (
                        (unary(1,31,255),raw) if src == 287 else ())
                    suffix = (raw,) if src == 255 else ()
                    code = words(*prefix, *convert(op,31,src,wide), *suffix,
                                 unary(1,0,287), END)
                    self.assertEqual(execute_wave32(code), (expected,)*32)
                for selector, value in enumerate((0.5,-0.5,1.0,-1.0,2.0,-2.0,4.0,-4.0),240):
                    expect = bits32(value) if op == WIDEN else narrow(bits32(value))
                    self.assertEqual(execute_wave32(words(*convert(op,0,selector,wide),END)),
                                     (expect,)*32)
            for dst in (4,5,31):
                vals = [(bits32(i+0.75),bits32(31-i+0.25),0) for i in range(32)]
                code = words(*LOAD_TRIPLES,*pack(dst,260,261,wide),unary(1,0,256+dst),END)
                self.assertEqual(execute_wave32(code,global_data=data_for(vals)),
                                 tuple(packed(a,b) for a,b,_ in vals))
        for a,b,raw_a,raw_b in ((31,30,0x3f800001,0xc0010000),
                                (255,31,0xc0010000,0x3f800001),
                                (255,255,0xc0010000,0xc0010000)):
            code = words(0xbe9f03ff,0x3f800001,0xbe9e03ff,0xc0010000,
                         *pack(0,a,b,True),*((0xc0010000,) if 255 in (a,b) else ()),END)
            self.assertEqual(execute_wave32(code), (packed(raw_a,raw_b),)*32)

    def test_exec_vcc_and_scc_remain_independent(self):
        pairs = [(bits32(i+0.75),bits32(31-i+0.25),0x80000000+i) for i in range(32)]
        for wide in (False,True):
            for op in (NARROW,WIDEN,PACK):
                insn = pack(0,260,261,wide) if op == PACK else convert(op,0,260 if op==NARROW else 262,wide)
                calculated = [packed(a,b) if op==PACK else narrow(a) if op==NARROW else widen(c)
                              for a,b,c in pairs]
                for mask in (0,0xaaaaaaaa,0x80000001,0xffffffff):
                    # VCC and SCC set, then EXEC selects writes. Restore
                    # EXEC and use a branch and CNDMASK to observe both.
                    code = words(*LOAD_TRIPLES,0x7d8c00c1,0xbf008080,
                                 0xbefe03ff,mask,*insn,0xbefe03c1,
                                 0xbf850001,unary(1,0,128),0x02000080,END)
                    self.assertEqual(execute_wave32(code,global_data=data_for(pairs)),
                                     tuple(v if mask & 1<<i else i for i,v in enumerate(calculated)))

    def test_reject_modifiers_unused_operands_and_literal_targets(self):
        for op in (NARROW,WIDEN):
            for wide in (False,True):
                for dst,src in ((32,256),(0,288),(0,32),(0,249),(0,250)):
                    with self.assertRaises(WaveProgramError):
                        execute_wave32(words(*convert(op,dst,src,wide),END))
                with self.assertRaisesRegex(WaveProgramError,"literal"):
                    execute_wave32(words(*convert(op,0,255,wide)))
                with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                    execute_wave32(words(0xbf820000+(2 if wide else 1),*convert(op,0,255,wide),123,END))
            first,second = convert(op,0,256,True)
            for bit in range(8,16):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first|1<<bit,second,END))
            for bit in range(9,32):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first,second|1<<bit,END))
        first,second = pack(0,256,257,True)
        for bit in range(8,16):
            with self.assertRaises(WaveProgramError):
                execute_wave32(words(first|1<<bit,second,END))
        for bit in range(18,32):
            with self.assertRaises(WaveProgramError):
                execute_wave32(words(first,second|1<<bit,END))
        for code in (pack(32,256,257,False),pack(0,288,257,False),
                     pack(0,256,288,False),pack(0,249,257,True)):
            with self.assertRaises(WaveProgramError):
                execute_wave32(words(*code,END))

    def test_authored_shader_packs_and_unpacks_two_colour_channels(self):
        output, data_offset = TEXTURE_OFFSET+128, TEXTURE_OFFSET+512
        raw = [(bits32(i+0.75),bits32(31-i+0.25),0) for i in range(32)]
        expected = words(*(0xff000000 | i | ((31-i)<<8) for i in range(32)))
        for wide in (False,True):
            shader = [*LOAD_TRIPLES,*pack(3,260,261,wide),
                      vop2(22,4,144,3),*convert(WIDEN,3,259,wide),
                      *convert(WIDEN,4,260,wide),unary(7,3,259),
                      unary(7,4,260),vop2(26,4,136,4),vop2(28,0,259,4),
                      vop2(28,0,255,0),0xff000000,END]
            commands = [CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,
                        data_offset,512,CMD_SET_TEXTURE,output,32,1,
                        CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
            image = parse_pe(make_gpu_pe(commands))
            for backend in backends():
                cpu = create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
                try:
                    write_commands(cpu.memory,shader,TEXTURE_ADDRESS)
                    cpu.memory.write(VRAM_BASE+data_offset,data_for(raw))
                    cpu.run(100)
                    self.assertEqual(cpu.regs["rax"],1)
                    self.assertEqual(cpu.memory.read(VRAM_BASE+output,128),expected)
                    self.assertEqual(cpu.gpu.present()[:128],expected)
                finally:
                    if cpu.native_runner is not None:
                        cpu.native_runner.close()
