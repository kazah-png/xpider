"""Contiguous 64/96/128-bit public gfx1030 LDS transfers."""
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import (make_gpu_pe, make_memory, write_commands,
                            TEXTURE_OFFSET, TEXTURE_ADDRESS)
from tests.test_rdna_unary import words, END, MASK
from tests.test_rdna_round import vop2
from tests.test_rdna_lds_atomic import LOAD, ds, mov, data_for
from tests.test_rdna_lds_pairs import setconst
from xpider_emu.gpu import (GpuDevice, CMD_RUN_WAVE32, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

FORMS = ((77, 118, 2), (222, 254, 3), (223, 255, 4))


class LDSWideTests(unittest.TestCase):
    def test_seeded_multidword_transfers_match_byte_ledger_and_narrow_loads(self):
        rng = random.Random(0xB96128)
        for wr, rd, count in FORMS:
            for n in range(32):
                mask = MASK if not n else rng.getrandbits(32)
                offset = 4 * rng.randrange(0, 896)
                records = [[rng.getrandbits(32) for _ in range(4)] for lane in range(32)]
                data = data_for(records)
                prefix = [*LOAD, vop2(26, 1, 132, 0), 0xBEFE03FF, mask,
                          *ds(wr, 1, 4, offset=offset), 0xBEFE03C1]
                ledger = bytearray(4096)
                for lane, record in enumerate(records):
                    if mask & (1 << lane):
                        start = lane * 16 + offset
                        ledger[start:start + count * 4] = words(*record[:count])
                for j in range(count):
                    expected = tuple(int.from_bytes(
                        ledger[lane * 16 + offset + j * 4:lane * 16 + offset + j * 4 + 4],
                        "little") for lane in range(32))
                    wide = words(*prefix, *ds(rd, 1, dst=8, offset=offset), mov(0, 8+j), END)
                    narrow = words(*prefix, *ds(54, 1, dst=0, offset=offset+4*j), END)
                    self.assertEqual(execute_wave32(wide, global_data=data), expected)
                    self.assertEqual(execute_wave32(narrow, global_data=data), expected)

    def test_single_dword_stores_then_wide_reads_with_address_alias(self):
        for wr, rd, count in FORMS:
            data = data_for([(7, 8, 9, 10)] * 32)
            prefix = [*LOAD, vop2(26, 1, 132, 0)]
            for j in range(count):
                prefix.extend(ds(13, 1, 4+j, offset=4*j))
            for dst in (1, 4, 32-count):
                for j in range(count):
                    code = words(*prefix, 0xBEFE03FF, 0x80000005,
                                 *ds(rd, 1, dst=dst), 0xBEFE03C1, mov(0, dst+j), END)
                    expected = tuple(7+j if 0x80000005 & (1 << lane) else
                                     lane*16 if dst+j == 1 else
                                     dst+j+3 if 4 <= dst+j <= 7 else 0
                                     for lane in range(32))
                    self.assertEqual(execute_wave32(code, global_data=data), expected)

    def test_exact_end_and_unsigned_byte_offset(self):
        for wr, rd, count in FORMS:
            records = (0x12345678, 0xABCDEF01, 0x19384756, 0xFECDBA90)
            prefix = [0xBEFE0381, *setconst(1, 4096-count*4-0x104)]
            for j, value in enumerate(records):
                prefix.extend(setconst(4+j, value))
            prefix += [*ds(wr, 1, 4, offset=0x104), 0xBEFE03C1,
                       *setconst(1, 4096-count*4)]
            for j in range(count):
                code = words(*prefix, *ds(rd, 1, dst=8), mov(0, 8+j), END)
                self.assertEqual(execute_wave32(code), (records[j],)*32)
            code = words(*prefix, *setconst(1, 0), *ds(58, 1, dst=0, offset=4095), END)
            self.assertEqual(execute_wave32(code), (records[count-1] >> 24,)*32)

    def test_span_alignment_overlap_and_empty_exec(self):
        for wr, rd, count in FORMS:
            for op in (wr, rd):
                args = dict(data=4) if op == wr else dict(dst=8)
                for base in (1, 4096-count*4+4, 0xffffffff):
                    with self.assertRaisesRegex(WaveProgramError, "LDS address"):
                        execute_wave32(words(*setconst(1, base), *ds(op, 1, **args), END))
                self.assertEqual(execute_wave32(words(0xBEFE0380, *setconst(1, 0xffffffff),
                                      *ds(op, 1, offset=65535, **args), END)), tuple(range(32)))
            # Starts are distinct and dword aligned, but intervals overlap.
            with self.assertRaisesRegex(WaveProgramError, "conflicting"):
                execute_wave32(words(vop2(26, 1, 130, 0), 0xBEFE0383, *ds(wr, 1, 4), END))
            with self.assertRaisesRegex(WaveProgramError, "conflicting"):
                execute_wave32(words(*ds(wr, 1, 4), END))
            # Overlapping reads are legal, including multiple readers of one span.
            self.assertEqual(execute_wave32(words(*ds(rd, 1, dst=0), END)), (0,)*32)

    def test_bad_operand_groups_and_branches(self):
        for wr, rd, count in FORMS:
            for op in (wr, rd):
                first, second = ds(op, 1, data=4) if op == wr else ds(op, 1, dst=8)
                bad = [(first,), (first|0x10000, second, END),
                       (first|0x20000, second, END), (first, (second & ~255)|32, END),
                       (first, second|0x10000, END), (0xBF820001, first, second, END)]
                if op == wr:
                    bad += [(first, (second & ~0xFF00)|((33-count)<<8), END),
                            (first, second|0x01000000, END)]
                else:
                    bad += [(first, (second & 0xFFFFFF)|((33-count)<<24), END),
                            (first, second|0x100, END)]
                for case in bad:
                    with self.assertRaises(WaveProgramError):
                        execute_wave32(words(*case))
                self.assertEqual(execute_wave32(words(0xBF820002, first, second, END)),
                                 tuple(range(32)))

    def test_flags_and_failed_wave_publication(self):
        for wr, rd, count in FORMS:
            code = words(0x7d8e0080, 0xbf068080, 0xbefe03ff, 0x80000000,
                         *setconst(1, 0), *setconst(4, 17), *ds(wr, 1, 4),
                         *ds(rd, 1, dst=8), mov(0, 8), 0xbefe03c1,
                         0xbf840001, 0x7e060291, 0x02000680, END)
            self.assertEqual(execute_wave32(code), (17,)*32)
            mem = make_memory()
            gpu = GpuDevice(mem)
            out = TEXTURE_OFFSET + 128
            wave = [vop2(26, 1, 132, 0), *ds(wr, 1, 4),
                    *setconst(2, 4096-16*30), vop2(37, 1, 258, 1),
                    *ds(rd, 1, dst=0), END]
            write_commands(mem, wave, TEXTURE_ADDRESS)
            mem.write(VRAM_BASE+out, b"\xa5"*128)
            self.assertFalse(gpu.run_wave32(TEXTURE_OFFSET, len(wave), out))
            self.assertEqual(mem.read(VRAM_BASE+out, 128), b"\xa5"*128)


class WideGuestTests(unittest.TestCase):
    def test_guest_draws_last_dword_from_contiguous_record(self):
        output = TEXTURE_OFFSET+128
        wave = [vop2(26, 1, 132, 0), *setconst(7, 0xff000000),
                vop2(28, 7, 263, 0), *ds(223, 1, 4),
                *ds(255, 1, dst=8), mov(0, 11), END]
        commands = [CMD_RUN_WAVE32, TEXTURE_OFFSET, len(wave), output,
                    CMD_SET_TEXTURE, output, 32, 1, CMD_DRAW_TEXTURED_QUAD, 0, 0, 32, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)), return_from_entry=True, gpu=True)
        write_commands(cpu.memory, wave, TEXTURE_ADDRESS)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        expected = words(*(0xff000000|i for i in range(32)))
        self.assertEqual(cpu.memory.read(VRAM_BASE+output, 128), expected)
        self.assertEqual(cpu.gpu.present()[:128], expected)
