"""Public gfx1030 dword masked OR, compare/store and exchange."""
import itertools
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import (make_gpu_pe, make_memory, write_commands,
                            TEXTURE_OFFSET, TEXTURE_ADDRESS)
from tests.test_rdna_unary import words, END, MASK
from tests.test_rdna_round import vop2
from tests.test_rdna_lds_atomic import LOAD, data_for, mov
from xpider_emu.gpu import (GpuDevice, CMD_RUN_WAVE32, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

OPS = (12, 16, 44, 45, 48)
TWO = (12, 16, 44, 48)


def ds(op, addr, data=0, data2=0, dst=0, offset=0):
    return 0xD8000000 | op << 18 | offset, addr | data << 8 | data2 << 16 | dst << 24


def ref(op, old, a, b):
    if op in (12, 44):
        return int("".join(str(int(y == "1" or (x == "1" and m == "0")))
                           for x, m, y in zip(f"{old:032b}", f"{a:032b}", f"{b:032b}")), 2)
    if op == 45:
        return a
    return b if old == a else old


class ExchangeTests(unittest.TestCase):
    def test_disjoint_operations_and_old_values_against_bit_oracle(self):
        edges = (0, 1, 0x55555555, 0xaaaaaaaa, 0x7fffffff, 0x80000000, MASK, 0x12345678)
        triples = list(itertools.product(edges, repeat=3))
        rng = random.Random(390)
        for i in range(512):
            old = rng.getrandbits(32)
            triples.append((old, old if i % 2 else rng.getrandbits(32), rng.getrandbits(32)))
        for start in range(0, len(triples), 32):
            batch = triples[start:start+32]
            data = data_for([(old, a, b, i*4) for i, (old, a, b) in enumerate(batch)])
            prefix = (*LOAD, *ds(13, 7, 4, offset=0x100))
            for op in OPS:
                atom = ds(op, 7, 5, 6 if op in TWO else 0, 8 if op >= 32 else 0, 0x100)
                actual = execute_wave32(words(*prefix, *atom, *ds(54, 7, dst=0, offset=0x100), END),
                                        global_data=data)
                self.assertEqual(actual, tuple(ref(op, *row) for row in batch), (op, start))
                code = words(*prefix, *atom, mov(0, 8) if op >= 32 else mov(0, 0), END)
                self.assertEqual(execute_wave32(code, global_data=data),
                                 tuple(row[0] for row in batch) if op >= 32 else tuple(range(32)))

    def test_contending_lanes_preserve_cas_failure_and_old_value_order(self):
        rng = random.Random(0xD8)
        for op in OPS:
            for n in range(48):
                mask = MASK if n == 0 else rng.getrandbits(32)
                ledger = [0]*4
                records, old_values = [], []
                for i in range(32):
                    addr = rng.randrange(4)
                    # Compare against the ledger on alternate lanes or deliberately miss.
                    a = ledger[addr] if i % 2 else (ledger[addr] ^ MASK)
                    if op in (12, 44, 45):
                        a = rng.getrandbits(32)
                    b = rng.getrandbits(32)
                    records.append((a, b, addr*4, 0xdeadbeef))
                    old_values.append(ledger[addr] if mask & (1<<i) else 0xdeadbeef)
                    if mask & (1<<i):
                        ledger[addr] = ref(op, ledger[addr], a, b)
                data = data_for(records)
                atom = ds(op, 6, 4, 5 if op in TWO else 0, 7 if op >= 32 else 0, 0x104)
                prefix = (*LOAD, 0xBEFE03FF, mask, *atom, 0xBEFE03C1)
                code = words(*prefix, *ds(54, 6, dst=0, offset=0x104), END)
                self.assertEqual(execute_wave32(code, global_data=data),
                                 tuple(ledger[row[2]//4] for row in records))
                if op >= 32:
                    self.assertEqual(execute_wave32(words(*prefix, mov(0, 7), END),
                                                    global_data=data), tuple(old_values))

    def test_return_aliases_and_inactive_lanes(self):
        data = data_for([(0, i+1, 4, 0xdeadbeef) for i in range(32)])
        mask = 0x80000005
        for op in (44,45,48):
            for dst in (4,5,6,31):
                atom = ds(op,6,4,5 if op in TWO else 0,dst)
                prefix = (*LOAD, 0xBEFE03FF, mask, *atom, 0xBEFE03C1)
                expected = ([0]*32 if dst == 4 or dst == 31 else
                            list(range(1,33)) if dst == 5 else [4]*32)
                prior = 0
                for i in (0,2,31):
                    expected[i] = prior
                    prior = ref(op, prior, 0, i+1)
                self.assertEqual(execute_wave32(words(*prefix,mov(0,dst),END),
                                                global_data=data),tuple(expected))

    def test_comparison_mask_interoperation_and_bounds(self):
        prefix = (0xBEFE0381, 0x7E020280, 0x7E0402FF, 0x12345678,
                  *ds(13,1,2,offset=4092), 0x7E0602FF, 0x87654321)
        # Compare equals; swap unchanged bits and then OR a bit outside the clear mask.
        code = words(*prefix,*ds(16,1,2,3,offset=4092),
                     0x7E0402FF,0x0000ffff,0x7E0602FF,0x10000080,
                     *ds(12,1,2,3,offset=4092),0xBEFE03C1,*ds(54,1,dst=0,offset=4092),END)
        self.assertEqual(execute_wave32(code),(0x97650080,)*32)
        for op in OPS:
            for address in (4096,4093,1,0xfffffffc):
                code = words(0x7E0202FF,address,*ds(op,1,0,0,0,4 if address==0xfffffffc else 0),END)
                with self.assertRaisesRegex(WaveProgramError,"LDS address"):
                    execute_wave32(code)

    def test_strict_operands_and_instruction_boundaries(self):
        for op in OPS:
            first, second = ds(op,1,2,3 if op in TWO else 0,4 if op>=32 else 0,0x100)
            for bad in ((first,), (first|0x10000,second,END),(first|0x20000,second,END),
                        (first,(second&~255)|32,END),
                        (first,(second&~0xff00)|0x2000,END),
                        (first,(second&~0xff0000)|0x200000,END),
                        (first,(second&0xffffff)|0x20000000,END),
                        (0xBF820001,first,second,END)):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*bad))
            self.assertEqual(execute_wave32(words(0xBF820002,first,second,END)),tuple(range(32)))
            if op <32:
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first,second|0x01000000,END))
        with self.assertRaises(WaveProgramError):
            execute_wave32(words(*ds(45,1,2,3,4),END))

    def test_late_invalid_wave_keeps_previous_vram(self):
        mem=make_memory()
        gpu=GpuDevice(mem)
        out=TEXTURE_OFFSET+128
        wave=[0x7E020280,0x7E040281,*ds(45,1,2,dst=8),vop2(26,1,130,0),
              *ds(48,1,2,2,0,4000),END]
        before=b"\xa5"*128
        write_commands(mem,wave,TEXTURE_ADDRESS)
        mem.write(VRAM_BASE+out,before)
        self.assertFalse(gpu.run_wave32(TEXTURE_OFFSET,len(wave),out))
        self.assertEqual(mem.read(VRAM_BASE+out,128),before)


class ExchangeGuestTests(unittest.TestCase):
    def test_guest_draws_previous_exchange_values(self):
        output=TEXTURE_OFFSET+128
        # Each active lane exchanges its index+1 with one LDS dword.
        wave=[0x7E020280,vop2(37,2,129,0),*ds(45,1,2,dst=0),
              0xBF8CC07F,0x380000FF,0xff000000,END]
        commands=[CMD_RUN_WAVE32,TEXTURE_OFFSET,len(wave),output,
                  CMD_SET_TEXTURE,output,32,1,CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,gpu=True)
        write_commands(cpu.memory,wave,TEXTURE_ADDRESS)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"],1)
        expected=words(*(0xff000000|i for i in range(32)))
        self.assertEqual(cpu.memory.read(VRAM_BASE+output,128),expected)
        self.assertEqual(cpu.gpu.present()[:128],expected)
