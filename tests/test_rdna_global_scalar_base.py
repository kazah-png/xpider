"""Checked gfx1030 scalar-base global transfers, not physical addresses."""
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_carry import s_mov
from tests.test_rdna_round import vop2
from tests.test_rdna_smem import pair
from tests.test_rdna_wave_scalar import binary, compare, words, END, MASK
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_DRAW_TEXTURED_QUAD, CMD_END, CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
    GpuDevice, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, execute_wave32_mutable, WaveProgramError

LOADS = ((0xdc208000, 1, False), (0xdc248000, 1, True),
         (0xdc288000, 2, False), (0xdc2c8000, 2, True),
         (0xdc308000, 4, False), (0xdc348000, 8, False),
         (0xdc3c8000, 12, False), (0xdc388000, 16, False))
STORES = ((0xdc608000, 1), (0xdc688000, 2), (0xdc708000, 4),
          (0xdc748000, 8), (0xdc7c8000, 12), (0xdc788000, 16))


def transfer(op, addr=31, base=30, displacement=0, data=0, dst=0):
    return op | (displacement & 0xfff), addr | data << 8 | base << 16 | dst << 24


def vector(dst, selector):
    return 0x7e000200 | dst << 17 | selector


def literal(dst, value):
    return vector(dst, 255), value


class GlobalScalarBaseTests(unittest.TestCase):
    def test_load_all_widths_and_active_lanes_against_byte_ledger(self):
        rng = random.Random(0xB453)
        data = rng.randbytes(65536)
        for op, width, signed in LOADS:
            element = min(width, 4)
            count = width // element
            stride = 1 << (width - 1).bit_length()
            for case in range(64):
                mask = MASK if case < 2 else rng.getrandbits(32)
                # Select displacement independently of alignment; only the
                # sum is aligned. Include the first and exact last records.
                first = (0 if case == 0 else len(data)-31*stride-width if case == 1
                         else rng.randrange((len(data)-31*stride-width)//element+1)*element)
                displacement = (-2048 if case == 0 else 2047 if case == 1
                                else rng.randrange(-2048, min(first, 2047)+1))
                base = first - displacement
                saddr = (0, 2, 30)[case % 3]
                dst = 32 - count if case % 2 else 4
                prefix = (*pair(saddr, base),
                          *(vector(dst+i, 170) for i in range(count)),
                          vop2(26, 31, 128+stride.bit_length()-1, 0),
                          *s_mov(126, mask), *transfer(op, base=saddr, displacement=displacement, dst=dst),
                          0xbf8c3f70, *s_mov(126, MASK))
                for i in range(count):
                    expected = []
                    for lane in range(32):
                        start = first + stride*lane + i*element
                        entry = int.from_bytes(data[start:start+element], "little", signed=signed) & MASK
                        expected.append(entry if mask & (1 << lane)
                                        else lane*stride if dst+i == 31 else 42)
                    self.assertEqual(execute_wave32(words(*prefix, vector(0, 256+dst+i), END),
                                                    global_data=data), tuple(expected))

    def test_store_all_widths_with_guard_bytes_and_no_mutation_of_input(self):
        rng = random.Random(0x57023)
        for op, width in STORES:
            element = min(width, 4)
            count = width // element
            stride = 1 << (width - 1).bit_length()
            for case in range(64):
                mask = MASK if case == 0 else rng.getrandbits(32)
                first = rng.randrange(1024, 2048)//element*element
                displacement = rng.randrange(-2048, first+1)
                base = first-displacement
                original = rng.randbytes(4096)
                expected = bytearray(original)
                dst = 32-count if case % 2 else 4
                values = [rng.getrandbits(32) for i in range(count)]
                prefix = [*pair(30, base)]
                for i, val in enumerate(values):
                    prefix += [vop2(37, dst+i, 255, 0), val]  # low word + lane
                prefix += [vop2(26, 31, 128+stride.bit_length()-1, 0), *s_mov(126, mask),
                           *transfer(op, displacement=displacement, data=dst), END]
                for lane in range(32):
                    if mask & (1 << lane):
                        for i, val in enumerate(values):
                            start = first + lane*stride + i*element
                            datum = lane*stride if dst+i == 31 else val+lane
                            expected[start:start+element] = (datum % (1 << (8*element))).to_bytes(element, "little")
                self.assertEqual(execute_wave32_mutable(words(*prefix), global_data=original), bytes(expected))

    def test_exact_bounds_unsigned_offset_and_empty_exec(self):
        data = words(0x11223344)
        load, store = LOADS[4][0], STORES[2][0]
        # Base may compensate a negative immediate; the low bits of the
        # individual components are not rounded away.
        code = words(*pair(30, 3), *literal(31, 1), *transfer(load, displacement=-4), END)
        self.assertEqual(execute_wave32(code, global_data=data), (0x11223344,)*32)
        for base, offset, imm in ((0,0,-4), (0,1,0), (0,4,0),
                                  (1<<32,0,0), ((1<<64)-1,1,0),
                                  (1, MASK, 0), (0, MASK, 1)):
            for op, run in ((load, execute_wave32), (store, execute_wave32_mutable)):
                prefix = (*pair(30, base), *literal(31, offset), *s_mov(126, 1),
                          *transfer(op, displacement=imm))
                with self.assertRaises(WaveProgramError):
                    run(words(*prefix, END), global_data=data)
                empty = words(*pair(30, base), *literal(31, offset), *s_mov(126, 0),
                              *transfer(op, displacement=imm), END)
                self.assertEqual(run(empty, global_data=data),
                                 tuple(range(32)) if op == load else data)

    def test_invalid_operands_and_inactive_window_requirements(self):
        for op, width in [(o,w) for o,w,_ in LOADS]+list(STORES):
            for bad in (1, 31, 32, 106, 126, 128, 253):
                code = words(*s_mov(126, 0), *transfer(op, base=bad), END)
                with self.assertRaises(WaveProgramError):
                    execute_wave32_mutable(code, global_data=bytes(64))
            first, second = transfer(op)
            for code in (words(first), words(first|0x1000, second, END),
                         words(0xbf820001, first, second, END),
                         words(*transfer(op, addr=32), END)):
                with self.assertRaises(WaveProgramError):
                    execute_wave32_mutable(code, global_data=bytes(64))
            with self.assertRaises(WaveProgramError):
                execute_wave32(words(0xbf820002, first, second, END))
            if width > 4:
                store = op >= 0xdc600000
                bad = transfer(op, data=31 if store else 0, dst=0 if store else 31)
                with self.assertRaises(WaveProgramError):
                    execute_wave32_mutable(words(*bad, END), global_data=bytes(64))
            if op >= 0xdc600000:
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(0xbf820002, first, second, END), global_data=bytes(64))

    def test_visibility_collision_masks_and_rollback(self):
        data = words(7, 8, 9)
        prefix = (*pair(30, 4), *s_mov(126, 1), vector(31, 128), vector(3, 170),
                  compare(0,128,128), 0x7d8c00c1,
                  *transfer(STORES[2][0], data=3),
                  *transfer(LOADS[4][0], dst=2),
                  *transfer(STORES[2][0], data=2, displacement=4))
        self.assertEqual(execute_wave32_mutable(words(*prefix, END), global_data=data), words(7,42,42))
        # Restore EXEC only after each load: SCC and VCC must survive,
        # and the inactive destination must retain its old lane value.
        for saved_scc in (0,1):
            setup = (*pair(30,4), vector(31,128), vector(2,170),
                     compare(0,128,128+int(not saved_scc)), 0x7d8c00c1,
                     *s_mov(126,1), *transfer(LOADS[4][0],dst=2),
                     binary(10,6,129,128), 0xbe87036a, *s_mov(126,MASK))
            for reg, expected in ((2,(8,)+ (42,)*31), (6,(saved_scc,)*32), (7,(MASK,)*32)):
                self.assertEqual(execute_wave32(words(*setup,vector(0,reg if reg != 2 else 258),END),
                                                global_data=data),expected)
        # Ordinary stores may not overlap, including partial multiword
        # records. Any late failure preserves the source window in VRAM.
        for op, width in STORES:
            overlap = words(*pair(30, 0), *s_mov(126, 3),
                            *transfer(op), END)
            with self.assertRaisesRegex(WaveProgramError, "conflicting"):
                execute_wave32_mutable(overlap, global_data=bytes(64))
        for op,width in STORES[3:]:
            overlap = words(*pair(30,0), vop2(26,31,130,0), *s_mov(126,3),
                            *transfer(op), END)
            with self.assertRaisesRegex(WaveProgramError, "conflicting"):
                execute_wave32_mutable(overlap,global_data=bytes(64))
        mem = Memory(); mem.map(VRAM_BASE, VRAM_SIZE, "rw")
        gpu = GpuDevice(mem)
        fault = words(*prefix, *transfer(STORES[2][0], data=2, displacement=8), END)
        mem.write(VRAM_BASE+0x10000, fault); mem.write(VRAM_BASE+0x20000, data)
        self.assertFalse(gpu.run_wave32_mutable(0x10000,len(fault)//4,0x20000,len(data)))
        self.assertEqual(mem.read(VRAM_BASE+0x20000,len(data)),data)

    def test_guest_draw_uses_scalar_base_and_lane_offset(self):
        palette = words(*[0xff123400+i for i in range(33)])
        shader = words(*pair(30, 8), vop2(26,31,130,0),
                       *transfer(LOADS[4][0], displacement=-4), END)
        out, data_at = TEXTURE_OFFSET+128, TEXTURE_OFFSET+512
        commands = [CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader)//4,out,data_at,len(palette),
                    CMD_SET_TEXTURE,out,32,1,CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        image = parse_pe(make_gpu_pe(commands))
        for backend in backends():
            cpu = create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.memory.write(TEXTURE_ADDRESS,shader)
                cpu.memory.write(VRAM_BASE+data_at,palette)
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.present()[:128],palette[4:])
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
