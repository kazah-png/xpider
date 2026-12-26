"""Both public gfx1030 global atomic address forms share the bounded window."""
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, make_memory, TEXTURE_OFFSET
from tests.test_rdna_carry import s_mov
from tests.test_rdna_global_atomic import OPS as DWORD_OPS, result as dword_result
from tests.test_rdna_global_atomic_x2 import OPS as QWORD_OPS, oracle as qword_result
from tests.test_rdna_global_compare_swap import LOAD, window, write_return
from tests.test_rdna_global_scalar_base import literal, transfer, vector
from tests.test_rdna_round import vop2
from tests.test_rdna_smem import pair
from tests.test_rdna_unary import words, END, MASK
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import GpuDevice, VRAM_BASE
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, execute_wave32_mutable, WaveProgramError

OPS = ([(4, op, alu) for op, alu in DWORD_OPS]
       + [(8, op, name) for op, name in QWORD_OPS]
       + [(4, 0xdcc48000, "cas"), (8, 0xdd448000, "cas")])


def atom(op, addr=31, base=30, displacement=0, data=4, dst=0, returning=False):
    return transfer(op | (0x10000 if returning else 0), addr=addr, base=base,
                    displacement=displacement, data=data, dst=dst)


def updated(width, alu, old, arg, comparison):
    if alu == "cas":
        return arg if old == comparison else old
    if width == 4:
        return dword_result(alu, old, arg)
    return qword_result(alu, old, arg)


class GlobalAtomicScalarBaseTests(unittest.TestCase):
    def test_all_operations_both_returns_with_masked_contending_lanes(self):
        rng = random.Random(0x64ba5e)
        for width, op, alu in OPS:
            for case in range(32):
                active = MASK if case < 2 else rng.getrandbits(32)
                # Independent base and immediate, including both signed extrema.
                displacement = (-2048 if case == 0 else 2047 if case == 1
                                else rng.randrange(-2048, 2048))
                first = 0x800 if case % 2 else 0x1000 - 32*width
                base = first - displacement
                registers = (0, 2, 30)[case % 3]
                offsets = [width*(lane if case < 2 else rng.randrange(5)) for lane in range(32)]
                addresses = [first + offset for offset in offsets]
                initial = {address: rng.getrandbits(width*8) for address in set(addresses)}
                ledger = dict(initial)
                args = []
                old_words = []
                for lane, address in enumerate(addresses):
                    old = ledger[address]
                    arg = rng.getrandbits(width*8)
                    comparison = old if lane % 2 else old ^ 1
                    args.append((arg, comparison))
                    old_words.append(old if active & (1 << lane) else 0)
                    if active & (1 << lane):
                        ledger[address] = updated(width, alu, old, arg, comparison)
                original = window(width, args, offsets, initial)
                for returning in (False, True):
                    expected = bytearray(original)
                    for address, value in ledger.items():
                        expected[address:address+width] = value.to_bytes(width, "little")
                    if returning:
                        for lane, value in enumerate(old_words):
                            start = 0x400 + 32*lane
                            expected[start:start+width] = value.to_bytes(width, "little")
                    code = words(*LOAD, *pair(registers, base), vector(31, 264),
                                 *s_mov(126, active),
                                 *atom(op, base=registers, displacement=displacement,
                                       dst=12 if returning else 0, returning=returning),
                                 0xbf8c3f70, *s_mov(126, MASK),
                                 *(write_return(width) if returning else ()), END)
                    actual = execute_wave32_mutable(code, global_data=original)
                    self.assertTrue(actual == expected, (width, alu, case, returning))

    def test_return_aliases_and_inactive_destination_halves(self):
        for width, op in ((4, 0xdcc88000), (8, 0xdd488000)):
            seed = 0xfedcba98 & ((1 << (width*8))-1)
            args = [(lane+1, 0) for lane in range(32)]
            offsets = [0]*32
            initial = {0x800: seed}
            original = window(width, args, offsets, initial)
            active = 0x80000005
            for dst in (4, 8, 32-width//4):
                expected = bytearray(original)
                running = seed
                for lane, (arg, _) in enumerate(args):
                    inactive = arg if dst == 4 else 0
                    old = running if active & (1 << lane) else inactive
                    if active & (1 << lane):
                        running += arg
                    start = 0x400 + 32*lane
                    expected[start:start+width] = old.to_bytes(width,"little")
                expected[0x800:0x800+width] = running.to_bytes(width,"little")
                code = words(*LOAD, *pair(30, 0x800), vector(31, 264),
                             *s_mov(126, active),
                             *atom(op, addr=8 if dst == 8 else 31, dst=dst, returning=True),
                             *s_mov(126, MASK), *write_return(width, dst), END)
                self.assertTrue(execute_wave32_mutable(code, global_data=original) == expected,
                                (width,dst))

    def test_full_address_sums_exact_bounds_and_empty_exec(self):
        for width, op in ((4, 0xdcc08000), (8, 0xdd408000)):
            original = bytes(2*width)
            # Only the final mathematical sum must be aligned.
            code = words(*pair(30, width+3), *literal(31, 1),
                         vector(4, 129), vector(5, 130), *s_mov(126, 1),
                         *atom(op, displacement=-4), END)
            expected = bytes(width) + (words(1,2)[:width])
            self.assertEqual(execute_wave32_mutable(code, global_data=original), expected)
            for base, offset, imm in ((0,0,-width), (0,1,0), (0,2*width,0),
                                      (1<<32,0,0), ((1<<64)-1,1,0),
                                      (1,MASK,0), (0,MASK,1)):
                prefix = (*pair(30,base), *literal(31,offset))
                with self.assertRaisesRegex(WaveProgramError, "global atomic address"):
                    execute_wave32_mutable(words(*prefix,*s_mov(126,1),
                        *atom(op,displacement=imm),END),global_data=original)
                self.assertEqual(execute_wave32_mutable(words(*prefix,*s_mov(126,0),
                    *atom(op,displacement=imm),END),global_data=original),original)

    def test_decode_checks_complete_groups_even_when_unreachable(self):
        original = bytes(8)
        for width, op, alu in OPS:
            count = width//4
            max_source = 32 - (2*count if alu == "cas" else count)
            for returning in (False,True):
                dst = 32-count if returning else 0
                first, second = atom(op,data=max_source,dst=dst,returning=returning)
                code = words(0xbf820002,first,second,END)
                self.assertEqual(execute_wave32_mutable(code,global_data=original),original)
                with self.assertRaisesRegex(WaveProgramError,"mutable"):
                    execute_wave32(code,global_data=original)
                for base in (1,31,32,106,126,128,253):
                    with self.assertRaises(WaveProgramError):
                        execute_wave32_mutable(words(0xbf820002,*atom(op,base=base),END),
                                               global_data=original)
                for bad in ((first,), (first|0x1000,second,END),
                            (first|0x20000,second,END), (0xbf820001,first,second,END),
                            (*atom(op,addr=32),END), (*atom(op,base=125),END),
                            (*atom(op,data=max_source+1),END),
                            (*atom(op,dst=dst+1,returning=returning),END)):
                    with self.assertRaises(WaveProgramError):
                        execute_wave32_mutable(words(*bad),global_data=original)

    def test_masks_and_late_failure_preserve_window(self):
        original = words(7,8)
        prefix = (*pair(30,4), vector(31,128), vector(4,129), *s_mov(126,3))
        good = words(*prefix,*atom(0xdcc88000),END)
        self.assertEqual(execute_wave32_mutable(good,global_data=original),words(7,10))
        # SCC/VCC and the active-lane mask remain independent of addressing.
        for width, op in ((4,0xdcc88000),(8,0xdd488000)):
            code=words(*pair(30,128),vop2(26,5,130,0),0x7d8e0080,0xbf068080,
                       *s_mov(126,0x80000000),vector(31,128),vector(3,129),
                       *atom(op,data=3,dst=8,returning=True),
                       *s_mov(126,MASK),0xbf840001,0x7e060291,0x02000680,
                       0xdc708000,0x007d0005,END)
            result=execute_wave32_mutable(code,global_data=bytes(128+width))
            self.assertEqual(result,words(*([17]*32),1,*([0] if width==8 else [])))
        fault = words(*prefix,*atom(0xdcc88000),
                      *atom(0xdcc88000,displacement=4),END)
        memory=make_memory(); gpu=GpuDevice(memory)
        memory.write(VRAM_BASE+0x4800,fault)
        memory.write(VRAM_BASE+TEXTURE_OFFSET,original)
        self.assertFalse(gpu.run_wave32_mutable(0x4800,len(fault)//4,
                                               TEXTURE_OFFSET,len(original)))
        self.assertEqual(memory.read(VRAM_BASE+TEXTURE_OFFSET,len(original)),original)

    def test_guest_draws_returned_scalar_base_atomic_values(self):
        code_offset=0x4800
        code=words(*pair(30,130),vector(31,130),vector(4,129),
                   *atom(0xdcc88000,displacement=-4,returning=True,dst=31),
                   0xbf8c3f70,vop2(26,5,130,0),*transfer(0xdc708000,addr=5,
                       base=30,displacement=-130,data=31),END)
        commands=[27,code_offset,len(code)//4,TEXTURE_OFFSET,132,
                  7,TEXTURE_OFFSET,32,1,8,0,0,32,1,3,111,0xffffffff]
        image=parse_pe(make_gpu_pe(commands))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.memory.write(VRAM_BASE+code_offset,code)
                cpu.memory.write(VRAM_BASE+TEXTURE_OFFSET,bytes(128)+words(0xff000000))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,111)
                self.assertEqual(cpu.gpu.present()[:128],words(*(0xff000000+i for i in range(32))))
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()
