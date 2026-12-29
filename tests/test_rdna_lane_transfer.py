"""Public GFX10 explicit lane reads/writes, independent of EXEC."""
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END, MASK
from tests.test_rdna_ternary import ternary
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import (execute_wave32, execute_wave32_grid,
                                 execute_wave32_workgroups, WaveProgramError)

READ,WRITE=864,865
LOAD=(0x34020082,0xDC308000,0x007D0001)


def transfer(op,dst,src,lane):
    return ternary(op,dst,src,lane,0)


def smov(reg,value):
    return (0xbe8003ff | (reg<<16),value)


class RDNARegisterLaneTests(unittest.TestCase):
    def test_published_bytes_and_seeded_lane_values(self):
        # LLVM 19.1.7 gfx10_asm_vop3.s and GFX10 TableGen opcodes.
        self.assertEqual(words(*transfer(READ,5,257,2)).hex(),"050060d701050000")
        self.assertEqual(words(*transfer(WRITE,5,128,2)).hex(),"050061d780040000")
        self.assertEqual(words(*transfer(READ,5,257,106)).hex(),"050060d701d50000")
        self.assertEqual(words(*transfer(WRITE,5,240,2)).hex(),"050061d7f0040000")
        rng=random.Random(0x1a4e32)
        for group in range(128):
            values=tuple(rng.getrandbits(32) for _ in range(32))
            for lane in range(32):
                selector=(rng.getrandbits(27)<<5)|lane
                value=rng.getrandbits(32)
                mask=rng.choice((0,MASK,0xa5a5a5a5,rng.getrandbits(32)))
                prefix=(*LOAD,*smov(2,selector),*smov(1,value),*smov(126,mask))
                read=words(*prefix,*transfer(READ,5,256,2),0xbefe03c1,unary(1,0,5),END)
                write=words(*prefix,*transfer(WRITE,0,1,2),END)
                self.assertEqual(execute_wave32(read,global_data=words(*values)),(values[lane],)*32)
                expected=list(values);expected[lane]=value
                self.assertEqual(execute_wave32(write,global_data=words(*values)),tuple(expected))

    def test_all_inline_selectors_and_aliased_scalar_destination(self):
        inputs=tuple(0xcafe0000+i for i in range(32))
        inline=[(128+i,i) for i in range(65)]+[(192+i,(-i)&MASK) for i in range(1,17)]
        inline += [(240,0x3f000000),(241,0xbf000000),(242,0x3f800000),(243,0xbf800000),
                   (244,0x40000000),(245,0xc0000000),(246,0x40800000),(247,0xc0800000)]
        for selector,value in inline:
            lane=value%32
            r=words(*LOAD,*transfer(READ,31,256,selector),unary(1,0,31),END)
            self.assertEqual(execute_wave32(r,global_data=words(*inputs)),(inputs[lane],)*32)
            w=words(*LOAD,*transfer(WRITE,0,selector,selector),END)
            expected=list(inputs);expected[lane]=value
            self.assertEqual(execute_wave32(w,global_data=words(*inputs)),tuple(expected))
        for lane in range(32):
            # The lane is read from the same scalar register which receives
            # the lane's data, and this result feeds another transfer.
            code=words(*LOAD,*smov(31,lane+0x1000),*transfer(READ,31,256,31),
                       *transfer(WRITE,0,31,159),END)
            adjusted=list(inputs);adjusted[31]=inputs[lane]
            self.assertEqual(execute_wave32(code,global_data=words(*inputs)),tuple(adjusted))

    def test_exec_vcc_scc_snapshots_and_high_vector_register(self):
        for mask in (0,0x80000001,0x55555555,MASK):
            data=tuple(0x10000 + i for i in range(32))
            # Set VCC=all and SCC=1, copy v0 to v31, switch EXEC, read
            # inactive lane 31 using VCC's low five bits, then write the
            # exact EXEC word to lane 1 even if that lane is inactive.
            code=words(*LOAD,unary(1,31,256),0x7d8c00c1,0xbf008080,
                       *smov(126,mask),*transfer(READ,5,287,106),
                       *transfer(WRITE,31,126,129),
                       unary(1,31,5), # ordinary MOV overwrites only active lanes
                       0xbefe03c1,0xbf850001,unary(1,31,128),
                       unary(1,0,287),0x02000080,END)
            expected=list(data);expected[1]=mask
            for lane in range(32):
                if mask&1<<lane:expected[lane]=data[31]
            self.assertEqual(execute_wave32(code,global_data=words(*data)),tuple(expected))
            # A separate write using VCC as both uniform selector and data.
            code=words(0x7d8c00c1,*smov(126,mask),*transfer(WRITE,0,106,106),END)
            self.assertEqual(execute_wave32(code),tuple(range(31))+(MASK,))

    def test_reserved_selectors_modifiers_and_branch_boundaries(self):
        for op,src,lane in ((READ,257,2),(WRITE,1,2)):
            first,second=transfer(op,5,src,lane)
            for bit in range(8,16):
                with self.assertRaises(WaveProgramError):execute_wave32(words(first|1<<bit,second,END))
            for bit in range(18,32):
                with self.assertRaises(WaveProgramError):execute_wave32(words(first,second|1<<bit,END))
            for invalid in (32,107,124,125,126,249,255,256,288):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*transfer(op,5,src,invalid),END))
            self.assertRaises(WaveProgramError,execute_wave32,words(*transfer(op,32,src,lane),END))
            with self.assertRaisesRegex(WaveProgramError,"operand word"):execute_wave32(words(first))
            with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                execute_wave32(words(0xbf820001,first,second,END))
        for src in (0,31,128,255,288,124,106):
            with self.assertRaises(WaveProgramError):execute_wave32(words(*transfer(READ,0,src,2),END))
        for src in (32,107,124,125,249,255,256,288):
            with self.assertRaises(WaveProgramError):execute_wave32(words(*transfer(WRITE,0,src,2),END))

    def test_isolated_grid_and_multiwave_barrier_registers(self):
        grid=words(*smov(126,0),*transfer(WRITE,0,6,6),*transfer(READ,5,256,6),
                   *transfer(WRITE,0,5,159),END)
        # Each isolated wave writes its group ID to lane 31. No writes
        # from other groups can leak into the initial lane register.
        self.assertEqual(execute_wave32_grid(grid,8,2,2),
                         tuple(x for g in range(32) for x in (*range(31),g)))
        workgroups=words(*smov(126,0),*transfer(WRITE,0,9,7),0xbf8a0000,
                         *transfer(READ,5,256,7),*transfer(WRITE,0,5,159),END)
        expected=[]
        for _group in range(4):
            for wave in range(8):
                lanes=list(range(32));lanes[wave]=lanes[31]=wave*32
                expected.extend(lanes)
        self.assertEqual(execute_wave32_workgroups(workgroups,2,2,1,8),tuple(expected))


class RDNARegisterLaneGuestTests(unittest.TestCase):
    def test_authored_texture_from_inactive_register_lane_transfers(self):
        output,data_offset=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        shader=[*LOAD,*smov(126,0),*transfer(READ,5,256,133),
                *transfer(WRITE,0,5,159),*transfer(READ,31,256,159),
                *transfer(WRITE,0,31,128),0xbefe03c1,0x380000ff,0xff000000,END]
        raw=[(i*7)<<8|i for i in range(32)]
        want=raw.copy();want[0]=want[31]=raw[5]
        expected=words(*(v|0xff000000 for v in want))
        commands=[CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,data_offset,128,
                  CMD_SET_TEXTURE,output,32,1,CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        for backend in backends():
            cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                              return_from_entry=True,gpu=True,backend=backend)
            try:
                write_commands(cpu.memory,shader,TEXTURE_ADDRESS)
                cpu.memory.write(VRAM_BASE+data_offset,words(*raw))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.memory.read(VRAM_BASE+output,128),expected)
                self.assertEqual(cpu.gpu.present()[:128],expected)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
