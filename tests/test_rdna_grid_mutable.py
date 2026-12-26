"""Sequential shared mutable wave grids, with whole-dispatch rollback."""
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands
from tests.test_gpu_resolve import COMMANDS, memory
from tests.test_rdna_global_scalar_base import transfer, vector
from tests.test_rdna_wave_scalar import binary, compare, words, END, MASK
from tests.test_rdna_round import vop2
from tests.test_rdna_lds_atomic import ds
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_DRAW_TEXTURED_QUAD, CMD_END, CMD_FENCE, CMD_RUN_WAVE32_GRID_MUTABLE,
    CMD_SET_TEXTURE, CommandRing, GpuDevice, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32_grid_mutable, WaveProgramError

CODE, DATA = 0x10000, 0x30000
# Each group reads the common first row, increments it by its flat ID+1,
# writes it back, then saves that group's reached state in its own row.
PREFIX = (vop2(26,1,130,0), *transfer(0xdc308000,1,10,dst=2), 0xbf8c3f70,
          binary(0,8,6,129), vop2(37,2,8,2),
          *transfer(0xdc708000,1,10,data=2))
PROGRAM = (*PREFIX, binary(30,8,8,135),
           *transfer(0xdc708000,1,8,data=2), END)


class MutableGridTests(unittest.TestCase):
    def test_group_order_and_visibility_against_independent_ledger(self):
        rng = random.Random(0x8856)
        for dims in ((1,1,1),(3,2,2),(4,4,4),(1,64,1),(1,1,64)):
            n = dims[0]*dims[1]*dims[2]
            initial = [rng.getrandbits(32) for _ in range((n+1)*32)]
            expected = initial.copy()
            for group in range(n):
                for lane in range(32):
                    expected[lane] = (expected[lane]+group+1)&MASK
                    expected[(group+1)*32+lane] = expected[lane]
            data = words(*initial)
            actual = execute_wave32_grid_mutable(words(*PROGRAM),*dims,global_data=data)
            self.assertEqual(actual,words(*expected))
            mem = memory()
            gpu = GpuDevice(mem)
            mem.write(VRAM_BASE+CODE,words(*PROGRAM))
            mem.write(VRAM_BASE+DATA,data+b"edge")
            self.assertTrue(gpu.run_wave32_grid_mutable(CODE,len(PROGRAM),*dims,DATA,len(data)))
            self.assertEqual(mem.read(VRAM_BASE+DATA,len(data)+4),actual+b"edge")

    def test_fresh_group_lds_and_registers_but_shared_global_bytes(self):
        # Read zeroed LDS into v2, increment and write it. Read it back,
        # add the previously published global byte pattern and store.
        # If LDS leaked between groups, increments would be triangular.
        code = words(vop2(26,1,130,0),*ds(54,1,dst=2),0xbf8cc07f,
                     vop2(37,2,129,2),*ds(13,1,2),0xbf8cc07f,
                     *transfer(0xdc308000,1,10,dst=3),0xbf8c3f70,
                     vop2(37,3,258,3),vop2(37,3,7,3),
                     *transfer(0xdc708000,1,10,data=3),
                     binary(0,7,7,129),END)
        original = words(*range(32))
        self.assertEqual(execute_wave32_grid_mutable(code,2,3,4,global_data=original),
                         words(*(v+24 for v in range(32))))

    def test_atomic_contended_group_updates(self):
        # All 32 lanes add one at the same dword. The shared private
        # window must contain every group's contribution.
        code = words(vector(1,128),vector(2,129),
                     *transfer(0xdcc88000,1,10,data=2),END)
        for n in (1,2,7,64):
            original = words(0xfffffff0,0xdeadbeef)
            expected = words((0xfffffff0+32*n)&MASK,0xdeadbeef)
            self.assertEqual(execute_wave32_grid_mutable(code,n,1,1,global_data=original),expected)

    def test_late_group_error_rolls_back_whole_window(self):
        loop = (*PREFIX,compare(6,6,131),0xbf85ffff,END)
        # The common store succeeds even in the final group, before
        # the group-specific write exceeds the deliberately short window.
        for code,data in ((PROGRAM,words(*range(128))),
                          (loop,words(*range(160)))):
            mem = memory()
            gpu = GpuDevice(mem)
            mem.write(VRAM_BASE+CODE,words(*code))
            mem.write(VRAM_BASE+DATA,data)
            self.assertTrue(gpu.run_wave32_grid_mutable(CODE,len(code),3,1,1,DATA,len(data)))
            mem.write(VRAM_BASE+DATA,data)
            with self.assertRaises(WaveProgramError):
                execute_wave32_grid_mutable(words(*code),4,1,1,global_data=data)
            self.assertFalse(gpu.run_wave32_grid_mutable(CODE,len(code),4,1,1,DATA,len(data)))
            self.assertEqual(mem.read(VRAM_BASE+DATA,len(data)),data)

    def test_packet_validation_exact_window_and_wrapped_retry(self):
        code = words(*PREFIX,END)
        out = VRAM_SIZE-128
        for length,perms in ((127,"rw"),(128,"r"),(128,"w"),(128,"rw")):
            mem = Memory()
            mem.map(VRAM_BASE+CODE,len(code),"r",code)
            mem.map(VRAM_BASE+out,length,perms,bytes(length))
            gpu = GpuDevice(mem)
            ok = length==128 and perms=="rw"
            self.assertEqual(gpu.run_wave32_grid_mutable(CODE,len(code)//4,2,1,1,out,128),ok)
            if "r" in perms:
                self.assertEqual(mem.read(VRAM_BASE+out,length),words(*([3]*32)) if ok else bytes(length))
        mem = memory()
        gpu = GpuDevice(mem)
        mem.write(VRAM_BASE+CODE,code)
        mem.write(VRAM_BASE+DATA,bytes(128))
        good = (CODE,len(code)//4,2,1,1,DATA,128)
        for index,bad in ((0,CODE+1),(1,0),(2,0),(3,65),(4,True),
                          (5,CODE),(5,DATA+1),(6,3),(6,65540),
                          (5,VRAM_SIZE-124),(6,True)):
            args = list(good)
            args[index] = bad
            self.assertFalse(gpu.run_wave32_grid_mutable(*args))
        for dims in ((0,1,1),(4,4,5),(True,1,1)):
            with self.assertRaises(WaveProgramError):
                execute_wave32_grid_mutable(code,*dims,global_data=bytes(128))
        for data in (b"",b"abc",bytes(65540),bytearray(128)):
            with self.assertRaises(WaveProgramError):
                execute_wave32_grid_mutable(code,1,1,1,global_data=data)
        self.assertEqual(mem.read(VRAM_BASE+DATA,128),bytes(128))
        ring = CommandRing(gpu,COMMANDS,16)
        ring.read_pointer=ring.write_pointer=14
        packet = [CMD_RUN_WAVE32_GRID_MUTABLE,*good]
        for i,v in enumerate(packet):
            write_commands(mem,[v if i!=7 else 124],COMMANDS+(14+i)%16*4)
            ring.write_pointer=(15+i)%16
            self.assertEqual(ring.doorbell(),0)
            self.assertEqual(mem.read(VRAM_BASE+DATA,128),bytes(128))
        write_commands(mem,[128],COMMANDS+5*4)
        self.assertEqual(ring.doorbell(),1)
        self.assertEqual(mem.read(VRAM_BASE+DATA,128),words(*([3]*32)))

    def test_guest_authored_palette_all_backends(self):
        commands = [CMD_RUN_WAVE32_GRID_MUTABLE,CODE,len(PROGRAM),2,1,1,DATA,384,
                    CMD_SET_TEXTURE,DATA+128,32,2,CMD_DRAW_TEXTURED_QUAD,0,0,32,2,
                    CMD_FENCE,88,CMD_END]
        image = parse_pe(make_gpu_pe(commands))
        palette = [0xff000000|(lane*7)<<8|lane for lane in range(32)]
        for backend in backends():
            cpu = create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.memory.write(VRAM_BASE+CODE,words(*PROGRAM))
                cpu.memory.write(VRAM_BASE+DATA,words(*palette)+bytes(256))
                cpu.run(max_steps=100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,88)
                for y,increment in ((0,1),(1,3)):
                    for lane in range(32):
                        self.assertEqual(cpu.gpu.pixel(lane,y),palette[lane]+increment)
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()


if __name__=="__main__":
    unittest.main()
