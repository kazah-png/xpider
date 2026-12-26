"""Memory-sourced compute dispatch dimensions and GPU-generated argument chains."""
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands
from tests.test_gpu_resolve import COMMANDS, memory
from tests.test_rdna_grid import LINEAR, LOAD
from tests.test_rdna_grid_mutable import PREFIX, PROGRAM
from tests.test_rdna_global_scalar_base import transfer, vector
from tests.test_rdna_round import vop2
from tests.test_rdna_wave_scalar import compare, words, END, MASK
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_DRAW_TEXTURED_QUAD, CMD_END, CMD_FENCE, CMD_RUN_WAVE32_GRID_INDIRECT,
    CMD_RUN_WAVE32_GRID_BUFFER_INDIRECT, CMD_RUN_WAVE32_GRID_MUTABLE_INDIRECT,
    CMD_RUN_WAVE32_GRID_MUTABLE, CMD_SET_TEXTURE, CommandRing, GpuDevice,
    VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

CODE, OUT, DATA, ARGS = 0x10000, 0x20000, 0x30000, 0x40000


class IndirectGridTests(unittest.TestCase):
    def test_three_routes_against_group_major_ledger(self):
        rng = random.Random(89091)
        shapes = [(a,b,c) for a in range(1,7) for b in range(1,7)
                  for c in range(1,7) if a*b*c<=64]
        shapes += [(64,1,1),(1,64,1),(1,1,64)]
        for dims in shapes:
            n = dims[0]*dims[1]*dims[2]
            mem = memory()
            gpu = GpuDevice(mem)
            mem.write(VRAM_BASE+ARGS,words(*dims))
            initial = [rng.getrandbits(32) for _ in range((n+1)*32)]
            mem.write(VRAM_BASE+DATA,words(*initial)+b"stop")
            mem.write(VRAM_BASE+OUT,b"!"*(n*128+4))
            mem.write(VRAM_BASE+CODE,words(*LINEAR))
            self.assertTrue(gpu.run_wave32_grid_indirect(CODE,len(LINEAR),OUT,ARGS))
            self.assertEqual(mem.read(VRAM_BASE+OUT,n*128+4),words(*range(n*32))+b"!"*4)
            mem.write(VRAM_BASE+CODE,words(*LOAD))
            self.assertTrue(gpu.run_wave32_grid_buffer_indirect(CODE,len(LOAD),OUT,ARGS,DATA,n*128))
            self.assertEqual(mem.read(VRAM_BASE+OUT,n*128+4),words(*initial[:n*32])+b"!"*4)
            self.assertEqual(mem.read(VRAM_BASE+DATA,len(initial)*4+4),words(*initial)+b"stop")
            mem.write(VRAM_BASE+CODE,words(*PROGRAM))
            expected = initial.copy()
            for group in range(n):
                for lane in range(32):
                    expected[lane]=(expected[lane]+group+1)&MASK
                    expected[(group+1)*32+lane]=expected[lane]
            self.assertTrue(gpu.run_wave32_grid_mutable_indirect(CODE,len(PROGRAM),ARGS,DATA,len(initial)*4))
            self.assertEqual(mem.read(VRAM_BASE+DATA,len(initial)*4+4),words(*expected)+b"stop")
            self.assertEqual(mem.read(VRAM_BASE+ARGS,12),words(*dims))

    def test_argument_snapshot_with_output_and_mutable_alias(self):
        mem = memory()
        gpu = GpuDevice(mem)
        mem.write(VRAM_BASE+CODE,words(*LINEAR))
        mem.write(VRAM_BASE+OUT,words(2,1,1)+b"!"*244)
        self.assertTrue(gpu.run_wave32_grid_indirect(CODE,len(LINEAR),OUT,OUT))
        self.assertEqual(mem.read(VRAM_BASE+OUT,256),words(*range(64)))
        # Dimensions are in the shared mutable window. Its first group's
        # update changes them, but the original group count stays fixed.
        code = words(*PREFIX,END)
        original = [2,1,1]+[0]*29
        mem.write(VRAM_BASE+CODE,code)
        mem.write(VRAM_BASE+DATA,words(*original))
        self.assertTrue(gpu.run_wave32_grid_mutable_indirect(CODE,len(code)//4,DATA,DATA,128))
        self.assertEqual(mem.read(VRAM_BASE+DATA,128),words(*(v+3 for v in original)))

    def test_zero_groups_and_malformed_fields_without_access(self):
        mem = Memory()
        mem.map(VRAM_BASE+ARGS,12,"rw",words(0,1,1))
        gpu = GpuDevice(mem)
        calls = (
            lambda:gpu.run_wave32_grid_indirect(CODE,1,OUT,ARGS),
            lambda:gpu.run_wave32_grid_buffer_indirect(CODE,1,OUT,ARGS,DATA,4),
            lambda:gpu.run_wave32_grid_mutable_indirect(CODE,1,ARGS,DATA,4),
        )
        for dims in ((0,1,1),(64,0,64),(64,64,0),(0,0,0)):
            mem.write(VRAM_BASE+ARGS,words(*dims))
            for call in calls:
                self.assertTrue(call())
        for dims in ((0,65,1),(4,4,5),(65,1,1),(0xffffffff,0,1),(1,1,1)):
            mem.write(VRAM_BASE+ARGS,words(*dims))
            for call in calls:
                self.assertFalse(call())
        mem.write(VRAM_BASE+ARGS,words(0,1,1))
        self.assertFalse(gpu.run_wave32_grid_indirect(CODE,0,OUT,ARGS))
        self.assertFalse(gpu.run_wave32_grid_indirect(CODE,1,OUT+1,ARGS))
        self.assertFalse(gpu.run_wave32_grid_indirect(CODE,1,OUT,ARGS+1))
        self.assertFalse(gpu.run_wave32_grid_indirect(CODE,True,OUT,ARGS))
        self.assertFalse(gpu.run_wave32_grid_buffer_indirect(CODE,1,OUT,ARGS,DATA,3))
        self.assertFalse(gpu.run_wave32_grid_mutable_indirect(CODE,1,ARGS,VRAM_SIZE-4,8))

    def test_exact_record_and_output_boundary(self):
        arg = VRAM_SIZE-12
        for size,perms in ((11,"r"),(12,"w"),(12,"r"),(12,"rw")):
            mem = Memory()
            mem.map(VRAM_BASE+CODE,len(LINEAR)*4,"r",words(*LINEAR))
            mem.map(VRAM_BASE+arg,size,perms,words(2,1,1)[:size])
            mem.map(VRAM_BASE+OUT,256,"rw",b"!"*256)
            gpu = GpuDevice(mem)
            ok = size==12 and "r" in perms
            self.assertEqual(gpu.run_wave32_grid_indirect(CODE,len(LINEAR),OUT,arg),ok)
            self.assertEqual(mem.read(VRAM_BASE+OUT,256),words(*range(64)) if ok else b"!"*256)
        mem = memory()
        gpu = GpuDevice(mem)
        mem.write(VRAM_BASE+ARGS,words(64,1,1))
        mem.write(VRAM_BASE+CODE,words(*LINEAR))
        self.assertFalse(gpu.run_wave32_grid_indirect(CODE,len(LINEAR),VRAM_SIZE-8192+4,ARGS))
        self.assertTrue(gpu.run_wave32_grid_indirect(CODE,len(LINEAR),VRAM_SIZE-8192,ARGS))

    def test_late_fault_and_wrapped_retry_resnapshot(self):
        mem = memory()
        gpu = GpuDevice(mem)
        code = words(*PREFIX,compare(6,6,131),0xbf85ffff,END)
        mem.write(VRAM_BASE+CODE,code)
        mem.write(VRAM_BASE+DATA,bytes(128))
        mem.write(VRAM_BASE+ARGS,words(4,1,1))
        ring = CommandRing(gpu,COMMANDS,16)
        ring.read_pointer=ring.write_pointer=14
        packet=[CMD_RUN_WAVE32_GRID_MUTABLE_INDIRECT,CODE,len(code)//4,ARGS,DATA,128]
        for i,v in enumerate(packet):
            write_commands(mem,[v],COMMANDS+(14+i)%16*4)
            ring.write_pointer=(15+i)%16
            self.assertEqual(ring.doorbell(),0)
            self.assertEqual(mem.read(VRAM_BASE+DATA,128),bytes(128))
        mem.write(VRAM_BASE+ARGS,words(3,1,1))
        self.assertEqual(ring.doorbell(),1)
        self.assertEqual(mem.read(VRAM_BASE+DATA,128),words(*([6]*32)))

    def test_guest_shader_generates_arguments_for_another_dispatch(self):
        # Use the first three lanes as three count words. Only these
        # lanes are active, so the complete 12-byte record is sufficient.
        # An earlier compute dispatch creates (2,1,1); the subsequent
        # mutable indirect dispatch uses it to write a two-row texture.
        from tests.test_rdna_carry import s_mov
        gen = words(vop2(26,1,130,0),vector(2,129),*s_mov(126,7),
                    *transfer(0xdc708000,1,10,data=2),vector(1,128),
                    vector(2,130),*s_mov(126,1),*transfer(0xdc708000,1,10,data=2),END)
        # Clear the x dimension between the two read-only indirect
        # dispatches using a second compute program, then confirm zero is
        # a no-op without touching the previous output.
        zero = words(vector(1,128),vector(2,128),*s_mov(126,1),
                     *transfer(0xdc708000,1,10,data=2),END)
        commands=[CMD_RUN_WAVE32_GRID_MUTABLE,CODE,len(gen)//4,1,1,1,ARGS,12,
                  CMD_RUN_WAVE32_GRID_MUTABLE_INDIRECT,CODE+256,len(PROGRAM),ARGS,DATA,384,
                  CMD_RUN_WAVE32_GRID_BUFFER_INDIRECT,CODE+768,len(LOAD),OUT+256,ARGS,DATA+128,256,
                  CMD_RUN_WAVE32_GRID_MUTABLE,CODE+1024,len(zero)//4,1,1,1,ARGS,12,
                  CMD_RUN_WAVE32_GRID_INDIRECT,CODE+512,len(LINEAR),OUT+512,ARGS,
                  CMD_SET_TEXTURE,OUT+256,32,2,CMD_DRAW_TEXTURED_QUAD,0,0,32,2,
                  CMD_FENCE,91,CMD_END]
        image = parse_pe(make_gpu_pe(commands))
        palette = [0xff000000|(lane*7)<<8|lane for lane in range(32)]
        for backend in backends():
            cpu = create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                for offset,code in ((0,gen),(256,words(*PROGRAM)),(512,words(*LINEAR)),
                                    (768,words(*LOAD)),(1024,zero)):
                    cpu.memory.write(VRAM_BASE+CODE+offset,code)
                cpu.memory.write(VRAM_BASE+ARGS,bytes(12))
                cpu.memory.write(VRAM_BASE+DATA,words(*palette)+bytes(256))
                cpu.memory.write(VRAM_BASE+OUT,b"!"*768)
                cpu.run(max_steps=100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,91)
                self.assertEqual(cpu.memory.read(VRAM_BASE+ARGS,12),words(0,1,1))
                self.assertEqual(cpu.memory.read(VRAM_BASE+OUT,256),b"!"*256)
                self.assertEqual(cpu.memory.read(VRAM_BASE+OUT+512,256),b"!"*256)
                for y,increment in ((0,1),(1,3)):
                    for lane in range(32):
                        self.assertEqual(cpu.gpu.pixel(lane,y),palette[lane]+increment)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()


if __name__=="__main__":
    unittest.main()
