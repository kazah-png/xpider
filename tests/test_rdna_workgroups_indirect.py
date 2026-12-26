"""Indirect multi-wave dispatches keep checked dimensions and barriers."""
from itertools import product
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands
from tests.test_gpu_resolve import COMMANDS, memory
from tests.test_rdna_barrier import BARRIER, BUFFER, MUTABLE, REVERSE
from tests.test_rdna_carry import s_mov
from tests.test_rdna_global_scalar_base import transfer, vector
from tests.test_rdna_round import vop2
from tests.test_rdna_wave_scalar import compare, words, END, MASK
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_DRAW_TEXTURED_QUAD, CMD_END, CMD_FENCE, CMD_SET_TEXTURE,
    CMD_RUN_WAVE32_MUTABLE, CMD_RUN_WAVE32_WORKGROUPS_INDIRECT,
    CMD_RUN_WAVE32_WORKGROUPS_BUFFER_INDIRECT, CMD_RUN_WAVE32_WORKGROUPS_MUTABLE_INDIRECT,
    CommandRing, GpuDevice, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

CODE, OUT, DATA, ARGS = 0x10000, 0x20000, 0x30000, 0x40000


class IndirectWorkgroupTests(unittest.TestCase):
    def test_three_routes_against_group_and_phase_ledger(self):
        rng=random.Random(0x959697)
        shapes=[(x,y,z,w) for x,y,z,w in product(range(1,5),range(1,4),range(1,3),(1,2,3,8))
                if x*y*z*w<=64]
        shapes += [(2,1,1,32),(1,1,2,32),(64,1,1,1)]
        for x,y,z,w in shapes:
            groups=x*y*z
            n=groups*w
            mem=memory()
            gpu=GpuDevice(mem)
            mem.write(VRAM_BASE+ARGS,words(x,y,z)+b"stop")
            mem.write(VRAM_BASE+OUT,b"?"*(n*128+4))
            mem.write(VRAM_BASE+CODE,words(*REVERSE))
            expected=tuple(g*1024+i for g in range(groups) for i in reversed(range(w*32)))
            self.assertTrue(gpu.run_wave32_workgroups_indirect(CODE,len(REVERSE),OUT,ARGS,w))
            self.assertEqual(mem.read(VRAM_BASE+OUT,n*128+4),words(*expected)+b"?"*4)
            palette=[rng.getrandbits(32) for _ in range(w*32)]
            mem.write(VRAM_BASE+DATA,words(*palette)+b"stop")
            mem.write(VRAM_BASE+CODE,words(*BUFFER))
            self.assertTrue(gpu.run_wave32_workgroups_buffer_indirect(CODE,len(BUFFER),OUT,
                                                                      ARGS,w,DATA,w*128))
            self.assertEqual(mem.read(VRAM_BASE+OUT,n*128+4),
                             words(*(tuple(reversed(palette))*groups))+b"?"*4)
            self.assertEqual(mem.read(VRAM_BASE+DATA,w*128+4),words(*palette)+b"stop")
            initial=[rng.getrandbits(32) for _ in range((n+1)*32)]
            expected=initial.copy()
            for group in range(groups):
                for lane in range(32):
                    expected[lane]=(expected[lane]+sum(range(1,w+1)))&MASK
                for wave in range(w):
                    pos=(group*w+wave+1)*32
                    expected[pos:pos+32]=expected[:32]
            mem.write(VRAM_BASE+CODE,words(*MUTABLE))
            mem.write(VRAM_BASE+DATA,words(*initial)+b"stop")
            self.assertTrue(gpu.run_wave32_workgroups_mutable_indirect(CODE,len(MUTABLE),
                                                                       ARGS,w,DATA,len(initial)*4))
            self.assertEqual(mem.read(VRAM_BASE+DATA,len(initial)*4+4),words(*expected)+b"stop")
            self.assertEqual(mem.read(VRAM_BASE+ARGS,16),words(x,y,z)+b"stop")

    def test_argument_record_aliases_all_window_types(self):
        mem=memory()
        gpu=GpuDevice(mem)
        # The output can overwrite the argument record, after the complete
        # two-group dispatch has already selected its dimensions.
        mem.write(VRAM_BASE+CODE,words(*REVERSE))
        mem.write(VRAM_BASE+OUT,words(2,1,1)+b"?"*500)
        self.assertTrue(gpu.run_wave32_workgroups_indirect(CODE,len(REVERSE),OUT,OUT,2))
        expected=tuple(g*1024+i for g in range(2) for i in reversed(range(64)))
        self.assertEqual(mem.read(VRAM_BASE+OUT,512),words(*expected))
        palette=[2,1,1]+list(range(3,64))
        mem.write(VRAM_BASE+CODE,words(*BUFFER))
        mem.write(VRAM_BASE+DATA,words(*palette))
        self.assertTrue(gpu.run_wave32_workgroups_buffer_indirect(CODE,len(BUFFER),
                                                                  OUT,DATA,2,DATA,256))
        self.assertEqual(mem.read(VRAM_BASE+OUT,512),words(*(tuple(reversed(palette))*2)))
        self.assertEqual(mem.read(VRAM_BASE+DATA,256),words(*palette))
        code=words(*MUTABLE[:5],BARRIER,END)
        initial=[2,1,1]+list(range(3,32))
        mem.write(VRAM_BASE+CODE,code)
        mem.write(VRAM_BASE+DATA,words(*initial))
        self.assertTrue(gpu.run_wave32_workgroups_mutable_indirect(CODE,len(code)//4,
                                                                   DATA,2,DATA,128))
        self.assertEqual(mem.read(VRAM_BASE+DATA,128),words(*(v+6 for v in initial)))

    def test_empty_dispatch_only_reads_argument_record(self):
        mem=Memory()
        mem.map(VRAM_BASE+ARGS,12,"rw",words(0,1,1))
        gpu=GpuDevice(mem)
        calls=(
            lambda w:gpu.run_wave32_workgroups_indirect(CODE,1,OUT,ARGS,w),
            lambda w:gpu.run_wave32_workgroups_buffer_indirect(CODE,1,OUT,ARGS,w,DATA,4),
            lambda w:gpu.run_wave32_workgroups_mutable_indirect(CODE,1,ARGS,w,DATA,4),
        )
        for dims in ((0,1,1),(64,0,64),(64,64,0),(0,0,0)):
            mem.write(VRAM_BASE+ARGS,words(*dims))
            for call in calls:
                for w in (1,2,32):
                    self.assertTrue(call(w))
                for w in (0,-1,33,True,None,2.0,MASK):
                    self.assertFalse(call(w))
        for dims in ((0,65,1),(65,0,0),(1,1,1),(2,2,2),(4,4,5)):
            mem.write(VRAM_BASE+ARGS,words(*dims))
            for call in calls:
                self.assertFalse(call(32))
        mem.write(VRAM_BASE+ARGS,words(0,1,1))
        self.assertFalse(gpu.run_wave32_workgroups_indirect(CODE,0,OUT,ARGS,2))
        self.assertFalse(gpu.run_wave32_workgroups_indirect(CODE,True,OUT,ARGS,2))
        self.assertFalse(gpu.run_wave32_workgroups_indirect(CODE,1,OUT+1,ARGS,2))
        self.assertFalse(gpu.run_wave32_workgroups_indirect(CODE,1,OUT,ARGS+1,2))
        self.assertFalse(gpu.run_wave32_workgroups_buffer_indirect(CODE,1,OUT,ARGS,2,DATA,3))
        self.assertFalse(gpu.run_wave32_workgroups_mutable_indirect(CODE,1,ARGS,2,VRAM_SIZE-4,8))

    def test_exact_record_and_total_wave_limit(self):
        arg=VRAM_SIZE-12
        for size,perms in ((11,"r"),(12,"w"),(12,"r"),(12,"rw")):
            mem=Memory()
            mem.map(VRAM_BASE+CODE,len(REVERSE)*4,"r",words(*REVERSE))
            mem.map(VRAM_BASE+arg,size,perms,words(2,1,1)[:size])
            mem.map(VRAM_BASE+OUT,512,"rw",b"?"*512)
            gpu=GpuDevice(mem)
            ok=size==12 and "r" in perms
            self.assertEqual(gpu.run_wave32_workgroups_indirect(CODE,len(REVERSE),OUT,arg,2),ok)
            expected=words(*(g*1024+i for g in range(2) for i in reversed(range(64))))
            self.assertEqual(mem.read(VRAM_BASE+OUT,512),expected if ok else b"?"*512)
        mem=memory()
        gpu=GpuDevice(mem)
        mem.write(VRAM_BASE+ARGS,words(2,1,1))
        mem.write(VRAM_BASE+CODE,words(*REVERSE))
        out=VRAM_SIZE-8192
        self.assertFalse(gpu.run_wave32_workgroups_indirect(CODE,len(REVERSE),out+4,ARGS,32))
        self.assertTrue(gpu.run_wave32_workgroups_indirect(CODE,len(REVERSE),out,ARGS,32))
        self.assertEqual(mem.read(VRAM_BASE+out,8192),words(*(g*1024+i for g in range(2)
                                                            for i in reversed(range(1024)))))
        mem.write(VRAM_BASE+ARGS,words(3,1,1))
        before=mem.read(VRAM_BASE+out,8192)
        self.assertFalse(gpu.run_wave32_workgroups_indirect(CODE,len(REVERSE),out,ARGS,32))
        self.assertEqual(mem.read(VRAM_BASE+out,8192),before)
        mem.write(VRAM_BASE+CODE,words(*MUTABLE))
        self.assertFalse(gpu.run_wave32_workgroups_mutable_indirect(CODE,len(MUTABLE),
                                                                    ARGS,32,DATA,8192))

    def test_late_barrier_failure_and_wrapped_retry_resnapshot(self):
        mem=memory()
        gpu=GpuDevice(mem)
        # Group 3 loops after its global stores and rendezvous. Earlier
        # groups and their waves have already reached termination.
        code=words(*MUTABLE[:5],BARRIER,compare(6,6,131),0xbf85ffff,END)
        mem.write(VRAM_BASE+CODE,code)
        mem.write(VRAM_BASE+DATA,bytes(128))
        mem.write(VRAM_BASE+ARGS,words(4,1,1))
        ring=CommandRing(gpu,COMMANDS,16)
        ring.read_pointer=ring.write_pointer=14
        packet=[CMD_RUN_WAVE32_WORKGROUPS_MUTABLE_INDIRECT,CODE,len(code)//4,ARGS,2,DATA,128]
        for i,v in enumerate(packet):
            write_commands(mem,[v],COMMANDS+(14+i)%16*4)
            ring.write_pointer=(15+i)%16
            self.assertEqual(ring.doorbell(),0)
            self.assertEqual(mem.read(VRAM_BASE+DATA,128),bytes(128))
        # Change only the argument record, not the failed queued packet.
        mem.write(VRAM_BASE+ARGS,words(3,1,1))
        self.assertEqual(ring.doorbell(),1)
        self.assertEqual(mem.read(VRAM_BASE+DATA,128),words(*([9]*32)))
        # Reader that fails in a late wave must likewise publish no v0.
        code=words(compare(6,7,130),0xbf85ffff,BARRIER,END)
        mem.write(VRAM_BASE+CODE,code)
        mem.write(VRAM_BASE+OUT,b"?"*384)
        mem.write(VRAM_BASE+ARGS,words(1,1,1))
        self.assertFalse(gpu.run_wave32_workgroups_indirect(CODE,len(code)//4,OUT,ARGS,3))
        self.assertEqual(mem.read(VRAM_BASE+OUT,384),b"?"*384)

    def test_guest_shader_generates_and_clears_workgroup_counts(self):
        gen=words(vop2(26,1,130,0),vector(2,129),*s_mov(126,7),
                  *transfer(0xdc708000,1,10,data=2),END)
        zero=words(vector(1,128),vector(2,128),*s_mov(126,1),
                   *transfer(0xdc708000,1,10,data=2),END)
        commands=[CMD_RUN_WAVE32_MUTABLE,CODE,len(gen)//4,ARGS,12,
                  CMD_RUN_WAVE32_WORKGROUPS_MUTABLE_INDIRECT,CODE+256,len(MUTABLE),ARGS,2,DATA,384,
                  CMD_RUN_WAVE32_WORKGROUPS_BUFFER_INDIRECT,CODE+512,len(BUFFER),OUT,ARGS,2,DATA+128,256,
                  CMD_RUN_WAVE32_MUTABLE,CODE+768,len(zero)//4,ARGS,12,
                  CMD_RUN_WAVE32_WORKGROUPS_INDIRECT,CODE+1024,len(REVERSE),OUT+256,ARGS,2,
                  CMD_SET_TEXTURE,OUT,32,2,CMD_DRAW_TEXTURED_QUAD,0,0,32,2,
                  CMD_FENCE,97,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        palette=[0xff000000|(lane*7)<<8|lane for lane in range(32)]
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                for off,code in ((0,gen),(256,words(*MUTABLE)),(512,words(*BUFFER)),
                                 (768,zero),(1024,words(*REVERSE))):
                    cpu.memory.write(VRAM_BASE+CODE+off,code)
                cpu.memory.write(VRAM_BASE+DATA,words(*palette)+bytes(256))
                cpu.memory.write(VRAM_BASE+ARGS,bytes(12))
                cpu.memory.write(VRAM_BASE+OUT,b"?"*512)
                cpu.run(max_steps=100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,97)
                self.assertEqual(cpu.memory.read(VRAM_BASE+ARGS,12),words(0,1,1))
                self.assertEqual(cpu.memory.read(VRAM_BASE+OUT+256,256),b"?"*256)
                for i,p in enumerate(reversed(palette*2)):
                    self.assertEqual(cpu.gpu.pixel(i%32,i//32),p+3)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()


if __name__=="__main__":
    unittest.main()
