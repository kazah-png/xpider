"""Public gfx1030 S_BARRIER in bounded, cooperative synthetic workgroups."""
from itertools import product
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands
from tests.test_gpu_resolve import COMMANDS, memory
from tests.test_rdna_carry import s_mov
from tests.test_rdna_global_scalar_base import transfer, vector
from tests.test_rdna_lds_atomic import ds
from tests.test_rdna_round import vop2
from tests.test_rdna_wave_scalar import binary, compare, words, END, MASK
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_DRAW_TEXTURED_QUAD, CMD_END, CMD_FENCE, CMD_SET_TEXTURE,
    CMD_RUN_WAVE32_WORKGROUPS_BUFFER, CommandRing, GpuDevice, VRAM_BASE,
)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_scalar import execute_scalar, ScalarProgramError
from xpider_emu.rdna_wave import (
    execute_wave32, execute_wave32_mutable, execute_wave32_grid,
    execute_wave32_grid_mutable, execute_wave32_workgroups,
    execute_wave32_workgroups_mutable, WaveProgramError,
)

BARRIER=0xbf8a0000
CODE,OUTPUT,DATA=0x10000,0x20000,0x30000
# Native encoding: each output lane initially owns one group-local word,
# reverse the group-local address without touching the actual lane ID.
ADDRESS=(vop2(37,1,9,0),vop2(26,2,130,1),binary(30,10,8,133),
         binary(1,10,10,129),vop2(38,3,10,1),vop2(26,3,130,3))
PREFIX=(*ADDRESS,binary(30,11,6,138),vop2(37,4,11,1),
        *ds(13,2,4),BARRIER)
REVERSE=(*PREFIX,*ds(54,3,dst=0),END)
ROUND_TRIP=(*PREFIX,*ds(54,3,dst=5),BARRIER,vop2(37,5,129,5),
            *ds(13,2,5),BARRIER,*ds(54,3,dst=0),END)
BUFFER=(*ADDRESS,*transfer(0xdc308000,2,12,dst=4),
        *ds(13,2,4),BARRIER,*ds(54,3,dst=0),END)
# Each wave first updates the global row, all then read the reached row
# and publish it separately in group-major wave order.
MUTABLE=(vop2(26,1,130,0),binary(0,10,7,129),vector(2,10),
         *transfer(0xdcc88000,1,12,data=2),BARRIER,
         *transfer(0xdc308000,1,12,dst=3),binary(38,10,6,8),
         binary(0,10,10,7),binary(0,10,10,129),binary(30,10,10,135),
         *transfer(0xdc708000,1,10,data=3),END)


class BarrierTests(unittest.TestCase):
    def test_cross_wave_lds_reverse_and_three_phases(self):
        shapes=[(x,y,z,w) for x,y,z,w in product(range(1,5),range(1,4),range(1,3),(1,2,3,8))
                if x*y*z*w<=64]
        shapes += [(2,1,1,32),(1,1,2,32),(64,1,1,1)]
        for x,y,z,w in shapes:
            n=32*w
            rev=tuple(g*1024+i for g in range(x*y*z) for i in reversed(range(n)))
            orig=tuple(g*1024+i+1 for g in range(x*y*z) for i in range(n))
            self.assertEqual(execute_wave32_workgroups(words(*REVERSE),x,y,z,w),rev)
            self.assertEqual(execute_wave32_workgroups(words(*ROUND_TRIP),x,y,z,w),orig)
        # Repeated standalone calls never share a previous group's LDS.
        no_write=words(*ADDRESS,BARRIER,*ds(54,3,dst=0),END)
        self.assertEqual(execute_wave32_workgroups(no_write,2,1,1,32),(0,)*2048)

    def test_readonly_group_exchange_and_output_span(self):
        rng=random.Random(0xBFA)
        for dims in ((1,1,1,1),(3,2,2,4),(2,1,1,32),(2,2,2,8)):
            x,y,z,w=dims
            data=[rng.getrandbits(32) for _ in range(w*32)]
            expected=tuple(reversed(data))*(x*y*z)
            raw=words(*data)
            self.assertEqual(execute_wave32_workgroups(words(*BUFFER),*dims,global_data=raw),expected)
            mem=memory()
            gpu=GpuDevice(mem)
            mem.write(VRAM_BASE+CODE,words(*BUFFER))
            mem.write(VRAM_BASE+DATA,raw+b"edge")
            mem.write(VRAM_BASE+OUTPUT,b"?"*(len(expected)*4+4))
            self.assertFalse(gpu.run_wave32_workgroups_buffer(CODE,len(BUFFER),OUTPUT,*dims,DATA,len(raw)-4))
            self.assertEqual(mem.read(VRAM_BASE+OUTPUT,len(expected)*4+4),b"?"*(len(expected)*4+4))
            self.assertTrue(gpu.run_wave32_workgroups_buffer(CODE,len(BUFFER),OUTPUT,*dims,DATA,len(raw)))
            self.assertEqual(mem.read(VRAM_BASE+OUTPUT,len(expected)*4+4),words(*expected)+b"?"*4)
            self.assertEqual(mem.read(VRAM_BASE+DATA,len(raw)+4),raw+b"edge")

    def test_registers_masks_and_empty_exec_survive_rendezvous(self):
        # Wave zero enters with empty EXEC; later waves have an alternating
        # mask. Scalar instructions still execute and VCC retains the mask.
        code=words(*s_mov(30,0xaaaaaaaa),compare(6,7,128),binary(10,10,128,30),
                   0xbefe030a,0x7d8c00c1,BARRIER,vop2(37,0,129,0),
                   0xbefe03c1,binary(10,11,135,139),vector(2,129),
                   vop2(1,3,128,2),vop2(37,0,259,0),vop2(37,0,11,0),END)
        for w in (1,2,7,32):
            expected=tuple(i+(7 if wave==0 else 11+2*(i%2))
                           for wave in range(w) for i in range(32))
            self.assertEqual(execute_wave32_workgroups(code,2,1,1,w),expected*2)
        # The empty-EXEC wave stores only after the rendezvous and its
        # peers must all be waiting, not prematurely reading zero.
        # DS_ADD_U32 of 7 by all 32 lanes yields 224, once per group.
        code=words(vector(1,128),compare(6,7,128),binary(10,10,128,193),
                   0xbefe030a,BARRIER,0xbefe03c1,
                   compare(6,7,128),0xbf840003,vector(2,135),*ds(0,1,2),
                   BARRIER,*ds(54,1,dst=0),END)
        self.assertEqual(execute_wave32_workgroups(code,2,1,1,4),(224,)*256)

    def test_terminated_waves_leave_barrier_participation(self):
        # Wave zero branches straight to END. Other waves each add one
        # to a shared dword, rendezvous and read the complete sum.
        for w in (1,2,4,32):
            program=[compare(6,7,128),0,vector(1,128),vector(2,129),
                     *ds(0,1,2),BARRIER,*ds(54,1,dst=0),END]
            program[1]=0xbf850000|(len(program)-1-2)
            result=execute_wave32_workgroups(words(*program),2,1,1,w)
            expected=tuple(range(32))+(32*(w-1),)*(32*(w-1))
            self.assertEqual(result,expected*2)
        # Wave one reaches the first barrier then terminates; the others
        # continue through a second barrier. Final v0 order is ordinal,
        # not order of completion.
        code=words(BARRIER,compare(6,7,129),0xbf850002,
                   BARRIER,vop2(37,0,9,0),END)
        self.assertEqual(execute_wave32_workgroups(code,1,1,1,3),
                         tuple(range(32))*2+tuple(range(64,96)))

    def test_mutable_global_phase_ledger_and_disagreement_rollback(self):
        rng=random.Random(0x94bf8a)
        for dims in ((1,1,1,1),(3,2,2,4),(2,1,1,32),(4,4,1,4)):
            x,y,z,w=dims
            initial=[rng.getrandbits(32) for _ in range((x*y*z*w+1)*32)]
            expected=initial.copy()
            for group in range(x*y*z):
                for lane in range(32):
                    expected[lane]=(expected[lane]+sum(range(1,w+1)))&MASK
                for wave in range(w):
                    start=(group*w+wave+1)*32
                    expected[start:start+32]=expected[:32]
            data=words(*initial)
            self.assertEqual(execute_wave32_workgroups_mutable(words(*MUTABLE),*dims,
                                                               global_data=data),words(*expected))
            mem=memory()
            gpu=GpuDevice(mem)
            mem.write(VRAM_BASE+CODE,words(*MUTABLE))
            mem.write(VRAM_BASE+DATA,data+b"edge")
            self.assertTrue(gpu.run_wave32_workgroups_mutable(CODE,len(MUTABLE),*dims,DATA,len(data)))
            self.assertEqual(mem.read(VRAM_BASE+DATA,len(data)+4),words(*expected)+b"edge")
        # Mismatched barriers after all waves have changed a shared
        # global word: no staged bytes may escape, even earlier groups.
        mismatch=(*MUTABLE[:5],compare(6,6,128),0xbf850004,
                  compare(6,7,128),0xbf850002,BARRIER,0xbf820001,BARRIER,END)
        mem=memory()
        gpu=GpuDevice(mem)
        old=words(*range(32))
        mem.write(VRAM_BASE+CODE,words(*mismatch))
        mem.write(VRAM_BASE+DATA,old)
        self.assertEqual(execute_wave32_workgroups_mutable(words(*mismatch),1,1,1,2,global_data=old),
                         words(*(v+3 for v in range(32))))
        with self.assertRaisesRegex(WaveProgramError,"different barriers"):
            execute_wave32_workgroups_mutable(words(*mismatch),2,1,1,2,global_data=old)
        self.assertFalse(gpu.run_wave32_workgroups_mutable(CODE,len(mismatch),2,1,1,2,DATA,len(old)))
        self.assertEqual(mem.read(VRAM_BASE+DATA,len(old)),old)
        bad=words(compare(6,7,128),0xbf850002,BARRIER,0xbf820001,BARRIER,END)
        mem.write(VRAM_BASE+CODE,bad)
        mem.write(VRAM_BASE+OUTPUT,b"?"*256)
        self.assertFalse(gpu.run_wave32_workgroups(CODE,len(bad)//4,OUTPUT,1,1,1,2))
        self.assertEqual(mem.read(VRAM_BASE+OUTPUT,256),b"?"*256)

    def test_repeated_barrier_budget_reserved_forms_and_old_commands(self):
        # Count exactly 256 instructions including END and the two final
        # moves. One more iteration exceeds the per-wave lifetime budget.
        def loop(count):
            return words(0xbe8a0300|(128+count),BARRIER,binary(1,10,10,129),
                         compare(7,10,128),0xbf85fffc,vector(1,128),vector(2,128),END)
        self.assertEqual(execute_wave32_workgroups(loop(63),1,1,1,2),tuple(range(32))*2)
        with self.assertRaisesRegex(WaveProgramError,"budget"):
            execute_wave32_workgroups(loop(64),1,1,1,2)
        for code in (words(BARRIER,END),words(0xbf820001,BARRIER,END)):
            with self.assertRaises(WaveProgramError):execute_wave32(code)
            with self.assertRaises(WaveProgramError):execute_wave32_mutable(code,global_data=bytes(4))
            with self.assertRaises(WaveProgramError):execute_wave32_grid(code,1,1,1)
            with self.assertRaises(WaveProgramError):
                execute_wave32_grid_mutable(code,1,1,1,global_data=bytes(4))
            with self.assertRaises(ScalarProgramError):execute_scalar(code)
        for reserved in (BARRIER|1,BARRIER|0xffff):
            with self.assertRaises(WaveProgramError):
                execute_wave32_workgroups(words(reserved,END),1,1,1,2)
        # Read-only packet with a late budget fault leaves output intact,
        # mutable packet that stores first and then loops leaves data intact.
        mem=memory()
        gpu=GpuDevice(mem)
        code=loop(64)
        mem.write(VRAM_BASE+CODE,code)
        mem.write(VRAM_BASE+OUTPUT,b"?"*256)
        self.assertFalse(gpu.run_wave32_workgroups(CODE,len(code)//4,OUTPUT,1,1,1,2))
        self.assertEqual(mem.read(VRAM_BASE+OUTPUT,256),b"?"*256)
        prefix=MUTABLE[:5]
        endless=words(*prefix,BARRIER,0xbf82fffe,END)
        old=bytes(128)
        mem.write(VRAM_BASE+CODE,endless)
        mem.write(VRAM_BASE+DATA,old)
        self.assertFalse(gpu.run_wave32_workgroups_mutable(CODE,len(endless)//4,1,1,1,2,DATA,128))
        self.assertEqual(mem.read(VRAM_BASE+DATA,128),old)

    def test_guest_authored_palette_and_wrapped_retry(self):
        palette=[0xff000000|(lane*3)<<8|lane for lane in range(64)]
        code=words(*BUFFER)
        commands=[CMD_RUN_WAVE32_WORKGROUPS_BUFFER,CODE,len(BUFFER),OUTPUT,1,1,1,2,DATA,256,
                  CMD_SET_TEXTURE,OUTPUT,32,2,CMD_DRAW_TEXTURED_QUAD,0,0,32,2,CMD_FENCE,95,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.memory.write(VRAM_BASE+CODE,code)
                cpu.memory.write(VRAM_BASE+DATA,words(*palette))
                cpu.run(max_steps=100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,95)
                for i,p in enumerate(reversed(palette)):
                    self.assertEqual(cpu.gpu.pixel(i%32,i//32),p)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
        mem=memory()
        gpu=GpuDevice(mem)
        mem.write(VRAM_BASE+CODE,code)
        mem.write(VRAM_BASE+DATA,words(*palette))
        mem.write(VRAM_BASE+OUTPUT,b"?"*256)
        ring=CommandRing(gpu,COMMANDS,16)
        ring.read_pointer=ring.write_pointer=14
        for i,v in enumerate(commands[:10]):
            write_commands(mem,[v if i!=9 else 252],COMMANDS+(14+i)%16*4)
            ring.write_pointer=(15+i)%16
            self.assertEqual(ring.doorbell(),0)
        self.assertEqual(mem.read(VRAM_BASE+OUTPUT,256),b"?"*256)
        write_commands(mem,[256],COMMANDS+7*4)
        self.assertEqual(ring.doorbell(),1)
        self.assertEqual(mem.read(VRAM_BASE+OUTPUT,256),words(*reversed(palette)))


if __name__=="__main__":
    unittest.main()
