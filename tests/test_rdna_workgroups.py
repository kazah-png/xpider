"""Bounded sequential multi-wave workgroups: shared LDS, isolated state."""
from itertools import product
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands
from tests.test_gpu_resolve import COMMANDS, memory
from tests.test_rdna_global_scalar_base import transfer, vector
from tests.test_rdna_lds_atomic import ds
from tests.test_rdna_round import vop2
from tests.test_rdna_wave_scalar import binary, compare, words, END, MASK
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_DRAW_TEXTURED_QUAD, CMD_END, CMD_FENCE, CMD_SET_TEXTURE,
    CMD_RUN_WAVE32_WORKGROUPS, CMD_RUN_WAVE32_WORKGROUPS_BUFFER,
    CMD_RUN_WAVE32_WORKGROUPS_MUTABLE, CommandRing, GpuDevice, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import (
    execute_wave32_grid, execute_wave32_workgroups, execute_wave32_workgroups_mutable,
    WaveProgramError,
)

CODE, OUTPUT, DATA = 0x10000, 0x20000, 0x30000
# Independent lane addresses; each wave increments its group's LDS row
# by group ordinal+1. The next wave must observe the previous result.
LDS_STEP = (vop2(26,1,130,0), *ds(54,1,dst=2), 0xbf8cc07f,
            binary(0,10,6,129), vop2(37,2,10,2),
            *ds(13,1,2), 0xbf8cc07f)
LDS = (*LDS_STEP,vector(0,258),END)
# Shared global first row also advances in group-major wave order.
BUFFER = (*LDS_STEP, *transfer(0xdc308000,1,12,dst=3), 0xbf8c3f70,
          vop2(37,0,258,3),END)
MUTABLE = (*LDS_STEP, *transfer(0xdc308000,1,12,dst=3), 0xbf8c3f70,
           vop2(37,3,129,3), *transfer(0xdc708000,1,12,data=3),
           vop2(37,2,259,2), binary(38,10,6,8), binary(0,10,10,7),
           binary(0,10,10,129), binary(30,10,10,135),
           *transfer(0xdc708000,1,10,data=2),END)


class WorkgroupTests(unittest.TestCase):
    def test_group_wave_entry_abi_and_output_order(self):
        shapes = [(x,y,z,w) for x,y,z,w in product(range(1,5),range(1,4),range(1,3),(1,2,3,8))
                  if x*y*z*w <= 64]
        shapes += [(2,1,1,32),(1,1,2,32),(64,1,1,1)]
        for x,y,z,w in shapes:
            entries = []
            for group in range(x*y*z):
                plane,gx = divmod(group,x)
                gz,gy = divmod(plane,y)
                for wave in range(w):
                    entries.append((gx,gy,gz,x,y,z,group,wave,w,wave*32))
            for reg in range(10):
                self.assertEqual(execute_wave32_workgroups(words(vector(0,reg),END),
                                                            x,y,z,w),
                                 tuple(row[reg] for row in entries for _ in range(32)))
            local = words(vop2(37,0,9,0),END)
            self.assertEqual(execute_wave32_workgroups(local,x,y,z,w),
                             tuple(range(32*w))*(x*y*z))
        for reg in (7,8,9):
            self.assertEqual(execute_wave32_grid(words(vector(0,reg),END),2,2,2),(0,)*256)

    def test_shared_lds_isolated_groups_and_readonly_window(self):
        rng = random.Random(0x9293)
        for dims in ((1,1,1,1),(3,2,2,4),(1,1,2,32),(2,2,2,8),(3,4,1,5)):
            x,y,z,w = dims
            palette = [rng.getrandbits(32) for _ in range(32)]
            data = words(*palette)
            values = [(group+1)*(wave+1) for group in range(x*y*z) for wave in range(w)]
            plain = tuple(v for v in values for _ in range(32))
            buffered = tuple((v+p)&MASK for v in values for p in palette)
            self.assertEqual(execute_wave32_workgroups(words(*LDS),*dims),plain)
            self.assertEqual(execute_wave32_workgroups(words(*BUFFER),*dims,global_data=data),buffered)
            mem=memory()
            gpu=GpuDevice(mem)
            for program,expected,buffer in ((LDS,plain,False),(BUFFER,buffered,True)):
                mem.write(VRAM_BASE+CODE,words(*program))
                mem.write(VRAM_BASE+DATA,data+b"edge")
                mem.write(VRAM_BASE+OUTPUT,b"?"*(len(expected)*4+4))
                if buffer:
                    ok=gpu.run_wave32_workgroups_buffer(CODE,len(program),OUTPUT,*dims,DATA,len(data))
                else:
                    ok=gpu.run_wave32_workgroups(CODE,len(program),OUTPUT,*dims)
                self.assertTrue(ok)
                self.assertEqual(mem.read(VRAM_BASE+OUTPUT,len(expected)*4+4),words(*expected)+b"?"*4)
                self.assertEqual(mem.read(VRAM_BASE+DATA,len(data)+4),data+b"edge")

    def test_fresh_registers_and_masks_with_shared_lds(self):
        # Wave 0 writes the LDS row, then dirties scalar/vector registers,
        # VCC, SCC and EXEC. Other waves read exactly that row with fresh
        # register files and every lane active.
        code=[binary(10,11,169,133),vop2(26,1,130,0),compare(6,7,128),0]
        code.extend((vector(2,159),*ds(13,1,2),0xbf8cc07f,
                     0xbe8a039f,0x7d8c00c1,0xbefe0380,0))
        reader=len(code)
        code[3]=0xbf840000|(reader-4)
        code.extend((*ds(54,1,dst=0),0xbf8cc07f,
                     vop2(37,0,10,0),vop2(37,0,258,0),
                     vector(4,129),vop2(1,3,128,4),vop2(37,0,259,0),
                     vop2(37,0,11,0),END))
        code[reader-1]=0xbf820000|(len(code)-1-reader)
        for groups,w in ((2,4),(1,32),(4,2)):
            self.assertEqual(execute_wave32_workgroups(words(*code),groups,1,1,w),
                             (tuple(range(32))+(36,)*(32*(w-1)))*groups)
        # All 32 active lanes increment a single shared LDS dword; every
        # wave reads the reached sum, and each group starts from zero.
        atom=words(vector(1,128),vector(2,129),*ds(0,1,2),
                   *ds(54,1,dst=0),END)
        self.assertEqual(execute_wave32_workgroups(atom,3,1,1,8),
                         tuple(32*(w+1) for w in range(8) for _ in range(32))*3)

    def test_mutable_global_and_local_order_against_ledger(self):
        rng=random.Random(0x94)
        for dims in ((1,1,1,1),(3,2,2,4),(2,1,1,32),(4,4,1,4),(1,1,3,7)):
            x,y,z,w=dims
            n=x*y*z*w
            initial=[rng.getrandbits(32) for _ in range((n+1)*32)]
            expected=initial.copy()
            for group in range(x*y*z):
                lds=[0]*32
                for wave in range(w):
                    for lane in range(32):
                        lds[lane]+=group+1
                        expected[lane]=(expected[lane]+1)&MASK
                        expected[(group*w+wave+1)*32+lane]=(expected[lane]+lds[lane])&MASK
            data=words(*initial)
            self.assertEqual(execute_wave32_workgroups_mutable(words(*MUTABLE),*dims,
                                                               global_data=data),words(*expected))
            mem=memory()
            gpu=GpuDevice(mem)
            mem.write(VRAM_BASE+CODE,words(*MUTABLE))
            mem.write(VRAM_BASE+DATA,data+b"edge")
            self.assertTrue(gpu.run_wave32_workgroups_mutable(CODE,len(MUTABLE),*dims,DATA,len(data)))
            self.assertEqual(mem.read(VRAM_BASE+DATA,len(data)+4),words(*expected)+b"edge")

    def test_late_wave_rollback_and_readonly_rejection(self):
        # All earlier waves and the final wave's common global store
        # succeed before the final row exceeds the checked window.
        mem=memory()
        gpu=GpuDevice(mem)
        data=words(*range(4*32))
        mem.write(VRAM_BASE+CODE,words(*MUTABLE))
        mem.write(VRAM_BASE+DATA,data)
        with self.assertRaises(WaveProgramError):
            execute_wave32_workgroups_mutable(words(*MUTABLE),2,1,1,2,global_data=data)
        self.assertFalse(gpu.run_wave32_workgroups_mutable(CODE,len(MUTABLE),2,1,1,2,DATA,len(data)))
        self.assertEqual(mem.read(VRAM_BASE+DATA,len(data)),data)
        with self.assertRaises(WaveProgramError):
            execute_wave32_workgroups(words(*MUTABLE),2,1,1,2,global_data=data)
        # Loop only on wave two. Earlier v0 and mutable writes must
        # remain unpublished, even when the fault is the step budget.
        loop=(*MUTABLE[:-1],compare(6,7,130),0xbf85ffff,END)
        code=words(*loop)
        data=words(*range(4*32))
        mem.write(VRAM_BASE+CODE,code)
        mem.write(VRAM_BASE+DATA,data)
        self.assertFalse(gpu.run_wave32_workgroups_mutable(CODE,len(loop),1,1,1,3,DATA,len(data)))
        self.assertEqual(mem.read(VRAM_BASE+DATA,len(data)),data)
        loop=words(compare(6,7,130),0xbf85ffff,END)
        mem.write(VRAM_BASE+CODE,loop)
        mem.write(VRAM_BASE+OUTPUT,b"?"*384)
        self.assertFalse(gpu.run_wave32_workgroups(CODE,3,OUTPUT,1,1,1,3))
        self.assertEqual(mem.read(VRAM_BASE+OUTPUT,384),b"?"*384)

    def test_limits_permissions_and_wrapped_retry(self):
        code=words(*LDS)
        output=VRAM_SIZE-8192
        for length,perms in ((8191,"rw"),(8192,"r"),(8192,"w"),(8192,"rw")):
            mem=Memory()
            mem.map(VRAM_BASE+CODE,len(code),"r",code)
            mem.map(VRAM_BASE+output,length,perms,b"?"*length)
            gpu=GpuDevice(mem)
            ok=length==8192 and "w" in perms
            self.assertEqual(gpu.run_wave32_workgroups(CODE,len(LDS),output,2,1,1,32),ok)
            if "r" in perms:
                expected=words(*(g*w for g in (1,2) for w in range(1,33) for _ in range(32)))
                self.assertEqual(mem.read(VRAM_BASE+output,length),expected if ok else b"?"*length)
        # Exact data window permissions for both new forms, including
        # a readable but not writable source and a write-only source.
        data=words(*range(32))
        for length,perms in ((127,"rw"),(128,"r"),(128,"w"),(128,"rw")):
            mem=Memory()
            mem.map(VRAM_BASE+CODE,len(words(*BUFFER)),"r",words(*BUFFER))
            mem.map(VRAM_BASE+DATA,length,perms,data[:length])
            mem.map(VRAM_BASE+OUTPUT,256,"rw",b"?"*256)
            gpu=GpuDevice(mem)
            ok=length==128 and "r" in perms
            self.assertEqual(gpu.run_wave32_workgroups_buffer(CODE,len(BUFFER),OUTPUT,
                                                            1,1,1,2,DATA,128),ok)
            expected=words(*(p+v for v in (1,2) for p in range(32)))
            self.assertEqual(mem.read(VRAM_BASE+OUTPUT,256),expected if ok else b"?"*256)
            # A global increment without extra row output isolates the
            # complete window's required read/write permissions.
            program=words(vector(1,128),vector(2,129),*transfer(0xdcc88000,1,10,data=2),END)
            mem=Memory()
            mem.map(VRAM_BASE+CODE,len(program),"r",program)
            mem.map(VRAM_BASE+DATA,length,perms,data[:length])
            gpu=GpuDevice(mem)
            ok=length==128 and perms=="rw"
            self.assertEqual(gpu.run_wave32_workgroups_mutable(CODE,len(program)//4,
                                                              1,1,1,2,DATA,128),ok)
            if "r" in perms:
                expected=words(64,*range(1,32))
                self.assertEqual(mem.read(VRAM_BASE+DATA,length),expected if ok else data[:length])
        mem=memory()
        gpu=GpuDevice(mem)
        mem.write(VRAM_BASE+CODE,code)
        mem.write(VRAM_BASE+OUTPUT,b"?"*8192)
        for dims in ((0,1,1,1),(65,1,1,1),(2,2,2,9),(1,1,1,0),(1,1,1,33),
                     (1,1,1,True),(1,1,1,None),(1,1,1,2.0)):
            self.assertFalse(gpu.run_wave32_workgroups(CODE,len(LDS),OUTPUT,*dims))
            self.assertFalse(gpu.run_wave32_workgroups_buffer(CODE,len(LDS),OUTPUT,*dims,DATA,128))
            self.assertFalse(gpu.run_wave32_workgroups_mutable(CODE,len(LDS),*dims,DATA,128))
            with self.assertRaises(WaveProgramError):
                execute_wave32_workgroups(code,*dims)
        self.assertFalse(gpu.run_wave32_workgroups_buffer(CODE,len(LDS),OUTPUT,1,1,1,2,OUTPUT,128))
        self.assertFalse(gpu.run_wave32_workgroups_mutable(CODE,len(LDS),1,1,1,2,CODE,128))
        self.assertEqual(mem.read(VRAM_BASE+OUTPUT,8192),b"?"*8192)
        ring=CommandRing(gpu,COMMANDS,16)
        ring.read_pointer=ring.write_pointer=14
        packet=[CMD_RUN_WAVE32_WORKGROUPS,CODE,len(LDS),OUTPUT,1,1,1,2]
        for i,v in enumerate(packet):
            write_commands(mem,[v if i!=7 else 0],COMMANDS+(14+i)%16*4)
            ring.write_pointer=(15+i)%16
            self.assertEqual(ring.doorbell(),0)
        self.assertEqual(mem.read(VRAM_BASE+OUTPUT,256),b"?"*256)
        write_commands(mem,[2],COMMANDS+5*4)
        self.assertEqual(ring.doorbell(),1)
        self.assertEqual(mem.read(VRAM_BASE+OUTPUT,256),words(*([1]*32+[2]*32)))

    def test_guest_authored_palette_all_backends(self):
        commands=[CMD_RUN_WAVE32_WORKGROUPS,CODE,len(LDS),OUTPUT,1,1,1,2,
                  CMD_RUN_WAVE32_WORKGROUPS_BUFFER,CODE+256,len(BUFFER),OUTPUT,1,1,1,2,DATA,128,
                  CMD_RUN_WAVE32_WORKGROUPS_MUTABLE,CODE+512,len(MUTABLE),1,1,1,2,DATA,384,
                  CMD_SET_TEXTURE,DATA+128,32,2,CMD_DRAW_TEXTURED_QUAD,0,0,32,2,
                  CMD_FENCE,94,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        palette=[0xff000000|(lane*7)<<8|lane for lane in range(32)]
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                for offset,program in ((CODE,LDS),(CODE+256,BUFFER),(CODE+512,MUTABLE)):
                    cpu.memory.write(VRAM_BASE+offset,words(*program))
                cpu.memory.write(VRAM_BASE+DATA,words(*palette)+bytes(256))
                cpu.run(max_steps=100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,94)
                self.assertEqual(cpu.memory.read(VRAM_BASE+OUTPUT,256),
                                 words(*(p+v for v in (1,2) for p in palette)))
                for y,increment in ((0,2),(1,4)):
                    for lane in range(32):
                        self.assertEqual(cpu.gpu.pixel(lane,y),palette[lane]+increment)
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()


if __name__=="__main__":
    unittest.main()
