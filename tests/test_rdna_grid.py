"""Bounded wave grids: group inputs, isolated execution and staged publication."""
from itertools import product
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands
from tests.test_gpu_resolve import COMMANDS, memory
from tests.test_rdna_global_scalar_base import transfer, vector
from tests.test_rdna_lds_atomic import ds
from tests.test_rdna_round import vop2
from tests.test_rdna_wave_scalar import binary, compare, words, END
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_DRAW_TEXTURED_QUAD, CMD_END, CMD_FENCE, CMD_RUN_WAVE32_GRID,
    CMD_RUN_WAVE32_GRID_BUFFER, CMD_SET_TEXTURE, CommandRing, GpuDevice,
    VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.rdna_wave import (
    MAX_GRID_GROUPS, WaveProgramError, execute_wave32, execute_wave32_grid,
)
from xpider_emu.pe_runner import create_pe_cpu

CODE=0x10000
OUTPUT=0x20000
DATA=0x30000
# s_lshl_b32 s8,s6,5; v_add_nc_u32 v0,s8,v0
LINEAR=(binary(30,8,6,133),vop2(37,0,8,0),END)
# v_lshlrev_b32 v1,2,v0; s_lshl_b32 s8,s6,7; load dword at s[8:9]+v1.
LOAD=(vop2(26,1,130,0),binary(30,8,6,135),*transfer(0xdc308000,1,8,dst=0),
      0xbf8c3f70,END)


def walk(x,y,z):
    # Independently enumerate flat group IDs, invert into coordinates.
    for i in range(x*y*z):
        plane, gx=divmod(i,x)
        gz,gy=divmod(plane,y)
        yield gx,gy,gz,x,y,z,i


class WaveGridTests(unittest.TestCase):
    def test_group_coordinates_shape_flat_index_and_lane_identity(self):
        shapes=[(x,y,z) for x,y,z in product(range(1,9),repeat=3) if x*y*z<=64]
        shapes.extend(((64,1,1),(1,64,1),(1,1,64)))
        for x,y,z in shapes:
            self.assertEqual(execute_wave32_grid(words(*LINEAR),x,y,z),
                             tuple(range(x*y*z*32)))
            for reg in range(7):
                # v_mov_b32 v0,sN broadcasts one entry register verbatim.
                program=words(vector(0,reg),END)
                result=execute_wave32_grid(program,x,y,z)
                expected=tuple(coords[reg] for coords in walk(x,y,z) for _ in range(32))
                self.assertEqual(result,expected,(x,y,z,reg))
        # The old single-wave ABI remains unchanged (all SGPRs zero).
        for reg in range(7):
            self.assertEqual(execute_wave32(words(vector(0,reg),END)),(0,)*32)

    def test_fresh_group_lds_registers_exec_vcc_and_scc(self):
        # Group zero writes private LDS, its v2 and s7, then exits with
        # empty EXEC. All later groups must see fresh LDS/VGPR/SGPR/masks.
        code=[vop2(26,1,130,0),compare(6,6,128),0] # branch over writer for nonzero
        code.extend((vector(2,159),*ds(13,1,2),0xbf8cc07f,
                     0xbe87039f,0x7d8c00c1,0xbefe0380,END))
        # An s_endpgm is a terminal decode boundary, so branch over a
        # writer to a common ending rather than placing an early END.
        code[-1]=0
        reader=len(code)
        code[2]=0xbf840000|(reader-3)
        code.extend((*ds(54,1,dst=0),0xbf8cc07f,vop2(37,0,7,0),
                     vop2(37,0,258,0),vector(4,129),vop2(1,3,128,4),
                     vop2(37,0,259,0),END))
        code[reader-1]=0xbf820000|(len(code)-1-reader)
        result=execute_wave32_grid(words(*code),4,2,1)
        self.assertEqual(result,tuple(range(32))+(0,)*(7*32))
        # At entry SCC starts clear even when group inputs are nonzero.
        # s_cselect_b32 s8, 41, 5; add to lane; all lanes active.
        scc=words(binary(10,8,169,133),vop2(37,0,8,0),binary(30,9,129,129),END)
        self.assertEqual(execute_wave32_grid(scc,2,2,2),tuple(range(5,37))*8)

    def test_readonly_window_group_addressing_and_late_error_rollback(self):
        rng=random.Random(0x8756)
        for dims in ((1,1,1),(3,2,2),(4,4,4),(1,64,1)):
            n=dims[0]*dims[1]*dims[2]
            expected=tuple(rng.getrandbits(32) for _ in range(n*32))
            data=words(*expected)
            self.assertEqual(execute_wave32_grid(words(*LOAD),*dims,global_data=data),expected)
            mem=memory();gpu=GpuDevice(mem)
            mem.write(VRAM_BASE+CODE,words(*LOAD))
            mem.write(VRAM_BASE+DATA,data)
            mem.write(VRAM_BASE+OUTPUT,b"!"*(len(data)+4))
            self.assertTrue(gpu.run_wave32_grid_buffer(CODE,len(LOAD),OUTPUT,*dims,DATA,len(data)))
            self.assertEqual(mem.read(VRAM_BASE+OUTPUT,len(data)+4),data+b"!"*4)
            self.assertEqual(mem.read(VRAM_BASE+DATA,len(data)),data)
            self.assertFalse(gpu.run_wave32_grid(CODE,len(LOAD),OUTPUT,*dims))
            before=mem.read(VRAM_BASE+OUTPUT,len(data)+4)
            self.assertFalse(gpu.run_wave32_grid_buffer(CODE,len(LOAD),OUTPUT,*dims,DATA,len(data)-4))
            self.assertEqual(mem.read(VRAM_BASE+OUTPUT,len(data)+4),before)
        # A late group reaches an instruction-budget loop; earlier groups
        # are not published even though they have already terminated.
        late=words(compare(6,6,131),0xbf85ffff,END)
        mem=memory();gpu=GpuDevice(mem)
        mem.write(VRAM_BASE+CODE,late);mem.write(VRAM_BASE+OUTPUT,b"!"*512)
        with self.assertRaises(WaveProgramError):
            execute_wave32_grid(late,4,1,1)
        self.assertFalse(gpu.run_wave32_grid(CODE,3,OUTPUT,4,1,1))
        self.assertEqual(mem.read(VRAM_BASE+OUTPUT,512),b"!"*512)

    def test_bad_dimensions_packets_and_no_mutable_window(self):
        mem=memory();gpu=GpuDevice(mem)
        code=words(*LINEAR);mem.write(VRAM_BASE+CODE,code)
        mem.write(VRAM_BASE+OUTPUT,b"!"*8192)
        for dims in ((0,1,1),(1,0,1),(1,1,0),(-1,1,1),(65,1,1),
                     (4,4,5),(True,1,1),(1,2.0,1),(0xffffffff,1,1)):
            with self.assertRaises(WaveProgramError):
                execute_wave32_grid(code,*dims)
            self.assertFalse(gpu.run_wave32_grid(CODE,len(LINEAR),OUTPUT,*dims))
        for args in ((CODE+1,len(LINEAR),OUTPUT),(CODE,0,OUTPUT),
                     (CODE,True,OUTPUT),(CODE,len(LINEAR),OUTPUT+1),
                     (CODE,len(LINEAR),CODE),(CODE,len(LINEAR),VRAM_SIZE-124)):
            self.assertFalse(gpu.run_wave32_grid(*args,1,1,1))
        for data_offset,data_size in ((CODE,4),(OUTPUT+124,4),(DATA+1,4),(DATA,3),
                                      (DATA,65540),(VRAM_SIZE-4,8)):
            self.assertFalse(gpu.run_wave32_grid_buffer(CODE,len(LINEAR),OUTPUT,2,1,1,
                                                        data_offset,data_size))
        store=words(*transfer(0xdc688000,1,8,data=0),END)
        for data in (None,bytes(128)):
            with self.assertRaises(WaveProgramError):
                execute_wave32_grid(store,1,1,1,global_data=data)
        self.assertEqual(mem.read(VRAM_BASE+OUTPUT,8192),b"!"*8192)

    def test_exact_grid_output_span_and_wrapped_ring(self):
        out=VRAM_SIZE-64*128
        c=words(*LINEAR)
        for length,perms in ((8191,"rw"),(8192,"r"),(8192,"w"),(8192,"rw")):
            mem=Memory();mem.map(VRAM_BASE+CODE,len(c),"r",c)
            mem.map(VRAM_BASE+out,length,perms,b"!"*length);gpu=GpuDevice(mem)
            self.assertEqual(gpu.run_wave32_grid(CODE,len(LINEAR),out,4,4,4),
                             length==8192 and "w" in perms)
            if "r" in perms:
                expected=words(*range(2048)) if length==8192 and "w" in perms else b"!"*length
                self.assertEqual(mem.read(VRAM_BASE+out,length),expected)
        mem=memory();gpu=GpuDevice(mem);mem.write(VRAM_BASE+CODE,c)
        mem.write(VRAM_BASE+OUTPUT,b"!"*256)
        packet=[CMD_RUN_WAVE32_GRID,CODE,len(LINEAR),OUTPUT,2,1,1]
        ring=CommandRing(gpu,COMMANDS,16);ring.read_pointer=ring.write_pointer=14
        for i,v in enumerate(packet):
            write_commands(mem,[v if i!=6 else 0],COMMANDS+(14+i)%16*4)
            ring.write_pointer=(15+i)%16
            self.assertEqual(ring.doorbell(),0)
            self.assertEqual(mem.read(VRAM_BASE+OUTPUT,256),b"!"*256)
        write_commands(mem,[1],COMMANDS+4*4)
        self.assertEqual(ring.doorbell(),1)
        self.assertEqual(mem.read(VRAM_BASE+OUTPUT,256),words(*range(64)))

    def test_guest_authored_palette_grid_and_buffer_all_backends(self):
        # Read group-major colors from a read-only window; draw a 32x2
        # texture from the 64 returned lane words. Also exercise the
        # bufferless grid command and its x-fastest ordering.
        commands=[CMD_RUN_WAVE32_GRID,CODE,len(LINEAR),OUTPUT+256,2,1,1,
                  CMD_RUN_WAVE32_GRID_BUFFER,CODE+0x100,len(LOAD),OUTPUT,2,1,1,DATA,256,
                  CMD_SET_TEXTURE,OUTPUT,32,2,CMD_DRAW_TEXTURED_QUAD,0,0,32,2,
                  CMD_FENCE,87,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        palette=tuple(0xff000000|(g*100)<<16|(lane*7)<<8|lane
                      for g in range(2) for lane in range(32))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.memory.write(VRAM_BASE+CODE,words(*LINEAR))
                cpu.memory.write(VRAM_BASE+CODE+0x100,words(*LOAD))
                cpu.memory.write(VRAM_BASE+DATA,words(*palette))
                cpu.run(max_steps=100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,87)
                self.assertEqual(cpu.memory.read(VRAM_BASE+OUTPUT+256,256),words(*range(64)))
                for y in range(2):
                    for x in range(32):
                        self.assertEqual(cpu.gpu.pixel(x,y),palette[y*32+x])
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()


if __name__=="__main__":
    unittest.main()
