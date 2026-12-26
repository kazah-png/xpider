"""Public gfx1030 raw scalar buffer reads in a bounded synthetic window."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_carry import s_mov
from tests.test_rdna_smem import load, pair, NULL
from tests.test_rdna_wave_scalar import binary, compare, vmove, words, END, MASK
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_DRAW_TEXTURED_QUAD, CMD_END, CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
    GpuDevice, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_scalar import execute_scalar, ScalarProgramError
from xpider_emu.rdna_wave import execute_wave32, execute_wave32_mutable, WaveProgramError


def descriptor(reg, base, size, last=0):
    return (*pair(reg,base),*s_mov(reg+2,size),*s_mov(reg+3,last))


class ScalarBufferTests(unittest.TestCase):
    def test_seeded_raw_resources_and_full_group_reads(self):
        rng=random.Random(0x5b0ff)
        raw=rng.randbytes(65536)
        ledger=struct.unpack("<16384I",raw)
        for op in range(8,13):
            count=1<<(op-8)
            cases=[]
            for _ in range(96):
                start=rng.randrange(16385-count)
                size=rng.randrange(count*4,65536-4*start+1)
                offset=rng.randrange(size//4-count+1)
                immediate=rng.randrange(offset+1)
                cases.append((start,size,offset-immediate,immediate))
            cases.extend(((0,count*4,0,0),(16384-count,count*4,0,0),
                          (0,65536,0,16384-count),(0,65536,16384-count,0),
                          (1,count*4+3,0,0)))
            for i,(start,size,off,imm) in enumerate(cases):
                rsrc=(0,4,28)[i%3]
                dst=(0,16,32-count)[i%3]
                # The fourth word is unused by SMEM unless it is explicitly
                # named as the ordinary unsigned offset register.
                selector=rsrc+3 if off else NULL
                last=off*4 if off else rng.getrandbits(32)
                prefix=(*descriptor(rsrc,start*4,size,last),
                        *load(op,dst,rsrc,selector,imm*4),0xbf8cc07f)
                expected=ledger[start+off+imm:start+off+imm+count]
                self.assertEqual(len(expected),count)
                for j,want in enumerate(expected):
                    self.assertEqual(execute_wave32(words(*prefix,vmove(dst+j),END),
                                                    global_data=raw),(want,)*32,(op,i,j))

    def test_descriptor_and_offset_aliases_with_empty_exec(self):
        raw=words(*range(16,40))
        for op in range(8,13):
            count=1<<(op-8)
            prefix=(*descriptor(0,4,92,4),compare(0,128,128),0x7d8c00c1,
                    *s_mov(126,0),*load(op,0,0,3,4))
            self.assertEqual(execute_wave32(words(*prefix,vmove(129),END),global_data=raw),
                             tuple(range(32)))
            for j in range(count):
                code=words(*prefix,*s_mov(126,MASK),vmove(j),END)
                self.assertEqual(execute_wave32(code,global_data=raw),(19+j,)*32)
            code=words(*prefix,binary(10,30,129,128),*s_mov(126,MASK),vmove(30),END)
            self.assertEqual(execute_wave32(code,global_data=raw),(1,)*32)
            code=words(*prefix,0xbe9f036a,*s_mov(126,MASK),vmove(31),END)
            self.assertEqual(execute_wave32(code,global_data=raw),(MASK,)*32)

    def test_declared_extent_and_explicit_window_are_independent_bounds(self):
        raw=bytes(256)
        for op in range(8,13):
            count=1<<(op-8);size=count*4
            cases=((0,0,0,0),(0,size-1,0,0),(0,size,4,0),
                   (0,size,0,4),(256-size+4,size,0,0),
                   (0,257,0,0),(1<<32,size,0,0),
                   ((1<<48)-4,size,0,0),(0,MASK,0,0),
                   (0,256,MASK&~3,0),(0,256,0,0xffffc))
            for base,extent,off,imm in cases:
                code=words(*descriptor(4,base,extent,off),*s_mov(126,0),
                           *load(op,16,4,7,imm),END)
                with self.assertRaisesRegex(WaveProgramError,"scalar buffer resource"):
                    execute_wave32(code,global_data=raw)
            # Even with a larger window, the record must fit in the
            # descriptor. Fractional trailing bytes do not round up.
            exact=words(*descriptor(4,4,size+7,4),*load(op,16,4,7),vmove(16),END)
            self.assertEqual(execute_wave32(exact,global_data=raw),(0,)*32)
            partial=words(*descriptor(4,4,size+3,4),*load(op,16,4,7),END)
            with self.assertRaises(WaveProgramError):
                execute_wave32(partial,global_data=raw)

    def test_reject_unsupported_descriptor_modes_and_bad_encodings(self):
        raw=bytes(256)
        for op in range(8,13):
            count=1<<(op-8)
            for base,off,imm in ((1,0,0),(0,3,0),(0,0,2),
                                 (1<<48,0,0),(1<<62,0,0),(1<<63,0,0)):
                code=words(*descriptor(4,base,128,off),*load(op,16,4,7,imm),END)
                with self.assertRaisesRegex(WaveProgramError,"descriptor or alignment"):
                    execute_wave32(code,global_data=raw)
            first,second=load(op,16,28)
            for bit in range(13,18):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first|1<<bit,second,END),global_data=raw)
            for bit in range(20,25):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first,second|1<<bit,END),global_data=raw)
            for dst,base,off in ((32,4,NULL),(106,4,NULL),(16,2,NULL),
                                 (16,30,NULL),(16,32,NULL),(16,4,32),
                                 (16,4,106),(16,4,124),(16,4,126)):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*load(op,dst,base,off),END),global_data=raw)
            if count>1:
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*load(op,31,28),END),global_data=raw)
            for code in (words(first),words(0xbf820001,first,second,END)):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(code,global_data=raw)
            unreachable=words(0xbf820002,first,second,END)
            with self.assertRaisesRegex(WaveProgramError,"explicit data window"):
                execute_wave32(unreachable)
            self.assertEqual(execute_wave32(unreachable,global_data=raw),tuple(range(32)))
            with self.assertRaises(ScalarProgramError):
                execute_scalar(words(first,second,END))

    def test_mutable_visibility_and_transactional_rollback(self):
        # Earlier stores are visible even when the subsequent scalar load
        # has empty EXEC; a later descriptor failure publishes nothing.
        prefix=(*descriptor(4,0,4),*s_mov(126,1),vmove(170),0xdc708000,0x007d0001,
                *s_mov(126,0),*load(8,12,4),*s_mov(126,1),vmove(12),
                0xdc708004,0x007d0001)
        original=words(7,8)
        self.assertEqual(execute_wave32_mutable(words(*prefix,END),global_data=original),
                         words(42,42))
        mem=Memory();mem.map(VRAM_BASE,VRAM_SIZE,"rw")
        gpu=GpuDevice(mem);code_at,data_at,out=0x10000,0x20000,0x30000
        fault=words(*prefix,*load(8,12,4,NULL,4),END)
        mem.write(VRAM_BASE+code_at,fault);mem.write(VRAM_BASE+data_at,original)
        self.assertFalse(gpu.run_wave32_mutable(code_at,len(fault)//4,data_at,8))
        self.assertEqual(mem.read(VRAM_BASE+data_at,8),original)
        fault=words(*descriptor(4,0,4),*load(9,12,4),END)
        mem.write(VRAM_BASE+code_at,fault);mem.write(VRAM_BASE+out,b"!"*128)
        self.assertFalse(gpu.run_wave32_buffer(code_at,len(fault)//4,out,data_at,8))
        self.assertEqual(mem.read(VRAM_BASE+out,128),b"!"*128)

    def test_guest_draws_uniform_colour_from_raw_resource(self):
        palette=words(0xff0000ff,0xff00ff00,0xffff0000,0xff102030,0xff405060)
        shader=words(*descriptor(28,4,16),*load(10,16,28),0xbf8cc07f,vmove(19),END)
        out,data_at=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        commands=[CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader)//4,out,data_at,len(palette),
                  CMD_SET_TEXTURE,out,32,1,CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.memory.write(TEXTURE_ADDRESS,shader)
                cpu.memory.write(VRAM_BASE+data_at,palette)
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.present()[:128],words(*([0xff405060]*32)))
                self.assertEqual(cpu.memory.read(VRAM_BASE+data_at,len(palette)),palette)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
