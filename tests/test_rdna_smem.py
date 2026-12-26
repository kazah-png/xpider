"""Public gfx1030 scalar loads from the explicitly supplied data window."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_carry import s_mov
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

NULL=125
U64=(1<<64)-1


def load(op,dst,base,soffset=NULL,imm=0):
    return (0xf4000000 | op<<18 | dst<<6 | (base//2),
            soffset<<25 | (imm&0x1fffff))


def pair(reg,value):
    return (*s_mov(reg,value&MASK),*s_mov(reg+1,value>>32))


class ScalarMemoryTests(unittest.TestCase):
    def test_seeded_signed_offsets_and_complete_record_boundaries(self):
        rng=random.Random(0x5ca1a)
        data=rng.randbytes(65536)
        for op in range(5):
            n=1<<op
            # Work in dword addresses for the independent oracle; vary the
            # ignored low bits of every component separately.
            cases=[]
            for _ in range(96):
                a=rng.randrange(16385-n)
                c=rng.randrange(1,1024)
                b=rng.randrange(-c,min(1024,16384-n-a-c)+1)
                cases.append((a,b,c,4*a+rng.randrange(4),4*b+rng.randrange(4),
                              4*c+rng.randrange(4),4))
            cases.extend([(0,0,0,3,3,0,NULL),
                          (16384-n,0,0,4*(16384-n)+3,2,0,NULL),
                          (0,16384-n,0,1,4*(16384-n)+3,0,NULL),
                          (0,-262144,262144,3,-1048576,1048579,4)])
            for i,(a,b,c,base,imm,off,selector) in enumerate(cases):
                dst=(0,16,32-n)[i%3]
                if n>=4:dst-=dst%4
                elif n==2:dst-=dst%2
                prefix=(*pair(0,base),*s_mov(4,off),
                        *load(op,dst,0,selector,imm),0xbf8cc07f)
                expected=struct.unpack_from(f"<{n}I",data,4*(a+b+c))
                for j,want in enumerate(expected):
                    code=words(*prefix,vmove(dst+j),END)
                    self.assertEqual(execute_wave32(code,global_data=data),(want,)*32,
                                     (op,i,j,base,imm,off))

    def test_source_destination_aliases_and_scalar_execution_with_empty_exec(self):
        data=words(*range(16,33))
        for op in range(5):
            count=1<<op
            # Base s[0:1] lies in the destination group, and s0 is also
            # the offset register. The address must be read before any
            # destination word changes.
            prefix=(*pair(0,4),compare(0,128,128),0x7d8c00c1,
                    *s_mov(126,0),*load(op,0,0,0,-4))
            for j in range(count):
                code=words(*prefix,*s_mov(126,MASK),vmove(j),END)
                self.assertEqual(execute_wave32(code,global_data=data),(17+j,)*32)
            # Restore EXEC only after confirming the vector move was masked;
            # scalar SCC and VCC are unchanged by the synchronous read.
            self.assertEqual(execute_wave32(words(*prefix,vmove(129),END),global_data=data),
                             tuple(range(32)))
            code=words(*prefix,binary(10,30,129,128),*s_mov(126,MASK),vmove(30),END)
            self.assertEqual(execute_wave32(code,global_data=data),(1,)*32)
            code=words(*prefix,0xbe9f036a,*s_mov(126,MASK),vmove(31),END)
            self.assertEqual(execute_wave32(code,global_data=data),(MASK,)*32)

    def test_invalid_span_and_negative_effective_offset_even_with_empty_exec(self):
        for op in range(5):
            size=4*(1<<op)
            data=bytes(size)
            for base,off,imm,selector in ((4,0,0,NULL),(0,0,4,NULL),(0,4,0,4),
                                          (0,0,-4,NULL),(4,0,-4,4),
                                          (0,3,-1,4),(1<<32,0,0,NULL),
                                          (U64,4,0,4),(0,MASK,0,4),
                                          (0,0,1048575,NULL)):
                code=words(*pair(2,base),*s_mov(4,off),*s_mov(126,0),
                           *load(op,16,2,selector,imm),END)
                with self.assertRaises(WaveProgramError):execute_wave32(code,global_data=data)
            with self.assertRaises(WaveProgramError):
                execute_wave32(words(*load(op,16,2)),global_data=data)
            if size>4:
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*load(op,16,2),END),global_data=bytes(size-4))

    def test_strict_encoding_and_data_window_even_when_unreachable(self):
        for op in range(5):
            first,second=load(op,16,2)
            for bit in range(13,18):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first|1<<bit,second,END),global_data=bytes(64))
            for bit in range(21,25):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first,second|1<<bit,END),global_data=bytes(64))
            for dst,base,off in ((32,2,NULL),(106,2,NULL),(126,2,NULL),(16,32,NULL),
                                 (16,62,NULL),(16,2,32),(16,2,106),(16,2,124),
                                 (16,2,126)):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*load(op,dst,base,off),END),global_data=bytes(64))
            if op:
                for dst in (31,17):
                    with self.assertRaises(WaveProgramError):
                        execute_wave32(words(*load(op,dst,2),END),global_data=bytes(64))
            with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                execute_wave32(words(0xbf820001,first,second,END),global_data=bytes(64))
            with self.assertRaises(WaveProgramError):
                execute_wave32(words(0xbf820002,first,second,END))
            self.assertEqual(execute_wave32(words(0xbf820002,first,second,END),global_data=bytes(4)),
                             tuple(range(32)))
            with self.assertRaises(ScalarProgramError):
                execute_scalar(words(first,second,END))
        for op in (5,7,13,32,36):
            with self.assertRaises(WaveProgramError):
                execute_wave32(words(*load(op,16,2),END),global_data=bytes(64))

    def test_mutable_snapshot_visibility_and_late_failure_do_not_publish(self):
        # Store lane 0's 42 at offset 0. Read it even with EXEC empty,
        # restore lane 0 and copy the scalar result to word 1.
        prefix=(*s_mov(126,1),vmove(170),0xdc708000,0x007d0001,
                *s_mov(126,0),*load(0,4,2),*s_mov(126,1),vmove(4),
                0xdc708004,0x007d0001)
        original=words(7,8)
        self.assertEqual(execute_wave32_mutable(words(*prefix,END),global_data=original),words(42,42))
        self.assertEqual(original,words(7,8))
        mem=Memory();mem.map(VRAM_BASE,VRAM_SIZE,"rw")
        gpu=GpuDevice(mem);code_at,data_at,out=0x10000,0x20000,0x30000
        fault=words(*prefix,*load(0,4,2,NULL,8),END)
        mem.write(VRAM_BASE+code_at,fault);mem.write(VRAM_BASE+data_at,original)
        self.assertFalse(gpu.run_wave32_mutable(code_at,len(fault)//4,data_at,8))
        self.assertEqual(mem.read(VRAM_BASE+data_at,8),original)
        # A read-only failed dispatch leaves a previously published output
        # and the supplied data window untouched.
        failed=words(*load(4,16,2),END)
        mem.write(VRAM_BASE+code_at,failed);mem.write(VRAM_BASE+out,b"!"*128)
        self.assertFalse(gpu.run_wave32_buffer(code_at,len(failed)//4,out,data_at,8))
        self.assertEqual(mem.read(VRAM_BASE+out,128),b"!"*128)
        self.assertEqual(mem.read(VRAM_BASE+data_at,8),original)

    def test_guest_uses_uniform_sgpr_palette_with_all_execution_paths(self):
        # Read four arbitrary RGBA words as scalar constants. The final
        # scalar is broadcast to a complete synthetic texture row.
        palette=words(0xff0000ff,0xff00ff00,0xffff0000,0xff102030)
        shader=words(*load(2,28,2),0xbf8cc07f,vmove(31),END)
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
                self.assertEqual(cpu.gpu.present()[:128],words(*([0xff102030]*32)))
                self.assertEqual(cpu.memory.read(VRAM_BASE+data_at,len(palette)),palette)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
