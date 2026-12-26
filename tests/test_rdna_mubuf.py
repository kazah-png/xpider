"""Public gfx1030 dword buffer reads in explicitly bounded raw resources."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_carry import s_mov
from tests.test_rdna_global_scalar_base import vector, literal
from tests.test_rdna_round import vop2
from tests.test_rdna_smem_buffer import descriptor
from tests.test_rdna_wave_scalar import binary, compare, words, END, MASK
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_DRAW_TEXTURED_QUAD, CMD_END, CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
    GpuDevice, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_scalar import execute_scalar, ScalarProgramError
from xpider_emu.rdna_wave import execute_wave32, execute_wave32_mutable, WaveProgramError

# Dword, dwordx2, dwordx3, dwordx4, verified with LLVM gfx1030.
OPS = ((12, 1), (13, 2), (15, 3), (14, 4))
RAW_FLAGS = 0x31014000


def load(op, dst=16, rsrc=28, addr=31, soffset=128, imm=0, offen=True):
    return (0xe0000000 | op << 18 | int(offen) << 12 | imm,
            soffset << 24 | (rsrc // 4) << 16 | dst << 8 | addr)


def resource(reg, base, size, flags=RAW_FLAGS):
    return descriptor(reg, base, size, flags)


class VectorBufferTests(unittest.TestCase):
    def test_seeded_resources_masked_reads_and_destination_aliases(self):
        rng = random.Random(0xB0FF)
        data = rng.randbytes(65536)
        ledger = struct.unpack("<16384I", data)
        for op, count in OPS:
            for i in range(100):
                rsrc = (0, 4, 28)[i % 3]
                dst = 32 - count if i % 2 else 4
                offen = i % 4 != 0
                stride = (1 << rng.randrange(3)) if offen else 0
                span = 31 * stride + count
                start = 0 if i == 0 else rng.randrange(16385 - span)
                if i == 1:
                    start = 16384 - span
                max_off = 16384 - start - span
                offset = rng.randrange(max_off + 1)
                imm = min(1023, offset) if i % 3 == 0 else rng.randrange(min(1023, offset) + 1)
                scalar = offset - imm
                extent = (offset + span) * 4
                if i % 3 == 2:
                    extent += rng.randrange(65536 - start*4 - extent + 1)
                soffset = 128 if scalar == 0 else 24
                mask = MASK if i < 2 else rng.getrandbits(32)
                prefix = [*resource(rsrc, start * 4, extent), *s_mov(24, scalar*4)]
                prefix += [vector(dst+j, 170) for j in range(count)]
                if offen:
                    prefix += [vop2(26, 31, 128+((stride*4).bit_length()-1), 0)]
                prefix += [*s_mov(126, mask), *load(op, dst, rsrc,
                          31 if offen else 0, soffset, imm*4, offen),
                          0xbf8c3f70, *s_mov(126, MASK)]
                for j in range(count):
                    expected = tuple(
                        ledger[start+offset+lane*stride+j] if mask & (1 << lane)
                        else lane*stride*4 if offen and dst+j == 31 else 42
                        for lane in range(32))
                    self.assertEqual(execute_wave32(words(*prefix, vector(0,256+dst+j), END),
                                                    global_data=data), expected, (op,i,j))

    def test_independent_resource_alignment_and_unsigned_bounds(self):
        data = words(*range(64))
        for op, count in OPS:
            size = 4*count
            for base, extent, off, imm, lane_off in (
                    (1,size,0,0,0),(0,size,1,0,0),(0,size,0,1,0),(0,size,0,0,2),
                    (0,size-1,0,0,0),(0,size,4,0,0),(0,size,0,4,0),
                    (0,size,0,0,4),(256-size+4,size,0,0,0),(0,257,0,0,0),
                    (1<<32,size,0,0,0),(0,MASK,0,0,0),
                    (0,size,MASK&~3,4,0),(0,size,0,4,MASK&~3)):
                code=words(*resource(0,base,extent),*s_mov(24,off),
                           *literal(31,lane_off),*load(op,16,0,31,24,imm),END)
                with self.assertRaises(WaveProgramError, msg=(op,base,extent,off,imm,lane_off)):
                    execute_wave32(code,global_data=data)
            exact=words(*resource(0,4,size+7),*s_mov(24,4),*literal(31,0),
                        *load(op,16,0,31,24),vector(0,256+16+count-1),END)
            self.assertEqual(execute_wave32(exact,global_data=data),(count+1,)*32)
            partial=words(*resource(0,4,size+3),*s_mov(24,4),*literal(31,0),
                          *load(op,16,0,31,24),END)
            with self.assertRaises(WaveProgramError):
                execute_wave32(partial,global_data=data)

    def test_inactive_lanes_and_flags(self):
        data=words(*range(64))
        for op,count in OPS:
            prefix=(*resource(28,0,count*4),compare(0,128,128),0x7d8c00c1,
                    vop2(26,31,130,0),vector(16,170),*s_mov(126,1),
                    *load(op),0xbe9e037e,0xbe9f036a,*s_mov(126,MASK))
            # Only lane 0 may read; all others' addresses would be invalid
            # for at least one component. SCC/VCC are unaffected.
            self.assertEqual(execute_wave32(words(*prefix,vector(0,272),END),
                                            global_data=data),(0,)+(42,)*31)
            self.assertEqual(execute_wave32(words(*prefix,binary(10,23,129,128),
                                               vector(0,23),END),global_data=data),(1,)*32)
            self.assertEqual(execute_wave32(words(*prefix,vector(0,31),END),
                                            global_data=data),(MASK,)*32)
            self.assertEqual(execute_wave32(words(*prefix,vector(0,30),END),
                                            global_data=data),(1,)*32)
            empty=words(*resource(28,0,0),*literal(31,MASK),*s_mov(126,0),
                        *load(op),*s_mov(126,MASK),END)
            self.assertEqual(execute_wave32(empty,global_data=data),tuple(range(32)))
            invalid=words(*resource(28,0,257),*s_mov(126,0),*load(op),END)
            with self.assertRaises(WaveProgramError):
                execute_wave32(invalid,global_data=data)

    def test_reject_unsupported_modes_and_missing_window(self):
        data=bytes(256)
        for op,count in OPS:
            first,second=load(op)
            for bit in (13,14,15,16,17,25):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first|1<<bit,second,END),global_data=data)
            for bit in (21,22,23):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first,second|1<<bit,END),global_data=data)
            for dst,rsrc,addr,soff,offen in (
                    (32,0,31,128,True),(16,32,31,128,True),
                    (16,0,32,128,True),(16,0,31,32,True),
                    (16,0,31,124,True),(16,0,31,129,True),
                    (16,0,31,128,False)):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*load(op,dst,rsrc,addr,soff,0,offen),END),
                                   global_data=data)
            if count > 1:
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*load(op,31),END),global_data=data)
            for base in (1<<48,1<<62,1<<63):
                code=words(*resource(28,base,256),*load(op),END)
                with self.assertRaises(WaveProgramError):
                    execute_wave32(code,global_data=data)
            for bit in range(32):
                code=words(*resource(28,0,256,RAW_FLAGS^1<<bit),*load(op),END)
                with self.assertRaises(WaveProgramError):
                    execute_wave32(code,global_data=data)
            for code in (words(first),words(0xbf820001,first,second,END)):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(code,global_data=data)
            skipped=words(0xbf820002,first,second,END)
            with self.assertRaisesRegex(WaveProgramError,"explicit data window"):
                execute_wave32(skipped)
            self.assertEqual(execute_wave32(skipped,global_data=data),tuple(range(32)))
            with self.assertRaises(ScalarProgramError):
                execute_scalar(words(first,second,END))

    def test_mutable_visibility_and_transactional_rollback(self):
        original=words(7,8)
        prefix=(*resource(28,0,4),*s_mov(126,1),vector(1,170),
                0xdc708000,0x00000100,*load(12,1,28,0,128,0,False),
                0xdc708004,0x00000100)
        self.assertEqual(execute_wave32_mutable(words(*prefix,END),global_data=original),
                         words(42,42))
        mem=Memory();mem.map(VRAM_BASE,VRAM_SIZE,"rw")
        gpu=GpuDevice(mem);code_at,data_at,out=0x10000,0x20000,0x30000
        fault=words(*prefix,*load(12,1,28,0,128,4,False),END)
        mem.write(VRAM_BASE+code_at,fault);mem.write(VRAM_BASE+data_at,original)
        self.assertFalse(gpu.run_wave32_mutable(code_at,len(fault)//4,data_at,8))
        self.assertEqual(mem.read(VRAM_BASE+data_at,8),original)
        # A late active lane fails after earlier reads succeeded.
        fault=words(*resource(28,0,8),vop2(26,31,130,0),*s_mov(126,7),
                    *load(12,31),END)
        mem.write(VRAM_BASE+code_at,fault);mem.write(VRAM_BASE+out,b"!"*128)
        self.assertFalse(gpu.run_wave32_buffer(code_at,len(fault)//4,out,data_at,8))
        self.assertEqual(mem.read(VRAM_BASE+out,128),b"!"*128)

    def test_guest_draws_lane_palette_from_raw_resource(self):
        palette=words(0xff000000,*[0xff000000|i*0x00080305 for i in range(32)])
        shader=words(*resource(28,4,128),vop2(26,31,130,0),
                     *load(12,0),0xbf8c3f70,END)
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
                self.assertEqual(cpu.gpu.present()[:128],palette[4:])
                self.assertEqual(cpu.memory.read(VRAM_BASE+data_at,len(palette)),palette)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
