"""Public gfx1030 dword/qword scalar bitfields in the bounded dispatches."""
import itertools
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET
from tests.test_gpu_resolve import memory
from tests.test_rdna_wave_scalar import words, mov, binary, vmove, END, MASK
from tests.test_rdna_scalar64 import pair, condition
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_DRAW_TEXTURED_QUAD, CMD_END, CMD_RUN_SCALAR, CMD_RUN_WAVE32,
                            CMD_SET_TEXTURE, GpuDevice, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_scalar import execute_scalar, ScalarProgramError
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

ENCODINGS = (
    (37,0,2,3,0x92800302), (39,0,1,2,0x93800201),
    (40,0,1,2,0x94000201), (41,0,2,4,0x94800402),
    (42,0,2,4,0x95000402),
)
EXTRACTS = ((39,32,False),(40,32,True),(41,64,False),(42,64,True))


def fields(offset,width,noise=0):
    return offset | (width<<16) | (noise & 0xff80ffc0)


def oracle(a,offset,width,bits,signed):
    if not width:
        return 0
    chars=f"{a:0{bits}b}"[::-1][offset:offset+width][::-1]
    extension=chars[0] if signed else "0"
    return int(extension*(bits-width)+chars,2)


class ScalarFieldsTests(unittest.TestCase):
    def assert_both(self,prefix,reg,want):
        self.assertEqual(execute_scalar(words(*prefix,mov(0,reg),END)),want)
        self.assertEqual(execute_wave32(words(*prefix,vmove(reg),END)),(want,)*32)

    def verify(self,prefix,dst,bits,want,scc):
        self.assert_both(prefix,dst,want&MASK)
        if bits==64:
            self.assert_both(prefix,dst+1,want>>32)
        self.assert_both((*prefix,binary(10,6,129,128)),6,scc)

    def test_exact_encodings_and_all_in_word_extraction_ranges(self):
        for op,dst,a,b,expected in ENCODINGS:
            self.assertEqual(binary(op,dst,a,b),expected)
        rng=random.Random(394142)
        for op,bits,signed in EXTRACTS:
            for offset in range(bits):
                for width in range(bits-offset+1):
                    # Independent bit-string oracle includes fields spanning
                    # the word boundary and the zero/full-width endpoints.
                    a=rng.getrandbits(bits)
                    param=fields(offset,width,rng.getrandbits(32))
                    if bits==32:
                        param |= rng.randrange(2)<<5
                    dst=(2,30)[(width+offset)%2]
                    prefix=(*pair(2,a),) if bits==64 else (mov(2,255),a)
                    prefix=(*prefix,mov(31,255),param,condition((width+offset)%2),
                            binary(op,dst,2,31))
                    want=oracle(a,offset,width,bits,signed)
                    self.verify(prefix,dst,bits,want,int(want!=0))

    def test_all_qword_mask_widths_offsets_and_source_aliases(self):
        rng=random.Random(3700)
        for width,offset in itertools.product(range(64),repeat=2):
            a=width|rng.getrandbits(26)<<6
            b=offset|rng.getrandbits(26)<<6
            # The frequency of source aliases exercises both halves of
            # the destination; the two inputs remain separate dwords.
            scc=(width+offset)%2
            want=sum(2**i for i in range(64) if offset<=i<offset+width)
            for dst in (2,30):
                prefix=(mov(2,255),a,mov(31,255),b,condition(scc),binary(37,dst,2,31))
                self.verify(prefix,dst,64,want,scc)
        for src0,src1,literal,a,b in ((129,255,63,1,63),(255,160,63,63,32),
                                      (193,193,None,MASK,MASK),(128,192,None,0,64)):
            word=(binary(37,30,src0,src1),)+( () if literal is None else (literal,))
            want=sum(2**i for i in range(64) if b%64<=i<b%64+a%64)
            self.verify((condition(1),*word),30,64,want,1)

    def test_signed_edges_inline_literal_and_destination_aliases(self):
        for op,bits,signed in EXTRACTS:
            for a in (0,1,(1<<bits)-1,1<<(bits-1),(1<<(bits-1))-1):
                for offset,width in ((0,0),(0,1),(bits-1,1),(0,bits),(bits//2,bits//2)):
                    param=fields(offset,width)
                    if bits==64:
                        prefix=(*pair(30,a),condition(1),binary(op,30,30,255),param)
                    else:
                        prefix=(mov(30,255),a,condition(1),binary(op,30,30,255),param)
                    want=oracle(a,offset,width,bits,signed)
                    self.verify(prefix,30,bits,want,int(want!=0))
            # Inline zero-width selector, ordinary even/odd count aliases.
            prefix=(*pair(30,(1<<64)-1),) if bits==64 else (mov(30,255),MASK)
            self.verify((*prefix,condition(1),binary(op,30,30,128)),30,bits,0,0)

    def test_empty_exec_preserves_masks_and_runs_uniform_fields(self):
        prefix=(0x7d8c00c1,0xbe813c80,*pair(2,0x8000000000000000),
                binary(42,30,2,255),fields(63,1),
                binary(37,4,129,191),binary(10,6,129,128),
                mov(7,106),mov(8,126))
        for reg,want in ((30,MASK),(31,MASK),(4,0),(5,0x80000000),(6,1),(7,MASK),(8,0)):
            self.assertEqual(execute_wave32(words(*prefix,mov(126,1),vmove(reg),END)),(want,)*32)

    def test_rejected_fields_operands_and_literal_targets_preserve_output(self):
        programs=[]
        for op,bits,_ in EXTRACTS:
            for offset,width in ((0,bits+1),(bits-1,2),(bits-1,127),(1,bits)):
                prefix=(*pair(2,0),) if bits==64 else (mov(2,128),)
                programs.append((*prefix,binary(op,30,2,255),fields(offset,width),END))
            programs.extend(((binary(op,32,2,128),END),(binary(op,30,2,249),END),
                             (binary(op,30,2,255),),
                             (0xbf820001,binary(op,30,2,255),0,END)))
        for op in (37,41,42):
            programs.extend(((binary(op,31,2,3),END),(binary(op,1,2,3),END),
                             (binary(op,30,106,3),END)))
        for op in (41,42):
            programs.extend(((binary(op,30,3,128),END),(binary(op,30,31,128),END),
                             (binary(op,30,255,128),0,END)))
        programs.extend(((binary(37,30,255,255),0,END),
                         (binary(37,30,2,249),END),(binary(37,30,255,2),),
                         (0xbf820001,binary(37,30,255,2),0,END)))
        mem=memory()
        gpu=GpuDevice(mem)
        out=TEXTURE_OFFSET+512
        mem.write(VRAM_BASE+out,b"!"*128)
        for program in programs:
            code=words(*program)
            with self.assertRaises(ScalarProgramError):
                execute_scalar(code)
            with self.assertRaises(WaveProgramError):
                execute_wave32(code)
            mem.write(VRAM_BASE+TEXTURE_OFFSET,code)
            self.assertFalse(gpu.run_scalar(TEXTURE_OFFSET,len(program),out))
            self.assertFalse(gpu.run_wave32(TEXTURE_OFFSET,len(program),out))
            self.assertEqual(mem.read(VRAM_BASE+out,128),b"!"*128)

    def test_guest_draws_extracted_high_word_and_mask_in_both_dispatches(self):
        # Read both the extracted qword and the generated mask before
        # composing the pixel; the mask keeps just its low 24 colour bits.
        prefix=(*pair(2,0x0033445500000000),binary(41,30,2,255),fields(32,24),
                binary(37,4,255,128),24,
                binary(14,0,30,4),binary(16,0,0,255),0xff000000)
        scalar=(*prefix,END)
        wave=(*prefix,vmove(0),END)
        wave_code=TEXTURE_OFFSET+128
        scalar_out=TEXTURE_OFFSET+256
        wave_out=TEXTURE_OFFSET+260
        commands=[CMD_RUN_SCALAR,TEXTURE_OFFSET,len(scalar),scalar_out,
                  CMD_SET_TEXTURE,scalar_out,1,1,CMD_DRAW_TEXTURED_QUAD,0,0,1,1,
                  CMD_RUN_WAVE32,wave_code,len(wave),wave_out,
                  CMD_SET_TEXTURE,wave_out,32,1,CMD_DRAW_TEXTURED_QUAD,1,0,32,1,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        expected=words(0xff334455)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                write_commands(cpu.memory,scalar,VRAM_BASE+TEXTURE_OFFSET)
                write_commands(cpu.memory,wave,VRAM_BASE+wave_code)
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.memory.read(VRAM_BASE+scalar_out,4),expected)
                self.assertEqual(cpu.memory.read(VRAM_BASE+wave_out,128),expected*32)
                self.assertEqual(cpu.gpu.present()[:132],expected*33)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
