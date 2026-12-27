"""Public gfx1030 SOPK immediate arithmetic and comparisons in both dispatches."""
import itertools
import operator
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET
from tests.test_gpu_resolve import memory
from tests.test_rdna_wave_scalar import words, mov, binary, vmove, END, MASK
from tests.test_rdna_scalar64 import condition
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_DRAW_TEXTURED_QUAD, CMD_END, CMD_RUN_SCALAR, CMD_RUN_WAVE32,
                            CMD_SET_TEXTURE, GpuDevice, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_scalar import execute_scalar, ScalarProgramError
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

OPS=(0,*range(2,17))
ENCODINGS=(0xb0001234,0xb1001234,0xb1801234,0xb2001234,0xb2801234,
           0xb3001234,0xb3801234,0xb4001234,0xb4801234,0xb5001234,
           0xb5801234,0xb6001234,0xb6801234,0xb7001234,0xb7801234,0xb8001234)
PREDICATES=(operator.eq,operator.ne,operator.gt,operator.ge,operator.lt,operator.le)


def sopk(op,dst,immediate):
    return 0xb0000000 | op<<23 | dst<<16 | immediate


def oracle(op,a,k,scc):
    signed=int.from_bytes(k.to_bytes(2,"little"),"little",signed=True)
    old=int.from_bytes(a.to_bytes(4,"little"),"little",signed=True)
    if op in (0,2):
        return (signed%2**32 if op==0 or scc else a),scc
    if op<15:
        compare=PREDICATES[(op-3)%6]
        return a,int(compare(old,signed) if op<9 else compare(a,k))
    total=old + signed if op==15 else old*signed
    data=total%2**32
    # Compare exact signed mathematical sum to the signed result after
    # dword serialization; multiplicative truncation leaves SCC alone.
    overflow=total!=int.from_bytes(data.to_bytes(4,"little"),"little",signed=True)
    return data,int(overflow) if op==15 else scc


class ScalarImmediateTests(unittest.TestCase):
    def assert_both(self,prefix,reg,want):
        self.assertEqual(execute_scalar(words(*prefix,mov(0,reg),END)),want)
        self.assertEqual(execute_wave32(words(*prefix,vmove(reg),END)),(want,)*32)

    def verify(self,op,a,k,scc,dst):
        prefix=(mov(dst,255),a,condition(scc),sopk(op,dst,k))
        want,flag=oracle(op,a,k,scc)
        self.assert_both(prefix,dst,want)
        self.assert_both((*prefix,binary(10,6,129,128)),6,flag)

    def test_exact_encodings_and_every_move_immediate(self):
        for op,expected in zip(OPS,ENCODINGS):
            self.assertEqual(sopk(op,0,0x1234),expected)
        for k in range(65536):
            dst=k%32
            scc=k&1
            prefix=(condition(scc),sopk(0,dst,k))
            self.assert_both(prefix,dst,int.from_bytes(k.to_bytes(2,"little"),"little",signed=True)%2**32)
            # Sample every upper byte and the two sign boundaries for
            # SCC separately; all 65,536 data words above execute in both.
            if k%256==0 or k in (0x7fff,0xffff):
                self.assert_both((*prefix,binary(10,6,129,128)),6,scc)

    def test_all_forms_signed_unsigned_boundaries_and_seeded_inputs(self):
        a_values=(0,1,0x7fff,0x8000,0xffff,0x10000,0x7fffffff,0x80000000,
                  0xffff7fff,0xffff8000,0xffffffff)
        k_values=(0,1,0x7ffe,0x7fff,0x8000,0x8001,0xfffe,0xffff)
        rng=random.Random(103023)
        for op in OPS:
            for a,k,scc in itertools.product(a_values,k_values,(0,1)):
                self.verify(op,a,k,scc,31 if scc else 0)
            for _ in range(128):
                self.verify(op,rng.getrandbits(32),rng.getrandbits(16),rng.randrange(2),
                            rng.randrange(32))

    def test_conditional_moves_and_addk_branches_use_single_word_boundaries(self):
        # A taken compare branch lands on the next compact instruction,
        # not on an imagined literal word. SCC reflects comparison
        # and addition overflow, not the result of MOVK/MULK.
        for k in (0x8000,0x7fff):
            prefix=(sopk(0,1,k),sopk(7,1,0),
                    0xbf850002,sopk(0,2,0),0xbf820001,sopk(0,2,0x1111),
                    sopk(16,2,0xffff),sopk(2,2,0x1234))
            # Independent path: negative takes compare and retains SCC
            # through MULK, so CMOVK chooses 0x1234; nonnegative
            # takes the unconditional jump and leaves zero.
            self.assert_both(prefix,2,0x1234 if k==0x8000 else 0)
        prefix=(mov(3,255),0x7fffffff,sopk(15,3,1),sopk(2,4,0xfffe))
        self.assert_both(prefix,3,0x80000000)
        self.assert_both(prefix,4,0xfffffffe)

    def test_empty_exec_runs_uniform_ops_and_preserves_vector_masks(self):
        prefix=(0x7d8c00c1,0xbe813c80,  # VCC=all, EXEC=empty
                sopk(0,30,0x8000),sopk(15,30,0x7fff),
                sopk(3,30,0xffff),sopk(2,31,42),sopk(16,31,3),
                mov(7,106),mov(8,126),binary(10,6,129,128))
        for reg,want in ((30,MASK),(31,126),(7,MASK),(8,0),(6,1)):
            self.assertEqual(execute_wave32(words(*prefix,mov(126,193),vmove(reg),END)),(want,)*32)

    def test_bad_registers_other_sopk_forms_and_rollback(self):
        programs=[]
        for op in OPS:
            for reg in (32,105,106,107,124,126,127):
                programs.append((sopk(op,reg,0xffff),END))
        # VERSION, reserved op, hardware register and call/wait encodings
        # are not part of this bounded ordinary-register arithmetic family.
        for op in (1,17,18,19,20,21,22,23,24,25,26,27):
            programs.append((sopk(op,0,0x1234),END))
        programs.extend(((sopk(0,0,0xffff),),(0xbf820001,sopk(0,1,3),0x12345678,END),
                         (0xbf820003,sopk(0,1,3),END)))
        mem=memory()
        gpu=GpuDevice(mem)
        out=TEXTURE_OFFSET+512
        mem.write(VRAM_BASE+out,b"!"*128)
        for program in programs:
            code=words(*program)
            with self.assertRaises(ScalarProgramError):execute_scalar(code)
            with self.assertRaises(WaveProgramError):execute_wave32(code)
            mem.write(VRAM_BASE+TEXTURE_OFFSET,code)
            self.assertFalse(gpu.run_scalar(TEXTURE_OFFSET,len(program),out))
            self.assertFalse(gpu.run_wave32(TEXTURE_OFFSET,len(program),out))
            self.assertEqual(mem.read(VRAM_BASE+out,128),b"!"*128)

    def test_authored_guest_uses_compact_immediates_in_both_dispatches(self):
        prefix=(sopk(0,1,0x1122),sopk(16,1,0x100),sopk(15,1,0x33),
                sopk(11,1,0xffff),sopk(2,2,0xff00),
                binary(30,2,2,144),binary(16,0,1,2))
        scalar=(*prefix,END);wave=(*prefix,vmove(0),END)
        wave_code=TEXTURE_OFFSET+128
        scalar_out=TEXTURE_OFFSET+256;wave_out=TEXTURE_OFFSET+260
        commands=[CMD_RUN_SCALAR,TEXTURE_OFFSET,len(scalar),scalar_out,
                  CMD_SET_TEXTURE,scalar_out,1,1,CMD_DRAW_TEXTURED_QUAD,0,0,1,1,
                  CMD_RUN_WAVE32,wave_code,len(wave),wave_out,
                  CMD_SET_TEXTURE,wave_out,32,1,CMD_DRAW_TEXTURED_QUAD,1,0,32,1,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        expected=words(0xff112233)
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
