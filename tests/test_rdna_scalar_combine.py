"""Public gfx1030 dword SOP2 masks, packing, shifted sums and high products."""
import itertools
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET
from tests.test_rdna_wave_scalar import words, mov, binary, compare, vmove, END, MASK
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_DRAW_TEXTURED_QUAD, CMD_END, CMD_RUN_SCALAR, CMD_RUN_WAVE32,
                            CMD_SET_TEXTURE, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_scalar import execute_scalar, ScalarProgramError
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

# gfx10_asm_sop.s in LLVM 19.1.7 independently specifies these s0,s1,s2 encodings.
ENCODINGS = {
    20:0x8a000201,22:0x8b000201,24:0x8c000201,26:0x8d000201,28:0x8e000201,
    36:0x92000201,46:0x97000201,47:0x97800201,48:0x98000201,49:0x98800201,
    50:0x99000201,51:0x99800201,52:0x9a000201,53:0x9a800201,54:0x9b000201,
}
EDGES=(0,1,0xffff,0x10000,0x7fffffff,0x80000000,0x80000001,0xfffffffe,MASK)
TRUTH={20:(0,0,1,0),22:(1,0,1,1),24:(1,1,1,0),26:(1,0,0,0),28:(1,0,0,1)}


def condition(scc):
    return compare(0,128,128+int(not scc))


def oracle(op,a,b,scc):
    if op in TRUTH:
        result=sum(TRUTH[op][int(x)*2+int(y)]*2**i
                   for i,(x,y) in enumerate(zip(f"{a:032b}"[::-1],f"{b:032b}"[::-1])))
        return result,int(result!=0)
    if op==36:
        return sum(2**i for i in range(32) if b%32<=i<b%32+a%32),scc
    if 46<=op<=49:
        total=a*2**(op-45)+b
        return total%2**32,int(total>=2**32)
    if op in (50,51,52):
        x,y=a.to_bytes(4,"little"),b.to_bytes(4,"little")
        parts={50:(x[:2],y[:2]),51:(x[:2],y[2:]),52:(x[2:],y[2:])}
        return int.from_bytes(b"".join(parts[op]),"little"),scc
    x=int.from_bytes(a.to_bytes(4,"little"),"little",signed=op==54)
    y=int.from_bytes(b.to_bytes(4,"little"),"little",signed=op==54)
    return int.from_bytes((x*y).to_bytes(8,"little",signed=op==54)[4:],"little"),scc


class ScalarCombineTests(unittest.TestCase):
    def assert_both(self,prefix,register,expected):
        self.assertEqual(execute_scalar(words(*prefix,mov(0,register),END)),expected)
        self.assertEqual(execute_wave32(words(*prefix,vmove(register),END)),(expected,)*32)

    def verify(self,prefix,dst,result,scc):
        self.assert_both(prefix,dst,result)
        self.assert_both((*prefix,binary(10,30,129,128)),30,scc)

    def test_exact_encodings_and_seeded_source_destination_aliases(self):
        rng=random.Random(534649)
        inputs=list(itertools.product(EDGES,repeat=2))
        inputs += [(rng.getrandbits(32),rng.getrandbits(32)) for _ in range(128)]
        for op,encoding in ENCODINGS.items():
            self.assertEqual(binary(op,0,1,2),encoding)
            for i,(a,b) in enumerate(inputs):
                dst=(1,2,31)[i%3]
                for scc in (0,1):
                    prefix=(mov(1,255),a,mov(2,255),b,condition(scc),binary(op,dst,1,2))
                    self.verify(prefix,dst,*oracle(op,a,b,scc))

    def test_every_mask_width_and_offset_and_literal_inputs(self):
        rng=random.Random(3600)
        for width,offset in itertools.product(range(32),repeat=2):
            a=width|rng.getrandbits(27)<<5
            b=offset|rng.getrandbits(27)<<5
            prefix=(mov(31,255),a,condition(1),binary(36,31,31,255),b)
            self.verify(prefix,31,*oracle(36,a,b,1))
        for op in ENCODINGS:
            for selector,a in ((128,0),(129,1),(192,64),(193,MASK),(208,0xfffffff0)):
                b=0x8001fffe
                for sources in ((selector,255),(255,selector)):
                    values=(a,b) if sources[0]==selector else (b,a)
                    self.verify((condition(0),binary(op,31,*sources),b),31,*oracle(op,*values,0))

    def test_full_shifted_sum_overflow_is_boolean_not_truncated_carry(self):
        for op in range(46,50):
            shift=op-45
            for x in (0,1,(1<<(32-shift))-1,1<<(32-shift),MASK):
                for b in (0,1,MASK):
                    for initial in (0,1):
                        prefix=(mov(2,255),x,mov(3,255),b,condition(initial),
                                binary(op,2,2,3))
                        self.verify(prefix,2,*oracle(op,x,b,initial))
        # A nonzero high product is not a predicate; SCC stays live.
        for op in (36,50,51,52,53,54):
            self.verify((condition(1),binary(op,7,128,128)),7,0,1)
            self.verify((mov(2,255),MASK,mov(3,255),0x80008000,condition(0),
                         binary(op,7,2,3)),7,*oracle(op,MASK,0x80008000,0))

    def test_empty_exec_runs_all_dword_forms_without_changing_masks(self):
        for op in ENCODINGS:
            a,b=0xabcdeeee,0x1234aaaa
            value,scc=oracle(op,a,b,1)
            # Save and clear EXEC then run the ordinary scalar operation.
            prefix=(0xBE813C80,mov(2,255),a,mov(3,255),b,condition(1),
                    binary(op,4,2,3),binary(10,5,129,128),mov(6,126),mov(7,106))
            # First restore EXEC for the result moves. VCC was initially zero.
            for reg,want in ((4,value),(5,scc),(6,0),(7,0)):
                self.assertEqual(execute_wave32(words(*prefix,mov(126,1),vmove(reg),END)),(want,)*32)

    def test_invalid_operands_and_literal_target_rejected(self):
        for op in ENCODINGS:
            for bad in ((binary(op,32,128,128),END),
                        (binary(op,0,249,128),END),
                        (binary(op,0,255,255),0,END),
                        (binary(op,0,128,255),),
                        (0xBF820001,binary(op,0,255,128),0,END)):
                with self.assertRaises(ScalarProgramError):
                    execute_scalar(words(*bad))
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*bad))

    def test_authored_guest_scalar_and_wave_pixels(self):
        prefix=(mov(1,255),MASK,mov(2,255),0xff000001,binary(53,3,1,2),
                mov(4,255),0x2244,mov(5,255),0x0033,binary(50,4,4,5),
                binary(16,6,3,4))
        scalar=(*prefix,mov(0,6),END)
        wave=(*prefix,vmove(6),END)
        wave_code=TEXTURE_OFFSET+128
        scalar_out=TEXTURE_OFFSET+256
        wave_out=TEXTURE_OFFSET+260
        commands=[CMD_RUN_SCALAR,TEXTURE_OFFSET,len(scalar),scalar_out,
                  CMD_SET_TEXTURE,scalar_out,1,1,CMD_DRAW_TEXTURED_QUAD,0,0,1,1,
                  CMD_RUN_WAVE32,wave_code,len(wave),wave_out,
                  CMD_SET_TEXTURE,wave_out,32,1,CMD_DRAW_TEXTURED_QUAD,1,0,32,1,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        expected=words(0xff332244)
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
