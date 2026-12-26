"""Public gfx1030 scalar qword operations in both bounded dispatch paths."""
import itertools
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_wave_scalar import words, mov, binary, compare, vmove, END, MASK
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_DRAW_TEXTURED_QUAD, CMD_END, CMD_RUN_SCALAR, CMD_RUN_WAVE32, CMD_SET_TEXTURE, VRAM_BASE,
)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_scalar import execute_scalar, ScalarProgramError
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

U64=(1<<64)-1
LOGIC=(15,17,19,21,23,25,27,29)
SHIFTS=(31,33,35)
EDGES=(0,1,1<<31,(1<<32)-1,1<<32,(1<<63)-1,1<<63,U64-1,U64)


def sop1(op,dst,src):
    return 0xbe800000 | dst<<16 | op<<8 | src


def pair(dst,value):
    return (mov(dst,255),value&MASK,mov(dst+1,255),value>>32)


def condition(value):
    return compare(0,128,128+int(not value))


def oracle(op,a,b,scc):
    if op==11:
        return (a if scc else b),scc
    if op in LOGIC:
        # Construct each bit by the two-input truth table rather than
        # performing a host qword bitwise operation.
        tables={15:(0,0,0,1),17:(0,1,1,1),19:(0,1,1,0),
                21:(0,0,1,0),23:(1,0,1,1),25:(1,1,1,0),
                27:(1,0,0,0),29:(1,0,0,1)}
        value=sum(tables[op][int(x)*2+int(y)]*2**i
                  for i,(x,y) in enumerate(zip(f"{a:064b}"[::-1],f"{b:064b}"[::-1])))
    elif op==31:
        value=a*2**(b%64)%(1<<64)
    else:
        numerator=int.from_bytes(a.to_bytes(8,"little"),"little",signed=op==35)
        value=numerator//2**(b%64)%(1<<64)
    return value,int(bool(value))


class Scalar64Tests(unittest.TestCase):
    def assert_both(self,prefix,reg,want):
        self.assertEqual(execute_scalar(words(*prefix,mov(0,reg),END)),want)
        self.assertEqual(execute_wave32(words(*prefix,vmove(reg),END)),(want,)*32)

    def assert_pair(self,prefix,dst,want,scc):
        prefix=(*prefix,binary(10,6,129,128))
        self.assert_both(prefix,dst,want&MASK)
        self.assert_both(prefix,dst+1,want>>32)
        self.assert_both(prefix,6,scc)

    def test_logic_select_seeded_words_and_complete_destination_aliases(self):
        rng=random.Random(64019)
        inputs=list(itertools.product(EDGES,repeat=2))
        inputs += [(rng.getrandbits(64),rng.getrandbits(64)) for _ in range(128)]
        for op in (11,*LOGIC):
            for i,(a,b) in enumerate(inputs):
                for scc in (0,1):
                    dst=(2,4,30)[i%3]
                    prefix=(*pair(2,a),*pair(4,b),condition(scc),binary(op,dst,2,4))
                    value,next_scc=oracle(op,a,b,scc)
                    self.assert_pair(prefix,dst,value,next_scc)
                    if dst!=2:self.assert_both(prefix,2,a&MASK)
                    if dst!=4:self.assert_both(prefix,5,b>>32)

    def test_shifts_all_counts_and_count_alias_plus_single_literals(self):
        rng=random.Random(35133)
        for op in SHIFTS:
            for a,count in itertools.product(EDGES,range(64)):
                count|=rng.getrandbits(26)<<6
                dst=30
                # Count aliases the high destination word; snapshot it
                # before changing the pair. Distinct second source word
                # is never read for a shift count.
                prefix=(*pair(2,a),mov(31,255),count,condition(1),binary(op,dst,2,31))
                value,scc=oracle(op,a,count,1)
                self.assert_pair(prefix,dst,value,scc)
            for count in (0,31,32,63,64,127,0xffffffff):
                for a in EDGES:
                    value,scc=oracle(op,a,count,0)
                    prefix=(*pair(30,a),condition(0),binary(op,30,30,255),count)
                    self.assert_pair(prefix,30,value,scc)
            for selector,count in ((128,0),(192,64),(193,MASK),(208,0xfffffff0)):
                self.assert_pair((*pair(30,U64),binary(op,30,30,selector)),30,
                                 *oracle(op,U64,count,0))

    def test_moves_not_and_predicates_preserve_or_set_scc(self):
        for a,b in itertools.product(EDGES,repeat=2):
            for scc in (0,1):
                prefix=(*pair(2,a),*pair(30,b),condition(scc))
                for op,want,next_scc in ((4,a,scc),(6,a if scc else b,scc),
                                          (8,U64-a,int(a!=U64))):
                    self.assert_pair((*prefix,sop1(op,30,2)),30,want,next_scc)
                for op,expected in ((18,int(a==b)),(19,int(a!=b))):
                    p=(*prefix,compare(op,2,30),binary(10,6,129,128))
                    self.assert_both(p,6,expected)
                    self.assert_both(p,31,b>>32)
        for bit in range(64):
            for a in (0,1<<bit,U64^(1<<bit),U64):
                for op in (14,15):
                    for selector,count_word in ((128+bit,()),(255,(bit+64,))):
                        expected=int(int(f"{a:064b}"[63-bit])==op-14)
                        prefix=(*pair(30,a),compare(op,30,selector),*count_word,binary(10,6,129,128))
                        self.assert_both(prefix,6,expected)

    def test_empty_exec_runs_uniform_qword_ops_without_changing_masks(self):
        prefix=(0x7d8c00c1, # set full VCC
                0xbe813c80, # save and clear EXEC
                *pair(30,0x8000000000000000),binary(35,30,30,193),
                compare(15,30,191),binary(10,6,129,128))
        # Count -1 selects 63, so sign fills even while no vector lanes run.
        self.assertEqual(execute_wave32(words(*prefix,vmove(193),mov(126,1),vmove(31),END)),(MASK,)*32)
        self.assertEqual(execute_wave32(words(*prefix,mov(126,1),vmove(6),END)),(1,)*32)
        self.assertEqual(execute_wave32(words(*prefix,vmove(193),END)),tuple(range(32)))
        self.assertEqual(execute_wave32(words(*prefix,mov(7,106),mov(126,1),vmove(7),END)),(MASK,)*32)

    def test_invalid_pairs_count_selectors_and_literal_boundaries(self):
        bad=[]
        for op in (4,6,8):
            bad += [(sop1(op,dst,src),END) for dst,src in
                    ((31,2),(1,2),(32,2),(106,2),(126,2),(2,31),(2,3),(2,32),
                     (2,106),(2,126),(2,128),(2,255))]
        for op in (11,*LOGIC,*SHIFTS):
            bad += [(binary(op,dst,a,b),END) for dst,a,b in
                    ((1,2,4),(31,2,4),(32,2,4),(106,2,4),(2,3,4),(2,31,4),
                     (2,32,4),(2,106,4),(2,126,4),(2,128,4),(2,255,4),(2,2,249))]
            if op not in SHIFTS:
                bad += [(binary(op,2,2,b),END) for b in (3,31,32,106,126,128,255)]
        for op in (14,15,18,19):
            bad += [(compare(op,a,4),END) for a in (1,31,32,106,126,128,255)]
            if op in (18,19):bad += [(compare(op,2,b),END) for b in (3,31,32,106,126,128,255)]
        bad += [(binary(31,2,2,255),),(compare(14,2,255),),
                (0xbf820001,binary(33,2,2,255),0,END),
                (0xbf820001,compare(15,2,255),0,END)]
        for program in bad:
            with self.assertRaises(ScalarProgramError):execute_scalar(words(*program))
            with self.assertRaises(WaveProgramError):execute_wave32(words(*program))

    def test_guest_draws_from_high_qword_in_both_dispatches(self):
        base=(*pair(30,0x1234567800000000),binary(33,30,30,160),
              *pair(2,0xff00000012345678),compare(19,2,30),
              binary(10,0,255,128),0xff000000,binary(16,0,0,30))
        scalar=(*base,END)
        wave=(*base,vmove(0),END)
        wave_code=TEXTURE_OFFSET+128;scalar_out=TEXTURE_OFFSET+256;wave_out=TEXTURE_OFFSET+260
        commands=[CMD_RUN_SCALAR,TEXTURE_OFFSET,len(scalar),scalar_out,
                  CMD_RUN_WAVE32,wave_code,len(wave),wave_out,
                  CMD_SET_TEXTURE,scalar_out,1,1,CMD_DRAW_TEXTURED_QUAD,0,0,1,1,
                  CMD_SET_TEXTURE,wave_out,32,1,CMD_DRAW_TEXTURED_QUAD,1,0,32,1,CMD_END]
        for backend in backends():
            cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,gpu=True,backend=backend)
            try:
                write_commands(cpu.memory,scalar,TEXTURE_ADDRESS)
                write_commands(cpu.memory,wave,VRAM_BASE+wave_code)
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.present()[:132],words(*([0xff345678]*33)))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
