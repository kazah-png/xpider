"""Public gfx1030 dword LDS atomics in the bounded synthetic wave."""
import itertools
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import (make_gpu_pe, make_memory, write_commands,
                            TEXTURE_OFFSET, TEXTURE_ADDRESS)
from tests.test_rdna_unary import words, END, MASK
from tests.test_rdna_round import vop2
from xpider_emu.gpu import (GpuDevice, CMD_RUN_WAVE32, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

OPS = range(12)
LOAD = (vop2(26, 1, 132, 0), 0xDC388000, 0x047D0001)


def ds(op, addr, data=0, dst=0, offset=0):
    return 0xD8000000 | op << 18 | offset, addr | data << 8 | dst << 24


def mov(dst, src):
    return 0x7E000200 | dst << 17 | (256+src)


def reference(op, old, arg):
    """Integer oracle using signed byte decoding and explicit bit strings."""
    if op < 3:
        return (old + arg if op == 0 else old - arg if op == 1 else arg - old) % 2**32
    if op == 3:
        return (old+1) if old < arg else 0
    if op == 4:
        return (old-1) if 0 < old <= arg else arg
    if 5 <= op <= 8:
        pair = sorted((old,arg), key=lambda x: int.from_bytes(
            x.to_bytes(4,"little"),"little",signed=op in (5,6)))
        return pair[0 if op in (5,7) else 1]
    combine = ((lambda a,b:a==b=="1"),(lambda a,b:"1" in (a,b)),
               (lambda a,b:a!=b))[op-9]
    return int("".join(str(int(combine(a,b))) for a,b in
                       zip(f"{old:032b}",f"{arg:032b}")),2)


def data_for(records):
    return words(*(v for record in records for v in record))


class LDSAtomicTests(unittest.TestCase):
    def test_disjoint_arithmetic_return_and_memory_match_independent_oracle(self):
        edges=(0,1,2,31,0x7fffffff,0x80000000,0xfffffffe,MASK)
        pairs=list(itertools.product(edges,repeat=2))
        rng=random.Random(99013)
        pairs += [(rng.getrandbits(32),rng.getrandbits(32)) for _ in range(512)]
        # Load v4..v7, use v6 for distinct aligned LDS addresses.
        for op in OPS:
            for start in range(0,len(pairs),32):
                inputs=pairs[start:start+32]
                data=data_for([(a,b,i*4,0xDEADBEEF) for i,(a,b) in enumerate(inputs)])
                prefix=[*LOAD,*ds(13,6,4,offset=0x100)]
                expected=tuple(reference(op,a,b) for a,b in inputs)
                for returning in (False,True):
                    atomic=ds(op+32 if returning else op,6,5,7 if returning else 0,0x100)
                    code=words(*prefix,*atomic,*ds(54,6,dst=0,offset=0x100),END)
                    self.assertEqual(execute_wave32(code,global_data=data),expected,
                                     (op,start,returning))
                    code=words(*prefix,*atomic,mov(0,7) if returning else mov(0,0),END)
                    self.assertEqual(execute_wave32(code,global_data=data),
                                     tuple(a for a,b in inputs) if returning else tuple(range(32)))

    def test_contending_lanes_are_serialized_in_ascending_active_lane_order(self):
        rng=random.Random(0xD8)
        for op in OPS:
            for repeat in range(32):
                mask=rng.getrandbits(32) if repeat else MASK
                addresses=[rng.randrange(4)*4 for _ in range(32)]
                args=[rng.getrandbits(32) for _ in range(32)]
                data=data_for([(0x55555555,a,b,0xcccccccc) for a,b in zip(args,addresses)])
                # Zero-initialized memory; independent ledger of all prior
                # active updates for each addressed word.
                ledger={}
                old=[0xcccccccc]*32
                for lane,(a,b) in enumerate(zip(args,addresses)):
                    if mask & (1<<lane):
                        old[lane]=ledger.get(b,0)
                        ledger[b]=reference(op,old[lane],a)
                prefix=[*LOAD,0xBEFE03FF,mask]
                suffix=[0xBEFE03C1]
                for returning in (False,True):
                    atom=ds(op+32 if returning else op,6,5,7 if returning else 0,0x104)
                    code=words(*prefix,*atom,*suffix,*ds(54,6,dst=0,offset=0x104),END)
                    self.assertEqual(execute_wave32(code,global_data=data),
                                     tuple(ledger.get(b,0) for b in addresses))
                code=words(*prefix,*ds(op+32,6,5,7,0x104),*suffix,mov(0,7),END)
                self.assertEqual(execute_wave32(code,global_data=data),tuple(old))

    def test_aliases_sources_and_retains_inactive_destinations_and_masks(self):
        data=data_for([(0,2,4,0xdeadbeef)]*32)
        # Address aliases destination, including inactive lanes.
        for dst,expected_inactive in ((6,4),(5,2),(31,0)):
            code=words(*LOAD,0xBEFE03FF,0x80000005,*ds(32,6,5,dst),
                       0xBEFE03C1,mov(0,dst),END)
            expected=[expected_inactive]*32
            expected[0],expected[2],expected[31]=0,2,4
            self.assertEqual(execute_wave32(code,global_data=data),tuple(expected))
        # SCC is set by uniform compare, VCC contains all lanes. Neither is
        # modified by the atomic and EXEC only allows lane 31's update.
        code=words(0x7D8E0080,0xBF068080,0xBEFE03FF,0x80000000,
                   0x7E020280,0x7E040281,*ds(32,1,2,0),
                   0xBEFE03C1,0xBF840001,0x7E060291,0x02000680,END)
        # SCC0 would skip the broadcast; a cleared VCC would select zero.
        self.assertEqual(execute_wave32(code),(17,)*32)

    def test_offsets_wrap_rejection_and_little_endian_interoperation(self):
        # Write one initial word, update same location with 32 contenders,
        # then read the high halfword and low byte from each lane.
        prefix=(0xBEFE0381,0x7E020280,0x7E0402FF,0xfffffffe,
                *ds(13,1,2,offset=4092),0xBEFE03C1,
                0x7E020280,0x7E040281,*ds(0,1,2,offset=4092))
        self.assertEqual(execute_wave32(words(*prefix,*ds(54,1,dst=0,offset=4092),END)),(30,)*32)
        self.assertEqual(execute_wave32(words(*prefix,*ds(58,1,dst=0,offset=4092),END)),(30,)*32)
        self.assertEqual(execute_wave32(words(*prefix,*ds(60,1,dst=0,offset=4094),END)),(0,)*32)
        self.assertEqual(execute_wave32(words(0x7E020280,*ds(54,1,dst=0,offset=4092),END)),(0,)*32)
        for op in (0,32):
            for bad in ((0x7E0202FF,0xfffffffc,*ds(op,1,0,offset=4)),
                        (*ds(op,0,0),),(*ds(op,0,0,offset=4096),)):
                with self.assertRaisesRegex(WaveProgramError,"LDS address"):
                    execute_wave32(words(*bad,END))
        # Empty EXEC ignores invalid addresses, not invalid encodings.
        self.assertEqual(execute_wave32(words(0xBEFE0380,*ds(32,0,0,0,0xffff),END)),tuple(range(32)))

    def test_operand_words_and_branch_boundaries_remain_strict(self):
        for op in (*OPS,*range(32,44)):
            first,second=ds(op,1,2,31 if op>=32 else 0,0x104)
            for bad in ((first,), (first|0x10000,second,END),
                        (first|0x20000,second,END),
                        (first,second|0x10000,END),
                        (first,(second&~255)|32,END),
                        (first,(second&~0xff00)|0x2000,END),
                        (first,(second&0xffffff)|0x20000000,END),
                        (0xBF820001,first,second,END)):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*bad))
            self.assertEqual(execute_wave32(words(0xBF820002,first,second,END)),tuple(range(32)))
            if op<32:
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first,second|0x01000000,END))
        for op in (12,16,44,48,64):
            with self.assertRaises(WaveProgramError):
                execute_wave32(words(*ds(op,1,2),END))

    def test_failed_atomic_wave_leaves_previous_vram_output_unchanged(self):
        mem=make_memory()
        gpu=GpuDevice(mem)
        out=TEXTURE_OFFSET+128
        # A successful contested add is followed by a late out-of-range lane.
        wave=[0x7E020280,0x7E040281,*ds(0,1,2),vop2(26,1,130,0),
              *ds(32,1,2,0,4000),END]
        before=b"\xa5"*128
        write_commands(mem,wave,TEXTURE_ADDRESS)
        mem.write(VRAM_BASE+out,before)
        self.assertFalse(gpu.run_wave32(TEXTURE_OFFSET,len(wave),out))
        self.assertEqual(mem.read(VRAM_BASE+out,128),before)


class AtomicWaveGuestTests(unittest.TestCase):
    def test_guest_draws_prefix_sum_as_texel_gradient(self):
        output=TEXTURE_OFFSET+128
        # Contended add of each lane index+1 to a single word.
        # Old value is the triangular number of the lane index.
        wave=[0x7E020280,vop2(37,2,129,0),*ds(32,1,2,0),
              0xBF8CC07F,0x380000FF,0xff000000,END]
        commands=[CMD_RUN_WAVE32,TEXTURE_OFFSET,len(wave),output,
                  CMD_SET_TEXTURE,output,32,1,CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,gpu=True)
        write_commands(cpu.memory,wave,TEXTURE_ADDRESS)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"],1)
        expected=words(*(0xff000000|((i*(i+1))//2) for i in range(32)))
        self.assertEqual(cpu.memory.read(VRAM_BASE+output,128),expected)
        self.assertEqual(cpu.gpu.present()[:128],expected)
