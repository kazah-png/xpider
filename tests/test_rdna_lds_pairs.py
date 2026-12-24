"""Two independent offsets in public gfx1030 DS pair transfers."""
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import (make_gpu_pe, make_memory, write_commands,
                            TEXTURE_OFFSET, TEXTURE_ADDRESS)
from tests.test_rdna_unary import words, END, MASK
from tests.test_rdna_round import vop2
from tests.test_rdna_lds_atomic import LOAD, ds, mov, data_for
from xpider_emu.gpu import (GpuDevice, CMD_RUN_WAVE32, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

FORMS = ((14,55,4,1),(15,56,4,64),(78,119,8,1),(79,120,8,64))


def pair(op, addr, data0=0, data1=0, dst=0, offset0=0, offset1=0):
    return (0xd8000000 | op<<18 | offset1<<8 | offset0,
            addr | data0<<8 | data1<<16 | dst<<24)


def setconst(dst, value):
    return (0x7e0002ff | dst<<17, value)


class LDSPairTests(unittest.TestCase):
    def test_seeded_pair_stores_and_loads_against_byte_ledger(self):
        rng = random.Random(3232)
        for wr, rd, width, scale in FORMS:
            count = width//4
            for n in range(32):
                mask = rng.getrandbits(32) if n else MASK
                if scale == 1:
                    a = rng.randrange(0,224)
                    b = (a+32) if n%2 else (a-32 if a>=32 else a+32)
                else:
                    a,b = rng.sample(range(4096//(64*width)),2)
                records = [[rng.getrandbits(32) for _ in range(4)] for lane in range(32)]
                data = data_for(records)
                prefix = [*LOAD, vop2(26,1,128+(2 if width==4 else 3),0),
                          0xBEFE03FF,mask,*pair(wr,1,4,6,offset0=a,offset1=b),
                          0xBEFE03C1]
                # Independent byte ledger, with inactive lane holes zeroed.
                ledger = bytearray(4096)
                for lane, record in enumerate(records):
                    if mask & (1<<lane):
                        for off, start in ((a,0),(b,2)):
                            address = (lane+off*scale)*width
                            ledger[address:address+width] = words(*record[start:start+count])
                for reverse in (False,True):
                    offsets = (b,a) if reverse else (a,b)
                    for j in range(2*count):
                        off = offsets[j//count]
                        inner = j%count
                        expected = tuple(int.from_bytes(
                            ledger[(lane+off*scale)*width+inner*4:
                                   (lane+off*scale)*width+inner*4+4],"little")
                            for lane in range(32))
                        code = words(*prefix,*pair(rd,1,dst=8,offset0=offsets[0],offset1=offsets[1]),
                                     mov(0,8+j),END)
                        self.assertEqual(execute_wave32(code,global_data=data),expected,
                                         (wr,n,reverse,j))
                        # The single-dword load sees exactly the same bytes.
                        code = words(*prefix,*ds(54,1,dst=0,offset=off*scale*width+inner*4),END)
                        self.assertEqual(execute_wave32(code,global_data=data),expected)

    def test_aliases_and_inactive_destinations_preserve_original_vectors(self):
        for wr,rd,width,scale in FORMS:
            count=width//4
            a,b=(0,32) if scale==1 else (0,1)
            data=data_for([(7,8,9,10)]*32)
            mask=0x80000005
            prefix=[*LOAD,vop2(26,1,128+(2 if width==4 else 3),0),
                    *pair(wr,1,4,6,offset0=a,offset1=b),
                    0xBEFE03FF,mask]
            for dst in (1,4,32-2*count):
                original = {1:None,4:7,5:8,6:9,7:10}
                for j in range(2*count):
                    expected=[]
                    for lane in range(32):
                        if mask&(1<<lane):
                            expected.append((7,9)[j] if width==4 else (7,8,9,10)[j])
                        else:
                            initial=original.get(dst+j,0)
                            expected.append(lane*width if initial is None else initial)
                    code=words(*prefix,*pair(rd,1,dst=dst,offset0=a,offset1=b),
                               0xBEFE03C1,mov(0,dst+j),END)
                    self.assertEqual(execute_wave32(code,global_data=data),tuple(expected),
                                     (wr,dst,j))

    def test_independent_unsigned_offsets_and_exact_lds_end(self):
        for wr,rd,width,scale in FORMS:
            count=width//4
            max_off=min(255,4096//(width*scale)-1)
            base=4096-width-max_off*width*scale
            prefix=[0xBEFE0381,*setconst(1,base),*setconst(4,0x11223344),
                    *setconst(5,0xaabbccdd),*setconst(6,0xdecafbad),
                    *setconst(7,0x01020304),*pair(wr,1,4,6,offset0=0,offset1=max_off),
                    0xBEFE03C1,*setconst(1,base)]
            for j in range(count):
                # Duplicate reads are legal; duplicate stores are not.
                code=words(*prefix,*pair(rd,1,dst=8,offset0=max_off,offset1=max_off),
                           mov(0,8+count+j),END)
                self.assertEqual(execute_wave32(code),((0xdecafbad,0x01020304)[j],)*32)
            # Narrow read of the last byte in the LDS.
            code=words(*prefix,*setconst(1,0),*ds(58,1,dst=0,offset=4095),END)
            self.assertEqual(execute_wave32(code),((0xde if width==4 else 0x01),)*32)

    def test_reject_conflicts_alignment_bounds_and_wrap(self):
        for wr,rd,width,scale in FORMS:
            with self.assertRaisesRegex(WaveProgramError,"conflicting"):
                execute_wave32(words(0xBEFE0381,*pair(wr,1,4,6,offset0=2,offset1=2),END))
            # Cross-lane overlap: lane 1 first element equals lane 0 second.
            code=words(vop2(26,1,128+(2 if width==4 else 3)+(6 if scale==64 else 0),0),
                       0xBEFE0383,*pair(wr,1,4,6,offset0=0,offset1=1),END)
            with self.assertRaisesRegex(WaveProgramError,"conflicting"):
                execute_wave32(code)
            for op in (wr,rd):
                args=dict(data0=4,data1=6) if op==wr else dict(dst=8)
                for base in (1,4096-width,0xffffffff):
                    with self.assertRaisesRegex(WaveProgramError,"LDS address"):
                        execute_wave32(words(*setconst(1,base),
                                             *pair(op,1,offset0=0,offset1=1,**args),END))
                # Empty EXEC ignores addresses but not bad encoding.
                self.assertEqual(execute_wave32(words(0xBEFE0380,*setconst(1,0xffffffff),
                                      *pair(op,1,offset0=255,offset1=255,**args),END)),tuple(range(32)))

    def test_encoding_register_spans_and_branch_target_are_checked(self):
        for wr,rd,width,scale in FORMS:
            count=width//4
            for op in (wr,rd):
                first,second=pair(op,1,4,6) if op==wr else pair(op,1,dst=8)
                cases=[(first,), (first|0x10000,second,END),(first|0x20000,second,END),
                       (first,(second&~255)|32,END),(0xbf820001,first,second,END)]
                if op==wr:
                    cases += [(first,(second&~0xff00)|((33-count)<<8),END),
                              (first,(second&~0xff0000)|((33-count)<<16),END),
                              (first,second|0x01000000,END)]
                else:
                    cases += [(first,(second&0xffffff)|((33-2*count)<<24),END),
                              (first,second|0x100,END),(first,second|0x10000,END)]
                for bad in cases:
                    with self.assertRaises(WaveProgramError):
                        execute_wave32(words(*bad))
                self.assertEqual(execute_wave32(words(0xbf820002,first,second,END)),
                                 tuple(range(32)))

    def test_pair_transfer_preserves_scc_vcc_and_exec(self):
        for wr,rd,width,scale in FORMS:
            # SCC=1, VCC=all lanes, EXEC lane 31 only. Do not let a
            # memory instruction rewrite comparison or execution masks.
            code=words(0x7d8e0080,0xbf068080,0xbefe03ff,0x80000000,
                       *setconst(1,0),*setconst(4,17),*setconst(6,23),
                       *pair(wr,1,4,6,offset0=0,offset1=1),
                       *pair(rd,1,dst=8,offset0=0,offset1=1),mov(0,8),
                       0xbefe03c1,0xbf840001,0x7e060291,0x02000680,END)
            self.assertEqual(execute_wave32(code),(17,)*32)
            code=words(0xbefe03ff,0x80000000,*setconst(1,0),*setconst(4,17),
                       *pair(wr,1,4,6,offset0=0,offset1=1),
                       *pair(rd,1,dst=8,offset0=0,offset1=1),mov(0,8),END)
            self.assertEqual(execute_wave32(code),tuple(range(31))+(17,))

    def test_failed_pair_wave_does_not_publish_partial_vram(self):
        mem=make_memory()
        gpu=GpuDevice(mem)
        out=TEXTURE_OFFSET+128
        # First write valid data. A later active lane exceeds LDS when
        # applying the second offset, so the dispatch must not publish v0.
        wave=[vop2(26,1,130,0),*pair(14,1,0,0,offset0=0,offset1=32),
              *setconst(2,4000),vop2(37,1,258,1),*pair(55,1,dst=0,offset0=0,offset1=1),END]
        before=b"\xa5"*128
        write_commands(mem,wave,TEXTURE_ADDRESS)
        mem.write(VRAM_BASE+out,before)
        self.assertFalse(gpu.run_wave32(TEXTURE_OFFSET,len(wave),out))
        self.assertEqual(mem.read(VRAM_BASE+out,128),before)


class PairGuestTests(unittest.TestCase):
    def test_guest_draws_reversed_pair_elements_as_texture(self):
        output=TEXTURE_OFFSET+128
        wave=[vop2(26,1,130,0),*setconst(2,0xff000000),
              vop2(28,2,258,0),*pair(14,1,0,2,offset0=0,offset1=32),
              *pair(55,1,dst=3,offset0=32,offset1=0),mov(0,3),END]
        commands=[CMD_RUN_WAVE32,TEXTURE_OFFSET,len(wave),output,
                  CMD_SET_TEXTURE,output,32,1,CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,gpu=True)
        write_commands(cpu.memory,wave,TEXTURE_ADDRESS)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"],1)
        expected=words(*(0xff000000|i for i in range(32)))
        self.assertEqual(cpu.memory.read(VRAM_BASE+output,128),expected)
        self.assertEqual(cpu.gpu.present()[:128],expected)
