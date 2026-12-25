"""Public gfx1030 dword global atomics over an explicit mutable window."""
import itertools
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, make_memory, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_lds_atomic import LOAD, reference
from tests.test_rdna_unary import words, END, MASK
from tests.test_rdna_round import vop2
from xpider_emu.gpu import GpuDevice, VRAM_BASE
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, execute_wave32_mutable, WaveProgramError

# Encodings independently checked with gfx1030 LLVM disassembly.
OPS = ((0xdcc08000, None), (0xdcc88000, 0), (0xdccc8000, 1),
       (0xdcd48000, 5), (0xdcd88000, 7), (0xdcdc8000, 6),
       (0xdce08000, 8), (0xdce48000, 9), (0xdce88000, 10),
       (0xdcec8000, 11), (0xdcf08000, 3), (0xdcf48000, 4))


def atom(op, addr=6, data=4, dst=0, offset=0, returning=False):
    return op | (0x10000 if returning else 0) | (offset&0xfff), addr | data<<8 | 0x7d<<16 | dst<<24


def result(alu, old, arg):
    return arg if alu is None else reference(alu,old,arg)


def window(args, addresses, initial, *, high=None):
    if high is None: high=[0]*32
    # Source records (v4 argument, v5 return sentinel, v6/v7 address);
    # v1 is the distinct lane*16 byte address of each source record.
    data=bytearray(0x800)
    for lane,(arg,address,hi) in enumerate(zip(args,addresses,high)):
        struct.pack_into("<4I",data,lane*16,arg,0xdeadbeef,address,hi)
    for address,value in initial.items():
        struct.pack_into("<I",data,address,value)
    return bytes(data)


def write_return(dst=5):
    return (0xDC708200,0x007D0001 | dst<<8)


def expected_window(data, initial, addresses, args, mask, alu, returning, inactive=0xdeadbeef):
    ledger=dict(initial)
    out=bytearray(data)
    for lane,(address,arg) in enumerate(zip(addresses,args)):
        old=inactive
        if mask&(1<<lane):
            old=ledger[address]
            ledger[address]=result(alu,old,arg)
        if returning:
            struct.pack_into("<I",out,0x200+lane*16,old)
    for address,value in ledger.items():
        struct.pack_into("<I",out,address,value)
    return bytes(out)


class GlobalAtomicTests(unittest.TestCase):
    def test_disjoint_operations_and_old_values_against_integer_oracle(self):
        edges=(0,1,2,31,0x7fffffff,0x80000000,0xfffffffe,MASK)
        pairs=list(itertools.product(edges,repeat=2))
        rng=random.Random(384)
        pairs += [(rng.getrandbits(32),rng.getrandbits(32)) for _ in range(512)]
        addresses=[0x400+i*4 for i in range(32)]
        for op,alu in OPS:
            for start in range(0,len(pairs),32):
                inputs=pairs[start:start+32]
                initial={address:p[0] for address,p in zip(addresses,inputs)}
                args=[p[1] for p in inputs]
                data=window(args,addresses,initial)
                for returning in (False,True):
                    instruction=atom(op,dst=5 if returning else 0,returning=returning)
                    code=words(*LOAD,*instruction,0xBF8C3F70,
                               *(write_return() if returning else ()),END)
                    self.assertEqual(execute_wave32_mutable(code,global_data=data),
                                     expected_window(data,initial,addresses,args,MASK,alu,returning))

    def test_contending_lanes_use_ascending_active_lane_order(self):
        rng=random.Random(385)
        for op,alu in OPS:
            for n in range(24):
                mask=rng.getrandbits(32) if n else MASK
                addresses=[0x400+4*rng.randrange(5) for _ in range(32)]
                initial={address:rng.getrandbits(32) for address in set(addresses)}
                args=[rng.getrandbits(32) for _ in range(32)]
                data=window(args,addresses,initial)
                for returning in (False,True):
                    code=words(*LOAD,0xBEFE03FF,mask,
                               *atom(op,dst=5 if returning else 0,returning=returning),
                               0xBEFE03C1,*(write_return() if returning else ()),END)
                    self.assertEqual(execute_wave32_mutable(code,global_data=data),
                                     expected_window(data,initial,addresses,args,mask,alu,returning))

    def test_bounded_counters_cycle_and_reset_from_outside_limit(self):
        # A shared limit of 3 traverses exactly four states. The initial
        # counter may be outside that range; the first atomic resets it.
        addresses=[0x400]*32
        args=[3]*32
        for op,cycle in ((0xdcf08000,(0,1,2,3)),(0xdcf48000,(3,2,1,0))):
            data=window(args,addresses,{0x400:MASK})
            code=words(*LOAD,*atom(op,dst=4,returning=True),*write_return(4),END)
            out=execute_wave32_mutable(code,global_data=data)
            self.assertEqual(tuple(struct.unpack_from("<I",out,0x200+i*16)[0]
                                   for i in range(32)), (MASK,)+(cycle*8)[:31])
            self.assertEqual(struct.unpack_from("<I",out,0x400)[0],cycle[-1])

    def test_return_can_alias_data_address_or_high_half_without_changing_later_lanes(self):
        args=[2]*32; addresses=[0x400]*32; initial={0x400:7}
        data=window(args,addresses,initial)
        for dst,inactive in ((4,2),(6,0x400),(7,0),(31,0)):
            code=words(*LOAD,0xBEFE03FF,0x80000005,
                       *atom(0xdcc88000,dst=dst,returning=True),
                       0xBEFE03C1,*write_return(dst),END)
            self.assertEqual(execute_wave32_mutable(code,global_data=data),
                             expected_window(data,initial,addresses,args,0x80000005,0,True,inactive))

    def test_signed_offsets_and_narrow_reads_share_exact_bytes(self):
        # First lane only, address base + (-4) reaches last aligned word.
        code=words(0xBEFE0381,0x7e020288,0x7e0602ff,0xaabbccdd,
                   *atom(0xdcc08000,addr=1,data=3,offset=-4,dst=4,returning=True),
                   0xDC208FFC,0x057D0001,  # read byte from updated dword at offset 4
                   0xDC608000,0x007D0508, # byte store via zero-initialized v8:v9
                   END)
        data=words(0,0x11223344)
        self.assertEqual(execute_wave32_mutable(code,global_data=data),words(0xdd,0xaabbccdd))
        # Nonzero high address bits and carry/underflow may not alias the window.
        for prefix,offset in (((0x7e020280,),-4),
                              ((0x7e020280,0x7e040281),0),
                              ((0x7e0202ff,0xffffffff,0x7e0402ff,0xffffffff),4),
                              ((0x7e020280,),1),((0x7e020284,),4)):
            with self.assertRaisesRegex(WaveProgramError,"global atomic address"):
                execute_wave32_mutable(words(0xBEFE0381,*prefix,
                    *atom(0xdcc88000,addr=1,data=0,offset=offset),END),global_data=data)
        self.assertEqual(execute_wave32_mutable(words(0xBEFE0380,
                *atom(0xdcc08000,addr=1,data=0,offset=-4),END),global_data=data),data)
        # Ordinary stores still reject contended writes.
        with self.assertRaisesRegex(WaveProgramError,"conflicting global"):
            execute_wave32_mutable(words(0xDC708000,0x007D0001,END),global_data=data)

    def test_atomic_preserves_uniform_scc_and_lane_vcc(self):
        code=words(vop2(26,5,130,0),0x7D8E0080,0xBF068080,
                   0xBEFE03FF,0x80000000,
                   0x7e020280,0x7e060281,
                   *atom(0xdcc88000,addr=1,data=3,dst=4,offset=128,returning=True),
                   0xBEFE03C1,0xBF840001,0x7E060291,0x02000680,
                   0xDC708000,0x007D0005,END)
        self.assertEqual(execute_wave32_mutable(code,global_data=bytes(132)),
                         words(*([17]*32),1))

    def test_strict_encoding_and_mutable_dispatch_required_even_if_unreachable(self):
        for op,_ in OPS:
            for returning in (False,True):
                first,second=atom(op,dst=31 if returning else 0,returning=returning)
                for bad in ((first,), (first|0x1000,second,END), (first|0x20000,second,END),
                            (first,second^0x7d0000,END), (first,(second&~255)|31,END),
                            (first,(second&~0xff00)|0x2000,END),
                            (first,(second&0xffffff)|0x20000000,END),
                            (0xBF820001,first,second,END)):
                    with self.assertRaises(WaveProgramError):
                        execute_wave32_mutable(words(*bad),global_data=bytes(4))
                code=words(0xBF820002,first,second,END)
                for data in (None,bytes(4)):
                    with self.assertRaisesRegex(WaveProgramError,"mutable"):
                        execute_wave32(code,global_data=data)
                self.assertEqual(execute_wave32_mutable(code,global_data=bytes(4)),bytes(4))
                if not returning:
                    with self.assertRaises(WaveProgramError):
                        execute_wave32_mutable(words(first,second|0x01000000,END),global_data=bytes(4))
        for unsupported in (0xDCD08000,0xDCF88000):
            with self.assertRaises(WaveProgramError):
                execute_wave32_mutable(words(unsupported,0x007D0406,END),global_data=bytes(4))

    def test_late_fault_does_not_publish_prior_global_atomic_updates(self):
        memory=make_memory()
        gpu=GpuDevice(memory)
        code_offset=0x4800
        data_offset=TEXTURE_OFFSET
        original=words(0x11223344,0x55667788)
        memory.write(VRAM_BASE+data_offset,original)
        # A valid contended add precedes an out-of-range update.
        code=words(0x7e020280,0x7e060281,*atom(0xdcc88000,addr=1,data=3),
                   *atom(0xdcc88000,addr=1,data=3,offset=8),END)
        memory.write(VRAM_BASE+code_offset,code)
        self.assertFalse(gpu.run_wave32_mutable(code_offset,len(code)//4,data_offset,len(original)))
        self.assertEqual(memory.read(VRAM_BASE+data_offset,len(original)),original)

    def test_guest_atomically_builds_lane_ordered_texture(self):
        code_offset=0x4800
        # 32 lanes add one to a shared counter at the end of the texture.
        # Each returned old dword becomes one lane's RGBA texel.
        code=words(0x7e020280,0x7e060281,
                   *atom(0xdcc88000,addr=1,data=3,dst=4,offset=128,returning=True),
                   0xBF8C3F70,vop2(26,5,130,0),0xDC708000,0x007D0405,END)
        commands=[27,code_offset,len(code)//4,TEXTURE_OFFSET,132,
                  7,TEXTURE_OFFSET,32,1,8,0,0,32,1,3,111,0xffffffff]
        cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,gpu=True)
        cpu.memory.write(VRAM_BASE+code_offset,code)
        cpu.memory.write(TEXTURE_ADDRESS,bytes(128)+words(0xff000000))
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"],1)
        self.assertEqual(cpu.gpu.fence,111)
        self.assertEqual(cpu.memory.read(TEXTURE_ADDRESS,132),words(
            *(0xff000000+i for i in range(33))))
        self.assertEqual([cpu.gpu.pixel(i,0) for i in range(32)],
                         [0xff000000+i for i in range(32)])

    def test_guest_draws_bounded_counter_after_wrap(self):
        code_offset=0x4800
        # The first four old words are opaque;
        # later lanes see the wrapped sequence beginning at zero.
        limit=0xff000003
        code=words(0x7e020280,0x7e0602ff,limit,
                   *atom(0xdcf08000,addr=1,data=3,dst=4,offset=128,returning=True),
                   0xBF8C3F70,vop2(26,5,130,0),0xDC708000,0x007D0405,END)
        commands=[27,code_offset,len(code)//4,TEXTURE_OFFSET,132,
                  7,TEXTURE_OFFSET,32,1,8,0,0,32,1,3,111,0xffffffff]
        cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,gpu=True)
        cpu.memory.write(VRAM_BASE+code_offset,code)
        cpu.memory.write(TEXTURE_ADDRESS,bytes(128)+words(0xff000000))
        cpu.run(max_steps=100)
        pixels=[0xff000000+i for i in range(4)]+list(range(28))
        self.assertEqual(cpu.regs["rax"],1)
        self.assertEqual(cpu.gpu.fence,111)
        self.assertEqual(cpu.memory.read(TEXTURE_ADDRESS,132),words(*pixels,28))
        # Wrapped low words have zero alpha, so the default textured
        # draw leaves those destination pixels unchanged.
        self.assertEqual([cpu.gpu.pixel(i,0) for i in range(32)],pixels[:4]+[0]*28)


if __name__=="__main__":
    unittest.main()
