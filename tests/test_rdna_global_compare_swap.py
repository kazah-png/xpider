"""Public gfx1030 dword/qword conditional global exchange, bounded synthetic data."""
import itertools
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, make_memory, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_global_atomic import atom
from tests.test_rdna_unary import words, END, MASK
from tests.test_rdna_round import vop2
from xpider_emu.gpu import GpuDevice, VRAM_BASE
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, execute_wave32_mutable, WaveProgramError

OPS = ((4,0xdcc48000),(8,0xdd448000))
# v1 = lane * 32; v4..7 contain replacement then comparison;
# v8:v9 is the address and v10:v11 are independent sentinels.
LOAD = (vop2(26,1,133,0),0xDC388000,0x047D0001,
        0xDC388010,0x087D0001)


def window(width, args, addresses, initial, *, high=None):
    raw=bytearray(0x1000)
    if high is None: high=[0]*32
    for lane,((replacement,comparison),address,hi) in enumerate(zip(args,addresses,high)):
        # Width-dependent register layout, identical logical record stride.
        fmt="<II" if width==4 else "<QQ"
        struct.pack_into(fmt,raw,lane*32,replacement,comparison)
        struct.pack_into("<4I",raw,lane*32+16,address,hi,0xdeadbeef,0x12345678)
    for address,value in initial.items():
        raw[address:address+width]=value.to_bytes(width,"little")
    return bytes(raw)


def write_return(width,dst=12):
    return (0xDC708400 if width==4 else 0xDC748400),0x007D0001 | dst<<8


def oracle(width, data, args, addresses, initial, mask, returning, inactive=None):
    ledger=dict(initial)
    output=bytearray(data)
    for lane,(address,(replacement,comparison)) in enumerate(zip(addresses,args)):
        value=0 if inactive is None else inactive[lane]
        if mask & (1<<lane):
            value=ledger[address]
            # An independent whole-byte comparison, no signed arithmetic.
            if value.to_bytes(width,"little")==comparison.to_bytes(width,"little"):
                ledger[address]=replacement
        if returning:
            at=0x400+lane*32
            output[at:at+width]=value.to_bytes(width,"little")
    for address,value in ledger.items():
        output[address:address+width]=value.to_bytes(width,"little")
    return bytes(output)


class GlobalCompareSwapTests(unittest.TestCase):
    def test_disjoint_cas_success_failure_and_complete_returns(self):
        for width,op in OPS:
            mask=(1<<(width*8))-1
            edges=(0,1,0x7fffffff,0x80000000,mask>>1,(mask>>1)+1,mask-1,mask)
            triples=list(itertools.product(edges,repeat=3))
            rng=random.Random(9217+width)
            for i in range(512):
                old=rng.getrandbits(width*8)
                # Compare failures differing in only one half for X2.
                other=old if i%2 else old ^ (1<<(32 if width==8 and i%4==0 else 0))
                triples.append((old,rng.getrandbits(width*8),other))
            addresses=[0x800+i*width for i in range(32)]
            for start in range(0,len(triples),32):
                inputs=triples[start:start+32]
                initial={address:p[0] for address,p in zip(addresses,inputs)}
                args=[p[1:] for p in inputs]
                data=window(width,args,addresses,initial)
                for returning in (False,True):
                    code=words(*LOAD,*atom(op,addr=8,dst=12 if returning else 0,returning=returning),
                               0xBF8C3F70,*(write_return(width) if returning else ()),END)
                    self.assertEqual(execute_wave32_mutable(code,global_data=data),
                                     oracle(width,data,args,addresses,initial,MASK,returning),
                                     (width,start,returning))

    def test_contending_lanes_compare_against_the_current_value(self):
        for width,op in OPS:
            rng=random.Random(90210+width)
            for n in range(96):
                mask=rng.getrandbits(32) if n else MASK
                addresses=[0x800+width*rng.randrange(5) for _ in range(32)]
                initial={address:rng.getrandbits(width*8) for address in set(addresses)}
                ledger=dict(initial)
                args=[]
                for lane,address in enumerate(addresses):
                    old=ledger[address]
                    a=rng.getrandbits(width*8)
                    b=old if lane%2==0 else old^1
                    args.append((a,b))
                    if mask&(1<<lane) and old==b:
                        ledger[address]=a
                data=window(width,args,addresses,initial)
                for returning in (False,True):
                    code=words(*LOAD,0xBEFE03FF,mask,*atom(op,addr=8,dst=12 if returning else 0,
                        returning=returning),0xBEFE03C1,*(write_return(width) if returning else ()),END)
                    self.assertEqual(execute_wave32_mutable(code,global_data=data),
                                     oracle(width,data,args,addresses,initial,mask,returning))

    def test_aliases_preserve_comparison_and_inactive_register_groups(self):
        for width,op in OPS:
            addresses=[0x800]*32
            seed=0x12345678 if width==4 else 0xabcd000012345678
            initial={0x800:seed}
            active=0x80000005
            args=[]
            state=seed
            for lane in range(32):
                replacement=(seed+lane+1)
                args.append((replacement,state))
                if active&(1<<lane):state=replacement
            data=window(width,args,addresses,initial)
            for dst in (4,5,6,7,8,9,10,31 if width==4 else 30):
                # The initial register grouping is read from the exact
                # encoded source record or zero for registers beyond v11.
                inactive=[]
                for lane in range(32):
                    raw=data[lane*32:lane*32+32]+bytes(16)
                    start=(dst-4)*4
                    inactive.append(int.from_bytes(raw[start:start+width],"little"))
                code=words(*LOAD,0xBEFE03FF,active,*atom(op,addr=8,dst=dst,returning=True),
                           0xBEFE03C1,*write_return(width,dst),END)
                self.assertEqual(execute_wave32_mutable(code,global_data=data),
                                 oracle(width,data,args,addresses,initial,active,True,inactive))

    def test_exact_last_word_signed_offsets_and_full_addresses(self):
        for width,op in OPS:
            # One lane; v1:v2 address, v4..7 replacement and comparison.
            expected=0xaabbccdd if width==4 else 0x11223344aabbccdd
            old=0x55667788 if width==4 else 0x99aabbcc55667788
            prefix=[0xBEFE0381,0x7e0202ff,2*width,0x7e0802ff,expected&MASK]
            if width==4:
                prefix += [0x7e0a02ff,old&MASK]
            else:
                prefix += [0x7e0a02ff,expected>>32,0x7e0c02ff,old&MASK,0x7e0e02ff,old>>32]
            # Return old word into v10 group and store at zero through v12:v13.
            store=0xDC708000 if width==4 else 0xDC748000
            code=words(*prefix,*atom(op,addr=1,dst=10,offset=-width,returning=True),
                       store,0x007D0a0c,END)
            data=bytes(width)+old.to_bytes(width,"little")
            self.assertEqual(execute_wave32_mutable(code,global_data=data),
                             old.to_bytes(width,"little")+expected.to_bytes(width,"little"))
            for setup,offset in (((0x7e020280,),-width),((0x7e020281,),0),
                                 ((0x7e020280,0x7e040281),0),
                                 ((0x7e0202ff,MASK,0x7e0402ff,MASK),width)):
                with self.assertRaisesRegex(WaveProgramError,"global atomic address"):
                    execute_wave32_mutable(words(0xBEFE0381,*setup,*atom(op,addr=1,offset=offset),END),
                                           global_data=data)
            self.assertEqual(execute_wave32_mutable(words(0xBEFE0380,
                *atom(op,addr=1,offset=-width),END),global_data=data),data)

    def test_compare_swap_does_not_change_exec_vcc_or_scc(self):
        for width,op in OPS:
            code=words(vop2(26,5,130,0),0x7D8E0080,0xBF068080,
                       0xBEFE03FF,0x80000000,0x7e020280,0x7e100281,
                       *atom(op,addr=1,data=8,dst=12,offset=128,returning=True),
                       0xBEFE03C1,0xBF840001,0x7E060291,0x02000680,
                       0xDC708000,0x007D0005,END)
            self.assertEqual(execute_wave32_mutable(code,global_data=bytes(128+width)),
                             words(*([17]*32),1,*([0] if width==8 else [])))

    def test_strict_operand_groups_and_mutable_dispatch(self):
        for width,op in OPS:
            count=width//4
            max_source=32-2*count; max_dest=32-count
            for returning in (False,True):
                first,second=atom(op,addr=30,data=max_source,dst=max_dest if returning else 0,
                                  returning=returning)
                code=words(0xBEFE0380,first,second,END)
                self.assertEqual(execute_wave32_mutable(code,global_data=bytes(width)),bytes(width))
                for bad in ((first,), (first|0x1000,second,END), (first|0x20000,second,END),
                            (first,second^0x7d0000,END),(first,(second&~255)|31,END),
                            (first,(second&~0xff00)|((max_source+1)<<8),END),
                            (0xBF820001,first,second,END)):
                    with self.assertRaises(WaveProgramError):
                        execute_wave32_mutable(words(*bad),global_data=bytes(width))
                if not returning or width==8:
                    with self.assertRaises(WaveProgramError):
                        execute_wave32_mutable(words(first,(second&0xffffff)|0x1f000000,END),
                                               global_data=bytes(width))
                for gdata in (None,bytes(width)):
                    with self.assertRaisesRegex(WaveProgramError,"mutable"):
                        execute_wave32(words(0xBF820002,first,second,END),global_data=gdata)

    def test_late_fault_leaves_original_vram_unchanged(self):
        for width,op in OPS:
            memory=make_memory(); gpu=GpuDevice(memory)
            code_offset=0x4800
            initial=bytes(width)
            memory.write(TEXTURE_ADDRESS,initial)
            # All data registers zero except replacement=1, so first
            # instruction succeeds; the following invalid span aborts.
            code=words(0x7e020280,0x7e080281,*atom(op,addr=1),
                       *atom(op,addr=1,offset=width),END)
            memory.write(VRAM_BASE+code_offset,code)
            self.assertFalse(gpu.run_wave32_mutable(code_offset,len(code)//4,TEXTURE_OFFSET,width))
            self.assertEqual(memory.read(TEXTURE_ADDRESS,width),initial)

    def test_guest_draws_previous_values_from_chained_comparisons(self):
        for width,op in OPS:
            addr=0x800
            start=0xff000000 if width==4 else 0xff123456ff000000
            inc=1 if width==4 else 0x100000001
            old_values=[start+i*inc for i in range(32)]
            args=[(old+inc,old) for old in old_values]
            data=window(width,args,[addr]*32,{addr:start})
            code_offset=0x4800
            store=0xDC708400 if width==4 else 0xDC748400
            code=words(*LOAD,*atom(op,addr=8,dst=12,returning=True),0xBF8C3F70,
                       vop2(26,14,130 if width==4 else 131,0),store,0x007D0c0e,END)
            pixels=32*(width//4)
            commands=[27,code_offset,len(code)//4,TEXTURE_OFFSET,len(data),
                        7,TEXTURE_OFFSET+0x400,pixels,1,8,0,0,pixels,1,3,121,0xffffffff]
            cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,gpu=True)
            cpu.memory.write(VRAM_BASE+code_offset,code)
            cpu.memory.write(TEXTURE_ADDRESS,data)
            cpu.run(max_steps=100)
            expected=b"".join(v.to_bytes(width,"little") for v in old_values)
            self.assertEqual(cpu.regs["rax"],1); self.assertEqual(cpu.gpu.fence,121)
            self.assertEqual(cpu.memory.read(TEXTURE_ADDRESS+addr,width),(start+32*inc).to_bytes(width,"little"))
            self.assertEqual(cpu.memory.read(TEXTURE_ADDRESS+0x400,len(expected)),expected)
            self.assertEqual([cpu.gpu.pixel(i,0) for i in range(pixels)],
                             [int.from_bytes(expected[i:i+4],"little") for i in range(0,len(expected),4)])


if __name__=="__main__": unittest.main()
