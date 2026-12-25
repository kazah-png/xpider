"""Public gfx1030 qword global atomics over a bounded mutable window."""
import itertools
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, make_memory, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_global_atomic import atom
from tests.test_rdna_lds_atomic import LOAD
from tests.test_rdna_unary import words, END, MASK
from tests.test_rdna_round import vop2
from xpider_emu.gpu import GpuDevice, VRAM_BASE
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, execute_wave32_mutable, WaveProgramError

# Encodings independently checked with gfx1030 LLVM disassembly.
OPS = ((0xdd408000, "swap"), (0xdd488000, "add"), (0xdd4c8000, "sub"),
       (0xdd548000, "smin"), (0xdd588000, "umin"), (0xdd5c8000, "smax"),
       (0xdd608000, "umax"), (0xdd648000, "and"), (0xdd688000, "or"),
       (0xdd6c8000, "xor"), (0xdd708000, "inc"), (0xdd748000, "dec"))


def oracle(op, old, arg):
    if op == "swap": return arg
    if op == "add": return (old+arg) % 2**64
    if op == "sub": return (old-arg) % 2**64
    if op == "inc": return old+1 if old < arg else 0
    if op == "dec": return old-1 if 0 < old <= arg else arg
    if op.endswith(("min", "max")):
        ordered = sorted((old,arg), key=lambda x: int.from_bytes(
            x.to_bytes(8,"little"),"little",signed=op.startswith("s")))
        return ordered[0 if op.endswith("min") else 1]
    combine = {"and": lambda a,b: a==b=="1", "or": lambda a,b: "1" in (a,b),
               "xor": lambda a,b: a!=b}[op]
    return int("".join(str(int(combine(a,b))) for a,b in
                       zip(f"{old:064b}",f"{arg:064b}")),2)


def window(args, addresses, initial):
    data = bytearray(0x800)
    for lane,(arg,address) in enumerate(zip(args,addresses)):
        struct.pack_into("<QQ",data,lane*16,arg,address)
    for address,value in initial.items():
        struct.pack_into("<Q",data,address,value)
    return bytes(data)


def write_return(dst=8):
    return 0xDC748200, 0x007D0001 | dst<<8


def expected(data, initial, addresses, args, mask, op, returning, inactive=None):
    ledger = dict(initial)
    out = bytearray(data)
    for lane,(address,arg) in enumerate(zip(addresses,args)):
        old = 0 if inactive is None else inactive[lane]
        if mask & (1<<lane):
            old = ledger[address]
            ledger[address] = oracle(op,old,arg)
        if returning:
            struct.pack_into("<Q",out,0x200+lane*16,old)
    for address,value in ledger.items():
        struct.pack_into("<Q",out,address,value)
    return bytes(out)


class GlobalQwordAtomicTests(unittest.TestCase):
    def test_disjoint_operations_and_full_old_values_against_oracle(self):
        edges = (0,1,0xffffffff,0x100000000,0x7fffffffffffffff,
                 0x8000000000000000,0xfffffffffffffffe,0xffffffffffffffff)
        pairs = list(itertools.product(edges,repeat=2))
        rng = random.Random(65000)
        pairs += [(rng.getrandbits(64),rng.getrandbits(64)) for _ in range(512)]
        addresses = [0x400+i*8 for i in range(32)]
        for op,name in OPS:
            for start in range(0,len(pairs),32):
                inputs = pairs[start:start+32]
                initial = {address:p[0] for address,p in zip(addresses,inputs)}
                args = [p[1] for p in inputs]
                data = window(args,addresses,initial)
                for returning in (False,True):
                    code = words(*LOAD,*atom(op,dst=8 if returning else 0,returning=returning),
                                 0xBF8C3F70,*(write_return() if returning else ()),END)
                    self.assertEqual(execute_wave32_mutable(code,global_data=data),
                                     expected(data,initial,addresses,args,MASK,name,returning),
                                     (name,start,returning))

    def test_contended_qwords_use_ordered_whole_values(self):
        rng = random.Random(871)
        for op,name in OPS:
            for n in range(24):
                mask = rng.getrandbits(32) if n else MASK
                addresses = [0x400+8*rng.randrange(5) for _ in range(32)]
                initial = {address:rng.getrandbits(64) for address in set(addresses)}
                args = [rng.getrandbits(64) for _ in range(32)]
                data = window(args,addresses,initial)
                for returning in (False,True):
                    code = words(*LOAD,0xBEFE03FF,mask,
                                 *atom(op,dst=8 if returning else 0,returning=returning),
                                 0xBEFE03C1,*(write_return() if returning else ()),END)
                    self.assertEqual(execute_wave32_mutable(code,global_data=data),
                                     expected(data,initial,addresses,args,mask,name,returning))

    def test_counter_carry_borrow_and_full_width_limit(self):
        # Check a chain crossing the dword boundary and the exact limit;
        # comparing only the low dword would reset it too early.
        addresses = [0x400]*32
        limit = 0x100000001
        args = [limit]*32
        for op,start,old_values,final in (
            (0xdd708000,0xfffffffe,
             (0xfffffffe,0xffffffff,0x100000000,limit,0,1),2),
            (0xdd748000,0,
             (0,limit,0x100000000,0xffffffff,0xfffffffe,0xfffffffd),0xfffffffc)):
            data = window(args,addresses,{0x400:start})
            code = words(*LOAD,0xBEFE03FF,0x3f,
                         *atom(op,dst=4,returning=True),0xBEFE03C1,
                         *write_return(4),END)
            out = execute_wave32_mutable(code,global_data=data)
            self.assertEqual(tuple(struct.unpack_from("<Q",out,0x200+i*16)[0]
                                   for i in range(32)),old_values+(limit,)*26)
            self.assertEqual(struct.unpack_from("<Q",out,0x400)[0],final)

    def test_return_groups_alias_both_sources_and_preserve_inactive_halves(self):
        args = [0x1234567800000000+i for i in range(32)]
        addresses = [0x400]*32
        initial = {0x400:0xfedcba98ffffffff}
        data = window(args,addresses,initial)
        mask = 0x80000005
        for dst,inactive in ((4,args),(5,[0x40000000000+(a>>32) for a in args]),
                             (6,addresses),(7,[0]*32),(30,[0]*32)):
            code = words(*LOAD,0xBEFE03FF,mask,*atom(0xdd488000,dst=dst,returning=True),
                         0xBEFE03C1,*write_return(dst),END)
            self.assertEqual(execute_wave32_mutable(code,global_data=data),
                             expected(data,initial,addresses,args,mask,"add",True,inactive))

    def test_exact_width_signed_offset_alignment_and_interoperation(self):
        # One lane swaps the last qword, returns both halves into v4:v5.
        prefix = (0xBEFE0381,0x7e020290,0x7e0602ff,0xaabbccdd,
                  0x7e0802ff,0x11223344)
        code = words(*prefix,*atom(0xdd408000,addr=1,data=3,offset=-8,dst=4,returning=True),
                     0xDC748000,0x007D0408,END)
        data = struct.pack("<QQ",0,0x8877665544332211)
        self.assertEqual(execute_wave32_mutable(code,global_data=data),
                         struct.pack("<QQ",0x8877665544332211,0x11223344aabbccdd))
        # Dword addition and a narrow read see exact shared bytes.
        code = words(*prefix,*atom(0xdd408000,addr=1,data=3,offset=-8),
                     0x7e060281,*atom(0xdcc88000,addr=1,data=3,offset=-4),
                     0xDC208FFF,0x057D0001,0xDC608000,0x007D0508,END)
        self.assertEqual(execute_wave32_mutable(code,global_data=data),
                         struct.pack("<QQ",0x11,0x11223345aabbccdd))
        for setup,offset in (((0x7e020280,),-8),((0x7e020284,),0),
                             ((0x7e020290,),-4),((0x7e020280,0x7e040281),0),
                             ((0x7e0202ff,0xffffffff,0x7e0402ff,0xffffffff),8)):
            with self.assertRaisesRegex(WaveProgramError,"global atomic address"):
                execute_wave32_mutable(words(0xBEFE0381,*setup,
                    *atom(0xdd488000,addr=1,data=3,offset=offset),END),global_data=data)
        self.assertEqual(execute_wave32_mutable(words(0xBEFE0380,
            *atom(0xdd408000,addr=1,data=3,offset=-8),END),global_data=data),data)

    def test_qword_atomic_retains_scc_vcc_and_exec(self):
        code = words(vop2(26,5,130,0),0x7D8E0080,0xBF068080,
                     0xBEFE03FF,0x80000000,0x7e020280,0x7e060281,
                     *atom(0xdd488000,addr=1,data=3,dst=8,offset=128,returning=True),
                     0xBEFE03C1,0xBF840001,0x7E060291,0x02000680,
                     0xDC708000,0x007D0005,END)
        self.assertEqual(execute_wave32_mutable(code,global_data=bytes(136)),
                         words(*([17]*32),1,0))

    def test_strict_complete_groups_and_mutable_dispatch(self):
        for op,_ in OPS:
            for returning in (False,True):
                first,second = atom(op,dst=30 if returning else 0,returning=returning)
                for bad in ((first,), (first|0x1000,second,END), (first|0x20000,second,END),
                            (first,second^0x7d0000,END), (first,(second&~255)|31,END),
                            (first,(second&~0xff00)|0x1f00,END),
                            (first,(second&0xffffff)|0x1f000000,END),
                            (0xBF820001,first,second,END)):
                    with self.assertRaises(WaveProgramError):
                        execute_wave32_mutable(words(*bad),global_data=bytes(8))
                code = words(0xBF820002,first,second,END)
                for data in (None,bytes(8)):
                    with self.assertRaisesRegex(WaveProgramError,"mutable"):
                        execute_wave32(code,global_data=data)
                self.assertEqual(execute_wave32_mutable(code,global_data=bytes(8)),bytes(8))
        for unsupported in (0xDD508000,):
            with self.assertRaises(WaveProgramError):
                execute_wave32_mutable(words(unsupported,0x007D0406,END),global_data=bytes(8))

    def test_late_fault_does_not_publish_any_qword(self):
        memory = make_memory()
        gpu = GpuDevice(memory)
        code_offset = 0x4800
        original = struct.pack("<QQ",0xffffffffffffffff,0x1122334455667788)
        memory.write(VRAM_BASE+TEXTURE_OFFSET,original)
        code = words(0x7e020280,0x7e060281,*atom(0xdd488000,addr=1,data=3),
                     *atom(0xdd488000,addr=1,data=3,offset=16),END)
        memory.write(VRAM_BASE+code_offset,code)
        self.assertFalse(gpu.run_wave32_mutable(code_offset,len(code)//4,TEXTURE_OFFSET,len(original)))
        self.assertEqual(memory.read(VRAM_BASE+TEXTURE_OFFSET,len(original)),original)

    def test_guest_draws_both_returned_halves_per_lane(self):
        code_offset = 0x4800
        code = words(0x7e020280,0x7e060281,0x7e080281,
                     *atom(0xdd488000,addr=1,data=3,dst=8,offset=256,returning=True),
                     0xBF8C3F70,vop2(26,5,131,0),0xDC748000,0x007D0805,END)
        commands = [27,code_offset,len(code)//4,TEXTURE_OFFSET,264,
                    7,TEXTURE_OFFSET,64,1,8,0,0,64,1,3,111,0xffffffff]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,gpu=True)
        cpu.memory.write(VRAM_BASE+code_offset,code)
        cpu.memory.write(TEXTURE_ADDRESS,bytes(256)+words(0xff000000,0xff123456))
        cpu.run(max_steps=100)
        pixels = [v for i in range(32) for v in (0xff000000+i,0xff123456+i)]
        self.assertEqual(cpu.regs["rax"],1)
        self.assertEqual(cpu.gpu.fence,111)
        self.assertEqual(cpu.memory.read(TEXTURE_ADDRESS,264),words(*pixels,0xff000020,0xff123476))
        self.assertEqual([cpu.gpu.pixel(i,0) for i in range(64)],pixels)


if __name__ == "__main__":
    unittest.main()
