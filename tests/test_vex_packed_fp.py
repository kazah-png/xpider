"""Packed AVX arithmetic: full operand validation and unary SQRT encoding."""
import platform
import random
import shutil
import struct
import sys
import unittest
from unittest.mock import patch

from tests import test_ssse3_horizontal
from tests.test_sse_compare import CODE, DATA, OUTPUT, cpu_for, select
from tests.test_sse41_extrema import backends
from tests.test_vex_permute import set_vector, vector, close
from tests.test_vex_scalar_fp import cases as scalar_cases, oracle as scalar_oracle, fp
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault

FORMS=tuple((width,op,size) for width in (32,64) for op in
            (0x51,0x58,0x59,0x5C,0x5D,0x5E,0x5F) for size in (16,32))


def insn(width,op,size,mem=False,offset=0,*,first=8,dest=9,src=15,w=0,short=False):
    if op==0x51 and first==8:first=0
    pp=int(width==64)
    r=0 if dest>=8 else 0x80
    b=0 if src>=8 and not mem else 0x20
    low=((~first&15)<<3)|(4 if size==32 else 0)|pp
    if short:
        assert (src<8 or mem) and not w
        prefix=bytes((0xc5,r|low,op))
    else:
        prefix=bytes((0xc4,r|0x40|b|1,(w<<7)|low,op))
    return prefix+(bytes((0x80|((dest&7)<<3),))+struct.pack("<i",offset) if mem
                   else bytes((0xc0|((dest&7)<<3)|(src&7),)))


def oracle(width,op,size,left,right):
    n=width//8
    return b"".join(scalar_oracle(width,op,left[i:i+n],right[i:i+n])[:n]
                    for i in range(0,size,n))+bytes(32-size)


def cases(width):
    n=width//8
    grid=scalar_cases(width)
    # Rotate independent scalar witnesses through the full vector, rather
    # than fill upper lanes with arbitrary floating values.
    out=[]
    for i in range(len(grid)):
        a,b=bytearray(),bytearray()
        for lane in range(32//n):
            x,y=grid[(i+lane*37)%len(grid)]
            a+=x[:n];b+=y[:n]
        out.append((bytes(a),bytes(b)))
    return out


def program(width,op,size,batch,base=0,out_base=0):
    data=bytearray();code=bytearray();want=bytearray()
    for i,(left,right) in enumerate(batch):
        a,b=base+len(data),base+len(data)+32
        data+=left+right
        for mem in (False,True):
            code+=bytes.fromhex("c57c1088")+struct.pack("<i",b) # ymm9 dirty
            code+=bytes.fromhex("c57c1080")+struct.pack("<i",a) # ymm8
            code+=bytes.fromhex("c57c10b8")+struct.pack("<i",b) # ymm15
            code+=insn(width,op,size,mem,b,w=i%2)
            code+=bytes.fromhex("c57c118a")+struct.pack("<i",out_base+len(want))
            want+=oracle(width,op,size,left,right)
    return bytes(code),bytes(data),bytes(want)


class PackedFPTests(unittest.TestCase):
    def compare_batches(self,batch_slice):
        for backend in backends():
            for width,op,size in FORMS:
                batch=cases(width)[batch_slice]
                for start in range(0,len(batch),32):
                    code,data,want=program(width,op,size,batch[start:start+32])
                    cpu=cpu_for(code+b"\xf4",data)
                    flags=dict(cpu.flags);select(cpu,backend)
                    try:
                        cpu.run(1000)
                        self.assertEqual(cpu.memory.read(OUTPUT,len(want)),want,(width,op,size,backend,start))
                        self.assertEqual(vector(cpu,8),data[-64:-32])
                        self.assertEqual(vector(cpu,15),data[-32:])
                        self.assertEqual(cpu.flags,flags)
                        if backend=="native":self.assertEqual(cpu.native_runner.fallbacks,0)
                        if backend=="jit":self.assertEqual(cpu.jit_runner.fallbacks,0)
                    finally:close(cpu)

    def test_directed_lanes_across_both_vector_widths(self):
        self.compare_batches(slice(0,256))

    def test_seeded_finite_operations(self):
        self.compare_batches(slice(256,None))

    def test_register_aliases_short_prefix_and_no_jit_redecode(self):
        for width,op,size in FORMS:
            a=b"".join(fp(width,i+1.) for i in range(256//width))
            b=b"".join(fp(width,i+4.) for i in range(256//width))
            for dest,first,src,w,short in ((9,8,15,0,False),(8,8,15,1,False),
                    (15,8,15,0,False),(8,8,8,1,False),(3,12,4,0,True)):
                if op==0x51:first=0
                for backend in backends():
                    code=insn(width,op,size,first=first,dest=dest,src=src,w=w,short=short)
                    cpu=cpu_for(code+b"\xf4")
                    set_vector(cpu,first,a)
                    if src!=first:set_vector(cpu,src,b)
                    before={i:vector(cpu,i) for i in range(16)}
                    flags=dict(cpu.flags);select(cpu,backend)
                    try:
                        if backend=="jit":
                            with patch.object(cpu,"_step_vex",side_effect=AssertionError("VEX redecoded")):
                                cpu.run(10)
                        else:cpu.run(10)
                        before[dest]=oracle(width,op,size,a,a if src==first else b)
                        self.assertEqual({i:vector(cpu,i) for i in range(16)},before)
                        self.assertEqual(cpu.flags,flags)
                    finally:close(cpu)

    def test_exact_rip_relative_sib_and_split_memory_rejected(self):
        for width,op,size in FORMS:
            a,b=cases(width)[15]
            address=DATA+17
            prefix=insn(width,op,size,True)[:-5]
            rip=prefix+b"\x0d"+struct.pack("<i",address-(CODE+len(prefix)+5))
            sib=prefix+b"\x4c\x88\x05"
            for code in (rip,sib):
                for mode in ("exact","short","split","permission"):
                    for backend in backends():
                        cpu=cpu_for(code+b"\xf4",b"",1);cpu.memory.unmap(DATA,1)
                        if mode=="split":
                            cpu.memory.map(address,8,"r",b[:8])
                            cpu.memory.map(address+8,size-8,"r",b[8:size])
                        else:
                            length=size-1 if mode=="short" else size
                            cpu.memory.map(address,length,"x" if mode=="permission" else "r",b[:length])
                        cpu.regs["rcx"]=3
                        set_vector(cpu,8,a);set_vector(cpu,0,a);set_vector(cpu,9,bytes([0x44])*32)
                        before=vector(cpu,9);flags=dict(cpu.flags);select(cpu,backend)
                        try:
                            if mode=="exact":
                                cpu.run(10);self.assertEqual(vector(cpu,9),oracle(width,op,size,a,b))
                            else:
                                with self.assertRaises(MemoryFault):cpu.run(10)
                                self.assertEqual(vector(cpu,9),before)
                            self.assertEqual(vector(cpu,8),a);self.assertEqual(cpu.flags,flags)
                        finally:close(cpu)

    def test_reserved_sqrt_vvvv_and_existing_special_value_policy(self):
        for width,op,size in FORMS:
            n=width//8
            inf=0x7f800000 if width==32 else 0x7ff0000000000000
            quiet=1<<(22 if width==32 else 51)
            qnan=inf|quiet|123;snan=inf|321
            negzero=1<<(width-1)
            pairs=[(qnan,snan,snan if op in (0x5D,0x5F) else
                    snan|quiet if op==0x51 else qnan)]
            if op in (0x5D,0x5F):pairs.extend(((0,negzero,negzero),(negzero,0,0)))
            if op==0x51:pairs.append((0,negzero,negzero))
            if op==0x5E:pairs.append((int.from_bytes(fp(width,1.),"little"),0,inf))
            for backend in backends():
                a,b,want=(b"".join(pairs[i%len(pairs)][j].to_bytes(n,"little")
                                   for i in range(32//n)) for j in range(3))
                cpu=cpu_for(insn(width,op,size)+b"\xf4")
                set_vector(cpu,8,a);set_vector(cpu,15,b);select(cpu,backend)
                try:
                    cpu.run(10)
                    self.assertEqual(vector(cpu,9),want[:size]+bytes(32-size))
                finally:close(cpu)
                if op==0x51:
                    for invalid in range(1,16):
                        # insn defaults first=8 to zero for SQRT; explicitly
                        # rewrite the encoded vvvv field to cover all values.
                        raw=bytearray(insn(width,op,size))
                        raw[2]=(raw[2]&0x87)|((~invalid&15)<<3)
                        cpu=cpu_for(bytes(raw)+b"\xf4")
                        before=vector(cpu,9);flags=dict(cpu.flags);select(cpu,backend)
                        try:
                            with self.assertRaises(UnsupportedInstruction):cpu.run(10)
                            self.assertEqual(vector(cpu,9),before);self.assertEqual(cpu.flags,flags)
                        finally:close(cpu)

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 oracle unavailable")
    def test_hardware_executes_exact_same_guest_bytes(self):
        asm=[".text",".globl products","products:","mov %rdi,%rax","mov %rsi,%rdx"]
        data=bytearray();want=bytearray()
        for width,op,size in FORMS:
            code,payload,result=program(width,op,size,cases(width),len(data),len(want))
            data+=payload;want+=result
            for off in range(0,len(code),24):
                asm.append(".byte "+",".join(str(x) for x in code[off:off+24]))
        asm.extend(("vzeroupper","ret",'.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,want,"avx")
