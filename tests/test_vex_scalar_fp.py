"""Scalar AVX arithmetic: exact low-lane reads and independent XMM merges."""
import math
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
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault

FORMS=tuple((width,op) for width in (32,64)
            for op in (0x51,0x58,0x59,0x5C,0x5D,0x5E,0x5F))


def insn(width,op,mem=False,offset=0,*,first=8,dest=9,src=15,w=0,l=0):
    pp=2 if width==32 else 3
    r=0 if dest>=8 else 0x80
    b=0 if src>=8 and not mem else 0x20
    prefix=bytes((0xc4,r|0x40|b|1,(w<<7)|((~first&15)<<3)|(l<<2)|pp,op))
    return prefix+(bytes((0x80|((dest&7)<<3),))+struct.pack("<i",offset) if mem
                   else bytes((0xc0|((dest&7)<<3)|(src&7),)))


def fp(width,value):
    return struct.pack("<f" if width==32 else "<d",value)


def oracle(width,op,left,right):
    n=width//8
    fmt="<f" if width==32 else "<d"
    x,y=struct.unpack(fmt,left[:n])[0],struct.unpack(fmt,right[:n])[0]
    if op in (0x5D,0x5F):
        value=left[:n] if ((x<y) if op==0x5D else (x>y)) else right[:n]
    elif op==0x51:
        value=(0xffc00000 if width==32 else 0xfff8000000000000).to_bytes(n,"little") if y<0 else fp(width,math.sqrt(y))
    else:
        if op==0x58: result=x+y
        elif op==0x59: result=x*y
        elif op==0x5C: result=x-y
        else: result=x/y
        value=fp(width,result)
    return value+left[n:16]+bytes(16)


def cases(width):
    n=width//8
    r=random.Random(0x51585e+width)
    directed=(-64.,-9.,-4.,-1.,-0.,0.,0.125,0.5,1.,2.,3.,4.,9.,16.,64.,128.)
    pairs=[(x,y if y!=0 else -1.) for x in directed for y in directed]
    pairs.extend((r.randrange(-4096,4097)/8,r.choice((-8,-4,-2,-1,1,2,4,8)))
                 for _ in range(64))
    return [(fp(width,x)+r.randbytes(32-n),fp(width,y)+r.randbytes(32-n)) for x,y in pairs]


def program(width,op,batch,base=0,out_base=0):
    data=bytearray();code=bytearray();want=bytearray()
    for i,(left,right) in enumerate(batch):
        a,b=base+len(data),base+len(data)+32
        data+=left+right
        for mem in (False,True):
            code+=bytes.fromhex("c57c1088")+struct.pack("<i",b) # ymm9 dirty
            code+=bytes.fromhex("c57c1080")+struct.pack("<i",a) # ymm8
            code+=bytes.fromhex("c57c10b8")+struct.pack("<i",b) # ymm15
            code+=insn(width,op,mem,b,w=i%2)
            code+=bytes.fromhex("c57c118a")+struct.pack("<i",out_base+len(want))
            want+=oracle(width,op,left,right)
    return bytes(code),bytes(data),bytes(want)


class ScalarFPTests(unittest.TestCase):
    def compare_batches(self,batch_slice):
        for backend in backends():
            for width,op in FORMS:
                batch=cases(width)[batch_slice]
                for start in range(0,len(batch),32):
                    code,data,want=program(width,op,batch[start:start+32])
                    cpu=cpu_for(code+b"\xf4",data)
                    flags=dict(cpu.flags);select(cpu,backend)
                    try:
                        cpu.run(1000)
                        self.assertEqual(cpu.memory.read(OUTPUT,len(want)),want,(width,op,backend,start))
                        self.assertEqual(vector(cpu,8),data[-64:-32])
                        self.assertEqual(vector(cpu,15),data[-32:])
                        self.assertEqual(cpu.flags,flags)
                        if backend=="native":self.assertEqual(cpu.native_runner.fallbacks,0)
                        if backend=="jit":self.assertEqual(cpu.jit_runner.fallbacks,0)
                    finally:close(cpu)

    def test_directed_value_pairs_and_preserved_raw_upper_bits(self):
        self.compare_batches(slice(0,256))

    def test_seeded_finite_operations(self):
        self.compare_batches(slice(256,None))

    def test_all_register_aliases_and_direct_decoded_jit(self):
        for width,op in FORMS:
            n=width//8
            a=fp(width,9.)+bytes([0xa5])*(32-n)
            b=fp(width,4.)+bytes([0x3c])*(32-n)
            for dest,first,src in ((9,8,15),(8,8,15),(15,8,15),(8,8,8),(3,12,4)):
                for backend in backends():
                    code=insn(width,op,first=first,dest=dest,src=src)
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
                        before[dest]=oracle(width,op,a,a if src==first else b)
                        self.assertEqual({i:vector(cpu,i) for i in range(16)},before)
                        self.assertEqual(cpu.flags,flags)
                    finally:close(cpu)

    def test_exact_rip_relative_sib_and_faults_before_retirement(self):
        for width,op in FORMS:
            n=width//8
            a=fp(width,9.)+bytes([0xa5])*(32-n)
            b=fp(width,4.)
            address=DATA+17
            prefix=insn(width,op,True)[:-5]
            rip=prefix+b"\x0d"+struct.pack("<i",address-(CODE+len(prefix)+5))
            sib=prefix+b"\x4c\x88\x05" # [rax+rcx*4+5], rcx=3
            for code in (rip,sib):
                for mode in ("exact","short","split","permission"):
                    for backend in backends():
                        cpu=cpu_for(code+b"\xf4",b"",1);cpu.memory.unmap(DATA,1)
                        if mode=="split":
                            cpu.memory.map(address,n//2,"r",b[:n//2])
                            cpu.memory.map(address+n//2,n//2,"r",b[n//2:])
                        else:
                            length=n-1 if mode=="short" else n
                            cpu.memory.map(address,length,"x" if mode=="permission" else "r",b[:length])
                        cpu.regs["rcx"]=3
                        set_vector(cpu,8,a);set_vector(cpu,9,bytes([0x44])*32)
                        before=vector(cpu,9);flags=dict(cpu.flags);select(cpu,backend)
                        try:
                            if mode=="exact":
                                cpu.run(10);self.assertEqual(vector(cpu,9),oracle(width,op,a,b))
                            else:
                                with self.assertRaises(MemoryFault):cpu.run(10)
                                self.assertEqual(vector(cpu,9),before)
                            self.assertEqual(vector(cpu,8),a);self.assertEqual(cpu.flags,flags)
                        finally:close(cpu)

    def test_signed_zeros_nan_policy_infinities_and_l1_rejection(self):
        for width,op in FORMS:
            n=width//8
            negzero=(1<<(width-1)).to_bytes(n,"little")
            zero=bytes(n)
            inf=(0x7f800000 if width==32 else 0x7ff0000000000000)
            qnan=inf|(1<<(22 if width==32 else 51))|123
            snan=inf|321
            # Existing deterministic NaN policy: min/max return SRC2 as
            # supplied, SQRT quiets only its low source, other ops quiet
            # the first NaN. No MXCSR exception-state claims.
            pairs=[(qnan.to_bytes(n,"little"),snan.to_bytes(n,"little"),
                    (snan if op in (0x5D,0x5F) else
                     snan|(1<<(22 if width==32 else 51)) if op==0x51 else qnan).to_bytes(n,"little"))]
            if op in (0x5D,0x5F):pairs.extend(((zero,negzero,negzero),(negzero,zero,zero)))
            if op==0x51:pairs.append((fp(width,4.),negzero,negzero))
            if op==0x5E:pairs.append((fp(width,1.),zero,inf.to_bytes(n,"little")))
            for backend in backends():
                for x,y,result in pairs:
                    a=x+bytes([0xaa])*(32-n);b=y+bytes([0x55])*(32-n)
                    cpu=cpu_for(insn(width,op)+b"\xf4")
                    set_vector(cpu,8,a);set_vector(cpu,15,b);select(cpu,backend)
                    try:
                        cpu.run(10)
                        self.assertEqual(vector(cpu,9),result+a[n:16]+bytes(16))
                    finally:close(cpu)
                cpu=cpu_for(insn(width,op,l=1)+b"\xf4")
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
        for width,op in FORMS:
            code,payload,result=program(width,op,cases(width),len(data),len(want))
            data+=payload;want+=result
            for off in range(0,len(code),24):
                asm.append(".byte "+",".join(str(x) for x in code[off:off+24]))
        asm.extend(("vzeroupper","ret",'.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,want,"avx")
