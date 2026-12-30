"""AVX HADD, HSUB and ADDSUB: independent halves and exact memory spans."""
import platform
import shutil
import struct
import sys
import unittest
from unittest.mock import patch

from tests import test_ssse3_horizontal
from tests.test_sse_compare import CODE, DATA, OUTPUT, cpu_for, select
from tests.test_sse41_extrema import backends
from tests.test_vex_permute import set_vector, vector, close
from tests.test_vex_scalar_fp import oracle as scalar_oracle, fp
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault

FORMS=tuple((width,op,size) for width in (32,64) for op in
            (0x7C,0x7D,0xD0) for size in (16,32))


def insn(width,op,size,mem=False,offset=0,*,first=8,dest=9,src=15,w=0,short=False):
    pp=1 if width==64 else 3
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


def oracle(width,op,size,left,right,arithmetic=scalar_oracle):
    n=width//8
    out=[]
    for base in range(0,size,16):
        aa=[left[i:i+n] for i in range(base,base+16,n)]
        bb=[right[i:i+n] for i in range(base,base+16,n)]
        if op==0xD0:
            out.extend(arithmetic(width,0x5C if i%2==0 else 0x58,x,y)[:n]
                       for i,(x,y) in enumerate(zip(aa,bb)))
        else:
            out.extend(arithmetic(width,0x5C if op==0x7D else 0x58,v[i],v[i+1])[:n]
                       for v in (aa,bb) for i in range(0,len(v),2))
    return b"".join(out)+bytes(32-size)


def cases(width):
    import random
    r=random.Random(0x7c7dd0+width)
    directed=(-64.,-9.,-4.,-1.,-0.,0.,0.125,0.5,1.,2.,3.,4.,9.,16.,64.,128.)
    grid=[(x,y) for x in directed for y in directed]
    n=width//8
    out=[]
    for i in range(len(grid)):
        a,b=bytearray(),bytearray()
        for lane in range(32//n):
            x,y=grid[(i+lane*37)%len(grid)]
            a+=fp(width,x);b+=fp(width,y)
        out.append((bytes(a),bytes(b)))
    # Half-ULP ties, cancellation, tiny/subnormal sums and large exponents.
    # Stay below overflow so the finite oracle can pack directly.
    precision=24 if width==32 else 53
    tiny=2.**(-149 if width==32 else -1074)
    large=2.**(120 if width==32 else 1000)
    edge=(0.,-0.,tiny,-tiny,2*tiny,-2*tiny,1.,-1.,
          2.**-precision,-2.**-precision,1.+2.**(1-precision),
          -1.-2.**(1-precision),large,-large,large/2,-large/2)
    for i in range(32):
        out.append(tuple(b"".join(fp(width,edge[(i+lane*step)%len(edge)])
                                  for lane in range(32//n)) for step in (1,5)))
    for _ in range(64):
        out.append(tuple(b"".join(fp(width,r.randrange(-65536,65537)/32)
                                  for _ in range(32//n)) for _ in range(2)))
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


class HorizontalFPTests(unittest.TestCase):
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

    def test_special_value_policy(self):
        for width,op,size in FORMS:
            n=width//8
            inf=0x7f800000 if width==32 else 0x7ff0000000000000
            quiet=1<<(22 if width==32 else 51)
            sign=1<<(width-1)
            values=(inf|quiet|123,inf|321,sign|inf|quiet|14,0,sign,inf,sign|inf)
            def arithmetic(w,operation,x,y):
                a,b=(int.from_bytes(v,"little") for v in (x,y))
                for raw in (a,b):
                    if raw&inf==inf and raw&(quiet*2-1):
                        return (raw|quiet).to_bytes(n,"little")
                if a&inf==inf and b&inf==inf:
                    effective_b=b^(sign if operation==0x5C else 0)
                    if (a^effective_b)&sign:
                        return (sign|inf|quiet).to_bytes(n,"little")
                return scalar_oracle(w,operation,x,y)
            for shift in range(len(values)):
                a,b=(b"".join(values[(shift+i*step)%len(values)].to_bytes(n,"little")
                            for i in range(32//n)) for step in (1,2))
                want=oracle(width,op,size,a,b,arithmetic)
                for backend in backends():
                    cpu=cpu_for(insn(width,op,size)+b"\xf4")
                    set_vector(cpu,8,a);set_vector(cpu,15,b);select(cpu,backend)
                    try:
                        cpu.run(10)
                        self.assertEqual(vector(cpu,9),want,(width,op,size,shift,backend))
                    finally:close(cpu)

    def test_reserved_prefixes(self):
        for width,op,size in FORMS:
            raw=bytearray(insn(width,op,size,True))
            for pp in (0,2):
                raw[2]=(raw[2]&0xfc)|pp
                for backend in backends():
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
