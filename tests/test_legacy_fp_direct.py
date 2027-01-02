"""Direct legacy SSE square root and floating extrema across execution engines."""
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
from tests.test_vex_packed_fp import cases
from tests.test_vex_scalar_fp import oracle as scalar_oracle, fp
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault

FORMS=tuple((width,op,scalar) for width in (32,64) for op in (0x51,0x5D,0x5F)
            for scalar in (False,True))


def insn(width,op,scalar,mem=False,offset=0,*,dest=9,src=15):
    prefix=(bytes((0xf3 if width==32 else 0xf2,)) if scalar else b"\x66" if width==64 else b"")
    rex=0x40|(4 if dest>=8 else 0)|(1 if src>=8 and not mem else 0)
    head=prefix+bytes((rex,0x0f,op))
    return head+(bytes((0x80|((dest&7)<<3),))+struct.pack("<i",offset) if mem
                 else bytes((0xc0|((dest&7)<<3)|(src&7),)))


def oracle(width,op,scalar,left,right):
    n=width//8
    if scalar:return scalar_oracle(width,op,left,right)[:n]+left[n:]
    return b"".join(scalar_oracle(width,op,left[i:i+n],right[i:i+n])[:n]
                    for i in range(0,16,n))+left[16:]


def program(width,op,scalar,batch,base=0,out_base=0):
    data=bytearray();code=bytearray();want=bytearray()
    for left,right in batch:
        a,b=base+len(data),base+len(data)+32
        data+=left+right
        for mem in (False,True):
            code+=bytes.fromhex("c57c1088")+struct.pack("<i",a)  # ymm9
            code+=bytes.fromhex("c57c10b8")+struct.pack("<i",b)  # ymm15
            code+=insn(width,op,scalar,mem,b)
            code+=bytes.fromhex("c57c118a")+struct.pack("<i",out_base+len(want))
            want+=oracle(width,op,scalar,left,right)
    return bytes(code),bytes(data),bytes(want)


class LegacyFPDirectTests(unittest.TestCase):
    def test_seeded_directed_register_memory_and_no_fallback(self):
        for backend in backends():
            for width,op,scalar in FORMS:
                batch=cases(width)
                for start in range(0,len(batch),32):
                    code,data,want=program(width,op,scalar,batch[start:start+32])
                    cpu=cpu_for(code+b"\xf4",data)
                    flags=dict(cpu.flags);select(cpu,backend)
                    try:
                        cpu.run(1000)
                        self.assertEqual(cpu.memory.read(OUTPUT,len(want)),want,(width,op,scalar,backend,start))
                        self.assertEqual(vector(cpu,15),data[-32:])
                        self.assertEqual(cpu.flags,flags)
                        if backend=="native":self.assertEqual(cpu.native_runner.fallbacks,0)
                        if backend=="jit":self.assertEqual(cpu.jit_runner.fallbacks,0)
                    finally:close(cpu)

    def test_preserved_upper_lanes_aliases_and_direct_decode(self):
        for width,op,scalar in FORMS:
            n=width//8
            a=b"".join(fp(width,i+1.) for i in range(32//n))
            b=b"".join(fp(width,2.*i+4.) for i in range(32//n))
            for dest,src in ((9,15),(9,9),(3,12),(15,15)):
                for backend in backends():
                    cpu=cpu_for(insn(width,op,scalar,dest=dest,src=src)+b"\xf4")
                    set_vector(cpu,dest,a)
                    if src!=dest:set_vector(cpu,src,b)
                    before={i:vector(cpu,i) for i in range(16)}
                    flags=dict(cpu.flags);select(cpu,backend)
                    try:
                        if backend=="jit":
                            with patch.object(cpu,"_step_impl",side_effect=AssertionError("redecoded")):
                                cpu.run(10)
                        else:cpu.run(10)
                        before[dest]=oracle(width,op,scalar,a,a if src==dest else b)
                        self.assertEqual({i:vector(cpu,i) for i in range(16)},before)
                        self.assertEqual(cpu.flags,flags)
                    finally:close(cpu)

    def test_zero_nan_and_infinity_selection(self):
        for width,op,scalar in FORMS:
            n=width//8
            neg=1<<(width-1)
            inf=0x7f800000 if width==32 else 0x7ff0000000000000
            quiet=1<<(22 if width==32 else 51)
            snan=inf|123;qnan=neg|inf|quiet|321
            pairs=[(qnan,snan,snan|quiet if op==0x51 else snan),
                   (snan,qnan,qnan),
                   (0,neg,neg),
                   (neg,0,0)]
            if op==0x51:
                pairs.extend(((qnan,inf,inf),(0,neg|inf,neg|inf|quiet),
                              (qnan,as_bits(width,4.),as_bits(width,2.))))
            else:
                pairs.extend(((inf,neg|inf,neg|inf if op==0x5D else inf),
                              (qnan,as_bits(width,3.),as_bits(width,3.))))
            for x,y,z in pairs:
                a=x.to_bytes(n,"little")*(16//n)+bytes([0xa5])*16
                b=y.to_bytes(n,"little")*(16//n)+bytes([0x5a])*16
                want=(z.to_bytes(n,"little")+a[n:] if scalar
                      else z.to_bytes(n,"little")*(16//n)+a[16:])
                for backend in backends():
                    cpu=cpu_for(insn(width,op,scalar)+b"\xf4")
                    set_vector(cpu,9,a);set_vector(cpu,15,b)
                    flags=dict(cpu.flags);select(cpu,backend)
                    try:
                        cpu.run(10);self.assertEqual(vector(cpu,9),want,(width,op,scalar,x,y,backend))
                        self.assertEqual(cpu.flags,flags)
                    finally:close(cpu)

    def test_exact_spans_rip_sib_and_prefix_rejection(self):
        for width,op,scalar in FORMS:
            n=width//8 if scalar else 16
            a=b"".join(fp(width,9.) for _ in range(256//width))
            b=b"".join(fp(width,4.) for _ in range(256//width))
            address=DATA+17
            prefix=insn(width,op,scalar,True)[:-5]
            rip=prefix+b"\x0d"+struct.pack("<i",address-(CODE+len(prefix)+5))
            sib=prefix+b"\x4c\x88\x05"
            for backend in backends():
                for code in (rip,sib):
                    for mode in ("exact","short","split","permission"):
                        cpu=cpu_for(code+b"\xf4",b"",1);cpu.memory.unmap(DATA,1)
                        if mode=="split":
                            cpu.memory.map(address,n//2,"r",b[:n//2])
                            cpu.memory.map(address+n//2,n//2,"r",b[n//2:n])
                        else:
                            length=n-1 if mode=="short" else n
                            cpu.memory.map(address,length,"x" if mode=="permission" else "r",b[:length])
                        cpu.regs["rcx"]=3;set_vector(cpu,9,a);select(cpu,backend)
                        flags=dict(cpu.flags)
                        try:
                            if mode=="exact":
                                cpu.run(10);self.assertEqual(vector(cpu,9),oracle(width,op,scalar,a,b))
                            else:
                                with self.assertRaises(MemoryFault):cpu.run(10)
                                self.assertEqual(vector(cpu,9),a)
                            self.assertEqual(cpu.flags,flags)
                        finally:close(cpu)
                for raw in (b"\xf0"+insn(width,op,scalar),b"\x66\xf3\x45\x0f"+bytes((op,0xcf)),
                            b"\xf2\x66\x45\x0f"+bytes((op,0xcf))):
                    cpu=cpu_for(raw+b"\xf4");set_vector(cpu,9,a);set_vector(cpu,15,b)
                    flags=dict(cpu.flags);select(cpu,backend)
                    try:
                        with self.assertRaises(UnsupportedInstruction):cpu.run(10)
                        self.assertEqual(vector(cpu,9),a)
                        self.assertEqual(cpu.flags,flags)
                    finally:close(cpu)

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 oracle unavailable")
    def test_hardware_executes_exact_authored_bytes(self):
        asm=[".text",".globl products","products:","mov %rdi,%rax","mov %rsi,%rdx"]
        data=bytearray();want=bytearray()
        for width,op,scalar in FORMS:
            code,payload,result=program(width,op,scalar,cases(width),len(data),len(want))
            data+=payload;want+=result
            for off in range(0,len(code),24):
                asm.append(".byte "+",".join(str(x) for x in code[off:off+24]))
        asm.extend(("vzeroupper","ret",'.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,want,"avx")


def as_bits(width,value):
    return int.from_bytes(fp(width,value),"little")
