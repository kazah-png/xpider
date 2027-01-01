"""Legacy SSE3 horizontal and alternating arithmetic, exact aligned m128."""
import platform
import shutil
import struct
import sys
import unittest
from unittest.mock import patch

from tests import test_ssse3_horizontal as host
from tests import test_vex_horizontal_fp as vex
from tests.test_sse_compare import CODE, DATA, OUTPUT, cpu_for, select
from tests.test_sse41_extrema import backends
from tests.test_vex_permute import set_vector, vector, close
from tests.test_vex_scalar_fp import oracle as scalar_oracle, fp
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault
from xpider_emu.native import NativeCore, FAULT_NONE, load_library

FORMS=tuple((width,op) for width in (32,64) for op in (0x7C,0x7D,0xD0))


def insn(width,op,mem=False,offset=0,*,dest=9,src=15,base=0,w=0):
    rex=0x40|(w<<3)|(4 if dest>=8 else 0)|(1 if (base if mem else src)>=8 else 0)
    head=bytes((0xf2 if width==32 else 0x66,rex,0x0f,op))
    return head+(bytes((0x80|((dest&7)<<3)|(base&7),))+struct.pack("<i",offset)
                 if mem else bytes((0xc0|((dest&7)<<3)|(src&7),)))


def oracle(width,op,left,right,arithmetic=scalar_oracle):
    return vex.oracle(width,op,16,left,right,arithmetic)[:16]+left[16:]


def program(width,op,batch,base=0,out_base=0):
    data=bytearray();code=bytearray();want=bytearray()
    for i,(left,right) in enumerate(batch):
        a,b=base+len(data),base+len(data)+16
        data+=left[:16]+right[:16]
        for mem in (False,True):
            code+=bytes.fromhex("440f1088")+struct.pack("<i",a)
            code+=bytes.fromhex("440f10b8")+struct.pack("<i",b)
            code+=insn(width,op,mem,b,w=i%2)
            code+=bytes.fromhex("440f118a")+struct.pack("<i",out_base+len(want))
            want+=oracle(width,op,left,right)[:16]
    return bytes(code),bytes(data),bytes(want)


class LegacyHorizontalTests(unittest.TestCase):
    def test_seeded_directed_register_and_aligned_memory(self):
        for backend in backends():
            for width,op in FORMS:
                cases=vex.cases(width)
                for start in range(0,len(cases),32):
                    code,data,want=program(width,op,cases[start:start+32])
                    cpu=cpu_for(code+b"\xf4",data)
                    dirty9=bytes(range(16));dirty15=bytes(range(16,32))
                    cpu.ymm_high[9]=int.from_bytes(dirty9,"little")
                    cpu.ymm_high[15]=int.from_bytes(dirty15,"little")
                    flags=dict(cpu.flags);registers=dict(cpu.regs);select(cpu,backend)
                    try:
                        cpu.run(1000)
                        self.assertEqual(cpu.memory.read(OUTPUT,len(want)),want,(width,op,backend,start))
                        self.assertEqual(vector(cpu,9)[16:],dirty9)
                        self.assertEqual(vector(cpu,15)[16:],dirty15)
                        self.assertEqual(cpu.flags,flags);self.assertEqual(cpu.regs,registers)
                        if backend=="native":self.assertEqual(cpu.native_runner.fallbacks,0)
                        if backend=="jit":self.assertEqual(cpu.jit_runner.fallbacks,0)
                    finally:close(cpu)

    def test_aliases_nan_policy_and_no_jit_redecode(self):
        for width,op in FORMS:
            n=width//8;inf=0x7f800000 if width==32 else 0x7ff0000000000000
            quiet=1<<(22 if width==32 else 51);sign=1<<(width-1)
            values=(inf|quiet|123,inf|321,sign|inf|quiet|14,0,sign,inf,sign|inf)
            def arithmetic(w,operation,x,y):
                a,b=(int.from_bytes(v,"little") for v in (x,y))
                for raw in (a,b):
                    if raw&inf==inf and raw&(quiet*2-1):
                        return (raw|quiet).to_bytes(n,"little")
                if a&inf==inf and b&inf==inf:
                    effective_b=b^(sign if operation==0x5C else 0)
                    if (a^effective_b)&sign:return (sign|inf|quiet).to_bytes(n,"little")
                return scalar_oracle(w,operation,x,y)
            for shift in range(len(values)):
                a,b=(b"".join(values[(shift+i*step)%len(values)].to_bytes(n,"little")
                              for i in range(32//n)) for step in (1,2))
                for dest,src in ((9,15),(15,15),(3,4)):
                    for backend in backends():
                        cpu=cpu_for(insn(width,op,dest=dest,src=src)+b"\xf4")
                        set_vector(cpu,dest,a)
                        if dest!=src:set_vector(cpu,src,b)
                        before={i:vector(cpu,i) for i in range(16)}
                        flags=dict(cpu.flags);select(cpu,backend)
                        try:
                            if backend=="jit":
                                with patch.object(cpu,"_step_impl",side_effect=AssertionError("redecoded")):
                                    cpu.run(10)
                            else:cpu.run(10)
                            before[dest]=oracle(width,op,a,a if src==dest else b,arithmetic)
                            self.assertEqual({i:vector(cpu,i) for i in range(16)},before)
                            self.assertEqual(cpu.flags,flags)
                        finally:close(cpu)

    def test_exact_aligned_rip_sib_and_legacy_fs(self):
        for width,op in FORMS:
            a,b=vex.cases(width)[45]
            head=insn(width,op,True)[:-5]
            address=DATA+32
            rip=head+b"\x0d"+struct.pack("<i",address-(CODE+len(head)+5))
            sib=head+b"\x4c\x88\x10"
            for code in (rip,sib,b"\x64"+insn(width,op,True)):
                for backend in backends():
                    cpu=cpu_for(code+b"\xf4",b"",1);cpu.memory.unmap(DATA,1)
                    cpu.memory.map(address,16,"r",b[:16])
                    cpu.regs["rax"]=DATA;cpu.regs["rcx"]=4;cpu.fs_base=32
                    set_vector(cpu,9,a);flags=dict(cpu.flags);select(cpu,backend)
                    try:
                        cpu.run(10)
                        self.assertEqual(vector(cpu,9),oracle(width,op,a,b))
                        self.assertEqual(cpu.flags,flags)
                    finally:close(cpu)

    def test_failed_span_alignment_and_wrong_prefixes(self):
        for width,op in FORMS:
            a,b=vex.cases(width)[45]
            for mode in ("short","split","permission","unaligned","missing"):
                for backend in backends():
                    cpu=cpu_for(insn(width,op,True)+b"\xf4")
                    address=0x900000+(1 if mode=="unaligned" else 0)
                    cpu.regs["rax"]=address
                    if mode=="split":
                        cpu.memory.map(address,8,"r",b[:8]);cpu.memory.map(address+8,8,"r",b[8:16])
                    elif mode!="missing":
                        size=15 if mode=="short" else 16
                        cpu.memory.map(address,size,"wx" if mode=="permission" else "r",b[:size])
                    set_vector(cpu,9,a);flags=dict(cpu.flags);select(cpu,backend)
                    try:
                        with self.assertRaises(MemoryFault):cpu.run(10)
                        self.assertEqual(vector(cpu,9),a);self.assertEqual(cpu.flags,flags)
                    finally:close(cpu)
            raw=insn(width,op)
            for code in (raw[1:],b"\xf3"+raw[1:],b"\xf0"+raw,
                         (b"\x66" if width==32 else b"\xf2")+raw,
                         raw[:1]+(b"\x66" if width==32 else b"\xf2")+raw[1:]):
                for backend in backends():
                    cpu=cpu_for(code+b"\xf4");set_vector(cpu,9,a);flags=dict(cpu.flags)
                    select(cpu,backend)
                    try:
                        with self.assertRaises(UnsupportedInstruction):cpu.run(10)
                        self.assertEqual(vector(cpu,9),a);self.assertEqual(cpu.flags,flags)
                    finally:close(cpu)

    def test_pure_native_checked_span(self):
        if load_library() is None:self.skipTest("native core unavailable")
        for width,op in FORMS:
            a,b=vex.cases(width)[45]
            for mode in ("exact","split","short","writeonly","unaligned"):
                code=insn(width,op,True,base=8)+b"\xf4"
                core=NativeCore(load_library())
                try:
                    self.assertTrue(core.map_span(CODE,CODE+len(code),bytearray(code),"rx"))
                    src=0x900000+(1 if mode=="unaligned" else 0)
                    if mode=="split":
                        self.assertTrue(core.map_span(src,src+8,bytearray(b[:8]),"r"))
                        self.assertTrue(core.map_span(src+8,src+16,bytearray(b[8:16]),"r"))
                    else:
                        size=15 if mode=="short" else 16
                        self.assertTrue(core.map_span(src,src+size,bytearray(b[:size]),"w" if mode=="writeonly" else "r"))
                    core.set_rip(CODE);core.set_reg(8,src)
                    core.set_xmm(9,*struct.unpack("<2Q",a[:16]));core.set_ymm(9,*struct.unpack("<2Q",a[16:]))
                    core.run(10);got=struct.pack("<4Q",*core.get_xmm(9),*core.get_ymm(9))
                    if mode=="exact":
                        self.assertEqual(core.fault(),FAULT_NONE);self.assertEqual(got,oracle(width,op,a,b))
                    else:
                        self.assertNotEqual(core.fault(),FAULT_NONE);self.assertEqual(got,a)
                finally:core.close()

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 oracle unavailable")
    def test_hardware_exact_register_memory_bytes(self):
        assembly=[".text",".globl products","products:","mov %rdi,%rax","mov %rsi,%rdx"]
        data=bytearray();expected=bytearray()
        for width,op in FORMS:
            code,payload,result=program(width,op,vex.cases(width),len(data),len(expected))
            data+=payload;expected+=result
            for off in range(0,len(code),24):
                assembly.append(".byte "+",".join(str(x) for x in code[off:off+24]))
        assembly.extend(("ret",'.section .note.GNU-stack,"",@progbits'))
        host.HorizontalArithmeticTests.host_oracle(self,assembly,data,expected,"sse3")
