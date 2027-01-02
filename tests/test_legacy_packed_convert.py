"""Direct legacy packed signed-dword conversion with exact authored sources."""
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

FORMS = ((0x66,0x5b,32,False), (0xf3,0x5b,32,True),
         (0xf3,0xe6,0,False), (0xf2,0xe6,64,False), (0x66,0xe6,64,True))


def insn(form, mem=False, offset=0, dest=9, src=15):
    prefix, op, _, _ = form
    rex = 0x40 | (4 if dest>=8 else 0) | (1 if src>=8 and not mem else 0)
    head = bytes((prefix,rex,0x0f,op))
    return head+(bytes((0x80|((dest&7)<<3),))+struct.pack("<i",offset) if mem
                 else bytes((0xc0|((dest&7)<<3)|(src&7),)))


def expected(form, source):
    _,_,width,truncate = form
    if not width:
        return struct.pack("<2d",*struct.unpack("<2i",source[:8]))
    values=struct.unpack("<4f" if width==32 else "<2d",source[:16])
    result=[]
    for value in values:
        if math.isfinite(value):
            integer=math.trunc(value) if truncate else round(value)
            if -(1<<31)<=integer<(1<<31):
                result.append(integer & 0xffffffff);continue
        result.append(0x80000000)
    return struct.pack("<4I",*(result+[0]*(4-len(result))))


def cases(form):
    _,_,width,_=form
    rng=random.Random(0x435654+width)
    if not width:
        signed=[-2**31,-2**31+1,-16777217,-1,0,1,16777217,2**31-1]
        cases=[struct.pack("<2i",a,b)+rng.randbytes(24) for a in signed for b in signed]
    else:
        bits=(32 if width==32 else 64)
        fmt="<f" if width==32 else "<d"
        integ="<I" if width==32 else "<Q"
        boundary=(-2147483649.,-2147483648.5,-2147483648.,-2147483647.5,
                  -3.5,-2.5,-1.5,-0.5,-0.,0.,0.5,1.5,2.5,3.5,
                  2147483646.5,2147483647.,2147483647.5,2147483648.)
        words=[]
        for value in boundary:
            code,=struct.unpack(integ,struct.pack(fmt,value))
            words.extend((max(0,code-1),code,min((1<<bits)-1,code+1)))
        sign=1<<(bits-1);inf=0x7f800000 if bits==32 else 0x7ff0000000000000
        words.extend((0,1,sign,sign|1,inf,sign|inf,inf|1,sign|inf|123,
                      inf|(1<<(22 if bits==32 else 51))))
        lanes=128//bits
        cases=[b"".join(struct.pack(integ,words[(i+j*17)%len(words)])
                        for j in range(lanes))+rng.randbytes(16) for i in range(len(words))]
    cases.extend(rng.randbytes(32) for i in range(256-len(cases)))
    return cases


def program(form,batch,base=0,out_base=0):
    data=bytearray();code=bytearray();want=bytearray()
    for src in batch:
        a=base+len(data);data+=src
        for mem in (False,True):
            code+=bytes.fromhex("c57c1088")+struct.pack("<i",a)  # ymm9
            code+=bytes.fromhex("c57c10b8")+struct.pack("<i",a)  # ymm15
            code+=insn(form,mem,a)
            code+=bytes.fromhex("c57c118a")+struct.pack("<i",out_base+len(want))
            want+=expected(form,src)+src[16:]
    return bytes(code),bytes(data),bytes(want)


class LegacyPackedConvertTests(unittest.TestCase):
    def test_seeded_directed_register_memory_all_engines(self):
        for backend in backends():
            for form in FORMS:
                batch=cases(form)
                for start in range(0,len(batch),32):
                    code,data,want=program(form,batch[start:start+32])
                    cpu=cpu_for(code+b"\xf4",data)
                    flags=dict(cpu.flags);select(cpu,backend)
                    try:
                        cpu.run(1000)
                        self.assertEqual(cpu.memory.read(OUTPUT,len(want)),want,(backend,form,start))
                        self.assertEqual(vector(cpu,15),data[-32:])
                        self.assertEqual(cpu.flags,flags)
                        if backend=="native":self.assertEqual(cpu.native_runner.fallbacks,0)
                        if backend=="jit":self.assertEqual(cpu.jit_runner.fallbacks,0)
                    finally:close(cpu)

    def test_alias_upper_lanes_non_destination_and_live_flags(self):
        for form in FORMS:
            a,b=cases(form)[19:21]
            for dest,src in ((9,15),(9,9),(3,12),(15,15)):
                for backend in backends():
                    cpu=cpu_for(insn(form,dest=dest,src=src)+b"\xf4")
                    set_vector(cpu,dest,a)
                    if src!=dest:set_vector(cpu,src,b)
                    before={i:vector(cpu,i) for i in range(16)}
                    flags=dict(cpu.flags);select(cpu,backend)
                    try:
                        if backend=="jit":
                            with patch.object(cpu,"_step_impl",side_effect=AssertionError("redecoded")):
                                cpu.run(10)
                        else:cpu.run(10)
                        before[dest]=expected(form,a if src==dest else b)+a[16:]
                        self.assertEqual({i:vector(cpu,i) for i in range(16)},before)
                        self.assertEqual(cpu.flags,flags)
                    finally:close(cpu)

    def test_exact_unaligned_rip_sib_and_faults_leave_destination(self):
        for form in FORMS:
            span=8 if not form[2] else 16
            src=cases(form)[27];old=bytes(range(32));address=DATA+17
            prefix=insn(form,True)[:-5]
            rip=prefix+b"\x0d"+struct.pack("<i",address-(CODE+len(prefix)+5))
            sib=prefix+b"\x4c\x88\x05"
            for backend in backends():
                for code in (rip,sib):
                    for mode in ("exact","short","split","permission"):
                        cpu=cpu_for(code+b"\xf4",b"",1);cpu.memory.unmap(DATA,1)
                        if mode=="split":
                            cpu.memory.map(address,span//2,"r",src[:span//2])
                            cpu.memory.map(address+span//2,span//2,"r",src[span//2:span])
                        else:
                            length=span-1 if mode=="short" else span
                            cpu.memory.map(address,length,"x" if mode=="permission" else "r",src[:length])
                        cpu.regs["rcx"]=3;set_vector(cpu,9,old);select(cpu,backend)
                        flags=dict(cpu.flags)
                        try:
                            if mode=="exact":
                                cpu.run(10)
                                self.assertEqual(vector(cpu,9),expected(form,src)+old[16:])
                            else:
                                with self.assertRaises(MemoryFault):cpu.run(10)
                                self.assertEqual(vector(cpu,9),old)
                            self.assertEqual(cpu.flags,flags)
                        finally:close(cpu)

    def test_reserved_and_conflicting_prefixes(self):
        raws=[b"\xf0"+insn(form) for form in FORMS]
        raws.extend(bytes((a,b,0x45,0x0f,op,0xcf)) for a,b in ((0x66,0xf2),(0xf3,0x66))
                    for op in (0x5b,0xe6))
        raws.extend((bytes.fromhex("f2450f5bcf"),bytes.fromhex("450fe6cf")))
        for backend in backends():
            for raw in raws:
                cpu=cpu_for(raw+b"\xf4")
                old=bytes(range(32));set_vector(cpu,9,old);set_vector(cpu,15,old[::-1])
                flags=dict(cpu.flags);select(cpu,backend)
                try:
                    with self.assertRaises(UnsupportedInstruction):cpu.run(10)
                    self.assertEqual(vector(cpu,9),old)
                    self.assertEqual(cpu.flags,flags)
                finally:close(cpu)

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 oracle unavailable")
    def test_hardware_executes_exact_authored_bytes(self):
        asm=[".text",".globl products","products:","mov %rdi,%rax","mov %rsi,%rdx"]
        data=bytearray();want=bytearray()
        for form in FORMS:
            code,payload,result=program(form,cases(form),len(data),len(want))
            data+=payload;want+=result
            for off in range(0,len(code),24):
                asm.append(".byte "+",".join(str(x) for x in code[off:off+24]))
        asm.extend(("vzeroupper","ret",'.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,want,"avx")
