"""Exact scalar and memory-tuple AVX/AVX2 broadcasts."""
import platform
import random
import shutil
import struct
import sys
import unittest

from tests import test_ssse3_horizontal
from tests.test_sse_compare import CODE, DATA, OUTPUT, cpu_for, select
from tests.test_sse41_extrema import backends
from tests.test_vex_permute import set_vector, vector, close
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault

FORMS=tuple((op,n,size) for op,size in ((0x18,4),(0x78,1),(0x79,2),(0x58,4),(0x59,8))
            for n in (16,32))+((0x19,32,8),(0x1a,32,16),(0x5a,32,16))


def insn(form,mem=False,offset=0,alias=False):
    op,n,_=form
    prefix=bytes((0xc4,0x62 if mem else 0x42,0x79|(4 if n==32 else 0),op))
    return prefix+(b"\x88"+struct.pack("<i",offset) if mem else bytes((0xc9 if alias else 0xcf,)))


def reference(form,raw):
    _,n,size=form
    return raw[:size]*(n//size)+bytes(32-n)


def groups(seeded):
    if seeded:
        rng=random.Random(0x42434153)
        return [(rng.randbytes(32),rng.randbytes(32)) for _ in range(64)]
    return [(bytes((i+j*31)%256 for j in range(32)),bytes((3*i+j*29)%256 for j in range(32)))
            for i in range(256)]


def program(form,batch,base=0,out_base=0):
    data=bytearray();code=bytearray();want=bytearray()
    for before,raw in batch:
        a,b=base+len(data),base+len(data)+32
        data+=before+raw
        for mem in ((True,) if form[-1]==16 else (False,True)):
            output=out_base+len(want)
            code+=bytes.fromhex("c57c1088")+struct.pack("<i",a) # ymm9
            code+=bytes.fromhex("c57c10b8")+struct.pack("<i",b) # ymm15
            code+=insn(form,mem,b)
            code+=bytes.fromhex("c57c118a")+struct.pack("<i",output)
            code+=bytes.fromhex("c57c11ba")+struct.pack("<i",output+32)
            want+=reference(form,raw)+raw
    return bytes(code),bytes(data),bytes(want)


class BroadcastTests(unittest.TestCase):
    def compare(self,seeded):
        batch=groups(seeded)
        for backend in backends():
            for form in FORMS:
                for start in range(0,len(batch),32):
                    code,data,want=program(form,batch[start:start+32])
                    cpu=cpu_for(code+b"\xf4",data)
                    flags=dict(cpu.flags);select(cpu,backend)
                    try:
                        cpu.run(1000)
                        self.assertEqual(cpu.memory.read(OUTPUT,len(want)),want,(backend,form,start))
                        self.assertEqual(cpu.memory.read(DATA,len(data)),data)
                        self.assertEqual(cpu.flags,flags)
                        if backend=="jit":self.assertEqual(cpu.jit_runner.fallbacks,0)
                        if backend=="native":self.assertEqual(cpu.native_runner.fallbacks,0)
                    finally:close(cpu)

    def test_all_low_byte_values_and_dirty_upper_bits(self):
        self.compare(False)

    def test_seeded_raw_values(self):
        self.compare(True)

    def test_register_alias_and_special_fp_bits(self):
        patterns=[bytes(range(32)),bytes([255])*32]
        for word in (0x80000000,0x7f800000,0x7fc12345,0x7f800001,1,0x80000001):
            patterns.append(struct.pack("<I",word)+bytes(range(28)))
        for word in (0x8000000000000000,0x7ff0000000000000,0x7ff8000012345678,
                     0x7ff0000000000001,1,0x8000000000000001):
            patterns.append(struct.pack("<Q",word)+bytes(range(24)))
        for backend in backends():
            for form in FORMS:
                if form[-1]==16:continue
                for raw in patterns:
                    cpu=cpu_for(insn(form,alias=True)+b"\xf4")
                    set_vector(cpu,9,raw);flags=dict(cpu.flags);select(cpu,backend)
                    try:
                        cpu.run(10)
                        self.assertEqual(vector(cpu,9),reference(form,raw),(backend,form))
                        self.assertEqual(cpu.flags,flags)
                    finally:close(cpu)

    def test_exact_rip_relative_and_sib_memory_spans(self):
        raw=bytes(range(16));before=bytes(range(128,160))
        for form in FORMS:
            _,_,size=form;addr=DATA+17
            prefix=insn(form,True)[:4]+b"\x0d"
            rip=prefix+struct.pack("<i",addr-CODE-len(prefix)-4)
            # [rax + rcx*4 + 5], unaligned, exact width.
            sib=insn(form,True)[:4]+b"\x8c\x88"+struct.pack("<i",5)
            for code in (rip,sib):
                for mode in ("exact","short","split","permission"):
                    if mode=="split" and size==1:continue
                    for backend in backends():
                        cpu=cpu_for(code+b"\xf4",b"",1);cpu.memory.unmap(DATA,1)
                        if mode=="split":
                            cpu.memory.map(addr,size//2,"r",raw[:size//2])
                            cpu.memory.map(addr+size//2,size-size//2,"r",raw[size//2:size])
                        elif mode!="short" or size>1:
                            count=size-1 if mode=="short" else size
                            cpu.memory.map(addr,count,"x" if mode=="permission" else "r",raw[:count])
                        cpu.regs["rax"]=DATA;cpu.regs["rcx"]=3
                        set_vector(cpu,9,before);flags=dict(cpu.flags);select(cpu,backend)
                        try:
                            if mode=="exact":
                                cpu.run(10)
                                self.assertEqual(vector(cpu,9),reference(form,raw))
                            else:
                                with self.assertRaises(MemoryFault):cpu.run(10)
                                self.assertEqual(vector(cpu,9),before)
                            self.assertEqual(cpu.flags,flags)
                        finally:close(cpu)

    def test_reserved_w_vvvv_width_and_tuple_register_encodings(self):
        for form in FORMS:
            op,n,size=form;raw=insn(form,True)
            invalid=[raw[:2]+bytes((raw[2]|0x80,))+raw[3:],
                     raw[:2]+bytes((raw[2]^8,))+raw[3:]]
            if op in (0x19,0x1a,0x5a):
                invalid.append(raw[:2]+bytes((raw[2]&~4,))+raw[3:])
            if size==16:invalid.append(insn(form))
            for code in invalid:
                for backend in backends():
                    cpu=cpu_for(code+b"\xf4");old=(vector(cpu,9),vector(cpu,15),dict(cpu.flags))
                    select(cpu,backend)
                    try:
                        with self.assertRaises(UnsupportedInstruction):cpu.run(10)
                        self.assertEqual((vector(cpu,9),vector(cpu,15),cpu.flags),old)
                    finally:close(cpu)

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 oracle unavailable")
    def test_hardware_bytes_all_thirteen_forms(self):
        asm=[".text",".globl products","products:","mov %rdi,%rax","mov %rsi,%rdx"]
        data=bytearray();want=bytearray()
        for form in FORMS:
            code,payload,result=program(form,groups(False)+groups(True),len(data),len(want))
            data+=payload;want+=result
            for off in range(0,len(code),24):
                asm.append(".byte "+",".join(str(x) for x in code[off:off+24]))
        asm.extend(("vzeroupper","ret",'.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,want,"avx2")
