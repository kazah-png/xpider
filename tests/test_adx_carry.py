"""Public ADX scalar instructions with independent carry flags."""
import ctypes
import platform
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.test_sse_compare import CODE, DATA, OUTPUT, cpu_for, select
from tests.test_sse41_extrema import backends
from tests.test_vex_permute import close
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault

BITS=(1,4,64,128,1024,2048)
FLAG_MASK=sum(BITS)
FORMS=tuple((prefix,width) for prefix in (0x66,0xf3) for width in (32,64))


def opcode(form,modrm=0xc1,rex=None):
    prefix,width=form
    rex=(0x48 if width==64 else 0) if rex is None else rex
    return bytes((prefix,))+ (bytes((rex,)) if rex else b"")+bytes((0x0f,0x38,0xf6,modrm))


def reference(form,a,b,flags):
    prefix,width=form
    bit=1 if prefix==0x66 else 2048
    mask=(1<<width)-1
    carry,result=divmod((a&mask)+(b&mask)+bool(flags&bit),1<<width)
    return result,(flags&~bit)|(bit if carry else 0)


def cases(width):
    edge=(0,1,(1<<width)-1,(1<<width)-2,1<<(width-1),(1<<(width-1))-1)
    rng=random.Random(0xad830)
    # Every pair of boundaries against the four independent carry inputs,
    # with all modeled flag combinations and distinct high dwords.
    data=[(a|((rng.getrandbits(32)<<32) if width==32 else 0),
           b|((rng.getrandbits(32)<<32) if width==32 else 0),
           sum(bit for i,bit in enumerate(BITS) if flags&1<<i))
          for a in edge for b in edge for flags in range(64)]
    data.extend((rng.getrandbits(64),rng.getrandbits(64),
                 sum(bit for bit in BITS if rng.randrange(2))) for _ in range(256))
    return data


def program(form,mem,values):
    code=bytearray();data=bytearray()
    for i,(a,b,flags) in enumerate(values):
        data+=struct.pack("<2Q",a,b)
        code+=bytes.fromhex("48 8b 87")+struct.pack("<i",16*i)
        code+=bytes.fromhex("48 8b 8f")+struct.pack("<i",16*i+8)
        code+=bytes.fromhex("48 8d b7")+struct.pack("<i",16*i+8)
        code+=b"\x68"+struct.pack("<I",flags|2)+b"\x9d"
        code+=opcode(form,0x06 if mem else 0xc1)
        code+=bytes.fromhex("9c 5b 48 89 82")+struct.pack("<i",16*i)
        code+=bytes.fromhex("48 89 9a")+struct.pack("<i",16*i+8)
    return bytes(code)+b"\xf4",bytes(data)


def set_flags(cpu,flags):
    for key,bit in zip(("cf","pf","zf","sf","of"),(1,4,64,128,2048)):
        cpu.flags[key]=bool(flags&bit)
    cpu.df=bool(flags&1024)


def get_flags(cpu):
    return sum(bit for key,bit in zip(("cf","pf","zf","sf","of"),(1,4,64,128,2048))
               if cpu.flags[key])|(1024 if cpu.df else 0)


class ADXTests(unittest.TestCase):
    def test_seeded_four_engine_flag_and_value_matrices(self):
        for backend in backends():
            for form in FORMS:
                data=cases(form[1])
                for mem in (False,True):
                    for i in range(0,len(data),32):
                        batch=data[i:i+32];code,raw=program(form,mem,batch)
                        cpu=cpu_for(code,raw)
                        cpu.regs["rdi"]=DATA;cpu.regs["rsp"]=0x30400
                        cpu.memory.map(0x30000,0x1000,"rw")
                        select(cpu,backend)
                        try:
                            cpu.run(1000)
                            actual=list(struct.iter_unpack("<QQ",cpu.memory.read(OUTPUT,len(raw))))
                            self.assertEqual(tuple((v,flags&FLAG_MASK) for v,flags in actual),
                                             tuple(reference(form,*case) for case in batch),
                                             (backend,form,mem,i))
                            self.assertEqual(cpu.memory.read(DATA,len(raw)),raw)
                        finally:close(cpu)

    def test_direct_jit_native_alias_and_rex_high_registers(self):
        for backend in backends():
            for form in FORMS:
                for same in (False,True):
                    rex=0x45|(8 if form[1]==64 else 0)
                    code=opcode(form,0xcf if not same else 0xc9,rex)+b"\xf4"
                    cpu=cpu_for(code);cpu.regs["r9"]=0xdeadbeef7fffffff
                    cpu.regs["r15"]=0xffffffff80000001
                    flags=0x8c5;set_flags(cpu,flags)
                    wanted,new=reference(form,cpu.regs["r9"],
                                         cpu.regs["r9" if same else "r15"],flags)
                    select(cpu,backend)
                    try:
                        if backend=="jit":
                            with patch.object(cpu,"_adx",side_effect=AssertionError("redecoded ADX")):
                                cpu.run(10)
                            self.assertEqual(cpu.jit_runner.fallbacks,0)
                        else:
                            cpu.run(10)
                            if backend=="native":self.assertEqual(cpu.native_runner.fallbacks,0)
                        self.assertEqual(cpu.regs["r9"],wanted)
                        self.assertEqual(cpu.regs["r15"],0xffffffff80000001)
                        self.assertEqual(get_flags(cpu),new)
                    finally:close(cpu)

    def test_interleaved_carry_chains_not_signed_overflow(self):
        rng=random.Random(0xa6c0)
        for width in (32,64):
            mask=(1<<width)-1
            for backend in backends():
                for initial in (0,1,2048,2049):
                    a=b=mask;flags=initial|4|64|128|1024
                    code=bytearray();data=bytearray()
                    for i in range(24):
                        form=FORMS[(i%2)*2+(width==64)]
                        source=rng.getrandbits(width)
                        data+=struct.pack("<Q",source)
                        # RAX and RCX are independent unsigned accumulators.
                        code+=opcode(form,0x05 if i%2==0 else 0x0d)
                        code+=struct.pack("<i",DATA+8*i-CODE-len(code)-4)
                        if i%2==0:a,flags=reference(form,a,source,flags)
                        else:b,flags=reference(form,b,source,flags)
                    cpu=cpu_for(bytes(code)+b"\xf4",bytes(data))
                    cpu.regs["rax"]=cpu.regs["rcx"]=mask
                    set_flags(cpu,initial|4|64|128|1024);select(cpu,backend)
                    try:
                        cpu.run(100)
                        self.assertEqual((cpu.regs["rax"],cpu.regs["rcx"]),(a,b))
                        self.assertEqual(get_flags(cpu),flags)
                    finally:close(cpu)

    def test_exact_unaligned_rip_sib_and_fault_retirement(self):
        a,b=0xdeadbeefffffffff,0xfedcba9876543210
        for form in FORMS:
            n=form[1]//8
            address=DATA+17
            rip=opcode(form,0x05)
            rip+=struct.pack("<i",address-CODE-len(rip)-4)
            sib=opcode(form,0x44)+b"\x8e\x05" # [rsi+rcx*4+5]
            for backend in backends():
                for code in (rip,sib):
                    for mode in ("exact","short","split","permission"):
                        cpu=cpu_for(code+b"\xf4",b"",1);cpu.memory.unmap(DATA,1)
                        data=b.to_bytes(8,"little")[:n]
                        if mode=="split":
                            cpu.memory.map(address,n//2,"r",data[:n//2])
                            cpu.memory.map(address+n//2,n//2,"r",data[n//2:])
                        else:
                            length=n-int(mode=="short")
                            cpu.memory.map(address,length,"x" if mode=="permission" else "r",data[:length])
                        cpu.regs["rax"]=a;cpu.regs["rsi"]=DATA;cpu.regs["rcx"]=3
                        flags=FLAG_MASK;set_flags(cpu,flags);select(cpu,backend)
                        try:
                            if mode=="exact":
                                cpu.run(10)
                                self.assertEqual((cpu.regs["rax"],get_flags(cpu)),reference(form,a,b,flags))
                            else:
                                with self.assertRaises(MemoryFault):cpu.run(10)
                                self.assertEqual((cpu.regs["rax"],get_flags(cpu)),(a,flags))
                        finally:close(cpu)

    def test_reserved_mandatory_prefixes_and_lock(self):
        for backend in backends():
            for prefix in (b"",b"\xf2",b"\x66\xf3",b"\xf3\x66",b"\xf0\x66",b"\xf0\xf3"):
                code=prefix+b"\x0f\x38\xf6\xc1"
                cpu=cpu_for(code);cpu.regs["rax"]=0xdeadbeef;cpu.regs["rcx"]=1
                flags=FLAG_MASK;set_flags(cpu,flags);select(cpu,backend)
                try:
                    with self.assertRaises(UnsupportedInstruction):cpu.run(10)
                    self.assertEqual(cpu.regs["rax"],0xdeadbeef)
                    self.assertEqual(get_flags(cpu),flags)
                finally:close(cpu)

    def test_real_adx_hardware_register_and_memory_bytes(self):
        if not (sys.platform.startswith("linux") and platform.machine().lower() in ("x86_64","amd64")
                and shutil.which("gcc") and " adx " in Path("/proc/cpuinfo").read_text()):
            return
        routes=[(form,mem) for form in FORMS for mem in (False,True)]
        source=["#include <stdint.h>"]
        for i,(form,mem) in enumerate(routes):
            body=",".join(str(x) for x in opcode(form,0x06 if mem else 0xc1))
            source.append(f'uint64_t f{i}(uint64_t a,uint64_t b,uint64_t flags,uint64_t*out) {{'
                          'uint64_t observed;'
                          f'__asm__ volatile("pushfq; popq %%r8; andq $-{FLAG_MASK+1}, %%r8; '
                          f'orq %[flags], %%r8; pushq %%r8; popfq; .byte {body}; '
                          'pushfq; popq %[observed]; cld" : "+a"(a), [observed]"=&r"(observed) : '
                          +('"S"(&b)' if mem else '"c"(b)')+', [flags]"r"(flags) : "r8","cc","memory");'
                          '*out=observed;return a;}')
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/"oracle.c";lib=Path(tmp)/"oracle.so";src.write_text("\n".join(source))
            subprocess.run(["gcc","-O2","-mno-red-zone","-shared","-fPIC",str(src),"-o",str(lib)],check=True)
            oracle=ctypes.CDLL(str(lib))
            for i,(form,mem) in enumerate(routes):
                fn=getattr(oracle,f"f{i}")
                fn.argtypes=[ctypes.c_uint64,ctypes.c_uint64,ctypes.c_uint64,ctypes.POINTER(ctypes.c_uint64)]
                fn.restype=ctypes.c_uint64
                for a,b,flags in cases(form[1]):
                    out=ctypes.c_uint64()
                    value=fn(a,b,flags,ctypes.byref(out))
                    self.assertEqual((value,out.value&FLAG_MASK),reference(form,a,b,flags),(form,mem,a,b,flags))
