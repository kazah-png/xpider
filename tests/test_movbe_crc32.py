"""Public scalar 0F 38 F0/F1 byte-order and CRC instructions."""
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

MASK32=2**32-1
MASK64=2**64-1
# Prefix, opcode, source bytes. CRC has both 16-bit prefix orders.
MOVBE=tuple((prefix,opcode,size) for prefix,size in ((b"\x66",2),(b"",4),(b"\x48",8))
            for opcode in (0xf0,0xf1))
CRC=((b"\xf2",0xf0,1),(b"\xf2\x48",0xf0,1),(b"\xf2\x66",0xf1,2),
     (b"\x66\xf2",0xf1,2),(b"\xf2",0xf1,4),(b"\xf2\x48",0xf1,8))
FORMS=tuple((form,True) for form in MOVBE)+tuple((form,mem) for form in CRC for mem in (False,True))


def instruction(form,mem=True):
    prefix,op,size=form
    # RAX destination (source for MOVBE store); RCX or [RSI] source.
    return prefix+bytes((0x0f,0x38,op,0x06 if mem else 0xc1))


def crc_reference(seed,raw):
    # Independent MSB-first polynomial division with explicit reflection.
    state=int(f"{seed & MASK32:032b}"[::-1],2)
    for byte in raw:
        for index in range(8):
            feedback=(state>>31)^((byte>>index)&1)
            state=(state<<1)&MASK32
            if feedback:state^=0x1edc6f41
    return int(f"{state:032b}"[::-1],2)


def reference(form,a,b):
    prefix,op,size=form
    mask=(1<<(size*8))-1
    if b"\xf2" in prefix:
        return crc_reference(a,(b&mask).to_bytes(size,"little"))
    if op==0xf0:
        value=int.from_bytes((b&mask).to_bytes(size,"little"),"big")
        return (a&~mask)|value if size==2 else value
    value=int.from_bytes((a&mask).to_bytes(size,"little"),"big")
    return (b&~mask)|value


def cases():
    rng=random.Random(0xc32be)
    directed=[(0xfacebeef00000000|i,0x8765432199fed000|i) for i in range(256)]
    return directed+[(rng.getrandbits(64),rng.getrandbits(64)) for _ in range(64)]


def program(form,mem,values):
    code=bytearray();data=bytearray();out=bytearray()
    store=b"\xf2" not in form[0] and form[1]==0xf1
    for i,(a,b) in enumerate(values):
        data+=struct.pack("<QQ",a,b)
        out+=struct.pack("<Q",b if store else 0)
        code+=bytes.fromhex("48 8b 87")+struct.pack("<i",16*i)
        code+=bytes.fromhex("48 8b 8f")+struct.pack("<i",16*i+8)
        code+=(bytes.fromhex("48 8d b2")+struct.pack("<i",8*i) if store else
               bytes.fromhex("48 8d b7")+struct.pack("<i",16*i+8))
        code+=instruction(form,mem)
        if not store:
            code+=bytes.fromhex("48 89 82")+struct.pack("<i",8*i)
    return bytes(code)+b"\xf4",bytes(data),bytes(out)


class ScalarByteOrderTests(unittest.TestCase):
    def test_seeded_four_engine_results(self):
        for backend in backends():
            for form,mem in FORMS:
                for start in range(0,len(cases()),32):
                    values=cases()[start:start+32]
                    code,data,out=program(form,mem,values)
                    cpu=cpu_for(code,data);cpu.regs["rdi"]=DATA
                    cpu.memory.write(OUTPUT,out)
                    flags=dict(cpu.flags);select(cpu,backend)
                    try:
                        cpu.run(1000)
                        expected=b"".join(struct.pack("<Q",reference(form,a,b)) for a,b in values)
                        self.assertEqual(cpu.memory.read(OUTPUT,len(out)),expected,(backend,form,start))
                        self.assertEqual(cpu.memory.read(DATA,len(data)),data)
                        self.assertEqual(cpu.flags,flags)
                        if backend=="jit":self.assertEqual(cpu.jit_runner.fallbacks,0)
                        if backend=="native":self.assertEqual(cpu.native_runner.fallbacks,0)
                    finally:close(cpu)

    def test_crc_raw_seed_and_standard_external_complement(self):
        # The instruction does not complement between calls; a standard
        # wire CRC starts from all ones and complements only at the end.
        data=b"123456789"
        code=bytes.fromhex("f2 0f 38 f1 06 66 f2 0f 38 f1 46 04 f2 0f 38 f0 46 06 f2 66 0f 38 f1 46 07 f4")
        for backend in backends():
            for seed in (0,0xffffffff,0x12345678):
                cpu=cpu_for(code,data);cpu.regs["rax"]=0xffffffff00000000|seed;cpu.regs["rsi"]=DATA
                flags=dict(cpu.flags);select(cpu,backend)
                try:
                    cpu.run(20)
                    self.assertEqual(cpu.regs["rax"],crc_reference(seed,data))
                    if seed==MASK32:self.assertEqual(cpu.regs["rax"]^MASK32,0xe3069283)
                    self.assertEqual(cpu.flags,flags)
                finally:close(cpu)

    def test_byte_registers_rex_and_aliases(self):
        for backend in backends():
            # AH vs SPL, REX.R/B high registers, and aliased accumulator.
            for code,dest,source,value in (
                    ("f2 0f 38 f0 c4","rax","rax",0x98),
                    ("f2 40 0f 38 f0 c4","rax","rsp",0x76),
                    ("f2 45 0f 38 f0 cf","r9","r15",0x54),
                    ("f2 48 0f 38 f1 c0","rax","rax",None),
                    ("66 f2 45 0f 38 f1 c9","r9","r9",None)):
                cpu=cpu_for(bytes.fromhex(code+" f4"));cpu.regs["rax"]=0x0123456789ab98cd
                cpu.regs["rsp"]=0x12345676;cpu.regs["r9"]=0xaaaa90129384b123
                cpu.regs["r15"]=0xaaaaaa54
                original=dict(cpu.regs)
                if value is None:
                    size=8 if source=="rax" else 2
                    raw=(original[source]&((1<<(8*size))-1)).to_bytes(size,"little")
                else:raw=bytes((value,))
                flags=dict(cpu.flags);select(cpu,backend)
                try:
                    if backend=="jit":
                        with patch.object(cpu,"_crc32",side_effect=AssertionError("redecoded CRC")):
                            cpu.run(10)
                    else:cpu.run(10)
                    self.assertEqual(cpu.regs[dest],crc_reference(original[dest],raw))
                    self.assertEqual({k:v for k,v in cpu.regs.items() if k!=dest},
                                     {k:v for k,v in original.items() if k!=dest})
                    self.assertEqual(cpu.flags,flags)
                finally:close(cpu)

    def test_exact_rip_sib_unaligned_short_split_and_permissions(self):
        a,b=0x123456789abcdef0,0x8877665544332211
        for form in MOVBE+CRC:
            prefix,op,n=form
            store=b"\xf2" not in prefix and op==0xf1
            base=OUTPUT if store else DATA
            address=base+17
            instr=prefix+bytes((0x0f,0x38,op))
            rip=instr+b"\x05"+struct.pack("<i",address-CODE-len(instr)-5)
            sib=instr+b"\x44\x8e\x05"  # [rsi+rcx*4+5]
            for backend in backends():
                for code in (rip,sib):
                    for mode in ("exact","short","split","permission"):
                        cpu=cpu_for(code+b"\xf4",b"",1)
                        cpu.memory.unmap(DATA,1);cpu.memory.unmap(OUTPUT,0x1000)
                        raw=b.to_bytes(8,"little")[:n]
                        perm="rw" if store else "r"
                        if mode=="split" and n==1:continue
                        if mode=="short" and n==1:
                            cpu.memory.map(address+1,1,perm,b"!")
                        elif mode=="split":
                            cpu.memory.map(address,n//2,perm,raw[:n//2])
                            cpu.memory.map(address+n//2,n-n//2,perm,raw[n//2:])
                        else:
                            cpu.memory.map(address,n-(mode=="short"),
                                           ("r" if store else "x") if mode=="permission" else perm,
                                           raw[:n-(mode=="short")])
                        cpu.regs["rax"]=a;cpu.regs["rsi"]=base;cpu.regs["rcx"]=3
                        flags=dict(cpu.flags);select(cpu,backend)
                        try:
                            if mode=="exact":
                                cpu.run(10)
                                expected=reference(form,a,b)
                                if store:self.assertEqual(cpu.memory.read(address,n),expected.to_bytes(8,"little")[:n])
                                else:self.assertEqual(cpu.regs["rax"],expected)
                            else:
                                with self.assertRaises(MemoryFault):cpu.run(10)
                                self.assertEqual(cpu.regs["rax"],a)
                                if store:
                                    if mode=="split":
                                        old=cpu.memory.read(address,n//2)+cpu.memory.read(address+n//2,n-n//2)
                                    else:old=cpu.memory.read(address,n-(mode=="short"))
                                    self.assertEqual(old,raw[:len(old)])
                            self.assertEqual(cpu.flags,flags)
                        finally:close(cpu)

    def test_movbe_register_rejected_and_high_register_word_transfer(self):
        for backend in backends():
            for prefix,op,n in MOVBE:
                cpu=cpu_for(prefix+bytes((0x0f,0x38,op,0xc1)))
                select(cpu,backend)
                try:
                    with self.assertRaises(UnsupportedInstruction):cpu.run(2)
                finally:close(cpu)
            code=bytes.fromhex("66 47 0f 38 f0 4c 88 05 f4") # r9w,[r8+r9*4+5]
            cpu=cpu_for(code,b"\x00"*17+b"\x66\x99")
            cpu.regs["r8"]=DATA;cpu.regs["r9"]=3
            # REX.X extends index RCX to R9. Address uses the old register.
            select(cpu,backend)
            try:
                cpu.run(10);self.assertEqual(cpu.regs["r9"],0x6699)
            finally:close(cpu)

    def test_real_hardware_public_bytes(self):
        if not (sys.platform.startswith("linux") and platform.machine().lower() in ("x86_64","amd64")
                and shutil.which("gcc")):
            return
        flags=Path("/proc/cpuinfo").read_text()
        if " movbe " not in flags or " sse4_2 " not in flags:return
        source=["#include <stdint.h>"]
        for i,(form,mem) in enumerate(FORMS):
            body=",".join(str(x) for x in instruction(form,mem))
            store=b"\xf2" not in form[0] and form[1]==0xf1
            source.append(f'uint64_t f{i}(uint64_t a,uint64_t b) {{'
                          f'__asm__ volatile(".byte {body}" : "+a"(a) : '
                          +('"S"(&b)' if mem else '"c"(b)')+' : "memory");'
                          +('return b;}' if store else 'return a;}'))
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/"oracle.c";lib=Path(tmp)/"oracle.so";src.write_text("\n".join(source))
            subprocess.run(["gcc","-O2","-shared","-fPIC",str(src),"-o",str(lib)],check=True)
            oracle=ctypes.CDLL(str(lib))
            for i,(form,mem) in enumerate(FORMS):
                fn=getattr(oracle,f"f{i}");fn.argtypes=[ctypes.c_uint64,ctypes.c_uint64];fn.restype=ctypes.c_uint64
                for a,b in cases():
                    self.assertEqual(fn(a,b),reference(form,a,b),(form,mem,a,b))
