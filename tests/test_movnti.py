"""Portable scalar MOVNTI stores and exact guest memory effects."""
import platform
import random
import shutil
import struct
import sys
import unittest
from unittest.mock import patch

from tests.test_sse_compare import CODE, DATA, OUTPUT, cpu_for, select
from tests.test_sse41_extrema import backends
from tests.test_vex_permute import close
from tests import test_ssse3_horizontal as host
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault
from xpider_emu.native import NativeCore, load_library, FAULT_NONE


def insn(width,reg=9,base=8,displacement=0):
    # Ordinary [base+disp32], extended REX.R/B independently, W for m64.
    rex=0x40+(8 if width==8 else 0)+(4 if reg>=8 else 0)+(1 if base>=8 else 0)
    assert base%8!=4
    return bytes((rex,0x0f,0xc3,0x80|((reg&7)<<3)|(base&7)))+struct.pack("<i",displacement)


class MovntiTests(unittest.TestCase):
    def test_seeded_direct_register_memory_stores_four_engines(self):
        rng=random.Random(65200)
        data=[0,1,2**64-1,2**63,0x1122334455667788]+[rng.getrandbits(64) for _ in range(255)]
        for backend in backends():
            for width in (4,8):
                for start in range(0,len(data),32):
                    values=data[start:start+32]
                    # Fewer than one page: load R9 from read-only source
                    # and store at independent unaligned byte offsets.
                    code=bytearray();want=bytearray(b"!"*(16*len(values)+1))
                    for i,value in enumerate(values):
                        code+=bytes.fromhex("4c 8b 88")+struct.pack("<i",8*i)
                        off=16*i+1
                        code+=insn(width,displacement=off)
                        want[off:off+width]=(value&((1<<(8*width))-1)).to_bytes(width,"little")
                    cpu=cpu_for(bytes(code)+b"\xf4",struct.pack("<"+"Q"*len(values),*values))
                    cpu.regs["r8"]=OUTPUT
                    cpu.memory.write(OUTPUT,b"!"*len(want))
                    flags=dict(cpu.flags);vectors=dict(cpu.xmm);upper=dict(cpu.ymm_high);select(cpu,backend)
                    try:
                        cpu.run(1000)
                        self.assertEqual(cpu.memory.read(OUTPUT,len(want)),want)
                        self.assertEqual(cpu.regs["r9"],values[-1])
                        self.assertEqual(cpu.memory.read(DATA,len(values)*8),struct.pack("<"+"Q"*len(values),*values))
                        self.assertEqual(cpu.flags,flags);self.assertEqual(cpu.xmm,vectors);self.assertEqual(cpu.ymm_high,upper)
                        if backend=="jit":self.assertEqual(cpu.jit_runner.fallbacks,0)
                        if backend=="native":self.assertEqual(cpu.native_runner.fallbacks,0)
                    finally:close(cpu)

    def test_rip_sib_alias_and_fs_gs_ordinary_addressing(self):
        for width in (4,8):
            rex=0x4c if width==8 else 0x44
            head=bytes((rex,0x0f,0xc3))
            rip=head+b"\x0d"+struct.pack("<i",OUTPUT-(CODE+8))
            sib=bytes((rex|1,0x0f,0xc3,0x4c,0x88,0x10)) # [r8+rcx*4+16]
            for backend in backends():
                for raw,address,segment in ((rip,OUTPUT,None),(sib,OUTPUT+32,None),
                                           (b"\x64"+insn(width),OUTPUT+16,"fs"),
                                           (b"\x65"+insn(width),OUTPUT+32,"gs"),
                                           (insn(width,reg=8,base=8),OUTPUT,None)):
                    cpu=cpu_for(raw+b"\xf4")
                    cpu.regs["r8"]=OUTPUT;cpu.regs["r9"]=0x8877665544332211
                    cpu.regs["rcx"]=4;cpu.fs_base=16;cpu.gs_base=32
                    cpu.memory.write(OUTPUT,b"!"*64)
                    flags=dict(cpu.flags);regs=dict(cpu.regs);select(cpu,backend)
                    try:
                        if backend=="jit" and segment is None:
                            with patch.object(cpu,"_step_impl",side_effect=AssertionError("redecoded")):
                                cpu.run(10)
                        else:cpu.run(10)
                        v=regs["r8"] if raw==insn(width,reg=8,base=8) else regs["r9"]
                        off=address-OUTPUT
                        self.assertEqual(cpu.memory.read(OUTPUT,64),
                            b"!"*off+(v&((1<<(8*width))-1)).to_bytes(width,"little")+b"!"*(64-off-width))
                        self.assertEqual(cpu.regs,regs);self.assertEqual(cpu.flags,flags)
                    finally:close(cpu)

    def test_invalid_span_and_reserved_encodings_no_partial_store(self):
        for width in (4,8):
            valid=insn(width)
            for backend in backends():
                for mode in ("short","split","readonly","missing"):
                    cpu=cpu_for(valid+b"\xf4")
                    dst=0x900001;cpu.regs["r8"]=dst;cpu.regs["r9"]=0x1122334455667788
                    if mode=="split":
                        cpu.memory.map(dst,width//2,"rw",b"!"*(width//2))
                        cpu.memory.map(dst+width//2,width//2,"rw",b"!"*(width//2))
                    elif mode!="missing":
                        n=width-1 if mode=="short" else width
                        cpu.memory.map(dst,n,"r" if mode=="readonly" else "rw",b"!"*n)
                    flags=dict(cpu.flags);regs=dict(cpu.regs);select(cpu,backend)
                    try:
                        with self.assertRaises(MemoryFault):cpu.run(10)
                        if mode=="split":
                            self.assertEqual(cpu.memory.read(dst,width//2),b"!"*(width//2))
                            self.assertEqual(cpu.memory.read(dst+width//2,width//2),b"!"*(width//2))
                        elif mode!="missing":self.assertEqual(cpu.memory.read(dst,n),b"!"*n)
                        self.assertEqual(cpu.regs,regs);self.assertEqual(cpu.flags,flags)
                    finally:close(cpu)
                register=valid[:3]+b"\xc8"
                for raw in (register,b"\xf0"+valid,b"\x66"+valid,b"\xf2"+valid,
                            b"\xf3"+valid,b"\x66\xf2"+valid):
                    cpu=cpu_for(raw+b"\xf4");cpu.regs["r8"]=OUTPUT;cpu.regs["r9"]=0x1122334455667788
                    cpu.memory.write(OUTPUT,b"!"*16)
                    flags=dict(cpu.flags);regs=dict(cpu.regs);select(cpu,backend)
                    try:
                        with self.assertRaises(UnsupportedInstruction):cpu.run(10)
                        self.assertEqual(cpu.memory.read(OUTPUT,16),b"!"*16)
                        self.assertEqual(cpu.regs,regs);self.assertEqual(cpu.flags,flags)
                    finally:close(cpu)

    def test_direct_native_writeonly_and_near_top_address(self):
        if load_library() is None:self.skipTest("native core unavailable")
        for width in (4,8):
            for mode in ("writeonly","short","split","readonly"):
                core=NativeCore(load_library());code=insn(width)+b"\xf4"
                dst=(1<<64)-width-16 if mode=="writeonly" else 0x900001
                n=width-1 if mode=="short" else width//2 if mode=="split" else width
                first=bytearray(b"!"*n);second=bytearray(b"!"*(width//2))
                try:
                    self.assertTrue(core.map_span(CODE,CODE+len(code),bytearray(code),"rx"))
                    self.assertTrue(core.map_span(dst,dst+n,first,"w" if mode=="writeonly" else "r" if mode=="readonly" else "rw"))
                    if mode=="split":self.assertTrue(core.map_span(dst+n,dst+width,second,"rw"))
                    core.set_rip(CODE);core.set_reg(8,dst);core.set_reg(9,0x1122334455667788)
                    core.run(10)
                    if mode=="writeonly":
                        self.assertEqual(core.fault(),FAULT_NONE)
                        self.assertEqual(first,(0x1122334455667788&((1<<(8*width))-1)).to_bytes(width,"little"))
                    else:
                        self.assertNotEqual(core.fault(),FAULT_NONE)
                        self.assertEqual(first,b"!"*n)
                        self.assertEqual(second,b"!"*(width//2))
                    self.assertEqual(core.get_reg(8),dst);self.assertEqual(core.get_reg(9),0x1122334455667788)
                finally:core.close()

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 oracle unavailable")
    def test_hardware_exact_scalar_bytes(self):
        rng=random.Random(3860)
        data=bytearray();expected=bytearray()
        assembly=[".text",".globl products","products:"]
        for i in range(256):
            value=rng.getrandbits(64)
            data+=struct.pack("<Q",value)
            expected+=struct.pack("<QI4x",value,value&0xffffffff)
            assembly.extend((f"mov {i*8}(%rdi), %r9",f"movnti %r9, {i*16}(%rsi)",
                             f"movnti %r9d, {i*16+8}(%rsi)"))
        assembly.extend(("sfence","ret",'.section .note.GNU-stack,"",@progbits'))
        host.HorizontalArithmeticTests.host_oracle(self,assembly,data,expected,"sse2")
