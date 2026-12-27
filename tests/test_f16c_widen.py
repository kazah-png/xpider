"""VCVTPH2PS exact binary16 expansion with checked narrow source spans."""
import platform
import random
import shutil
import struct
import sys
import unittest

from tests import test_ssse3_horizontal
from tests.test_sse_compare import CODE, DATA, OUTPUT, HIGH, cpu_for, select
from tests.test_sse41_extrema import backends
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault


def oracle(source):
    raw = int.from_bytes(source, "little")
    if raw & 0x7c00 == 0x7c00 and raw & 0x03ff:
        # Preserve sign and the ten payload bits, then quiet signaling NaNs.
        return struct.pack("<I", ((raw & 0x8000)<<16) | 0x7fc00000 | ((raw&0x3ff)<<13))
    # Python struct's binary16 decoder provides an independent finite-value
    # and signed-infinity/zero conversion, exact at binary32 precision.
    return struct.pack("<f", struct.unpack("<e", source)[0])


def expected(source):
    return b"".join(oracle(source[i:i+2]) for i in range(0,len(source),2))


def vex(bits, map_byte=0x62, flags=0):
    return bytes((0xc4,map_byte,0x79|(4 if bits==256 else 0)|flags,0x13))


def store(bits, offset):
    return (bytes.fromhex("c57c118a" if bits==256 else "440f118a")
            + struct.pack("<i",offset))


def program(bits, groups):
    code=bytearray()
    dest_bytes=bits//8
    for i in range(len(groups)):
        at=i*16
        code+=vex(bits)+b"\x88"+struct.pack("<i",at)  # memory to register 9
        code+=store(bits,i*dest_bytes*2)
        # Full XMM load then register conversion: alternate distinct and
        # destination-aliasing sources, including the high register numbers.
        code+=bytes.fromhex("440f1088" if i%2 else "440f10b8")+struct.pack("<i",at)
        code+=vex(bits,0x42)+bytes((0xc9 if i%2 else 0xcf,))
        code+=store(bits,i*dest_bytes*2+dest_bytes)
    return bytes(code)+b"\xf4"


class HalfToSingleTests(unittest.TestCase):
    def check_all(self, backend, bits):
        width=bits//16
        values=list(range(65536))
        random.Random(0x16c+bits).shuffle(values)
        inputs=struct.pack("<65536H",*values)
        groups=[inputs[i:i+width] for i in range(0,len(inputs),width)]
        for start in range(0,len(groups),64):
            batch=groups[start:start+64]
            payload=b"".join(group+b"\xff"*(16-width) for group in batch)
            wanted=b"".join(expected(group)*2 for group in batch)
            cpu=cpu_for(program(bits,batch),payload)
            flags=dict(cpu.flags)
            select(cpu,backend)
            try:
                steps=len(batch)*5+1
                self.assertEqual(cpu.run(1000),steps)
                self.assertEqual(cpu.memory.read(OUTPUT,len(wanted)),wanted,(backend,bits,start))
                self.assertEqual(cpu.memory.read(DATA,len(payload)),payload)
                self.assertEqual(cpu.flags,flags)
                last=expected(batch[-1])
                self.assertEqual(cpu.xmm["xmm9"],int.from_bytes(last[:16],"little"))
                self.assertEqual(cpu.ymm_high[9],int.from_bytes(last[16:],"little"))
                self.assertEqual(cpu.ymm_high[15],HIGH)
                if backend=="jit":
                    self.assertEqual(cpu.jit_runner.fallbacks,0)
                elif backend=="native":
                    self.assertEqual(cpu.native_runner.fallbacks,0)
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()

    def test_interpreter_every_half_pattern(self):
        for bits in (128,256): self.check_all("interpreter",bits)

    def test_python_jit_every_half_pattern(self):
        for bits in (128,256): self.check_all("jit",bits)

    def test_native_and_block_fallback_every_half_pattern(self):
        for backend in backends():
            if backend in ("native","block"):
                for bits in (128,256): self.check_all(backend,bits)

    def test_exact_unaligned_rip_and_scaled_index_spans(self):
        for bits in (128,256):
            width=bits//16
            source=struct.pack("<8H",0,0x8000,1,0x7c01,0xfc00,0x3c00,0x7fff,0x3555)[:width]
            address=DATA+17
            rip=vex(bits)+b"\x0d"
            rip+=struct.pack("<i",address-(CODE+len(rip)+4))
            sib=vex(bits,0x22)+b"\x4c\x80\x00"
            for instr in (rip,sib):
                for mode in ("exact","short","executeonly","split"):
                    for backend in backends():
                        cpu=cpu_for(instr+b"\xf4",b"",1)
                        cpu.memory.unmap(DATA,1)
                        if mode=="split":
                            cpu.memory.map(address,width//2,"r",source[:width//2])
                            cpu.memory.map(address+width//2,width//2,"r",source[width//2:])
                        else:
                            size=width-1 if mode=="short" else width
                            cpu.memory.map(address,size,"x" if mode=="executeonly" else "r",source[:size])
                        cpu.regs["rax"]=DATA+1
                        cpu.regs["r8"]=4
                        cpu.xmm["xmm9"]=HIGH
                        flags=dict(cpu.flags)
                        select(cpu,backend)
                        try:
                            if mode=="exact":
                                self.assertEqual(cpu.run(10),2)
                                want=expected(source)
                                self.assertEqual(cpu.xmm["xmm9"],int.from_bytes(want[:16],"little"))
                                self.assertEqual(cpu.ymm_high[9],int.from_bytes(want[16:],"little"))
                            else:
                                with self.assertRaises(MemoryFault): cpu.run(10)
                                self.assertEqual(cpu.xmm["xmm9"],HIGH)
                                self.assertEqual(cpu.ymm_high[9],HIGH)
                            self.assertEqual(cpu.flags,flags)
                        finally:
                            if cpu.native_runner is not None: cpu.native_runner.close()

    def test_reserved_vex_w_vvvv_and_prefix_reject_before_data_access(self):
        for bits in (128,256):
            for flags in (0x80,):
                for backend in backends():
                    cpu=cpu_for(vex(bits,flags=flags)+b"\x08\xf4")
                    cpu.regs["rax"]=0xdeadbeef
                    cpu.xmm["xmm9"]=HIGH
                    select(cpu,backend)
                    try:
                        with self.assertRaises(UnsupportedInstruction): cpu.run(10)
                        self.assertEqual(cpu.xmm["xmm9"],HIGH)
                        self.assertEqual(cpu.ymm_high[9],HIGH)
                    finally:
                        if cpu.native_runner is not None: cpu.native_runner.close()
            for third in (0x71,0x78,0x7a,0x7b):
                instr=bytes((0xc4,0x62,third|(4 if bits==256 else 0),0x13,0x08,0xf4))
                for backend in backends():
                    cpu=cpu_for(instr)
                    cpu.regs["rax"]=0xdeadbeef
                    cpu.xmm["xmm9"]=HIGH
                    before=dict(cpu.flags)
                    select(cpu,backend)
                    try:
                        with self.assertRaises(UnsupportedInstruction): cpu.run(10)
                        self.assertEqual(cpu.xmm["xmm9"],HIGH)
                        self.assertEqual(cpu.ymm_high[9],HIGH)
                        self.assertEqual(cpu.flags,before)
                    finally:
                        if cpu.native_runner is not None: cpu.native_runner.close()

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 oracle unavailable")
    def test_host_f16c_every_pattern_both_widths(self):
        data=struct.pack("<65536H",*range(65536))
        want=expected(data)
        for bits in (128,256):
            width=bits//16
            vector="ymm" if bits==256 else "xmm"
            asm=[".text",".globl products","products:",
                 "xor %eax,%eax","xor %ecx,%ecx","1:",
                 f"vcvtph2ps (%rdi,%rax), %{vector}9",
                 f"vmovups %{vector}9, (%rsi,%rcx)",
                 f"add ${width},%rax",f"add ${2*width},%rcx",
                 f"cmp ${len(data)},%rax","jb 1b","vzeroupper","ret",
                 '.section .note.GNU-stack,"",@progbits']
            test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,want,"f16c")
