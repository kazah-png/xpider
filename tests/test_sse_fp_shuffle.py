"""Packed FP shuffles are bit selections, not floating arithmetic."""
import itertools
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_vpalignr import machine, CODE, DATA, OUTPUT, LEFT, RIGHT
from tests.test_vpshuf import available_backends
from xpider_emu import codegen
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault
from xpider_emu.native import load_library

UPPER = 0x13579BDF2468ACE0F0E1D2C3B4A59687
LEGACY_FORMS = tuple(itertools.product((32,64),("register","memory","self")))
VEX_FORMS = tuple(itertools.product((32,64),(128,256),("left","right","memory")))


def expected(bits, width, count, left, right):
    chunk = bits//8
    out = bytearray()
    for start in range(0,width//8,16):
        a,b = left[start:start+16], right[start:start+16]
        if bits == 32:
            indices = [(count//(4**i))%4 for i in range(4)]
        else:
            # One control bit per qword, upper 128-bit lane uses bits 2/3.
            controls = count//(4 if start else 1)
            indices = [controls%2,controls//2%2]
        for i,k in enumerate(indices):
            group = a if i < len(indices)//2 else b
            out += group[k*chunk:(k+1)*chunk]
    return bytes(out)


def legacy_program(bits, form):
    prefix=b"\x66" if bits==64 else b""
    code=bytearray()
    for count in range(256):
        code+=bytes.fromhex("440f1010 440f106820")  # xmm10 left, xmm13 right
        if form=="memory":
            code+=prefix+bytes.fromhex("440fc65020")+bytes((count,))
        else:
            code+=prefix+bytes((0x45,0x0f,0xc6,0xd5 if form=="register" else 0xd2,count))
        code+=bytes.fromhex("440f1192")+struct.pack("<i",count*16)
    return code+b"\xf4"


def vex_program(bits,width,form):
    pp=int(bits==64)
    vex=0xf0|pp|(4 if width==256 else 0)
    code=bytearray()
    for count in range(256):
        code+=bytes.fromhex("c5fc1008 c5fc105020")
        if form=="memory":
            code+=bytes((0xc5,vex,0xc6,0x58,0x20,count))  # ymm3, ymm1, [rax+32]
            register=3
        else:
            register=1 if form=="left" else 2
            code+=bytes((0xc5,vex,0xc6,0xca if form=="left" else 0xd2,count))
        code+=bytes((0xc5,0xfc,0x11,0x82|(register<<3)))+struct.pack("<i",count*32)
    return code+b"\xf4"


class FPShuffleTests(unittest.TestCase):
    def check_legacy(self,backend):
        for bits,form in LEGACY_FORMS:
            cpu=machine(legacy_program(bits,form),backend)
            cpu.ymm_high[10]=UPPER
            cpu.ymm_high[13]=UPPER^0x1234
            flags=dict(cpu.flags)
            try:
                self.assertEqual(cpu.run(1100),1025)
                right=LEFT if form=="self" else RIGHT
                oracle=b"".join(expected(bits,128,n,LEFT,right) for n in range(256))
                self.assertEqual(cpu.memory.read(OUTPUT,4096),oracle,(backend,bits,form))
                self.assertEqual(cpu.ymm_high[10],UPPER)
                self.assertEqual(cpu.ymm_high[13],UPPER^0x1234)
                self.assertEqual(cpu.flags,flags)
                if backend=="jit": self.assertEqual(cpu.jit_runner.fallbacks,0)
                elif backend=="native": self.assertEqual(cpu.native_runner.fallbacks,0)
                elif backend=="block":
                    self.assertEqual(cpu.native_runner.fallbacks,1)
                    self.assertEqual(cpu.native_runner.executed,1024)
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()

    def check_vex(self,backend):
        for bits,width,form in VEX_FORMS:
            cpu=machine(vex_program(bits,width,form),backend)
            flags=dict(cpu.flags)
            try:
                self.assertEqual(cpu.run(1100),1025)
                oracle=b"".join(expected(bits,width,n,LEFT,RIGHT).ljust(32,b"\0")
                                for n in range(256))
                actual=cpu.memory.read(OUTPUT,8192)
                for n in range(256):
                    self.assertEqual(actual[n*32:n*32+32],oracle[n*32:n*32+32],
                                     (backend,bits,width,form,n))
                self.assertEqual(cpu.flags,flags)
                if backend=="jit": self.assertEqual(cpu.jit_runner.fallbacks,0)
                elif backend=="native": self.assertEqual(cpu.native_runner.fallbacks,0)
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()

    def test_interpreter_and_python_jit(self):
        for backend in ("interpreter","jit"):
            self.check_legacy(backend)
            self.check_vex(backend)

    @unittest.skipIf(load_library() is None,"native core not built")
    def test_native(self):
        self.check_legacy("native")
        self.check_vex("native")

    @unittest.skipUnless(codegen.available(),"native block emitter unavailable")
    def test_blocks(self):
        self.check_legacy("block")
        self.check_vex("block")

    def test_rip_relative_and_rex_w(self):
        for backend in available_backends():
            for bits in (32,64):
                prefix=b"\x66" if bits==64 else b""
                instr=prefix+bytes.fromhex("4c0fc615")
                disp=struct.pack("<i",DATA+33-(CODE+len(instr)+5))
                cpu=machine(instr+disp+b"\x1b\xf4",backend)
                cpu.xmm["xmm10"]=int.from_bytes(LEFT[:16],"little")
                cpu.ymm_high[10]=UPPER
                try:
                    cpu.run(10)
                    self.assertEqual(cpu.xmm["xmm10"].to_bytes(16,"little"),
                                     expected(bits,128,0x1b,LEFT,RIGHT))
                    self.assertEqual(cpu.ymm_high[10],UPPER)
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()
                for width in (128,256):
                    instr=bytes((0xc5,0xf0|int(bits==64)|(4 if width==256 else 0),0xc6,0x05))
                    disp=struct.pack("<i",DATA+33-(CODE+len(instr)+5))
                    cpu=machine(instr+disp+b"\x0e\xf4",backend)
                    cpu.xmm["xmm1"]=int.from_bytes(LEFT[:16],"little")
                    cpu.ymm_high[1]=int.from_bytes(LEFT[16:],"little")
                    cpu.ymm_high[0]=UPPER
                    try:
                        cpu.run(10)
                        actual=(cpu.xmm["xmm0"]|(cpu.ymm_high[0]<<128)).to_bytes(32,"little")
                        self.assertEqual(actual,expected(bits,width,0x0e,LEFT,RIGHT).ljust(32,b"\0"))
                    finally:
                        if cpu.native_runner is not None: cpu.native_runner.close()

    def test_short_memory_span_prefixes_and_bit_patterns(self):
        special=struct.pack("<4I",0x7f800001,0xffc00001,0x80000000,1)
        for backend in available_backends():
            for bits in (32,64):
                prefix=b"\x66" if bits==64 else b""
                cpu=machine(prefix+b"\x44\x0f\xc6\x10\xff\xf4",backend)
                cpu.regs["rax"]=DATA+0x1000-15
                cpu.xmm["xmm10"]=int.from_bytes(special,"little")
                cpu.ymm_high[10]=UPPER
                flags=dict(cpu.flags)
                try:
                    with self.assertRaises(MemoryFault): cpu.run(10)
                    self.assertEqual(cpu.xmm["xmm10"].to_bytes(16,"little"),special)
                    self.assertEqual(cpu.ymm_high[10],UPPER)
                    self.assertEqual(cpu.flags,flags)
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()
                # Exactly 16 accessible bytes, with a SIB
                # expression using upper GPRs and REX.W ignored for shuffles.
                cpu=machine(prefix+bytes.fromhex("4f0fc6545ce01b")+b"\xf4",backend)
                cpu.regs["r12"],cpu.regs["r11"]=DATA+0x1000-16,16
                cpu.xmm["xmm10"]=int.from_bytes(special,"little")
                try:
                    cpu.run(10)
                    self.assertEqual(cpu.xmm["xmm10"].to_bytes(16,"little"),
                                     expected(bits,128,0x1b,special,bytes(16)))
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()
                for width in (128,256):
                    instr=bytes((0xc5,0xf0|int(bits==64)|(4 if width==256 else 0),0xc6,0x00,0xff))
                    cpu=machine(instr+b"\xf4",backend)
                    cpu.regs["rax"]=DATA+0x1000-width//8+1
                    cpu.xmm["xmm0"],cpu.ymm_high[0]=123,UPPER
                    try:
                        with self.assertRaises(MemoryFault): cpu.run(10)
                        self.assertEqual((cpu.xmm["xmm0"],cpu.ymm_high[0]),(123,UPPER))
                    finally:
                        if cpu.native_runner is not None: cpu.native_runner.close()
                # Deliberately noncanonical FP payloads.
                cpu=machine(prefix+b"\x45\x0f\xc6\xd5\x1b\xf4",backend)
                cpu.xmm["xmm10"]=int.from_bytes(special,"little")
                cpu.xmm["xmm13"]=int.from_bytes(special[::-1],"little")
                try:
                    cpu.run(10)
                    self.assertEqual(cpu.xmm["xmm10"].to_bytes(16,"little"),
                                     expected(bits,128,0x1b,special,special[::-1]))
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()
            for prefix in (0xf2,0xf3):
                cpu=machine(bytes((prefix,0x45,0x0f,0xc6,0xd5,0x1b,0xf4)),backend)
                try:
                    with self.assertRaises(UnsupportedInstruction): cpu.run(10)
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()

    @unittest.skipUnless(codegen.available(),"native block emitter unavailable")
    def test_strict_new_ir_modes_and_registers(self):
        for bits,count in ((16,0),(32,256),(64,-1),(False,0)):
            with self.assertRaises(ValueError):
                codegen.xmm_fp_shuffle(bits,0,count,src=1)
        raw=codegen.xmm_fp_shuffle(64,0,17,src=1)
        mem=codegen.xmm_fp_shuffle(32,0,255,base=0)
        for malformed in ((*raw[:4],0x200<<16),(*raw[:4],raw[4]|1),
                          (raw[0],16,*raw[2:]),(raw[0],raw[1],16,*raw[3:]),
                          (*mem[:4],mem[4]|0x4000),(*mem[:4],mem[4]|(0x200<<16))):
            with self.assertRaises(codegen.BlockRejected):
                codegen.compile_block([malformed])

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 oracle unavailable")
    def test_every_control_matches_real_cpu(self):
        avx=" avx " in (" "+Path("/proc/cpuinfo").read_text().replace("\n"," ")+" ")
        code=[".text",".globl shuffles","shuffles:"]
        oracle=bytearray()
        for bits,form in LEGACY_FORMS:
            mnemonic="shufps" if bits==32 else "shufpd"
            for n in range(256):
                src={"register":"%xmm13","memory":"32(%rsi)","self":"%xmm10"}[form]
                code += ["movups (%rsi), %xmm10","movups 32(%rsi), %xmm13",
                         f"{mnemonic} ${n}, {src}, %xmm10",
                         f"movups %xmm10, {len(oracle)}(%rdi)"]
                oracle+=expected(bits,128,n,LEFT,LEFT if form=="self" else RIGHT)
        if avx:
            for bits,width,form in VEX_FORMS:
                mnemonic="vshufps" if bits==32 else "vshufpd"
                reg="xmm" if width==128 else "ymm"
                dst={"left":1,"right":2,"memory":3}[form]
                src="32(%rsi)" if form=="memory" else f"%{reg}2"
                for n in range(256):
                    code += ["vmovups (%rsi), %ymm1","vmovups 32(%rsi), %ymm2",
                             f"{mnemonic} ${n}, {src}, %{reg}1, %{reg}{dst}",
                             f"vmovups %ymm{dst}, {len(oracle)}(%rdi)"]
                    oracle+=expected(bits,width,n,LEFT,RIGHT).ljust(32,b"\0")
            code+=["vzeroupper"]
        code+=["ret",'.section .note.GNU-stack,"",@progbits']
        c="#include <stdio.h>\nextern void shuffles(unsigned char*,const unsigned char*);\n"
        c+="int main(void){_Alignas(32) unsigned char in[64]={"+",".join(map(str,LEFT+RIGHT))+"};"
        c+=f"unsigned char out[{len(oracle)}];shuffles(out,in);return fwrite(out,1,sizeof(out),stdout)==sizeof(out)?0:1;}}"
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)
            (p/"oracle.S").write_text("\n".join(code)+"\n")
            (p/"test.c").write_text(c)
            subprocess.run(["gcc","-march=x86-64",str(p/"test.c"),str(p/"oracle.S"),
                            "-o",str(p/"test")],check=True,capture_output=True,timeout=30)
            result=subprocess.run([str(p/"test")],check=True,capture_output=True,timeout=30)
        self.assertEqual(result.stdout,bytes(oracle))
