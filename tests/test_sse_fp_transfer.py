"""Packed floating encodings move bits, including NaNs, without FP arithmetic."""
import itertools
import platform
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_sse_compare import CODE, DATA, OUTPUT, HIGH, cpu_for, select
from xpider_emu import codegen
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault
from xpider_emu.native import load_library

UNPACKS = tuple((prefix, opcode, bits, name)
                for prefix, bits, suffix in ((b"",32,"ps"),(b"\x66",64,"pd"))
                for opcode, name in ((0x14,"unpckl"+suffix),(0x15,"unpckh"+suffix)))
MASKS = ((b"",32,"movmskps"),(b"\x66",64,"movmskpd"))


def unpack(opcode, bits, a, b):
    width, offset = bits//8, (8 if opcode == 0x15 else 0)
    return b"".join(a[i:i+width]+b[i:i+width]
                    for i in range(offset,offset+8,width))


def signmask(bits, data):
    return sum(1 << i for i, octet in enumerate(data[bits//8-1::bits//8])
               if octet >= 128)


def pairs():
    rng = random.Random(0x0f1415)
    edge = (bytes(16), bytes([255])*16, bytes(range(16)), bytes(range(240,256)),
            struct.pack("<4I",0x7f800001,0xffc00001,0x80000000,0x00000001),
            struct.pack("<2Q",0x7ff0000000000001,0xfff8000000000100))
    return list(itertools.product(edge,repeat=2))+[
        (rng.getrandbits(128).to_bytes(16,"little"),rng.getrandbits(128).to_bytes(16,"little"))
        for _ in range(256)]


def vectors(bits):
    rng = random.Random(0x0f50+bits)
    width = bits//8
    for flags in range(1 << (128//bits)):
        for fill in (0,(1 << (bits-1))-1,0x7f800001 if bits==32 else 0x7ff0000000000001):
            yield b"".join((fill | ((flags >> i & 1) << (bits-1))).to_bytes(width,"little")
                           for i in range(128//bits))
    for _ in range(256):
        yield rng.getrandbits(128).to_bytes(16,"little")


def unpack_program(prefix, opcode, batch):
    code = bytearray()
    for i, _ in enumerate(batch):
        a,b,out = 32*i,32*i+16,48*i
        code += bytes.fromhex("440f1088")+struct.pack("<i",a)
        code += bytes.fromhex("440f10b8")+struct.pack("<i",b)
        code += prefix+bytes((0x45,0x0f,opcode,0xcf))
        code += bytes.fromhex("440f118a")+struct.pack("<i",out)
        code += bytes.fromhex("440f1088")+struct.pack("<i",a)
        code += prefix+bytes((0x44,0x0f,opcode,0x88))+struct.pack("<i",b)
        code += bytes.fromhex("440f118a")+struct.pack("<i",out+16)
        code += prefix+bytes((0x45,0x0f,opcode,0xff))
        code += bytes.fromhex("440f11ba")+struct.pack("<i",out+32)
    return code+b"\xf4"


def mask_program(prefix, batch):
    code = bytearray()
    for i, _ in enumerate(batch):
        code += bytes.fromhex("440f10b8")+struct.pack("<i",i*16)
        code += bytes.fromhex("49bcffffffffffffffff")  # nonzero upper r12
        code += bytes.fromhex("49bdffffffffffffffff")
        code += prefix+bytes.fromhex("450f50e7")  # r12d, xmm15
        code += prefix+bytes.fromhex("4d0f50ef")  # REX.W, r13, xmm15
        code += bytes.fromhex("4c89a2")+struct.pack("<i",i*16)
        code += bytes.fromhex("4c89aa")+struct.pack("<i",i*16+8)
    return code+b"\xf4"


class FPTransferTests(unittest.TestCase):
    def run_case(self, backend, cpu, expected, steps):
        flags = dict(cpu.flags)
        select(cpu,backend)
        try:
            self.assertEqual(cpu.run(1000),steps)
            self.assertEqual(cpu.memory.read(OUTPUT,len(expected)),expected)
            self.assertEqual(cpu.flags,flags)
            self.assertEqual((cpu.ymm_high[9],cpu.ymm_high[15]),(HIGH,HIGH))
            if backend=="jit":
                self.assertEqual(cpu.jit_runner.fallbacks,0)
            elif backend=="native":
                self.assertEqual(cpu.native_runner.fallbacks,0)
            elif backend=="block":
                self.assertEqual(cpu.native_runner.fallbacks,1)
                self.assertEqual(cpu.native_runner.executed,steps-1)
        finally:
            if cpu.native_runner is not None:
                cpu.native_runner.close()

    def check_backend(self, backend):
        all_pairs = pairs()
        for prefix,opcode,bits,name in UNPACKS:
            for start in range(0,len(all_pairs),64):
                batch = all_pairs[start:start+64]
                expected = b"".join(unpack(opcode,bits,a,b)*2+unpack(opcode,bits,b,b)
                                    for a,b in batch)
                cpu = cpu_for(unpack_program(prefix,opcode,batch),b"".join(a+b for a,b in batch))
                with self.subTest(backend=backend,name=name,batch=start):
                    self.run_case(backend,cpu,expected,len(batch)*9+1)
        for prefix,bits,name in MASKS:
            data = list(vectors(bits))
            for start in range(0,len(data),64):
                batch = data[start:start+64]
                expected = b"".join(struct.pack("<QQ",signmask(bits,v),signmask(bits,v)) for v in batch)
                cpu = cpu_for(mask_program(prefix,batch),b"".join(batch))
                with self.subTest(backend=backend,name=name,batch=start):
                    self.run_case(backend,cpu,expected,len(batch)*7+1)
                    self.assertEqual(cpu.xmm["xmm15"],int.from_bytes(batch[-1],"little"))

    def test_interpreter_and_python_jit(self):
        for backend in ("interpreter","jit"):
            self.check_backend(backend)

    @unittest.skipIf(load_library() is None,"native core not built")
    def test_native(self):
        self.check_backend("native")

    @unittest.skipUnless(codegen.available(),"native block emitter unavailable")
    def test_blocks(self):
        self.check_backend("block")

    def test_rip_sib_and_exact_span(self):
        a,b = pairs()[50]
        for prefix,opcode,bits,_ in UNPACKS:
            rip = prefix+bytes((0x4c,0x0f,opcode,0x0d))
            rip += struct.pack("<i", DATA-(CODE+len(rip)+4))
            sib = prefix+bytes((0x4e,0x0f,opcode,0x4c,0x80,0x10))
            for backend in ("interpreter","jit","native","block"):
                if backend == "native" and load_library() is None:
                    continue
                if backend == "block" and not codegen.available():
                    continue
                for code,pad in ((rip,0),(sib,28)):
                    cpu = cpu_for(code+b"\xf4",bytes(pad)+b,pad+16)
                    cpu.regs["r8"] = 3
                    cpu.xmm["xmm9"] = int.from_bytes(a,"little")
                    select(cpu,backend)
                    try:
                        self.assertEqual(cpu.run(10),2)
                        self.assertEqual(cpu.xmm["xmm9"].to_bytes(16,"little"),unpack(opcode,bits,a,b))
                    finally:
                        if cpu.native_runner is not None:
                            cpu.native_runner.close()

    def test_invalid_prefixes_memory_mask_and_short_unpack(self):
        cases = []
        for prefix in (b"\xf2",b"\xf3"):
            for opcode in (0x14,0x15,0x50):
                cases.append((prefix+bytes((0x44,0x0f,opcode,0xc8,0xf4)),UnsupportedInstruction))
        for prefix,opcode,_,_ in UNPACKS:
            cases.append((prefix+bytes((0x44,0x0f,opcode,0x08,0xf4)),MemoryFault))
        for prefix,_,_ in MASKS:
            cases.append((prefix+bytes.fromhex("440f5008f4"),UnsupportedInstruction))
        for backend in ("interpreter","jit","native","block"):
            if backend == "native" and load_library() is None:
                continue
            if backend == "block" and not codegen.available():
                continue
            for code,error in cases:
                cpu = cpu_for(code,bytes(15),15)
                cpu.xmm["xmm9"] = HIGH
                cpu.regs["r9"] = HIGH & ((1<<64)-1)
                flags = dict(cpu.flags)
                select(cpu,backend)
                try:
                    with self.assertRaises(error):
                        cpu.run(10)
                    self.assertEqual(cpu.xmm["xmm9"],HIGH)
                    self.assertEqual(cpu.regs["r9"],HIGH & ((1<<64)-1))
                    self.assertEqual(cpu.ymm_high[9],HIGH)
                    self.assertEqual(cpu.flags,flags)
                finally:
                    if cpu.native_runner is not None:
                        cpu.native_runner.close()

    @unittest.skipUnless(codegen.available(),"native block emitter unavailable")
    def test_raw_mask_ir_is_strict(self):
        for bits in (0,16,128,False):
            with self.assertRaises(ValueError):
                codegen.xmm_sign_mask(bits,12,15)
        for bits in (32,64):
            raw = codegen.xmm_sign_mask(bits,12,15)
            for bad in ((raw[0],16,*raw[2:]), (raw[0],raw[1],16,*raw[3:]),
                        (raw[0]|codegen.WIDTH_32,*raw[1:]), (*raw[:3],1,raw[4]),
                        (*raw[:4],1),(*raw[:4],1<<16)):
                with self.assertRaises(codegen.BlockRejected):
                    codegen.compile_block([bad])

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 SSE2 oracle unavailable")
    def test_host_sse2(self):
        asm = [".text",".globl products","products:"]
        expected,data = bytearray(),bytearray()
        for _,opcode,bits,mnemonic in UNPACKS:
            for a,b in pairs():
                src,out = len(data),len(expected)
                data += a+b
                expected += unpack(opcode,bits,a,b)*2+unpack(opcode,bits,b,b)
                asm.extend((f"movups {src}(%rdi), %xmm9",f"movups {src+16}(%rdi), %xmm15",
                            f"{mnemonic} %xmm15, %xmm9",f"movups %xmm9, {out}(%rsi)",
                            f"movups {src}(%rdi), %xmm9",f"{mnemonic} {src+16}(%rdi), %xmm9",
                            f"movups %xmm9, {out+16}(%rsi)",
                            f"{mnemonic} %xmm15, %xmm15",f"movups %xmm15, {out+32}(%rsi)"))
        for _,bits,mnemonic in MASKS:
            for v in vectors(bits):
                src,out = len(data),len(expected)
                data += v
                expected += struct.pack("<QQ",signmask(bits,v),signmask(bits,v))
                asm.extend((f"movups {src}(%rdi), %xmm15","mov $-1, %r8","mov $-1, %r9",
                            f"{mnemonic} %xmm15, %r8d",f"{mnemonic} %xmm15, %r9",
                            f"mov %r8, {out}(%rsi)",f"mov %r9, {out+8}(%rsi)"))
        asm.extend(("ret",'.section .note.GNU-stack,"",@progbits'))
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/"products.S").write_text("\n".join(asm)+"\n")
            (root/"main.c").write_text(
                '#include <stdio.h>\n'
                'extern void products(const unsigned char*, unsigned char*);\n'
                f'_Alignas(16) static unsigned char data[{len(data)}];\n'
                f'static unsigned char output[{len(expected)}];\n'
                'int main(void) { if(fread(data,1,sizeof data,stdin)!=sizeof data) return 1;'
                'products(data,output); return fwrite(output,1,sizeof output,stdout)!=sizeof output; }\n')
            subprocess.run(["gcc","-march=x86-64",str(root/"main.c"),str(root/"products.S"),
                            "-o",str(root/"products")],check=True)
            result=subprocess.run([str(root/"products")],input=bytes(data),capture_output=True,check=True)
        self.assertEqual(result.stdout,bytes(expected))
