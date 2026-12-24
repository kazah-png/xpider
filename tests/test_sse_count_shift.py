"""Packed SSE2 shifts read the complete unsigned low count qword."""
import itertools
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_sse_compare import (CODE, DATA, OUTPUT, HIGH, cpu_for,
                                    guest_program, select)
from xpider_emu import codegen
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault
from xpider_emu.native import load_library

CASES = ((0xD1, 16, "right", "psrlw"), (0xE1, 16, "arith", "psraw"),
         (0xF1, 16, "left", "psllw"), (0xD2, 32, "right", "psrld"),
         (0xE2, 32, "arith", "psrad"), (0xF2, 32, "left", "pslld"),
         (0xD3, 64, "right", "psrlq"), (0xF3, 64, "left", "psllq"))
U64 = (1 << 64)-1


def reference(bits, kind, a, b):
    count = int.from_bytes(b[:8], "little")
    width = bits//8
    out = bytearray()
    for i in range(0, 16, width):
        value = int.from_bytes(a[i:i+width], "little", signed=kind=="arith")
        # Division models sign-filling independently of shift operations.
        if count >= bits:
            result = -1 if kind=="arith" and value<0 else 0
        elif kind=="left":
            result = (value * (2**count)) % (2**bits)
        else:
            result = value // (2**count)
        out += (result % (2**bits)).to_bytes(width,"little")
    return bytes(out)


def groups(bits, kind):
    rng = random.Random(0x66D1+bits)
    counts = list(range(81)) + [127,255,256,257,65536,1<<32,(1<<32)+1,1<<63,U64]
    lanes = 128//bits
    mask = (1<<bits)-1
    edge = (0,1,mask>>1,(mask>>1)+1,mask-1,mask)
    for count, pattern in itertools.product(counts, range(8)):
        values = [edge[(pattern+j)%len(edge)] if pattern<6 else rng.getrandbits(bits)
                  for j in range(lanes)]
        a = b"".join(v.to_bytes(bits//8,"little") for v in values)
        # Dirty high count qword is irrelevant, including when low=0.
        b = count.to_bytes(8,"little") + rng.getrandbits(64).to_bytes(8,"little")
        yield a,b,reference(bits,kind,a,b)


class CountShiftTests(unittest.TestCase):
    def check_backend(self, backend):
        for opcode,bits,kind,mnemonic in CASES:
            cases=list(groups(bits,kind))
            for start in range(0,len(cases),64):
                batch=cases[start:start+64]
                cpu=cpu_for(guest_program(opcode,batch),b"".join(a+b for a,b,_ in batch))
                flags=dict(cpu.flags)
                select(cpu,backend)
                try:
                    steps=len(batch)*9+1
                    self.assertEqual(cpu.run(1000),steps)
                    expected=b"".join(c*2+reference(bits,kind,b,b) for _,b,c in batch)
                    self.assertEqual(cpu.memory.read(OUTPUT,len(expected)),expected,(mnemonic,backend,start))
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

    def test_interpreter_and_python_jit(self):
        for backend in ("interpreter","jit"):
            self.check_backend(backend)

    @unittest.skipIf(load_library() is None,"native core not built")
    def test_native(self):
        self.check_backend("native")

    @unittest.skipUnless(codegen.available(),"native block emitter unavailable")
    def test_blocks(self):
        self.check_backend("block")

    def test_rip_relative_and_scaled_index(self):
        for opcode,bits,kind,mnemonic in CASES:
            a,b,expected=next(itertools.islice(groups(bits,kind),17,None))
            rip_relative=bytes((0x66,0x4c,0x0f,opcode,0x0d))+(DATA-(CODE+9)).to_bytes(4,"little")
            sib=bytes((0x66,0x4e,0x0f,opcode,0x4c,0x80,0x10))
            for backend in ("interpreter","jit","native","block"):
                if backend=="native" and load_library() is None: continue
                if backend=="block" and not codegen.available(): continue
                for code,pad in ((rip_relative,0),(sib,28)):
                    cpu=cpu_for(code+b"\xf4",bytes(pad)+b)
                    cpu.regs["r8"]=3
                    cpu.xmm["xmm9"]=int.from_bytes(a,"little")
                    select(cpu,backend)
                    try:
                        self.assertEqual(cpu.run(10),2)
                        self.assertEqual(cpu.xmm["xmm9"].to_bytes(16,"little"),expected,
                                         (mnemonic,backend,pad))
                    finally:
                        if cpu.native_runner is not None: cpu.native_runner.close()

    def test_invalid_prefix_and_incomplete_memory_count_preserve_state(self):
        for opcode,_,_,_ in CASES:
            for prefix in (b"",b"\xf2",b"\xf3",b"\x66"):
                code=prefix+bytes((0x44,0x0f,opcode,0x08,0xf4))
                error=MemoryFault if prefix==b"\x66" else UnsupportedInstruction
                for backend in ("interpreter","jit","native","block"):
                    if backend=="native" and load_library() is None: continue
                    if backend=="block" and not codegen.available(): continue
                    cpu=cpu_for(code,bytes(15),15)
                    cpu.xmm["xmm9"]=HIGH
                    flags=dict(cpu.flags)
                    select(cpu,backend)
                    try:
                        with self.assertRaises(error):
                            cpu.run(10)
                        self.assertEqual(cpu.xmm["xmm9"],HIGH)
                        self.assertEqual(cpu.ymm_high[9],HIGH)
                        self.assertEqual(cpu.flags,flags)
                    finally:
                        if cpu.native_runner is not None: cpu.native_runner.close()

    @unittest.skipUnless(codegen.available(),"native block emitter unavailable")
    def test_raw_ir_rejects_bad_fields(self):
        raw=codegen.xmm_alu(72,0,src=1)
        for malformed in ((*raw[:4],80<<16),(*raw[:4],88<<16),
                          (raw[0],16,*raw[2:]),(raw[0],raw[1],16,*raw[3:]),
                          (raw[0]|codegen.WIDTH_32,*raw[1:]),
                          (*raw[:3],1,raw[4])):
            with self.assertRaises(codegen.BlockRejected):
                codegen.compile_block([malformed])
        mem=codegen.xmm_alu(79,0,base=0)
        for malformed in ((*mem[:4],mem[4]|0x4000),(*mem[:4],95<<16)):
            with self.assertRaises(codegen.BlockRejected):
                codegen.compile_block([malformed])

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 SSE2 oracle unavailable")
    def test_real_sse2(self):
        asm=[".text",".globl products","products:"]
        expected,data=bytearray(),bytearray()
        for opcode,bits,kind,mnemonic in CASES:
            for a,b,result in groups(bits,kind):
                at,out=len(data),len(expected)
                data+=a+b
                expected+=result*2+reference(bits,kind,b,b)
                asm.extend((f"movups {at}(%rdi), %xmm9",f"movups {at+16}(%rdi), %xmm15",
                            f"{mnemonic} %xmm15, %xmm9",f"movups %xmm9, {out}(%rsi)",
                            f"movups {at}(%rdi), %xmm9",f"{mnemonic} {at+16}(%rdi), %xmm9",
                            f"movups %xmm9, {out+16}(%rsi)",
                            f"{mnemonic} %xmm15, %xmm15",f"movups %xmm15, {out+32}(%rsi)"))
        asm.extend(("ret",'.section .note.GNU-stack,"",@progbits'))
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/"products.S").write_text("\n".join(asm)+"\n")
            (root/"main.c").write_text(
                '#include <stdio.h>\n'
                'extern void products(const unsigned char*, unsigned char*);\n'
                f'_Alignas(16) static unsigned char data[{len(data)}];\n'
                f'static unsigned char output[{len(expected)}];\n'
                'int main(void) { if (fread(data,1,sizeof data,stdin)!=sizeof data) return 1;'
                ' products(data,output); return fwrite(output,1,sizeof output,stdout)!=sizeof output; }\n')
            subprocess.run(["gcc","-march=x86-64",str(root/"main.c"),str(root/"products.S"),
                            "-o",str(root/"products")],check=True)
            result=subprocess.run([str(root/"products")],input=bytes(data),capture_output=True,check=True)
        self.assertEqual(result.stdout,bytes(expected))
