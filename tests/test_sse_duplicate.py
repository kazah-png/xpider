"""Legacy SSE3 duplication preserves bit patterns in all four engines."""
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_sse_compare import CODE, DATA, OUTPUT, HIGH, cpu_for, select
from tests.test_sse_fp_transfer import pairs
from xpider_emu import codegen
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault
from xpider_emu.native import load_library

FORMS = ((0xF3, 0x12, 0, "movsldup"), (0xF3, 0x16, 1, "movshdup"),
         (0xF2, 0x12, 2, "movddup"))


def result(kind, source):
    if kind == 2:
        return source[:8]*2
    start = kind*4
    return source[start:start+4]*2 + source[start+8:start+12]*2


def encoded(prefix, opcode, batch):
    code = bytearray()
    for i, _ in enumerate(batch):
        a,b,out=32*i,32*i+16,48*i
        code += bytes.fromhex("440f1088")+struct.pack("<i",a)
        code += bytes.fromhex("440f10b8")+struct.pack("<i",b)
        code += bytes((prefix,0x45,0x0f,opcode,0xcf))
        code += bytes.fromhex("440f118a")+struct.pack("<i",out)
        code += bytes.fromhex("440f1088")+struct.pack("<i",a)
        code += bytes((prefix,0x44,0x0f,opcode,0x88))+struct.pack("<i",b)
        code += bytes.fromhex("440f118a")+struct.pack("<i",out+16)
        code += bytes((prefix,0x4d,0x0f,opcode,0xff))
        code += bytes.fromhex("440f11ba")+struct.pack("<i",out+32)
    return code+b"\xf4"


class DuplicateTests(unittest.TestCase):
    def check_backend(self, backend):
        vectors=pairs()
        for prefix,opcode,kind,name in FORMS:
            for start in range(0,len(vectors),64):
                batch=vectors[start:start+64]
                expected=b"".join(result(kind,b)*3 for _,b in batch)
                cpu=cpu_for(encoded(prefix,opcode,batch),b"".join(a+b for a,b in batch))
                flags=dict(cpu.flags)
                select(cpu,backend)
                try:
                    steps=len(batch)*9+1
                    self.assertEqual(cpu.run(1000),steps)
                    self.assertEqual(cpu.memory.read(OUTPUT,len(expected)),expected,(backend,name,start))
                    self.assertEqual(cpu.flags,flags)
                    self.assertEqual((cpu.ymm_high[9],cpu.ymm_high[15]),(HIGH,HIGH))
                    if backend=="jit": self.assertEqual(cpu.jit_runner.fallbacks,0)
                    elif backend=="native": self.assertEqual(cpu.native_runner.fallbacks,0)
                    elif backend=="block":
                        self.assertEqual(cpu.native_runner.fallbacks,1)
                        self.assertEqual(cpu.native_runner.executed,steps-1)
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()

    def test_interpreter_and_python_jit(self):
        for backend in ("interpreter","jit"):
            self.check_backend(backend)

    @unittest.skipIf(load_library() is None,"native core not built")
    def test_native(self):
        self.check_backend("native")

    @unittest.skipUnless(codegen.available(),"native block emitter unavailable")
    def test_blocks(self):
        self.check_backend("block")

    def test_exact_width_rip_sib_and_faults(self):
        data=bytes(range(16))
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            for prefix,opcode,kind,name in FORMS:
                width=8 if kind==2 else 16
                rip=bytes((prefix,0x4c,0x0f,opcode,0x0d))
                # Deliberately misaligned under the runtime's relaxed memory model.
                rip+=struct.pack("<i",DATA+3-(CODE+len(rip)+4))
                sib=bytes((prefix,0x4e,0x0f,opcode,0x4c,0x80,0x10))
                for code,pad in ((rip,3),(sib,28)):
                    for short in (0,1):
                        cpu=cpu_for(code+b"\xf4",bytes(pad)+data[:width-short],pad+width-short)
                        cpu.regs["r8"]=3
                        cpu.xmm["xmm9"]=HIGH
                        flags=dict(cpu.flags)
                        select(cpu,backend)
                        try:
                            if short:
                                with self.assertRaises(MemoryFault):
                                    cpu.run(10)
                                expected=HIGH.to_bytes(16,"little")
                            else:
                                self.assertEqual(cpu.run(10),2)
                                expected=result(kind,data)
                            self.assertEqual(cpu.xmm["xmm9"].to_bytes(16,"little"),expected,
                                             (backend,name,pad,short))
                            self.assertEqual(cpu.flags,flags)
                            self.assertEqual(cpu.ymm_high[9],HIGH)
                        finally:
                            if cpu.native_runner is not None: cpu.native_runner.close()

    def test_invalid_prefixes_do_not_decode_as_half_moves(self):
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            for prefix,opcode in ((0xF2,0x13),(0xF2,0x16),(0xF2,0x17),(0xF3,0x13),(0xF3,0x17)):
                cpu=cpu_for(bytes((prefix,0x45,0x0f,opcode,0xcf,0xf4)),b"")
                cpu.xmm["xmm9"]=HIGH
                select(cpu,backend)
                try:
                    with self.assertRaises(UnsupportedInstruction):
                        cpu.run(10)
                    self.assertEqual(cpu.xmm["xmm9"],HIGH)
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()

    @unittest.skipUnless(codegen.available(),"native block emitter unavailable")
    def test_raw_ir_strict(self):
        for kind in (0,1,2):
            for src in (None,15):
                raw=(codegen.xmm_duplicate(kind,9,base=0) if src is None
                     else codegen.xmm_duplicate(kind,9,src=src))
                invalid=[(raw[0],16,*raw[2:]), (raw[0],raw[1],16,*raw[3:]),
                         (raw[0]|codegen.WIDTH_32,*raw[1:]),(*raw[:4],3<<16)]
                if src is None: invalid += [(*raw[:4],raw[4]|0x80)]
                else: invalid += [(*raw[:3],1,raw[4]),(*raw[:4],raw[4]|1)]
                for bad in invalid:
                    with self.assertRaises(codegen.BlockRejected):
                        codegen.compile_block([bad])
        for kind in (3,1.0,True,-1):
            with self.assertRaises(ValueError):
                codegen.xmm_duplicate(kind,9,src=15)
        with self.assertRaises(ValueError):
            codegen.xmm_duplicate(0,9,src=15,base=0)

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 SSE3 oracle unavailable")
    def test_host_sse3(self):
        asm=[".text",".globl products","products:"]
        expected,data=bytearray(),bytearray()
        for _,_,kind,name in FORMS:
            for a,b in pairs():
                src,out=len(data),len(expected)
                data+=a+b
                expected+=result(kind,b)*3
                asm.extend((f"movups {src}(%rdi), %xmm9",f"movups {src+16}(%rdi), %xmm15",
                            f"{name} %xmm15, %xmm9",f"movups %xmm9, {out}(%rsi)",
                            f"movups {src}(%rdi), %xmm9",f"{name} {src+16}(%rdi), %xmm9",
                            f"movups %xmm9, {out+16}(%rsi)",f"{name} %xmm15, %xmm15",
                            f"movups %xmm15, {out+32}(%rsi)"))
        asm.extend(("ret",'.section .note.GNU-stack,"",@progbits'))
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/"products.S").write_text("\n".join(asm)+"\n")
            (root/"main.c").write_text(
                '#include <stdio.h>\n'
                'extern void products(const unsigned char*, unsigned char*);\n'
                f'_Alignas(16) static unsigned char data[{len(data)}];\n'
                f'static unsigned char output[{len(expected)}];\n'
                'int main(void) { if(!__builtin_cpu_supports("sse3")) return 77;'
                'if(fread(data,1,sizeof data,stdin)!=sizeof data) return 1;'
                'products(data,output); return fwrite(output,1,sizeof output,stdout)!=sizeof output; }\n')
            subprocess.run(["gcc","-march=x86-64",str(root/"main.c"),str(root/"products.S"),
                            "-o",str(root/"products")],check=True)
            actual=subprocess.run([str(root/"products")],input=bytes(data),capture_output=True)
            if actual.returncode==77: self.skipTest("host lacks SSE3")
            actual.check_returncode()
        self.assertEqual(actual.stdout,bytes(expected))
