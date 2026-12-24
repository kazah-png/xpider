"""Legacy packed floating half moves transfer raw qwords in all engines."""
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
from xpider_emu.cpu import CPU, UnsupportedInstruction
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.native import load_library

FORMS = tuple((prefix, opcode, kind, name)
              for prefix,suffix in ((b"","ps"),(b"\x66","pd"))
              for opcode,kind,name in ((0x12,"load","movl"+suffix),
                                       (0x16,"load","movh"+suffix),
                                       (0x13,"store","movl"+suffix),
                                       (0x17,"store","movh"+suffix))) + (
    (b"",0x12,"reg","movhlps"),(b"",0x16,"reg","movlhps"))


def result(opcode, kind, a, b):
    high = opcode in (0x16,0x17)
    if kind == "store":
        return bytes(3)+(a[8:] if high else a[:8])+bytes(5)
    source = b[8:] if kind=="reg" and not high else b[:8]
    return a[:8]+source if high else source+a[8:]


def encoded(prefix, opcode, kind, batch):
    code = bytearray()
    for i,_ in enumerate(batch):
        a,b,out=32*i,32*i+16,16*i
        code += bytes.fromhex("440f1088")+struct.pack("<i",a)
        if kind=="reg":
            code += bytes.fromhex("440f10b8")+struct.pack("<i",b)
            code += prefix+bytes((0x45,0x0f,opcode,0xcf))
        elif kind=="load":
            code += prefix+bytes((0x44,0x0f,opcode,0x88))+struct.pack("<i",b)
        else:
            code += prefix+bytes((0x44,0x0f,opcode,0x8a))+struct.pack("<i",out+3)
        if kind!="store":
            code += bytes.fromhex("440f118a")+struct.pack("<i",out)
    return code+b"\xf4"


class HalfMoveTests(unittest.TestCase):
    def check_backend(self,backend):
        vectors=pairs()
        for prefix,opcode,kind,name in FORMS:
            for start in range(0,len(vectors),64):
                batch=vectors[start:start+64]
                expected=b"".join(result(opcode,kind,a,b) for a,b in batch)
                cpu=cpu_for(encoded(prefix,opcode,kind,batch),b"".join(a+b for a,b in batch))
                flags=dict(cpu.flags)
                select(cpu,backend)
                try:
                    steps=len(batch)*{"load":3,"store":2,"reg":4}[kind]+1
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

    def test_rip_sib_exact_eight_byte_span_and_alias(self):
        a=bytes.fromhex("0123456789abcdef123456789abcdef0")
        b=bytes.fromhex("8877665544332211")
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            for prefix,opcode,kind,name in FORMS:
                if kind=="reg":
                    cases=[(prefix+bytes((0x4d,0x0f,opcode,0xc9)),0)]
                else:
                    rip=prefix+bytes((0x4c,0x0f,opcode,0x0d))
                    target=DATA if kind=="load" else OUTPUT+4088
                    rip+=struct.pack("<i",target-(CODE+len(rip)+4))
                    # rax/rdx + r8*4 + 16, high XMM and ignored REX.W.
                    sib=prefix+bytes((0x4e,0x0f,opcode,0x4c,0x80 if kind=="load" else 0x82,0x10))
                    cases=[(rip,0),(sib,28)]
                for code,pad in cases:
                    cpu=cpu_for(code+b"\xf4",bytes(pad)+b,pad+8)
                    cpu.regs["r8"]=3
                    cpu.xmm["xmm9"]=int.from_bytes(a,"little")
                    select(cpu,backend)
                    try:
                        self.assertEqual(cpu.run(10),2)
                        if kind=="store":
                            target=OUTPUT+4088 if pad==0 else OUTPUT+28
                            self.assertEqual(cpu.memory.read(target,8),a[8:] if opcode==0x17 else a[:8])
                            self.assertEqual(cpu.xmm["xmm9"].to_bytes(16,"little"),a)
                        else:
                            self.assertEqual(cpu.xmm["xmm9"].to_bytes(16,"little"),
                                             result(opcode,kind,a,a if kind=="reg" else b),
                                             (backend,name,pad))
                    finally:
                        if cpu.native_runner is not None: cpu.native_runner.close()

    def test_bad_register_forms_and_memory_faults_are_nonmutating(self):
        cases=[]
        for prefix,opcode,kind,_ in FORMS:
            if kind!="reg" and (prefix or kind=="store"):
                cases.append((prefix+bytes((0x45,0x0f,opcode,0xcf,0xf4)),UnsupportedInstruction))
            if kind=="load":
                cases.append((prefix+bytes((0x44,0x0f,opcode,0x08,0xf4)),MemoryFault))
            if kind=="store":
                cases.append((prefix+bytes((0x44,0x0f,opcode,0x08,0xf4)),MemoryFault))
                cases.append((prefix+bytes((0x44,0x0f,opcode,0x0a,0xf4)),MemoryFault))
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            for code,error in cases:
                cpu=cpu_for(code,b"A"*7,7)
                cpu.regs["rdx"]=OUTPUT+4089
                cpu.xmm["xmm9"]=HIGH
                flags=dict(cpu.flags)
                select(cpu,backend)
                try:
                    with self.assertRaises(error):
                        cpu.run(10)
                    self.assertEqual(cpu.xmm["xmm9"],HIGH)
                    self.assertEqual(cpu.ymm_high[9],HIGH)
                    self.assertEqual(cpu.memory.read(DATA,7),b"A"*7)
                    self.assertEqual(cpu.memory.read(OUTPUT+4089,7),bytes(7))
                    self.assertEqual(cpu.flags,flags)
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()

    def test_store_to_code_does_not_run_stale_decoded_bytes(self):
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            for prefix,opcode in ((b"",0x13),(b"\x66",0x17)):
                memory=Memory()
                # RIP+0 refers to the very next instruction. The replacement
                # changes one immediate in a local self-authored PE-style stub.
                code=prefix+bytes((0x0f,opcode,0x05))+bytes(4)
                old=bytes.fromhex("b801000000f49090")
                new=bytes.fromhex("b82a000000f49090")
                memory.map(CODE,0x1000,"rwx",code+old)
                cpu=CPU(memory,rip=CODE)
                cpu.xmm["xmm0"]=int.from_bytes(new,"little") << (64 if opcode==0x17 else 0)
                select(cpu,backend)
                try:
                    self.assertEqual(cpu.run(10),3)
                    self.assertEqual(cpu.regs["rax"],42)
                    self.assertEqual(memory.read(CODE+len(code),8),new)
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()

    @unittest.skipUnless(codegen.available(),"native block emitter unavailable")
    def test_raw_ir_strict(self):
        for mode in ("reg","load","store"):
            for high in (False,True):
                raw=codegen.xmm_half_move(9,high=high,src=15) if mode=="reg" else (
                    codegen.xmm_half_move(9,high=high,store=mode=="store",base=0))
                invalid=[(raw[0],16,*raw[2:]), (raw[0],raw[1],16,*raw[3:]),
                         (raw[0]|codegen.WIDTH_32,*raw[1:]),(*raw[:4],raw[4]|(2<<16))]
                if mode=="reg":
                    invalid += [(*raw[:3],1,raw[4]),(*raw[:4],raw[4]|1)]
                else:
                    invalid += [(*raw[:4],raw[4]|0x80)]
                for bad in invalid:
                    with self.assertRaises(codegen.BlockRejected):
                        codegen.compile_block([bad])
        with self.assertRaises(ValueError):
            codegen.xmm_half_move(9,high=7,src=15)
        with self.assertRaises(ValueError):
            codegen.xmm_half_move(9,store=True,src=15)

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 SSE2 oracle unavailable")
    def test_host_sse2(self):
        asm=[".text",".globl products","products:"]
        expected,data=bytearray(),bytearray()
        for _,opcode,kind,name in FORMS:
            for a,b in pairs():
                src,out=len(data),len(expected)
                data+=a+b
                expected+=result(opcode,kind,a,b)
                asm.append(f"movups {src}(%rdi), %xmm9")
                if kind=="reg":
                    asm.extend((f"movups {src+16}(%rdi), %xmm15",f"{name} %xmm15, %xmm9"))
                elif kind=="load":
                    asm.append(f"{name} {src+16}(%rdi), %xmm9")
                else:
                    asm.append(f"{name} %xmm9, {out+3}(%rsi)")
                if kind!="store": asm.append(f"movups %xmm9, {out}(%rsi)")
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
            actual=subprocess.run([str(root/"products")],input=bytes(data),capture_output=True,check=True)
        self.assertEqual(actual.stdout,bytes(expected))
