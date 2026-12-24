"""SSE2 word insert/extract and byte sign masks in all execution engines."""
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


def oracle(vector, scalar, control):
    lane = control % 8
    inserted = vector[:lane*2] + scalar[:2] + vector[lane*2+2:]
    extracted = int.from_bytes(inserted[lane*2:lane*2+2], "little")
    masked = sum(2**i for i, byte in enumerate(inserted) if byte >= 128)
    return inserted + struct.pack("<QQ", extracted, masked) + inserted


def cases():
    rng = random.Random(0x660fc4)
    for control in range(256):
        for vector, scalar in (
                (bytes(range(16)), 0xffffffffffffffff),
                (bytes(range(240,256)), 0x123456789abc0000),
                (bytes([0x80,0x7f])*8, 0xffff000011118000),
                (rng.getrandbits(128).to_bytes(16,"little"), rng.getrandbits(64))):
            yield vector, scalar.to_bytes(8,"little"), control


def program(batch):
    result = bytearray()

    def mem(prefix, offset):
        result.extend(bytes.fromhex(prefix)+struct.pack("<i",offset))

    for i, (_,_,control) in enumerate(batch):
        source, out = i*24, i*48
        mem("440f1088", source)     # MOVUPS xmm9,[rax+src]
        mem("4c8bb8", source+16)    # MOV r15,[rax+src+16]
        result += bytes((0x66, 0x45 | (8 if control & 8 else 0), 0x0f,0xc4,0xcf,control))
        mem("440f118a", out)
        result += bytes((0x66, 0x45 | (8 if control & 16 else 0), 0x0f,0xc5,0xe1,control))
        mem("4c89a2", out+16)
        result += bytes.fromhex("66450fd7e9")  # PMOVMSKB r13d,xmm9
        mem("4c89aa", out+24)
        mem("440f1088", source)
        mem("66440fc488",source+16)
        result.append(control)              # PINSRW xmm9,word [rax+src+16],imm
        mem("440f118a",out+32)
    return result+b"\xf4"


class ScalarLaneTests(unittest.TestCase):
    def check_backend(self, backend):
        all_cases = list(cases())
        for start in range(0,len(all_cases),64):
            batch = all_cases[start:start+64]
            data = b"".join(v+s for v,s,_ in batch)
            cpu = cpu_for(program(batch), data)
            cpu.regs["r12"] = cpu.regs["r13"] = 0xffffffffffffffff
            flags = dict(cpu.flags)
            select(cpu,backend)
            try:
                steps = len(batch)*11+1
                self.assertEqual(cpu.run(1000),steps)
                self.assertEqual(cpu.memory.read(OUTPUT,len(batch)*48),
                                 b"".join(oracle(*case) for case in batch), (backend,start))
                self.assertEqual(cpu.flags,flags)
                self.assertEqual(cpu.ymm_high[9],HIGH)
                if backend == "jit":
                    self.assertEqual(cpu.jit_runner.fallbacks,0)
                elif backend == "native":
                    self.assertEqual(cpu.native_runner.fallbacks,0)
                elif backend == "block":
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

    def test_rip_relative_scaled_index_and_exact_word_span(self):
        # RIP base must include the final imm8, not point to the imm8 itself.
        rip = bytes.fromhex("66440fc40d")+struct.pack("<i",DATA-(CODE+10))+b"\xff"
        sib = bytes.fromhex("66460fc44c8010fe")
        vector = bytes(range(16))
        scalar = b"\x80\xff"
        for backend in ("interpreter","jit","native","block"):
            if backend == "native" and load_library() is None:
                continue
            if backend == "block" and not codegen.available():
                continue
            for code, pad, control in ((rip,0,255),(sib,28,254)):
                cpu = cpu_for(code+b"\xf4",bytes(pad)+scalar,pad+2)
                cpu.regs["r8"] = 3
                cpu.xmm["xmm9"] = int.from_bytes(vector,"little")
                select(cpu,backend)
                try:
                    self.assertEqual(cpu.run(10),2)
                    self.assertEqual(cpu.xmm["xmm9"].to_bytes(16,"little"),
                                     oracle(vector,scalar,control)[:16])
                finally:
                    if cpu.native_runner is not None:
                        cpu.native_runner.close()

    def test_bad_prefixes_register_only_forms_and_short_word_do_not_write(self):
        cases = []
        for prefix in (b"",b"\xf2",b"\xf3"):
            cases += [(prefix+bytes.fromhex("440fc4c803f4"), UnsupportedInstruction),
                      (prefix+bytes.fromhex("440fc5c803f4"), UnsupportedInstruction)]
        cases += [(bytes.fromhex("66440fc40803f4"), MemoryFault),
                  (bytes.fromhex("66440fc50803f4"), UnsupportedInstruction),
                  (bytes.fromhex("66440fd708f4"), UnsupportedInstruction)]
        for backend in ("interpreter","jit","native","block"):
            if backend == "native" and load_library() is None:
                continue
            if backend == "block" and not codegen.available():
                continue
            for code,error in cases:
                cpu = cpu_for(code,b"\xaa",1)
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
    def test_bad_raw_ir_is_rejected(self):
        for control in (-1,256,False):
            with self.assertRaises(ValueError):
                codegen.xmm_insert_word(9,control,src=15)
            with self.assertRaises(ValueError):
                codegen.xmm_extract_word(12,9,control)
        insert = codegen.xmm_insert_word(9,255,src=15)
        extract = codegen.xmm_extract_word(12,9,255)
        mask = codegen.xmm_byte_mask(13,9)
        mem = codegen.xmm_insert_word(9,7,base=0)
        for raw in (insert,extract,mask):
            for bad in ((raw[0],16,*raw[2:]), (raw[0],raw[1],16,*raw[3:]),
                        (raw[0]|codegen.WIDTH_32,*raw[1:]), (*raw[:3],1,raw[4]),
                        (*raw[:4],raw[4]|1)):
                with self.assertRaises(codegen.BlockRejected):
                    codegen.compile_block([bad])
        for bad in ((*insert[:4],256<<16),(*extract[:4],256<<16),
                    (*mask[:4],1<<16),(*mem[:4],mem[4]|0x4000),
                    (*mem[:4],256<<16|mem[4]&0xffff)):
            with self.assertRaises(codegen.BlockRejected):
                codegen.compile_block([bad])

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 SSE2 oracle unavailable")
    def test_host_sse2(self):
        asm = [".text",".globl products","products:"]
        expected,data = bytearray(),bytearray()
        for vector,scalar,control in cases():
            src,out = len(data),len(expected)
            data += vector+scalar
            expected += oracle(vector,scalar,control)
            asm.extend((f"movups {src}(%rdi), %xmm9",f"mov {src+16}(%rdi), %r8",
                        f"pinsrw ${control}, %r8d, %xmm9",f"movups %xmm9, {out}(%rsi)",
                        f"pextrw ${control}, %xmm9, %r9d",f"mov %r9, {out+16}(%rsi)",
                        "pmovmskb %xmm9, %r10d",f"mov %r10, {out+24}(%rsi)",
                        f"movups {src}(%rdi), %xmm9",
                        f"pinsrw ${control}, {src+16}(%rdi), %xmm9",f"movups %xmm9, {out+32}(%rsi)"))
        asm.extend(("ret",'.section .note.GNU-stack,"",@progbits'))
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/"products.S").write_text("\n".join(asm)+"\n")
            (root/"main.c").write_text(
                '#include <stdio.h>\n'
                'extern void products(const unsigned char*, unsigned char*);\n'
                f'static unsigned char data[{len(data)}], output[{len(expected)}];\n'
                'int main(void) { if(fread(data,1,sizeof data,stdin)!=sizeof data) return 1;'
                'products(data,output); return fwrite(output,1,sizeof output,stdout)!=sizeof output; }\n')
            subprocess.run(["gcc","-march=x86-64",str(root/"main.c"),
                            str(root/"products.S"),"-o",str(root/"products")],check=True)
            result=subprocess.run([str(root/"products")],input=bytes(data),capture_output=True,check=True)
            self.assertEqual(result.stdout,bytes(expected))


if __name__ == "__main__":
    unittest.main()
