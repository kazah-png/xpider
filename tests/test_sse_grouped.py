"""Legacy SSE2 grouped reductions and widened products: native blocks, register aliasing and host oracle."""

import itertools
import platform
import random
import struct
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

CASES = ((0xF4, "pmuludq"), (0xF5, "pmaddwd"), (0xF6, "psadbw"))


def product(opcode, a, b):
    if opcode == 0xF6:
        return struct.pack("<QQ", sum(abs(x-y) for x,y in zip(a[:8],b[:8])),
                           sum(abs(x-y) for x,y in zip(a[8:],b[8:])))
    if opcode == 0xF4:
        left, right = struct.unpack("<4I", a), struct.unpack("<4I", b)
        return struct.pack("<QQ", left[0]*right[0], left[2]*right[2])
    left, right = struct.unpack("<8h", a), struct.unpack("<8h", b)
    return struct.pack("<4I", *(sum(x*y for x,y in zip(left[i:i+2],right[i:i+2]))
                                % (1<<32) for i in range(0,8,2)))


def groups(opcode):
    # Independent byte, word and dword patterns, including the unique
    # PMADDWD wrap: both adjacent products are (-32768)*(-32768).
    edges = [0, 1, 0x8000, 0x7fff, 0xffff, 0x80008000, 0x80000000,
             0x7fffffff, 0xffffffff, 0x0000ffff, 0x1234fedc, 0x00ff00ff]
    patterns = [struct.pack("<4I", e, e^0xffffffff, e, (e+1)% (1<<32))
                for e in edges]
    patterns += [bytes(16), bytes([255])*16, bytes.fromhex("0080"*8),
                 bytes(range(16)), bytes(range(255,239,-1))]
    pairs = list(itertools.product(patterns, repeat=2))
    rng = random.Random(0x66F4)
    pairs += [(rng.getrandbits(128).to_bytes(16,"little"),
               rng.getrandbits(128).to_bytes(16,"little")) for _ in range(512)]
    for a,b in pairs:
        yield a,b,product(opcode,a,b)


class GroupedArithmeticTests(unittest.TestCase):
    def check_backend(self, backend):
        for opcode, mnemonic in CASES:
            cases = list(groups(opcode))
            for start in range(0, len(cases), 64):
                batch = cases[start:start+64]
                data = b"".join(a + b for a, b, _ in batch)
                cpu = cpu_for(guest_program(opcode, batch), data)
                flags = dict(cpu.flags)
                select(cpu, backend)
                try:
                    steps = len(batch) * 9 + 1
                    self.assertEqual(cpu.run(1000), steps)
                    expected = b"".join(c * 2 + product(opcode, b, b) for _, b, c in batch)
                    self.assertEqual(cpu.memory.read(OUTPUT, len(expected)), expected,
                                     (backend, mnemonic, start))
                    self.assertEqual(cpu.flags, flags)
                    self.assertEqual((cpu.ymm_high[9], cpu.ymm_high[15]), (HIGH, HIGH))
                    if backend == "jit":
                        self.assertEqual(cpu.jit_runner.fallbacks, 0)
                    elif backend == "native":
                        self.assertEqual(cpu.native_runner.fallbacks, 0)
                    elif backend == "block":
                        self.assertEqual(cpu.native_runner.fallbacks, 1)
                        self.assertEqual(cpu.native_runner.executed, steps - 1)
                finally:
                    if cpu.native_runner is not None:
                        cpu.native_runner.close()

    def test_interpreter_and_python_jit(self):
        for backend in ("interpreter", "jit"):
            self.check_backend(backend)

    @unittest.skipIf(load_library() is None, "native core not built")
    def test_native(self):
        self.check_backend("native")

    @unittest.skipUnless(codegen.available(), "native block emitter unavailable")
    def test_blocks(self):
        self.check_backend("block")

    def test_rip_relative_and_scaled_index(self):
        # Both forms use XMM9, while the SIB uses extended R8 as an index.
        for opcode, name in CASES:
            a, b, expected = next(itertools.islice(groups(opcode), 17, None))
            rip_disp = DATA - (CODE + 9)
            rip_relative = bytes((0x66, 0x4C, 0x0F, opcode, 0x0D)) + rip_disp.to_bytes(4, "little")
            sib = bytes((0x66, 0x4E, 0x0F, opcode, 0x4C, 0x80, 0x10))
            for backend in ("interpreter", "jit", "native", "block"):
                if backend == "native" and load_library() is None:
                    continue
                if backend == "block" and not codegen.available():
                    continue
                for code, pad in ((rip_relative, 0), (sib, 28)):
                    cpu = cpu_for(code + b"\xf4", bytes(pad) + b)
                    cpu.regs["r8"] = 3
                    cpu.xmm["xmm9"] = int.from_bytes(a, "little")
                    select(cpu, backend)
                    try:
                        self.assertEqual(cpu.run(10), 2)
                        self.assertEqual(cpu.xmm["xmm9"].to_bytes(16, "little"),
                                         expected, (backend, name, pad))
                    finally:
                        if cpu.native_runner is not None:
                            cpu.native_runner.close()

    def test_prefix_and_memory_faults_leave_destination_unchanged(self):
        for opcode, _ in CASES:
            for prefix in (b"", b"\xf2", b"\xf3", b"\x66"):
                code = prefix + bytes((0x44, 0x0F, opcode, 0x08, 0xF4))
                error = MemoryFault if prefix == b"\x66" else UnsupportedInstruction
                for backend in ("interpreter", "jit", "native", "block"):
                    if backend == "native" and load_library() is None:
                        continue
                    if backend == "block" and not codegen.available():
                        continue
                    cpu = cpu_for(code, bytes(15), 15)
                    cpu.xmm["xmm9"] = HIGH
                    flags = dict(cpu.flags)
                    select(cpu, backend)
                    try:
                        with self.assertRaises(error):
                            cpu.run(10)
                        self.assertEqual(cpu.xmm["xmm9"], HIGH)
                        self.assertEqual(cpu.ymm_high[9], HIGH)
                        self.assertEqual(cpu.flags, flags)
                    finally:
                        if cpu.native_runner is not None:
                            cpu.native_runner.close()

    def test_vex_madd_wrap_in_both_widths_and_memory_forms(self):
        left = bytes.fromhex("0080"*8 + "00800080ff7fff7f0100ffff0200feff")
        right = bytes.fromhex("0080"*8 + "00800080ff7fff7fffffffff03000400")
        expected = product(0xF5,left[:16],right[:16]) + product(0xF5,left[16:],right[16:])
        for width in (16,32):
            for memory_form in (False,True):
                for backend in ("interpreter","jit","native","block"):
                    if backend == "native" and load_library() is None:
                        continue
                    if backend == "block" and not codegen.available():
                        continue
                    # VEX.NDS.66.0F: destination xmm/ymm0, source1 xmm/ymm1,
                    # source2 xmm/ymm2 or [rax]. Preserve input vectors.
                    code = bytes((0xC5,0xF1 if width==16 else 0xF5,0xF5,
                                  0x00 if memory_form else 0xC2,0xF4))
                    cpu = cpu_for(code,right)
                    for index, value in ((1,left),(2,right)):
                        cpu.xmm[f"xmm{index}"] = int.from_bytes(value[:16],"little")
                        cpu.ymm_high[index] = int.from_bytes(value[16:],"little")
                    cpu.ymm_high[0] = HIGH
                    flags = dict(cpu.flags)
                    select(cpu,backend)
                    try:
                        self.assertEqual(cpu.run(10),2)
                        result = cpu.xmm["xmm0"].to_bytes(16,"little") + cpu.ymm_high[0].to_bytes(16,"little")
                        self.assertEqual(result, expected if width==32 else expected[:16]+bytes(16),
                                         (width,memory_form,backend))
                        self.assertEqual(cpu.flags, flags)
                    finally:
                        if cpu.native_runner is not None:
                            cpu.native_runner.close()

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64", "amd64") and
                         shutil.which("gcc"), "GNU x86-64 SSE2 oracle unavailable")
    def test_host_sse2(self):
        asm = [".text", ".globl products", "products:"]
        expected, data = bytearray(), bytearray()
        for opcode, mnemonic in CASES:
            for a, b, result in groups(opcode):
                at, out = len(data), len(expected)
                data += a + b
                expected += result * 2 + product(opcode, b, b)
                asm.extend((f"movups {at}(%rdi), %xmm9", f"movups {at+16}(%rdi), %xmm15",
                            f"{mnemonic} %xmm15, %xmm9", f"movups %xmm9, {out}(%rsi)",
                            f"movups {at}(%rdi), %xmm9", f"{mnemonic} {at+16}(%rdi), %xmm9",
                            f"movups %xmm9, {out+16}(%rsi)",
                            f"{mnemonic} %xmm15, %xmm15", f"movups %xmm15, {out+32}(%rsi)"))
        asm.extend(("ret", '.section .note.GNU-stack,"",@progbits'))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "products.S").write_text("\n".join(asm) + "\n")
            (root / "main.c").write_text(
                '#include <stdio.h>\n'
                'extern void products(const unsigned char*, unsigned char*);\n'
                f'_Alignas(16) static unsigned char data[{len(data)}];\n'
                f'static unsigned char output[{len(expected)}];\n'
                'int main(void) { if (fread(data,1,sizeof data,stdin)!=sizeof data) return 1;'
                ' products(data,output); return fwrite(output,1,sizeof output,stdout)!=sizeof output; }\n')
            subprocess.run(["gcc", "-march=x86-64", str(root / "main.c"),
                            str(root / "products.S"), "-o", str(root / "products")], check=True)
            result = subprocess.run([str(root / "products")], input=bytes(data),
                                    capture_output=True, check=True)
        self.assertEqual(result.stdout, bytes(expected))

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64", "amd64") and
                         shutil.which("gcc"), "GNU x86-64 AVX2 oracle unavailable")
    def test_host_vex_madd(self):
        left = bytes.fromhex("0080"*8 + "00800080ff7fff7f0100ffff0200feff")
        right = bytes.fromhex("0080"*8 + "00800080ff7fff7fffffffff03000400")
        expected = product(0xF5,left[:16],right[:16]) + product(0xF5,left[16:],right[16:])
        asm = r"""
.text
.globl madd
madd:
    vmovups (%rdi), %ymm1
    vmovups 32(%rdi), %ymm2
    vpmaddwd %xmm2, %xmm1, %xmm0
    vmovups %ymm0, (%rsi)
    vpmaddwd 32(%rdi), %xmm1, %xmm0
    vmovups %ymm0, 32(%rsi)
    vpmaddwd %ymm2, %ymm1, %ymm0
    vmovups %ymm0, 64(%rsi)
    vpmaddwd 32(%rdi), %ymm1, %ymm0
    vmovups %ymm0, 96(%rsi)
    vzeroupper
    ret
.section .note.GNU-stack,"",@progbits
"""
        harness = r"""
#include <stdio.h>
extern void madd(const unsigned char*, unsigned char*);
int main(void) {
    if (!__builtin_cpu_supports("avx2")) return 77;
    unsigned char input[64], output[128];
    if (fread(input,1,sizeof input,stdin)!=sizeof input) return 1;
    madd(input,output);
    return fwrite(output,1,sizeof output,stdout)!=sizeof output;
}
"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "madd.S").write_text(asm)
            (root / "main.c").write_text(harness)
            subprocess.run(["gcc", "-march=x86-64", str(root / "main.c"),
                            str(root / "madd.S"), "-o", str(root / "madd")], check=True)
            result = subprocess.run([str(root / "madd")], input=left+right,
                                    capture_output=True)
            if result.returncode == 77:
                self.skipTest("host AVX2 unavailable")
            self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, (expected[:16]+bytes(16))*2 + expected*2)


if __name__ == "__main__":
    unittest.main()
