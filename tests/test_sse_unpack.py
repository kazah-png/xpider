"""SSE2 interleaving unpacks: four engines and a host oracle."""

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

CASES = ((0x60, "punpcklbw"), (0x61, "punpcklwd"),
         (0x62, "punpckldq"), (0x6C, "punpcklqdq"),
         (0x68, "punpckhbw"), (0x69, "punpckhwd"),
         (0x6A, "punpckhdq"), (0x6D, "punpckhqdq"))


def product(opcode, a, b):
    # The independent oracle works with byte slices, not integer bit shifts.
    width = {0x60: 1, 0x61: 2, 0x62: 4, 0x6C: 8,
             0x68: 1, 0x69: 2, 0x6A: 4, 0x6D: 8}[opcode]
    start = 8 if opcode in (0x68, 0x69, 0x6A, 0x6D) else 0
    return b"".join(a[i:i+width]+b[i:i+width]
                    for i in range(start, start+8, width))


def groups(opcode):
    rng = random.Random(0x660F60)
    patterns = [bytes(16), bytes([255])*16, bytes(range(16)), bytes(range(240, 256))]
    pairs = list(itertools.product(patterns, repeat=2))
    pairs += [(rng.getrandbits(128).to_bytes(16, "little"),
               rng.getrandbits(128).to_bytes(16, "little")) for _ in range(256)]
    for a, b in pairs:
        yield a, b, product(opcode, a, b)


class UnpackTests(unittest.TestCase):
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

    @unittest.skipUnless(codegen.available(), "native block emitter unavailable")
    def test_raw_unpack_ir_rejects_bad_kind_width_and_register(self):
        for kind in (8, 9, -1, False):
            with self.assertRaises(ValueError):
                codegen.xmm_unpack(kind, 0, src=1)
        raw = codegen.xmm_unpack(0, 0, src=1)
        for malformed in ((*raw[:4], 8 << 16), (*raw[:4], 9 << 16),
                          (raw[0], 16, *raw[2:]), (raw[0], raw[1], 16, *raw[3:]),
                          (raw[0] | codegen.WIDTH_32, *raw[1:]),
                          (*raw[:3], 1, raw[4])):
            with self.assertRaises(codegen.BlockRejected):
                codegen.compile_block([malformed])
        mem = codegen.xmm_unpack(2, 0, base=0)
        for malformed in ((*mem[:4], mem[4] | 0x4000),
                          (*mem[:4], mem[4] | (9 << 16))):
            with self.assertRaises(codegen.BlockRejected):
                codegen.compile_block([malformed])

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


if __name__ == "__main__":
    unittest.main()
