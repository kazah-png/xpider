"""SSE2 saturating byte and word arithmetic across four engines and host CPU."""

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

CASES = ((0xEC, "paddsb"), (0xED, "paddsw"),
         (0xDC, "paddusb"), (0xDD, "paddusw"),
         (0xE8, "psubsb"), (0xE9, "psubsw"),
         (0xD8, "psubusb"), (0xD9, "psubusw"))


def product(opcode, a, b):
    # Decode signedness using byte conversions; clamp as mathematical ints.
    width = 2 if opcode & 1 else 1
    signed = opcode in (0xEC, 0xED, 0xE8, 0xE9)
    add = opcode in (0xEC, 0xED, 0xDC, 0xDD)
    high = (1 << (width * 8 - int(signed))) - 1
    low = -high - 1 if signed else 0
    out = bytearray()
    for i in range(0, 16, width):
        x = int.from_bytes(a[i:i+width], "little", signed=signed)
        y = int.from_bytes(b[i:i+width], "little", signed=signed)
        z = x + y if add else x - y
        z = min(high, max(low, z))
        out += z.to_bytes(width, "little", signed=signed)
    return bytes(out)


def groups(opcode):
    width = 2 if opcode & 1 else 1
    if width == 1:
        # Every ordered pair of byte values, grouped into packed operands.
        pairs = list(itertools.product(range(256), repeat=2))
    else:
        edge = (0, 1, 2, 255, 256, 257, 32766, 32767, 32768, 32769, 65534, 65535)
        pairs = list(itertools.product(edge, repeat=2))
        rng = random.Random(0x66D8)
        pairs += [(rng.randrange(65536), rng.randrange(65536)) for _ in range(1024)]
    lanes = 16 // width
    pairs += [(0, 0)] * (-len(pairs) % lanes)
    for i in range(0, len(pairs), lanes):
        group = pairs[i:i+lanes]
        a = b"".join(x.to_bytes(width, "little") for x, _ in group)
        b = b"".join(y.to_bytes(width, "little") for _, y in group)
        yield a, b, product(opcode, a, b)


class SaturatingArithmeticTests(unittest.TestCase):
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
    def test_raw_saturation_ir_rejects_bad_fields(self):
        raw = codegen.xmm_alu(64, 0, src=1)
        for malformed in ((*raw[:4], 104 << 16), (*raw[:4], 80 << 16),
                          (raw[0], 16, *raw[2:]), (raw[0], raw[1], 16, *raw[3:]),
                          (raw[0] | codegen.WIDTH_32, *raw[1:]),
                          (*raw[:3], 1, raw[4])):
            with self.assertRaises(codegen.BlockRejected):
                codegen.compile_block([malformed])
        mem = codegen.xmm_alu(71, 0, base=0)
        for malformed in ((*mem[:4], mem[4] | 0x4000),
                          (*mem[:4], 87 << 16)):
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
