"""All twelve SSE4.1 sign/zero-extending moves and both VEX widths."""

import platform
import random
import shutil
import struct
import sys
import unittest

from tests.test_sse_compare import CODE, DATA, OUTPUT, HIGH, cpu_for, select
from tests.test_sse41_extrema import backends
from tests import test_ssse3_horizontal
from xpider_emu import codegen
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault
from xpider_emu.native import load_library

FORMS = tuple((base+i, source, target, base==0x20, name+suffix)
              for base, name in ((0x20, "pmovsx"), (0x30, "pmovzx"))
              for i, (source, target, suffix) in enumerate((
                  (8, 16, "bw"), (8, 32, "bd"), (8, 64, "bq"),
                  (16, 32, "wd"), (16, 64, "wq"), (32, 64, "dq"))))


def result(form, source, width=16):
    _, src, dst, signed, _ = form
    src_bytes, dst_bytes = src//8, dst//8
    return b"".join(int.from_bytes(source[i*src_bytes:(i+1)*src_bytes], "little", signed=signed)
                    .to_bytes(dst_bytes, "little", signed=signed)
                    for i in range(width//dst_bytes))


def vectors(src_bits):
    rng = random.Random(16000+src_bits)
    step = src_bits//8
    sign = 1 << (src_bits-1)
    edges = [0, 1, 2, sign-2, sign-1, sign, sign+1, 2*sign-2, 2*sign-1]
    directed = [b"".join(edges[(i+j*5) % len(edges)].to_bytes(step, "little")
                         for j in range(32//step)) for i in range(16)]
    return directed + [rng.randbytes(32) for _ in range(48)]


def legacy_program(form, count):
    op = form[0]
    code = bytearray()
    for i in range(count):
        disp = struct.pack("<I", i*16)
        code += bytes.fromhex("440f10b8") + disp                  # movups xmm15,[rax+i]
        code += bytes((0x66, 0x45, 0x0f, 0x38, op, 0xcf))       # xmm9,xmm15
        code += bytes.fromhex("440f118a") + struct.pack("<I", i*48)
        code += bytes((0x66, 0x44, 0x0f, 0x38, op, 0x88))+disp  # xmm9,[rax+i]
        code += bytes.fromhex("440f118a") + struct.pack("<I", i*48+16)
        code += bytes((0x66, 0x45, 0x0f, 0x38, op, 0xff))       # xmm15,xmm15
        code += bytes.fromhex("440f11ba") + struct.pack("<I", i*48+32)
    return bytes(code)+b"\xf4"


def vex_program(form, count, width):
    op, prefix = form[0], 0x79 if width==16 else 0x7d
    code = bytearray()
    for i in range(count):
        disp = struct.pack("<I", i*32)
        code += bytes.fromhex("c5fc1088") + disp                 # vmovups ymm1,[rax+i]
        code += bytes((0xc4, 0xe2, prefix, op, 0xc1))            # xmm/ymm0,xmm1
        code += bytes.fromhex("c5fc1182") + struct.pack("<I", i*96)
        code += bytes((0xc4, 0xe2, prefix, op, 0x80))+disp       # xmm/ymm0,[rax+i]
        code += bytes.fromhex("c5fc1182") + struct.pack("<I", i*96+32)
        code += bytes((0xc4, 0xe2, prefix, op, 0xc9))            # xmm/ymm1,xmm1
        code += bytes.fromhex("c5fc118a") + struct.pack("<I", i*96+64)
    return bytes(code)+b"\xf4"


class WidenTests(unittest.TestCase):
    def check_legacy(self, backend, form, batch):
        data = b"".join(v[:16] for v in batch)
        expected = b"".join(result(form, v)*3 for v in batch)
        cpu = cpu_for(legacy_program(form, len(batch)), data)
        flags = dict(cpu.flags)
        select(cpu, backend)
        try:
            steps = 7*len(batch)+1
            self.assertEqual(cpu.run(1000), steps)
            self.assertEqual(cpu.memory.read(OUTPUT, len(expected)), expected, (backend, form))
            self.assertEqual(cpu.flags, flags)
            self.assertEqual((cpu.ymm_high[9], cpu.ymm_high[15]), (HIGH, HIGH))
            if backend=="jit": self.assertEqual(cpu.jit_runner.fallbacks, 0)
            elif backend=="native": self.assertEqual(cpu.native_runner.fallbacks, 0)
            elif backend=="block":
                self.assertEqual(cpu.native_runner.fallbacks, 1)
                self.assertEqual(cpu.native_runner.executed, steps-1)
        finally:
            if cpu.native_runner is not None: cpu.native_runner.close()

    def check_vex(self, backend, form, batch, width):
        expected = b"".join((result(form, v, width)+bytes(32-width))*3 for v in batch)
        cpu = cpu_for(vex_program(form, len(batch), width), b"".join(batch))
        flags = dict(cpu.flags)
        select(cpu, backend)
        try:
            self.assertEqual(cpu.run(1000), 7*len(batch)+1)
            self.assertEqual(cpu.memory.read(OUTPUT, len(expected)), expected, (backend, form, width))
            self.assertEqual(cpu.flags, flags)
            if backend=="jit": self.assertEqual(cpu.jit_runner.fallbacks, 0)
            elif backend=="native": self.assertEqual(cpu.native_runner.fallbacks, 0)
        finally:
            if cpu.native_runner is not None: cpu.native_runner.close()

    def test_all_legacy_forms_all_engines(self):
        for backend in backends():
            for form in FORMS:
                self.check_legacy(backend, form, vectors(form[1]))

    def test_both_vex_widths_all_engines(self):
        for backend in backends():
            for form in FORMS:
                batch = vectors(form[1])
                for width in (16, 32):
                    for i in range(0, len(batch), 32):
                        self.check_vex(backend, form, batch[i:i+32], width)

    def test_every_byte_pattern_through_narrowest_lane_group(self):
        batch = [bytes((i, i+1))+bytes(range(2, 32)) for i in range(0, 256, 2)]
        for backend in backends():
            for form in (FORMS[2], FORMS[8]):
                for i in range(0, len(batch), 64):
                    self.check_legacy(backend, form, batch[i:i+64])
                for width in (16, 32):
                    for i in range(0, len(batch), 32):
                        self.check_vex(backend, form, batch[i:i+32], width)

    def test_exact_unaligned_rip_and_sib_memory_spans_and_faults(self):
        source = vectors(8)[17]
        for form in FORMS:
            op, src, dst, _, _ = form
            for width in (0, 16, 32):
                size = (width or 16)*src//dst
                if width==0:
                    rip_start = bytes((0x66, 0x4c, 0x0f, 0x38, op, 0x0d))
                    sib = bytes((0x66, 0x4e, 0x0f, 0x38, op, 0x4c, 0x80, 0x10))
                else:
                    # W is ignored. Check high destination and high SIB index.
                    prefix = 0xf9 if width==16 else 0xfd
                    rip_start = bytes((0xc4, 0x62, prefix, op, 0x0d))
                    sib = bytes((0xc4, 0x22, prefix, op, 0x4c, 0x80, 0x10))
                rip = rip_start+struct.pack("<i", DATA+3-(CODE+len(rip_start)+4))
                for backend in backends():
                    for code, pad in ((rip, 3), (sib, 28)):
                        for missing in (0, 1):
                            cpu = cpu_for(code+b"\xf4", bytes(pad)+source[:size-missing],
                                          pad+size-missing)
                            cpu.regs["r8"] = 3
                            cpu.xmm["xmm9"] = HIGH
                            cpu.ymm_high[9] = HIGH
                            flags = dict(cpu.flags)
                            select(cpu, backend)
                            try:
                                if missing:
                                    with self.assertRaises(MemoryFault): cpu.run(10)
                                    want = HIGH.to_bytes(16, "little")*2
                                else:
                                    self.assertEqual(cpu.run(10), 2)
                                    widened = result(form, source, width or 16)
                                    want = widened+(HIGH.to_bytes(16, "little") if not width
                                                    else bytes(32-width))
                                self.assertEqual(cpu.xmm["xmm9"].to_bytes(16, "little")
                                                 +cpu.ymm_high[9].to_bytes(16, "little"), want,
                                                 (backend, form, width, pad, missing))
                                self.assertEqual(cpu.flags, flags)
                            finally:
                                if cpu.native_runner is not None: cpu.native_runner.close()

    def test_reserved_vex_vvvv_rejected_before_memory_access(self):
        for backend in backends():
            for op, *_ in FORMS:
                for width_bit in (0, 4):
                    for decoded in range(1, 16):
                        prefix = ((~decoded & 15)<<3)|width_bit|1
                        cpu = cpu_for(bytes((0xc4, 0xe2, prefix, op, 0x08, 0xf4)), b"x")
                        cpu.regs["rax"] = 0xdead0000
                        cpu.xmm["xmm1"] = HIGH
                        cpu.ymm_high[1] = HIGH
                        flags = dict(cpu.flags)
                        select(cpu, backend)
                        try:
                            with self.assertRaises(UnsupportedInstruction): cpu.run(10)
                            self.assertEqual(cpu.xmm["xmm1"], HIGH)
                            self.assertEqual(cpu.ymm_high[1], HIGH)
                            self.assertEqual(cpu.flags, flags)
                        finally:
                            if cpu.native_runner is not None: cpu.native_runner.close()

    @unittest.skipUnless(codegen.available(), "native block emitter unavailable")
    def test_strict_widen_operation_kind_and_address_fields(self):
        for kind in range(160, 172):
            raw = codegen.xmm_alu(kind, 9, src=15)
            mem = codegen.xmm_alu(kind, 9, base=0)
            for bad in ((*raw[:4], 142<<16), (*raw[:4], 159<<16), (*raw[:4], 172<<16),
                        (*raw[:4], 176<<16), (*raw[:4], 257<<16), (raw[0], 16, *raw[2:]),
                        (raw[0], raw[1], 16, *raw[3:]), (raw[0]|codegen.WIDTH_32, *raw[1:]),
                        (*raw[:3], 1, raw[4]), (*mem[:4], mem[4]|0x4000)):
                with self.assertRaises(codegen.BlockRejected): codegen.compile_block([bad])

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64", "amd64") and
                         shutil.which("gcc"), "GNU x86-64 SSE4.1 oracle unavailable")
    def test_host_sse41(self):
        asm = [".text", ".globl products", "products:"]
        data, expected = bytearray(), bytearray()
        for form in FORMS:
            mnemonic = form[-1]
            for source in vectors(form[1]):
                at, out = len(data), len(expected)
                data += source[:16]
                expected += result(form, source)*3
                asm.extend((f"movups {at}(%rdi), %xmm15",
                            f"{mnemonic} %xmm15, %xmm9", f"movups %xmm9, {out}(%rsi)",
                            f"{mnemonic} {at}(%rdi), %xmm9", f"movups %xmm9, {out+16}(%rsi)",
                            f"{mnemonic} %xmm15, %xmm15", f"movups %xmm15, {out+32}(%rsi)"))
        asm.extend(("ret", '.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self, asm, data, expected, "sse4.1")

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64", "amd64") and
                         shutil.which("gcc"), "GNU x86-64 AVX2 oracle unavailable")
    def test_host_avx2(self):
        asm = [".text", ".globl products", "products:"]
        data, expected = bytearray(), bytearray()
        for form in FORMS:
            mnemonic = "v"+form[-1]
            for width, dest in ((16, "xmm"), (32, "ymm")):
                for source in vectors(form[1]):
                    at, out = len(data), len(expected)
                    data += source
                    expected += (result(form, source, width)+bytes(32-width))*3
                    asm.extend((f"vmovups {at}(%rdi), %ymm1",
                                f"{mnemonic} %xmm1, %{dest}0", f"vmovups %ymm0, {out}(%rsi)",
                                f"{mnemonic} {at}(%rdi), %{dest}0", f"vmovups %ymm0, {out+32}(%rsi)",
                                f"{mnemonic} %xmm1, %{dest}1", f"vmovups %ymm1, {out+64}(%rsi)"))
        asm.extend(("vzeroupper", "ret", '.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self, asm, data, expected, "avx2")
