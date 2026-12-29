"""Raw AVX sign extraction: six forms, both prefix lengths, no vector writes."""
import platform
import random
import shutil
import struct
import sys
import unittest
from unittest.mock import patch

from tests import test_ssse3_horizontal
from tests.test_sse_compare import CODE, DATA, OUTPUT, cpu_for, select
from tests.test_sse41_extrema import backends
from tests.test_vex_permute import set_vector, vector, close
from xpider_emu.cpu import REGISTERS, UnsupportedInstruction

FORMS = tuple((pp, op, lane, size) for pp, op, lane in
              ((0, 0x50, 4), (1, 0x50, 8), (1, 0xD7, 1)) for size in (16, 32))


def encode(form, dest=9, src=15, w=0, vvvv=0, short=False, memory=False):
    pp, op, _, size = form
    low = ((~vvvv & 15) << 3) | (4 if size == 32 else 0) | pp
    r = 0 if dest >= 8 else 0x80
    b = 0 if src >= 8 else 0x20
    if short:
        assert src < 8 and w == 0
        prefix = bytes((0xC5, r | low))
    else:
        prefix = bytes((0xC4, r | 0x40 | b | 1, (w << 7) | low))
    return prefix + bytes((op, (0 if memory else 0xC0) | ((dest & 7) << 3) | (src & 7)))


def expected(form, raw):
    _, _, lane, size = form
    return sum((raw[j] // 128) * (2 ** i)
               for i, j in enumerate(range(lane - 1, size, lane)))


def samples(form):
    _, _, lane, size = form
    rng = random.Random(0x5EED)
    values = [bytes(32), b"\xFF"*32, b"\x80"*32, b"\x7f"*32]
    # Every physical bit, including both halves and non-sign payload bits.
    values += [(1 << bit).to_bytes(32, "little") for bit in range(256)]
    # Every mask when the result has at most eight lanes, and the same
    # low-byte patterns for the wider byte forms with dirty upper lanes.
    for mask in range(256):
        raw = bytearray(rng.randbytes(32))
        for i, j in enumerate(range(lane-1, size, lane)):
            if i < 8:
                raw[j] = (raw[j] & 127) | (128 if mask & (1 << i) else 0)
        values.append(bytes(raw))
    values += [rng.randbytes(32) for _ in range(64)]
    return values


def guest(form, payloads, data_base=0, out_base=0):
    code = bytearray()
    outputs = bytearray()
    for i, raw in enumerate(payloads):
        code += bytes.fromhex("c57c10b8") + struct.pack("<i", data_base+32*i)  # ymm15
        code += bytes.fromhex("49b9") + b"\xff"*8  # dirty r9
        code += encode(form, w=i & 1)
        code += bytes.fromhex("4c898a") + struct.pack("<i", out_base+8*i)
        outputs += struct.pack("<Q", expected(form, raw))
    return bytes(code), b"".join(payloads), bytes(outputs)


class VexSignMaskTests(unittest.TestCase):
    def compare_batches(self, grids):
        for backend in backends():
            for form in FORMS:
                batch = grids(form)
                for start in range(0, len(batch), 32):
                    code, data, want = guest(form, batch[start:start+32])
                    cpu = cpu_for(code+b"\xf4", data)
                    cpu.flags.update({k: True for k in cpu.flags})
                    flags = dict(cpu.flags)
                    select(cpu, backend)
                    try:
                        cpu.run(1000)
                        self.assertEqual(cpu.memory.read(OUTPUT, len(want)), want)
                        self.assertEqual(cpu.memory.read(DATA, len(data)), data)
                        self.assertEqual(vector(cpu, 15), data[-32:])
                        self.assertEqual(cpu.flags, flags)
                        if backend == "native":
                            self.assertEqual(cpu.native_runner.fallbacks, 0)
                        if backend == "jit":
                            self.assertEqual(cpu.jit_runner.fallbacks, 0)
                    finally:
                        close(cpu)

    def test_every_physical_bit_and_each_ordered_low_mask(self):
        self.compare_batches(lambda form: samples(form)[:-64])

    def test_seeded_dirty_words_and_payloads(self):
        self.compare_batches(lambda form: samples(form)[-64:])

    def test_register_index_extension_short_prefix_and_direct_jit(self):
        raw = bytes([0x80 if i%3 else 0x7f for i in range(32)])
        for backend in backends():
            for form in FORMS:
                for dest, src, w, short in ((0,0,0,True), (15,7,0,True),
                                             (15,15,1,False), (3,12,0,False),
                                             (12,3,1,False)):
                    code = encode(form,dest,src,w,short=short)
                    cpu = cpu_for(code+b"\xf4")
                    set_vector(cpu,src,raw)
                    cpu.regs[REGISTERS[dest]] = 0xffffffffffffffff
                    before = dict(cpu.regs), dict(cpu.xmm), dict(cpu.ymm_high), dict(cpu.flags)
                    select(cpu,backend)
                    try:
                        if backend == "jit":
                            with patch.object(cpu,"_step_vex",side_effect=AssertionError("redecoded VEX")):
                                cpu.run(10)
                        else:
                            cpu.run(10)
                        want = dict(before[0])
                        want[REGISTERS[dest]] = expected(form,raw)
                        self.assertEqual(cpu.regs,want)
                        self.assertEqual((dict(cpu.xmm),dict(cpu.ymm_high),cpu.flags),before[1:])
                    finally:
                        close(cpu)

    def test_raw_float_signs_including_nan_payload_and_signed_zero(self):
        patterns = [struct.pack("<8I",0,0x80000000,0x7f800000,0xff800000,
                                 0x7f800001,0xff800001,0x7fc12345,0xffc12345),
                    struct.pack("<4Q",0,0x8000000000000000,
                                0x7ff0000000000001,0xfff8000012345678)]
        self.compare_batches(lambda _: patterns)

    def test_invalid_memory_and_reserved_vvvv_do_not_touch_state(self):
        for form in FORMS:
            for backend in backends():
                variants = [encode(form,dest=9,src=0,memory=True)]
                variants += [encode(form,vvvv=i) for i in range(1,16)]
                for code in variants:
                    cpu = cpu_for(code+b"\xf4")
                    cpu.regs["rax"] = 0xdead0000
                    cpu.flags.update({k:True for k in cpu.flags})
                    before = dict(cpu.regs),dict(cpu.xmm),dict(cpu.ymm_high),dict(cpu.flags)
                    select(cpu,backend)
                    try:
                        with self.assertRaises(UnsupportedInstruction):
                            cpu.run(10)
                        self.assertEqual((cpu.regs,cpu.xmm,cpu.ymm_high,cpu.flags),before)
                    finally:
                        close(cpu)

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 oracle unavailable")
    def test_actual_hardware_executes_exact_guest_bytes(self):
        asm = [".text",".globl products","products:","mov %rdi,%rax","mov %rsi,%rdx"]
        data,want = bytearray(),bytearray()
        for form in FORMS:
            code,payload,output = guest(form,samples(form),len(data),len(want))
            data += payload
            want += output
            for i in range(0,len(code),24):
                asm.append(".byte "+",".join(str(x) for x in code[i:i+24]))
        asm.extend(("vzeroupper","ret",'.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,want,"avx2")
