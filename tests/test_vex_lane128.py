"""Whole-lane AVX/AVX2 transfers, exact public bytes and bounded operands."""
import platform
import random
import shutil
import struct
import sys
import unittest

from tests import test_ssse3_horizontal
from tests.test_sse_compare import CODE, DATA, OUTPUT, cpu_for, select
from tests.test_sse41_extrema import backends
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault

FORMS = (0x06, 0x18, 0x19, 0x38, 0x39, 0x46)
EXTRACT = (0x19, 0x39)
INSERT = (0x18, 0x38)


def insn(op, ctrl, mem=False, offset=0, *, first=8, alias=False):
    p = 0x7d if op in EXTRACT else ((~first & 15) << 3) | 5
    raw = bytes((0xc4, 0x63 if mem else 0x43, p, op))
    if mem:
        return raw + bytes((0x8a if op in EXTRACT else 0x88,)) + struct.pack("<i", offset) + bytes((ctrl,))
    return raw + bytes((0xc9 if alias else 0xcf, ctrl))


def oracle(op, ctrl, left, source):
    if op in EXTRACT:
        return left[16*(ctrl & 1):16*(ctrl & 1)+16]
    if op in INSERT:
        return left[:16] + source[:16] if ctrl & 1 else source[:16] + left[16:]
    lanes = (left[:16], left[16:], source[:16], source[16:])
    return b"".join(bytes(16) if c & 8 else lanes[c & 3] for c in (ctrl, ctrl >> 4))


def cases(seeded=False):
    if not seeded:
        return [(bytes(range(32)), bytes(range(128, 160)), n) for n in range(256)]
    r = random.Random(0x1280646)
    return [(r.randbytes(32), r.randbytes(32), r.randrange(256)) for _ in range(64)]


def program(op, batch, base=0, out_base=0):
    data = bytearray()
    code = bytearray()
    want = bytearray()
    for left, source, ctrl in batch:
        a, b = base+len(data), base+len(data)+32
        data += left+source
        for mem in (False, True):
            output = out_base + len(want)
            code += bytes.fromhex("c57c1088") + struct.pack("<i", a)  # ymm9
            code += bytes.fromhex("c57c1080") + struct.pack("<i", a)  # ymm8
            code += bytes.fromhex("c57c10b8") + struct.pack("<i", b)  # ymm15
            code += insn(op, ctrl, mem, output if op in EXTRACT else b)
            result = oracle(op, ctrl, left, source)
            if op in EXTRACT:
                if not mem:
                    code += bytes.fromhex("c57c11ba") + struct.pack("<i", output)
                    result += bytes(16)
            else:
                code += bytes.fromhex("c57c118a") + struct.pack("<i", output)
            want += result
    return bytes(code), bytes(data), bytes(want)


def set_vector(cpu, index, raw):
    cpu.xmm[f"xmm{index}"] = int.from_bytes(raw[:16], "little")
    cpu.ymm_high[index] = int.from_bytes(raw[16:], "little")


def vector(cpu, index):
    return cpu.xmm[f"xmm{index}"].to_bytes(16, "little") + cpu.ymm_high[index].to_bytes(16, "little")


def close(cpu):
    if cpu.native_runner is not None:
        cpu.native_runner.close()


class VexLane128Tests(unittest.TestCase):
    def compare(self, seeded):
        batch = cases(seeded)
        for backend in backends():
            for op in FORMS:
                for start in range(0, len(batch), 32):
                    code, data, want = program(op, batch[start:start+32])
                    cpu = cpu_for(code+b"\xf4", data)
                    flags = dict(cpu.flags)
                    select(cpu, backend)
                    try:
                        cpu.run(1000)
                        self.assertEqual(cpu.memory.read(OUTPUT, len(want)), want, (backend, op, start))
                        self.assertEqual(cpu.flags, flags)
                        self.assertEqual(cpu.memory.read(DATA, len(data)), data)
                        if backend == "jit":
                            self.assertEqual(cpu.jit_runner.fallbacks, 0)
                        if backend == "native":
                            self.assertEqual(cpu.native_runner.fallbacks, 0)
                    finally:
                        close(cpu)

    def test_all_controls_register_and_memory(self):
        self.compare(False)

    def test_seeded_raw_values(self):
        self.compare(True)

    def test_destination_and_all_source_aliases(self):
        left, source, _ = cases()[0]
        for backend in backends():
            for op in FORMS:
                for ctrl in range(256):
                    for first in ((8,) if op in EXTRACT else (8, 9)):
                        cpu = cpu_for(insn(op, ctrl, first=first, alias=True)+b"\xf4")
                        set_vector(cpu, 8, left)
                        set_vector(cpu, 9, source)
                        flags = dict(cpu.flags)
                        select(cpu, backend)
                        try:
                            cpu.run(10)
                            want = oracle(op, ctrl, source if first == 9 or op in EXTRACT else left, source)
                            self.assertEqual(vector(cpu, 9), want + (bytes(16) if op in EXTRACT else b""))
                            self.assertEqual(vector(cpu, 8), left)
                            self.assertEqual(cpu.flags, flags)
                        finally:
                            close(cpu)

    def test_exact_unaligned_rip_relative_and_fault_atomicity(self):
        left, source, _ = cases()[0]
        for op in FORMS:
            n = 16 if op in EXTRACT + INSERT else 32
            ctrl = 0xff  # permute zeros both halves but still reads the source
            address = DATA + 17
            prefix = insn(op, ctrl, True)[:-6]+b"\x0d"
            code = prefix+struct.pack("<i", address-(CODE+len(prefix)+5))+bytes((ctrl,))+b"\xf4"
            for mode in ("exact", "short", "split", "permission"):
                for backend in backends():
                    cpu = cpu_for(code, b"", 1)
                    cpu.memory.unmap(DATA, 1)
                    access = "rw" if op in EXTRACT else "r"
                    if mode == "split":
                        cpu.memory.map(address, n//2, access, source[:n//2])
                        cpu.memory.map(address+n//2, n//2, access, source[n//2:n])
                    else:
                        count = n-1 if mode == "short" else n
                        perm = ("r" if op in EXTRACT else "x") if mode == "permission" else access
                        cpu.memory.map(address, count, perm, source[:count])
                    set_vector(cpu, 8, source)
                    set_vector(cpu, 9, left)
                    flags = dict(cpu.flags)
                    select(cpu, backend)
                    try:
                        if mode == "exact":
                            cpu.run(10)
                            want = oracle(op, ctrl, left if op in EXTRACT else source, source)
                            if op in EXTRACT:
                                self.assertEqual(cpu.memory.read(address, n), want)
                                self.assertEqual(vector(cpu, 9), left)
                            else:
                                self.assertEqual(vector(cpu, 9), want)
                                self.assertEqual(cpu.memory.read(address, n), source[:n])
                        else:
                            with self.assertRaises(MemoryFault):
                                cpu.run(10)
                            self.assertEqual(vector(cpu, 9), left)
                            if mode != "permission" or op in EXTRACT:
                                for off, count in ([(0, n//2), (n//2, n//2)] if mode == "split"
                                                   else [(0, n-1 if mode == "short" else n)]):
                                    self.assertEqual(cpu.memory.read(address+off, count), source[off:off+count])
                        self.assertEqual(vector(cpu, 8), source)
                        self.assertEqual(cpu.flags, flags)
                    finally:
                        close(cpu)

    def test_reserved_fields(self):
        for op in FORMS:
            raw = insn(op, 0xff)
            invalid = [raw[:2]+bytes((raw[2] & ~4,))+raw[3:],
                       raw[:2]+bytes((raw[2] | 0x80,))+raw[3:],
                       raw[:2]+bytes((raw[2] & ~3,))+raw[3:]]
            if op in EXTRACT:
                invalid.append(raw[:2]+bytes((raw[2] ^ 8,))+raw[3:])
            for code in invalid:
                for backend in backends():
                    cpu = cpu_for(code+b"\xf4")
                    before = (vector(cpu, 9), vector(cpu, 15), dict(cpu.flags))
                    select(cpu, backend)
                    try:
                        with self.assertRaises(UnsupportedInstruction):
                            cpu.run(10)
                        self.assertEqual((vector(cpu, 9), vector(cpu, 15), cpu.flags), before)
                    finally:
                        close(cpu)

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64", "amd64") and
                         shutil.which("gcc"), "GNU x86-64 oracle unavailable")
    def test_hardware_exact_bytes_all_controls(self):
        asm = [".text", ".globl products", "products:", "mov %rdi,%rax", "mov %rsi,%rdx"]
        data = bytearray()
        want = bytearray()
        for op in FORMS:
            code, payload, result = program(op, cases()+cases(True), len(data), len(want))
            data += payload
            want += result
            for off in range(0, len(code), 24):
                asm.append(".byte "+",".join(str(x) for x in code[off:off+24]))
        asm.extend(("vzeroupper", "ret", '.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self, asm, data, want, "avx2")
