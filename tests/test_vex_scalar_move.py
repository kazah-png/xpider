"""Raw scalar AVX transfer semantics across all execution selections."""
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
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault


def insn(width, opcode, reg, rm, first, *, mem=False, offset=0, w=0, l=0):
    pp = 2 if width == 32 else 3
    r = 0 if reg >= 8 else 0x80
    b = 0 if rm >= 8 and not mem else 0x20
    prefix = bytes((0xc4, r | 0x40 | b | 1,
                    (w << 7) | ((~first & 15) << 3) | (l << 2) | pp, opcode))
    if mem:
        return prefix + bytes((0x80 | ((reg & 7) << 3) | rm,)) + struct.pack("<i", offset)
    return prefix + bytes((0xc0 | ((reg & 7) << 3) | (rm & 7),))


def cases(width):
    rng = random.Random(9010 + width)
    n = width // 8
    for i in range(320):
        raw = (i if i < 256 else rng.getrandbits(width)).to_bytes(n, "little")
        yield rng.randbytes(32), raw + rng.randbytes(32-n)


def program(width, batch, base=0, out_base=0):
    code, data, want = bytearray(), bytearray(), bytearray()
    n = width // 8
    for i, (left, right) in enumerate(batch):
        a, b = base + len(data), base + len(data) + 32
        data += left + right
        for op, mem in ((0x10, False), (0x11, False), (0x10, True), (0x11, True)):
            code += bytes.fromhex("c57c1080") + struct.pack("<i", a)  # ymm8
            code += bytes.fromhex("c57c1088") + struct.pack("<i", a)  # ymm9 dirty
            code += bytes.fromhex("c57c10b8") + struct.pack("<i", b)  # ymm15
            out = out_base + len(want)
            if mem and op == 0x11:
                code += insn(width, op, 15, 2, 0, mem=True, offset=out, w=i%2)
                want += right[:n] + bytes(32-n)
            else:
                if mem:
                    code += insn(width, op, 9, 0, 0, mem=True, offset=b, w=i%2)
                    want += right[:n] + bytes(32-n)
                else:
                    reg, rm = (9, 15) if op == 0x10 else (15, 9)
                    code += insn(width, op, reg, rm, 8, w=i%2)
                    want += right[:n] + left[n:16] + bytes(16)
                code += bytes.fromhex("c57c118a") + struct.pack("<i", out)
    return bytes(code), bytes(data), bytes(want)


class ScalarMoveTests(unittest.TestCase):
    def compare_batches(self, start, end):
        for width in (32, 64):
            batch = list(cases(width))[start:end]
            for i in range(0, len(batch), 16):
                code, data, want = program(width, batch[i:i+16])
                for backend in backends():
                    cpu = cpu_for(code+b"\xf4", data)
                    flags = dict(cpu.flags); select(cpu, backend)
                    try:
                        cpu.run(1000)
                        self.assertEqual(cpu.memory.read(OUTPUT, len(want)), want)
                        self.assertEqual(vector(cpu, 8), data[-64:-32])
                        self.assertEqual(vector(cpu, 15), data[-32:])
                        self.assertEqual(cpu.flags, flags)
                        if backend == "jit":
                            self.assertEqual(cpu.jit_runner.fallbacks, 0)
                        if backend == "native":
                            self.assertEqual(cpu.native_runner.fallbacks, 0)
                    finally:
                        close(cpu)

    def test_every_low_byte_pattern(self):
        self.compare_batches(0, 256)

    def test_seeded_raw_words(self):
        self.compare_batches(256, 320)

    def test_aliases_and_independent_decoded_handler(self):
        for width in (32, 64):
            n = width//8
            for op in (0x10, 0x11):
                for dest, first, src in ((9,8,15),(8,8,15),(15,8,15),(8,8,8),(3,12,4)):
                    reg, rm = (dest,src) if op == 0x10 else (src,dest)
                    for backend in backends():
                        cpu = cpu_for(insn(width,op,reg,rm,first)+b"\xf4")
                        for i in {dest,first,src}:
                            set_vector(cpu,i,bytes((i*13+j)%256 for j in range(32)))
                        before = {i: vector(cpu,i) for i in range(16)}
                        expected = before[src][:n]+before[first][n:16]+bytes(16)
                        flags = dict(cpu.flags); select(cpu,backend)
                        try:
                            if backend == "jit":
                                with patch.object(cpu,"_step_vex",side_effect=AssertionError("redecode")):
                                    cpu.run(10)
                            else:
                                cpu.run(10)
                            before[dest] = expected
                            self.assertEqual({i:vector(cpu,i) for i in range(16)},before)
                            self.assertEqual(cpu.flags,flags)
                        finally:
                            close(cpu)

    def test_exact_unaligned_rip_and_sib_load_store_and_faults(self):
        address = DATA + 17
        for width in (32,64):
            n = width//8
            raw = bytes(range(1,33))
            for op in (0x10,0x11):
                prefix = insn(width,op,9,0,0,mem=True)[:-5]
                rip = prefix+b"\x0d"+struct.pack("<i",address-(CODE+len(prefix)+5))
                sib = prefix+b"\x4c\x88\x05"
                for code in (rip,sib):
                    for mode in ("exact","short","split","permission"):
                        for backend in backends():
                            cpu=cpu_for(code+b"\xf4",b"",1)
                            cpu.memory.unmap(DATA,1)
                            initial=bytes([0x6a])*n
                            perms="r" if op==0x10 else "rw"
                            if mode=="split":
                                cpu.memory.map(address,n//2,perms,initial[:n//2])
                                cpu.memory.map(address+n//2,n//2,perms,initial[n//2:])
                            else:
                                length=n-1 if mode=="short" else n
                                cpu.memory.map(address,length,
                                               ("x" if op==0x10 else "r") if mode=="permission" else perms,
                                               initial[:length])
                            cpu.regs["rcx"]=3
                            set_vector(cpu,0,bytes([0x44])*32)
                            set_vector(cpu,9,raw)
                            flags=dict(cpu.flags);select(cpu,backend)
                            try:
                                if mode=="exact":
                                    cpu.run(10)
                                    if op==0x10:
                                        self.assertEqual(vector(cpu,9),initial+bytes(32-n))
                                    else:
                                        self.assertEqual(vector(cpu,9),raw)
                                        self.assertEqual(cpu.memory.read(address,n),raw[:n])
                                else:
                                    with self.assertRaises(MemoryFault):
                                        cpu.run(10)
                                    self.assertEqual(vector(cpu,9),raw)
                                    if op==0x11:
                                        if mode=="split":
                                            self.assertEqual(cpu.memory.read(address,n//2),initial[:n//2])
                                            self.assertEqual(cpu.memory.read(address+n//2,n//2),initial[n//2:])
                                        else:
                                            self.assertEqual(cpu.memory.read(address,length),initial[:length])
                                self.assertEqual(vector(cpu,0),bytes([0x44])*32)
                                self.assertEqual(cpu.flags,flags)
                            finally:
                                close(cpu)

    def test_reserved_memory_vvvv_and_bounded_l1(self):
        for width in (32,64):
            for op in (0x10,0x11):
                for first,l,mem in [(i,0,True) for i in range(1,16)]+[(0,1,False),(0,1,True)]:
                    for backend in backends():
                        code=insn(width,op,9,2 if mem else 15,first,mem=mem,l=l)
                        cpu=cpu_for(code+b"\xf4")
                        set_vector(cpu,9,bytes(range(32)))
                        before={i:vector(cpu,i) for i in range(16)}
                        flags=dict(cpu.flags);select(cpu,backend)
                        try:
                            with self.assertRaises(UnsupportedInstruction):
                                cpu.run(10)
                            self.assertEqual({i:vector(cpu,i) for i in range(16)},before)
                            self.assertEqual(cpu.memory.read(OUTPUT,32),bytes(32))
                            self.assertEqual(cpu.flags,flags)
                        finally:
                            close(cpu)

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 oracle unavailable")
    def test_hardware_exact_guest_bytes(self):
        asm=[".text",".globl products","products:","mov %rdi,%rax","mov %rsi,%rdx"]
        data=bytearray();want=bytearray()
        for width in (32,64):
            code,payload,result=program(width,list(cases(width)),len(data),len(want))
            data+=payload;want+=result
            for off in range(0,len(code),24):
                asm.append(".byte "+",".join(str(x) for x in code[off:off+24]))
        asm.extend(("vzeroupper","ret",'.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,want,"avx")
