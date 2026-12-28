"""SSE4.2/AVX packed string fragment comparison, outputs and flags."""
import platform
import random
import shutil
import struct
import sys
import unittest

from tests import test_ssse3_horizontal
from tests.test_sse_compare import CODE, DATA, HIGH, cpu_for, select
from tests.test_sse41_extrema import backends
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault

INIT = 0xabcdef0123456789
XMM0 = bytes(range(32))
OPS = (0x60, 0x61, 0x62, 0x63)
FLAGS_MASK = 0x8c5


def oracle(a, b, control, opcode, lengths, w):
    width = 2 if control & 1 else 1
    n = 16 // width
    def split(raw):
        return list(struct.unpack("<" + ("h" if control & 2 else "H") * n, raw)) if width == 2 else list(
            struct.unpack("<" + ("b" if control & 2 else "B") * n, raw))
    av, bv = split(a[:16]), split(b[:16])
    if opcode < 0x62:
        size = 8 if w else 4
        al, bl = [min(n, abs(int.from_bytes(x.to_bytes(8, "little")[:size], "little", signed=True)))
                  for x in lengths]
    else:
        al, bl = (next((i for i, v in enumerate(values) if not v), n) for values in (av,bv))
    mode = (control >> 2) % 4
    # Build the BooleanResult matrix independently; validity overrides
    # are applied before aggregation and polarity transformation.
    matrix = []
    for i, v in enumerate(bv):
        row = []
        for j, u in enumerate(av):
            va, vb = j < al, i < bl
            if mode == 2:
                bit = (not va and not vb) or (va and vb and u == v)
            elif mode == 3:
                bit = not va or (vb and u == v)
            elif mode == 1:
                bit = va and vb and (u <= v if j % 2 == 0 else u >= v)
            else:
                bit = va and vb and u == v
            row.append(bit)
        matrix.append(row)
    if mode == 0:
        results = [any(row) for row in matrix]
    elif mode == 1:
        results = [any(x and y for x,y in zip(row[::2], row[1::2])) for row in matrix]
    elif mode == 2:
        results = [matrix[i][i] for i in range(n)]
    else:
        results = [all(matrix[k][k-i] for k in range(i,n)) for i in range(n)]
    if control & 0x10:
        results = [not bit if not control & 0x20 or i < bl else bit
                   for i, bit in enumerate(results)]
    flags = int(any(results)) | (int(bl < n) << 6) | (int(al < n) << 7) | (int(results[0]) << 11)
    indices = [i for i, bit in enumerate(results) if bit]
    index = (indices[-1] if control & 0x40 else indices[0]) if indices else n
    mask = (b"".join(bytes([255 if bit else 0]) * width for bit in results)
            if control & 0x40 else sum(1 << i for i in indices).to_bytes(16, "little"))
    return index, mask, flags


def instruction(opcode, control, *, vex=False, w=False, mem=False, reg=9, src=15):
    ext = (4 if reg >= 8 else 0) | (1 if mem or src >= 8 else 0)
    if vex:
        prefix = bytes((0xc4, (0xe3 ^ ((ext & 4) << 5) ^ ((ext & 1) << 5)), 0x79 | (0x80 if w else 0)))
    else:
        prefix = bytes((0x66, 0x40 | ext | (8 if w else 0), 0x0f, 0x3a))
    modrm = (0x80 if mem else 0xc0) | ((reg & 7) << 3) | (0 if mem else src & 7)
    return prefix + bytes((opcode, modrm)) + (bytes(4) if mem else b"") + bytes((control,))


def directed():
    a = bytes([0x80,0xff,1,1,4,0,9,10,0x80,0xff,12,3,6,0,0x11,2]) + bytes(range(16))
    b = bytes([1,4,0x80,0,1,0xff,0xff,2,1,1,2,3,4,5,0x80,0xff]) + bytes(range(16,32))
    return [(a,b,i,(0x100000004,0xfffffffffffffffa),bool(i & 0x80)) for i in range(256)]


def seeded():
    rng = random.Random(0x6362)
    result = []
    lengths = [0,1,2,7,8,15,16,17,0x7fffffff,0x80000000,0xffffffff,
               0x100000000,0xffffffff00000000,0x100000001,0x8000000000000000,
               0x7fffffffffffffff,0xffffffffffffffff]
    for i in range(512):
        control = rng.randrange(256)
        width = 2 if control & 1 else 1
        lanes = 16 // width
        choices = [0,1,2,3,(1<<(width*8-1)),(1<<(width*8))-1]
        a,b = (b"".join(rng.choice(choices).to_bytes(width,"little") for _ in range(lanes))
               + rng.randbytes(16) for _ in range(2))
        if i % 4 == 0:
            b = a[width:16] + a[:width] + b[16:]
        result.append((a,b,control,(rng.choice(lengths),rng.choice(lengths)),bool(i&1)))
    for i, first in enumerate(lengths):
        for j, second in enumerate(lengths):
            a = bytes([0, 1, 2, 0x80, 0xff, 3, 5, 0x80] * 2) + rng.randbytes(16)
            b = bytes([1, 2, 0x80, 0xff, 0, 5, 3, 0x80] * 2) + rng.randbytes(16)
            control = (i * len(lengths) + j) % 128
            for w in (False, True):
                result.append((a, b, control, (first, second), w))
    return result


class PackedStringTests(unittest.TestCase):
    def assert_case(self, backend, opcode, case, vex, mem=False, reg=9, src=15):
        a,b,control,lengths,w = case
        cpu = cpu_for(instruction(opcode,control,vex=vex,w=w,mem=mem,reg=reg,src=src)+b"\xf4", b[:16])
        cpu.regs.update(rax=lengths[0],rdx=lengths[1],rcx=INIT,r8=DATA)
        cpu.xmm["xmm0"] = int.from_bytes(XMM0[:16],"little")
        cpu.ymm_high[0] = int.from_bytes(XMM0[16:],"little")
        cpu.xmm[f"xmm{reg}"] = int.from_bytes(a[:16],"little")
        cpu.ymm_high[reg] = int.from_bytes(a[16:],"little")
        if not mem:
            cpu.xmm[f"xmm{src}"] = int.from_bytes(b[:16],"little")
            cpu.ymm_high[src] = int.from_bytes(b[16:],"little")
        initial = cpu.xmm["xmm0"].to_bytes(16,"little")+cpu.ymm_high[0].to_bytes(16,"little")
        preserved = {i: (cpu.xmm[f"xmm{i}"], cpu.ymm_high[i])
                     for i in {reg, src} if i != 0}
        if not mem and reg == src:
            a = b
        index, mask, flags = oracle(a,b,control,opcode,lengths,w)
        cpu.df = True
        select(cpu,backend)
        try:
            self.assertEqual(cpu.run(10),2)
            self.assertEqual(cpu.regs["rcx"], index if opcode & 1 else INIT)
            self.assertEqual(cpu._read_rflags() & FLAGS_MASK,flags)
            want = initial if opcode & 1 else mask + (bytes(16) if vex else initial[16:])
            self.assertEqual(cpu.xmm["xmm0"].to_bytes(16,"little")+
                             cpu.ymm_high[0].to_bytes(16,"little"),want)
            self.assertEqual((cpu.regs["rax"],cpu.regs["rdx"]),lengths)
            for i, prior in preserved.items():
                self.assertEqual((cpu.xmm[f"xmm{i}"], cpu.ymm_high[i]), prior)
            self.assertTrue(cpu.df)
            self.assertEqual(cpu.memory.read(DATA,16),b[:16])
            if backend == "jit":
                self.assertEqual(cpu.jit_runner.fallbacks,0)
            if backend == "native":
                self.assertEqual(cpu.native_runner.fallbacks,0)
        finally:
            if cpu.native_runner is not None:
                cpu.native_runner.close()

    def test_all_controls_both_encodings(self):
        for backend in backends():
            for opcode in OPS:
                for i, case in enumerate(directed()):
                    self.assert_case(backend,opcode,case,bool(i&1),bool(i&2))
                    # Invert VEX choice so every control has both encodings.
                    self.assert_case(backend,opcode,case,not bool(i&1),not bool(i&2))

    def test_seeded_fragments_and_length_extremes(self):
        for backend in backends():
            for opcode in OPS:
                for i, case in enumerate(seeded()):
                    self.assert_case(backend,opcode,case,bool(i&1),bool(i&2))

    def test_implicit_outputs_alias_either_source(self):
        for backend in backends():
            for opcode in OPS:
                for vex in (False,True):
                    for case in directed()[::31]:
                        for reg,src in ((0,15),(9,0),(0,0),(15,15)):
                            self.assert_case(backend,opcode,case,vex,reg=reg,src=src)

    def test_memory_spans_and_rip_after_immediate(self):
        a,b,control,lengths,w = directed()[0x67]
        address = DATA + 17
        for backend in backends():
            for opcode in OPS:
                for vex in (False,True):
                    start = instruction(opcode,control,vex=vex,w=w,mem=True)
                    # Replace [r8+disp32] with RIP-relative r/m=5, clearing B.
                    if vex:
                        start = start[:1]+bytes((start[1]|0x20,))+start[2:]
                        m = 4
                    else:
                        start = start[:1]+bytes((start[1]&~1,))+start[2:]
                        m = 5
                    # Legacy opcode at index 4, ModRM 5; VEX opcode index 3, ModRM 4.
                    start = start[:m]+bytes(((start[m]&0x38)|5,))+struct.pack("<i",address-(CODE+len(start)))+start[-1:]
                    for mode in ("exact","short","split","execute"):
                        cpu = cpu_for(start+b"\xf4",b"",1)
                        cpu.memory.unmap(DATA,1)
                        if mode == "split":
                            cpu.memory.map(address,8,"r",b[:8])
                            cpu.memory.map(address+8,8,"r",b[8:16])
                        else:
                            size = 15 if mode == "short" else 16
                            cpu.memory.map(address,size,"x" if mode == "execute" else "r",b[:size])
                        cpu.regs.update(rax=lengths[0],rdx=lengths[1],rcx=INIT)
                        cpu.xmm["xmm9"] = int.from_bytes(a[:16],"little")
                        prior = cpu.xmm["xmm0"],cpu.ymm_high[0],cpu.regs["rcx"],dict(cpu.flags)
                        select(cpu,backend)
                        try:
                            if mode == "exact":
                                self.assertEqual(cpu.run(10),2)
                                i,mask,flags=oracle(a,b,control,opcode,lengths,w)
                                self.assertEqual(cpu._read_rflags() & FLAGS_MASK,flags)
                                if opcode & 1:
                                    self.assertEqual(cpu.regs["rcx"],i)
                                else:
                                    self.assertEqual(cpu.xmm["xmm0"],int.from_bytes(mask,"little"))
                            else:
                                with self.assertRaises(MemoryFault):
                                    cpu.run(10)
                                self.assertEqual((cpu.xmm["xmm0"],cpu.ymm_high[0],
                                                  cpu.regs["rcx"],cpu.flags),prior)
                        finally:
                            if cpu.native_runner is not None:
                                cpu.native_runner.close()

    def test_reserved_vex_forms_and_mandatory_prefix(self):
        for opcode in OPS:
            for backend in backends():
                for code in (bytes((0xc4,0x43,0x7d,opcode,0x88,0,0,0,0,0)),
                             bytes((0xc4,0x43,0x71,opcode,0x88,0,0,0,0,0)),
                             bytes((0xc4,0x43,0x78,opcode,0x88,0,0,0,0,0)),
                             bytes((0xf3,0x45,0x0f,0x3a,opcode,0x88,0,0,0,0,0))):
                    cpu=cpu_for(code+b"\xf4")
                    cpu.regs["r8"]=0xdeadbeef
                    prior=cpu.xmm["xmm0"],cpu.ymm_high[0],cpu.regs["rcx"],dict(cpu.flags)
                    select(cpu,backend)
                    try:
                        with self.assertRaises(UnsupportedInstruction):
                            cpu.run(10)
                        self.assertEqual((cpu.xmm["xmm0"],cpu.ymm_high[0],cpu.regs["rcx"],cpu.flags),prior)
                    finally:
                        if cpu.native_runner is not None:
                            cpu.native_runner.close()

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 oracle unavailable")
    def test_hardware_all_controls_and_seeded(self):
        asm=[".text",".globl products","products:"]
        data=bytearray(); want=bytearray()
        for opcode in OPS:
            for vex in (False,True):
                for i,(a,b,control,lengths,w) in enumerate(directed()+seeded()):
                    at=len(data)
                    data+=a+b
                    asm.extend((f"vmovups {at}(%rdi), %ymm9",f"vmovups {at+32}(%rdi), %ymm15",
                                "vmovups data0(%rip), %ymm0",
                                f"movabs ${lengths[0]}, %rax",f"movabs ${lengths[1]}, %rdx",
                                f"movabs ${INIT}, %rcx",f"lea {at+32}(%rdi), %r8",
                                ".byte "+",".join(str(x) for x in instruction(opcode,control,vex=vex,w=w,mem=bool(i&1))),
                                "pushfq","pop %r10","and $0x8c5, %r10d",
                                f"mov %rcx, {len(want)}(%rsi)",f"mov %r10, {len(want)+8}(%rsi)",
                                f"vmovups %ymm0, {len(want)+16}(%rsi)"))
                    index,mask,flags=oracle(a,b,control,opcode,lengths,w)
                    want+=struct.pack("<QQ",index if opcode & 1 else INIT,flags)+(
                        XMM0 if opcode&1 else mask+(bytes(16) if vex else XMM0[16:]))
        asm.extend(("vzeroupper","ret",".section .rodata",".align 32","data0:",
                    ".byte "+",".join(str(n) for n in XMM0),'.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,want,"avx")
