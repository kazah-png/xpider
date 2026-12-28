"""Legacy SSE4.1 immediate and XMM0-masked bit-pattern blends."""
import platform
import random
import shutil
import struct
import sys
import unittest

from tests import test_ssse3_horizontal
from tests.test_sse_compare import CODE, DATA, OUTPUT, HIGH, cpu_for, select
from tests.test_sse41_extrema import backends
from xpider_emu import codegen
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault

FORMS = ((0x3a, 0x0c, 4, "blendps"), (0x3a, 0x0d, 8, "blendpd"),
         (0x3a, 0x0e, 2, "pblendw"), (0x38, 0x10, 1, "pblendvb"),
         (0x38, 0x14, 4, "blendvps"), (0x38, 0x15, 8, "blendvpd"))
LEFT = bytes.fromhex("0000807f0100c07f000000800000f87f")
RIGHT = bytes.fromhex("000080ff0100807f00000000ffffffff")


def oracle(form, a, b, m, control):
    width = form[2]
    lanes = [b[i:i+width] if (control & (1 << (i//width)) if form[0]==0x3a
                             else m[i+width-1] >= 128)
             else a[i:i+width] for i in range(0, 16, width)]
    return b"".join(lanes)


def instr(form, control, dst=9, src=15, *, disp=None, prefix=b"\x66"):
    rex = 0x40 | (4 if dst >= 8 else 0) | (1 if src >= 8 and disp is None else 0)
    modrm = (0xc0 | ((dst & 7) << 3) | (src & 7) if disp is None
             else 0x80 | ((dst & 7) << 3))
    raw = prefix + bytes((rex, 0x0f, *form[:2], modrm))
    if disp is not None:
        raw += struct.pack("<i", disp)
    return raw + (bytes((control,)) if form[0]==0x3a else b"")


def vectors(form):
    rng = random.Random(0x301c + form[1])
    if form[0] == 0x3a:
        return ([(LEFT, RIGHT, bytes(16), control) for control in range(256)]
                + [(rng.randbytes(16), rng.randbytes(16), bytes(16), rng.randrange(256))
                   for _ in range(512)])
    width = form[2]
    lanes = 16 // width
    data = [(LEFT, RIGHT, bytes((control+17*i) % 256 for i in range(16)), 0)
            for control in range(256)]
    patterns = list(range(1 << lanes)) if lanes <= 4 else [0, 0xffff, 0x5555, 0xaaaa] + [
        p for i in range(16) for p in (1<<i, 0xffff^(1<<i))]
    for selected in patterns:
        mask = bytearray(rng.randbytes(16))
        for lane in range(lanes):
            at = (lane+1)*width-1
            mask[at] = (mask[at] & 127) | (128 if selected>>lane&1 else 0)
        data.append((LEFT, RIGHT, bytes(mask), 0))
    data.extend((rng.randbytes(16), rng.randbytes(16), rng.randbytes(16), 0)
                for _ in range(512))
    return data


def program(form, batch):
    code = bytearray()
    for i, (_, _, _, control) in enumerate(batch):
        a,b,m,out = 48*i,48*i+16,48*i+32,48*i
        for route in ("reg", "mem", "self"):
            code += bytes.fromhex("440f1088") + struct.pack("<i",a)
            code += bytes.fromhex("440f10b8") + struct.pack("<i",b)
            code += bytes.fromhex("0f1080") + struct.pack("<i",m)
            code += instr(form, control, dst=15 if route=="self" else 9,
                          disp=b if route=="mem" else None)
            offset = {"reg":0, "mem":16, "self":32}[route]
            code += bytes.fromhex("440f11ba" if route=="self" else "440f118a") + struct.pack("<i",out+offset)
    return bytes(code)+b"\xf4"


class LegacyBlendTests(unittest.TestCase):
    def compare(self, forms):
        for form in forms:
            cases = vectors(form)
            for backend in backends():
                for offset in range(0,len(cases),32):
                    batch = cases[offset:offset+32]
                    payload = b"".join(a+b+m for a,b,m,_ in batch)
                    cpu = cpu_for(program(form,batch),payload)
                    flags = dict(cpu.flags)
                    select(cpu,backend)
                    try:
                        steps = 15*len(batch)+1
                        self.assertEqual(cpu.run(1000),steps)
                        expected = b"".join(oracle(form,a,b,m,c)*2+b for a,b,m,c in batch)
                        self.assertEqual(cpu.memory.read(OUTPUT,len(expected)),expected,
                                         (form,backend,offset))
                        self.assertEqual(cpu.memory.read(DATA,len(payload)),payload)
                        self.assertEqual(cpu.flags,flags)
                        self.assertEqual((cpu.ymm_high[9],cpu.ymm_high[15]),(HIGH,HIGH))
                        if backend=="jit": self.assertEqual(cpu.jit_runner.fallbacks,0)
                        elif backend=="native": self.assertEqual(cpu.native_runner.fallbacks,0)
                        elif backend=="block":
                            self.assertEqual(cpu.native_runner.fallbacks,1)
                            self.assertEqual(cpu.native_runner.executed,steps-1)
                    finally:
                        if cpu.native_runner is not None:cpu.native_runner.close()

    def test_every_immediate_and_high_register_or_memory(self):
        self.compare(FORMS[:3])

    def test_variable_mask_sign_bits_and_seeded_inputs(self):
        self.compare(FORMS[3:])

    def test_dest_and_source_alias_implicit_mask(self):
        mask = bytes((0x80 if i%3==0 else 0x7f) for i in range(16))
        for form in FORMS:
            for dst,src in ((0,15),(9,0),(0,0),(15,15)):
                for backend in backends():
                    code=instr(form,0xa5,dst,src)+b"\xf4"
                    cpu=cpu_for(code)
                    vals={0:mask,9:LEFT,15:RIGHT}
                    for index,value in vals.items():
                        cpu.xmm[f"xmm{index}"]=int.from_bytes(value,"little")
                        cpu.ymm_high[index]=HIGH
                    flags=dict(cpu.flags)
                    select(cpu,backend)
                    try:
                        self.assertEqual(cpu.run(10),2)
                        expect=oracle(form,vals[dst],vals[src],mask,0xa5)
                        self.assertEqual(cpu.xmm[f"xmm{dst}"].to_bytes(16,"little"),expect)
                        for index in vals:
                            if index!=dst:
                                self.assertEqual(cpu.xmm[f"xmm{index}"].to_bytes(16,"little"),vals[index])
                            self.assertEqual(cpu.ymm_high[index],HIGH)
                        self.assertEqual(cpu.flags,flags)
                    finally:
                        if cpu.native_runner is not None:cpu.native_runner.close()

    def test_rip_after_imm_sib_and_whole_operand_faults(self):
        address=DATA+17
        mask=bytes(16)  # all mask bits clear: even an unused source must be readable
        for form in FORMS:
            tail=b"\0" if form[0]==0x3a else b""
            rip=bytes((0x66,0x44,0x0f,*form[:2],0x0d))
            rip+=struct.pack("<i",address-(CODE+len(rip)+4+len(tail)))+tail
            sib=bytes((0x66,0x46,0x0f,*form[:2],0x4c,0x80,0))+tail
            for code in (rip,sib):
                for backend in backends():
                    for mode in ("exact","selected","short","split","execute"):
                        actual_code = (code[:-1]+b"\xff" if mode=="selected" and tail else code)
                        cpu=cpu_for(actual_code+b"\xf4",b"",1)
                        cpu.memory.unmap(DATA,1)
                        if mode=="split":
                            cpu.memory.map(address,8,"r",RIGHT[:8])
                            cpu.memory.map(address+8,8,"r",RIGHT[8:])
                        else:
                            size=15 if mode=="short" else 16
                            cpu.memory.map(address,size,"x" if mode=="execute" else "r",RIGHT[:size])
                        cpu.regs["rax"]=DATA+1
                        cpu.regs["r8"]=4
                        cpu.xmm["xmm9"]=int.from_bytes(LEFT,"little")
                        cpu.xmm["xmm0"]=int.from_bytes(bytes([255])*16 if mode=="selected" else mask,"little")
                        flags=dict(cpu.flags)
                        select(cpu,backend)
                        try:
                            if mode in ("exact", "selected"):
                                self.assertEqual(cpu.run(10),2)
                            else:
                                with self.assertRaises(MemoryFault):cpu.run(10)
                            self.assertEqual(cpu.xmm["xmm9"].to_bytes(16,"little"),RIGHT if mode=="selected" else LEFT)
                            self.assertEqual(cpu.ymm_high[9],HIGH)
                            self.assertEqual(cpu.flags,flags)
                        finally:
                            if cpu.native_runner is not None:cpu.native_runner.close()
        for form in FORMS:
            for prefix in (b"",b"\xf2",b"\xf3"):
                for backend in backends():
                    cpu=cpu_for(instr(form,0,prefix=prefix)+b"\xf4")
                    cpu.xmm["xmm9"]=HIGH
                    flags=dict(cpu.flags)
                    select(cpu,backend)
                    try:
                        with self.assertRaises(UnsupportedInstruction):cpu.run(10)
                        self.assertEqual((cpu.xmm["xmm9"],cpu.ymm_high[9],cpu.flags),(HIGH,HIGH,flags))
                    finally:
                        if cpu.native_runner is not None:cpu.native_runner.close()

    @unittest.skipUnless(codegen.available(),"native block emitter unavailable")
    def test_ir_validation(self):
        for kind,count in ((-1,0),(6,0),(True,0),(0,-1),(0,256),(3,1)):
            with self.assertRaises(ValueError):codegen.xmm_blend(kind,0,count,src=1)
        raw=codegen.xmm_blend(0,0,255,src=1)
        mem=codegen.xmm_blend(5,0,base=0)
        for malformed in ((*raw[:4],0x600<<16),(*raw[:4],0x301<<16),
                          (*raw[:4],raw[4]|1),(*raw[:4],0x800<<16),
                          (raw[0],16,*raw[2:]),(raw[0],raw[1],16,*raw[3:]),
                          (*mem[:4],mem[4]|0x4000),(*mem[:4],mem[4]|(0x800<<16))):
            with self.assertRaises(codegen.BlockRejected):codegen.compile_block([malformed])

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 oracle unavailable")
    def test_host_oracle(self):
        asm=[".text",".globl products","products:"]
        data=bytearray();want=bytearray()
        for form in FORMS:
            for a,b,m,c in vectors(form):
                at=len(data);data+=a+b+m
                for route in ("reg","mem","self"):
                    asm += [f"movups {at}(%rdi), %xmm9",f"movups {at+16}(%rdi), %xmm15",
                            f"movups {at+32}(%rdi), %xmm0"]
                    dst="%xmm15" if route=="self" else "%xmm9"
                    source=f"{at+16}(%rdi)" if route=="mem" else "%xmm15"
                    args=f"${c}, {source}, {dst}" if form[0]==0x3a else f"{source}, {dst}"
                    asm.append(f"{form[3]} {args}")
                    asm.append(f"movups {dst}, {len(want)}(%rsi)")
                    want+=b if route=="self" else oracle(form,a,b,m,c)
        asm += ["ret",'.section .note.GNU-stack,"",@progbits']
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,want,"sse4.1")
