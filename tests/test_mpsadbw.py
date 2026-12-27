"""Sliding-window byte SADs: legacy, VEX.128 and independent VEX.256 halves."""
import platform
import random
import shutil
import struct
import sys
import unittest

from tests import test_ssse3_horizontal
from tests.test_sse_compare import CODE, DATA, OUTPUT, HIGH, cpu_for, select
from tests.test_sse41_extrema import backends
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault


FORMS = ("legacy", "vex128", "vex256")


def oracle(form, a, b, control):
    out = bytearray()
    for start in range(0, 32 if form == "vex256" else 16, 16):
        mask = (control >> (3 if start else 0)) & 7
        fixed = b[start:start+16][4*(mask % 4):4*(mask % 4)+4]
        moving = a[start+4*(mask//4):start+4*(mask//4)+11]
        for offset in range(8):
            out.extend(struct.pack("<H",sum(abs(x-y) for x,y in zip(moving[offset:offset+4],fixed))))
    return bytes(out)+(a[16:] if form=="legacy" else bytes(16) if form=="vex128" else b"")


def instruction(form, control, route, *, w=0):
    # XMM/YMM9 is the first source; 15 is the second. The last route
    # aliases the second source as the VEX destination (legacy aliases both).
    if form == "legacy":
        start = bytes.fromhex("66440f3a42" if route=="mem" else "66450f3a42")
        modrm = b"\x88" if route=="mem" else b"\xff" if route=="right" else b"\xcf"
    else:
        p = 0x31 | (4 if form=="vex256" else 0) | w
        start = bytes((0xc4,0x63 if route=="mem" else 0x43,p,0x42))
        modrm = b"\x88" if route=="mem" else b"\xff" if route=="right" else b"\xcf"
    return start+modrm+(b"" if route=="mem" else bytes((control,)))


def program(form, batch):
    code = bytearray()
    for i,(_,_,control) in enumerate(batch):
        a,b,out=64*i,64*i+32,96*i
        for j,route in enumerate(("left","mem","right")):
            code+=bytes.fromhex("c57c1088")+struct.pack("<i",a)
            code+=bytes.fromhex("c57c10b8")+struct.pack("<i",b)
            code+=instruction(form,control,route,w=0x80 if control&1 else 0)
            if route=="mem":
                code+=struct.pack("<i",b)+bytes((control,))
            code+=bytes.fromhex("c57c11ba" if route=="right" else "c57c118a")+struct.pack("<i",out+32*j)
    return bytes(code)+b"\xf4"


def expected(form,batch):
    return b"".join(oracle(form,a,b,c)*2+oracle(form,b if form=="legacy" else a,b,c)
                    for a,b,c in batch)


def all_controls():
    a=bytes((17*i+3)%256 for i in range(32))
    b=bytes((193-13*i)%256 for i in range(32))
    return [(a,b,c) for c in range(256)]


def seeded():
    patterns=[bytes(32),bytes([255])*32,bytes(range(32)),bytes(range(255,223,-1)),
              bytes([0,255,1,128])*8,bytes([128,1,255,0])*8]
    rng=random.Random(0x42ad)
    cases=[(a,b,c) for a in patterns for b in patterns for c in (0,7,0x38,0x3f)]
    cases.extend((rng.randbytes(32),rng.randbytes(32),rng.randrange(256)) for _ in range(512))
    return cases


class SlidingSADTests(unittest.TestCase):
    def compare(self, vectors):
        for backend in backends():
            for form in FORMS:
                for start in range(0,len(vectors),32):
                    batch=vectors[start:start+32]
                    payload=b"".join(a+b for a,b,_ in batch)
                    cpu=cpu_for(program(form,batch),payload)
                    flags=dict(cpu.flags)
                    select(cpu,backend)
                    try:
                        self.assertEqual(cpu.run(1000),12*len(batch)+1)
                        self.assertEqual(cpu.memory.read(OUTPUT,96*len(batch)),
                                         expected(form,batch),(backend,form,start))
                        self.assertEqual(cpu.memory.read(DATA,len(payload)),payload)
                        self.assertEqual(cpu.flags,flags)
                        if backend=="jit":self.assertEqual(cpu.jit_runner.fallbacks,0)
                        if backend=="native":self.assertEqual(cpu.native_runner.fallbacks,0)
                    finally:
                        if cpu.native_runner is not None:cpu.native_runner.close()

    def test_every_immediate_and_half_selector(self):
        self.compare(all_controls())

    def test_extrema_and_seeded_distinct_lanes(self):
        self.compare(seeded())

    def test_exact_unaligned_rip_relative_and_scaled_index_reads(self):
        a,b,_=all_controls()[0]
        address=DATA+17
        for form in FORMS:
            size=32 if form=="vex256" else 16
            rip=instruction(form,0,"mem")[:-1]+b"\x0d"
            rip+=struct.pack("<i",address-(CODE+len(rip)+5))+b"\x3f"
            # REX.X/VEX.X extend the index to r8; rax+r8*4.
            sib=(bytes.fromhex("66460f3a424c" if form=="legacy" else
                              "c42335424c" if form=="vex256" else "c42331424c")
                 +b"\x80\x00\x3f")
            for instr in (rip,sib):
                for mode in ("exact","short","execute","split"):
                    for backend in backends():
                        cpu=cpu_for(instr+b"\xf4",b"",1)
                        cpu.memory.unmap(DATA,1)
                        if mode=="split":
                            cpu.memory.map(address,size//2,"r",b[:size//2])
                            cpu.memory.map(address+size//2,size//2,"r",b[size//2:size])
                        else:
                            width=size-1 if mode=="short" else size
                            cpu.memory.map(address,width,"x" if mode=="execute" else "r",b[:width])
                        cpu.regs["rax"]=DATA+1
                        cpu.regs["r8"]=4
                        cpu.xmm["xmm9"]=int.from_bytes(a[:16],"little")
                        cpu.ymm_high[9]=int.from_bytes(a[16:],"little")
                        prior=(cpu.xmm["xmm9"],cpu.ymm_high[9],dict(cpu.flags))
                        select(cpu,backend)
                        try:
                            if mode=="exact":
                                self.assertEqual(cpu.run(10),2)
                                actual=cpu.xmm["xmm9"].to_bytes(16,"little")+cpu.ymm_high[9].to_bytes(16,"little")
                                self.assertEqual(actual,oracle(form,a,b,0x3f))
                                self.assertEqual(cpu.flags,prior[2])
                            else:
                                with self.assertRaises(MemoryFault):cpu.run(10)
                                self.assertEqual((cpu.xmm["xmm9"],cpu.ymm_high[9],cpu.flags),prior)
                        finally:
                            if cpu.native_runner is not None:cpu.native_runner.close()

    def test_all_operands_alias_including_high_register(self):
        a,b,_=all_controls()[0]
        for form in FORMS:
            for backend in backends():
                for control in (0,7,0x38,0xff):
                    instr=instruction(form,control,"right")
                    if form!="legacy":
                        instr=instr[:2]+bytes(((instr[2]&0x87),))+instr[3:]  # vvvv=15
                    cpu=cpu_for(instr+b"\xf4")
                    cpu.xmm["xmm15"]=int.from_bytes(b[:16],"little")
                    cpu.ymm_high[15]=int.from_bytes(b[16:],"little")
                    flags=dict(cpu.flags)
                    select(cpu,backend)
                    try:
                        self.assertEqual(cpu.run(10),2)
                        actual=cpu.xmm["xmm15"].to_bytes(16,"little")+cpu.ymm_high[15].to_bytes(16,"little")
                        self.assertEqual(actual,oracle(form,b,b,control))
                        self.assertEqual(cpu.flags,flags)
                    finally:
                        if cpu.native_runner is not None:cpu.native_runner.close()

    def test_wrong_mandatory_prefix_rejected_without_operand_read(self):
        for prefix in (0,2,3):
            for backend in backends():
                code=bytes((0xc4,0x63,0x30|prefix,0x42,0x08,7,0xf4))
                cpu=cpu_for(code)
                cpu.regs["rax"]=0xdeadbeef
                cpu.xmm["xmm9"]=HIGH
                before=dict(cpu.flags)
                select(cpu,backend)
                try:
                    with self.assertRaises(UnsupportedInstruction):cpu.run(10)
                    self.assertEqual((cpu.xmm["xmm9"],cpu.ymm_high[9],cpu.flags),(HIGH,HIGH,before))
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 oracle unavailable")
    def test_all_immediates_and_seeded_host_vectors(self):
        asm=[".text",".globl products","products:"]
        data=bytearray();want=bytearray()
        for form in FORMS:
            kind="ymm" if form=="vex256" else "xmm"
            for a,b,c in all_controls()+seeded():
                at=len(data);data+=a+b
                for route in ("left","mem","right"):
                    out=len(want)
                    asm.extend((f"vmovups {at}(%rdi), %ymm9",f"vmovups {at+32}(%rdi), %ymm15"))
                    source=f"{at+32}(%rdi)" if route=="mem" else f"%{kind}15"
                    dest=f"%{kind}{15 if route=='right' else 9}"
                    if form=="legacy":
                        asm.append(f"mpsadbw ${c}, {source}, {dest}")
                    else:
                        asm.append(f"vmpsadbw ${c}, {source}, %{kind}9, {dest}")
                    asm.append(f"vmovups %ymm{15 if route=='right' else 9}, {out}(%rsi)")
                    want+=oracle(form,b if route=="right" and form=="legacy" else a,b,c)
        asm.extend(("vzeroupper","ret",'.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,want,"avx2")
