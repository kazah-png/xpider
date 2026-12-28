"""Public AVX/AVX2 element permutations, raw-byte and hardware oracles."""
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

FORMS=tuple((map_id,op,n) for map_id,op in ((3,4),(3,5),(2,0x0c),(2,0x0d))
            for n in (16,32))+((3,0,32),(3,1,32),(2,0x16,32),(2,0x36,32))


def insn(map_id,op,n,ctrl,mem=False,offset=0,*,first=8,alias=False):
    p=((~first&15)<<3 if map_id==2 else 0x78)|1|(4 if n==32 else 0)|(0x80 if op in (0,1) else 0)
    prefix=bytes((0xc4,(0x60 if mem else 0x40)|map_id,p,op))
    raw=prefix+(b"\x88"+struct.pack("<i",offset) if mem else bytes((0xc9 if alias else 0xcf,)))
    return raw+(bytes((ctrl,)) if map_id==3 else b"")


def reference(map_id,op,n,left,right,imm):
    width=8 if op in (0,1,5,0x0d) else 4
    whole=op in (0,1,0x16,0x36)
    per_group=(n if whole else 16)//width
    data=right if map_id==3 or whole else left
    control=left if whole else right
    values=[data[i:i+width] for i in range(0,n,width)]
    out=[]
    for i in range(n//width):
        if map_id==3:
            chosen=(imm>>(i if op==5 else 2*(i%per_group)))%per_group
        else:
            c=int.from_bytes(control[i*width:(i+1)*width],"little")
            chosen=(c//2 if width==8 else c)%per_group
        out.append(values[i//per_group*per_group+chosen])
    return b"".join(out)+bytes(32-n)


def cases(seeded=False):
    if not seeded:
        return [(bytes((i+j*13)%256 for j in range(32)),
                 bytes((3*i+j*29)%256 for j in range(32)), i) for i in range(256)]
    r=random.Random(0x7065726d)
    return [(r.randbytes(32),r.randbytes(32),r.randrange(256)) for _ in range(64)]


def program(map_id,op,n,batch,base=0,out_base=0):
    data=bytearray();code=bytearray();want=bytearray()
    for left,right,ctrl in batch:
        a,b=base+len(data),base+len(data)+32
        data+=left+right
        for mem in (False,True):
            output=out_base+len(want)
            code+=bytes.fromhex("c57c1088")+struct.pack("<i",a) # ymm9
            code+=bytes.fromhex("c57c1080")+struct.pack("<i",a) # ymm8
            code+=bytes.fromhex("c57c10b8")+struct.pack("<i",b) # ymm15
            code+=insn(map_id,op,n,ctrl,mem,b)
            code+=bytes.fromhex("c57c118a")+struct.pack("<i",output)
            want+=reference(map_id,op,n,left,right,ctrl)
    return bytes(code),bytes(data),bytes(want)


def set_vector(cpu,i,raw):
    cpu.xmm[f"xmm{i}"]=int.from_bytes(raw[:16],"little")
    cpu.ymm_high[i]=int.from_bytes(raw[16:],"little")


def vector(cpu,i):
    return cpu.xmm[f"xmm{i}"].to_bytes(16,"little")+cpu.ymm_high[i].to_bytes(16,"little")


def close(cpu):
    if cpu.native_runner is not None:cpu.native_runner.close()


class VexPermuteTests(unittest.TestCase):
    def compare(self,seeded):
        batch=cases(seeded)
        for backend in backends():
            for map_id,op,n in FORMS:
                for start in range(0,len(batch),32):
                    code,data,want=program(map_id,op,n,batch[start:start+32])
                    cpu=cpu_for(code+b"\xf4",data)
                    flags=dict(cpu.flags)
                    select(cpu,backend)
                    try:
                        cpu.run(1000)
                        self.assertEqual(cpu.memory.read(OUTPUT,len(want)),want,(backend,map_id,op,n,start))
                        self.assertEqual(cpu.memory.read(DATA,len(data)),data)
                        self.assertEqual(cpu.flags,flags)
                        if backend=="jit":self.assertEqual(cpu.jit_runner.fallbacks,0)
                        if backend=="native":self.assertEqual(cpu.native_runner.fallbacks,0)
                    finally:close(cpu)

    def test_all_immediates_and_variable_controls(self):
        self.compare(False)

    def test_seeded_raw_values(self):
        self.compare(True)

    def test_aliases_and_ignored_control_bits(self):
        left=bytes(range(32));right=bytes(range(128,160))
        for backend in backends():
            for map_id,op,n in FORMS:
                for ctrl in range(256):
                    for first in ((8,9) if map_id==2 else (8,)):
                        cpu=cpu_for(insn(map_id,op,n,ctrl,first=first,alias=True)+b"\xf4")
                        set_vector(cpu,8,left);set_vector(cpu,9,right)
                        flags=dict(cpu.flags)
                        select(cpu,backend)
                        try:
                            cpu.run(10)
                            self.assertEqual(vector(cpu,9),reference(map_id,op,n,right if first==9 else left,right,ctrl))
                            self.assertEqual(vector(cpu,8),left)
                            self.assertEqual(cpu.flags,flags)
                        finally:close(cpu)
        # PD variable controls use bit 1, not bit 0; choose opposites.
        data=bytes(range(32));controls=struct.pack("<4Q",1,2,~1&((1<<64)-1),~2&((1<<64)-1))
        self.assertEqual(reference(2,0x0d,32,data,controls,0),data[:8]+data[8:16]+data[24:32]+data[16:24])

    def test_rip_relative_exact_span_and_fault_before_publication(self):
        left,right,_=cases()[0]
        address=DATA+17
        for map_id,op,n in FORMS:
            ctrl=0xa9
            raw=insn(map_id,op,n,ctrl,True)
            prefix=raw[:4]+b"\x0d"
            suffix=bytes((ctrl,)) if map_id==3 else b""
            code=prefix+struct.pack("<i",address-(CODE+len(prefix)+4+len(suffix)))+suffix+b"\xf4"
            for mode in ("exact","short","split","permission"):
                for backend in backends():
                    cpu=cpu_for(code,b"",1)
                    cpu.memory.unmap(DATA,1)
                    if mode=="split":
                        cpu.memory.map(address,n//2,"r",right[:n//2])
                        cpu.memory.map(address+n//2,n//2,"r",right[n//2:n])
                    else:
                        count=n-1 if mode=="short" else n
                        cpu.memory.map(address,count,"x" if mode=="permission" else "r",right[:count])
                    set_vector(cpu,8,left);set_vector(cpu,9,right)
                    flags=dict(cpu.flags)
                    select(cpu,backend)
                    try:
                        if mode=="exact":
                            cpu.run(10)
                            self.assertEqual(vector(cpu,9),reference(map_id,op,n,left,right,ctrl))
                            self.assertEqual(cpu.memory.read(address,n),right[:n])
                        else:
                            with self.assertRaises(MemoryFault):cpu.run(10)
                            self.assertEqual(vector(cpu,9),right)
                        self.assertEqual(vector(cpu,8),left)
                        self.assertEqual(cpu.flags,flags)
                    finally:close(cpu)

    def test_reserved_fields_and_full_permute_width(self):
        for map_id,op,n in FORMS:
            raw=insn(map_id,op,n,0)
            invalid=[raw[:2]+bytes((raw[2]^0x80,))+raw[3:]]
            if map_id==3:invalid.append(raw[:2]+bytes((raw[2]^8,))+raw[3:])
            if op in (0,1,0x16,0x36):invalid.append(raw[:2]+bytes((raw[2]&~4,))+raw[3:])
            for code in invalid:
                for backend in backends():
                    cpu=cpu_for(code+b"\xf4")
                    before=(vector(cpu,9),vector(cpu,15),dict(cpu.flags))
                    select(cpu,backend)
                    try:
                        with self.assertRaises(UnsupportedInstruction):cpu.run(10)
                        self.assertEqual((vector(cpu,9),vector(cpu,15),cpu.flags),before)
                    finally:close(cpu)

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 oracle unavailable")
    def test_exact_hardware_bytes_all_forms(self):
        asm=[".text",".globl products","products:","mov %rdi,%rax","mov %rsi,%rdx"]
        data=bytearray();want=bytearray()
        for map_id,op,n in FORMS:
            code,payload,result=program(map_id,op,n,cases()+cases(True),len(data),len(want))
            data+=payload;want+=result
            for off in range(0,len(code),24):
                asm.append(".byte "+",".join(str(x) for x in code[off:off+24]))
        asm.extend(("vzeroupper","ret",'.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,want,"avx2")
