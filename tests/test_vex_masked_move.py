"""Checked masked memory lanes for every AVX/AVX2 masked-move form."""
import platform
import random
import shutil
import struct
import sys
import unittest

from tests import test_ssse3_horizontal
from tests.test_sse_compare import CODE, DATA, OUTPUT, cpu_for, select
from tests.test_sse41_extrema import backends
from tests.test_vex_permute import set_vector, vector, close
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault

# Opcode, W, vector byte count, element byte count, store.
FORMS = tuple((op, w, n, size, store)
              for op, w, size, store in ((0x8c,0,4,False),(0x8c,1,8,False),
                                         (0x8e,0,4,True),(0x8e,1,8,True),
                                         (0x2c,0,4,False),(0x2d,0,8,False),
                                         (0x2e,0,4,True),(0x2f,0,8,True))
              for n in (16,32))


def insn(form, offset=0, *, base=0, mask=8, modrm=None):
    op,w,n,_,_ = form
    prefix = bytes((0xc4,0x62,((~mask&15)<<3)|1|(w<<7)|(4 if n==32 else 0),op))
    return prefix + (bytes((0x88|base,))+struct.pack("<i",offset) if modrm is None
                     else modrm)


def mask_for(size,n,pattern,rng):
    return b"".join(((rng.getrandbits(size*8-1)) | ((pattern>>i&1)<<(size*8-1)))
                    .to_bytes(size,"little") for i in range(n//size)) + rng.randbytes(32-n)


def expected(form, before, mask, data):
    _,_,n,size,store = form
    result = bytearray(before if store else bytes(32))
    for pos in range(0,n,size):
        if mask[pos+size-1] & 128:
            result[pos:pos+size]=data[pos:pos+size]
    return bytes(result)


def cases(form, seeded):
    _,_,n,size,_=form
    rng=random.Random(0x4d41534b)
    patterns=([rng.randrange(1<<(n//size)) for _ in range(64)] if seeded
              else range(1<<(n//size)))
    return [(rng.randbytes(32),mask_for(size,n,pattern,rng),rng.randbytes(32))
            for pattern in patterns]


def program(form,batch,base=0,out_base=0):
    data=bytearray();code=bytearray();want=bytearray()
    for before,mask,source in batch:
        a,b,c=base+len(data),base+len(data)+32,base+len(data)+64
        output=out_base+len(want)
        data+=before+mask+source
        # Destination ymm9; mask ymm8; seed memory output with before.
        code+=bytes.fromhex("c57c1088")+struct.pack("<i",a)
        code+=bytes.fromhex("c57c1080")+struct.pack("<i",b)
        if form[-1]:
            code+=bytes.fromhex("c57c118a")+struct.pack("<i",output)
            code+=bytes.fromhex("c57c1088")+struct.pack("<i",c)
            code+=insn(form,output,base=2)
            want+=expected(form,before,mask,source)
        else:
            code+=insn(form,c)
            code+=bytes.fromhex("c57c118a")+struct.pack("<i",output)
            want+=expected(form,before,mask,source)
        code+=bytes.fromhex("c57c1182")+struct.pack("<i",output+32)
        want+=mask
        if form[-1]:
            code+=bytes.fromhex("c57c118a")+struct.pack("<i",output+64)
            want+=source
    return bytes(code), bytes(data), bytes(want)


class MaskedMoveTests(unittest.TestCase):
    def compare(self,seeded):
        for backend in backends():
            for form in FORMS:
                batch=cases(form,seeded)
                for i in range(0,len(batch),32):
                    code,data,want=program(form,batch[i:i+32])
                    cpu=cpu_for(code+b"\xf4",data)
                    flags=dict(cpu.flags);select(cpu,backend)
                    try:
                        cpu.run(1000)
                        self.assertEqual(cpu.memory.read(OUTPUT,len(want)),want,(backend,form,i))
                        self.assertEqual(cpu.memory.read(DATA,len(data)),data)
                        self.assertEqual(cpu.flags,flags)
                        if backend=="jit":self.assertEqual(cpu.jit_runner.fallbacks,0)
                        if backend=="native":self.assertEqual(cpu.native_runner.fallbacks,0)
                    finally:close(cpu)

    def test_all_lane_masks(self):
        self.compare(False)

    def test_seeded_masks_and_raw_values(self):
        self.compare(True)

    def test_exact_selected_spans_and_zero_mask(self):
        for backend in backends():
            for form in FORMS:
                _,_,n,size,store=form
                address=DATA+17
                # RIP-relative address uses the end of the instruction.
                prefix=insn(form,modrm=b"\x0d")
                code=prefix+struct.pack("<i",address-CODE-len(prefix)-4)+b"\xf4"
                for pattern in (0,1,1<<(n//size-1),0b01010101&((1<<(n//size))-1)):
                    rng=random.Random(pattern)
                    mask=mask_for(size,n,pattern,rng)
                    before,source=rng.randbytes(32),rng.randbytes(32)
                    cpu=cpu_for(code,b"",1);cpu.memory.unmap(DATA,1)
                    for i in range(n//size):
                        if pattern>>i&1:
                            off=i*size
                            cpu.memory.map(address+off,size,"rw" if store else "r",
                                           before[off:off+size] if store else source[off:off+size])
                    set_vector(cpu,8,mask);set_vector(cpu,9,source)
                    flags=dict(cpu.flags);select(cpu,backend)
                    try:
                        cpu.run(10)
                        if store:
                            for i in range(n//size):
                                if pattern>>i&1:
                                    off=i*size
                                    self.assertEqual(cpu.memory.read(address+off,size),source[off:off+size])
                            self.assertEqual(vector(cpu,9),source)
                        else:
                            self.assertEqual(vector(cpu,9),expected(form,before,mask,source))
                        self.assertEqual(vector(cpu,8),mask)
                        self.assertEqual(cpu.flags,flags)
                    finally:close(cpu)

                # The second lane would wrap to address zero. A clear
                # mask skips it; an active lane must never reach that map.
                for pattern in (0, 2):
                    cpu=cpu_for(insn(form)+b"\xf4",b"",1)
                    cpu.memory.map(0,size,"rw",b"!"*size)
                    cpu.regs["rax"]=(1<<64)-size
                    mask=mask_for(size,n,pattern,random.Random(1))
                    set_vector(cpu,8,mask);set_vector(cpu,9,bytes(range(32)))
                    select(cpu,backend)
                    try:
                        if pattern:
                            with self.assertRaises(MemoryFault):cpu.run(10)
                            self.assertEqual(vector(cpu,9),bytes(range(32)))
                        else:
                            cpu.run(10)
                            self.assertEqual(vector(cpu,9),bytes(range(32)) if store else bytes(32))
                        self.assertEqual(cpu.memory.read(0,size),b"!"*size)
                    finally:close(cpu)

    def test_fault_before_publication_and_mask_data_alias(self):
        for backend in backends():
            for form in FORMS:
                _,_,n,size,store=form
                pattern=(1<<(n//size))-1
                mask=mask_for(size,n,pattern,random.Random(42))
                source=bytes(range(32));before=bytes(range(128,160))
                for mode in ("short","split","permission","alias"):
                    cpu=cpu_for(insn(form,mask=9 if mode=="alias" else 8)+b"\xf4",b"",1)
                    cpu.memory.unmap(DATA,1)
                    if mode=="alias":
                        cpu.memory.map(DATA,n,"rw",before[:n])
                        set_vector(cpu,9,mask)
                    else:
                        cpu.memory.map(DATA,size,"rw",before[:size])
                        if mode=="short":
                            cpu.memory.map(DATA+size,size-1,"rw",before[size:2*size-1])
                        elif mode=="split":
                            cpu.memory.map(DATA+size,size//2,"rw",before[size:size+size//2])
                            cpu.memory.map(DATA+size+size//2,size//2,"rw",before[size+size//2:2*size])
                        else:
                            cpu.memory.map(DATA+size,size,"r" if store else "x",before[size:2*size])
                        set_vector(cpu,9,source)
                    set_vector(cpu,8,mask);flags=dict(cpu.flags);select(cpu,backend)
                    try:
                        if mode=="alias":
                            cpu.run(10)
                            if store:
                                self.assertEqual(cpu.memory.read(DATA,n),mask[:n])
                                self.assertEqual(vector(cpu,9),mask)
                            else:
                                self.assertEqual(vector(cpu,9),expected(form,before,mask,before))
                        else:
                            with self.assertRaises(MemoryFault):cpu.run(10)
                            self.assertEqual(cpu.memory.read(DATA,size),before[:size])
                            self.assertEqual(vector(cpu,9),source)
                        self.assertEqual(vector(cpu,8),mask)
                        self.assertEqual(cpu.flags,flags)
                    finally:close(cpu)

    def test_reserved_encodings(self):
        for form in FORMS:
            op,w,_,_,_=form
            reg=insn(form,modrm=b"\xcf")
            invalid=[reg]
            if op<0x40:
                raw=insn(form)
                invalid.append(raw[:2]+bytes((raw[2]|0x80,))+raw[3:])
            for code in invalid:
                for backend in backends():
                    cpu=cpu_for(code+b"\xf4")
                    old=(vector(cpu,9),vector(cpu,8),dict(cpu.flags))
                    select(cpu,backend)
                    try:
                        with self.assertRaises(UnsupportedInstruction):cpu.run(10)
                        self.assertEqual((vector(cpu,9),vector(cpu,8),cpu.flags),old)
                    finally:close(cpu)

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 oracle unavailable")
    def test_hardware_bytes_all_forms(self):
        asm=[".text",".globl products","products:","mov %rdi,%rax","mov %rsi,%rdx"]
        data=bytearray();want=bytearray()
        for form in FORMS:
            code,payload,result=program(form,cases(form,False)+cases(form,True),len(data),len(want))
            data+=payload;want+=result
            for off in range(0,len(code),24):
                asm.append(".byte "+",".join(str(x) for x in code[off:off+24]))
        asm.extend(("vzeroupper","ret",'.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,want,"avx2")
