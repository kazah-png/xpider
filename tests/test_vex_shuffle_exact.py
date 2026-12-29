"""Exact packed shuffle spans and raw values across all VEX widths."""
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

# map, pp, opcode, vector bytes
FORMS = tuple((m,p,o,n) for m,p,o in ((1,1,0x70),(1,2,0x70),(1,3,0x70),
                                    (1,0,0xc6),(1,1,0xc6),(2,1,0x00))
              for n in (16,32))


def insn(form,control,mem=False,offset=0,*,first=8,source=15,w=0):
    m,p,o,n=form
    first=0 if o==0x70 else first
    prefix=bytes((0xc4,(0x60 if mem else 0x40)|m,
                  ((~first&15)<<3)|p|(4 if n==32 else 0)|(w<<7),o))
    body=b"\x88"+struct.pack("<i",offset) if mem else bytes((0xc8|(source&7),))
    return prefix+body+(bytes((control,)) if m==1 else b"")


def reference(form,left,right,control):
    m,p,o,n=form
    result=bytearray()
    for start in range(0,n,16):
        a,b=left[start:start+16],right[start:start+16]
        if o==0x70:
            if p==1:
                group,width=b,4
            else:
                group,width=(b[8:] if p==2 else b[:8]),2
            lanes=[group[i*width:(i+1)*width] for i in range(4)]
            picked=b"".join(lanes[(control//4**i)%4] for i in range(4))
            result+=picked if p==1 else b[:8]+picked if p==2 else picked+b[8:]
        elif o==0xc6:
            width=8 if p else 4
            count=16//width
            for lane in range(count):
                group=a if lane<count//2 else b
                index=(control//(2**(lane+start//8) if p else 4**lane))%count
                result+=group[index*width:(index+1)*width]
        else:
            result+=bytes(0 if mask>=128 else a[mask%16] for mask in b)
    return bytes(result)+bytes(32-n)


def groups(seeded=False):
    if seeded:
        rng=random.Random(0x5F1F70)
        return [(rng.randbytes(32),rng.randbytes(32),rng.randrange(256)) for _ in range(64)]
    return [(bytes((i+13*j)%256 for j in range(32)),bytes((i+29*j)%256 for j in range(32)),i)
            for i in range(256)]


def program(form,batch,base=0,out_base=0):
    data=bytearray();code=bytearray();want=bytearray()
    for left,right,control in batch:
        a,b=base+len(data),base+len(data)+32
        data+=left+right
        for mem in (False,True):
            output=out_base+len(want)
            code+=bytes.fromhex("c57c1088")+struct.pack("<i",a)  # old ymm9
            code+=bytes.fromhex("c57c1080")+struct.pack("<i",a)  # ymm8
            code+=bytes.fromhex("c57c10b8")+struct.pack("<i",b)  # ymm15
            code+=insn(form,control,mem,b,w=control&1)
            code+=bytes.fromhex("c57c118a")+struct.pack("<i",output)
            code+=bytes.fromhex("c57c1182")+struct.pack("<i",output+32)
            code+=bytes.fromhex("c57c11ba")+struct.pack("<i",output+64)
            want+=reference(form,left,right,control)+left+right
    return bytes(code),bytes(data),bytes(want)


class ExactShuffleTests(unittest.TestCase):
    def compare(self,seeded):
        batch=groups(seeded)
        for backend in backends():
            for form in FORMS:
                for start in range(0,len(batch),16):
                    code,data,want=program(form,batch[start:start+16])
                    cpu=cpu_for(code+b"\xf4",data)
                    flags=dict(cpu.flags);select(cpu,backend)
                    try:
                        cpu.run(1000)
                        self.assertEqual(cpu.memory.read(OUTPUT,len(want)),want,(backend,form,start))
                        self.assertEqual(cpu.memory.read(DATA,len(data)),data)
                        self.assertEqual(cpu.flags,flags)
                        if backend=="jit":self.assertEqual(cpu.jit_runner.fallbacks,0)
                        if backend=="native":self.assertEqual(cpu.native_runner.fallbacks,0)
                    finally:close(cpu)

    def test_all_controls_and_ignored_bits(self):
        self.compare(False)

    def test_seeded_raw_words(self):
        self.compare(True)

    def test_aliases_wig_and_direct_decoded_jit(self):
        patterns=[(bytes(range(32)),bytes(range(128,160))),
                  (struct.pack("<8I",0,0x80000000,0x7f800000,0x7f800001,
                              0x7fc12345,1,0x80000001,0xff800000),
                   struct.pack("<4Q",0x7ff0000000000001,0x7ff8000012345678,
                               0x8000000000000000,1))]
        for backend in backends():
            for form in FORMS:
                for left,right in patterns:
                    for w in (0,1):
                        for first,source in ((8,9),(9,15),(9,9)):
                            code=insn(form,0x1b,first=first,source=source,w=w)
                            cpu=cpu_for(code+b"\xf4")
                            set_vector(cpu,8,left);set_vector(cpu,9,right);set_vector(cpu,15,left)
                            flags=dict(cpu.flags);select(cpu,backend)
                            try:
                                if backend=="jit":
                                    # A delegated byte decoder would pass the
                                    # old fallback counter yet still reparse.
                                    with patch.object(cpu,"_step_vex",side_effect=AssertionError("redecoded VEX")):
                                        cpu.run(10)
                                else:cpu.run(10)
                                self.assertEqual(vector(cpu,9),reference(form,right if first==9 else left,
                                                 right if source==9 else left,0x1b))
                                self.assertEqual(vector(cpu,8),left)
                                self.assertEqual(vector(cpu,15),left)
                                self.assertEqual(cpu.flags,flags)
                            finally:close(cpu)

    def test_exact_unaligned_rip_sib_and_fault_atomicity(self):
        raw=bytes(range(32));before=bytes(range(128,160));a=bytes(range(64,96))
        for form in FORMS:
            m,p,o,n=form
            addr=DATA+17
            prefix=insn(form,0,True)[:4]+b"\x0d"
            extra=bytes((0,)) if m==1 else b""
            rip=prefix+struct.pack("<i",addr-CODE-len(prefix)-4-len(extra))+extra
            sib=insn(form,0,True)[:4]+b"\x8c\x88"+struct.pack("<i",5)+extra
            for code in (rip,sib):
                for mode in ("exact","short","split","permission"):
                    for backend in backends():
                        cpu=cpu_for(code+b"\xf4",b"",1);cpu.memory.unmap(DATA,1)
                        if mode=="split":
                            cpu.memory.map(addr,n//2,"r",raw[:n//2])
                            cpu.memory.map(addr+n//2,n//2,"r",raw[n//2:n])
                        else:
                            size=n-1 if mode=="short" else n
                            cpu.memory.map(addr,size,"x" if mode=="permission" else "r",raw[:size])
                        cpu.regs["rax"]=DATA;cpu.regs["rcx"]=3
                        set_vector(cpu,8,a);set_vector(cpu,9,before)
                        flags=dict(cpu.flags);select(cpu,backend)
                        try:
                            if mode=="exact":
                                cpu.run(10)
                                self.assertEqual(vector(cpu,9),reference(form,a,raw,0),(backend,form))
                            else:
                                with self.assertRaises(MemoryFault):cpu.run(10)
                                self.assertEqual(vector(cpu,9),before)
                            self.assertEqual(vector(cpu,8),a)
                            self.assertEqual(cpu.flags,flags)
                        finally:close(cpu)

    def test_reserved_vvvv_and_wrong_prefix(self):
        for form in FORMS:
            m,p,o,n=form
            raw=insn(form,0)
            if o==0x70:
                invalid=[raw[:2]+bytes((raw[2]^8,))+raw[3:]]
            else:
                wrong=2 if m==1 else 0
                invalid=[raw[:2]+bytes(((raw[2]&~3)|wrong,))+raw[3:]]
            for code in invalid:
                for backend in backends():
                    cpu=cpu_for(code+b"\xf4");before=(vector(cpu,9),vector(cpu,8),dict(cpu.flags))
                    select(cpu,backend)
                    try:
                        with self.assertRaises(UnsupportedInstruction):cpu.run(10)
                        self.assertEqual((vector(cpu,9),vector(cpu,8),cpu.flags),before)
                    finally:close(cpu)

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 oracle unavailable")
    def test_actual_hardware_all_twelve_forms(self):
        asm=[".text",".globl products","products:","mov %rdi,%rax","mov %rsi,%rdx"]
        data=bytearray();want=bytearray()
        for form in FORMS:
            code,payload,result=program(form,groups(False)+groups(True),len(data),len(want))
            data+=payload;want+=result
            for off in range(0,len(code),24):
                asm.append(".byte "+",".join(str(x) for x in code[off:off+24]))
        asm.extend(("vzeroupper","ret",'.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,want,"avx2")
