"""Public SSE4.1/AVX narrow element transfers; exact byte-level oracle."""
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

FORMS=tuple((vex,op,n) for vex in (False,True) for op,n in
            ((0x14,1),(0x15,2),(0x16,4),(0x16,8),(0x17,4),
             (0x20,1),(0x21,4),(0x22,4),(0x22,8)))


def insn(vex,op,n,ctrl,route,offset=0,*,first=8,alias=False,l=0):
    w=8 if n==8 else 0
    if vex:
        p=(0x79 if op<0x20 else ((~first&15)<<3)|1)| (0x80 if w else 0)|l
        prefix=bytes((0xc4,0x63 if route=="mem" else 0x43,p,op))
    else:
        prefix=bytes((0x66,(0x44 if route=="mem" else 0x45)|w,0x0f,0x3a,op))
    if route=="mem":
        return prefix+bytes((0x8a if op<0x20 else 0x88,))+struct.pack("<i",offset)+bytes((ctrl,))
    return prefix+bytes((0xcf if not alias else 0xff,ctrl))


def oracle(vex,op,n,ctrl,route,old,merge,source):
    if op<0x20:
        slot=ctrl&(16//n-1)
        return old[slot*n:(slot+1)*n]+bytes(8-n)+old
    out=bytearray(merge[:16] if vex else old[:16])
    slot=(ctrl>>4)&3 if op==0x21 else ctrl&(16//n-1)
    src_index=(ctrl>>6)*4 if op==0x21 and route=="reg" else 0
    out[slot*n:(slot+1)*n]=source[src_index:src_index+n]
    if op==0x21:
        for i in range(4):
            if ctrl&(1<<i):out[i*4:i*4+4]=bytes(4)
    return bytes(out)+(bytes(16) if vex else old[16:])


def cases(seeded):
    if not seeded:
        return [(bytes(range(32)),bytes(range(32,64)),bytes(range(128,160)),i)
                for i in range(256)]
    rng=random.Random(0x3a2117)
    return [(rng.randbytes(32),rng.randbytes(32),rng.randbytes(32),rng.randrange(256))
            for _ in range(64)]


def program(vex,op,n,batch,*,base=0,out_base=0):
    data=bytearray();result=bytearray();code=bytearray()
    for old,merge,source,ctrl in batch:
        a,b,c=base+len(data),base+len(data)+32,base+len(data)+64
        data+=old+merge+source
        for route in ("reg","mem"):
            dest=out_base+len(result)
            code+=bytes.fromhex("c57c1088")+struct.pack("<i",a)  # ymm9
            code+=bytes.fromhex("c57c1080")+struct.pack("<i",b)  # ymm8
            code+=bytes.fromhex("c57c10b8")+struct.pack("<i",c)  # ymm15
            code+=bytes.fromhex("49bf")+source[:8]
            code+=insn(vex,op,n,ctrl,route,dest if op<0x20 else c)
            if op<0x20:
                if route=="reg":
                    code+=bytes.fromhex("4c89ba")+struct.pack("<i",dest)  # r15
                code+=bytes.fromhex("c57c118a")+struct.pack("<i",dest+8)
            else:
                code+=bytes.fromhex("c57c118a")+struct.pack("<i",dest)
            result+=oracle(vex,op,n,ctrl,route,old,merge,source)
    return bytes(code),bytes(data),bytes(result)


class NarrowLaneTests(unittest.TestCase):
    def compare(self,seeded):
        batch_all=cases(seeded)
        for backend in backends():
            for vex,op,n in FORMS:
                for start in range(0,len(batch_all),32):
                    code,data,want=program(vex,op,n,batch_all[start:start+32])
                    cpu=cpu_for(code+b"\xf4",data)
                    flags=dict(cpu.flags)
                    select(cpu,backend)
                    try:
                        cpu.run(1000)
                        self.assertEqual(cpu.memory.read(OUTPUT,len(want)),want,
                                         (backend,vex,op,n,start))
                        self.assertEqual(cpu.flags,flags)
                        self.assertEqual(cpu.memory.read(DATA,len(data)),data)
                        if backend=="jit":self.assertEqual(cpu.jit_runner.fallbacks,0)
                        if backend=="native":self.assertEqual(cpu.native_runner.fallbacks,0)
                    finally:
                        if cpu.native_runner is not None:cpu.native_runner.close()

    def test_all_256_controls_register_and_memory(self):self.compare(False)

    def test_seeded_raw_values_all_backends(self):self.compare(True)

    def test_insertps_aliases_and_zero_after_insert(self):
        old,merge,source,_=cases(False)[0]
        for backend in backends():
            for vex in (False,True):
                for ctrl in range(256):
                    # XMM15 replaces its own source; VEX can also alias
                    # the separate merge source with that destination.
                    for first in ((8,15) if vex else (15,)):
                        cpu=cpu_for(insn(vex,0x21,4,ctrl,"reg",first=first,alias=True)+b"\xf4")
                        cpu.xmm["xmm15"]=int.from_bytes(source[:16],"little")
                        cpu.ymm_high[15]=int.from_bytes(source[16:],"little")
                        cpu.xmm["xmm8"]=int.from_bytes(merge[:16],"little")
                        select(cpu,backend)
                        try:
                            cpu.run(10)
                            actual=cpu.xmm["xmm15"].to_bytes(16,"little")+cpu.ymm_high[15].to_bytes(16,"little")
                            self.assertEqual(actual,oracle(vex,0x21,4,ctrl,"reg",source,
                                                          merge if first==8 else source,source))
                        finally:
                            if cpu.native_runner is not None:cpu.native_runner.close()

    def test_exact_rip_relative_memory_spans_and_fault_atomicity(self):
        old,merge,source,_=cases(False)[0]
        for vex,op,n in FORMS:
            # Convert the displacement-only r/m to RIP-relative, with its
            # address relative to the byte after imm8, not the ModRM.
            address=DATA+17
            ctrl=0xff if op==0x21 else 0xfe
            raw=insn(vex,op,n,ctrl,"mem")
            prefix=raw[:-6]+b"\x0d"
            code=prefix+struct.pack("<i",address-(CODE+len(prefix)+5))+bytes((ctrl,))+b"\xf4"
            for mode in ("exact","short","split","wrong_permission"):
                if n==1 and mode=="split":continue
                for backend in backends():
                    cpu=cpu_for(code,b"",1)
                    cpu.memory.unmap(DATA,1)
                    perm="rw" if op<0x20 else "r"
                    if mode=="split":
                        cpu.memory.map(address,n//2,perm,source[:n//2])
                        cpu.memory.map(address+n//2,n//2,perm,source[n//2:n])
                    elif mode=="short" and n==1:
                        pass
                    else:
                        count=n-1 if mode=="short" else n
                        access=("r" if op<0x20 else "x") if mode=="wrong_permission" else perm
                        cpu.memory.map(address,count,access,source[:count])
                    cpu.xmm["xmm9"]=int.from_bytes(old[:16],"little")
                    cpu.ymm_high[9]=int.from_bytes(old[16:],"little")
                    cpu.xmm["xmm8"]=int.from_bytes(merge[:16],"little")
                    before=(cpu.xmm["xmm9"],cpu.ymm_high[9],dict(cpu.flags))
                    select(cpu,backend)
                    try:
                        if mode=="exact":
                            self.assertEqual(cpu.run(10),2)
                            want=oracle(vex,op,n,ctrl,"mem",old,merge,source)
                            if op<0x20:
                                self.assertEqual(cpu.memory.read(address,n),want[:n])
                                self.assertEqual((cpu.xmm["xmm9"],cpu.ymm_high[9],cpu.flags),before)
                            else:
                                actual=cpu.xmm["xmm9"].to_bytes(16,"little")+cpu.ymm_high[9].to_bytes(16,"little")
                                self.assertEqual(actual,want)
                                self.assertEqual(cpu.memory.read(address,n),source[:n])
                        else:
                            with self.assertRaises(MemoryFault):cpu.run(10)
                            self.assertEqual((cpu.xmm["xmm9"],cpu.ymm_high[9],cpu.flags),before)
                    finally:
                        if cpu.native_runner is not None:cpu.native_runner.close()

    def test_reserved_prefix_fields_and_old_synthetic_aliases(self):
        invalid=[insn(True,op,n,0,"reg",l=4) for vex,op,n in FORMS if vex]
        for op in (0x14,0x15,0x16,0x17):
            raw=bytearray(insn(True,op,4,0,"reg"));raw[2]=0x71
            invalid.append(bytes(raw))
        invalid += [bytes.fromhex("450f3a14cf00"), bytes.fromhex("c4437919cf00"),
                    bytes.fromhex("c4437110cf00")]
        for raw in invalid:
            for backend in backends():
                cpu=cpu_for(raw+b"\xf4")
                before=(cpu.xmm["xmm9"],cpu.ymm_high[9],dict(cpu.flags),cpu.regs["r15"])
                select(cpu,backend)
                try:
                    with self.assertRaises(UnsupportedInstruction):cpu.run(10)
                    self.assertEqual((cpu.xmm["xmm9"],cpu.ymm_high[9],cpu.flags,cpu.regs["r15"]),before)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 oracle unavailable")
    def test_hardware_exact_public_encodings_and_all_controls(self):
        asm=[".text",".globl products","products:","push %r15","mov %rdi,%rax","mov %rsi,%rdx"]
        data=bytearray();want=bytearray()
        for vex,op,n in FORMS:
            code,payload,result=program(vex,op,n,cases(False)+cases(True),
                                        base=len(data),out_base=len(want))
            data+=payload;want+=result
            # Execute exactly the bytes used by the guest, rather than
            # letting the assembler choose an alternative PEXTRW form.
            for off in range(0,len(code),24):
                asm.append(".byte "+",".join(str(x) for x in code[off:off+24]))
        asm.extend(("vzeroupper","pop %r15","ret",'.section .note.GNU-stack,"",@progbits'))
        test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(self,asm,data,want,"avx")
