"""LDDQU and both VLDDQU widths: exact unaligned guest memory loads."""
import platform
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_sse_compare import CODE, DATA, OUTPUT, cpu_for, select
from tests.test_sse41_extrema import backends
from tests.test_vex_packed_moves import insn
from tests.test_vex_permute import set_vector, vector, close
from xpider_emu.cpu import UnsupportedInstruction
from xpider_emu.memory import MemoryFault
from xpider_emu.native import NativeCore, FAULT_NONE, load_library

FORMS=((False,16),(True,16),(True,32))
MAX=(1<<64)-1


def prefix(vex,size,reg,base=0,w=0,first=0,short=False):
    if not vex:
        return bytes((0xf2,0x40|(w<<3)|(4 if reg>=8 else 0)|(1 if base>=8 else 0),0x0f,0xf0))
    pp=((~first&15)<<3)|((size==32)<<2)|3
    r=0 if reg>=8 else 0x80
    if short:
        return bytes((0xc5,r|pp,0xf0))
    return bytes((0xc4,r|0x40|(0 if base>=8 else 0x20)|1,(w<<7)|pp,0xf0))


def load(form,reg=9,base=8,offset=0,*,w=0,first=0,short=False,memory=True):
    return prefix(*form,reg,base,w,first,short)+(
        bytes((0x80|(reg%8)*8|base%8,))+struct.pack("<i",offset) if memory
        else bytes((0xc0|(reg%8)*8|base%8,)))


def projected(form,raw,dirty):
    vex,size=form
    return raw[:size]+(bytes(32-size) if vex else dirty[size:])


def assert_direct(cpu,backend):
    if backend=="jit":assert cpu.jit_runner.fallbacks==0
    if backend=="native":assert cpu.native_runner.fallbacks==0


class LddquTests(unittest.TestCase):
    def test_seeded_all_32_alignments_and_wig_prefix_forms(self):
        rng=random.Random(63187)
        for form in FORMS:
            for n in range(32):
                raw=rng.randbytes(32);dirty=rng.randbytes(32)
                # Cross every possible unaligned byte offset in a 64-byte
                # span while using extended destinations and base registers.
                for short in ((False,True) if form[0] else (False,)):
                    for backend in backends():
                        base=0 if short else 8
                        code=load(form,9,base,n,w=n%2,short=short)+b"\xf4"
                        cpu=cpu_for(code);address=0x900000
                        cpu.memory.map(address+n,form[1],"r",raw[:form[1]])
                        cpu.regs["rax" if short else "r8"]=address
                        set_vector(cpu,9,dirty);set_vector(cpu,15,raw)
                        before=dict(cpu.regs);flags=dict(cpu.flags);select(cpu,backend)
                        try:
                            self.assertEqual(cpu.run(10),2)
                            self.assertEqual(vector(cpu,9),projected(form,raw,dirty))
                            self.assertEqual(vector(cpu,15),raw)
                            self.assertEqual(cpu.regs,before)
                            self.assertEqual(cpu.flags,flags)
                            assert_direct(cpu,backend)
                        finally:close(cpu)

    def test_rip_relative_sib_and_legacy_segment_override(self):
        raw=bytes(range(1,33));dirty=bytes(range(32,64))
        for form in FORMS:
            for short in ((False,True) if form[0] else (False,)):
                head=prefix(*form,3,short=short)
                address=OUTPUT+1
                rip=head+b"\x1d"+struct.pack("<i",address-(CODE+len(head)+5))
                sib=head+b"\x5c\x88\x10"
                for code in (rip,sib):
                    for backend in backends():
                        cpu=cpu_for(code+b"\xf4")
                        cpu.memory.write(address,raw)
                        cpu.regs["rax"]=address-32;cpu.regs["rcx"]=4
                        set_vector(cpu,3,dirty);select(cpu,backend)
                        try:
                            cpu.run(10);self.assertEqual(vector(cpu,3),projected(form,raw,dirty))
                            assert_direct(cpu,backend)
                        finally:close(cpu)
        for backend in backends():
            # A legacy FS operand followed by an unprefixed operand.
            code=b"\x64"+load((False,16),9,0)+load((False,16),15,0)+b"\xf4"
            cpu=cpu_for(code,raw);cpu.fs_base=OUTPUT-DATA
            cpu.memory.write(OUTPUT,bytes([7])*16)
            set_vector(cpu,9,dirty);set_vector(cpu,15,dirty)
            select(cpu,backend)
            try:
                cpu.run(10)
                self.assertEqual(vector(cpu,9),bytes([7])*16+dirty[16:])
                self.assertEqual(vector(cpu,15),raw[:16]+dirty[16:])
            finally:close(cpu)

    def test_complete_source_permissions_and_failed_load_no_destination_change(self):
        raw=bytes(range(32));dirty=bytes(range(32,64))
        for form in FORMS:
            size=form[1]
            for mode in ("short","split","writeonly","missing","overflow"):
                for backend in backends():
                    cpu=cpu_for(load(form)+b"\xf4")
                    address=MAX-size+2 if mode=="overflow" else 0x900003
                    cpu.regs["r8"]=address
                    if mode=="split":
                        cpu.memory.map(address,size//2,"r",raw[:size//2])
                        cpu.memory.map(address+size//2,size//2,"r",raw[size//2:size])
                    elif mode not in ("missing","overflow"):
                        n=size-1 if mode=="short" else size
                        cpu.memory.map(address,n,"wx" if mode=="writeonly" else "r",raw[:n])
                    set_vector(cpu,9,dirty);flags=dict(cpu.flags);select(cpu,backend)
                    try:
                        with self.assertRaises(MemoryFault):
                            cpu.run(10)
                        self.assertEqual(vector(cpu,9),dirty)
                        self.assertEqual(cpu.flags,flags)
                    finally:close(cpu)

    def test_reserved_encodings_never_transfer(self):
        bad=[load((False,16),memory=False),b"\xf0"+load((False,16)),
             b"\x66"+load((False,16)),b"\xf3\x0f\xf0\x00",b"\x0f\xf0\x00"]
        for form in FORMS[1:]:
            bad.append(load(form,memory=False))
            bad.extend(load(form,first=i) for i in range(1,16))
        for code in bad:
            for backend in backends():
                cpu=cpu_for(code+b"\xf4")
                cpu.regs["r8"]=DATA
                dirty=bytes(range(32));set_vector(cpu,9,dirty)
                flags=dict(cpu.flags);select(cpu,backend)
                try:
                    with self.assertRaises(UnsupportedInstruction):cpu.run(10)
                    self.assertEqual(vector(cpu,9),dirty)
                    self.assertEqual(cpu.flags,flags)
                finally:close(cpu)

    def test_direct_native_spans_and_no_extra_read(self):
        if load_library() is None:self.skipTest("native core unavailable")
        raw=bytes(range(1,33));dirty=bytes(range(32,64))
        for form in FORMS:
            size=form[1]
            for mode in ("exact","split","short","writeonly"):
                code=load(form)+b"\xf4"
                core=NativeCore(load_library())
                try:
                    self.assertTrue(core.map_span(CODE,CODE+len(code),bytearray(code),"rx"))
                    src=0x900003
                    if mode=="split":
                        self.assertTrue(core.map_span(src,src+size//2,bytearray(raw[:size//2]),"r"))
                        self.assertTrue(core.map_span(src+size//2,src+size,bytearray(raw[size//2:size]),"r"))
                    else:
                        n=size-1 if mode=="short" else size
                        self.assertTrue(core.map_span(src,src+n,bytearray(raw[:n]),"w" if mode=="writeonly" else "r"))
                    core.set_rip(CODE);core.set_reg(8,src)
                    core.set_xmm(9,*struct.unpack("<2Q",dirty[:16]))
                    core.set_ymm(9,*struct.unpack("<2Q",dirty[16:]))
                    core.run(10)
                    got=struct.pack("<4Q",*core.get_xmm(9),*core.get_ymm(9))
                    if mode=="exact":
                        self.assertEqual(core.fault(),FAULT_NONE)
                        self.assertEqual(got,projected(form,raw,dirty))
                    else:
                        self.assertNotEqual(core.fault(),FAULT_NONE)
                        self.assertEqual(got,dirty)
                finally:core.close()

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and shutil.which("gcc"),
                         "GNU x86-64 oracle unavailable")
    def test_raw_hardware_oracle(self):
        asm=[".text",".globl samples","samples:","mov %rdi,%rax","mov %rsi,%rdx"]
        rng=random.Random(63188);data,want=bytearray(),bytearray()
        for form in FORMS:
            for n in range(64):
                raw=rng.randbytes(32);dirty=rng.randbytes(32)
                start=len(data);data+=dirty+bytes(n)+raw
                code=insn(0,0x10,32,9,0,mem=True,offset=start)
                code+=load(form,9,0,start+32+n,w=n%2,short=form[0] and n%3==0)
                code+=insn(0,0x11,32,9,2,mem=True,offset=len(want))
                want+=projected(form,raw,dirty)
                asm.append(".byte "+",".join(str(x) for x in code))
        asm.extend(("vzeroupper","ret",'.section .note.GNU-stack,"",@progbits'))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/"samples.S").write_text("\n".join(asm)+"\n")
            (root/"main.c").write_text(
                '#include <stdio.h>\nextern void samples(const unsigned char*, unsigned char*);\n'
                f'static unsigned char data[{len(data)}], output[{len(want)}];'
                'int main(void) { if(!__builtin_cpu_supports("avx") || !__builtin_cpu_supports("sse3")) return 77;'
                'if(fread(data,1,sizeof data,stdin)!=sizeof data) return 1;'
                'samples(data,output); return fwrite(output,1,sizeof output,stdout)!=sizeof output; }')
            subprocess.run(["gcc","-march=x86-64",str(root/"main.c"),str(root/"samples.S"),
                            "-o",str(root/"samples")],check=True,capture_output=True)
            actual=subprocess.run([str(root/"samples")],input=bytes(data),capture_output=True)
            if actual.returncode==77:self.skipTest("host lacks SSE3/AVX")
            actual.check_returncode()
        self.assertEqual(actual.stdout,bytes(want))
