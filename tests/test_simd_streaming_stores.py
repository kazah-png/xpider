"""Checked byte-mask and cache-hint-only SIMD stores with authored operands."""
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

MAX = (1 << 64)-1
STREAMS = tuple((pp, opcode, size, vex) for pp,opcode in ((0,0x2b),(1,0x2b),(1,0xe7))
                for size,vex in ((16,False),(16,True),(32,True)))


def byte_mask(source, mask, *, vex=False, w=0, l=0, first=0, memory=False, short=False):
    modrm = (0 if memory else 0xc0) | (source%8)*8 | (mask%8)
    if not vex:
        return bytes((0x66,0x40|(w<<3)|(4 if source>=8 else 0)|(1 if mask>=8 else 0),
                      0x0f,0xf7,modrm))
    if short:
        return bytes((0xc5,(0 if source>=8 else 0x80)|((~first&15)<<3)|(l<<2)|1,0xf7,modrm))
    return bytes((0xc4,(0 if source>=8 else 0x80)|0x40|(0 if mask>=8 else 0x20)|1,
                  (w<<7)|((~first&15)<<3)|(l<<2)|1,0xf7,modrm))


def stream(form, src=9, base=2, *, w=0, offset=0, memory=True, first=0, short=False):
    pp, opcode, size, vex = form
    modrm = (0x80 if memory else 0xc0)|(src%8)*8|base%8
    tail = bytes((opcode,modrm)) + (struct.pack("<i",offset) if memory else b"")
    if not vex:
        return (b"\x66" if pp else b"")+bytes((0x40|(w<<3)|(4 if src>=8 else 0)|
                                              (1 if base>=8 else 0),0x0f))+tail
    v = ((~first&15)<<3)|((size==32)<<2)|pp
    if short:
        return bytes((0xc5,(0 if src>=8 else 0x80)|v))+tail
    return bytes((0xc4,(0 if src>=8 else 0x80)|0x40|(0 if base>=8 else 0x20)|1,
                  (w<<7)|v))+tail


def cases():
    r=random.Random(99551)
    for n in range(256):
        # Every raw byte appears in every mask lane, including all
        # low-bit combinations under both sign-bit values.
        yield r.randbytes(32),bytes((n+17*i)%256 for i in range(32))
    for bit in range(16):
        for complement in (False,True):
            yield r.randbytes(32),bytes(0x80 if (i==bit)!=complement else 0x7f
                                        for i in range(16))+r.randbytes(16)
    for _ in range(64):
        yield r.randbytes(32),r.randbytes(32)


def mask_program(batch, vex, input_base=0, output_base=0):
    code,data,want=bytearray(),bytearray(),bytearray()
    for i,(source,mask) in enumerate(batch):
        offset=input_base+len(data);out=output_base+len(want)
        data+=source+mask
        code+=insn(0,0x10,32,9,0,mem=True,offset=offset)
        code+=insn(0,0x10,32,15,0,mem=True,offset=offset+32)
        code+=b"\x48\x8d\xba"+struct.pack("<i",out)  # lea rdi,[rdx+out]
        code+=byte_mask(9,15,vex=vex,w=i%2)
        want+=bytes(s if m&128 else 0xa5 for s,m in zip(source[:16],mask[:16]))
    return bytes(code),bytes(data),bytes(want)


def check_no_redecode(cpu,backend):
    if backend=="jit": assert cpu.jit_runner.fallbacks==0
    if backend=="native": assert cpu.native_runner.fallbacks==0


class StreamingTests(unittest.TestCase):
    def test_packed_byte_masks_all_lanes_and_raw_values(self):
        for vex in (False,True):
            inputs=list(cases())
            for start in range(0,len(inputs),16):
                batch=inputs[start:start+16]
                code,data,want=mask_program(batch,vex)
                for backend in backends():
                    cpu=cpu_for(code+b"\xf4",data)
                    cpu.memory.write(OUTPUT,b"\xa5"*len(want))
                    flags=dict(cpu.flags);select(cpu,backend)
                    try:
                        cpu.run(1000)
                        self.assertEqual(cpu.memory.read(OUTPUT,len(want)),want)
                        self.assertEqual(vector(cpu,9),batch[-1][0])
                        self.assertEqual(vector(cpu,15),batch[-1][1])
                        self.assertEqual(cpu.regs["rdi"],OUTPUT+len(want)-16)
                        self.assertEqual(cpu.flags,flags)
                        check_no_redecode(cpu,backend)
                    finally:close(cpu)

    def test_byte_mask_aliases_prefix_lengths_and_zero_or_sparse_spans(self):
        raw=bytes((17*i+9)%256 for i in range(32))
        for code,src,mask in ((byte_mask(9,15),9,15),(byte_mask(9,15,vex=True),9,15),
                              (byte_mask(9,3,vex=True,short=True),9,3),
                              (byte_mask(3,3,vex=True,short=True),3,3)):
            for mode in ("sparse","late_fault","zero","overflow"):
                for backend in backends():
                    cpu=cpu_for(code+b"\xf4");address=0x900001
                    data=bytearray(raw)
                    mask_bytes=bytearray(32)
                    selected=(0,7,15)
                    if mode not in ("zero","overflow"):
                        for i in selected: mask_bytes[i]=0x80
                        # Alias case uses the same bytes as both mask and source.
                        if src==mask:
                            data[:16]=mask_bytes[:16]
                    elif mode=="overflow":
                        address=MAX-3;mask_bytes[7]=0x80
                        if src==mask:data[:16]=mask_bytes[:16]
                    else:
                        address=MAX
                        if src==mask:data[:16]=bytes(16)
                    if mode in ("sparse","late_fault"):
                        for i in selected:
                            cpu.memory.map(address+i,1,"r" if mode=="late_fault" and i==15 else "rw",b"!")
                    set_vector(cpu,src,bytes(data))
                    if src!=mask:set_vector(cpu,mask,bytes(mask_bytes))
                    cpu.regs["rdi"]=address
                    before={i:vector(cpu,i) for i in range(16)}
                    flags=dict(cpu.flags);select(cpu,backend)
                    try:
                        if mode in ("late_fault","overflow"):
                            with self.assertRaises(MemoryFault):cpu.run(10)
                        else:
                            cpu.run(10)
                            check_no_redecode(cpu,backend)
                        if mode in ("sparse","late_fault"):
                            for i in selected:
                                self.assertEqual(cpu.memory.read(address+i,1),
                                    bytes((data[i],)) if mode=="sparse" else b"!")
                        self.assertEqual({i:vector(cpu,i) for i in range(16)},before)
                        self.assertEqual(cpu.regs["rdi"],address)
                        self.assertEqual(cpu.flags,flags)
                    finally:close(cpu)
        # Legacy FS override goes through the interpreter where needed;
        # the following plain instruction must use RDI without stale FS.
        for backend in backends():
            code=b"\x64"+byte_mask(9,15)+byte_mask(9,15,vex=True)+b"\xf4"
            cpu=cpu_for(code);cpu.fs_base=0x1000;cpu.regs["rdi"]=OUTPUT
            cpu.memory.map(OUTPUT+0x1000,1,"rw",b"!")
            set_vector(cpu,9,raw);set_vector(cpu,15,bytes((128,))+bytes(31))
            select(cpu,backend)
            try:
                cpu.run(10)
                self.assertEqual(cpu.memory.read(OUTPUT+0x1000,1),raw[:1])
                self.assertEqual(cpu.memory.read(OUTPUT,1),raw[:1])
            finally:close(cpu)
        # A write-only valid destination does not require old memory bytes.
        # The hybrid mirror currently needs readable backing to copy
        # regions; the CPU core itself is exercised directly below.
        for backend in ("interpreter","jit"):
            cpu=cpu_for(byte_mask(9,15,vex=True)+b"\xf4")
            cpu.memory.map(0x900000,1,"w")
            cpu.regs["rdi"]=0x900000
            set_vector(cpu,9,raw);set_vector(cpu,15,bytes((128,))+bytes(31))
            select(cpu,backend)
            try:cpu.run(10);check_no_redecode(cpu,backend)
            finally:close(cpu)

    @unittest.skipIf(load_library() is None,"native core not built")
    def test_direct_native_core_write_only_span(self):
        for vex in (False,True):
            source=bytearray(byte_mask(9,15,vex=vex)+b"\xf4")
            out=bytearray(b"!")
            core=NativeCore(load_library())
            try:
                self.assertTrue(core.map_span(CODE,CODE+len(source),source,"rx"))
                self.assertTrue(core.map_span(0x900000,0x900001,out,"w"))
                core.set_rip(CODE);core.set_reg(7,0x900000)
                core.set_xmm(9,0xabcdef0425,0)
                core.set_xmm(15,0x80,0)
                self.assertEqual(core.run(10),2)
                self.assertEqual(core.fault(),FAULT_NONE)
                self.assertEqual(out,b"%")
            finally:core.close()

    def test_streaming_store_widths_addresses_and_fault_atomicity(self):
        raw=bytes(range(1,33))
        for form in STREAMS:
            pp,op,size,vex=form
            for mode in ("exact","unaligned","short","split","readonly"):
                for backend in backends():
                    # Extended data register and base, and W ignored.
                    code=stream(form,9,8,w=1)
                    cpu=cpu_for(code+b"\xf4")
                    address=0x900000+(1 if mode=="unaligned" else 0)
                    cpu.regs["r8"]=address
                    if mode=="split":
                        cpu.memory.map(address,size//2,"rw",b"!"*(size//2))
                        cpu.memory.map(address+size//2,size//2,"rw",b"!"*(size//2))
                    else:
                        length=size-1 if mode=="short" else size
                        cpu.memory.map(address,length,"r" if mode=="readonly" else "rw",b"!"*length)
                    set_vector(cpu,9,raw);flags=dict(cpu.flags);select(cpu,backend)
                    try:
                        if mode=="exact":
                            cpu.run(10)
                            self.assertEqual(cpu.memory.read(address,size),raw[:size])
                            check_no_redecode(cpu,backend)
                            if backend=="block" and not vex:
                                self.assertEqual(cpu.native_runner.executed,1)
                        else:
                            with self.assertRaises(MemoryFault):cpu.run(10)
                            if mode=="split":
                                self.assertEqual(cpu.memory.read(address,size//2),b"!"*(size//2))
                                self.assertEqual(cpu.memory.read(address+size//2,size//2),b"!"*(size//2))
                            else:self.assertEqual(cpu.memory.read(address,length),b"!"*length)
                        self.assertEqual(vector(cpu,9),raw)
                        self.assertEqual(cpu.flags,flags)
                    finally:close(cpu)
            # RIP-relative and SIB addressing, including short VEX prefixes.
            for short in ((False,True) if vex else (False,)):
                prefix=stream(form,3,2,short=short)[:-5]
                rip=prefix+b"\x1d"+struct.pack("<i",OUTPUT-(CODE+len(prefix)+5))
                sib=prefix+b"\x5c\x88\x10" # [rax+rcx*4+16]
                for code in (rip,sib):
                    for backend in backends():
                        cpu=cpu_for(code+b"\xf4");cpu.regs["rax"]=OUTPUT-32;cpu.regs["rcx"]=4
                        set_vector(cpu,3,raw);select(cpu,backend)
                        try:
                            cpu.run(10)
                            self.assertEqual(cpu.memory.read(OUTPUT,size),raw[:size])
                            self.assertEqual(cpu.memory.read(OUTPUT+size,1),b"\0")
                            check_no_redecode(cpu,backend)
                        finally:close(cpu)

    def test_reserved_encodings_never_transfer(self):
        bad=[byte_mask(9,15,memory=True),byte_mask(9,15,vex=True,memory=True),
             byte_mask(9,15,vex=True,l=1), b"\x0f\xf7\xc1",
             b"\xf3\x0f\xf7\xc1", b"\xf0"+byte_mask(9,15)]
        bad+= [byte_mask(9,15,vex=True,first=i) for i in range(1,16)]
        for form in STREAMS:
            bad.append(stream(form,memory=False))
            if form[3]:bad+= [stream(form,first=i) for i in range(1,16)]
            else:bad.append(b"\xf0"+stream(form))
        for code in bad:
            for backend in backends():
                cpu=cpu_for(code+b"\xf4")
                cpu.regs["rdi"]=OUTPUT
                set_vector(cpu,9,bytes(range(32)));set_vector(cpu,15,bytes([255])*32)
                before={i:vector(cpu,i) for i in range(16)}
                flags=dict(cpu.flags);select(cpu,backend)
                try:
                    with self.assertRaises(UnsupportedInstruction):cpu.run(10)
                    self.assertEqual(cpu.memory.read(OUTPUT,32),bytes(32))
                    self.assertEqual({i:vector(cpu,i) for i in range(16)},before)
                    self.assertEqual(cpu.flags,flags)
                finally:close(cpu)

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64","amd64") and
                         shutil.which("gcc"),"GNU x86-64 oracle unavailable")
    def test_hardware_exact_guest_bytes(self):
        asm=[".text",".globl samples","samples:","mov %rdi,%rax","mov %rsi,%rdx"]
        data,want=bytearray(),bytearray()
        for vex in (False,True):
            code,raw,expected=mask_program(list(cases()),vex,len(data),len(want))
            data+=raw;want+=expected
            for off in range(0,len(code),24):
                asm.append(".byte "+",".join(str(x) for x in code[off:off+24]))
        # Align the streams separately; all prefix/width combinations
        # store just the selected width of an independently loaded vector.
        pad=(-len(want))%32;want+=b"\xa5"*pad
        rng=random.Random(4443)
        for form in STREAMS:
            size=form[2]
            for i in range(16):
                raw=rng.randbytes(32);offset=len(data);target=len(want)
                data+=raw
                code=insn(0,0x10,32,9,0,mem=True,offset=offset)+stream(form,w=i%2,offset=target)
                want+=raw[:size]+b"\xa5"*(32-size)
                asm.append(".byte "+",".join(str(x) for x in code))
        asm.extend(("sfence","vzeroupper","ret",'.section .note.GNU-stack,"",@progbits'))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/"samples.S").write_text("\n".join(asm)+"\n")
            (root/"main.c").write_text(
                '#include <stdio.h>\n#include <string.h>\nextern void samples(const unsigned char*, unsigned char*);\n'
                f'_Alignas(32) static unsigned char data[{len(data)}];\n'
                f'_Alignas(32) static unsigned char output[{len(want)}];\n'
                'int main(void) { if(!__builtin_cpu_supports("avx")) return 77;'
                'memset(output,0xa5,sizeof output);'
                'if(fread(data,1,sizeof data,stdin)!=sizeof data) return 1;'
                'samples(data,output); return fwrite(output,1,sizeof output,stdout)!=sizeof output; }')
            subprocess.run(["gcc","-march=x86-64",str(root/"main.c"),str(root/"samples.S"),
                            "-o",str(root/"samples")],check=True,capture_output=True)
            actual=subprocess.run([str(root/"samples")],input=bytes(data),capture_output=True)
            if actual.returncode==77:self.skipTest("host lacks AVX")
            actual.check_returncode()
        self.assertEqual(actual.stdout,bytes(want))
