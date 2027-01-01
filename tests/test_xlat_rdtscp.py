"""Implicit byte table addressing and fixed synthetic processor/time queries."""
import platform
import random
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.test_sse_compare import CODE, DATA, OUTPUT, cpu_for, select
from tests.test_sse41_extrema import backends
from tests.test_vex_permute import close
from xpider_emu.cpu import CPU, UnsupportedInstruction
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.native import NativeCore, FAULT_READ, load_library

MASK=(1<<64)-1


def table():
    return bytes((i*73+19)&255 for i in range(256))


def hardware_words(raw):
    """Decode fixed-width hexadecimal lines, independent of host text EOL."""
    rows = raw.splitlines()
    if (len(rows) != 256 or any(len(row) != 16 or
            any(c not in b"0123456789abcdef" for c in row) for row in rows)):
        raise ValueError("invalid XLAT oracle output")
    return tuple(int(row, 16) for row in rows)


class XlatTests(unittest.TestCase):
    def test_seeded_four_engine_lookup_low_byte_only(self):
        rng=random.Random(63170)
        entries=[(rng.getrandbits(56)<<8)|i for i in range(256)]
        data=table()
        for backend in backends():
            for prefix in (b"",b"\x66",b"\x4f",b"\x67",b"\x66\x67\x4f"):
                for start in range(0,256,32):
                    code=bytearray()
                    expected=bytearray()
                    for i,a in enumerate(entries[start:start+32]):
                        code.extend(b"\x48\xb8"+struct.pack("<Q",a)+prefix+b"\xd7")
                        code.extend(bytes.fromhex("48 89 82")+struct.pack("<i",i*8))
                        expected.extend(struct.pack("<Q",(a&~255)|data[a&255]))
                    cpu=cpu_for(bytes(code)+b"\xf4",data)
                    cpu.regs["rbx"]=DATA | (0x1234<<32 if b"\x67" in prefix else 0)
                    cpu.regs["r11"]=OUTPUT  # REX.B must not select R11.
                    flags=dict(cpu.flags);cpu.df=True
                    select(cpu,backend)
                    try:
                        cpu.run(1000)
                        self.assertEqual(cpu.memory.read(OUTPUT,len(expected)),bytes(expected))
                        self.assertEqual(cpu.memory.read(DATA,256),data)
                        self.assertEqual(cpu.flags,flags)
                        self.assertTrue(cpu.df)
                        if backend=="jit":self.assertEqual(cpu.jit_runner.fallbacks,0)
                        if backend=="native":self.assertEqual(cpu.native_runner.fallbacks,0)
                    finally:close(cpu)

    def test_address_size_wrap_segment_order_and_exact_one_byte(self):
        for backend in backends():
            for prefix,rbx,al,segment,where in (
                    (b"",MASK-6,9,0,2),
                    (b"\x67",0xabcdfffffff9,9,0,2),
                    (b"\x64",0x12,3,DATA,DATA+0x15),
                    (b"\x65\x67",0x1234fffffff9,9,DATA,DATA+2),
                    (b"\x64\x65\x67",0x1234fffffff9,9,DATA,DATA+2)):
                memory=Memory()
                memory.map(CODE,16,"rx",prefix+b"\xd7\xf4")
                memory.map(where,1,"r",b"\x91")
                cpu=CPU(memory,rip=CODE)
                cpu.regs["rax"]=0x0123456789abcd00|al
                cpu.regs["rbx"]=rbx
                cpu.fs_base=segment if b"\x65" not in prefix else OUTPUT
                cpu.gs_base=segment if b"\x65" in prefix else 0
                flags=dict(cpu.flags);select(cpu,backend)
                try:
                    self.assertEqual(cpu.run(10),2)
                    self.assertEqual(cpu.regs["rax"],0x0123456789abcd91)
                    self.assertEqual(cpu.regs["rbx"],rbx)
                    self.assertEqual(cpu.flags,flags)
                finally:close(cpu)
        # A following plain lookup must not inherit the previous segment.
        for backend in backends():
            cpu=cpu_for(b"\x64\xd7\xd7\xf4",b"\x02\x02\x17")
            cpu.memory.map(DATA+0x4000,3,"r",b"\x00\x02\x00")
            cpu.fs_base=0x4000
            cpu.regs["rbx"]=DATA
            cpu.regs["rax"]=1
            select(cpu,backend)
            try:
                cpu.run(10)
                self.assertEqual(cpu.regs["rax"],0x17)
            finally:close(cpu)

    def test_unmapped_unreadable_and_prefix_rejection_leave_registers(self):
        for backend in backends():
            for prefix,error in ((b"",MemoryFault),(b"\x67",MemoryFault),
                                 (b"\x64",MemoryFault),(b"\xf0",UnsupportedInstruction),
                                 (b"\xf3",UnsupportedInstruction),(b"\xf2\x67",UnsupportedInstruction)):
                m=Memory();m.map(CODE,16,"rx",prefix+b"\xd7\xf4")
                # Hybrid mirrors require readable/execute-readable input
                # mappings, so exercise a missing byte there. The native
                # core write-only permission check is tested directly.
                if backend in ("interpreter","jit"):
                    m.map(DATA,1,"w")
                cpu=CPU(m,rip=CODE);cpu.regs["rax"]=0xabcd00
                cpu.regs["rbx"]=DATA
                before=dict(cpu.regs);flags=dict(cpu.flags)
                select(cpu,backend)
                try:
                    with self.assertRaises(error):cpu.run(10)
                    self.assertEqual(cpu.regs,before)
                    self.assertEqual(cpu.flags,flags)
                finally:close(cpu)
            cpu=cpu_for(b"\x67\x90\xf4")
            # Interpreter rejection of unrelated address-size overrides
            # remains unchanged (the historical JIT/native NOP exceptions
            # are not expanded by this instruction).
            if backend=="interpreter":
                with self.assertRaises(UnsupportedInstruction):cpu.step()

    @unittest.skipIf(load_library() is None,"native core not built")
    def test_direct_native_core_read_permission(self):
        for prefix in (b"",b"\x67"):
            core=NativeCore(load_library())
            try:
                code=bytearray(prefix+b"\xd7\xf4")
                self.assertTrue(core.map_span(CODE,CODE+len(code),code,"rx"))
                self.assertTrue(core.map_span(DATA,DATA+1,bytearray(b"!"),"w"))
                core.set_rip(CODE)
                core.set_reg(0,0x123400)
                core.set_reg(3,DATA)
                core.run(10)
                self.assertEqual(core.fault(),FAULT_READ)
                self.assertEqual(core.get_reg(0),0x123400)
            finally:core.close()

    @unittest.skipUnless(platform.machine().lower() in ("x86_64","amd64") and shutil.which("cc"),
                         "real x86-64 C compiler unavailable")
    def test_real_hardware_every_table_index(self):
        source=r"""
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
int main(void) {
    unsigned char table[256];
    for (unsigned i=0;i<256;i++) table[i]=(i*73+19)&255;
    for (unsigned i=0;i<256;i++) {
        uint64_t value=UINT64_C(0xfedcba9876543200)|i;
        __asm__ volatile ("xlatb" : "+a"(value) : "b"(table) : "memory");
        if (printf("%016" PRIx64 "\n", value) != 17) return 2;
    }
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)
            (p/"oracle.c").write_text(source)
            subprocess.run([shutil.which("cc"),"-O2",str(p/"oracle.c"),"-o",str(p/"oracle")],check=True)
            actual=subprocess.check_output([str(p/"oracle")])
        # Windows CRT text streams translate LF bytes to CR LF. Printing
        # fixed-width hex rather than binary keeps every register word exact.
        self.assertEqual(hardware_words(actual),
                         tuple(0xfedcba9876543200|i for i in table()))

    def test_hardware_oracle_text_transport_is_portable_and_strict(self):
        expected=tuple(0xfedcba9876543200|i for i in table())
        rows=[f"{word:016x}".encode("ascii") for word in expected]
        for ending in (b"\n",b"\r\n"):
            self.assertEqual(hardware_words(ending.join(rows)+ending),expected)
        for malformed in (rows[:-1],rows+[rows[0]],rows[:19]+[b"xyz"]+rows[20:],
                          rows[:19]+[b"0"+rows[19]]+rows[20:],
                          rows[:19]+[b"g"+rows[19][1:]]+rows[20:]):
            with self.assertRaises(ValueError):
                hardware_words(b"\r\n".join(malformed)+b"\r\n")


class RdtscpTests(unittest.TestCase):
    def test_four_engine_fixed_aux_and_tick_wrap(self):
        for backend in backends():
            for initial in (0,0xfffffffe,0x100000000,MASK-3,MASK):
                # Query after an ordinary instruction; copy each output
                # before the next query. Ticks are virtual, not host TSC.
                code=bytes.fromhex("90 0f 01 f9 48 89 07 48 89 57 08 48 89 4f 10"
                                   "90 0f 01 f9 48 89 47 18 48 89 57 20 48 89 4f 28 f4")
                cpu=cpu_for(code);cpu.regs["rdi"]=OUTPUT
                cpu.regs["rcx"]=cpu.regs["rdx"]=MASK
                cpu.tsc=initial;flags=dict(cpu.flags)
                select(cpu,backend)
                try:
                    self.assertEqual(cpu.run(30),11)
                    a=(initial+2)&MASK;b=(initial+7)&MASK
                    self.assertEqual(struct.unpack("<6Q",cpu.memory.read(OUTPUT,48)),
                                     (a&0xffffffff,a>>32,0,b&0xffffffff,b>>32,0))
                    self.assertEqual(cpu.tsc,(initial+11)&MASK)
                    self.assertEqual(cpu.flags,flags)
                    if backend=="native":self.assertEqual(cpu.native_runner.fallbacks,0)
                finally:close(cpu)
            cpu=cpu_for(bytes.fromhex("0f a2 f4"));cpu.regs["rax"]=0x80000001
            select(cpu,backend)
            try:
                cpu.run(10)
                self.assertEqual(cpu.regs["rdx"],(1<<29)|(1<<27))
            finally:close(cpu)

    def test_reserved_siblings_and_lock_fail(self):
        for backend in backends():
            for raw in (b"\x0f\x01\xf8",b"\xf0\x0f\x01\xf9",b"\xf3\x0f\x01\xf9"):
                cpu=cpu_for(raw+b"\xf4")
                before=dict(cpu.regs);flags=dict(cpu.flags)
                select(cpu,backend)
                try:
                    with self.assertRaises(UnsupportedInstruction):cpu.run(10)
                    self.assertEqual(cpu.regs,before)
                    self.assertEqual(cpu.flags,flags)
                finally:close(cpu)
