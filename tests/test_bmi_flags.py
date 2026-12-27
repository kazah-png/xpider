"""Flag-changing scalar BMI through interpreter, decoded JIT, and portable C."""
import itertools
import platform
import random
import shutil
import struct
import sys
import unittest

from tests.test_bmi2_neutral import encode, inputs
from tests.test_sse_compare import CODE, DATA, cpu_for, select
from tests.test_sse41_extrema import backends
from tests import test_ssse3_horizontal
from xpider_emu.cpu import REGISTERS, UnsupportedInstruction
from xpider_emu.memory import MemoryFault

FORMS = ((0xf2, 0, "andn"), (0xf7, 0, "bextr"), (0xf3, 1, "blsr"),
         (0xf3, 2, "blsmsk"), (0xf3, 3, "blsi"), (0xf5, 0, "bzhi"))


def encoding(form, width, dest, control, rm, *, group_r=0, **kw):
    opcode, extension, kind = form
    if extension:
        control, dest = dest, extension+group_r
    return encode((2, 0, opcode, kind), width, dest, control, rm, **kw)


def reference(kind, width, source, control):
    """Bit string reference with an explicit low-bit scan."""
    digits = f"{source % 2**width:0{width}b}"[::-1]
    ctl = f"{control % 2**width:0{width}b}"[::-1]
    first = digits.find("1")
    carry = False
    if kind == "andn":
        bits = [a == "1" and b == "0" for a, b in zip(digits, ctl)]
    elif kind == "bextr":
        start = control % 256
        count = (control//256) % 256
        field = digits[start:start+count]
        bits = [char == "1" for char in field]
    elif kind == "bzhi":
        count = control % 256
        carry = count >= width
        bits = [digit == "1" and i < count for i, digit in enumerate(digits)]
    elif kind == "blsr":
        carry = first == -1
        bits = [digit == "1" and i != first for i, digit in enumerate(digits)]
    elif kind == "blsmsk":
        carry = first == -1
        bits = [carry or i <= first for i in range(width)]
    else:
        carry = first != -1
        bits = [i == first for i in range(width)]
    value = sum(2**i for i, bit in enumerate(bits) if bit)
    flags = {"cf": carry, "of": False, "zf": value == 0}
    if kind != "bextr":
        flags["sf"] = value >= 2**(width-1)
    return value, flags


def cases(width):
    for a, b, _, i in inputs(width):
        # Every start/index byte, varied lengths including 0 and 255,
        # and garbage above the low control word.
        length = (i*37) % 256
        control = (b & ~65535) | (length << 8) | i
        yield a, control, i


def expected(before, flags, form, width, dest, control, source):
    result, defined = reference(form[2], width, source, before[REGISTERS[control]])
    registers = dict(before)
    registers[REGISTERS[dest]] = result
    after = dict(flags)
    after.update(defined)
    return registers, after


class BmiFlagTests(unittest.TestCase):
    def run_case(self, backend, form, width, dest, control, rm, initial, *,
                 mem=False, pattern=0, group_r=0):
        data = initial[REGISTERS[rm]]
        insn = encoding(form, width, dest, control, 0 if mem else rm,
                        mod=1 if mem else 3, disp=b"\x03" if mem else b"", group_r=group_r)
        cpu = cpu_for(insn+b"\xf4", b"xyz"+data.to_bytes(8, "little"))
        cpu.regs.update(initial)
        if mem:
            cpu.regs["rax"] = DATA
        before = dict(cpu.regs)
        cpu.flags.update({k: bool(pattern >> i & 1) for i, k in enumerate(cpu.flags)})
        flags = dict(cpu.flags)
        vectors = dict(cpu.xmm), list(cpu.ymm_high)
        select(cpu, backend)
        try:
            self.assertEqual(cpu.run(10), 2)
            want, wantflags = expected(before, flags, form, width, dest, control, data)
            self.assertEqual(cpu.regs, want, (backend, form, width, dest, control, rm, mem))
            self.assertEqual(cpu.flags, wantflags, (backend, form, width, data))
            self.assertEqual((dict(cpu.xmm), list(cpu.ymm_high)), vectors)
            if backend == "jit":
                self.assertEqual(cpu.jit_runner.fallbacks, 0)
            if backend == "native":
                self.assertEqual(cpu.native_runner.fallbacks, 0)
        finally:
            if cpu.native_runner is not None:
                cpu.native_runner.close()

    def test_seeded_register_and_unaligned_memory_all_forms(self):
        for backend, form, width in itertools.product(backends(), FORMS, (32, 64)):
            for a, b, i in cases(width):
                initial = {"r9": 0xabcdef0123456789, "r10": b, "r11": a}
                for mem in (False, True):
                    self.run_case(backend, form, width, 9, 10, 11, initial,
                                  mem=mem, pattern=i)

    def test_aliases_and_group_opcode_extensions(self):
        rng = random.Random(0xf327)
        for backend, form, width in itertools.product(backends(), FORMS, (32, 64)):
            for dest, control, rm in ((9, 9, 11), (11, 10, 11), (9, 9, 9),
                                      (9, 11, 11), (2, 2, 9), (2, 9, 2)):
                initial = {r: rng.getrandbits(64) for r in ("rdx", "r9", "r10", "r11")}
                for group_r in ((0, 8) if form[1] else (0,)):
                    self.run_case(backend, form, width, dest, control, rm, initial,
                                  pattern=31, group_r=group_r)

    def test_exact_rip_relative_and_sib_memory_spans(self):
        for backend, form, width in itertools.product(backends(), FORMS, (32, 64)):
            size = width//8
            prefix = encoding(form, width, 9, 10, 5, mod=0, disp=bytes(4))
            rip = encoding(form, width, 9, 10, 5, mod=0,
                           disp=struct.pack("<i", DATA+5-CODE-len(prefix)))
            sib = encoding(form, width, 9, 10, 4, mod=1, disp=b"\x88\x01")
            for insn in (rip, sib):
                for missing in range(size+1):
                    data = b"\xff"*size
                    cpu = cpu_for(insn+b"\xf4", b"abcde"+data[:size-missing], 5+size-missing)
                    cpu.regs.update(rcx=1, r9=0xdeadbeefdeadbeef, r10=0x1122334455667788)
                    before, flags = dict(cpu.regs), dict(cpu.flags)
                    select(cpu, backend)
                    try:
                        if missing:
                            with self.assertRaises(MemoryFault):
                                cpu.run(10)
                            self.assertEqual(cpu.regs, before)
                            self.assertEqual(cpu.flags, flags)
                        else:
                            self.assertEqual(cpu.run(10), 2)
                            want, wantflags = expected(before, flags, form, width, 9, 10,
                                                       int.from_bytes(data, "little"))
                            self.assertEqual(cpu.regs, want)
                            self.assertEqual(cpu.flags, wantflags)
                    finally:
                        if cpu.native_runner is not None:
                            cpu.native_runner.close()

    def test_reserved_length_and_group_extension_before_data_access(self):
        for backend, width in itertools.product(backends(), (32, 64)):
            bad = [encoding(form, width, 9, 10, 0, mod=0, length=1) for form in FORMS]
            for extension in (0, 4, 5, 6, 7):
                bad.append(encode((2, 0, 0xf3, "reserved"), width, extension, 9, 0, mod=0))
            for insn in bad:
                cpu = cpu_for(insn+b"\xf4")
                cpu.regs["rax"] = 0xdead0000
                before, flags = dict(cpu.regs), dict(cpu.flags)
                select(cpu, backend)
                try:
                    with self.assertRaises(UnsupportedInstruction):
                        cpu.run(10)
                    self.assertEqual(cpu.regs, before)
                    self.assertEqual(cpu.flags, flags)
                finally:
                    if cpu.native_runner is not None:
                        cpu.native_runner.close()

    def test_decoded_jit_does_not_reenter_vex_decoder(self):
        for form, width in itertools.product(FORMS, (32, 64)):
            cpu = cpu_for(encoding(form, width, 9, 10, 11)+b"\xf4")
            cpu.regs.update(r9=0xcafef00d, r10=0xff1f, r11=0xabcdef0123456789)
            before, flags = dict(cpu.regs), dict(cpu.flags)
            select(cpu, "jit")
            def forbidden(*args):
                self.fail("BMI operands were not decoded into the block")
            cpu._step_vex = forbidden
            self.assertEqual(cpu.run(10), 2)
            want, wantflags = expected(before, flags, form, width, 9, 10, before["r11"])
            self.assertEqual(cpu.regs, want)
            self.assertEqual(cpu.flags, wantflags)
            self.assertEqual(cpu.jit_runner.fallbacks, 0)

    @unittest.skipUnless(sys.platform.startswith("linux") and
                         platform.machine().lower() in ("x86_64", "amd64") and
                         shutil.which("gcc"), "GNU x86-64 BMI oracle unavailable")
    def test_real_bmi_defined_flags_and_registers(self):
        for feature in ("bmi", "bmi2"):
            asm = [".text", ".globl products", "products:"]
            data, want = bytearray(), bytearray()
            for form, width in itertools.product(FORMS, (32, 64)):
                if (form[2] == "bzhi") != (feature == "bmi2"):
                    continue
                for a, b, _ in cases(width):
                    at = len(data)
                    data += struct.pack("<QQ", a, b)
                    result, flags = reference(form[2], width, a, b)
                    mask = 0x841 if form[2] == "bextr" else 0x8c1
                    bits = (int(flags["cf"]) | int(flags["zf"]) << 6 |
                            int(flags.get("sf", False)) << 7 | int(flags["of"]) << 11)
                    out = len(want)
                    want += struct.pack("<QQ", result, bits)
                    insn = encoding(form, width, 9, 10, 11)
                    asm.extend((f"mov {at}(%rdi), %r11", f"mov {at+8}(%rdi), %r10",
                                "cmp %r11, %r10", ".byte "+",".join(str(v) for v in insn),
                                "pushfq", "pop %rax", f"and ${mask}, %eax",
                                f"mov %r9, {out}(%rsi)", f"mov %rax, {out+8}(%rsi)"))
            asm.extend(("ret", '.section .note.GNU-stack,"",@progbits'))
            test_ssse3_horizontal.HorizontalArithmeticTests.host_oracle(
                self, asm, data, want, feature)
