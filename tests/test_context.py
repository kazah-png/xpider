import unittest

from xpider_emu.context import (CONTEXT_FULL, CONTEXT_SIZE, CONTEXT_XMM_OFFSET,
                                EXCEPTION_RECORD_SIZE, context_offset,
                                eflags_from_cpu, read_context,
                                read_exception_record, restore_context,
                                write_context, write_exception_record)
from xpider_emu.cpu import CPU
from xpider_emu.memory import Memory


BASE = 0x1000


def make_cpu():
    memory = Memory()
    memory.map(BASE, 0x1000, "rw")
    cpu = CPU(memory, rip=0x1040)
    cpu.regs.update(rax=0x1111, rcx=0x2222, rdx=0x3333, rbx=0x4444,
                    rsp=0x1800, rbp=0x1500, rsi=0x1600, rdi=0x1700,
                    r8=0x8888, r9=0x9999, r10=0xAAAA, r11=0xBBBB,
                    r12=0xCCCC, r13=0xDDDD, r14=0xEEEE, r15=0xFFFF)
    cpu.flags.update(cf=True, pf=False, zf=True, sf=False, of=True)
    cpu.xmm["xmm0"] = 0x112233445566778899AABBCCDDEEFF00
    cpu.xmm["xmm15"] = 0xFF
    return cpu


class ContextTests(unittest.TestCase):
    def test_documented_field_offsets(self):
        self.assertEqual(context_offset("rax"), 0x78)
        self.assertEqual(context_offset("rsp"), 0x98)
        self.assertEqual(context_offset("r15"), 0xF0)
        self.assertEqual(context_offset("rip"), 0xF8)
        self.assertEqual(CONTEXT_XMM_OFFSET, 0x1A0)
        self.assertEqual(CONTEXT_SIZE, 0x4C0)
        self.assertEqual(EXCEPTION_RECORD_SIZE, 0x98)

    def test_capture_reports_registers_flags_and_vectors(self):
        cpu = make_cpu()
        write_context(cpu.memory, BASE, cpu)
        values = read_context(cpu.memory, BASE)
        self.assertEqual(values["context_flags"], CONTEXT_FULL)
        self.assertEqual(values["rip"], 0x1040)
        for name in ("rax", "rsp", "rbp", "r15", "r8"):
            self.assertEqual(values[name], cpu.regs[name], name)
        # CF, ZF and OF are set; the reserved bit and IF are always on.
        self.assertEqual(values["eflags"], 0x1 | 0x2 | 0x40 | 0x200 | 0x800)
        self.assertEqual(values["xmm"][0], cpu.xmm["xmm0"])
        self.assertEqual(values["xmm"][15], 0xFF)
        self.assertEqual(values["mxcsr"], 0x1F80)

    def test_restore_applies_a_modified_context(self):
        cpu = make_cpu()
        write_context(cpu.memory, BASE, cpu)
        # A handler rewrites RIP, RAX and the flags before resuming.
        cpu.memory.write(BASE + context_offset("rip"), (0x2000).to_bytes(8, "little"))
        cpu.memory.write(BASE + context_offset("rax"), (0x4242).to_bytes(8, "little"))
        cpu.memory.write(BASE + 0x44, (0x202).to_bytes(4, "little"))
        restore_context(cpu.memory, BASE, cpu)
        self.assertEqual(cpu.rip, 0x2000)
        self.assertEqual(cpu.regs["rax"], 0x4242)
        self.assertFalse(cpu.flags["cf"])
        self.assertFalse(cpu.flags["zf"])

    def test_exception_record_round_trips(self):
        cpu = make_cpu()
        write_exception_record(cpu.memory, BASE, 0xC000001D, 0x1040,
                               (0x10, 0x20, 0x30))
        record = read_exception_record(cpu.memory, BASE)
        self.assertEqual(record["code"], 0xC000001D)
        self.assertEqual(record["address"], 0x1040)
        self.assertEqual(record["parameters"], (0x10, 0x20, 0x30))
        with self.assertRaises(ValueError):
            write_exception_record(cpu.memory, BASE, 1, 2, tuple(range(16)))

    def test_eflags_helpers(self):
        cpu = make_cpu()
        self.assertEqual(eflags_from_cpu(cpu) & 0x1, 1)
        cpu.flags.update(cf=False, zf=False, of=False)
        self.assertEqual(eflags_from_cpu(cpu), 0x202)


if __name__ == "__main__":
    unittest.main()
