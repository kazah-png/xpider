import struct
import unittest

from xpider_emu.cpu import (BreakpointTrap, CPU, CPUError, CPUFaulted, DivideError,
                           InvalidOpcodeTrap, SoftwareInterruptTrap,
                           StepLimitExceeded, UnsupportedInstruction)
from xpider_emu.memory import Memory, MemoryFault, MemoryLimitError


def cpu_for(code: bytes) -> CPU:
    memory = Memory()
    memory.map(0x1000, len(code), "rx", code)
    memory.map(0x2000, 0x100, "rw")
    cpu = CPU(memory, rip=0x1000)
    cpu.regs["rsp"] = 0x2100
    return cpu


class MemoryTests(unittest.TestCase):
    def test_permissions_and_bounds(self):
        memory = Memory()
        memory.map(0x1000, 4, "rx", b"abc")
        self.assertEqual(memory.read(0x1000, 4), b"abc\0")
        self.assertEqual(memory.read(0x1000, 1, execute=True), b"a")
        with self.assertRaises(MemoryFault):
            memory.write(0x1000, b"x")
        with self.assertRaises(MemoryFault):
            memory.read(0x1003, 2)
        with self.assertRaises(ValueError):
            memory.map(0x1003, 4)


    def test_mapping_quotas_are_atomic_and_reclaimed_on_unmap(self):
        memory = Memory(max_region_size=8, max_total_size=12)
        token = memory.map(0x1000, 8, "rw", b"original")
        self.assertEqual(memory.mapped_size, 8)
        for address, size, pattern in ((0x2000, 9, "per-region"),
                                       (0x2000, 5, "total")):
            with self.subTest(address=address, size=size), self.assertRaisesRegex(
                    MemoryLimitError, pattern):
                memory.map(address, size)
            self.assertEqual(memory.mapped_ranges(), ((0x1000, 0x1008),))
            self.assertEqual(memory.mapped_size, 8)
            self.assertEqual(memory.read(0x1000, 8), b"original")

        memory.unmap(0x1000, 8, token=token)
        self.assertEqual(memory.mapped_size, 0)
        memory.map(0x2000, 8, "rw")
        self.assertEqual(memory.mapped_size, 8)

    def test_mapping_rejects_invalid_quotas_and_boolean_ranges(self):
        for kwargs in (
            {"max_region_size": 0},
            {"max_total_size": 0},
            {"max_region_size": True},
            {"max_total_size": True},
            {"max_region_size": 4, "max_total_size": 3},
            {"max_region_size": 1.5},
            {"max_total_size": "12"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Memory(**kwargs)

        memory = Memory(max_region_size=8, max_total_size=12)
        for address, size in ((True, 1), (0x1000, True), (0x1000, 1.5)):
            with self.subTest(address=address, size=size), self.assertRaises(ValueError):
                memory.map(address, size)
        self.assertEqual(memory.mapped_ranges(), ())
        self.assertEqual(memory.mapped_size, 0)

        memory.map(0, 8, "rw")
        with self.assertRaises(MemoryFault):
            memory.read(True, 1)

    def test_execute_requires_permission(self):
        memory = Memory()
        memory.map(0x1000, 1, "rw", b"\xf4")
        with self.assertRaises(MemoryFault):
            CPU(memory, 0x1000).step()


class CPUTests(unittest.TestCase):
    def test_loop_registers_and_halt(self):
        # mov ecx,3; xor eax,eax; add eax,ecx; sub ecx,1; jnz add; hlt
        cpu = cpu_for(bytes.fromhex("b9 03 00 00 00 31 c0 01 c8 83 e9 01 75 f9 f4"))
        self.assertEqual(cpu.run(), 12)
        self.assertEqual(cpu.regs["rax"], 6)
        self.assertEqual(cpu.regs["rcx"], 0)
        self.assertTrue(cpu.flags["zf"])
        self.assertTrue(cpu.halted)

    def test_conditional_branch_truth_tables(self):
        # Test every tracked flag combination in both x64 Jcc encodings.
        # These expressions are the x86 condition definitions, independent
        # of whether any particular flags can occur together in arithmetic.
        for bits in range(32):
            cf, zf, sf, of, pf = (bool(bits & (1 << bit)) for bit in range(5))
            expected = {
                0x0: of, 0x1: not of, 0x2: cf, 0x3: not cf,
                0x4: zf, 0x5: not zf, 0x6: cf or zf,
                0x7: not (cf or zf), 0x8: sf, 0x9: not sf,
                0xa: pf, 0xb: not pf,
                0xc: sf != of, 0xd: sf == of,
                0xe: zf or sf != of, 0xf: not zf and sf == of,
            }
            for condition, taken in expected.items():
                for near in (False, True):
                    with self.subTest(flags=bits, condition=condition, near=near):
                        code = (bytes([0x0f, 0x80 | condition, 2, 0, 0, 0])
                                if near else bytes([0x70 | condition, 2]))
                        cpu = cpu_for(code)
                        cpu.flags.update(cf=cf, zf=zf, sf=sf, of=of, pf=pf)
                        original_flags = cpu.flags.copy()
                        cpu.step()
                        self.assertEqual(cpu.rip, 0x1000 + len(code) + (2 if taken else 0))
                        self.assertEqual(cpu.flags, original_flags)

    def test_conditional_near_backwards_loop(self):
        # sub ecx,1; jne back to sub; hlt
        cpu = cpu_for(bytes.fromhex("83 e9 01 0f 85 f7 ff ff ff f4"))
        cpu.regs["rcx"] = 3
        self.assertEqual(cpu.run(), 7)
        self.assertEqual(cpu.regs["rcx"], 0)

    def test_parity_flag_all_low_bytes_and_upper_bits(self):
        # TEST eax,eax updates PF from the low byte only, regardless of
        # the bits in the rest of the result.
        for low in range(256):
            for upper in (0, 0x80000100):
                with self.subTest(low=low, upper=upper):
                    cpu = cpu_for(bytes.fromhex("85 c0"))
                    cpu.regs["rax"] = upper | low
                    cpu.step()
                    self.assertEqual(cpu.flags["pf"], bin(low).count("1") % 2 == 0)

    def test_parity_flag_follows_arithmetic_and_branches(self):
        # mov eax, 3; sub eax, 2; jnp over mov eax,42; hlt
        cpu = cpu_for(bytes.fromhex("b8 03 00 00 00 83 e8 02 7b 05 b8 2a 00 00 00 f4"))
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertFalse(cpu.flags["pf"])
        # mov eax,1; add eax,2; jp over mov eax,42; hlt
        cpu = cpu_for(bytes.fromhex("b8 01 00 00 00 83 c0 02 7a 05 b8 2a 00 00 00 f4"))
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 3)
        self.assertTrue(cpu.flags["pf"])

    def test_64bit_registers_and_32bit_zero_extension(self):
        # mov r8, -1; mov eax, 0xffffffff; mov rax, r8; mov eax, 1
        cpu = cpu_for(bytes.fromhex("49 b8 ff ff ff ff ff ff ff ff b8 ff ff ff ff 4c 89 c0 b8 01 00 00 00 f4"))
        cpu.run()
        self.assertEqual(cpu.regs["r8"], (1 << 64) - 1)
        self.assertEqual(cpu.regs["rax"], 1)

    def test_rex_b_90_exchanges_registers(self):
        cpu = cpu_for(bytes.fromhex("41 90 f4"))
        cpu.regs["rax"] = 0x100000001
        cpu.regs["r8"] = 0x200000002
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 2)
        self.assertEqual(cpu.regs["r8"], 1)

    def test_subtract_signed_immediate_and_overflow(self):
        # mov eax,0x7fffffff; add eax,1
        cpu = cpu_for(bytes.fromhex("b8 ff ff ff 7f 83 c0 01 f4"))
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x80000000)
        self.assertTrue(cpu.flags["of"])
        self.assertTrue(cpu.flags["sf"])
        self.assertFalse(cpu.flags["cf"])

        cpu = cpu_for(bytes.fromhex("48 b8 00 00 00 00 00 00 00 00 48 83 e8 ff f4"))
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertTrue(cpu.flags["cf"])

    def test_logical_operations_and_test_set_tracked_flags(self):
        # AND and OR use both operand directions and 32-bit zero extension.
        cases = (
            ("21 c8", 0xf0, 0x3c, 0x30),
            ("09 c8", 0x80, 0x03, 0x83),
            ("23 c1", 0xf0, 0x3c, 0x30),
            ("0b c1", 0x80, 0x03, 0x83),
        )
        for code, a, b, expected in cases:
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code + " f4"))
                cpu.regs.update(rax=(1 << 32) | a, rcx=b)
                cpu.flags.update(cf=True, of=True)
                cpu.run()
                self.assertEqual(cpu.regs["rax"], expected)
                self.assertFalse(cpu.flags["cf"])
                self.assertFalse(cpu.flags["of"])
                self.assertFalse(cpu.flags["zf"])
                self.assertFalse(cpu.flags["sf"])

        # TEST reads a read-only memory operand and never modifies it or RAX.
        cpu = cpu_for(bytes.fromhex("48 85 03 f4"))
        cpu.memory.map(0x3000, 8, "r", (0x80).to_bytes(8, "little"))
        cpu.regs.update(rax=0x100, rbx=0x3000)
        cpu.flags.update(cf=True, of=True)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x100)
        self.assertEqual(cpu.memory.read(0x3000, 8), (0x80).to_bytes(8, "little"))
        self.assertEqual(cpu.flags, {"cf": False, "of": False, "zf": True, "sf": False, "pf": True})

    def test_shift_one_bit_results_and_defined_flags(self):
        cases = (
            # opcode, initial RAX, result, carry, overflow, zero, sign, parity
            ("d1 e0", 0x80000000, 0, True, True, True, False, True),
            ("d1 e8", 0x80000001, 0x40000000, True, True, False, False, True),
            ("48 d1 f8", 0x8000000000000001, 0xc000000000000000,
             True, False, False, True, True),
        )
        for code, initial, result, carry, overflow, zero, sign, parity in cases:
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code))
                cpu.regs["rax"] = initial
                cpu.flags.update(cf=False, of=True, zf=False, sf=False, pf=False)
                cpu.step()
                self.assertEqual(cpu.regs["rax"], result)
                self.assertEqual(cpu.flags, {"cf": carry, "of": overflow,
                                             "zf": zero, "sf": sign, "pf": parity})

    def test_shift_count_masks_and_zero_count_preserves_flags(self):
        # Masked zero still zero-extends a 32-bit register in long mode.
        for code, count_reg in (("c1 e0 20", 0), ("d3 e0", 32)):
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code))
                cpu.regs.update(rax=0x123400000012, rcx=count_reg)
                cpu.flags.update(cf=True, pf=False, zf=True, sf=True, of=True)
                flags = cpu.flags.copy()
                cpu.step()
                self.assertEqual(cpu.regs["rax"], 0x12)
                self.assertEqual(cpu.flags, flags)
        # Count is read from the original CL even when ECX is the destination.
        cpu = cpu_for(bytes.fromhex("d3 e1"))
        cpu.regs["rcx"] = 0x21
        cpu.step()
        self.assertEqual(cpu.regs["rcx"], 0x42)
        # REX.W permits a 63-bit shift and masks bit 6 of the count.
        cpu = cpu_for(bytes.fromhex("48 c1 e8 7f"))
        cpu.regs["rax"] = 0xffffffffffffffff
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertTrue(cpu.flags["cf"])

    def test_shift_memory_address_permissions_and_undefined_overflow(self):
        # shl dword [rip+0x1009],4; count follows the displacement.
        cpu = cpu_for(bytes.fromhex("c1 25 09 10 00 00 04 f4"))
        cpu.memory.write(0x2010, (0x10000001).to_bytes(4, "little"))
        cpu.flags["of"] = True
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2010, 4), (0x10).to_bytes(4, "little"))
        self.assertTrue(cpu.flags["cf"])
        # OF is undefined for count > 1; the emulator preserves its old value.
        self.assertTrue(cpu.flags["of"])
        # A memory destination needs write permission even for a zero count.
        for code in ("c1 23 00", "d1 23"):
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code))
                cpu.regs["rbx"] = 0x1000
                cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
                flags = cpu.flags.copy()
                with self.assertRaises(MemoryFault):
                    cpu.step()
                self.assertEqual(cpu.flags, flags)
        cpu = cpu_for(bytes.fromhex("d1 f0"))  # /6 is not implemented.
        with self.assertRaises(UnsupportedInstruction):
            cpu.step()

    def test_immediate_logical_ops_sign_extend(self):
        for code, original, expected in (
            ("48 83 c8 80", 1, 0xffffffffffffff81),
            ("48 83 e0 f0", 0xff, 0xf0),
            ("48 83 f0 ff", 0, 0xffffffffffffffff),
            ("48 81 c8 00 00 00 80", 1, 0xffffffff80000001),
        ):
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code + " f4"))
                cpu.regs["rax"] = original
                cpu.flags.update(cf=True, of=True)
                cpu.run()
                self.assertEqual(cpu.regs["rax"], expected)
                self.assertEqual(cpu.flags["sf"], bool(expected & (1 << 63)))
                self.assertFalse(cpu.flags["cf"])
                self.assertFalse(cpu.flags["of"])

    def test_reverse_sub_and_cmp_use_correct_operand_order(self):
        cpu = cpu_for(bytes.fromhex("2b 03 3b 03 f4"))
        cpu.regs.update(rax=10, rbx=0x2000)
        cpu.memory.write(0x2000, (3).to_bytes(4, "little"))
        cpu.step()  # sub eax,[rbx]
        self.assertEqual(cpu.regs["rax"], 7)
        cpu.step()  # cmp eax,[rbx]
        self.assertEqual(cpu.regs["rax"], 7)
        self.assertFalse(cpu.flags["cf"])
        self.assertFalse(cpu.flags["zf"])

    def test_immediate_memory_op_uses_instruction_end_and_write_permissions(self):
        # and dword [rip+0x1006],0xf0; hlt
        cpu = cpu_for(bytes.fromhex("81 25 06 10 00 00 f0 00 00 00 f4"))
        cpu.memory.write(0x2010, (0xff).to_bytes(4, "little"))
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2010, 4), (0xf0).to_bytes(4, "little"))
        cpu = cpu_for(bytes.fromhex("83 23 01"))
        cpu.regs["rbx"] = 0x1000
        cpu.flags.update(cf=True, zf=True, of=True)
        old_flags = cpu.flags.copy()
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.flags, old_flags)

    def test_call_return_and_stack(self):
        # call function; hlt; function: mov eax,42; ret
        cpu = cpu_for(bytes.fromhex("e8 01 00 00 00 f4 b8 2a 00 00 00 c3"))
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 42)
        self.assertEqual(cpu.regs["rsp"], 0x2100)

    def test_indirect_call_register_and_return(self):
        # call r8; hlt; function: mov eax,42; ret
        cpu = cpu_for(bytes.fromhex("41 ff d0 f4 b8 2a 00 00 00 c3"))
        cpu.regs["r8"] = 0x1004
        cpu.step()
        self.assertEqual(cpu.rip, 0x1004)
        self.assertEqual(cpu.regs["rsp"], 0x20f8)
        self.assertEqual(int.from_bytes(cpu.memory.read(0x20f8, 8), "little"), 0x1003)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 42)
        self.assertEqual(cpu.regs["rsp"], 0x2100)

    def test_indirect_call_rip_relative_and_jump_through_stack(self):
        # call qword [rip+0x100a]; hlt; mov eax,42; ret
        cpu = cpu_for(bytes.fromhex("ff 15 0a 10 00 00 f4 b8 2a 00 00 00 c3"))
        cpu.memory.write(0x2010, (0x1007).to_bytes(8, "little"))
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 42)
        self.assertEqual(cpu.regs["rsp"], 0x2100)
        # The target is read before CALL changes RSP.
        cpu = cpu_for(bytes.fromhex("ff 14 24 f4 c3"))
        cpu.regs["rsp"] = 0x20f0
        cpu.memory.write(0x20f0, (0x1004).to_bytes(8, "little"))
        cpu.run()
        self.assertEqual(cpu.regs["rsp"], 0x20f0)
        # jmp qword [rsp] leaves the stack unchanged.
        cpu = cpu_for(bytes.fromhex("ff 24 24 f4"))
        cpu.regs["rsp"] = 0x20f0
        cpu.memory.write(0x20f0, (0x1003).to_bytes(8, "little"))
        cpu.run()
        self.assertEqual(cpu.regs["rsp"], 0x20f0)

    def test_indirect_call_fault_and_unsupported_group(self):
        cpu = cpu_for(bytes.fromhex("ff 10"))
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.regs["rsp"], 0x2100)
        cpu = cpu_for(bytes.fromhex("ff d8"))  # Far indirect CALL is not implemented.
        with self.assertRaises(UnsupportedInstruction):
            cpu.step()

    def test_inc_dec_registers_preserve_carry_and_update_flags(self):
        # inc eax wraps at 32 bits and zero-extends into RAX.
        cpu = cpu_for(bytes.fromhex("ff c0"))
        cpu.regs["rax"] = 0x12345678ffffffff
        cpu.flags.update(cf=True, pf=False, zf=False, sf=True, of=True)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0)
        self.assertEqual(cpu.flags, {"cf": True, "pf": True, "zf": True,
                                     "sf": False, "of": False})
        # dec r8 overflows from the most negative signed 64-bit value.
        cpu = cpu_for(bytes.fromhex("49 ff c8"))
        cpu.regs["r8"] = 0x8000000000000000
        cpu.flags.update(cf=False, of=False)
        cpu.step()
        self.assertEqual(cpu.regs["r8"], 0x7fffffffffffffff)
        self.assertEqual(cpu.flags, {"cf": False, "pf": True, "zf": False,
                                     "sf": False, "of": True})

    def test_inc_dec_memory_requires_write_without_mutating_flags_on_fault(self):
        # inc dword [rbx], followed by dec dword [rbx].
        cpu = cpu_for(bytes.fromhex("ff 03 ff 0b"))
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2000, (0x7fffffff).to_bytes(4, "little"))
        cpu.flags["cf"] = True
        cpu.step()
        self.assertEqual(cpu.memory.read(0x2000, 4), (0x80000000).to_bytes(4, "little"))
        self.assertTrue(cpu.flags["cf"])
        self.assertTrue(cpu.flags["of"])
        cpu.step()
        self.assertEqual(cpu.memory.read(0x2000, 4), (0x7fffffff).to_bytes(4, "little"))
        self.assertTrue(cpu.flags["cf"])
        self.assertTrue(cpu.flags["of"])
        # Readable, non-writable guest memory faults before flags change.
        cpu = cpu_for(bytes.fromhex("ff 03"))
        cpu.regs["rbx"] = 0x1000
        cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
        before = cpu.flags.copy()
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.flags, before)

    def test_step_limit_and_unsupported_instruction(self):
        cpu = cpu_for(bytes.fromhex("eb fe"))
        with self.assertRaises(StepLimitExceeded):
            cpu.run(5)
        cpu = cpu_for(bytes.fromhex("0f ff"))
        with self.assertRaises(UnsupportedInstruction):
            cpu.run()


    def test_instruction_faults_are_terminal_without_rollback(self):
        cpu = cpu_for(bytes.fromhex("0f ff"))
        with self.assertRaises(UnsupportedInstruction) as raised:
            cpu.step()
        original = raised.exception
        self.assertTrue(cpu.faulted)
        self.assertIs(cpu.fault, original)
        snapshot = (cpu.rip, cpu.regs.copy(), cpu.flags.copy())
        with self.assertRaises(CPUFaulted) as blocked:
            cpu.step()
        self.assertIs(blocked.exception.__cause__, original)
        self.assertEqual((cpu.rip, cpu.regs, cpu.flags), snapshot)
        with self.assertRaises(CPUFaulted):
            cpu.run()
        self.assertEqual((cpu.rip, cpu.regs, cpu.flags), snapshot)

        memory_fault = cpu_for(bytes.fromhex("48 8b 03"))
        memory_fault.regs.update(rax=0x12345678, rbx=0x1000)
        with self.assertRaises(MemoryFault) as raised:
            memory_fault.step()
        original = raised.exception
        snapshot = (memory_fault.rip, memory_fault.regs.copy(),
                    memory_fault.flags.copy(), memory_fault.memory.read(0x1000, 3))
        with self.assertRaises(CPUFaulted) as blocked:
            memory_fault.step()
        self.assertIs(blocked.exception.__cause__, original)
        self.assertEqual((memory_fault.rip, memory_fault.regs, memory_fault.flags,
                          memory_fault.memory.read(0x1000, 3)), snapshot)

        halted = cpu_for(b"\xf4")
        halted.step()
        self.assertFalse(halted.faulted)
        self.assertIsNone(halted.fault)
        with self.assertRaises(CPUError):
            halted.step()

    def test_multibyte_nop_decodes_address_without_accessing_it(self):
        for code in (
            # nop dword [rax+0x11223344], an unmapped target
            "0f 1f 80 44 33 22 11",
            # Operand-size override, REX, extended SIB, and displacement.
            "66 4b 0f 1f 84 cc 44 33 22 11",
            # Register-direct form and REX.R must not alter opcode /0.
            "44 0f 1f c0",
        ):
            with self.subTest(code=code):
                raw = bytes.fromhex(code)
                cpu = cpu_for(raw)
                cpu.regs.update(rax=0xdeadbeef, r9=2, r12=0x90000000)
                cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
                registers, flags = cpu.regs.copy(), cpu.flags.copy()
                cpu.step()
                self.assertEqual(cpu.rip, 0x1000 + len(raw))
                self.assertEqual(cpu.regs, registers)
                self.assertEqual(cpu.flags, flags)

    def test_multibyte_nop_rejects_other_opcode_extensions(self):
        for code in ("0f 1f c8", "66 0f 1f c8", "f3 0f 1f 00"):
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code))
                with self.assertRaises(UnsupportedInstruction):
                    cpu.step()

    def test_memory_operands_with_base_displacement_and_sib(self):
        # mov [rbx+rcx*4-8],rax; add qword [rbx+rcx*4-8],1;
        # mov rdx,[rbx+rcx*4-8]
        cpu = cpu_for(bytes.fromhex("48 89 44 8b f8 48 83 44 8b f8 01 48 8b 54 8b f8 f4"))
        cpu.regs.update(rax=41, rbx=0x2020, rcx=3)
        cpu.run()
        self.assertEqual(cpu.regs["rdx"], 42)
        self.assertEqual(cpu.memory.read(0x2024, 8), (42).to_bytes(8, "little"))

    def test_rip_relative_address_uses_end_of_instruction(self):
        # add dword [rip+disp32],1: immediate follows displacement.
        cpu = cpu_for(bytes.fromhex("83 05 09 10 00 00 01 f4"))
        cpu.memory.write(0x2010, (41).to_bytes(4, "little"))
        cpu.run()
        self.assertEqual(int.from_bytes(cpu.memory.read(0x2010, 4), "little"), 42)

    def test_extended_sib_registers_and_absolute_displacement(self):
        # mov eax,[r12+r9*2]; mov ecx,[absolute 0x2010]
        cpu = cpu_for(bytes.fromhex("43 8b 04 4c 8b 0c 25 10 20 00 00 f4"))
        cpu.regs.update(r12=0x2000, r9=8)
        cpu.memory.write(0x2010, (0x12345678).to_bytes(4, "little"))
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x12345678)
        self.assertEqual(cpu.regs["rcx"], 0x12345678)

    def test_lea_computes_addresses_without_accessing_memory(self):
        # lea r8,[r12+r9*4-8]; lea edx,[rip+0x10]. Neither target is mapped.
        cpu = cpu_for(bytes.fromhex("4f 8d 44 8c f8 8d 15 10 00 00 00 f4"))
        cpu.regs.update(r12=0x100000000, r9=3, rdx=0xffffffffffffffff)
        original_flags = cpu.flags.copy()
        cpu.run()
        self.assertEqual(cpu.regs["r8"], 0x100000004)
        self.assertEqual(cpu.regs["rdx"], 0x101b)
        self.assertEqual(cpu.flags, original_flags)

    def test_lea_rejects_register_source(self):
        cpu = cpu_for(bytes.fromhex("48 8d c0"))
        cpu.regs["rax"] = 123
        with self.assertRaises(UnsupportedInstruction):
            cpu.step()
        self.assertEqual(cpu.regs["rax"], 123)

    def test_movzx_selects_high_and_rex_byte_registers(self):
        cases = (
            # Without REX, register number 4 means AH, not SPL.
            ("0f b6 c4", {"rax": 0xff80, "rsp": 0x55}, "rax", 0xff),
            # Any REX prefix switches that encoding to SPL.
            ("40 0f b6 c4", {"rax": 0xff80, "rsp": 0xab}, "rax", 0xab),
            ("44 0f b6 c4", {"r8": 0xffffffffffffffff, "rsp": 0x9a}, "r8", 0x9a),
            ("41 0f b6 c4", {"rax": 0, "r12": 0x1234}, "rax", 0x34),
        )
        for code, registers, dest, expected in cases:
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code))
                cpu.regs.update(registers)
                cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
                flags = cpu.flags.copy()
                cpu.step()
                self.assertEqual(cpu.regs[dest], expected)
                self.assertEqual(cpu.flags, flags)

    def test_mov_byte_registers_preserve_unwritten_bits(self):
        cases = (
            # AH -> AL and AL -> AH preserve every other bit of RAX.
            ("88 e0", {"rax": 0x1122334455667788}, "rax", 0x1122334455667777),
            ("8a e0", {"rax": 0x1122334455667788}, "rax", 0x1122334455668888),
            # Any REX prefix selects SPL, not AH.
            ("40 88 e0", {"rax": 0x1122334455667788, "rsp": 0xaabb},
             "rax", 0x11223344556677bb),
            ("40 8a e0", {"rax": 0x1122334455667788, "rsp": 0xaabb}, "rsp", 0xaa88),
            # REX.R and REX.B select R9B and R8B.
            ("45 88 c8", {"r8": 0x123456789abcdef0, "r9": 0x55},
             "r8", 0x123456789abcde55),
            ("45 8a c8", {"r8": 0x77, "r9": 0x123456789abcdef0},
             "r9", 0x123456789abcde77),
        )
        for code, initial, dest, expected in cases:
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code))
                cpu.regs.update(initial)
                cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
                flags = cpu.flags.copy()
                cpu.step()
                self.assertEqual(cpu.regs[dest], expected)
                self.assertEqual(cpu.flags, flags)

    def test_mov_byte_immediate_short_forms(self):
        # B0-B7 are the short MOV r8, imm8 encodings. Encodings 4..7 select
        # AH..BH without REX and SPL..DIL with any REX prefix.
        for code, registers, dest, expected in (
            ("b0 12", {"rax": 0x1122334455667788}, "rax", 0x1122334455667712),
            ("b4 12", {"rax": 0x1122334455667788}, "rax", 0x1122334455661288),
            ("40 b4 12", {"rsp": 0x1122334455667788}, "rsp", 0x1122334455667712),
            ("41 b0 12", {"r8": 0x1122334455667788}, "r8", 0x1122334455667712),
            ("41 b4 12", {"r12": 0x1122334455667788}, "r12", 0x1122334455667712),
        ):
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code))
                cpu.regs.update(registers)
                cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
                original_flags = cpu.flags.copy()
                cpu.step()
                self.assertEqual(cpu.regs[dest], expected)
                self.assertEqual(cpu.flags, original_flags)

    def test_mov_byte_immediate_register_encodings(self):
        for code, initial, dest, expected in (
            ("c6 c4 ab", {"rax": 0x1234567890abcdef}, "rax", 0x1234567890ababef),
            ("40 c6 c4 34", {"rsp": 0x1234567890abcdef}, "rsp", 0x1234567890abcd34),
            ("41 c6 c0 12", {"r8": 0xabcdef00}, "r8", 0xabcdef12),
            # REX.R must not change the /0 opcode extension.
            ("44 c6 c0 56", {"rax": 0x1234}, "rax", 0x1256),
        ):
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code))
                cpu.regs.update(initial)
                cpu.step()
                self.assertEqual(cpu.regs[dest], expected)

    def test_mov_byte_memory_addressing_and_permissions(self):
        # mov byte [rip+0x1009],0x7a; mov ah,[rbx]; mov [rbx+1],ah
        code = "c6 05 09 10 00 00 7a 8a 23 88 63 01 f4"
        cpu = cpu_for(bytes.fromhex(code))
        cpu.regs.update(rax=0x1234567890abcdef, rbx=0x2020)
        cpu.memory.write(0x2020, b"\xc1")
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2010, 1), b"\x7a")
        self.assertEqual(cpu.regs["rax"], 0x1234567890abc1ef)
        self.assertEqual(cpu.memory.read(0x2021, 1), b"\xc1")
        # Extended source and base registers with a SIB byte.
        cpu = cpu_for(bytes.fromhex("4d 88 0c 24 4d 8a 04 24 f4"))
        cpu.regs.update(r12=0x2020, r9=0x77, r8=0x1122334455667788)
        cpu.run()
        self.assertEqual(cpu.regs["r8"], 0x1122334455667777)
        # Memory faults leave register values and flags unchanged.
        for code, address in (("88 03", 0x1000), ("8a 03", 0x3000), ("c6 03 12", 0x1000)):
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code))
                cpu.regs.update(rbx=address, rax=0xabcdef)
                registers, flags = cpu.regs.copy(), cpu.flags.copy()
                with self.assertRaises(MemoryFault):
                    cpu.step()
                self.assertEqual(cpu.regs, registers)
                self.assertEqual(cpu.flags, flags)
        cpu = cpu_for(bytes.fromhex("c6 c8 12"))
        with self.assertRaises(UnsupportedInstruction):
            cpu.step()

    def test_movsx_and_movzx_source_widths_and_sign_extension(self):
        cases = (
            # movsx ecx,ah: sign-extend to 32 bits, then zero-extend RCX.
            ("0f be cc", {"rax": 0x8000, "rcx": 0xffffffffffffffff}, "rcx", 0xffffff80),
            # REX.W changes the result to a full 64-bit sign extension.
            ("48 0f bf c1", {"rcx": 0xff80}, "rax", 0xffffffffffffff80),
            ("4d 63 ca", {"r10": 0x80000000}, "r9", 0xffffffff80000000),
            ("48 0f b7 c1", {"rcx": 0xffff8001}, "rax", 0x8001),
        )
        for code, registers, dest, expected in cases:
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code))
                cpu.regs.update(registers)
                flags = cpu.flags.copy()
                cpu.step()
                self.assertEqual(cpu.regs[dest], expected)
                self.assertEqual(cpu.flags, flags)

    def test_mov_extend_memory_rip_relative_and_faults(self):
        # movzx eax,word [rip+0x1009]; movsx rdx,byte [rbx]; hlt
        cpu = cpu_for(bytes.fromhex("0f b7 05 09 10 00 00 48 0f be 13 f4"))
        cpu.regs["rbx"] = 0x2020
        cpu.memory.write(0x2010, b"\x34\x82")
        cpu.memory.write(0x2020, b"\x80")
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x8234)
        self.assertEqual(cpu.regs["rdx"], 0xffffffffffffff80)
        cpu = cpu_for(bytes.fromhex("0f b7 03"))
        cpu.regs.update(rax=123, rbx=0x20ff)
        original_flags = cpu.flags.copy()
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.regs["rax"], 123)
        self.assertEqual(cpu.flags, original_flags)
        cpu = cpu_for(bytes.fromhex("63 c0"))
        with self.assertRaises(UnsupportedInstruction):
            cpu.step()

    def test_mov_immediate_sign_extends_and_uses_instruction_end(self):
        # mov qword [rip+0x1005],-1; mov r8,-2147483648; mov eax,0xffffffff
        cpu = cpu_for(bytes.fromhex(
            "48 c7 05 05 10 00 00 ff ff ff ff "
            "49 c7 c0 00 00 00 80 c7 c0 ff ff ff ff f4"))
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2010, 8), bytes.fromhex("ff ff ff ff ff ff ff ff"))
        self.assertEqual(cpu.regs["r8"], 0xffffffff80000000)
        self.assertEqual(cpu.regs["rax"], 0xffffffff)

    def test_mov_immediate_checks_destination_and_extension(self):
        cpu = cpu_for(bytes.fromhex("48 c7 03 01 00 00 00"))
        cpu.regs["rbx"] = 0x1000
        with self.assertRaises(MemoryFault):
            cpu.step()
        cpu = cpu_for(bytes.fromhex("c7 c8 01 00 00 00"))
        with self.assertRaises(UnsupportedInstruction):
            cpu.step()

    def test_memory_operand_enforces_permissions_and_bounds(self):
        cpu = cpu_for(bytes.fromhex("48 89 03 f4"))
        cpu.regs["rbx"] = 0x1000
        with self.assertRaises(MemoryFault):
            cpu.run()
        # Arithmetic on read-only data must not change flags if the write fails.
        cpu = cpu_for(bytes.fromhex("83 03 01 f4"))
        cpu.regs["rbx"] = 0x1000
        cpu.flags["zf"] = True
        original = cpu.flags.copy()
        with self.assertRaises(MemoryFault):
            cpu.run()
        self.assertEqual(cpu.flags, original)
        cpu = cpu_for(bytes.fromhex("48 8b 03 f4"))
        cpu.regs["rbx"] = 0x20fc
        with self.assertRaises(MemoryFault):
            cpu.run()

    def test_sse2_unaligned_load_store_and_extended_register_xor(self):
        # movdqu xmm8,[rbx+1]; pxor xmm8,xmm9; movdqu [rbx+17],xmm8
        code = "f3 44 0f 6f 43 01 66 45 0f ef c1 f3 44 0f 7f 43 11 f4"
        cpu = cpu_for(bytes.fromhex(code))
        cpu.regs["rbx"] = 0x2000
        source = bytes(range(16))
        mask = bytes([0xaa] * 16)
        cpu.memory.write(0x2001, source)
        cpu.xmm["xmm9"] = int.from_bytes(mask, "little")
        flags = cpu.flags.copy()
        cpu.run()
        expected = bytes(a ^ b for a, b in zip(source, mask))
        self.assertEqual(cpu.memory.read(0x2011, 16), expected)
        self.assertEqual(cpu.xmm["xmm8"], int.from_bytes(expected, "little"))
        self.assertEqual(cpu.xmm["xmm9"], int.from_bytes(mask, "little"))
        self.assertEqual(cpu.flags, flags)

    def test_sse2_aligned_movdqa_and_rip_relative_load(self):
        # movdqa xmm0,[rip+0x1008]; movdqa xmm1,xmm0;
        # movdqa [rbx],xmm1; hlt. RIP target is 0x2010.
        code = "66 0f 6f 05 08 10 00 00 66 0f 6f c8 66 0f 7f 0b f4"
        cpu = cpu_for(bytes.fromhex(code))
        cpu.regs["rbx"] = 0x2030
        value = bytes(range(16))
        cpu.memory.write(0x2010, value)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], int.from_bytes(value, "little"))
        self.assertEqual(cpu.xmm["xmm1"], int.from_bytes(value, "little"))
        self.assertEqual(cpu.memory.read(0x2030, 16), value)

    def test_sse2_extended_sib_and_aligned_memory_xor(self):
        # movdqu xmm8,[r12+r9*2]; pxor xmm8,[r12+r9*2]
        code = "f3 47 0f 6f 04 4c 66 47 0f ef 04 4c f4"
        cpu = cpu_for(bytes.fromhex(code))
        cpu.regs.update(r12=0x2000, r9=8)
        cpu.memory.write(0x2010, bytes(range(16)))
        cpu.step()
        self.assertEqual(cpu.xmm["xmm8"], int.from_bytes(bytes(range(16)), "little"))
        cpu.run()
        self.assertEqual(cpu.xmm["xmm8"], 0)

    def test_sse2_aligned_memory_and_permissions_are_enforced(self):
        # Only the explicitly aligned moves fault on an unaligned address.
        for code in ("66 0f 6f 03", "66 0f 7f 03"):
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code))
                cpu.regs["rbx"] = 0x2001
                cpu.xmm["xmm0"] = 42
                before = cpu.memory.read(0x2000, 32)
                with self.assertRaisesRegex(MemoryFault, "unaligned"):
                    cpu.step()
                self.assertEqual(cpu.xmm["xmm0"], 42)
                self.assertEqual(cpu.memory.read(0x2000, 32), before)

        # Arithmetic and logical operands accept unaligned addresses.
        cpu = cpu_for(bytes.fromhex("66 0f ef 03 f4"))
        cpu.regs["rbx"] = 0x2001
        cpu.xmm["xmm0"] = 0xFFFF
        cpu.memory.write(0x2001, (0x00FF).to_bytes(2, "little"))
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], 0xFF00)
        # MOVDQU does not bypass the memory access permissions.
        cpu = cpu_for(bytes.fromhex("f3 0f 7f 03"))
        cpu.regs["rbx"] = 0x1000
        with self.assertRaises(MemoryFault):
            cpu.step()
        cpu = cpu_for(bytes.fromhex("f3 0f 6f 03"))
        cpu.regs["rbx"] = 0x20f1
        with self.assertRaises(MemoryFault):
            cpu.step()

    def test_sse2_rejects_unsupported_prefix_combinations(self):
        # F3 followed by 66 is not rejected: the last mandatory prefix wins.
        for code in ("f3 0f ef c0",):
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code))
                cpu.xmm["xmm0"] = 42
                with self.assertRaises(UnsupportedInstruction):
                    cpu.step()
                self.assertEqual(cpu.xmm["xmm0"], 42)


    def test_byte_test_sets_flags_without_mutating_operands(self):
        cpu = cpu_for(bytes.fromhex("84 c0"))
        cpu.regs["rax"] = 0x1122334455667700
        cpu.flags.update(cf=True, pf=False, zf=False, sf=True, of=True)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x1122334455667700)
        self.assertEqual(cpu.flags, {"cf": False, "pf": True, "zf": True, "sf": False, "of": False})

        # Without a REX prefix, ModRM register encoding 4 selects AH.
        cpu = cpu_for(bytes.fromhex("84 23"))
        cpu.regs.update(rax=0x8000, rbx=0x2020)
        cpu.memory.write(0x2020, b"\x80")
        cpu.step()
        self.assertEqual(cpu.memory.read(0x2020, 1), b"\x80")
        self.assertEqual(cpu.regs["rax"], 0x8000)
        self.assertEqual(cpu.flags, {"cf": False, "pf": False, "zf": False, "sf": True, "of": False})

    def test_immediate_test_flags_memory_and_rip_relative(self):
        original_flags = {"cf": True, "pf": False, "zf": True, "sf": False, "of": True}

        # TEST r/m32,imm32 updates flags without changing its register source.
        cpu = cpu_for(bytes.fromhex("f7 c0 00 00 00 80"))
        cpu.regs["rax"] = 0x1122334480000000
        cpu.flags.update(original_flags)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x1122334480000000)
        self.assertEqual(cpu.flags, {"cf": False, "pf": True, "zf": False, "sf": True, "of": False})

        # REX.W sign-extends the immediate before the 64-bit test.
        cpu = cpu_for(bytes.fromhex("48 f7 c0 00 00 00 80"))
        cpu.regs["rax"] = 0xffffffff80000000
        cpu.flags.update(original_flags)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0xffffffff80000000)
        self.assertEqual(cpu.flags, {"cf": False, "pf": True, "zf": False, "sf": True, "of": False})

        # The accumulator-specific form can avoid a ModRM byte. It has the
        # same default EAX width and REX.W sign-extension behavior.
        cpu = cpu_for(bytes.fromhex("a9 00 00 00 80"))
        cpu.regs["rax"] = 0x1122334480000000
        cpu.flags.update(original_flags)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x1122334480000000)
        self.assertEqual(cpu.flags, {"cf": False, "pf": True, "zf": False, "sf": True, "of": False})

        cpu = cpu_for(bytes.fromhex("48 a9 00 00 00 80"))
        cpu.regs["rax"] = 0xffffffff80000000
        cpu.flags.update(original_flags)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0xffffffff80000000)
        self.assertEqual(cpu.flags, {"cf": False, "pf": True, "zf": False, "sf": True, "of": False})

        # TEST is read-only, so it accepts a readable non-writable guest region.
        cpu = cpu_for(bytes.fromhex("f7 03 00 00 00 80"))
        cpu.memory.map(0x3000, 4, "r", (0x80000000).to_bytes(4, "little"))
        cpu.regs["rbx"] = 0x3000
        cpu.flags.update(original_flags)
        cpu.step()
        self.assertEqual(cpu.memory.read(0x3000, 4), (0x80000000).to_bytes(4, "little"))
        self.assertEqual(cpu.flags, {"cf": False, "pf": True, "zf": False, "sf": True, "of": False})

        # The immediate follows the RIP-relative displacement. The data at
        # RIP+1 is after HLT, so resolving the source before fetching imm32
        # would address the HLT instead.
        cpu = cpu_for(bytes.fromhex("f7 05 01 00 00 00 ff 00 00 00 f4 ff 00 00 00"))
        cpu.flags.update(original_flags)
        self.assertEqual(cpu.run(), 2)
        self.assertEqual(cpu.flags, {"cf": False, "pf": True, "zf": False, "sf": False, "of": False})

        # A source-read fault comes after the immediate fetch but before flags.
        cpu = cpu_for(bytes.fromhex("f7 03 01 00 00 00"))
        cpu.regs["rbx"] = 0x4000
        registers, flags = cpu.regs.copy(), original_flags.copy()
        cpu.flags.update(flags)
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.rip, 0x1006)
        self.assertEqual(cpu.regs, registers)
        self.assertEqual(cpu.flags, flags)
        self.assertTrue(cpu.faulted)


    def test_byte_immediate_test_flags_memory_and_rip_relative(self):
        original_flags = {"cf": True, "pf": False, "zf": True, "sf": False, "of": True}

        # Without REX, encoding 4 selects AH.
        cpu = cpu_for(bytes.fromhex("f6 c4 80"))
        cpu.regs["rax"] = 0x1122334455668001
        cpu.flags.update(original_flags)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x1122334455668001)
        self.assertEqual(cpu.flags, {"cf": False, "pf": False, "zf": False, "sf": True, "of": False})

        # A REX prefix changes the same encoding to SPL rather than AH.
        cpu = cpu_for(bytes.fromhex("40 f6 c4 80"))
        cpu.regs.update(rax=0x1122334455660001, rsp=0x2080)
        cpu.flags.update(original_flags)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x1122334455660001)
        self.assertEqual(cpu.regs["rsp"], 0x2080)
        self.assertEqual(cpu.flags, {"cf": False, "pf": False, "zf": False, "sf": True, "of": False})

        # A8 always tests AL, even with REX.W.
        cpu = cpu_for(bytes.fromhex("48 a8 80"))
        cpu.regs["rax"] = 0xffffffff80000080
        cpu.flags.update(original_flags)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0xffffffff80000080)
        self.assertEqual(cpu.flags, {"cf": False, "pf": False, "zf": False, "sf": True, "of": False})

        # TEST byte memory is read-only and leaves the guest byte intact.
        cpu = cpu_for(bytes.fromhex("f6 03 80"))
        cpu.memory.map(0x3000, 1, "r", b"\x80")
        cpu.regs["rbx"] = 0x3000
        cpu.flags.update(original_flags)
        cpu.step()
        self.assertEqual(cpu.memory.read(0x3000, 1), b"\x80")
        self.assertEqual(cpu.flags, {"cf": False, "pf": False, "zf": False, "sf": True, "of": False})

        # With F6, the imm8 follows the displacement. The source data is
        # after HLT, so this asserts that RIP includes the immediate byte.
        cpu = cpu_for(bytes.fromhex("f6 05 01 00 00 00 ff f4 ff"))
        cpu.flags.update(original_flags)
        self.assertEqual(cpu.run(), 2)
        self.assertEqual(cpu.flags, {"cf": False, "pf": True, "zf": False, "sf": True, "of": False})

        # A source fault preserves all architectural state other than RIP.
        cpu = cpu_for(bytes.fromhex("f6 03 80"))
        cpu.regs["rbx"] = 0x4000
        registers, flags = cpu.regs.copy(), original_flags.copy()
        cpu.flags.update(flags)
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.rip, 0x1003)
        self.assertEqual(cpu.regs, registers)
        self.assertEqual(cpu.flags, flags)
        self.assertTrue(cpu.faulted)

        cpu = cpu_for(bytes.fromhex("f6 c8"))
        with self.assertRaises(UnsupportedInstruction):
            cpu.step()

    def test_cdqe_cdq_cqo_and_signed_division_sequence(self):
        # CWDE sign-extends AX into EAX and zero-extends the 32-bit result.
        cpu = cpu_for(bytes.fromhex("98"))
        cpu.regs["rax"] = 0x1122334455668001
        original_flags = {"cf": True, "pf": False, "zf": True, "sf": False, "of": True}
        cpu.flags.update(original_flags)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0xffff8001)
        self.assertEqual(cpu.flags, original_flags)

        # CDQE uses EAX as its source, while CDQ/CQO form EDX/RDX from sign.
        cpu = cpu_for(bytes.fromhex("48 98"))
        cpu.regs["rax"] = 0x1122334480000001
        cpu.flags.update(original_flags)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0xffffffff80000001)
        self.assertEqual(cpu.flags, original_flags)

        cpu = cpu_for(bytes.fromhex("99"))
        cpu.regs.update(rax=0x1122334480000000, rdx=0x1122334455667788)
        cpu.flags.update(original_flags)
        cpu.step()
        self.assertEqual(cpu.regs["rdx"], 0xffffffff)
        self.assertEqual(cpu.flags, original_flags)

        cpu = cpu_for(bytes.fromhex("48 99"))
        cpu.regs.update(rax=0x8000000000000000, rdx=0x1234)
        cpu.flags.update(original_flags)
        cpu.step()
        self.assertEqual(cpu.regs["rdx"], 0xffffffffffffffff)
        self.assertEqual(cpu.flags, original_flags)

        # This is the common signed-C division setup: mov; cdq; mov; idiv; hlt.
        cpu = cpu_for(bytes.fromhex("b8 9c ff ff ff 99 b9 07 00 00 00 f7 f9 f4"))
        cpu.flags.update(original_flags)
        self.assertEqual(cpu.run(), 5)
        self.assertEqual(cpu.regs["rax"], 0xfffffff2)
        self.assertEqual(cpu.regs["rdx"], 0xfffffffe)
        self.assertEqual(cpu.flags, original_flags)

    def test_div_idiv_results_flags_and_faults(self):
        # DIV reads an unsigned double-width RDX:RAX dividend.
        cpu = cpu_for(bytes.fromhex("f7 f1"))
        cpu.regs.update(rax=100, rdx=0, rcx=7)
        original_flags = {"cf": True, "pf": False, "zf": True, "sf": False, "of": True}
        cpu.flags.update(original_flags)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 14)
        self.assertEqual(cpu.regs["rdx"], 2)
        self.assertEqual(cpu.flags, original_flags)

        # REX.W promotes DIV to RDX:RAX / r/m64 and retains a high dividend half.
        cpu = cpu_for(bytes.fromhex("48 f7 f1"))
        cpu.regs.update(rax=0, rdx=1, rcx=2)
        original_flags = {"cf": False, "pf": True, "zf": False, "sf": True, "of": False}
        cpu.flags.update(original_flags)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 1 << 63)
        self.assertEqual(cpu.regs["rdx"], 0)
        self.assertEqual(cpu.flags, original_flags)

        # IDIV truncates toward zero and gives a remainder with dividend sign.
        cpu = cpu_for(bytes.fromhex("f7 f9"))
        cpu.regs.update(rax=0xffffff9c, rdx=0xffffffff, rcx=7)
        original_flags = {"cf": True, "pf": True, "zf": False, "sf": True, "of": False}
        cpu.flags.update(original_flags)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0xfffffff2)
        self.assertEqual(cpu.regs["rdx"], 0xfffffffe)
        self.assertEqual(cpu.flags, original_flags)

        cpu = cpu_for(bytes.fromhex("48 f7 f9"))
        cpu.regs.update(rax=(1 << 64) - 100, rdx=(1 << 64) - 1, rcx=7)
        original_flags = {"cf": False, "pf": False, "zf": True, "sf": False, "of": True}
        cpu.flags.update(original_flags)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], (1 << 64) - 14)
        self.assertEqual(cpu.regs["rdx"], (1 << 64) - 2)
        self.assertEqual(cpu.flags, original_flags)

        # Zero divisors and quotient overflow have no partial architectural write.
        error_cases = (
            ("f7 f1", {"rax": 100, "rdx": 0, "rcx": 0}),
            ("f7 f1", {"rax": 0, "rdx": 1, "rcx": 1}),
            ("f7 f9", {"rax": 0x80000000, "rdx": 0xffffffff, "rcx": 0xffffffff}),
        )
        for code, registers in error_cases:
            with self.subTest(code=code, registers=registers):
                cpu = cpu_for(bytes.fromhex(code))
                cpu.regs.update(registers)
                original_registers = cpu.regs.copy()
                original_flags = {"cf": True, "pf": False, "zf": True, "sf": True, "of": False}
                cpu.flags.update(original_flags)
                with self.assertRaises(DivideError):
                    cpu.step()
                self.assertEqual(cpu.regs, original_registers)
                self.assertEqual(cpu.flags, original_flags)
                self.assertTrue(cpu.faulted)

        # A memory source is read-only: its fault preserves both implicit results.
        cpu = cpu_for(bytes.fromhex("f7 33"))
        cpu.regs.update(rax=100, rdx=0, rbx=0x3000)
        original_flags = {"cf": True, "pf": True, "zf": False, "sf": True, "of": False}
        cpu.flags.update(original_flags)
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.regs["rax"], 100)
        self.assertEqual(cpu.regs["rdx"], 0)
        self.assertEqual(cpu.flags, original_flags)
        self.assertTrue(cpu.faulted)

    def test_push_immediates_sign_extend_preserve_flags_and_fault_safely(self):
        # All immediate PUSH forms use eight-byte stack slots in long mode.
        cpu = cpu_for(bytes.fromhex("68 78 56 34 12 6a 80 68 ff ff ff ff f4"))
        original_flags = {"cf": True, "pf": False, "zf": True, "sf": False, "of": True}
        cpu.flags.update(original_flags)
        self.assertEqual(cpu.run(), 4)
        self.assertEqual(cpu.regs["rsp"], 0x20e8)
        self.assertEqual(
            int.from_bytes(cpu.memory.read(0x20f8, 8), "little"),
            0x0000000012345678,
        )
        self.assertEqual(
            int.from_bytes(cpu.memory.read(0x20f0, 8), "little"),
            0xffffffffffffff80,
        )
        self.assertEqual(
            int.from_bytes(cpu.memory.read(0x20e8, 8), "little"),
            0xffffffffffffffff,
        )
        self.assertEqual(cpu.flags, original_flags)

        # A REX prefix is accepted but does not alter the long-mode stack width.
        cpu = cpu_for(bytes.fromhex("48 6a 7f"))
        cpu.step()
        self.assertEqual(cpu.regs["rsp"], 0x20f8)
        self.assertEqual(int.from_bytes(cpu.memory.read(0x20f8, 8), "little"), 0x7f)

        # _push writes before changing RSP, so a stack fault leaves it intact.
        cpu = cpu_for(bytes.fromhex("6a 01"))
        cpu.regs["rsp"] = 0x2004
        original_flags = {"cf": True, "pf": True, "zf": False, "sf": True, "of": False}
        cpu.flags.update(original_flags)
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.regs["rsp"], 0x2004)
        self.assertEqual(cpu.flags, original_flags)
        self.assertTrue(cpu.faulted)

    def test_adc_sbb_register_immediate_and_fault_semantics(self):
        # ADC uses the incoming CF and updates all modeled arithmetic flags.
        cases = (
            ("13 c1", {"rax": 0xffffffff, "rcx": 0}, True, 0,
             {"cf": True, "pf": True, "zf": True, "sf": False, "of": False}),
            ("13 c1", {"rax": 0x7fffffff, "rcx": 0}, True, 0x80000000,
             {"cf": False, "pf": True, "zf": False, "sf": True, "of": True}),
            ("1b c1", {"rax": 0, "rcx": 0}, True, 0xffffffff,
             {"cf": True, "pf": True, "zf": False, "sf": True, "of": False}),
            ("1b c1", {"rax": 0x80000000, "rcx": 0}, True, 0x7fffffff,
             {"cf": False, "pf": True, "zf": False, "sf": False, "of": True}),
        )
        for code, registers, carry, expected, flags in cases:
            with self.subTest(code=code, registers=registers, carry=carry):
                cpu = cpu_for(bytes.fromhex(code))
                cpu.regs.update(registers)
                cpu.flags.update(cf=carry, pf=False, zf=False, sf=False, of=False)
                cpu.step()
                self.assertEqual(cpu.regs["rax"], expected)
                self.assertEqual(cpu.flags, flags)

        # REX.W promotes both operations to 64 bits.
        cpu = cpu_for(bytes.fromhex("48 13 c1"))
        cpu.regs.update(rax=(1 << 64) - 1, rcx=0)
        cpu.flags.update(cf=True)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0)
        self.assertEqual(cpu.flags, {"cf": True, "pf": True, "zf": True, "sf": False, "of": False})

        cpu = cpu_for(bytes.fromhex("48 1b c1"))
        cpu.regs.update(rax=0, rcx=0)
        cpu.flags.update(cf=True)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], (1 << 64) - 1)
        self.assertEqual(cpu.flags, {"cf": True, "pf": True, "zf": False, "sf": True, "of": False})

        # REX.R/B independently choose R9D as the destination and R8D as source.
        cpu = cpu_for(bytes.fromhex("45 13 c8"))
        cpu.regs.update(r8=0xffffffff, r9=0x1122334400000001)
        cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
        cpu.step()
        self.assertEqual(cpu.regs["r9"], 1)
        self.assertEqual(cpu.flags, {"cf": True, "pf": False, "zf": False, "sf": False, "of": False})

        # Group immediates keep their sign-extension rule for ADC and SBB.
        for code, value, expected, flags in (
            ("83 d0 ff", 0, 0, {"cf": True, "pf": True, "zf": True, "sf": False, "of": False}),
            ("83 d8 01", 0, 0xfffffffe, {"cf": True, "pf": False, "zf": False, "sf": True, "of": False}),
            ("48 81 d0 ff ff ff ff", 0, 0, {"cf": True, "pf": True, "zf": True, "sf": False, "of": False}),
        ):
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code))
                cpu.regs["rax"] = value
                cpu.flags.update(cf=True, pf=False, zf=False, sf=False, of=False)
                cpu.step()
                self.assertEqual(cpu.regs["rax"], expected)
                self.assertEqual(cpu.flags, flags)

        # A source-read fault leaves the register result and flags untouched.
        cpu = cpu_for(bytes.fromhex("13 03"))
        cpu.regs.update(rax=0x1122334455667788, rbx=0x3000)
        original_flags = {"cf": True, "pf": True, "zf": False, "sf": True, "of": False}
        cpu.flags.update(original_flags)
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x1122334455667788)
        self.assertEqual(cpu.flags, original_flags)
        self.assertTrue(cpu.faulted)

        # A write-permission fault occurs after the source read but before flags.
        cpu = cpu_for(bytes.fromhex("11 0b 90 90"))
        cpu.regs.update(rbx=0x1000, rcx=1)
        original_flags = {"cf": True, "pf": False, "zf": True, "sf": False, "of": True}
        cpu.flags.update(original_flags)
        before = cpu.memory.read(0x1000, 4)
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.memory.read(0x1000, 4), before)
        self.assertEqual(cpu.flags, original_flags)
        self.assertTrue(cpu.faulted)

    def test_cmov_truth_tables_memory_and_faults(self):
        # CMOVcc uses all Jcc condition codes and preserves flags.
        for bits in range(32):
            cf, zf, sf, of, pf = (bool(bits & (1 << bit)) for bit in range(5))
            expected = {
                0x0: of, 0x1: not of, 0x2: cf, 0x3: not cf,
                0x4: zf, 0x5: not zf, 0x6: cf or zf,
                0x7: not (cf or zf), 0x8: sf, 0x9: not sf,
                0xa: pf, 0xb: not pf,
                0xc: sf != of, 0xd: sf == of,
                0xe: zf or sf != of, 0xf: not zf and sf == of,
            }
            for condition, take_source in expected.items():
                with self.subTest(flags=bits, condition=condition):
                    cpu = cpu_for(bytes((0x0f, 0x40 | condition, 0xc1)))
                    cpu.regs.update(rax=0x11223344aabbccdd, rcx=0xdeadbeef12345678)
                    cpu.flags.update(cf=cf, zf=zf, sf=sf, of=of, pf=pf)
                    original_flags = cpu.flags.copy()
                    cpu.step()
                    self.assertEqual(
                        cpu.regs["rax"],
                        0x12345678 if take_source else 0xaabbccdd,
                    )
                    self.assertEqual(cpu.flags, original_flags)

        # cmovg r10,qword [r11] exercises REX.W/R/B and a memory source.
        cpu = cpu_for(bytes.fromhex("4d 0f 4f 13"))
        cpu.regs.update(r10=0xfeedface, r11=0x2020)
        cpu.memory.write(0x2020, (0x1122334455667788).to_bytes(8, "little"))
        cpu.flags.update(cf=True, pf=True, zf=False, sf=True, of=True)
        original_flags = cpu.flags.copy()
        cpu.step()
        self.assertEqual(cpu.regs["r10"], 0x1122334455667788)
        self.assertEqual(cpu.flags, original_flags)

        # CMOV reads source memory even when ZF makes CMOVZ false.
        cpu = cpu_for(bytes.fromhex("0f 44 03"))
        cpu.regs.update(rax=0x12345678, rbx=0x3000)
        cpu.flags.update(cf=True, pf=True, zf=False, sf=True, of=True)
        original_flags = cpu.flags.copy()
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x12345678)
        self.assertEqual(cpu.flags, original_flags)

    def test_unary_not_neg_results_flags_memory_and_faults(self):
        # NOT writes a 32-bit destination and preserves every modeled flag.
        cpu = cpu_for(bytes.fromhex("f7 d0"))
        cpu.regs["rax"] = 0x1122334455667788
        original_flags = {"cf": True, "pf": False, "zf": True, "sf": False, "of": True}
        cpu.flags.update(original_flags)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0xaa998877)
        self.assertEqual(cpu.flags, original_flags)

        # REX.R must not alter the raw F7 group selector (/2 still means NOT).
        cpu = cpu_for(bytes.fromhex("44 f7 d0"))
        cpu.regs["rax"] = 0x1122334455667788
        cpu.flags.update(original_flags)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0xaa998877)
        self.assertEqual(cpu.flags, original_flags)

        # REX.B extends the r/m register; a r32 result clears R8's high half.
        cpu = cpu_for(bytes.fromhex("41 f7 d0"))
        cpu.regs["r8"] = 0x1122334455667788
        cpu.step()
        self.assertEqual(cpu.regs["r8"], 0xaa998877)

        # NOT qword [rbx] supports a REX.W memory destination and leaves flags.
        cpu = cpu_for(bytes.fromhex("48 f7 13"))
        cpu.regs["rbx"] = 0x2020
        cpu.memory.write(0x2020, (0x0123456789abcdef).to_bytes(8, "little"))
        original_flags = {"cf": True, "pf": True, "zf": False, "sf": True, "of": False}
        cpu.flags.update(original_flags)
        cpu.step()
        self.assertEqual(
            int.from_bytes(cpu.memory.read(0x2020, 8), "little"),
            0xfedcba9876543210,
        )
        self.assertEqual(cpu.flags, original_flags)

        # NEG updates arithmetic flags exactly, including signed-minimum overflow.
        cases = (
            (0, 0, {"cf": False, "pf": True, "zf": True, "sf": False, "of": False}),
            (1, 0xffffffff, {"cf": True, "pf": True, "zf": False, "sf": True, "of": False}),
            (0xffffffff, 1, {"cf": True, "pf": False, "zf": False, "sf": False, "of": False}),
            (0x80000000, 0x80000000, {"cf": True, "pf": True, "zf": False, "sf": True, "of": True}),
        )
        for value, expected, expected_flags in cases:
            with self.subTest(value=value):
                cpu = cpu_for(bytes.fromhex("f7 d8"))
                cpu.regs["rax"] = 0xaabbccdd00000000 | value
                cpu.step()
                self.assertEqual(cpu.regs["rax"], expected)
                self.assertEqual(cpu.flags, expected_flags)

        # The 64-bit signed minimum also overflows but remains unchanged.
        cpu = cpu_for(bytes.fromhex("48 f7 d8"))
        cpu.regs["rax"] = 0x8000000000000000
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x8000000000000000)
        self.assertEqual(cpu.flags, {"cf": True, "pf": True, "zf": False, "sf": True, "of": True})

        # A source memory fault also preserves flags and register state.
        cpu = cpu_for(bytes.fromhex("f7 13"))
        cpu.regs.update(rax=0x1122334455667788, rbx=0x3000)
        original_flags = {"cf": False, "pf": True, "zf": False, "sf": True, "of": False}
        cpu.flags.update(original_flags)
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x1122334455667788)
        self.assertEqual(cpu.flags, original_flags)
        self.assertTrue(cpu.faulted)

        # A failed write must not change memory or flags before terminal faulting.
        # Pad the RX code mapping so the 32-bit read succeeds and only the
        # subsequent write-permission check fails.
        cpu = cpu_for(bytes.fromhex("f7 1b 90 90"))
        cpu.regs["rbx"] = 0x1000
        original_flags = {"cf": True, "pf": False, "zf": True, "sf": True, "of": False}
        cpu.flags.update(original_flags)
        before = cpu.memory.read(0x1000, 4)
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.memory.read(0x1000, 4), before)
        self.assertEqual(cpu.flags, original_flags)
        self.assertTrue(cpu.faulted)

        # The unused F7 /1 selector remains explicitly unsupported.
        cpu = cpu_for(bytes.fromhex("f7 c8"))
        with self.assertRaises(UnsupportedInstruction):
            cpu.step()

    def test_imul_immediate_forms_overflow_and_faults(self):
        # imul eax,ecx,7 zero-extends its 32-bit destination.
        cpu = cpu_for(bytes.fromhex("6b c1 07"))
        cpu.regs.update(rax=0x1122334455667788, rcx=6)
        cpu.flags.update(cf=True, pf=False, zf=True, sf=True, of=True)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 42)
        self.assertEqual(cpu.flags, {"cf": False, "pf": False, "zf": True, "sf": True, "of": False})

        # REX.R and REX.B extend the independent destination and source fields.
        cpu = cpu_for(bytes.fromhex("45 6b c8 02"))
        cpu.regs.update(r8=9, r9=0x1122334455667788)
        cpu.flags.update(cf=True, pf=True, zf=False, sf=True, of=True)
        cpu.step()
        self.assertEqual(cpu.regs["r9"], 18)
        self.assertEqual(cpu.flags, {"cf": False, "pf": True, "zf": False, "sf": True, "of": False})

        # imm8 is sign-extended when multiplying a 64-bit operand.
        cpu = cpu_for(bytes.fromhex("48 6b c1 fe"))
        cpu.regs.update(rax=0x1234, rcx=21)
        cpu.flags.update(cf=True, pf=True, zf=False, sf=True, of=True)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], (1 << 64) - 42)
        self.assertEqual(cpu.flags, {"cf": False, "pf": True, "zf": False, "sf": True, "of": False})

        # imm32 remains sign-extended, rather than becoming 0xffffffff, with REX.W.
        cpu = cpu_for(bytes.fromhex("48 69 c1 ff ff ff ff"))
        cpu.regs.update(rax=0x1234, rcx=3)
        cpu.flags.update(cf=True, pf=False, zf=True, sf=False, of=True)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], (1 << 64) - 3)
        self.assertEqual(cpu.flags, {"cf": False, "pf": False, "zf": True, "sf": False, "of": False})

        # Signed 32-bit overflow truncates the result and sets CF and OF only.
        cpu = cpu_for(bytes.fromhex("69 c1 00 00 00 40"))
        cpu.regs.update(rax=0x1122334455667788, rcx=4)
        cpu.flags.update(cf=False, pf=True, zf=False, sf=True, of=False)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0)
        self.assertEqual(cpu.flags, {"cf": True, "pf": True, "zf": False, "sf": True, "of": True})

        # A memory-source fault does not alter the destination or any flag.
        cpu = cpu_for(bytes.fromhex("6b 03 07"))
        cpu.regs.update(rax=0x1122334455667788, rbx=0x3000)
        original_flags = {"cf": True, "pf": True, "zf": True, "sf": True, "of": True}
        cpu.flags.update(original_flags)
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x1122334455667788)
        self.assertEqual(cpu.flags, original_flags)
        self.assertTrue(cpu.faulted)

    def test_two_operand_imul_results_overflow_and_faults(self):
        # imul eax,ecx: a 32-bit destination is zero-extended into RAX.
        cpu = cpu_for(bytes.fromhex("0f af c1"))
        cpu.regs.update(rax=0xabcdef00fffffffa, rcx=7)
        cpu.flags.update(cf=True, pf=False, zf=True, sf=False, of=True)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0xffffffd6)
        self.assertEqual(cpu.flags, {"cf": False, "pf": False, "zf": True,
                                     "sf": False, "of": False})

        # imul r10,qword [rbx], with REX.W/R and a negative signed product.
        cpu = cpu_for(bytes.fromhex("4c 0f af 13"))
        cpu.regs.update(r10=(1 << 64) - 3, rbx=0x2020)
        cpu.memory.write(0x2020, (14).to_bytes(8, "little"))
        cpu.flags.update(cf=True, pf=True, zf=False, sf=True, of=True)
        cpu.step()
        self.assertEqual(cpu.regs["r10"], (1 << 64) - 42)
        self.assertEqual(cpu.flags, {"cf": False, "pf": True, "zf": False,
                                     "sf": True, "of": False})

        # A product outside signed 32-bit range is truncated and sets CF/OF.
        cpu = cpu_for(bytes.fromhex("0f af c1"))
        cpu.regs.update(rax=0x40000000, rcx=4)
        cpu.flags.update(cf=False, pf=True, zf=False, sf=True, of=False)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0)
        self.assertEqual(cpu.flags, {"cf": True, "pf": True, "zf": False,
                                     "sf": True, "of": True})

        # A source read fault leaves destination and flags unchanged.
        cpu = cpu_for(bytes.fromhex("0f af 03"))
        cpu.regs.update(rax=0x12345678, rbx=0x1000)
        original_flags = {"cf": True, "pf": True, "zf": True, "sf": True, "of": True}
        cpu.flags.update(original_flags)
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x12345678)
        self.assertEqual(cpu.flags, original_flags)

    def test_setcc_truth_tables_preserve_flags(self):
        # SETcc has the same 16 condition encodings as Jcc and must leave the
        # complete modeled flag state unchanged.
        for bits in range(32):
            cf, zf, sf, of, pf = (bool(bits & (1 << bit)) for bit in range(5))
            expected = {
                0x0: of, 0x1: not of, 0x2: cf, 0x3: not cf,
                0x4: zf, 0x5: not zf, 0x6: cf or zf,
                0x7: not (cf or zf), 0x8: sf, 0x9: not sf,
                0xa: pf, 0xb: not pf,
                0xc: sf != of, 0xd: sf == of,
                0xe: zf or sf != of, 0xf: not zf and sf == of,
            }
            for condition, value in expected.items():
                with self.subTest(flags=bits, condition=condition):
                    cpu = cpu_for(bytes((0x0f, 0x90 | condition, 0xc0)))
                    cpu.regs["rax"] = 0x1122334455667700
                    cpu.flags.update(cf=cf, zf=zf, sf=sf, of=of, pf=pf)
                    original_flags = cpu.flags.copy()
                    cpu.step()
                    self.assertEqual(
                        cpu.regs["rax"], 0x1122334455667700 | int(value)
                    )
                    self.assertEqual(cpu.flags, original_flags)

    def test_setcc_byte_registers_memory_and_permissions(self):
        # setz ah (no REX); ModRM r/m=4 retains the high-byte register form.
        cpu = cpu_for(bytes.fromhex("0f 94 c4"))
        cpu.regs["rax"] = 0x1122334455667788
        cpu.flags.update(cf=True, pf=False, zf=True, sf=True, of=False)
        original_flags = cpu.flags.copy()
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x1122334455660188)
        self.assertEqual(cpu.flags, original_flags)

        # With any REX prefix, the same r/m encoding selects SPL instead.
        cpu = cpu_for(bytes.fromhex("40 0f 95 c4"))
        cpu.regs["rsp"] = 0x1122334455667788
        cpu.flags.update(cf=True, pf=True, zf=False, sf=False, of=True)
        original_flags = cpu.flags.copy()
        cpu.step()
        self.assertEqual(cpu.regs["rsp"], 0x1122334455667701)
        self.assertEqual(cpu.flags, original_flags)

        # REX.B makes r/m=0 select R8B.
        cpu = cpu_for(bytes.fromhex("41 0f 94 c0"))
        cpu.regs["r8"] = 0x11223344556677aa
        cpu.flags.update(zf=True)
        original_flags = cpu.flags.copy()
        cpu.step()
        self.assertEqual(cpu.regs["r8"], 0x1122334455667701)
        self.assertEqual(cpu.flags, original_flags)

        # setz byte [rbx] writes one byte and does not update flags.
        cpu = cpu_for(bytes.fromhex("0f 94 03"))
        cpu.regs["rbx"] = 0x2020
        cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
        original_flags = cpu.flags.copy()
        cpu.step()
        self.assertEqual(cpu.memory.read(0x2020, 1), b"\x01")
        self.assertEqual(cpu.flags, original_flags)

        # A non-writable target leaves both guest memory and flags unchanged.
        cpu = cpu_for(bytes.fromhex("0f 94 03"))
        cpu.regs["rbx"] = 0x1000
        cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
        original_flags = cpu.flags.copy()
        before = cpu.memory.read(0x1000, 3)
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.memory.read(0x1000, 3), before)
        self.assertEqual(cpu.flags, original_flags)

    def test_xchg_short_register_and_memory_forms(self):
        # xchg eax,ecx (91) and xchg rax,rcx (48 91) share an opcode; only
        # REX.W selects 64 bits, so a 32-bit exchange zero-extends both sides.
        for code, second, left, right, left_after, right_after in (
            ("91", "rcx", 0x1_0000_0001, 0x2_0000_0002, 2, 1),
            ("48 91", "rcx", 0x1_0000_0001, 0x2_0000_0002,
             0x2_0000_0002, 0x1_0000_0001),
            ("49 92", "r10", 0xFFFF_FFFF_FFFF_FFFF, 0x0123_4567_89AB_CDEF,
             0x0123_4567_89AB_CDEF, 0xFFFF_FFFF_FFFF_FFFF),
        ):
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code + " f4"))
                cpu.regs["rax"] = left
                cpu.regs[second] = right
                cpu.run()
                self.assertEqual(cpu.regs["rax"], left_after)
                self.assertEqual(cpu.regs[second], right_after)

        # 87 /r exchanges a 32-bit register with memory and leaves flags alone.
        cpu = cpu_for(bytes.fromhex("87 08 f4"))
        cpu.regs["rax"], cpu.regs["rcx"] = 0x2000, 0x11223344
        cpu.memory.write(0x2000, bytes.fromhex("dd cc bb aa 11 22 33 44"))
        cpu.flags.update(cf=True, pf=True, zf=False, sf=True, of=True)
        original_flags = cpu.flags.copy()
        cpu.run()
        self.assertEqual(cpu.regs["rcx"], 0xAABBCCDD)
        self.assertEqual(cpu.memory.read(0x2000, 4), bytes.fromhex("44 33 22 11"))
        self.assertEqual(cpu.flags, original_flags)

    def test_xchg_byte_registers_and_write_permissions(self):
        # Without REX, ModRM r/m encoding 4 selects AH rather than SPL.
        cpu = cpu_for(bytes.fromhex("86 e0 f4"))
        cpu.regs["rax"] = 0x1122334455667788
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x1122334455668877)

        # Any REX prefix selects SPL for the same encoding.
        cpu = cpu_for(bytes.fromhex("40 86 e0 f4"))
        cpu.regs["rax"] = 0x1122334455667788
        cpu.regs["rsp"] = 0x11223344556677AA
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x11223344556677AA)
        self.assertEqual(cpu.regs["rsp"], 0x1122334455667788)

        # A memory destination must be writable. The write is validated before
        # either side changes, so a fault leaves both values intact.
        cpu = cpu_for(bytes.fromhex("86 08"))
        cpu.regs["rax"], cpu.regs["rcx"] = 0x1000, 0x5A
        before = cpu.memory.read(0x1000, 1)
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.memory.read(0x1000, 1), before)
        self.assertEqual(cpu.regs["rcx"], 0x5A)
        self.assertTrue(cpu.faulted)

    def test_pushfq_popfq_round_trip_and_modeled_bits(self):
        cpu = cpu_for(bytes.fromhex("9c 9d f4"))
        cpu.flags.update(cf=True, pf=True, zf=True, sf=False, of=True)
        original_flags = cpu.flags.copy()
        cpu.run()
        self.assertEqual(cpu.flags, original_flags)
        self.assertEqual(cpu.regs["rsp"], 0x2100)
        # CF, PF, ZF, OF and the reserved bit 1; SF was clear.
        self.assertEqual(
            int.from_bytes(cpu.memory.read(0x20F8, 8), "little"), 0x847
        )

        # POPFQ ignores unmodeled bits such as DF and IF, so a later PUSHFQ
        # does not round-trip them.
        cpu = cpu_for(bytes.fromhex("9d 9c f4"))
        cpu.regs["rsp"] = 0x2080
        cpu.memory.write(0x2080, (0x2 | 0x800 | 0x400 | 0x200 | 0x80).to_bytes(8, "little"))
        cpu.run()
        self.assertEqual(cpu.flags, {"cf": False, "pf": False, "zf": False,
                                     "sf": True, "of": True})
        self.assertTrue(cpu.df)
        # DF is now part of the modeled RFLAGS and round-trips through PUSHFQ.
        self.assertEqual(
            int.from_bytes(cpu.memory.read(0x2080, 8), "little"), 0xC82
        )

        # A faulting stack write must not move RSP.
        cpu = cpu_for(bytes.fromhex("9c"))
        cpu.regs["rsp"] = 0x1000
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.regs["rsp"], 0x1000)
        self.assertTrue(cpu.faulted)

    def test_lahf_sahf_round_trip_and_preserved_flags(self):
        # LAHF always targets AH and reports AF as clear.
        cpu = cpu_for(bytes.fromhex("9e f4"))
        cpu.regs["rax"] = 0x1122334455667788
        cpu.flags.update(cf=True, pf=False, zf=True, sf=True, of=True)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x112233445566C388)

        # SAHF applies CF, PF, ZF and SF from AH, ignores AF and bit 1, and
        # preserves OF.
        cpu = cpu_for(bytes.fromhex("9f f4"))
        cpu.regs["rax"] = 0x000000000000D500
        cpu.flags.update(cf=False, pf=False, zf=False, sf=False, of=True)
        cpu.run()
        self.assertEqual(cpu.flags, {"cf": True, "pf": True, "zf": True,
                                     "sf": True, "of": True})

        cpu = cpu_for(bytes.fromhex("9f f4"))
        cpu.regs["rax"] = 0
        cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=False)
        cpu.run()
        self.assertEqual(cpu.flags, {"cf": False, "pf": False, "zf": False,
                                     "sf": False, "of": False})

    def test_one_operand_mul_and_imul_halves_and_flags(self):
        # mul cl: AX = AL * CL and the upper 48 bits of RAX are preserved.
        cpu = cpu_for(bytes.fromhex("f6 e1"))
        cpu.regs.update(rax=0x11223344556600ff, rcx=2)
        cpu.flags.update(cf=False, pf=True, zf=True, sf=True, of=False)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x11223344556601FE)
        self.assertEqual(cpu.flags, {"cf": True, "pf": True, "zf": True,
                                     "sf": True, "of": True})

        # A product that fits in AL clears CF and OF.
        cpu = cpu_for(bytes.fromhex("f6 e1"))
        cpu.regs.update(rax=0x1122334455660010, rcx=8)
        cpu.flags.update(cf=True, pf=False, zf=False, sf=False, of=True)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x1122334455660080)
        self.assertEqual(cpu.flags, {"cf": False, "pf": False, "zf": False,
                                     "sf": False, "of": False})

        # Without REX, ModRM r/m encoding 4 selects AH as the multiplier.
        cpu = cpu_for(bytes.fromhex("f6 e4"))
        cpu.regs["rax"] = 0x1122334455660203
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x1122334455660006)

        # imul cl treats both operands as signed; -16 * 10 overflows AL.
        cpu = cpu_for(bytes.fromhex("f6 e9"))
        cpu.regs.update(rax=0x11223344556600f0, rcx=10)
        cpu.flags.update(cf=False, pf=True, zf=True, sf=False, of=False)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x112233445566FF60)
        self.assertEqual(cpu.flags, {"cf": True, "pf": True, "zf": True,
                                     "sf": False, "of": True})

        # -16 * 2 still fits in the signed byte range.
        cpu = cpu_for(bytes.fromhex("f6 e9"))
        cpu.regs.update(rax=0x11223344556600f0, rcx=2)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x112233445566FFE0)
        self.assertFalse(cpu.flags["cf"])
        self.assertFalse(cpu.flags["of"])

        # mul ecx produces EDX:EAX, zero-extending both halves into RDX:RAX.
        cpu = cpu_for(bytes.fromhex("f7 e1"))
        cpu.regs.update(rax=0x80000000, rcx=2, rdx=0xffffffffffffffff)
        cpu.flags.update(cf=False, pf=False, zf=True, sf=True, of=False)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0)
        self.assertEqual(cpu.regs["rdx"], 1)
        self.assertEqual(cpu.flags, {"cf": True, "pf": False, "zf": True,
                                     "sf": True, "of": True})

        # mul rcx keeps the full 128-bit product.
        cpu = cpu_for(bytes.fromhex("48 f7 e1"))
        cpu.regs.update(rax=0x100000000, rcx=0x10)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x1000000000)
        self.assertEqual(cpu.regs["rdx"], 0)
        self.assertFalse(cpu.flags["cf"])
        self.assertFalse(cpu.flags["of"])

        # imul ecx sign-extends EDX for a negative 64-bit product.
        cpu = cpu_for(bytes.fromhex("f7 e9"))
        cpu.regs.update(rax=0xffffffff, rcx=2, rdx=0)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0xFFFFFFFE)
        self.assertEqual(cpu.regs["rdx"], 0xFFFFFFFF)
        self.assertFalse(cpu.flags["cf"])
        self.assertFalse(cpu.flags["of"])

        # imul rcx of the most negative 64-bit value overflows the width.
        cpu = cpu_for(bytes.fromhex("48 f7 e9"))
        cpu.regs.update(rax=0x8000000000000000, rcx=2)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0)
        self.assertEqual(cpu.regs["rdx"], 0xFFFFFFFFFFFFFFFF)
        self.assertTrue(cpu.flags["cf"])
        self.assertTrue(cpu.flags["of"])

        # A faulting memory source leaves both halves and the flags unchanged.
        cpu = cpu_for(bytes.fromhex("f7 23"))
        cpu.regs.update(rax=0x1122334455667788, rdx=0x99, rbx=0x3000)
        cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
        original_flags = cpu.flags.copy()
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x1122334455667788)
        self.assertEqual(cpu.regs["rdx"], 0x99)
        self.assertEqual(cpu.flags, original_flags)
        self.assertTrue(cpu.faulted)

    def test_bswap_register_widths_and_flags(self):
        # bswap eax reverses four bytes and clears RAX's upper half.
        cpu = cpu_for(bytes.fromhex("0f c8 f4"))
        cpu.regs["rax"] = 0x1122334455667788
        cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
        original_flags = cpu.flags.copy()
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x88776655)
        self.assertEqual(cpu.flags, original_flags)

        # REX.W reverses all eight bytes.
        cpu = cpu_for(bytes.fromhex("48 0f c8 f4"))
        cpu.regs["rax"] = 0x1122334455667788
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x8877665544332211)

        # REX.B selects r9d, and a 32-bit result is zero-extended.
        cpu = cpu_for(bytes.fromhex("41 0f c9 f4"))
        cpu.regs["r9"] = 0x1122334455667788
        cpu.run()
        self.assertEqual(cpu.regs["r9"], 0x88776655)

        # REX.W/B together select a 64-bit extended register.
        cpu = cpu_for(bytes.fromhex("49 0f ce f4"))
        cpu.regs["r14"] = 0x0123456789ABCDEF
        cpu.run()
        self.assertEqual(cpu.regs["r14"], 0xEFCDAB8967452301)

    def test_bit_scan_forward_and_reverse(self):
        # bsf reports the lowest set bit and only defines ZF here.
        cpu = cpu_for(bytes.fromhex("0f bc c1"))
        cpu.regs["rcx"] = 0x00F0
        cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 4)
        self.assertEqual(cpu.flags, {"cf": True, "pf": True, "zf": False,
                                     "sf": True, "of": True})

        cpu = cpu_for(bytes.fromhex("48 0f bc c1"))
        cpu.regs["rcx"] = 1 << 40
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 40)

        # bsr reports the highest set bit.
        cpu = cpu_for(bytes.fromhex("0f bd c1"))
        cpu.regs["rcx"] = 0x00F0
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 7)

        cpu = cpu_for(bytes.fromhex("48 0f bd c1"))
        cpu.regs["rcx"] = 1 << 63
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 63)

        # A zero source defines only ZF; the destination is architecturally
        # undefined and this runtime keeps its prior value.
        for code in ("0f bc c1", "0f bd c1"):
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code))
                cpu.regs.update(rax=0xDEADBEEF, rcx=0)
                cpu.flags.update(cf=True, pf=True, zf=False, sf=True, of=True)
                cpu.step()
                self.assertEqual(cpu.regs["rax"], 0xDEADBEEF)
                self.assertEqual(cpu.flags, {"cf": True, "pf": True, "zf": True,
                                             "sf": True, "of": True})

        # REX.R/B select r9d and a memory source addressed by r8.
        cpu = cpu_for(bytes.fromhex("45 0f bc 08"))
        cpu.regs["r8"] = 0x2000
        cpu.memory.write(0x2000, (0x100).to_bytes(4, "little"))
        cpu.step()
        self.assertEqual(cpu.regs["r9"], 8)

        # A faulting source leaves the destination and flags untouched.
        cpu = cpu_for(bytes.fromhex("0f bc 03"))
        cpu.regs.update(rax=0x1234, rbx=0x3000)
        cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
        original_flags = cpu.flags.copy()
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x1234)
        self.assertEqual(cpu.flags, original_flags)
        self.assertTrue(cpu.faulted)

    def test_popcnt_counts_bits_and_clears_arithmetic_flags(self):
        cpu = cpu_for(bytes.fromhex("f3 0f b8 c1"))
        cpu.regs.update(rax=0x1122334455667788, rcx=0xF0F00000)
        cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 8)
        self.assertEqual(cpu.flags, {"cf": False, "pf": False, "zf": False,
                                     "sf": False, "of": False})

        # A zero source produces zero and sets ZF.
        cpu = cpu_for(bytes.fromhex("f3 0f b8 c1"))
        cpu.regs.update(rax=0x99, rcx=0)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0)
        self.assertTrue(cpu.flags["zf"])

        # REX.W counts all 64 bits but leaves a 32-bit destination value.
        cpu = cpu_for(bytes.fromhex("f3 48 0f b8 c1"))
        cpu.regs["rcx"] = 0xFFFFFFFFFFFFFFFF
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 64)

        # A readable non-writable memory operand is sufficient.
        cpu = cpu_for(bytes.fromhex("f3 0f b8 03"))
        cpu.memory.map(0x3000, 4, "r", (0x0F0F).to_bytes(4, "little"))
        cpu.regs["rbx"] = 0x3000
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 8)

    def test_tzcnt_and_lzcnt_counts_and_zero_source_flags(self):
        # TZCNT/LZCNT define CF and ZF; SF, PF and OF are preserved here.
        for code, value, result, carry, zero in (
            ("f3 0f bc c1", 0x100, 8, False, False),
            ("f3 0f bc c1", 1, 0, False, True),
            ("f3 0f bd c1", 1, 31, False, False),
            ("f3 0f bd c1", 0x80000000, 0, False, True),
        ):
            with self.subTest(code=code, value=value):
                cpu = cpu_for(bytes.fromhex(code))
                cpu.regs["rcx"] = value
                cpu.flags.update(cf=not carry, pf=True, zf=not zero, sf=True, of=True)
                cpu.step()
                self.assertEqual(cpu.regs["rax"], result)
                self.assertEqual(cpu.flags, {"cf": carry, "pf": True, "zf": zero,
                                             "sf": True, "of": True})

        # A zero source reports the operand width and sets CF.
        for code, result in (("f3 0f bc c1", 32), ("f3 0f bd c1", 32),
                             ("f3 48 0f bc c1", 64), ("f3 48 0f bd c1", 64)):
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code))
                cpu.regs["rcx"] = 0
                cpu.flags.update(cf=False, pf=True, zf=True, sf=True, of=True)
                cpu.step()
                self.assertEqual(cpu.regs["rax"], result)
                self.assertEqual(cpu.flags, {"cf": True, "pf": True, "zf": False,
                                             "sf": True, "of": True})

    def test_rotate_group_results_and_defined_flags(self):
        # Rotates only define CF (and OF for a count of one).
        base_flags = {"cf": False, "pf": True, "zf": False, "sf": True, "of": False}
        cases = (
            # rol eax,4 and ror eax,4 keep OF because the count exceeds one.
            ("c1 c0 04", 0x12345678, False, 0x23456781, True, False),
            ("c1 c8 04", 0x12345678, False, 0x81234567, True, False),
            # A count of one defines OF from the rotated-in bit.
            ("d1 c0", 0x80000000, False, 1, True, True),
            ("d1 c8", 1, False, 0x80000000, True, True),
            ("d1 c8", 2, False, 1, False, False),
            # RCL/RCR rotate through the incoming carry in a width+1 window.
            ("c1 d0 01", 0x80000000, False, 0, True, True),
            ("c1 d0 01", 0, True, 1, False, False),
            ("c1 d8 01", 1, False, 0, True, False),
            ("c1 d8 01", 0, True, 0x80000000, False, True),
        )
        for code, value, carry_in, result, carry_out, overflow in cases:
            with self.subTest(code=code, value=value, carry=carry_in):
                cpu = cpu_for(bytes.fromhex(code))
                cpu.regs["rax"] = 0x1122334400000000 | value
                cpu.flags.update(base_flags)
                cpu.flags["cf"] = carry_in
                cpu.step()
                self.assertEqual(cpu.regs["rax"], result)
                self.assertEqual(cpu.flags, {"cf": carry_out, "pf": True,
                                             "zf": False, "sf": True,
                                             "of": overflow})

        # A 64-bit rotate through carry uses the full 65-bit window.
        cpu = cpu_for(bytes.fromhex("48 c1 d0 01"))
        cpu.regs["rax"] = 0x8000000000000000
        cpu.flags.update(cf=True, of=False)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertTrue(cpu.flags["cf"])
        self.assertTrue(cpu.flags["of"])

        # The CL form masks the count and reads it before writing the result.
        cpu = cpu_for(bytes.fromhex("d3 c1"))
        cpu.regs["rcx"] = 0x21
        cpu.step()
        self.assertEqual(cpu.regs["rcx"], 0x42)
        self.assertFalse(cpu.flags["cf"])

        # Memory rotates update the destination and still enforce permissions
        # when the masked count is zero.
        cpu = cpu_for(bytes.fromhex("c1 0b 04"))
        cpu.regs["rbx"] = 0x2020
        cpu.memory.write(0x2020, (0x12345678).to_bytes(4, "little"))
        cpu.flags.update(cf=False, pf=True, zf=False, sf=True, of=False)
        cpu.step()
        self.assertEqual(cpu.memory.read(0x2020, 4),
                         (0x81234567).to_bytes(4, "little"))
        self.assertEqual(cpu.flags, {"cf": True, "pf": True, "zf": False,
                                     "sf": True, "of": False})

        for code in ("c1 23 00", "c1 23 04"):
            with self.subTest(code=code):
                raw = bytes.fromhex(code)
                cpu = cpu_for(raw)
                cpu.regs["rbx"] = 0x1000
                cpu.flags.update(cf=True, pf=False, zf=True, sf=False, of=True)
                original_flags = cpu.flags.copy()
                before = cpu.memory.read(0x1000, len(raw))
                with self.assertRaises(MemoryFault):
                    cpu.step()
                self.assertEqual(cpu.memory.read(0x1000, len(raw)), before)
                self.assertEqual(cpu.flags, original_flags)

        # A masked zero count leaves a 32-bit register zero-extended and flags
        # untouched.
        cpu = cpu_for(bytes.fromhex("c1 c0 20"))
        cpu.regs["rax"] = 0x123400000012
        cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
        original_flags = cpu.flags.copy()
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x12)
        self.assertEqual(cpu.flags, original_flags)

    def test_shld_shrd_results_flags_and_faults(self):
        # shld eax,ecx,4 fills the low bits from the top of the source.
        cpu = cpu_for(bytes.fromhex("0f a4 c8 04"))
        cpu.regs.update(rax=0x12345678, rcx=0x9ABCDEF0)
        cpu.flags.update(cf=False, pf=True, zf=True, sf=True, of=True)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x23456789)
        # OF is undefined for counts above one and stays unchanged.
        self.assertEqual(cpu.flags, {"cf": True, "pf": False, "zf": False,
                                     "sf": False, "of": True})

        # A one-bit SHLD reports a sign change and the last bit shifted out.
        cpu = cpu_for(bytes.fromhex("0f a4 c8 01"))
        cpu.regs.update(rax=0x80000000, rcx=0)
        cpu.flags.update(cf=False, pf=False, zf=False, sf=True, of=False)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0)
        self.assertEqual(cpu.flags, {"cf": True, "pf": True, "zf": True,
                                     "sf": False, "of": True})

        # shrd eax,ecx,4 fills the high bits from the low bits of the source
        # (here the source's low nibble is zero).
        cpu = cpu_for(bytes.fromhex("0f ac c8 04"))
        cpu.regs.update(rax=0x12345678, rcx=0x9ABCDEF0)
        cpu.flags.update(cf=False, pf=True, zf=True, sf=False, of=True)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x01234567)
        self.assertEqual(cpu.flags, {"cf": True, "pf": False, "zf": False,
                                     "sf": False, "of": True})

        cpu = cpu_for(bytes.fromhex("0f ac c8 01"))
        cpu.regs.update(rax=1, rcx=0)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0)
        self.assertEqual(cpu.flags, {"cf": True, "pf": True, "zf": True,
                                     "sf": False, "of": False})

        # REX.W selects the 64-bit shift and source width.
        cpu = cpu_for(bytes.fromhex("48 0f a4 c8 08"))
        cpu.regs.update(rax=0x0123456789ABCDEF, rcx=0xFEDCBA9876543210)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x23456789ABCDEFFE)
        self.assertTrue(cpu.flags["cf"])
        self.assertFalse(cpu.flags["zf"])
        self.assertFalse(cpu.flags["sf"])
        self.assertFalse(cpu.flags["pf"])

        # The CL form masks the count and reads CL before writing a destination
        # that may itself be RCX.
        cpu = cpu_for(bytes.fromhex("0f a5 c8"))
        cpu.regs.update(rax=0x12345678, rcx=4)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x23456780)
        self.assertTrue(cpu.flags["cf"])

        # Memory destinations use the same rules and honor write permissions.
        cpu = cpu_for(bytes.fromhex("0f a4 03 04"))
        cpu.regs.update(rax=0x9ABCDEF0, rbx=0x2020)
        cpu.memory.write(0x2020, (0x12345678).to_bytes(4, "little"))
        cpu.step()
        self.assertEqual(cpu.memory.read(0x2020, 4),
                         (0x23456789).to_bytes(4, "little"))

        # A zero count leaves the destination and flags untouched but still
        # requires a writable destination.
        cpu = cpu_for(bytes.fromhex("0f a4 c8 00"))
        cpu.regs["rax"] = 0x123400000012
        cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
        original_flags = cpu.flags.copy()
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x12)
        self.assertEqual(cpu.flags, original_flags)

        cpu = cpu_for(bytes.fromhex("0f a4 03 00"))
        cpu.regs.update(rax=1, rbx=0x1000)
        cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
        original_flags = cpu.flags.copy()
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.flags, original_flags)

        # A source fault preserves the destination and flags.
        cpu = cpu_for(bytes.fromhex("0f ac 03 04"))
        cpu.regs.update(rax=0x1234, rbx=0x3000)
        cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
        original_flags = cpu.flags.copy()
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x1234)
        self.assertEqual(cpu.flags, original_flags)
        self.assertTrue(cpu.faulted)

    def test_byte_arithmetic_register_forms_and_flags(self):
        # add al,cl wraps at eight bits and preserves RAX's upper bytes.
        cpu = cpu_for(bytes.fromhex("00 c8"))
        cpu.regs.update(rax=0x11223344556677F0, rcx=0x20)
        cpu.flags.update(cf=False, of=False)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x1122334455667710)
        self.assertEqual(cpu.flags, {"cf": True, "pf": False, "zf": False,
                                     "sf": False, "of": False})

        # The opcode's bit 1 selects the register destination instead.
        cpu = cpu_for(bytes.fromhex("02 c8"))
        cpu.regs.update(rax=0xF0, rcx=0x20)
        cpu.step()
        self.assertEqual(cpu.regs["rcx"], 0x10)
        self.assertEqual(cpu.regs["rax"], 0xF0)

        # sub al,cl defines all five modeled flags from the byte result.
        cpu = cpu_for(bytes.fromhex("2a c1"))
        cpu.regs.update(rax=0x1122334455667710, rcx=0x20)
        cpu.flags.update(cf=False, of=True)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x11223344556677F0)
        self.assertEqual(cpu.flags, {"cf": True, "pf": True, "zf": False,
                                     "sf": True, "of": False})

        # cmp al,cl sets flags without writing its destination.
        cpu = cpu_for(bytes.fromhex("3a c1"))
        cpu.regs.update(rax=0x1122334455667710, rcx=0x10)
        cpu.flags.update(cf=True, of=True)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x1122334455667710)
        self.assertEqual(cpu.flags, {"cf": False, "pf": True, "zf": True,
                                     "sf": False, "of": False})

        # Every byte ALU opcode maps to its documented operation.
        for opcode, expected in (("00", 0x12), ("08", 0x0F), ("10", 0x12),
                                 ("18", 0x0C), ("20", 0x03), ("28", 0x0C),
                                 ("30", 0x0C), ("38", 0x0F)):
            with self.subTest(opcode=opcode):
                cpu = cpu_for(bytes.fromhex(opcode + " c8"))
                cpu.regs.update(rax=0x0F, rcx=0x03)
                cpu.flags.update(cf=False)
                cpu.step()
                self.assertEqual(cpu.regs["rax"], expected)

    def test_byte_immediate_forms_high_registers_and_memory(self):
        # 80 /0 adds an unsigned byte immediate and wraps at 8 bits.
        cpu = cpu_for(bytes.fromhex("80 c0 01"))
        cpu.regs["rax"] = 0x11223344556677FF
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x1122334455667700)
        self.assertEqual(cpu.flags, {"cf": True, "pf": True, "zf": True,
                                     "sf": False, "of": False})

        # 80 /2 ADC consumes the incoming carry.
        cpu = cpu_for(bytes.fromhex("80 13 7f"))
        cpu.regs["rbx"] = 0x2020
        cpu.memory.write(0x2020, b"\x00")
        cpu.flags.update(cf=True, of=False)
        cpu.step()
        self.assertEqual(cpu.memory.read(0x2020, 1), b"\x80")
        self.assertEqual(cpu.flags, {"cf": False, "pf": False, "zf": False,
                                     "sf": True, "of": True})

        # Without REX, encoding 4 selects AH; a REX prefix selects SPL.
        cpu = cpu_for(bytes.fromhex("00 e0"))
        cpu.regs["rax"] = 0x1122334455661203
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x1122334455661215)

        cpu = cpu_for(bytes.fromhex("40 00 e0"))
        cpu.regs.update(rax=0x03, rsp=0x10)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x13)

        # Memory destinations require write permission and leave flags alone
        # when the check fails.
        cpu = cpu_for(bytes.fromhex("00 03"))
        cpu.regs.update(rax=0x01, rbx=0x1000)
        cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
        original_flags = cpu.flags.copy()
        before = cpu.memory.read(0x1000, 1)
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.memory.read(0x1000, 1), before)
        self.assertEqual(cpu.flags, original_flags)

        # CMP only reads, so a readable non-writable byte is enough.
        cpu = cpu_for(bytes.fromhex("80 3b 05"))
        cpu.regs["rbx"] = 0x1000
        cpu.step()
        self.assertFalse(cpu.flags["zf"])
        self.assertFalse(cpu.flags["cf"])

    def test_byte_unary_inc_dec_and_shift_forms(self):
        # inc al preserves CF and wraps within the byte.
        cpu = cpu_for(bytes.fromhex("fe c0"))
        cpu.regs["rax"] = 0x11223344556677FF
        cpu.flags.update(cf=True, of=True)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x1122334455667700)
        self.assertEqual(cpu.flags, {"cf": True, "pf": True, "zf": True,
                                     "sf": False, "of": False})

        # dec al from the signed minimum sets OF and clears SF.
        cpu = cpu_for(bytes.fromhex("fe c8"))
        cpu.regs["rax"] = 0x1122334455667780
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x112233445566777F)
        self.assertEqual(cpu.flags, {"cf": False, "pf": False, "zf": False,
                                     "sf": False, "of": True})

        # not ah without REX, and not spl with any REX prefix.
        cpu = cpu_for(bytes.fromhex("f6 d4"))
        cpu.regs["rax"] = 0x1122334455668800
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x1122334455667700)

        cpu = cpu_for(bytes.fromhex("40 f6 d4"))
        cpu.regs.update(rax=0x80, rsp=0x1122334455667788)
        cpu.step()
        self.assertEqual(cpu.regs["rsp"], 0x1122334455667777)
        self.assertEqual(cpu.regs["rax"], 0x80)

        # neg al of the signed minimum overflows and keeps the byte value.
        cpu = cpu_for(bytes.fromhex("f6 d8"))
        cpu.regs["rax"] = 0x1122334455667780
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x1122334455667780)
        self.assertEqual(cpu.flags, {"cf": True, "pf": False, "zf": False,
                                     "sf": True, "of": True})

        # shl/shr/sar al,1 use the byte result for ZF, SF and PF.
        cpu = cpu_for(bytes.fromhex("d0 e0"))
        cpu.regs["rax"] = 0x1122334455667780
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x1122334455667700)
        self.assertEqual(cpu.flags, {"cf": True, "pf": True, "zf": True,
                                     "sf": False, "of": True})

        cpu = cpu_for(bytes.fromhex("d0 e8"))
        cpu.regs["rax"] = 1
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0)
        self.assertEqual(cpu.flags, {"cf": True, "pf": True, "zf": True,
                                     "sf": False, "of": False})

        cpu = cpu_for(bytes.fromhex("d0 f8"))
        cpu.regs["rax"] = 0x81
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0xC0)
        self.assertEqual(cpu.flags, {"cf": True, "pf": True, "zf": False,
                                     "sf": True, "of": False})

        # Byte rotates take the count from CL and keep their undefined OF when
        # the count is above one.
        cpu = cpu_for(bytes.fromhex("d2 c0"))
        cpu.regs.update(rax=0x80, rcx=1)
        cpu.flags.update(cf=False, of=False)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertTrue(cpu.flags["cf"])
        self.assertTrue(cpu.flags["of"])

        cpu = cpu_for(bytes.fromhex("c0 c8 04"))
        cpu.regs["rax"] = 0x12
        cpu.flags.update(cf=True, of=True)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x21)
        self.assertFalse(cpu.flags["cf"])
        self.assertTrue(cpu.flags["of"])

        cpu = cpu_for(bytes.fromhex("c0 d0 01"))
        cpu.regs["rax"] = 0x80
        cpu.flags.update(cf=False, of=False)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0)
        self.assertTrue(cpu.flags["cf"])
        self.assertTrue(cpu.flags["of"])

        # A shift count at or above the operand size has an undefined result;
        # the runtime uses zero and preserves the incoming CF.
        cpu = cpu_for(bytes.fromhex("c0 e0 08"))
        cpu.regs["rax"] = 0xFF
        cpu.flags.update(cf=True, of=True)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0)
        self.assertEqual(cpu.flags, {"cf": True, "pf": True, "zf": True,
                                     "sf": False, "of": True})

        # Byte memory forms honor permissions and never touch flags first.
        cpu = cpu_for(bytes.fromhex("fe 03"))
        cpu.regs["rbx"] = 0x2020
        cpu.memory.write(0x2020, b"\x7f")
        cpu.step()
        self.assertEqual(cpu.memory.read(0x2020, 1), b"\x80")
        self.assertTrue(cpu.flags["of"])

        cpu = cpu_for(bytes.fromhex("f6 13"))
        cpu.regs["rbx"] = 0x2020
        cpu.memory.write(0x2020, b"\x0f")
        cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
        original_flags = cpu.flags.copy()
        cpu.step()
        self.assertEqual(cpu.memory.read(0x2020, 1), b"\xf0")
        self.assertEqual(cpu.flags, original_flags)

        cpu = cpu_for(bytes.fromhex("d0 23"))
        cpu.regs["rbx"] = 0x1000
        cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
        original_flags = cpu.flags.copy()
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.flags, original_flags)

    def test_ud2_and_int3_are_terminal_traps(self):
        # UD2 and INT3 request architecturally defined traps. This runtime has
        # no exception delivery, so they latch the CPU as terminally faulted.
        for code, trap in (("0f 0b", InvalidOpcodeTrap), ("cc", BreakpointTrap)):
            with self.subTest(code=code, trap=trap.__name__):
                cpu = cpu_for(bytes.fromhex(code))
                with self.assertRaises(trap) as raised:
                    cpu.step()
                self.assertTrue(cpu.faulted)
                self.assertIs(cpu.fault, raised.exception)
                with self.assertRaises(CPUFaulted):
                    cpu.step()

        # The trap errors remain distinct from a decode failure.
        self.assertFalse(issubclass(InvalidOpcodeTrap, UnsupportedInstruction))
        self.assertFalse(issubclass(BreakpointTrap, UnsupportedInstruction))

    def test_pause_and_register_fence_hints_are_no_ops(self):
        for code in ("f3 90", "66 90", "0f ae e8", "0f ae f0", "0f ae f8"):
            with self.subTest(code=code):
                raw = bytes.fromhex(code + " f4")
                cpu = cpu_for(raw)
                cpu.regs.update(rax=0x1234, rbx=0x5678, rsp=0x2100)
                cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
                registers, flags = cpu.regs.copy(), cpu.flags.copy()
                self.assertEqual(cpu.run(), 2)
                self.assertEqual(cpu.regs, registers)
                self.assertEqual(cpu.flags, flags)
                self.assertTrue(cpu.halted)

        # Memory-form fences and CLFLUSH decode their address without
        # accessing it; register forms must use the canonical rm=0 encoding.
        for code in ("0f ae 28", "0f ae 30", "0f ae 38"):
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code + " f4"))
                cpu.regs["rax"] = 0x2000
                cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
                registers, flags = cpu.regs.copy(), cpu.flags.copy()
                self.assertEqual(cpu.run(), 2)
                self.assertEqual(cpu.regs, registers)
                self.assertEqual(cpu.flags, flags)

        for code in ("0f ae c0", "0f ae e9"):
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code))
                with self.assertRaises(UnsupportedInstruction):
                    cpu.step()

    def test_cmpxchg_and_xadd_register_and_memory_forms(self):
        # cmpxchg ecx,edx stores EDX when EAX equals ECX.
        cpu = cpu_for(bytes.fromhex("0f b1 d1"))
        cpu.regs.update(rax=1, rcx=1, rdx=0x1234)
        cpu.step()
        self.assertEqual(cpu.regs["rcx"], 0x1234)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual(cpu.flags, {"cf": False, "pf": True, "zf": True,
                                     "sf": False, "of": False})

        # On mismatch the destination is loaded into the accumulator and the
        # flags reflect accumulator minus destination.
        cpu = cpu_for(bytes.fromhex("0f b1 d1"))
        cpu.regs.update(rax=1, rcx=0, rdx=0x1234)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0)
        self.assertEqual(cpu.regs["rcx"], 0)
        self.assertEqual(cpu.flags, {"cf": False, "pf": False, "zf": False,
                                     "sf": False, "of": False})

        # REX.W selects a 64-bit destination and keeps the written value intact.
        cpu = cpu_for(bytes.fromhex("48 0f b1 d1"))
        cpu.regs.update(rax=0x1122334455667788, rcx=0x1122334455667788,
                        rdx=0xAABBCCDDEEFF0011)
        cpu.step()
        self.assertEqual(cpu.regs["rcx"], 0xAABBCCDDEEFF0011)
        self.assertTrue(cpu.flags["zf"])
        self.assertTrue(cpu.flags["pf"])

        # The byte form compares AL with AH. On equality AH receives DL.
        cpu = cpu_for(bytes.fromhex("0f b0 d4"))
        cpu.regs.update(rax=0x1122334455668888, rdx=0x99)
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x1122334455669988)
        self.assertTrue(cpu.flags["zf"])

        cpu = cpu_for(bytes.fromhex("0f b0 d4"))
        cpu.regs.update(rax=0x1122334455667788, rdx=0x11)
        cpu.step()
        # AL != AH, so AL receives AH (0x77) and flags come from 0x88 - 0x77.
        self.assertEqual(cpu.regs["rax"], 0x1122334455667777)
        self.assertFalse(cpu.flags["zf"])
        self.assertTrue(cpu.flags["pf"])

        # A memory destination is always checked for write permission.
        for code in ("0f b1 13 90", "0f c1 13 90"):
            with self.subTest(code=code):
                raw = bytes.fromhex(code)
                cpu = cpu_for(raw)
                cpu.regs.update(rax=0, rbx=0x1000, rdx=1)
                cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
                original_flags = cpu.flags.copy()
                before = cpu.memory.read(0x1000, len(raw))
                with self.assertRaises(MemoryFault):
                    cpu.step()
                self.assertEqual(cpu.memory.read(0x1000, len(raw)), before)
                self.assertEqual(cpu.flags, original_flags)

        # xadd ecx,edx stores the sum and returns the old destination in EDX.
        cpu = cpu_for(bytes.fromhex("0f c1 d1"))
        cpu.regs.update(rcx=5, rdx=7)
        cpu.step()
        self.assertEqual(cpu.regs["rcx"], 12)
        self.assertEqual(cpu.regs["rdx"], 5)
        self.assertEqual(cpu.flags, {"cf": False, "pf": True, "zf": False,
                                     "sf": False, "of": False})

        # The 64-bit form keeps the full width, and the byte form uses CL/DL.
        cpu = cpu_for(bytes.fromhex("48 0f c1 d1"))
        cpu.regs.update(rcx=0xFFFFFFFFFFFFFFFF, rdx=2)
        cpu.step()
        self.assertEqual(cpu.regs["rcx"], 1)
        self.assertEqual(cpu.regs["rdx"], 0xFFFFFFFFFFFFFFFF)
        self.assertTrue(cpu.flags["cf"])

        cpu = cpu_for(bytes.fromhex("0f c0 d1"))
        cpu.regs.update(rcx=0x10, rdx=0x20)
        cpu.step()
        self.assertEqual(cpu.regs["rcx"], 0x30)
        self.assertEqual(cpu.regs["rdx"], 0x10)
        self.assertTrue(cpu.flags["pf"])

        # xadd eax,eax exchanges with itself, so the register keeps its old
        # value while the flags reflect the doubled sum.
        cpu = cpu_for(bytes.fromhex("0f c1 c0"))
        cpu.regs["rax"] = 5
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 5)
        self.assertTrue(cpu.flags["pf"])
        self.assertFalse(cpu.flags["zf"])

        # A memory destination is updated from its old value.
        cpu = cpu_for(bytes.fromhex("0f c1 13"))
        cpu.memory.write(0x2020, (5).to_bytes(4, "little"))
        cpu.regs.update(rbx=0x2020, rdx=7)
        cpu.step()
        self.assertEqual(cpu.memory.read(0x2020, 4), (12).to_bytes(4, "little"))
        self.assertEqual(cpu.regs["rdx"], 5)

    def test_bit_test_and_modify_register_and_memory_forms(self):
        # BT only defines CF; every other modeled flag is preserved.
        cpu = cpu_for(bytes.fromhex("0f a3 c8"))
        cpu.regs.update(rax=0x80000000, rcx=31)
        cpu.flags.update(cf=False, pf=True, zf=True, sf=True, of=True)
        cpu.step()
        self.assertEqual(cpu.flags, {"cf": True, "pf": True, "zf": True,
                                     "sf": True, "of": True})

        # A register destination masks the offset to the operand size.
        cpu = cpu_for(bytes.fromhex("0f a3 c8"))
        cpu.regs.update(rax=0x80000000, rcx=63)
        cpu.step()
        self.assertTrue(cpu.flags["cf"])

        cpu = cpu_for(bytes.fromhex("0f a3 c8"))
        cpu.regs.update(rax=1, rcx=32)
        cpu.step()
        self.assertTrue(cpu.flags["cf"])

        # BTS/BTR/BTC set, clear and toggle the selected bit.
        for code, initial, offset, expected, carry in (
            ("0f ab c8", 0, 5, 0x20, False),
            ("0f b3 c8", 0xFFFFFFFF, 0, 0xFFFFFFFE, True),
            ("0f bb c8", 1, 0, 0, True),
        ):
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code))
                cpu.regs.update(rax=initial, rcx=offset)
                cpu.step()
                self.assertEqual(cpu.regs["rax"], expected)
                self.assertEqual(cpu.flags["cf"], carry)

        # REX.W selects the 64-bit form and full-width bit positions.
        cpu = cpu_for(bytes.fromhex("48 0f a3 c8"))
        cpu.regs.update(rax=1 << 63, rcx=63)
        cpu.step()
        self.assertTrue(cpu.flags["cf"])

        # The imm8 forms select the operation in the ModRM reg field.
        cpu = cpu_for(bytes.fromhex("0f ba e8 07"))
        cpu.regs["rax"] = 0
        cpu.step()
        self.assertEqual(cpu.regs["rax"], 0x80)
        self.assertFalse(cpu.flags["cf"])

        cpu = cpu_for(bytes.fromhex("0f ba c0 01"))
        with self.assertRaises(UnsupportedInstruction):
            cpu.step()

        # A memory operand is a bit string: offset 32 selects bit 0 of the
        # next 32-bit word.
        cpu = cpu_for(bytes.fromhex("0f a3 0b"))
        cpu.regs.update(rbx=0x2000, rcx=32)
        cpu.memory.write(0x2004, (1).to_bytes(4, "little"))
        cpu.step()
        self.assertTrue(cpu.flags["cf"])

        # Negative offsets address earlier words of the same bit string.
        cpu = cpu_for(bytes.fromhex("0f a3 0b"))
        cpu.regs.update(rbx=0x2008, rcx=0xFFFFFFFF)
        cpu.memory.write(0x2004, (0x80000000).to_bytes(4, "little"))
        cpu.step()
        self.assertTrue(cpu.flags["cf"])

        cpu = cpu_for(bytes.fromhex("0f ab 0b"))
        cpu.regs.update(rbx=0x2008, rcx=0xFFFFFFFF)
        cpu.step()
        self.assertEqual(cpu.memory.read(0x2004, 4),
                         (0x80000000).to_bytes(4, "little"))

        # BT reads a non-writable operand, while BTS needs write permission and
        # leaves CF untouched when the check fails.
        cpu = cpu_for(bytes.fromhex("0f a3 0b 90"))
        cpu.regs.update(rbx=0x1000, rcx=0)
        cpu.step()
        self.assertFalse(cpu.faulted)

        cpu = cpu_for(bytes.fromhex("0f ab 0b 90"))
        cpu.regs.update(rbx=0x1000, rcx=0)
        cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
        original_flags = cpu.flags.copy()
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.flags, original_flags)

    def test_cld_std_and_direction_flag_visibility(self):
        cpu = cpu_for(bytes.fromhex("fd 9c f4"))
        cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
        cpu.run()
        self.assertTrue(cpu.df)
        self.assertEqual(
            int.from_bytes(cpu.memory.read(0x20F8, 8), "little"), 0xCC7
        )

        cpu = cpu_for(bytes.fromhex("fd fc f4"))
        cpu.run()
        self.assertFalse(cpu.df)

        # LAHF/SAHF do not carry DF.
        cpu = cpu_for(bytes.fromhex("fd 9e 9f f4"))
        cpu.run()
        self.assertTrue(cpu.df)

        # POPFQ updates DF from bit 10.
        cpu = cpu_for(bytes.fromhex("9d f4"))
        cpu.regs["rsp"] = 0x2080
        cpu.memory.write(0x2080, (1 << 10).to_bytes(8, "little"))
        cpu.run()
        self.assertTrue(cpu.df)

    def test_string_move_store_and_load_forms(self):
        # movsb copies one byte and advances both pointers.
        cpu = cpu_for(bytes.fromhex("a4 f4"))
        cpu.regs.update(rsi=0x2000, rdi=0x2010)
        cpu.memory.write(0x2000, b"AB")
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2010, 1), b"A")
        self.assertEqual(cpu.regs["rsi"], 0x2001)
        self.assertEqual(cpu.regs["rdi"], 0x2011)

        # REX.W selects the eight-byte MOVS form.
        cpu = cpu_for(bytes.fromhex("48 a5 f4"))
        cpu.regs.update(rsi=0x2000, rdi=0x2020)
        cpu.memory.write(0x2000, (0x1122334455667788).to_bytes(8, "little"))
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2020, 8),
                         (0x1122334455667788).to_bytes(8, "little"))
        self.assertEqual((cpu.regs["rsi"], cpu.regs["rdi"]), (0x2008, 0x2028))

        # stosd writes EAX and advances RDI; stosb writes AL only.
        cpu = cpu_for(bytes.fromhex("ab f4"))
        cpu.regs.update(rax=0x1122334455667788, rdi=0x2020)
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2020, 4), bytes.fromhex("88 77 66 55"))
        self.assertEqual(cpu.regs["rdi"], 0x2024)

        cpu = cpu_for(bytes.fromhex("aa f4"))
        cpu.regs.update(rax=0x1122334455667788, rdi=0x2020)
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2020, 1), b"\x88")

        # lodsb preserves RAX's upper bytes, while lodsd zero-extends EAX.
        cpu = cpu_for(bytes.fromhex("ac f4"))
        cpu.regs.update(rax=0x1122334455667788, rsi=0x2000)
        cpu.memory.write(0x2000, b"\x99")
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x1122334455667799)
        self.assertEqual(cpu.regs["rsi"], 0x2001)

        cpu = cpu_for(bytes.fromhex("ad f4"))
        cpu.regs.update(rax=0x1122334455667788, rsi=0x2000)
        cpu.memory.write(0x2000, (0x99AABBCC).to_bytes(4, "little"))
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x99AABBCC)
        self.assertEqual(cpu.regs["rsi"], 0x2004)

    def test_string_scan_and_compare_flags(self):
        # scasb compares AL with [RDI] and advances RDI.
        cpu = cpu_for(bytes.fromhex("ae f4"))
        cpu.regs.update(rax=0x41, rdi=0x2000)
        cpu.memory.write(0x2000, b"AB")
        cpu.run()
        self.assertTrue(cpu.flags["zf"])
        self.assertFalse(cpu.flags["cf"])
        self.assertEqual(cpu.regs["rdi"], 0x2001)

        cpu = cpu_for(bytes.fromhex("ae f4"))
        cpu.regs.update(rax=0x41, rdi=0x2000)
        cpu.memory.write(0x2000, b"B")
        cpu.run()
        self.assertFalse(cpu.flags["zf"])
        self.assertTrue(cpu.flags["cf"])
        self.assertTrue(cpu.flags["sf"])
        self.assertTrue(cpu.flags["pf"])
        self.assertFalse(cpu.flags["of"])

        # cmpsb compares [RSI] with [RDI] and advances both pointers.
        cpu = cpu_for(bytes.fromhex("a6 f4"))
        cpu.regs.update(rsi=0x2000, rdi=0x2010)
        cpu.memory.write(0x2000, b"\x01")
        cpu.memory.write(0x2010, b"\x02")
        cpu.run()
        self.assertTrue(cpu.flags["cf"])
        self.assertFalse(cpu.flags["zf"])
        self.assertEqual((cpu.regs["rsi"], cpu.regs["rdi"]), (0x2001, 0x2011))

        # REX.W compares eight-byte elements.
        cpu = cpu_for(bytes.fromhex("48 a7 f4"))
        cpu.regs.update(rsi=0x2000, rdi=0x2020)
        cpu.memory.write(0x2000, (5).to_bytes(8, "little"))
        cpu.memory.write(0x2020, (5).to_bytes(8, "little"))
        cpu.run()
        self.assertTrue(cpu.flags["zf"])
        self.assertEqual((cpu.regs["rsi"], cpu.regs["rdi"]), (0x2008, 0x2028))

    def test_rep_string_operations_and_bounds(self):
        # rep movsb repeats one element per step until RCX reaches zero.
        cpu = cpu_for(bytes.fromhex("f3 a4 f4"))
        cpu.regs.update(rsi=0x2000, rdi=0x2010, rcx=3)
        cpu.memory.write(0x2000, b"abcd")
        self.assertEqual(cpu.run(), 4)
        self.assertEqual(cpu.memory.read(0x2010, 4), b"abc\x00")
        self.assertEqual(cpu.regs["rcx"], 0)
        self.assertEqual((cpu.regs["rsi"], cpu.regs["rdi"]), (0x2003, 0x2013))

        # rep stosb fills with AL.
        cpu = cpu_for(bytes.fromhex("f3 aa f4"))
        cpu.regs.update(rax=0x41, rdi=0x2020, rcx=4)
        self.assertEqual(cpu.run(), 5)
        self.assertEqual(cpu.memory.read(0x2020, 4), b"AAAA")
        self.assertEqual(cpu.regs["rcx"], 0)

        # repne scasb stops after the matching byte.
        cpu = cpu_for(bytes.fromhex("f2 ae f4"))
        cpu.regs.update(rax=0, rdi=0x2000, rcx=0x100)
        cpu.memory.write(0x2000, b"abc\x00def")
        self.assertEqual(cpu.run(), 5)
        self.assertTrue(cpu.flags["zf"])
        self.assertEqual(cpu.regs["rcx"], 0xFC)
        self.assertEqual(cpu.regs["rdi"], 0x2004)

        # repe cmpsb stops at the first mismatch.
        cpu = cpu_for(bytes.fromhex("f3 a6 f4"))
        cpu.regs.update(rsi=0x2000, rdi=0x2010, rcx=4)
        cpu.memory.write(0x2000, b"abcd")
        cpu.memory.write(0x2010, b"abXd")
        self.assertEqual(cpu.run(), 4)
        self.assertFalse(cpu.flags["zf"])
        self.assertEqual(cpu.regs["rcx"], 1)
        self.assertEqual((cpu.regs["rsi"], cpu.regs["rdi"]), (0x2003, 0x2013))

        # A zero REP count performs no memory access at all.
        cpu = cpu_for(bytes.fromhex("f3 a4 f4"))
        cpu.regs.update(rsi=0x5000, rdi=0x6000, rcx=0)
        self.assertEqual(cpu.run(), 2)
        self.assertFalse(cpu.faulted)

        # One element per step keeps a large repetition bounded by max_steps.
        cpu = cpu_for(bytes.fromhex("f3 a4"))
        cpu.regs.update(rsi=0x2000, rdi=0x2040, rcx=1000)
        with self.assertRaises(StepLimitExceeded):
            cpu.run(5)
        self.assertEqual(cpu.regs["rcx"], 995)

    def test_string_direction_faults_and_prefix_validation(self):
        # STD reverses the pointer update direction.
        cpu = cpu_for(bytes.fromhex("fd f3 a4 f4"))
        cpu.regs.update(rsi=0x2002, rdi=0x2012, rcx=3)
        cpu.memory.write(0x2000, b"xyz")
        self.assertEqual(cpu.run(), 5)
        self.assertEqual(cpu.memory.read(0x2010, 3), b"xyz")
        self.assertEqual((cpu.regs["rsi"], cpu.regs["rdi"]), (0x1FFF, 0x200F))

        # A faulting source is read before the destination write or pointer
        # updates, so those stay unchanged.
        cpu = cpu_for(bytes.fromhex("a4"))
        cpu.regs.update(rsi=0x5000, rdi=0x2000, rcx=1)
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.regs["rdi"], 0x2000)
        self.assertTrue(cpu.faulted)

        # Word-sized string forms and undefined REPNE combinations are rejected.
        for code in ("66 a5", "f2 a4"):
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code))
                with self.assertRaises(UnsupportedInstruction):
                    cpu.step()

    def test_sse2_aligned_and_unaligned_moves(self):
        value = bytes(range(16))
        cpu = cpu_for(bytes.fromhex("0f 28 03 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2000, value)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], int.from_bytes(value, "little"))

        cpu = cpu_for(bytes.fromhex("0f 29 03 f4"))
        cpu.regs["rbx"] = 0x2020
        cpu.xmm["xmm0"] = int.from_bytes(value, "little")
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2020, 16), value)

        # Aligned forms reject an unaligned address without changing state.
        for code in ("0f 28 43 01", "0f 29 43 01"):
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code))
                cpu.regs["rbx"] = 0x2000
                cpu.xmm["xmm0"] = 42
                with self.assertRaisesRegex(MemoryFault, "unaligned"):
                    cpu.step()
                self.assertEqual(cpu.xmm["xmm0"], 42)

        # MOVUPS accepts unaligned addresses in both directions.
        cpu = cpu_for(bytes.fromhex("0f 10 43 01 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2001, value)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], int.from_bytes(value, "little"))

        cpu = cpu_for(bytes.fromhex("0f 11 43 11 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.xmm["xmm0"] = int.from_bytes(value, "little")
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2011, 16), value)

    def test_sse2_movd_movq_and_byte_shifts(self):
        # MOVD zero-extends a 32-bit source into the XMM register.
        cpu = cpu_for(bytes.fromhex("66 0f 6e c1 f4"))
        cpu.regs["rcx"] = 0x1122334455667788
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], 0x55667788)

        # REX.W moves a full 64-bit value.
        cpu = cpu_for(bytes.fromhex("66 48 0f 6e c1 f4"))
        cpu.regs["rcx"] = 0x1122334455667788
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], 0x1122334455667788)

        # The store form only writes the low 32 or 64 bits and zero-extends
        # the general-purpose register destination.
        cpu = cpu_for(bytes.fromhex("66 0f 7e c8 f4"))
        cpu.xmm["xmm1"] = 0x1122334455667788
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x55667788)

        cpu = cpu_for(bytes.fromhex("66 48 0f 7e c8 f4"))
        cpu.xmm["xmm1"] = 0x1122334455667788
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x1122334455667788)

        # Memory forms need no 16-byte alignment.
        cpu = cpu_for(bytes.fromhex("66 0f 6e 03 f4"))
        cpu.regs["rbx"] = 0x2001
        cpu.memory.write(0x2001, (0xDEADBEEF).to_bytes(4, "little"))
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], 0xDEADBEEF)

        cpu = cpu_for(bytes.fromhex("66 0f 7e 0b f4"))
        cpu.regs["rbx"] = 0x2001
        cpu.xmm["xmm1"] = 0x1122334455667788
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2001, 4), bytes.fromhex("88 77 66 55"))

        # PSRLDQ/PSLLDQ shift the whole 128-bit register by whole bytes.
        value = int.from_bytes(bytes(range(16)), "little")
        cpu = cpu_for(bytes.fromhex("66 0f 73 db 04 f4"))
        cpu.xmm["xmm3"] = value
        cpu.run()
        self.assertEqual(cpu.xmm["xmm3"], value >> 32)

        cpu = cpu_for(bytes.fromhex("66 0f 73 fb 02 f4"))
        cpu.xmm["xmm3"] = value
        cpu.run()
        self.assertEqual(cpu.xmm["xmm3"], (value << 16) & ((1 << 128) - 1))

        cpu = cpu_for(bytes.fromhex("66 0f 73 db 10 f4"))
        cpu.xmm["xmm3"] = value
        cpu.run()
        self.assertEqual(cpu.xmm["xmm3"], 0)

        cpu = cpu_for(bytes.fromhex("66 0f 73 c3 04"))
        with self.assertRaises(UnsupportedInstruction):
            cpu.step()

    def test_sse2_packed_integer_operations(self):
        def lanes(*dwords):
            return sum((value & 0xFFFFFFFF) << (32 * index)
                       for index, value in enumerate(dwords))

        target = lanes(1, 2, 3, 4)
        source = lanes(10, 20, 30, 40)
        cases = (
            ("66 0f fe c1", "add", lanes(11, 22, 33, 44)),
            ("66 0f fa c1", "sub", lanes(-9, -18, -27, -36)),
        )
        for code, _name, expected in cases:
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code))
                cpu.xmm.update({"xmm0": target, "xmm1": source})
                cpu.step()
                self.assertEqual(cpu.xmm["xmm0"], expected)

        # Byte lanes wrap independently.
        cpu = cpu_for(bytes.fromhex("66 0f fc c1"))
        cpu.xmm["xmm0"] = int.from_bytes(bytes([0xFF] * 16), "little")
        cpu.xmm["xmm1"] = int.from_bytes(bytes([1] * 16), "little")
        cpu.step()
        self.assertEqual(cpu.xmm["xmm0"], 0)

        # Logical operations work on the full register.
        def repeat(dword):
            return sum(dword << (32 * index) for index in range(4))

        for code, expected in (
            ("66 0f db c1", repeat(0x0F0F0000)),
            ("66 0f df c1", repeat(0xF0F00000)),
            ("66 0f eb c1", repeat(0xFFFF0F0F)),
        ):
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code))
                cpu.xmm["xmm0"] = repeat(0x0F0F0F0F)
                cpu.xmm["xmm1"] = repeat(0xFFFF0000)
                cpu.step()
                self.assertEqual(cpu.xmm["xmm0"], expected)

        # PCMPEQD produces an all-ones mask per matching dword lane.
        cpu = cpu_for(bytes.fromhex("66 0f 76 c1"))
        cpu.xmm["xmm0"] = lanes(1, 2, 3, 4)
        cpu.xmm["xmm1"] = lanes(1, 9, 3, 8)
        cpu.step()
        self.assertEqual(cpu.xmm["xmm0"], lanes(0xFFFFFFFF, 0, 0xFFFFFFFF, 0))

        # PSHUFD reverses the four dword lanes with immediate 0x1B.
        cpu = cpu_for(bytes.fromhex("66 0f 70 c1 1b"))
        cpu.xmm["xmm1"] = lanes(0x03020100, 0x07060504, 0x0B0A0908, 0x0F0E0D0C)
        cpu.step()
        self.assertEqual(cpu.xmm["xmm0"], lanes(0x0F0E0D0C, 0x0B0A0908,
                                                 0x07060504, 0x03020100))

        # Integer SSE2 operations also accept unaligned memory operands.
        cpu = cpu_for(bytes.fromhex("66 0f db 43 01 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.xmm["xmm0"] = 0xFFFF0000FFFF0000
        cpu.memory.write(0x2001,
                         (0x0F0F0F0F0F0F0F0F0F0F0F0F0F0F0F0F).to_bytes(16, "little"))
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], 0x0F0F00000F0F0000)

    def test_sse2_packing_unpacking_and_lane_shifts(self):
        def words(*values):
            return sum((value & 0xFFFF) << (16 * index)
                       for index, value in enumerate(values))

        def bytes16(*values):
            return int.from_bytes(bytes(value & 0xFF for value in values), "little")

        # PACKUSWB clamps signed 16-bit lanes to unsigned bytes.
        cpu = cpu_for(bytes.fromhex("66 0f 67 c1"))
        cpu.xmm["xmm0"] = words(1, -1, 300, 2, 3, 4, 5, 6)
        cpu.xmm["xmm1"] = words(7, 8, 9, 10, 11, 12, 13, 14)
        cpu.step()
        self.assertEqual(cpu.xmm["xmm0"],
                         bytes16(1, 0, 255, 2, 3, 4, 5, 6,
                                 7, 8, 9, 10, 11, 12, 13, 14))

        # PACKSSWB clamps to the signed byte range instead.
        cpu = cpu_for(bytes.fromhex("66 0f 63 c1"))
        cpu.xmm["xmm0"] = words(-200, -1, 0, 200, 0, 0, 0, 0)
        cpu.xmm["xmm1"] = 0
        cpu.step()
        self.assertEqual(cpu.xmm["xmm0"],
                         bytes16(0x80, 0xFF, 0, 0x7F, 0, 0, 0, 0,
                                 0, 0, 0, 0, 0, 0, 0, 0))

        # PACKSSDW packs 32-bit lanes into saturated 16-bit lanes.
        cpu = cpu_for(bytes.fromhex("66 0f 6b c1"))
        cpu.xmm["xmm0"] = sum((value & 0xFFFFFFFF) << (32 * index)
                              for index, value in enumerate((-100000, 100000, 5, -5)))
        cpu.xmm["xmm1"] = 0
        cpu.step()
        self.assertEqual(cpu.xmm["xmm0"],
                         words(0x8000, 0x7FFF, 5, 0xFFFB, 0, 0, 0, 0))

        # PUNPCKLBW interleaves the low eight bytes of both operands.
        source = bytes(range(0xA0, 0xB0))
        cpu = cpu_for(bytes.fromhex("66 0f 60 c1"))
        cpu.xmm["xmm0"] = int.from_bytes(bytes(range(16)), "little")
        cpu.xmm["xmm1"] = int.from_bytes(source, "little")
        cpu.step()
        expected = bytes(value for pair in zip(range(8), range(0xA0, 0xA8))
                         for value in pair)
        self.assertEqual(cpu.xmm["xmm0"], int.from_bytes(expected, "little"))

        # PUNPCKHBW uses the high halves instead.
        cpu = cpu_for(bytes.fromhex("66 0f 68 c1"))
        cpu.xmm["xmm0"] = int.from_bytes(bytes(range(16)), "little")
        cpu.xmm["xmm1"] = int.from_bytes(source, "little")
        cpu.step()
        expected = bytes(value for pair in zip(range(8, 16), range(0xA8, 0xB0))
                         for value in pair)
        self.assertEqual(cpu.xmm["xmm0"], int.from_bytes(expected, "little"))

        # PMULLW keeps the low half of each signed product.
        cpu = cpu_for(bytes.fromhex("66 0f d5 c1"))
        cpu.xmm["xmm0"] = words(-2, 3, 0, 0, 0, 0, 0, 0)
        cpu.xmm["xmm1"] = words(5, 4, 0, 0, 0, 0, 0, 0)
        cpu.step()
        self.assertEqual(cpu.xmm["xmm0"], words(-10, 12, 0, 0, 0, 0, 0, 0))

        # PMULHW and PMULHUW keep the signed and unsigned high halves.
        cpu = cpu_for(bytes.fromhex("66 0f e5 c1"))
        cpu.xmm["xmm0"] = words(0x4000, 0x4000, 0, 0, 0, 0, 0, 0)
        cpu.xmm["xmm1"] = words(4, 4, 0, 0, 0, 0, 0, 0)
        cpu.step()
        self.assertEqual(cpu.xmm["xmm0"], words(1, 1, 0, 0, 0, 0, 0, 0))

        cpu = cpu_for(bytes.fromhex("66 0f e4 c1"))
        cpu.xmm["xmm0"] = words(0xFFFF, 0, 0, 0, 0, 0, 0, 0)
        cpu.xmm["xmm1"] = words(0xFFFF, 0, 0, 0, 0, 0, 0, 0)
        cpu.step()
        self.assertEqual(cpu.xmm["xmm0"], words(0xFFFE, 0, 0, 0, 0, 0, 0, 0))

        # PSRLW/PSRAW/PSLLD/PSRLQ shift each lane independently.
        cpu = cpu_for(bytes.fromhex("66 0f 71 d3 04"))
        cpu.xmm["xmm3"] = words(0x8421, 0x1234, 0xFFFF, 0)
        cpu.step()
        self.assertEqual(cpu.xmm["xmm3"], words(0x0842, 0x0123, 0x0FFF, 0))

        cpu = cpu_for(bytes.fromhex("66 0f 71 e3 04"))
        cpu.xmm["xmm3"] = words(0xFFF0, 0x7FFF, 0, 0)
        cpu.step()
        self.assertEqual(cpu.xmm["xmm3"], words(0xFFFF, 0x07FF, 0, 0))

        cpu = cpu_for(bytes.fromhex("66 0f 72 f3 04"))
        cpu.xmm["xmm3"] = sum((value & 0xFFFFFFFF) << (32 * index)
                              for index, value in enumerate((1, 2, 3, 4)))
        cpu.step()
        self.assertEqual(cpu.xmm["xmm3"],
                         sum((value << 4) << (32 * index)
                             for index, value in enumerate((1, 2, 3, 4))))

        cpu = cpu_for(bytes.fromhex("66 0f 73 d3 08"))
        cpu.xmm["xmm3"] = sum((value & 0xFFFFFFFFFFFFFFFF) << (64 * index)
                             for index, value in enumerate((0x1122334455667788, 0x99)))
        cpu.step()
        self.assertEqual(cpu.xmm["xmm3"],
                         sum((value & 0xFFFFFFFFFFFFFFFF) << (64 * index)
                             for index, value in enumerate((0x0011223344556677, 0))))

        cpu = cpu_for(bytes.fromhex("66 0f 73 e3 04"))
        with self.assertRaises(UnsupportedInstruction):
            cpu.step()

    def test_sse2_bitwise_operations_without_operand_size_prefix(self):
        target = 0x0F0F0F0F0F0F0F0F0F0F0F0F0F0F0F0F
        source = 0xF0F0F0F0F0F0F0F0F0F0F0F0F0F0F0F0
        for code, expected in (("0f 54 c1", 0),
                               ("0f 55 c1", source),
                               ("0f 56 c1", target | source),
                               ("0f 57 c1", target ^ source)):
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code))
                cpu.xmm.update({"xmm0": target, "xmm1": source})
                cpu.step()
                self.assertEqual(cpu.xmm["xmm0"], expected)

    def test_accumulator_immediate_forms(self):
        # add eax,1 wraps at 32 bits and zero-extends RAX.
        cpu = cpu_for(bytes.fromhex("05 01 00 00 00 f4"))
        cpu.regs["rax"] = 0x11223344FFFFFFFF
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0)
        self.assertTrue(cpu.flags["cf"])
        self.assertTrue(cpu.flags["zf"])

        # REX.W sign-extends the immediate before the 64-bit addition.
        cpu = cpu_for(bytes.fromhex("48 05 00 00 00 80 f4"))
        cpu.regs["rax"] = 0x80000000
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0)
        self.assertTrue(cpu.flags["cf"])

        # sub eax,1 borrows from zero.
        cpu = cpu_for(bytes.fromhex("2d 01 00 00 00 f4"))
        cpu.regs["rax"] = 0
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0xFFFFFFFF)
        self.assertTrue(cpu.flags["cf"])
        self.assertTrue(cpu.flags["sf"])

        # cmp eax,42 only changes flags.
        cpu = cpu_for(bytes.fromhex("3d 2a 00 00 00 f4"))
        cpu.regs["rax"] = 42
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 42)
        self.assertTrue(cpu.flags["zf"])

        # and eax,0x0F0F0F0F clears the upper bits and both carry flags.
        cpu = cpu_for(bytes.fromhex("25 0f 0f 0f 0f f4"))
        cpu.regs["rax"] = 0xFFFFFFFF0F0F0F0F
        cpu.flags.update(cf=True, of=True)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x0F0F0F0F)
        self.assertFalse(cpu.flags["cf"])
        self.assertFalse(cpu.flags["of"])

        # Byte accumulator forms preserve RAX's upper bytes.
        cpu = cpu_for(bytes.fromhex("04 01 f4"))
        cpu.regs["rax"] = 0x11223344556677FF
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x1122334455667700)
        self.assertTrue(cpu.flags["cf"])

        cpu = cpu_for(bytes.fromhex("3c 05 f4"))
        cpu.regs["rax"] = 5
        cpu.run()
        self.assertTrue(cpu.flags["zf"])

    def test_sse_scalar_and_half_register_moves(self):
        full = 0x112233445566778899AABBCCDDEEFF00
        low64 = full & ((1 << 64) - 1)
        high64 = full >> 64

        # MOVSS from memory clears the upper 96 bits.
        cpu = cpu_for(bytes.fromhex("f3 0f 10 03 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2000, bytes.fromhex("11 22 33 44"))
        cpu.xmm["xmm0"] = full
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], 0x44332211)

        # MOVSS register-to-register only replaces the low 32 bits.
        cpu = cpu_for(bytes.fromhex("f3 0f 10 c1 f4"))
        cpu.xmm.update({"xmm0": (1 << 128) - 1, "xmm1": full})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         ((1 << 128) - 1) & ~0xFFFFFFFF | (full & 0xFFFFFFFF))

        # MOVSS stores only four bytes.
        cpu = cpu_for(bytes.fromhex("f3 0f 11 0b f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.xmm["xmm1"] = full
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2000, 4),
                         (low64 & 0xFFFFFFFF).to_bytes(4, "little"))

        # MOVSD from memory clears the upper 64 bits; register moves merge.
        cpu = cpu_for(bytes.fromhex("f2 0f 10 03 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2000, (0x0123456789ABCDEF).to_bytes(8, "little"))
        cpu.xmm["xmm0"] = full
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], 0x0123456789ABCDEF)

        cpu = cpu_for(bytes.fromhex("f2 0f 10 c1 f4"))
        cpu.xmm.update({"xmm0": (1 << 128) - 1, "xmm1": full})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         (((1 << 128) - 1) & ~((1 << 64) - 1)) | low64)

        cpu = cpu_for(bytes.fromhex("f2 0f 11 0b f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.xmm["xmm1"] = full
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2000, 8), low64.to_bytes(8, "little"))

        # MOVAPD/MOVUPD move whole registers with the expected alignment.
        cpu = cpu_for(bytes.fromhex("66 0f 28 03 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2000, full.to_bytes(16, "little"))
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], full)

        cpu = cpu_for(bytes.fromhex("66 0f 29 03 f4"))
        cpu.regs["rbx"] = 0x2020
        cpu.xmm["xmm0"] = full
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2020, 16), full.to_bytes(16, "little"))

        cpu = cpu_for(bytes.fromhex("66 0f 28 43 01"))
        cpu.regs["rbx"] = 0x2000
        with self.assertRaisesRegex(MemoryFault, "unaligned"):
            cpu.step()

        cpu = cpu_for(bytes.fromhex("66 0f 10 43 01 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2001, full.to_bytes(16, "little"))
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], full)

        # MOVLPS/MOVHPS merge or store one 64-bit half.
        cpu = cpu_for(bytes.fromhex("0f 12 03 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2000, (0xDEADBEEFCAFEF00D).to_bytes(8, "little"))
        cpu.xmm["xmm0"] = full
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         (full & ~((1 << 64) - 1)) | 0xDEADBEEFCAFEF00D)

        cpu = cpu_for(bytes.fromhex("0f 16 03 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2000, (0xDEADBEEFCAFEF00D).to_bytes(8, "little"))
        cpu.xmm["xmm0"] = full
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         (full & ((1 << 64) - 1)) | (0xDEADBEEFCAFEF00D << 64))

        cpu = cpu_for(bytes.fromhex("0f 13 03 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.xmm["xmm0"] = full
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2000, 8), low64.to_bytes(8, "little"))

        cpu = cpu_for(bytes.fromhex("0f 17 03 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.xmm["xmm0"] = full
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2000, 8), high64.to_bytes(8, "little"))

        # MOVHLPS/MOVLHPS are the register forms of 0F 12/16.
        cpu = cpu_for(bytes.fromhex("0f 12 c1 f4"))
        cpu.xmm.update({"xmm0": full,
                        "xmm1": 0x0123456789ABCDEF1122334455667788})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         (full & ~((1 << 64) - 1)) | 0x0123456789ABCDEF)

        cpu = cpu_for(bytes.fromhex("0f 16 c1 f4"))
        cpu.xmm.update({"xmm0": full, "xmm1": 0x0123456789ABCDEF})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         (full & ((1 << 64) - 1)) |
                         (0x0123456789ABCDEF << 64))

        # MOVLPD/MOVHPD use the 66-prefixed memory forms.
        cpu = cpu_for(bytes.fromhex("66 0f 12 03 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2000, (0x0123456789ABCDEF).to_bytes(8, "little"))
        cpu.xmm["xmm0"] = full
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         (full & ~((1 << 64) - 1)) | 0x0123456789ABCDEF)

        cpu = cpu_for(bytes.fromhex("66 0f 16 03 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2000, (0x0123456789ABCDEF).to_bytes(8, "little"))
        cpu.xmm["xmm0"] = full
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         (full & ((1 << 64) - 1)) | (0x0123456789ABCDEF << 64))

    def test_loop_family_and_jrcxz(self):
        # loop to itself decrements RCX until it reaches zero.
        cpu = cpu_for(bytes.fromhex("e2 fe f4"))
        cpu.regs["rcx"] = 3
        self.assertEqual(cpu.run(), 4)
        self.assertEqual(cpu.regs["rcx"], 0)
        # The final fall-through executes the HLT at 0x1002.
        self.assertEqual(cpu.rip, 0x1003)

        # A single remaining iteration does not branch.
        cpu = cpu_for(bytes.fromhex("e2 02 f4 90 90"))
        cpu.regs["rcx"] = 1
        self.assertEqual(cpu.step(), None)
        self.assertEqual(cpu.regs["rcx"], 0)
        self.assertEqual(cpu.rip, 0x1002)

        # LOOPE requires ZF and a nonzero count after decrementing.
        cpu = cpu_for(bytes.fromhex("e1 02 f4 90 90"))
        cpu.regs["rcx"] = 2
        cpu.flags["zf"] = True
        cpu.step()
        self.assertEqual(cpu.rip, 0x1004)

        cpu = cpu_for(bytes.fromhex("e1 02 f4 90 90"))
        cpu.regs["rcx"] = 2
        cpu.flags["zf"] = False
        cpu.step()
        self.assertEqual(cpu.rip, 0x1002)

        # LOOPNE is the complement.
        cpu = cpu_for(bytes.fromhex("e0 02 f4 90 90"))
        cpu.regs["rcx"] = 2
        cpu.flags["zf"] = False
        cpu.step()
        self.assertEqual(cpu.rip, 0x1004)

        cpu = cpu_for(bytes.fromhex("e0 02 f4 90 90"))
        cpu.regs["rcx"] = 2
        cpu.flags["zf"] = True
        cpu.step()
        self.assertEqual(cpu.rip, 0x1002)

        # JRCXZ branches when RCX is already zero and does not decrement it.
        cpu = cpu_for(bytes.fromhex("e3 02 f4 90 90"))
        cpu.regs["rcx"] = 0
        cpu.step()
        self.assertEqual(cpu.rip, 0x1004)
        self.assertEqual(cpu.regs["rcx"], 0)

        cpu = cpu_for(bytes.fromhex("e3 02 f4 90 90"))
        cpu.regs["rcx"] = 1
        cpu.step()
        self.assertEqual(cpu.rip, 0x1002)

        # LOOP never changes the status flags.
        cpu = cpu_for(bytes.fromhex("e2 fe"))
        cpu.regs["rcx"] = 2
        cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
        original_flags = cpu.flags.copy()
        cpu.step()
        self.assertEqual(cpu.flags, original_flags)

    def test_push_memory_and_register_operands(self):
        cpu = cpu_for(bytes.fromhex("ff 30 f4"))
        cpu.regs["rax"] = 0x2000
        cpu.memory.write(0x2000, (0x1122334455667788).to_bytes(8, "little"))
        cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
        original_flags = cpu.flags.copy()
        cpu.run()
        self.assertEqual(cpu.regs["rsp"], 0x20F8)
        self.assertEqual(int.from_bytes(cpu.memory.read(0x20F8, 8), "little"),
                         0x1122334455667788)
        self.assertEqual(cpu.flags, original_flags)

        # A register operand uses the 64-bit value; REX.B selects r8.
        cpu = cpu_for(bytes.fromhex("41 ff f0 f4"))
        cpu.regs["r8"] = 0x123456789ABCDEF0
        cpu.run()
        self.assertEqual(int.from_bytes(cpu.memory.read(0x20F8, 8), "little"),
                         0x123456789ABCDEF0)

        # A source based on RSP is read before the stack pointer moves.
        cpu = cpu_for(bytes.fromhex("ff 34 24 f4"))
        cpu.regs["rsp"] = 0x20F8
        cpu.memory.write(0x20F8, (0xAA).to_bytes(8, "little"))
        cpu.run()
        self.assertEqual(cpu.regs["rsp"], 0x20F0)
        self.assertEqual(int.from_bytes(cpu.memory.read(0x20F0, 8), "little"), 0xAA)

        # A faulting source or stack write leaves RSP unchanged.
        cpu = cpu_for(bytes.fromhex("ff 33"))
        cpu.regs["rbx"] = 0x3000
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.regs["rsp"], 0x2100)

        cpu = cpu_for(bytes.fromhex("ff f0"))
        cpu.regs["rsp"] = 0x2004
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.regs["rsp"], 0x2004)

    def test_sse2_sign_masks_shuffles_minmax_average_and_sad(self):
        def words(*values):
            return sum((value & 0xFFFF) << (16 * index)
                       for index, value in enumerate(values))

        # PMOVMSKB collects the sixteen byte sign bits into r32.
        cpu = cpu_for(bytes.fromhex("66 0f d7 c1 f4"))
        cpu.regs["rax"] = 0xFFFFFFFFFFFFFFFF
        cpu.xmm["xmm1"] = int.from_bytes(bytes([0x80, 0, 0x81, 0] * 4), "little")
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x5555)

        # MOVMSKPS uses the dword sign bits; REX.W does not change the result
        # width.
        cpu = cpu_for(bytes.fromhex("0f 50 c1 f4"))
        cpu.xmm["xmm1"] = sum((value & 0xFFFFFFFF) << (32 * index)
                              for index, value in enumerate(
                                  (0x80000000, 0, 0xFFFFFFFF, 0x7FFFFFFF)))
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0b101)

        # MOVMSKPD uses the two qword sign bits.
        cpu = cpu_for(bytes.fromhex("66 0f 50 c1 f4"))
        cpu.xmm["xmm1"] = 0xFFFFFFFFFFFFFFFF8000000000000000
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0b11)

        # PSHUFLW reverses the low four words and preserves the high half.
        cpu = cpu_for(bytes.fromhex("f2 0f 70 c1 1b f4"))
        cpu.xmm["xmm1"] = words(1, 2, 3, 4, 5, 6, 7, 8)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], words(4, 3, 2, 1, 5, 6, 7, 8))

        # PSHUFHW does the same for the high half.
        cpu = cpu_for(bytes.fromhex("f3 0f 70 c1 1b f4"))
        cpu.xmm["xmm1"] = words(1, 2, 3, 4, 5, 6, 7, 8)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], words(1, 2, 3, 4, 8, 7, 6, 5))

        # PMINUB/PMAXUB compare bytes without sign.
        target = int.from_bytes(bytes([1, 200] + [0] * 14), "little")
        source = int.from_bytes(bytes([2, 100] + [0] * 14), "little")
        for code, expected in (("66 0f da c1", bytes([1, 100] + [0] * 14)),
                               ("66 0f de c1", bytes([2, 200] + [0] * 14))):
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code))
                cpu.xmm.update({"xmm0": target, "xmm1": source})
                cpu.step()
                self.assertEqual(cpu.xmm["xmm0"], int.from_bytes(expected, "little"))

        # PMINSW/PMAXSW compare words with sign.
        target = words(5, -3, 0, 0, 0, 0, 0, 0)
        source = words(2, -7, 0, 0, 0, 0, 0, 0)
        for code, expected in (("66 0f ea c1", words(2, -7, 0, 0, 0, 0, 0, 0)),
                               ("66 0f ee c1", words(5, -3, 0, 0, 0, 0, 0, 0))):
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code))
                cpu.xmm.update({"xmm0": target, "xmm1": source})
                cpu.step()
                self.assertEqual(cpu.xmm["xmm0"], expected)

        # PAVGB/PAVGW round lane averages up.
        cpu = cpu_for(bytes.fromhex("66 0f e0 c1"))
        cpu.xmm["xmm0"] = int.from_bytes(bytes([1, 255] + [0] * 14), "little")
        cpu.xmm["xmm1"] = int.from_bytes(bytes([2, 255] + [0] * 14), "little")
        cpu.step()
        self.assertEqual(cpu.xmm["xmm0"],
                         int.from_bytes(bytes([2, 255] + [0] * 14), "little"))

        cpu = cpu_for(bytes.fromhex("66 0f e3 c1"))
        cpu.xmm["xmm0"] = words(1, 0xFFFF, 0, 0, 0, 0, 0, 0)
        cpu.xmm["xmm1"] = words(2, 0xFFFF, 0, 0, 0, 0, 0, 0)
        cpu.step()
        self.assertEqual(cpu.xmm["xmm0"], words(2, 0xFFFF, 0, 0, 0, 0, 0, 0))

        # PSADBW reduces each 64-bit half into one word.
        cpu = cpu_for(bytes.fromhex("66 0f f6 c1"))
        cpu.xmm["xmm0"] = int.from_bytes(bytes(range(16)), "little")
        cpu.xmm["xmm1"] = int.from_bytes(bytes(range(15, -1, -1)), "little")
        cpu.step()
        self.assertEqual(cpu.xmm["xmm0"], words(64, 0, 0, 0, 64, 0, 0, 0))

        # Mask extraction only accepts register sources.
        cpu = cpu_for(bytes.fromhex("66 0f d7 03"))
        cpu.regs["rbx"] = 0x2000
        with self.assertRaises(UnsupportedInstruction):
            cpu.step()

    def test_cmpxchg8b_and_16b(self):
        # Equal EDX:EAX and memory swap in ECX:EBX. RDI addresses the memory
        # operand so RBX can hold the replacement value.
        cpu = cpu_for(bytes.fromhex("0f c7 0f f4"))
        cpu.regs.update(rax=0x11111111, rdx=0x22222222,
                        rbx=0x33333333, rcx=0x44444444, rdi=0x2000)
        cpu.memory.write(0x2000, (0x2222222211111111).to_bytes(8, "little"))
        cpu.flags.update(cf=True, pf=True, zf=False, sf=True, of=True)
        cpu.step()
        self.assertTrue(cpu.flags["zf"])
        self.assertEqual(cpu.memory.read(0x2000, 8),
                         (0x4444444433333333).to_bytes(8, "little"))
        self.assertEqual((cpu.regs["rdx"], cpu.regs["rax"]),
                         (0x22222222, 0x11111111))
        # Undefined status flags are preserved.
        self.assertTrue(cpu.flags["cf"])
        self.assertTrue(cpu.flags["sf"])

        # A mismatch loads memory into EDX:EAX and leaves memory unchanged.
        cpu = cpu_for(bytes.fromhex("0f c7 0f f4"))
        cpu.regs.update(rax=0x11111111, rdx=0x22222222, rdi=0x2000)
        cpu.memory.write(0x2000, (0x9999999988888888).to_bytes(8, "little"))
        cpu.step()
        self.assertFalse(cpu.flags["zf"])
        self.assertEqual((cpu.regs["rdx"], cpu.regs["rax"]),
                         (0x99999999, 0x88888888))
        self.assertEqual(cpu.memory.read(0x2000, 8),
                         (0x9999999988888888).to_bytes(8, "little"))

        # REX.W selects the 128-bit form with RDX:RAX and RCX:RBX.
        cpu = cpu_for(bytes.fromhex("48 0f c7 0f f4"))
        cpu.regs.update(rax=0x0123456789ABCDEF, rdx=0xFEDCBA9876543210,
                        rbx=0x1111222233334444, rcx=0x5555666677778888,
                        rdi=0x2000)
        cpu.memory.write(0x2000, bytes.fromhex(
            "ef cd ab 89 67 45 23 01 10 32 54 76 98 ba dc fe"))
        cpu.step()
        self.assertTrue(cpu.flags["zf"])
        self.assertEqual(cpu.memory.read(0x2000, 16), bytes.fromhex(
            "44 44 33 33 22 22 11 11 88 88 77 77 66 66 55 55"))

        # A register destination and other group members are rejected.
        for code in ("0f c7 c8", "0f c7 10"):
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code))
                with self.assertRaises(UnsupportedInstruction):
                    cpu.step()

        # The locked read-modify-write requires a writable destination.
        cpu = cpu_for(bytes.fromhex("0f c7 0f f4"))
        cpu.regs["rdi"] = 0x1000
        cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
        original_flags = cpu.flags.copy()
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.flags, original_flags)

    def test_software_interrupts_and_movnti(self):
        # INT n raises a terminal trap carrying the requested vector.
        cpu = cpu_for(bytes.fromhex("cd 80"))
        with self.assertRaises(SoftwareInterruptTrap) as raised:
            cpu.step()
        self.assertEqual(raised.exception.vector, 0x80)
        self.assertTrue(cpu.faulted)

        # INT 3 shares the breakpoint trap with the single-byte encoding.
        cpu = cpu_for(bytes.fromhex("cd 03"))
        with self.assertRaises(BreakpointTrap):
            cpu.step()

        # MOVNTI stores 32 and 64 bits without touching the flags.
        cpu = cpu_for(bytes.fromhex("0f c3 07 f4"))
        cpu.regs["rdi"] = 0x2000
        cpu.regs["rax"] = 0x1122334455667788
        cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
        original_flags = cpu.flags.copy()
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2000, 4), bytes.fromhex("88 77 66 55"))
        self.assertEqual(cpu.flags, original_flags)

        cpu = cpu_for(bytes.fromhex("48 0f c3 07 f4"))
        cpu.regs["rdi"] = 0x2000
        cpu.regs["rax"] = 0x1122334455667788
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2000, 8),
                         (0x1122334455667788).to_bytes(8, "little"))

        # The destination must be memory and writable.
        cpu = cpu_for(bytes.fromhex("0f c3 c0"))
        with self.assertRaises(UnsupportedInstruction):
            cpu.step()

        cpu = cpu_for(bytes.fromhex("0f c3 07"))
        cpu.regs["rdi"] = 0x1000
        with self.assertRaises(MemoryFault):
            cpu.step()

    def test_pop_register_and_memory_operands(self):
        # pop rax loads the top of stack and advances RSP.
        cpu = cpu_for(bytes.fromhex("8f c0 f4"))
        cpu.regs["rsp"] = 0x20F0
        cpu.memory.write(0x20F0, (0x1122334455667788).to_bytes(8, "little"))
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x1122334455667788)
        self.assertEqual(cpu.regs["rsp"], 0x20F8)

        # A memory destination is written through the decoded address.
        cpu = cpu_for(bytes.fromhex("8f 03 f4"))
        cpu.regs.update(rsp=0x20F0, rbx=0x2020)
        cpu.memory.write(0x20F0, (0x99).to_bytes(8, "little"))
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2020, 8), (0x99).to_bytes(8, "little"))
        self.assertEqual(cpu.regs["rsp"], 0x20F8)

        # With an RSP-based destination, the effective address is computed
        # after the pop has incremented RSP.
        cpu = cpu_for(bytes.fromhex("8f 04 24 f4"))
        cpu.regs["rsp"] = 0x20E8
        cpu.memory.write(0x20E8, (0xAA).to_bytes(8, "little"))
        cpu.run()
        self.assertEqual(cpu.regs["rsp"], 0x20F0)
        self.assertEqual(cpu.memory.read(0x20F0, 8), (0xAA).to_bytes(8, "little"))

        # A faulting stack read leaves RSP unchanged.
        cpu = cpu_for(bytes.fromhex("8f c0"))
        cpu.regs["rsp"] = 0x3000
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(cpu.regs["rsp"], 0x3000)

        # Other group members are rejected.
        cpu = cpu_for(bytes.fromhex("8f c8"))
        with self.assertRaises(UnsupportedInstruction):
            cpu.step()

    def test_enter_and_wait(self):
        # ENTER with nesting level zero pushes RBP, points RBP at the new frame
        # and allocates the requested bytes.
        cpu = cpu_for(bytes.fromhex("c8 20 00 00 f4"))
        cpu.regs.update(rsp=0x2100, rbp=0x1122334455667788)
        cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
        original_flags = cpu.flags.copy()
        cpu.run()
        self.assertEqual(cpu.regs["rbp"], 0x20F8)
        self.assertEqual(cpu.regs["rsp"], 0x20D8)
        self.assertEqual(int.from_bytes(cpu.memory.read(0x20F8, 8), "little"),
                         0x1122334455667788)
        self.assertEqual(cpu.flags, original_flags)

        # Nested ENTER frames are not implemented.
        cpu = cpu_for(bytes.fromhex("c8 10 00 01"))
        with self.assertRaises(UnsupportedInstruction):
            cpu.step()
        self.assertEqual(cpu.regs["rsp"], 0x2100)

        # WAIT is a no-op because no x87 state exists.
        cpu = cpu_for(bytes.fromhex("9b f4"))
        cpu.regs.update(rax=0x1234)
        self.assertEqual(cpu.run(), 2)
        self.assertEqual(cpu.regs["rax"], 0x1234)

    def test_sse_scalar_floating_point_arithmetic(self):
        def f32(value):
            return int.from_bytes(struct.pack("<f", value), "little")

        def f64(value):
            return int.from_bytes(struct.pack("<d", value), "little")

        def execute(opcode, left, right, width=32, memory=False):
            prefix = "f3" if width == 32 else "f2"
            operand = "03" if memory else "c1"
            code = bytes.fromhex(f"{prefix} 0f {opcode:02x} {operand} f4")
            cpu = cpu_for(code)
            upper = ((1 << 128) - 1) ^ ((1 << width) - 1)
            cpu.xmm["xmm0"] = upper | left
            if memory:
                cpu.regs["rbx"] = 0x2000
                cpu.memory.write(0x2000, right.to_bytes(width // 8, "little"))
            else:
                cpu.xmm["xmm1"] = right
            cpu.run()
            return cpu

        cases = (
            (0x58, f32(1.5), f32(2.25), f32(3.75)),
            (0x5C, f32(1.0), f32(3.0), f32(-2.0)),
            (0x59, f32(1.5), f32(4.0), f32(6.0)),
            (0x5E, f32(1.0), f32(2.0), f32(0.5)),
            (0x51, f32(0.0), f32(4.0), f32(2.0)),
        )
        for opcode, left, right, expected in cases:
            with self.subTest(opcode=opcode):
                cpu = execute(opcode, left, right)
                self.assertEqual(cpu.xmm["xmm0"] & 0xFFFFFFFF, expected)
                # The upper 96 bits of the destination are preserved.
                self.assertEqual(cpu.xmm["xmm0"] >> 32, ((1 << 128) - 1) >> 32)

        # The same operations at double precision.
        for opcode, left, right, expected in (
            (0x58, f64(1.5), f64(2.25), f64(3.75)),
            (0x5C, f64(1.0), f64(3.0), f64(-2.0)),
            (0x59, f64(1.5), f64(4.0), f64(6.0)),
            (0x5E, f64(1.0), f64(2.0), f64(0.5)),
            (0x51, f64(0.0), f64(9.0), f64(3.0)),
        ):
            with self.subTest(width=64, opcode=opcode):
                cpu = execute(opcode, left, right, width=64)
                self.assertEqual(cpu.xmm["xmm0"] & ((1 << 64) - 1), expected)

        # Memory operands are read without 16-byte alignment requirements.
        cpu = execute(0x58, f32(1.5), f32(2.25), memory=True)
        self.assertEqual(cpu.xmm["xmm0"] & 0xFFFFFFFF, f32(3.75))

        # IEEE special values: infinities, indefinite NaN and signed zero.
        inf = f32(float("inf"))
        indefinite = 0xFFC00000
        for opcode, left, right, expected in (
            (0x5E, f32(1.0), f32(0.0), inf),
            (0x5E, f32(-1.0), f32(0.0), inf | 0x80000000),
            (0x5E, f32(0.0), f32(0.0), indefinite),
            (0x5E, inf, inf, indefinite),
            (0x58, inf, inf | 0x80000000, indefinite),
            (0x59, f32(0.0), inf, indefinite),
            (0x51, f32(0.0), f32(-1.0), indefinite),
            (0x51, f32(0.0), f32(-0.0), 0x80000000),
            (0x5D, f32(-0.0), f32(0.0), f32(0.0)),
            (0x5F, f32(0.0), f32(-0.0), 0x80000000),
            (0x5D, 0x7FC00001, f32(1.0), f32(1.0)),
            (0x5F, f32(1.0), 0x7F800001, 0x7F800001),
        ):
            with self.subTest(opcode=opcode, left=left, right=right):
                cpu = execute(opcode, left, right)
                self.assertEqual(cpu.xmm["xmm0"] & 0xFFFFFFFF, expected)

        # NaNs are quieted and the first NaN wins in arithmetic.
        self.assertEqual(execute(0x58, f32(1.0), 0x7F800001).xmm["xmm0"]
                         & 0xFFFFFFFF, 0x7FC00001)
        self.assertEqual(execute(0x58, 0x7FC00001, 0x7FC00002).xmm["xmm0"]
                         & 0xFFFFFFFF, 0x7FC00001)
        self.assertEqual(execute(0x58, 0x7FC00002, 0x7FC00001).xmm["xmm0"]
                         & 0xFFFFFFFF, 0x7FC00002)

        # Single-precision overflow rounds to infinity.
        cpu = execute(0x59, f32(3.0e38), f32(2.0))
        self.assertEqual(cpu.xmm["xmm0"] & 0xFFFFFFFF, 0x7F800000)

    def test_sse_scalar_floating_point_compare(self):
        def f32(value):
            return int.from_bytes(struct.pack("<f", value), "little")

        def compare(opcode, left, right, prefix=""):
            code = bytes.fromhex(f"{prefix} 0f {opcode:02x} c1 f4".strip())
            cpu = cpu_for(code)
            cpu.xmm.update({"xmm0": left, "xmm1": right})
            cpu.run()
            return cpu.flags

        self.assertEqual(compare(0x2E, f32(1.0), f32(1.0)),
                         {"cf": False, "pf": False, "zf": True,
                          "sf": False, "of": False})
        self.assertEqual(compare(0x2E, f32(1.0), f32(2.0)),
                         {"cf": True, "pf": False, "zf": False,
                          "sf": False, "of": False})
        self.assertEqual(compare(0x2E, f32(2.0), f32(1.0)),
                         {"cf": False, "pf": False, "zf": False,
                          "sf": False, "of": False})
        self.assertEqual(compare(0x2E, f32(float("nan")), f32(1.0)),
                         {"cf": True, "pf": True, "zf": True,
                          "sf": False, "of": False})

        # COMISD/UCOMISD use the 66 prefix and 64-bit operands.
        value = int.from_bytes(struct.pack("<d", 2.5), "little")
        self.assertTrue(compare(0x2F, value, value, prefix="66")["zf"])
        self.assertTrue(compare(0x2E, value, 0x7FF8000000000000,
                                prefix="66")["cf"])

    def test_sse_scalar_floating_point_conversions(self):
        def f32(value):
            return int.from_bytes(struct.pack("<f", value), "little")

        def f64(value):
            return int.from_bytes(struct.pack("<d", value), "little")

        def integer_to_float(code, initial, value):
            cpu = cpu_for(bytes.fromhex(code + " f4"))
            cpu.regs.update(rcx=value)
            cpu.xmm["xmm0"] = initial
            cpu.run()
            return cpu.xmm["xmm0"]

        def float_to_integer(code, value, width=32):
            cpu = cpu_for(bytes.fromhex(code + " f4"))
            cpu.xmm["xmm1"] = value
            cpu.run()
            return cpu.regs["rax"] & ((1 << width) - 1)

        # CVTSI2SS rounds to nearest even and preserves the upper 96 bits.
        upper = ((1 << 128) - 1) ^ 0xFFFFFFFF
        result = integer_to_float("f3 0f 2a c1", upper, 16777217)
        self.assertEqual(result, upper | 0x4B800000)
        self.assertEqual(
            integer_to_float("f3 0f 2a c1", 0, (-16777217) & 0xFFFFFFFF),
            0xCB800000)

        # CVTSI2SD accepts a 64-bit source with REX.W.
        self.assertEqual(
            integer_to_float("f2 48 0f 2a c1", 0, (1 << 53) + 1),
            0x4340000000000000)
        self.assertEqual(integer_to_float("f3 48 0f 2a c1", 0, (1 << 64) - 1),
                         0xBF800000)

        # CVTSS2SI rounds to nearest even; CVTTSS2SI truncates.
        for value, expected in ((0.5, 0), (1.5, 2), (2.5, 2), (-0.5, 0)):
            with self.subTest(value=value):
                self.assertEqual(float_to_integer("f3 0f 2d c1", f32(value)),
                                 expected & 0xFFFFFFFF)
        self.assertEqual(float_to_integer("f3 0f 2d c1", f32(2 ** 31)),
                         0x80000000)
        self.assertEqual(float_to_integer("f3 0f 2d c1", 0x7FC00000),
                         0x80000000)
        self.assertEqual(float_to_integer("f3 0f 2c c1", f32(2.9)), 2)
        self.assertEqual(float_to_integer("f3 0f 2c c1", f32(-2.9)),
                         0xFFFFFFFE)

        # The double variants use the F2 prefix and the same rounding rules.
        self.assertEqual(float_to_integer("f2 0f 2d c1", f64(2.5)), 2)
        self.assertEqual(float_to_integer("f2 0f 2c c1", f64(-2.9)),
                         0xFFFFFFFE)
        self.assertEqual(float_to_integer("f3 48 0f 2c c1", f32(-2 ** 63), 64),
                         0x8000000000000000)

        # CVTSS2SD widens exactly and canonicalizes NaN payloads.
        upper64 = 0xFFFFFFFFFFFFFFFF0000000000000000
        cpu = cpu_for(bytes.fromhex("f3 0f 5a c1 f4"))
        cpu.xmm.update({"xmm0": upper64, "xmm1": f32(1.5)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], upper64 | 0x3FF8000000000000)

        for nan in (0x7F800001, 0x7FC00001):
            cpu = cpu_for(bytes.fromhex("f3 0f 5a c1 f4"))
            cpu.xmm["xmm1"] = nan
            cpu.run()
            self.assertEqual(cpu.xmm["xmm0"], 0x7FF8000020000000)

        # CVTSD2SS narrows with rounding, overflows to infinity and
        # canonicalizes NaN payloads.
        cpu = cpu_for(bytes.fromhex("f2 0f 5a c1 f4"))
        cpu.xmm["xmm1"] = f64(1e300)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], 0x7F800000)

        for nan in (0x7FF8000000000001, 0x7FF0000000000001):
            cpu = cpu_for(bytes.fromhex("f2 0f 5a c1 f4"))
            cpu.xmm["xmm1"] = nan
            cpu.run()
            self.assertEqual(cpu.xmm["xmm0"], 0x7FC00000)

    def test_sse_packed_float_integer_conversions(self):
        def f32(value):
            return int.from_bytes(struct.pack("<f", value), "little")

        def lanes(*values):
            return sum((value & 0xFFFFFFFF) << (32 * index)
                       for index, value in enumerate(values))

        # CVTDQ2PS converts four packed signed dwords to singles.
        cpu = cpu_for(bytes.fromhex("0f 5b c1 f4"))
        cpu.xmm["xmm1"] = lanes(1, -2, 3, -4)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         sum(f32(value) << (32 * index) for index, value in
                             enumerate((1.0, -2.0, 3.0, -4.0))))

        # CVTPS2DQ rounds each lane to nearest even and uses the indefinite
        # value for NaN or out-of-range results.
        cpu = cpu_for(bytes.fromhex("66 0f 5b c1 f4"))
        cpu.xmm["xmm1"] = sum(f32(value) << (32 * index) for index, value in
                              enumerate((1.5, 2.5, -1.5, 2 ** 31)))
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         lanes(2, 2, 0xFFFFFFFE, 0x80000000))

        # CVTTPS2DQ truncates toward zero.
        cpu = cpu_for(bytes.fromhex("f3 0f 5b c1 f4"))
        cpu.xmm["xmm1"] = sum(f32(value) << (32 * index) for index, value in
                              enumerate((1.9, -1.9, float("nan"), float("inf"))))
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         lanes(1, 0xFFFFFFFF, 0x80000000, 0x80000000))

    def test_sse_packed_floating_point_arithmetic(self):
        def f32(value):
            return int.from_bytes(struct.pack("<f", value), "little")

        def f64(value):
            return int.from_bytes(struct.pack("<d", value), "little")

        def pack32(*values):
            result = 0
            for index, value in enumerate(values):
                bits = value if isinstance(value, int) else f32(value)
                result |= bits << (32 * index)
            return result

        def pack64(*values):
            result = 0
            for index, value in enumerate(values):
                bits = value if isinstance(value, int) else f64(value)
                result |= bits << (64 * index)
            return result

        # ADDPS operates independently on four single lanes.
        cpu = cpu_for(bytes.fromhex("0f 58 c1 f4"))
        cpu.xmm.update({"xmm0": pack32(1.5, 2.5, -1.0, 0.0),
                        "xmm1": pack32(2.25, 0.5, 1.0, 0.0)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], pack32(3.75, 3.0, 0.0, 0.0))

        # ADDPD uses the 66 prefix and two double lanes.
        cpu = cpu_for(bytes.fromhex("66 0f 58 c1 f4"))
        cpu.xmm.update({"xmm0": pack64(1.5, -2.0),
                        "xmm1": pack64(2.25, 0.5)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], pack64(3.75, -1.5))

        # DIVPS reports infinities and the indefinite NaN per lane.
        cpu = cpu_for(bytes.fromhex("0f 5e c1 f4"))
        cpu.xmm.update({"xmm0": pack32(1.0, 0.0, -1.0, 5.0),
                        "xmm1": pack32(0.0, 0.0, 0.0, 2.0)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         pack32(float("inf"), 0.0, float("-inf"), 2.5)
                         ^ (0xFFC00000 << 32))

        # SQRTPD handles a negative lane with the indefinite NaN.
        cpu = cpu_for(bytes.fromhex("66 0f 51 c1 f4"))
        cpu.xmm["xmm1"] = pack64(-1.0, 9.0)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         (0xFFF8000000000000) | (f64(3.0) << 64))

        # MINPS selects the source lane when either input is NaN.
        cpu = cpu_for(bytes.fromhex("0f 5d c1 f4"))
        cpu.xmm.update({"xmm0": pack32(0x7FC00001, 5.0, 1.0, 2.0),
                        "xmm1": pack32(1.0, 3.0, 0x7F800001, 4.0)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         pack32(1.0, 3.0, 0x7F800001, 2.0))

        # Packed arithmetic accepts aligned and unaligned memory operands.
        cpu = cpu_for(bytes.fromhex("0f 58 03 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.xmm["xmm0"] = pack32(1.0, 2.0, 3.0, 4.0)
        cpu.memory.write(0x2000, pack32(1.0, 1.0, 1.0, 1.0).to_bytes(16, "little"))
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], pack32(2.0, 3.0, 4.0, 5.0))

        cpu = cpu_for(bytes.fromhex("0f 58 43 04 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.xmm["xmm0"] = pack32(1.0, 2.0, 3.0, 4.0)
        cpu.memory.write(0x2004,
                         pack32(0.5, 0.5, 0.5, 0.5).to_bytes(16, "little"))
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], pack32(1.5, 2.5, 3.5, 4.5))

    def test_sse_movq_and_qword_unpack(self):
        value = 0x112233445566778899AABBCCDDEEFF00
        low = value & ((1 << 64) - 1)
        high = value >> 64

        # MOVQ xmm0, xmm1 copies the low qword and clears the upper half.
        cpu = cpu_for(bytes.fromhex("f3 0f 7e c1 f4"))
        cpu.xmm["xmm1"] = value
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], low)

        cpu = cpu_for(bytes.fromhex("f3 0f 7e 03 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2000, (0x0123456789ABCDEF).to_bytes(8, "little"))
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], 0x0123456789ABCDEF)

        # MOVQ xmm/m64, xmm stores the low qword; a register destination also
        # clears its upper half.
        cpu = cpu_for(bytes.fromhex("66 0f d6 c8 f4"))
        cpu.xmm["xmm1"] = value
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], low)

        cpu = cpu_for(bytes.fromhex("66 0f d6 0b f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.xmm["xmm1"] = value
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2000, 8), low.to_bytes(8, "little"))

        # PUNPCKLQDQ interleaves the low qwords of both operands.
        cpu = cpu_for(bytes.fromhex("66 0f 6c c1 f4"))
        cpu.xmm.update({"xmm0": value,
                        "xmm1": 0x0123456789ABCDEFFEDCBA9876543210})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], low | (0xFEDCBA9876543210 << 64))

        # PUNPCKHQDQ uses the high qwords instead.
        cpu = cpu_for(bytes.fromhex("66 0f 6d c1 f4"))
        cpu.xmm.update({"xmm0": value,
                        "xmm1": 0x0123456789ABCDEFFEDCBA9876543210})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], high | (0x0123456789ABCDEF << 64))

    def test_sse_dword_double_conversions_and_shuffles(self):
        def f32(value):
            return int.from_bytes(struct.pack("<f", value), "little")

        def f64(value):
            return int.from_bytes(struct.pack("<d", value), "little")

        def dwords(*values):
            return sum((value & 0xFFFFFFFF) << (32 * index)
                       for index, value in enumerate(values))

        def qwords(*values):
            return sum((value & ((1 << 64) - 1)) << (64 * index)
                       for index, value in enumerate(values))

        # CVTDQ2PD converts the two low dwords and clears the upper half.
        cpu = cpu_for(bytes.fromhex("f3 0f e6 c1 f4"))
        cpu.xmm["xmm1"] = dwords(1, -2, 3, 4)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], qwords(f64(1.0), f64(-2.0)))

        # CVTPD2DQ rounds to nearest even into the low two dwords.
        cpu = cpu_for(bytes.fromhex("f2 0f e6 c1 f4"))
        cpu.xmm["xmm1"] = qwords(f64(1.5), f64(-2.5))
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(2, 0xFFFFFFFE, 0, 0))

        # CVTTPD2DQ truncates instead.
        cpu = cpu_for(bytes.fromhex("66 0f e6 c1 f4"))
        cpu.xmm["xmm1"] = qwords(f64(1.9), f64(-2.9))
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(1, 0xFFFFFFFE, 0, 0))

        # SHUFPS picks two lanes from each operand.
        cpu = cpu_for(bytes.fromhex("0f c6 c1 1b f4"))
        cpu.xmm.update({"xmm0": dwords(10, 11, 12, 13),
                        "xmm1": dwords(20, 21, 22, 23)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(13, 12, 21, 20))

        # SHUFPD picks one double from each operand.
        cpu = cpu_for(bytes.fromhex("66 0f c6 c1 03 f4"))
        cpu.xmm.update({"xmm0": qwords(10, 11), "xmm1": qwords(20, 21)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], qwords(11, 21))

    def test_sse_packed_float_compares_and_precision_converts(self):
        def f32(value):
            return int.from_bytes(struct.pack("<f", value), "little")

        def f64(value):
            return int.from_bytes(struct.pack("<d", value), "little")

        def pack(kind, *values):
            width = 32 if kind == "f" else 64
            convert = f32 if kind == "f" else f64
            result = 0
            for index, value in enumerate(values):
                bits = value if isinstance(value, int) else convert(value)
                result |= (bits & ((1 << width) - 1)) << (width * index)
            return result

        # CMPPS predicate 0 (ordered equal) produces all-ones lanes.
        cpu = cpu_for(bytes.fromhex("0f c2 c1 00 f4"))
        cpu.xmm.update({"xmm0": pack("f", 1.0, 2.0, 0x7FC00000, 4.0),
                        "xmm1": pack("f", 1.0, 3.0, 3.0, 4.0)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         pack("f", 0xFFFFFFFF, 0, 0, 0xFFFFFFFF))

        # Predicate 3 selects unordered lanes.
        cpu = cpu_for(bytes.fromhex("0f c2 c1 03 f4"))
        cpu.xmm.update({"xmm0": pack("f", 1.0, 2.0, 0x7FC00000, 4.0),
                        "xmm1": pack("f", 1.0, 3.0, 3.0, 4.0)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], pack("f", 0, 0, 0xFFFFFFFF, 0))

        # Predicate 4 is unordered-or-not-equal.
        cpu = cpu_for(bytes.fromhex("0f c2 c1 04 f4"))
        cpu.xmm.update({"xmm0": pack("f", 1.0, 2.0, 0x7FC00000, 4.0),
                        "xmm1": pack("f", 1.0, 3.0, 3.0, 4.0)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         pack("f", 0, 0xFFFFFFFF, 0xFFFFFFFF, 0))

        # CMPPD predicate 1 compares two double lanes for less-than.
        cpu = cpu_for(bytes.fromhex("66 0f c2 c1 01 f4"))
        cpu.xmm.update({"xmm0": pack("d", 1.0, 5.0),
                        "xmm1": pack("d", 2.0, 4.0)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         pack("d", 0xFFFFFFFFFFFFFFFF, 0))

        # CVTPS2PD widens the two low singles; the m64 form tolerates an
        # unaligned address.
        cpu = cpu_for(bytes.fromhex("0f 5a c1 f4"))
        cpu.xmm["xmm1"] = pack("f", 1.5, -2.5, 9.0, 9.0)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], pack("d", 1.5, -2.5))

        cpu = cpu_for(bytes.fromhex("0f 5a 03 f4"))
        cpu.regs["rbx"] = 0x2001
        cpu.memory.write(0x2001, pack("f", 1.5, -2.5).to_bytes(8, "little"))
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], pack("d", 1.5, -2.5))

        # CVTPD2PS narrows two doubles into the low 64 bits.
        cpu = cpu_for(bytes.fromhex("66 0f 5a c1 f4"))
        cpu.xmm["xmm1"] = pack("d", 1.5, -2.5)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], pack("f", 1.5, -2.5, 0.0, 0.0))

    def test_sse_unpack_aliases_and_word_insert_extract(self):
        def dwords(*values):
            return sum((value & 0xFFFFFFFF) << (32 * index)
                       for index, value in enumerate(values))

        def qwords(*values):
            return sum((value & ((1 << 64) - 1)) << (64 * index)
                       for index, value in enumerate(values))

        # UNPCKLPS/UNPCKHPS interleave the low or high dword pairs.
        cpu = cpu_for(bytes.fromhex("0f 14 c1 f4"))
        cpu.xmm.update({"xmm0": dwords(1, 2, 3, 4),
                        "xmm1": dwords(10, 20, 30, 40)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(1, 10, 2, 20))

        cpu = cpu_for(bytes.fromhex("0f 15 c1 f4"))
        cpu.xmm.update({"xmm0": dwords(1, 2, 3, 4),
                        "xmm1": dwords(10, 20, 30, 40)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(3, 30, 4, 40))

        # The 66-prefixed forms operate on qword halves.
        cpu = cpu_for(bytes.fromhex("66 0f 14 c1 f4"))
        cpu.xmm.update({"xmm0": qwords(1, 2), "xmm1": qwords(10, 20)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], qwords(1, 10))

        cpu = cpu_for(bytes.fromhex("66 0f 15 c1 f4"))
        cpu.xmm.update({"xmm0": qwords(1, 2), "xmm1": qwords(10, 20)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], qwords(2, 20))

        # PINSRW inserts the low word of a GPR or m16 into one lane.
        cpu = cpu_for(bytes.fromhex("66 0f c4 c1 03 f4"))
        cpu.regs["rcx"] = 0x1234BEEF
        cpu.xmm["xmm0"] = 0
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], 0xBEEF << 48)

        cpu = cpu_for(bytes.fromhex("66 0f c4 03 01 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2000, (0xABCD).to_bytes(2, "little"))
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], 0xABCD << 16)

        # PEXTRW zero-extends one word lane into r32.
        cpu = cpu_for(bytes.fromhex("66 0f c5 c1 02 f4"))
        cpu.regs["rax"] = 0xFFFFFFFFFFFFFFFF
        cpu.xmm["xmm1"] = 0x123456789ABCDEF0
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x5678)

        cpu = cpu_for(bytes.fromhex("66 0f c5 03 00"))
        cpu.regs["rbx"] = 0x2000
        with self.assertRaises(UnsupportedInstruction):
            cpu.step()

    def test_sse_three_byte_map_integer_operations(self):
        def dwords(*values):
            return sum((value & 0xFFFFFFFF) << (32 * index)
                       for index, value in enumerate(values))

        def qwords(*values):
            return sum((value & ((1 << 64) - 1)) << (64 * index)
                       for index, value in enumerate(values))

        def bytes16(*values):
            return int.from_bytes(bytes(value & 0xFF for value in values), "little")

        def words8(*values):
            return sum((value & 0xFFFF) << (16 * index)
                       for index, value in enumerate(values))

        # PSHUFB selects bytes; mask bits 7 clear the lane.
        cpu = cpu_for(bytes.fromhex("66 0f 38 00 c1 f4"))
        cpu.xmm.update({"xmm0": bytes16(*range(16)),
                        "xmm1": bytes16(0x00, 0x80, 0x01, 0x80,
                                        0x02, 0x80, 0x03, 0x80,
                                        0x04, 0x80, 0x05, 0x80,
                                        0x06, 0x80, 0x07, 0x80)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         bytes16(0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0))

        # PTEST sets ZF and CF for zero intersections and subsets.
        cpu = cpu_for(bytes.fromhex("66 0f 38 17 c1 f4"))
        cpu.xmm.update({"xmm0": 0, "xmm1": 0})
        cpu.run()
        self.assertTrue(cpu.flags["zf"])
        self.assertTrue(cpu.flags["cf"])

        cpu = cpu_for(bytes.fromhex("66 0f 38 17 c1 f4"))
        cpu.xmm.update({"xmm0": 0, "xmm1": 1})
        cpu.run()
        self.assertTrue(cpu.flags["zf"])
        self.assertFalse(cpu.flags["cf"])

        cpu = cpu_for(bytes.fromhex("66 0f 38 17 c1 f4"))
        cpu.xmm.update({"xmm0": 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF, "xmm1": 1})
        cpu.run()
        self.assertFalse(cpu.flags["zf"])
        self.assertTrue(cpu.flags["cf"])

        # PABSB takes byte magnitudes, keeping the signed minimum unchanged.
        cpu = cpu_for(bytes.fromhex("66 0f 38 1c c1 f4"))
        cpu.xmm["xmm1"] = bytes16(0xFF, 0x01, 0x80, 0x00)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], bytes16(1, 1, 0x80, 0))

        # PMOVSXBW sign-extends eight bytes into eight words.
        cpu = cpu_for(bytes.fromhex("66 0f 38 20 c1 f4"))
        cpu.xmm["xmm1"] = bytes16(0xFF, 0x02, 0x80, 0x7F)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         words8(0xFFFF, 2, 0xFF80, 0x7F,
                                0, 0, 0, 0))

        # PMOVZXBW zero-extends instead.
        cpu = cpu_for(bytes.fromhex("66 0f 38 30 c1 f4"))
        cpu.xmm["xmm1"] = bytes16(0xFF, 0x02)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], words8(0xFF, 2, 0, 0, 0, 0, 0, 0))

        # PMINSD selects signed dword minima.
        cpu = cpu_for(bytes.fromhex("66 0f 38 39 c1 f4"))
        cpu.xmm.update({"xmm0": dwords(5, -3, 0, 9),
                        "xmm1": dwords(2, -7, 1, 8)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(2, -7, 0, 8))

        # PMULLD multiplies dword lanes and keeps the low 32 bits.
        cpu = cpu_for(bytes.fromhex("66 0f 38 40 c1 f4"))
        cpu.xmm.update({"xmm0": dwords(2, 3, 4, 5),
                        "xmm1": dwords(4, 5, 6, 7)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(8, 15, 24, 35))

        # PMULDQ multiplies signed dwords 0 and 2 into qword lanes.
        cpu = cpu_for(bytes.fromhex("66 0f 38 28 c1 f4"))
        cpu.xmm.update({"xmm0": dwords(-2, 99, 3, 99),
                        "xmm1": dwords(5, 99, -4, 99)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], qwords(-10, -12))

        # PCMPEQQ produces qword masks.
        cpu = cpu_for(bytes.fromhex("66 0f 38 29 c1 f4"))
        cpu.xmm.update({"xmm0": qwords(1, 2), "xmm1": qwords(1, 3)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], qwords(0xFFFFFFFFFFFFFFFF, 0))

        # PACKUSDW saturates signed dwords into unsigned words.
        cpu = cpu_for(bytes.fromhex("66 0f 38 2b c1 f4"))
        cpu.xmm.update({"xmm0": dwords(-1, 70000, 5, 6),
                        "xmm1": dwords(0, 1, 2, 3)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         words8(0, 0xFFFF, 5, 6, 0, 1, 2, 3))

    def test_sse_three_byte_map_3a_operations(self):
        def f32(value):
            return int.from_bytes(struct.pack("<f", value), "little")

        def f64(value):
            return int.from_bytes(struct.pack("<d", value), "little")

        def dwords(*values):
            return sum((value & 0xFFFFFFFF) << (32 * index)
                       for index, value in enumerate(values))

        def qwords(*values):
            return sum((value & ((1 << 64) - 1)) << (64 * index)
                       for index, value in enumerate(values))

        def bytes16(*values):
            return int.from_bytes(bytes(value & 0xFF for value in values), "little")

        def words8(*values):
            return sum((value & 0xFFFF) << (16 * index)
                       for index, value in enumerate(values))

        lanes = bytes16(*range(16))

        # PEXTRB/PEXTRW/PEXTRD/PEXTRQ extract one lane into a GPR.
        for code, initial, expected in (
            ("66 0f 3a 14 c0 03", 0, 3),
            ("66 0f 3a 15 c0 02", 0x123456789ABCDEF0, 0x5678),
            ("66 0f 3a 16 c0 01", 0x1122334455667788, 0x11223344),
            ("66 48 0f 3a 16 c0 00", 0x1122334455667788,
             0x1122334455667788),
        ):
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code + " f4"))
                cpu.regs["rax"] = 0xFFFFFFFFFFFFFFFF
                cpu.xmm["xmm0"] = initial if initial else lanes
                cpu.run()
                self.assertEqual(cpu.regs["rax"], expected)

        # PEXTRB to memory writes exactly one byte.
        cpu = cpu_for(bytes.fromhex("66 0f 3a 14 03 04 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.xmm["xmm0"] = lanes
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2000, 1), b"\x04")

        # PINSRB/PINSRD insert into the selected lane.
        cpu = cpu_for(bytes.fromhex("66 0f 3a 20 c1 05 f4"))
        cpu.regs["rcx"] = 0x1234AB
        cpu.xmm["xmm0"] = 0
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], 0xAB << 40)

        cpu = cpu_for(bytes.fromhex("66 0f 3a 22 c1 02 f4"))
        cpu.regs["rcx"] = 0x1122334455667788
        cpu.xmm["xmm0"] = 0
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], 0x55667788 << 64)

        # PALIGNR shifts across the destination:source concatenation.
        cpu = cpu_for(bytes.fromhex("66 0f 3a 0f c1 04 f4"))
        cpu.xmm.update({"xmm0": lanes,
                        "xmm1": bytes16(*range(0xA0, 0xB0))})
        cpu.run()
        expected = bytes16(*range(0xA4, 0xB0), 0, 1, 2, 3)
        self.assertEqual(cpu.xmm["xmm0"], expected)

        # ROUNDPS with floor, truncate and nearest modes.
        values = sum(f32(value) << (32 * index) for index, value in
                     enumerate((1.5, 2.4, -1.5, 2.5)))
        for immediate, expected_lanes in ((1, (1.0, 2.0, -2.0, 2.0)),
                                          (3, (1.0, 2.0, -1.0, 2.0)),
                                          (0, (2.0, 2.0, -2.0, 2.0))):
            with self.subTest(mode=immediate):
                cpu = cpu_for(bytes.fromhex(
                    f"66 0f 3a 08 c1 {immediate:02x} f4"))
                cpu.xmm["xmm1"] = values
                cpu.run()
                self.assertEqual(
                    cpu.xmm["xmm0"],
                    sum(f32(value) << (32 * index)
                        for index, value in enumerate(expected_lanes)))

        # ROUNDSD is scalar: only the low lane changes and bits 64..127 of the
        # destination are preserved.
        upper = 0xFFFFFFFFFFFFFFFF0000000000000000
        cpu = cpu_for(bytes.fromhex("66 0f 3a 0b c1 01 f4"))
        cpu.xmm.update({"xmm0": upper, "xmm1": f64(-1.5)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], upper | f64(-2.0))

        # BLENDPS/BLENDPD/PBLENDW select lanes with the immediate mask.
        cpu = cpu_for(bytes.fromhex("66 0f 3a 0c c1 05 f4"))
        cpu.xmm.update({"xmm0": dwords(1, 2, 3, 4),
                        "xmm1": dwords(10, 20, 30, 40)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(10, 2, 30, 4))

        cpu = cpu_for(bytes.fromhex("66 0f 3a 0d c1 02 f4"))
        cpu.xmm.update({"xmm0": qwords(1, 2), "xmm1": qwords(10, 20)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], qwords(1, 20))

        cpu = cpu_for(bytes.fromhex("66 0f 3a 0e c1 0f f4"))
        cpu.xmm.update({"xmm0": words8(*range(8)),
                        "xmm1": words8(*range(10, 18))})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], words8(10, 11, 12, 13, 4, 5, 6, 7))

        # Unknown entries in the map are rejected.
        cpu = cpu_for(bytes.fromhex("66 0f 3a ff c1 00"))
        with self.assertRaises(UnsupportedInstruction):
            cpu.step()

    def test_movbe_variable_blends_and_pclmulqdq(self):
        def dwords(*values):
            return sum((value & 0xFFFFFFFF) << (32 * index)
                       for index, value in enumerate(values))

        def qwords(*values):
            return sum((value & ((1 << 64) - 1)) << (64 * index)
                       for index, value in enumerate(values))

        def bytes16(*values):
            return int.from_bytes(bytes(value & 0xFF for value in values), "little")

        # MOVBE loads and stores byte-swapped integers.
        cpu = cpu_for(bytes.fromhex("0f 38 f0 03 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2000, bytes.fromhex("44 33 22 11"))
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x44332211)

        cpu = cpu_for(bytes.fromhex("48 0f 38 f0 03 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2000, bytes.fromhex("11 22 33 44 55 66 77 88"))
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x1122334455667788)

        cpu = cpu_for(bytes.fromhex("0f 38 f1 03 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.regs["rax"] = 0x11223344
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2000, 4), bytes.fromhex("11 22 33 44"))

        # MOVBE requires memory, and PSHUFB-style entries need the 66 prefix.
        cpu = cpu_for(bytes.fromhex("0f 38 f0 c1"))
        with self.assertRaises(UnsupportedInstruction):
            cpu.step()
        cpu = cpu_for(bytes.fromhex("0f 38 00 c1"))
        with self.assertRaises(UnsupportedInstruction):
            cpu.step()

        # PBLENDVB uses the high bit of each XMM0 byte as the mask.
        cpu = cpu_for(bytes.fromhex("66 0f 38 10 d1 f4"))
        cpu.xmm.update({"xmm0": bytes16(*([0x80, 0x00] * 8)),
                        "xmm1": bytes16(*[0xA0 + index for index in range(16)]),
                        "xmm2": bytes16(*range(16))})
        cpu.run()
        expected = bytes16(*[0xA0 + index if index % 2 == 0 else index
                             for index in range(16)])
        self.assertEqual(cpu.xmm["xmm2"], expected)

        # BLENDVPS/BLENDVPD use the lane sign bits of XMM0.
        cpu = cpu_for(bytes.fromhex("66 0f 38 14 d1 f4"))
        cpu.xmm.update({"xmm0": dwords(0, 0x80000000, 0, 0x80000000),
                        "xmm1": dwords(10, 20, 30, 40),
                        "xmm2": dwords(1, 2, 3, 4)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm2"], dwords(1, 20, 3, 40))

        cpu = cpu_for(bytes.fromhex("66 0f 38 15 d1 f4"))
        cpu.xmm.update({"xmm0": qwords(0x8000000000000000, 0),
                        "xmm1": qwords(10, 20), "xmm2": qwords(1, 2)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm2"], qwords(10, 2))

        # PCLMULQDQ multiplies qwords without carries: 3 * 3 = 5.
        cpu = cpu_for(bytes.fromhex("66 0f 3a 44 d1 00 f4"))
        cpu.xmm.update({"xmm1": 3, "xmm2": 3})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm2"], 5)

        cpu = cpu_for(bytes.fromhex("66 0f 3a 44 d1 10 f4"))
        cpu.xmm.update({"xmm1": qwords(0, 3), "xmm2": 3})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm2"], 5)

    def test_ssse3_horizontal_and_signed_packed_operations(self):
        def dwords(*values):
            return sum((value & 0xFFFFFFFF) << (32 * index)
                       for index, value in enumerate(values))

        def words8(*values):
            return sum((value & 0xFFFF) << (16 * index)
                       for index, value in enumerate(values))

        def bytes16(*values):
            return int.from_bytes(bytes(value & 0xFF for value in values), "little")

        # PHADDW adds adjacent word pairs from each operand.
        cpu = cpu_for(bytes.fromhex("66 0f 38 01 c1 f4"))
        cpu.xmm.update({"xmm0": words8(1, 2, 3, 4, 5, 6, 7, 8),
                        "xmm1": words8(10, 20, 30, 40, 50, 60, 70, 80)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         words8(3, 7, 11, 15, 30, 70, 110, 150))

        # PHADDD adds adjacent dword pairs.
        cpu = cpu_for(bytes.fromhex("66 0f 38 02 c1 f4"))
        cpu.xmm.update({"xmm0": dwords(1, 2, 3, 4),
                        "xmm1": dwords(10, 20, 30, 40)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(3, 7, 30, 70))

        # PHADDSW saturates signed word sums.
        cpu = cpu_for(bytes.fromhex("66 0f 38 03 c1 f4"))
        cpu.xmm.update({"xmm0": words8(0x7FFF, 1, 0, 0, 0, 0, 0, 0),
                        "xmm1": 0})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], words8(0x7FFF, 0, 0, 0, 0, 0, 0, 0))

        # PHSUBW subtracts adjacent pairs.
        cpu = cpu_for(bytes.fromhex("66 0f 38 05 c1 f4"))
        cpu.xmm.update({"xmm0": words8(5, 2, 9, 1, 0, 0, 0, 0),
                        "xmm1": words8(10, 3, 8, 4, 0, 0, 0, 0)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         words8(3, 8, 0, 0, 7, 4, 0, 0))

        # PMADDUBSW multiplies unsigned destination bytes by signed source bytes.
        cpu = cpu_for(bytes.fromhex("66 0f 38 04 c1 f4"))
        cpu.xmm.update({"xmm0": bytes16(1, 2, 3, 4),
                        "xmm1": bytes16(10, 20, 30, 40)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], words8(50, 250, 0, 0, 0, 0, 0, 0))

        # PSIGNB copies, negates or zeroes destination bytes by source sign.
        cpu = cpu_for(bytes.fromhex("66 0f 38 08 c1 f4"))
        cpu.xmm.update({"xmm0": bytes16(1, 2, 3, 4),
                        "xmm1": bytes16(0xFF, 0x00, 0x01, 0xFF)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         bytes16(0xFF, 0x00, 0x03, 0xFC))

        # PMULHRSW keeps the rounded high half of signed word products.
        cpu = cpu_for(bytes.fromhex("66 0f 38 0b c1 f4"))
        cpu.xmm.update({"xmm0": words8(0x4000, 0, 0, 0, 0, 0, 0, 0),
                        "xmm1": words8(0x4000, 0, 0, 0, 0, 0, 0, 0)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], words8(0x2000, 0, 0, 0, 0, 0, 0, 0))

        # PMADDWD sums two signed word products into each dword.
        cpu = cpu_for(bytes.fromhex("66 0f f5 c1 f4"))
        cpu.xmm.update({"xmm0": words8(1, 2, 3, 4),
                        "xmm1": words8(5, 6, 7, 8)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(17, 53, 0, 0))

    def test_crc32_and_nontemporal_stores(self):
        # CRC-32C over "123456789" split into 4 + 4 + 1 byte updates.
        cpu = cpu_for(bytes.fromhex(
            "f2 0f 38 f1 03 "
            "f2 0f 38 f1 43 04 "
            "f2 0f 38 f0 43 08 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2000, b"123456789")
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x58E3FA20)

        # The 64-bit source form processes eight bytes per instruction.
        cpu = cpu_for(bytes.fromhex("f2 48 0f 38 f1 03 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2000, b"12345678")
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0xECAF3210)

        # Other F2 0F 38 entries are still rejected.
        cpu = cpu_for(bytes.fromhex("f2 0f 38 00 c1"))
        with self.assertRaises(UnsupportedInstruction):
            cpu.step()

        # MOVNTPS/MOVNTPD/MOVNTDQ store a full register and require alignment.
        payload = int.from_bytes(bytes(range(16)), "little")
        for code in ("0f 2b 03", "66 0f 2b 03", "66 0f e7 03"):
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code + " f4"))
                cpu.regs["rbx"] = 0x2020
                cpu.xmm["xmm0"] = payload
                cpu.run()
                self.assertEqual(cpu.memory.read(0x2020, 16),
                                 bytes(range(16)))

        for code in ("0f 2b 43 04", "66 0f 2b 43 04", "66 0f e7 43 04"):
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code))
                cpu.regs["rbx"] = 0x2000
                with self.assertRaisesRegex(MemoryFault, "unaligned"):
                    cpu.step()

    def test_cpuid_synthetic_identity_and_rdtsc(self):
        # Leaf 0 exposes the Xpider vendor string and no higher basic leaf.
        cpu = cpu_for(bytes.fromhex("0f a2 f4"))
        cpu.regs.update(rax=0, rcx=0)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 1)
        vendor = (cpu.regs["rbx"].to_bytes(4, "little")
                  + cpu.regs["rdx"].to_bytes(4, "little")
                  + cpu.regs["rcx"].to_bytes(4, "little"))
        self.assertEqual(vendor, b"Xpider      ")

        # Leaf 1 advertises the conservative synthetic feature set.
        cpu = cpu_for(bytes.fromhex("0f a2 f4"))
        cpu.regs["rax"] = 1
        cpu.run()
        self.assertTrue(cpu.regs["rdx"] & (1 << 4))   # TSC
        self.assertTrue(cpu.regs["rdx"] & (1 << 8))   # CMPXCHG8B
        self.assertTrue(cpu.regs["rdx"] & (1 << 15))  # CMOV
        self.assertTrue(cpu.regs["rdx"] & (1 << 25))  # SSE
        self.assertTrue(cpu.regs["rdx"] & (1 << 26))  # SSE2
        self.assertTrue(cpu.regs["rcx"] & (1 << 13))  # CX16
        self.assertTrue(cpu.regs["rcx"] & (1 << 23))  # POPCNT
        self.assertFalse(cpu.regs["rcx"] & (1 << 28))  # AVX

        # Extended leaves expose long mode and the Xpider brand string.
        cpu = cpu_for(bytes.fromhex("0f a2 f4"))
        cpu.regs["rax"] = 0x80000000
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x80000004)

        brand = b""
        for leaf in (0x80000002, 0x80000003, 0x80000004):
            cpu = cpu_for(bytes.fromhex("0f a2 f4"))
            cpu.regs["rax"] = leaf
            cpu.run()
            brand += b"".join(cpu.regs[name].to_bytes(4, "little")
                              for name in ("rax", "rbx", "rcx", "rdx"))
        self.assertEqual(brand.rstrip(b"\0"), b"Xpider Virtual CPU")

        # Unknown leaves return zero without touching the flags.
        cpu = cpu_for(bytes.fromhex("0f a2 f4"))
        cpu.regs["rax"] = 0x12345678
        cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
        original_flags = cpu.flags.copy()
        cpu.run()
        self.assertEqual((cpu.regs["rax"], cpu.regs["rbx"],
                          cpu.regs["rcx"], cpu.regs["rdx"]), (0, 0, 0, 0))
        self.assertEqual(cpu.flags, original_flags)

        # RDTSC reads the deterministic per-step counter; EDX is zero for
        # small values and repeated runs are identical.
        for _ in range(2):
            cpu = cpu_for(bytes.fromhex("0f 31 f4"))
            cpu.run()
            self.assertEqual(cpu.regs["rax"], 1)
            self.assertEqual(cpu.regs["rdx"], 0)

        cpu = cpu_for(bytes.fromhex("0f 31 0f 31 f4"))
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 2)
        self.assertEqual(cpu.regs["rdx"], 0)

    def test_vex_vector_moves_and_zeroing(self):
        value = int.from_bytes(bytes(range(32)), "little")

        # VMOVAPS ymm0, ymm1 (C5 FC 28 C1) copies both halves.
        cpu = cpu_for(bytes.fromhex("c5 fc 28 c1 f4"))
        cpu.xmm["xmm1"] = value & ((1 << 128) - 1)
        cpu.ymm_high[1] = value >> 128
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], value & ((1 << 128) - 1))
        self.assertEqual(cpu.ymm_high[0], value >> 128)

        # Register-to-register store form (C5 FC 29 C1) copies ymm0 to ymm1.
        cpu = cpu_for(bytes.fromhex("c5 fc 29 c1 f4"))
        cpu.xmm["xmm0"] = value & ((1 << 128) - 1)
        cpu.ymm_high[0] = value >> 128
        cpu.run()
        self.assertEqual(cpu.xmm["xmm1"], value & ((1 << 128) - 1))
        self.assertEqual(cpu.ymm_high[1], value >> 128)

        # A 256-bit aligned memory load and store round-trip 32 bytes.
        cpu = cpu_for(bytes.fromhex("c5 fc 28 03 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2000, value.to_bytes(32, "little"))
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], value & ((1 << 128) - 1))
        self.assertEqual(cpu.ymm_high[0], value >> 128)

        cpu = cpu_for(bytes.fromhex("c5 fc 29 03 f4"))
        cpu.regs["rbx"] = 0x2020
        cpu.xmm["xmm0"] = value & ((1 << 128) - 1)
        cpu.ymm_high[0] = value >> 128
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2020, 32), value.to_bytes(32, "little"))

        # VMOVAPS requires 32-byte alignment while VMOVUPS does not.
        cpu = cpu_for(bytes.fromhex("c5 fc 28 43 01"))
        cpu.regs["rbx"] = 0x2000
        with self.assertRaisesRegex(MemoryFault, "unaligned 256-bit"):
            cpu.step()

        cpu = cpu_for(bytes.fromhex("c5 fc 10 43 01 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2001, value.to_bytes(32, "little"))
        cpu.run()
        self.assertEqual(cpu.ymm_high[0], value >> 128)

        # VMOVDQA/VMOVDQU 128 and 256 forms.
        cpu = cpu_for(bytes.fromhex("c5 f9 6f c1 f4"))
        cpu.xmm["xmm1"] = 0x112233445566778899AABBCCDDEEFF00
        cpu.ymm_high[1] = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         0x112233445566778899AABBCCDDEEFF00)
        self.assertEqual(cpu.ymm_high[0], 0)

        cpu = cpu_for(bytes.fromhex("c5 fe 6f c1 f4"))
        cpu.xmm["xmm1"] = value & ((1 << 128) - 1)
        cpu.ymm_high[1] = value >> 128
        cpu.run()
        self.assertEqual(cpu.ymm_high[0], value >> 128)

        # VMOVSS merges into the vvvv upper bits and clears the YMM half.
        # C5 EA 10 C1: vvvv=xmm2, source=xmm1, destination=xmm0.
        cpu = cpu_for(bytes.fromhex("c5 ea 10 c1 f4"))
        cpu.xmm.update({"xmm0": 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF,
                        "xmm1": 0x112233445566778899AABBCC3F800000,
                        "xmm2": 0xAAAAAAAAAAAAAAAAAAAAAAAA00000000})
        cpu.ymm_high[0] = 0x1234
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         0xAAAAAAAAAAAAAAAAAAAAAAAA3F800000)
        self.assertEqual(cpu.ymm_high[0], 0)

        # VMOVSD uses 64 bits and the F2 equivalent.
        cpu = cpu_for(bytes.fromhex("c5 eb 10 c1 f4"))
        cpu.xmm.update({"xmm0": 0, "xmm1": 0x1122334455667788,
                        "xmm2": 0xAAAAAAAAAAAAAAAA0000000000000000})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         0xAAAAAAAAAAAAAAAA1122334455667788)

        # Store forms update only the low lane of a register destination.
        cpu = cpu_for(bytes.fromhex("c5 fa 11 c1 f4"))
        cpu.xmm.update({"xmm0": 0x1122334455667788,
                        "xmm1": 0xAAAAAAAAAAAAAAAA0000000000000000})
        cpu.ymm_high[1] = 0x1234
        cpu.run()
        self.assertEqual(cpu.xmm["xmm1"],
                         0xAAAAAAAAAAAAAAAA0000000055667788)
        self.assertEqual(cpu.ymm_high[1], 0)

        cpu = cpu_for(bytes.fromhex("c5 fa 11 03 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.xmm["xmm0"] = 0x1122334455667788
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2000, 4), bytes.fromhex("88 77 66 55"))

        # VZEROUPPER keeps the XMM halves and clears every upper half;
        # VZEROALL clears everything.
        cpu = cpu_for(bytes.fromhex("c5 f8 77 f4"))
        cpu.xmm["xmm0"] = 0x1234
        cpu.ymm_high.update({index: 0xABCD for index in range(16)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], 0x1234)
        self.assertTrue(all(value == 0 for value in cpu.ymm_high.values()))

        cpu = cpu_for(bytes.fromhex("c5 fc 77 f4"))
        cpu.xmm["xmm0"] = 0x1234
        cpu.ymm_high[0] = 0xABCD
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], 0)
        self.assertEqual(cpu.ymm_high[0], 0)

        # Unsupported VEX forms are rejected: a 256-bit scalar move has no
        # encoding this runtime models (VCVTDQ2PS and friends are supported).
        for code in ("c5 ee 10 c1",):
            with self.subTest(code=code):
                cpu = cpu_for(bytes.fromhex(code))
                with self.assertRaises(UnsupportedInstruction):
                    cpu.step()

    def test_vex_floating_point_arithmetic_and_conversions(self):
        def f32(value):
            return int.from_bytes(struct.pack("<f", value), "little")

        def f64(value):
            return int.from_bytes(struct.pack("<d", value), "little")

        def pack32(*values):
            result = 0
            for index, value in enumerate(values):
                bits = value if isinstance(value, int) else f32(value)
                result |= (bits & 0xFFFFFFFF) << (32 * index)
            return result

        def pack64(*values):
            result = 0
            for index, value in enumerate(values):
                bits = value if isinstance(value, int) else f64(value)
                result |= (bits & ((1 << 64) - 1)) << (64 * index)
            return result

        # VADDPS ymm0, ymm1, ymm2 adds eight lanes and writes all 256 bits.
        cpu = cpu_for(bytes.fromhex("c5 f4 58 c2 f4"))
        cpu.xmm["xmm1"] = pack32(1.0, 2.0, 3.0, 4.0)
        cpu.ymm_high[1] = pack32(5.0, 6.0, 7.0, 8.0)
        cpu.xmm["xmm2"] = pack32(10.0, 20.0, 30.0, 40.0)
        cpu.ymm_high[2] = pack32(50.0, 60.0, 70.0, 80.0)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], pack32(11.0, 22.0, 33.0, 44.0))
        self.assertEqual(cpu.ymm_high[0], pack32(55.0, 66.0, 77.0, 88.0))

        # VADDPD ymm0, ymm1, ymm2 covers four double lanes.
        cpu = cpu_for(bytes.fromhex("c5 f5 58 c2 f4"))
        cpu.xmm["xmm1"] = pack64(1.5, 2.5)
        cpu.ymm_high[1] = pack64(3.5, 4.5)
        cpu.xmm["xmm2"] = pack64(0.5, 0.25)
        cpu.ymm_high[2] = pack64(0.125, 0.0625)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], pack64(2.0, 2.75))
        self.assertEqual(cpu.ymm_high[0], pack64(3.625, 4.5625))

        # VADDSS xmm0, xmm1, xmm2 copies upper XMM bits from xmm1.
        cpu = cpu_for(bytes.fromhex("c5 f2 58 c2 f4"))
        cpu.xmm.update({"xmm1": pack32(1.5, 2.0, 3.0, 4.0), "xmm2": f32(2.25)})
        cpu.ymm_high[0] = 0x1234
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], pack32(3.75, 2.0, 3.0, 4.0))
        self.assertEqual(cpu.ymm_high[0], 0)

        # VSQRTPS ymm0, ymm2 takes the square root of each source lane.
        cpu = cpu_for(bytes.fromhex("c5 fc 51 c2 f4"))
        cpu.xmm["xmm2"] = pack32(4.0, 9.0, 16.0, 25.0)
        cpu.ymm_high[2] = pack32(36.0, 49.0, 64.0, 81.0)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], pack32(2.0, 3.0, 4.0, 5.0))
        self.assertEqual(cpu.ymm_high[0], pack32(6.0, 7.0, 8.0, 9.0))

        # VCMPPS ymm0, ymm1, ymm2, 0 produces equality masks per lane.
        cpu = cpu_for(bytes.fromhex("c5 f4 c2 c2 00 f4"))
        cpu.xmm["xmm1"] = pack32(1.0, 2.0, 3.0, 4.0)
        cpu.ymm_high[1] = pack32(5.0, 6.0, 7.0, 8.0)
        cpu.xmm["xmm2"] = pack32(1.0, 9.0, 3.0, 8.0)
        cpu.ymm_high[2] = pack32(5.0, 0.0, 7.0, 1.0)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         pack32(0xFFFFFFFF, 0, 0xFFFFFFFF, 0))
        self.assertEqual(cpu.ymm_high[0],
                         pack32(0xFFFFFFFF, 0, 0xFFFFFFFF, 0))

        # VCOMISS sets the unordered/ordered comparison flags.
        cpu = cpu_for(bytes.fromhex("c5 f8 2e c1 f4"))
        cpu.xmm.update({"xmm0": f32(1.0), "xmm1": f32(2.0)})
        cpu.run()
        self.assertTrue(cpu.flags["cf"])
        self.assertFalse(cpu.flags["zf"])

        # VCVTSI2SS merges the converted lane with the vvvv source.
        cpu = cpu_for(bytes.fromhex("c5 ea 2a c1 f4"))
        cpu.regs["rcx"] = 42
        cpu.xmm.update({"xmm2": 0xAAAAAAAAAAAAAAAAAAAAAAAA00000000})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         0xAAAAAAAAAAAAAAAAAAAAAAAA00000000 | f32(42.0))

        # VCVTSS2SI rounds to nearest even into a general-purpose register.
        cpu = cpu_for(bytes.fromhex("c5 fa 2d c1 f4"))
        cpu.xmm["xmm1"] = f32(2.5)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 2)

        # VCVTSS2SD merges the widened double with the vvvv upper bits.
        cpu = cpu_for(bytes.fromhex("c5 ea 5a c1 f4"))
        cpu.xmm.update({"xmm1": f32(1.5),
                        "xmm2": 0xAAAAAAAAAAAAAAAA0000000000000000})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         0xAAAAAAAAAAAAAAAA0000000000000000 | f64(1.5))

    def test_vex_integer_lane_operations(self):
        def dwords(*values):
            return sum((value & 0xFFFFFFFF) << (32 * index)
                       for index, value in enumerate(values))

        def qwords(*values):
            return sum((value & ((1 << 64) - 1)) << (64 * index)
                       for index, value in enumerate(values))

        def words8(*values):
            return sum((value & 0xFFFF) << (16 * index)
                       for index, value in enumerate(values))

        # VPADDD ymm0, ymm1, ymm2 adds eight dword lanes.
        cpu = cpu_for(bytes.fromhex("c5 f5 fe c2 f4"))
        cpu.xmm["xmm1"] = dwords(1, 2, 3, 4)
        cpu.ymm_high[1] = dwords(5, 6, 7, 8)
        cpu.xmm["xmm2"] = dwords(10, 20, 30, 40)
        cpu.ymm_high[2] = dwords(50, 60, 70, 80)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(11, 22, 33, 44))
        self.assertEqual(cpu.ymm_high[0], dwords(55, 66, 77, 88))

        # VPXOR ymm0, ymm1, ymm2 clears matching bits across 256 bits.
        cpu = cpu_for(bytes.fromhex("c5 f5 ef c2 f4"))
        cpu.xmm.update({"xmm1": 0x0F0F0F0F0F0F0F0F0F0F0F0F0F0F0F0F,
                        "xmm2": 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF})
        cpu.ymm_high[1] = 0x00FF00FF00FF00FF00FF00FF00FF00FF
        cpu.ymm_high[2] = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         0xF0F0F0F0F0F0F0F0F0F0F0F0F0F0F0F0)
        self.assertEqual(cpu.ymm_high[0],
                         0xFF00FF00FF00FF00FF00FF00FF00FF00)

        # VPCMPEQD produces all-ones masks for equal dword lanes.
        cpu = cpu_for(bytes.fromhex("c5 f5 76 c2 f4"))
        cpu.xmm["xmm1"] = dwords(1, 2, 3, 4)
        cpu.ymm_high[1] = dwords(5, 6, 7, 8)
        cpu.xmm["xmm2"] = dwords(1, 9, 3, 8)
        cpu.ymm_high[2] = dwords(5, 0, 7, 1)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         dwords(0xFFFFFFFF, 0, 0xFFFFFFFF, 0))
        self.assertEqual(cpu.ymm_high[0],
                         dwords(0xFFFFFFFF, 0, 0xFFFFFFFF, 0))

        # VPMULLW multiplies 16-bit lanes, keeping the low halves.
        cpu = cpu_for(bytes.fromhex("c5 f5 d5 c2 f4"))
        cpu.xmm["xmm1"] = words8(2, 3, 4, 5, 6, 7, 8, 9)
        cpu.xmm["xmm2"] = words8(3, 4, 5, 6, 7, 8, 9, 10)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         words8(6, 12, 20, 30, 42, 56, 72, 90))

        # VPMINSW picks signed word minima across all eight lanes.
        cpu = cpu_for(bytes.fromhex("c5 f5 ea c2 f4"))
        cpu.xmm["xmm1"] = words8(5, -3, 0, 9, 1, 2, 3, 4)
        cpu.xmm["xmm2"] = words8(2, -7, 1, 8, 0, 3, 2, 5)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         words8(2, -7, 0, 8, 0, 2, 2, 4))

        # VPADDQ in the 128-bit form updates one register and clears the YMM
        # upper half.
        cpu = cpu_for(bytes.fromhex("c5 f1 d4 c2 f4"))
        cpu.xmm["xmm1"] = qwords(1, 2)
        cpu.xmm["xmm2"] = qwords(10, 20)
        cpu.ymm_high[0] = 0x1234
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], qwords(11, 22))
        self.assertEqual(cpu.ymm_high[0], 0)

    def test_vex_compare_saturate_and_permute(self):
        def dwords(*values):
            return sum((value & 0xFFFFFFFF) << (32 * index)
                       for index, value in enumerate(values))

        def qwords(*values):
            return sum((value & ((1 << 64) - 1)) << (64 * index)
                       for index, value in enumerate(values))

        # VPCMPGTD ymm0, ymm1, ymm2 produces all-ones masks for greater lanes.
        cpu = cpu_for(bytes.fromhex("c5 f5 66 c2 f4"))
        cpu.xmm["xmm1"] = dwords(3, 1, 4, 1)
        cpu.ymm_high[1] = dwords(5, 9, 2, 6)
        cpu.xmm["xmm2"] = dwords(2, 7, 1, 8)
        cpu.ymm_high[2] = dwords(2, 8, 1, 8)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         dwords(0xFFFFFFFF, 0, 0xFFFFFFFF, 0))
        self.assertEqual(cpu.ymm_high[0],
                         dwords(0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0))

        # VPADDSB saturates at the signed byte limits.
        cpu = cpu_for(bytes.fromhex("c5 f1 ec c2 f4"))
        cpu.xmm["xmm1"] = 0x7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F
        cpu.xmm["xmm2"] = 0x01010101010101010101010101010101
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], 0x7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F)

        # VPERMQ selects 64-bit lanes with two bits of the immediate each.
        cpu = cpu_for(bytes.fromhex("c4 e3 fd 00 c2 1b f4"))
        cpu.xmm["xmm1"] = qwords(1, 2)
        cpu.ymm_high[1] = qwords(3, 4)
        cpu.xmm["xmm2"] = cpu.xmm["xmm1"]
        cpu.ymm_high[2] = cpu.ymm_high[1]
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], qwords(4, 3))
        self.assertEqual(cpu.ymm_high[0], qwords(2, 1))

    def test_vex_lane_local_and_256bit_operations(self):
        def dwords(*values):
            return sum((value & 0xFFFFFFFF) << (32 * index)
                       for index, value in enumerate(values))

        def qwords(*values):
            return sum((value & ((1 << 64) - 1)) << (64 * index)
                       for index, value in enumerate(values))

        def bytes32(*values):
            return int.from_bytes(bytes(value & 0xFF for value in values), "little")

        def f32(value):
            return int.from_bytes(struct.pack("<f", value), "little")

        def f64(value):
            return int.from_bytes(struct.pack("<d", value), "little")

        # VPSHUFD reverses dwords within each 128-bit lane.
        cpu = cpu_for(bytes.fromhex("c5 fd 70 c1 1b f4"))
        cpu.xmm["xmm1"] = dwords(1, 2, 3, 4)
        cpu.ymm_high[1] = dwords(5, 6, 7, 8)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(4, 3, 2, 1))
        self.assertEqual(cpu.ymm_high[0], dwords(8, 7, 6, 5))

        # VSHUFPS selects lanes per 128-bit lane.
        cpu = cpu_for(bytes.fromhex("c5 f4 c6 c2 1b f4"))
        cpu.xmm["xmm1"] = dwords(10, 11, 12, 13)
        cpu.ymm_high[1] = dwords(14, 15, 16, 17)
        cpu.xmm["xmm2"] = dwords(20, 21, 22, 23)
        cpu.ymm_high[2] = dwords(24, 25, 26, 27)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(13, 12, 21, 20))
        self.assertEqual(cpu.ymm_high[0], dwords(17, 16, 25, 24))

        # VPUNPCKLQDQ interleaves low qwords of each 128-bit lane.
        cpu = cpu_for(bytes.fromhex("c5 f5 6c c2 f4"))
        cpu.xmm["xmm1"] = qwords(1, 2)
        cpu.ymm_high[1] = qwords(3, 4)
        cpu.xmm["xmm2"] = qwords(10, 20)
        cpu.ymm_high[2] = qwords(30, 40)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], qwords(1, 10))
        self.assertEqual(cpu.ymm_high[0], qwords(3, 30))

        # VPSRLDQ shifts each 128-bit lane by whole bytes.
        value = int.from_bytes(bytes(range(32)), "little")
        cpu = cpu_for(bytes.fromhex("c5 fd 73 d8 04 f4"))
        cpu.xmm["xmm0"] = value & ((1 << 128) - 1)
        cpu.ymm_high[0] = value >> 128
        cpu.run()
        lane_mask = (1 << 128) - 1
        expected_low = (value & lane_mask) >> 32
        expected_high = ((value >> 128) & lane_mask) >> 32
        self.assertEqual(cpu.xmm["xmm0"], expected_low)
        self.assertEqual(cpu.ymm_high[0], expected_high)

        # A shift group writes VEX.vvvv and leaves the r/m source alone: the
        # ModRM.reg field is the opcode extension, not the destination.
        cpu = cpu_for(bytes.fromhex("c5 f5 72 f0 03 f4"))
        cpu.xmm["xmm0"] = 0x0000000100000001
        cpu.xmm["xmm1"] = 0xDEAD
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], 0x0000000100000001)
        self.assertEqual(cpu.xmm["xmm1"], 0x0000000800000008)

        cpu = cpu_for(bytes.fromhex("c5 f5 73 d8 04 f4"))
        cpu.xmm["xmm0"] = 0x0000000100000001
        cpu.xmm["xmm1"] = 0xDEAD
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], 0x0000000100000001)
        self.assertEqual(cpu.xmm["xmm1"], 0x1)

        # VPSHUFB shuffles bytes independently in each lane.
        source = bytes32(*range(32))
        mask = bytes32(*(list(range(15, -1, -1)) + list(range(31, 15, -1))))
        cpu = cpu_for(bytes.fromhex("c4 e2 75 00 c2 f4"))
        cpu.xmm["xmm1"] = source & ((1 << 128) - 1)
        cpu.ymm_high[1] = source >> 128
        cpu.xmm["xmm2"] = mask & ((1 << 128) - 1)
        cpu.ymm_high[2] = mask >> 128
        cpu.run()
        expected = bytes32(*(list(range(15, -1, -1))
                             + list(range(31, 15, -1))))
        self.assertEqual(cpu.xmm["xmm0"] | (cpu.ymm_high[0] << 128), expected)

        # VPALIGNR shifts within each 128-bit lane.
        cpu = cpu_for(bytes.fromhex("c4 e3 75 0f c2 04 f4"))
        cpu.xmm["xmm1"] = bytes32(*range(16))
        cpu.ymm_high[1] = bytes32(*range(16, 32))
        cpu.xmm["xmm2"] = bytes32(*range(0xA0, 0xB0))
        cpu.ymm_high[2] = bytes32(*range(0xB0, 0xC0))
        cpu.run()
        lane_mask = (1 << 128) - 1
        expected = bytes32(*(list(range(0xA4, 0xB0)) + [0, 1, 2, 3]
                             + list(range(0xB4, 0xC0)) + [16, 17, 18, 19]))
        self.assertEqual(cpu.xmm["xmm0"] | (cpu.ymm_high[0] << 128), expected)

        # VBROADCASTSS and VBROADCASTSD replicate low lanes.
        cpu = cpu_for(bytes.fromhex("c4 e2 7d 18 c1 f4"))
        cpu.xmm["xmm1"] = f32(1.5)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(*([f32(1.5)] * 4)))
        self.assertEqual(cpu.ymm_high[0], dwords(*([f32(1.5)] * 4)))

        cpu = cpu_for(bytes.fromhex("c4 e2 7d 19 c1 f4"))
        cpu.xmm["xmm1"] = f64(2.5)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], qwords(f64(2.5), f64(2.5)))
        self.assertEqual(cpu.ymm_high[0], qwords(f64(2.5), f64(2.5)))

        # VINSERTF128 replaces one lane of a 256-bit register.
        cpu = cpu_for(bytes.fromhex("c4 e3 75 18 c2 01 f4"))
        cpu.xmm["xmm1"] = dwords(1, 2, 3, 4)
        cpu.ymm_high[1] = dwords(5, 6, 7, 8)
        cpu.xmm["xmm2"] = dwords(10, 11, 12, 13)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(1, 2, 3, 4))
        self.assertEqual(cpu.ymm_high[0], dwords(10, 11, 12, 13))

        # VEXTRACTF128 extracts the selected lane and clears the YMM half.
        cpu = cpu_for(bytes.fromhex("c4 e3 7d 19 c8 01 f4"))
        cpu.xmm["xmm1"] = dwords(1, 2, 3, 4)
        cpu.ymm_high[1] = dwords(5, 6, 7, 8)
        cpu.ymm_high[0] = 0x1234
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(5, 6, 7, 8))
        self.assertEqual(cpu.ymm_high[0], 0)

        # VBLENDPS selects lanes across all eight dwords.
        cpu = cpu_for(bytes.fromhex("c4 e3 75 0c c2 aa f4"))
        cpu.xmm["xmm1"] = dwords(1, 2, 3, 4)
        cpu.ymm_high[1] = dwords(5, 6, 7, 8)
        cpu.xmm["xmm2"] = dwords(10, 20, 30, 40)
        cpu.ymm_high[2] = dwords(50, 60, 70, 80)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(1, 20, 3, 40))
        self.assertEqual(cpu.ymm_high[0], dwords(5, 60, 7, 80))

    def test_vex_integer_0f38_operations(self):
        def dwords(*values):
            return sum((value & 0xFFFFFFFF) << (32 * index)
                       for index, value in enumerate(values))

        def qwords(*values):
            return sum((value & ((1 << 64) - 1)) << (64 * index)
                       for index, value in enumerate(values))

        def words8(*values):
            return sum((value & 0xFFFF) << (16 * index)
                       for index, value in enumerate(values))

        # VPMOVSXBW widens the low 16 bytes of the source into 16 words.
        cpu = cpu_for(bytes.fromhex("c4 e2 7d 20 c1 f4"))
        cpu.xmm["xmm1"] = int.from_bytes(
            bytes([0xFF, 0x02, 0x80, 0x7F] + [0] * 12), "little")
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         words8(0xFFFF, 2, 0xFF80, 0x7F,
                                0, 0, 0, 0))
        self.assertEqual(cpu.ymm_high[0], 0)

        # VPABSD takes magnitudes across eight dword lanes.
        cpu = cpu_for(bytes.fromhex("c4 e2 7d 1e c1 f4"))
        cpu.xmm["xmm1"] = dwords(-1, 2, -3, 4)
        cpu.ymm_high[1] = dwords(5, -6, 7, -8)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(1, 2, 3, 4))
        self.assertEqual(cpu.ymm_high[0], dwords(5, 6, 7, 8))

        # VPMINSD selects signed minima across eight lanes.
        cpu = cpu_for(bytes.fromhex("c4 e2 75 39 c2 f4"))
        cpu.xmm["xmm1"] = dwords(5, -3, 0, 9)
        cpu.ymm_high[1] = dwords(1, 2, 3, 4)
        cpu.xmm["xmm2"] = dwords(2, -7, 1, 8)
        cpu.ymm_high[2] = dwords(0, 3, 2, 5)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(2, -7, 0, 8))
        self.assertEqual(cpu.ymm_high[0], dwords(0, 2, 2, 4))

        # VPMULLD multiplies dword lanes and keeps the low halves.
        cpu = cpu_for(bytes.fromhex("c4 e2 75 40 c2 f4"))
        cpu.xmm["xmm1"] = dwords(2, 3, 4, 5)
        cpu.ymm_high[1] = dwords(6, 7, 8, 9)
        cpu.xmm["xmm2"] = dwords(4, 5, 6, 7)
        cpu.ymm_high[2] = dwords(8, 9, 10, 11)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(8, 15, 24, 35))
        self.assertEqual(cpu.ymm_high[0], dwords(48, 63, 80, 99))

        # VPCMPEQQ masks equal qword lanes.
        cpu = cpu_for(bytes.fromhex("c4 e2 75 29 c2 f4"))
        cpu.xmm["xmm1"] = qwords(1, 2)
        cpu.ymm_high[1] = qwords(3, 4)
        cpu.xmm["xmm2"] = qwords(1, 9)
        cpu.ymm_high[2] = qwords(3, 8)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], qwords(0xFFFFFFFFFFFFFFFF, 0))
        self.assertEqual(cpu.ymm_high[0], qwords(0xFFFFFFFFFFFFFFFF, 0))

        # VPMULDQ multiplies signed even dwords into qword lanes.
        cpu = cpu_for(bytes.fromhex("c4 e2 75 28 c2 f4"))
        cpu.xmm["xmm1"] = dwords(-2, 99, 3, 99)
        cpu.ymm_high[1] = dwords(4, 99, 5, 99)
        cpu.xmm["xmm2"] = dwords(5, 99, -4, 99)
        cpu.ymm_high[2] = dwords(6, 99, 7, 99)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], qwords(-10, -12))
        self.assertEqual(cpu.ymm_high[0], qwords(24, 35))

        # VPACKUSDW saturates each 128-bit lane independently.
        cpu = cpu_for(bytes.fromhex("c4 e2 75 2b c2 f4"))
        cpu.xmm["xmm1"] = dwords(-1, 70000, 5, 6)
        cpu.ymm_high[1] = dwords(7, 8, 9, 10)
        cpu.xmm["xmm2"] = dwords(0, 1, 2, 3)
        cpu.ymm_high[2] = dwords(4, 5, 6, 7)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         words8(0, 0xFFFF, 5, 6, 0, 1, 2, 3))
        self.assertEqual(cpu.ymm_high[0],
                         words8(7, 8, 9, 10, 4, 5, 6, 7))

        # VPCMPGTQ compares signed qword lanes.
        cpu = cpu_for(bytes.fromhex("c4 e2 75 37 c2 f4"))
        cpu.xmm["xmm1"] = qwords(5, -1)
        cpu.ymm_high[1] = qwords(0, -5)
        cpu.xmm["xmm2"] = qwords(2, 0)
        cpu.ymm_high[2] = qwords(1, -6)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         qwords(0xFFFFFFFFFFFFFFFF, 0))
        self.assertEqual(cpu.ymm_high[0], qwords(0, 0xFFFFFFFFFFFFFFFF))

        # VPTEST sets ZF and CF for zero intersections and subsets.
        cpu = cpu_for(bytes.fromhex("c4 e2 79 17 c1 f4"))
        cpu.xmm.update({"xmm0": 0x8000000000000000, "xmm1": 0})
        cpu.run()
        self.assertTrue(cpu.flags["zf"])
        self.assertTrue(cpu.flags["cf"])

        cpu = cpu_for(bytes.fromhex("c4 e2 79 17 c1 f4"))
        cpu.xmm.update({"xmm0": 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF,
                        "xmm1": 1})
        cpu.run()
        self.assertFalse(cpu.flags["zf"])
        self.assertTrue(cpu.flags["cf"])

    def test_vperm2_lane_selection_and_zero_controls_exhaustive(self):
        chunks = [int.from_bytes(bytes([value]) * 16, "little")
                  for value in (0x11, 0x22, 0x33, 0x44)]
        for opcode in (0x06, 0x46):
            for imm in range(256):
                with self.subTest(opcode=opcode, imm=imm):
                    cpu = cpu_for(bytes((0xC4, 0xE3, 0x75, opcode, 0xC2, imm, 0xF4)))
                    cpu.xmm["xmm1"], cpu.ymm_high[1] = chunks[:2]
                    cpu.xmm["xmm2"], cpu.ymm_high[2] = chunks[2:]
                    cpu.flags["cf"] = True
                    flags = dict(cpu.flags)
                    cpu.run()
                    self.assertEqual(cpu.xmm["xmm0"], 0 if imm & 8 else chunks[imm & 3])
                    self.assertEqual(cpu.ymm_high[0], 0 if imm & 128 else chunks[(imm >> 4) & 3])
                    self.assertEqual((cpu.xmm["xmm1"], cpu.ymm_high[1]), tuple(chunks[:2]))
                    self.assertEqual((cpu.xmm["xmm2"], cpu.ymm_high[2]), tuple(chunks[2:]))
                    self.assertEqual(dict(cpu.flags), flags)

    def test_vperm2_memory_fault_and_reserved_width_preserve_destination(self):
        for opcode in (0x06, 0x46):
            for prefix in (0x71, 0xF5):
                with self.subTest(opcode=opcode, prefix=prefix):
                    # VEX.L=0 or VEX.W=1 are outside these encodings.
                    cpu = cpu_for(bytes((0xC4, 0xE3, prefix, opcode, 0xC2, 0x88, 0xF4)))
                    cpu.xmm["xmm0"], cpu.ymm_high[0] = 123, 456
                    with self.assertRaises(UnsupportedInstruction):
                        cpu.run()
                    self.assertEqual((cpu.xmm["xmm0"], cpu.ymm_high[0]), (123, 456))
            # Even the all-zero control cannot hide a missing m256 operand.
            cpu = cpu_for(bytes((0xC4, 0xE3, 0x75, opcode, 0, 0x88, 0xF4)))
            cpu.regs["rax"] = 0x20F0      # only 16 of 32 source bytes mapped
            cpu.xmm["xmm0"], cpu.ymm_high[0] = 123, 456
            with self.assertRaises(MemoryFault):
                cpu.run()
            self.assertEqual((cpu.xmm["xmm0"], cpu.ymm_high[0]), (123, 456))

    def test_vex_round_extract_insert_and_permutes(self):
        def dwords(*values):
            return sum((value & 0xFFFFFFFF) << (32 * index)
                       for index, value in enumerate(values))

        def f32(value):
            return int.from_bytes(struct.pack("<f", value), "little")

        # VROUNDPS ymm0, ymm1, 1 rounds each single toward negative infinity.
        cpu = cpu_for(bytes.fromhex("c4 e3 7d 08 c1 01 f4"))
        cpu.xmm["xmm1"] = dwords(f32(1.5), f32(2.4), f32(-1.5), f32(2.5))
        cpu.ymm_high[1] = dwords(f32(-0.5), f32(0.4), f32(9.5), f32(-9.5))
        cpu.run()
        expected = [1.0, 2.0, -2.0, 2.0, -1.0, 0.0, 9.0, -10.0]
        self.assertEqual(cpu.xmm["xmm0"],
                         dwords(*[f32(value) for value in expected[:4]]))
        self.assertEqual(cpu.ymm_high[0],
                         dwords(*[f32(value) for value in expected[4:]]))

        # VROUNDSS merges the rounded low lane with the vvvv source.
        cpu = cpu_for(bytes.fromhex("c4 e3 69 0a c1 01 f4"))
        cpu.xmm.update({"xmm1": f32(-1.5),
                        "xmm2": 0xAAAAAAAAAAAAAAAAAAAAAAAA00000000})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         0xAAAAAAAAAAAAAAAAAAAAAAAA00000000 | f32(-2.0))

        # VPEXTRD reads one dword lane into a GPR.
        cpu = cpu_for(bytes.fromhex("c4 e3 79 16 c8 01 f4"))
        cpu.regs["rax"] = 0xFFFFFFFFFFFFFFFF
        cpu.xmm["xmm1"] = dwords(0x11223344, 0x55667788, 0, 0)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x55667788)

        # VPINSRD inserts into the vvvv source and clears the YMM half.
        cpu = cpu_for(bytes.fromhex("c4 e3 69 22 c1 02 f4"))
        cpu.regs["rcx"] = 0xDEADBEEF
        cpu.xmm["xmm2"] = 0xAAAAAAAAAAAAAAAA0000000000000000
        cpu.ymm_high[0] = 0x1234
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         0xAAAAAAAADEADBEEF0000000000000000)
        self.assertEqual(cpu.ymm_high[0], 0)

        # VPERMILPS with an immediate reverses dword lanes per 128 bits.
        cpu = cpu_for(bytes.fromhex("c4 e3 7d 04 c1 1b f4"))
        cpu.xmm["xmm1"] = dwords(1, 2, 3, 4)
        cpu.ymm_high[1] = dwords(5, 6, 7, 8)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(4, 3, 2, 1))
        self.assertEqual(cpu.ymm_high[0], dwords(8, 7, 6, 5))

        # VPERM2F128 combines selected 128-bit lanes of both sources.
        cpu = cpu_for(bytes.fromhex("c4 e3 75 06 c2 20 f4"))
        cpu.xmm["xmm1"] = dwords(1, 2, 3, 4)
        cpu.ymm_high[1] = dwords(5, 6, 7, 8)
        cpu.xmm["xmm2"] = dwords(10, 11, 12, 13)
        cpu.ymm_high[2] = dwords(14, 15, 16, 17)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(1, 2, 3, 4))
        self.assertEqual(cpu.ymm_high[0], dwords(10, 11, 12, 13))

        # VBLENDVPS uses the is4 mask register's lane sign bits.
        cpu = cpu_for(bytes.fromhex("c4 e3 75 4a c2 30 f4"))
        cpu.xmm["xmm1"] = dwords(1, 2, 3, 4)
        cpu.ymm_high[1] = dwords(5, 6, 7, 8)
        cpu.xmm["xmm2"] = dwords(10, 20, 30, 40)
        cpu.ymm_high[2] = dwords(50, 60, 70, 80)
        cpu.xmm["xmm3"] = dwords(0, 0x80000000, 0, 0x80000000)
        cpu.ymm_high[3] = dwords(0, 0x80000000, 0, 0x80000000)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(1, 20, 3, 40))
        self.assertEqual(cpu.ymm_high[0], dwords(5, 60, 7, 80))

        # VPERMILPS with a variable mask selects per-lane dwords.
        cpu = cpu_for(bytes.fromhex("c4 e2 75 0c c2 f4"))
        cpu.xmm["xmm1"] = dwords(1, 2, 3, 4)
        cpu.ymm_high[1] = dwords(5, 6, 7, 8)
        cpu.xmm["xmm2"] = dwords(0, 1, 2, 3)
        cpu.ymm_high[2] = dwords(3, 2, 1, 0)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(1, 2, 3, 4))
        self.assertEqual(cpu.ymm_high[0], dwords(8, 7, 6, 5))

    def test_avx2_broadcast_permute_shift_and_lane_ops(self):
        def dwords(*values):
            return sum((value & 0xFFFFFFFF) << (32 * index)
                       for index, value in enumerate(values))

        def qwords(*values):
            return sum((value & ((1 << 64) - 1)) << (64 * index)
                       for index, value in enumerate(values))

        # VPBROADCASTD replicates the low dword across eight lanes.
        cpu = cpu_for(bytes.fromhex("c4 e2 7d 58 c1 f4"))
        cpu.xmm["xmm1"] = 0x1122334455667788
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(*([0x55667788] * 4)))
        self.assertEqual(cpu.ymm_high[0], dwords(*([0x55667788] * 4)))

        # VPBROADCASTQ replicates the low qword.
        cpu = cpu_for(bytes.fromhex("c4 e2 7d 59 c1 f4"))
        cpu.xmm["xmm1"] = 0x1122334455667788
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], qwords(0x1122334455667788,
                                                   0x1122334455667788))
        self.assertEqual(cpu.ymm_high[0], qwords(0x1122334455667788,
                                                 0x1122334455667788))

        # VPERMD permutes dwords using per-lane indices.
        cpu = cpu_for(bytes.fromhex("c4 e2 75 36 c2 f4"))
        cpu.xmm["xmm1"] = dwords(7, 6, 5, 4)
        cpu.ymm_high[1] = dwords(3, 2, 1, 0)
        cpu.xmm["xmm2"] = dwords(1, 2, 3, 4)
        cpu.ymm_high[2] = dwords(5, 6, 7, 8)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(8, 7, 6, 5))
        self.assertEqual(cpu.ymm_high[0], dwords(4, 3, 2, 1))

        # VPSLLVD shifts the vvvv lanes by the counts from the r/m operand.
        cpu = cpu_for(bytes.fromhex("c4 e2 75 47 c2 f4"))
        cpu.xmm["xmm1"] = dwords(1, 2, 3, 4)
        cpu.ymm_high[1] = dwords(5, 6, 7, 8)
        cpu.xmm["xmm2"] = dwords(1, 1, 1, 1)
        cpu.ymm_high[2] = dwords(0, 1, 2, 3)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(2, 4, 6, 8))
        self.assertEqual(cpu.ymm_high[0], dwords(5, 12, 28, 64))

        # VPSRLVD keeps the data in vvvv and the counts in r/m.
        cpu = cpu_for(bytes.fromhex("c4 e2 7d 45 ca f4"))
        cpu.xmm["xmm0"] = dwords(32, 28, 24, 20)
        cpu.ymm_high[0] = dwords(16, 12, 8, 4)
        cpu.xmm["xmm2"] = dwords(1, 1, 1, 1)
        cpu.ymm_high[2] = dwords(1, 1, 1, 1)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm1"], dwords(16, 14, 12, 10))
        self.assertEqual(cpu.ymm_high[1], dwords(8, 6, 4, 2))

        # VPSRAVD sign-fills when the count reaches the lane width.
        cpu = cpu_for(bytes.fromhex("c4 e2 7d 46 ca f4"))
        cpu.xmm["xmm0"] = dwords(0x80000000, 0xFFFFFFF0, 4, 0)
        cpu.ymm_high[0] = 0
        cpu.xmm["xmm2"] = dwords(1, 4, 40, 0)
        cpu.ymm_high[2] = 0
        cpu.run()
        self.assertEqual(cpu.xmm["xmm1"], dwords(0xC0000000, 0xFFFFFFFF, 0, 0))

        # VPERM2I128 composes lanes from both sources.
        cpu = cpu_for(bytes.fromhex("c4 e3 75 46 c2 20 f4"))
        cpu.xmm["xmm1"] = dwords(1, 2, 3, 4)
        cpu.ymm_high[1] = dwords(5, 6, 7, 8)
        cpu.xmm["xmm2"] = dwords(10, 11, 12, 13)
        cpu.ymm_high[2] = dwords(14, 15, 16, 17)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(1, 2, 3, 4))
        self.assertEqual(cpu.ymm_high[0], dwords(10, 11, 12, 13))

        # VINSERTI128/VEXTRACTI128 transfer one 128-bit lane.
        cpu = cpu_for(bytes.fromhex("c4 e3 75 38 c2 01 f4"))
        cpu.xmm["xmm1"] = dwords(1, 2, 3, 4)
        cpu.ymm_high[1] = dwords(5, 6, 7, 8)
        cpu.xmm["xmm2"] = dwords(10, 11, 12, 13)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(1, 2, 3, 4))
        self.assertEqual(cpu.ymm_high[0], dwords(10, 11, 12, 13))

        cpu = cpu_for(bytes.fromhex("c4 e3 7d 39 c8 01 f4"))
        cpu.xmm["xmm1"] = dwords(1, 2, 3, 4)
        cpu.ymm_high[1] = dwords(5, 6, 7, 8)
        cpu.ymm_high[0] = 0x1234
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(5, 6, 7, 8))
        self.assertEqual(cpu.ymm_high[0], 0)

        # VPBLENDD selects dword lanes across all eight lanes.
        cpu = cpu_for(bytes.fromhex("c4 e3 75 02 c2 aa f4"))
        cpu.xmm["xmm1"] = dwords(1, 2, 3, 4)
        cpu.ymm_high[1] = dwords(5, 6, 7, 8)
        cpu.xmm["xmm2"] = dwords(10, 20, 30, 40)
        cpu.ymm_high[2] = dwords(50, 60, 70, 80)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(1, 20, 3, 40))
        self.assertEqual(cpu.ymm_high[0], dwords(5, 60, 7, 80))

    def test_avx_packed_logic_and_integer_moves(self):
        def dwords(*values):
            return sum((value & 0xFFFFFFFF) << (32 * index)
                       for index, value in enumerate(values))

        # VXORPS ymm0, ymm1, ymm2 works across the full 256 bits.
        cpu = cpu_for(bytes.fromhex("c5 f4 57 c2 f4"))
        cpu.xmm["xmm1"] = dwords(1, 2, 3, 4)
        cpu.ymm_high[1] = dwords(5, 6, 7, 8)
        cpu.xmm["xmm2"] = dwords(1, 0, 3, 0)
        cpu.ymm_high[2] = dwords(0, 6, 0, 8)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(0, 2, 0, 4))
        self.assertEqual(cpu.ymm_high[0], dwords(5, 0, 7, 0))

        # VANDNPS computes ~vvvv & r/m.
        cpu = cpu_for(bytes.fromhex("c5 f4 55 c2 f4"))
        cpu.xmm["xmm1"] = 0xFFFF0000FFFF0000
        cpu.xmm["xmm2"] = 0xFFFF
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], 0xFFFF)
        self.assertEqual(cpu.ymm_high[0], 0)

        # VXORPD uses the same bitwise operation with the 66 prefix.
        cpu = cpu_for(bytes.fromhex("c5 f1 57 c2 f4"))
        cpu.xmm["xmm1"] = 0x1122334455667788
        cpu.xmm["xmm2"] = 0x1122334455667788
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], 0)

        # VXORSS merges the low lane into the destination register.
        cpu = cpu_for(bytes.fromhex("c5 f2 57 c2 f4"))
        cpu.xmm["xmm0"] = 0xAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
        cpu.xmm["xmm1"] = 0xFFFFFFFF00000000
        cpu.xmm["xmm2"] = 0x0F0F0F0F0F0F0F0F
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         0xAAAAAAAAAAAAAAAAAAAAAAAA0F0F0F0F)

        # VMOVD eax, xmm0 stores the low dword and zero-extends it.
        cpu = cpu_for(bytes.fromhex("c5 f9 7e c0 f4"))
        cpu.xmm["xmm0"] = 0x1122334455667788
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x55667788)

        # VMOVD xmm0, eax clears the rest of the register.
        cpu = cpu_for(bytes.fromhex("c5 f9 6e c0 f4"))
        cpu.regs.update(rax=0xFFFF000011223344)
        cpu.xmm["xmm0"] = 0xFFFF
        cpu.ymm_high[0] = 0xFFFF
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], 0x11223344)
        self.assertEqual(cpu.ymm_high[0], 0)

        # The W bit selects the qword form.
        cpu = cpu_for(bytes.fromhex("c4 e1 f9 6e c0 f4"))
        cpu.regs.update(rax=0x1122334455667788)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], 0x1122334455667788)

        # VMOVQ xmm0, xmm1 loads 64 bits and clears the upper half.
        cpu = cpu_for(bytes.fromhex("c5 fa 7e c1 f4"))
        cpu.xmm["xmm1"] = 0xAABBCCDD11223344
        cpu.xmm["xmm0"] = 0xFFFF
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], 0xAABBCCDD11223344)

    def test_avx2_horizontal_and_variable_blends(self):
        def dwords(*values):
            return sum((value & 0xFFFFFFFF) << (32 * index)
                       for index, value in enumerate(values))

        # VPHADDD adds adjacent dwords inside each 128-bit lane.
        cpu = cpu_for(bytes.fromhex("c4 e2 75 02 c2 f4"))
        cpu.xmm["xmm1"] = dwords(1, 2, 3, 4)
        cpu.ymm_high[1] = dwords(5, 6, 7, 8)
        cpu.xmm["xmm2"] = dwords(10, 20, 30, 40)
        cpu.ymm_high[2] = dwords(50, 60, 70, 80)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(3, 7, 30, 70))
        self.assertEqual(cpu.ymm_high[0], dwords(11, 15, 110, 150))

        # VPHSUBW subtracts adjacent words.
        cpu = cpu_for(bytes.fromhex("c4 e2 75 05 c2 f4"))
        cpu.xmm["xmm1"] = 0x0004000300020001
        cpu.xmm["xmm2"] = 0
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], 0x00000000FFFFFFFF)

        # VPSIGNB applies the source byte sign to the destination byte.
        cpu = cpu_for(bytes.fromhex("c4 e2 75 08 c2 f4"))
        cpu.xmm["xmm1"] = 0x04030201
        cpu.xmm["xmm2"] = 0xFF00FF01
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], 0xFC00FE01)

        # VPMULHRSW rounds the high half of signed word products.
        cpu = cpu_for(bytes.fromhex("c4 e2 75 0b c2 f4"))
        cpu.xmm["xmm1"] = 0x4000400040004000
        cpu.xmm["xmm2"] = 0x4000400040004000
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], 0x2000200020002000)

        # VPMADDUBSW sums signed byte products into saturated words.
        cpu = cpu_for(bytes.fromhex("c4 e2 75 04 c2 f4"))
        cpu.xmm["xmm1"] = 0x04030201040302010403020104030201
        cpu.xmm["xmm2"] = 0x01010101010101010101010101010101
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         0x00070003000700030007000300070003)

        # VPBLENDVB takes its byte mask from the is4 register.
        cpu = cpu_for(bytes.fromhex("c4 e3 71 4c c2 30 f4"))
        cpu.xmm["xmm1"] = dwords(1, 2, 3, 4)
        cpu.xmm["xmm2"] = dwords(10, 20, 30, 40)
        cpu.xmm["xmm3"] = dwords(0x80808080, 0, 0x80808080, 0)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(10, 2, 30, 4))

        # VBLENDVPS and VBLENDVPD use per-lane sign bits.
        cpu = cpu_for(bytes.fromhex("c4 e3 71 4a c2 30 f4"))
        cpu.xmm["xmm1"] = dwords(1, 2, 3, 4)
        cpu.xmm["xmm2"] = dwords(10, 20, 30, 40)
        cpu.xmm["xmm3"] = dwords(0x80000000, 0, 0x80000000, 0)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(10, 2, 30, 4))

        cpu = cpu_for(bytes.fromhex("c4 e3 71 4b c2 30 f4"))
        cpu.xmm["xmm1"] = 0x0000000000000002_0000000000000001
        cpu.xmm["xmm2"] = 0x0000000000000020_0000000000000010
        cpu.xmm["xmm3"] = 0x0000000000000000_8000000000000000
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         0x0000000000000002_0000000000000010)

    def test_sixteen_bit_operand_size_forms(self):
        # MOV r/m16, r16 stores two bytes and leaves the register alone.
        cpu = cpu_for(bytes.fromhex("66 89 02 f4"))
        cpu.regs.update(rax=0x1122334455667788, rdx=0x2000)
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2000, 2), b"\x88\x77")

        # MOV r16, r/m16 preserves the upper 48 bits of the register.
        cpu = cpu_for(bytes.fromhex("66 8b 03 f4"))
        cpu.regs.update(rax=0xFFFFFFFF00000000, rbx=0x2000)
        cpu.memory.write(0x2000, b"\xef\xbe")
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0xFFFFFFFF0000BEEF)

        # MOV r16, imm16 reads exactly two immediate bytes.
        cpu = cpu_for(bytes.fromhex("66 b8 34 12 f4"))
        cpu.regs.update(rax=0xFFFF000000000000)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0xFFFF000000001234)

        # MOV r/m16, imm16.
        cpu = cpu_for(bytes.fromhex("66 c7 03 78 56 f4"))
        cpu.regs.update(rbx=0x2000)
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2000, 2), b"\x78\x56")

        # ADD ax, cx wraps at 16 bits and flags the carry out.
        cpu = cpu_for(bytes.fromhex("66 01 c8 f4"))
        cpu.regs.update(rax=0xFFFFFFFF0000FFFF, rcx=0x1)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0xFFFFFFFF00000000)
        self.assertTrue(cpu.flags["cf"])
        self.assertTrue(cpu.flags["zf"])

        # ADD ax, imm16 and the sign-extended imm8 form.
        cpu = cpu_for(bytes.fromhex("66 81 c0 ff 00 f4"))
        cpu.regs.update(rax=0xFFFF)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x00FE)
        self.assertTrue(cpu.flags["cf"])

        cpu = cpu_for(bytes.fromhex("66 83 c0 ff f4"))
        cpu.regs.update(rax=0x1, rcx=0)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0)
        self.assertTrue(cpu.flags["cf"])

        # TEST ax, ax and TEST ax, imm16 set ZF from the 16-bit result.
        cpu = cpu_for(bytes.fromhex("66 85 c0 f4"))
        cpu.regs.update(rax=0xFFFF0000)
        cpu.run()
        self.assertTrue(cpu.flags["zf"])

        cpu = cpu_for(bytes.fromhex("66 a9 00 80 f4"))
        cpu.regs.update(rax=0x8001)
        cpu.run()
        self.assertFalse(cpu.flags["zf"])
        self.assertTrue(cpu.flags["sf"])

        # CMP ax, cx, a 16-bit shift and a 16-bit NEG.
        cpu = cpu_for(bytes.fromhex("66 39 c8 f4"))
        cpu.regs.update(rax=0x0001, rcx=0x0002)
        cpu.run()
        self.assertTrue(cpu.flags["cf"])

        cpu = cpu_for(bytes.fromhex("66 d1 e0 f4"))
        cpu.regs.update(rax=0x8000)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0)
        self.assertTrue(cpu.flags["cf"])

        cpu = cpu_for(bytes.fromhex("66 f7 d8 f4"))
        cpu.regs.update(rax=0x0001)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0xFFFF)
        self.assertTrue(cpu.flags["cf"])

    def test_bmi1_scalar_bit_operations(self):
        # ANDN eax, ecx, edx: dest = ~ecx & edx. CF/OF are cleared, ZF/SF
        # follow the result and PF is left untouched.
        cpu = cpu_for(bytes.fromhex("c4 e2 70 f2 c2 f4"))
        cpu.regs.update(rax=0xFFFF, rcx=0x0F0F0F0F, rdx=0xFF00FF00)
        cpu.flags.update(cf=True, of=True, zf=False, sf=False, pf=True)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0xF000F000)
        self.assertFalse(cpu.flags["cf"])
        self.assertFalse(cpu.flags["of"])
        self.assertFalse(cpu.flags["zf"])
        self.assertTrue(cpu.flags["sf"])
        self.assertTrue(cpu.flags["pf"])

        # The 64-bit ANDN uses the W bit and honors a memory source operand.
        cpu = cpu_for(bytes.fromhex("c4 e2 f0 f2 03 f4"))
        cpu.regs.update(rax=0, rcx=0x00FF00FF00FF00FF, rbx=0x2000)
        cpu.memory.write(0x2000, (0xFFFF0000FFFF0000).to_bytes(8, "little"))
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0xFF000000FF000000)

        # BEXTR eax, edx, ecx reads start/length from the control register.
        cpu = cpu_for(bytes.fromhex("c4 e2 70 f7 c2 f4"))
        cpu.regs.update(rax=0, rcx=(8 << 8) | 8, rdx=0xDEADBEEF)
        cpu.flags.update(cf=True, of=True, zf=True, sf=True)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0xBE)
        self.assertFalse(cpu.flags["cf"])
        self.assertFalse(cpu.flags["of"])
        self.assertFalse(cpu.flags["zf"])
        self.assertTrue(cpu.flags["sf"])

        # A field that runs past the operand keeps only the low bits.
        cpu = cpu_for(bytes.fromhex("c4 e2 70 f7 c2 f4"))
        cpu.regs.update(rax=0, rcx=(4 << 8) | 30, rdx=0xFFFFFFFF)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x3)

        # A start beyond the operand width yields zero and sets ZF.
        cpu = cpu_for(bytes.fromhex("c4 e2 70 f7 c2 f4"))
        cpu.regs.update(rax=0x1234, rcx=32, rdx=0xFFFFFFFF)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0)
        self.assertTrue(cpu.flags["zf"])

        # BLSI isolates the lowest set bit and writes it to vvvv. Unlike the
        # other two BLS forms it reports a non-zero source in CF.
        cpu = cpu_for(bytes.fromhex("c4 e2 70 f3 da f4"))
        cpu.regs.update(rcx=0, rdx=0x48)
        cpu.flags.update(cf=False, of=True, zf=True, sf=True)
        cpu.run()
        self.assertEqual(cpu.regs["rcx"], 0x8)
        self.assertTrue(cpu.flags["cf"])
        self.assertFalse(cpu.flags["of"])
        self.assertFalse(cpu.flags["zf"])
        self.assertFalse(cpu.flags["sf"])

        # BLSMSK fills every bit below the lowest set bit.
        cpu = cpu_for(bytes.fromhex("c4 e2 70 f3 d2 f4"))
        cpu.regs.update(rcx=0, rdx=0x48)
        cpu.run()
        self.assertEqual(cpu.regs["rcx"], 0x0F)

        # BLSR clears the lowest set bit.
        cpu = cpu_for(bytes.fromhex("c4 e2 70 f3 ca f4"))
        cpu.regs.update(rcx=0, rdx=0x48)
        cpu.run()
        self.assertEqual(cpu.regs["rcx"], 0x40)

        # A zero source clears CF for BLSI but sets it for BLSR/BLSMSK.
        for encoding, expected_cf in (("c4 e2 70 f3 da f4", False),
                                      ("c4 e2 70 f3 d2 f4", True),
                                      ("c4 e2 70 f3 ca f4", True)):
            cpu = cpu_for(bytes.fromhex(encoding))
            cpu.regs.update(rcx=0xFFFF, rdx=0)
            cpu.flags.update(cf=not expected_cf)
            cpu.run()
            self.assertEqual(cpu.flags["cf"], expected_cf)
        self.assertEqual(cpu.regs["rcx"], 0)
        self.assertTrue(cpu.flags["zf"])

        # BZHI eax, edx, ecx keeps the low ecx bits of the source.
        cpu = cpu_for(bytes.fromhex("c4 e2 70 f5 c2 f4"))
        cpu.regs.update(rax=0, rcx=12, rdx=0xFFFFFFFF)
        cpu.flags.update(cf=True, of=True)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0xFFF)
        self.assertFalse(cpu.flags["cf"])
        self.assertFalse(cpu.flags["of"])

        # An index at or above the width keeps the source and sets CF.
        cpu = cpu_for(bytes.fromhex("c4 e2 70 f5 c2 f4"))
        cpu.regs.update(rax=0, rcx=32, rdx=0x12345678)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x12345678)
        self.assertTrue(cpu.flags["cf"])

        # A zero index clears the whole register and sets ZF.
        cpu = cpu_for(bytes.fromhex("c4 e2 70 f5 c2 f4"))
        cpu.regs.update(rax=0xFFFF, rcx=0, rdx=0xFFFFFFFF)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0)
        self.assertTrue(cpu.flags["zf"])

        # The registry only admits the VEX.L=0 encoding.
        with self.assertRaises(UnsupportedInstruction):
            cpu_for(bytes.fromhex("c4 e2 74 f2 c2 f4")).run()

    def test_bmi2_shifts_deposit_and_mulx(self):
        # SHLX eax, edx, ecx shifts by ecx & 31.
        cpu = cpu_for(bytes.fromhex("c4 e2 71 f7 c2 f4"))
        cpu.regs.update(rax=0, rcx=33, rdx=1)
        cpu.flags.update(cf=True, of=True, zf=True, sf=True, pf=True)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 2)
        self.assertTrue(cpu.flags["cf"] and cpu.flags["of"] and cpu.flags["zf"]
                        and cpu.flags["sf"] and cpu.flags["pf"])

        # SARX eax, edx, ecx sign-fills the vacated bits.
        cpu = cpu_for(bytes.fromhex("c4 e2 72 f7 c2 f4"))
        cpu.regs.update(rcx=2, rdx=0xFFFFFFF0)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0xFFFFFFFC)

        # SHRX eax, edx, ecx is a logical shift.
        cpu = cpu_for(bytes.fromhex("c4 e2 73 f7 c2 f4"))
        cpu.regs.update(rcx=4, rdx=0xFFFFFFF0)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x0FFFFFFF)

        # PEXT eax, edx, ecx: value in vvvv, mask in the r/m operand.
        cpu = cpu_for(bytes.fromhex("c4 e2 72 f5 c2 f4"))
        cpu.regs.update(rax=0, rcx=0x0F0F, rdx=0x00FF)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x0F)

        # PDEP eax, edx, ecx scatters the low source bits into the mask.
        cpu = cpu_for(bytes.fromhex("c4 e2 73 f5 c2 f4"))
        cpu.regs.update(rax=0, rcx=0xF0, rdx=0x0F0F)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0xF00)

        # MULX eax, ecx, ebx: EDX * EBX with the high half in EAX (the first
        # operand) and the low half in ECX; the flags are preserved.
        cpu = cpu_for(bytes.fromhex("c4 e2 73 f6 c3 f4"))
        cpu.regs.update(rax=0, rcx=0, rdx=0xFFFFFFFF, rbx=0xFFFFFFFF)
        cpu.flags.update(cf=True, of=True, zf=True, sf=True, pf=True)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0xFFFFFFFE)
        self.assertEqual(cpu.regs["rcx"], 0x1)
        self.assertTrue(cpu.flags["cf"] and cpu.flags["of"] and cpu.flags["zf"]
                        and cpu.flags["sf"] and cpu.flags["pf"])

        # RORX eax, edx, 4 rotates right without touching the flags.
        cpu = cpu_for(bytes.fromhex("c4 e3 7b f0 c2 04 f4"))
        cpu.regs.update(rax=0, rdx=0x12345678)
        cpu.flags.update(cf=False, of=False, zf=False, sf=False, pf=False)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x81234567)
        self.assertFalse(any(cpu.flags.values()))

        # The 64-bit form masks the count to six bits.
        cpu = cpu_for(bytes.fromhex("c4 e3 fb f0 c1 0d f4"))
        cpu.regs.update(rax=0, rcx=0x0123456789ABCDEF)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x6F78091A2B3C4D5E)

        # VEX.L=1 is not a valid encoding for these scalar forms.
        with self.assertRaises(UnsupportedInstruction):
            cpu_for(bytes.fromhex("c4 e2 75 f7 c2 f4")).run()

    def test_fs_and_gs_bases_apply_to_memory_operands(self):
        # mov rax, gs:[0x1000] with a GS base of 0x1000 reads 0x2000.
        cpu = cpu_for(bytes.fromhex("65 48 8b 04 25 00 10 00 00 f4"))
        cpu.gs_base = 0x1000
        cpu.memory.write(0x2000, (0x1122334455667788).to_bytes(8, "little"))
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x1122334455667788)

        # FS has its own base.
        cpu = cpu_for(bytes.fromhex("64 48 8b 04 25 00 10 00 00 f4"))
        cpu.fs_base = 0x1000
        cpu.memory.write(0x2000, (0x99).to_bytes(8, "little"))
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x99)

        # DS/ES/SS/CS prefixes are ignored in 64-bit mode, and a segment
        # prefix on a register-only instruction changes nothing.
        cpu = cpu_for(bytes.fromhex("3e 48 8b 04 25 00 20 00 00 f4"))
        cpu.gs_base = 0x1000
        cpu.memory.write(0x2000, (0x77).to_bytes(8, "little"))
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x77)

        cpu = cpu_for(bytes.fromhex("65 8b c0 f4"))
        cpu.gs_base = 0x1234
        cpu.regs["rax"] = 0x55
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x55)

        # The base is reset per instruction, so a later unprefixed access is
        # unaffected.
        cpu = cpu_for(bytes.fromhex("65 8b 03 8b 0b f4"))
        cpu.gs_base = 0x20
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2000, (0x11).to_bytes(4, "little"))
        cpu.memory.write(0x2020, (0x22).to_bytes(4, "little"))
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x22)
        self.assertEqual(cpu.regs["rcx"], 0x11)

        # A VEX instruction after a GS-prefixed one does not inherit the base.
        cpu = cpu_for(bytes.fromhex("65 8b 03 c5 f9 6f 03 f4"))
        cpu.gs_base = 0x20
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2000, b"\x11" * 16)
        cpu.memory.write(0x2020, b"\x22" * 16)
        cpu.run()
        self.assertEqual(cpu.regs["rax"], 0x22222222)
        self.assertEqual(cpu.xmm["xmm0"], int.from_bytes(b"\x11" * 16, "little"))

    def test_repeated_and_segment_prefixes(self):
        # A multi-byte NOP with repeated operand-size and segment prefixes, as
        # emitted for padding by some compilers.
        code = bytes.fromhex("66 66 2e 0f 1f 84 00 00 00 00 00 f4")
        cpu = cpu_for(code)
        cpu.regs.update(rax=0x1234, rbx=0x5678, rsp=0x2100)
        cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
        registers, flags = cpu.regs.copy(), cpu.flags.copy()
        self.assertEqual(cpu.run(), 2)
        self.assertEqual(cpu.regs, registers)
        self.assertEqual(cpu.flags, flags)
        self.assertEqual(cpu.rip, 0x1000 + len(code))

        # Segment prefixes on ordinary instructions are accepted.
        cpu = cpu_for(bytes.fromhex("2e 90 f4"))
        self.assertEqual(cpu.run(), 2)
        self.assertTrue(cpu.halted)

        # The last mandatory prefix selects the SSE instruction: 66 wins over
        # the preceding F3, yielding a MOVDQA self-copy.
        cpu = cpu_for(bytes.fromhex("f3 66 0f 6f c0 f4"))
        cpu.xmm["xmm0"] = 0x112233445566778899AABBCCDDEEFF00
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], 0x112233445566778899AABBCCDDEEFF00)

        # LOCK is accepted and has no additional effect in this single-threaded
        # interpreter.
        cpu = cpu_for(bytes.fromhex("f0 01 03 f4"))
        cpu.regs.update(rax=1, rbx=0x2000)
        cpu.memory.write(0x2000, (41).to_bytes(4, "little"))
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2000, 4), (42).to_bytes(4, "little"))

        # Address-size overrides would change addressing and are rejected.
        cpu = cpu_for(bytes.fromhex("67 90"))
        with self.assertRaises(UnsupportedInstruction):
            cpu.step()

        # The prefix count is bounded.
        cpu = cpu_for(bytes.fromhex("66 " * 15 + "90"))
        with self.assertRaises(UnsupportedInstruction):
            cpu.step()

    def test_fma_fused_rounding_and_operand_orders(self):
        def f32(value):
            return int.from_bytes(struct.pack("<f", value), "little")

        def f64(value):
            return int.from_bytes(struct.pack("<d", value), "little")

        def pack32(*values):
            return sum(f32(value) << (32 * index)
                       for index, value in enumerate(values))

        a64 = 1.0 + 2.0 ** -52
        b64 = 1.0 - 2.0 ** -52
        a32 = 1.0 + 2.0 ** -23
        b32 = 1.0 - 2.0 ** -23
        fused64 = f64(-(2.0 ** -104))

        # VFMADD231SD: dest = vvvv * rm + dest.
        cpu = cpu_for(bytes.fromhex("c4 e2 f1 b9 c2 f4"))
        cpu.xmm.update({"xmm0": f64(-1.0), "xmm1": f64(a64), "xmm2": f64(b64)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], fused64)

        # VFMADD132SD: dest = dest * rm + vvvv.
        cpu = cpu_for(bytes.fromhex("c4 e2 f1 99 c2 f4"))
        cpu.xmm.update({"xmm0": f64(a64), "xmm1": f64(-1.0), "xmm2": f64(b64)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], fused64)

        # VFMADD213SD: dest = vvvv * dest + rm.
        cpu = cpu_for(bytes.fromhex("c4 e2 f1 a9 c2 f4"))
        cpu.xmm.update({"xmm0": f64(a64), "xmm1": f64(b64), "xmm2": f64(-1.0)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], fused64)

        # VFMSUB231SD computes vvvv * rm - dest.
        cpu = cpu_for(bytes.fromhex("c4 e2 f1 bb c2 f4"))
        cpu.xmm.update({"xmm0": f64(1.0), "xmm1": f64(a64), "xmm2": f64(b64)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], fused64)

        # VFNMADD231SD computes -(vvvv * rm) + dest.
        cpu = cpu_for(bytes.fromhex("c4 e2 f1 bd c2 f4"))
        cpu.xmm.update({"xmm0": f64(1.0), "xmm1": f64(a64), "xmm2": f64(b64)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], f64(2.0 ** -104))

        # Scalar single precision uses a single final rounding as well.
        cpu = cpu_for(bytes.fromhex("c4 e2 71 b9 c2 f4"))
        cpu.xmm.update({"xmm0": f32(-1.0), "xmm1": f32(a32), "xmm2": f32(b32)})
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], f32(-(2.0 ** -46)))

        # VFMADD231PS applies the same rule to eight packed lanes.
        cpu = cpu_for(bytes.fromhex("c4 e2 75 b8 c2 f4"))
        cpu.xmm["xmm1"] = pack32(1.5, 2.5, 3.5, 4.5)
        cpu.ymm_high[1] = pack32(5.5, 6.5, 7.5, 8.5)
        cpu.xmm["xmm2"] = pack32(2.0, 2.0, 2.0, 2.0)
        cpu.ymm_high[2] = pack32(2.0, 2.0, 2.0, 2.0)
        cpu.xmm["xmm0"] = pack32(1.0, 1.0, 1.0, 1.0)
        cpu.ymm_high[0] = pack32(1.0, 1.0, 1.0, 1.0)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], pack32(4.0, 6.0, 8.0, 10.0))
        self.assertEqual(cpu.ymm_high[0], pack32(12.0, 14.0, 16.0, 18.0))

        # VFMADDSUB231PS alternates subtract on even lanes and add on odd.
        cpu = cpu_for(bytes.fromhex("c4 e2 75 b6 c2 f4"))
        cpu.xmm["xmm1"] = pack32(*([2.0] * 4))
        cpu.ymm_high[1] = pack32(*([2.0] * 4))
        cpu.xmm["xmm2"] = pack32(*([3.0] * 4))
        cpu.ymm_high[2] = pack32(*([3.0] * 4))
        cpu.xmm["xmm0"] = pack32(*([1.0] * 4))
        cpu.ymm_high[0] = pack32(*([1.0] * 4))
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], pack32(5.0, 7.0, 5.0, 7.0))
        self.assertEqual(cpu.ymm_high[0], pack32(5.0, 7.0, 5.0, 7.0))

        # VFMSUBADD231PS reverses the alternation.
        cpu = cpu_for(bytes.fromhex("c4 e2 75 b7 c2 f4"))
        cpu.xmm["xmm1"] = pack32(*([2.0] * 4))
        cpu.ymm_high[1] = pack32(*([2.0] * 4))
        cpu.xmm["xmm2"] = pack32(*([3.0] * 4))
        cpu.ymm_high[2] = pack32(*([3.0] * 4))
        cpu.xmm["xmm0"] = pack32(*([1.0] * 4))
        cpu.ymm_high[0] = pack32(*([1.0] * 4))
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], pack32(7.0, 5.0, 7.0, 5.0))
        self.assertEqual(cpu.ymm_high[0], pack32(7.0, 5.0, 7.0, 5.0))

        # The 66/W double form alternates qword lanes and the 132 order works.
        cpu = cpu_for(bytes.fromhex("c4 e2 f5 b6 c2 f4"))
        cpu.xmm["xmm1"] = sum(f64(2.0) << (64 * index) for index in range(2))
        cpu.ymm_high[1] = sum(f64(2.0) << (64 * index) for index in range(2))
        cpu.xmm["xmm2"] = sum(f64(3.0) << (64 * index) for index in range(2))
        cpu.ymm_high[2] = sum(f64(3.0) << (64 * index) for index in range(2))
        cpu.xmm["xmm0"] = sum(f64(1.0) << (64 * index) for index in range(2))
        cpu.ymm_high[0] = sum(f64(1.0) << (64 * index) for index in range(2))
        cpu.run()
        expected_pd = sum(f64(value) << (64 * index)
                          for index, value in enumerate((5.0, 7.0)))
        self.assertEqual(cpu.xmm["xmm0"], expected_pd)
        self.assertEqual(cpu.ymm_high[0], expected_pd)

    def test_avx2_gather_and_masked_moves(self):
        def dwords(*values):
            return sum((value & 0xFFFFFFFF) << (32 * index)
                       for index, value in enumerate(values))

        def qwords(*values):
            return sum((value & ((1 << 64) - 1)) << (64 * index)
                       for index, value in enumerate(values))

        # VPGATHERDD xmm0,[rbx+xmm1*4],xmm2 with a full mask.
        cpu = cpu_for(bytes.fromhex("c4 e2 69 90 04 8b f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2000, dwords(10, 20, 30, 40).to_bytes(16, "little"))
        cpu.xmm["xmm1"] = dwords(0, 1, 2, 3)
        cpu.xmm["xmm2"] = dwords(*([0xFFFFFFFF] * 4))
        cpu.xmm["xmm0"] = dwords(*([0xAAAAAAAA] * 4))
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(10, 20, 30, 40))
        self.assertEqual(cpu.xmm["xmm2"], 0)

        # Inactive lanes keep their destination value and mask entry.
        cpu = cpu_for(bytes.fromhex("c4 e2 69 90 04 8b f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2000, dwords(10, 20, 30, 40).to_bytes(16, "little"))
        cpu.xmm["xmm1"] = dwords(0, 1, 2, 3)
        cpu.xmm["xmm2"] = dwords(0x80000000, 1, 0x80000000, 2)
        cpu.xmm["xmm0"] = dwords(*([0xAAAAAAAA] * 4))
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"],
                         dwords(10, 0xAAAAAAAA, 30, 0xAAAAAAAA))
        self.assertEqual(cpu.xmm["xmm2"], dwords(0, 1, 0, 2))

        # A 256-bit gather reads eight dwords through a YMM index vector.
        cpu = cpu_for(bytes.fromhex("c4 e2 6d 90 04 8b f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2000, dwords(1, 2, 3, 4, 5, 6, 7, 8).to_bytes(32, "little"))
        cpu.xmm["xmm1"] = dwords(0, 1, 2, 3)
        cpu.ymm_high[1] = dwords(4, 5, 6, 7)
        cpu.xmm["xmm2"] = dwords(*([0xFFFFFFFF] * 4))
        cpu.ymm_high[2] = dwords(*([0xFFFFFFFF] * 4))
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(1, 2, 3, 4))
        self.assertEqual(cpu.ymm_high[0], dwords(5, 6, 7, 8))
        self.assertEqual(cpu.xmm["xmm2"] | (cpu.ymm_high[2] << 128), 0)

        # A fault on a later lane preserves the progress of earlier lanes.
        cpu = cpu_for(bytes.fromhex("c4 e2 69 90 04 8b"))
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2000, (42).to_bytes(4, "little"))
        cpu.xmm["xmm1"] = dwords(0, 0x100000, 0, 0)
        cpu.xmm["xmm2"] = dwords(*([0xFFFFFFFF] * 4))
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertTrue(cpu.faulted)
        self.assertEqual(cpu.xmm["xmm0"] & 0xFFFFFFFF, 42)
        self.assertEqual(cpu.xmm["xmm2"] & 0xFFFFFFFF, 0)
        self.assertTrue(cpu.xmm["xmm2"] & 0x80000000_00000000)

        # VPMASKMOVD load zeroes masked-off lanes; the store leaves masked
        # memory lanes unchanged.
        cpu = cpu_for(bytes.fromhex("c4 e2 69 8c 03 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2000, dwords(1, 2, 3, 4).to_bytes(16, "little"))
        cpu.xmm["xmm2"] = dwords(0x80000000, 0, 0x80000000, 0)
        cpu.xmm["xmm0"] = dwords(*([0xAAAAAAAA] * 4))
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(1, 0, 3, 0))

        cpu = cpu_for(bytes.fromhex("c4 e2 69 8e 03 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2000, dwords(9, 9, 9, 9).to_bytes(16, "little"))
        cpu.xmm["xmm0"] = dwords(10, 20, 30, 40)
        cpu.xmm["xmm2"] = dwords(0x80000000, 0, 0x80000000, 0)
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2000, 16),
                         dwords(10, 9, 30, 9).to_bytes(16, "little"))

        # VMASKMOVPS uses the same mask rule for packed singles.
        cpu = cpu_for(bytes.fromhex("c4 e2 69 2c 03 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2000, dwords(5, 6, 7, 8).to_bytes(16, "little"))
        cpu.xmm["xmm2"] = dwords(0, 0x80000000, 0, 0x80000000)
        cpu.run()
        self.assertEqual(cpu.xmm["xmm0"], dwords(0, 6, 0, 8))

        # VMASKMOVPD stores only active qword lanes.
        cpu = cpu_for(bytes.fromhex("c4 e2 69 2f 03 f4"))
        cpu.regs["rbx"] = 0x2000
        cpu.memory.write(0x2000, qwords(9, 9).to_bytes(16, "little"))
        cpu.xmm["xmm0"] = qwords(111, 222)
        cpu.xmm["xmm2"] = qwords(0x8000000000000000, 0)
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2000, 16),
                         qwords(111, 9).to_bytes(16, "little"))

    def test_leave_restores_frame_without_reading_the_old_stack_pointer(self):
        cpu = cpu_for(bytes.fromhex("c9 f4"))
        cpu.regs["rbp"] = 0x2000
        cpu.regs["rsp"] = 0x20F8
        cpu.memory.write(0x2000, (0x123456789ABCDEF0).to_bytes(8, "little"))
        cpu.memory.write(0x20F8, (0xDEADBEEF).to_bytes(8, "little"))
        cpu.flags.update(cf=True, pf=True, zf=True, sf=True, of=True)
        original_flags = cpu.flags.copy()
        cpu.run()
        self.assertEqual(cpu.regs["rbp"], 0x123456789ABCDEF0)
        self.assertEqual(cpu.regs["rsp"], 0x2008)
        self.assertEqual(cpu.flags, original_flags)


if __name__ == "__main__":
    unittest.main()
