import random
import tempfile
import unittest
from pathlib import Path

from tests.test_audio import make_audio_pe
from tests.test_cli import run_cli
from xpider_emu.cpu import CPU, StepLimitExceeded
from xpider_emu.jit import BlockJit, MAX_BLOCK_INSTRUCTIONS
from xpider_emu.memory import Memory, MemoryFault


CODE = 0x1000


def build(code, rip=CODE):
    memory = Memory()
    memory.map(CODE, 0x1000, "rwx", code)
    return CPU(memory, rip=rip)


def jitted(code, rip=CODE):
    cpu = build(code, rip)
    cpu.jit_runner = BlockJit(cpu)
    return cpu


def state(cpu):
    return (dict(cpu.regs), dict(cpu.flags), cpu.rip, cpu.tsc, cpu.halted)


def counter_loop(count):
    """mov ecx, count ; dec ecx ; jnz -4 ; hlt."""
    return (b"\xb9" + count.to_bytes(4, "little")
            + b"\xff\xc9" + b"\x75\xfc" + b"\xf4")


class JitEquivalenceTests(unittest.TestCase):
    def assert_same(self, code, steps, rip=CODE):
        plain = build(code, rip)
        plain_steps = plain.run(steps)
        fast = jitted(code, rip)
        fast_steps = fast.run(steps)
        self.assertEqual(state(plain), state(fast))
        self.assertEqual(plain_steps, fast_steps)
        self.assertEqual(fast.memory.read(CODE, len(code)),
                         plain.memory.read(CODE, len(code)))

    def test_counting_loop_matches_the_interpreter(self):
        self.assert_same(counter_loop(1000), 100_000)

    def test_inc_and_dec_leave_the_carry_flag_alone(self):
        # cmp sets CF, and INC/DEC must leave it untouched.
        code = (b"\xb8\x01\x00\x00\x00"
                + b"\xb9\x02\x00\x00\x00"
                + b"\x39\xc8" + b"\xff\xc1" + b"\xff\xc9" + b"\xf4")
        plain = build(code)
        plain.run(100)
        self.assertTrue(plain.flags["cf"])
        fast = jitted(code)
        fast.run(100)
        self.assertTrue(fast.flags["cf"])
        self.assertEqual(state(plain), state(fast))

    def test_every_condition_code_branches_the_same_way(self):
        # cmp eax, eax sets ZF; the taken path lies six bytes further on.
        setup = b"\xb8\x01\x00\x00\x00" + b"\x39\xc0"
        for condition in range(16):
            opcode = bytes([0x70 + condition])
            code = (setup + opcode + b"\x06"
                    + b"\xb9\x01\x00\x00\x00" + b"\xf4"
                    + b"\xb9\x02\x00\x00\x00" + b"\xf4")
            with self.subTest(condition=condition):
                self.assert_same(code, 100)

    def test_moves_and_arithmetic_match(self):
        code = bytes.fromhex(
            "b811223344"        # mov eax, 0x44332211
            "48c7c0ffffffff"    # mov rax, -1
            "4889c1"            # mov rcx, rax
            "83c17f"            # add ecx, 0x7f
            "83e9ff"            # sub ecx, -1
            "83f100"            # xor ecx, 0
            "85c9"              # test ecx, ecx
            "f4")
        self.assert_same(code, 100)

    def test_memory_test_stays_in_a_block_and_does_not_write_operands(self):
        from xpider_emu import codegen
        from xpider_emu.native_runner import BlockRunner

        if not codegen.available():
            self.skipTest("the block emitter is unavailable")
        address = 0x3000
        data = bytes.fromhex("0000000000000080")
        setup = bytes.fromhex("b80100000083f802")  # EAX=1; CMP EAX,2 sets carry.
        for prefix, immediate, expected_zf, expected_sf in (
                (bytes.fromhex("8505"), b"", True, False),  # TEST [RIP+disp], EAX
                (bytes.fromhex("f705"), bytes.fromhex("ffffffff"), True, False),
                (bytes.fromhex("48f705"), bytes.fromhex("00000080"), False, True)):
            with self.subTest(opcode=prefix.hex()):
                after = CODE + len(setup) + len(prefix) + 4 + len(immediate)
                displacement = (address - after).to_bytes(4, "little", signed=True)
                code = setup + prefix + displacement + immediate + b"\xf4"
                plain, fast = build(code), build(code)
                fast.native_runner = BlockRunner(fast)
                self.addCleanup(fast.native_runner.close)
                for cpu in (plain, fast):
                    cpu.memory.map(address, 0x1000, "r", data)
                    self.assertEqual(cpu.run(100), 4)
                    self.assertEqual(cpu.memory.read(address, 8), data)
                    self.assertEqual(cpu.regs["rax"], 1)
                    self.assertEqual(cpu.flags["zf"], expected_zf)
                    self.assertEqual(cpu.flags["sf"], expected_sf)
                    self.assertFalse(cpu.flags["cf"])
                    self.assertFalse(cpu.flags["of"])
                self.assertEqual(state(plain), state(fast))
                self.assertEqual(fast.native_runner.executed, 3)  # Only HLT is stepped.

    def test_memory_first_compare_keeps_signed_and_unsigned_order(self):
        from xpider_emu import codegen
        from xpider_emu.native_runner import BlockRunner

        if not codegen.available():
            self.skipTest("the block emitter is unavailable")
        address = 0x3000
        setup = bytes.fromhex("b801000000")  # EAX=1; the upper half of RAX is zero.
        conditions = bytes.fromhex("0f92c10f9cc2f4")  # SETB CL, SETL DL, HLT
        for prefix, value, less_unsigned, less_signed, overflow in (
                (bytes.fromhex("3905"), 0x80000000, 0, 1, True),
                (bytes.fromhex("483905"), 0x8000000000000000, 0, 1, True),
                (bytes.fromhex("483905"), 0, 1, 1, False),
                (bytes.fromhex("483905"), 1, 0, 0, False),
                (bytes.fromhex("483b05"), 0x8000000000000000, 1, 0, True)):
            with self.subTest(opcode=prefix.hex(), value=value):
                after = CODE + len(setup) + len(prefix) + 4
                disp = (address - after).to_bytes(4, "little", signed=True)
                code = setup + prefix + disp + conditions
                data = value.to_bytes(8, "little")
                plain, fast = build(code), build(code)
                fast.native_runner = BlockRunner(fast)
                self.addCleanup(fast.native_runner.close)
                for cpu in (plain, fast):
                    cpu.memory.map(address, 0x1000, "r", data)
                    self.assertEqual(cpu.run(100), 5)
                    self.assertEqual(cpu.memory.read(address, 8), data)
                    self.assertEqual(cpu.regs["rax"], 1)
                    self.assertEqual(cpu.regs["rcx"], less_unsigned)
                    self.assertEqual(cpu.regs["rdx"], less_signed)
                    self.assertEqual(cpu.flags["of"], overflow)
                    self.assertEqual(cpu.flags["zf"], value == 1)
                self.assertEqual(state(plain), state(fast))
                self.assertEqual(fast.native_runner.executed, 4)

    def test_immediate_test_keeps_registers_and_updates_flags_in_blocks(self):
        from xpider_emu import codegen
        from xpider_emu.native_runner import BlockRunner

        if not codegen.available():
            self.skipTest("the block emitter is unavailable")
        sign64 = 1 << 63
        setup = (bytes.fromhex("48b8") + sign64.to_bytes(8, "little")
                 + bytes.fromhex("49b9") + sign64.to_bytes(8, "little")
                 + bytes.fromhex("83fa01"))  # CMP EDX,1 sets carry.
        imm = bytes.fromhex("00000080")
        for opcode, wide in (("a9", False), ("48a9", True), ("41f7c1", False),
                             ("49f7c1", True)):
            with self.subTest(opcode=opcode):
                code = setup + bytes.fromhex(opcode) + imm + b"\xf4"
                plain, fast = build(code), build(code)
                fast.native_runner = BlockRunner(fast)
                self.addCleanup(fast.native_runner.close)
                for cpu in (plain, fast):
                    self.assertEqual(cpu.run(100), 5)
                    self.assertEqual(cpu.regs["rax"], sign64)
                    self.assertEqual(cpu.regs["r9"], sign64)
                    self.assertEqual(cpu.flags["zf"], not wide)
                    self.assertEqual(cpu.flags["sf"], wide)
                    self.assertFalse(cpu.flags["cf"])
                    self.assertFalse(cpu.flags["of"])
                self.assertEqual(state(plain), state(fast))
                self.assertEqual(fast.native_runner.executed, 4)

    def test_add_immediate_to_memory_commits_width_and_flags(self):
        from xpider_emu import codegen
        from xpider_emu.native_runner import BlockRunner

        if not codegen.available():
            self.skipTest("the block emitter is unavailable")
        address = 0x3000
        padding = bytes.fromhex("1122334455667788")
        for opcode, immediate, size, before, expected, carry, overflow in (
                ("8305", "01", 4, 0xFFFFFFFF, 0, True, False),
                ("8105", "01000000", 4, 0x7FFFFFFF, 0x80000000, False, True),
                ("488305", "01", 8, 0x7FFFFFFFFFFFFFFF, 0x8000000000000000, False, True),
                ("488105", "ffffffff", 8, 0, 0xFFFFFFFFFFFFFFFF, False, False)):
            with self.subTest(opcode=opcode):
                prefix = bytes.fromhex(opcode)
                imm = bytes.fromhex(immediate)
                end = CODE + len(prefix) + 4 + len(imm)
                code = prefix + (address - end).to_bytes(4, "little", signed=True) + imm
                # A subsequent load sees the updated value without changing flags.
                load = bytes.fromhex("488b05")
                disp = address - (end + len(load) + 4)
                program = code + load + disp.to_bytes(4, "little", signed=True) + b"\xf4"
                plain, fast = build(program), build(program)
                data = before.to_bytes(size, "little") + padding
                for cpu in (plain, fast):
                    cpu.memory.map(address, 0x1000, "rw", data)
                fast.native_runner = BlockRunner(fast)
                self.addCleanup(fast.native_runner.close)
                written = expected.to_bytes(size, "little") + padding
                for cpu in (plain, fast):
                    self.assertEqual(cpu.run(10), 3)
                    self.assertEqual(cpu.memory.read(address, len(data)), written)
                    self.assertEqual(cpu.regs["rax"], int.from_bytes(written[:8], "little"))
                    self.assertEqual(cpu.flags["cf"], carry)
                    self.assertEqual(cpu.flags["of"], overflow)
                    self.assertEqual(cpu.flags["zf"], expected == 0)
                self.assertEqual(state(plain), state(fast))
                self.assertEqual(fast.native_runner.executed, 2)

    def test_add_immediate_to_memory_preserves_flags_on_write_fault(self):
        from xpider_emu import codegen
        from xpider_emu.native_runner import BlockRunner

        if not codegen.available():
            self.skipTest("the block emitter is unavailable")
        address = 0x3000
        setup = bytes.fromhex("83f802")  # CMP EAX,2 sets carry.
        opcode = bytes.fromhex("8305")
        end = CODE + len(setup) + len(opcode) + 5
        code = setup + opcode + (address - end).to_bytes(4, "little", signed=True)
        code += bytes.fromhex("01f4")  # ADD dword [RIP+disp],1; HLT
        data = bytes.fromhex("ffffff7f")
        plain, fast = build(code), build(code)
        for cpu in (plain, fast):
            cpu.memory.map(address, 0x1000, "r", data)
            cpu.regs["rax"] = 1
        fast.native_runner = BlockRunner(fast)
        self.addCleanup(fast.native_runner.close)
        for cpu in (plain, fast):
            with self.assertRaises(MemoryFault):
                cpu.run(10)
            self.assertEqual(cpu.last_instruction_address, CODE + len(setup))
            self.assertEqual(cpu.memory.read(address, 4), data)
            self.assertTrue(cpu.flags["cf"])
            self.assertFalse(cpu.flags["of"])
        self.assertEqual(state(plain), state(fast))
        self.assertEqual(fast.native_runner.executed, 1)
        self.assertEqual(fast.native_runner.fallback_sites, {CODE + len(setup)})

    def test_add_immediate_leaves_executable_spans_to_the_interpreter(self):
        from xpider_emu import codegen
        from xpider_emu.native_runner import BlockRunner

        if not codegen.available():
            self.skipTest("the block emitter is unavailable")
        cpu = build(bytes.fromhex("8305f91f000001f4"))  # ADD dword [0x3000],1; HLT
        cpu.memory.map(0x3000, 0x1000, "rwx")
        cpu.native_runner = BlockRunner(cpu)
        self.addCleanup(cpu.native_runner.close)
        self.assertEqual(cpu.run(10), 2)
        self.assertEqual(cpu.memory.read(0x3000, 4), b"\x01\x00\x00\x00")
        self.assertEqual(cpu.native_runner.executed, 0)
        self.assertIn(CODE, cpu.native_runner.fallback_sites)

    def test_memory_incdec_keeps_the_carry_from_the_previous_operation(self):
        from xpider_emu import codegen
        from xpider_emu.native_runner import BlockRunner

        if not codegen.available():
            self.skipTest("the block emitter is unavailable")
        address = 0x3000
        padding = bytes.fromhex("1122334455667788")
        for opcode, size, before, expected, carry, overflow in (
                ("ff05", 4, 0xFFFFFFFF, 0, False, False),
                ("ff0d", 4, 0x80000000, 0x7FFFFFFF, True, True),
                ("48ff05", 8, 0x7FFFFFFFFFFFFFFF, 0x8000000000000000, True, True),
                ("48ff0d", 8, 0, 0xFFFFFFFFFFFFFFFF, False, False)):
            with self.subTest(opcode=opcode):
                # Incoming CF is deliberately the opposite of the one set
                # by CMP in this block.
                setup = bytes.fromhex("83f802" if carry else "83f800")
                prefix = bytes.fromhex(opcode)
                end = CODE + len(setup) + len(prefix) + 4
                disp = (address - end).to_bytes(4, "little", signed=True)
                program = setup + prefix + disp + bytes.fromhex("0f92c1f4")  # SETB CL; HLT
                data = before.to_bytes(size, "little") + padding
                plain, fast = build(program), build(program)
                for cpu in (plain, fast):
                    cpu.memory.map(address, 0x1000, "rw", data)
                    cpu.regs["rax"] = 1
                    cpu.flags["cf"] = not carry
                fast.native_runner = BlockRunner(fast)
                self.addCleanup(fast.native_runner.close)
                for cpu in (plain, fast):
                    self.assertEqual(cpu.run(10), 4)
                    self.assertEqual(cpu.memory.read(address, len(data)),
                                     expected.to_bytes(size, "little") + padding)
                    self.assertEqual(cpu.regs["rcx"], int(carry))
                    self.assertEqual(cpu.flags["cf"], carry)
                    self.assertEqual(cpu.flags["of"], overflow)
                    self.assertEqual(cpu.flags["zf"], expected == 0)
                self.assertEqual(state(plain), state(fast))
                self.assertEqual(fast.native_runner.executed, 3)

    def test_memory_dec_fault_keeps_the_old_data_and_flags(self):
        from xpider_emu import codegen
        from xpider_emu.native_runner import BlockRunner

        if not codegen.available():
            self.skipTest("the block emitter is unavailable")
        # CMP EAX,2 ; DEC dword [0x3000] ; HLT
        program = bytes.fromhex("83f802ff0df71f0000f4")
        data = bytes.fromhex("00000080")
        plain, fast = build(program), build(program)
        for cpu in (plain, fast):
            cpu.memory.map(0x3000, 0x1000, "r", data)
            cpu.regs["rax"] = 1
        fast.native_runner = BlockRunner(fast)
        self.addCleanup(fast.native_runner.close)
        for cpu in (plain, fast):
            with self.assertRaises(MemoryFault):
                cpu.run(10)
            self.assertEqual(cpu.last_instruction_address, CODE + 3)
            self.assertEqual(cpu.memory.read(0x3000, 4), data)
            self.assertTrue(cpu.flags["cf"])
            self.assertFalse(cpu.flags["of"])
        self.assertEqual(state(plain), state(fast))
        self.assertEqual(fast.native_runner.executed, 1)
        self.assertEqual(fast.native_runner.fallback_sites, {CODE + 3})

    def test_packed_xmm_moves_cross_block_and_interpreter_boundaries(self):
        from xpider_emu import codegen
        from xpider_emu.native_runner import BlockRunner

        if not codegen.available():
            self.skipTest("the block emitter is unavailable")
        address = 0x3000
        data = bytes.fromhex("0102030405060708090a0b0c0d0e0f10")
        program = bytearray()

        def move_at(opcode, target):
            prefix = bytes.fromhex(opcode)
            end = CODE + len(program) + len(prefix) + 4
            program.extend(prefix + (target - end).to_bytes(4, "little", signed=True))

        move_at("440f1005", address + 1)     # MOVUPS XMM8,[unaligned]
        program.extend(bytes.fromhex("450f28c8"))  # MOVAPS XMM9,XMM8
        move_at("440f290d", address + 0x20)  # MOVAPS [aligned],XMM9
        program.extend(bytes.fromhex("66450f5ac9"))  # CVTPD2PS XMM9,XMM9
        program.extend(bytes.fromhex("450f51c9"))  # SQRTPS XMM9,XMM9; fallback
        move_at("66440f110d", address + 0x41)  # MOVUPD [unaligned],XMM9
        move_at("66440f2815", address + 0x20)  # MOVAPD XMM10,[aligned]
        program.extend(bytes.fromhex("66450f29d3f4"))  # MOVAPD XMM11,XMM10; HLT

        plain, fast = build(bytes(program)), build(bytes(program))
        for cpu in (plain, fast):
            cpu.memory.map(address, 0x1000, "rw", b"\x00" + data + b"\xa5" * 0x50)
            cpu.xmm["xmm9"] = 0x1234
            cpu.flags["cf"] = True
            cpu.ymm_high[8] = 0xFEDCBA9876543210
        fast.native_runner = BlockRunner(fast)
        self.addCleanup(fast.native_runner.close)
        for cpu in (plain, fast):
            self.assertEqual(cpu.run(100), 9)
            self.assertEqual(cpu.memory.read(address + 0x20, 16), data)
            inserted = bytes(16)  # Both tiny positive doubles round to float zero.
            self.assertEqual(cpu.memory.read(address + 0x41, 16), inserted)
            self.assertEqual(cpu.xmm["xmm9"], int.from_bytes(inserted, "little"))
            for index in (8, 10, 11):
                self.assertEqual(cpu.xmm[f"xmm{index}"], int.from_bytes(data, "little"))
            self.assertTrue(cpu.flags["cf"])
            self.assertEqual(cpu.ymm_high[8], 0xFEDCBA9876543210)
        self.assertEqual(state(plain), state(fast))
        self.assertEqual(plain.xmm, fast.xmm)
        self.assertEqual(plain.ymm_high, fast.ymm_high)
        self.assertEqual(fast.native_runner.executed, 7)
        self.assertEqual(fast.native_runner.fallbacks, 2)

    def test_packed_xmm_memory_faults_do_not_change_register_or_guest_data(self):
        from xpider_emu import codegen
        from xpider_emu.native_runner import BlockRunner

        if not codegen.available():
            self.skipTest("the block emitter is unavailable")
        base = 0x3000
        for opcode, offset, permission in (
                ("0f2805", 1, "rw"),     # aligned load on unaligned address
                ("0f2905", 1, "rw"),     # aligned store on unaligned address
                ("0f1105", 0xFF8, "rw"),  # unaligned store outside mapping
                ("0f1005", 0xFF8, "rw"),  # unaligned load outside mapping
                ("0f1105", 0, "r")):      # read-only store
            with self.subTest(opcode=opcode, offset=offset, permission=permission):
                prefix = bytes.fromhex(opcode)
                end = CODE + len(prefix) + 4
                program = prefix + (base + offset - end).to_bytes(4, "little", signed=True)
                plain, fast = build(program), build(program)
                data = bytes([0xA5]) * 0x1000
                for cpu in (plain, fast):
                    cpu.memory.map(base, len(data), permission, data)
                    cpu.xmm["xmm0"] = 0x123456789ABCDEF
                    cpu.flags["cf"] = True
                fast.native_runner = BlockRunner(fast)
                self.addCleanup(fast.native_runner.close)
                for cpu in (plain, fast):
                    with self.assertRaises(MemoryFault):
                        cpu.run(10)
                    self.assertEqual(cpu.last_instruction_address, CODE)
                    self.assertEqual(cpu.xmm["xmm0"], 0x123456789ABCDEF)
                    self.assertEqual(cpu.memory.read(base, len(data)), data)
                    self.assertTrue(cpu.flags["cf"])
                self.assertEqual(state(plain), state(fast))
                self.assertEqual(fast.native_runner.executed, 0)
                self.assertEqual(fast.native_runner.fallback_sites, {CODE})

    def test_packed_xmm_integer_and_logical_operations_in_native_blocks(self):
        from xpider_emu import codegen
        from xpider_emu.native_runner import BlockRunner

        if not codegen.available():
            self.skipTest("the block emitter is unavailable")
        address = 0x3001  # Use the same unaligned read model as the interpreter.
        left = (0xFFFFFFFF, 0x80000000, 7, 9)
        right = (1, 0x80000000, 7, 2)

        def packed(values):
            return sum(value << (32 * lane) for lane, value in enumerate(values))

        for mandatory, opcode, expected in (
                ("", "57", (0xFFFFFFFE, 0, 0, 11)),
                ("66", "57", (0xFFFFFFFE, 0, 0, 11)),
                ("66", "ef", (0xFFFFFFFE, 0, 0, 11)),
                ("66", "fe", (0, 0, 14, 11)),
                ("66", "76", (0, 0xFFFFFFFF, 0xFFFFFFFF, 0)),
                ("", "54", (1, 0x80000000, 7, 0)),
                ("66", "54", (1, 0x80000000, 7, 0)),
                ("66", "db", (1, 0x80000000, 7, 0)),
                ("", "55", (0, 0, 0, 2)),
                ("66", "55", (0, 0, 0, 2)),
                ("66", "df", (0, 0, 0, 2)),
                ("", "56", (0xFFFFFFFF, 0x80000000, 7, 11)),
                ("66", "56", (0xFFFFFFFF, 0x80000000, 7, 11)),
                ("66", "eb", (0xFFFFFFFF, 0x80000000, 7, 11))):
            for memory in (False, True):
                with self.subTest(opcode=mandatory + opcode, memory=memory):
                    setup = bytes.fromhex("83f802")  # CMP EAX,2 sets CF/SF.
                    if memory:
                        prefix = bytes.fromhex(mandatory + "440f" + opcode + "05")
                        end = CODE + len(setup) + len(prefix) + 4
                        operation = prefix + (address - end).to_bytes(4, "little", signed=True)
                    else:
                        operation = bytes.fromhex(mandatory + "450f" + opcode + "c1")
                    program = setup + operation + b"\xf4"
                    plain, fast = build(program), build(program)
                    for cpu in (plain, fast):
                        cpu.regs["rax"] = 1
                        cpu.xmm["xmm8"] = packed(left)
                        cpu.xmm["xmm9"] = packed(right)
                        cpu.ymm_high[8] = 0x12345678
                        cpu.memory.map(address, 0x100, "r", packed(right).to_bytes(16, "little"))
                    fast.native_runner = BlockRunner(fast)
                    self.addCleanup(fast.native_runner.close)
                    for cpu in (plain, fast):
                        self.assertEqual(cpu.run(10), 3)
                        self.assertEqual(cpu.xmm["xmm8"], packed(expected))
                        self.assertEqual(cpu.xmm["xmm9"], packed(right))
                        self.assertEqual(cpu.ymm_high[8], 0x12345678)
                        self.assertTrue(cpu.flags["cf"])
                        self.assertTrue(cpu.flags["sf"])
                    self.assertEqual(plain.xmm, fast.xmm)
                    self.assertEqual(state(plain), state(fast))
                    self.assertEqual(fast.native_runner.executed, 2)

    def test_all_wrapping_sse2_lane_widths_and_equality_stay_in_blocks(self):
        from xpider_emu import codegen
        from xpider_emu.native_runner import BlockRunner

        if not codegen.available():
            self.skipTest("the block emitter is unavailable")
        address = 0x3001
        for bits, add, sub, eq in ((8, "fc", "f8", "74"),
                                   (16, "fd", "f9", "75"),
                                   (32, "fe", "fa", "76"),
                                   (64, "d4", "fb", None)):
            mask = (1 << bits) - 1
            left = ([mask, 0, 1 << (bits - 1), 7] * 4)[:128 // bits]
            right = ([1, 1, 1 << (bits - 1), 2] * 4)[:128 // bits]

            def packed(values):
                return sum((value & mask) << (bits * i) for i, value in enumerate(values))

            cases = [(add, lambda x, y: (x + y) & mask),
                     (sub, lambda x, y: (x - y) & mask)]
            if eq is not None:
                cases.append((eq, lambda x, y: mask if x == y else 0))
            for opcode, operation in cases:
                for form in ("reg", "mem", "alias"):
                    with self.subTest(bits=bits, opcode=opcode, form=form):
                        setup = bytes.fromhex("83f802")  # CMP EAX,2 sets CF/SF.
                        if form == "mem":
                            prefix = bytes.fromhex("66440f" + opcode + "05")
                            end = CODE + len(setup) + len(prefix) + 4
                            op = prefix + (address - end).to_bytes(4, "little", signed=True)
                        else:
                            op = bytes.fromhex("66450f" + opcode
                                               + ("c0" if form == "alias" else "c1"))
                        expected = packed(operation(x, y) for x, y in zip(
                            left, left if form == "alias" else right))
                        program = setup + op + b"\xf4"
                        plain, jit, block = build(program), jitted(program), build(program)
                        block.native_runner = BlockRunner(block)
                        self.addCleanup(block.native_runner.close)
                        for cpu in (plain, jit, block):
                            cpu.regs["rax"] = 1
                            cpu.xmm.update(xmm8=packed(left), xmm9=packed(right))
                            cpu.ymm_high[8] = 0x1234567887654321
                            cpu.memory.map(address, 16, "r", packed(right).to_bytes(16, "little"))
                            self.assertEqual(cpu.run(10), 3)
                            self.assertEqual(cpu.xmm["xmm8"], expected)
                            self.assertEqual(cpu.xmm["xmm9"], packed(right))
                            self.assertEqual(cpu.ymm_high[8], 0x1234567887654321)
                            self.assertTrue(cpu.flags["cf"])
                            self.assertTrue(cpu.flags["sf"])
                            self.assertEqual(cpu.memory.read(address, 16),
                                             packed(right).to_bytes(16, "little"))
                        self.assertEqual(state(plain), state(jit))
                        self.assertEqual(state(plain), state(block))
                        self.assertEqual(block.native_runner.executed, 2)
                        self.assertNotIn(CODE + len(setup), jit.jit_runner.fallback_sites)

    def test_packed_xmm_compare_with_itself_and_faulting_memory_operand(self):
        from xpider_emu import codegen
        from xpider_emu.native_runner import BlockRunner

        if not codegen.available():
            self.skipTest("the block emitter is unavailable")
        for program, fault, expected in (
                (bytes.fromhex("660f76c0f4"), False, (1 << 128) - 1),
                (bytes.fromhex("660fdfc0f4"), False, 0),
                (bytes.fromhex("0f55c0f4"), False, 0),
                (bytes.fromhex("660ffe05f81f0000f4"), True, None),
                (bytes.fromhex("660fdf05f81f0000f4"), True, None),
                (bytes.fromhex("660ffc05f81f0000f4"), True, None),
                (bytes.fromhex("660ffb05f81f0000f4"), True, None),
                (bytes.fromhex("660f7505f81f0000f4"), True, None),
                (bytes.fromhex("0f5605f91f0000f4"), True, None)):
            plain, fast = build(program), build(program)
            for cpu in (plain, fast):
                cpu.xmm["xmm0"] = 0x123456789ABCDEF
                cpu.memory.map(0x3000, 8, "r", bytes(8))
                cpu.flags["cf"] = True
            fast.native_runner = BlockRunner(fast)
            self.addCleanup(fast.native_runner.close)
            for cpu in (plain, fast):
                if fault:
                    with self.assertRaises(MemoryFault):
                        cpu.run(10)
                    self.assertEqual(cpu.xmm["xmm0"], 0x123456789ABCDEF)
                else:
                    self.assertEqual(cpu.run(10), 2)
                    self.assertEqual(cpu.xmm["xmm0"], expected)
                self.assertTrue(cpu.flags["cf"])
            self.assertEqual(state(plain), state(fast))
            self.assertEqual(plain.xmm, fast.xmm)
            self.assertEqual(fast.native_runner.executed, 0 if fault else 1)

    def test_direct_call_retires_as_a_block_and_pushes_the_guest_return_address(self):
        from xpider_emu import codegen
        from xpider_emu.native_runner import BlockRunner

        if not codegen.available():
            self.skipTest("the block emitter is unavailable")
        # A nonzero high half ensures the emitted stack write takes all 64 bits.
        base, stack = 0x140001000, 0x5000
        body = bytes.fromhex("b82a000000c3")  # MOV EAX,42; RET
        for code, entry in ((bytes.fromhex("e801000000f4") + body, base),
                            (body + bytes.fromhex("e8f5fffffff4"), base + len(body))):
            with self.subTest(entry=entry):
                cpus = []
                for compiled in (False, True):
                    memory = Memory()
                    memory.map(base, 0x1000, "rx", code)
                    memory.map(stack, 0x1000, "rw")
                    cpu = CPU(memory, rip=entry)
                    cpu.regs["rsp"] = stack + 0x100
                    cpu.flags["cf"] = True
                    if compiled:
                        cpu.native_runner = BlockRunner(cpu)
                        self.addCleanup(cpu.native_runner.close)
                    self.assertEqual(cpu.run(100), 4)
                    self.assertEqual(cpu.regs["rax"], 42)
                    self.assertEqual(cpu.regs["rsp"], stack + 0x100)
                    self.assertTrue(cpu.flags["cf"])
                    self.assertEqual(cpu.memory.read(stack + 0xF8, 8),
                                     (entry + 5).to_bytes(8, "little"))
                    cpus.append(cpu)
                plain, fast = cpus
                self.assertEqual(state(plain), state(fast))
                self.assertEqual(fast.native_runner.executed, 3)  # CALL, MOV and RET
                self.assertNotIn(entry, fast.native_runner.fallback_sites)

    def test_near_return_fault_does_not_consume_the_stack(self):
        from xpider_emu import codegen
        from xpider_emu.native_runner import BlockRunner

        if not codegen.available():
            self.skipTest("the block emitter is unavailable")
        # Retire an instruction before the fault to check the block boundary
        # and distinguish the incoming flags from the flags on exit.
        code = bytes.fromhex("83f802c3b82a000000f4")  # CMP EAX,2; RET; MOV; HLT
        for prefix, permissions, rsp in ((b"", None, 0x5000),
                                         (code[:3], None, 0x5000),
                                         (code[:3], "x", 0x5000),
                                         (code[:3], "r", 0x5FFC)):
            with self.subTest(prefix=prefix, permissions=permissions, rsp=rsp):
                program = prefix + code[3:]
                plain, fast = build(program), build(program)
                fast.native_runner = BlockRunner(fast)
                self.addCleanup(fast.native_runner.close)
                for cpu in (plain, fast):
                    if permissions is not None:
                        cpu.memory.map(0x5000, 0x1000, permissions)
                    cpu.regs["rax"] = 1
                    cpu.regs["rsp"] = rsp
                    cpu.flags["cf"] = not prefix
                    with self.assertRaises(MemoryFault):
                        cpu.run(10)
                    self.assertEqual(cpu.regs["rsp"], rsp)
                    self.assertEqual(cpu.regs["rax"], 1)
                    self.assertEqual(cpu.last_instruction_address, CODE + len(prefix))
                    self.assertTrue(cpu.flags["cf"])
                    self.assertTrue(cpu.faulted)
                self.assertEqual(state(plain), state(fast))
                self.assertEqual(fast.native_runner.executed, int(bool(prefix)))
                self.assertEqual(fast.native_runner.fallback_sites, {CODE + len(prefix)})

    def test_near_return_ends_the_decoded_block(self):
        from xpider_emu import codegen
        from xpider_emu.blockcompiler import decode_block

        for encoding in ("c3", "48c3", "f3c3", "c21000", "cb"):
            with self.subTest(encoding=encoding):
                cpu = build(bytes.fromhex(encoding + "b82a000000"))
                block = decode_block(cpu.memory, CODE)
                if encoding == "c3":
                    self.assertEqual(block.ends, (1,))
                    self.assertEqual(block.operations[0][0] & 0xFF, codegen.RET_NEAR)
                else:
                    self.assertFalse(block.operations)

    def test_unsupported_instructions_fall_back_to_the_interpreter(self):
        # RDTSC is outside the subset, so the block must fall back for it.
        code = (bytes([0x48, 0xB8]) + (7).to_bytes(8, "little")
                + bytes([0x0F, 0x31, 0xF4]))
        fast = jitted(code)
        self.assertEqual(fast.run(100), 3)
        self.assertGreater(fast.jit_runner.fallbacks, 0)

    def test_blocks_are_compiled_once(self):
        cpu = jitted(counter_loop(500))
        cpu.run(100_000)
        self.assertEqual(cpu.jit_runner.compiled, 3)
        self.assertEqual(cpu.jit_runner.executed, 1002)
        self.assertEqual(len(cpu.jit_runner.blocks), 3)

    def test_self_modifying_code_is_recompiled(self):
        loop = bytearray(counter_loop(2))
        cpu = jitted(bytes(loop))
        cpu.run(100)
        self.assertEqual(cpu.regs["rcx"], 0)
        # Rewrite the counter setup with a longer loop and rerun the same block.
        cpu.memory.write(CODE, counter_loop(5)[:5])
        cpu.rip = CODE
        cpu.halted = False
        cpu.run(100)
        self.assertEqual(cpu.regs["rcx"], 0)
        self.assertEqual(cpu.jit_runner.executed, 18)

    def test_extended_blocks_respect_the_instruction_limit(self):
        code = b"\x90" * 200 + b"\xf4"
        cpu = jitted(code)
        with self.assertRaises(StepLimitExceeded):
            cpu.run(50)
        self.assertEqual(cpu.tsc, 50)

    def test_halted_cpu_returns_no_steps(self):
        cpu = jitted(b"\xf4")
        self.assertEqual(cpu.run(10), 1)
        self.assertEqual(cpu.run(10), 0)
        self.assertTrue(cpu.halted)

    def test_write_hooks_can_be_added_and_removed(self):
        memory = Memory()
        memory.map(CODE, 0x100, "rw")
        seen = []
        hook = lambda address, size: seen.append((address, size))
        memory.add_write_hook(hook)
        memory.write(CODE, b"ab")
        memory.remove_write_hook(hook)
        memory.write(CODE, b"cd")
        self.assertEqual(seen, [(CODE, 2)])
        with self.assertRaises(ValueError):
            memory.remove_write_hook(hook)
        with self.assertRaises(ValueError):
            memory.add_write_hook(3)


class JitRandomTests(unittest.TestCase):
    """Compare random programs built only from the supported subset."""

    def instruction(self, generator):
        rex = 0x40
        if generator.randrange(2):
            rex |= 0x08                      # REX.W
        destination = generator.randrange(8)
        source = generator.randrange(8)
        if generator.randrange(2):
            rex |= 0x04                      # REX.R: high source register
        if generator.randrange(2):
            rex |= 0x01                      # REX.B: high destination register
        modrm = 0xC0 | ((source & 7) << 3) | (destination & 7)
        choice = generator.randrange(5)
        if choice == 0:
            size = 8 if rex & 0x08 else 4
            immediate = generator.randrange(1 << (size * 2))
            return (bytes([rex, 0xB8 + (destination & 7)])
                    + immediate.to_bytes(size, "little"))
        if choice == 1:
            return bytes([rex, generator.choice((0x89, 0x8B)), modrm])
        if choice == 2:
            opcode = generator.choice((0x01, 0x03, 0x09, 0x21, 0x29, 0x31, 0x39, 0x85))
            return bytes([rex, opcode, modrm])
        if choice == 3:
            extension = generator.choice((0, 1, 4, 5, 6, 7))
            return bytes([rex, 0x83, 0xC0 | (extension << 3) | (destination & 7),
                          generator.randrange(0, 200)])
        return bytes([rex, 0xC7, 0xC0 | (destination & 7)]) + generator.randrange(
            1 << 20).to_bytes(4, "little")

    def test_random_straight_line_programs_match(self):
        generator = random.Random(20261214)
        for trial in range(25):
            code = bytearray()
            for _ in range(generator.randrange(4, 14)):
                code += self.instruction(generator)
            code += b"\xf4"
            with self.subTest(trial=trial, code=bytes(code).hex()):
                plain = build(bytes(code))
                steps = plain.run(500)
                fast = jitted(bytes(code))
                self.assertEqual(fast.run(500), steps)
                self.assertEqual(dict(plain.regs), dict(fast.regs))
                self.assertEqual(dict(plain.flags), dict(fast.flags))
                self.assertEqual(plain.tsc, fast.tsc)

    def test_random_loops_match(self):
        generator = random.Random(7)
        for trial in range(10):
            body = bytearray()
            for _ in range(generator.randrange(1, 4)):
                body += self.instruction(generator)
            code = (bytes([0xb9]) + generator.randrange(1, 60).to_bytes(4, "little")
                    + bytes(body) + bytes([0xff, 0xc9])
                    + bytes([0x75]) + bytes([(-len(body) - 4) & 0xFF]) + bytes([0xf4]))
            with self.subTest(trial=trial):
                plain = build(bytes(code))
                fast = jitted(bytes(code))
                try:
                    steps = plain.run(5_000)
                except StepLimitExceeded:
                    with self.assertRaises(StepLimitExceeded):
                        fast.run(5_000)
                    continue
                self.assertEqual(fast.run(5_000), steps)
                self.assertEqual(dict(plain.regs), dict(fast.regs))
                self.assertEqual(dict(plain.flags), dict(fast.flags))

class JitGuestTests(unittest.TestCase):
    def test_cli_run_with_the_recompiler_matches_the_interpreter(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "loop.exe"
            path.write_bytes(make_audio_pe())
            plain = run_cli("run-pe", str(path), "--audio")
            fast = run_cli("run-pe", str(path), "--audio", "--jit")
        self.assertEqual(plain.returncode, 0, plain.stderr)
        self.assertEqual(fast.returncode, 0, fast.stderr)
        self.assertEqual(plain.stdout, fast.stdout)


if __name__ == "__main__":
    unittest.main()


class JitArithmeticTests(unittest.TestCase):
    def assert_same(self, code, steps=200):
        plain = build(code)
        plain_steps = plain.run(steps)
        fast = jitted(code)
        self.assertEqual(fast.run(steps), plain_steps)
        self.assertEqual(dict(plain.regs), dict(fast.regs))
        self.assertEqual(dict(plain.flags), dict(fast.flags))
        self.assertEqual(plain.tsc, fast.tsc)
        return plain

    def test_shifts_imul_unary_setcc_and_cmov(self):
        code = (bytes([0xB8]) + (0x12345678).to_bytes(4, "little")
                + bytes([0xC1, 0xE0, 0x04])          # shl eax, 4
                + bytes([0xC1, 0xE8, 0x03])          # shr eax, 3
                + bytes([0xC1, 0xF8, 0x02])          # sar eax, 2
                + bytes([0xB9, 0x05, 0x00, 0x00, 0x00])   # mov ecx, 5
                + bytes([0xD3, 0xE0])                # shl eax, cl
                + bytes([0x6B, 0xC8, 0x07])          # imul ecx, eax, 7
                + bytes([0x0F, 0xAF, 0xD1])          # imul edx, ecx
                + bytes([0xF7, 0xDA])                # neg edx
                + bytes([0xF7, 0xD2])                # not edx
                + bytes([0x48, 0x63, 0xF0])          # movsxd rsi, eax
                + bytes([0x39, 0xC0])                # cmp eax, eax
                + bytes([0x0F, 0x94, 0xC0])          # setz al
                + bytes([0x48, 0x0F, 0x44, 0xFE])    # cmove rdi, rsi
                + bytes([0xF4]))
        plain = self.assert_same(code)
        self.assertEqual(plain.regs["rdi"], plain.regs["rsi"])
        self.assertEqual(plain.regs["rax"] & 0xFF, 1)

    def test_shift_counts_and_byte_memory_forms_match(self):
        code = (bytes([0xB8]) + (0xFF000000).to_bytes(4, "little")
                + bytes([0xC1, 0xF8, 0x1F])          # sar eax, 0x1F
                + bytes([0xC1, 0xE0, 0x00])          # shl eax, 0 (flags kept)
                + bytes([0xD1, 0xE8])                # shr eax, 1
                + bytes([0xF4]))
        plain = self.assert_same(code)
        self.assertEqual(plain.regs["rax"] & 0xFFFFFFFF, 0x7FFFFFFF)

    def test_byte_register_forms_match(self):
        code = (bytes([0xB8, 0x44, 0x33, 0x22, 0x11])     # mov eax, 0x11223344
                + bytes([0xB4, 0x7F])                     # mov ah, 0x7F
                + bytes([0x04, 0x10])                     # add al, 0x10
                + bytes([0xB3, 0x05])                     # mov bl, 5
                + bytes([0x00, 0xD8])                     # add al, bl
                + bytes([0xD0, 0xE3])                     # shl bl, 1
                + bytes([0xD0, 0xFB])                     # sar bl, 1
                + bytes([0xF6, 0xDB])                     # neg bl
                + bytes([0xF6, 0xD7])                     # not bh
                + bytes([0x84, 0xC0])                     # test al, al
                + bytes([0xF4]))
        plain = self.assert_same(code)
        self.assertEqual(plain.regs["rax"] & 0xFF, 0x59)
        self.assertEqual((plain.regs["rax"] >> 8) & 0xFF, 0x7F)
        self.assertEqual(plain.regs["rbx"] & 0xFF, 0xFB)
        self.assertEqual((plain.regs["rbx"] >> 8) & 0xFF, 0xFF)


class JitMemoryTests(unittest.TestCase):
    DATA = 0x3000
    STACK = 0x5000

    def machines(self, code, data=b"", stack=True):
        def build_cpu():
            memory = Memory()
            memory.map(CODE, 0x1000, "rwx", code)
            memory.map(self.DATA, 0x1000, "rw", data)
            if stack:
                memory.map(self.STACK, 0x1000, "rw")
            cpu = CPU(memory, rip=CODE)
            cpu.regs["rsp"] = self.STACK + 0x800
            return cpu

        plain = build_cpu()
        fast = build_cpu()
        fast.jit_runner = BlockJit(fast)
        return plain, fast

    def run_both(self, code, data=b"", steps=500, stack=True, size=0x40):
        plain, fast = self.machines(code, data, stack)
        plain_steps = plain.run(steps)
        fast_steps = fast.run(steps)
        self.assertEqual(plain_steps, fast_steps)
        self.assertEqual(dict(plain.regs), dict(fast.regs))
        self.assertEqual(dict(plain.flags), dict(fast.flags))
        self.assertEqual(plain.tsc, fast.tsc)
        self.assertEqual(plain.xmm, fast.xmm)
        self.assertEqual(plain.ymm_high, fast.ymm_high)
        self.assertEqual(plain.memory.read(self.DATA, size),
                         fast.memory.read(self.DATA, size))
        return plain, fast

    def test_absolute_memory_operands(self):
        data = (bytes([0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88])
                + (2).to_bytes(8, "little") + bytes([0xFE, 0x01]) + bytes(6))
        code = (bytes([0x48, 0xB8]) + self.DATA.to_bytes(8, "little")   # mov rax, DATA
                + bytes([0x48, 0x8B, 0x08])                              # mov rcx, [rax]
                + bytes([0x48, 0x01, 0x48, 0x08])                        # add [rax+8], rcx
                + bytes([0x0F, 0xB6, 0x50, 0x10])                        # movzx edx, byte [rax+0x10]
                + bytes([0x0F, 0xBE, 0x70, 0x10])                        # movsx esi, byte [rax+0x10]
                + bytes([0x48, 0x8D, 0x3C, 0x48])                        # lea rdi, [rax+rcx*2]
                + bytes([0x48, 0x83, 0x40, 0x18, 0x05])                  # add qword [rax+0x18], 5
                + bytes([0xF4]))
        plain, _fast = self.run_both(code, data)
        self.assertEqual(plain.regs["rdx"], 0xFE)
        self.assertEqual(plain.regs["rsi"], 0xFFFFFFFE)
        self.assertEqual(plain.regs["rcx"], 0x8877665544332211)
        self.assertEqual(plain.regs["rdi"],
                         (self.DATA + 0x8877665544332211 * 2) & ((1 << 64) - 1))
        self.assertEqual(
            int.from_bytes(plain.memory.read(self.DATA + 8, 8), "little"),
            (2 + 0x8877665544332211) & ((1 << 64) - 1))

    def test_rip_relative_and_indexed_addressing(self):
        # mov rax, [rip+disp] ; mov [rsp+8], rax ; mov rbx, [rsp+8] ; hlt
        length = 7
        disp = self.DATA - (CODE + length)
        code = (bytes([0x48, 0x8B, 0x05]) + disp.to_bytes(4, "little", signed=True)
                + bytes([0x48, 0x89, 0x44, 0x24, 0x08])
                + bytes([0x48, 0x8B, 0x5C, 0x24, 0x08])
                + bytes([0xF4]))
        data = (0x1122334455667788).to_bytes(8, "little")
        plain, _fast = self.run_both(code, data)
        self.assertEqual(plain.regs["rax"], 0x1122334455667788)
        self.assertEqual(plain.regs["rbx"], 0x1122334455667788)
        self.assertEqual(plain.memory.read(self.STACK + 0x808, 8),
                         data)

    def test_push_pop_call_and_ret(self):
        code = (bytes([0xE8, 0x01, 0x00, 0x00, 0x00])      # call +1
                + bytes([0xF4])                            # hlt
                + bytes([0x53])                            # push rbx
                + bytes([0x5B])                            # pop rbx
                + bytes([0xC3]))                           # ret
        plain, fast = self.machines(code)
        steps = plain.run(100)
        self.assertEqual(fast.run(100), steps)
        self.assertEqual(dict(plain.regs), dict(fast.regs))
        self.assertEqual(plain.regs["rsp"], self.STACK + 0x800)
        self.assertEqual(plain.tsc, fast.tsc)
        # The loop over CALL/RET keeps working across blocks.
        code = (bytes([0xE8, 0x02, 0x00, 0x00, 0x00])      # call target
                + bytes([0xF4])                            # hlt
                + bytes([0x48, 0xFF, 0xC8])                # dec rax
                + bytes([0xC3]))                           # ret
        plain, fast = self.machines(code)
        plain.regs["rax"] = 3
        fast.regs["rax"] = 3
        self.assertEqual(fast.run(100), plain.run(100))
        self.assertEqual(plain.regs["rax"], 2)

    def test_faulting_memory_operand_leaves_the_same_state(self):
        # mov rax, [rbx] with rbx pointing at unmapped memory.
        code = bytes([0x48, 0x8B, 0x03, 0xF4])
        plain, fast = self.machines(code)
        plain.regs["rbx"] = 0x9000
        fast.regs["rbx"] = 0x9000
        with self.assertRaises(MemoryFault):
            plain.run(10)
        with self.assertRaises(MemoryFault):
            fast.run(10)
        self.assertEqual(plain.rip, fast.rip)
        self.assertEqual(plain.last_instruction_address, fast.last_instruction_address)
        self.assertEqual(plain.tsc, fast.tsc)
        self.assertTrue(plain.faulted and fast.faulted)
        self.assertEqual(type(plain.fault), type(fast.fault))

    def test_byte_memory_forms_match(self):
        data = bytes([0x10, 0x20, 0x30, 0x40, 0xFF, 0x80, 0x00, 0x7F])
        code = (bytes([0x48, 0xB8]) + self.DATA.to_bytes(8, "little")
                + bytes([0x80, 0x40, 0x01, 0x05])   # add byte [rax+1], 5
                + bytes([0xFE, 0x40, 0x04])         # inc byte [rax+4]
                + bytes([0x8A, 0x50, 0x05])         # mov dl, [rax+5]
                + bytes([0xF6, 0x50, 0x06])         # not byte [rax+6]
                + bytes([0xF4]))
        plain, _fast = self.run_both(code, data)
        self.assertEqual(plain.regs["rdx"] & 0xFF, 0x80)

    def test_indirect_call_jump_and_memory_stack_ops(self):
        # lea rax, [rip+target] ; call rax ; hlt ; target: push rbx ; pop rbx ; ret
        code = (bytes([0x48, 0x8D, 0x05, 0x03, 0x00, 0x00, 0x00])
                + bytes([0xFF, 0xD0, 0xF4])
                + bytes([0x53, 0x5B, 0xC3]))
        plain, fast = self.machines(code)
        steps = plain.run(100)
        self.assertEqual(fast.run(100), steps)
        self.assertEqual(dict(plain.regs), dict(fast.regs))
        self.assertEqual(plain.regs["rsp"], self.STACK + 0x800)

        # mov rax, DATA ; push qword [rax] ; pop rax ; mov rdx, [rax+0x20] ; jmp rdx
        end_address = CODE + 10 + 2 + 1 + 4 + 2
        data = bytearray(0x28)
        data[0x20:0x28] = end_address.to_bytes(8, "little")
        code = (bytes([0x48, 0xB8]) + self.DATA.to_bytes(8, "little")
                + bytes([0xFF, 0x30, 0x5B])
                + bytes([0x48, 0x8B, 0x50, 0x20])
                + bytes([0xFF, 0xE2, 0xF4]))
        plain, fast = self.machines(code, bytes(data))
        plain_steps = plain.run(100)
        self.assertEqual(fast.run(100), plain_steps)
        self.assertEqual(dict(plain.regs), dict(fast.regs))
        self.assertEqual(plain.regs["rax"], self.DATA)
        self.assertEqual(plain.regs["rbx"], 0)
        self.assertTrue(plain.halted and fast.halted and fast.rip == end_address + 1)

    def test_avx_vectors_match_the_interpreter(self):
        # ymm0 = [DATA] ; ymm1 = [DATA+0x20] ; ymm2 = ymm0 * ymm1 ; store ;
        # ymm3 = xor(ymm2, ymm0) ; store ; vzeroupper ; hlt
        data = bytes(range(0x40))
        code = (bytes.fromhex("c5fc100424")            # vmovups ymm0,[rsp]
                + bytes.fromhex("c5fc104c2420")        # vmovups ymm1,[rsp+0x20]
                + bytes.fromhex("c5fc59d1")            # vmulps ymm2,ymm0,ymm1
                + bytes.fromhex("c5fc290424")          # vmovaps [rsp],ymm0
                + bytes.fromhex("c5fdefd0")            # vpxor ymm2,ymm0,ymm0
                + bytes.fromhex("c5fe7f4c2420")        # vmovdqu [rsp+0x20],ymm1
                + bytes.fromhex("c5f877")              # vzeroupper
                + bytes([0xF4]))
        plain, fast = self.run_both(code, data, steps=50, size=0x40)
        self.assertEqual(fast.jit_runner.fallback_sites, set())
        self.assertEqual(plain.xmm["xmm2"], 0)

    def test_vperm2_zero_controls_preserve_high_register_aliases(self):
        chunks = [bytes([v]) * 16 for v in (0x11, 0x22, 0x33, 0x44)]
        data = b"".join(chunks) + b"!" * 32
        # Both high-register destinations alias a source; lane selection
        # must take place before either destination half is overwritten.
        for opcode in (0x06, 0x46):
            for imm in (0x21, 0x09, 0x91, 0x88):
                for modrm, store in ((0xCA, "c57c114840"),
                                      (0xD2, "c57c115040")):
                    with self.subTest(opcode=opcode, imm=imm, destination=modrm):
                        code = (b"\x48\xb8" + self.DATA.to_bytes(8, "little")
                                + bytes.fromhex("c57c1008 c57c105020")
                                + bytes((0xC4, 0x43, 0x35, opcode, modrm, imm))
                                + bytes.fromhex(store + " f4"))
                        _, fast = self.run_both(code, data, steps=20, size=96)
                        expected = ((bytes(16) if imm & 8 else chunks[imm & 3])
                                    + (bytes(16) if imm & 128 else chunks[(imm >> 4) & 3]))
                        self.assertEqual(fast.memory.read(self.DATA + 64, 32), expected)
                        self.assertEqual(fast.jit_runner.fallback_sites, set())

    def test_vperm2_fallback_keeps_upper_half_across_native_sse_block(self):
        from xpider_emu import codegen
        from xpider_emu.native_runner import BlockRunner
        if not codegen.available():
            self.skipTest("the block emitter is unavailable")
        # Zero lower half, copy ymm1's lower half to upper, then XOR only
        # the lower half using legacy SSE2. The emitted block must preserve
        # the interpreter-produced YMM upper half across its handover.
        code = bytes.fromhex("c4e37546c209 660fefc1 c5fc1100 f4")
        plain, fast = self.machines(code)
        for cpu in (plain, fast):
            cpu.regs["rax"] = self.DATA
            cpu.xmm["xmm1"] = 0x112233445566778899AABBCCDDEEFF00
            cpu.ymm_high[1] = 0x33333333
            cpu.xmm["xmm2"], cpu.ymm_high[2] = 0x44444444, 0x55555555
        fast.jit_runner = None
        fast.native_runner = BlockRunner(fast)
        self.addCleanup(fast.native_runner.close)
        self.assertEqual(fast.run(20), plain.run(20))
        expected = plain.xmm["xmm1"].to_bytes(16, "little") * 2
        self.assertEqual(plain.memory.read(self.DATA, 32), expected)
        self.assertEqual(fast.memory.read(self.DATA, 32), expected)
        self.assertEqual(fast.ymm_high[0], plain.ymm_high[0])
        self.assertIn(CODE, fast.native_runner.fallback_sites)
        self.assertGreater(fast.native_runner.executed, 0)

    def test_scalar_vex_forms_match_the_interpreter(self):
        # VMOVSS delegates, VADDSS decodes directly; then a 128-bit VMOVUPS.
        data = bytes(range(0x20))
        code = (bytes.fromhex("c5fa100424")            # vmovss xmm0,[rsp]
                + bytes.fromhex("c5fa104c2404")        # vmovss xmm1,[rsp+4]
                + bytes.fromhex("c5fa58c1")            # vaddss xmm0,xmm0,xmm1
                + bytes.fromhex("c5fa110424")          # vmovss [rsp],xmm0
                + bytes.fromhex("c5f8104c2410")        # vmovups xmm1,[rsp+0x10]
                + bytes([0xF4]))
        plain, fast = self.run_both(code, data, steps=50, size=0x20)
        self.assertEqual(fast.jit_runner.fallback_sites, set())
        self.assertEqual(plain.memory.read(self.DATA, 4),
                         fast.memory.read(self.DATA, 4))

    def test_random_memory_programs_match(self):
        generator = random.Random(99)
        for trial in range(15):
            code = bytearray(bytes([0x48, 0xB8])
                             + self.DATA.to_bytes(8, "little"))  # mov rax, DATA
            for _ in range(generator.randrange(2, 8)):
                displacement = generator.randrange(0, 0x30) & ~7
                kind = generator.randrange(4)
                if kind == 0:
                    code += bytes([0x48, 0x8B, 0x48, displacement])
                elif kind == 1:
                    code += bytes([0x48, 0x01, 0x48, displacement])
                elif kind == 2:
                    code += bytes([0x48, 0x31, 0x48, displacement])
                else:
                    code += bytes([0x48, 0x39, 0x48, displacement])
            code += bytes([0xF4])
            data = bytes(generator.randrange(256) for _ in range(0x40))
            with self.subTest(trial=trial):
                self.run_both(bytes(code), data)
