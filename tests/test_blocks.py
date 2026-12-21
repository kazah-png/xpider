"""The decoder, against the assembler and against the interpreter.

``tests/test_native.py`` builds guest programs from a list of operations and
compares the interpreter with the core and the block. This file starts one
step earlier: it writes the same programs as guest bytes, decodes them back
into a list of operations, and checks both that the list came back unchanged
and that the block built from it ends in the state the interpreter reaches.
"""

import random
import sys
import unittest
from pathlib import Path

from xpider_emu import blockcompiler, codegen
from xpider_emu.cpu import CPU, StepLimitExceeded
from xpider_emu.memory import Memory

# The guest assembler used to write the programs below lives with the other
# engine tests; discovery puts this directory on the path, running one file
# does not.
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from test_native import (CODE, DATA, FAULT_WRITE, LIBRARY, SKIP,  # noqa: E402
                         STACK, build_core, guest_code)


def program(operations):
    return guest_code(operations)


IMMEDIATE_FORMS = (codegen.MOV_IMM, codegen.ADD_IMM, codegen.SUB_IMM,
                   codegen.AND_IMM, codegen.OR_IMM, codegen.XOR_IMM,
                   codegen.CMP_IMM, codegen.SHL_IMM, codegen.SHR_IMM,
                   codegen.SAR_IMM)
REGISTER_FORMS = (codegen.MOV_REG, codegen.ADD_REG, codegen.SUB_REG,
                  codegen.AND_REG, codegen.OR_REG, codegen.XOR_REG,
                  codegen.CMP_REG, codegen.TEST_REG)


class DecoderRoundTrip(unittest.TestCase):
    """Every operation the assembler can write, the decoder reads back."""

    def round_trip(self, operations):
        memory = Memory()
        memory.map(CODE, 0x1000, "rwx", program(operations))
        decoded = blockcompiler.decode_block(memory, CODE)
        self.assertEqual(list(decoded.operations), [tuple(op) for op in operations])
        self.assertEqual(decoded.length, len(program(operations)) - 1)
        return decoded

    def test_register_forms(self):
        make = codegen.operation
        self.round_trip([
            make(codegen.MOV_IMM, dst=0, immediate=0x1122334455667788),
            make(codegen.MOV_REG, dst=1, src=0),
            make(codegen.ADD_REG, dst=0, src=1),
            make(codegen.SUB_REG, dst=2, src=1, width=32),
            make(codegen.AND_REG, dst=3, src=4),
            make(codegen.OR_REG, dst=5, src=6, width=32),
            make(codegen.XOR_REG, dst=7, src=8),
            make(codegen.CMP_REG, dst=9, src=10),
            make(codegen.TEST_REG, dst=11, src=12),
            make(codegen.ADD_IMM, dst=13, immediate=-1),
            make(codegen.OR_IMM, dst=14, immediate=0x40),
            make(codegen.AND_IMM, dst=15, immediate=-3),
            make(codegen.SUB_IMM, dst=0, immediate=7, width=32),
            make(codegen.XOR_IMM, dst=1, immediate=0xFF),
            make(codegen.CMP_IMM, dst=2, immediate=1),
            make(codegen.INC, dst=3),
            make(codegen.DEC, dst=4, width=32),
            make(codegen.NOT, dst=5),
            make(codegen.BSWAP, dst=9, width=32),
            make(codegen.BSWAP, dst=15),
            make(codegen.SHL_IMM, dst=6, immediate=3),
            make(codegen.SHR_IMM, dst=7, immediate=1, width=32),
            make(codegen.SAR_IMM, dst=8, immediate=5),
            make(codegen.NOP),
        ])

    def test_memory_forms(self):
        data = bytes(range(64))
        self.round_trip([
            codegen.load(0, base="r15", displacement=8),
            codegen.load(1, base="r15", index="r14", scale=4, displacement=16),
            codegen.load(2, base="r15", index="r14", scale=8),
            codegen.load(3, base="r15", displacement=0x30, width=32),
            codegen.store(0, base="r15", displacement=8),
            codegen.store(1, base="r15", index="r14", scale=2, displacement=32),
            codegen.store(2, base="r15", width=32),
            codegen.store_immediate(0x5A, base="r15", displacement=8),
            codegen.store_immediate(-1, base="r15", width=32),
            codegen.lea(4, base="r15", index="r14", scale=4, displacement=16),
            codegen.lea(5, base="r15"),
        ])
        self.assertTrue(data)

    def test_alignment_padding_consumes_one_instruction(self):
        for nop in (bytes.fromhex("66 2e 0f 1f 84 00 00 00 00 00"),
                    bytes.fromhex("66 66 2e 0f 1f 84 00 00 00 00 00"),
                    bytes.fromhex("66 90")):
            with self.subTest(nop=nop):
                memory = Memory()
                code = nop + bytes.fromhex("83 c0 01 f4")
                memory.map(CODE, len(code), "rx", code)
                decoded = blockcompiler.decode_block(memory, CODE)
                self.assertEqual(decoded.ends, (len(nop), len(nop) + 3))
                self.assertEqual(decoded.operations[0], codegen.operation(codegen.NOP))

    def test_alignment_prefix_does_not_change_other_operand_sizes(self):
        for data in ("66 b8 01 00", "2e 8b 00", "2e 0f 85 01 00 00 00"):
            with self.subTest(data=data):
                code = bytes.fromhex(data)
                memory = Memory()
                memory.map(CODE, len(code), "rx", code)
                self.assertFalse(blockcompiler.decode_block(memory, CODE).operations)

    def test_a_branch_ends_the_block(self):
        make = codegen.operation
        operations = [make(codegen.ADD_IMM, dst=0, immediate=1)]
        code = guest_code(operations)[:-1] + bytes([0xEB, 0x00])
        code += bytes([0xF4])             # nothing may decode past the branch
        memory = Memory()
        memory.map(CODE, 0x1000, "rwx", code)
        decoded = blockcompiler.decode_block(memory, CODE)
        self.assertEqual(len(decoded.operations), 2)
        self.assertEqual(decoded.operations[-1][0], codegen.JMP)
        self.assertEqual(decoded.length, len(code) - 1)

    def test_the_decoder_consumes_nothing_at_an_unknown_byte(self):
        memory = Memory()
        memory.map(CODE, 0x1000, "rwx", bytes([0xCC, 0x00, 0xF4]))
        decoded = blockcompiler.decode_block(memory, CODE)
        self.assertEqual(len(decoded.operations), 0)
        self.assertEqual(decoded.length, 0)

    def test_the_three_multiply_forms(self):
        self.round_trip([
            codegen.multiply(0, src=1),
            codegen.multiply(2, immediate=7),
            codegen.multiply(3, src=4, immediate=-5),
            codegen.multiply(5, immediate=100000),
            codegen.multiply(6, src=7, width=32),
            codegen.multiply(8, immediate=-3, width=32),
        ])

    def test_widening_moves(self):
        self.round_trip([
            codegen.widen(0, 1),
            codegen.widen(0, 1, 32, signed=True),
            codegen.widen(2, 3, 16, width=32),
            # A 32-bit widening without a sign is a plain move, and both
            # sides say so.
            codegen.operation(codegen.MOV_REG, dst=4, src=5, width=32),
            codegen.widen(4, 5, 32, signed=True),
            codegen.load_widened(6, 8, base="r15", displacement=8),
            codegen.load_widened(7, 32, signed=True, base="r15", index="r14",
                                 scale=4, displacement=16),
            codegen.load_widened(8, 16, base="r15"),
        ])

    def test_arithmetic_with_a_memory_source(self):
        self.round_trip([
            codegen.alu_memory(codegen.ADD_REG, 0, base="r15", displacement=8),
            codegen.alu_memory(codegen.SUB_REG, 1, base="r15", index="r14",
                               scale=4, displacement=16),
            codegen.alu_memory(codegen.CMP_REG, 2, base="r15", width=32),
            codegen.alu_memory(codegen.OR_REG, 3, base="r15", displacement=32),
            codegen.alu_memory(codegen.AND_REG, 4, base="r15", displacement=40),
            codegen.alu_memory(codegen.XOR_REG, 5, base="r15", displacement=48),
        ])

    def test_a_byte_store(self):
        self.round_trip([
            codegen.store_immediate(0x5A, width=8, base="r15", displacement=3),
            codegen.store_immediate(-1, base="r15"),
        ])

    def test_the_one_operand_forms(self):
        self.round_trip([
            codegen.group3(4, 1),          # mul rcx
            codegen.group3(5, 2),          # imul rdx
            codegen.group3(6, 3, width=32),  # div ebx
            codegen.group3(7, 4),          # idiv rsp
        ])

    def test_a_random_program_round_trips(self):
        rng = random.Random(0xDEC0DE)
        codes = [codegen.MOV_IMM, codegen.MOV_REG, codegen.ADD_IMM,
                 codegen.ADD_REG, codegen.SUB_IMM, codegen.SUB_REG,
                 codegen.AND_IMM, codegen.AND_REG, codegen.OR_IMM,
                 codegen.OR_REG, codegen.XOR_IMM, codegen.XOR_REG,
                 codegen.CMP_IMM, codegen.CMP_REG, codegen.TEST_REG,
                 codegen.SHL_IMM, codegen.SHR_IMM, codegen.SAR_IMM,
                 codegen.INC, codegen.DEC, codegen.NOT, codegen.NOP]
        shifts = (codegen.SHL_IMM, codegen.SHR_IMM, codegen.SAR_IMM)
        for _ in range(50):
            operations = []
            for _ in range(rng.randint(1, 12)):
                if rng.random() < 0.25:
                    kind = rng.choice((codegen.LOAD, codegen.STORE,
                                       codegen.LEA, codegen.STORE_IMM))
                    value = rng.randrange(14)
                    if kind == codegen.STORE_IMM:
                        operations.append(codegen.store_immediate(
                            rng.randrange(-2 ** 31, 2 ** 31), base="r15",
                            displacement=rng.choice((0, 8, 32)),
                            width=rng.choice((32, 64))))
                        continue
                    operations.append(codegen.memory_operation(
                        kind, value, base="r15",
                        index=rng.choice((None, "r14")),
                        scale=rng.choice((1, 2, 4, 8)),
                        displacement=rng.choice((0, 8, 32)),
                        width=rng.choice((32, 64))))
                    continue
                # Only the fields an operation reads are filled in: a decoded
                # operation cannot carry a source or an immediate its own
                # encoding has no room for.
                code = rng.choice(codes)
                if code in IMMEDIATE_FORMS:
                    immediate = (rng.randint(0, 70) if code in shifts
                                 else rng.randrange(1 << 31))
                    operations.append(codegen.operation(
                        code, dst=rng.randrange(14), immediate=immediate,
                        width=rng.choice((32, 64))))
                elif code in REGISTER_FORMS:
                    operations.append(codegen.operation(
                        code, dst=rng.randrange(14), src=rng.randrange(14),
                        width=rng.choice((32, 64))))
                elif code == codegen.NOP:
                    # A nop has no operands and no operand size in this model.
                    operations.append(codegen.operation(codegen.NOP))
                else:
                    operations.append(codegen.operation(
                        code, dst=rng.randrange(14),
                        width=rng.choice((32, 64))))
            with self.subTest(operations=operations):
                self.round_trip(operations)


@unittest.skipIf(LIBRARY is None, SKIP)
class DecodedBlockBehaviour(unittest.TestCase):
    """A block decoded from guest bytes ends where the core ends.

    The core is the reference here rather than the interpreter because a
    fault has to be compared as a fault: the interpreter raises, while the core
    records it and stops on the instruction, which is what a block does too.
    """

    def check(self, operations, regs=None, flags=None, data=b"", fault=0):
        code = guest_code(operations)
        memory = Memory()
        memory.map(CODE, 0x1000, "rwx", code)
        memory.map(DATA, 0x1000, "rw", data)
        memory.map(STACK, 0x1000, "rw")

        guest, guest_regions = build_core(memory)
        compiled, compiled_regions = build_core(memory)
        state = {name: 0 for name in codegen.REGISTERS}
        state.update(regs or {})
        initial_flags = dict(flags or {})

        guest.load_regs(dict(state))
        guest.set_flags(dict(initial_flags))
        guest.set_rip(CODE)
        steps = guest.run(len(operations) + 1)
        expected_regs = guest.regs()
        expected_flags = guest.flags()
        expected_data = bytes(guest_regions[DATA])
        guest.close()

        probe = Memory()
        probe.map(CODE, 0x1000, "rwx", code)
        decoded = blockcompiler.decode_block(probe, CODE)
        self.assertEqual(len(decoded.operations), len(operations))
        block = codegen.compile_block(decoded.operations, LIBRARY)

        compiled.load_regs(dict(state))
        compiled.set_flags(dict(initial_flags))
        retired = block.run(compiled)
        self.assertEqual(compiled.fault(), fault)
        self.assertEqual(retired, steps - 1 if fault == 0 else steps)
        self.assertEqual(compiled.regs(), expected_regs)
        self.assertEqual(compiled.flags(), expected_flags)
        self.assertEqual(bytes(compiled_regions[DATA]), expected_data)
        registers = compiled.regs()
        compiled.close()
        return retired, registers

    def test_arithmetic_and_moves(self):
        make = codegen.operation
        operations = [
            make(codegen.MOV_IMM, dst=0, immediate=0x1234),
            make(codegen.ADD_IMM, dst=0, immediate=0x10),
            make(codegen.MOV_REG, dst=1, src=0),
            make(codegen.SUB_REG, dst=1, src=0, width=32),
            make(codegen.TEST_REG, dst=0, src=0),
            make(codegen.INC, dst=2),
            make(codegen.NOP),
        ]
        self.check(operations, regs={"rax": 7})

    def test_memory_and_lea(self):
        make = codegen.operation
        operations = [
            make(codegen.MOV_IMM, dst=15, immediate=DATA + 0x80),
            codegen.store_immediate(0x1234, base="r15", displacement=8),
            codegen.load(0, base="r15", displacement=8),
            make(codegen.MOV_IMM, dst=1, immediate=3),
            codegen.load(2, base="r15", index="rcx", scale=4, displacement=8),
            codegen.lea(3, base="r15", index="rcx", scale=8, displacement=16),
            codegen.store(3, base="r15", displacement=0x40),
        ]
        self.check(operations, regs={"rcx": 3}, data=bytes(range(256)) * 16)

    def test_widening_matches_the_core(self):
        make = codegen.operation
        operations = [
            make(codegen.MOV_IMM, dst=15, immediate=DATA),
            make(codegen.MOV_IMM, dst=0, immediate=0x80),
            codegen.widen(1, 0),                      # movzx ecx, al  -> 0x80
            codegen.widen(2, 0, signed=True),         # movsx rdx, al  -> -128
            codegen.widen(3, 0, signed=True, width=32),
            codegen.store_immediate(-2, base="r15", width=32),
            codegen.load_widened(8, 8, base="r15"),    # movzx r8, byte
            codegen.load_widened(9, 32, signed=True, base="r15"),
            codegen.load_widened(10, 16, base="r15"),
        ]
        _retired, registers = self.check(operations, data=b"")
        self.assertEqual(registers["rcx"], 0x80)
        self.assertEqual(registers["rdx"], 0xFFFFFFFFFFFFFF80)
        self.assertEqual(registers["rbx"], 0xFFFFFF80)
        self.assertEqual(registers["r8"], 0xFE)
        self.assertEqual(registers["r9"], 0xFFFFFFFFFFFFFFFE)
        self.assertEqual(registers["r10"], 0xFFFE)

    def test_a_multiply_leaves_the_flags_the_guest_leaves(self):
        make = codegen.operation
        operations = [
            # A product that fits: carry and overflow clear.
            make(codegen.MOV_IMM, dst=0, immediate=6),
            make(codegen.MOV_IMM, dst=1, immediate=7),
            make(codegen.TEST_REG, dst=0, src=0),
            codegen.multiply(0, src=1),
            # A product that does not fit: carry and overflow set.
            make(codegen.MOV_IMM, dst=2, immediate=0x7FFFFFFFFFFFFFFF),
            make(codegen.MOV_IMM, dst=3, immediate=3),
            codegen.multiply(2, src=3),
            # 32-bit form, with the immediate signed.
            codegen.multiply(4, immediate=-3, width=32),
            # The immediate form with destination and source different: the
            # product is the source times the immediate, so rbp must not depend
            # on what it held before.
            make(codegen.MOV_IMM, dst=5, immediate=0x20),
            make(codegen.MOV_IMM, dst=6, immediate=3),
            codegen.multiply(5, src=6, immediate=7),
        ]
        _retired, registers = self.check(operations, regs={"r8": 0x1000})
        self.assertEqual(registers["rbp"], 3 * 7)

    def test_multiply_and_divide_match_the_core(self):
        make = codegen.operation
        operations = [
            make(codegen.MOV_IMM, dst=0, immediate=0xFFFFFFFFFFFFFFFF),
            make(codegen.MOV_IMM, dst=2, immediate=3),
            make(codegen.MOV_IMM, dst=1, immediate=7),
            codegen.group3(4, 1),          # mul rcx: rdx:rax = rcx * rax
            make(codegen.MOV_IMM, dst=0, immediate=100),
            make(codegen.MOV_IMM, dst=2, immediate=0),
            make(codegen.MOV_IMM, dst=1, immediate=7),
            codegen.group3(6, 1),          # div rcx: 100 / 7
        ]
        _retired, registers = self.check(operations)
        self.assertEqual(registers["rax"], 100 // 7)
        self.assertEqual(registers["rdx"], 100 % 7)

    def test_memory_arithmetic_and_byte_stores_match_the_core(self):
        make = codegen.operation
        operations = [
            make(codegen.MOV_IMM, dst=15, immediate=DATA),
            make(codegen.MOV_IMM, dst=0, immediate=0x1000),
            make(codegen.MOV_IMM, dst=1, immediate=0x30),
            codegen.store(1, base="r15", displacement=8),
            codegen.store_immediate(0x7F, width=8, base="r15", displacement=3),
            codegen.alu_memory(codegen.SUB_REG, 0, base="r15", displacement=8),
            codegen.alu_memory(codegen.CMP_REG, 0, base="r15", displacement=8),
            codegen.alu_memory(codegen.ADD_REG, 2, base="r15", width=32),
        ]
        _retired, registers = self.check(operations, data=bytes(0x40))
        self.assertEqual(registers["rax"], 0x1000 - 0x30)

    def test_a_division_by_zero_faults_where_the_core_does(self):
        make = codegen.operation
        operations = [
            make(codegen.MOV_IMM, dst=0, immediate=10),
            make(codegen.MOV_IMM, dst=2, immediate=0),
            make(codegen.MOV_IMM, dst=1, immediate=0),
            codegen.group3(6, 1),          # div rcx with a zero divisor
            make(codegen.ADD_IMM, dst=3, immediate=1),
        ]
        from xpider_emu.native import FAULT_DIVIDE
        self.check(operations, fault=FAULT_DIVIDE)

    def test_a_fault_stops_at_the_same_store(self):
        make = codegen.operation
        operations = [
            make(codegen.MOV_IMM, dst=0, immediate=0x90000),
            make(codegen.MOV_IMM, dst=1, immediate=9),
            codegen.store(1, base="rax"),
            make(codegen.ADD_IMM, dst=1, immediate=1),
        ]
        self.check(operations, fault=FAULT_WRITE)


@unittest.skipIf(LIBRARY is None, SKIP)
class BlockLoop(unittest.TestCase):
    """A loop runs through blocks, and ends where the interpreter ends."""

    def run_blocks(self, core, memory, state, flags, limit=64):
        """Drive the guest with blocks, one decoded prefix at a time."""
        core.load_regs(dict(state))
        core.set_flags(dict(flags))
        core.set_rip(CODE)
        retired = 0
        blocks = 0
        while blocks < limit:
            decoded = blockcompiler.decode_block(memory, core.get_rip())
            if not decoded.operations:
                return retired, blocks, "nothing at 0x%x" % core.get_rip()
            block = codegen.compile_block(decoded.operations, LIBRARY)
            done = block.run(core)
            retired += done
            blocks += 1
            if done < len(decoded.operations):
                return retired, blocks, "fault"
            if decoded.operations[-1][0] & 0xFF in (codegen.JCC, codegen.JMP):
                continue                  # the block wrote the next address
            core.set_rip(decoded.rip_after(done))
        return retired, blocks, "limit"

    def check(self, code, data=b"", regs=None, flags=None):
        memory = Memory()
        memory.map(CODE, 0x1000, "rwx", code)
        memory.map(DATA, 0x1000, "rw", data)
        memory.map(STACK, 0x1000, "rw")
        state = {name: 0 for name in codegen.REGISTERS}
        state.update(regs or {})
        initial_flags = dict(flags or {})

        cpu = CPU(memory, rip=CODE)
        for name, value in state.items():
            cpu.regs[name] = value
        for name, value in initial_flags.items():
            cpu.flags[name] = value
        steps = cpu.run(100_000)

        probe = Memory()
        probe.map(CODE, 0x1000, "rwx", code)
        core, regions = build_core(memory)
        retired, blocks, why = self.run_blocks(core, probe, state, initial_flags)
        # The driver stops at the last instruction, which is the HLT the
        # decoder does not take, so it retires one fewer than the interpreter.
        self.assertEqual(retired, steps - 1, why)
        self.assertEqual(core.regs(), dict(cpu.regs))
        self.assertEqual(core.flags(), dict(cpu.flags))
        self.assertEqual(code[core.get_rip() - CODE], 0xF4, why)
        core.close()
        return blocks

    def test_a_counting_loop_runs_in_blocks(self):
        # mov ecx, 5 ; loop: dec ecx ; jne loop ; hlt
        code = bytes.fromhex("b905000000" "ffc9" "75fc" "f4")
        blocks = self.check(code)
        self.assertGreaterEqual(blocks, 5)

    def test_a_summing_loop_over_memory_runs_in_blocks(self):
        data = b"".join((index + 1).to_bytes(8, "little") for index in range(8))
        # mov rsi, DATA ; xor eax, eax ; mov ecx, 8
        # loop: mov rdx, [rsi] ; add rax, rdx ; add rsi, 8 ; dec ecx ; jne loop ; hlt
        code = (bytes.fromhex("48be") + DATA.to_bytes(8, "little")
                + bytes.fromhex("31c0" "b908000000")
                + bytes.fromhex("488b16" "4801d0" "4883c608" "ffc9" "75f2" "f4"))
        blocks = self.check(code, data=data)
        self.assertGreaterEqual(blocks, 8)


@unittest.skipIf(LIBRARY is None, SKIP)
class BlockBackend(unittest.TestCase):
    """The block backend over the runner: same steps, same state, same faults."""

    def build(self, code, data=b""):
        memory = Memory()
        memory.map(CODE, 0x1000, "rwx", code)
        memory.map(DATA, 0x1000, "rw", data)
        memory.map(STACK, 0x1000, "rw")
        cpu = CPU(memory, rip=CODE)
        cpu.regs["rsp"] = STACK + 0x800
        return cpu

    def check(self, code, data=b""):
        from xpider_emu.native_runner import BlockRunner

        plain = self.build(code, data)
        steps = plain.run(100_000)
        other = self.build(code, data)
        runner = BlockRunner(other)
        if not codegen.available(LIBRARY):
            self.skipTest(SKIP)
        self.assertEqual(runner.run(100_000), steps)
        self.assertEqual(dict(other.regs), dict(plain.regs))
        self.assertEqual(dict(other.flags), dict(plain.flags))
        self.assertEqual(other.tsc, plain.tsc)
        return runner

    def test_a_counting_loop(self):
        code = bytes.fromhex("b905000000" "ffc9" "75fc" "f4")
        runner = self.check(code)
        # Two blocks: the prologue and the loop body, and the loop stays inside
        # the dispatch loop because its block ends in a branch.
        self.assertEqual(runner.compiled, 2)
        self.assertEqual(runner.executed, 11)

    def test_a_summing_loop_over_memory(self):
        data = b"".join((index + 1).to_bytes(8, "little") for index in range(8))
        code = (bytes.fromhex("48be") + DATA.to_bytes(8, "little")
                + bytes.fromhex("31c0" "b908000000")
                + bytes.fromhex("488b16" "4801d0" "4883c608" "ffc9" "75f2" "f4"))
        runner = self.check(code, data=data)
        self.assertEqual(runner.executed, 43)
        self.assertEqual(runner.fallbacks, 1)

    def test_gcc_alignment_nop_does_not_read_its_operand(self):
        # The SIB operand names unmapped RAX + RAX; the NOP never reads it.
        code = bytes.fromhex("b8 00 00 09 00" "83 f8 00"
                             "66 66 2e 0f 1f 84 00 00 00 00 00"
                             "75 05" "b8 00 00 00 00" "f4")
        runner = self.check(code)
        self.assertEqual(runner.executed, 4)
        self.assertEqual(runner.cpu.regs["rax"], 0x90000)

    def test_a_new_block_respects_a_short_budget(self):
        from xpider_emu.native_runner import BlockRunner

        code = bytes.fromhex("b807000000" "83c001" "83c002" "f4")
        plain, guest = self.build(code), self.build(code)
        runner = BlockRunner(guest)
        self.addCleanup(runner.close)
        for execute in (plain.run, runner.run):
            with self.assertRaises(StepLimitExceeded):
                execute(1)
        self.assertEqual((guest.regs, guest.rip, guest.tsc),
                         (plain.regs, plain.rip, plain.tsc))
        self.assertEqual((guest.regs["rax"], guest.tsc, runner.executed), (7, 1, 1))
        self.assertEqual(runner.run(3), plain.run(3))
        self.assertEqual(guest.regs["rax"], 10)

    def test_a_cached_branch_does_not_run_past_the_budget(self):
        from xpider_emu.native_runner import BlockRunner

        code = bytes.fromhex("b905000000" "ffc9" "75fc" "f4")
        plain, guest = self.build(code), self.build(code)
        runner = BlockRunner(guest)
        self.addCleanup(runner.close)
        for budget in (5, 1, 1):
            for execute in (plain.run, runner.run):
                with self.assertRaises(StepLimitExceeded):
                    execute(budget)
            self.assertEqual((guest.regs, guest.flags, guest.rip, guest.tsc),
                             (plain.regs, plain.flags, plain.rip, plain.tsc))
        self.assertEqual(guest.tsc, 7)
        self.assertEqual(runner.run(5), plain.run(5))

    def test_a_fault_reaches_the_caller(self):
        from xpider_emu.memory import MemoryFault
        # mov rax, 0x90000 ; mov [rax], ecx
        code = bytes.fromhex("48b80000090000000000" "8908" "f4")
        memory = Memory()
        memory.map(CODE, 0x1000, "rwx", code)
        cpu = CPU(memory, rip=CODE)
        from xpider_emu.native_runner import BlockRunner
        runner = BlockRunner(cpu)
        with self.assertRaises(MemoryFault):
            runner.run(1_000)
