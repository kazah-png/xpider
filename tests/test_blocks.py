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

    def test_the_decoder_stops_at_a_branch(self):
        make = codegen.operation
        operations = [make(codegen.ADD_IMM, dst=0, immediate=1)]
        code = guest_code(operations)[:-1] + bytes([0xEB, 0x00]) + bytes([0xF4])
        memory = Memory()
        memory.map(CODE, 0x1000, "rwx", code)
        decoded = blockcompiler.decode_block(memory, CODE)
        self.assertEqual(len(decoded.operations), 1)
        self.assertEqual(decoded.length, len(code) - 3)

    def test_the_decoder_consumes_nothing_at_an_unknown_byte(self):
        memory = Memory()
        memory.map(CODE, 0x1000, "rwx", bytes([0xEB, 0x00, 0xF4]))
        decoded = blockcompiler.decode_block(memory, CODE)
        self.assertEqual(len(decoded.operations), 0)
        self.assertEqual(decoded.length, 0)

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
        compiled.close()
        return retired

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

    def test_a_fault_stops_at_the_same_store(self):
        make = codegen.operation
        operations = [
            make(codegen.MOV_IMM, dst=0, immediate=0x90000),
            make(codegen.MOV_IMM, dst=1, immediate=9),
            codegen.store(1, base="rax"),
            make(codegen.ADD_IMM, dst=1, immediate=1),
        ]
        self.check(operations, fault=FAULT_WRITE)
