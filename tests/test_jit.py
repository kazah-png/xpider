import random
import tempfile
import unittest
from pathlib import Path

from tests.test_audio import make_audio_pe
from tests.test_cli import run_cli
from xpider_emu.cpu import CPU, StepLimitExceeded
from xpider_emu.jit import BlockJit, MAX_BLOCK_INSTRUCTIONS
from xpider_emu.memory import Memory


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

    def test_unsupported_instructions_fall_back_to_the_interpreter(self):
        # A multi-byte NOP is outside the subset, so it must still run.
        code = (b"\x48\xb8" + (7).to_bytes(8, "little")
                + b"\x0f\x1f\x00" + b"\xf4")
        fast = jitted(code)
        self.assertEqual(fast.run(100), 3)
        self.assertEqual(fast.regs["rax"], 7)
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
