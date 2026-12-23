"""Public scalar arithmetic and SCC control within the synthetic wave32."""
import operator
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from xpider_emu.gpu import CMD_RUN_WAVE32, CMD_SET_TEXTURE, CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

MASK = 0xFFFFFFFF
END = 0xBF810000


def words(*items):
    return struct.pack(f"<{len(items)}I", *items)


def mov(dst, src):
    return 0xBE800300 | (dst << 16) | src


def binary(op, dst, a, b):
    return 0x80000000 | (op << 23) | (dst << 16) | (b << 8) | a


def compare(op, a, b):
    return 0xBF000000 | (op << 16) | (b << 8) | a


def vmove(src):
    return 0x7E000200 | src


def signed(v):
    return int.from_bytes(v.to_bytes(4, "little"), "little", signed=True)


class WaveScalarTests(unittest.TestCase):
    def test_comparisons_against_signed_and_unsigned_oracle(self):
        values = (0, 1, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFE, MASK)
        predicates = (operator.eq, operator.ne, operator.gt, operator.ge,
                      operator.lt, operator.le)
        for a in values:
            for b in values:
                for op in range(12):
                    x, y = (signed(a), signed(b)) if op < 6 else (a, b)
                    want = int(predicates[op % 6](x, y))
                    code = words(mov(31, 255), a, compare(op, 31, 255), b,
                                 binary(10, 0, 129, 128), vmove(0), END)
                    self.assertEqual(execute_wave32(code), (want,)*32, (a, b, op))

    def test_binary_results_and_scc_against_integer_oracle(self):
        values = (0, 1, 31, 32, 0x7FFFFFFF, 0x80000000, MASK)
        operations = {
            0: lambda a, b, c: ((a+b) % (1<<32), int(a+b > MASK)),
            4: lambda a, b, c: ((a+b+c) % (1<<32), int(a+b+c > MASK)),
            10: lambda a, b, c: (a if c else b, c),
            14: lambda a, b, c: (a & b, int(bool(a & b))),
            16: lambda a, b, c: (a | b, int(bool(a | b))),
            18: lambda a, b, c: (a ^ b, int(bool(a ^ b))),
            30: lambda a, b, c: ((a * 2**(b % 32)) % (1<<32),
                                  int(bool((a * 2**(b % 32)) % (1<<32)))),
            32: lambda a, b, c: (a // 2**(b % 32), int(bool(a // 2**(b % 32)))),
            34: lambda a, b, c: ((signed(a) // 2**(b % 32)) % (1<<32),
                                  int(bool(signed(a) // 2**(b % 32)))),
        }
        for op, reference in operations.items():
            for a in values:
                for b in values:
                    for carry in (0, 1):
                        want, scc = reference(a, b, carry)
                        # Literal first operand, SGPR second; destination aliases
                        # the second source. A select records SCC without changing it.
                        prefix = (mov(31, 255), b, compare(0, 128, 128+int(not carry)),
                                  binary(op, 31, 255, 31), a, binary(10, 4, 129, 128))
                        for dst, result in ((31, want), (4, scc)):
                            self.assertEqual(execute_wave32(words(*prefix, vmove(dst), END)),
                                             (result,)*32, (op, a, b, carry, dst))

    def test_empty_exec_scalar_work_and_saved_mask_scc(self):
        # AND_SAVEEXEC to zero sets SCC=0. Vector move cannot write or
        # alter SCC; scalar addition and select run with no active lanes.
        prefix = (0xBE813C80, binary(10, 2, 129, 130),
                  vmove(193), binary(0, 3, 2, 131),
                  mov(126, 1))
        self.assertEqual(execute_wave32(words(*prefix, vmove(3), END)), (5,)*32)
        # XOR_SAVEEXEC sets SCC according to the new mask, not the saved mask.
        self.assertEqual(execute_wave32(words(0xBE813EC1, binary(10, 2, 129, 130),
                                              mov(126, 1), vmove(2), END)), (2,)*32)
        self.assertEqual(execute_wave32(words(0xBE813E80, binary(10, 2, 129, 130),
                                              vmove(2), END)), (1,)*32)

    def test_masks_as_scalar_operands_vector_operations_preserve_scc(self):
        # VCC full; EXEC alternating. Compare the masks, then run a VOP
        # while masked. SCC must still select the literal when EXEC restores.
        code = words(0x7D8C00C1, mov(126, 255), 0xAAAAAAAA,
                     compare(8, 106, 126), vmove(193), mov(126, 193),
                     binary(10, 31, 255, 128), 0x12345678, vmove(31), END)
        self.assertEqual(execute_wave32(code), (0x12345678,)*32)
        # Scalar bitwise mask operations may read VCC and EXEC but never
        # change them; the vector conditional select sees the old VCC.
        code = words(0x7D8C00C1, mov(126, 255), 0xAAAAAAAA,
                     binary(14, 31, 106, 126), mov(126, 193),
                     0x02000080, END)
        self.assertEqual(execute_wave32(code), tuple(range(32)))

    def test_control_flow_budget_and_bad_operands(self):
        # SCC starts zero, so skip a literal-bearing instruction.
        self.assertEqual(execute_wave32(words(0xBF840002, mov(0, 255), 99,
                                              mov(0, 131), vmove(0), END)), (3,)*32)
        for bad in (words(binary(0, 32, 128, 128), END),
                    words(binary(0, 0, 249, 128), END),
                    words(compare(12, 128, 128), END),
                    words(binary(10, 0, 255, 255), 0, END),
                    words(binary(10, 0, 128, 255)),
                    words(0xBF850001, binary(10, 0, 255, 128), 1, END)):
            with self.assertRaises(WaveProgramError):
                execute_wave32(bad)
        with self.assertRaisesRegex(WaveProgramError, "budget"):
            execute_wave32(words(0xBF84FFFF, END))
        # One move + 84*3 instructions + two moves + END = 256.
        at_limit = (mov(1, 255), 84, binary(0, 1, 1, 193),
                    compare(7, 1, 128), 0xBF85FFFD, mov(0, 129), vmove(0), END)
        self.assertEqual(execute_wave32(words(*at_limit)), (1,)*32)
        with self.assertRaisesRegex(WaveProgramError, "budget"):
            execute_wave32(words(mov(0, 128), *at_limit))


class WaveScalarGuestTests(unittest.TestCase):
    def test_guest_draws_uniform_loop_applied_to_lane_gradient(self):
        shader = [mov(1, 131), mov(2, 128),
                  0x4A000001,             # v_add_nc_u32 v0, s1, v0
                  binary(0, 2, 2, 1),    # sum uniform iterations
                  binary(0, 1, 1, 193),  # --s1
                  compare(7, 1, 128), 0xBF85FFFB,
                  binary(10, 3, 128, 255), 0xFF000000,
                  0x38000003, END]        # v_or_b32 v0, s3, v0
        output = TEXTURE_OFFSET + 128
        commands = [CMD_RUN_WAVE32, TEXTURE_OFFSET, len(shader), output,
                    CMD_SET_TEXTURE, output, 32, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 32, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)), return_from_entry=True, gpu=True)
        write_commands(cpu.memory, shader, TEXTURE_ADDRESS)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        expected = words(*(0xFF000000 | (lane+6) for lane in range(32)))
        self.assertEqual(cpu.memory.read(VRAM_BASE+output, 128), expected)
        self.assertEqual(cpu.gpu.present()[:128], expected)


if __name__ == "__main__":
    unittest.main()
