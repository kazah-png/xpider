"""Public gfx1030 VOP1 bit scans and packed byte conversions."""

import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError


END = 0xBF810000
MASK = 0xFFFFFFFF


def words(*items):
    return struct.pack(f"<{len(items)}I", *items)


def unary(op, dst, selector):
    return 0x7E000000 | (dst << 17) | (op << 9) | selector


def reference(op, value):
    if 17 <= op <= 20:
        byte = value.to_bytes(4, "little")[op - 17]
        return struct.unpack("<I", struct.pack("<f", byte))[0]
    bits = f"{value:032b}"
    if op == 55:
        return int("".join("0" if b == "1" else "1" for b in bits), 2)
    if op == 56:
        return int(bits[::-1], 2)
    if op == 57:
        return bits.find("1") & MASK
    if op == 58:
        return bits[::-1].find("1") & MASK
    return bits.find("1" if bits[0] == "0" else "0") & MASK


OPS = (*range(17, 21), *range(55, 60))


class UnaryWaveTests(unittest.TestCase):
    def test_packed_channels_and_bit_patterns_in_every_lane(self):
        random_values = random.Random(64)
        # Every byte value in each packed component, plus all bit positions
        # and inverse positions, zero, all ones and seeded mixed words.
        inputs = [int.from_bytes(bytes((i, (i + 57) % 256, (255 - i),
                                       (i * 13) % 256)), "little")
                  for i in range(256)]
        inputs += [1 << i for i in range(32)] + [MASK ^ (1 << i) for i in range(32)]
        inputs += [0, MASK, 0x80000000, 0x7FFFFFFF] + [
            random_values.getrandbits(32) for _ in range(124)]
        for op in OPS:
            code = words(0x34020082, 0xDC308000, 0x007D0001,
                         unary(op, 0, 256), END)
            for start in range(0, len(inputs), 32):
                data = inputs[start:start + 32]
                expected = tuple(reference(op, v) for v in data)
                self.assertEqual(execute_wave32(code, global_data=words(*data)),
                                 expected, (op, start))

    def test_mask_and_vcc_preservation(self):
        for op in OPS:
            # VCC starts full; EXEC alternates, including lane 31. The
            # conditional select after restoring EXEC observes the saved VCC.
            code = words(0x7D8C00C1, 0xBEFE03FF, 0xAAAAAAAA,
                         unary(op, 0, 256), 0xBEFE03C1, 0x02000080, END)
            expected = tuple(reference(op, i) if i % 2 else i for i in range(32))
            self.assertEqual(execute_wave32(code), expected, op)
            zero = words(0xBEFE0380, unary(op, 0, 256), 0xBEFE03C1, END)
            self.assertEqual(execute_wave32(zero), tuple(range(32)), op)

    def test_scalar_literals_inline_and_high_destination(self):
        value = 0x80FF0180
        for op in OPS:
            for selector, prefix, source in (
                    (255, (), value),
                    (31, (0xBE9F03FF, value), value),
                    (192, (), 64),
                    (208, (), 0xFFFFFFF0),
                    (242, (), 0x3F800000)):
                suffix = (value,) if selector == 255 else ()
                code = words(*prefix, unary(op, 31, selector), *suffix,
                             unary(1, 0, 287), END)
                self.assertEqual(execute_wave32(code),
                                 (reference(op, source),) * 32, (op, selector))

    def test_invalid_operands_and_literal_boundary(self):
        for op in OPS:
            for word in (unary(op, 32, 256), unary(op, 0, 288),
                         unary(op, 0, 249), unary(op, 0, 250)):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(word, END))
            with self.assertRaisesRegex(WaveProgramError, "literal"):
                execute_wave32(words(unary(op, 0, 255)))
            with self.assertRaisesRegex(WaveProgramError, "instruction boundary"):
                execute_wave32(words(0xBF820001, unary(op, 0, 255), 123, END))


class UnaryWaveGuestTests(unittest.TestCase):
    def test_guest_draws_reversed_lane_indices_and_scaled_packed_channel(self):
        output, data_offset = TEXTURE_OFFSET + 128, TEXTURE_OFFSET + 512
        shader = [
            0x34020082, 0xDC308000, 0x037D0001,
            unary(19, 4, 259),       # v4 = float(unsigned blue byte of v3)
            0x100808F0,              # v4 *= 0.5
            unary(7, 4, 260),        # v4 = unsigned int
            0x34080888,              # v4 <<= 8 (green)
            unary(56, 5, 256),       # reverse lane bits
            0x2C0A0A9B,              # v5 >>= 27
            0x38000B04,              # v0 = v4 | v5
            0x380000FF, 0xFF000000,
            END]
        # Use distinct input channel bytes and an even blue component.
        raw = [0x80112233 & 0xFF00FFFF | ((i * 6) << 16) for i in range(32)]
        commands = [CMD_RUN_WAVE32_BUFFER, TEXTURE_OFFSET, len(shader), output,
                    data_offset, 128, CMD_SET_TEXTURE, output, 32, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 32, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        write_commands(cpu.memory, shader, TEXTURE_ADDRESS)
        cpu.memory.write(VRAM_BASE + data_offset, words(*raw))
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        expected = [0xFF000000 | ((i * 3) << 8) | int(f"{i:05b}"[::-1], 2)
                    for i in range(32)]
        self.assertEqual(cpu.memory.read(VRAM_BASE + output, 128), words(*expected))
        self.assertEqual(cpu.gpu.present()[:128], words(*expected))
