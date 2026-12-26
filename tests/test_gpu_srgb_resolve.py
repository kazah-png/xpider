"""Explicit sRGB resolve: independent UNORM16 transfer and alpha arithmetic."""
from bisect import bisect_right
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_UP, localcontext
from fractions import Fraction
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands
from tests.test_gpu_resolve import SIZE, SOURCE, DEST, COMMANDS, memory
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_CLEAR, CMD_END, CMD_FENCE, CMD_FILL_RECT, CMD_RESOLVE_COLOR_RECT,
    CMD_RESOLVE_COLOR_RECT_SRGB, CMD_SET_RENDER_TARGET, CommandRing, GpuDevice,
    VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu


def reference_tables():
    # Compute independently with decimal transfer curves. Each half-byte
    # midpoint gives the first UNORM16 integer rounding to the next byte.
    with localcontext() as ctx:
        ctx.prec = 70

        def inverse(c):
            return (c / Decimal("12.92") if c <= Decimal("0.04045") else
                    ((c + Decimal(".055")) / Decimal("1.055")) ** Decimal("2.4"))

        linear = tuple(int((65535 * inverse(Decimal(c) / 255))
                           .to_integral_value(rounding=ROUND_HALF_UP))
                       for c in range(256))
        thresholds = tuple(int((65535 * inverse((Decimal(c) + Decimal(".5")) / 255))
                               .to_integral_value(rounding=ROUND_CEILING))
                           for c in range(255))
        return linear, thresholds


LINEAR, THRESHOLDS = reference_tables()


def reference(values, channel):
    if channel != 3:
        values = [LINEAR[v] for v in values]
    mean = int(Fraction(sum(values), len(values)) + Fraction(1, 2))
    return mean if channel == 3 else bisect_right(THRESHOLDS, mean)


def image_reference(source, dest, samples, sx, sy, dx, dy, width, height):
    result = bytearray(dest)
    for y in range(height):
        for x in range(width):
            read = ((sy + y) * 64 + sx + x) * 4
            write = ((dy + y) * 64 + dx + x) * 4
            for channel in range(4):
                result[write + channel] = reference(
                    [source[s * SIZE + read + channel] for s in range(samples)], channel)
    return bytes(result)


def equal_bytes(test, actual, expected):
    test.assertEqual(len(actual), len(expected))
    if actual != expected:
        first = next(i for i, (a, b) in enumerate(zip(actual, expected)) if a != b)
        test.fail(f"byte {first}: {actual[first]} != {expected[first]}")


class SrgbResolveTests(unittest.TestCase):
    def test_all_ordered_two_sample_byte_pairs_and_dark_identity(self):
        mem = memory()
        gpu = GpuDevice(mem)
        # 65,536 ordered pairs, assembled independently in pixel order.
        # Green/blue permutations and alpha exercise channel separation.
        for batch in range(16):
            raw = bytearray(2 * SIZE)
            for i in range(4096):
                a, b = divmod(batch * 4096 + i, 256)
                raw[4*i:4*i+4] = bytes((a, 255-a, b, a))
                raw[SIZE+4*i:SIZE+4*i+4] = bytes((b, 255-b, a, b))
            mem.write(VRAM_BASE + SOURCE, raw)
            self.assertTrue(gpu.resolve_color_rect_srgb(SOURCE, 2, 0, 0, 0, 0, 64, 64))
            equal_bytes(self, gpu.present(), image_reference(raw, bytes(SIZE), 2, 0, 0, 0, 0, 64, 64))
        tile = bytes(c for c in range(256) for _ in range(4)) * 16
        for samples in (2, 4, 8):
            mem.write(VRAM_BASE + SOURCE, tile * samples)
            self.assertTrue(gpu.resolve_color_rect_srgb(SOURCE, samples, 0, 0, 0, 0, 64, 64))
            equal_bytes(self, gpu.present(), tile)

    def test_all_linear_word_encodings_against_decimal_thresholds(self):
        from xpider_emu.gpu import _SRGB_LINEAR_WORDS, _linear_srgb_byte
        self.assertEqual(_SRGB_LINEAR_WORDS, LINEAR)
        for word in range(65536):
            self.assertEqual(_linear_srgb_byte(word, 65535), bisect_right(THRESHOLDS, word), word)

    def test_seeded_rectangles_and_draw_state_independence(self):
        rng = random.Random(0x8074)
        mem = memory()
        gpu = GpuDevice(mem)
        self.assertTrue(gpu.set_render_target(DEST))
        gpu.clear_depth(17)
        gpu.clear_stencil(42)
        gpu.set_color_mask(0)
        gpu.set_viewport(0, 0, 0, 0)
        gpu.set_scissor(0, 0, 0, 0)
        gpu.set_blend(1)
        gpu.set_alpha_state(0, 255)
        display = gpu.present()
        for samples in (2, 4, 8):
            raw = rng.randbytes(samples * SIZE)
            mem.write(VRAM_BASE + SOURCE, raw)
            for i in range(17):
                width, height = (64, 64) if i == 0 else (
                    rng.randrange(1, 33), rng.randrange(1, 33))
                sx, dx = (rng.randrange(65-width) for _ in range(2))
                sy, dy = (rng.randrange(65-height) for _ in range(2))
                dest = rng.randbytes(SIZE)
                mem.write(VRAM_BASE + DEST, dest)
                self.assertTrue(gpu.set_color_transfer(i % 2))
                self.assertTrue(gpu.resolve_color_rect_srgb(SOURCE, samples, sx, sy, dx, dy, width, height))
                equal_bytes(self, mem.read(VRAM_BASE + DEST, SIZE),
                            image_reference(raw, dest, samples, sx, sy, dx, dy, width, height))
                self.assertEqual(mem.read(VRAM_BASE + SOURCE, samples * SIZE), raw)
        self.assertEqual(gpu.present(), display)
        self.assertEqual(gpu.depth, [17]*4096)
        self.assertEqual(gpu.stencil, bytearray([42])*4096)
        self.assertEqual(gpu.target_offset, DEST)
        self.assertEqual(gpu._color_bits, 0)
        # Logic state and explicit color transfer selection cannot change
        # either resolve; black and white yield 188 vs 128 in RGB.
        self.assertTrue(gpu.set_color_transfer(0))
        self.assertTrue(gpu.set_logic_op(0))
        mem.write(VRAM_BASE + SOURCE, b"\0"*SIZE + b"\xff"*SIZE)
        self.assertTrue(gpu.resolve_color_rect_srgb(SOURCE, 2, 0, 0, 0, 0, 1, 1))
        self.assertEqual(gpu.pixel(0, 0), 0x80BCBCBC)
        self.assertTrue(gpu.resolve_color_rect(SOURCE, 2, 0, 0, 0, 0, 1, 1))
        self.assertEqual(gpu.pixel(0, 0), 0x80808080)

    def test_snapshot_aliases_and_exact_span_permissions(self):
        rng = random.Random(0x8075)
        for source, dest in ((0, 0), (0, SIZE),
                             (SOURCE, SOURCE + 4), (SOURCE, SOURCE + 2 * SIZE - 4)):
            mem = memory()
            gpu = GpuDevice(mem)
            raw = rng.randbytes(4 * SIZE)
            mem.write(VRAM_BASE + source, raw)
            self.assertTrue(gpu.set_render_target(dest))
            before = mem.read(VRAM_BASE + dest, SIZE)
            self.assertTrue(gpu.resolve_color_rect_srgb(source, 4, 0, 0, 1, 1, 63, 63))
            equal_bytes(self, mem.read(VRAM_BASE + dest, SIZE),
                        image_reference(raw, before, 4, 0, 0, 1, 1, 63, 63))
        source = VRAM_SIZE - 8 * SIZE
        for length, src_perms, dst_perms in (
                (8 * SIZE - 1, "r", "rw"), (8 * SIZE, "w", "rw"),
                (8 * SIZE, "r", "r"), (8 * SIZE, "r", "rw")):
            mem = Memory()
            mem.map(VRAM_BASE, SIZE, dst_perms, b"\x7e"*SIZE)
            mem.map(VRAM_BASE + source, length, src_perms, bytes(length))
            gpu = GpuDevice(mem)
            valid = length == 8 * SIZE and src_perms == "r" and dst_perms == "rw"
            self.assertEqual(gpu.resolve_color_rect_srgb(source, 8, 63, 63, 63, 63, 1, 1), valid)
            self.assertEqual(gpu.present(), b"\x7e"*(SIZE-4) + (bytes(4) if valid else b"\x7e"*4))

    def test_invalid_requests_and_wrapped_ring_retry(self):
        mem = memory()
        gpu = GpuDevice(mem)
        gpu.clear(0x11223344)
        before = gpu.present()
        valid = [SOURCE, 2, 0, 0, 63, 63, 1, 1]
        bad = ((0, 4), (0, SOURCE+1), (0, -4), (0, VRAM_SIZE-2*SIZE+4),
               (1, 3), (1, True), (1, 2.0), (2, -1), (3, 64),
               (4, 64), (5, 64), (6, 0), (7, 0), (6, True))
        for index, value in bad:
            args = valid[:]
            args[index] = value
            self.assertFalse(gpu.resolve_color_rect_srgb(*args))
            self.assertEqual(gpu.present(), before)
        words = [CMD_RESOLVE_COLOR_RECT_SRGB, *valid]
        for length in range(1, len(words)):
            write_commands(mem, words[:length], COMMANDS)
            self.assertEqual(gpu.submit(COMMANDS, length), 0)
            self.assertEqual(gpu.present(), before)
        mem.write(VRAM_BASE + SOURCE, b"\0"*SIZE+b"\xff"*SIZE)
        ring = CommandRing(gpu, COMMANDS, 16)
        ring.read_pointer = ring.write_pointer = 13
        for i, word in enumerate(words):
            write_commands(mem, [word if i != 8 else 2], COMMANDS + (13+i)%16*4)
            ring.write_pointer = (14+i)%16
            self.assertEqual(ring.doorbell(), 0)
            self.assertEqual(ring.read_pointer, 13)
            self.assertEqual(gpu.present(), before)
        write_commands(mem, [1], COMMANDS + 5*4)
        self.assertEqual(ring.doorbell(), 1)
        self.assertEqual(ring.read_pointer, 6)
        self.assertEqual(gpu.pixel(63, 63), 0x80BCBCBC)
        self.assertEqual(gpu.pixel(62, 63), 0x11223344)

    def test_guest_explicit_transfer_and_byte_resolve_all_backends(self):
        commands = []
        colors = (0x00000000, 0xFFFFFFFF)
        for i, color in enumerate(colors):
            commands.extend((CMD_SET_RENDER_TARGET, SOURCE+i*SIZE,
                             CMD_CLEAR, 0, CMD_FILL_RECT, 4, 5, 2, 2, color))
        commands.extend((CMD_SET_RENDER_TARGET, 0, CMD_CLEAR, 0x11223344,
                         CMD_RESOLVE_COLOR_RECT_SRGB, SOURCE, 2, 4, 5, 20, 21, 2, 2,
                         CMD_RESOLVE_COLOR_RECT, SOURCE, 2, 4, 5, 22, 21, 2, 2,
                         CMD_FENCE, 80, CMD_END))
        image = parse_pe(make_gpu_pe(commands))
        for backend in backends():
            cpu = create_pe_cpu(image, return_from_entry=True, gpu=True, backend=backend)
            try:
                cpu.run(max_steps=100)
                self.assertEqual(cpu.regs["rax"], 1)
                self.assertEqual(cpu.gpu.fence, 80)
                for y in (21,22):
                    for x in (20,21,22,23):
                        self.assertEqual(cpu.gpu.pixel(x,y), 0x80BCBCBC if x < 22 else 0x80808080)
                self.assertEqual(cpu.gpu.pixel(19,21), 0x11223344)
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()


if __name__ == "__main__":
    unittest.main()
