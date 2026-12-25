"""Explicit synthetic sample planes, independently resolved as RGBA bytes."""
import random
import unittest
from fractions import Fraction

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands
from xpider_emu import codegen
from xpider_emu.gpu import (
    CMD_END, CMD_FENCE, CMD_RESOLVE_COLOR_RECT, CommandRing, FRAMEBUFFER_BYTES, GpuDevice,
    VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu

SIZE = FRAMEBUFFER_BYTES
SOURCE = 0x20000
DEST = 0x50000
COMMANDS = VRAM_BASE + 0x80000


def memory():
    mem = Memory()
    mem.map(VRAM_BASE, VRAM_SIZE, "rw")
    return mem


def expected(source, dest, samples, sx, sy, dx, dy, width, height):
    """Reference: pixel/component coordinates and rational half-up rounding."""
    result = bytearray(dest)
    for y in range(height):
        for x in range(width):
            read = ((sy + y) * 64 + sx + x) * 4
            write = ((dy + y) * 64 + dx + x) * 4
            for channel in range(4):
                mean = Fraction(sum(source[s * SIZE + read + channel]
                                    for s in range(samples)), samples)
                result[write + channel] = int(mean + Fraction(1, 2))
    return bytes(result)


class ResolveTests(unittest.TestCase):
    def test_seeded_rectangles_and_complete_surfaces(self):
        rng = random.Random(63118)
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
                sx, dx = (rng.randrange(65 - width) for _ in range(2))
                sy, dy = (rng.randrange(65 - height) for _ in range(2))
                dest = rng.randbytes(SIZE)
                mem.write(VRAM_BASE + DEST, dest)
                self.assertTrue(gpu.resolve_color_rect(
                    SOURCE, samples, sx, sy, dx, dy, width, height))
                self.assertEqual(mem.read(VRAM_BASE + DEST, SIZE),
                                 expected(raw, dest, samples, sx, sy, dx, dy,
                                          width, height))
                self.assertEqual(mem.read(VRAM_BASE + SOURCE, len(raw)), raw)
        self.assertEqual(gpu.present(), display)
        self.assertEqual(gpu.depth, [17] * 4096)
        self.assertEqual(gpu.stencil, bytearray([42]) * 4096)
        self.assertEqual(gpu.target_offset, DEST)
        self.assertEqual(gpu.viewport, (0, 0, 0, 0))
        self.assertEqual(gpu.scissor, (0, 0, 0, 0))
        self.assertEqual(gpu.blend, 1)
        self.assertEqual(gpu._color_bits, 0)

    def test_every_possible_channel_sum_and_half_rounding(self):
        mem = memory()
        gpu = GpuDevice(mem)
        for samples in (2, 4, 8):
            raw = bytearray(samples * SIZE)
            for total in range(samples * 255 + 1):
                # Distribute every possible sum across the sample planes.
                for s in range(samples):
                    raw[s * SIZE + total] = min(255, max(0, total - 255 * s))
            mem.write(VRAM_BASE + SOURCE, raw)
            self.assertTrue(gpu.resolve_color_rect(SOURCE, samples, 0, 0, 0, 0, 64, 64))
            actual = gpu.present()
            for total in range(samples * 255 + 1):
                self.assertEqual(actual[total], int(Fraction(total, samples) + Fraction(1, 2)))
            self.assertEqual(actual[samples * 255 + 1:],
                             bytes(SIZE - samples * 255 - 1))

    def test_overlapping_sample_planes_use_initial_snapshot(self):
        rng = random.Random(63119)
        for source, dest in ((0, 0), (0, SIZE),
                             (SOURCE, SOURCE + 4), (SOURCE, SOURCE + 2 * SIZE - 4)):
            mem = memory()
            gpu = GpuDevice(mem)
            raw = rng.randbytes(4 * SIZE)
            mem.write(VRAM_BASE + source, raw)
            self.assertTrue(gpu.set_render_target(dest))
            before = mem.read(VRAM_BASE + dest, SIZE)
            self.assertTrue(gpu.resolve_color_rect(source, 4, 0, 0, 1, 1, 63, 63))
            self.assertEqual(mem.read(VRAM_BASE + dest, SIZE),
                             expected(raw, before, 4, 0, 0, 1, 1, 63, 63))

    def test_invalid_requests_preserve_destination_and_fence(self):
        mem = memory()
        gpu = GpuDevice(mem)
        gpu.clear(0x12345678)
        old = gpu.present()
        valid = [SOURCE, 2, 0, 0, 0, 0, 1, 1]
        bad = ((0, 4), (0, SOURCE + 1), (0, -4), (0, VRAM_SIZE - 2*SIZE + 4),
               (1, 0), (1, 1), (1, 3), (1, 16), (1, 2.0), (1, True),
               (2, -1), (3, 64), (4, 64), (5, 64), (6, 0), (7, 0),
               (6, 65), (7, 65), (6, True))
        for index, value in bad:
            args = valid[:]
            args[index] = value
            self.assertFalse(gpu.resolve_color_rect(*args), args)
            self.assertEqual(gpu.present(), old)
        for length in range(1, 9):
            words = [CMD_RESOLVE_COLOR_RECT, *valid][:length]
            write_commands(mem, words, COMMANDS)
            self.assertEqual(gpu.submit(COMMANDS, length), 0)
            self.assertEqual(gpu.present(), old)
        write_commands(mem, [CMD_RESOLVE_COLOR_RECT, SOURCE, 3, *valid[2:], CMD_FENCE, 99], COMMANDS)
        self.assertEqual(gpu.submit(COMMANDS, 11), 0)
        self.assertEqual(gpu.fence, 0)
        self.assertEqual(gpu.buffers, 0)
        self.assertEqual(gpu.present(), old)

    def test_exact_vram_end_and_whole_span_permissions(self):
        samples = 8
        source = VRAM_SIZE - samples * SIZE
        for size, permissions, dest_permissions in (
                (samples * SIZE - 1, "r", "rw"),
                (samples * SIZE, "w", "rw"),
                (samples * SIZE, "r", "r"),
                (samples * SIZE, "r", "rw")):
            mem = Memory()
            mem.map(VRAM_BASE, SIZE, dest_permissions, b"\x7e" * SIZE)
            mem.map(VRAM_BASE + source, size, permissions, b"\x00" * size)
            gpu = GpuDevice(mem)
            ok = size == samples * SIZE and permissions == "r" and dest_permissions == "rw"
            self.assertEqual(gpu.resolve_color_rect(source, samples, 63, 63, 63, 63, 1, 1), ok)
            self.assertEqual(gpu.present(), b"\x7e" * (SIZE - 4)
                             + (bytes(4) if ok else b"\x7e" * 4))

    def test_split_ring_retries_without_partial_resolve(self):
        mem = memory()
        gpu = GpuDevice(mem)
        gpu.clear(0x11223344)
        mem.write(VRAM_BASE + SOURCE, b"\x00" * SIZE + b"\xff" * SIZE)
        ring = CommandRing(gpu, COMMANDS, 16)
        ring.read_pointer = ring.write_pointer = 13
        words = [CMD_RESOLVE_COLOR_RECT, SOURCE, 2, 0, 0, 63, 63, 1, 1]
        for i, word in enumerate(words):
            write_commands(mem, [word if i != 8 else 2], COMMANDS + (13+i)%16*4)
            ring.write_pointer = (14 + i) % 16
            self.assertEqual(ring.doorbell(), 0)
            self.assertEqual(ring.read_pointer, 13)
            self.assertEqual(gpu.pixel(63, 63), 0x11223344)
        write_commands(mem, [1], COMMANDS + 5*4)
        self.assertEqual(ring.doorbell(), 1)
        self.assertEqual(ring.read_pointer, 6)
        self.assertEqual(gpu.pixel(63, 63), 0x80808080)
        self.assertEqual(gpu.pixel(62, 63), 0x11223344)

    def test_guest_drawn_planes_resolve_and_fence_all_backend_selections(self):
        from xpider_emu.gpu import CMD_CLEAR, CMD_SET_RENDER_TARGET, CMD_FILL_RECT
        commands = []
        colors = (0x00000001, 0xFF0102FF)
        for i, color in enumerate(colors):
            commands.extend((CMD_SET_RENDER_TARGET, SOURCE + i*SIZE,
                             CMD_CLEAR, 0,
                             CMD_FILL_RECT, 4, 5, 2, 2, color))
        commands.extend((CMD_SET_RENDER_TARGET, 0, CMD_CLEAR, 0x11223344,
                         CMD_RESOLVE_COLOR_RECT, SOURCE, len(colors), 4, 5, 20, 21, 2, 2,
                         CMD_FENCE, 631, CMD_END))
        image = parse_pe(make_gpu_pe(commands))
        pixel = bytes(int(Fraction(sum((c >> shift) & 255 for c in colors), len(colors))
                          + Fraction(1, 2)) for shift in (0, 8, 16, 24))
        for backend in ("interpreter", "jit", "native", "block"):
            if backend == "native" and load_library() is None:
                continue
            if backend == "block" and not codegen.available():
                continue
            cpu = create_pe_cpu(image, return_from_entry=True, gpu=True, backend=backend)
            try:
                cpu.run(max_steps=100)
                self.assertEqual(cpu.regs["rax"], 1)
                self.assertEqual(cpu.gpu.fence, 631)
                for y in (21, 22):
                    for x in (20, 21):
                        self.assertEqual(cpu.gpu.pixel(x, y), int.from_bytes(pixel, "little"))
                self.assertEqual(cpu.gpu.pixel(19, 21), 0x11223344)
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()


if __name__ == "__main__":
    unittest.main()
