"""Independent subpixel coverage oracles for explicit colour sample planes."""
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands
from tests.test_gpu_resolve import SIZE, SOURCE, DEST, COMMANDS, memory
from xpider_emu import codegen
from xpider_emu.gpu import (
    CMD_END, CMD_FENCE, CMD_DRAW_MULTISAMPLE_TRIANGLE, CMD_RESOLVE_COLOR_RECT, CommandRing, GpuDevice,
    VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu

# Positions are in eighths of a pixel, in sample-plane order.
POSITIONS = {
    2: ((2, 2), (6, 6)),
    4: ((2, 2), (6, 2), (2, 6), (6, 6)),
    8: tuple((x, y) for y in (2, 6) for x in (1, 3, 5, 7)),
}


def words(vertices):
    return [v & 0xFFFFFFFF for pair in vertices for v in pair]


def determinant(a, b, c):
    # Three-row determinant with homogeneous final coordinate 1.
    return a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1])


def coverage(vertices, sample, x, y, cull):
    """Barycentric half-plane membership without reordering input vertices."""
    a, b, c = [(8*px, 8*py) for px, py in vertices]
    den = determinant(a, b, c)
    if den == 0 or (cull == 1 and den < 0) or (cull == 2 and den > 0):
        return False
    p = (8*x + sample[0], 8*y + sample[1])
    numerators = (determinant(p, b, c), determinant(a, p, c), determinant(a, b, p))
    for n, (start, end) in zip(numerators, ((b, c), (c, a), (a, b))):
        if n * den < 0:
            return False
        if n == 0:
            if den < 0:
                start, end = end, start
            if not (end[1] < start[1] or (end[1] == start[1] and end[0] > start[0])):
                return False
    return True


class MultisampleTests(unittest.TestCase):
    def test_seeded_planes_against_barycentric_oracle(self):
        rng = random.Random(64124)
        mem = memory()
        gpu = GpuDevice(mem)
        self.assertTrue(gpu.set_render_target(DEST))
        gpu.clear(0x44332211)
        gpu.clear_depth(137)
        gpu.clear_stencil(42)
        gpu.set_blend(1)
        gpu.set_alpha_state(0, 255)
        display = gpu.present()
        for samples, positions in POSITIONS.items():
            for case in range(48):
                vertices = tuple((rng.randrange(-5, 21), rng.randrange(-5, 21))
                                 for _ in range(3))
                if case % 7 == 0:
                    vertices = ((0, 0), (12, 0), (0, 12))
                    if case % 2:
                        vertices = vertices[::-1]
                if case % 11 == 0:
                    vertices = ((1, 1), (2, 2), (3, 3))
                cull = case % 3
                mask = case % 16
                viewport = (case % 4, case % 5, 19, 18)
                scissor = (case % 6, case % 7, 16, 15)
                gpu.set_viewport(*viewport)
                gpu.set_scissor(*scissor)
                gpu.set_cull(cull)
                gpu.set_color_mask(mask)
                old = rng.randbytes(samples * SIZE)
                result = bytearray(old)
                color = rng.randrange(1 << 32)
                color_bytes = color.to_bytes(4, "little")
                mem.write(VRAM_BASE + SOURCE, old)
                for i, pos in enumerate(positions):
                    for y in range(24):
                        for x in range(24):
                            inside = all(vx <= x < vx+w and vy <= y < vy+h
                                         for vx, vy, w, h in (viewport, scissor))
                            if inside and coverage(vertices, pos, x, y, cull):
                                offset = i*SIZE + (y*64+x)*4
                                for channel in range(4):
                                    if mask & (1 << channel):
                                        result[offset+channel] = color_bytes[channel]
                self.assertTrue(gpu.draw_multisample_triangle(
                    SOURCE, samples, *words(vertices), color))
                self.assertEqual(mem.read(VRAM_BASE + SOURCE, len(old)), result,
                                 (samples, case, vertices, cull, mask))
                self.assertEqual(gpu.target_offset, DEST)
        self.assertEqual(gpu.present(), display)
        self.assertEqual(mem.read(VRAM_BASE + DEST, SIZE), b"\x11\x22\x33\x44" * 4096)
        self.assertEqual(gpu.depth, [137] * 4096)
        self.assertEqual(gpu.stencil, bytearray([42]) * 4096)

    def test_adjacent_triangles_cover_each_sample_once_and_resolve(self):
        first = ((0, 0), (1, 0), (0, 1))
        second = ((1, 1), (0, 1), (1, 0))
        for samples, count in ((2, 1), (4, 1), (8, 4)):
            mem = memory()
            gpu = GpuDevice(mem)
            self.assertTrue(gpu.draw_multisample_triangle(
                SOURCE, samples, *words(first), 0xFFFFFFFF))
            raw = mem.read(VRAM_BASE + SOURCE, samples*SIZE)
            self.assertEqual(sum(raw[i*SIZE] == 255 for i in range(samples)), count)
            self.assertTrue(gpu.resolve_color_rect(SOURCE, samples, 0, 0, 0, 0, 1, 1))
            mean = (255*count + samples//2)//samples
            self.assertEqual(gpu.pixel(0, 0), mean * 0x01010101)
            draws = ((first, 0x11223344), (second, 0x88776655))
            for order in (draws, draws[::-1]):
                mem.write(VRAM_BASE + SOURCE, bytes(samples*SIZE))
                for vertices, color in order:
                    self.assertTrue(gpu.draw_multisample_triangle(
                        SOURCE, samples, *words(vertices), color))
                pixels = [mem.read(VRAM_BASE + SOURCE + i*SIZE, 4)
                          for i in range(samples)]
                self.assertEqual(pixels.count(b"\x44\x33\x22\x11"), count)
                self.assertEqual(pixels.count(b"\x55\x66\x77\x88"), samples-count)
                final = mem.read(VRAM_BASE + SOURCE, samples*SIZE)
                if order == draws:
                    prior = final
                else:
                    self.assertEqual(final, prior)
            # Original centre-sampled triangle still uses its old edge rule.
            gpu.clear(0)
            gpu.draw_triangle(*words(first), 0xFFFFFFFF)
            self.assertEqual(gpu.pixel(0, 0), 0)

    def test_whole_span_validation_and_signed_dword_coordinates(self):
        source = VRAM_SIZE - 8*SIZE
        for size, permissions in ((8*SIZE-1, "rw"), (8*SIZE, "r"),
                                  (8*SIZE, "w"), (8*SIZE, "rw")):
            mem = Memory()
            mem.map(VRAM_BASE, SIZE, "rw")
            mem.map(VRAM_BASE+source, size, permissions, b"\x17"*size)
            gpu = GpuDevice(mem)
            vertices = ((-0x80000000, -0x80000000),
                        (0x7FFFFFFF, -0x80000000), (0, 0x7FFFFFFF))
            ok = size == 8*SIZE and permissions == "rw"
            gpu.set_viewport(63, 63, 1, 1)
            self.assertEqual(gpu.draw_multisample_triangle(
                source, 8, *words(vertices), 0xFF010203), ok)
            if "r" in permissions:
                for i in range(8):
                    at = i*SIZE+SIZE-4
                    if at+4 <= size:
                        self.assertEqual(mem.read(VRAM_BASE+source+at, 4),
                                         b"\x03\x02\x01\xff" if ok else b"\x17"*4)
                    self.assertEqual(mem.read(VRAM_BASE+source+i*SIZE, 4), b"\x17"*4)
            self.assertEqual(gpu.target_offset, 0)
            self.assertEqual(gpu.present(), bytes(SIZE))

    def test_invalid_args_and_zero_mask_do_not_modify_planes(self):
        mem = memory()
        gpu = GpuDevice(mem)
        args = [SOURCE, 2, 0, 0, 64, 0, 0, 64, 0xFFFFFFFF]
        before = b"\x35"*(2*SIZE)
        mem.write(VRAM_BASE+SOURCE, before)
        for index, value in ((0, 4), (0, SOURCE+1), (0, -4),
                             (0, VRAM_SIZE-2*SIZE+4),
                             (1, 0), (1, 1), (1, 3), (1, 16), (1, True),
                             (2, -1), (3, 1<<32), (4, True), (5, 0.5),
                             (8, -1), (8, 1<<32)):
            bad = args[:]
            bad[index] = value
            self.assertFalse(gpu.draw_multisample_triangle(*bad))
            self.assertEqual(mem.read(VRAM_BASE+SOURCE, len(before)), before)
        for length in range(1, 10):
            packet = [CMD_DRAW_MULTISAMPLE_TRIANGLE, *args][:length]
            write_commands(mem, packet, COMMANDS)
            self.assertEqual(gpu.submit(COMMANDS, length), 0)
            self.assertEqual(mem.read(VRAM_BASE+SOURCE, len(before)), before)
        gpu.set_color_mask(0)
        self.assertTrue(gpu.draw_multisample_triangle(*args))
        self.assertEqual(mem.read(VRAM_BASE+SOURCE, len(before)), before)
        self.assertEqual(gpu.target_offset, 0)

    def test_ring_waits_for_complete_packet_checks_span_and_resumes(self):
        mem = memory()
        gpu = GpuDevice(mem)
        ring = CommandRing(gpu, COMMANDS, 16)
        ring.read_pointer = ring.write_pointer = 12
        packet = [CMD_DRAW_MULTISAMPLE_TRIANGLE, SOURCE, 3, 0, 0, 1, 0, 0, 1, 0xFFFFFFFF]
        for i, word in enumerate(packet):
            write_commands(mem, [word], COMMANDS + (12+i)%16*4)
            ring.write_pointer = (13+i)%16
            self.assertEqual(ring.doorbell(), 0)
            self.assertEqual(ring.read_pointer, 12)
            self.assertEqual(mem.read(VRAM_BASE+SOURCE, 4*SIZE), bytes(4*SIZE))
        write_commands(mem, [4], COMMANDS+14*4)
        self.assertEqual(ring.doorbell(), 1)
        self.assertEqual(ring.read_pointer, 6)
        self.assertEqual(mem.read(VRAM_BASE+SOURCE, 4), b"\xff"*4)
        self.assertEqual(mem.read(VRAM_BASE+SOURCE+SIZE, 4), bytes(4))

    def test_guest_draw_resolve_and_fence_on_all_backends(self):
        packet = [CMD_DRAW_MULTISAMPLE_TRIANGLE, SOURCE, 4, 0, 0, 1, 0, 0, 1, 0xFFFFFFFF,
                  CMD_RESOLVE_COLOR_RECT, SOURCE, 4, 0, 0, 7, 8, 1, 1,
                  CMD_FENCE, 64, CMD_END]
        image = parse_pe(make_gpu_pe(packet))
        for backend in ("interpreter", "jit", "native", "block"):
            if backend == "native" and load_library() is None:
                continue
            if backend == "block" and not codegen.available():
                continue
            cpu = create_pe_cpu(image, return_from_entry=True, gpu=True, backend=backend)
            try:
                cpu.run(max_steps=100)
                self.assertEqual(cpu.regs["rax"], 1)
                self.assertEqual(cpu.gpu.fence, 64)
                self.assertEqual(cpu.gpu.pixel(7, 8), 0x40404040)
                self.assertEqual(cpu.gpu.pixel(8, 8), 0)
                self.assertEqual(cpu.gpu.target_offset, 0)
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()


if __name__ == "__main__":
    unittest.main()
