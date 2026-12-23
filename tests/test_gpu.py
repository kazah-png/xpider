import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from pe_loader import parse_pe
from tests.test_cli import run_cli
from tests.test_pe_loader import make_pe
from xpider_emu.gpu import (CMD_CLEAR, CMD_CLEAR_DEPTH, CMD_CLEAR_STENCIL,
                            CMD_DRAW_INDEXED, CMD_COPY_COLOR_RECT, CMD_READ_DEPTH_STENCIL,
                            CMD_GENERATE_TEXTURE_MIPS, CMD_SET_TEXTURE_LOD,
                            CMD_DRAW_TEXTURED_QUAD, CMD_DRAW_TEXTURED_TRIANGLES,
                            CMD_DRAW_TRIANGLE,
                            CMD_DRAW_TRIANGLE_Z, CMD_DRAW_SHADED_TRIANGLE, CMD_END,
                            CMD_FENCE, CMD_RUN_SCALAR, CMD_RUN_WAVE32, CMD_RUN_WAVE32_BUFFER,
                            CMD_RUN_WAVE32_MUTABLE,
                            CMD_SET_BLEND,
                            CMD_SET_COLOR_MASK, CMD_SET_CULL,
                            CMD_SET_FILTER,
                            CMD_SET_DEPTH_STATE, CMD_SET_DEPTH_STENCIL_ATTACHMENT,
                            CMD_SET_RENDER_TARGET, CMD_SET_SCISSOR,
                            CMD_SET_STENCIL_STATE, CMD_SET_TEXTURE,
                            CMD_SET_TEXTURE_PITCH, CMD_SET_TEXTURE_MIPS, CMD_SET_TEXTURE_LEVEL,
                            CMD_SET_WRAP, CMD_SET_WRAP_AXES,
                            BLEND_ALPHA, CULL_BACK, CULL_FRONT, DEPTH_MAX,
                            FILTER_BILINEAR, WRAP_REPEAT, WRAP_MIRROR, MAX_DEPTH_STENCIL_ATTACHMENTS,
                            DEPTH_STENCIL_READBACK_BYTES,
                            CMD_FILL_RECT, CMD_NOP, CMD_SET_VIEWPORT,
                            FRAMEBUFFER_HEIGHT, FRAMEBUFFER_WIDTH, VRAM_BASE, VRAM_SIZE,
                            GpuDevice, gpu_services, ring_services)
from xpider_emu.image import decode_png
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu


BUFFER = VRAM_BASE + 0x100
ROOT = Path(__file__).resolve().parents[1]


def make_memory():
    memory = Memory()
    memory.map(VRAM_BASE, 0x8000, "rw")
    return memory


TEXTURE_OFFSET = 0x6000
TEXTURE_ADDRESS = VRAM_BASE + TEXTURE_OFFSET
VERTEX_OFFSET = 0x4000
INDEX_OFFSET = 0x5000


def write_texels(memory, address, width, height, texels):
    assert len(texels) == width * height
    memory.write(address, b"".join(struct.pack("<I", value & 0xFFFFFFFF)
                                   for value in texels))


def put_vertices(memory, offset, vertices):
    memory.write(VRAM_BASE + offset, b"".join(
        struct.pack("<iiIiII", *vertex) for vertex in vertices))


def put_indices(memory, offset, indices):
    memory.write(VRAM_BASE + offset, b"".join(
        struct.pack("<I", index) for index in indices))


def perspective_texel(x, y, vertices, size):
    """Reference perspective-correct texel index for a pixel centre."""
    from fractions import Fraction
    (ax, ay, _az, au, _av, aw) = vertices[0]
    (bx, by, _bz, bu, _bv, bw) = vertices[1]
    (cx, cy, _cz, cu, _cv, cw) = vertices[2]
    px = Fraction(2 * x + 1, 2) - ax
    py = Fraction(2 * y + 1, 2) - ay
    bx_step, by_step = bx - ax, by - ay
    cx_step, cy_step = cx - ax, cy - ay
    area = bx_step * cy_step - by_step * cx_step
    lam_b = (px * cy_step - py * cx_step) / area
    lam_c = (bx_step * py - by_step * px) / area
    lam_a = 1 - lam_b - lam_c
    wa, wb, wc = (Fraction(aw, 256), Fraction(bw, 256), Fraction(cw, 256))
    weighted = (lam_a * Fraction(au, 256) / wa + lam_b * Fraction(bu, 256) / wb
                + lam_c * Fraction(cu, 256) / wc)
    total = lam_a / wa + lam_b / wb + lam_c / wc
    texel = weighted / total
    return int(texel + Fraction(1, 2))


def write_commands(memory, words, address=BUFFER):
    memory.write(address, b"".join(
        struct.pack("<I", word & 0xFFFFFFFF) for word in words))


class GpuDeviceTests(unittest.TestCase):
    def test_clear_and_rectangle_draw_into_video_memory(self):
        memory = make_memory()
        device = GpuDevice(memory)
        device.clear(0x11223344)
        self.assertEqual(device.pixel(0, 0), 0x11223344)
        self.assertEqual(device.pixel(FRAMEBUFFER_WIDTH - 1, 0), 0x11223344)
        device.fill_rect(2, 3, 2, 2, 0xAABBCCDD)
        self.assertEqual(device.pixel(2, 3), 0xAABBCCDD)
        self.assertEqual(device.pixel(3, 4), 0xAABBCCDD)
        self.assertEqual(device.pixel(4, 4), 0x11223344)

    def test_fill_rect_clips_to_the_framebuffer(self):
        memory = make_memory()
        device = GpuDevice(memory)
        device.clear(0)
        device.fill_rect(-2, -2, 4, 4, 0xFFFFFFFF)
        self.assertEqual(device.pixel(0, 0), 0xFFFFFFFF)
        self.assertEqual(device.pixel(1, 1), 0xFFFFFFFF)
        self.assertEqual(device.pixel(2, 2), 0)
        device.fill_rect(FRAMEBUFFER_WIDTH - 1, FRAMEBUFFER_HEIGHT - 1, 5, 5, 1)
        self.assertEqual(device.pixel(FRAMEBUFFER_WIDTH - 1,
                                      FRAMEBUFFER_HEIGHT - 1), 1)

    def test_command_buffer_executes_and_fences(self):
        memory = make_memory()
        device = GpuDevice(memory)
        write_commands(memory, [CMD_NOP, CMD_CLEAR, 0x01020304,
                                CMD_FILL_RECT, 0, 0, 1, 1, 0x0A0B0C0D,
                                CMD_FENCE, 7, CMD_END])
        self.assertEqual(device.submit(BUFFER, 11), 1)
        self.assertEqual(device.fence, 7)
        self.assertEqual(device.buffers, 1)
        self.assertEqual(device.pixel(0, 0), 0x0A0B0C0D)
        self.assertEqual(device.pixel(1, 0), 0x01020304)

    def test_bad_buffers_are_rejected(self):
        memory = make_memory()
        device = GpuDevice(memory)
        write_commands(memory, [99, 0])
        self.assertEqual(device.submit(BUFFER, 2), 0)       # unknown opcode
        write_commands(memory, [CMD_CLEAR])
        self.assertEqual(device.submit(BUFFER, 1), 0)       # truncated
        self.assertEqual(device.submit(BUFFER, 0), 0)       # empty
        self.assertEqual(device.submit(BUFFER, 100000), 0)  # too long
        self.assertEqual(device.submit(0x1000, 2), 0)       # unmapped
        self.assertEqual(device.buffers, 0)
        self.assertEqual(device.fence, 0)

    def test_successful_submission_can_signal_an_event(self):
        class Events:
            def __init__(self):
                self.signaled = []

            def set(self, handle):
                self.signaled.append(handle)

        memory = make_memory()
        device = GpuDevice(memory)
        events = Events()
        write_commands(memory, [CMD_FENCE, 3, CMD_END])
        self.assertEqual(device.submit(BUFFER, 3, 5, events), 1)
        self.assertEqual(events.signaled, [5])


    def test_viewport_clips_draws(self):
        memory = make_memory()
        device = GpuDevice(memory)
        # CLEAR covers the whole target, as the D3D clear does.
        device.set_viewport(0, 0, 4, 4)
        device.clear(0xFFFFFFFF)
        self.assertEqual(device.pixel(4, 0), 0xFFFFFFFF)
        # Everything else clips to the viewport.
        device.clear(0)
        device.fill_rect(0, 0, FRAMEBUFFER_WIDTH, FRAMEBUFFER_HEIGHT, 0x11223344)
        self.assertEqual(device.pixel(3, 3), 0x11223344)
        self.assertEqual(device.pixel(4, 0), 0)
        device.clear(0)
        device.set_viewport(2, 2, 2, 2)
        device.fill_rect(0, 0, FRAMEBUFFER_WIDTH, FRAMEBUFFER_HEIGHT, 0x11223344)
        self.assertEqual(device.pixel(2, 2), 0x11223344)
        self.assertEqual(device.pixel(3, 3), 0x11223344)
        self.assertEqual(device.pixel(1, 1), 0)
        device.draw_triangle(0, 0, 60, 0, 0, 60, 0xFFFFFFFF)
        self.assertEqual(device.pixel(3, 3), 0xFFFFFFFF)
        self.assertEqual(device.pixel(5, 5), 0)

    def test_triangle_rasterisation_covers_interior_pixels(self):
        memory = make_memory()
        device = GpuDevice(memory)
        device.clear(0)
        device.draw_triangle(0, 0, 8, 0, 0, 8, 0xFFFFFFFF)
        self.assertEqual(device.pixel(0, 0), 0xFFFFFFFF)
        self.assertEqual(device.pixel(1, 1), 0xFFFFFFFF)
        self.assertEqual(device.pixel(0, 6), 0xFFFFFFFF)
        self.assertEqual(device.pixel(4, 4), 0)          # hypotenuse is x + y = 8
        self.assertEqual(device.pixel(7, 7), 0)
        covered = sum(1 for y in range(FRAMEBUFFER_HEIGHT)
                      for x in range(FRAMEBUFFER_WIDTH)
                      if device.pixel(x, y) == 0xFFFFFFFF)
        self.assertEqual(covered, 28)                   # shared diagonal excluded
        # Winding order does not matter and degenerate triangles draw nothing.
        device.clear(0)
        device.draw_triangle(0, 8, 8, 0, 0, 0, 1)
        self.assertEqual(device.pixel(1, 1), 1)
        self.assertEqual(device.pixel(4, 4), 0)
        device.clear(0)
        device.draw_triangle(1, 1, 2, 2, 3, 3, 1)
        self.assertEqual(sum(1 for y in range(FRAMEBUFFER_HEIGHT)
                             for x in range(FRAMEBUFFER_WIDTH)
                             if device.pixel(x, y)), 0)

    def test_shared_triangle_edge_has_one_owner_in_either_draw_order(self):
        for reversed_winding in (False, True):
            first = (0, 0, 4, 0, 0, 4)
            second = (4, 0, 4, 4, 0, 4)
            if reversed_winding:
                first = first[:2] + first[4:] + first[2:4]
                second = second[:2] + second[4:] + second[2:4]
            a = [CMD_DRAW_TRIANGLE, *first, 0xFF112233]
            b = [CMD_DRAW_TRIANGLE, *second, 0xFFCCDDEE]
            for pair in ((a, b), (b, a)):
                with self.subTest(winding=reversed_winding, first=pair[0]):
                    memory = make_memory()
                    device = GpuDevice(memory)
                    words = [CMD_CLEAR, 0, *pair[0], *pair[1], CMD_END]
                    write_commands(memory, words)
                    self.assertEqual(device.submit(BUFFER, len(words)), 1)
                    for y in range(5):
                        for x in range(5):
                            expected = 0
                            if x < 4 and y < 4:
                                expected = a[-1] if x + y < 3 else b[-1]
                            self.assertEqual(device.pixel(x, y), expected,
                                             (x, y))

    def test_state_commands_run_from_a_buffer(self):
        memory = make_memory()
        device = GpuDevice(memory)
        write_commands(memory, [CMD_SET_VIEWPORT, 0, 0, 2, 2,
                                CMD_DRAW_TRIANGLE, 0, 0, 4, 0, 0, 4, 3,
                                CMD_END])
        self.assertEqual(device.submit(BUFFER, 13), 1)
        self.assertEqual(device.viewport, (0, 0, 2, 2))
        self.assertEqual(device.pixel(0, 0), 3)
        self.assertEqual(device.pixel(2, 2), 0)


    def write_quad(self, memory, vertices_offset, indices_offset):
        memory.write(VRAM_BASE + vertices_offset, b"".join(
            struct.pack("<ii", *point)
            for point in ((0, 0), (8, 0), (8, 8), (0, 8))))
        memory.write(VRAM_BASE + indices_offset, b"".join(
            struct.pack("<I", index) for index in (0, 1, 2, 0, 2, 3)))

    def test_indexed_draw_renders_a_quad(self):
        memory = make_memory()
        device = GpuDevice(memory)
        vertices = 0x5000   # past the 16 KiB framebuffer
        indices = 0x6000
        self.write_quad(memory, vertices, indices)
        device.clear(0)
        self.assertTrue(device.draw_indexed(vertices, indices, 6, 0xFFFFFFFF))
        covered = sum(1 for y in range(FRAMEBUFFER_HEIGHT)
                      for x in range(FRAMEBUFFER_WIDTH)
                      if device.pixel(x, y) == 0xFFFFFFFF)
        self.assertEqual(covered, 64)
        self.assertEqual(device.pixel(4, 4), 0xFFFFFFFF)
        self.assertEqual(device.pixel(8, 8), 0)

    def test_invalid_indexed_batches_are_rejected(self):
        memory = make_memory()
        device = GpuDevice(memory)
        vertices = 0x5000   # past the 16 KiB framebuffer
        indices = 0x6000
        self.write_quad(memory, vertices, indices)
        self.assertFalse(device.draw_indexed(vertices, indices, 7, 1))
        memory.write(VRAM_BASE + indices, struct.pack("<I", 9999))
        self.assertFalse(device.draw_indexed(vertices, indices, 3, 1))
        self.assertFalse(device.draw_indexed(0x40000, indices, 3, 1))
        self.assertFalse(device.draw_indexed(vertices, 0x40000, 3, 1))

    def test_indexed_draw_command(self):
        memory = make_memory()
        device = GpuDevice(memory)
        vertices = 0x5000   # past the 16 KiB framebuffer
        indices = 0x6000
        self.write_quad(memory, vertices, indices)
        device.clear(0)
        write_commands(memory, [CMD_DRAW_INDEXED, vertices, indices, 6,
                                0x0F0F0F0F, CMD_END])
        self.assertEqual(device.submit(BUFFER, 6), 1)
        self.assertEqual(device.pixel(0, 0), 0x0F0F0F0F)
        self.assertEqual(device.pixel(7, 7), 0x0F0F0F0F)
        self.assertEqual(device.pixel(8, 8), 0)
        write_commands(memory, [CMD_DRAW_INDEXED, vertices, indices, 7, 1, CMD_END])
        self.assertEqual(device.submit(BUFFER, 6), 0)


    def test_textured_quad_samples_nearest_texels(self):
        memory = make_memory()
        device = GpuDevice(memory)
        texture = 0x7000
        colors = (0xFF0000FF, 0xFF00FF00, 0xFFFF0000, 0xFFFFFFFF)
        memory.write(VRAM_BASE + texture, b"".join(
            struct.pack("<I", color) for color in colors))
        self.assertTrue(device.set_texture(texture, 2, 2))
        device.clear(0)
        self.assertTrue(device.draw_textured_quad(0, 0, 4, 4))
        self.assertEqual(device.pixel(0, 0), colors[0])
        self.assertEqual(device.pixel(3, 0), colors[1])
        self.assertEqual(device.pixel(0, 3), colors[2])
        self.assertEqual(device.pixel(3, 3), colors[3])
        self.assertEqual(device.pixel(4, 0), 0)

    def test_transparent_texels_leave_the_destination(self):
        memory = make_memory()
        device = GpuDevice(memory)
        texture = 0x7000
        memory.write(VRAM_BASE + texture, struct.pack("<II", 0x00000000, 0xFF112233))
        self.assertTrue(device.set_texture(texture, 2, 1))
        device.clear(0xFFFFFFFF)
        self.assertTrue(device.draw_textured_quad(0, 0, 2, 1))
        self.assertEqual(device.pixel(0, 0), 0xFFFFFFFF)   # transparent texel
        self.assertEqual(device.pixel(1, 0), 0xFF112233)

    def test_invalid_textures_are_rejected(self):
        memory = make_memory()
        device = GpuDevice(memory)
        self.assertFalse(device.set_texture(0, 0, 1))
        self.assertFalse(device.set_texture(0, 1, 257))
        self.assertFalse(device.set_texture(VRAM_BASE + 0x7000, 4, 4))
        self.assertFalse(device.draw_textured_quad(0, 0, 4, 4))   # nothing bound
        write_commands(memory, [CMD_SET_TEXTURE, TEXTURE_OFFSET, 1, 1,
                                CMD_DRAW_TEXTURED_QUAD, 0, 0, 1, 1, CMD_END])
        self.assertEqual(device.submit(BUFFER, 10), 1)
        write_commands(memory, [CMD_SET_TEXTURE, 0xFFFFF, 2, 2, CMD_END])
        self.assertEqual(device.submit(BUFFER, 5), 0)

    def test_bilinear_filter_blends_adjacent_texels(self):
        memory = make_memory()
        device = GpuDevice(memory)
        texture = 0x7000
        memory.write(VRAM_BASE + texture,
                     struct.pack("<II", 0xFF0000FF, 0xFFFF0000))
        self.assertTrue(device.set_texture(texture, 2, 1))
        self.assertTrue(device.set_filter(FILTER_BILINEAR))
        device.clear(0)
        self.assertTrue(device.draw_textured_quad(0, 0, 4, 1))
        self.assertEqual(device.pixel(0, 0), 0xFF0000FF)     # red
        self.assertEqual(device.pixel(1, 0), 0xFF3F00BF)     # 75% red, 25% blue
        self.assertEqual(device.pixel(2, 0), 0xFFBF003F)     # 25% red, 75% blue
        self.assertEqual(device.pixel(3, 0), 0xFFFF0000)     # blue

    def test_alpha_blending_mixes_with_the_destination(self):
        memory = make_memory()
        device = GpuDevice(memory)
        texture = 0x7000
        memory.write(VRAM_BASE + texture, struct.pack("<I", 0x800000FF))
        self.assertTrue(device.set_texture(texture, 1, 1))
        device.clear(0xFFFF0000)                              # opaque blue
        self.assertTrue(device.set_blend(BLEND_ALPHA))
        device.draw_textured_quad(0, 0, 1, 1)
        self.assertEqual(device.pixel(0, 0), 0xFF7F0080)
        # Copy mode writes the texel unchanged, alpha included.
        self.assertTrue(device.set_blend(0))
        device.clear(0)
        device.draw_textured_quad(0, 0, 1, 1)
        self.assertEqual(device.pixel(0, 0), 0x800000FF)
        self.assertFalse(device.set_blend(7))
        self.assertFalse(device.set_filter(7))

    def test_blend_and_filter_commands(self):
        memory = make_memory()
        device = GpuDevice(memory)
        write_commands(memory, [CMD_SET_BLEND, BLEND_ALPHA,
                                CMD_SET_FILTER, FILTER_BILINEAR, CMD_END])
        self.assertEqual(device.submit(BUFFER, 5), 1)
        self.assertEqual(device.blend, BLEND_ALPHA)
        self.assertEqual(device.filter, FILTER_BILINEAR)
        write_commands(memory, [CMD_SET_BLEND, 5, CMD_END])
        self.assertEqual(device.submit(BUFFER, 3), 0)

    def test_queues_have_independent_fences(self):
        memory = make_memory()
        device = GpuDevice(memory)
        self.assertEqual(device.queue_fence(0), 0)
        first = device.create_queue()
        second = device.create_queue()
        self.assertEqual((first, second), (1, 2))
        self.assertEqual(device.create_queue(), 3)
        self.assertEqual(device.create_queue(), 0)          # limit reached
        write_commands(memory, [CMD_CLEAR, 0x11111111, CMD_FENCE, 5, CMD_END])
        self.assertEqual(device.submit(BUFFER, 5), 1)
        write_commands(memory, [CMD_CLEAR, 0x22222222, CMD_FENCE, 9, CMD_END])
        self.assertEqual(device.submit(BUFFER, 5, queue=first), 1)
        self.assertEqual(device.queue_fence(0), 5)
        self.assertEqual(device.queue_fence(first), 9)
        self.assertEqual(device.queue_fence(second), 0)
        self.assertEqual(device.fence, 9)
        self.assertEqual(device.pixel(0, 0), 0x22222222)
        self.assertIsNone(device.queue_fence(9))
        self.assertEqual(device.submit(BUFFER, 5, queue=9), 0)

    def test_queue_services(self):
        memory = make_memory()
        device = GpuDevice(memory)
        services = gpu_services(device)
        queue = services[("gpu.dll", "CreateQueue")]()
        self.assertEqual(queue, 1)
        write_commands(memory, [CMD_FENCE, 4, CMD_END])
        submit = services[("gpu.dll", "SubmitCommandsToQueue")]
        self.assertEqual(submit(queue, BUFFER, 3, 0), 1)
        self.assertEqual(services[("gpu.dll", "GetQueueFence")](queue), 4)
        self.assertEqual(services[("gpu.dll", "GetQueueFence")](7), 0xFFFFFFFF)

    def test_shaded_triangle_interpolates_vertex_colours(self):
        memory = make_memory()
        device = GpuDevice(memory)
        device.clear(0)
        # Same colour on every vertex reproduces that colour exactly.
        device.draw_shaded_triangle(0, 0, 0xFF336699,
                                    8, 0, 0xFF336699,
                                    0, 8, 0xFF336699)
        self.assertEqual(device.pixel(0, 0), 0xFF336699)
        self.assertEqual(device.pixel(4, 1), 0xFF336699)
        # Red at the origin, green along x, blue along y.
        device.clear(0)
        device.draw_shaded_triangle(0, 0, 0xFF0000FF,
                                    8, 0, 0xFF00FF00,
                                    0, 8, 0xFFFF0000)
        origin = device.pixel(0, 0)
        right = device.pixel(6, 0)
        bottom = device.pixel(0, 6)
        self.assertGreater(origin & 0xFF, 0x80)              # red channel
        self.assertGreater((right >> 8) & 0xFF, 0x80)        # green channel
        self.assertGreater((bottom >> 16) & 0xFF, 0x80)         # blue channel
        centroid = device.pixel(2, 2)
        for shift in (0, 8, 16):
            self.assertGreater((centroid >> shift) & 0xFF, 0x20)
        self.assertEqual(device.pixel(7, 7), 0)
        # Degenerate triangles draw nothing.
        device.clear(0)
        device.draw_shaded_triangle(1, 1, 1, 2, 2, 1, 3, 3, 1)
        self.assertEqual(device.pixel(1, 1), 0)

    def test_shaded_triangle_is_winding_independent(self):
        memory = make_memory()
        device = GpuDevice(memory)
        device.clear(0)
        device.draw_shaded_triangle(0, 0, 0xFF0000FF,
                                    8, 0, 0xFF00FF00,
                                    0, 8, 0xFFFF0000)
        counter = [(x, y, device.pixel(x, y))
                   for y in range(FRAMEBUFFER_HEIGHT)
                   for x in range(FRAMEBUFFER_WIDTH)]
        device.clear(0)
        device.draw_shaded_triangle(0, 8, 0xFFFF0000,
                                    8, 0, 0xFF00FF00,
                                    0, 0, 0xFF0000FF)
        reversed_pixels = [(x, y, device.pixel(x, y))
                           for y in range(FRAMEBUFFER_HEIGHT)
                           for x in range(FRAMEBUFFER_WIDTH)]
        self.assertEqual(counter, reversed_pixels)

    def test_shaded_triangle_command(self):
        memory = make_memory()
        device = GpuDevice(memory)
        device.clear(0)
        write_commands(memory, [CMD_DRAW_SHADED_TRIANGLE,
                                0, 0, 0xFF0000FF,
                                8, 0, 0xFF00FF00,
                                0, 8, 0xFFFF0000, CMD_END])
        self.assertEqual(device.submit(BUFFER, 11), 1)
        self.assertGreater(device.pixel(0, 0) & 0xFF, 0x80)
        write_commands(memory, [CMD_DRAW_SHADED_TRIANGLE, 0, 0, 1, CMD_END])
        self.assertEqual(device.submit(BUFFER, 5), 0)

    def test_scissor_intersects_the_viewport(self):
        memory = make_memory()
        device = GpuDevice(memory)
        device.clear(0)
        device.set_viewport(0, 0, 8, 8)
        device.set_scissor(2, 2, 4, 4)
        device.fill_rect(0, 0, FRAMEBUFFER_WIDTH, FRAMEBUFFER_HEIGHT, 0x11223344)
        self.assertEqual(device.pixel(2, 2), 0x11223344)
        self.assertEqual(device.pixel(5, 5), 0x11223344)
        self.assertEqual(device.pixel(1, 1), 0)
        self.assertEqual(device.pixel(6, 6), 0)
        # A scissor outside the viewport leaves nothing to draw.
        device.set_scissor(8, 8, 4, 4)
        device.fill_rect(0, 0, FRAMEBUFFER_WIDTH, FRAMEBUFFER_HEIGHT, 0xFFFFFFFF)
        self.assertEqual(device.pixel(0, 0), 0)
        # Triangles honour the same intersection.
        device.set_scissor(0, 0, FRAMEBUFFER_WIDTH, FRAMEBUFFER_HEIGHT)
        device.set_viewport(2, 2, 2, 2)
        device.clear(0)
        device.draw_triangle(0, 0, 60, 0, 0, 60, 0xFFFFFFFF)
        self.assertEqual(device.pixel(3, 3), 0xFFFFFFFF)
        self.assertEqual(device.pixel(5, 5), 0)
        # Wide viewport, small scissor, still the intersection.
        device.set_viewport(0, 0, FRAMEBUFFER_WIDTH, FRAMEBUFFER_HEIGHT)
        device.set_scissor(4, 4, 2, 2)
        device.clear(0)
        device.draw_triangle(0, 0, 60, 0, 0, 60, 0xFFFFFFFF)
        self.assertEqual(device.pixel(4, 4), 0xFFFFFFFF)
        self.assertEqual(device.pixel(5, 5), 0xFFFFFFFF)
        self.assertEqual(device.pixel(6, 4), 0)
        self.assertEqual(device.pixel(3, 3), 0)

    def test_scissor_command(self):
        memory = make_memory()
        device = GpuDevice(memory)
        device.clear(0)
        write_commands(memory, [CMD_SET_SCISSOR, 2, 2, 4, 4,
                                CMD_FILL_RECT, 0, 0,
                                FRAMEBUFFER_WIDTH, FRAMEBUFFER_HEIGHT,
                                0x0A0B0C0D, CMD_END])
        self.assertEqual(device.submit(BUFFER, 12), 1)
        self.assertEqual(device.pixel(2, 2), 0x0A0B0C0D)
        self.assertEqual(device.pixel(1, 3), 0)
        self.assertEqual(device.pixel(6, 4), 0)
        write_commands(memory, [CMD_SET_SCISSOR, 0, 0, 1])
        self.assertEqual(device.submit(BUFFER, 4), 0)

    def test_cull_mode_selection(self):
        memory = make_memory()
        device = GpuDevice(memory)
        self.assertTrue(device.set_cull(CULL_BACK))
        self.assertEqual(device.cull, CULL_BACK)
        self.assertFalse(device.set_cull(7))
        self.assertEqual(device.cull, CULL_BACK)
        write_commands(memory, [CMD_SET_CULL, 9, CMD_END])
        self.assertEqual(device.submit(BUFFER, 3), 0)
        write_commands(memory, [CMD_SET_CULL, CULL_FRONT, CMD_END])
        self.assertEqual(device.submit(BUFFER, 3), 1)
        self.assertEqual(device.cull, CULL_FRONT)

    def test_culling_drops_the_opposite_winding(self):
        memory = make_memory()
        device = GpuDevice(memory)
        # Positive area is front facing in this y-down framebuffer.
        front = (0, 0, 8, 0, 0, 8)
        back = (0, 8, 8, 0, 0, 0)
        device.clear(0)
        device.set_cull(CULL_BACK)
        device.draw_triangle(*front, 0xFFFFFFFF)
        self.assertEqual(device.pixel(1, 1), 0xFFFFFFFF)
        device.clear(0)
        device.draw_triangle(*back, 0xFFFFFFFF)
        self.assertEqual(device.pixel(1, 1), 0)
        device.set_cull(CULL_FRONT)
        device.draw_triangle(*front, 0xFFFFFFFF)
        self.assertEqual(device.pixel(1, 1), 0)
        device.draw_triangle(*back, 0xFFFFFFFF)
        self.assertEqual(device.pixel(1, 1), 0xFFFFFFFF)
        # Gouraud triangles follow the same rule.
        device.clear(0)
        device.set_cull(CULL_BACK)
        device.draw_shaded_triangle(0, 8, 0xFFFFFFFF, 8, 0, 0xFFFFFFFF,
                                    0, 0, 0xFFFFFFFF)
        self.assertEqual(device.pixel(1, 1), 0)

    def test_depth_buffer_keeps_the_nearest_triangle(self):
        memory = make_memory()
        device = GpuDevice(memory)
        device.clear(0)
        device.draw_triangle_z(0, 0, 100, 8, 0, 100, 0, 8, 100, 0xFF0000FF)
        self.assertEqual(device.pixel(1, 1), 0xFF0000FF)
        self.assertEqual(device.depth[1 * FRAMEBUFFER_WIDTH + 1], 100)
        # A farther triangle at z = 200 loses the test.
        device.draw_triangle_z(0, 0, 200, 8, 0, 200, 0, 8, 200, 0xFF00FF00)
        self.assertEqual(device.pixel(1, 1), 0xFF0000FF)
        self.assertEqual(device.depth[1 * FRAMEBUFFER_WIDTH + 1], 100)
        # A nearer one wins.
        device.draw_triangle_z(0, 0, 50, 8, 0, 50, 0, 8, 50, 0xFFFF0000)
        self.assertEqual(device.pixel(1, 1), 0xFFFF0000)
        self.assertEqual(device.depth[1 * FRAMEBUFFER_WIDTH + 1], 50)
        # Outside the triangle the depth stays cleared.
        self.assertEqual(device.depth[40 * FRAMEBUFFER_WIDTH + 40], DEPTH_MAX)
        # Clearing with 0 rejects everything, as an empty depth range does.
        device.clear_depth(0)
        device.draw_triangle_z(0, 0, 1, 8, 0, 1, 0, 8, 1, 0xFF123456)
        self.assertEqual(device.pixel(1, 1), 0xFFFF0000)
        # And clearing back to the far plane lets draws through again.
        device.clear_depth()
        device.draw_triangle_z(0, 0, 1, 8, 0, 1, 0, 8, 1, 0xFF123456)
        self.assertEqual(device.pixel(1, 1), 0xFF123456)
        self.assertEqual(device.depth[1 * FRAMEBUFFER_WIDTH + 1], 1)

    def test_depth_is_winding_independent(self):
        memory = make_memory()
        device = GpuDevice(memory)
        device.clear(0)
        device.draw_triangle_z(0, 0, 10, 8, 0, 255, 0, 8, 500, 0xFFFFFFFF)
        forward = [(x, y, device.pixel(x, y),
                    device.depth[y * FRAMEBUFFER_WIDTH + x])
                   for y in range(FRAMEBUFFER_HEIGHT)
                   for x in range(FRAMEBUFFER_WIDTH)]
        device.clear(0)
        device.clear_depth()
        device.draw_triangle_z(0, 8, 500, 8, 0, 255, 0, 0, 10, 0xFFFFFFFF)
        reversed_pixels = [(x, y, device.pixel(x, y),
                            device.depth[y * FRAMEBUFFER_WIDTH + x])
                           for y in range(FRAMEBUFFER_HEIGHT)
                           for x in range(FRAMEBUFFER_WIDTH)]
        self.assertEqual(forward, reversed_pixels)

    def test_depth_commands(self):
        memory = make_memory()
        device = GpuDevice(memory)
        device.clear(0)
        write_commands(memory, [CMD_CLEAR_DEPTH, DEPTH_MAX,
                                CMD_DRAW_TRIANGLE_Z,
                                0, 0, 100, 8, 0, 100, 0, 8, 100, 0xFF00FF00,
                                CMD_END])
        self.assertEqual(device.submit(BUFFER, 14), 1)
        self.assertEqual(device.pixel(2, 2), 0xFF00FF00)
        self.assertEqual(device.depth[2 * FRAMEBUFFER_WIDTH + 2], 100)
        write_commands(memory, [CMD_DRAW_TRIANGLE_Z, 0, 0, 1, CMD_END])
        self.assertEqual(device.submit(BUFFER, 5), 0)
        write_commands(memory, [CMD_CLEAR_DEPTH])
        self.assertEqual(device.submit(BUFFER, 1), 0)


    def test_depth_state_command_compares_and_writes_independently(self):
        for mode, visible in enumerate((
                (), (9,), (10,), (9, 10), (11,), (9, 11), (10, 11), (9, 10, 11))):
            for depth in (9, 10, 11):
                for write in (0, 1):
                    with self.subTest(mode=mode, depth=depth, write=write):
                        memory = make_memory()
                        device = GpuDevice(memory)
                        words = [CMD_CLEAR_DEPTH, 10,
                                 CMD_SET_DEPTH_STATE, mode, write,
                                 CMD_DRAW_TRIANGLE_Z, 0, 0, depth, 4, 0, depth,
                                 0, 4, depth, 0xFFFFFFFF, CMD_END]
                        write_commands(memory, words)
                        self.assertEqual(device.submit(BUFFER, len(words)), 1)
                        self.assertEqual(device.pixel(0, 0),
                                         0xFFFFFFFF if depth in visible else 0)
                        self.assertEqual(device.depth[0],
                                         depth if depth in visible and write else 10)

    def test_invalid_depth_state_commands_leave_previous_state(self):
        memory = make_memory()
        device = GpuDevice(memory)
        self.assertTrue(device.set_depth_state(7, 0))
        for words in ([CMD_SET_DEPTH_STATE, 8, 1],
                      [CMD_SET_DEPTH_STATE, 0, 2],
                      [CMD_SET_DEPTH_STATE, 0]):
            with self.subTest(words=words):
                write_commands(memory, words)
                self.assertEqual(device.submit(BUFFER, len(words)), 0)
                device.clear_depth(10)
                device.draw_triangle_z(0, 0, 11, 4, 0, 11, 0, 4, 11, 123)
                self.assertEqual(device.pixel(0, 0), 123)
                self.assertEqual(device.depth[0], 10)

    def test_scalar_command_only_writes_a_completed_result(self):
        memory = make_memory()
        device = GpuDevice(memory)
        output = TEXTURE_OFFSET + 16
        write_commands(memory, [0xBE8003A0], TEXTURE_ADDRESS)  # mov s0, 32, no END
        memory.write(VRAM_BASE + output, b"keep")
        words = [CMD_RUN_SCALAR, TEXTURE_OFFSET, 1, output, CMD_END]
        write_commands(memory, words)
        self.assertEqual(device.submit(BUFFER, len(words)), 0)
        self.assertEqual(memory.read(VRAM_BASE + output, 4), b"keep")
        self.assertFalse(device.run_scalar(TEXTURE_OFFSET, 1, TEXTURE_OFFSET))

    def test_scalar_command_can_loop_without_publishing_a_partial_result(self):
        memory = make_memory()
        device = GpuDevice(memory)
        output = TEXTURE_OFFSET + 32
        # Accumulate 3+2+1; the branch jumps back from word 4 to word 1.
        words = [0xBE810383, 0x80000100, 0x8001C101,
                 0xBF078001, 0xBF85FFFC, 0xBF810000]
        write_commands(memory, words, TEXTURE_ADDRESS)
        write_commands(memory, [CMD_RUN_SCALAR, TEXTURE_OFFSET, len(words), output, CMD_END])
        self.assertEqual(device.submit(BUFFER, 5), 1)
        self.assertEqual(memory.read(VRAM_BASE + output, 4), b"\x06\x00\x00\x00")

        # A nonterminating loop may modify s0, but not the previous VRAM result.
        write_commands(memory, [0xBE800387, 0xBF82FFFF, 0xBF810000], TEXTURE_ADDRESS)
        write_commands(memory, [CMD_RUN_SCALAR, TEXTURE_OFFSET, 3, output, CMD_END])
        self.assertEqual(device.submit(BUFFER, 5), 0)
        self.assertEqual(memory.read(VRAM_BASE + output, 4), b"\x06\x00\x00\x00")

    def test_wave32_rejects_overlap_and_preserves_output_on_failure(self):
        memory = make_memory()
        device = GpuDevice(memory)
        output = TEXTURE_OFFSET + 16
        write_commands(memory, [0x7E000281, 0x50000300, 0xBF810000], TEXTURE_ADDRESS)
        before = b"\xA5" * 128
        memory.write(VRAM_BASE + output, before)
        write_commands(memory, [CMD_RUN_WAVE32, TEXTURE_OFFSET, 3, output, CMD_END])
        self.assertEqual(device.submit(BUFFER, 5), 0)
        self.assertEqual(memory.read(VRAM_BASE + output, len(before)), before)

        write_commands(memory, [0xBF810000], TEXTURE_ADDRESS)
        self.assertFalse(device.run_wave32(TEXTURE_OFFSET, 1, TEXTURE_OFFSET - 4))
        self.assertFalse(device.run_wave32(TEXTURE_OFFSET, 1, VRAM_SIZE - 124))
        self.assertEqual(memory.read(TEXTURE_ADDRESS, 4), b"\x00\x00\x81\xbf")

    def test_failed_local_data_share_does_not_publish_wave_output(self):
        memory = make_memory()
        device = GpuDevice(memory)
        output = TEXTURE_OFFSET + 32
        # First store succeeds locally, then a later read exceeds the LDS bound.
        for write, read in ((0xD8340100, 0xD8D81000),
                            (0xD8780100, 0xD8E81000),
                            (0xD87C0100, 0xD8F01000)):
            with self.subTest(write=write, read=read):
                wave = [0x34020082, write, 0x00000001,
                        read, 0x00000001, 0xBF810000]
                write_commands(memory, wave, TEXTURE_ADDRESS)
                before = b"\xa5" * 128
                memory.write(VRAM_BASE + output, before)
                write_commands(memory, [CMD_RUN_WAVE32, TEXTURE_OFFSET,
                                        len(wave), output, CMD_END])
                self.assertEqual(device.submit(BUFFER, 5), 0)
                self.assertEqual(memory.read(VRAM_BASE + output, 128), before)

    def test_global_wave_dispatch_rejects_invalid_windows_and_preserves_output(self):
        memory = make_memory()
        device = GpuDevice(memory)
        output, data_offset = TEXTURE_OFFSET + 128, TEXTURE_OFFSET + 512
        wave = [0x34020082, 0xDC308000, 0x007D0001, 0xBF810000]
        write_commands(memory, wave, TEXTURE_ADDRESS)
        before = b"\xa5" * 128
        memory.write(VRAM_BASE + output, before)
        for offset, size in ((data_offset, 0), (data_offset, 4),  # lane out of bounds
                             (data_offset + 1, 128), (data_offset, 127),
                             (data_offset, 65540), (VRAM_SIZE - 4, 8),
                             (TEXTURE_OFFSET, 128), (output + 4, 128),
                             (0x9000, 128)):  # unmapped
            with self.subTest(offset=offset, size=size):
                self.assertFalse(device.run_wave32_buffer(TEXTURE_OFFSET, len(wave),
                                                          output, offset, size))
                self.assertEqual(memory.read(VRAM_BASE + output, 128), before)
        self.assertFalse(device.run_wave32(TEXTURE_OFFSET, len(wave), output))
        self.assertEqual(memory.read(VRAM_BASE + output, 128), before)
        data = struct.pack("<32I", *range(32))
        memory.write(VRAM_BASE + data_offset, data)
        words = [CMD_RUN_WAVE32_BUFFER, TEXTURE_OFFSET, len(wave),
                 output, data_offset, len(data), CMD_END]
        write_commands(memory, words)
        self.assertEqual(device.submit(BUFFER, len(words)), 1)
        self.assertEqual(memory.read(VRAM_BASE + output, 128), data)
        self.assertEqual(memory.read(VRAM_BASE + data_offset, 128), data)

    def test_narrow_global_wave_failure_does_not_publish_partial_results(self):
        memory = make_memory()
        device = GpuDevice(memory)
        output, data_offset = TEXTURE_OFFSET + 128, TEXTURE_OFFSET + 512
        data = bytes(range(32))
        before = b"\xa5" * 128
        memory.write(VRAM_BASE + output, before)
        memory.write(VRAM_BASE + data_offset, data)
        # Early lanes succeed, but the last active lane exceeds the span.
        for opcode, addr in ((0xDC208001, 0x7E020300),
                             (0xDC2C8002, 0x34020081)):
            with self.subTest(opcode=opcode):
                wave = [addr, opcode, 0x007D0001, 0xBF810000]
                write_commands(memory, wave, TEXTURE_ADDRESS)
                self.assertFalse(device.run_wave32_buffer(TEXTURE_OFFSET, len(wave),
                                                          output, data_offset, len(data)))
                self.assertEqual(memory.read(VRAM_BASE + output, 128), before)
                self.assertEqual(memory.read(VRAM_BASE + data_offset, len(data)), data)

    def test_multi_dword_global_wave_rejects_a_truncated_last_record(self):
        memory = make_memory()
        device = GpuDevice(memory)
        output, data_offset = TEXTURE_OFFSET + 128, TEXTURE_OFFSET + 512
        before = b"\xa5" * 128
        # The last lane can read the first dword, but the complete
        # vector record exceeds the supplied window.
        for opcode, count in ((0xDC348000, 2), (0xDC3C8000, 3), (0xDC388000, 4)):
            with self.subTest(opcode=opcode):
                data = bytes(4 * (31 + count - 1))
                memory.write(VRAM_BASE + output, before)
                memory.write(VRAM_BASE + data_offset, data)
                wave = [0x34020082, opcode, 0x007D0001, 0xBF810000]
                write_commands(memory, wave, TEXTURE_ADDRESS)
                self.assertFalse(device.run_wave32_buffer(TEXTURE_OFFSET, len(wave),
                                                          output, data_offset, len(data)))
                self.assertEqual(memory.read(VRAM_BASE + output, 128), before)
                self.assertEqual(memory.read(VRAM_BASE + data_offset, len(data)), data)
                self.assertFalse(device.run_wave32(TEXTURE_OFFSET, len(wave), output))
                self.assertEqual(memory.read(VRAM_BASE + output, 128), before)

    def test_mutable_global_wave_publishes_only_after_success(self):
        memory = make_memory()
        device = GpuDevice(memory)
        data_offset = TEXTURE_OFFSET + 512
        original = b"\xa5" * 128
        memory.write(VRAM_BASE + data_offset, original)
        # A valid store followed by a late out-of-range load, or a loop
        # that exhausts the step budget, must leave the entire input untouched.
        prefix = [0x34020082, 0xDC708000, 0x007D0001]
        for tail in ([0xDC308004, 0x007D0001, 0xBF810000],
                     [0xBF82FFFF, 0xBF810000]):
            wave = prefix + tail
            write_commands(memory, wave, TEXTURE_ADDRESS)
            self.assertFalse(device.run_wave32_mutable(TEXTURE_OFFSET, len(wave),
                                                       data_offset, len(original)))
            self.assertEqual(memory.read(VRAM_BASE + data_offset, 128), original)
        wave = prefix + [0xBF810000]
        write_commands(memory, wave, TEXTURE_ADDRESS)
        for offset, size in ((data_offset, 0), (data_offset, 127),
                             (data_offset + 1, 128), (data_offset, 65540),
                             (TEXTURE_OFFSET, 128), (VRAM_SIZE - 4, 8),
                             (0x9000, 128)):
            with self.subTest(offset=offset, size=size):
                self.assertFalse(device.run_wave32_mutable(TEXTURE_OFFSET, len(wave),
                                                           offset, size))
        memory.map(VRAM_BASE + 0x9000, 128, "r", original)
        self.assertFalse(device.run_wave32_mutable(TEXTURE_OFFSET, len(wave),
                                                   0x9000, 128))
        self.assertEqual(memory.read(VRAM_BASE + 0x9000, 128), original)
        self.assertEqual(memory.read(VRAM_BASE + data_offset, 128), original)
        writes = []
        memory.add_write_hook(lambda addr, size: writes.append((addr, size)))
        self.assertTrue(device.run_wave32_mutable(TEXTURE_OFFSET, len(wave),
                                                  data_offset, len(original)))
        self.assertEqual(writes, [(VRAM_BASE + data_offset, 128)])
        self.assertEqual(memory.read(VRAM_BASE + data_offset, 128),
                         struct.pack("<32I", *range(32)))

    def test_failed_narrow_global_store_discards_earlier_writes(self):
        memory = make_memory()
        device = GpuDevice(memory)
        data_offset = TEXTURE_OFFSET + 512
        original = b"\xa5" * 128
        memory.write(VRAM_BASE + data_offset, original)
        # Each lane first writes its dword; the later narrow store runs
        # past the window for the last lane, or is misaligned.
        for op in (0xDC608004, 0xDC688004, 0xDC688001):
            with self.subTest(op=op):
                wave = [0x34020082, 0xDC708000, 0x007D0001,
                        op, 0x007D0001, 0xBF810000]
                write_commands(memory, wave, TEXTURE_ADDRESS)
                self.assertFalse(device.run_wave32_mutable(TEXTURE_OFFSET, len(wave),
                                                           data_offset, len(original)))
                self.assertEqual(memory.read(VRAM_BASE + data_offset, 128), original)

    def test_failed_multi_dword_global_store_preserves_entire_window(self):
        memory = make_memory()
        device = GpuDevice(memory)
        data_offset = TEXTURE_OFFSET + 512
        original = b"\xa5" * 512
        memory.write(VRAM_BASE + data_offset, original)
        # A previous valid dword store must not be published if the next
        # multiword instruction overlaps its lanes or overruns the window.
        for addr, op in ((0x34020082, 0xDC748000),
                         (0x34020084, 0xDC788004),
                         (0x34020084, 0xDC7C8008)):
            with self.subTest(op=op):
                wave = [0x34020084, 0xDC708000, 0x007D0001,
                        addr, op, 0x007D0001, 0xBF810000]
                write_commands(memory, wave, TEXTURE_ADDRESS)
                self.assertFalse(device.run_wave32_mutable(TEXTURE_OFFSET, len(wave),
                                                           data_offset, len(original)))
                self.assertEqual(memory.read(VRAM_BASE + data_offset, len(original)),
                                 original)

    def test_pitched_texture_samples_rows_not_padding(self):
        memory = make_memory()
        device = GpuDevice(memory)
        write_texels(memory, TEXTURE_ADDRESS, 1, 1, [0xFF000000])
        write_texels(memory, TEXTURE_ADDRESS + 4, 1, 1, [0xFF00FF00])  # padding
        write_texels(memory, TEXTURE_ADDRESS + 16, 1, 1, [0xFF0000FE])
        self.assertTrue(device.set_texture_pitch(TEXTURE_OFFSET, 1, 2, 16))
        self.assertTrue(device.draw_textured_quad(0, 0, 1, 2))
        self.assertEqual([device.pixel(0, y) for y in range(2)],
                         [0xFF000000, 0xFF0000FE])
        self.assertTrue(device.set_filter(FILTER_BILINEAR))
        self.assertTrue(device.draw_textured_quad(1, 0, 1, 1))
        self.assertEqual(device.pixel(1, 0), 0xFF00007F)

        # The same pitch feeds the perspective texture path.
        put_vertices(memory, VERTEX_OFFSET, [(2, 0, 5, 0, 256, 256),
                                            (6, 0, 5, 0, 256, 256),
                                            (2, 4, 5, 0, 256, 256)])
        put_indices(memory, INDEX_OFFSET, [0, 1, 2])
        self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3))
        self.assertEqual(device.pixel(2, 0), 0xFF0000FE)

    def test_pitch_validation_uses_the_last_visible_row(self):
        device = GpuDevice(make_memory())
        self.assertTrue(device.set_texture_pitch(VRAM_SIZE - 20, 1, 2, 16))
        self.assertFalse(device.set_texture_pitch(VRAM_SIZE - 19, 1, 2, 16))
        self.assertFalse(device.set_texture_pitch(TEXTURE_OFFSET, 2, 2, 4))
        self.assertFalse(device.set_texture_pitch(TEXTURE_OFFSET, 1, 2, 5))
        self.assertEqual(device.texture, (VRAM_SIZE - 20, 1, 2, 16))
        target = FRAMEBUFFER_WIDTH * FRAMEBUFFER_HEIGHT * 4
        self.assertTrue(device.set_render_target(target))
        self.assertTrue(device.set_texture_pitch(target - 4, 1, 2, 16))
        self.assertFalse(device.draw_textured_quad(0, 0, 1, 2))

    def test_explicit_mip_levels_use_their_own_texels_and_dimensions(self):
        memory = make_memory()
        device = GpuDevice(memory)
        # 5x3 -> 2x1 -> 1x1, with no gaps or duplicate terminal levels.
        write_texels(memory, TEXTURE_ADDRESS, 5, 3, [0xFF00FF00] * 15)
        write_texels(memory, TEXTURE_ADDRESS + 60, 2, 1, [0xFF000000, 0xFF0000FE])
        write_texels(memory, TEXTURE_ADDRESS + 68, 1, 1, [0xFFFF0000])
        self.assertTrue(device.set_texture_mips(TEXTURE_OFFSET, 5, 3, 3))
        self.assertTrue(device.draw_textured_quad(0, 0, 1, 1))
        self.assertEqual(device.pixel(0, 0), 0xFF00FF00)
        self.assertTrue(device.set_texture_level(1))
        self.assertEqual(device.texture, (TEXTURE_OFFSET + 60, 2, 1, 8))
        self.assertTrue(device.draw_textured_quad(1, 0, 2, 1))
        self.assertEqual([device.pixel(x, 0) for x in (1, 2)],
                         [0xFF000000, 0xFF0000FE])
        self.assertTrue(device.set_filter(FILTER_BILINEAR))
        self.assertTrue(device.draw_textured_quad(3, 0, 1, 1))
        self.assertEqual(device.pixel(3, 0), 0xFF00007F)
        # Triangles use coordinates measured in the selected mip's texels.
        put_vertices(memory, VERTEX_OFFSET, [(4, 0, 5, 256, 0, 256),
                                            (8, 0, 5, 256, 0, 256),
                                            (4, 4, 5, 256, 0, 256)])
        put_indices(memory, INDEX_OFFSET, [0, 1, 2])
        self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3))
        self.assertEqual(device.pixel(4, 0), 0xFF0000FE)
        self.assertTrue(device.set_texture_level(2))
        self.assertTrue(device.draw_textured_quad(0, 1, 2, 2))
        self.assertEqual(device.pixel(1, 2), 0xFFFF0000)
        self.assertTrue(device.set_texture_level(0))
        self.assertTrue(device.draw_textured_quad(2, 2, 1, 1))
        self.assertEqual(device.pixel(2, 2), 0xFF00FF00)

    def test_fractional_mip_weights_round_all_four_channels(self):
        memory = make_memory()
        device = GpuDevice(memory)
        a, b = bytes((0, 40, 240, 1)), bytes((255, 80, 0, 250))
        memory.write(TEXTURE_ADDRESS, a * 4 + b)
        self.assertFalse(device.set_texture_lod(0))
        self.assertTrue(device.set_texture_mips(TEXTURE_OFFSET, 2, 2, 2))
        for mode in (0, FILTER_BILINEAR):
            self.assertTrue(device.set_filter(mode))
            for lod in range(257):
                with self.subTest(mode=mode, lod=lod):
                    self.assertTrue(device.set_texture_lod(lod))
                    self.assertTrue(device.draw_textured_quad(0, 0, 1, 1))
                    expected = bytes((x * (256 - lod) + y * lod + 128) // 256
                                     for x, y in zip(a, b))
                    self.assertEqual(device.pixel(0, 0), int.from_bytes(expected, "little"))
        self.assertTrue(device.set_texture_lod(128))
        for lod in (-1, 257, 0.5, True):
            self.assertFalse(device.set_texture_lod(lod))
            self.assertEqual(device.texture_lod_fraction, 128)
            self.assertEqual(device.texture_level, 0)
        self.assertTrue(device.set_texture_level(1))
        self.assertEqual(device.texture_lod_fraction, 0)
        self.assertTrue(device.set_texture_lod(128))
        self.assertTrue(device.set_texture_pitch(TEXTURE_OFFSET, 2, 2, 8))
        self.assertEqual(device.texture_lod_fraction, 0)
        self.assertFalse(device.set_texture_lod(1))
        # Alpha is part of the mip sample; discard and framebuffer blending
        # happen after both levels are combined.
        memory.write(TEXTURE_ADDRESS, bytes((0, 0, 0, 0)) * 4 + bytes((200, 0, 0, 255)))
        self.assertTrue(device.set_texture_mips(TEXTURE_OFFSET, 2, 2, 2))
        self.assertTrue(device.set_texture_lod(128))
        self.assertTrue(device.set_blend(BLEND_ALPHA))
        device.clear(0xFF000000)
        self.assertTrue(device.draw_textured_quad(0, 0, 1, 1))
        self.assertEqual(device.pixel(0, 0), 0xFF000032)
        self.assertTrue(device.set_texture_lod(0))
        self.assertTrue(device.draw_textured_quad(1, 0, 1, 1))
        self.assertEqual(device.pixel(1, 0), 0xFF000000)

    def test_fractional_mips_sample_odd_dimensions_and_clipped_quad(self):
        memory = make_memory()
        device = GpuDevice(memory)
        lower = bytes(channel for y in range(3) for x in range(5)
                      for channel in (40 * x, 20 * y, 0, 255))
        upper = bytes((20, 100, 0, 255, 220, 100, 0, 255))
        memory.write(TEXTURE_ADDRESS, lower + upper)
        self.assertTrue(device.set_texture_mips(TEXTURE_OFFSET, 5, 3, 2))
        self.assertTrue(device.set_filter(FILTER_BILINEAR))
        self.assertTrue(device.set_texture_lod(128))
        device.set_scissor(1, 0, 3, 3)
        self.assertTrue(device.draw_textured_quad(0, 0, 5, 3))
        for y in range(3):
            for x, red in enumerate((10, 40, 100, 160, 190)):
                expected = 0 if x not in (1, 2, 3) else 0xFF000000 | (50 + y * 10) << 8 | red
                self.assertEqual(device.pixel(x, y), expected)
        device.set_scissor(0, 0, FRAMEBUFFER_WIDTH, FRAMEBUFFER_HEIGHT)
        self.assertTrue(device.set_wrap(WRAP_REPEAT))
        self.assertTrue(device.draw_textured_quad(0, 4, 5, 3))
        # At x=0 the coarser coordinate is -77/256. Repeat interpolates
        # from its last texel to its first before mixing with level zero.
        self.assertEqual(device.pixel(0, 4), 0xFF003228)

    def test_fractional_mip_triangle_rescales_lower_level_texel_centres(self):
        memory = make_memory()
        device = GpuDevice(memory)
        lower = bytes(channel for y in range(3) for x in range(5)
                      for channel in (40 * x, 20 * y, 0, 255))
        upper = bytes((20, 100, 0, 255, 220, 100, 0, 255))
        memory.write(TEXTURE_ADDRESS, lower + upper)
        self.assertTrue(device.set_texture_mips(TEXTURE_OFFSET, 5, 3, 2))
        self.assertTrue(device.set_filter(FILTER_BILINEAR))
        self.assertTrue(device.set_texture_lod(128))
        # Uniform UV with distinct positive w: u=1.5, v=1.0 in the lower
        # mip, u=76/256 in the coarser one. Lower red 60, upper red 79.
        put_vertices(memory, VERTEX_OFFSET, [(0, 0, 5, 384, 256, 256),
                                            (4, 0, 5, 384, 256, 512),
                                            (0, 4, 5, 384, 256, 768)])
        put_indices(memory, INDEX_OFFSET, [0, 1, 2])
        self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3))
        self.assertEqual(device.pixel(0, 0), 0xFF003C46)
        self.assertEqual(device.depth[0], 5)
        self.assertTrue(device.set_wrap(WRAP_REPEAT))
        # UV=-0.5 on both axes maps exactly to both mip seams. Red
        # averages 80 and 120, green 20 and 100: final RGBA = 100,60,0,255.
        put_vertices(memory, VERTEX_OFFSET, [(4, 0, 5, -128, 0xFFFFFF80, 256),
                                            (8, 0, 5, -128, 0xFFFFFF80, 512),
                                            (4, 4, 5, -128, 0xFFFFFF80, 768)])
        self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3))
        self.assertEqual(device.pixel(4, 0), 0xFF003C64)

    def test_fractional_mip_rejects_feedback_from_either_selected_level(self):
        memory = make_memory()
        device = GpuDevice(memory)
        end = FRAMEBUFFER_WIDTH * FRAMEBUFFER_HEIGHT * 4
        self.assertTrue(device.set_texture_mips(end - 16, 2, 2, 2))
        write_texels(memory, VRAM_BASE + end - 16, 2, 2, [0xFFAABBCC] * 4)
        write_texels(memory, VRAM_BASE + end, 1, 1, [0xFF123456])
        self.assertTrue(device.set_texture_lod(128))
        put_vertices(memory, 0x6000, [(0, 0, 5, 0, 0, 256),
                                      (4, 0, 5, 0, 0, 256),
                                      (0, 4, 5, 0, 0, 256)])
        put_indices(memory, 0x7000, [0, 1, 2])
        for target in (0, end):
            self.assertTrue(device.set_render_target(target))
            before = memory.read(VRAM_BASE, 2 * end)
            self.assertFalse(device.draw_textured_quad(0, 0, 1, 1))
            self.assertFalse(device.draw_textured_triangles(0x6000, 0x7000, 3))
            self.assertEqual(memory.read(VRAM_BASE, 2 * end), before)
            self.assertEqual(device.depth[0], DEPTH_MAX)
        self.assertTrue(device.set_texture_lod(0))
        self.assertTrue(device.draw_textured_quad(0, 0, 1, 1))
        self.assertEqual(device.pixel(0, 0), 0xFFAABBCC)
        self.assertTrue(device.set_render_target(0))
        self.assertTrue(device.set_texture_lod(256))
        self.assertTrue(device.draw_textured_quad(0, 0, 1, 1))

    def test_mip_generation_area_filters_odd_edges_and_publishes_only_lower_levels(self):
        memory = make_memory()
        device = GpuDevice(memory)
        base = bytes(channel for y in range(3) for x in range(5)
                     for channel in (x * 10, y * 60, x * 10 + y * 10,
                                     1 + x * 20 + y * 4))
        lower = bytes((8, 60, 18, 21, 32, 60, 42, 69, 20, 60, 30, 45))
        memory.write(TEXTURE_ADDRESS, base + b"!" * 16)
        self.assertTrue(device.set_texture_mips(TEXTURE_OFFSET, 5, 3, 3))
        self.assertTrue(device.set_texture_lod(384))
        selected = device.texture
        writes = []
        memory.add_write_hook(lambda address, size: writes.append((address, size)))
        self.assertTrue(device.generate_texture_mips(TEXTURE_OFFSET, 5, 3, 3))
        self.assertEqual(memory.read(TEXTURE_ADDRESS, 76), base + lower + b"!" * 4)
        self.assertEqual(writes, [(TEXTURE_ADDRESS + 60, 12)])
        self.assertEqual(device.texture, selected)
        self.assertEqual(device.texture_level, 1)
        self.assertEqual(device.texture_lod_fraction, 128)

    def test_mip_generation_rounds_halves_and_handles_a_single_texel_axis(self):
        memory = make_memory()
        device = GpuDevice(memory)
        # 2x2 -> 1x1: half a channel rounds up, not down.
        base = bytes((0, 0, 1, 255, 0, 1, 2, 255,
                      0, 1, 3, 255, 2, 0, 4, 255))
        memory.write(TEXTURE_ADDRESS, base + b"!" * 8)
        self.assertTrue(device.generate_texture_mips(TEXTURE_OFFSET, 2, 2, 2))
        self.assertEqual(memory.read(TEXTURE_ADDRESS + 16, 8),
                         bytes((1, 1, 3, 255)) + b"!" * 4)
        # 1x5 -> 1x2; the centre texel straddles the two area intervals.
        memory.write(TEXTURE_ADDRESS, b"".join(bytes((v, v, v, 255))
                     for v in (0, 10, 20, 30, 40)) + b"!" * 12)
        self.assertTrue(device.generate_texture_mips(TEXTURE_OFFSET, 1, 5, 2))
        self.assertEqual(memory.read(TEXTURE_ADDRESS + 20, 12),
                         bytes((8, 8, 8, 255, 32, 32, 32, 255)) + b"!" * 4)

    def test_mip_generation_rejects_bad_layout_and_target_overlap_without_writes(self):
        memory = make_memory()
        device = GpuDevice(memory)
        memory.write(TEXTURE_ADDRESS, b"!" * 84)
        snapshot = memory.read(VRAM_BASE, 0x8000)
        self.assertTrue(device.set_texture_mips(TEXTURE_OFFSET, 4, 4, 3))
        self.assertTrue(device.set_texture_level(1))
        selected = device.texture
        for args in ((TEXTURE_OFFSET, 4, 4, 1), (TEXTURE_OFFSET, 4, 4, 4),
                     (TEXTURE_OFFSET, 0, 4, 2), (TEXTURE_OFFSET, 257, 4, 2),
                     (TEXTURE_OFFSET + 1, 4, 4, 3), (VRAM_SIZE - 80, 4, 4, 3),
                     (0x8000 - 80, 4, 4, 3), (TEXTURE_OFFSET, 4, 4, 2.0),
                     (0x3FF0, 2, 2, 2)):
            with self.subTest(args=args):
                self.assertFalse(device.generate_texture_mips(*args))
        # Bind a different target; display is still protected, and this
        # texture chain overlaps the newly active target.
        self.assertTrue(device.set_render_target(0x4000))
        self.assertFalse(device.generate_texture_mips(0x100, 4, 4, 3))
        self.assertFalse(device.generate_texture_mips(TEXTURE_OFFSET, 4, 4, 3))
        self.assertEqual(memory.read(VRAM_BASE, 0x8000), snapshot)
        self.assertEqual(device.texture, selected)
        self.assertEqual(device.texture_level, 1)
        # A readable but non-writable chain remains exactly unchanged.
        readonly = Memory()
        readonly.map(TEXTURE_ADDRESS, 84, "r", b"!" * 84)
        self.assertFalse(GpuDevice(readonly).generate_texture_mips(
            TEXTURE_OFFSET, 4, 4, 3))
        self.assertEqual(readonly.read(TEXTURE_ADDRESS, 84), b"!" * 84)

        # The base fits before the target, but the generated tail does not.
        full = Memory()
        full.map(VRAM_BASE, VRAM_SIZE, "rw")
        other = GpuDevice(full)
        self.assertTrue(other.set_render_target(0x8000))
        full.write(VRAM_BASE + 0x7FF0, b"!" * 20)
        self.assertFalse(other.generate_texture_mips(0x7FF0, 2, 2, 2))
        self.assertEqual(full.read(VRAM_BASE + 0x7FF0, 20), b"!" * 20)

    def test_mip_generation_full_maximum_chain_ends_at_vram_boundary(self):
        memory = Memory()
        memory.map(VRAM_BASE, VRAM_SIZE, "rw")
        device = GpuDevice(memory)
        size = sum(max(1, 256 >> level) ** 2 * 4 for level in range(9))
        offset = VRAM_SIZE - size
        color = bytes((0, 137, 255, 73))
        memory.write(VRAM_BASE + offset, color * (256 * 256))
        self.assertTrue(device.generate_texture_mips(offset, 256, 256, 9))
        self.assertEqual(memory.read(VRAM_BASE + offset, size), color * (size // 4))
        self.assertTrue(device.set_texture_mips(offset, 256, 256, 9))
        self.assertTrue(device.set_texture_level(8))
        self.assertEqual(device.texture, (VRAM_SIZE - 4, 1, 1, 4))

    def test_invalid_mip_bindings_preserve_selected_level_and_legacy_binding_resets(self):
        device = GpuDevice(make_memory())
        self.assertFalse(device.set_texture_level(0))
        self.assertTrue(device.set_texture_mips(TEXTURE_OFFSET, 4, 4, 3))
        self.assertTrue(device.set_texture_level(2))
        selected = device.texture
        for args in ((TEXTURE_OFFSET, 0, 4, 1), (TEXTURE_OFFSET, 257, 4, 1),
                     (TEXTURE_OFFSET, 4, 4, 0), (TEXTURE_OFFSET, 4, 4, 4),
                     (TEXTURE_OFFSET + 1, 4, 4, 3), (VRAM_SIZE - 80, 4, 4, 3),
                     (0x8000 - 80, 4, 4, 3), (TEXTURE_OFFSET, 4, 4, 2.0)):
            with self.subTest(args=args):
                self.assertFalse(device.set_texture_mips(*args))
                self.assertEqual(device.texture, selected)
        for level in (-1, 3, 0.5):
            self.assertFalse(device.set_texture_level(level))
            self.assertEqual(device.texture, selected)
        self.assertTrue(device.set_texture_pitch(TEXTURE_OFFSET, 1, 2, 16))
        self.assertEqual(device.texture_level, 0)
        self.assertFalse(device.set_texture_level(1))
        self.assertEqual(device.texture, (TEXTURE_OFFSET, 1, 2, 16))

    def test_mip_draw_rejects_feedback_only_for_active_level(self):
        memory = make_memory()
        device = GpuDevice(memory)
        end = FRAMEBUFFER_WIDTH * FRAMEBUFFER_HEIGHT * 4
        self.assertTrue(device.set_texture_mips(end - 16, 2, 2, 2))
        write_texels(memory, VRAM_BASE + end, 1, 1, [0xFF123456])
        device.clear(0xFF000000)
        self.assertFalse(device.draw_textured_quad(0, 0, 1, 1))
        self.assertTrue(device.set_texture_level(1))
        self.assertTrue(device.draw_textured_quad(0, 0, 1, 1))
        self.assertEqual(device.pixel(0, 0), 0xFF123456)

    def test_color_mask_preserves_channels_after_blending_and_on_rects(self):
        memory = make_memory()
        device = GpuDevice(memory)
        self.assertTrue(device.set_color_mask(0b0101))
        self.assertFalse(device.set_color_mask(0x10))
        device.clear(0x40203040)
        device.fill_rect(0, 0, 1, 1, 0xFFAABBCC)
        self.assertEqual(device.pixel(0, 0), 0x40AA30CC)
        self.assertEqual(device.pixel(1, 0), 0x40203040)

        write_texels(memory, TEXTURE_ADDRESS, 1, 1, [0x80C0A080])
        self.assertTrue(device.set_texture(TEXTURE_OFFSET, 1, 1))
        self.assertTrue(device.set_blend(BLEND_ALPHA))
        self.assertTrue(device.draw_textured_quad(1, 0, 1, 1))
        # R and B blend with the destination; G and A stay unchanged.
        self.assertEqual(device.pixel(1, 0), 0x40703060)
        self.assertTrue(device.set_color_mask(0xF))
        device.fill_rect(1, 0, 1, 1, 0xFF010203)
        self.assertEqual(device.pixel(1, 0), 0xFF010203)

    def test_masked_textured_draw_still_updates_depth_and_stencil(self):
        memory = make_memory()
        device = GpuDevice(memory)
        device.clear(0xFF123456)
        write_texels(memory, TEXTURE_ADDRESS, 1, 1, [0xFF0000FF])
        put_vertices(memory, VERTEX_OFFSET, [(0, 0, 5, 0, 0, 256),
                                            (4, 0, 5, 0, 0, 256),
                                            (0, 4, 5, 0, 0, 256)])
        put_indices(memory, INDEX_OFFSET, [0, 1, 2])
        self.assertTrue(device.set_texture(TEXTURE_OFFSET, 1, 1))
        self.assertTrue(device.set_stencil_state(1, 7, 9, 255, 255, 0, 0, 2))
        self.assertTrue(device.set_color_mask(0))
        self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3))
        self.assertEqual((device.depth[0], device.stencil[0], device.pixel(0, 0)),
                         (5, 9, 0xFF123456))

    def test_stencil_commands_mark_then_draw_an_overlap(self):
        memory = make_memory()
        device = GpuDevice(memory)
        words = [
            CMD_CLEAR_STENCIL, 0xA0,
            # Mark a triangle without touching colour or depth (never/replace).
            CMD_SET_STENCIL_STATE, 1, 0, 0x03, 0xFF, 0x0F, 2, 0, 0,
            CMD_DRAW_TRIANGLE_Z, 0, 0, 10, 4, 0, 10, 0, 4, 10, 0xFF0000FF,
            # Ignore the high bits and draw the overlap only (equal/keep).
            CMD_SET_STENCIL_STATE, 1, 2, 0x03, 0x0F, 0, 0, 0, 0,
            CMD_DRAW_TRIANGLE_Z, 0, 0, 20, 8, 0, 20, 0, 8, 20, 0xFF00FF00,
            CMD_END,
        ]
        write_commands(memory, words)
        self.assertEqual(device.submit(BUFFER, len(words)), 1)
        self.assertEqual(device.stencil[0], 0xA3)
        self.assertEqual(device.pixel(0, 0), 0xFF00FF00)
        self.assertEqual(device.depth[0], 20)
        self.assertEqual(device.stencil[4], 0xA0)
        self.assertEqual(device.pixel(4, 0), 0)
        self.assertEqual(device.depth[4], DEPTH_MAX)

    def test_stencil_selects_depth_fail_or_pass_and_can_be_disabled(self):
        device = GpuDevice(make_memory())
        device.clear_depth(5)
        self.assertTrue(device.clear_stencil(12))
        self.assertTrue(device.set_stencil_state(1, 7, 0x47, 255, 255, 0, 3, 2))
        device.draw_triangle_z(0, 0, 7, 4, 0, 7, 0, 4, 7, 1)
        self.assertEqual((device.stencil[0], device.depth[0], device.pixel(0, 0)),
                         (13, 5, 0))
        device.draw_triangle_z(0, 0, 3, 4, 0, 3, 0, 4, 3, 2)
        self.assertEqual((device.stencil[0], device.depth[0], device.pixel(0, 0)),
                         (0x47, 3, 2))
        self.assertTrue(device.set_stencil_state(0, 0, 0, 255, 255, 1, 1, 1))
        device.draw_triangle_z(0, 0, 2, 4, 0, 2, 0, 4, 2, 3)
        self.assertEqual((device.stencil[0], device.depth[0], device.pixel(0, 0)),
                         (0x47, 2, 3))

    def test_stencil_operations_bound_values_and_reject_invalid_state(self):
        device = GpuDevice(make_memory())
        for op, (at_zero, at_max) in enumerate((
                (0, 255), (0, 0), (42, 42), (1, 255), (0, 254), (255, 0),
                (1, 0), (255, 254))):
            for old, expected in ((0, at_zero), (255, at_max)):
                with self.subTest(op=op, old=old):
                    self.assertTrue(device.clear_stencil(old))
                    self.assertTrue(device.set_stencil_state(
                        1, 0, 42, 255, 255, op, 0, 0))
                    self.assertFalse(device.set_stencil_state(
                        1, 0, 42, 255, 255, 8, 0, 0))
                    self.assertFalse(device.clear_stencil(256))
                    device.draw_triangle_z(0, 0, 0, 2, 0, 0, 0, 2, 0, 1)
                    self.assertEqual(device.stencil[0], expected)
                    self.assertEqual(device.stencil[2], old)

    def test_offscreen_target_is_separate_and_invalid_binds_do_not_change_it(self):
        memory = make_memory()
        device = GpuDevice(memory)
        size = FRAMEBUFFER_WIDTH * FRAMEBUFFER_HEIGHT * 4
        device.clear(0xFF010203)
        self.assertFalse(device.set_render_target(VRAM_SIZE - size))
        memory.map(VRAM_BASE + VRAM_SIZE - size, size, "rw")
        self.assertTrue(device.set_render_target(VRAM_SIZE - size))
        for offset in (4, size - 4, size + 1, VRAM_SIZE - size + 4):
            self.assertFalse(device.set_render_target(offset))
        device.clear(0xFF112233)
        self.assertEqual(device.pixel(0, 0), 0xFF112233)
        self.assertEqual(memory.read(VRAM_BASE + VRAM_SIZE - 4, 4),
                         b"\x33\x22\x11\xff")
        self.assertEqual(device.present()[:4], b"\x03\x02\x01\xff")
        self.assertEqual(device.present()[-4:], b"\x03\x02\x01\xff")

    def test_colour_copy_preserves_rgba_ignores_draw_state_and_leaves_other_pixels(self):
        memory = make_memory()
        device = GpuDevice(memory)
        size = FRAMEBUFFER_WIDTH * FRAMEBUFFER_HEIGHT * 4
        self.assertTrue(device.set_render_target(size))
        device.clear(0xFF112233)
        device.fill_rect(5, 6, 2, 1, 0x00123456)
        device.fill_rect(5, 7, 2, 1, 0x80456789)
        original = memory.read(VRAM_BASE + size, size)
        self.assertTrue(device.set_render_target(0))
        device.clear(0xFF010203)
        device.clear_depth(7)
        device.clear_stencil(42)
        device.set_viewport(0, 0, 0, 0)
        device.set_scissor(0, 0, 0, 0)
        device.set_color_mask(0)
        device.set_blend(BLEND_ALPHA)
        self.assertTrue(device.copy_color_rect(size, 5, 6, 62, 62, 2, 2))
        for y in range(FRAMEBUFFER_HEIGHT):
            for x in range(FRAMEBUFFER_WIDTH):
                expected = (0x00123456 if y == 62 else 0x80456789) if (
                    x >= 62 and y >= 62) else 0xFF010203
                self.assertEqual(device.pixel(x, y), expected)
        self.assertEqual(memory.read(VRAM_BASE + size, size), original)
        self.assertEqual(device.depth, [7] * (size // 4))
        self.assertEqual(device.stencil, bytearray([42]) * (size // 4))
        self.assertEqual(device.target_offset, 0)

    def test_overlapping_colour_copy_uses_original_source_rows(self):
        memory = make_memory()
        device = GpuDevice(memory)
        size = FRAMEBUFFER_WIDTH * FRAMEBUFFER_HEIGHT * 4
        stride = FRAMEBUFFER_WIDTH * 4
        original = struct.pack("<%dI" % (size // 4), *range(size // 4))
        memory.write(VRAM_BASE, original)
        self.assertTrue(device.copy_color_rect(0, 0, 0, 1, 1, 63, 63))
        expected = bytearray(original)
        for y in range(63):
            start = (y + 1) * stride + 4
            expected[start:start + 252] = original[y * stride:y * stride + 252]
        self.assertEqual(memory.read(VRAM_BASE, size), expected)

        # Different nonzero target offsets can overlap. Both still read from
        # the same initial source snapshot, even when the first row overwrites
        # the next row of the old source.
        memory.map(VRAM_BASE + 0x8000, size + stride, "rw")
        source = 0x8000
        memory.write(VRAM_BASE + source, original)
        self.assertTrue(device.set_render_target(source + stride))
        self.assertTrue(device.copy_color_rect(source, 0, 0, 0, 0, 64, 64))
        self.assertEqual(memory.read(VRAM_BASE + source + stride, size), original)

    def test_invalid_colour_copy_cannot_change_any_destination_bytes(self):
        memory = make_memory()
        device = GpuDevice(memory)
        size = FRAMEBUFFER_WIDTH * FRAMEBUFFER_HEIGHT * 4
        device.clear(0xFF123456)
        before = device.present()
        for args in ((4, 0, 0, 0, 0, 1, 1),
                     (size + 1, 0, 0, 0, 0, 1, 1),
                     (VRAM_SIZE - size + 4, 0, 0, 0, 0, 1, 1),
                     (VRAM_SIZE - size, 0, 0, 0, 0, 1, 1),
                     (size, 0, 0, 0, 0, 0, 1),
                     (size, 63, 0, 0, 0, 2, 1),
                     (size, 0, 63, 0, 0, 1, 2),
                     (size, 0, 0, 63, 0, 2, 1),
                     (size, 0, 0, 0, 63, 1, 2),
                     (size, -1, 0, 0, 0, 1, 1),
                     (size, 0, 0, 0, 0, 1.5, 1)):
            with self.subTest(args=args):
                self.assertFalse(device.copy_color_rect(*args))
                self.assertEqual(device.present(), before)
        # A truncated submission also leaves the target unchanged.
        write_commands(memory, [CMD_COPY_COLOR_RECT, size, 0, 0, 0, 0, 1],
                       TEXTURE_ADDRESS)
        self.assertEqual(device.submit(TEXTURE_ADDRESS, 7), 0)
        self.assertEqual(device.present(), before)

    def test_colour_copy_checks_complete_surface_permissions_before_writing(self):
        memory = Memory()
        size = FRAMEBUFFER_WIDTH * FRAMEBUFFER_HEIGHT * 4
        memory.map(VRAM_BASE, size, "rw", b"\x03\x02\x01\xff" * (size // 4))
        memory.map(VRAM_BASE + size, size, "w")
        device = GpuDevice(memory)
        before = device.present()
        self.assertFalse(device.copy_color_rect(size, 0, 0, 0, 0, 1, 1))
        self.assertEqual(device.present(), before)
        memory.unmap(VRAM_BASE + size, size)
        memory.map(VRAM_BASE + size, size, "r", b"\x56\x34\x12\x00" * (size // 4))
        self.assertTrue(device.copy_color_rect(size, 0, 0, 0, 0, 1, 1))
        self.assertEqual(device.pixel(0, 0), 0x00123456)
        before = device.present()
        memory.unmap(VRAM_BASE, size)
        memory.map(VRAM_BASE, size, "r", before)
        self.assertFalse(device.copy_color_rect(size, 0, 0, 1, 1, 1, 1))
        self.assertEqual(device.present(), before)

    def test_depth_stencil_export_is_exact_snapshot_of_selected_pair(self):
        memory = Memory()
        memory.map(VRAM_BASE, VRAM_SIZE, "rw")
        device = GpuDevice(memory)
        output = 0x10000
        size = DEPTH_STENCIL_READBACK_BYTES
        memory.write(VRAM_BASE + output - 4, b"left")
        memory.write(VRAM_BASE + output + size, b"rght")
        self.assertTrue(device.read_depth_stencil(output))
        self.assertEqual(memory.read(VRAM_BASE + output, size),
                         struct.pack("<II", DEPTH_MAX, 0) * (size // 8))
        device.clear_depth(0xFEDCBA98)
        device.clear_stencil(255)
        device.set_stencil_state(1, 7, 42, 255, 255, 0, 0, 2)
        device.set_color_mask(0)
        device.draw_triangle_z(0, 0, 0x12345678, 4, 0, 0x12345678,
                               0, 4, 0x12345678, 0)
        self.assertTrue(device.read_depth_stencil(output))
        expected = b"".join(struct.pack("<II", d, s)
                            for d, s in zip(device.depth, device.stencil))
        self.assertEqual(memory.read(VRAM_BASE + output, size), expected)
        self.assertEqual(expected[:8], b"\x78\x56\x34\x12\x2a\x00\x00\x00")
        self.assertEqual(expected[-8:], b"\x98\xba\xdc\xfe\xff\x00\x00\x00")
        self.assertEqual(memory.read(VRAM_BASE + output - 4, 4), b"left")
        self.assertEqual(memory.read(VRAM_BASE + output + size, 4), b"rght")
        self.assertTrue(device.set_depth_stencil_attachment(1))
        device.clear_depth(7)
        device.clear_stencil(3)
        self.assertEqual(memory.read(VRAM_BASE + output, size), expected)
        second = output + size + 4
        self.assertTrue(device.read_depth_stencil(second))
        self.assertEqual(memory.read(VRAM_BASE + second, size),
                         struct.pack("<II", 7, 3) * (size // 8))
        self.assertTrue(device.set_depth_stencil_attachment(0))
        self.assertEqual((device.depth[0], device.stencil[0]), (0x12345678, 42))

    def test_depth_stencil_export_rejects_bad_addresses_without_partial_writes(self):
        memory = Memory()
        size = DEPTH_STENCIL_READBACK_BYTES
        memory.map(VRAM_BASE, 0x10000, "rw")
        memory.map(VRAM_BASE + 0x10000, size, "r", b"x" * size)
        memory.map(VRAM_BASE + 0x20000, size - 4, "rw", b"y" * (size - 4))
        device = GpuDevice(memory)
        device.clear(0xFF123456)
        self.assertTrue(device.set_render_target(0x4000))
        device.clear(0xFF654321)
        before = memory.read(VRAM_BASE, 0x10000)
        for offset in (0, 4, 0x4000, 0x5000, 0x8001, -4, 0.5,
                       0x10000, 0x20000, VRAM_SIZE - size + 4):
            with self.subTest(offset=offset):
                self.assertFalse(device.read_depth_stencil(offset))
        self.assertEqual(memory.read(VRAM_BASE, 0x10000), before)
        self.assertEqual(memory.read(VRAM_BASE + 0x10000, size), b"x" * size)
        self.assertEqual(memory.read(VRAM_BASE + 0x20000, size - 4), b"y" * (size - 4))
        # A complete export may end exactly at the VRAM limit.
        end = VRAM_SIZE - size
        memory.map(VRAM_BASE + end, size, "rw")
        self.assertTrue(device.read_depth_stencil(end))
        self.assertEqual(memory.read(VRAM_BASE + VRAM_SIZE - 8, 8),
                         struct.pack("<II", DEPTH_MAX, 0))

    def test_depth_stencil_bindings_persist_independently_of_colour(self):
        memory = make_memory()
        device = GpuDevice(memory)
        target = FRAMEBUFFER_WIDTH * FRAMEBUFFER_HEIGHT * 4
        # Slot zero is the legacy shared attachment. Write via a passing
        # triangle so both stencil and depth are exercised, not just clears.
        self.assertTrue(device.set_stencil_state(1, 7, 9, 255, 255, 0, 0, 2))
        device.draw_triangle_z(0, 0, 5, 4, 0, 5, 0, 4, 5, 0xFF0000FF)
        self.assertEqual((device.depth[0], device.stencil[0]), (5, 9))
        self.assertTrue(device.set_render_target(target))
        self.assertEqual((device.depth[0], device.stencil[0]), (5, 9))
        self.assertTrue(device.set_depth_stencil_attachment(1))
        self.assertEqual((device.depth[0], device.stencil[0]), (DEPTH_MAX, 0))
        device.clear_depth(40)
        self.assertTrue(device.clear_stencil(12))
        self.assertTrue(device.set_stencil_state(1, 2, 12, 255, 255, 0, 0, 3))
        device.draw_triangle_z(0, 0, 20, 4, 0, 20, 0, 4, 20, 0xFFFF0000)
        self.assertEqual((device.depth[0], device.stencil[0]), (20, 13))
        self.assertEqual(device.pixel(0, 0), 0xFFFF0000)
        for invalid in (-1, MAX_DEPTH_STENCIL_ATTACHMENTS, 0xFFFFFFFF, 0.5, True):
            self.assertFalse(device.set_depth_stencil_attachment(invalid))
            self.assertEqual(device.depth_stencil_attachment, 1)
        self.assertTrue(device.set_render_target(0))
        self.assertEqual((device.depth[0], device.stencil[0]), (20, 13))
        self.assertTrue(device.set_depth_stencil_attachment(0))
        self.assertEqual((device.depth[0], device.stencil[0]), (5, 9))
        self.assertEqual(device.pixel(0, 0), 0xFF0000FF)
        self.assertTrue(device.set_stencil_state(1, 2, 9, 255, 255, 0, 3, 0))
        device.draw_triangle_z(0, 0, 6, 4, 0, 6, 0, 4, 6, 0xFF00FF00)
        self.assertEqual(device.pixel(0, 0), 0xFF0000FF)
        self.assertEqual((device.depth[0], device.stencil[0]), (5, 10))
        self.assertTrue(device.set_depth_stencil_attachment(1))
        self.assertEqual((device.depth[0], device.stencil[0]), (20, 13))

    def test_depth_stencil_slots_are_bounded_and_clear_only_selected_slot(self):
        memory = make_memory()
        device = GpuDevice(memory)
        for slot in range(MAX_DEPTH_STENCIL_ATTACHMENTS):
            self.assertTrue(device.set_depth_stencil_attachment(slot))
            self.assertTrue(all(value == DEPTH_MAX for value in device.depth))
            self.assertEqual(set(device.stencil), {0})
            device.clear_depth(slot + 1)
            device.clear_stencil(slot + 1)
        for slot in range(MAX_DEPTH_STENCIL_ATTACHMENTS):
            self.assertTrue(device.set_depth_stencil_attachment(slot))
            self.assertEqual(set(device.depth), {slot + 1})
            self.assertEqual(set(device.stencil), {slot + 1})
        previous = device.depth_stencil_attachment
        for words in ([CMD_SET_DEPTH_STENCIL_ATTACHMENT],
                      [CMD_SET_DEPTH_STENCIL_ATTACHMENT, MAX_DEPTH_STENCIL_ATTACHMENTS,
                       CMD_END]):
            write_commands(memory, words)
            self.assertEqual(device.submit(BUFFER, len(words)), 0)
            self.assertEqual(device.depth_stencil_attachment, previous)
        self.assertEqual(len(device._depth_stencil_attachments),
                         MAX_DEPTH_STENCIL_ATTACHMENTS)

    def test_textured_triangles_use_selected_depth_stencil_attachment(self):
        memory = make_memory()
        device = GpuDevice(memory)
        device.clear_depth(0)
        device.clear_stencil(42)
        write_texels(memory, TEXTURE_ADDRESS, 1, 1, [0xFF776655])
        self.assertTrue(device.set_texture(TEXTURE_OFFSET, 1, 1))
        put_vertices(memory, VERTEX_OFFSET, [(0, 0, 3, 0, 0, 256),
                     (4, 0, 3, 0, 0, 256), (0, 4, 3, 0, 0, 256)])
        put_indices(memory, INDEX_OFFSET, [0, 1, 2])
        self.assertTrue(device.set_stencil_state(1, 7, 5, 255, 255, 0, 0, 2))
        self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3))
        self.assertEqual(device.pixel(0, 0), 0)
        self.assertEqual((device.depth[0], device.stencil[0]), (0, 42))
        self.assertTrue(device.set_depth_stencil_attachment(2))
        self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3))
        self.assertEqual(device.pixel(0, 0), 0xFF776655)
        self.assertEqual((device.depth[0], device.stencil[0]), (3, 5))
        self.assertTrue(device.set_depth_stencil_attachment(0))
        self.assertEqual((device.depth[0], device.stencil[0]), (0, 42))

    def test_texture_feedback_does_not_change_the_active_target(self):
        memory = make_memory()
        device = GpuDevice(memory)
        size = FRAMEBUFFER_WIDTH * FRAMEBUFFER_HEIGHT * 4
        self.assertTrue(device.set_render_target(size))
        device.clear(0xFF112233)
        self.assertTrue(device.set_texture(size - 4, 2, 1))
        self.assertFalse(device.draw_textured_quad(0, 0, 4, 4))
        self.assertFalse(device.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3))
        self.assertEqual(device.pixel(0, 0), 0xFF112233)
        self.assertTrue(device.set_texture(size - 4, 1, 1))
        self.assertTrue(device.draw_textured_quad(0, 0, 4, 4))

    def test_present_returns_the_framebuffer_rows(self):
        memory = make_memory()
        device = GpuDevice(memory)
        device.clear(0x11223344)
        image = device.present()
        self.assertEqual(len(image), FRAMEBUFFER_WIDTH * FRAMEBUFFER_HEIGHT * 4)
        self.assertEqual(image[:4], b"\x44\x33\x22\x11")
        self.assertEqual(image[-4:], b"\x44\x33\x22\x11")
        device.fill_rect(0, 0, 1, 1, 0xFF0000FF)
        self.assertEqual(device.present()[:4], b"\xff\x00\x00\xff")
        self.assertEqual(image[:4], b"\x44\x33\x22\x11")   # a copy


    def test_textured_triangle_samples_the_texture(self):
        memory = make_memory()
        device = GpuDevice(memory)
        device.clear(0)
        color = 0xFF336699
        write_texels(memory, TEXTURE_ADDRESS, 4, 4, [color] * 16)
        self.assertTrue(device.set_texture(TEXTURE_OFFSET, 4, 4))
        put_vertices(memory, VERTEX_OFFSET,
                     [(0, 0, 0, 0, 0, 256),
                      (8, 0, 0, 4 * 256, 0, 256),
                      (0, 8, 0, 0, 4 * 256, 256)])
        put_indices(memory, INDEX_OFFSET, [0, 1, 2])
        self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET,
                                                       INDEX_OFFSET, 3))
        self.assertEqual(device.pixel(1, 1), color)
        self.assertEqual(device.pixel(5, 1), color)
        self.assertEqual(device.pixel(7, 7), 0)          # outside the triangle
        # Without a bound texture the batch is rejected.
        self.assertFalse(GpuDevice(make_memory()).draw_textured_triangles(
            VERTEX_OFFSET, INDEX_OFFSET, 3))

    def test_textured_triangle_is_perspective_correct(self):
        memory = make_memory()
        device = GpuDevice(memory)
        device.clear(0)
        texels = [(0xFF << 24) | index for index in range(16)]
        write_texels(memory, TEXTURE_ADDRESS, 16, 1, texels)
        self.assertTrue(device.set_texture(TEXTURE_OFFSET, 16, 1))
        size = 16
        vertices = [(0, 0, 0, 0, 0, 256),
                    (size, 0, 0, size * 256, 0, 1024),
                    (0, size, 0, 0, 0, 256)]
        put_vertices(memory, VERTEX_OFFSET, vertices)
        put_indices(memory, INDEX_OFFSET, [0, 1, 2])
        self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET,
                                                       INDEX_OFFSET, 3))
        expected = perspective_texel(2, 2, vertices, size)
        self.assertEqual(device.pixel(2, 2) & 0xFF, expected)
        # Linear interpolation would sample texel 2 here, so the correction is
        # visible rather than incidental.
        self.assertEqual(expected, 1)

    def test_independent_wrap_modes_match_texel_oracle(self):
        from fractions import Fraction
        memory = make_memory()
        device = GpuDevice(memory)
        # Oracle uses an explicit sequence for mirror, including duplicated
        # edge texels, and rational interpolation without intermediate rounding.
        def addressed(index, size, mode):
            if mode == 0:
                return min(max(index, 0), size - 1)
            sequence = list(range(size))
            if mode == 2:
                sequence += sequence[::-1]
            return sequence[index % len(sequence)]

        for width, height in ((3, 2), (1, 3), (3, 1), (1, 1)):
            pixels = [(23 * x + 7 * y, 13 * x + 51 * y, 19 + x + 3 * y, 255)
                      for y in range(height) for x in range(width)]
            memory.write(TEXTURE_ADDRESS, bytes(c for pixel in pixels for c in pixel))
            self.assertTrue(device.set_texture(TEXTURE_OFFSET, width, height))
            for u_mode in range(3):
                for v_mode in range(3):
                    self.assertTrue(device.set_wrap_axes(u_mode, v_mode))
                    for filter_mode in (0, FILTER_BILINEAR):
                        self.assertTrue(device.set_filter(filter_mode))
                        us = (-2147483648, -width * 512 - 128, -width * 256,
                              -257, -128, -1, 0, 127, width * 256 - 128,
                              width * 256, width * 512 + 17, 2147483647)
                        vs = (-2147483648, -height * 512 - 128, -height * 256,
                              -257, -128, -1, 0, 127, height * 256 - 128,
                              height * 256, height * 512 + 17, 2147483647)
                        for u in us:
                            for v in vs:
                                def pixel(x, y):
                                    return pixels[addressed(y, height, v_mode) * width
                                                  + addressed(x, width, u_mode)]
                                x, xu = divmod(u, 256)
                                y, yu = divmod(v, 256)
                                if filter_mode == 0:
                                    expected = pixel((u + 128) // 256, (v + 128) // 256)
                                else:
                                    fx, fy = Fraction(xu, 256), Fraction(yu, 256)
                                    expected = tuple(int((a * (1 - fx) + b * fx) * (1 - fy)
                                                         + (c * (1 - fx) + d * fx) * fy)
                                                     for a, b, c, d in zip(pixel(x, y), pixel(x + 1, y),
                                                                           pixel(x, y + 1), pixel(x + 1, y + 1)))
                                actual = device._sample_texture(*device.texture,
                                                                x, x + 1, xu, y, y + 1, yu)
                                self.assertEqual(actual, int.from_bytes(bytes(expected), "little"),
                                                 (width, height, u_mode, v_mode, filter_mode, u, v))

    def test_axis_wrap_applies_to_fractional_mip_quads_and_triangles(self):
        memory = make_memory()
        device = GpuDevice(memory)
        lower = bytes(c for y in range(3) for x in range(3)
                      for c in (40 * x, 60 * y, 0, 255))
        memory.write(TEXTURE_ADDRESS, lower + bytes((20, 100, 0, 255)))
        self.assertTrue(device.set_texture_mips(TEXTURE_OFFSET, 3, 3, 2))
        self.assertTrue(device.set_texture_lod(128))
        self.assertTrue(device.set_wrap_axes(WRAP_MIRROR, WRAP_REPEAT))
        self.assertTrue(device.set_filter(FILTER_BILINEAR))
        # Positive reflected U and negative repeat V map each level
        # independently; the 1x1 mip is constant.
        put_vertices(memory, VERTEX_OFFSET, [(0, 0, 5, 768, 0xFFFFFF80, 256),
                                            (4, 0, 5, 768, 0xFFFFFF80, 512),
                                            (0, 4, 5, 768, 0xFFFFFF80, 768)])
        put_indices(memory, INDEX_OFFSET, [0, 1, 2])
        self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3))
        self.assertEqual(device.pixel(0, 0), 0xFF005032)
        self.assertEqual(device.depth[0], 5)
        # At the first quad pixel, lower U mirrors to texel zero and V
        # blends the last row at 1/4 weight with the first; mip mix is
        # (10,65,0,255). The upper level has a single texel on both axes.
        self.assertTrue(device.draw_textured_quad(8, 0, 6, 6))
        self.assertEqual(device.pixel(8, 0), 0xFF00410A)
        # Bad mode changes neither axis; rebinding and level selection retain
        # sampler state, while the legacy command resets both axes together.
        for pair in ((0, 4), (4, 0), (-1, 1), (True, 1), (0, 1.0)):
            self.assertFalse(device.set_wrap_axes(*pair))
            self.assertEqual((device.wrap_u, device.wrap_v), (2, WRAP_REPEAT))
        self.assertTrue(device.set_texture_level(1))
        self.assertTrue(device.set_texture(TEXTURE_OFFSET, 3, 3))
        self.assertEqual((device.wrap_u, device.wrap_v), (2, WRAP_REPEAT))
        self.assertTrue(device.set_wrap(0))
        self.assertEqual((device.wrap_u, device.wrap_v), (0, 0))
        self.assertFalse(device.set_wrap(2))

    def test_texture_wrap_modes(self):
        memory = make_memory()
        device = GpuDevice(memory)
        device.clear(0)
        red, blue = 0xFF0000FF, 0xFFFF0000
        write_texels(memory, TEXTURE_ADDRESS, 2, 1, [red, blue])
        self.assertTrue(device.set_texture(TEXTURE_OFFSET, 2, 1))
        self.assertTrue(device.set_filter(FILTER_BILINEAR))
        self.assertTrue(device.draw_textured_quad(0, 0, 4, 1))
        self.assertEqual(device.pixel(0, 0), red)        # clamped to texel 0
        self.assertEqual(device.pixel(3, 0), blue)       # clamped to texel 1
        self.assertTrue(device.set_wrap(WRAP_REPEAT))
        device.fill_rect(0, 0, 4, 1, 0)
        self.assertTrue(device.draw_textured_quad(0, 0, 4, 1))
        left = device.pixel(0, 0)
        self.assertNotEqual(left, red)
        self.assertGreater((left >> 16) & 0xFF, 0x20)    # wraps onto texel 1
        right = device.pixel(3, 0)
        self.assertNotEqual(right, blue)
        self.assertGreater(right & 0xFF, 0x20)           # wraps onto texel 0
        self.assertFalse(device.set_wrap(2))

    def test_textured_triangle_depth_and_culling(self):
        memory = make_memory()
        device = GpuDevice(memory)
        device.clear(0)
        write_texels(memory, TEXTURE_ADDRESS, 1, 1, [0xFF00FF00])
        self.assertTrue(device.set_texture(TEXTURE_OFFSET, 1, 1))
        near = [(0, 0, 10, 0, 0, 256), (8, 0, 10, 0, 0, 256), (0, 8, 10, 0, 0, 256)]
        far = [(0, 0, 20, 0, 0, 256), (8, 0, 20, 0, 0, 256), (0, 8, 20, 0, 0, 256)]
        put_vertices(memory, VERTEX_OFFSET, near)
        put_indices(memory, INDEX_OFFSET, [0, 1, 2])
        self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET,
                                                       INDEX_OFFSET, 3))
        self.assertEqual(device.pixel(1, 1), 0xFF00FF00)
        self.assertEqual(device.depth[1 * FRAMEBUFFER_WIDTH + 1], 10)
        put_vertices(memory, VERTEX_OFFSET, far)
        self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET,
                                                       INDEX_OFFSET, 3))
        self.assertEqual(device.depth[1 * FRAMEBUFFER_WIDTH + 1], 10)
        device.set_cull(CULL_BACK)
        put_vertices(memory, VERTEX_OFFSET,
                     [(0, 8, 1, 0, 0, 256), (8, 0, 1, 0, 0, 256),
                      (0, 0, 1, 0, 0, 256)])
        self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET,
                                                       INDEX_OFFSET, 3))
        self.assertEqual(device.depth[1 * FRAMEBUFFER_WIDTH + 1], 10)

    def test_textured_triangle_honours_read_only_depth_state(self):
        memory = make_memory()
        device = GpuDevice(memory)
        device.clear_depth(5)
        write_texels(memory, TEXTURE_ADDRESS, 1, 1, [0xFFAABBCC])
        put_vertices(memory, VERTEX_OFFSET, [(0, 0, 7, 0, 0, 256),
                                            (4, 0, 7, 0, 0, 256),
                                            (0, 4, 7, 0, 0, 256)])
        put_indices(memory, INDEX_OFFSET, [0, 1, 2])
        self.assertTrue(device.set_texture(TEXTURE_OFFSET, 1, 1))
        self.assertTrue(device.set_depth_state(4, 0))   # greater, no writes
        self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET,
                                                       INDEX_OFFSET, 3))
        self.assertEqual(device.pixel(0, 0), 0xFFAABBCC)
        self.assertEqual(device.depth[0], 5)
        device.clear(0)
        self.assertTrue(device.set_depth_state(1, 1))   # default less
        self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET,
                                                       INDEX_OFFSET, 3))
        self.assertEqual(device.pixel(0, 0), 0)
        self.assertEqual(device.depth[0], 5)

    def test_transparent_textured_fragment_does_not_change_stencil(self):
        memory = make_memory()
        device = GpuDevice(memory)
        write_texels(memory, TEXTURE_ADDRESS, 1, 1, [0x00AABBCC])
        put_vertices(memory, VERTEX_OFFSET, [(0, 0, 7, 0, 0, 256),
                                            (4, 0, 7, 0, 0, 256),
                                            (0, 4, 7, 0, 0, 256)])
        put_indices(memory, INDEX_OFFSET, [0, 1, 2])
        self.assertTrue(device.set_texture(TEXTURE_OFFSET, 1, 1))
        self.assertTrue(device.set_stencil_state(1, 7, 5, 255, 255, 0, 0, 2))
        self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET,
                                                       INDEX_OFFSET, 3))
        self.assertEqual((device.stencil[0], device.depth[0], device.pixel(0, 0)),
                         (0, DEPTH_MAX, 0))
        write_texels(memory, TEXTURE_ADDRESS, 1, 1, [0xFFAABBCC])
        self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET,
                                                       INDEX_OFFSET, 3))
        self.assertEqual((device.stencil[0], device.depth[0], device.pixel(0, 0)),
                         (5, 7, 0xFFAABBCC))

    def test_textured_triangles_reject_bad_buffers(self):
        memory = make_memory()
        device = GpuDevice(memory)
        device.clear(0)
        write_texels(memory, TEXTURE_ADDRESS, 1, 1, [0xFF112233])
        self.assertTrue(device.set_texture(TEXTURE_OFFSET, 1, 1))
        put_indices(memory, INDEX_OFFSET, [0, 1, 2])
        good = [(0, 0, 0, 0, 0, 256), (8, 0, 0, 0, 0, 256), (0, 8, 0, 0, 0, 256)]
        put_vertices(memory, VERTEX_OFFSET, good)
        self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET,
                                                       INDEX_OFFSET, 3))
        self.assertFalse(device.draw_textured_triangles(VERTEX_OFFSET,
                                                        INDEX_OFFSET, 4))
        self.assertFalse(device.draw_textured_triangles(VERTEX_OFFSET,
                                                        INDEX_OFFSET, 0))
        self.assertFalse(device.draw_textured_triangles(VERTEX_OFFSET,
                                                        0x7FFC, 3))
        put_vertices(memory, VERTEX_OFFSET,
                     [(0, 0, 0, 0, 0, 0)] + good[1:])
        self.assertFalse(device.draw_textured_triangles(VERTEX_OFFSET,
                                                        INDEX_OFFSET, 3))
        put_vertices(memory, VERTEX_OFFSET, good)
        put_indices(memory, INDEX_OFFSET, [0, 1, 9000])
        self.assertFalse(device.draw_textured_triangles(VERTEX_OFFSET,
                                                        INDEX_OFFSET, 3))

    def test_textured_triangle_command(self):
        memory = make_memory()
        device = GpuDevice(memory)
        device.clear(0)
        write_texels(memory, TEXTURE_ADDRESS, 1, 1, [0xFF112233])
        put_vertices(memory, VERTEX_OFFSET,
                     [(0, 0, 0, 0, 0, 256), (8, 0, 0, 0, 0, 256),
                      (0, 8, 0, 0, 0, 256)])
        put_indices(memory, INDEX_OFFSET, [0, 1, 2])
        write_commands(memory, [CMD_SET_TEXTURE, TEXTURE_OFFSET, 1, 1,
                                CMD_DRAW_TEXTURED_TRIANGLES, VERTEX_OFFSET,
                                INDEX_OFFSET, 3, CMD_END])
        self.assertEqual(device.submit(BUFFER, 9), 1)
        self.assertEqual(device.pixel(1, 1), 0xFF112233)
        write_commands(memory, [CMD_DRAW_TEXTURED_TRIANGLES, VERTEX_OFFSET,
                                INDEX_OFFSET])
        self.assertEqual(device.submit(BUFFER, 3), 0)
        write_commands(memory, [CMD_SET_WRAP, 3, CMD_END])
        self.assertEqual(device.submit(BUFFER, 3), 0)
        write_commands(memory, [CMD_SET_WRAP, WRAP_REPEAT, CMD_END])
        self.assertEqual(device.submit(BUFFER, 3), 1)


    def test_documented_sample_frame_is_reproducible(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "sample.png"
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "render_gpu_sample.py"),
                 str(output)],
                cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            rendered = output.read_bytes()
        committed = (ROOT / "docs" / "gpu-sample.png").read_bytes()
        self.assertEqual(rendered, committed)
        width, height, _pixels = decode_png(committed)
        self.assertEqual((width, height), (FRAMEBUFFER_WIDTH, FRAMEBUFFER_HEIGHT))


class GpuServiceTests(unittest.TestCase):
    def test_services_drive_the_device(self):
        memory = make_memory()
        device = GpuDevice(memory)
        services = gpu_services(device)
        write_commands(memory, [CMD_CLEAR, 0x55667788, CMD_END])
        submit = services[("gpu.dll", "SubmitCommands")]
        self.assertEqual(submit(BUFFER, 3), 1)
        self.assertEqual(services[("gpu.dll", "GetFenceValue")](), 0)
        self.assertEqual(device.pixel(0, 0), 0x55667788)


# mov rsi, buffer; write CLEAR/color/END; SubmitCommands(buffer, 3, 0);
# then return pixel (0, 0) from the framebuffer.
CODE = (
    "48 83 ec 28"                    # sub rsp, 0x28
    "48 be 00 01 00 00 fa 7f 00 00"  # mov rsi, 0x7ffa00000100
    "c7 06 01 00 00 00"              # mov dword [rsi], 1 (CLEAR)
    "c7 46 04 44 33 22 11"           # mov dword [rsi+4], 0x11223344
    "c7 46 08 ff ff ff ff"           # mov dword [rsi+8], END
    "48 89 f1"                       # mov rcx, rsi
    "ba 03 00 00 00"                 # mov edx, 3
    "45 31 c0"                       # xor r8d, r8d
    "ff 15 1d 01 00 00"              # call [IAT]
    "48 be 00 00 00 00 fa 7f 00 00"  # mov rsi, 0x7ffa00000000
    "8b 06"                          # mov eax, [rsi]
    "f4")


def make_gpu_pe(commands=None):
    """Build a fixture importing gpu.dll!SubmitCommands."""
    data = make_pe()
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x1100, 40)
    struct.pack_into("<IIIII", data, 0x300, 0x1140, 0, 0, 0x1170, 0x1150)
    struct.pack_into("<QQ", data, 0x340, 0x1180, 0)     # ILT at 0x1140
    struct.pack_into("<QQ", data, 0x350, 0x1180, 0)     # IAT at 0x1150
    data[0x370:0x378] = b"gpu.dll\0"
    struct.pack_into("<H", data, 0x380, 0)
    data[0x382:0x382 + 15] = b"SubmitCommands\0"
    if commands is None:
        code = bytes.fromhex(CODE)
    else:
        payload = struct.pack("<" + "I" * len(commands), *commands)
        # Leave room for code before the payload and imports after it.
        if len(payload) > 0xC0:
            raise ValueError("fixture command buffer overlaps the imports")
        data[0x240:0x240 + len(payload)] = payload
        code = (b"\x48\x83\xec\x28"                     # sub rsp, 0x28
                b"\x48\x8d\x0d" + struct.pack("<i", 0x1040 - 0x100B)
                + b"\xba" + struct.pack("<I", len(commands))  # mov edx, count
                + b"\x45\x31\xc0"                      # xor r8d, r8d
                + b"\xff\x15" + struct.pack("<i", 0x1150 - 0x1019)
                + b"\xf4")                              # hlt
    data[0x200:0x200 + len(code)] = code
    return data


class GpuRingTests(unittest.TestCase):
    """The command ring: a doorbell, two pointers and whole-command timing."""

    # Past the framebuffer, so a clear cannot overwrite the ring itself.
    RING = VRAM_BASE + 0x5000

    def build(self, words=64):
        memory = Memory()
        memory.map(VRAM_BASE, 0x8000, "rw")
        device = GpuDevice(memory)
        rings = []
        services = ring_services(device, rings)
        for name, callback in services.items():
            self.assertTrue(name[0] == "gpu.dll")
        return memory, device, rings, services

    @staticmethod
    def write(memory, ring, index, values):
        for offset, value in enumerate(values):
            memory.write(ring.address + ((index + offset) % ring.words) * 4,
                         value.to_bytes(4, "little"))

    def test_doorbell_runs_whole_commands_up_to_the_write_pointer(self):
        memory, device, rings, services = self.build()
        handle = services[("gpu.dll", "CreateRing")](self.RING, 64)
        self.assertEqual(handle, 1)
        ring = rings[0]
        self.write(memory, ring, 0, [CMD_CLEAR, 0x00FF0000, CMD_NOP])
        self.assertEqual(services[("gpu.dll", "SetWritePointer")](handle, 3), 1)
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 2)
        self.assertEqual(services[("gpu.dll", "GetReadPointer")](handle), 3)
        self.assertEqual(device.pixel(0, 0), 0x00FF0000)
        self.assertEqual(ring.commands, 2)

    def test_a_command_split_across_the_ring_end_waits(self):
        memory, device, rings, services = self.build()
        handle = services[("gpu.dll", "CreateRing")](self.RING, 16)
        ring = rings[0]
        ring.read_pointer = ring.write_pointer = 13
        # A six-word command split by the end of the ring: five words fit
        # (13..15, 0, 1) and the colour lands at 2.
        self.write(memory, ring, 13, [CMD_FILL_RECT, 0, 0, 2, 2])
        ring.write_pointer = 2
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual(ring.read_pointer, 13)
        self.write(memory, ring, 2, [0x0000FF00])
        ring.write_pointer = 3
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 1)
        self.assertEqual(ring.read_pointer, 3)
        self.assertEqual(device.pixel(1, 1), 0x0000FF00)

    def test_buffered_wave_waits_for_a_complete_ring_command(self):
        memory, device, rings, services = self.build(words=16)
        handle = services[("gpu.dll", "CreateRing")](self.RING, 16)
        ring = rings[0]
        ring.read_pointer = ring.write_pointer = 13
        output, data_offset = TEXTURE_OFFSET + 128, TEXTURE_OFFSET + 512
        wave = [0x34020082, 0xDC308000, 0x007D0001, 0xBF810000]
        write_commands(memory, wave, TEXTURE_ADDRESS)
        data = struct.pack("<32I", *range(1, 33))
        memory.write(VRAM_BASE + data_offset, data)
        self.write(memory, ring, 13, [CMD_RUN_WAVE32_BUFFER, TEXTURE_OFFSET,
                                      len(wave), output, data_offset])
        ring.write_pointer = 2
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual(ring.read_pointer, 13)
        self.assertEqual(memory.read(VRAM_BASE + output, 128), bytes(128))
        self.write(memory, ring, 2, [128])
        ring.write_pointer = 3
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 1)
        self.assertEqual(ring.read_pointer, 3)
        self.assertEqual(memory.read(VRAM_BASE + output, 128), data)

    def test_mutable_wave_ring_waits_for_complete_command(self):
        memory, device, rings, services = self.build(words=16)
        handle = services[("gpu.dll", "CreateRing")](self.RING, 16)
        ring = rings[0]
        ring.read_pointer = ring.write_pointer = 13
        data_offset = TEXTURE_OFFSET + 512
        wave = [0x34020082, 0xDC708000, 0x007D0001, 0xBF810000]
        write_commands(memory, wave, TEXTURE_ADDRESS)
        self.write(memory, ring, 13, [CMD_RUN_WAVE32_MUTABLE, TEXTURE_OFFSET,
                                      len(wave), data_offset])
        ring.write_pointer = 1
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual(ring.read_pointer, 13)
        self.assertEqual(memory.read(VRAM_BASE + data_offset, 128), bytes(128))
        self.write(memory, ring, 1, [128])
        ring.write_pointer = 2
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 1)
        self.assertEqual(ring.read_pointer, 2)
        self.assertEqual(memory.read(VRAM_BASE + data_offset, 128),
                         struct.pack("<32I", *range(32)))

    def test_depth_stencil_binding_ring_consumes_only_complete_valid_command(self):
        memory, device, rings, services = self.build()
        handle = services[("gpu.dll", "CreateRing")](self.RING, 16)
        ring = rings[0]
        ring.read_pointer = ring.write_pointer = 15
        self.write(memory, ring, 15, [CMD_SET_DEPTH_STENCIL_ATTACHMENT])
        ring.write_pointer = 0
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual(ring.read_pointer, 15)
        self.assertEqual(device.depth_stencil_attachment, 0)
        self.write(memory, ring, 0, [MAX_DEPTH_STENCIL_ATTACHMENTS])
        ring.write_pointer = 1
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual(ring.read_pointer, 15)
        self.assertEqual(device.depth_stencil_attachment, 0)
        self.write(memory, ring, 0, [2])
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 1)
        self.assertEqual(ring.read_pointer, 1)
        self.assertEqual(device.depth_stencil_attachment, 2)

    def test_mip_chain_and_level_commands_wait_for_complete_ring_words(self):
        memory, device, rings, services = self.build()
        handle = services[("gpu.dll", "CreateRing")](self.RING, 16)
        ring = rings[0]
        ring.read_pointer = ring.write_pointer = 14
        self.write(memory, ring, 14, [CMD_SET_TEXTURE_MIPS, TEXTURE_OFFSET])
        ring.write_pointer = 0
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertIsNone(device.texture)
        self.write(memory, ring, 0, [4, 4, 3, CMD_SET_TEXTURE_LEVEL])
        ring.write_pointer = 4
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 1)
        self.assertEqual(ring.read_pointer, 3)
        self.assertEqual(device.texture_level, 0)
        self.write(memory, ring, 4, [3])
        ring.write_pointer = 5
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual(ring.read_pointer, 3)
        self.write(memory, ring, 4, [2])
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 1)
        self.assertEqual(device.texture, (TEXTURE_OFFSET + 80, 1, 1, 4))

    def test_axis_wrap_ring_waits_for_both_valid_modes(self):
        memory, device, rings, services = self.build()
        handle = services[("gpu.dll", "CreateRing")](self.RING, 16)
        ring = rings[0]
        ring.read_pointer = ring.write_pointer = 15
        self.write(memory, ring, 15, [CMD_SET_WRAP_AXES, WRAP_MIRROR])
        ring.write_pointer = 1
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual(ring.read_pointer, 15)
        self.assertEqual((device.wrap_u, device.wrap_v), (0, 0))
        self.write(memory, ring, 1, [9])
        ring.write_pointer = 2
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual(ring.read_pointer, 15)
        self.assertEqual((device.wrap_u, device.wrap_v), (0, 0))
        self.write(memory, ring, 1, [1])
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 1)
        self.assertEqual(ring.read_pointer, 2)
        self.assertEqual((device.wrap_u, device.wrap_v), (2, 1))

    def test_fractional_lod_ring_waits_for_complete_valid_pair(self):
        memory, device, rings, services = self.build()
        self.assertTrue(device.set_texture_mips(TEXTURE_OFFSET, 2, 2, 2))
        handle = services[("gpu.dll", "CreateRing")](self.RING, 16)
        ring = rings[0]
        ring.read_pointer = ring.write_pointer = 15
        self.write(memory, ring, 15, [CMD_SET_TEXTURE_LOD])
        ring.write_pointer = 0
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual(ring.read_pointer, 15)
        self.write(memory, ring, 0, [257])
        ring.write_pointer = 1
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual(ring.read_pointer, 15)
        self.assertEqual(device.texture_lod_fraction, 0)
        self.write(memory, ring, 0, [128])
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 1)
        self.assertEqual(ring.read_pointer, 1)
        self.assertEqual(device.texture_lod_fraction, 128)

    def test_mip_generation_ring_waits_for_complete_valid_command(self):
        memory, device, rings, services = self.build()
        memory.write(TEXTURE_ADDRESS, bytes((4, 8, 16, 255)) * 4 + b"!" * 4)
        handle = services[("gpu.dll", "CreateRing")](self.RING, 16)
        ring = rings[0]
        ring.read_pointer = ring.write_pointer = 14
        self.write(memory, ring, 14, [CMD_GENERATE_TEXTURE_MIPS, TEXTURE_OFFSET])
        ring.write_pointer = 0
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual(ring.read_pointer, 14)
        self.write(memory, ring, 0, [2, 2, 3])
        ring.write_pointer = 3
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual(ring.read_pointer, 14)
        self.assertEqual(memory.read(TEXTURE_ADDRESS + 16, 4), b"!" * 4)
        self.write(memory, ring, 2, [2])
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 1)
        self.assertEqual(ring.read_pointer, 3)
        self.assertEqual(memory.read(TEXTURE_ADDRESS + 16, 4), bytes((4, 8, 16, 255)))

    def test_colour_copy_ring_waits_for_complete_valid_rectangle(self):
        memory, device, rings, services = self.build()
        handle = services[("gpu.dll", "CreateRing")](self.RING, 16)
        ring = rings[0]
        size = FRAMEBUFFER_WIDTH * FRAMEBUFFER_HEIGHT * 4
        memory.write(VRAM_BASE + size, struct.pack("<I", 0x00123456))
        ring.read_pointer = ring.write_pointer = 12
        self.write(memory, ring, 12, [CMD_COPY_COLOR_RECT, size, 0, 0])
        ring.write_pointer = 0
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual(ring.read_pointer, 12)
        self.write(memory, ring, 0, [0, 0, 1, 65])
        ring.write_pointer = 4
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual(ring.read_pointer, 12)
        self.assertEqual(device.pixel(0, 0), 0)
        self.write(memory, ring, 3, [1])
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 1)
        self.assertEqual(ring.read_pointer, 4)
        self.assertEqual(device.pixel(0, 0), 0x00123456)

    def test_depth_stencil_export_ring_waits_for_complete_valid_command(self):
        memory, device, rings, services = self.build()
        size = DEPTH_STENCIL_READBACK_BYTES
        output = 0x10000
        memory.map(VRAM_BASE + output, size, "rw")
        device.clear_depth(9)
        device.clear_stencil(17)
        handle = services[("gpu.dll", "CreateRing")](self.RING, 16)
        ring = rings[0]
        ring.read_pointer = ring.write_pointer = 15
        self.write(memory, ring, 15, [CMD_READ_DEPTH_STENCIL])
        ring.write_pointer = 0
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual(ring.read_pointer, 15)
        self.write(memory, ring, 0, [output + 1])
        ring.write_pointer = 1
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual(ring.read_pointer, 15)
        self.assertEqual(memory.read(VRAM_BASE + output, size), bytes(size))
        self.write(memory, ring, 0, [output])
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 1)
        self.assertEqual(ring.read_pointer, 1)
        self.assertEqual(memory.read(VRAM_BASE + output, size),
                         struct.pack("<II", 9, 17) * (size // 8))

    def test_an_unknown_command_stops_the_ring_without_consuming_it(self):
        memory, device, rings, services = self.build()
        handle = services[("gpu.dll", "CreateRing")](self.RING, 32)
        ring = rings[0]
        self.write(memory, ring, 0, [CMD_NOP, 0xDEADBEEF])
        ring.write_pointer = 2
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 1)
        self.assertEqual(ring.read_pointer, 1)
        # Still stuck on the unknown word, and it is not silently dropped.
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual(ring.read_pointer, 1)

    def test_bad_ring_parameters_are_refused(self):
        memory, device, rings, services = self.build()
        create = services[("gpu.dll", "CreateRing")]
        self.assertEqual(create(self.RING, 0), 0)
        self.assertEqual(create(self.RING, 100000), 0)
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](7), 0)
        self.assertEqual(services[("gpu.dll", "SetWritePointer")](7, 1), 0)


class GpuRunnerTests(unittest.TestCase):
    def test_imported_submit_commands_runs_the_device(self):
        cpu = create_pe_cpu(parse_pe(make_gpu_pe()), return_from_entry=True, gpu=True)
        cpu.run(max_steps=500)
        self.assertIsNotNone(cpu.gpu)
        self.assertEqual(cpu.gpu.fence, 0)
        self.assertEqual(cpu.regs["rax"], 0x11223344)
        self.assertEqual(cpu.gpu.pixel(FRAMEBUFFER_WIDTH - 1,
                                       FRAMEBUFFER_HEIGHT - 1), 0x11223344)

    def test_cli_writes_the_framebuffer_png(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gpu.exe"
            path.write_bytes(make_gpu_pe())
            image = Path(directory) / "frame.png"
            result = run_cli("run-pe", str(path), "--gpu",
                             "--framebuffer", str(image))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Framebuffer:", result.stdout)
            width, height, pixels = decode_png(image.read_bytes())
        self.assertEqual((width, height), (FRAMEBUFFER_WIDTH, FRAMEBUFFER_HEIGHT))
        self.assertEqual(pixels[:4], b"\x44\x33\x22\x11")
        self.assertEqual(pixels[-4:], b"\x44\x33\x22\x11")

    def test_cli_renders_a_depth_only_prepass(self):
        commands = [CMD_CLEAR, 0xFF000000,
                    CMD_SET_COLOR_MASK, 0,
                    CMD_DRAW_TRIANGLE_Z, 0, 0, 10, 4, 0, 10, 0, 4, 10, 0xFF0000FF,
                    CMD_SET_COLOR_MASK, 0xF,
                    CMD_DRAW_TRIANGLE_Z, 0, 0, 20, 8, 0, 20, 0, 8, 20, 0xFF00FF00,
                    CMD_END]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prepass.exe"
            path.write_bytes(make_gpu_pe(commands))
            output = Path(directory) / "frame.png"
            result = run_cli("run-pe", str(path), "--gpu",
                             "--framebuffer", str(output))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("RAX: 1", result.stdout.splitlines())
            width, height, pixels = decode_png(output.read_bytes())
        self.assertEqual((width, height), (FRAMEBUFFER_WIDTH, FRAMEBUFFER_HEIGHT))
        self.assertEqual(pixels[:4], b"\x00\x00\x00\xff")
        self.assertEqual(pixels[16:20], b"\x00\xff\x00\xff")
        self.assertEqual(pixels[-4:], b"\x00\x00\x00\xff")

    def test_guest_dispatches_scalar_code_that_produces_a_texel(self):
        output = TEXTURE_OFFSET + 32
        # -1 is less than zero signed but not unsigned.
        shader = [0xBF0480C1, 0x850080FF, 0xFF000040,
                  0xBF0A80C1, 0x85000080, 0x80008200, 0xBF810000]
        commands = [CMD_RUN_SCALAR, TEXTURE_OFFSET, len(shader), output,
                    CMD_SET_TEXTURE, output, 1, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 1, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        write_commands(cpu.memory, shader, TEXTURE_ADDRESS)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual(cpu.memory.read(VRAM_BASE + output, 4), b"\x42\x00\x00\xff")
        self.assertEqual(cpu.gpu.pixel(0, 0), 0xFF000042)

    def test_guest_packs_rgba_channels_with_scalar_masks_and_shifts(self):
        output = TEXTURE_OFFSET + 64
        # Compose opaque RGBA from separate 8-bit channels; clear red's high bits.
        shader = [0xBE8003FF, 0xFFFFFF42, 0x8700FF00, 0xFF,
                  0xBE8103FF, 0xC8, 0x8F018801, 0x88000100,
                  0xBE8103FF, 0x5E, 0x8F019001, 0x88000100,
                  0x8800FF00, 0xFF000000, 0xBF810000]
        commands = [CMD_RUN_SCALAR, TEXTURE_OFFSET, len(shader), output,
                    CMD_SET_TEXTURE, output, 1, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 1, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        write_commands(cpu.memory, shader, TEXTURE_ADDRESS)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual(cpu.memory.read(VRAM_BASE + output, 4), b"\x42\xc8\x5e\xff")
        self.assertEqual(cpu.gpu.pixel(0, 0), 0xFF5EC842)

    def test_guest_draws_all_wave32_lanes_as_a_texture(self):
        output = TEXTURE_OFFSET + 16
        wave = [0x7E0202FF, 0xFF000040, 0x4A000300, 0xBF810000]
        commands = [CMD_RUN_WAVE32, TEXTURE_OFFSET, len(wave), output,
                    CMD_SET_TEXTURE, output, 32, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 32, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        write_commands(cpu.memory, wave, TEXTURE_ADDRESS)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        expected = [0xFF000040 + lane for lane in range(32)]
        self.assertEqual(cpu.memory.read(VRAM_BASE + output, 128),
                         struct.pack("<32I", *expected))
        self.assertEqual([cpu.gpu.pixel(x, 0) for x in range(32)], expected)

    def test_guest_draws_vector_predicates_as_two_colors(self):
        output = TEXTURE_OFFSET + 32
        # The first sixteen lanes satisfy v0 < 16 and select v2 rather than v1.
        wave = [0x7E0202FF, 0xFF0000FF, 0x7E0402FF, 0xFF00FF00,
                0x7E060290, 0x7D820700, 0x02000501, 0xBF810000]
        commands = [CMD_RUN_WAVE32, TEXTURE_OFFSET, len(wave), output,
                    CMD_SET_TEXTURE, output, 32, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 32, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        write_commands(cpu.memory, wave, TEXTURE_ADDRESS)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual([cpu.gpu.pixel(x, 0) for x in range(32)],
                         [0xFF00FF00] * 16 + [0xFF0000FF] * 16)

    def test_guest_draws_masked_writes_without_losing_other_lanes(self):
        output = TEXTURE_OFFSET + 48
        # Compare indices in v0, then let both masked colors be written to
        # v0 while the opposite half retains its previous value.
        wave = [0x7E020290, 0x7DA20300, 0x7E0002FF, 0xFF0000FF,
                0xBEFE03FF, 0xFFFF0000, 0x7E0002FF, 0xFFFF0000, 0xBF810000]
        commands = [CMD_RUN_WAVE32, TEXTURE_OFFSET, len(wave), output,
                    CMD_SET_TEXTURE, output, 32, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 32, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        write_commands(cpu.memory, wave, TEXTURE_ADDRESS)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual([cpu.gpu.pixel(x, 0) for x in range(32)],
                         [0xFF0000FF] * 16 + [0xFFFF0000] * 16)

    def test_guest_saves_flips_and_restores_a_shader_execution_mask(self):
        output = TEXTURE_OFFSET + 48
        # Compare indices; save and narrow EXEC for the first half, flip it
        # against saved EXEC for the other half, then resume all lanes.
        wave = [0x7E020290, 0x7D820300, 0xBE803C6A,
                0x7E0002FF, 0xFF000010, 0xBE813E00,
                0x7E0002FF, 0xFF002000, 0xBEFE0300, 0x4A000081, 0xBF810000]
        commands = [CMD_RUN_WAVE32, TEXTURE_OFFSET, len(wave), output,
                    CMD_SET_TEXTURE, output, 32, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 32, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        write_commands(cpu.memory, wave, TEXTURE_ADDRESS)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual([cpu.gpu.pixel(x, 0) for x in range(32)],
                         [0xFF000011] * 16 + [0xFF002001] * 16)

    def test_guest_draws_a_wave_loop_with_per_lane_exit(self):
        output = TEXTURE_OFFSET + 48
        # The loop drops lanes as their counters reach zero. Each lane
        # increments the color exactly as many times as its initial counter.
        wave = [0x7E020300, 0x7E0002FF, 0xFF000000, 0x7DAA0280, 0xBF880003,
                0x4A000081, 0x4A0202C1, 0xBF89FFFB, 0xBF810000]
        commands = [CMD_RUN_WAVE32, TEXTURE_OFFSET, len(wave), output,
                    CMD_SET_TEXTURE, output, 32, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 32, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        write_commands(cpu.memory, wave, TEXTURE_ADDRESS)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual([cpu.gpu.pixel(x, 0) for x in range(32)],
                         [0xFF000000 + lane for lane in range(32)])

    def test_guest_broadcasts_the_first_active_lanes_value(self):
        output = TEXTURE_OFFSET + 48
        # The first active lane is 8. Its value biases every output once
        # EXEC has been restored; no immediate encodes that bias.
        wave = [0xBEFE03FF, 0x80000100, 0x7E000500, 0xBEFE03C1,
                0x4A000000, 0x7E0202FF, 0xFF000000, 0x4A000300, 0xBF810000]
        commands = [CMD_RUN_WAVE32, TEXTURE_OFFSET, len(wave), output,
                    CMD_SET_TEXTURE, output, 32, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 32, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        write_commands(cpu.memory, wave, TEXTURE_ADDRESS)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual([cpu.gpu.pixel(x, 0) for x in range(32)],
                         [0xFF000008 + lane for lane in range(32)])

    def test_guest_packs_two_independent_channels_per_wave_lane(self):
        output = TEXTURE_OFFSET + 32
        # The low three lane-index bits make green; the remaining two make blue.
        wave = [0x36020087, 0x34020288, 0x2C040083, 0x34040490,
                0x38000501, 0x380000FF, 0xFF000008, 0xBF810000]
        commands = [CMD_RUN_WAVE32, TEXTURE_OFFSET, len(wave), output,
                    CMD_SET_TEXTURE, output, 32, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 32, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        write_commands(cpu.memory, wave, TEXTURE_ADDRESS)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual([cpu.gpu.pixel(x, 0) for x in range(32)],
                         [0xFF000008 | ((x & 7) << 8) | ((x >> 3) << 16)
                          for x in range(32)])

    def test_guest_draws_a_clipped_integer_gradient(self):
        output = TEXTURE_OFFSET + 32
        # Bias the lane index, clamp negative values to zero and cap at 16.
        wave = [0x4E000088, 0x24000080, 0x26000090,
                0x380000FF, 0xFF000000, 0xBF810000]
        commands = [CMD_RUN_WAVE32, TEXTURE_OFFSET, len(wave), output,
                    CMD_SET_TEXTURE, output, 32, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 32, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        write_commands(cpu.memory, wave, TEXTURE_ADDRESS)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual([cpu.gpu.pixel(x, 0) for x in range(32)],
                         [0xFF000000 | min(16, max(0, x - 8)) for x in range(32)])

    def test_guest_selects_colors_from_a_float_threshold(self):
        output = TEXTURE_OFFSET + 48
        # Float coordinates equal lane / 2. Compare 7.5 < coordinate;
        # choose red for the lower half and blue for the upper half.
        wave = [0x7E060D00, 0x100606F0, 0x7C0206FF, 0x40F00000,
                0x7E0202FF, 0xFF0000FF, 0x7E0402FF, 0xFFFF0000,
                0x02000501, 0xBF810000]
        commands = [CMD_RUN_WAVE32, TEXTURE_OFFSET, len(wave), output,
                    CMD_SET_TEXTURE, output, 32, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 32, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        write_commands(cpu.memory, wave, TEXTURE_ADDRESS)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        expected = [0xFF0000FF] * 16 + [0xFFFF0000] * 16
        self.assertEqual(cpu.memory.read(VRAM_BASE + output, 128),
                         struct.pack("<32I", *expected))
        self.assertEqual([cpu.gpu.pixel(x, 0) for x in range(32)], expected)

    def test_guest_reverses_a_gradient_through_local_data_share(self):
        output = TEXTURE_OFFSET + 64
        wave = [0x34020082, 0xD8340100, 0x00000001, 0xBF8CC07F,
                0x4C02009F, 0x34020282, 0xD8D80100, 0x00000001,
                0xBF8CC07F, 0x380000FF, 0xFF000000, 0xBF810000]
        commands = [CMD_RUN_WAVE32, TEXTURE_OFFSET, len(wave), output,
                    CMD_SET_TEXTURE, output, 32, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 32, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        write_commands(cpu.memory, wave, TEXTURE_ADDRESS)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        expected = [0xFF000000 | (31 - x) for x in range(32)]
        self.assertEqual(cpu.memory.read(VRAM_BASE + output, 128),
                         struct.pack("<32I", *expected))
        self.assertEqual([cpu.gpu.pixel(x, 0) for x in range(32)], expected)

    def test_guest_packs_texels_with_mixed_width_local_stores(self):
        output = TEXTURE_OFFSET + 128
        # A dword lays down the base color. A byte changes red and a
        # halfword changes blue/alpha, at the same per-lane LDS address.
        wave = [0x34020082, 0x7E0402FF, 0xFF112200,
                0xD8340100, 0x00000201,
                0x4C04009F, 0xD8780100, 0x00000201,
                0x4A0400FF, 0x0000FF00, 0xD87C0102, 0x00000201,
                0xBF8CC07F, 0xD8D80100, 0x00000001,
                0xBF8CC07F, 0xBF810000]
        commands = [CMD_RUN_WAVE32, TEXTURE_OFFSET, len(wave), output,
                    CMD_SET_TEXTURE, output, 32, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 32, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        write_commands(cpu.memory, wave, TEXTURE_ADDRESS)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        expected = [0xFF002200 | (x << 16) | (31 - x) for x in range(32)]
        self.assertEqual(cpu.memory.read(VRAM_BASE + output, 128),
                         struct.pack("<32I", *expected))
        self.assertEqual([cpu.gpu.pixel(x, 0) for x in range(32)], expected)

    def test_guest_draws_texels_loaded_from_a_global_vram_window(self):
        output, data_offset = TEXTURE_OFFSET + 128, TEXTURE_OFFSET + 512
        # Reverse the lane index, convert to a byte address, then load
        # data from the bound input rather than constructing literal texels.
        wave = [0x4C02009F, 0x34020282, 0xDC308000, 0x007D0001,
                0xBF8C3F70, 0xBF810000]
        commands = [CMD_RUN_WAVE32_BUFFER, TEXTURE_OFFSET, len(wave),
                    output, data_offset, 128,
                    CMD_SET_TEXTURE, output, 32, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 32, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        write_commands(cpu.memory, wave, TEXTURE_ADDRESS)
        colors = [0xFF000000 | (x << 8) | ((x * 7) & 255) for x in range(32)]
        data = struct.pack("<32I", *colors)
        cpu.memory.write(VRAM_BASE + data_offset, data)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        expected = list(reversed(colors))
        self.assertEqual(cpu.memory.read(VRAM_BASE + output, 128), struct.pack("<32I", *expected))
        self.assertEqual(cpu.memory.read(VRAM_BASE + data_offset, 128), data)
        self.assertEqual([cpu.gpu.pixel(x, 0) for x in range(32)], expected)

    def test_guest_draws_texels_from_packed_global_byte_and_halfword_inputs(self):
        output, data_offset = TEXTURE_OFFSET + 128, TEXTURE_OFFSET + 512
        # A packed record contains RG in its first two bytes and B next.
        # Read RG into v0 and B into v3, then insert B and a fixed alpha.
        wave = [0x34020082, 0xDC288000, 0x007D0001,
                0xDC208002, 0x037D0001, 0xBF8C3F70,
                0x34060690, 0x38000700, 0x380000FF, 0xFF000000,
                0xBF810000]
        commands = [CMD_RUN_WAVE32_BUFFER, TEXTURE_OFFSET, len(wave),
                    output, data_offset, 128,
                    CMD_SET_TEXTURE, output, 32, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 32, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        write_commands(cpu.memory, wave, TEXTURE_ADDRESS)
        colors = [0xFF000000 | ((x + 128) << 16) | ((31 - x) << 8) | (x * 7)
                  for x in range(32)]
        data = struct.pack("<32I", *(color & 0x00FFFFFF for color in colors))
        cpu.memory.write(VRAM_BASE + data_offset, data)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual(cpu.memory.read(VRAM_BASE + output, 128),
                         struct.pack("<32I", *colors))
        self.assertEqual(cpu.memory.read(VRAM_BASE + data_offset, 128), data)
        self.assertEqual([cpu.gpu.pixel(x, 0) for x in range(32)], colors)

    def test_guest_combines_colors_from_two_dword_global_records(self):
        output, data_offset = TEXTURE_OFFSET + 128, TEXTURE_OFFSET + 512
        # Each lane loads two dwords into v0:v1, including the low
        # address register as a destination. OR their channels together.
        wave = [0x34020083, 0xDC348000, 0x007D0001, 0xBF8C3F70,
                0x38000300, 0xBF810000]
        commands = [CMD_RUN_WAVE32_BUFFER, TEXTURE_OFFSET, len(wave),
                    output, data_offset, 256,
                    CMD_SET_TEXTURE, output, 32, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 32, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        write_commands(cpu.memory, wave, TEXTURE_ADDRESS)
        colors = [0xFF000000 | (x << 16) | (31 - x) for x in range(32)]
        data = b"".join(struct.pack("<II", c & 0xFFFF, c & 0xFFFF0000)
                        for c in colors)
        cpu.memory.write(VRAM_BASE + data_offset, data)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual(cpu.memory.read(VRAM_BASE + output, 128),
                         struct.pack("<32I", *colors))
        self.assertEqual(cpu.memory.read(VRAM_BASE + data_offset, 256), data)
        self.assertEqual([cpu.gpu.pixel(x, 0) for x in range(32)], colors)

    def test_guest_draws_a_texture_written_by_global_store(self):
        data_offset = TEXTURE_OFFSET + 512
        # v1 = lane * 4; v0 = opaque red ramp. Store directly to the
        # explicitly bound mutable data, then draw from that same span.
        wave = [0x34020082, 0x380000FF, 0xFF000000,
                0xDC708000, 0x007D0001, 0xBF8C3F70, 0xBF810000]
        commands = [CMD_RUN_WAVE32_MUTABLE, TEXTURE_OFFSET, len(wave),
                    data_offset, 128, CMD_SET_TEXTURE, data_offset, 32, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 32, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        write_commands(cpu.memory, wave, TEXTURE_ADDRESS)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        expected = [0xFF000000 | lane for lane in range(32)]
        self.assertEqual(cpu.memory.read(VRAM_BASE + data_offset, 128),
                         struct.pack("<32I", *expected))
        self.assertEqual([cpu.gpu.pixel(x, 0) for x in range(32)], expected)

    def test_guest_draws_a_texture_written_by_mixed_width_global_stores(self):
        data_offset = TEXTURE_OFFSET + 512
        # Write base color, then replace red and blue/alpha with narrow
        # stores to the same packed record.
        wave = [0x34020082, 0x7E0602FF, 0xFF112200,
                0xDC708000, 0x007D0301,
                0x4C06009F, 0xDC608000, 0x007D0301,
                0x4A0600FF, 0x0000FF00, 0xDC688002, 0x007D0301,
                0xBF8C3F70, 0xBF810000]
        commands = [CMD_RUN_WAVE32_MUTABLE, TEXTURE_OFFSET, len(wave),
                    data_offset, 128, CMD_SET_TEXTURE, data_offset, 32, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 32, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        write_commands(cpu.memory, wave, TEXTURE_ADDRESS)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        expected = [0xFF002200 | (x << 16) | (31 - x) for x in range(32)]
        self.assertEqual(cpu.memory.read(VRAM_BASE + data_offset, 128),
                         struct.pack("<32I", *expected))
        self.assertEqual([cpu.gpu.pixel(x, 0) for x in range(32)], expected)

    def test_guest_draws_two_texels_per_lane_from_multi_dword_global_stores(self):
        data_offset = TEXTURE_OFFSET + 512
        # Build two texels per lane, with red or green in alternating
        # pixels. Store the two consecutive dwords directly into VRAM.
        wave = [0x34020083, 0x380600FF, 0xFF000000,
                0x34080088, 0x380808FF, 0xFF000000,
                0xDC748000, 0x007D0301, 0xBF8C3F70, 0xBF810000]
        commands = [CMD_RUN_WAVE32_MUTABLE, TEXTURE_OFFSET, len(wave),
                    data_offset, 256, CMD_SET_TEXTURE, data_offset, 64, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 64, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        write_commands(cpu.memory, wave, TEXTURE_ADDRESS)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        expected = [color for lane in range(32)
                    for color in (0xFF000000 | lane, 0xFF000000 | (lane << 8))]
        self.assertEqual(cpu.memory.read(VRAM_BASE + data_offset, 256),
                         struct.pack("<64I", *expected))
        self.assertEqual([cpu.gpu.pixel(x, 0) for x in range(64)], expected)

    def test_guest_draws_a_float_scaled_gradient(self):
        output = TEXTURE_OFFSET + 32
        # Convert lane IDs to FP32, scale, bias, convert to integer red.
        wave = [0x7E000D00, 0x100000F0, 0x060000F2, 0x7E000F00,
                0x380000FF, 0xFF000000, 0xBF810000]
        commands = [CMD_RUN_WAVE32, TEXTURE_OFFSET, len(wave), output,
                    CMD_SET_TEXTURE, output, 32, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 32, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        write_commands(cpu.memory, wave, TEXTURE_ADDRESS)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        expected = [0xFF000000 | (1 + x // 2) for x in range(32)]
        self.assertEqual(cpu.memory.read(VRAM_BASE + output, 128),
                         struct.pack("<32I", *expected))
        self.assertEqual([cpu.gpu.pixel(x, 0) for x in range(32)], expected)

    def test_cli_samples_a_padded_texture_view_of_an_offscreen_target(self):
        width, height = FRAMEBUFFER_WIDTH, FRAMEBUFFER_HEIGHT
        target = width * height * 4
        commands = [CMD_SET_RENDER_TARGET, target, CMD_CLEAR, 0xFF112233,
                    CMD_FILL_RECT, 0, 0, 2, 1, 0xFF0000FF,
                    CMD_FILL_RECT, 0, 1, 2, 1, 0xFFFF0000,
                    CMD_SET_RENDER_TARGET, 0,
                    CMD_SET_TEXTURE_PITCH, target, 2, 2, width * 4,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 2, 2, CMD_END]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "padded.exe"
            path.write_bytes(make_gpu_pe(commands))
            output = Path(directory) / "frame.png"
            result = run_cli("run-pe", str(path), "--gpu",
                             "--framebuffer", str(output))
            self.assertEqual(result.returncode, 0, result.stderr)
            actual_width, actual_height, pixels = decode_png(output.read_bytes())
        self.assertEqual((actual_width, actual_height), (width, height))
        self.assertEqual(pixels[:8], b"\xff\x00\x00\xff" * 2)
        self.assertEqual(pixels[width * 4:width * 4 + 8], b"\x00\x00\xff\xff" * 2)

    def test_guest_generates_and_draws_lower_mip_levels(self):
        commands = [CMD_GENERATE_TEXTURE_MIPS, TEXTURE_OFFSET, 5, 3, 3,
                    CMD_SET_TEXTURE_MIPS, TEXTURE_OFFSET, 5, 3, 3,
                    CMD_SET_TEXTURE_LEVEL, 1, CMD_DRAW_TEXTURED_QUAD, 0, 0, 2, 1,
                    CMD_SET_TEXTURE_LEVEL, 2, CMD_DRAW_TEXTURED_QUAD, 2, 0, 1, 1,
                    CMD_FENCE, 29, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        base = bytes(channel for y in range(3) for x in range(5)
                     for channel in (x * 10, y * 60, x * 10 + y * 10, 255))
        cpu.memory.write(TEXTURE_ADDRESS, base + b"!" * 12)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        expected = bytes((8, 60, 18, 255, 32, 60, 42, 255, 20, 60, 30, 255))
        self.assertEqual(cpu.gpu.present()[:12], expected)
        self.assertEqual(cpu.memory.read(TEXTURE_ADDRESS, 72), base + expected)
        self.assertEqual(cpu.gpu.fence, 29)

    def test_guest_draws_two_mixed_axis_wrap_quads(self):
        commands = [CMD_SET_TEXTURE, TEXTURE_OFFSET, 2, 2,
                    CMD_SET_FILTER, FILTER_BILINEAR,
                    CMD_SET_WRAP_AXES, WRAP_REPEAT, WRAP_MIRROR, CMD_DRAW_TEXTURED_QUAD, 0, 0, 4, 4,
                    CMD_SET_WRAP_AXES, WRAP_MIRROR, WRAP_REPEAT, CMD_DRAW_TEXTURED_QUAD, 4, 0, 4, 4,
                    CMD_SET_WRAP, 0, CMD_DRAW_TEXTURED_QUAD, 8, 0, 4, 4,
                    CMD_FENCE, 35, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)), return_from_entry=True, gpu=True)
        cpu.memory.write(TEXTURE_ADDRESS,
                         bytes(c for y in range(2) for x in range(2)
                               for c in (40 * x, 80 * y, 0, 255)))
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual(cpu.gpu.fence, 35)
        self.assertEqual(cpu.gpu.pixel(0, 0), 0xFF00000A)
        self.assertEqual(cpu.gpu.pixel(4, 0), 0xFF001400)
        self.assertEqual(cpu.gpu.pixel(8, 0), 0xFF000000)
        self.assertEqual(cpu.gpu.pixel(3, 3), 0xFF00501E)
        self.assertEqual(cpu.gpu.pixel(7, 3), 0xFF003C28)

    def test_guest_draws_fractional_and_integral_mip_levels(self):
        commands = [CMD_SET_TEXTURE_MIPS, TEXTURE_OFFSET, 4, 4, 3,
                    CMD_SET_FILTER, FILTER_BILINEAR,
                    CMD_SET_TEXTURE_LOD, 128, CMD_DRAW_TEXTURED_QUAD, 0, 0, 2, 1,
                    CMD_SET_TEXTURE_LOD, 384, CMD_DRAW_TEXTURED_QUAD, 2, 0, 2, 1,
                    CMD_SET_TEXTURE_LEVEL, 2, CMD_DRAW_TEXTURED_QUAD, 4, 0, 2, 1,
                    CMD_FENCE, 34, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        write_texels(cpu.memory, TEXTURE_ADDRESS, 4, 4, [0xFF0000FF] * 16)
        write_texels(cpu.memory, TEXTURE_ADDRESS + 64, 2, 2, [0xFF00FF00] * 4)
        write_texels(cpu.memory, TEXTURE_ADDRESS + 80, 1, 1, [0xFFFF0000])
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual(cpu.gpu.present()[:24],
                         bytes((128, 128, 0, 255)) * 2
                         + bytes((0, 128, 128, 255)) * 2
                         + bytes((0, 0, 255, 255)) * 2)
        self.assertEqual(cpu.gpu.fence, 34)

    def test_guest_draws_three_explicit_mip_levels(self):
        commands = [CMD_SET_TEXTURE_MIPS, TEXTURE_OFFSET, 4, 4, 3,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 2, 1,
                    CMD_SET_TEXTURE_LEVEL, 1, CMD_DRAW_TEXTURED_QUAD, 2, 0, 2, 1,
                    CMD_SET_TEXTURE_LEVEL, 2, CMD_DRAW_TEXTURED_QUAD, 4, 0, 2, 1,
                    CMD_SET_TEXTURE_LEVEL, 0, CMD_DRAW_TEXTURED_QUAD, 6, 0, 2, 1,
                    CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        write_texels(cpu.memory, TEXTURE_ADDRESS, 4, 4, [0xFF0000FF] * 16)
        write_texels(cpu.memory, TEXTURE_ADDRESS + 64, 2, 2, [0xFF00FF00] * 4)
        write_texels(cpu.memory, TEXTURE_ADDRESS + 80, 1, 1, [0xFFFF0000])
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual(cpu.gpu.present()[:32],
                         b"\xff\x00\x00\xff" * 2 + b"\x00\xff\x00\xff" * 2
                         + b"\x00\x00\xff\xff" * 2 + b"\xff\x00\x00\xff" * 2)

    def test_guest_wave_reads_a_rasterized_depth_stencil_snapshot(self):
        data_offset, output = 0x10000, TEXTURE_OFFSET + 128
        # One lane per eight-byte record. Combine depth and zero-extended
        # stencil as a colour to visualize the private planes in a new pass.
        wave = [0x34020083, 0xDC348000, 0x007D0001, 0xBF8C3F70,
                0x38000300, 0xBF810000]
        commands = [CMD_CLEAR_DEPTH, 0xFF002000, CMD_CLEAR_STENCIL, 3,
                    CMD_SET_STENCIL_STATE, 1, 7, 9, 255, 255, 0, 0, 2,
                    CMD_DRAW_TRIANGLE_Z, 0, 0, 0xFF001000,
                    16, 0, 0xFF001000, 0, 64, 0xFF001000, 0,
                    CMD_READ_DEPTH_STENCIL, data_offset,
                    CMD_CLEAR_DEPTH, DEPTH_MAX, CMD_CLEAR_STENCIL, 0,
                    CMD_RUN_WAVE32_BUFFER, TEXTURE_OFFSET, len(wave), output,
                    data_offset, DEPTH_STENCIL_READBACK_BYTES,
                    CMD_SET_TEXTURE, output, 32, 1,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 32, 1, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        write_commands(cpu.memory, wave, TEXTURE_ADDRESS)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        expected = [0xFF001009] * 16 + [0xFF002003] * 16
        self.assertEqual(cpu.memory.read(VRAM_BASE + output, 128),
                         struct.pack("<32I", *expected))
        self.assertEqual([cpu.gpu.pixel(x, 0) for x in range(32)], expected)
        self.assertEqual((cpu.gpu.depth[0], cpu.gpu.stencil[0]), (DEPTH_MAX, 0))

    def test_guest_two_colour_passes_retain_separate_depth_and_stencil(self):
        target = FRAMEBUFFER_WIDTH * FRAMEBUFFER_HEIGHT * 4
        def triangle(depth, colour):
            return [CMD_DRAW_TRIANGLE_Z, 0, 0, depth, 4, 0, depth,
                    0, 4, depth, colour]
        commands = [*triangle(5, 0xFF0000FF), CMD_CLEAR_STENCIL, 9,
                    CMD_SET_RENDER_TARGET, target,
                    CMD_SET_DEPTH_STENCIL_ATTACHMENT, 1,
                    *triangle(7, 0xFFFF0000), CMD_CLEAR_STENCIL, 3,
                    CMD_SET_RENDER_TARGET, 0, CMD_SET_DEPTH_STENCIL_ATTACHMENT, 0,
                    *triangle(6, 0xFF00FF00), CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual(cpu.gpu.pixel(0, 0), 0xFF0000FF) # depth 6 failed
        self.assertEqual(cpu.gpu.present()[:4], b"\xff\x00\x00\xff")
        self.assertEqual(cpu.memory.read(VRAM_BASE + target, 4), b"\x00\x00\xff\xff")
        self.assertEqual((cpu.gpu.depth[0], cpu.gpu.stencil[0]), (5, 9))
        self.assertTrue(cpu.gpu.set_depth_stencil_attachment(1))
        self.assertEqual((cpu.gpu.depth[0], cpu.gpu.stencil[0]), (7, 3))

    def test_guest_copies_an_offscreen_subrectangle_to_the_display(self):
        size = FRAMEBUFFER_WIDTH * FRAMEBUFFER_HEIGHT * 4
        commands = [CMD_CLEAR, 0xFF010203,
                    CMD_SET_RENDER_TARGET, size, CMD_CLEAR, 0,
                    CMD_FILL_RECT, 4, 5, 2, 1, 0xFF0000FF,
                    CMD_FILL_RECT, 4, 6, 2, 1, 0xFF00FF00,
                    CMD_SET_RENDER_TARGET, 0,
                    CMD_COPY_COLOR_RECT, size, 4, 5, 1, 2, 2, 2,
                    CMD_FENCE, 8, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual(cpu.gpu.fence, 8)
        pixels = cpu.gpu.present()
        stride = FRAMEBUFFER_WIDTH * 4
        self.assertEqual(pixels[2 * stride + 4:2 * stride + 12], b"\xff\x00\x00\xff" * 2)
        self.assertEqual(pixels[3 * stride + 4:3 * stride + 12], b"\x00\xff\x00\xff" * 2)
        self.assertEqual(pixels[2 * stride:2 * stride + 4], b"\x03\x02\x01\xff")
        self.assertEqual(pixels[2 * stride + 12:2 * stride + 16], b"\x03\x02\x01\xff")

    def test_cli_renders_offscreen_then_samples_to_the_display(self):
        width, height = FRAMEBUFFER_WIDTH, FRAMEBUFFER_HEIGHT
        target = width * height * 4
        commands = [CMD_SET_RENDER_TARGET, target, CMD_CLEAR, 0xFF112233,
                    CMD_FILL_RECT, 0, 0, 1, 1, 0xFF445566,
                    CMD_SET_RENDER_TARGET, 0, CMD_SET_TEXTURE, target, width, height,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, width, height, CMD_END]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "twopass.exe"
            path.write_bytes(make_gpu_pe(commands))
            output = Path(directory) / "frame.png"
            result = run_cli("run-pe", str(path), "--gpu",
                             "--framebuffer", str(output))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("RAX: 1", result.stdout.splitlines())
            actual_width, actual_height, pixels = decode_png(output.read_bytes())
        self.assertEqual((actual_width, actual_height), (width, height))
        self.assertEqual(pixels[:4], b"\x66\x55\x44\xff")
        self.assertEqual(pixels[4:], b"\x33\x22\x11\xff" * (width * height - 1))

    def test_framebuffer_requires_the_gpu(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gpu.exe"
            path.write_bytes(make_gpu_pe())
            image = Path(directory) / "frame.png"
            result = run_cli("run-pe", str(path), "--framebuffer", str(image))
            self.assertFalse(image.exists())
        self.assertEqual(result.returncode, 1)
        self.assertIn("--framebuffer requires --gpu", result.stderr)

    def test_cli_flag_maps_video_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gpu.exe"
            path.write_bytes(make_gpu_pe())
            enabled = run_cli("run-pe", str(path), "--gpu")
            disabled = run_cli("run-pe", str(path))
        self.assertEqual(enabled.returncode, 0, enabled.stderr)
        self.assertIn("RAX: 287454020", enabled.stdout)
        self.assertNotEqual(disabled.returncode, 0)


if __name__ == "__main__":
    unittest.main()
