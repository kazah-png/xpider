"""Synthetic textured blend modes, with an independent rational oracle."""

from fractions import Fraction
import unittest

from pe_loader import parse_pe
from tests.test_gpu import (make_memory, make_gpu_pe, put_indices, put_vertices,
                            write_texels, TEXTURE_OFFSET, TEXTURE_ADDRESS,
                            VERTEX_OFFSET, INDEX_OFFSET)
from xpider_emu.gpu import (GpuDevice, CMD_CLEAR, CMD_DRAW_TEXTURED_QUAD,
                            CMD_SET_BLEND, CMD_SET_TEXTURE, CMD_END,
                            FILTER_BILINEAR, DEPTH_MAX)
from xpider_emu.pe_runner import create_pe_cpu
import tests.test_gpu as gpu_fixtures


def pixel(channels):
    return int.from_bytes(bytes(channels), "little")


def reference(mode, source, dest):
    """Round once after summing the rational source and destination terms."""
    a = Fraction(source[3], 255)
    if not a:
        return dest
    if mode == 0:
        return source
    if mode == 1:
        rgb = [s * a + d * (1 - a) for s, d in zip(source[:3], dest[:3])]
        alpha = 255
    elif mode == 2:
        rgb = [s * a + d for s, d in zip(source[:3], dest[:3])]
        alpha = source[3] + dest[3]
    else:
        rgb = [s + d * (1 - a) for s, d in zip(source[:3], dest[:3])]
        alpha = source[3] + dest[3] * (1 - a)
    return tuple(min(255, int(v + Fraction(1, 2))) for v in [*rgb, alpha])


class TexturedBlendTests(unittest.TestCase):
    def test_all_alpha_values_and_both_raster_paths(self):
        memory = make_memory()
        gpu = GpuDevice(memory)
        self.assertTrue(gpu.set_texture(TEXTURE_OFFSET, 1, 1))
        put_vertices(memory, VERTEX_OFFSET, [(1, 0, 3, 0, 0, 256),
                                            (3, 0, 3, 0, 0, 256),
                                            (1, 2, 3, 0, 0, 256)])
        put_indices(memory, INDEX_OFFSET, [0, 1, 2])
        for mode in range(4):
            self.assertTrue(gpu.set_blend(mode))
            for alpha in range(256):
                for rgb, dest in [((231, 15, 127), (211, 190, 1, 75)),
                                  ((0, 128, 255), (1, 2, 255, 200))]:
                    src = (*rgb, alpha)
                    expected = pixel(reference(mode, src, dest))
                    write_texels(memory, TEXTURE_ADDRESS, 1, 1, [pixel(src)])
                    gpu.fill_rect(0, 0, 2, 1, pixel(dest))
                    gpu.depth[1] = DEPTH_MAX
                    self.assertTrue(gpu.draw_textured_quad(0, 0, 1, 1))
                    self.assertTrue(gpu.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3))
                    self.assertEqual((gpu.pixel(0, 0), gpu.pixel(1, 0)),
                                     (expected, expected), (mode, src, dest))
                    self.assertEqual(gpu.depth[1], 3 if alpha else DEPTH_MAX)
        for invalid in (-1, 4, 5, 2.0, True):
            self.assertFalse(gpu.set_blend(invalid))
            self.assertEqual(gpu.blend, 3)

    def test_filter_mask_depth_and_stencil_order(self):
        memory = make_memory()
        gpu = GpuDevice(memory)
        # Interpolated midpoint uses integer bilinear floor before blending.
        write_texels(memory, TEXTURE_ADDRESS, 2, 1,
                     [pixel((80, 20, 0, 64)), pixel((40, 100, 160, 192))])
        gpu.set_texture(TEXTURE_OFFSET, 2, 1)
        gpu.set_filter(FILTER_BILINEAR)
        put_vertices(memory, VERTEX_OFFSET, [(0, 0, 4, 128, 0, 256),
                                            (2, 0, 4, 128, 0, 256),
                                            (0, 2, 4, 128, 0, 256)])
        put_indices(memory, INDEX_OFFSET, [0, 1, 2])
        dest = (250, 45, 80, 64)
        gpu.clear(pixel(dest))
        gpu.set_color_mask(0b1001)
        gpu.set_stencil_state(1, 7, 9, 255, 255, 0, 0, 2)
        for mode in (2, 3):
            self.assertTrue(gpu.set_blend(mode))
            gpu.clear_depth(DEPTH_MAX)
            gpu.clear_stencil(0)
            gpu.clear(pixel(dest))
            gpu.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3)
            expected = reference(mode, (60, 60, 80, 128), dest)
            self.assertEqual(gpu.pixel(0, 0), pixel((expected[0], dest[1], dest[2], expected[3])))
            self.assertEqual((gpu.depth[0], gpu.stencil[0]), (4, 9))
            saved = gpu.pixel(0, 0)
            gpu.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3)
            self.assertEqual(gpu.pixel(0, 0), saved)  # equal depth rejects
            gpu.clear_depth(DEPTH_MAX)
            gpu.clear_stencil(0)
            write_texels(memory, TEXTURE_ADDRESS, 2, 1,
                         [pixel((80, 20, 0, 0)), pixel((40, 100, 160, 0))])
            gpu.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3)
            self.assertEqual((gpu.pixel(0, 0), gpu.depth[0], gpu.stencil[0]),
                             (saved, DEPTH_MAX, 0))
            write_texels(memory, TEXTURE_ADDRESS, 2, 1,
                         [pixel((80, 20, 0, 64)), pixel((40, 100, 160, 192))])

    def test_split_ring_and_invalid_mode_preserve_state(self):
        helper = gpu_fixtures.GpuRingTests()
        memory, gpu, rings, services = helper.build(16)
        handle = services[("gpu.dll", "CreateRing")](helper.RING, 16)
        ring = rings[0]
        ring.read_pointer = ring.write_pointer = 15
        helper.write(memory, ring, 15, [CMD_SET_BLEND])
        ring.write_pointer = 0
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual((gpu.blend, ring.read_pointer), (0, 15))
        helper.write(memory, ring, 0, [4])
        ring.write_pointer = 1
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual((gpu.blend, ring.read_pointer), (0, 15))
        helper.write(memory, ring, 0, [3])
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 1)
        self.assertEqual((gpu.blend, ring.read_pointer), (3, 1))

    def test_guest_draws_all_four_modes(self):
        dest = (220, 40, 60, 110)
        src = (90, 50, 15, 128)
        commands = [CMD_CLEAR, pixel(dest), CMD_SET_TEXTURE, TEXTURE_OFFSET, 1, 1]
        for mode in range(4):
            commands += [CMD_SET_BLEND, mode, CMD_DRAW_TEXTURED_QUAD, mode, 0, 1, 1]
        commands += [CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        write_texels(cpu.memory, TEXTURE_ADDRESS, 1, 1, [pixel(src)])
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual(cpu.gpu.present()[:16],
                         b"".join(bytes(reference(m, src, dest)) for m in range(4)))
