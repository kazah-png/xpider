"""Synthetic alpha predicates run on the final sampled byte."""
import unittest

from pe_loader import parse_pe
from tests.test_gpu import (TEXTURE_OFFSET, TEXTURE_ADDRESS, VERTEX_OFFSET,
                            INDEX_OFFSET, make_gpu_pe, make_memory,
                            put_vertices, put_indices)
from tests import test_gpu
from tests.test_gpu_blend import pixel
from xpider_emu.gpu import DEPTH_MAX, GpuDevice
from xpider_emu.pe_runner import create_pe_cpu

ALPHA_COMMAND = 41
DEST = 0xFF123456


class AlphaTests(unittest.TestCase):
    def build(self):
        memory = make_memory()
        gpu = GpuDevice(memory)
        self.assertTrue(gpu.set_texture(TEXTURE_OFFSET, 1, 1))
        put_vertices(memory, VERTEX_OFFSET, [(1, 0, 3, 0, 0, 256),
                                            (3, 0, 3, 0, 0, 256),
                                            (1, 2, 3, 0, 0, 256)])
        put_indices(memory, INDEX_OFFSET, [0, 1, 2])
        return memory, gpu

    def test_all_predicates_and_alpha_bytes_both_paths(self):
        memory, gpu = self.build()
        gpu.set_stencil_state(1, 7, 9, 255, 255, 0, 0, 2)
        for reference in (0, 1, 127, 128, 254, 255):
            for mode in range(8):
                self.assertTrue(gpu.set_alpha_state(mode, reference))
                for alpha in range(256):
                    result = (False, alpha < reference, alpha == reference,
                              alpha <= reference, alpha > reference,
                              alpha != reference, alpha >= reference, True)[mode]
                    src = pixel((17, 119, 231, alpha))
                    memory.write(TEXTURE_ADDRESS, src.to_bytes(4, "little"))
                    gpu.fill_rect(0, 0, 3, 1, DEST)
                    gpu.depth[1:3] = [DEPTH_MAX]*2
                    gpu.stencil[1:3] = bytes(2)
                    self.assertTrue(gpu.draw_textured_quad(0, 0, 1, 1))
                    self.assertTrue(gpu.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3))
                    expected = src if result else DEST
                    self.assertEqual((gpu.pixel(0, 0), gpu.pixel(1, 0)),
                                     (expected, expected), (mode, alpha, reference))
                    self.assertEqual((gpu.depth[1], gpu.stencil[1]),
                                     (3, 9) if result else (DEPTH_MAX, 0))
                    self.assertEqual((gpu.depth[0], gpu.stencil[0]), (DEPTH_MAX, 0))

    def test_default_and_explicit_zero_alpha_blending(self):
        memory, gpu = self.build()
        src = pixel((40, 60, 80, 0))
        dest = pixel((10, 20, 30, 70))
        memory.write(TEXTURE_ADDRESS, src.to_bytes(4, "little"))
        expected = (src, pixel((10, 20, 30, 255)), dest, pixel((50, 80, 110, 70)))
        for mode, value in enumerate(expected):
            gpu.set_blend(mode)
            gpu.fill_rect(0, 0, 3, 1, dest)
            gpu.depth[1:3] = [DEPTH_MAX]*2
            gpu.set_alpha_state(4, 0)
            gpu.draw_textured_quad(0, 0, 1, 1)
            gpu.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3)
            self.assertEqual((gpu.pixel(0, 0), gpu.pixel(1, 0), gpu.depth[1]),
                             (dest, dest, DEPTH_MAX))
            gpu.set_alpha_state(7, 255)
            gpu.draw_textured_quad(0, 0, 1, 1)
            gpu.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3)
            self.assertEqual((gpu.pixel(0, 0), gpu.pixel(1, 0), gpu.depth[1]),
                             (value, value, 3))

    def test_compare_after_swizzle_and_fractional_mip(self):
        memory, gpu = self.build()
        # Red becomes alpha; base midpoint is 64, upper 192, final 128.
        memory.write(TEXTURE_ADDRESS, bytes((0, 20, 30, 255, 128, 20, 30, 255,
                                             192, 20, 30, 255)))
        self.assertTrue(gpu.set_texture_mips(TEXTURE_OFFSET, 2, 1, 2))
        gpu.set_texture_swizzle(0, 1, 2, 0)
        gpu.set_filter(1)
        gpu.set_texture_lod(128)
        put_vertices(memory, VERTEX_OFFSET, [(1, 0, 3, 128, 0, 256),
                                            (3, 0, 3, 128, 0, 512),
                                            (1, 2, 3, 128, 0, 768)])
        gpu.set_stencil_state(1, 7, 9, 255, 255, 0, 0, 2)
        gpu.set_color_mask(9)
        for ref in (127, 129, 128):
            gpu.set_alpha_state(2, ref)
            gpu.clear(DEST)
            gpu.depth[1:3] = [DEPTH_MAX]*2
            gpu.stencil[1:3] = bytes(2)
            gpu.draw_textured_quad(0, 0, 1, 1)
            gpu.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3)
            expected = 0x80123480 if ref == 128 else DEST
            self.assertEqual((gpu.pixel(0, 0), gpu.pixel(1, 0)),
                             (expected, expected))
            self.assertEqual((gpu.depth[1], gpu.stencil[1]),
                             (3, 9) if ref == 128 else (DEPTH_MAX, 0))

    def test_discard_precedes_stencil_fail_and_depth_fail(self):
        memory, gpu = self.build()
        memory.write(TEXTURE_ADDRESS, bytes((255, 0, 0, 42)))
        for comparison, depth in ((0, DEPTH_MAX), (7, 0)):
            gpu.set_stencil_state(1, comparison, 5, 255, 255, 3, 3, 2)
            gpu.depth[1] = depth
            gpu.stencil[1] = 17
            gpu.fill_rect(1, 0, 1, 1, DEST)
            gpu.set_alpha_state(4, 42)
            gpu.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3)
            self.assertEqual((gpu.pixel(1, 0), gpu.depth[1], gpu.stencil[1]),
                             (DEST, depth, 17))
            gpu.set_alpha_state(3, 42)
            gpu.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3)
            self.assertEqual((gpu.pixel(1, 0), gpu.depth[1], gpu.stencil[1]),
                             (DEST, depth, 18))

    def test_invalid_state_rebinding_and_partial_ring(self):
        helper = test_gpu.GpuRingTests()
        memory, gpu, rings, services = helper.build(16)
        handle = services[("gpu.dll", "CreateRing")](helper.RING, 16)
        ring = rings[0]
        self.assertTrue(gpu.set_alpha_state(0, 2))
        for mode, ref in ((-1, 1), (8, 1), (True, 1), (1.0, 1),
                          (7, -1), (7, 256), (7, True), (7, 1.0)):
            self.assertFalse(gpu.set_alpha_state(mode, ref))
        memory.write(TEXTURE_ADDRESS, bytes((255, 0, 0, 255)))
        gpu.set_texture(TEXTURE_OFFSET, 1, 1)
        gpu.clear(DEST)
        gpu.draw_textured_quad(0, 0, 1, 1)
        self.assertEqual(gpu.pixel(0, 0), DEST)
        ring.read_pointer = ring.write_pointer = 15
        helper.write(memory, ring, 15, [ALPHA_COMMAND, 7])
        ring.write_pointer = 1
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual(ring.read_pointer, 15)
        helper.write(memory, ring, 1, [256])
        ring.write_pointer = 2
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual(ring.read_pointer, 15)
        gpu.draw_textured_quad(0, 0, 1, 1)
        self.assertEqual(gpu.pixel(0, 0), DEST)
        helper.write(memory, ring, 1, [255])
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 1)
        self.assertEqual(ring.read_pointer, 2)
        gpu.draw_textured_quad(0, 0, 1, 1)
        self.assertEqual(gpu.pixel(0, 0), 0xFF0000FF)

    def test_guest_draws_cutout_then_restores_legacy_state(self):
        commands = [1, DEST, 7, TEXTURE_OFFSET, 2, 1,
                    ALPHA_COMMAND, 6, 128, 8, 0, 0, 2, 1,
                    ALPHA_COMMAND, 4, 0, 8, 2, 0, 2, 1,
                    3, 91, 0xFFFFFFFF]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        a, b = bytes((70, 90, 110, 127)), bytes((140, 160, 180, 128))
        cpu.memory.write(TEXTURE_ADDRESS, a+b)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual(cpu.gpu.fence, 91)
        self.assertEqual(cpu.gpu.present()[:16], DEST.to_bytes(4, "little")+b+a+b)


if __name__ == "__main__":
    unittest.main()
