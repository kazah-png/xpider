"""Synthetic component selection after format decode, before filtering."""
from itertools import product
import unittest

from pe_loader import parse_pe
from tests.test_gpu import (TEXTURE_OFFSET, TEXTURE_ADDRESS, VERTEX_OFFSET,
                            INDEX_OFFSET, make_gpu_pe, make_memory,
                            put_vertices, put_indices)
from tests.test_gpu_blend import pixel, reference
from tests.test_gpu_formats import encode, expanded
from tests import test_gpu
from xpider_emu.gpu import (
    CMD_SET_TEXTURE_FORMAT, CMD_SET_TEXTURE, CMD_DRAW_TEXTURED_QUAD,
    CMD_CLEAR, CMD_END, CMD_FENCE, GpuDevice,
    TEXTURE_RGBA8, TEXTURE_BGRA8, TEXTURE_R8, DEPTH_MAX,
)
from xpider_emu.pe_runner import create_pe_cpu

SWIZZLE_COMMAND = 38  # independent guest-ABI fixture


def remap(rgba, selectors):
    return tuple((tuple(rgba) + (0, 255))[component] for component in selectors)


class TextureSwizzleTests(unittest.TestCase):
    def test_every_selector_combination_after_each_format_decode(self):
        for format_id, bpp in enumerate((4, 4, 1, 2)):
            memory = make_memory()
            device = GpuDevice(memory)
            color = (17, 57, 201, 101)
            raw = encode(format_id, [color])
            memory.write(TEXTURE_ADDRESS, raw)
            self.assertTrue(device.set_texture_format(TEXTURE_OFFSET, 1, 1, bpp, format_id))
            base = expanded(format_id, [color])[0]
            dest = pixel((211, 191, 23, 69))
            for selectors in product(range(6), repeat=4):
                self.assertTrue(device.set_texture_swizzle(*selectors))
                device.fill_rect(0, 0, 1, 1, dest)
                self.assertTrue(device.draw_textured_quad(0, 0, 1, 1))
                rgba = remap(base, selectors)
                self.assertEqual(device.pixel(0, 0), pixel(rgba) if rgba[3] else dest,
                                 (format_id, selectors))
            self.assertEqual(memory.read(TEXTURE_ADDRESS, len(raw)), raw)

    def test_swizzled_mips_match_explicit_rgba_in_both_raster_paths(self):
        pixels = [(i*13 % 256, i*47 % 256, i*71 % 256, (i*37+19) % 256)
                  for i in range(18)]
        vertices = [(0, 0, 4, -384, 128, 256),
                    (9, 0, 4, 896, 0, 384),
                    (0, 9, 4, 0, 1536, 256)]
        for format_id in range(4):
            actual_mem, ref_mem = make_memory(), make_memory()
            actual, ref = GpuDevice(actual_mem), GpuDevice(ref_mem)
            actual_mem.write(TEXTURE_ADDRESS, encode(format_id, pixels))
            self.assertTrue(actual.set_texture_format_mips(TEXTURE_OFFSET, 3, 5, 3, format_id))
            self.assertTrue(ref.set_texture_mips(TEXTURE_OFFSET, 3, 5, 3))
            for mem in (actual_mem, ref_mem):
                put_vertices(mem, VERTEX_OFFSET, vertices)
                put_indices(mem, INDEX_OFFSET, [0, 1, 2])
            for selectors in ((2, 1, 0, 3), (0, 0, 0, 5), (5, 4, 1, 0), (3, 3, 3, 4)):
                self.assertTrue(actual.set_texture_swizzle(*selectors))
                rewritten = [remap(c, selectors) for c in expanded(format_id, pixels)]
                ref_mem.write(TEXTURE_ADDRESS, encode(TEXTURE_RGBA8, rewritten))
                for lod, filter_id, wrap in product((0, 63, 511), (0, 1), ((0, 0), (1, 2))):
                    with self.subTest(format=format_id, selectors=selectors, lod=lod,
                                      filter=filter_id, wrap=wrap):
                        for device in (actual, ref):
                            device.clear(0x8B654321)
                            device.clear_depth(DEPTH_MAX)
                            self.assertTrue(device.set_texture_lod(lod))
                            self.assertTrue(device.set_filter(filter_id))
                            self.assertTrue(device.set_wrap_axes(*wrap))
                            self.assertTrue(device.draw_textured_quad(9, 0, 7, 9))
                            self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3))
                        self.assertEqual(actual.present(), ref.present())
                        self.assertEqual(actual.depth, ref.depth)

    def test_swizzled_alpha_controls_blend_depth_and_stencil(self):
        memory = make_memory()
        device = GpuDevice(memory)
        memory.write(TEXTURE_ADDRESS, bytes((128, 70, 200, 0)))
        self.assertTrue(device.set_texture(TEXTURE_OFFSET, 1, 1))
        put_vertices(memory, VERTEX_OFFSET, [(1, 0, 7, 0, 0, 256),
                                            (3, 0, 7, 0, 0, 256),
                                            (1, 2, 7, 0, 0, 256)])
        put_indices(memory, INDEX_OFFSET, [0, 1, 2])
        dest = (40, 100, 20, 70)
        device.clear(pixel(dest))
        device.set_color_mask(0b1101)
        device.set_stencil_state(1, 7, 9, 255, 255, 0, 0, 2)
        device.set_blend(1)
        # Native alpha is zero, but alpha is now the nonzero red channel.
        self.assertTrue(device.set_texture_swizzle(2, 1, 3, 0))
        result = reference(1, (200, 70, 0, 128), dest)
        result = pixel((result[0], dest[1], result[2], result[3]))
        self.assertTrue(device.draw_textured_quad(0, 0, 1, 1))
        self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3))
        self.assertEqual((device.pixel(0, 0), device.pixel(1, 0)), (result, result))
        self.assertEqual((device.depth[1], device.stencil[1]), (7, 9))
        # A forced transparent alpha must suppress all fragment writes.
        device.clear_depth(DEPTH_MAX)
        device.clear_stencil(0)
        self.assertTrue(device.set_texture_swizzle(5, 5, 5, 4))
        self.assertTrue(device.draw_textured_quad(0, 0, 1, 1))
        self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3))
        self.assertEqual((device.pixel(0, 0), device.pixel(1, 0)), (result, result))
        self.assertEqual((device.depth[1], device.stencil[1]), (DEPTH_MAX, 0))

    def test_state_survives_binding_and_never_rewrites_mip_storage(self):
        memory = make_memory()
        device = GpuDevice(memory)
        self.assertEqual(device.texture_swizzle, (0, 1, 2, 3))
        self.assertTrue(device.set_texture_swizzle(5, 5, 4, 5))
        for bad in (-1, 6, 0xFFFFFFFF, 1.0, True):
            for channel in range(4):
                args = [0, 1, 2, 3]
                args[channel] = bad
                self.assertFalse(device.set_texture_swizzle(*args))
                self.assertEqual(device.texture_swizzle, (5, 5, 4, 5))
        raw = bytes((20, 40, 60, 80, 60, 80, 100, 120))
        memory.write(TEXTURE_ADDRESS, raw)
        self.assertTrue(device.generate_texture_mips(TEXTURE_OFFSET, 2, 1, 2))
        self.assertEqual(memory.read(TEXTURE_ADDRESS, 12), raw + bytes((40, 60, 80, 100)))
        self.assertTrue(device.set_texture_mips(TEXTURE_OFFSET, 2, 1, 2))
        self.assertTrue(device.set_texture_lod(128))
        self.assertTrue(device.draw_textured_quad(0, 0, 1, 1))
        self.assertEqual(device.pixel(0, 0), pixel((255, 255, 0, 255)))
        self.assertTrue(device.set_texture(TEXTURE_OFFSET, 1, 1))
        self.assertTrue(device.draw_textured_quad(1, 0, 1, 1))
        self.assertEqual(device.pixel(1, 0), device.pixel(0, 0))
        # Constant swizzles still require a non-overlapping source.
        self.assertTrue(device.set_texture(0, 1, 1))
        self.assertFalse(device.draw_textured_quad(0, 0, 1, 1))
        self.assertTrue(device.set_texture_swizzle(0, 1, 2, 3))
        self.assertTrue(device.set_texture(TEXTURE_OFFSET, 1, 1))
        self.assertTrue(device.draw_textured_quad(2, 0, 1, 1))
        self.assertEqual(device.pixel(2, 0), pixel((20, 40, 60, 80)))

    def test_split_ring_and_invalid_packet_preserve_mapping(self):
        helper = test_gpu.GpuRingTests()
        memory, device, rings, services = helper.build(16)
        handle = services[("gpu.dll", "CreateRing")](helper.RING, 16)
        ring = rings[0]
        ring.read_pointer = ring.write_pointer = 14
        helper.write(memory, ring, 14, [SWIZZLE_COMMAND, 2])
        helper.write(memory, ring, 0, [1, 0])
        ring.write_pointer = 2
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual(device.texture_swizzle, (0, 1, 2, 3))
        helper.write(memory, ring, 2, [6])
        ring.write_pointer = 3
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual(ring.read_pointer, 14)
        self.assertEqual(device.texture_swizzle, (0, 1, 2, 3))
        helper.write(memory, ring, 2, [5])
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 1)
        self.assertEqual((ring.read_pointer, device.texture_swizzle), (3, (2, 1, 0, 5)))

    def test_guest_draws_grayscale_mask_and_restored_identity(self):
        commands = [CMD_CLEAR, pixel((9, 10, 11, 12)),
                    CMD_SET_TEXTURE_FORMAT, TEXTURE_OFFSET, 1, 1, 1, TEXTURE_R8,
                    SWIZZLE_COMMAND, 0, 0, 0, 5,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 1, 1,
                    CMD_SET_TEXTURE_FORMAT, TEXTURE_OFFSET+4, 1, 1, 4, TEXTURE_BGRA8,
                    SWIZZLE_COMMAND, 3, 2, 0, 5,
                    CMD_DRAW_TEXTURED_QUAD, 1, 0, 1, 1,
                    SWIZZLE_COMMAND, 0, 1, 2, 3,
                    CMD_DRAW_TEXTURED_QUAD, 2, 0, 1, 1,
                    CMD_FENCE, 38, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)), return_from_entry=True, gpu=True)
        cpu.memory.write(TEXTURE_ADDRESS, bytes((70, 99, 99, 99, 13, 23, 33, 43)))
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual(cpu.gpu.fence, 38)
        self.assertEqual(cpu.gpu.present()[:12], bytes((70, 70, 70, 255,
                                                       43, 13, 33, 255,
                                                       33, 23, 13, 43)))


if __name__ == "__main__":
    unittest.main()
