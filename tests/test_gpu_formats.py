"""Explicit synthetic texture formats; framebuffer bytes always remain RGBA."""
import unittest

from pe_loader import parse_pe
from tests.test_gpu import (TEXTURE_OFFSET, TEXTURE_ADDRESS, VERTEX_OFFSET,
                            INDEX_OFFSET, make_gpu_pe, make_memory,
                            put_vertices, put_indices)
from tests import test_gpu
from xpider_emu.gpu import (
    CMD_SET_TEXTURE_FORMAT, CMD_SET_TEXTURE_FORMAT_MIPS, CMD_SET_TEXTURE,
    CMD_SET_TEXTURE_LOD, CMD_SET_FILTER, CMD_DRAW_TEXTURED_QUAD,
    CMD_END, CMD_FENCE, GpuDevice, VRAM_BASE, VRAM_SIZE, FRAMEBUFFER_BYTES,
    TEXTURE_RGBA8, TEXTURE_BGRA8, TEXTURE_R8, TEXTURE_RG8, FILTER_BILINEAR,
)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu


def encode(format_id, pixels):
    if format_id == TEXTURE_BGRA8:
        return bytes(c for r, g, b, a in pixels for c in (b, g, r, a))
    if format_id == TEXTURE_R8:
        return bytes(r for r, _, _, _ in pixels)
    if format_id == TEXTURE_RG8:
        return bytes(c for r, g, _, _ in pixels for c in (r, g))
    return bytes(c for pixel in pixels for c in pixel)


def expanded(format_id, pixels):
    if format_id == TEXTURE_R8:
        return [(r, 0, 0, 255) for r, _, _, _ in pixels]
    if format_id == TEXTURE_RG8:
        return [(r, g, 0, 255) for r, g, _, _ in pixels]
    return pixels


class TextureFormatTests(unittest.TestCase):
    def test_pitched_draw_and_padding(self):
        pixels = [(19, 47, 251, 255), (143, 4, 16, 0),
                  (0, 128, 24, 127), (255, 91, 2, 255)]
        for format_id, bpp in enumerate((4, 4, 1, 2)):
            with self.subTest(format=format_id):
                memory = make_memory()
                device = GpuDevice(memory)
                pitch = 5 * bpp
                data = encode(format_id, pixels[:2]) + b"\xe7" * (3*bpp)
                data += encode(format_id, pixels[2:])
                memory.write(TEXTURE_ADDRESS, data)
                self.assertTrue(device.set_texture_format(TEXTURE_OFFSET, 2, 2, pitch, format_id))
                device.clear(0x44332211)
                self.assertTrue(device.draw_textured_quad(0, 0, 2, 2))
                expected = [int.from_bytes(bytes(p), "little") if p[3] else 0x44332211
                            for p in expanded(format_id, pixels)]
                self.assertEqual([device.pixel(x, y) for y in range(2) for x in range(2)], expected)
                self.assertEqual(memory.read(TEXTURE_ADDRESS, len(data)), data)

    def test_mips_match_expanded_rgba_in_both_raster_paths(self):
        # Odd dimensions with no padding between levels (3x5 -> 1x2 -> 1x1).
        pixels = [(i*13 % 256, i*47 % 256, i*71 % 256, (i*37+19) % 256)
                  for i in range(18)]
        vertices = [(0, 0, 4, -384, 128, 256),
                    (9, 0, 4, 896, 0, 384),
                    (0, 9, 4, 0, 1536, 256)]
        for format_id, bpp in enumerate((4, 4, 1, 2)):
            actual_mem, ref_mem = make_memory(), make_memory()
            actual, ref = GpuDevice(actual_mem), GpuDevice(ref_mem)
            actual_mem.write(TEXTURE_ADDRESS, encode(format_id, pixels))
            ref_mem.write(TEXTURE_ADDRESS, encode(TEXTURE_RGBA8, expanded(format_id, pixels)))
            self.assertTrue(actual.set_texture_format_mips(TEXTURE_OFFSET, 3, 5, 3, format_id))
            self.assertTrue(ref.set_texture_mips(TEXTURE_OFFSET, 3, 5, 3))
            self.assertEqual(actual.texture_levels, (
                (TEXTURE_OFFSET, 3, 5, 3*bpp),
                (TEXTURE_OFFSET+15*bpp, 1, 2, bpp),
                (TEXTURE_OFFSET+17*bpp, 1, 1, bpp)))
            for mem in (actual_mem, ref_mem):
                put_vertices(mem, VERTEX_OFFSET, vertices)
                put_indices(mem, INDEX_OFFSET, [0, 1, 2])
            for lod in (0, 63, 128, 256, 511, 512):
                for filter_id in (0, 1):
                    for wrap_u, wrap_v in ((0, 0), (1, 2), (2, 1)):
                        with self.subTest(format=format_id, lod=lod, filter=filter_id, wrap=(wrap_u, wrap_v)):
                            for device in (actual, ref):
                                device.clear(0x8B654321)
                                device.clear_depth(0xFFFFFFFF)
                                self.assertTrue(device.set_texture_lod(lod))
                                self.assertTrue(device.set_filter(filter_id))
                                self.assertTrue(device.set_wrap_axes(wrap_u, wrap_v))
                                self.assertTrue(device.draw_textured_quad(9, 0, 7, 9))
                                self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3))
                            self.assertEqual(actual.present(), ref.present())

    def test_exact_short_source_and_rejected_binding_preserve_state(self):
        memory = Memory()
        memory.map(VRAM_BASE, FRAMEBUFFER_BYTES, "rw")
        memory.map(VRAM_BASE+VRAM_SIZE-3, 3, "r", b"\x05\x19\x62")
        device = GpuDevice(memory)
        self.assertTrue(device.set_texture_format_mips(VRAM_SIZE-3, 2, 1, 2, TEXTURE_R8))
        self.assertTrue(device.set_texture_lod(128))
        state = (device.texture_levels, device.texture, device.texture_format,
                 device.texture_level, device.texture_lod_fraction)
        for args in ((VRAM_SIZE-3, 2, 1, 2, TEXTURE_RG8),
                     (VRAM_SIZE-3, 2, 1, 2, 15),
                     (VRAM_SIZE-3, 2, 1, 3, TEXTURE_R8)):
            self.assertFalse(device.set_texture_format_mips(*args))
        for args in ((VRAM_SIZE-3, 1, 1, 2, TEXTURE_RG8),
                     (VRAM_SIZE-3, 4, 1, 4, TEXTURE_R8),
                     (VRAM_SIZE-3, 2, 1, 1, TEXTURE_R8),
                     (FRAMEBUFFER_BYTES, 1, 1, 1, TEXTURE_R8),
                     (VRAM_SIZE-3, 1, 1, 1, -1)):
            self.assertFalse(device.set_texture_format(*args))
        self.assertEqual((device.texture_levels, device.texture, device.texture_format,
                          device.texture_level, device.texture_lod_fraction), state)
        self.assertTrue(device.set_texture_level(1))
        self.assertTrue(device.draw_textured_quad(0, 0, 1, 1))
        self.assertEqual(device.pixel(0, 0), 0xFF000062)

    def test_source_overlap_uses_format_byte_size_and_both_mips(self):
        memory = Memory()
        memory.map(VRAM_BASE, VRAM_SIZE, "rw")
        device = GpuDevice(memory)
        self.assertTrue(device.set_render_target(FRAMEBUFFER_BYTES))
        self.assertTrue(device.set_texture_format(FRAMEBUFFER_BYTES-2, 2, 1, 2, TEXTURE_R8))
        self.assertTrue(device.draw_textured_quad(0, 0, 2, 1))
        self.assertTrue(device.set_texture_format_mips(FRAMEBUFFER_BYTES-2, 2, 1, 2, TEXTURE_R8))
        self.assertTrue(device.set_texture_lod(1))
        self.assertFalse(device.draw_textured_quad(0, 0, 2, 1))
        self.assertTrue(device.set_texture_level(0))
        self.assertTrue(device.draw_textured_quad(0, 0, 2, 1))
        # All legacy binds restore RGBA interpretation.
        for method, args in ((device.set_texture, (TEXTURE_OFFSET, 1, 1)),
                             (device.set_texture_pitch, (TEXTURE_OFFSET, 1, 1, 4)),
                             (device.set_texture_mips, (TEXTURE_OFFSET, 1, 1, 1))):
            self.assertTrue(device.set_texture_format(FRAMEBUFFER_BYTES-2, 2, 1, 2, TEXTURE_R8))
            self.assertTrue(method(*args))
            self.assertEqual(device.texture_format, TEXTURE_RGBA8)

    def test_ring_packet_and_invalid_format(self):
        helper = test_gpu.GpuRingTests()
        memory, device, rings, services = helper.build()
        handle = services[("gpu.dll", "CreateRing")](helper.RING, 16)
        ring = rings[0]
        ring.read_pointer = ring.write_pointer = 14
        helper.write(memory, ring, 14, [CMD_SET_TEXTURE_FORMAT, TEXTURE_OFFSET])
        helper.write(memory, ring, 0, [2, 1, 2])
        ring.write_pointer = 3
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertIsNone(device.texture)
        helper.write(memory, ring, 3, [8])
        ring.write_pointer = 4
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual(ring.read_pointer, 14)
        helper.write(memory, ring, 3, [TEXTURE_R8])
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 1)
        self.assertEqual(ring.read_pointer, 4)
        self.assertEqual(device.texture_format, TEXTURE_R8)

    def test_guest_draws_bgra_and_rg_mip_then_legacy_rgba(self):
        commands = [CMD_SET_TEXTURE_FORMAT, TEXTURE_OFFSET, 1, 1, 4, TEXTURE_BGRA8,
                    CMD_DRAW_TEXTURED_QUAD, 0, 0, 1, 1,
                    CMD_SET_TEXTURE_FORMAT_MIPS, TEXTURE_OFFSET+4, 2, 1, 2, TEXTURE_RG8,
                    CMD_SET_FILTER, FILTER_BILINEAR, CMD_SET_TEXTURE_LOD, 128,
                    CMD_DRAW_TEXTURED_QUAD, 1, 0, 1, 1,
                    CMD_SET_TEXTURE, TEXTURE_OFFSET, 1, 1,
                    CMD_DRAW_TEXTURED_QUAD, 2, 0, 1, 1,
                    CMD_FENCE, 37, CMD_END]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)), return_from_entry=True, gpu=True)
        cpu.memory.write(TEXTURE_ADDRESS, bytes((11, 22, 33, 255, 40, 60, 80, 100, 100, 140)))
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual(cpu.gpu.fence, 37)
        self.assertEqual(cpu.gpu.present()[:12], bytes((33, 22, 11, 255,
                                                        80, 110, 0, 255,
                                                       11, 22, 33, 255)))


if __name__ == "__main__":
    unittest.main()
