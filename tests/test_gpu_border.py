"""Border taps are decoded RGBA values, not aliased or padded texels."""
from itertools import product
import unittest

from pe_loader import parse_pe
from tests.test_gpu import (TEXTURE_OFFSET, TEXTURE_ADDRESS, VERTEX_OFFSET,
                            INDEX_OFFSET, make_gpu_pe, make_memory,
                            put_vertices, put_indices)
from tests.test_gpu_blend import pixel
from tests.test_gpu_formats import encode, expanded
from tests import test_gpu
from xpider_emu.gpu import GpuDevice, DEPTH_MAX
from xpider_emu.pe_runner import create_pe_cpu

BORDER_COMMAND = 40
BORDER_MODE = 3
BORDER = (204, 79, 159, 231)
SWIZZLE = (2, 0, 5, 3)


def tap(colors, width, height, u, v, modes, border, selectors):
    indices = []
    for value, n, mode in zip((u, v), (width, height), modes):
        if mode == BORDER_MODE and not 0 <= value < n:
            rgba = border
            break
        if mode == 1:
            indices.append(value % n)
        elif mode == 2:
            sequence = list(range(n)) + list(reversed(range(n)))
            indices.append(sequence[value % len(sequence)])
        else:
            indices.append(min(max(value, 0), n - 1))
    else:
        rgba = colors[indices[1] * width + indices[0]]
    return tuple((tuple(rgba) + (0, 255))[i] for i in selectors)


def sample(colors, width, height, u, v, modes, linear, border=BORDER,
           selectors=SWIZZLE):
    args = (colors, width, height)
    if not linear:
        return tap(*args, (u+128)//256, (v+128)//256, modes, border, selectors)
    x, fu = divmod(u, 256)
    y, fv = divmod(v, 256)
    samples = [tap(*args, x+i, y+j, modes, border, selectors)
               for j, i in product(range(2), repeat=2)]
    weights = ((256-fu)*(256-fv), fu*(256-fv), (256-fu)*fv, fu*fv)
    return tuple(sum(w*c for w, c in zip(weights, channel))//65536
                 for channel in zip(*samples))


class TextureBorderTests(unittest.TestCase):
    def test_reference_taps_for_all_formats_and_axis_modes(self):
        for format_id, bpp in enumerate((4, 4, 1, 2)):
            for width, height in ((1, 1), (3, 2), (1, 3)):
                memory = make_memory()
                device = GpuDevice(memory)
                pixels = [(7+13*i, 17+19*i, 107+11*i, 255-15*i)
                          for i in range(width*height)]
                pitch = (width+2)*bpp
                raw = b"".join(encode(format_id, pixels[y*width:(y+1)*width])
                               + b"\xEB"*(2*bpp) for y in range(height))
                memory.write(TEXTURE_ADDRESS, raw)
                self.assertTrue(device.set_texture_format(TEXTURE_OFFSET, width,
                                                          height, pitch, format_id))
                self.assertTrue(device.set_border_color(pixel(BORDER)))
                self.assertTrue(device.set_texture_swizzle(*SWIZZLE))
                colors = expanded(format_id, pixels)
                for modes, linear in product(product(range(4), repeat=2), (0, 1)):
                    device.set_wrap_axes(*modes)
                    device.set_filter(linear)
                    for u, v in product((-65537, -257, -129, -128, -1, 0, 255,
                                         width*256-128, width*256),
                                        (-32769, -128, 0, 129, height*256-128,
                                         height*256+17)):
                        x, fu = divmod(u, 256)
                        y, fv = divmod(v, 256)
                        got = device._sample_texture(TEXTURE_OFFSET, width, height,
                                                     pitch, x, x+1, fu, y, y+1, fv)
                        expected = sample(colors, width, height, u, v, modes, linear)
                        self.assertEqual(got, pixel(expected),
                                         (format_id, width, height, modes, linear, u, v))
                self.assertEqual(memory.read(TEXTURE_ADDRESS, len(raw)), raw)

    def test_fractional_mips_both_raster_paths(self):
        memory = make_memory()
        device = GpuDevice(memory)
        colors = [(20+i*10, 31+i*11, 150-i*3, 255) for i in range(7)]
        memory.write(TEXTURE_ADDRESS, encode(0, colors))
        self.assertTrue(device.set_texture_mips(TEXTURE_OFFSET, 3, 2, 2))
        self.assertTrue(device.set_texture_lod(96))
        device.set_border_color(pixel(BORDER))
        device.set_texture_swizzle(*SWIZZLE)
        # Constant perspective-correct coordinates, including points beyond
        # the upper level, regardless of w.
        u, v = -128, 384
        put_vertices(memory, VERTEX_OFFSET, [(8, 0, 3, u, v, 256),
                                            (12, 0, 3, u, v, 512),
                                            (8, 4, 3, u, v, 768)])
        put_indices(memory, INDEX_OFFSET, [0, 1, 2])
        for modes, linear in product(((3, 1), (2, 3), (3, 3)), (0, 1)):
            device.set_wrap_axes(*modes)
            device.set_filter(linear)
            device.clear_depth(DEPTH_MAX)
            device.clear(0)
            self.assertTrue(device.draw_textured_quad(0, 0, 6, 4))
            self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3))
            def mip_mix(lower, upper):
                return pixel(tuple((a*160+b*96+128)//256 for a, b in zip(lower, upper)))
            for y, x in product(range(4), range(6)):
                lower = sample(colors[:6], 3, 2, (2*x+1)*3*256//12-128,
                               (2*y+1)*2*256//8-128, modes, linear)
                upper = sample(colors[6:], 1, 1, (2*x+1)*256//12-128,
                               (2*y+1)*256//8-128, modes, linear)
                self.assertEqual(device.pixel(x, y), mip_mix(lower, upper))
            lower = sample(colors[:6], 3, 2, u, v, modes, linear)
            upper = sample(colors[6:], 1, 1, (u+128)//3-128,
                           (v+128)//2-128, modes, linear)
            self.assertEqual(device.pixel(8, 0), mip_mix(lower, upper))
            self.assertEqual(device.depth[8], 3)

    def test_transparent_border_and_swizzled_alpha(self):
        memory = make_memory()
        device = GpuDevice(memory)
        memory.write(TEXTURE_ADDRESS, bytes((9, 17, 5, 255)))
        self.assertTrue(device.set_texture(TEXTURE_OFFSET, 1, 1))
        self.assertEqual(device.border_color, 0)
        self.assertTrue(device.set_wrap_axes(3, 0))
        put_vertices(memory, VERTEX_OFFSET, [(0, 0, 7, -256, 0, 256),
                                            (3, 0, 7, -256, 0, 256),
                                            (0, 3, 7, -256, 0, 256)])
        put_indices(memory, INDEX_OFFSET, [0, 1, 2])
        device.clear(0xFF123456)
        device.set_stencil_state(1, 7, 9, 255, 255, 0, 0, 2)
        self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3))
        self.assertEqual((device.pixel(0, 0), device.depth[0], device.stencil[0]),
                         (0xFF123456, DEPTH_MAX, 0))
        device.set_border_color(pixel((91, 73, 29, 0)))
        device.set_texture_swizzle(2, 1, 3, 0)
        self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3))
        self.assertEqual((device.pixel(0, 0), device.depth[0], device.stencil[0]),
                         (pixel((29, 73, 0, 91)), 7, 9))

    def test_validation_retention_and_feedback(self):
        device = GpuDevice(make_memory())
        self.assertTrue(device.set_border_color(0x12345678))
        self.assertTrue(device.set_wrap_axes(3, 3))
        for bad in (-1, 1<<32, True, 1.0):
            self.assertFalse(device.set_border_color(bad))
            self.assertEqual(device.border_color, 0x12345678)
        for bad in (-1, 4, True, 1.0):
            self.assertFalse(device.set_wrap_axes(3, bad))
            self.assertEqual((device.wrap_u, device.wrap_v), (3, 3))
        self.assertTrue(device.set_texture(0, 1, 1))
        self.assertFalse(device.draw_textured_quad(0, 0, 1, 1))
        self.assertFalse(device.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3))
        self.assertTrue(device.set_texture(TEXTURE_OFFSET, 1, 1))
        self.assertEqual((device.wrap_u, device.wrap_v, device.border_color),
                         (3, 3, 0x12345678))
        self.assertFalse(device.set_wrap(3))
        self.assertTrue(device.set_wrap(0))
        self.assertEqual((device.wrap_u, device.wrap_v, device.border_color),
                         (0, 0, 0x12345678))

    def test_split_ring_waits_for_complete_color(self):
        helper = test_gpu.GpuRingTests()
        memory, device, rings, services = helper.build(16)
        handle = services[("gpu.dll", "CreateRing")](helper.RING, 16)
        ring = rings[0]
        ring.read_pointer = ring.write_pointer = 15
        helper.write(memory, ring, 15, [BORDER_COMMAND])
        ring.write_pointer = 0
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual((ring.read_pointer, device.border_color), (15, 0))
        helper.write(memory, ring, 0, [pixel(BORDER)])
        ring.write_pointer = 1
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 1)
        self.assertEqual((ring.read_pointer, device.border_color), (1, pixel(BORDER)))

    def test_guest_draws_border_filter_edges(self):
        # Independent literal command numbers. One white-ish texel, 1/4
        # exterior weight along U at each edge, and clamped V.
        commands = [7, TEXTURE_OFFSET, 1, 1, 10, 1,
                    35, 3, 0, BORDER_COMMAND, pixel((0, 0, 200, 255)),
                    8, 0, 0, 2, 1,
                    35, 0, 0, 8, 2, 0, 2, 1, 3, 40, 0xFFFFFFFF]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)), return_from_entry=True, gpu=True)
        cpu.memory.write(TEXTURE_ADDRESS, bytes((200, 80, 0, 255)))
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual(cpu.gpu.fence, 40)
        self.assertEqual(cpu.gpu.present()[:16],
                         bytes((150, 60, 50, 255))*2 + bytes((200, 80, 0, 255))*2)


if __name__ == "__main__":
    unittest.main()
