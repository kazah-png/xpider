"""Depth-tested triangles with exact constant and slope-scaled bias."""
from fractions import Fraction
from itertools import permutations
import struct
import unittest

from pe_loader import parse_pe
from tests import test_gpu
from tests.test_gpu import (make_memory, make_gpu_pe, put_vertices, put_indices,
                            TEXTURE_ADDRESS, TEXTURE_OFFSET, VERTEX_OFFSET, INDEX_OFFSET)
from xpider_emu.gpu import (GpuDevice, DEPTH_MAX, CMD_CLEAR, CMD_CLEAR_DEPTH,
                            CMD_DRAW_TRIANGLE_Z, CMD_FENCE, CMD_END)
from xpider_emu.pe_runner import create_pe_cpu

BIAS = 39  # independent guest command encoding
RED, GREEN, BLUE = 0xFF0000FF, 0xFF00FF00, 0xFFFF0000


def word(value):
    return value & 0xFFFFFFFF


def round_signed(value):
    return (-1 if value < 0 else 1) * int(abs(value) + Fraction(1, 2))


class DepthBiasTests(unittest.TestCase):
    def make(self):
        memory = make_memory()
        device = GpuDevice(memory)
        memory.write(TEXTURE_ADDRESS, struct.pack("<I", RED))
        self.assertTrue(device.set_texture(TEXTURE_OFFSET, 1, 1))
        put_indices(memory, INDEX_OFFSET, [0, 1, 2])
        return memory, device

    def draw(self, memory, device, vertices, textured, color=RED):
        if textured:
            memory.write(TEXTURE_ADDRESS, struct.pack("<I", color))
            put_vertices(memory, VERTEX_OFFSET,
                         [(*vertex, 0, 0, 256) for vertex in vertices])
            self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3))
        else:
            device.draw_triangle_z(*(value for v in vertices for value in v), color)

    def test_fractional_plane_both_paths_all_vertex_orders(self):
        # Multiples of four permit rational slopes without rounding vertices.
        points = ((0, 0), (12, 4), (4, 12))
        for dx, dy in ((Fraction(3, 4), Fraction(-5, 2)),
                       (Fraction(-7, 4), Fraction(1, 2)), (0, 0)):
            base = 100
            vertices = [(x, y, int(base + dx*x + dy*y)) for x, y in points]
            for order in permutations(vertices):
                for textured in (False, True):
                    for constant, factor in ((0, 0), (5, 128), (-3, -128),
                                             (0, 256), (0, -256), (11, -257)):
                        with self.subTest(dx=dx, dy=dy, textured=textured,
                                          constant=constant, factor=factor):
                            memory, device = self.make()
                            device.set_depth_state(7, 1)
                            self.assertTrue(device.set_depth_bias(word(constant), word(factor)))
                            self.draw(memory, device, order, textured)
                            bias = constant + round_signed(
                                Fraction(factor, 256)*max(abs(dx), abs(dy)))
                            covered = 0
                            for y in range(12):
                                for x in range(12):
                                    px, py = Fraction(2*x+1, 2), Fraction(2*y+1, 2)
                                    inside = 3*py > px and 3*px >= py and px+py < 16
                                    self.assertEqual(device.pixel(x, y), RED if inside else 0)
                                    if not inside:
                                        self.assertEqual(device.depth[y*64+x], DEPTH_MAX)
                                        continue
                                    covered += 1
                                    z = base + dx*px + dy*py
                                    self.assertEqual(device.depth[y*64+x],
                                                     int(z + Fraction(1, 2))+bias)
                            self.assertEqual(covered, 60)

    def test_coplanar_override_no_write_and_stencil_order(self):
        vertices = ((0, 0, 30), (3, 0, 30), (0, 3, 30))
        for textured in (False, True):
            memory, device = self.make()
            self.draw(memory, device, vertices, textured, RED)
            device.set_stencil_state(1, 7, 9, 255, 255, 0, 3, 2)
            device.set_depth_bias(1, 0)
            self.draw(memory, device, vertices, textured, BLUE)
            self.assertEqual((device.depth[0], device.stencil[0], device.pixel(0, 0)),
                             (30, 1, RED))
            device.set_depth_state(1, 0)
            device.set_depth_bias(word(-1), 0)
            self.draw(memory, device, vertices, textured, GREEN)
            self.assertEqual((device.depth[0], device.stencil[0], device.pixel(0, 0)),
                             (30, 9, GREEN))
            device.set_depth_state(1, 1)
            self.draw(memory, device, vertices, textured, BLUE)
            self.assertEqual((device.depth[0], device.pixel(0, 0)), (29, BLUE))
            device.set_depth_bias(0, 0)
            self.draw(memory, device, vertices, textured, RED)
            self.assertEqual((device.depth[0], device.pixel(0, 0)), (29, BLUE))

    def test_saturation_and_signed_extremes_not_wrapped(self):
        for textured in (False, True):
            memory, device = self.make()
            device.set_depth_state(7, 1)
            for depth, constant, expected in ((0, -1, 0), (DEPTH_MAX, 1, DEPTH_MAX),
                                               (0, -0x80000000, 0),
                                               (DEPTH_MAX, 0x7FFFFFFF, DEPTH_MAX)):
                vertices = ((0, 0, depth), (3, 0, depth), (0, 3, depth))
                device.set_depth_bias(word(constant), 0)
                self.draw(memory, device, vertices, textured)
                self.assertEqual(device.depth[0], expected)
            vertices = ((0, 0, 0), (3, 0, DEPTH_MAX), (0, 3, 0))
            for factor, expected in ((-0x80000000, 0), (0x7FFFFFFF, DEPTH_MAX)):
                device.set_depth_bias(0, word(factor))
                self.draw(memory, device, vertices, textured)
                self.assertEqual(device.depth[0], expected)

    def test_state_validation_clear_attachments_non_depth_and_transparent(self):
        memory, device = self.make()
        self.assertTrue(device.set_depth_bias(word(-7), 128))
        for bad in (-1, 0x100000000, 1.0, True):
            self.assertFalse(device.set_depth_bias(bad, 0))
            self.assertFalse(device.set_depth_bias(0, bad))
        self.assertEqual(device.depth_bias, (-7, 128))
        device.set_depth_stencil_attachment(1)
        device.clear_depth(40)
        self.assertEqual(device.depth[0], 40)
        device.draw_triangle(0, 0, 3, 0, 0, 3, BLUE)
        self.assertEqual((device.pixel(0, 0), device.depth[0]), (BLUE, 40))
        device.set_stencil_state(1, 7, 9, 255, 255, 2, 2, 2)
        vertices = ((0, 0, 40), (3, 0, 40), (0, 3, 40))
        self.draw(memory, device, vertices, True, 0x00112233)
        self.assertEqual((device.pixel(0, 0), device.depth[0], device.stencil[0]),
                         (BLUE, 40, 0))
        self.draw(memory, device, vertices, True, RED)
        self.assertEqual((device.depth[0], device.stencil[0]), (33, 9))
        # Degenerate triangles have no slope denominator and draw nothing.
        self.draw(memory, device, ((0, 0, 0), (1, 1, 9), (2, 2, 3)), True)
        self.assertEqual(device.depth[0], 33)
        device.set_depth_stencil_attachment(0)
        self.assertEqual(device.depth[0], DEPTH_MAX)
        device.set_depth_state(7, 1)
        device.set_scissor(2, 1, 1, 1)
        # Plane z = 100 + 2*x + 5*y over a partly offscreen triangle.
        # Constant -7, half slope factor -> -7 + round(2.5) = -4.
        for textured in (False, True):
            device.clear_depth(DEPTH_MAX)
            self.draw(memory, device, ((-4, -4, 72), (12, -4, 104), (-4, 12, 152)),
                      textured)
            self.assertEqual(device.depth[64+2], 109)
            self.assertEqual(sum(value != DEPTH_MAX for value in device.depth), 1)


    def test_split_ring_does_not_install_partial_bias(self):
        helper = test_gpu.GpuRingTests()
        memory, device, rings, services = helper.build(8)
        handle = services[("gpu.dll", "CreateRing")](helper.RING, 8)
        ring = rings[0]
        ring.read_pointer = ring.write_pointer = 7
        helper.write(memory, ring, 7, [BIAS])
        helper.write(memory, ring, 0, [word(-2)])
        ring.write_pointer = 1
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual(device.depth_bias, (0, 0))
        helper.write(memory, ring, 1, [128])
        ring.write_pointer = 2
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 1)
        self.assertEqual((ring.read_pointer, device.depth_bias), (2, (-2, 128)))

    def test_guest_coplanar_draws_with_bias_and_fence(self):
        def tri(color):
            return [CMD_DRAW_TRIANGLE_Z, 0, 0, 30, 3, 0, 30, 0, 3, 30, color]
        commands = ([CMD_CLEAR, 0, CMD_CLEAR_DEPTH, DEPTH_MAX] + tri(RED)
                    + [BIAS, word(-3), 256] + tri(BLUE)
                    + [BIAS, 2, 0] + tri(GREEN) + [CMD_FENCE, 39, CMD_END])
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)), return_from_entry=True, gpu=True)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual(cpu.gpu.fence, 39)
        self.assertEqual(cpu.gpu.present()[:8], struct.pack("<II", BLUE, BLUE))
        self.assertEqual(cpu.gpu.depth[:3], [27, 27, DEPTH_MAX])
