"""Consecutive vertex draws with exact range snapshots and no index stream."""
import random
import unittest

from pe_loader import parse_pe
from tests import test_gpu
from tests.test_gpu import (TEXTURE_ADDRESS, TEXTURE_OFFSET, VERTEX_OFFSET,
                            INDEX_OFFSET, make_gpu_pe, make_memory, put_vertices)
from tests.test_gpu_geometry import COLOR, draw, put_geometry, put_index_buffer
from xpider_emu.gpu import DEPTH_MAX, GpuDevice, MAX_VERTICES, VRAM_BASE, VRAM_SIZE
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

SOLID = 48
TEXTURED = 49


def consecutive(gpu, textured, first, count, offset=VERTEX_OFFSET):
    if textured:
        return gpu.draw_textured_vertices(offset, first, count)
    return gpu.draw_vertices(offset, first, count, COLOR)


class VertexDrawTests(unittest.TestCase):
    def build(self, memory=None):
        memory = make_memory() if memory is None else memory
        gpu = GpuDevice(memory)
        memory.write(TEXTURE_ADDRESS, COLOR.to_bytes(4, "little"))
        self.assertTrue(gpu.set_texture(TEXTURE_OFFSET, 1, 1))
        return memory, gpu

    def test_seeded_ranges_match_indexed_primitives(self):
        rng = random.Random(0xD12A)
        for textured in (False, True):
            ma, a = self.build()
            mb, b = self.build()
            stride = 24 if textured else 8
            for width in (2, 4):
                for topology, count in ((0, 6), (1, 7), (2, 5), (3, 8)):
                    for case in range(8):
                        first = rng.randrange(1, 9)
                        prefix = [(30, 30)] * first
                        points = [(rng.randrange(-3, 13), rng.randrange(-3, 13))
                                  for _ in range(count)]
                        put_geometry(ma, textured, prefix + points + [(40, 40)])
                        put_geometry(mb, textured, points)
                        put_index_buffer(mb, width, range(count))
                        for gpu in (a, b):
                            gpu.set_index_format(width)
                            gpu.set_primitive_topology(topology, int(topology == 1))
                            gpu.set_cull(case % 3)
                            gpu.set_scissor(1, 1, 12, 12)
                            gpu.set_depth_state(7, 1)
                            gpu.set_stencil_state(1, 7, 0, 255, 255, 0, 3, 3)
                            gpu.set_blend(2)
                            gpu.clear(0)
                            gpu.clear_depth()
                            gpu.clear_stencil(0)
                        self.assertTrue(consecutive(a, textured, first, count))
                        self.assertTrue(draw(b, textured, count))
                        self.assertEqual(a.present(), b.present())
                        self.assertEqual(a.depth, b.depth)
                        self.assertEqual(a.stencil, b.stencil)
                        self.assertEqual(ma.read(VRAM_BASE + VERTEX_OFFSET + first*stride,
                                                 count*stride),
                                         mb.read(VRAM_BASE + VERTEX_OFFSET, count*stride))

    def test_exact_vram_end_and_unmapped_prefix(self):
        for textured in (False, True):
            stride = 24 if textured else 8
            memory = Memory()
            memory.map(VRAM_BASE, 64*64*4, "rw")
            memory.map(TEXTURE_ADDRESS, 4, "rw")
            # Only the last two records are mapped; the first 4094 are not.
            start = VRAM_SIZE - 2*stride
            memory.map(VRAM_BASE + start, 2*stride, "rw")
            _, gpu = self.build(memory)
            put_geometry(memory, textured, ((3, 2), (7, 2)), start)
            gpu.set_primitive_topology(2, 0)
            base = VRAM_SIZE - MAX_VERTICES*stride
            self.assertTrue(consecutive(gpu, textured, MAX_VERTICES-2, 2, base))
            self.assertEqual((gpu.pixel(3, 2), gpu.pixel(7, 2)), (COLOR, COLOR))
            before = gpu.present()
            memory.map(VRAM_BASE + VRAM_SIZE, stride, "rw")
            self.assertFalse(consecutive(gpu, textured, MAX_VERTICES-2, 2, base+stride))
            self.assertFalse(consecutive(gpu, textured, MAX_VERTICES-3, 3, base))
            self.assertEqual(gpu.present(), before)

    def test_invalid_ranges_and_incomplete_primitives_are_atomic(self):
        for textured in (False, True):
            memory, gpu = self.build()
            put_geometry(memory, textured)
            for topology, first, count, offset in (
                    (0, 0, 2, VERTEX_OFFSET), (3, 0, 3, VERTEX_OFFSET),
                    (2, -1, 1, VERTEX_OFFSET), (2, 0, 0, VERTEX_OFFSET),
                    (2, 4095, 2, VERTEX_OFFSET), (2, 0, 4097, VERTEX_OFFSET),
                    (2, True, 1, VERTEX_OFFSET), (2, 0, 1.0, VERTEX_OFFSET),
                    (2, 0, 1, -1), (2, 0, 1, VRAM_SIZE)):
                gpu.set_primitive_topology(topology, 0)
                self.assertFalse(consecutive(gpu, textured, first, count, offset))
                self.assertEqual(gpu.present(), bytes(64*64*4))
                self.assertTrue(all(z == DEPTH_MAX for z in gpu.depth))
                self.assertFalse(any(gpu.stencil))
            # A strip with fewer than three vertices is valid but still
            # requires all selected records to be readable.
            gpu.set_primitive_topology(1, 1)
            self.assertTrue(consecutive(gpu, textured, 0, 2))
            self.assertFalse(consecutive(gpu, textured, 0, 2, 0x9000))
            self.assertEqual(gpu.present(), bytes(64*64*4))

    def test_textured_selected_range_only_and_invalid_late_w(self):
        memory, gpu = self.build()
        gpu.set_primitive_topology(2, 0)
        gpu.set_stencil_state(1, 7, 3, 255, 255, 0, 0, 2)
        put_vertices(memory, VERTEX_OFFSET, [(50, 50, 1, 0, 0, 0),
                                            (2, 3, 4, 0, 0, 256),
                                            (5, 3, 7, 0, 0, 0)])
        self.assertFalse(consecutive(gpu, True, 1, 2))
        self.assertEqual(gpu.present(), bytes(64*64*4))
        self.assertFalse(any(gpu.stencil))
        self.assertTrue(consecutive(gpu, True, 1, 1))
        self.assertEqual(gpu.pixel(2, 3), COLOR)
        self.assertEqual(gpu.depth[3*64+2], 4)
        self.assertEqual(gpu.stencil[3*64+2], 3)
        self.assertEqual(gpu.pixel(50, 50), 0)
        before = gpu.present()
        self.assertTrue(gpu.set_texture(0, 1, 1))
        self.assertFalse(consecutive(gpu, True, 1, 1))
        self.assertEqual(gpu.present(), before)

    def test_vertex_snapshot_survives_render_target_alias(self):
        for textured in (False, True):
            memory, gpu = self.build()
            gpu.set_primitive_topology(2, 0)
            # Pixel 6 contains the second record's x coordinate in either
            # layout. The first point overwrites it before the second draw.
            first = 0 if textured else 2
            stride = 24 if textured else 8
            put_geometry(memory, textured, ((6, 0), (20, 0)), first*stride)
            self.assertTrue(consecutive(gpu, textured, first, 2, 0))
            self.assertEqual(gpu.pixel(6, 0), COLOR)
            self.assertEqual(gpu.pixel(20, 0), COLOR)

    def test_ring_wrap_and_rejected_count(self):
        helper = test_gpu.GpuRingTests()
        memory, gpu, rings, services = helper.build(16)
        handle = services[("gpu.dll", "CreateRing")](helper.RING, 16)
        ring = rings[0]
        ring.read_pointer = ring.write_pointer = 14
        put_geometry(memory, False, ((20, 20), (0, 0), (4, 0), (0, 4)))
        command = [SOLID, VERTEX_OFFSET, 1, 3, COLOR]
        helper.write(memory, ring, 14, command[:3])
        ring.write_pointer = 1
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual(ring.read_pointer, 14)
        helper.write(memory, ring, 1, [2, COLOR])
        ring.write_pointer = 3
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual(ring.read_pointer, 14)
        self.assertEqual(gpu.present(), bytes(64*64*4))
        helper.write(memory, ring, 1, [3])
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 1)
        self.assertEqual(ring.read_pointer, 3)
        self.assertEqual(gpu.pixel(0, 0), COLOR)

    def test_guest_draws_two_ranges_without_indices(self):
        solid_offset = 0x4200
        commands = [43, 1, 1, SOLID, solid_offset, 1, 4, 0xFF00FFFF,
                    7, TEXTURE_OFFSET, 1, 1,
                    TEXTURED, VERTEX_OFFSET, 2, 4, 3, 108, 0xFFFFFFFF]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)), return_from_entry=True, gpu=True)
        put_geometry(cpu.memory, False, [(20, 20), (0, 0), (4, 0), (0, 4), (4, 4)],
                     solid_offset)
        put_geometry(cpu.memory, True, [(30, 30)]*2 + [(6, 0), (10, 0), (6, 4), (10, 4)])
        cpu.memory.write(TEXTURE_ADDRESS, COLOR.to_bytes(4, "little"))
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual(cpu.gpu.fence, 108)
        for y in range(6):
            for x in range(12):
                expected = 0xFF00FFFF if y < 4 and x < 4 else COLOR if y < 4 and 6 <= x < 10 else 0
                self.assertEqual(cpu.gpu.pixel(x, y), expected)


if __name__ == "__main__":
    unittest.main()
