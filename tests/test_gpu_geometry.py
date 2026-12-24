"""Checked index widths and triangle-strip assembly in both raster paths."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests import test_gpu
from tests.test_gpu import (TEXTURE_OFFSET, TEXTURE_ADDRESS, VERTEX_OFFSET,
                            INDEX_OFFSET, make_gpu_pe, make_memory, put_vertices)
from xpider_emu.gpu import (CULL_BACK, CULL_FRONT, DEPTH_MAX, GpuDevice,
                            MAX_VERTICES, VRAM_BASE, VRAM_SIZE)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

FORMAT_COMMAND = 42
TOPOLOGY_COMMAND = 43
COLOR = 0xFF2A19AB
POINTS = ((0, 0), (4, 0), (0, 4), (4, 4),
          (6, 0), (10, 0), (6, 4), (10, 4))
LIST = (0, 1, 2, 2, 1, 3, 4, 5, 6, 6, 5, 7)


def put_geometry(memory, textured, points=POINTS, offset=VERTEX_OFFSET):
    if textured:
        put_vertices(memory, offset, [(x, y, 3, 0, 0, 256) for x, y in points])
    else:
        memory.write(VRAM_BASE+offset,
                     b"".join(struct.pack("<ii", x, y) for x, y in points))


def put_index_buffer(memory, width, indices, offset=INDEX_OFFSET):
    memory.write(VRAM_BASE+offset,
                 b"".join(i.to_bytes(width, "little") for i in indices))


def draw(gpu, textured, count, vertex_offset=VERTEX_OFFSET, index_offset=INDEX_OFFSET):
    if textured:
        return gpu.draw_textured_triangles(vertex_offset, index_offset, count)
    return gpu.draw_indexed(vertex_offset, index_offset, count, COLOR)


class GeometryTests(unittest.TestCase):
    def build(self, textured, memory=None):
        memory = make_memory() if memory is None else memory
        gpu = GpuDevice(memory)
        memory.write(TEXTURE_ADDRESS, COLOR.to_bytes(4, "little"))
        self.assertTrue(gpu.set_texture(TEXTURE_OFFSET, 1, 1))
        put_geometry(memory, textured)
        return memory, gpu

    def assert_rectangles(self, gpu, textured, visible=True):
        for y in range(6):
            for x in range(12):
                inside = visible and y < 4 and (x < 4 or 6 <= x < 10)
                i = y*64+x
                self.assertEqual(gpu.pixel(x, y), COLOR if inside else 0, (x, y))
                self.assertEqual(gpu.depth[i], 3 if inside and textured else DEPTH_MAX)
                self.assertEqual(gpu.stencil[i], 1 if inside and textured else 0)

    def test_strip_parity_restart_short_segments_and_degenerates(self):
        for textured in (False, True):
            memory, gpu = self.build(textured)
            gpu.set_stencil_state(1, 7, 0, 255, 255, 0, 3, 3)
            for width in (2, 4):
                stop = (1 << (width*8))-1
                indices = (stop, 0, 0, 2, 1, 3, stop, 4, 5, stop,
                           4, 5, 6, 7, stop, stop)
                put_index_buffer(memory, width, indices)
                self.assertTrue(gpu.set_index_format(width))
                self.assertTrue(gpu.set_primitive_topology(1, 1))
                for cull in (CULL_BACK, CULL_FRONT):
                    gpu.set_cull(cull)
                    gpu.clear(0)
                    gpu.clear_depth()
                    gpu.clear_stencil(0)
                    self.assertTrue(draw(gpu, textured, len(indices)))
                    self.assert_rectangles(gpu, textured, cull == CULL_BACK)
                # Equivalent explicit list after changing topology only.
                put_index_buffer(memory, width, LIST)
                self.assertTrue(gpu.set_primitive_topology(0, 0))
                gpu.set_cull(CULL_BACK)
                gpu.clear(0)
                gpu.clear_depth()
                gpu.clear_stencil(0)
                self.assertTrue(draw(gpu, textured, len(LIST)))
                self.assert_rectangles(gpu, textured)

    def test_two_byte_index_at_exact_vram_end_and_max_vertex(self):
        for textured in (False, True):
            memory = Memory()
            memory.map(VRAM_BASE, VRAM_SIZE, "rw")
            _, gpu = self.build(textured, memory)
            # Last allowed vertex is used, not truncated to a byte.
            vertices = [(0, 0)]*(MAX_VERTICES-3)+[(0, 0), (4, 0), (0, 4)]
            vertex_offset = 0x10000
            put_geometry(memory, textured, vertices, vertex_offset)
            index_offset = VRAM_SIZE-6
            put_index_buffer(memory, 2, (4093, 4094, 4095), index_offset)
            self.assertTrue(gpu.set_index_format(2))
            self.assertTrue(draw(gpu, textured, 3, vertex_offset, index_offset))
            self.assertEqual(gpu.pixel(0, 0), COLOR)
            self.assertEqual(gpu.pixel(3, 3), 0)
            before = gpu.present()
            self.assertFalse(draw(gpu, textured, 3, vertex_offset, index_offset+1))
            self.assertEqual(gpu.present(), before)
            gpu.clear(0)
            self.assertTrue(gpu.set_index_format(4))
            self.assertFalse(draw(gpu, textured, 3, vertex_offset, index_offset))
            self.assertEqual(gpu.pixel(0, 0), 0)

    def test_whole_batch_invalid_index_or_vertex_has_no_effect(self):
        for textured in (False, True):
            memory, gpu = self.build(textured)
            gpu.set_stencil_state(1, 7, 9, 255, 255, 0, 0, 2)
            self.assertTrue(gpu.set_index_format(2))
            for topology, restart, indices in (
                    (0, 0, (0, 1, 2, 3, 4, 4096)),
                    (1, 0, (0, 1, 2, 0xFFFF)),
                    (1, 1, (0, 1, 2, 0xFFFF, 4096)),
                    (0, 0, (0, 1, 2, 0xFFFF, 4, 5))):
                self.assertTrue(gpu.set_primitive_topology(topology, restart))
                put_index_buffer(memory, 2, indices)
                self.assertFalse(draw(gpu, textured, len(indices)))
                self.assertEqual(gpu.present(), bytes(64*64*4))
                self.assertTrue(all(z == DEPTH_MAX for z in gpu.depth))
                self.assertFalse(any(gpu.stencil))
            if textured:
                # The last vertex has invalid w, even though the first
                # triangle's geometry and texture are fine.
                put_vertices(memory, VERTEX_OFFSET, [
                    (x, y, 3, 0, 0, 256 if i != 7 else 0)
                    for i, (x, y) in enumerate(POINTS)])
                put_index_buffer(memory, 2, (0, 1, 2, 0xFFFF, 4, 6, 7))
                gpu.set_primitive_topology(1, 1)
                self.assertFalse(draw(gpu, True, 7))
                self.assertEqual(gpu.present(), bytes(64*64*4))
                self.assertTrue(all(z == DEPTH_MAX for z in gpu.depth))
                self.assertFalse(any(gpu.stencil))

    def test_short_and_empty_strips_validation_and_legacy_default(self):
        for textured in (False, True):
            memory, gpu = self.build(textured)
            put_index_buffer(memory, 4, LIST)
            gpu.set_stencil_state(1, 7, 0, 255, 255, 0, 3, 3)
            self.assertTrue(draw(gpu, textured, len(LIST)))
            self.assert_rectangles(gpu, textured)
            gpu.clear(0)
            gpu.clear_depth()
            gpu.clear_stencil(0)
            self.assertTrue(gpu.set_index_format(2))
            self.assertTrue(gpu.set_primitive_topology(1, 1))
            for v in (0, 1, 3, 8, True, 2.0):
                self.assertFalse(gpu.set_index_format(v))
            for mode, restart in ((0, 1), (6, 0), (1, 2), (-1, 0),
                                  (True, 1), (1, True), (1.0, 0)):
                self.assertFalse(gpu.set_primitive_topology(mode, restart))
            for indices in ((0,), (0, 1), (0xFFFF, 0xFFFF, 0xFFFF),
                            (0, 0xFFFF, 1, 0xFFFF, 2)):
                put_index_buffer(memory, 2, indices)
                self.assertTrue(draw(gpu, textured, len(indices)))
            self.assert_rectangles(gpu, textured, False)
            for count in (0, 4097, True, 3.0):
                self.assertFalse(draw(gpu, textured, count))
            for offset in (-1, VRAM_SIZE, True, 4.0):
                self.assertFalse(draw(gpu, textured, 3, offset))
                self.assertFalse(draw(gpu, textured, 3, index_offset=offset))

    def test_seeded_strips_match_explicit_list_assembly(self):
        rng = random.Random(0x1342)
        points = ((0, 0), (12, 0), (0, 9), (8, 8),
                  (-3, 5), (11, 12), (10, -5), (15, 5))
        for textured in (False, True):
            ma, a = self.build(textured)
            mb, b = self.build(textured)
            put_geometry(ma, textured, points)
            put_geometry(mb, textured, points)
            a.set_stencil_state(1, 7, 0, 255, 255, 0, 3, 3)
            b.set_stencil_state(1, 7, 0, 255, 255, 0, 3, 3)
            for width in (2, 4):
                stop = (1 << (width*8))-1
                a.set_index_format(width)
                for case in range(24):
                    restart = case % 2
                    segments = [[rng.randrange(8) for _ in range(rng.randrange(1, 10))]
                                for _ in range(1 + restart*rng.randrange(1, 4))]
                    indices, triangles = [], []
                    for segment in segments:
                        if indices:
                            indices.append(stop)
                        indices.extend(segment)
                        for pos in range(len(segment)-2):
                            triple = segment[pos:pos+3]
                            triangles.extend(triple if pos % 2 == 0
                                             else tuple(reversed(triple)))
                    # Reversing all three vertices on odd triangles has
                    # the same winding and coverage as swapping the first two.
                    a.set_primitive_topology(1, restart)
                    put_index_buffer(ma, width, indices)
                    put_index_buffer(mb, 4, triangles)
                    for g in (a, b):
                        g.set_cull(case % 3)
                        g.clear(0)
                        g.clear_depth()
                        g.clear_stencil(0)
                    self.assertTrue(draw(a, textured, len(indices)))
                    if triangles:
                        self.assertTrue(draw(b, textured, len(triangles)))
                    self.assertEqual(a.present(), b.present())
                    self.assertEqual(a.depth, b.depth)
                    self.assertEqual(a.stencil, b.stencil)

    def test_ring_partial_topology_and_index_state(self):
        helper = test_gpu.GpuRingTests()
        memory, gpu, rings, services = helper.build(16)
        handle = services[("gpu.dll", "CreateRing")](helper.RING, 16)
        ring = rings[0]
        ring.read_pointer = ring.write_pointer = 14
        helper.write(memory, ring, 14, [FORMAT_COMMAND, 2, TOPOLOGY_COMMAND])
        ring.write_pointer = 1
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 1)
        self.assertEqual((gpu.index_width, gpu.primitive_topology, ring.read_pointer),
                         (2, 0, 0))
        helper.write(memory, ring, 1, [1, 2])
        ring.write_pointer = 3
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual((gpu.primitive_topology, ring.read_pointer), (0, 0))
        helper.write(memory, ring, 2, [1])
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 1)
        self.assertEqual((gpu.primitive_topology, gpu.primitive_restart,
                          ring.read_pointer), (1, True, 3))

    def test_guest_draws_solid_and_textured_strips(self):
        solid_offset = 0x4200
        commands = [FORMAT_COMMAND, 2, TOPOLOGY_COMMAND, 1, 1,
                    6, solid_offset, INDEX_OFFSET, 4, 0xFF00FFFF,
                    7, TEXTURE_OFFSET, 1, 1,
                    16, VERTEX_OFFSET, INDEX_OFFSET, 4,
                    3, 104, 0xFFFFFFFF]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        put_geometry(cpu.memory, True, ((6, 0), (10, 0), (6, 4), (10, 4)))
        put_geometry(cpu.memory, False, POINTS[:4], solid_offset)
        put_index_buffer(cpu.memory, 2, (0, 1, 2, 3))
        cpu.memory.write(TEXTURE_ADDRESS, COLOR.to_bytes(4, "little"))
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual(cpu.gpu.fence, 104)
        for y in range(5):
            for x in range(11):
                expected = 0
                if y < 4:
                    expected = 0xFF00FFFF if x < 4 else COLOR if 6 <= x < 10 else 0
                self.assertEqual(cpu.gpu.pixel(x, y), expected)


if __name__ == "__main__":
    unittest.main()
