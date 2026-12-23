"""Bounded screen-space instancing with shared geometry and snapshot inputs."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests import test_gpu
from tests.test_gpu import (TEXTURE_OFFSET, TEXTURE_ADDRESS, VERTEX_OFFSET,
                            INDEX_OFFSET, make_gpu_pe, make_memory, put_vertices)
from tests.test_gpu_geometry import put_index_buffer, put_geometry, draw, COLOR
from xpider_emu.gpu import DEPTH_MAX, GpuDevice, VRAM_BASE, VRAM_SIZE
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

INSTANCES = 0x7000
SOLID = 46
TEXTURED = 47
POINTS = ((0, 0), (4, 0), (0, 4), (4, 4))


def put_instances(memory, translations, offset=INSTANCES):
    memory.write(VRAM_BASE+offset,
                 b"".join(struct.pack("<ii", *pair) for pair in translations))


def instanced(gpu, textured, count, instances, vertex_offset=VERTEX_OFFSET,
              index_offset=INDEX_OFFSET, instance_offset=INSTANCES):
    args = (vertex_offset, index_offset, count, instance_offset, instances)
    if textured:
        return gpu.draw_textured_instanced(*args)
    return gpu.draw_indexed_instanced(*args, COLOR)


class InstanceTests(unittest.TestCase):
    def build(self, textured, points=POINTS, memory=None):
        memory = make_memory() if memory is None else memory
        gpu = GpuDevice(memory)
        memory.write(TEXTURE_ADDRESS, COLOR.to_bytes(4, "little"))
        self.assertTrue(gpu.set_texture(TEXTURE_OFFSET, 1, 1))
        put_geometry(memory, textured, points)
        return memory, gpu

    def test_seeded_instancing_matches_repeated_translated_draws(self):
        rng = random.Random(0x1A574)
        for textured in (False, True):
            ma, a = self.build(textured)
            mb, b = self.build(textured)
            for width in (2, 4):
                stop = (1 << (width*8))-1
                for topology, restart, indices in (
                        (0, 0, (0, 1, 2, 2, 1, 3)),
                        (1, 1, (0, 1, 2, 3, stop, 0, 1, 2)),
                        (2, 0, (0, 2, 3, 0)),
                        (3, 0, (0, 3, 2, 1, 1, 1))):
                    for gpu in (a, b):
                        gpu.set_index_format(width)
                        gpu.set_primitive_topology(topology, restart)
                        gpu.set_stencil_state(1, 7, 0, 255, 255, 0, 3, 3)
                        gpu.set_depth_state(7, 1)
                        gpu.set_blend(2)
                    put_index_buffer(ma, width, indices)
                    put_index_buffer(mb, width, indices)
                    for case in range(8):
                        translations = [(rng.randrange(-5, 12), rng.randrange(-5, 12))
                                        for _ in range(1+case)]
                        put_instances(ma, translations)
                        for gpu in (a, b):
                            gpu.set_cull(case % 3)
                            gpu.set_scissor(1, 1, 22, 22)
                            gpu.clear(0)
                            gpu.clear_depth()
                            gpu.clear_stencil(0)
                        self.assertTrue(instanced(a, textured, len(indices), len(translations)))
                        for dx, dy in translations:
                            put_geometry(mb, textured, [(x+dx, y+dy) for x, y in POINTS])
                            self.assertTrue(draw(b, textured, len(indices)))
                        self.assertEqual(a.present(), b.present())
                        self.assertEqual(a.depth, b.depth)
                        self.assertEqual(a.stencil, b.stencil)

    def test_all_instance_records_are_snapshotted_before_drawing(self):
        for textured in (False, True):
            memory, gpu = self.build(textured)
            put_index_buffer(memory, 4, (0, 1, 2, 2, 1, 3))
            # The first rectangle overwrites the second translation record.
            put_instances(memory, ((0, 0), (6, 0)), 0)
            self.assertTrue(instanced(gpu, textured, 6, 2, instance_offset=0))
            for y in range(4):
                for x in range(11):
                    self.assertEqual(gpu.pixel(x, y), COLOR if x < 4 or 6 <= x < 10 else 0)

    def test_whole_batch_invalid_translation_or_geometry_has_no_effect(self):
        for textured in (False, True):
            memory, gpu = self.build(textured)
            put_index_buffer(memory, 4, (0, 1, 2, 2, 1, 3))
            gpu.set_stencil_state(1, 7, 1, 255, 255, 0, 3, 3)
            for translations in (((0, 0), (0x7FFFFFFF, 0)),
                                 ((0, 0), (0, 0x7FFFFFFF))):
                put_instances(memory, translations)
                self.assertFalse(instanced(gpu, textured, 6, 2))
                self.assertEqual(gpu.present(), bytes(64*64*4))
                self.assertTrue(all(z == DEPTH_MAX for z in gpu.depth))
                self.assertFalse(any(gpu.stencil))
            put_geometry(memory, textured, ((-1, 0), (4, 0), (0, 4), (4, 4)))
            put_instances(memory, ((0, 0), (-0x80000000, 0)))
            self.assertFalse(instanced(gpu, textured, 6, 2))
            put_instances(memory, ((0, 0), (6, 0)))
            put_index_buffer(memory, 4, (0, 1, 2, 2, 1, 4096))
            self.assertFalse(instanced(gpu, textured, 6, 2))
            self.assertEqual(gpu.present(), bytes(64*64*4))
            if textured:
                put_index_buffer(memory, 4, (0, 1, 2, 2, 1, 3))
                put_vertices(memory, VERTEX_OFFSET, [(x, y, 3, 0, 0, 256 if i < 3 else 0)
                                                    for i, (x, y) in enumerate(POINTS)])
                self.assertFalse(instanced(gpu, True, 6, 2))
                self.assertEqual(gpu.present(), bytes(64*64*4))

    def test_bounds_and_exact_vram_end(self):
        for textured in (False, True):
            memory = Memory()
            memory.map(VRAM_BASE, VRAM_SIZE, "rw")
            _, gpu = self.build(textured, memory=memory)
            gpu.set_primitive_topology(2, 0)
            put_index_buffer(memory, 4, (0,)*64)
            end = VRAM_SIZE-64*8
            put_instances(memory, [(i, 0) for i in range(64)], end)
            self.assertTrue(instanced(gpu, textured, 64, 64, instance_offset=end))
            self.assertEqual([gpu.pixel(i, 0) for i in range(64)], [COLOR]*64)
            before = gpu.present()
            for count, copies, offset in ((65, 64, end), (64, 65, end), (64, 64, end+1),
                                          (64, 0, end), (0, 1, end), (1, 1, VRAM_SIZE),
                                          (1, True, end), (1.0, 1, end), (1, 1, -1),
                                          (1, 1, 2.0)):
                self.assertFalse(instanced(gpu, textured, count, copies, instance_offset=offset))
                self.assertEqual(gpu.present(), before)
            # Mapped guest memory beyond VRAM is not an allowed extension.
            memory.map(VRAM_BASE+VRAM_SIZE, 16, "rw")
            self.assertFalse(instanced(gpu, textured, 1, 2, instance_offset=VRAM_SIZE-8))

    def test_textured_attributes_repeated_without_translation_and_feedback_rejected(self):
        memory, gpu = self.build(True)
        colors = (0xFF112233, 0xFF445566, 0xFF778899, 0xFFAABBCC)
        memory.write(TEXTURE_ADDRESS, struct.pack("<4I", *colors))
        self.assertTrue(gpu.set_texture(TEXTURE_OFFSET, 2, 2))
        gpu.set_primitive_topology(2, 0)
        put_vertices(memory, VERTEX_OFFSET, [(x, y, i+1, 256*(i%2), 256*(i//2), 128*(i+1))
                                            for i, (x, y) in enumerate(POINTS)])
        put_index_buffer(memory, 4, (0, 1, 2, 3))
        put_instances(memory, ((1, 2), (9, 3)))
        gpu.set_stencil_state(1, 7, 0, 255, 255, 0, 0, 3)
        self.assertTrue(instanced(gpu, True, 4, 2))
        for dx, dy in ((1, 2), (9, 3)):
            for i, (x, y) in enumerate(POINTS):
                x, y = x+dx, y+dy
                self.assertEqual(gpu.pixel(x, y), colors[i])
                self.assertEqual((gpu.depth[y*64+x], gpu.stencil[y*64+x]), (i+1, 1))
        before = gpu.present(), list(gpu.depth), list(gpu.stencil)
        self.assertTrue(gpu.set_texture(0, 1, 1))
        self.assertFalse(instanced(gpu, True, 4, 2))
        self.assertEqual((gpu.present(), list(gpu.depth), list(gpu.stencil)), before)

    def test_empty_strips_still_check_instance_span(self):
        memory, gpu = self.build(False)
        gpu.set_index_format(2)
        gpu.set_primitive_topology(1, 1)
        put_index_buffer(memory, 2, (0xFFFF, 0xFFFF))
        put_instances(memory, ((0, 0),))
        self.assertTrue(instanced(gpu, False, 2, 1))
        self.assertFalse(instanced(gpu, False, 2, 1, instance_offset=0x8000))
        self.assertEqual(gpu.present(), bytes(64*64*4))

    def test_ring_split_and_invalid_batch(self):
        helper = test_gpu.GpuRingTests()
        memory, gpu, rings, services = helper.build(16)
        handle = services[("gpu.dll", "CreateRing")](helper.RING, 16)
        ring = rings[0]
        ring.read_pointer = ring.write_pointer = 13
        index = 0x5400
        put_geometry(memory, False, POINTS)
        put_index_buffer(memory, 4, (0, 1, 2), index)
        put_instances(memory, ((0, 0), (6, 0)))
        command = [SOLID, VERTEX_OFFSET, index, 3, INSTANCES, 2, COLOR]
        helper.write(memory, ring, 13, command[:5])
        ring.write_pointer = 2
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual(ring.read_pointer, 13)
        self.assertEqual(gpu.present(), bytes(64*64*4))
        helper.write(memory, ring, 2, [0, COLOR])
        ring.write_pointer = 4
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual(ring.read_pointer, 13)
        self.assertEqual(gpu.present(), bytes(64*64*4))
        helper.write(memory, ring, 2, [2])
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 1)
        self.assertEqual(ring.read_pointer, 4)
        self.assertEqual((gpu.pixel(0, 0), gpu.pixel(6, 0)), (COLOR, COLOR))

    def test_guest_draws_solid_and_textured_instances(self):
        solid_offset = 0x4200
        commands = [42, 2, 43, 1, 0,
                    SOLID, solid_offset, INDEX_OFFSET, 4, INSTANCES, 2, 0xFF00FFFF,
                    7, TEXTURE_OFFSET, 1, 1,
                    TEXTURED, VERTEX_OFFSET, INDEX_OFFSET, 4, INSTANCES, 2,
                    3, 105, 0xFFFFFFFF]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)), return_from_entry=True, gpu=True)
        put_geometry(cpu.memory, False, POINTS, solid_offset)
        put_geometry(cpu.memory, True, [(x, y+6) for x, y in POINTS])
        put_index_buffer(cpu.memory, 2, (0, 1, 2, 3))
        put_instances(cpu.memory, ((0, 0), (6, 0)))
        cpu.memory.write(TEXTURE_ADDRESS, COLOR.to_bytes(4, "little"))
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual(cpu.gpu.fence, 105)
        for y in range(11):
            for x in range(11):
                inside = x < 4 or 6 <= x < 10
                expected = 0xFF00FFFF if inside and y < 4 else COLOR if inside and 6 <= y < 10 else 0
                self.assertEqual(cpu.gpu.pixel(x, y), expected)


if __name__ == "__main__":
    unittest.main()
