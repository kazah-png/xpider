"""Signed base vertex selection, shared by every indexed raster path."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests import test_gpu
from tests.test_gpu import (INDEX_OFFSET, TEXTURE_ADDRESS, TEXTURE_OFFSET,
                            VERTEX_OFFSET, make_gpu_pe, make_memory)
from tests.test_gpu_geometry import COLOR, put_index_buffer
from tests.test_gpu_instances import INSTANCES, put_instances
from xpider_emu.gpu import DEPTH_MAX, GpuDevice, VRAM_BASE, VRAM_SIZE
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

CMD = 51
MASK = 0xffffffff


def put_vertices(memory, mode, points, offset=VERTEX_OFFSET):
    if mode in (0, 3):
        records = [struct.pack("<ii", x, y) for x, y in points]
    elif mode in (1, 4):
        records = [struct.pack("<iiIiiI", x, y, i+1, 0, 0, 256)
                   for i, (x, y) in enumerate(points)]
    else:
        records = [struct.pack("<iiII", x, y, i+1, COLOR ^ i)
                   for i, (x, y) in enumerate(points)]
    memory.write(VRAM_BASE+offset, b"".join(records))


def draw(gpu, mode, count, offset=VERTEX_OFFSET):
    args = (offset, INDEX_OFFSET, count)
    return (lambda: gpu.draw_indexed(*args, COLOR),
            lambda: gpu.draw_textured_triangles(*args),
            lambda: gpu.draw_indexed_shaded(*args),
            lambda: gpu.draw_indexed_instanced(*args, INSTANCES, 2, COLOR),
            lambda: gpu.draw_textured_instanced(*args, INSTANCES, 2))[mode]()


class BaseVertexTests(unittest.TestCase):
    def build(self, mode, points=None, memory=None):
        memory = make_memory() if memory is None else memory
        gpu = GpuDevice(memory)
        memory.write(TEXTURE_ADDRESS, struct.pack("<I", COLOR))
        gpu.set_texture(TEXTURE_OFFSET, 1, 1)
        put_instances(memory, ((0, 0), (12, 0)))
        if points is not None:
            put_vertices(memory, mode, points)
        gpu.set_depth_state(7, 1)
        gpu.set_stencil_state(1, 7, 0, 255, 255, 0, 3, 3)
        return memory, gpu

    def test_seeded_rebasing_matches_explicit_indices_in_all_five_paths(self):
        rng = random.Random(51)
        points = [(2, 2), (7, 2), (2, 7), (7, 7), (4, 8), (9, 8), (5, 12)]
        for mode in range(5):
            ma, a = self.build(mode, points)
            mb, b = self.build(mode, points)
            for width in (2, 4):
                stop = (1 << (width*8))-1
                for topology, restart, source in (
                        (0, 0, [0, 1, 2, 2, 1, 3]),
                        (1, 1, [0, 1, 2, 3, stop, 1, 3, 2]),
                        (2, 0, [0, 2, 3, 0]),
                        (3, 0, [0, 3, 2, 1, 1, 1])):
                    for base in (1, 2, -1, -3, -rng.randrange(4, 200)):
                        effective = [i if i == stop else i+max(base, 0) for i in source]
                        raw = [i if i == stop else i-base for i in effective]
                        for g in (a, b):
                            g.set_index_format(width)
                            g.set_primitive_topology(topology, restart)
                            g.clear(0)
                            g.clear_depth()
                            g.clear_stencil(0)
                        self.assertTrue(a.set_base_vertex(base & MASK))
                        put_index_buffer(ma, width, raw)
                        put_index_buffer(mb, width, effective)
                        self.assertTrue(draw(a, mode, len(raw)))
                        self.assertTrue(draw(b, mode, len(raw)))
                        self.assertEqual(a.present(), b.present())
                        self.assertEqual(a.depth, b.depth)
                        self.assertEqual(a.stencil, b.stencil)

    def test_signed_extremes_raw_restart_and_no_unsigned_wrap(self):
        memory, gpu = self.build(0, [(3, 2), (4, 2)])
        gpu.set_primitive_topology(2, 0)
        gpu.set_base_vertex(0x80000000)
        put_index_buffer(memory, 4, [0x80000000, 0x80000001])
        self.assertTrue(draw(gpu, 0, 2))
        self.assertEqual((gpu.pixel(3, 2), gpu.pixel(4, 2)), (COLOR, COLOR))
        # A large sum may wrap to zero if computed as a DWORD.
        for base, indices in ((1, [0xffffffff]), (0x7fffffff, [0x80000001]),
                              (0xffffffff, [0]), (0x80000000, [0x7fffffff])):
            before = gpu.present()
            gpu.set_base_vertex(base)
            put_index_buffer(memory, 4, indices)
            self.assertFalse(draw(gpu, 0, len(indices)))
            self.assertEqual(gpu.present(), before)
        # 0xffff rebases to vertex zero when restart is off, but remains
        # a cut when restart is on, regardless of the signed base.
        gpu.set_index_format(2)
        gpu.set_base_vertex((-65535) & MASK)
        put_index_buffer(memory, 2, [65535])
        gpu.clear(0)
        self.assertTrue(draw(gpu, 0, 1))
        self.assertEqual(gpu.pixel(3, 2), COLOR)
        gpu.clear(0)
        gpu.set_primitive_topology(1, 1)
        put_index_buffer(memory, 2, [65535]*3)
        self.assertTrue(draw(gpu, 0, 3))
        self.assertFalse(any(gpu.present()))

    def test_invalid_late_effective_index_rejects_all_paths_before_writes(self):
        for mode in range(5):
            memory, gpu = self.build(mode, [(2, 2), (3, 3)])
            gpu.set_primitive_topology(2, 0)
            for base, indices in ((-1, [1, 0]), (4095, [0, 1]), (1, [0, 4095])):
                gpu.set_base_vertex(base & MASK)
                put_index_buffer(memory, 4, indices)
                self.assertFalse(draw(gpu, mode, 2))
                self.assertFalse(any(gpu.present()))
                self.assertTrue(all(z == DEPTH_MAX for z in gpu.depth))
                self.assertFalse(any(gpu.stencil))

    def test_textured_prefix_and_feedback_still_checked_after_rebasing(self):
        for mode in (1, 4):
            memory, gpu = self.build(mode, [(2, 2), (3, 3), (4, 4)])
            gpu.set_primitive_topology(2, 0)
            gpu.set_base_vertex(1)
            put_index_buffer(memory, 4, [0, 1])
            # The entire prefix, including unused records, still has the
            # original homogeneous-coordinate validation.
            memory.write(VRAM_BASE+VERTEX_OFFSET+20, bytes(4))
            self.assertFalse(draw(gpu, mode, 2))
            memory.write(VRAM_BASE+VERTEX_OFFSET+20, struct.pack("<I", 256))
            self.assertTrue(gpu.set_texture(0, 1, 1))
            self.assertFalse(draw(gpu, mode, 2))
            self.assertFalse(any(gpu.present()))
            self.assertFalse(any(gpu.stencil))
            self.assertTrue(gpu.set_texture(TEXTURE_OFFSET, 1, 1))
            self.assertTrue(draw(gpu, mode, 2))
            self.assertEqual(gpu.pixel(3, 3), COLOR)

    def test_last_effective_vertex_exact_end_and_prefix_snapshot(self):
        memory = Memory()
        memory.map(VRAM_BASE, VRAM_SIZE, "rw")
        _, gpu = self.build(0, memory=memory)
        offset = VRAM_SIZE-4096*8
        put_vertices(memory, 0, [(0, 0)]*4095+[(7, 1)], offset)
        gpu.set_primitive_topology(2, 0)
        gpu.set_base_vertex(4095)
        put_index_buffer(memory, 4, [0])
        self.assertTrue(draw(gpu, 0, 1, offset))
        self.assertEqual(gpu.pixel(7, 1), COLOR)
        self.assertFalse(draw(gpu, 0, 1, offset+1))
        # A first point overwrites the next record. Both must still draw.
        gpu.clear(0)
        gpu.set_base_vertex(1)
        put_vertices(memory, 0, [(0, 0), (4, 0), (20, 0)], 0)
        put_index_buffer(memory, 4, [0, 1])
        self.assertTrue(draw(gpu, 0, 2, 0))
        self.assertEqual((gpu.pixel(4, 0), gpu.pixel(20, 0)), (COLOR, COLOR))

    def test_state_validation_and_nonindexed_draws_ignore_base(self):
        memory, gpu = self.build(0, [(3, 2), (4, 2)])
        self.assertEqual(gpu.base_vertex, 0)
        self.assertTrue(gpu.set_base_vertex(0xffffffff))
        for value in (True, -1, 2**32, 1.0, None):
            self.assertFalse(gpu.set_base_vertex(value))
            self.assertEqual(gpu.base_vertex, -1)
        gpu.set_primitive_topology(2, 0)
        self.assertTrue(gpu.draw_vertices(VERTEX_OFFSET, 0, 1, COLOR))
        self.assertEqual(gpu.pixel(3, 2), COLOR)
        gpu.clear(0)
        put_index_buffer(memory, 4, [1])
        self.assertTrue(draw(gpu, 0, 1))
        self.assertEqual(gpu.pixel(3, 2), COLOR)
        gpu.clear(0)
        gpu.set_base_vertex(0)
        self.assertTrue(draw(gpu, 0, 1))
        self.assertEqual(gpu.pixel(4, 2), COLOR)

    def test_split_ring_and_self_authored_pe(self):
        helper = test_gpu.GpuRingTests()
        memory, gpu, rings, services = helper.build(16)
        handle = services[("gpu.dll", "CreateRing")](helper.RING, 16)
        ring = rings[0]
        ring.read_pointer = ring.write_pointer = 15
        helper.write(memory, ring, 15, [CMD])
        ring.write_pointer = 0
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual((gpu.base_vertex, ring.read_pointer), (0, 15))
        helper.write(memory, ring, 0, [0xfffffffe])
        ring.write_pointer = 1
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 1)
        self.assertEqual((gpu.base_vertex, ring.read_pointer), (-2, 1))
        commands = [42, 2, 43, 2, 0, CMD, 0xfffffffe,
                    6, VERTEX_OFFSET, INDEX_OFFSET, 2, COLOR,
                    CMD, 0, 6, VERTEX_OFFSET, INDEX_OFFSET, 1, COLOR,
                    3, 91, MASK]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                            return_from_entry=True, gpu=True)
        put_vertices(cpu.memory, 0, [(1, 2), (2, 2), (3, 2)])
        put_index_buffer(cpu.memory, 2, [2, 3])
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual(cpu.gpu.fence, 91)
        self.assertEqual([cpu.gpu.pixel(x, 2) for x in range(5)],
                         [0, COLOR, COLOR, COLOR, 0])


if __name__ == "__main__":
    unittest.main()
