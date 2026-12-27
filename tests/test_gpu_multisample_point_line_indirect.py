"""Nonindexed point and line instance batches on explicit sample planes."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe
from tests.test_gpu_guarded_clip import COLOR as CLIP_COLOR
from tests.test_gpu_guarded_point_clip import POINTS, pack, reference
from tests.test_gpu_indirect import ARGS, INST, COLOR, geometry, instance_bytes, configure
from tests.test_gpu_multisample_depth import DS, DS_SIZE, PIXELS
from tests.test_gpu_multisample_indexed import VERTICES, index_bytes, surfaces
from tests.test_gpu_multisample_texture import VERT, INDEX
from tests.test_gpu_resolve import COMMANDS, SIZE, SOURCE, memory
from tests.test_gpu_texture_array import state
from tests.test_gpu_vertices_indirect import argument
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_DRAW_MULTISAMPLE_POINT_LINE_VERTICES_INDIRECT as DRAW,
    CMD_CLIP_PROJECT_GUARDED_POINTS, CMD_SET_PRIMITIVE_TOPOLOGY,
    CMD_FENCE, CMD_END, CommandRing, DEPTH_MAX, GpuDevice, MAX_MULTISAMPLE_INDICES,
    MAX_VERTICES, MAX_INSTANCES, TOPOLOGY_TRIANGLES, TOPOLOGY_POINTS,
    TOPOLOGY_LINES, TOPOLOGY_LINE_STRIP, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

MAX = 0x7fffffff
CLIP, CLIPPED = 0x30000, 0x40000


def draw(gpu, samples, mode, vertex=VERT, instance=INST, args=ARGS):
    return gpu.draw_multisample_point_line_vertices_indirect(
        SOURCE, DS, samples, vertex, instance, args, mode)


def reference_draw(mem, gpu, samples, mode, vertices, instances, width):
    """Expand translations outside the indirect/instancing path."""
    mem.write(VRAM_BASE+INDEX, index_bytes(tuple(range(len(vertices))), width))
    for dx, dy, layer in instances:
        translated = tuple((v[0]+dx, v[1]+dy, *v[2:]) for v in vertices)
        mem.write(VRAM_BASE+VERT, geometry(mode, translated))
        if mode == 1:
            ok = gpu.draw_multisample_shaded_points_lines(
                SOURCE, DS, samples, VERT, INDEX, len(vertices))
        else:
            assert gpu.set_texture_layer(layer)
            ok = gpu.draw_multisample_textured_points_lines(
                SOURCE, DS, samples, VERT, INDEX, len(vertices), int(mode == 5))
        assert ok


class SamplePointLineIndirectTests(unittest.TestCase):
    def test_all_layouts_and_topologies_match_independent_instance_expansion(self):
        rng = random.Random(11501)
        cases = ((TOPOLOGY_POINTS, (0, 1, 4, 0)),
                 (TOPOLOGY_LINES, (0, 3, 4, 4, 1, 2)),
                 (TOPOLOGY_LINE_STRIP, (0, 1, 1, 4, 2)))
        checks = 0
        for samples in (2, 4, 8):
            for mode in (1, 4, 5):
                for topology, indices in cases:
                    for width in (2, 4):
                        for case in range(2):
                            mem, ref_mem = memory(), memory()
                            gpu, ref = GpuDevice(mem), GpuDevice(ref_mem)
                            initial = rng.randbytes(samples*SIZE)
                            ds = struct.pack("<II", DEPTH_MAX, 17)*(samples*PIXELS)
                            positions = rng.sample([(x, y) for x in range(8) for y in range(8)], samples)
                            for m, g in ((mem, gpu), (ref_mem, ref)):
                                configure(m, g, case+checks, topology, width)
                                self.assertTrue(g.set_primitive_topology(topology, int(topology == TOPOLOGY_LINE_STRIP)))
                                m.write(VRAM_BASE+0x1d000, bytes(v for pos in positions for v in pos))
                                self.assertTrue(g.set_multisample_positions(samples, 0x1d000))
                                m.write(VRAM_BASE+SOURCE, initial)
                                m.write(VRAM_BASE+DS, ds)
                            selected = tuple(VERTICES[i] for i in indices)
                            bad = (MAX, MAX, 0, 0, 0, 0, 0)
                            instances = ((-1, 2, 1), (3, -1, 0))
                            first, first_instance = case+1, 2-case
                            mem.write(VRAM_BASE+VERT, geometry(mode, (bad,)*first+selected+(bad,)))
                            poison = (MAX, MAX, 0xffffffff)
                            mem.write(VRAM_BASE+INST+1, instance_bytes(mode, (poison,)*first_instance+instances+(poison,)))
                            args = argument(len(selected), len(instances), first, first_instance)
                            mem.write(VRAM_BASE+ARGS, args)
                            self.assertTrue(gpu.set_base_vertex(MAX))
                            old = state(gpu)
                            self.assertTrue(draw(gpu, samples, mode, instance=INST+1))
                            reference_draw(ref_mem, ref, samples, mode, selected, instances, width)
                            self.assertEqual(surfaces(mem, samples), surfaces(ref_mem, samples),
                                             (mode, samples, topology, width, case))
                            self.assertEqual(state(gpu), old)
                            self.assertEqual(gpu.base_vertex, MAX)
                            self.assertEqual(gpu.present(), bytes(SIZE))
                            self.assertEqual(gpu.depth, [DEPTH_MAX]*PIXELS)
                            self.assertEqual(gpu.stencil, bytearray(PIXELS))
                            self.assertEqual(mem.read(VRAM_BASE+ARGS, 16), args)
                            checks += 1
        self.assertEqual(checks, 108)

    def test_zero_counts_structural_validation_and_old_packet_contract(self):
        off = VRAM_SIZE-16
        for length, perm in ((15, "r"), (16, "w"), (16, "r")):
            mem = Memory()
            mem.map(VRAM_BASE+off, length, perm, argument(0, 64, DEPTH_MAX, DEPTH_MAX)[:length])
            gpu = GpuDevice(mem)
            self.assertTrue(gpu.set_primitive_topology(TOPOLOGY_POINTS, 0))
            for mode in (1, 4, 5):
                self.assertEqual(draw(gpu, 4, mode, args=off), length == 16 and perm == "r")
                self.assertFalse(gpu.draw_multisample_vertices_indirect(SOURCE, DS, 4, VERT, INST, off, mode))
        mem = memory()
        gpu = GpuDevice(mem)
        self.assertTrue(gpu.set_primitive_topology(TOPOLOGY_LINES, 0))
        for n, m, ok in ((0, 0, True), (MAX_MULTISAMPLE_INDICES, 0, True),
                         (0, MAX_INSTANCES, True), (MAX_MULTISAMPLE_INDICES+1, 0, False),
                         (0, MAX_INSTANCES+1, False), (MAX_MULTISAMPLE_INDICES, 2, False)):
            mem.write(VRAM_BASE+ARGS, argument(n, m, DEPTH_MAX, DEPTH_MAX))
            self.assertEqual(draw(gpu, 4, 5), ok)
        mem.write(VRAM_BASE+ARGS, argument(0, 0))
        for args in ((SOURCE, SOURCE, 4, VERT, INST, ARGS, 1),
                     (SOURCE, DS, 3, VERT, INST, ARGS, 1),
                     (SOURCE, DS, 4, VERT+1, INST, ARGS, 1),
                     (SOURCE, DS, 4, VERT, INST, ARGS, 2),
                     (SOURCE, DS, 4, VERT, INST, ARGS+1, 1)):
            self.assertFalse(gpu.draw_multisample_point_line_vertices_indirect(*args))
        self.assertTrue(gpu.set_primitive_topology(TOPOLOGY_TRIANGLES, 0))
        self.assertFalse(draw(gpu, 4, 1))
        self.assertTrue(gpu.draw_multisample_vertices_indirect(SOURCE, DS, 4, VERT, INST, ARGS, 1))

    def test_exact_selected_point_span_skips_unmapped_prefix(self):
        offset, start, first_instance = 0x80000, 4095, 63
        vertex = struct.pack("<iiII", 2, 3, 1, COLOR)
        for vertex_size, instance_size, ok in ((16, 8, True), (15, 8, False), (16, 7, False)):
            mem = Memory()
            mem.map(VRAM_BASE, SIZE, "rw")
            mem.map(VRAM_BASE+SOURCE, 2*SIZE, "rw")
            mem.map(VRAM_BASE+DS, 2*DS_SIZE, "rw", struct.pack("<II", DEPTH_MAX, 0)*(2*PIXELS))
            mem.map(VRAM_BASE+offset+start*16, vertex_size, "r", vertex[:vertex_size])
            mem.map(VRAM_BASE+INST+first_instance*8, instance_size, "r", bytes(instance_size))
            mem.map(VRAM_BASE+ARGS, 16, "r", argument(1, 1, start, first_instance))
            gpu = GpuDevice(mem)
            self.assertTrue(gpu.set_primitive_topology(TOPOLOGY_POINTS, 0))
            self.assertEqual(draw(gpu, 2, 1, vertex=offset), ok)
            for plane in range(2):
                at = 3*64+2
                self.assertEqual(mem.read(VRAM_BASE+SOURCE+plane*SIZE+4*at, 4),
                                 struct.pack("<I", COLOR if ok else 0))
                self.assertEqual(mem.read(VRAM_BASE+DS+plane*DS_SIZE+8*at, 8),
                                 struct.pack("<II", 1 if ok else DEPTH_MAX, 0))

    def test_invalid_line_count_and_late_instance_leave_planes_untouched(self):
        mem = memory()
        gpu = GpuDevice(mem)
        configure(mem, gpu, 0, TOPOLOGY_LINES, 2)
        mem.write(VRAM_BASE+VERT, geometry(5, VERTICES[:2]))
        mem.write(VRAM_BASE+INST, instance_bytes(5, ((0, 0, 0), (4, 4, 0))))
        mem.write(VRAM_BASE+SOURCE, b"!"*(4*SIZE))
        mem.write(VRAM_BASE+DS, struct.pack("<II", DEPTH_MAX, 6)*(4*PIXELS))
        before = (surfaces(mem, 4), gpu.present(), state(gpu))
        for args in (argument(1, 1), argument(2, 1, MAX_VERTICES-1),
                     argument(2, 1, 0, DEPTH_MAX), argument(2, 1, DEPTH_MAX),
                     argument(MAX_MULTISAMPLE_INDICES, 2), argument(2, MAX_INSTANCES+1)):
            mem.write(VRAM_BASE+ARGS, args)
            self.assertFalse(draw(gpu, 4, 5))
        mem.write(VRAM_BASE+ARGS, argument(2, 2))
        for second in ((MAX, MAX, 0), (0, 0, 2)):
            mem.write(VRAM_BASE+INST, instance_bytes(5, ((0, 0, 0), second)))
            self.assertFalse(draw(gpu, 4, 5))
        mem.write(VRAM_BASE+INST, instance_bytes(5, ((0, 0, 0), (4, 4, 0))))
        bad = bytearray(geometry(5, VERTICES[:2]))
        bad[-8:-4] = bytes(4)
        mem.write(VRAM_BASE+VERT, bad)
        self.assertFalse(draw(gpu, 4, 5))
        self.assertEqual((surfaces(mem, 4), gpu.present(), state(gpu)), before)
        mem.write(VRAM_BASE+VERT, geometry(5, VERTICES[:2]))
        mem.write(VRAM_BASE+DS+4*DS_SIZE-4, struct.pack("<I", 256))
        malformed = surfaces(mem, 4)
        self.assertFalse(draw(gpu, 4, 5))
        self.assertEqual(surfaces(mem, 4), malformed)

    def test_alias_snapshot_and_wrapped_retry(self):
        mem, ref_mem = memory(), memory()
        gpu, ref = GpuDevice(mem), GpuDevice(ref_mem)
        raw = b"".join(struct.pack("<iiII", *v, 1, COLOR) for v in ((0, 0), (6, 0)))
        translations = struct.pack("<4i", 0, 0, 20, 0)
        for m, g in ((mem, gpu), (ref_mem, ref)):
            self.assertTrue(g.set_primitive_topology(TOPOLOGY_LINES, 0))
            m.write(VRAM_BASE+DS, struct.pack("<II", DEPTH_MAX, 0)*(2*PIXELS))
            m.write(VRAM_BASE+SOURCE, argument(2, 2))
            m.write(VRAM_BASE+SOURCE+16, raw)
            m.write(VRAM_BASE+SOURCE+64, translations)
        verts = ((0,0,1,0,0,1,COLOR), (6,0,1,0,0,1,COLOR))
        self.assertTrue(draw(gpu, 2, 1, SOURCE+16, SOURCE+64, SOURCE))
        reference_draw(ref_mem, ref, 2, 1, verts, ((0,0,0),(20,0,0)), 4)
        self.assertEqual(surfaces(mem, 2), surfaces(ref_mem, 2))
        mem.write(VRAM_BASE+SOURCE, bytes(2*SIZE))
        mem.write(VRAM_BASE+DS, struct.pack("<II", DEPTH_MAX, 0)*(2*PIXELS))
        mem.write(VRAM_BASE+VERT, raw)
        mem.write(VRAM_BASE+INST, translations)
        mem.write(VRAM_BASE+ARGS, argument(2,2,MAX_VERTICES))
        ring = CommandRing(gpu, COMMANDS, 16)
        ring.read_pointer = ring.write_pointer = 14
        words = [DRAW, SOURCE, DS, 2, VERT, INST, ARGS, 1, CMD_FENCE, 115]
        old = surfaces(mem, 2)
        for i, v in enumerate(words):
            mem.write(COMMANDS+4*((14+i)%16), struct.pack("<I", v))
        ring.write_pointer = (14+len(words))%16
        self.assertEqual(ring.doorbell(), 0)
        self.assertEqual(ring.read_pointer, 14)
        self.assertEqual(surfaces(mem, 2), old)
        mem.write(VRAM_BASE+ARGS, argument(2,2))
        self.assertEqual(ring.doorbell(), 2)
        self.assertEqual(gpu.fence, 115)
        for plane in range(2):
            for x in (0, 3, 6, 20, 23, 26):
                self.assertEqual(mem.read(VRAM_BASE+SOURCE+plane*SIZE+4*x, 4), struct.pack("<I", COLOR))

    def test_authored_guarded_point_count_drives_sample_planes(self):
        view = (0,0,16,16)
        commands = [CMD_SET_PRIMITIVE_TOPOLOGY, TOPOLOGY_POINTS, 0]
        for guard in (256, 513):
            commands.extend((CMD_CLIP_PROJECT_GUARDED_POINTS, CLIP, CLIPPED+16,
                             len(POINTS), len(POINTS), ARGS, *view, guard, CLIP_COLOR,
                             DRAW, SOURCE, DS, 2, CLIPPED, INST, ARGS, 1))
        commands.extend((CMD_FENCE, 115, CMD_END))
        image = parse_pe(make_gpu_pe(commands))
        expected = {}
        for point in POINTS:
            item = reference(point, view, 256, 0)
            if item is None:
                continue
            x, y, z, color = item
            for dx in (0, 20):
                if z < expected.get((x+dx,y), (0, DEPTH_MAX))[1]:
                    expected[x+dx,y] = color,z
        for backend in backends():
            cpu = create_pe_cpu(image, return_from_entry=True, gpu=True, backend=backend)
            try:
                cpu.memory.write(VRAM_BASE+CLIP, pack(POINTS, 0))
                cpu.memory.write(VRAM_BASE+ARGS, argument(0,2,1,1))
                cpu.memory.write(VRAM_BASE+INST, struct.pack("<6i", MAX,MAX,0,0,20,0))
                cpu.memory.write(VRAM_BASE+DS, struct.pack("<II", DEPTH_MAX,0)*(2*PIXELS))
                cpu.gpu.set_base_vertex(MAX)
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"], 1)
                self.assertEqual(cpu.gpu.fence, 115)
                self.assertEqual(cpu.gpu.base_vertex, MAX)
                self.assertEqual(cpu.memory.read(VRAM_BASE+ARGS,16), argument(0,2,1,1))
                for plane in range(2):
                    colors = cpu.memory.read(VRAM_BASE+SOURCE+plane*SIZE, SIZE)
                    records = cpu.memory.read(VRAM_BASE+DS+plane*DS_SIZE, DS_SIZE)
                    for y in range(64):
                        for x in range(64):
                            color, z = expected.get((x,y), (0,DEPTH_MAX))
                            self.assertEqual(struct.unpack_from("<I",colors,4*(64*y+x))[0], color)
                            self.assertEqual(struct.unpack_from("<II",records,8*(64*y+x)), (z,0))
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
