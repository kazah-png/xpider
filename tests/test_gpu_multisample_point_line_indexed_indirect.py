"""Indexed indirect point/line batches on explicit colour/depth sample planes."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe
from tests.test_gpu_indirect import ARGS, CODE, INST, COLOR, argument, geometry, instance_bytes, configure, prepare
from tests.test_gpu_multisample_depth import DS, DS_SIZE, PIXELS
from tests.test_gpu_multisample_indexed import VERTICES, index_bytes, surfaces
from tests.test_gpu_multisample_texture import VERT, INDEX
from tests.test_gpu_resolve import COMMANDS, SIZE, SOURCE, memory
from tests.test_gpu_texture_array import state
from tests.test_gpu_multisample_point_line_indirect import reference_draw
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_DRAW_MULTISAMPLE_POINT_LINE_INDEXED_INDIRECT as DRAW,
    CMD_SET_PRIMITIVE_TOPOLOGY, CMD_RUN_SCALAR, CMD_FENCE, CMD_END, CommandRing,
    DEPTH_MAX, GpuDevice, MAX_MULTISAMPLE_INDICES, MAX_INSTANCES,
    TOPOLOGY_POINTS, TOPOLOGY_LINES, TOPOLOGY_LINE_STRIP, TOPOLOGY_TRIANGLES,
    VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

MAX = 0x7fffffff


def draw(gpu, samples, mode, vertex=VERT, index=INDEX, instance=INST, args=ARGS):
    return gpu.draw_multisample_point_line_indexed_indirect(
        SOURCE, DS, samples, vertex, index, instance, args, mode)


class SampleIndexedPointLineIndirectTests(unittest.TestCase):
    def test_all_layouts_compare_independent_primitive_and_instance_expansion(self):
        rng = random.Random(11601)
        cases = (
            (TOPOLOGY_POINTS, (0, 1, 4, 0), (0, 1, 4, 0), TOPOLOGY_POINTS),
            (TOPOLOGY_LINES, (0, 3, 4, 4, 1, 2), (0, 3, 4, 4, 1, 2), TOPOLOGY_LINES),
            (TOPOLOGY_LINE_STRIP, (None, 0, 1, 1, None, 4, 2, 0, None),
             (0, 1, 1, 1, 4, 2, 2, 0), TOPOLOGY_LINES),
        )
        checks = 0
        for samples in (2, 4, 8):
            for mode in (1, 4, 5):
                for topology, logical, expanded, ref_topology in cases:
                    for width in (2, 4):
                        for base in (-2, 2):
                            mem, ref_mem = memory(), memory()
                            gpu, ref = GpuDevice(mem), GpuDevice(ref_mem)
                            initial = rng.randbytes(samples*SIZE)
                            ds = struct.pack("<II", DEPTH_MAX, 17)*(samples*PIXELS)
                            positions = rng.sample([(x, y) for x in range(8) for y in range(8)], samples)
                            for m, g, t in ((mem, gpu, topology), (ref_mem, ref, ref_topology)):
                                configure(m, g, checks, t, width)
                                self.assertTrue(g.set_primitive_topology(t, int(t == TOPOLOGY_LINE_STRIP)))
                                m.write(VRAM_BASE+0x1d000, bytes(v for pos in positions for v in pos))
                                self.assertTrue(g.set_multisample_positions(samples, 0x1d000))
                                m.write(VRAM_BASE+SOURCE, initial)
                                m.write(VRAM_BASE+DS, ds)
                            instances = ((-1, 2, 1), (3, -1, 0))
                            prepare(mem, ref_mem, mode, logical, width, base, instances, 3, 2)
                            self.assertTrue(gpu.set_base_vertex(MAX))
                            old = state(gpu)
                            record = mem.read(VRAM_BASE+ARGS, 20)
                            self.assertTrue(draw(gpu, samples, mode, index=INDEX+1, instance=INST+1))
                            reference_draw(ref_mem, ref, samples, mode,
                                           tuple(VERTICES[i] for i in expanded), instances, width)
                            self.assertEqual(surfaces(mem, samples), surfaces(ref_mem, samples),
                                             (mode, samples, topology, width, base))
                            self.assertEqual(state(gpu), old)
                            self.assertEqual(gpu.base_vertex, MAX)
                            self.assertEqual(gpu.present(), bytes(SIZE))
                            self.assertEqual(gpu.depth, [DEPTH_MAX]*PIXELS)
                            self.assertEqual(gpu.stencil, bytearray(PIXELS))
                            self.assertEqual(mem.read(VRAM_BASE+ARGS, 20), record)
                            checks += 1
        self.assertEqual(checks, 108)

    def test_zero_counts_structural_validation_and_old_packet_contract(self):
        off = VRAM_SIZE-20
        for length, perm in ((19, "r"), (20, "w"), (20, "r")):
            mem = Memory()
            raw = argument(0, 64, DEPTH_MAX, -7, DEPTH_MAX)
            mem.map(VRAM_BASE+off, length, perm, raw[:length])
            gpu = GpuDevice(mem)
            self.assertTrue(gpu.set_primitive_topology(TOPOLOGY_POINTS, 0))
            for mode in (1, 4, 5):
                self.assertEqual(draw(gpu, 4, mode, args=off), length == 20 and perm == "r")
                self.assertFalse(gpu.draw_multisample_indexed_indirect(
                    SOURCE, DS, 4, VERT, INDEX, INST, off, mode))
                self.assertFalse(gpu.draw_multisample_vertices_indirect(
                    SOURCE, DS, 4, VERT, INST, off, mode))
        mem = memory()
        gpu = GpuDevice(mem)
        gpu.set_primitive_topology(TOPOLOGY_LINES, 0)
        gpu.set_base_vertex(MAX)
        for n, m, ok in ((0, 0, True), (MAX_MULTISAMPLE_INDICES, 0, True),
                         (0, MAX_INSTANCES, True), (MAX_MULTISAMPLE_INDICES+1, 0, False),
                         (0, MAX_INSTANCES+1, False), (MAX_MULTISAMPLE_INDICES, 2, False)):
            mem.write(VRAM_BASE+ARGS, argument(n, m, DEPTH_MAX, -7, DEPTH_MAX))
            self.assertEqual(draw(gpu, 4, 5), ok)
            self.assertEqual(gpu.base_vertex, MAX)
        mem.write(VRAM_BASE+ARGS, argument(0, 0))
        for args in ((SOURCE, SOURCE, 4, VERT, INDEX, INST, ARGS, 1),
                     (SOURCE, DS, 3, VERT, INDEX, INST, ARGS, 1),
                     (SOURCE, DS, 4, VERT+1, INDEX, INST, ARGS, 1),
                     (SOURCE, DS, 4, VERT, VRAM_SIZE, INST, ARGS, 1),
                     (SOURCE, DS, 4, VERT, INDEX, INST, ARGS, 2),
                     (SOURCE, DS, 4, VERT, INDEX, INST, ARGS+1, 1)):
            self.assertFalse(gpu.draw_multisample_point_line_indexed_indirect(*args))
        gpu.set_primitive_topology(TOPOLOGY_TRIANGLES, 0)
        self.assertFalse(draw(gpu, 4, 1))
        self.assertTrue(gpu.draw_multisample_indexed_indirect(SOURCE, DS, 4, VERT, INDEX, INST, ARGS, 1))

    def test_selected_index_and_instance_spans_skip_unmapped_prefix(self):
        vertex = struct.pack("<iiII", 2, 3, 1, COLOR)
        for width in (2, 4):
            for index_size, instance_size, ok in ((width, 8, True), (width-1, 8, False), (width, 7, False)):
                mem = Memory()
                mem.map(VRAM_BASE, SIZE, "rw")
                mem.map(VRAM_BASE+SOURCE, 2*SIZE, "rw")
                mem.map(VRAM_BASE+DS, 2*DS_SIZE, "rw", struct.pack("<II", DEPTH_MAX, 0)*(2*PIXELS))
                mem.map(VRAM_BASE+VERT, 16, "r", vertex)
                mem.map(VRAM_BASE+INDEX+7*width, index_size, "r", (19).to_bytes(width, "little")[:index_size])
                mem.map(VRAM_BASE+INST+63*8, instance_size, "r", bytes(instance_size))
                mem.map(VRAM_BASE+ARGS, 20, "r", argument(1, 1, 7, -19, 63))
                gpu = GpuDevice(mem)
                gpu.set_index_format(width)
                gpu.set_primitive_topology(TOPOLOGY_POINTS, 0)
                gpu.set_base_vertex(MAX)
                self.assertEqual(draw(gpu, 2, 1), ok)
                self.assertEqual(gpu.base_vertex, MAX)
                for plane in range(2):
                    at = 3*64+2
                    self.assertEqual(mem.read(VRAM_BASE+SOURCE+plane*SIZE+4*at, 4),
                                     struct.pack("<I", COLOR if ok else 0))
                    self.assertEqual(mem.read(VRAM_BASE+DS+plane*DS_SIZE+8*at, 8),
                                     struct.pack("<II", 1 if ok else DEPTH_MAX, 0))

    def test_invalid_indices_restart_and_late_instance_leave_planes_untouched(self):
        mem = memory()
        gpu = GpuDevice(mem)
        configure(mem, gpu, 0, TOPOLOGY_LINES, 2)
        mem.write(VRAM_BASE+VERT, geometry(5, VERTICES[:2]))
        mem.write(VRAM_BASE+INDEX, index_bytes((0, 1), 2))
        mem.write(VRAM_BASE+INST, instance_bytes(5, ((0, 0, 0), (4, 4, 0))))
        mem.write(VRAM_BASE+SOURCE, b"!"*(4*SIZE))
        mem.write(VRAM_BASE+DS, struct.pack("<II", DEPTH_MAX, 6)*(4*PIXELS))
        gpu.set_base_vertex(MAX)
        before = (surfaces(mem, 4), gpu.present(), state(gpu))
        for args in (argument(1, 1), argument(2, 1, DEPTH_MAX),
                     argument(2, 1, 0, -1), argument(2, 1, 0, MAX),
                     argument(2, 1, 0, 0, DEPTH_MAX),
                     argument(MAX_MULTISAMPLE_INDICES, 2), argument(2, MAX_INSTANCES+1)):
            mem.write(VRAM_BASE+ARGS, args)
            self.assertFalse(draw(gpu, 4, 5))
            self.assertEqual(gpu.base_vertex, MAX)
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
        # All-cut strip succeeds without fetching vertices. Without restart,
        # the same raw marker is an out-of-range index.
        mem.write(VRAM_BASE+INDEX, index_bytes((None, None), 2))
        gpu.set_primitive_topology(TOPOLOGY_LINE_STRIP, 0)
        self.assertFalse(draw(gpu, 4, 5))
        gpu.set_primitive_topology(TOPOLOGY_LINE_STRIP, 1)
        self.assertTrue(draw(gpu, 4, 5, vertex=VRAM_SIZE-4))
        self.assertEqual(surfaces(mem, 4), before[0])
        mem.write(VRAM_BASE+INDEX, index_bytes((0, 1), 2))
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
            g.set_index_format(2)
            g.set_primitive_topology(TOPOLOGY_LINES, 0)
            m.write(VRAM_BASE+DS, struct.pack("<II", DEPTH_MAX, 0)*(2*PIXELS))
            m.write(VRAM_BASE+SOURCE, argument(2, 2, 0, -2))
            m.write(VRAM_BASE+SOURCE+20, raw)
            m.write(VRAM_BASE+SOURCE+56, index_bytes((2, 3), 2))
            m.write(VRAM_BASE+SOURCE+64, translations)
        verts = ((0,0,1,0,0,1,COLOR), (6,0,1,0,0,1,COLOR))
        gpu.set_base_vertex(MAX)
        self.assertTrue(draw(gpu, 2, 1, SOURCE+20, SOURCE+56, SOURCE+64, SOURCE))
        reference_draw(ref_mem, ref, 2, 1, verts, ((0,0,0),(20,0,0)), 2)
        self.assertEqual(surfaces(mem, 2), surfaces(ref_mem, 2))
        mem.write(VRAM_BASE+SOURCE, bytes(2*SIZE))
        mem.write(VRAM_BASE+DS, struct.pack("<II", DEPTH_MAX, 0)*(2*PIXELS))
        mem.write(VRAM_BASE+VERT, raw)
        mem.write(VRAM_BASE+INDEX, index_bytes((2, 3), 2))
        mem.write(VRAM_BASE+INST, translations)
        mem.write(VRAM_BASE+ARGS, argument(2,2,DEPTH_MAX,-2))
        ring = CommandRing(gpu, COMMANDS, 16)
        ring.read_pointer = ring.write_pointer = 14
        words = [DRAW, SOURCE, DS, 2, VERT, INDEX, INST, ARGS, 1, CMD_FENCE, 116]
        old = surfaces(mem, 2)
        for i, v in enumerate(words):
            mem.write(COMMANDS+4*((14+i)%16), struct.pack("<I", v))
        ring.write_pointer = (14+len(words))%16
        self.assertEqual(ring.doorbell(), 0)
        self.assertEqual(ring.read_pointer, 14)
        self.assertEqual(surfaces(mem, 2), old)
        self.assertEqual(gpu.base_vertex, MAX)
        mem.write(VRAM_BASE+ARGS, argument(2,2,0,-2))
        self.assertEqual(ring.doorbell(), 2)
        self.assertEqual(gpu.fence, 116)
        self.assertEqual(gpu.base_vertex, MAX)
        for plane in range(2):
            for x in (0, 3, 6, 20, 23, 26):
                self.assertEqual(mem.read(VRAM_BASE+SOURCE+plane*SIZE+4*x, 4), struct.pack("<I", COLOR))

    def test_authored_scalar_count_draws_lines_and_suppresses_zero(self):
        commands = [CMD_SET_PRIMITIVE_TOPOLOGY, TOPOLOGY_LINES, 0,
                    CMD_RUN_SCALAR, CODE, 2, ARGS,
                    DRAW, SOURCE, DS, 2, VERT, INDEX, INST, ARGS, 1,
                    CMD_RUN_SCALAR, CODE+8, 1, ARGS,
                    DRAW, SOURCE, DS, 2, VERT, INDEX, INST, ARGS, 1,
                    CMD_FENCE, 116, CMD_END]
        image = parse_pe(make_gpu_pe(commands))
        for backend in backends():
            cpu = create_pe_cpu(image, return_from_entry=True, gpu=True, backend=backend)
            try:
                cpu.memory.write(VRAM_BASE+VERT, b"".join(
                    struct.pack("<iiII", x, 3, 1, COLOR) for x in (2, 8)))
                cpu.memory.write(VRAM_BASE+INDEX, struct.pack("<3I", DEPTH_MAX, 2, 3))
                cpu.memory.write(VRAM_BASE+INST, struct.pack("<6i", MAX,MAX,0,0,20,0))
                cpu.memory.write(VRAM_BASE+ARGS, argument(0,2,1,-2,1))
                cpu.memory.write(VRAM_BASE+DS, struct.pack("<II", DEPTH_MAX,0)*(2*PIXELS))
                cpu.memory.write(VRAM_BASE+CODE, struct.pack("<3I", 0xbe800382,0xbf810000,0xbf810000))
                cpu.gpu.set_base_vertex(MAX)
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"], 1)
                self.assertEqual(cpu.gpu.fence, 116)
                self.assertEqual(cpu.gpu.base_vertex, MAX)
                self.assertEqual(cpu.memory.read(VRAM_BASE+ARGS,20), argument(0,2,1,-2,1))
                for plane in range(2):
                    colors = cpu.memory.read(VRAM_BASE+SOURCE+plane*SIZE, SIZE)
                    records = cpu.memory.read(VRAM_BASE+DS+plane*DS_SIZE, DS_SIZE)
                    for y in range(64):
                        for x in range(64):
                            covered = y == 3 and (2 <= x <= 8 or 22 <= x <= 28)
                            self.assertEqual(struct.unpack_from("<I",colors,4*(64*y+x))[0],
                                             COLOR if covered else 0)
                            self.assertEqual(struct.unpack_from("<II",records,8*(64*y+x)),
                                             (1 if covered else DEPTH_MAX, 0))
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
