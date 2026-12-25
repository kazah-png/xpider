"""Checked indexed triangle batches sharing explicit colour and depth samples."""

import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands
from tests.test_gpu_multisample_depth import DS, DS_SIZE, PIXELS
from tests.test_gpu_multisample_texture import (COMMANDS, INDEX, TEX, VERT, configure,
                                               texture_bytes, vertex_bytes)
from tests.test_gpu_resolve import SIZE, SOURCE, memory
from xpider_emu import codegen
from xpider_emu.gpu import (
    CMD_CLEAR_MULTISAMPLE_DEPTH_STENCIL, CMD_DRAW_MULTISAMPLE_TEXTURED_INDEXED,
    CMD_END, CMD_FENCE, CMD_RESOLVE_COLOR_RECT, CMD_SET_INDEX_FORMAT, CMD_SET_TEXTURE,
    CommandRing, DEPTH_MAX, GpuDevice, MAX_MULTISAMPLE_INDICES, TEXTURE_BC3_SRGB,
    TEXTURE_D32S8, TOPOLOGY_FAN, TOPOLOGY_LINES, TOPOLOGY_LINE_STRIP,
    TOPOLOGY_POINTS, TOPOLOGY_STRIP, TOPOLOGY_TRIANGLES, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu

# Expected assembly is specified independently of the indexed geometry helper.
CASES = (
    (TOPOLOGY_TRIANGLES, (0, 1, 2, 2, 1, 3, 3, 4, 0),
     ((0, 1, 2), (2, 1, 3), (3, 4, 0))),
    (TOPOLOGY_STRIP, (0, 1, 2, 3, 3, 4, None, 4, 3, 0, 2),
     ((0, 1, 2), (2, 1, 3), (2, 3, 3), (3, 3, 4), (4, 3, 0), (0, 3, 2))),
    (TOPOLOGY_FAN, (0, 1, 2, 3, 4, None, 4, 3, 0, 2),
     ((0, 1, 2), (0, 2, 3), (0, 3, 4), (4, 3, 0), (4, 0, 2))),
)

VERTICES = (
    (0, 0, 51, -128, -256, 128, 0xff8080ff),
    (9, 0, 177, 1280, 64, 512, 0x8090ff00),
    (0, 9, 91, 128, 1152, 256, 0x9000ffff),
    (9, 9, 23, 1000, 1000, 384, 0xe0ff00ff),
    (4, 3, 11, 512, 512, 128, 0xff00ff80),
)


def index_bytes(indices, width):
    return b"".join((i if i is not None else (1 << (width*8))-1).to_bytes(width, "little")
                    for i in indices)


def surfaces(mem, samples):
    return (mem.read(VRAM_BASE+SOURCE, samples*SIZE),
            mem.read(VRAM_BASE+DS, samples*DS_SIZE))


def init(mem, gpu, samples, verts=VERTICES):
    mem.write(VRAM_BASE+TEX, b"\xff"*4)
    mem.write(VRAM_BASE+VERT, vertex_bytes(verts))
    mem.write(VRAM_BASE+INDEX, index_bytes((0, 1, 2, 2, 1, 3), 4))
    assert gpu.set_texture(TEX, 1, 1)
    assert gpu.clear_multisample_depth_stencil(DS, samples, DEPTH_MAX, 0)


class MultisampleIndexedTests(unittest.TestCase):
    def test_seeded_batches_match_explicit_triangle_sequence(self):
        rng = random.Random(68125)
        case = 0
        for samples in (2, 4, 8):
            for width in (2, 4):
                for shaded in (0, 1):
                    for mode, logical, triangles in CASES:
                        for base in (-2, 2):
                            fmt = (0, TEXTURE_BC3_SRGB, TEXTURE_D32S8)[case % 3]
                            raw = texture_bytes(rng, fmt)
                            verts = tuple(v if shaded else v[:6] for v in VERTICES)
                            # Test both signed rebasing directions, including
                            # the loaded prefix preceding the first live vertex.
                            prefix = (verts[0],)*max(base, 0)
                            indices = tuple(None if i is None else i+max(-base, 0)
                                            for i in logical)
                            initial = rng.randbytes(samples*SIZE)
                            depth = b"".join(struct.pack("<II", rng.randrange(256), rng.randrange(256))
                                             for _ in range(samples*PIXELS))
                            mem, ref_mem = memory(), memory()
                            gpu, ref = GpuDevice(mem), GpuDevice(ref_mem)
                            for m, g in ((mem, gpu), (ref_mem, ref)):
                                m.write(VRAM_BASE+TEX, raw)
                                m.write(VRAM_BASE+SOURCE, initial)
                                m.write(VRAM_BASE+DS, depth)
                                configure(g, fmt, case)
                            mem.write(VRAM_BASE+VERT, vertex_bytes(prefix+verts))
                            # Ordinary packed indices need not be DWORD aligned.
                            mem.write(VRAM_BASE+INDEX+1, index_bytes(indices, width))
                            self.assertTrue(gpu.set_index_format(width))
                            self.assertTrue(gpu.set_primitive_topology(mode, int(mode != TOPOLOGY_TRIANGLES)))
                            self.assertTrue(gpu.set_base_vertex(base & 0xffffffff))
                            self.assertTrue(gpu.draw_multisample_textured_indexed(
                                SOURCE, DS, samples, VERT, INDEX+1, len(indices), shaded))
                            for tri in triangles:
                                ref_mem.write(VRAM_BASE+VERT, vertex_bytes(tuple(verts[i] for i in tri)))
                                self.assertTrue(ref.draw_multisample_textured_triangle(
                                    SOURCE, DS, samples, VERT, shaded))
                            self.assertEqual(surfaces(mem, samples), surfaces(ref_mem, samples),
                                             (samples, width, shaded, mode, base, case))
                            self.assertEqual(mem.read(VRAM_BASE+TEX, len(raw)), raw)
                            self.assertEqual(gpu.present(), bytes(SIZE))
                            self.assertEqual(gpu.depth, [DEPTH_MAX]*PIXELS)
                            self.assertEqual(gpu.stencil, bytearray(PIXELS))
                            self.assertEqual((gpu.base_vertex, gpu.index_width, gpu.primitive_topology),
                                             (base, width, mode))
                            case += 1
        self.assertEqual(case, 72)

    def test_shared_destinations_follow_primitive_order_and_snapshot_aliased_inputs(self):
        verts = ((0, 0, 8, 0, 0, 256, 0xff0000ff),
                 (63, 0, 8, 0, 0, 256, 0xff0000ff),
                 (0, 63, 8, 0, 0, 256, 0xff0000ff),
                 (0, 0, 2, 0, 0, 256, 0xff00ff00),
                 (9, 0, 2, 0, 0, 256, 0xff00ff00),
                 (0, 9, 2, 0, 0, 256, 0xff00ff00))
        raw = vertex_bytes(verts)
        indices = index_bytes(range(6), 4)
        mem, ref_mem = memory(), memory()
        gpu, ref = GpuDevice(mem), GpuDevice(ref_mem)
        for m, g in ((mem, gpu), (ref_mem, ref)):
            init(m, g, 4, verts)
            m.write(VRAM_BASE+SOURCE, raw)
            m.write(VRAM_BASE+SOURCE+256, indices)
        self.assertTrue(gpu.draw_multisample_textured_indexed(
            SOURCE, DS, 4, SOURCE, SOURCE+256, 6, 1))
        for tri in (verts[:3], verts[3:]):
            ref_mem.write(VRAM_BASE+VERT, vertex_bytes(tri))
            self.assertTrue(ref.draw_multisample_textured_triangle(SOURCE, DS, 4, VERT, 1))
        self.assertEqual(surfaces(mem, 4), surfaces(ref_mem, 4))
        self.assertNotEqual(mem.read(VRAM_BASE+SOURCE, len(raw)), raw)
        self.assertNotEqual(mem.read(VRAM_BASE+SOURCE+256, len(indices)), indices)
        for plane in range(4):
            self.assertEqual(mem.read(VRAM_BASE+SOURCE+plane*SIZE, 4), b"\0\xff\0\xff")
            self.assertEqual(mem.read(VRAM_BASE+DS+plane*DS_SIZE, 8), struct.pack("<II", 2, 0))

    def test_ordered_blend_and_stencil_use_prior_primitive_results(self):
        verts = ((0, 0, 5, 0, 0, 256), (2, 0, 5, 0, 0, 256), (0, 2, 5, 0, 0, 256))
        mem = memory()
        gpu = GpuDevice(mem)
        texel = bytes((20, 40, 60, 255))
        mem.write(VRAM_BASE+TEX, texel)
        mem.write(VRAM_BASE+VERT, vertex_bytes(verts))
        mem.write(VRAM_BASE+INDEX, index_bytes((0, 1, 2)*2, 4))
        self.assertTrue(gpu.set_texture(TEX, 1, 1))
        self.assertTrue(gpu.set_blend(2))  # additive, opaque source
        self.assertTrue(gpu.set_stencil_state(1, 7, 0, 255, 255, 0, 4, 3))
        for comparison, color, stencil in ((7, bytes((40, 80, 120, 255)), 7),
                                           (1, texel, 5)):
            self.assertTrue(gpu.set_depth_state(comparison, 1))
            self.assertTrue(gpu.clear_multisample_depth_stencil(DS, 4, DEPTH_MAX, 5))
            mem.write(VRAM_BASE+SOURCE, bytes(4*SIZE))
            self.assertTrue(gpu.draw_multisample_textured_indexed(
                SOURCE, DS, 4, VERT, INDEX, 6, 0))
            for plane in range(4):
                self.assertEqual(mem.read(VRAM_BASE+SOURCE+plane*SIZE, 4), color)
                self.assertEqual(mem.read(VRAM_BASE+DS+plane*DS_SIZE, 8),
                                 struct.pack("<II", 5, stencil))
                self.assertEqual(mem.read(VRAM_BASE+SOURCE+plane*SIZE+4*3, 4), bytes(4))

    def test_invalid_late_indices_vertices_topologies_and_flags_leave_both_surfaces(self):
        mem = memory()
        gpu = GpuDevice(mem)
        init(mem, gpu, 2)
        old = surfaces(mem, 2)

        def reject(*args):
            self.assertFalse(gpu.draw_multisample_textured_indexed(*args))
            self.assertEqual(surfaces(mem, 2), old)

        for count in (0, True, 5, MAX_MULTISAMPLE_INDICES+1, 0xffffffff):
            reject(SOURCE, DS, 2, VERT, INDEX, count, 1)
        for shaded in (2, True, 0xffffffff):
            reject(SOURCE, DS, 2, VERT, INDEX, 6, shaded)
        for mode in (TOPOLOGY_POINTS, TOPOLOGY_LINES, TOPOLOGY_LINE_STRIP):
            self.assertTrue(gpu.set_primitive_topology(mode, 0))
            reject(SOURCE, DS, 2, VERT, INDEX, 6, 1)
        self.assertTrue(gpu.set_primitive_topology(TOPOLOGY_TRIANGLES, 0))
        for args in ((SOURCE, DS, 3, VERT, INDEX, 6, 1),
                     (SOURCE, SOURCE, 2, VERT, INDEX, 6, 1),
                     (SOURCE, DS, 2, VERT+1, INDEX, 6, 1),
                     (SOURCE, DS, 2, VERT, VRAM_SIZE-23, 6, 1)):
            reject(*args)
        mem.write(VRAM_BASE+INDEX, index_bytes((0, 1, 2, 2, 1, 4096), 4))
        reject(SOURCE, DS, 2, VERT, INDEX, 6, 1)
        mem.write(VRAM_BASE+INDEX, index_bytes((0, 1, 2, 2, 1, 3), 4))
        self.assertTrue(gpu.set_base_vertex(0xffffffff))
        reject(SOURCE, DS, 2, VERT, INDEX, 6, 1)
        self.assertTrue(gpu.set_base_vertex(0))
        # Last vertex is invalid. No otherwise valid first triangle may commit.
        mem.write(VRAM_BASE+VERT+3*28+20, bytes(4))
        reject(SOURCE, DS, 2, VERT, INDEX, 6, 1)
        mem.write(VRAM_BASE+VERT, vertex_bytes(VERTICES))
        # Even a late unused record in the loaded prefix must be valid.
        mem.write(VRAM_BASE+VERT+3*28+20, bytes(4))
        mem.write(VRAM_BASE+INDEX, index_bytes((0, 1, 2, 2, 1, 4), 4))
        reject(SOURCE, DS, 2, VERT, INDEX, 6, 1)

    def test_full_surface_and_mip_validation_before_any_publication(self):
        mem = memory()
        gpu = GpuDevice(mem)
        init(mem, gpu, 4)
        # Last stencil DWORD, even though no triangle reaches that sample.
        mem.write(VRAM_BASE+DS+4*DS_SIZE-4, struct.pack("<I", 256))
        before = surfaces(mem, 4)
        self.assertFalse(gpu.draw_multisample_textured_indexed(SOURCE, DS, 4, VERT, INDEX, 6, 1))
        self.assertEqual(surfaces(mem, 4), before)
        self.assertTrue(gpu.clear_multisample_depth_stencil(DS, 4, DEPTH_MAX, 0))
        gpu.set_scissor(0, 0, 0, 0)
        for target in (SOURCE, DS):
            self.assertTrue(gpu.set_texture_mips(target-8, 2, 1, 2))
            self.assertTrue(gpu.set_texture_lod(1))
            before = surfaces(mem, 4)
            self.assertFalse(gpu.draw_multisample_textured_indexed(SOURCE, DS, 4, VERT, INDEX, 6, 1))
            self.assertEqual(surfaces(mem, 4), before)
            self.assertTrue(gpu.set_texture_level(0))
            self.assertTrue(gpu.draw_multisample_textured_indexed(SOURCE, DS, 4, VERT, INDEX, 6, 1))
            self.assertEqual(surfaces(mem, 4), before)

    def test_exact_input_span_and_bounded_restart_only_stream(self):
        mem = Memory()
        mem.map(VRAM_BASE, SIZE, "rw")
        mem.map(VRAM_BASE+SOURCE, 2*SIZE, "rw")
        mem.map(VRAM_BASE+DS, 2*DS_SIZE, "rw")
        mem.map(VRAM_BASE+TEX, 4, "r", b"\xff"*4)
        verts = vertex_bytes(VERTICES[:4])
        mem.map(VRAM_BASE+VERT, len(verts)-1, "r", verts[:-1])
        idx = index_bytes((0, 1, 2, 2, 1, 3), 2)
        mem.map(VRAM_BASE+INDEX, len(idx), "r", idx)
        gpu = GpuDevice(mem)
        self.assertTrue(gpu.set_texture(TEX, 1, 1))
        self.assertTrue(gpu.set_index_format(2))
        self.assertTrue(gpu.clear_multisample_depth_stencil(DS, 2, DEPTH_MAX, 0))
        before = surfaces(mem, 2)
        self.assertFalse(gpu.draw_multisample_textured_indexed(SOURCE, DS, 2, VERT, INDEX, 6, 1))
        self.assertEqual(surfaces(mem, 2), before)
        mem.unmap(VRAM_BASE+VERT, len(verts)-1)
        mem.map(VRAM_BASE+VERT, len(verts), "r", verts)
        self.assertTrue(gpu.draw_multisample_textured_indexed(SOURCE, DS, 2, VERT, INDEX, 6, 1))
        self.assertNotEqual(surfaces(mem, 2), before)
        mem.unmap(VRAM_BASE+INDEX, len(idx))
        mem.map(VRAM_BASE+INDEX, 2*MAX_MULTISAMPLE_INDICES, "r", b"\xff"*(2*MAX_MULTISAMPLE_INDICES))
        self.assertTrue(gpu.set_primitive_topology(TOPOLOGY_STRIP, 1))
        self.assertTrue(gpu.set_base_vertex(0x80000000))
        before = surfaces(mem, 2)
        self.assertTrue(gpu.draw_multisample_textured_indexed(
            SOURCE, DS, 2, VRAM_SIZE-4, INDEX, MAX_MULTISAMPLE_INDICES, 1))
        self.assertFalse(gpu.draw_multisample_textured_indexed(
            SOURCE, DS, 2, VRAM_SIZE-4, INDEX, MAX_MULTISAMPLE_INDICES+1, 1))
        self.assertEqual(surfaces(mem, 2), before)

    def test_split_ring_consumes_only_a_complete_valid_batch(self):
        mem, ref_mem = memory(), memory()
        gpu, ref = GpuDevice(mem), GpuDevice(ref_mem)
        for m, g in ((mem, gpu), (ref_mem, ref)):
            init(m, g, 2)
        self.assertTrue(ref.draw_multisample_textured_indexed(SOURCE, DS, 2, VERT, INDEX, 6, 1))
        before = surfaces(mem, 2)
        ring = CommandRing(gpu, COMMANDS, 16)
        ring.read_pointer = ring.write_pointer = 12
        packet = [CMD_DRAW_MULTISAMPLE_TEXTURED_INDEXED, SOURCE, DS, 2, VERT, INDEX, 6, 2]
        for i, word in enumerate(packet):
            write_commands(mem, [word], COMMANDS+((12+i)%16)*4)
            ring.write_pointer = (13+i)%16
            self.assertEqual(ring.doorbell(), 0)
            self.assertEqual(ring.read_pointer, 12)
            self.assertEqual(surfaces(mem, 2), before)
        write_commands(mem, [1], COMMANDS+3*4)
        self.assertEqual(ring.doorbell(), 1)
        self.assertEqual(ring.read_pointer, 4)
        self.assertEqual(surfaces(mem, 2), surfaces(ref_mem, 2))

    def test_guest_two_triangles_resolve_and_fence_all_backend_selections(self):
        verts = ((0, 0, 2, 0, 0, 256, 0xff0000ff),
                 (1, 0, 2, 0, 0, 256, 0xff0000ff),
                 (0, 1, 2, 0, 0, 256, 0xff0000ff),
                 (1, 0, 3, 0, 0, 256, 0xff00ff00),
                 (1, 1, 3, 0, 0, 256, 0xff00ff00),
                 (0, 1, 3, 0, 0, 256, 0xff00ff00))
        for shaded in (0, 1):
            packet = [CMD_CLEAR_MULTISAMPLE_DEPTH_STENCIL, DS, 4, DEPTH_MAX, 0,
                      CMD_SET_TEXTURE, TEX, 1, 1, CMD_SET_INDEX_FORMAT, 2,
                      CMD_DRAW_MULTISAMPLE_TEXTURED_INDEXED, SOURCE, DS, 4, VERT, INDEX, 6, shaded,
                      CMD_RESOLVE_COLOR_RECT, SOURCE, 4, 0, 0, 7, 8, 1, 1,
                      CMD_FENCE, 68, CMD_END]
            image = parse_pe(make_gpu_pe(packet))
            for backend in ("interpreter", "jit", "native", "block"):
                if backend == "native" and load_library() is None: continue
                if backend == "block" and not codegen.available(): continue
                with self.subTest(shaded=shaded, backend=backend):
                    cpu = create_pe_cpu(image, return_from_entry=True, gpu=True, backend=backend)
                    try:
                        cpu.memory.write(VRAM_BASE+TEX, b"\xff"*4)
                        cpu.memory.write(VRAM_BASE+VERT, vertex_bytes(tuple(v if shaded else v[:6] for v in verts)))
                        cpu.memory.write(VRAM_BASE+INDEX, index_bytes(range(6), 2))
                        cpu.run(max_steps=100)
                        self.assertEqual(cpu.regs["rax"], 1)
                        self.assertEqual(cpu.gpu.fence, 68)
                        self.assertEqual(cpu.gpu.pixel(7, 8), 0xff00bf40 if shaded else 0xffffffff)
                        for plane in range(4):
                            self.assertEqual(cpu.memory.read(VRAM_BASE+DS+plane*DS_SIZE, 8),
                                             struct.pack("<II", 2 if plane == 0 else 3, 0))
                    finally:
                        if cpu.native_runner is not None: cpu.native_runner.close()
