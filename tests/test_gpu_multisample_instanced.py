"""Layered indexed instances sharing staged explicit multisample attachments."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands
from tests.test_gpu_multisample_depth import DS, DS_SIZE, PIXELS
from tests.test_gpu_multisample_texture import (COMMANDS, INDEX, TEX, VERT, configure,
                                               texture_bytes, vertex_bytes)
from tests.test_gpu_multisample_indexed import CASES, VERTICES, index_bytes, surfaces
from tests.test_gpu_resolve import SIZE, SOURCE, memory
from tests.test_gpu_texture_array import state
from xpider_emu import codegen
from xpider_emu.gpu import (
    CMD_CLEAR_MULTISAMPLE_DEPTH_STENCIL, CMD_DRAW_MULTISAMPLE_TEXTURED_ARRAY_INSTANCED,
    CMD_END, CMD_FENCE, CMD_RESOLVE_COLOR_RECT, CMD_SET_INDEX_FORMAT,
    CMD_SET_TEXTURE_ARRAY, CMD_SET_TEXTURE_LAYER,
    CommandRing, DEPTH_MAX, GpuDevice, MAX_MULTISAMPLE_INDICES, TEXTURE_BC3_SRGB,
    TEXTURE_D32S8, TOPOLOGY_POINTS, TOPOLOGY_LINES, TOPOLOGY_LINE_STRIP,
    TOPOLOGY_TRIANGLES, TOPOLOGY_STRIP, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu

INST = 0x1a000


def instances_bytes(instances):
    return b"".join(struct.pack("<iiI", *instance) for instance in instances)


def translated(vertices, dx, dy):
    return tuple((v[0]+dx, v[1]+dy, *v[2:]) for v in vertices)


def initialize(mem, gpu, samples):
    verts = ((0, 0, 5, 0, 0, 256), (3, 0, 5, 0, 0, 256), (0, 3, 5, 0, 0, 256))
    mem.write(VRAM_BASE+VERT, vertex_bytes(verts))
    mem.write(VRAM_BASE+INDEX, index_bytes((0, 1, 2), 2))
    mem.write(VRAM_BASE+INST, instances_bytes(((0, 0, 0), (0, 0, 1), (0, 0, 0))))
    mem.write(VRAM_BASE+TEX, bytes((20, 40, 60, 255, 10, 20, 30, 255)))
    assert gpu.set_texture_array(TEX, 1, 1, 1, 0, 2)
    assert gpu.set_texture_layer(1)
    assert gpu.set_index_format(2)
    assert gpu.clear_multisample_depth_stencil(DS, samples, DEPTH_MAX, 0)
    return verts


class MultisampleInstancedTests(unittest.TestCase):
    def test_seeded_batches_match_translated_explicit_triangle_sequences(self):
        rng = random.Random(70064)
        case = 0
        for samples in (2, 4, 8):
            for width in (2, 4):
                for shaded in (0, 1):
                    for mode, logical, triangles in CASES:
                        for base in (-2, 2):
                            fmt = (0, TEXTURE_BC3_SRGB, TEXTURE_D32S8)[case % 3]
                            raw = texture_bytes(rng, fmt)
                            verts = tuple(v if shaded else v[:6] for v in VERTICES)
                            prefix = (verts[0],)*max(base, 0)
                            indices = tuple(None if i is None else i+max(-base, 0)
                                            for i in logical)
                            instances = ((-1, 1, 1), (2, -1, 0), (1, 0, 1))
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
                            old_state = state(gpu)
                            mem.write(VRAM_BASE+VERT, vertex_bytes(prefix+verts))
                            mem.write(VRAM_BASE+INDEX+1, index_bytes(indices, width))
                            mem.write(VRAM_BASE+INST+1, instances_bytes(instances))
                            self.assertTrue(gpu.set_index_format(width))
                            self.assertTrue(gpu.set_primitive_topology(mode, int(mode != TOPOLOGY_TRIANGLES)))
                            self.assertTrue(gpu.set_base_vertex(base & 0xffffffff))
                            self.assertTrue(gpu.draw_multisample_textured_array_instanced(
                                SOURCE, DS, samples, VERT, INDEX+1, len(indices), INST+1, len(instances), shaded))
                            for dx, dy, layer in instances:
                                self.assertTrue(ref.set_texture_layer(layer))
                                shifted = translated(verts, dx, dy)
                                for tri in triangles:
                                    ref_mem.write(VRAM_BASE+VERT, vertex_bytes(tuple(shifted[i] for i in tri)))
                                    self.assertTrue(ref.draw_multisample_textured_triangle(
                                        SOURCE, DS, samples, VERT, shaded))
                            self.assertEqual(surfaces(mem, samples), surfaces(ref_mem, samples),
                                             (samples, width, shaded, mode, base, case))
                            self.assertEqual(state(gpu), old_state)
                            self.assertEqual(mem.read(VRAM_BASE+TEX, len(raw)), raw)
                            self.assertEqual(gpu.present(), bytes(SIZE))
                            self.assertEqual(gpu.depth, [DEPTH_MAX]*PIXELS)
                            self.assertEqual(gpu.stencil, bytearray(PIXELS))
                            case += 1
        self.assertEqual(case, 72)

    def test_interleaved_layers_share_fragment_history_and_snapshots(self):
        mem, ref_mem = memory(), memory()
        gpu, ref = GpuDevice(mem), GpuDevice(ref_mem)
        for m, g in ((mem, gpu), (ref_mem, ref)):
            verts = initialize(m, g, 4)
            self.assertTrue(g.set_depth_state(7, 1))
            self.assertTrue(g.set_blend(2))
            self.assertTrue(g.set_stencil_state(1, 7, 0, 255, 255, 0, 0, 3))
            # All three input records alias the write destination. The
            # first triangle overwrites data for subsequent instances.
            m.write(VRAM_BASE+SOURCE, vertex_bytes(verts))
            m.write(VRAM_BASE+SOURCE+256, index_bytes((0, 1, 2), 2))
            m.write(VRAM_BASE+SOURCE+512, instances_bytes(((0, 0, 0), (0, 0, 1), (0, 0, 0))))
        original = state(gpu)
        # Pixel (1,0) lies inside the triangle and starts at zero in
        # every plane, even while the inputs alias the destination.
        for m in (mem, ref_mem):
            for plane in range(4):
                # Pixel (1,0) in plane zero aliases y0 in the vertex table;
                # it is already zero, as are the remaining planes.
                self.assertEqual(m.read(VRAM_BASE+SOURCE+plane*SIZE+4, 4), bytes(4))
        self.assertTrue(gpu.draw_multisample_textured_array_instanced(
            SOURCE, DS, 4, SOURCE, SOURCE+256, 3, SOURCE+512, 3, 0))
        for layer in (0, 1, 0):
            self.assertTrue(ref.set_texture_layer(layer))
            self.assertTrue(ref.draw_multisample_textured_triangle(SOURCE, DS, 4, VERT, 0))
        self.assertEqual(surfaces(mem, 4), surfaces(ref_mem, 4))
        self.assertEqual(state(gpu), original)
        for plane in range(4):
            self.assertEqual(mem.read(VRAM_BASE+SOURCE+plane*SIZE+4, 4), bytes((50, 100, 150, 255)))
            self.assertEqual(mem.read(VRAM_BASE+DS+plane*DS_SIZE+8, 8), struct.pack("<II", 5, 3))

    def test_late_invalid_inputs_and_product_budget_are_not_published(self):
        mem = memory()
        gpu = GpuDevice(mem)
        verts = initialize(mem, gpu, 2)
        baseline = surfaces(mem, 2)
        selected = state(gpu)
        valid = (SOURCE, DS, 2, VERT, INDEX, 3, INST, 3, 0)
        def rejects(args):
            self.assertFalse(gpu.draw_multisample_textured_array_instanced(*args))
            self.assertEqual(surfaces(mem, 2), baseline)
            self.assertEqual(state(gpu), selected)
        for pos, values in ((0, (SOURCE+1, DS)), (1, (SOURCE, DS+1)), (2, (0, 3, True)),
                            (3, (VERT+1, VRAM_SIZE)), (4, (VRAM_SIZE-5,)),
                            (5, (0, True, 4, MAX_MULTISAMPLE_INDICES, 86)),
                            (6, (VRAM_SIZE-35, -1)), (7, (0, True, 65)), (8, (2, True))):
            for value in values:
                args = list(valid); args[pos] = value
                rejects(args)
        for mode in (TOPOLOGY_POINTS, TOPOLOGY_LINES, TOPOLOGY_LINE_STRIP):
            self.assertTrue(gpu.set_primitive_topology(mode, 0))
            rejects(valid)
        self.assertTrue(gpu.set_primitive_topology(TOPOLOGY_TRIANGLES, 0))
        # Invalid last layer and translated signed coordinate overflow,
        # even though the last instance is entirely outside the viewport.
        mem.write(VRAM_BASE+INST, instances_bytes(((0, 0, 0), (0, 0, 1), (1000, 1000, 2))))
        rejects(valid)
        mem.write(VRAM_BASE+INST, instances_bytes(((0, 0, 0), (0, 0, 1), (0x7fffffff, 0, 0))))
        rejects(valid)
        mem.write(VRAM_BASE+INST, instances_bytes(((0, 0, 0), (0, 0, 1), (0, 0, 0))))
        # All prefix records, including unreferenced vertices, must have
        # positive w and fit the translation.
        mem.write(VRAM_BASE+VERT, vertex_bytes((verts[0], (*verts[1][:5], 0), verts[2], verts[1])))
        mem.write(VRAM_BASE+INDEX, index_bytes((0, 2, 3), 2))
        rejects(valid)

    def test_selected_layer_feedback_checked_even_when_clipped(self):
        mem = memory()
        gpu = GpuDevice(mem)
        initialize(mem, gpu, 2)
        gpu.set_scissor(0, 0, 0, 0)
        for target in (SOURCE, DS):
            # Layer zero fits before the target, layer one is inside it.
            self.assertTrue(gpu.set_texture_array(target-12, 2, 1, 2, 0, 2))
            self.assertTrue(gpu.set_texture_layer(1))
            self.assertTrue(gpu.set_texture_lod(128))
            selected = state(gpu)
            before = surfaces(mem, 2)
            mem.write(VRAM_BASE+INST, instances_bytes(((0, 0, 0), (1000, 1000, 1))))
            self.assertFalse(gpu.draw_multisample_textured_array_instanced(
                SOURCE, DS, 2, VERT, INDEX, 3, INST, 2, 0))
            self.assertEqual(surfaces(mem, 2), before)
            # The currently bound layer is invalid for this draw, but
            # unused; it must not block a draw using only layer zero.
            mem.write(VRAM_BASE+INST, instances_bytes(((0, 0, 0), (1000, 1000, 0))))
            self.assertTrue(gpu.draw_multisample_textured_array_instanced(
                SOURCE, DS, 2, VERT, INDEX, 3, INST, 2, 0))
            self.assertEqual(surfaces(mem, 2), before)
            self.assertEqual(state(gpu), selected)

    def test_complete_table_and_selected_mips_with_exact_restart_budget(self):
        mem = Memory()
        mem.map(VRAM_BASE, SIZE, "rw")
        mem.map(VRAM_BASE+SOURCE, 2*SIZE, "rw")
        mem.map(VRAM_BASE+DS, 2*DS_SIZE, "rw")
        mem.map(VRAM_BASE+TEX, 24, "r", b"\xff"*24)
        mem.map(VRAM_BASE+INDEX, 8, "r", b"\xff"*8)
        instances = instances_bytes(tuple((i, -i, i%2) for i in range(64)))
        mem.map(VRAM_BASE+INST, len(instances)-1, "r", instances[:-1])
        gpu = GpuDevice(mem)
        self.assertTrue(gpu.set_texture_array(TEX, 2, 1, 2, 0, 2))
        self.assertTrue(gpu.set_texture_lod(128))
        self.assertTrue(gpu.set_index_format(2))
        self.assertTrue(gpu.set_primitive_topology(TOPOLOGY_STRIP, 1))
        self.assertTrue(gpu.clear_multisample_depth_stencil(DS, 2, DEPTH_MAX, 0))
        before = surfaces(mem, 2)
        args = (SOURCE, DS, 2, VRAM_SIZE-4, INDEX, 4, INST, 64, 0)
        self.assertFalse(gpu.draw_multisample_textured_array_instanced(*args))
        mem.unmap(VRAM_BASE+INST, len(instances)-1)
        mem.map(VRAM_BASE+INST, len(instances), "r", instances)
        self.assertTrue(gpu.draw_multisample_textured_array_instanced(*args))
        self.assertFalse(gpu.draw_multisample_textured_array_instanced(
            SOURCE, DS, 2, VRAM_SIZE-4, INDEX, 5, INST, 64, 0))
        # Trusted fixture removes the final selected mip after binding.
        mem.unmap(VRAM_BASE+TEX, 24)
        mem.map(VRAM_BASE+TEX, 23, "r", b"\xff"*23)
        self.assertFalse(gpu.draw_multisample_textured_array_instanced(*args))
        self.assertEqual(surfaces(mem, 2), before)

    def test_wrapped_ring_waits_for_complete_valid_instance_packet(self):
        mem, ref_mem = memory(), memory()
        gpu, ref = GpuDevice(mem), GpuDevice(ref_mem)
        for m, g in ((mem, gpu), (ref_mem, ref)):
            initialize(m, g, 2)
        args = [SOURCE, DS, 2, VERT, INDEX, 3, INST, 3, 0]
        self.assertTrue(ref.draw_multisample_textured_array_instanced(*args))
        before = surfaces(mem, 2)
        ring = CommandRing(gpu, COMMANDS, 16)
        ring.read_pointer = ring.write_pointer = 12
        packet = [CMD_DRAW_MULTISAMPLE_TEXTURED_ARRAY_INSTANCED, *args[:-1], 2]
        for i, word in enumerate(packet):
            write_commands(mem, [word], COMMANDS+((12+i)%16)*4)
            ring.write_pointer = (13+i)%16
            self.assertEqual(ring.doorbell(), 0)
            self.assertEqual(ring.read_pointer, 12)
            self.assertEqual(surfaces(mem, 2), before)
        write_commands(mem, [0], COMMANDS+5*4)
        self.assertEqual(ring.doorbell(), 1)
        self.assertEqual(ring.read_pointer, 6)
        self.assertEqual(surfaces(mem, 2), surfaces(ref_mem, 2))


class MultisampleInstanceGuestTests(unittest.TestCase):
    def test_guest_two_translated_layers_resolve_all_backend_selections(self):
        verts = ((0, 0, 2, 0, 0, 256), (1, 0, 2, 0, 0, 256), (0, 1, 2, 0, 0, 256))
        for shaded in (0, 1):
            packet = [CMD_CLEAR_MULTISAMPLE_DEPTH_STENCIL, DS, 4, DEPTH_MAX, 0,
                      CMD_SET_TEXTURE_ARRAY, TEX, 1, 1, 1, 0, 2,
                      CMD_SET_TEXTURE_LAYER, 1, CMD_SET_INDEX_FORMAT, 2,
                      CMD_DRAW_MULTISAMPLE_TEXTURED_ARRAY_INSTANCED,
                      SOURCE, DS, 4, VERT, INDEX, 3, INST, 2, shaded,
                      CMD_RESOLVE_COLOR_RECT, SOURCE, 4, 0, 0, 8, 9, 3, 1,
                      CMD_FENCE, 70, CMD_END]
            image = parse_pe(make_gpu_pe(packet))
            for backend in ("interpreter", "jit", "native", "block"):
                if backend == "native" and load_library() is None: continue
                if backend == "block" and not codegen.available(): continue
                cpu = create_pe_cpu(image, return_from_entry=True, gpu=True, backend=backend)
                try:
                    cpu.memory.write(VRAM_BASE+TEX, struct.pack("<2I", 0xff0000ff, 0xff00ff00))
                    cpu.memory.write(VRAM_BASE+VERT, vertex_bytes(
                        tuple((*v, 0xffffffff) if shaded else v for v in verts)))
                    cpu.memory.write(VRAM_BASE+INDEX, index_bytes((0, 1, 2), 2))
                    cpu.memory.write(VRAM_BASE+INST, instances_bytes(((0, 0, 0), (2, 0, 1))))
                    cpu.run(100)
                    self.assertEqual(cpu.regs["rax"], 1)
                    self.assertEqual(cpu.gpu.fence, 70)
                    self.assertEqual(cpu.gpu.texture_layer, 1)
                    self.assertEqual([cpu.gpu.pixel(x, 9) for x in range(8, 11)],
                                     [0x40000040, 0, 0x40004000])
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()
