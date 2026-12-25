"""Resolve explicit D32/S8 planes into shader-readable synthetic snapshots."""

import functools
import operator
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands
from tests.test_gpu_multisample_depth import DS, DS_SIZE, PIXELS
from tests.test_gpu_resolve import SIZE, SOURCE, memory
from xpider_emu import codegen
from xpider_emu.gpu import (
    CMD_CLEAR_MULTISAMPLE_DEPTH_STENCIL, CMD_DRAW_MULTISAMPLE_TRIANGLE_Z,
    CMD_DRAW_TEXTURED_QUAD, CMD_END, CMD_FENCE, CMD_RESOLVE_DEPTH_STENCIL,
    CMD_SET_DEPTH_TEXTURE_COMPARE, CMD_SET_TEXTURE_FORMAT,
    CommandRing, DEPTH_MAX, GpuDevice, TEXTURE_D32S8, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu

DEST = 0x10000
COMMANDS = VRAM_BASE+0xa0000


def source_planes(rng, samples):
    """Include extrema, equal-depth ties, unsigned and arbitrary stencils."""
    return [[(rng.choice((0, 0x80000000, DEPTH_MAX, rng.getrandbits(32))),
              rng.randrange(256)) for _ in range(PIXELS)]
            for _ in range(samples)]


def encode(planes):
    return b"".join(struct.pack("<II", depth, stencil)
                    for plane in planes for depth, stencil in plane)


def reference(planes, depth_mode, stencil_mode):
    result = []
    for pixel in zip(*planes):
        indexed = list(enumerate(pixel))
        # Sorting by depth and index gives a separate first-tie model.
        index, (depth, stencil) = (indexed[0] if depth_mode == 0 else
                                    sorted(indexed, key=lambda x: (
                                        x[1][0] if depth_mode == 1 else -x[1][0], x[0]))[0])
        stencils = [record[1] for record in pixel]
        value = (stencils[0], stencils[index],
                 functools.reduce(operator.or_, stencils),
                 functools.reduce(operator.and_, stencils))[stencil_mode]
        result.append((depth, value))
    return encode([result])


class DepthResolveTests(unittest.TestCase):
    def test_seeded_all_mode_pairs_for_2_4_8_sample_planes(self):
        rng = random.Random(69122)
        mem = memory()
        gpu = GpuDevice(mem)
        # Nondefault draw state is irrelevant to a depth/stencil resolve.
        self.assertTrue(gpu.set_depth_stencil_attachment(2))
        gpu.clear_depth(123)
        self.assertTrue(gpu.clear_stencil(231))
        self.assertTrue(gpu.set_depth_state(0, 0))
        self.assertTrue(gpu.set_color_mask(0))
        self.assertTrue(gpu.set_cull(2))
        gpu.set_scissor(0, 0, 0, 0)
        self.assertTrue(gpu.set_stencil_state(1, 0, 0, 0, 0, 3, 3, 3))
        self.assertTrue(gpu.set_render_target(0x4000))
        mem.write(VRAM_BASE+0x4000, b"!"*SIZE)
        for samples in (2, 4, 8):
            # Two independent whole images for every supported mode pair.
            for _ in range(2):
                planes = source_planes(rng, samples)
                raw = encode(planes)
                mem.write(VRAM_BASE+DS, raw)
                for dm in (0, 1, 2):
                    for sm in (0, 1, 2, 3):
                        mem.write(VRAM_BASE+DEST-4, b"!"*(DS_SIZE+8))
                        self.assertTrue(gpu.resolve_depth_stencil(DS, samples, DEST, dm, sm))
                        self.assertEqual(mem.read(VRAM_BASE+DEST-4, DS_SIZE+8),
                                         b"!!!!"+reference(planes, dm, sm)+b"!!!!")
                        self.assertEqual(mem.read(VRAM_BASE+DS, len(raw)), raw)
        self.assertEqual(gpu.depth, [123]*PIXELS)
        self.assertEqual(gpu.stencil, bytearray([231])*PIXELS)
        self.assertEqual(gpu.depth_stencil_attachment, 2)
        self.assertEqual(gpu.target_offset, 0x4000)
        self.assertEqual(mem.read(VRAM_BASE+0x4000, SIZE), b"!"*SIZE)

    def test_first_sample_ties_and_independent_stencil_selection(self):
        mem = memory()
        gpu = GpuDevice(mem)
        # The unsigned minimum and maximum each occur twice. The
        # corresponding stencils distinguish the earlier/later sample.
        records = ((0x80000000, 0xf0), (0, 0x0f), (0, 0x33), (0x80000000, 0x55))
        raw = encode([[record]*PIXELS for record in records])
        mem.write(VRAM_BASE+DS, raw)
        for dm, depth, matching in ((0, 0x80000000, 0xf0), (1, 0, 0x0f), (2, 0x80000000, 0xf0)):
            for sm, stencil in ((0, 0xf0), (1, matching), (2, 0xff), (3, 0)):
                self.assertTrue(gpu.resolve_depth_stencil(DS, 4, DEST, dm, sm))
                self.assertEqual(mem.read(VRAM_BASE+DEST, DS_SIZE),
                                 struct.pack("<II", depth, stencil)*PIXELS)

    def test_source_destination_aliases_use_the_initial_snapshot(self):
        rng = random.Random(691)
        planes = source_planes(rng, 4)
        raw = encode(planes)
        want = reference(planes, 2, 1)
        mem = memory()
        gpu = GpuDevice(mem)
        base = VRAM_SIZE-len(raw)  # source ends on the last VRAM byte
        for dest in (base, base+4, base+DS_SIZE, VRAM_SIZE-DS_SIZE):
            mem.write(VRAM_BASE+base, raw)
            self.assertTrue(gpu.resolve_depth_stencil(base, 4, dest, 2, 1))
            at = dest-base
            self.assertEqual(mem.read(VRAM_BASE+base, len(raw)),
                             raw[:at]+want+raw[at+DS_SIZE:])
        # A separate nonoverlapping output gives the same result.
        mem.write(VRAM_BASE+DS, raw)
        self.assertTrue(gpu.resolve_depth_stencil(DS, 4, DEST, 2, 1))
        self.assertEqual(mem.read(VRAM_BASE+DEST, DS_SIZE), want)

    def test_rejects_bad_modes_overlap_malformed_late_stencil_and_bounds(self):
        mem = memory()
        gpu = GpuDevice(mem)
        self.assertTrue(gpu.clear_multisample_depth_stencil(DS, 4, 0x12345678, 0x40))
        mem.write(VRAM_BASE+DEST, b"!"*DS_SIZE)
        before = mem.read(VRAM_BASE+DEST, DS_SIZE)
        raw = mem.read(VRAM_BASE+DS, 4*DS_SIZE)
        bad = ((DS, 1, DEST, 0, 0), (DS, 3, DEST, 0, 0), (DS, True, DEST, 0, 0),
               (DS+2, 4, DEST, 0, 0), (0, 4, DEST, 0, 0),
               (VRAM_SIZE-4*DS_SIZE+4, 4, DEST, 0, 0), (DS, 4, DEST+2, 0, 0),
               (DS, 4, VRAM_SIZE-DS_SIZE+4, 0, 0), (DS, 4, 0, 0, 0),
               (DS, 4, DEST, 3, 0), (DS, 4, DEST, -1, 0),
               (DS, 4, DEST, True, 0), (DS, 4, DEST, 0, 4),
               (DS, 4, DEST, 0, True), (DS, 4, DEST, 0, -1))
        for args in bad:
            self.assertFalse(gpu.resolve_depth_stencil(*args), args)
            self.assertEqual(mem.read(VRAM_BASE+DEST, DS_SIZE), before)
            self.assertEqual(mem.read(VRAM_BASE+DS, len(raw)), raw)
        for target in (DS+3*DS_SIZE, DEST):
            self.assertTrue(gpu.set_render_target(target))
            self.assertFalse(gpu.resolve_depth_stencil(DS, 4, DEST, 0, 0))
            self.assertEqual(mem.read(VRAM_BASE+DEST, DS_SIZE), before)
        self.assertTrue(gpu.set_render_target(0))
        # Even a sample that neither mode selects must be well formed.
        mem.write(VRAM_BASE+DS+len(raw)-4, struct.pack("<I", 256))
        malformed = mem.read(VRAM_BASE+DS, len(raw))
        self.assertFalse(gpu.resolve_depth_stencil(DS, 4, DEST, 0, 0))
        self.assertFalse(gpu.resolve_depth_stencil(DS, 4, DS+DS_SIZE, 1, 1))
        self.assertEqual(mem.read(VRAM_BASE+DEST, DS_SIZE), before)
        self.assertEqual(mem.read(VRAM_BASE+DS, len(raw)), malformed)

    def test_exact_complete_source_and_write_only_destination_spans(self):
        rng = random.Random(692)
        planes = source_planes(rng, 2)
        raw = encode(planes)
        want = reference(planes, 1, 2)
        mem = Memory()
        mem.map(VRAM_BASE, SIZE, "rw")
        mem.map(VRAM_BASE+DS, len(raw)-1, "r", raw[:-1])
        mem.map(VRAM_BASE+DEST, DS_SIZE, "rw", b"!"*DS_SIZE)
        gpu = GpuDevice(mem)
        self.assertFalse(gpu.resolve_depth_stencil(DS, 2, DEST, 1, 2))
        self.assertEqual(mem.read(VRAM_BASE+DEST, DS_SIZE), b"!"*DS_SIZE)
        mem.unmap(VRAM_BASE+DS, len(raw)-1)
        mem.map(VRAM_BASE+DS, len(raw), "r", raw)
        self.assertTrue(gpu.resolve_depth_stencil(DS, 2, DEST, 1, 2))
        self.assertEqual(mem.read(VRAM_BASE+DEST, DS_SIZE), want)
        mem.unmap(VRAM_BASE+DEST, DS_SIZE)
        mem.map(VRAM_BASE+DEST, DS_SIZE-1, "rw", b"!"*(DS_SIZE-1))
        self.assertFalse(gpu.resolve_depth_stencil(DS, 2, DEST, 1, 2))
        self.assertEqual(mem.read(VRAM_BASE+DEST, DS_SIZE-1), b"!"*(DS_SIZE-1))
        mem.unmap(VRAM_BASE+DEST, DS_SIZE-1)
        mem.map(VRAM_BASE+DEST, DS_SIZE, "r", b"!"*DS_SIZE)
        self.assertFalse(gpu.resolve_depth_stencil(DS, 2, DEST, 1, 2))
        self.assertEqual(mem.read(VRAM_BASE+DEST, DS_SIZE), b"!"*DS_SIZE)
        mem.unmap(VRAM_BASE+DEST, DS_SIZE)
        mem.map(VRAM_BASE+DEST, DS_SIZE, "w")
        self.assertTrue(gpu.resolve_depth_stencil(DS, 2, DEST, 1, 2))
        self.assertEqual(mem.read(VRAM_BASE+DS, len(raw)), raw)

    def test_split_ring_retries_without_publishing_a_partial_snapshot(self):
        mem = memory()
        gpu = GpuDevice(mem)
        planes = source_planes(random.Random(693), 2)
        raw = encode(planes)
        mem.write(VRAM_BASE+DS, raw)
        mem.write(VRAM_BASE+DEST, b"!"*DS_SIZE)
        ring = CommandRing(gpu, COMMANDS, 16)
        ring.read_pointer = ring.write_pointer = 13
        packet = [CMD_RESOLVE_DEPTH_STENCIL, DS, 2, DEST, 1, 4]
        for i, word in enumerate(packet):
            write_commands(mem, [word], COMMANDS+((13+i)%16)*4)
            ring.write_pointer = (14+i)%16
            self.assertEqual(ring.doorbell(), 0)
            self.assertEqual(ring.read_pointer, 13)
            self.assertEqual(mem.read(VRAM_BASE+DEST, DS_SIZE), b"!"*DS_SIZE)
        write_commands(mem, [1], COMMANDS+2*4)
        self.assertEqual(ring.doorbell(), 1)
        self.assertEqual(ring.read_pointer, 3)
        self.assertEqual(mem.read(VRAM_BASE+DEST, DS_SIZE), reference(planes, 1, 1))

    def test_guest_draw_resolve_and_depth_texture_comparison_all_engines(self):
        # The small PE fixture has room for one complete draw/resolve/sample
        # sequence. Exercise minimum and maximum in separate guest runs.
        for mode, depth, color in ((1, 10, 0xff000000), (2, DEPTH_MAX, 0xffffffff)):
            packet = [CMD_CLEAR_MULTISAMPLE_DEPTH_STENCIL, DS, 4, DEPTH_MAX, 5,
                      CMD_DRAW_MULTISAMPLE_TRIANGLE_Z, SOURCE, DS, 4,
                      0, 0, 10, 1, 0, 10, 0, 1, 10, 0xffffffff,
                      CMD_RESOLVE_DEPTH_STENCIL, DS, 4, DEST, mode, 1,
                      CMD_SET_TEXTURE_FORMAT, DEST, 1, 1, 8, TEXTURE_D32S8,
                      CMD_SET_DEPTH_TEXTURE_COMPARE, 1, 1, 20, 0,
                      CMD_DRAW_TEXTURED_QUAD, 7, 8, 1, 1,
                      CMD_FENCE, 69, CMD_END]
            image = parse_pe(make_gpu_pe(packet))
            for backend in ("interpreter", "jit", "native", "block"):
                if backend == "native" and load_library() is None: continue
                if backend == "block" and not codegen.available(): continue
                with self.subTest(mode=mode, backend=backend):
                    cpu = create_pe_cpu(image, return_from_entry=True, gpu=True, backend=backend)
                    try:
                        cpu.run(max_steps=100)
                        self.assertEqual(cpu.regs["rax"], 1)
                        self.assertEqual(cpu.gpu.fence, 69)
                        self.assertEqual(cpu.gpu.pixel(7, 8), color)
                        self.assertEqual(cpu.memory.read(VRAM_BASE+DEST, 8), struct.pack("<II", depth, 5))
                        self.assertEqual(cpu.memory.read(VRAM_BASE+DS, 8), struct.pack("<II", 10, 5))
                        self.assertEqual(cpu.gpu.depth[0], DEPTH_MAX)
                        self.assertEqual(cpu.gpu.stencil[0], 0)
                    finally:
                        if cpu.native_runner is not None: cpu.native_runner.close()
