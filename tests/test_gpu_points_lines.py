"""Indexed points and bounded one-pixel lines in the synthetic rasterizer."""

from fractions import Fraction
import random
import struct
import unittest

from pe_loader import parse_pe
from tests import test_gpu
from tests.test_gpu import (TEXTURE_OFFSET, TEXTURE_ADDRESS, VERTEX_OFFSET,
                            INDEX_OFFSET, make_gpu_pe, make_memory, put_vertices)
from tests.test_gpu_geometry import put_index_buffer, put_geometry, draw, COLOR
from xpider_emu.gpu import DEPTH_MAX, GpuDevice, VRAM_BASE, VRAM_SIZE
from xpider_emu.pe_runner import create_pe_cpu

POINTS = 2
LINES = 3


def round_half_up(value):
    return int((value + Fraction(1, 2)) // 1)


def reference_line(first, second, clip):
    """Independent rational DDA, used only for the small reference cases."""
    x0, y0 = first
    x1, y1 = second
    length = max(abs(x1-x0), abs(y1-y0))
    left, top, right, bottom = clip
    result = {}
    for step in range(length+1):
        t = Fraction(step, max(1, length))
        x = round_half_up(x0*(1-t) + x1*t)
        y = round_half_up(y0*(1-t) + y1*t)
        if left <= x < right and top <= y < bottom:
            result[x, y] = t
    return result


class PointLineTests(unittest.TestCase):
    def build(self, textured, points):
        memory = make_memory()
        gpu = GpuDevice(memory)
        memory.write(TEXTURE_ADDRESS, COLOR.to_bytes(4, "little"))
        self.assertTrue(gpu.set_texture(TEXTURE_OFFSET, 1, 1))
        put_geometry(memory, textured, points)
        return memory, gpu

    def test_points_scissor_duplicates_and_culling(self):
        points = ((0, 0), (3, 3), (6, 6), (-1, 4), (63, 63), (64, 4))
        for textured in (False, True):
            memory, gpu = self.build(textured, points)
            gpu.set_viewport(1, 1, 63, 63)
            gpu.set_scissor(2, 2, 62, 62)
            gpu.set_cull(2)
            gpu.set_depth_state(7, 1)
            gpu.set_stencil_state(1, 7, 0, 255, 255, 0, 0, 3)
            for width in (2, 4):
                gpu.clear(0)
                gpu.clear_depth()
                gpu.clear_stencil(0)
                self.assertTrue(gpu.set_index_format(width))
                self.assertTrue(gpu.set_primitive_topology(POINTS, 0))
                put_index_buffer(memory, width, (0, 1, 2, 1, 3, 4, 5))
                self.assertTrue(draw(gpu, textured, 7))
                visible = {(3, 3): 2, (6, 6): 1, (63, 63): 1}
                for y in range(64):
                    for x in range(64):
                        self.assertEqual(gpu.pixel(x, y), COLOR if (x,y) in visible else 0)
                        i = y*64+x
                        self.assertEqual(gpu.depth[i], 3 if textured and (x,y) in visible else DEPTH_MAX)
                        self.assertEqual(gpu.stencil[i], visible.get((x,y), 0) if textured else 0)

    def test_seeded_lines_match_rational_coverage_both_directions(self):
        rng = random.Random(0x75A)
        pairs = [((0,0), (10,5)), ((10,0),(0,5)), ((5,10),(0,0)),
                 ((0,10),(5,0)), ((4,4),(4,4)), ((7,-8),(7,70)),
                 ((-8,8),(70,8))]
        pairs += [(tuple(rng.randrange(-8, 24) for _ in range(2)),
                   tuple(rng.randrange(-8, 24) for _ in range(2))) for _ in range(100)]
        clip = (2, 3, 19, 20)
        for textured in (False, True):
            memory, gpu = self.build(textured, ((0,0),(0,0)))
            gpu.set_scissor(2, 3, 17, 17)
            gpu.set_cull(1)
            gpu.set_stencil_state(1, 7, 0, 255, 255, 0, 0, 3)
            gpu.set_index_format(2)
            self.assertTrue(gpu.set_primitive_topology(LINES, 0))
            put_index_buffer(memory, 2, (0,1))
            for a,b in pairs:
                for first,second in ((a,b),(b,a)):
                    gpu.clear(0)
                    gpu.clear_depth()
                    gpu.clear_stencil(0)
                    put_geometry(memory, textured, (first,second))
                    self.assertTrue(draw(gpu, textured, 2))
                    ref = reference_line(first,second,clip)
                    expected = bytearray(64*64*4)
                    for x,y in ref:
                        struct.pack_into("<I",expected,(y*64+x)*4,COLOR)
                    self.assertEqual(gpu.present(), expected, (first,second))
                    if textured:
                        self.assertEqual(sum(gpu.stencil),len(ref))
                        self.assertEqual(sum(z == 3 for z in gpu.depth),len(ref))

    def test_extreme_coordinates_draw_only_visible_pixels(self):
        for textured in (False, True):
            points = ((-(1<<31), 10), ((1<<31)-1, 10),
                      (20, -(1<<31)), (20, (1<<31)-1),
                      (-(1<<31), -(1<<31)), ((1<<31)-1, (1<<31)-1))
            memory,gpu = self.build(textured,points)
            self.assertTrue(gpu.set_primitive_topology(LINES,0))
            put_index_buffer(memory,4,range(6))
            self.assertTrue(draw(gpu,textured,6))
            for y in range(64):
                for x in range(64):
                    self.assertEqual(gpu.pixel(x,y), COLOR if y==10 or x==20 or x==y else 0)

    def test_textured_line_perspective_depth_alpha_and_direction(self):
        # The four source texels encode distinct opaque and transparent
        # colours. Perspective-correct UV and unbiased depth use the
        # original endpoints even when the first two samples are clipped.
        colors = (0xFF030201, 0x00030201, 0xFFBBAA99, 0xFF332211)
        memory,gpu = self.build(True, ((0,0),(0,0)))
        memory.write(TEXTURE_ADDRESS, struct.pack("<4I", *colors))
        self.assertTrue(gpu.set_texture(TEXTURE_OFFSET,4,1))
        gpu.set_scissor(2,0,62,64)
        gpu.set_depth_bias(5,0x7FFFFFFF) # non-triangles use only constant
        gpu.set_stencil_state(1,7,0,255,255,0,0,3)
        gpu.set_primitive_topology(LINES,0)
        vertices = ((0,4,10,0,0,256),(8,4,30,3*256,0,512))
        for indices in ((0,1),(1,0)):
            gpu.clear(0)
            gpu.clear_depth()
            gpu.clear_stencil(0)
            put_vertices(memory,VERTEX_OFFSET, vertices)
            put_index_buffer(memory,4,indices)
            self.assertTrue(draw(gpu,True,2))
            for x in range(9):
                t = Fraction(x,8)
                u = round_half_up((t*768/512)/((1-t)/256+t/512))
                color = colors[min(3,(u+128)//256)] if x>=2 else 0
                expected = color if color >> 24 else 0
                self.assertEqual(gpu.pixel(x,4),expected,(x,indices))
                i = 4*64+x
                self.assertEqual(gpu.depth[i],round_half_up(10*(1-t)+30*t)+5 if expected else DEPTH_MAX)
                self.assertEqual(gpu.stencil[i],int(bool(expected)))

    def test_textured_points_and_degenerate_lines_share_fragment_state(self):
        memory,gpu = self.build(True, ((2,2),(2,2)))
        memory.write(TEXTURE_ADDRESS,struct.pack("<2I",0xFF112233,0xFF556677))
        gpu.set_texture(TEXTURE_OFFSET,2,1)
        gpu.set_color_mask(1)
        gpu.set_depth_state(1,1)
        gpu.set_stencil_state(1,7,0,255,255,0,3,3)
        gpu.set_depth_bias(2,0x7FFFFFFF)
        put_vertices(memory,VERTEX_OFFSET,[(2,2,10,0,0,256),(2,2,1,256,0,256)])
        for topology in (POINTS,LINES):
            gpu.clear(0xFFABCDEF)
            gpu.clear_depth()
            gpu.clear_stencil(0)
            self.assertTrue(gpu.set_primitive_topology(topology,0))
            put_index_buffer(memory,4,(0,1))
            self.assertTrue(draw(gpu,True,2))
            i = 2*64+2
            # A zero-length line emits just its first vertex, not both.
            self.assertEqual(gpu.pixel(2,2),0xFFABCD77 if topology==POINTS else 0xFFABCD33)
            self.assertEqual(gpu.depth[i],3 if topology==POINTS else 12)
            self.assertEqual(gpu.stencil[i],2 if topology==POINTS else 1)

    def test_trilinear_alpha_blend_mask_and_feedback(self):
        memory, gpu = self.build(True, ((1, 1), (2, 1)))
        # Bilinear lower sample = (60,60,80,128), upper = (100,20,40,128).
        # Half LOD yields (80,40,60,128). Both primitives share the same
        # exact fragment policy as triangles, including rejected feedback.
        memory.write(TEXTURE_ADDRESS, bytes((80,20,0,64, 40,100,160,192, 100,20,40,128)))
        self.assertTrue(gpu.set_texture_mips(TEXTURE_OFFSET, 2, 1, 2))
        self.assertTrue(gpu.set_texture_lod(128))
        gpu.set_filter(1)
        gpu.set_blend_equation(0, 1, 1, 4, 0, 0)
        gpu.set_color_mask(0b1101)
        gpu.set_stencil_state(1, 7, 9, 255, 255, 0, 0, 2)
        put_vertices(memory, VERTEX_OFFSET, [(1,1,7,128,0,256),(2,1,7,128,0,256)])
        put_index_buffer(memory, 4, (0,1))
        destination = int.from_bytes(bytes((10,20,30,40)), "little")
        expected = int.from_bytes(bytes((90,20,90,128)), "little")
        for topology in (POINTS, LINES):
            gpu.set_primitive_topology(topology, 0)
            gpu.clear(destination)
            gpu.clear_depth()
            gpu.clear_stencil(0)
            gpu.set_alpha_state(4, 128)
            self.assertTrue(draw(gpu, True, 2))
            self.assertEqual((gpu.pixel(1,1), gpu.depth[65], gpu.stencil[65]),
                             (destination, DEPTH_MAX, 0))
            gpu.set_alpha_state(6, 128)
            self.assertTrue(draw(gpu, True, 2))
            for x in (1,2):
                self.assertEqual((gpu.pixel(x,1), gpu.depth[64+x], gpu.stencil[64+x]),
                                 (expected, 7, 9))
            self.assertTrue(gpu.set_render_target(0x4000))
            snapshot = memory.read(VRAM_BASE+0x4000, 0x4000)
            self.assertFalse(draw(gpu, True, 2))
            self.assertEqual(memory.read(VRAM_BASE+0x4000, 0x4000), snapshot)
            self.assertTrue(gpu.set_render_target(0))

    def test_invalid_batch_and_topology_leave_state_intact(self):
        for textured in (False,True):
            memory,gpu = self.build(textured, ((0,0),(4,0),(3,3)))
            gpu.set_index_format(2)
            for topology in (POINTS,LINES):
                self.assertTrue(gpu.set_primitive_topology(topology,0))
                self.assertFalse(gpu.set_primitive_topology(topology,1))
                self.assertFalse(gpu.set_primitive_topology(6,0))
                self.assertEqual(gpu.primitive_topology,topology)
                for indices in ((0,1,2,4096),(0,1,2,0xFFFF)):
                    put_index_buffer(memory,2,indices)
                    self.assertFalse(draw(gpu,textured,len(indices)))
                if topology==LINES:
                    put_index_buffer(memory,2,(0,1,2))
                    self.assertFalse(draw(gpu,textured,3))
                self.assertFalse(draw(gpu,textured,2,index_offset=VRAM_SIZE-3))
                if textured:
                    put_vertices(memory,VERTEX_OFFSET,[(0,0,1,0,0,256),(4,0,1,0,0,0)])
                    put_index_buffer(memory,2,(0,1))
                    self.assertFalse(draw(gpu,True,2))
                    put_geometry(memory,True,((0,0),(4,0),(3,3)))
                self.assertEqual(gpu.present(),bytes(64*64*4))
                self.assertTrue(all(z==DEPTH_MAX for z in gpu.depth))
                self.assertFalse(any(gpu.stencil))

    def test_ring_and_guest_points_lines(self):
        helper=test_gpu.GpuRingTests()
        memory,gpu,rings,services=helper.build(16)
        handle=services[("gpu.dll","CreateRing")](helper.RING,16)
        ring=rings[0]
        ring.read_pointer=ring.write_pointer=15
        helper.write(memory,ring,15,[43,LINES])
        ring.write_pointer=1
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),0)
        self.assertEqual((gpu.primitive_topology,ring.read_pointer),(0,15))
        helper.write(memory,ring,1,[0])
        ring.write_pointer=2
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),1)
        self.assertEqual((gpu.primitive_topology,ring.read_pointer),(LINES,2))
        commands=[42,2,43,POINTS,0,6,0x4200,INDEX_OFFSET,2,0xFF00FFFF,
                  7,TEXTURE_OFFSET,1,1,43,LINES,0,16,VERTEX_OFFSET,INDEX_OFFSET,2,
                  3,105,0xFFFFFFFF]
        cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,gpu=True)
        put_geometry(cpu.memory,False,((0,0),(6,0)),0x4200)
        put_geometry(cpu.memory,True,((0,1),(6,1)))
        put_index_buffer(cpu.memory,2,(0,1))
        cpu.memory.write(TEXTURE_ADDRESS,COLOR.to_bytes(4,"little"))
        cpu.run(max_steps=100)
        self.assertEqual((cpu.regs["rax"],cpu.gpu.fence),(1,105))
        for x in range(8):
            self.assertEqual(cpu.gpu.pixel(x,0),0xFF00FFFF if x in (0,6) else 0)
            self.assertEqual(cpu.gpu.pixel(x,1),COLOR if x<=6 else 0)
