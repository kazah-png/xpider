"""Indexed per-vertex RGBA/depth with shared raster state."""
from fractions import Fraction
import random
import struct
import unittest

from pe_loader import parse_pe
from tests import test_gpu
from tests.test_gpu import VERTEX_OFFSET, INDEX_OFFSET, make_gpu_pe, make_memory
from tests.test_gpu_geometry import put_index_buffer
from tests.test_gpu_points_lines import reference_line, round_half_up
from xpider_emu.gpu import DEPTH_MAX, GpuDevice, VRAM_BASE, VRAM_SIZE
from xpider_emu.pe_runner import create_pe_cpu

CMD = 50


def put(memory, vertices, offset=VERTEX_OFFSET):
    memory.write(VRAM_BASE+offset, b"".join(struct.pack("<iiII", *v) for v in vertices))


def mixed(colors, weights):
    return sum(round_half_up(sum(Fraction((c >> shift) & 255)*w
                                 for c, w in zip(colors, weights))) << shift
               for shift in range(0, 32, 8))


def draw(gpu, count, offset=VERTEX_OFFSET):
    return gpu.draw_indexed_shaded(offset, INDEX_OFFSET, count)


class IndexedColorTests(unittest.TestCase):
    def build(self):
        memory = make_memory()
        return memory, GpuDevice(memory)

    def test_triangles_interpolate_four_channels_and_depth_in_both_windings(self):
        memory, gpu = self.build()
        rng = random.Random(127)
        gpu.set_depth_state(7, 1)
        gpu.set_alpha_state(7, 0)
        gpu.set_stencil_state(1, 7, 0, 255, 255, 0, 0, 3)
        for width in (2, 4):
            gpu.set_index_format(width)
            for _ in range(24):
                colors = [rng.getrandbits(32) for _ in range(3)]
                zs = [rng.getrandbits(32) for _ in range(3)]
                points = [(0, 0), (8, 0), (0, 8)]
                put(memory, [(*p, z, c) for p, z, c in zip(points, zs, colors)])
                for indices in ((0, 1, 2), (0, 2, 1)):
                    gpu.clear(0)
                    gpu.clear_depth()
                    gpu.clear_stencil(0)
                    put_index_buffer(memory, width, indices)
                    self.assertTrue(draw(gpu, 3))
                    for y in range(8):
                        for x in range(8):
                            if x+y >= 7:
                                self.assertEqual(gpu.pixel(x, y), 0)
                                continue
                            b, c = Fraction(2*x+1, 16), Fraction(2*y+1, 16)
                            weights = (1-b-c, b, c)
                            i = y*64+x
                            self.assertEqual(gpu.pixel(x, y), mixed(colors, weights))
                            self.assertEqual(gpu.depth[i], round_half_up(sum(z*w for z,w in zip(zs,weights))))
                            self.assertEqual(gpu.stencil[i], 1)
                    self.assertEqual(sum(gpu.stencil), 28)

    def test_lines_and_points_use_original_weights_and_constant_bias(self):
        memory, gpu = self.build()
        gpu.set_index_format(2)
        gpu.set_primitive_topology(3, 0)
        gpu.set_scissor(2, 3, 17, 17)
        gpu.set_cull(2)
        gpu.set_depth_state(7, 1)
        gpu.set_depth_bias(5, 12345)
        gpu.set_alpha_state(7, 0)
        rng = random.Random(128)
        pairs = [((3,4),(3,4)), ((-7, 3),(70, 18)), ((9,-5),(2,40))]
        pairs += [(tuple(rng.randrange(-7,24) for _ in range(2)),
                   tuple(rng.randrange(-7,24) for _ in range(2))) for _ in range(48)]
        put_index_buffer(memory, 2, [0,1])
        for a,b in pairs:
            for first,second in ((a,b),(b,a)):
                colors = (rng.getrandbits(32), rng.getrandbits(32))
                zs = (10, 78)
                put(memory, [(*first,zs[0],colors[0]), (*second,zs[1],colors[1])])
                gpu.clear(0)
                gpu.clear_depth()
                self.assertTrue(draw(gpu, 2))
                expected = bytearray(64*64*4)
                for (x,y),t in reference_line(first,second,(2,3,19,20)).items():
                    struct.pack_into("<I",expected,(y*64+x)*4,mixed(colors,(1-t,t)))
                    self.assertEqual(gpu.depth[y*64+x], round_half_up(zs[0]*(1-t)+zs[1]*t)+5)
                self.assertEqual(gpu.present(), expected)
        gpu.set_primitive_topology(2, 0)
        gpu.clear(0)
        gpu.clear_depth()
        put(memory, [(8, 8, DEPTH_MAX, 0x12345678),(10, 10, 0, 0xabcdef01)])
        self.assertTrue(draw(gpu, 2))
        self.assertEqual((gpu.pixel(8,8),gpu.pixel(10,10)), (0x12345678,0xabcdef01))
        self.assertEqual((gpu.depth[8*64+8],gpu.depth[10*64+10]), (DEPTH_MAX,5))

    def test_fragment_alpha_stencil_depth_blend_and_mask_order(self):
        memory, gpu = self.build()
        gpu.set_primitive_topology(2, 0)
        put_index_buffer(memory,4, [0,1,2,3])
        put(memory, [(4,4,100,0x00112233), (4,4,20,0xff0000ff),
                     (4,4,10,0x80000064), (4,4,15,0xff00ff00)])
        gpu.clear(0xa0112233)
        gpu.clear_depth(30)
        gpu.set_stencil_state(1,7,0,255,255,0,3,3)
        gpu.set_depth_state(1,1)
        gpu.set_blend(0)
        gpu.set_color_mask(1)
        self.assertTrue(draw(gpu, 4))
        # Alpha-zero skips stencil. Two passes then one depth failure.
        self.assertEqual(gpu.stencil[4*64+4], 3)
        self.assertEqual(gpu.depth[4*64+4],10)
        self.assertEqual(gpu.pixel(4,4),0xa0112264)
        gpu.set_blend_equation(0,1,1,0,1,0)
        gpu.set_color_mask(15)
        gpu.set_depth_state(7,0)
        put_index_buffer(memory,4,[0])
        put(memory,[(4,4,0,0x80101020)])
        self.assertTrue(draw(gpu,1))
        self.assertEqual(gpu.pixel(4,4),0x80213284)
        self.assertEqual(gpu.depth[4*64+4],10)

    def test_triangle_depth_bias_matches_solid_depth_path(self):
        memory, gpu = self.build()
        _, reference = self.build()
        vertices = [(0,0,20,0xff123456),(8,0,36,0xff123456),(0,8,60,0xff123456)]
        put(memory,vertices)
        put_index_buffer(memory,4,[0,1,2])
        for constant, factor in ((0,0),(3,256),(0xfffffffe,512),
                                 (0xffffffff,0xffffff00)):
            for device in (gpu, reference):
                device.clear(0)
                device.clear_depth()
                device.set_depth_state(7,1)
                device.set_depth_bias(constant,factor)
            # A bound feedback texture cannot block this untextured path.
            gpu.set_texture(0,1,1)
            self.assertTrue(draw(gpu,3))
            reference.draw_triangle_z(0,0,20,8,0,36,0,8,60,0xff123456)
            self.assertEqual(gpu.present(),reference.present())
            self.assertEqual(gpu.depth,reference.depth)

    def test_strip_restart_and_alias_snapshot(self):
        memory,gpu = self.build()
        gpu.set_index_format(2)
        gpu.set_primitive_topology(1,1)
        gpu.set_depth_state(7,1)
        red, blue = 0xff0000ff, 0xffff0000
        points=[(0,0),(4,0),(0,4),(4,4),(6,0),(10,0),(6,4),(10,4)]
        put(memory,[(*p,3,red if i<4 else blue) for i,p in enumerate(points)])
        put_index_buffer(memory,2,[0,1,2,3,65535,4,5,6,7])
        self.assertTrue(draw(gpu,9))
        for y in range(6):
            for x in range(12):
                self.assertEqual(gpu.pixel(x,y),red if y<4 and x<4 else blue if y<4 and 6<=x<10 else 0)
        gpu.set_primitive_topology(2,0)
        gpu.clear(0)
        put_index_buffer(memory,2,[0,1])
        # First point at x=4 overwrites the second record's x in VRAM.
        put(memory,[(4,0,3,red),(20,0,5,blue)],0)
        self.assertTrue(draw(gpu,2,0))
        self.assertEqual((gpu.pixel(4,0),gpu.pixel(20,0)),(red,blue))

    def test_invalid_full_batch_leaves_color_depth_and_stencil_unchanged(self):
        memory,gpu = self.build()
        gpu.set_primitive_topology(2,0)
        gpu.set_stencil_state(1,7,0,255,255,0,0,3)
        put(memory,[(2,3,1,0xff123456)])
        for indices,count,offset in (([0,4096],2,VERTEX_OFFSET),([0,1],2,VRAM_SIZE-16),
                                     ([0],0,VERTEX_OFFSET),([0],1,-1),([0],1,True)):
            put_index_buffer(memory,4,indices)
            self.assertFalse(draw(gpu,count,offset))
            self.assertEqual(gpu.present(),bytes(64*64*4))
            self.assertTrue(all(z==DEPTH_MAX for z in gpu.depth))
            self.assertFalse(any(gpu.stencil))
        gpu.set_primitive_topology(0,0)
        self.assertFalse(draw(gpu,1))

    def test_ring_wrap_and_guest_draw(self):
        helper=test_gpu.GpuRingTests()
        memory,gpu,rings,services=helper.build(16)
        handle=services[("gpu.dll","CreateRing")](helper.RING,16)
        ring=rings[0]
        ring.read_pointer=ring.write_pointer=14
        put(memory,[(2,2,7,0xff123456)])
        ring_indices = 0x5300
        put_index_buffer(memory,4,[0],ring_indices)
        gpu.set_primitive_topology(2,0)
        helper.write(memory,ring,14,[CMD,VERTEX_OFFSET,ring_indices])
        ring.write_pointer=1
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),0)
        self.assertEqual(ring.read_pointer,14)
        helper.write(memory,ring,1,[1])
        ring.write_pointer=2
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),1)
        self.assertEqual(gpu.pixel(2,2),0xff123456)
        commands=[43,2,0,CMD,VERTEX_OFFSET,INDEX_OFFSET,2,3,111,0xffffffff]
        cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)), return_from_entry=True,gpu=True)
        put(cpu.memory,[(3,2,4,0xff123456),(8,2,5,0xffabcdef)])
        put_index_buffer(cpu.memory,4,[0,1])
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"],1)
        self.assertEqual(cpu.gpu.fence,111)
        self.assertEqual((cpu.gpu.pixel(3,2),cpu.gpu.pixel(8,2)),(0xff123456,0xffabcdef))
        self.assertEqual((cpu.gpu.depth[2*64+3],cpu.gpu.depth[2*64+8]),(4,5))
