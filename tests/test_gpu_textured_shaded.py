"""Perspective-correct vertex colour modulates the filtered texture."""
from fractions import Fraction
import random
import struct
import unittest

from pe_loader import parse_pe
from tests import test_gpu
from tests.test_gpu import (TEXTURE_OFFSET, TEXTURE_ADDRESS, VERTEX_OFFSET,
                            INDEX_OFFSET, make_gpu_pe, make_memory)
from tests.test_gpu_geometry import put_index_buffer
from tests.test_gpu_points_lines import reference_line, round_half_up
from xpider_emu.gpu import DEPTH_MAX, GpuDevice, VRAM_BASE, VRAM_SIZE
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

CMD = 52
WHITE = 0xffffffff


def pack(memory, vertices, offset=VERTEX_OFFSET):
    memory.write(VRAM_BASE+offset,
                 b"".join(struct.pack("<iiIiiII", *v) for v in vertices))


def components(word):
    return [(word >> s) & 255 for s in (0, 8, 16, 24)]


def combine(texel, vertices, weights):
    # Independent rational oracle, with perspective normalization before
    # quantizing per-vertex channels and then multiplying texture channels.
    projected = [weight / vertex[5] for weight, vertex in zip(weights, vertices)]
    total = sum(projected)
    colors = [components(vertex[6]) for vertex in vertices]
    result = []
    for channel, texture in enumerate(components(texel)):
        tint = round_half_up(sum(w*c[channel] for w, c in zip(projected, colors))/total)
        result.append(round_half_up(Fraction(texture*tint, 255)))
    return sum(value << (8*i) for i, value in enumerate(result))


def draw(gpu, count, offset=VERTEX_OFFSET, index_offset=INDEX_OFFSET):
    return gpu.draw_textured_shaded(offset, index_offset, count)


class TexturedShadedTests(unittest.TestCase):
    def build(self, color=0xcc8050ff, memory=None):
        memory = make_memory() if memory is None else memory
        gpu = GpuDevice(memory)
        memory.write(TEXTURE_ADDRESS, struct.pack("<I", color))
        self.assertTrue(gpu.set_texture(TEXTURE_OFFSET, 1, 1))
        gpu.set_alpha_state(7, 0)
        gpu.set_depth_state(7, 1)
        gpu.set_stencil_state(1, 7, 0, 255, 255, 0, 3, 3)
        return memory, gpu

    def test_triangles_match_rational_perspective_in_both_windings(self):
        rng = random.Random(52)
        texel = 0xcc8050ff
        memory, gpu = self.build(texel)
        for width in (2, 4):
            gpu.set_index_format(width)
            for _ in range(24):
                vertices = [(*p, rng.getrandbits(32), 0, 0, rng.randrange(1, 1024),
                             rng.getrandbits(32))
                            for p in ((0, 0), (8, 0), (0, 8))]
                pack(memory, vertices)
                for order in ((0, 1, 2), (0, 2, 1)):
                    gpu.clear(0)
                    gpu.clear_depth()
                    gpu.clear_stencil(0)
                    put_index_buffer(memory, width, order)
                    self.assertTrue(draw(gpu, 3))
                    for y in range(8):
                        for x in range(8):
                            if x+y >= 7:
                                self.assertEqual(gpu.pixel(x, y), 0)
                                continue
                            b, c = Fraction(2*x+1, 16), Fraction(2*y+1, 16)
                            weights = (1-b-c, b, c)
                            self.assertEqual(gpu.pixel(x, y), combine(texel, vertices, weights))
                            depth = round_half_up(sum(w*v[2] for v, w in zip(vertices, weights)))
                            self.assertEqual(gpu.depth[y*64+x], depth)
                            self.assertEqual(gpu.stencil[y*64+x], 1)
                    self.assertEqual(sum(gpu.stencil), 28)

    def test_lines_points_use_perspective_and_original_unclipped_weights(self):
        rng = random.Random(53)
        texel = 0x99775533
        memory, gpu = self.build(texel)
        gpu.set_primitive_topology(3, 0)
        gpu.set_index_format(2)
        gpu.set_scissor(2, 3, 17, 17)
        put_index_buffer(memory, 2, [0, 1])
        pairs = [((3,4),(3,4)), ((-7, 3),(70, 18)), ((9,-5),(2,40))]
        pairs += [(tuple(rng.randrange(-7,24) for _ in range(2)),
                   tuple(rng.randrange(-7,24) for _ in range(2))) for _ in range(48)]
        for a,b in pairs:
            vertices = [(*p, z, 0, 0, rng.randrange(1, 1024), rng.getrandbits(32))
                        for p, z in zip((a, b), (20, 80))]
            pack(memory, vertices)
            for order in ((0, 1), (1, 0)):
                gpu.clear(0)
                gpu.clear_depth()
                gpu.clear_stencil(0)
                put_index_buffer(memory, 2, order)
                self.assertTrue(draw(gpu, 2))
                chosen = [vertices[i] for i in order]
                expected = bytearray(64*64*4)
                for (x,y),t in reference_line(chosen[0][:2], chosen[1][:2], (2,3,19,20)).items():
                    weights = (1-t, t)
                    struct.pack_into("<I", expected, (y*64+x)*4, combine(texel, chosen, weights))
                    self.assertEqual(gpu.depth[y*64+x], round_half_up(sum(w*v[2] for v,w in zip(chosen,weights))))
                    self.assertEqual(gpu.stencil[y*64+x], 1)
                self.assertEqual(gpu.present(), expected)
        gpu.set_primitive_topology(2, 0)
        gpu.clear(0)
        pack(memory, [(8, 8, 4, 0, 0, 5, WHITE), (10, 10, 6, 0, 0, 257, 0)])
        self.assertTrue(draw(gpu, 2))
        self.assertEqual((gpu.pixel(8,8),gpu.pixel(10,10)), (texel,0))
        self.assertEqual((gpu.depth[8*64+8],gpu.depth[10*64+10]), (4,6))

    def test_white_tint_matches_existing_filtered_path_with_rebase_and_restart(self):
        rng = random.Random(54)
        ma,a = self.build()
        mb,b = self.build()
        texels = [rng.getrandbits(32) for _ in range(5)]
        for mem,gpu in ((ma,a),(mb,b)):
            mem.write(TEXTURE_ADDRESS, struct.pack("<5I", *texels))
            self.assertTrue(gpu.set_texture_mips(TEXTURE_OFFSET, 2, 2, 2))
            gpu.set_texture_lod(96)
            gpu.set_filter(1)
            gpu.set_texture_swizzle(2, 0, 1, 3)
            gpu.set_wrap_axes(2, 3)
            gpu.set_border_color(0x80112233)
            gpu.set_alpha_state(4, 15)
            gpu.set_depth_state(7, 1)
            gpu.set_blend(1)
            gpu.set_base_vertex(0xfffffffe)
        for width in (2, 4):
            stop = (1 << (width*8))-1
            for topology,restart,indices in (
                    (0,0,(2,3,4,4,3,5)),(1,1,(2,3,4,5,stop,2,3,4)),
                    (2,0,(2,3,4,5)),(3,0,(2,3,4,5))):
                for _ in range(4):
                    vertices = [(x,y,rng.randrange(100),rng.randrange(-512,768),
                                 rng.randrange(-512,768),rng.randrange(1,1024))
                                for x,y in ((1,1),(8,1),(1,8),(8,8))]
                    pack(ma,[(*v,WHITE) for v in vertices])
                    mb.write(VRAM_BASE+VERTEX_OFFSET,
                             b"".join(struct.pack("<iiIiiI", *v) for v in vertices))
                    for mem,gpu in ((ma,a),(mb,b)):
                        gpu.set_index_format(width)
                        gpu.set_primitive_topology(topology,restart)
                        gpu.clear(0x8899aabb)
                        gpu.clear_depth()
                        gpu.clear_stencil(0)
                        put_index_buffer(mem,width,indices)
                    self.assertTrue(draw(a,len(indices)))
                    self.assertTrue(b.draw_textured_triangles(VERTEX_OFFSET,INDEX_OFFSET,len(indices)))
                    self.assertEqual(a.present(),b.present())
                    self.assertEqual(a.depth,b.depth)
                    self.assertEqual(a.stencil,b.stencil)

    def test_modulation_after_filter_swizzle_and_mip_before_alpha_depth_blend(self):
        memory,gpu = self.build()
        # Level zero constant, level one different; at half LOD the filtered
        # RGBA is rounded to (128, 64, 32, 128), then swizzle R/B.
        memory.write(TEXTURE_ADDRESS,struct.pack("<5I",*[0x40002040]*4,0xc04060c0))
        self.assertTrue(gpu.set_texture_mips(TEXTURE_OFFSET,2,2,2))
        gpu.set_texture_lod(128)
        gpu.set_texture_swizzle(2,1,0,3)
        gpu.set_primitive_topology(2,0)
        gpu.set_index_format(2)
        gpu.set_alpha_state(4,0)
        gpu.set_depth_state(1,1)
        gpu.set_stencil_state(1,7,0,255,255,0,3,3)
        gpu.set_blend_equation(0,1,1,0,1,0)
        gpu.set_color_mask(5)  # R and B only
        gpu.clear(0x11223344)
        gpu.clear_depth(40)
        # First alpha tint zero must not touch stencil/depth; second
        # passes, third fails depth, despite nonzero modulated alpha.
        tint = 0x8040ff80
        pack(memory,[(4,4,10,0,0,256,0x00ffffff),
                     (4,4,20,0,0,256,tint),
                     (4,4,25,0,0,256,WHITE)])
        put_index_buffer(memory,2,[0,1,2])
        self.assertTrue(draw(gpu,3))
        i=4*64+4
        self.assertEqual((gpu.stencil[i],gpu.depth[i]),(2,20))
        # Filtered and swizzled sample = (32,64,128,128), tint gives
        # (16,64,32,64). Add to the destination then write R/B only.
        self.assertEqual(gpu.pixel(4,4),0x11423354)

    def test_whole_batch_invalid_and_alias_snapshot(self):
        memory,gpu = self.build(WHITE)
        gpu.set_primitive_topology(2,0)
        gpu.set_index_format(2)
        pack(memory,[(2,3,1,0,0,256,0xff123456),(4,3,2,0,0,0,WHITE)])
        for indices,count,offset in (([0,1],2,VERTEX_OFFSET),([0,4096],2,VERTEX_OFFSET),
                                     ([0,1],2,VRAM_SIZE-28),([0],1,-1)):
            put_index_buffer(memory,2,indices)
            self.assertFalse(draw(gpu,count,offset))
            self.assertFalse(any(gpu.present()))
            self.assertTrue(all(z==DEPTH_MAX for z in gpu.depth))
            self.assertFalse(any(gpu.stencil))
        pack(memory,[(7,0,3,0,0,1,0xff221100),(20,0,5,0,0,2,0xff445566)],0)
        put_index_buffer(memory,2,[0,1])
        # First point overwrites the next record's x; snapshot must survive.
        self.assertTrue(draw(gpu,2,0))
        self.assertEqual((gpu.pixel(7,0),gpu.pixel(20,0)),(0xff221100,0xff445566))
        gpu.set_texture(0,1,1)
        self.assertFalse(draw(gpu,2,0))

    def test_exact_vram_end_and_raw_restart_with_extreme_base(self):
        memory=Memory()
        memory.map(VRAM_BASE,VRAM_SIZE,"rw")
        _,gpu=self.build(WHITE,memory)
        gpu.set_index_format(2)
        gpu.set_primitive_topology(2,0)
        gpu.set_base_vertex(4095)
        offset=VRAM_SIZE-4096*28
        # Entire prefix must contain positive homogeneous weights.
        pack(memory,[(0,0,5,0,0,1,0)]*4095+[(7,1,2,0,0,1,0xff112233)],offset)
        put_index_buffer(memory,2,[0])
        self.assertTrue(draw(gpu,1,offset))
        self.assertEqual(gpu.pixel(7,1),0xff112233)
        self.assertFalse(draw(gpu,1,offset+1))
        gpu.set_primitive_topology(1,1)
        gpu.set_base_vertex((-65535)&0xffffffff)
        put_index_buffer(memory,2,[65535]*3)
        self.assertTrue(draw(gpu,3,offset))
        self.assertEqual(gpu.pixel(7,1),0xff112233)

    def test_ring_wrap_and_guest_coloured_texture(self):
        helper=test_gpu.GpuRingTests()
        memory,gpu,rings,services=helper.build(16)
        handle=services[("gpu.dll","CreateRing")](helper.RING,16)
        ring=rings[0]
        ring.read_pointer=ring.write_pointer=14
        memory.write(TEXTURE_ADDRESS,struct.pack("<I",0xff808080))
        gpu.set_texture(TEXTURE_OFFSET,1,1)
        pack(memory,[(2,2,7,0,0,256,0xff804020)])
        ring_indices=0x5300
        put_index_buffer(memory,4,[0],ring_indices)
        gpu.set_primitive_topology(2,0)
        helper.write(memory,ring,14,[CMD,VERTEX_OFFSET,ring_indices])
        ring.write_pointer=1
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),0)
        self.assertEqual(ring.read_pointer,14)
        helper.write(memory,ring,1,[1])
        ring.write_pointer=2
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),1)
        self.assertEqual(gpu.pixel(2,2),0xff402010)

        commands=[7,TEXTURE_OFFSET,1,1,43,2,0,CMD,VERTEX_OFFSET,INDEX_OFFSET,2,3,112,0xffffffff]
        cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,gpu=True)
        cpu.memory.write(TEXTURE_ADDRESS,struct.pack("<I",0xff808080))
        pack(cpu.memory,[(3,2,4,0,0,256,0xff804020),(8,2,5,0,0,128,0xff204080)])
        put_index_buffer(cpu.memory,4,[0,1])
        cpu.run(max_steps=100)
        self.assertEqual((cpu.regs["rax"],cpu.gpu.fence),(1,112))
        self.assertEqual((cpu.gpu.pixel(3,2),cpu.gpu.pixel(8,2)),(0xff402010,0xff102040))
        self.assertEqual((cpu.gpu.depth[2*64+3],cpu.gpu.depth[2*64+8]),(4,5))


if __name__ == "__main__":
    unittest.main()
