"""Synthetic triangle outlines use the same fragment paths as filled triangles."""
from fractions import Fraction
from itertools import permutations
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands
from tests.test_gpu_depth_range import (BG, COLOR, MAX, draw_ordinary, draw_sample,
                                        projected, round_signed, word)
from tests.test_gpu_multisample_coverage import install
from tests.test_gpu_multisample_depth import DS, PIXELS
from tests.test_gpu_multisample_indexed import surfaces
from tests.test_gpu_multisample_lines import reference_weight
from tests.test_gpu_multisample_texture import INDEX, VERT, vertex_bytes
from tests.test_gpu_resolve import COMMANDS, SOURCE, memory
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_CLEAR, CMD_DRAW_TRIANGLE, CMD_END, CMD_FENCE, CMD_SET_FILL_MODE,
    CommandRing, FILL_SOLID, FILL_WIREFRAME, GpuDevice, TOPOLOGY_LINES, VRAM_BASE,
)
from xpider_emu.pe_runner import create_pe_cpu

VERTICES = ((2, 1, 21), (11, 5, 104), (4, 12, 72))
CLIPPED = ((-0x80000000, 3, 5), (0x7fffffff, 4, 101), (5, 10, 93))
COLORS = (0xff1100fe, 0xffe03301, 0xff20dc77)


def area(v):
    a,b,c = v
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def edge_at(vertices,x,y,pos=(4,4)):
    """Find the canonical first edge by testing each pixel against rational lines."""
    if area(vertices)==0:
        return None
    order = sorted(range(3),key=lambda i: vertices[i][:2])
    i = order[0]
    # Visit directed edges in positive winding, starting at the leftmost
    # then uppermost vertex; vertex index order itself is immaterial.
    j,k = order[1:]
    if area((vertices[i],vertices[j],vertices[k]))<0:
        j,k=k,j
    for a,b in ((i,j),(j,k),(k,i)):
        t=reference_weight(vertices[a],vertices[b],x,y,pos)
        if t is not None:
            return a,b,t
    return None


def depth_at(vertices,edge,lo=0,hi=MAX,constant=0,factor=0):
    a,b,t=edge
    dx1,dy1,dz1=(v-u for u,v in zip(vertices[0],vertices[1]))
    dx2,dy2,dz2=(v-u for u,v in zip(vertices[0],vertices[2]))
    slope=max(abs(Fraction(dz1*dy2-dz2*dy1,area(vertices))),
              abs(Fraction(dx1*dz2-dx2*dz1,area(vertices))))
    bias=constant+round_signed(slope*Fraction(factor,256)*Fraction(hi-lo,MAX))
    return projected(vertices[a][2]*(1-t)+vertices[b][2]*t,lo,hi,bias)


def rgba_at(colors,edge):
    a,b,t=edge
    return int.from_bytes(bytes(int(p*(1-t)+q*t+Fraction(1,2))
                                for p,q in zip(colors[a].to_bytes(4,"little"),
                                               colors[b].to_bytes(4,"little"))),"little")


class FillModeTests(unittest.TestCase):
    def test_solid_and_gouraud_all_permutations_and_clipping(self):
        for vertices in (VERTICES,CLIPPED,((2,2,0),(4,4,0),(6,6,0))):
            for indices in permutations(range(3)):
                verts=tuple(vertices[i] for i in indices)
                colors=tuple(COLORS[i] for i in indices)
                for shaded in (False,True):
                    gpu=GpuDevice(memory());gpu.clear(BG)
                    gpu.set_viewport(0,0,14,13);gpu.set_scissor(2,2,11,10)
                    self.assertTrue(gpu.set_fill_mode(FILL_WIREFRAME))
                    if shaded:
                        gpu.draw_shaded_triangle(*(v for row,c in zip(verts,colors)
                                                   for v in (*row[:2],c)))
                    else:
                        gpu.draw_triangle(*(v for row in verts for v in row[:2]),COLOR)
                    expected=bytearray(struct.pack("<I",BG)*PIXELS)
                    for y in range(2,12):
                        for x in range(2,13):
                            edge=edge_at(verts,x,y)
                            if edge is not None:
                                struct.pack_into("<I",expected,(y*64+x)*4,
                                                 rgba_at(colors,edge) if shaded else COLOR)
                    self.assertTrue(gpu.present()==expected,(verts,shaded))

    def test_depth_and_face_state_on_all_three_ordinary_fragment_paths(self):
        for vertices in permutations(VERTICES):
            for path in range(3):
                mem=memory();gpu=GpuDevice(mem);install(mem,gpu,255)
                gpu.clear(BG);gpu.clear_depth(137);gpu.clear_stencil(7)
                gpu.set_fill_mode(1)
                gpu.set_depth_range(100,MAX//2)
                gpu.set_depth_bias(word(-3),word(192))
                # Front increments, back replaces, so overlapping corner
                # samples and the original face are both observable.
                gpu.set_stencil_face(1,1,7,93,255,255,0,0,2)
                self.assertTrue(draw_ordinary(mem,gpu,vertices,path))
                for y in range(14):
                    for x in range(14):
                        edge=edge_at(vertices,x,y)
                        expected=(BG,137,7) if edge is None else (
                            COLOR,depth_at(vertices,edge,100,MAX//2,-3,192),
                            93 if area(vertices)<0 else 8)
                        at=y*64+x
                        self.assertEqual((gpu.pixel(x,y),gpu.depth[at],gpu.stencil[at]),
                                         expected,(vertices,path,x,y))
                for cull in (1,2):
                    gpu.set_cull(cull);gpu.clear(BG);gpu.clear_depth(137);gpu.clear_stencil(7)
                    self.assertTrue(draw_ordinary(mem,gpu,vertices,path))
                    culled=(cull==1 and area(vertices)<0) or (cull==2 and area(vertices)>0)
                    self.assertEqual(gpu.present()==struct.pack("<I",BG)*PIXELS,culled)

    def test_all_seven_triangle_sample_routes_and_programmed_patterns(self):
        rng=random.Random(8300)
        for samples in (2,4,8):
            for path in range(7):
                for vertices in (VERTICES,VERTICES[::-1],CLIPPED):
                    positions=tuple(rng.sample([(x,y) for x in range(8) for y in range(8)],samples))
                    mem=memory();gpu=GpuDevice(mem);install(mem,gpu,255)
                    gpu.set_fill_mode(1);gpu.set_scissor(1,1,12,12)
                    gpu.set_stencil_face(1,1,7,93,255,255,0,0,2)
                    mem.write(VRAM_BASE+0x1a000,bytes(v for pos in positions for v in pos))
                    self.assertTrue(gpu.set_multisample_positions(samples,0x1a000))
                    mask=rng.randrange(1,1<<samples)
                    self.assertTrue(gpu.set_multisample_coverage(mask,0))
                    initial_color=struct.pack("<I",BG)*(samples*PIXELS)
                    initial_ds=struct.pack("<II",137,7)*(samples*PIXELS)
                    mem.write(VRAM_BASE+SOURCE,initial_color)
                    mem.write(VRAM_BASE+DS,initial_ds)
                    verts=tuple(tuple(v) for v in vertices)
                    if path<2:
                        verts=tuple((word(x),word(y),z) for x,y,z in verts)
                    self.assertTrue(draw_sample(mem,gpu,samples,path,verts))
                    want_color=bytearray(initial_color);want_ds=bytearray(initial_ds)
                    for plane,pos in enumerate(positions):
                        if not mask & (1<<plane):continue
                        for y in range(1,13):
                            for x in range(1,13):
                                edge=edge_at(vertices,x,y,pos)
                                if edge is None:continue
                                at=plane*PIXELS+y*64+x
                                struct.pack_into("<I",want_color,at*4,COLOR)
                                if path:
                                    struct.pack_into("<II",want_ds,at*8,
                                                     depth_at(vertices,edge),93 if area(vertices)<0 else 8)
                    actual_color,actual_ds=surfaces(mem,samples)
                    self.assertTrue(actual_color==want_color and actual_ds==want_ds,
                                    (samples,path,vertices,positions,mask))

    def test_perspective_texture_on_edge_and_sample_positions(self):
        # Distinct texels, varying homogeneous w, and UV interpolants
        # deliberately crossing nearest-neighbour boundaries.
        texels=(0xff102030,0xff556677,0xff9182f3,0xffd0e0a0)
        vertices=tuple((*v,u,0,w) for v,u,w in zip(VERTICES,(0,768,256),(32,256,123)))
        for samples in (1,4):
            mem=memory();gpu=GpuDevice(mem);gpu.set_fill_mode(1)
            mem.write(VRAM_BASE+0x6000,struct.pack("<4I",*texels))
            self.assertTrue(gpu.set_texture(0x6000,4,1))
            gpu.set_depth_state(7,1)
            mem.write(VRAM_BASE+VERT,vertex_bytes(vertices))
            mem.write(VRAM_BASE+INDEX,struct.pack("<3I",0,1,2))
            if samples==1:
                positions=((4,4),)
                self.assertTrue(gpu.draw_textured_triangles(VERT,INDEX,3))
                actual=gpu.present()
            else:
                positions=((0,1),(3,6),(7,7),(4,4))
                mem.write(VRAM_BASE+0x1a000,bytes(v for pos in positions for v in pos))
                self.assertTrue(gpu.set_multisample_positions(4,0x1a000))
                mem.write(VRAM_BASE+DS,struct.pack("<II",MAX,0)*(samples*PIXELS))
                self.assertTrue(gpu.draw_multisample_textured_indexed(SOURCE,DS,4,VERT,INDEX,3,0))
                actual=surfaces(mem,4)[0]
            expected=bytearray(samples*PIXELS*4)
            for plane,pos in enumerate(positions):
                for y in range(14):
                    for x in range(14):
                        edge=edge_at(vertices,x,y,pos)
                        if edge is None:continue
                        a,b,t=edge
                        wa=(1-t)/vertices[a][5];wb=t/vertices[b][5]
                        u=int((wa*vertices[a][3]+wb*vertices[b][3])/(wa+wb)+Fraction(1,2))
                        texel=texels[max(0,min(3,(u+128)//256))]
                        struct.pack_into("<I",expected,(plane*PIXELS+y*64+x)*4,texel)
            self.assertTrue(actual==expected,(samples,positions))

    def test_mode_validation_nontriangles_and_wrapped_retry(self):
        mem=memory();gpu=GpuDevice(mem)
        self.assertEqual(gpu.fill_mode,FILL_SOLID)
        self.assertTrue(gpu.set_fill_mode(1))
        for mode in (-1,2,True,1.0,0xffffffff):
            self.assertFalse(gpu.set_fill_mode(mode))
            self.assertEqual(gpu.fill_mode,FILL_WIREFRAME)
        mem.write(VRAM_BASE+VERT,struct.pack("<4i",2,3,9,7))
        mem.write(VRAM_BASE+INDEX,struct.pack("<2I",0,1))
        self.assertTrue(gpu.set_primitive_topology(TOPOLOGY_LINES,0))
        self.assertTrue(gpu.draw_indexed(VERT,INDEX,2,COLOR))
        wire=gpu.present()
        gpu.clear(0);gpu.set_fill_mode(0)
        self.assertTrue(gpu.draw_indexed(VERT,INDEX,2,COLOR))
        self.assertEqual(gpu.present(),wire)
        ring=CommandRing(gpu,COMMANDS,16)
        ring.read_pointer=ring.write_pointer=15
        write_commands(mem,[CMD_SET_FILL_MODE],COMMANDS+60)
        ring.write_pointer=0
        self.assertEqual(ring.doorbell(),0)
        self.assertEqual(gpu.fill_mode,0)
        write_commands(mem,[2],COMMANDS);ring.write_pointer=1
        self.assertEqual(ring.doorbell(),0)
        self.assertEqual(ring.read_pointer,15)
        write_commands(mem,[1],COMMANDS)
        self.assertEqual(ring.doorbell(),1)
        self.assertEqual(gpu.fill_mode,1)

    def test_guest_switches_between_outline_and_solid_all_backends(self):
        commands=[CMD_CLEAR,BG,CMD_SET_FILL_MODE,1,
                  CMD_DRAW_TRIANGLE,2,2,12,2,2,12,COLOR,
                  CMD_SET_FILL_MODE,0,CMD_DRAW_TRIANGLE,22,2,32,2,22,12,COLOR,
                  CMD_FENCE,83,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.run(max_steps=100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,83)
                self.assertEqual(cpu.gpu.pixel(2,2),COLOR)
                self.assertEqual(cpu.gpu.pixel(12,2),COLOR)
                self.assertEqual(cpu.gpu.pixel(5,5),BG)
                self.assertEqual(cpu.gpu.pixel(25,5),COLOR)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()


if __name__=="__main__":
    unittest.main()
