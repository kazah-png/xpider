"""D32 viewport range transform precedes depth bias and fragment tests."""
from fractions import Fraction
from itertools import permutations
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands
from tests.test_gpu_multisample import POSITIONS, coverage
from tests.test_gpu_multisample_coverage import install
from tests.test_gpu_multisample_depth import DS, DS_SIZE, PIXELS
from tests.test_gpu_multisample_indexed import surfaces
from tests.test_gpu_multisample_instanced import INST, instances_bytes
from tests.test_gpu_multisample_shaded_instances import instance_bytes
from tests.test_gpu_multisample_lines import reference_weight
from tests.test_gpu_multisample_texture import VERT, INDEX, vertex_bytes
from tests.test_gpu_resolve import SIZE, SOURCE, COMMANDS, memory
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_SET_DEPTH_RANGE, CMD_CLEAR, CMD_CLEAR_DEPTH, CMD_DRAW_TRIANGLE_Z,
    CMD_FENCE, CMD_END, CommandRing, DEPTH_MAX, GpuDevice, TOPOLOGY_POINTS,
    TOPOLOGY_LINES, VRAM_BASE,
)
from xpider_emu.pe_runner import create_pe_cpu

MAX=0xffffffff
COLOR=0xff403020
BG=0xff020304
VERTICES=((0,0,3),(8,0,MAX),(0,8,MAX//3))
XY=tuple(v[:2] for v in VERTICES)


def word(value):
    return value & MAX


def round_signed(value):
    return (-1 if value < 0 else 1)*int(abs(value)+Fraction(1,2))


def projected(z, lo, hi, bias=0):
    return min(MAX,max(0,int(Fraction(lo)+(hi-lo)*Fraction(z)/MAX+Fraction(1,2))+bias))


def triangle_plane(x,y,pos):
    # The right triangle has a known affine plane, independent of vertex
    # order and integer edge-function interpolation in the implementation.
    px=Fraction(x)+Fraction(pos[0],8)
    py=Fraction(y)+Fraction(pos[1],8)
    return 3+Fraction(MAX-3,8)*px+Fraction(MAX//3-3,8)*py


def triangle_bias(lo,hi,constant,factor):
    slope=max(Fraction(MAX-3,8),Fraction(MAX//3-3,8))
    return constant+round_signed(Fraction(factor,256)*slope*Fraction(hi-lo,MAX))


def draw_ordinary(mem,gpu,vertices,path):
    if path==0:
        gpu.draw_triangle_z(*(v for row in vertices for v in row),COLOR)
        return True
    mem.write(VRAM_BASE+INDEX,struct.pack("<3I",0,1,2))
    if path==1:
        mem.write(VRAM_BASE+VERT,b"".join(struct.pack("<iiII",*v,COLOR) for v in vertices))
        return gpu.draw_indexed_shaded(VERT,INDEX,len(vertices))
    mem.write(VRAM_BASE+VERT,vertex_bytes(tuple((*v,0,0,256) for v in vertices)))
    return gpu.draw_textured_triangles(VERT,INDEX,len(vertices))


def draw_sample(mem,gpu,samples,path,vertices=VERTICES):
    if path==0:
        return gpu.draw_multisample_triangle(SOURCE,samples,*(v for row in vertices for v in row[:2]),COLOR)
    if path==1:
        return gpu.draw_multisample_triangle_z(SOURCE,DS,samples,
                                                *(v for row in vertices for v in row),COLOR)
    if path in (2,3,4,8):
        mem.write(VRAM_BASE+VERT,vertex_bytes(tuple((*v,0,0,256) for v in vertices)))
    else:
        mem.write(VRAM_BASE+VERT,b"".join(struct.pack("<iiII",*v,COLOR) for v in vertices))
    mem.write(VRAM_BASE+INDEX,struct.pack("<3I",0,1,2))
    if path==2:return gpu.draw_multisample_textured_triangle(SOURCE,DS,samples,VERT,0)
    if path==3:return gpu.draw_multisample_textured_indexed(SOURCE,DS,samples,VERT,INDEX,3,0)
    if path==4:
        mem.write(VRAM_BASE+INST,instances_bytes(((0,0,1),)))
        return gpu.draw_multisample_textured_array_instanced(SOURCE,DS,samples,VERT,INDEX,3,INST,1,0)
    if path==5:return gpu.draw_multisample_shaded_indexed(SOURCE,DS,samples,VERT,INDEX,3)
    if path==6:
        mem.write(VRAM_BASE+INST,instance_bytes(((0,0),)))
        return gpu.draw_multisample_shaded_instanced(SOURCE,DS,samples,VERT,INDEX,3,INST,1)
    gpu.set_primitive_topology(TOPOLOGY_POINTS if len(vertices)==1 else TOPOLOGY_LINES,0)
    if path==7:return gpu.draw_multisample_shaded_points_lines(SOURCE,DS,samples,VERT,INDEX,len(vertices))
    return gpu.draw_multisample_textured_points_lines(SOURCE,DS,samples,VERT,INDEX,len(vertices),0)


class ViewportDepthRangeTests(unittest.TestCase):
    def test_exact_ratio_endpoints_and_double_rounding_witnesses(self):
        gpu=GpuDevice(memory());rng=random.Random(0x81d32)
        different=0
        for i in range(2048):
            lo,hi=sorted((rng.getrandbits(32),rng.getrandbits(32)))
            if i%7==0:lo=hi
            if i%11==0:lo,hi=0,MAX
            scale=rng.randrange(1,1<<30)
            total=rng.randrange(scale*MAX+1)
            if i%13==0:total=0
            if i%17==0:total=scale*MAX
            bias=rng.randrange(-1000,1001)
            z=Fraction(total,scale)
            self.assertTrue(gpu.set_depth_range(lo,hi))
            want=projected(z,lo,hi,bias)
            self.assertEqual(gpu._fragment_depth(total,scale,bias),want)
            different+=want!=projected(Fraction(int(z+Fraction(1,2))),lo,hi,bias)
        self.assertGreater(different,0)

    def test_ordinary_triangles_all_windings_exact_transformed_slope(self):
        for vertices in permutations(VERTICES):
            for path in range(3):
                for lo,hi,constant,factor in ((0,MAX,0,0),(100,MAX//2,11,128),
                                               (MAX//2,MAX-101,-17,-257),
                                               (1234,1234,3,MAX//2)):
                    mem=memory();gpu=GpuDevice(mem);install(mem,gpu,255)
                    gpu.clear(BG);gpu.clear_depth(137);gpu.clear_stencil(7)
                    gpu.set_depth_range(lo,hi)
                    gpu.set_depth_bias(word(constant),word(factor))
                    self.assertTrue(draw_ordinary(mem,gpu,vertices,path))
                    bias=triangle_bias(lo,hi,constant,factor)
                    covered=0
                    for y in range(9):
                        for x in range(9):
                            inside=coverage(XY,(4,4),x,y,0);covered+=inside
                            index=y*64+x
                            self.assertEqual((gpu.pixel(x,y),gpu.depth[index],gpu.stencil[index]),
                                             (COLOR,projected(triangle_plane(x,y,(4,4)),lo,hi,bias),8)
                                             if inside else (BG,137,7),(path,x,y,lo,hi))
                    self.assertGreater(covered,0)
                    self.assertEqual(gpu.depth[-1],137)

    def test_all_nine_sample_paths_full_planes_against_exact_oracle(self):
        for samples,positions in POSITIONS.items():
            for path in range(9):
                for lo,hi,constant,factor in ((100,MAX//2,11,128),
                                               (MAX//2,MAX-101,-17,-257),
                                               (1234,1234,3,MAX//2)):
                    mem=memory();gpu=GpuDevice(mem);install(mem,gpu,255)
                    gpu.set_depth_range(lo,hi)
                    gpu.set_depth_bias(word(constant),word(factor))
                    initial_color=struct.pack("<I",BG)*(samples*PIXELS)
                    initial_ds=struct.pack("<II",137,7)*(samples*PIXELS)
                    mem.write(VRAM_BASE+SOURCE,initial_color)
                    mem.write(VRAM_BASE+DS,initial_ds)
                    verts=VERTICES[:2] if path>=7 else VERTICES
                    self.assertTrue(draw_sample(mem,gpu,samples,path,verts))
                    want_color=bytearray(initial_color);want_ds=bytearray(initial_ds)
                    bias=triangle_bias(lo,hi,constant,factor) if path<7 else constant
                    for plane,pos in enumerate(positions):
                        for y in range(9):
                            for x in range(9):
                                if path>=7:
                                    t=reference_weight(verts[0],verts[1],x,y,pos)
                                    if t is None:continue
                                    z=verts[0][2]*(1-t)+verts[1][2]*t
                                else:
                                    if not coverage(XY,pos,x,y,0):continue
                                    z=triangle_plane(x,y,pos)
                                index=plane*PIXELS+y*64+x
                                struct.pack_into("<I",want_color,index*4,COLOR)
                                if path:
                                    struct.pack_into("<II",want_ds,index*8,projected(z,lo,hi,bias),8)
                    actual_color,actual_ds=surfaces(mem,samples)
                    self.assertTrue(actual_color==want_color and actual_ds==want_ds,
                                    (samples,path,lo,hi))
                    self.assertEqual(gpu.depth,[MAX]*PIXELS)

    def test_ordinary_and_sample_points_and_lines_constant_only(self):
        line=((1,2,0),(9,2,MAX))
        point=(line[1],)
        for vertices in (line,point):
            for path in (1,2):
                mem=memory();gpu=GpuDevice(mem);install(mem,gpu,255)
                gpu.set_primitive_topology(TOPOLOGY_LINES if len(vertices)==2 else TOPOLOGY_POINTS,0)
                gpu.set_depth_range(101,98765);gpu.set_depth_bias(word(-7),MAX//2)
                self.assertTrue(draw_ordinary(mem,gpu,vertices,path))
                for x in range(1,10):
                    active=len(vertices)==2 or x==9
                    z=Fraction(MAX*(x-1),8)
                    self.assertEqual(gpu.depth[2*64+x],projected(z,101,98765,-7) if active else MAX)
            for path in (7,8):
                for samples,positions in POSITIONS.items():
                    mem=memory();gpu=GpuDevice(mem);install(mem,gpu,255)
                    gpu.set_depth_range(101,98765);gpu.set_depth_bias(word(-7),MAX//2)
                    gpu.clear_multisample_depth_stencil(DS,samples,MAX,0)
                    self.assertTrue(draw_sample(mem,gpu,samples,path,vertices))
                    for plane,pos in enumerate(positions):
                        for x in range(1,10):
                            t=reference_weight(vertices[0],vertices[-1],x,2,pos)
                            at=VRAM_BASE+DS+plane*DS_SIZE+(2*64+x)*8
                            stored,stencil=struct.unpack("<II",mem.read(at,8))
                            if t is None:self.assertEqual((stored,stencil),(MAX,0))
                            else:self.assertEqual((stored,stencil),
                                                  (projected(vertices[0][2]*(1-t)+vertices[-1][2]*t,
                                                             101,98765,-7),1))

    def test_depth_bounds_stencil_compare_and_validation_are_separate(self):
        mem=memory();gpu=GpuDevice(mem);install(mem,gpu,255)
        self.assertEqual(gpu.depth_range,(0,DEPTH_MAX))
        self.assertTrue(gpu.set_depth_range(20,40))
        for args in ((41,40),(-1,40),(20,MAX+1),(True,40),(20,40.0)):
            self.assertFalse(gpu.set_depth_range(*args))
            self.assertEqual(gpu.depth_range,(20,40))
        gpu.set_depth_state(1,1);gpu.clear_depth(35);gpu.clear_stencil(5)
        gpu.set_stencil_state(1,7,9,255,255,0,2,3)
        gpu.set_depth_bounds(1,35,35)
        gpu.draw_triangle_z(0,0,MAX,4,0,MAX,0,4,MAX,COLOR)
        self.assertEqual((gpu.depth[0],gpu.stencil[0]),(35,9)) # 40 fails depth
        gpu.draw_triangle_z(0,0,0,4,0,0,0,4,0,COLOR)
        self.assertEqual((gpu.depth[0],gpu.stencil[0]),(20,10))
        gpu.draw_triangle_z(0,0,0,4,0,0,0,4,0,COLOR)
        self.assertEqual((gpu.depth[0],gpu.stencil[0]),(20,10)) # stored bounds now fails
        gpu.set_depth_stencil_attachment(1);gpu.set_depth_bounds(0,0,MAX)
        gpu.set_depth_state(7,0);gpu.clear_depth(53);gpu.clear(BG)
        gpu.draw_triangle_z(0,0,0,4,0,0,0,4,0,COLOR)
        self.assertEqual((gpu.pixel(0,0),gpu.depth[0]),(COLOR,53))
        self.assertEqual(gpu.depth_range,(20,40))
        gpu.set_depth_bias(word(-100),0);gpu.set_depth_state(7,1)
        gpu.draw_triangle_z(0,0,0,4,0,0,0,4,0,COLOR)
        self.assertEqual(gpu.depth[0],0) # saturation is full D32, not viewport range
        gpu.clear_depth(999)
        self.assertEqual(gpu.depth[0],999)
        gpu.set_depth_stencil_attachment(0)
        self.assertEqual(gpu.depth[0],20)
        ring=CommandRing(gpu,COMMANDS,8)
        ring.read_pointer=ring.write_pointer=6
        words=[CMD_SET_DEPTH_RANGE,50,40]
        for i,w in enumerate(words):
            write_commands(mem,[w],COMMANDS+((6+i)%8)*4)
            ring.write_pointer=(7+i)%8
            self.assertEqual(ring.doorbell(),0)
            self.assertEqual(ring.read_pointer,6)
            self.assertEqual(gpu.depth_range,(20,40))
        write_commands(mem,[60],COMMANDS)
        self.assertEqual(ring.doorbell(),1)
        self.assertEqual(gpu.depth_range,(50,60))

    def test_guest_range_change_then_identity_reset_all_backends(self):
        commands=[CMD_CLEAR,BG,CMD_CLEAR_DEPTH,MAX,
                  CMD_SET_DEPTH_RANGE,100,200,
                  CMD_DRAW_TRIANGLE_Z,0,0,MAX,4,0,MAX,0,4,MAX,COLOR,
                  CMD_SET_DEPTH_RANGE,0,MAX,
                  CMD_DRAW_TRIANGLE_Z,4,0,MAX//2,8,0,MAX//2,4,4,MAX//2,COLOR,
                  CMD_FENCE,81,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.run(100)
                self.assertEqual((cpu.regs["rax"],cpu.gpu.fence),(1,81))
                self.assertEqual((cpu.gpu.depth[0],cpu.gpu.depth[4]),(200,MAX//2))
                self.assertEqual(cpu.gpu.depth_range,(0,MAX))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()


if __name__=="__main__":
    unittest.main()
