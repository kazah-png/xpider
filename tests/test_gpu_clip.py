"""Lateral positive-W clipping before the synthetic solid raster path."""
from fractions import Fraction
import math
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe
from tests.test_gpu_resolve import COMMANDS, memory
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_CLIP_PROJECT_TRIANGLES, CMD_DRAW_VERTICES, CMD_FENCE, CMD_END,
    CommandRing, DEPTH_MAX, GpuDevice, MAX_VERTICES, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.gpu_clip import clip_triangle_xy, screen_triangle_list
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

SOURCE, DEST, COUNT = 0x20000, 0x40000, 0x60000
CAP = 15
VIEW = (0, 0, 16, 16)


def cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def area(poly):
    return sum(a[0]*b[1]-a[1]*b[0] for a,b in zip(poly,poly[1:]+poly[:1]))


def normalized(vertices):
    return [(Fraction(x,w),Fraction(y,w)) for x,y,w in vertices]


def hull(points):
    """Independent convex hull of exact candidate intersections."""
    points=sorted(set(points))
    if len(points)<2:
        return points
    def chain(iterable):
        out=[]
        for p in iterable:
            while len(out)>1 and cross(out[-2],out[-1],p)<=0:
                out.pop()
            out.append(p)
        return out
    return chain(points)[:-1]+chain(reversed(points))[:-1]


def oracle(vertices):
    """Intersect the divided triangle with the square via edge candidates.

    Positive W guarantees that normalized edges remain straight. Unlike the
    production homogeneous polygon walk, enumerate triangle vertices, square
    corners, and all pairwise edge intersections, then take their hull.
    """
    triangle=normalized(vertices)
    winding=area(triangle)
    if winding==0:
        return []
    def inside(p):
        return all(cross(a,b,p)*winding>=0 for a,b in zip(triangle,triangle[1:]+triangle[:1]))
    def square(p):
        return all(-1<=v<=1 for v in p)
    candidates=[p for p in triangle if square(p)]
    candidates.extend((Fraction(x),Fraction(y)) for x in (-1,1) for y in (-1,1)
                      if inside((x,y)))
    for a,b in zip(triangle,triangle[1:]+triangle[:1]):
        for axis in (0,1):
            if a[axis]==b[axis]:
                continue
            for edge in (-1,1):
                t=(edge-a[axis])/(b[axis]-a[axis])
                if 0<=t<=1:
                    p=tuple(a[i]+t*(b[i]-a[i]) for i in (0,1))
                    if square(p):
                        candidates.append(p)
    return hull(candidates)


def pack(vertices):
    return b"".join(struct.pack("<iiI",*p) for p in vertices)


def clip(gpu,vertices=3,cap=CAP,src=SOURCE,dst=DEST,out=COUNT,view=VIEW):
    x,y,w,h=view
    return gpu.clip_project_triangles(src,dst,vertices,cap,out,x&DEPTH_MAX,y&DEPTH_MAX,w,h)


def count(mem,out=COUNT):
    return struct.unpack("<I",mem.read(VRAM_BASE+out,4))[0]


TRIANGLES=(
    ((-256,256,256),(256,256,256),(-256,-256,256)),
    ((-512,0,256),(0,1024,512),(0,-768,384)),
    ((-512,512,256),(1024,1024,512),(0,-768,384)),
    ((-1024,1024,256),(1024,1024,256),(0,-2048,256)),
    ((512,0,256),(768,128,256),(768,-128,256)),
    ((256,0,256),(512,128,256),(512,-128,256)),
    ((-512,-512,256),(0,0,512),(512,512,256)),
)


class ClipTests(unittest.TestCase):
    def test_exact_homogeneous_clip_against_divided_edge_intersections(self):
        rng=random.Random(9901)
        cases=list(TRIANGLES)
        for _ in range(2048):
            cases.append(tuple((rng.randint(-2048,2048),rng.randint(-2048,2048),
                                rng.choice((1,7,128,256,1024,DEPTH_MAX))) for _ in range(3)))
        cases.extend((((-0x80000000,0,1),(0,0x7fffffff,DEPTH_MAX),(0x7fffffff,-1,1)),
                      ((-0x80000000,0,DEPTH_MAX),(0,0x7fffffff,1),(0,-0x80000000,1))))
        for vertices in cases:
            got=[(x/w,y/w) for x,y,w in clip_triangle_xy(vertices)]
            want=oracle(vertices)
            if area(normalized(vertices))!=0:
                self.assertEqual(hull(got),want,vertices)
                self.assertEqual(abs(area(got)),abs(area(want)))
                self.assertLessEqual(len(got),7)
            for x,y in got:
                self.assertTrue(-1<=x<=1 and -1<=y<=1)
            if area(normalized(vertices))==0:
                self.assertEqual(screen_triangle_list(vertices,*VIEW),[])

    def test_projection_winding_and_exact_screen_vertices(self):
        rng=random.Random(9902)
        for vertices in TRIANGLES:
            for reverse in (False,True):
                v=vertices[::-1] if reverse else vertices
                poly=oracle(v)
                for _ in range(16):
                    x,y=rng.randint(-32,32),rng.randint(-32,32)
                    w,h=rng.randrange(16,65,8),rng.randrange(16,65,8)
                    points=screen_triangle_list(v,x,y,w,h)
                    def to_screen(p):
                        return (math.floor(x+(1+p[0])*w/2+Fraction(1,2)),
                                math.floor(y+(1-p[1])*h/2+Fraction(1,2)))
                    expected=[to_screen(p) for p in poly]
                    if abs(area(poly))>0:
                        self.assertEqual(hull(points),hull(expected))
                        self.assertEqual(abs(sum(cross(*points[i:i+3]) for i in range(0,len(points),3))),
                                         abs(area(hull(expected))))
                    else:
                        self.assertEqual(points,[])
                    for i in range(0,len(points),3):
                        self.assertLess(cross(*points[i:i+3])*area(normalized(v)),0)
                    self.assertLessEqual(len(points),15)

    def test_maximum_batch_and_input_aliases(self):
        mem=memory()
        gpu=GpuDevice(mem)
        # 1365 triangles, each fully inside. Packed source and output overlap;
        # count can overlap an original input word, but never destination.
        n=MAX_VERTICES//3*3
        raw=pack(TRIANGLES[0]*(n//3))
        want=struct.pack("<6i",0,0,16,0,0,16)*(n//3)
        for dst,out in ((SOURCE,COUNT),(SOURCE+4,COUNT),(DEST,SOURCE),(SOURCE-4,COUNT)):
            mem.write(VRAM_BASE+SOURCE-4,b"!"*4+raw+b"!"*4)
            self.assertTrue(clip(gpu,n,n,dst=dst,out=out))
            self.assertEqual(count(mem,out),n)
            self.assertEqual(mem.read(VRAM_BASE+dst,len(want)),want)

    def test_exact_spans_capacity_and_late_failure_atomicity(self):
        raw=pack(TRIANGLES[2])
        for in_size,in_perm,dst_size,dst_perm,out_perm,ok in (
                (36,"r",120,"w","w",True),(36,"r",120,"rw","rw",True),
                (35,"r",120,"rw","rw",False),(36,"w",120,"rw","rw",False),
                (36,"r",119,"rw","rw",False),(36,"r",120,"r","rw",False),
                (36,"r",120,"rw","r",False)):
            mem=Memory();gpu=GpuDevice(mem)
            dst=VRAM_SIZE-120
            mem.map(VRAM_BASE+SOURCE,in_size,in_perm,raw[:in_size])
            mem.map(VRAM_BASE+dst,dst_size,dst_perm,b"!"*dst_size)
            mem.map(VRAM_BASE+COUNT,4,out_perm,b"?"*4)
            self.assertEqual(clip(gpu,dst=dst),ok)
            if "r" in dst_perm:
                want=b"".join(struct.pack("<ii",*p) for p in screen_triangle_list(TRIANGLES[2],*VIEW)) if ok else b""
                self.assertEqual(mem.read(VRAM_BASE+dst,dst_size),want+b"!"*(dst_size-len(want)))
            if "r" in out_perm:
                self.assertEqual(mem.read(VRAM_BASE+COUNT,4),struct.pack("<I",12) if ok else b"????")
        mem=memory();gpu=GpuDevice(mem)
        source=pack(TRIANGLES[0]+TRIANGLES[2])
        mem.write(VRAM_BASE+SOURCE,source)
        mem.write(VRAM_BASE+DEST,b"!"*120)
        mem.write(VRAM_BASE+COUNT,b"?"*4)
        self.assertFalse(clip(gpu,6,12)) # first triangle fits, combined output does not
        self.assertFalse(clip(gpu,6,15,out=DEST+116))
        bad=source[:-4]+bytes(4)
        mem.write(VRAM_BASE+SOURCE,bad)
        self.assertFalse(clip(gpu,6,15))
        self.assertEqual(mem.read(VRAM_BASE+SOURCE,len(bad)),bad)
        self.assertEqual(mem.read(VRAM_BASE+DEST,120),b"!"*120)
        self.assertEqual(mem.read(VRAM_BASE+COUNT,4),b"????")
        args=[SOURCE,DEST,3,15,COUNT,0,0,16,16]
        for i,value in ((0,0),(0,SOURCE+2),(1,DEST+1),(2,0),(2,4),(2,4096),
                        (3,True),(3,2),(4,VRAM_SIZE),(4,COUNT+2),(5,-1),
                        (6,1<<32),(7,0),(8,1<<31),(5,0x7fffffff)):
            invalid=args.copy();invalid[i]=value
            self.assertFalse(gpu.clip_project_triangles(*invalid))
        mem.write(VRAM_BASE+SOURCE,pack(TRIANGLES[4]))
        self.assertTrue(clip(gpu,cap=3))
        self.assertEqual(count(mem),0)
        self.assertEqual(mem.read(VRAM_BASE+DEST,120),b"!"*120)

    def test_rendered_clip_quadrilateral_and_state_independence(self):
        mem=memory();gpu=GpuDevice(mem)
        gpu.set_viewport(0,0,0,0)
        gpu.set_scissor(63,63,1,1)
        gpu.set_color_mask(0)
        gpu.clear_depth(17)
        gpu.clear_stencil(9)
        before=gpu.present()
        mem.write(VRAM_BASE+SOURCE,pack(TRIANGLES[1]))
        self.assertTrue(clip(gpu))
        self.assertEqual(count(mem),6)
        self.assertEqual(gpu.present(),before)
        self.assertEqual(gpu.viewport,(0,0,0,0))
        self.assertEqual(gpu.scissor,(63,63,1,1))
        self.assertEqual(gpu.depth,[17]*4096)
        self.assertEqual(gpu.stencil,bytearray([9])*4096)
        gpu.set_viewport(0,0,64,64);gpu.set_scissor(0,0,64,64);gpu.set_color_mask(15)
        self.assertTrue(gpu.draw_vertices(DEST,0,count(mem),0xff112233))
        for y in range(64):
            for x in range(64):
                self.assertEqual(gpu.pixel(x,y),0xff112233 if x<8 and y<16 else 0)

    def test_wrapped_retry_and_authored_guest(self):
        mem=memory();gpu=GpuDevice(mem)
        mem.write(VRAM_BASE+SOURCE,pack(TRIANGLES[1])[:-4]+bytes(4))
        mem.write(VRAM_BASE+DEST,b"!"*120)
        mem.write(VRAM_BASE+COUNT,b"?"*4)
        ring=CommandRing(gpu,COMMANDS,16)
        ring.read_pointer=ring.write_pointer=12
        packet=[CMD_CLIP_PROJECT_TRIANGLES,SOURCE,DEST,3,15,COUNT,*VIEW,CMD_FENCE,91]
        for i,v in enumerate(packet):
            mem.write(COMMANDS+4*((12+i)%16),struct.pack("<I",v))
        ring.write_pointer=(12+len(packet))%16
        self.assertEqual(ring.doorbell(),0)
        self.assertEqual(ring.read_pointer,12)
        self.assertEqual(mem.read(VRAM_BASE+COUNT,4),b"????")
        mem.write(VRAM_BASE+SOURCE,pack(TRIANGLES[1]))
        self.assertEqual(ring.doorbell(),2)
        self.assertEqual(gpu.fence,91)
        self.assertEqual(count(mem),6)
        commands=[CMD_CLIP_PROJECT_TRIANGLES,SOURCE,DEST,3,15,COUNT,*VIEW,
                  CMD_DRAW_VERTICES,DEST,0,6,0xff55aa33,CMD_END]
        for backend in backends():
            cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.memory.write(VRAM_BASE+SOURCE,pack(TRIANGLES[1]))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(count(cpu.memory),6)
                self.assertEqual(cpu.gpu.pixel(3,3),0xff55aa33)
                self.assertEqual(cpu.gpu.pixel(9,3),0)
                self.assertEqual(cpu.gpu.pixel(3,17),0)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
