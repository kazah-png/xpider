"""Six-plane positive-W clipping with normalized depth and flat colour."""
from fractions import Fraction
from itertools import combinations
import math
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe
from tests.test_gpu_clip import area, cross, hull
from tests.test_gpu_resolve import COMMANDS, memory
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_CLIP_PROJECT_DEPTH_TRIANGLES, CMD_DRAW_VERTICES_INDIRECT, CMD_END,
    CMD_FENCE, CommandRing, DEPTH_MAX, GpuDevice, MAX_VERTICES, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.gpu_clip import clip_triangle_xyz, screen_depth_triangle_list
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

SOURCE, DEST, ARGS, INST = 0x20000, 0x40000, 0x60000, 0x61000
VIEW = (0, 0, 16, 16)
COLOR = 0xff55aa33
CAP = 21
MAX = DEPTH_MAX
QUAD = ((-256,256,-128,256),(256,256,384,256),(-256,-256,-128,256),
        (256,256,384,256),(256,-256,384,256),(-256,-256,-128,256))
INSIDE = ((-256,256,0,256),(256,256,256,256),(-256,-256,128,256))
OUTSIDE = ((-256,256,-1,256),(256,256,-2,256),(-256,-256,-3,256))
FAR = tuple((x,y,w+1,w) for x,y,z,w in OUTSIDE)


def divided(vertices):
    return [tuple(Fraction(v,w) for v in (x,y,z)) for x,y,z,w in vertices]


def oracle(vertices):
    """Enumerate intersections of nine halfspaces in divided barycentric space.

    Unlike clipping the polygon edge by edge in homogeneous coordinates,
    solve every pair of boundary equations in the two free barycentric
    variables and keep the feasible points. Linear depth on the divided
    triangle is an independent consequence of positive homogeneous W.
    """
    t = divided(vertices)
    xy = [p[:2] for p in t]
    if area(xy) == 0:
        return {}, t
    # p = t0 + u*(t1-t0) + v*(t2-t0).
    axes = [(t[1][k]-t[0][k],t[2][k]-t[0][k],t[0][k]) for k in range(3)]
    planes = [(1,0,0),(0,1,0),(-1,-1,1)]
    for (a,b,c),low,high in zip(axes,(-1,-1,0),(1,1,1)):
        planes.extend(((a,b,c-low),(-a,-b,high-c)))
    candidates = {}
    for (a,b,c),(d,e,f) in combinations(planes,2):
        determinant = a*e-b*d
        if not determinant:
            continue
        u = Fraction(b*f-c*e,determinant)
        v = Fraction(c*d-a*f,determinant)
        if all(g*u+h*v+i >= 0 for g,h,i in planes):
            x,y,z = (g*u+h*v+i for g,h,i in axes)
            candidates[x,y] = z
    return candidates,t


def depth_at(x,y,t):
    a,b,c = t
    determinant = cross(a,b,c)
    u = ((x-a[0])*(c[1]-a[1])-(y-a[1])*(c[0]-a[0]))/determinant
    v = ((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))/determinant
    return a[2]+u*(b[2]-a[2])+v*(c[2]-a[2])


def pack(vertices):
    return b"".join(struct.pack("<iiiI",*p) for p in vertices)


def count(mem,out=ARGS):
    return struct.unpack("<I",mem.read(VRAM_BASE+out,4))[0]


def clip(gpu,n=3,cap=CAP,src=SOURCE,dst=DEST,out=ARGS,view=VIEW,color=COLOR):
    x,y,w,h=view
    return gpu.clip_project_depth_triangles(src,dst,n,cap,out,x&MAX,y&MAX,w,h,color)


class DepthClipTests(unittest.TestCase):
    def test_exact_six_planes_against_divided_halfspace_intersections(self):
        rng=random.Random(10101)
        cases=[INSIDE,OUTSIDE,FAR,QUAD[:3],QUAD[3:],
               ((-2**31,0,-2**31,1),(0,2**31-1,2**31-1,MAX),(2**31-1,-1,1,1)),
               ((-2**31,0,2**31-1,MAX),(0,2**31-1,-1,1),(0,-2**31,0,1)),
               ((-512,-512,-128,256),(0,0,128,512),(512,512,512,256))]
        cases.extend(tuple((*[rng.randint(-2048,2048) for _ in range(3)],
                            rng.choice((1,7,128,256,1024,MAX))) for _ in range(3))
                     for _ in range(2048))
        for vertices in cases:
            candidates,t=oracle(vertices)
            actual=[(x/w,y/w,z/w) for x,y,z,w in clip_triangle_xyz(vertices)]
            xy=[p[:2] for p in actual]
            winding=area([p[:2] for p in t])
            if winding:
                wanted=hull(list(candidates))
                self.assertEqual(hull(xy),wanted,vertices)
                self.assertEqual(abs(area(xy)),abs(area(wanted)))
                self.assertLessEqual(len(xy),9)
                for x,y,z in actual:
                    self.assertEqual(z,depth_at(x,y,t))
            else:
                self.assertEqual(screen_depth_triangle_list(vertices,*VIEW),[])
            for x,y,z in actual:
                self.assertTrue(-1<=x<=1 and -1<=y<=1 and 0<=z<=1)

    def test_projection_depth_and_winding_against_independent_ratios(self):
        rng=random.Random(10102)
        for vertices in (INSIDE,OUTSIDE,FAR,QUAD[:3],QUAD[3:],
                         ((-512,512,-9,256),(1024,1024,641,512),(0,-768,100,384))):
            for reverse in (False,True):
                v=vertices[::-1] if reverse else vertices
                candidates,t=oracle(v)
                for _ in range(16):
                    x,y=rng.randint(-64,64),rng.randint(-64,64)
                    w,h=rng.randrange(16,65,8),rng.randrange(16,65,8)
                    actual=screen_depth_triangle_list(v,x,y,w,h)
                    expected={(math.floor(x+(1+px)*w/2+Fraction(1,2)),
                               math.floor(y+(1-py)*h/2+Fraction(1,2)),
                               math.floor(z*MAX+Fraction(1,2)))
                              for (px,py),z in candidates.items()}
                    projected=hull([p[:2] for p in expected])
                    if area(projected):
                        self.assertEqual(hull([p[:2] for p in actual]),projected)
                        self.assertEqual(abs(sum(cross(*actual[i:i+3]) for i in range(0,len(actual),3))),
                                         abs(area(projected)))
                    else:
                        self.assertEqual(actual,[])
                    for p in actual:
                        self.assertIn(p,expected)
                    for i in range(0,len(actual),3):
                        self.assertLess(cross(*actual[i:i+3])*area([p[:2] for p in t]),0)
                    self.assertLessEqual(len(actual),21)
        # Exact depths 0, 1, 1/2 and tie rounding, not linear clip-space Z.
        points=screen_depth_triangle_list(INSIDE,*VIEW)
        self.assertEqual(points,[(0,0,0),(16,0,MAX),(0,16,0x80000000)])
        thin=((0,0,0,1024),(1,0,1024,1024),(0,1,512,1024))
        self.assertEqual(screen_depth_triangle_list(thin,0,0,1,1),[])

    def test_maximum_batch_and_input_aliases(self):
        mem=memory();gpu=GpuDevice(mem)
        n=MAX_VERTICES//3*3
        raw=pack(INSIDE*(n//3))
        want=struct.pack("<iiIIiiIIiiII",0,0,0,COLOR,16,0,MAX,COLOR,
                         0,16,0x80000000,COLOR)*(n//3)
        for dst,out in ((SOURCE,ARGS),(SOURCE+4,ARGS),(DEST,SOURCE),(SOURCE-4,ARGS)):
            mem.write(VRAM_BASE+SOURCE-4,b"!"*4+raw+b"!"*4)
            self.assertTrue(clip(gpu,n,n,dst=dst,out=out))
            self.assertEqual(count(mem,out),n)
            self.assertEqual(mem.read(VRAM_BASE+dst,len(want)),want)

    def test_exact_spans_and_rollback(self):
        raw=pack(QUAD[:3])
        size=CAP*16
        for in_size,in_perm,dst_size,dst_perm,out_perm,ok in (
                (48,"r",size,"w","w",True),(48,"r",size,"rw","rw",True),
                (47,"r",size,"rw","rw",False),(48,"w",size,"rw","rw",False),
                (48,"r",size-1,"rw","rw",False),(48,"r",size,"r","rw",False),
                (48,"r",size,"rw","r",False)):
            mem=Memory();gpu=GpuDevice(mem);dst=VRAM_SIZE-size
            mem.map(VRAM_BASE+SOURCE,in_size,in_perm,raw[:in_size])
            mem.map(VRAM_BASE+dst,dst_size,dst_perm,b"!"*dst_size)
            mem.map(VRAM_BASE+ARGS,4,out_perm,b"?"*4)
            self.assertEqual(clip(gpu,dst=dst),ok)
            points=screen_depth_triangle_list(QUAD[:3],*VIEW) if ok else []
            expected=b"".join(struct.pack("<iiII",*p,COLOR) for p in points)
            if "r" in dst_perm:
                self.assertEqual(mem.read(VRAM_BASE+dst,dst_size),expected+b"!"*(dst_size-len(expected)))
            if "r" in out_perm:
                self.assertEqual(mem.read(VRAM_BASE+ARGS,4),struct.pack("<I",len(points)) if ok else b"????")
        mem=memory();gpu=GpuDevice(mem)
        original=pack(INSIDE+QUAD[:3])
        mem.write(VRAM_BASE+SOURCE,original)
        mem.write(VRAM_BASE+DEST,b"!"*size)
        mem.write(VRAM_BASE+ARGS,b"?"*4)
        self.assertFalse(clip(gpu,6,3))
        self.assertFalse(clip(gpu,6,CAP,out=DEST+size-4))
        mem.write(VRAM_BASE+SOURCE,original[:-4]+bytes(4))
        self.assertFalse(clip(gpu,6,CAP))
        self.assertEqual(mem.read(VRAM_BASE+DEST,size),b"!"*size)
        self.assertEqual(mem.read(VRAM_BASE+ARGS,4),b"????")
        args=[SOURCE,DEST,3,CAP,ARGS,0,0,16,16,COLOR]
        for i,bad in ((0,0),(0,SOURCE+1),(1,DEST+1),(2,0),(2,4),(2,4096),
                      (3,True),(3,2),(4,VRAM_SIZE),(4,ARGS+2),(5,-1),
                      (6,1<<32),(7,0),(8,1<<31),(5,0x7fffffff),
                      (9,True),(9,-1),(9,1<<32),(9,None)):
            invalid=args.copy();invalid[i]=bad
            self.assertFalse(gpu.clip_project_depth_triangles(*invalid))
        for vertices in (OUTSIDE,FAR):
            mem.write(VRAM_BASE+SOURCE,pack(vertices))
            self.assertTrue(clip(gpu,cap=3))
            self.assertEqual(count(mem),0)
            self.assertEqual(mem.read(VRAM_BASE+DEST,size),b"!"*size)

    def test_clipped_depth_gradient_raster_and_state_isolation(self):
        mem=memory();gpu=GpuDevice(mem)
        gpu.set_viewport(0,0,0,0)
        gpu.set_scissor(63,63,1,1)
        gpu.set_color_mask(0)
        gpu.set_depth_range(17,19)
        gpu.clear_stencil(9)
        mem.write(VRAM_BASE+SOURCE,pack(QUAD))
        self.assertTrue(clip(gpu,6,42))
        self.assertEqual(gpu.viewport,(0,0,0,0))
        self.assertEqual(gpu.scissor,(63,63,1,1))
        self.assertEqual(gpu.stencil,bytearray([9])*4096)
        self.assertEqual(gpu.depth_range,(17,19))
        self.assertEqual(gpu.present(),bytes(16384))
        self.assertEqual(gpu.depth,[MAX]*4096)
        gpu.set_viewport(0,0,64,64);gpu.set_scissor(0,0,64,64)
        gpu.set_color_mask(15);gpu.set_depth_range(0,MAX)
        self.assertTrue(gpu.draw_shaded_vertices(DEST,0,count(mem)))
        for y in range(64):
            for x in range(64):
                inside=4<=x<12 and y<16
                self.assertEqual(gpu.pixel(x,y),COLOR if inside else 0)
                expected=(MAX*(2*x-7)+8)//16 if inside else MAX
                self.assertEqual(gpu.depth[y*64+x],expected)
        # Reuse the clipped XY polygon at a constant half-depth. Only the
        # half whose projected depth was farther away should be replaced.
        n=count(mem)
        overlay=bytearray(mem.read(VRAM_BASE+DEST,16*n))
        for at in range(0,len(overlay),16):
            struct.pack_into("<II",overlay,at+8,0x80000000,0xff112233)
        mem.write(VRAM_BASE+DEST,overlay)
        self.assertTrue(gpu.draw_shaded_vertices(DEST,0,n))
        for y in range(64):
            for x in range(64):
                inside=4<=x<12 and y<16
                expected=(MAX*(2*x-7)+8)//16 if inside else MAX
                self.assertEqual(gpu.pixel(x,y),(COLOR if x<8 else 0xff112233) if inside else 0)
                self.assertEqual(gpu.depth[y*64+x],min(expected,0x80000000) if inside else MAX)

    def test_wrapped_retry_and_guest_indirect_depth_draw(self):
        mem=memory();gpu=GpuDevice(mem)
        mem.write(VRAM_BASE+SOURCE,pack(QUAD)[:-4]+bytes(4))
        mem.write(VRAM_BASE+DEST,b"!"*(42*16))
        mem.write(VRAM_BASE+ARGS,b"?"*4)
        ring=CommandRing(gpu,COMMANDS,16)
        ring.read_pointer=ring.write_pointer=12
        packet=[CMD_CLIP_PROJECT_DEPTH_TRIANGLES,SOURCE,DEST,6,42,ARGS,*VIEW,COLOR,CMD_FENCE,101]
        for i,v in enumerate(packet):
            mem.write(COMMANDS+4*((12+i)%16),struct.pack("<I",v))
        ring.write_pointer=(12+len(packet))%16
        self.assertEqual(ring.doorbell(),0)
        self.assertEqual(ring.read_pointer,12)
        self.assertEqual(mem.read(VRAM_BASE+ARGS,4),b"????")
        mem.write(VRAM_BASE+SOURCE,pack(QUAD))
        self.assertEqual(ring.doorbell(),2)
        self.assertEqual(gpu.fence,101)
        commands=[CMD_CLIP_PROJECT_DEPTH_TRIANGLES,SOURCE,DEST,6,42,ARGS,*VIEW,COLOR,
                  CMD_DRAW_VERTICES_INDIRECT,DEST,INST,ARGS,1,0,
                  CMD_CLIP_PROJECT_DEPTH_TRIANGLES,SOURCE+96,DEST,3,21,ARGS,*VIEW,0xffffffff,
                  CMD_DRAW_VERTICES_INDIRECT,DEST,INST,ARGS,1,0,CMD_FENCE,101,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.memory.write(VRAM_BASE+SOURCE,pack(QUAD+OUTSIDE))
                cpu.memory.write(VRAM_BASE+ARGS,struct.pack("<4I",0,1,0,0))
                cpu.memory.write(VRAM_BASE+INST,bytes(8))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,101)
                self.assertEqual(count(cpu.memory),0)
                for y in range(64):
                    for x in range(64):
                        inside=4<=x<12 and y<16
                        self.assertEqual(cpu.gpu.pixel(x,y),COLOR if inside else 0)
                        expected=(MAX*(2*x-7)+8)//16 if inside else MAX
                        self.assertEqual(cpu.gpu.depth[y*64+x],expected)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
