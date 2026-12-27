"""Signed homogeneous W is clipped before division through a positive guard."""
from fractions import Fraction
from itertools import combinations
import math
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe
from tests.test_gpu_clip import area, cross, hull
from tests.test_gpu_depth_clip import INSIDE, OUTSIDE, FAR, QUAD, count
from tests.test_gpu_resolve import COMMANDS, memory
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_CLIP_PROJECT_GUARDED_TRIANGLES, CMD_DRAW_VERTICES_INDIRECT,
    CMD_FENCE, CMD_END, CommandRing, DEPTH_MAX, GpuDevice, MAX_VERTICES, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.gpu_clip import (
    clip_triangle_guarded_xyz, screen_guarded_triangle_list, screen_depth_triangle_list,
)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

SOURCE,DEST,ARGS,INST = 0x20000,0x40000,0x60000,0x61000
VIEW=(0,0,16,16)
MAX=DEPTH_MAX
COLOR=0xff4162a3
CAP=24
CROSSING=((-512,512,256,512),(512,512,256,512),(0,-1792,-128,-256))
BEHIND=((-16,16,-1,-1),(16,16,0,0),(-16,-16,-2,-4))
ZERO_W=((-256,256,128,256),(256,256,128,256),(0,-512,0,0))


def pack(vertices):
    return b"".join(struct.pack("<iiii",*p) for p in vertices)


def clip(gpu,n=3,cap=CAP,src=SOURCE,dst=DEST,out=ARGS,view=VIEW,guard=256,color=COLOR):
    x,y,w,h=view
    return gpu.clip_project_guarded_triangles(src,dst,n,cap,out,x&MAX,y&MAX,w,h,guard,color)


def candidates(vertices,guard):
    """Enumerate feasible boundary intersections in original barycentric space.

    Unlike sequential clipping, solve the two free barycentric variables
    simultaneously for every pair of boundaries (three domain and seven
    clip constraints). All original W signs are legal; divide only the
    feasible, guarded points.
    """
    axes=[(Fraction(vertices[1][k]-vertices[0][k]),Fraction(vertices[2][k]-vertices[0][k]),
           Fraction(vertices[0][k])) for k in range(4)]
    xs,ys,zs,ws=axes
    planes=[(1,0,0),(0,1,0),(-1,-1,1),(ws[0],ws[1],ws[2]-guard)]
    for axis in (xs,ys):
        planes.append(tuple(w+a for w,a in zip(ws,axis)))
        planes.append(tuple(w-a for w,a in zip(ws,axis)))
    planes.extend((zs,tuple(w-z for w,z in zip(ws,zs))))
    feasible=set()
    for (a,b,c),(d,e,f) in combinations(planes,2):
        det=a*e-b*d
        if not det:
            continue
        u=Fraction(b*f-c*e,det)
        v=Fraction(c*d-a*f,det)
        if all(g*u+h*v+i>=0 for g,h,i in planes):
            feasible.add(tuple(g*u+h*v+i for g,h,i in axes))
    return feasible


def divided(p):
    x,y,z,w=p
    return x/w,y/w,z/w


def project(p,view):
    x,y,width,height=view
    px,py,pz=divided(p)
    return (math.floor(x+(1+px)*width/2+Fraction(1,2)),
            math.floor(y+(1-py)*height/2+Fraction(1,2)),
            math.floor(pz*MAX+Fraction(1,2)))


def confirm_rectangle(test,gpu,rows):
    for y in range(64):
        for x in range(64):
            inside=x<16 and y<rows
            test.assertEqual(gpu.pixel(x,y),COLOR if inside else 0,(x,y))
            test.assertEqual(gpu.depth[y*64+x],0x80000000 if inside else MAX)


class GuardedClipTests(unittest.TestCase):
    def test_exact_signed_w_against_independent_seven_plane_halfspaces(self):
        rng=random.Random(10501)
        cases=[(v,g) for v in (CROSSING, BEHIND, ZERO_W, INSIDE, OUTSIDE, FAR,QUAD[:3])
               for g in (1,128,256,384,512)]
        cases.extend((((-2**31,0,-2**31,-2**31),(0,2**31-1,2**31-2,2**31-1),
                       (2**31-1,-1,1,2**31-1)),g) for g in (1,2**31-1))
        cases.extend((tuple(tuple(rng.randint(-2048,2048) for _ in range(4))
                            for _ in range(3)),rng.choice((1,7,128,256,1024))) for _ in range(2048))
        for vertices,guard in cases:
            expected=candidates(vertices,guard)
            actual=clip_triangle_guarded_xyz(vertices,guard)
            self.assertLessEqual(len(actual),10)
            for p in actual:
                self.assertIn(p,expected)
                x,y,z,w=p
                self.assertTrue(w>=guard and -w<=x<=w and -w<=y<=w and 0<=z<=w)
            wantxy=hull([divided(p)[:2] for p in expected])
            actualxy=[divided(p)[:2] for p in actual]
            self.assertEqual(hull(actualxy),wantxy,vertices)
            self.assertEqual(abs(area(actualxy)),abs(area(wantxy)))

    def test_projection_winding_threshold_and_original_positive_path(self):
        rng=random.Random(10502)
        for vertices in (CROSSING,BEHIND,ZERO_W,INSIDE,OUTSIDE,FAR,QUAD[:3],QUAD[3:]):
            for v in (vertices,vertices[::-1]):
                for guard in (1,128,256,384,512):
                    exact=clip_triangle_guarded_xyz(v,guard)
                    winding=area([divided(p)[:2] for p in exact])
                    for _ in range(8):
                        view=(rng.randint(-64,64),rng.randint(-64,64),
                              rng.randint(1,64),rng.randint(1,64))
                        actual=screen_guarded_triangle_list(v,*view,guard)
                        expected={project(p,view) for p in candidates(v,guard)}
                        for p in actual:
                            self.assertIn(p,expected)
                        self.assertLessEqual(len(actual),24)
                        for i in range(0,len(actual),3):
                            self.assertLess(cross(*actual[i:i+3])*winding,0)
                        if all(p[3]>=guard for p in v):
                            self.assertEqual(actual,screen_depth_triangle_list(v,*view))
                        if not winding:
                            self.assertEqual(actual,[])
        for guard in (0,-1,True,1<<31):
            with self.assertRaises(ValueError):
                clip_triangle_guarded_xyz(CROSSING,guard)
        # Entirely behind or on W=0, or a guard collapsing the triangle,
        # is a successful empty geometry result, not a division fault.
        self.assertEqual(screen_guarded_triangle_list(BEHIND,*VIEW,1),[])
        self.assertEqual(screen_guarded_triangle_list(CROSSING,*VIEW,512),[])
        self.assertEqual(screen_guarded_triangle_list(CROSSING,*VIEW,2**31-1),[])

    def test_maximum_aliasing_batch_and_no_change_to_legacy_w(self):
        mem=memory();gpu=GpuDevice(mem)
        n=MAX_VERTICES//3*3
        raw=pack(INSIDE*(n//3))
        want=struct.pack("<iiIIiiIIiiII",0,0,0,COLOR,16,0,MAX,COLOR,
                         0,16,0x80000000,COLOR)*(n//3)
        for dst,out in ((SOURCE,ARGS),(SOURCE+4,ARGS),(DEST,SOURCE),(SOURCE-4,ARGS)):
            mem.write(VRAM_BASE+SOURCE-4,b"!"*4+raw+b"!"*4)
            self.assertTrue(clip(gpu,n,n,dst=dst,out=out,guard=1))
            self.assertEqual(count(mem,out),n)
            self.assertEqual(mem.read(VRAM_BASE+dst,len(want)),want)
        mem.write(VRAM_BASE+SOURCE,pack(ZERO_W))
        self.assertFalse(gpu.clip_project_depth_triangles(SOURCE,DEST,3,CAP,ARGS,*VIEW,COLOR))
        self.assertTrue(clip(gpu,guard=1))

    def test_exact_spans_validation_and_late_rollback(self):
        raw=pack(CROSSING);size=CAP*16
        points=screen_guarded_triangle_list(CROSSING,*VIEW,256)
        packed=b"".join(struct.pack("<iiII",*p,COLOR) for p in points)
        for input_size,input_perm,dst_size,dst_perm,out_perm,ok in (
                (48,"r",size,"w","w",True),(48,"r",size,"rw","rw",True),
                (47,"r",size,"rw","rw",False),(48,"w",size,"rw","rw",False),
                (48,"r",size-1,"rw","rw",False),(48,"r",size,"r","rw",False),
                (48,"r",size,"rw","r",False)):
            mem=Memory();gpu=GpuDevice(mem);dst=VRAM_SIZE-size
            mem.map(VRAM_BASE+SOURCE,input_size,input_perm,raw[:input_size])
            mem.map(VRAM_BASE+dst,dst_size,dst_perm,b"!"*dst_size)
            mem.map(VRAM_BASE+ARGS,4,out_perm,b"?"*4)
            self.assertEqual(clip(gpu,dst=dst),ok)
            if "r" in dst_perm:
                want=packed if ok else b""
                self.assertEqual(mem.read(VRAM_BASE+dst,dst_size),want+b"!"*(dst_size-len(want)))
            if "r" in out_perm:
                self.assertEqual(mem.read(VRAM_BASE+ARGS,4),struct.pack("<I",len(points)) if ok else b"????")
        mem=memory();gpu=GpuDevice(mem)
        mem.write(VRAM_BASE+SOURCE,pack(INSIDE+CROSSING))
        mem.write(VRAM_BASE+DEST,b"!"*size)
        mem.write(VRAM_BASE+ARGS,b"?"*4)
        self.assertFalse(clip(gpu,6,3))
        self.assertFalse(clip(gpu,6,CAP,out=DEST+size-4))
        args=[SOURCE,DEST,3,CAP,ARGS,0,0,16,16,256,COLOR]
        for i,bad in ((0,0),(0,SOURCE+1),(1,DEST+1),(2,0),(2,4),(2,4096),
                      (3,True),(3,2),(4,VRAM_SIZE),(4,ARGS+2),(5,-1),
                      (6,1<<32),(7,0),(8,1<<31),(5,0x7fffffff),
                      (9,0),(9,True),(9,-1),(9,1<<31),(10,True),(10,-1),(10,1<<32)):
            invalid=args.copy();invalid[i]=bad
            self.assertFalse(gpu.clip_project_guarded_triangles(*invalid))
        self.assertEqual(mem.read(VRAM_BASE+DEST,size),b"!"*size)
        self.assertEqual(mem.read(VRAM_BASE+ARGS,4),b"????")
        mem.write(VRAM_BASE+SOURCE,pack(BEHIND))
        self.assertTrue(clip(gpu,cap=3,guard=1))
        self.assertEqual(count(mem),0)
        self.assertEqual(mem.read(VRAM_BASE+DEST,size),b"!"*size)

    def test_threshold_raster_and_state_isolation(self):
        for guard,rows in ((256,16),(384,5),(512,0)):
            mem=memory();gpu=GpuDevice(mem)
            gpu.set_viewport(0,0,0,0)
            gpu.set_scissor(63,63,1,1)
            gpu.set_color_mask(0)
            gpu.set_depth_range(17,19)
            gpu.clear_stencil(9)
            mem.write(VRAM_BASE+SOURCE,pack(CROSSING))
            self.assertTrue(clip(gpu,guard=guard))
            self.assertEqual(gpu.viewport,(0,0,0,0))
            self.assertEqual(gpu.scissor,(63,63,1,1))
            self.assertEqual(gpu.depth_range,(17,19))
            self.assertEqual(gpu.stencil,bytearray([9])*4096)
            self.assertEqual(gpu.present(),bytes(16384))
            self.assertEqual(gpu.depth,[MAX]*4096)
            gpu.set_viewport(0,0,64,64)
            gpu.set_scissor(0,0,64,64)
            gpu.set_color_mask(15)
            gpu.set_depth_range(0,MAX)
            if rows:
                self.assertTrue(gpu.draw_shaded_vertices(DEST,0,count(mem)))
            else:
                self.assertEqual(count(mem),0)
            confirm_rectangle(self,gpu,rows)

    def test_wrapped_retry_and_authored_guest(self):
        mem=memory();gpu=GpuDevice(mem)
        mem.write(VRAM_BASE+SOURCE,pack(CROSSING))
        mem.write(VRAM_BASE+DEST,b"!"*(CAP*16))
        mem.write(VRAM_BASE+ARGS,b"?"*4)
        ring=CommandRing(gpu,COMMANDS,16)
        ring.read_pointer=ring.write_pointer=12
        packet=[CMD_CLIP_PROJECT_GUARDED_TRIANGLES,SOURCE,DEST,3,CAP,ARGS,*VIEW,0,COLOR,CMD_FENCE,105]
        for i,v in enumerate(packet):
            mem.write(COMMANDS+4*((12+i)%16),struct.pack("<I",v))
        ring.write_pointer=(12+len(packet))%16
        self.assertEqual(ring.doorbell(),0)
        self.assertEqual(ring.read_pointer,12)
        self.assertEqual(mem.read(VRAM_BASE+ARGS,4),b"????")
        mem.write(COMMANDS+4*((12+10)%16),struct.pack("<I",256))
        self.assertEqual(ring.doorbell(),2)
        self.assertEqual(gpu.fence,105)
        commands=[CMD_CLIP_PROJECT_GUARDED_TRIANGLES,SOURCE,DEST,3,CAP,ARGS,*VIEW,256,COLOR,
                  CMD_DRAW_VERTICES_INDIRECT,DEST,INST,ARGS,1,0,
                  CMD_CLIP_PROJECT_GUARDED_TRIANGLES,SOURCE,DEST,3,CAP,ARGS,*VIEW,512,0xffffffff,
                  CMD_DRAW_VERTICES_INDIRECT,DEST,INST,ARGS,1,0,CMD_FENCE,105,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.memory.write(VRAM_BASE+SOURCE,pack(CROSSING))
                cpu.memory.write(VRAM_BASE+ARGS,struct.pack("<4I",0,1,0,0))
                cpu.memory.write(VRAM_BASE+INST,bytes(8))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,105)
                self.assertEqual(count(cpu.memory),0)
                confirm_rectangle(self,cpu.gpu,16)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
