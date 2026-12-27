"""Guarded signed homogeneous W with perspective UV and RGBA."""
from fractions import Fraction
from itertools import combinations
import math
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe
from tests.test_gpu_clip import area, hull
from tests.test_gpu_depth_clip import INSIDE, OUTSIDE, FAR, count
from tests.test_gpu_guarded_clip import CROSSING, BEHIND, ZERO_W
from tests.test_gpu_resolve import COMMANDS, memory
from tests.test_gpu_texture_clip import PALETTE, ratio_integers, round_half_up
from tests.test_gpu_tinted_clip import channels, rgba8, colorize
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_CLIP_PROJECT_GUARDED_TINTED_TRIANGLES, CMD_DRAW_VERTICES_INDIRECT,
    CMD_SET_TEXTURE, CMD_FENCE, CMD_END, CommandRing, DEPTH_MAX, GpuDevice,
    MAX_VERTICES, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.gpu_clip import (
    clip_triangle_uv_rgba, screen_tinted_triangle_list, screen_texture_triangle_list,
    screen_guarded_triangle_list)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

SOURCE, DEST, ARGS, INST, TEX = 0x20000, 0x40000, 0x60000, 0x61000, 0x62000
VIEW=(0,0,16,16)
MAX=DEPTH_MAX
CAP=24
TOP,BOTTOM=0xb45a3c1e,0xf0f01ed2
GRADIENT=tuple((*p,u,0,c) for p,u,c in zip(CROSSING,(0,0,2304),(TOP,TOP,BOTTOM)))
OVERFLOW=((-633746250,1007908693,-976442832,1530394144,0,0,TOP),
          (-384686357,2143395114,1014993439,-70967929,0,0,BOTTOM),
          (1254072209,1493393992,53439429,2095804864,0,0,TOP))


def textured(vertices):
    return colorize(tuple((*p,u,v) for p,(u,v) in zip(vertices,((-1024,2048),(4096,-123),(-1,777)))))


def pack(vertices):
    return b"".join(struct.pack("<iiiiiiI",*p) for p in vertices)


def clip(gpu,n=3,cap=CAP,src=SOURCE,dst=DEST,out=ARGS,view=VIEW,guard=256):
    x,y,w,h=view
    return gpu.clip_project_guarded_tinted_triangles(src,dst,n,cap,out,x&MAX,y&MAX,w,h,guard)


def oracle(vertices,guard):
    """Solve pairs of boundaries in original barycentric coordinates.

    Interpolate every attribute from those two barycentric variables, not
    the sequential edge-clipping calculation or divided original points.
    """
    records=[(*p[:6],*channels(p[6])) for p in vertices]
    axes=[(Fraction(records[1][k]-records[0][k]),Fraction(records[2][k]-records[0][k]),
           Fraction(records[0][k])) for k in range(10)]
    xs,ys,zs,ws,us,vs,*rgba=axes
    planes=[(1,0,0),(0,1,0),(-1,-1,1),(ws[0],ws[1],ws[2]-guard)]
    for axis in (xs,ys):
        planes.extend((tuple(w+a for w,a in zip(ws,axis)),
                       tuple(w-a for w,a in zip(ws,axis))))
    planes.extend((zs,tuple(w-z for w,z in zip(ws,zs))))
    feasible=set()
    for (a,b,c),(d,e,f) in combinations(planes,2):
        det=a*e-b*d
        if not det:
            continue
        u=Fraction(b*f-c*e,det)
        v=Fraction(c*d-a*f,det)
        if all(g*u+h*v+i>=0 for g,h,i in planes):
            feasible.add(tuple(g*u+h*v+i for g,h,i in (xs,ys,zs,us,vs,*rgba,ws)))
    return feasible


def reference(vertices,view,guard):
    x,y,w,h=view
    ledger={}
    for px,py,pz,u,v,*rgba,weight in oracle(vertices,guard):
        key=(round_half_up(x+(1+px/weight)*w/2),
             round_half_up(y+(1-py/weight)*h/2),
             round_half_up(pz/weight*MAX))
        ledger.setdefault(key,set()).add((round_half_up(u),round_half_up(v),rgba8(rgba),weight))
    geometry=screen_guarded_triangle_list([p[:4] for p in vertices],*view,guard)
    points=[]
    for p in geometry:
        if len(ledger[p])!=1:
            return False,None
        points.append((*p,*next(iter(ledger[p]))))
    result=[]
    for at in range(0,len(points),3):
        triangle=points[at:at+3]
        weights=ratio_integers([p[-1] for p in triangle])
        if max(weights)>MAX:
            return True,None
        result.extend((*p[:5],w,p[5]) for p,w in zip(triangle,weights))
    return True,result


def confirm_gradient(test,gpu,guard,rows):
    for y in range(64):
        for x in range(64):
            inside=x<16 and y<rows
            if inside:
                # Quantized lower edge is at the integer row boundary.
                # Interpolate with exact reciprocal W over that span.
                t=Fraction(2*y+1,2*rows)
                lower={256:768,384:384}[guard]
                u=round_half_up((t*lower/guard)/((1-t)/512+t/guard))
                homogeneous=(t/guard)/((1-t)/512+t/guard)
                lower_t={256:Fraction(1,3),384:Fraction(1,6)}[guard]
                tint=tuple(round_half_up(a+(b-a)*lower_t*homogeneous)
                           for a,b in zip(channels(TOP),channels(BOTTOM)))
                texel=channels(PALETTE[min(7,(u+128)//256)])
                value=sum(((a*b+127)//255) << (8*i) for i,(a,b) in enumerate(zip(texel,tint)))
            else:
                value=0
            test.assertEqual(gpu.pixel(x,y),value,(x,y,guard))
            test.assertEqual(gpu.depth[y*64+x],0x80000000 if inside else MAX)


class GuardedTintedClipTests(unittest.TestCase):
    def test_exact_varyings_against_independent_seven_plane_halfspaces(self):
        rng=random.Random(10701)
        cases=[(textured(v),g) for v in (CROSSING,BEHIND,ZERO_W,INSIDE,OUTSIDE,FAR)
               for g in (1,128,256,384,512)]
        cases.extend(((GRADIENT,256),(GRADIENT,384),(OVERFLOW,17)))
        cases.extend((tuple((*[rng.randint(-2048,2048) for _ in range(4)],
                             rng.randint(-2**31,2**31-1),rng.randint(-2**31,2**31-1),rng.getrandbits(32))
                            for _ in range(3)),rng.choice((1,7,128,256,1024))) for _ in range(2048))
        for vertices,guard in cases:
            expected=oracle(vertices,guard)
            actual=clip_triangle_uv_rgba(vertices,minimum_w=guard)
            self.assertLessEqual(len(actual),10)
            for p in actual:
                self.assertIn(p,expected)
                x,y,z,u,v,*rgba,w=p
                self.assertTrue(all(0<=c<=255 for c in rgba))
                self.assertTrue(w>=guard and -w<=x<=w and -w<=y<=w and 0<=z<=w)
            wantxy=hull([(p[0]/p[-1],p[1]/p[-1]) for p in expected])
            actualxy=[(p[0]/p[-1],p[1]/p[-1]) for p in actual]
            self.assertEqual(hull(actualxy),wantxy,vertices)
            self.assertEqual(abs(area(actualxy)),abs(area(wantxy)))

    def test_quantization_ratios_and_legacy_positive_equivalence(self):
        rng=random.Random(10702)
        cases=[(GRADIENT,256),(GRADIENT,384),(OVERFLOW,17),(textured(ZERO_W),1)]
        cases.extend((tuple((*[rng.randint(-2048,2048) for _ in range(4)],
                             rng.randint(-65536,65536),rng.randint(-65536,65536),rng.getrandbits(32))
                            for _ in range(3)),rng.choice((1,7,128,256))) for _ in range(384))
        accepted=rejected=checked=0
        for vertices,guard in cases:
            for v in (vertices,vertices[::-1]):
                view=(-123,97,2**28,2**28)
                unique,wanted=reference(v,view,guard)
                if not unique:
                    continue
                actual=screen_tinted_triangle_list(v,*view,minimum_w=guard)
                self.assertEqual(actual,wanted,v)
                plain=screen_texture_triangle_list([p[:6] for p in v],*view,minimum_w=guard)
                self.assertEqual(None if actual is None else [p[:6] for p in actual],plain)
                checked+=1
                if wanted is None:
                    rejected+=1
                elif actual:
                    accepted+=1
                    for i in range(0,len(actual),3):
                        self.assertEqual(math.gcd(*(p[5] for p in actual[i:i+3])),1)
                if all(p[3]>=guard for p in v):
                    self.assertEqual(actual,screen_tinted_triangle_list(v,*view))
        self.assertGreater(checked,700)
        self.assertGreater(accepted,20)
        self.assertGreater(rejected,10)
        self.assertIsNone(screen_tinted_triangle_list(OVERFLOW,0,0,64,64,minimum_w=17))
        self.assertEqual(screen_tinted_triangle_list(textured(BEHIND),*VIEW,minimum_w=1),[])
        for guard in (0,-1,True,1<<31):
            with self.assertRaises(ValueError):
                clip_triangle_uv_rgba(GRADIENT,minimum_w=guard)

    def test_maximum_aliasing_batch_and_no_change_to_legacy_w(self):
        mem=memory();gpu=GpuDevice(mem)
        n=MAX_VERTICES//3*3
        v=textured(INSIDE)
        raw=pack(v*(n//3))
        want=b"".join(struct.pack("<iiIiiII",x,y,z,p[4],p[5],1,p[6])
                      for (x,y,z),p in zip(((0,0,0),(16,0,MAX),(0,16,0x80000000)),v))*(n//3)
        for dst,out in ((SOURCE,ARGS),(SOURCE+4,ARGS),(DEST,SOURCE),(SOURCE-4,ARGS)):
            mem.write(VRAM_BASE+SOURCE-4,b"!"*4+raw+b"!"*4)
            self.assertTrue(clip(gpu,n,n,dst=dst,out=out,guard=1))
            self.assertEqual(count(mem,out),n)
            self.assertEqual(mem.read(VRAM_BASE+dst,len(want)),want)
        mem.write(VRAM_BASE+SOURCE,pack(textured(ZERO_W)))
        self.assertFalse(gpu.clip_project_tinted_triangles(SOURCE,DEST,3,CAP,ARGS,*VIEW))
        self.assertTrue(clip(gpu,guard=1))

    def test_complete_spans_and_transactional_rollback(self):
        raw=pack(GRADIENT);size=CAP*28
        points=screen_tinted_triangle_list(GRADIENT,*VIEW,minimum_w=256)
        packed=b"".join(struct.pack("<iiIiiII",*p) for p in points)
        for input_size,input_perm,dst_size,dst_perm,out_perm,ok in (
                (84,"r",size,"w","w",True),(84,"r",size,"rw","rw",True),
                (83,"r",size,"rw","rw",False),(84,"w",size,"rw","rw",False),
                (84,"r",size-1,"rw","rw",False),(84,"r",size,"r","rw",False),
                (84,"r",size,"rw","r",False)):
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
        mem.write(VRAM_BASE+SOURCE,pack(textured(INSIDE)+GRADIENT))
        mem.write(VRAM_BASE+DEST,b"!"*size)
        mem.write(VRAM_BASE+ARGS,b"?"*4)
        self.assertFalse(clip(gpu,6,3))
        self.assertFalse(clip(gpu,6,CAP,out=DEST+size-4))
        for bad in (0,True,-1,1<<31):
            self.assertFalse(clip(gpu,guard=bad))
        mem.write(VRAM_BASE+SOURCE,pack(textured(INSIDE)+OVERFLOW))
        self.assertFalse(clip(gpu,6,CAP,view=(0,0,64,64),guard=17))
        self.assertEqual(mem.read(VRAM_BASE+DEST,size),b"!"*size)
        self.assertEqual(mem.read(VRAM_BASE+ARGS,4),b"????")
        mem.write(VRAM_BASE+SOURCE,pack(textured(BEHIND)))
        self.assertTrue(clip(gpu,cap=3,guard=1))
        self.assertEqual(count(mem),0)
        self.assertEqual(mem.read(VRAM_BASE+DEST,size),b"!"*size)

    def test_threshold_perspective_raster_and_state_isolation(self):
        for guard,rows in ((256,16),(384,5),(512,0)):
            mem=memory();gpu=GpuDevice(mem)
            mem.write(VRAM_BASE+TEX,struct.pack("<8I",*PALETTE))
            self.assertTrue(gpu.set_texture(TEX,8,1))
            gpu.set_viewport(0,0,0,0);gpu.set_scissor(63,63,1,1)
            gpu.set_depth_range(17,19);gpu.clear_stencil(9)
            mem.write(VRAM_BASE+SOURCE,pack(GRADIENT))
            self.assertTrue(clip(gpu,guard=guard))
            self.assertEqual(gpu.viewport,(0,0,0,0))
            self.assertEqual(gpu.scissor,(63,63,1,1))
            self.assertEqual(gpu.depth_range,(17,19))
            self.assertEqual(gpu.stencil,bytearray([9])*4096)
            self.assertEqual(gpu.present(),bytes(16384))
            self.assertEqual(gpu.depth,[MAX]*4096)
            gpu.set_viewport(0,0,64,64);gpu.set_scissor(0,0,64,64)
            gpu.set_depth_range(0,MAX)
            if rows:
                self.assertTrue(gpu.draw_textured_shaded_vertices(DEST,0,count(mem)))
            else:
                self.assertEqual(count(mem),0)
            confirm_gradient(self,gpu,guard,rows)

    def test_wrapped_retry_and_authored_guest(self):
        mem=memory();gpu=GpuDevice(mem)
        mem.write(VRAM_BASE+SOURCE,pack(GRADIENT))
        mem.write(VRAM_BASE+DEST,b"!"*(CAP*28))
        mem.write(VRAM_BASE+ARGS,b"?"*4)
        ring=CommandRing(gpu,COMMANDS,16)
        ring.read_pointer=ring.write_pointer=12
        packet=[CMD_CLIP_PROJECT_GUARDED_TINTED_TRIANGLES,SOURCE,DEST,3,CAP,ARGS,*VIEW,0,CMD_FENCE,107]
        for i,v in enumerate(packet):
            mem.write(COMMANDS+4*((12+i)%16),struct.pack("<I",v))
        ring.write_pointer=(12+len(packet))%16
        self.assertEqual(ring.doorbell(),0)
        self.assertEqual(ring.read_pointer,12)
        self.assertEqual(mem.read(VRAM_BASE+ARGS,4),b"????")
        mem.write(COMMANDS+4*((12+10)%16),struct.pack("<I",256))
        self.assertEqual(ring.doorbell(),2)
        self.assertEqual(gpu.fence,107)
        commands=[CMD_SET_TEXTURE,TEX,8,1,
                  CMD_CLIP_PROJECT_GUARDED_TINTED_TRIANGLES,SOURCE,DEST,3,CAP,ARGS,*VIEW,256,
                  CMD_DRAW_VERTICES_INDIRECT,DEST,INST,ARGS,3,0,
                  CMD_CLIP_PROJECT_GUARDED_TINTED_TRIANGLES,SOURCE,DEST,3,CAP,ARGS,*VIEW,512,
                  CMD_DRAW_VERTICES_INDIRECT,DEST,INST,ARGS,3,0,CMD_FENCE,107,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.memory.write(VRAM_BASE+SOURCE,pack(GRADIENT))
                cpu.memory.write(VRAM_BASE+TEX,struct.pack("<8I",*PALETTE))
                cpu.memory.write(VRAM_BASE+ARGS,struct.pack("<4I",0,1,0,0))
                cpu.memory.write(VRAM_BASE+INST,bytes(8))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,107)
                self.assertEqual(count(cpu.memory),0)
                confirm_gradient(self,cpu.gpu,256,16)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
