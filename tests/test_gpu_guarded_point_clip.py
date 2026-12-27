"""Homogeneous points are filtered individually, never clipped as edges."""
from fractions import Fraction
import math
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe
from tests.test_gpu_depth_clip import count
from tests.test_gpu_guarded_clip import SOURCE, DEST, ARGS, INST, VIEW, MAX, COLOR
from tests.test_gpu_resolve import COMMANDS, memory
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_CLIP_PROJECT_GUARDED_POINTS, CMD_CLIP_PROJECT_GUARDED_TEXTURE_POINTS,
    CMD_CLIP_PROJECT_GUARDED_TINTED_POINTS, CMD_DRAW_VERTICES_INDIRECT,
    CMD_SET_PRIMITIVE_TOPOLOGY, CMD_SET_TEXTURE, CMD_FENCE, CMD_END,
    CommandRing, GpuDevice, MAX_VERTICES, TOPOLOGY_POINTS, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.gpu_clip import screen_guarded_point
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

TEX = 0x62000
COMMANDS_BY_MODE = (CMD_CLIP_PROJECT_GUARDED_POINTS, CMD_CLIP_PROJECT_GUARDED_TEXTURE_POINTS,
                    CMD_CLIP_PROJECT_GUARDED_TINTED_POINTS)
IN_LAYOUTS = ("<iiii","<iiiiii","<iiiiiiI")
OUT_LAYOUTS = ("<iiII","<iiIiiI","<iiIiiII")
# Includes two distinct points occupying one pixel, near/far endpoints,
# and deliberately invalid points on every plane.
POINTS = ((0,0,256,512,0,0,0xff808080),
          (0,0,128,512,256,0,0xff4080ff),
          (-128,128,0,256,0,0,0xffffffff),
          (128,-128,256,256,256,0,0xffffffff),
          (0,0,0,0,0,0,0),
          (-257,0,0,256,0,0,0),(257,0,0,256,0,0,0),
          (0,-257,0,256,0,0,0),(0,257,0,256,0,0,0),
          (0,0,-1,256,0,0,0),(0,0,257,256,0,0,0))
PALETTE = (0xff204080,0xff80c0e0)


def reference(point, view, guard, mode):
    x,y,z,w=point[:4]
    # An independent rational NDC oracle; avoid division on invalid W.
    if w < guard:
        return None
    a,b,c=(Fraction(v,w) for v in (x,y,z))
    if abs(a)>1 or abs(b)>1 or not 0<=c<=1:
        return None
    vx,vy,width,height=view
    out=(math.floor(vx+(a+1)*width/2+Fraction(1,2)),
         math.floor(vy+(1-b)*height/2+Fraction(1,2)),
         math.floor(c*MAX+Fraction(1,2)))
    if mode==0:return (*out,COLOR)
    return (*out,*point[4:6],w,*point[6:7]) if mode==2 else (*out,*point[4:6],w)


def pack(points,mode):
    n=(4,6,7)[mode]
    return b"".join(struct.pack(IN_LAYOUTS[mode],*p[:n]) for p in points)


def expected(points,mode,view=VIEW,guard=256):
    records=(reference(p,view,guard,mode) for p in points)
    return b"".join(struct.pack(OUT_LAYOUTS[mode],*p) for p in records if p is not None)


def clip(gpu,mode,n=1,cap=1,src=SOURCE,dst=DEST,out=ARGS,view=VIEW,guard=256,color=COLOR):
    method=(gpu.clip_project_guarded_points,gpu.clip_project_guarded_texture_points,
            gpu.clip_project_guarded_tinted_points)[mode]
    x,y,width,height=view
    args=(src,dst,n,cap,out,x&MAX,y&MAX,width,height,guard)
    return method(*args,color) if mode==0 else method(*args)


def confirm(test,gpu,mode,guard):
    # The second center point is nearer; the other two have exact near/far
    # depths. The default strict LESS rejects the far-depth equality.
    pixels={}
    for i,p in enumerate(POINTS[:4]):
        record=reference(p,VIEW,guard,mode)
        if record is None:continue
        x,y,z=record[:3]
        color=COLOR if mode==0 else PALETTE[p[4]//256]
        if mode==2:
            color=sum((((color>>shift&255)*(p[6]>>shift&255)+127)//255)<<shift
                      for shift in range(0,32,8))
        if z < pixels.get((x,y),(0,MAX))[1]:pixels[x,y]=(color,z)
    for y in range(64):
        for x in range(64):
            color,z=pixels.get((x,y),(0,MAX))
            test.assertEqual(gpu.pixel(x,y),color,(x,y,mode,guard))
            test.assertEqual(gpu.depth[y*64+x],z,(x,y,mode,guard))


class GuardedPointClipTests(unittest.TestCase):
    def test_exact_projection_all_modes_and_signed_boundaries(self):
        rng=random.Random(112114)
        cases=list(POINTS)
        hi=(1<<31)-1;lo=-(1<<31)
        cases.extend((x,y,z,w,lo,hi,MAX) for w in (1,256,hi)
                     for x in (-w-1,-w,0,w) for y in (-w,0,w) for z in (-1,0,w))
        for _ in range(4096):
            w=rng.randint(1,hi)
            xyz=tuple(rng.randint(-w,w) for _ in range(2))+(rng.randint(0,w),)
            if rng.randrange(2):xyz=tuple(rng.randint(lo,hi) for _ in range(3));w=rng.randint(lo,hi)
            cases.append((*xyz,w,rng.randint(lo,hi),rng.randint(lo,hi),rng.getrandbits(32)))
        for p in cases:
            guard=rng.choice((1,256,512,hi))
            view=(rng.randint(-64,64),rng.randint(-64,64),rng.randint(1,64),rng.randint(1,64))
            for mode in range(3):
                ref=reference(p,view,guard,mode)
                want=[] if ref is None else [ref[:3] if mode==0 else ref]
                self.assertEqual(screen_guarded_point(p,*view,guard,texture=mode>0,tint=mode==2),want)

    def test_maximum_aliasing_batches_keep_duplicate_point_order(self):
        vs=POINTS[:4]*(MAX_VERTICES//4)
        for mode in range(3):
            raw=pack(vs,mode);want=expected(vs,mode)
            self.assertEqual(len(want),len(raw))
            for dst,out in ((SOURCE,ARGS),(SOURCE+4,ARGS),(DEST,SOURCE),(SOURCE-4,ARGS)):
                mem=memory();gpu=GpuDevice(mem)
                mem.write(VRAM_BASE+SOURCE-4,b"!"*4+raw+b"!"*4)
                self.assertTrue(clip(gpu,mode,len(vs),len(vs),dst=dst,out=out))
                self.assertEqual(count(mem,out),len(vs))
                self.assertEqual(mem.read(VRAM_BASE+dst,len(want)),want)

    def test_checked_spans_and_transactional_late_capacity_failure(self):
        for mode in range(3):
            raw=pack(POINTS[:1],mode);size=len(raw);want=expected(POINTS[:1],mode)
            for ins,ip,outs,op,cp,ok in (
                (size,"r",size,"w","w",True),(size,"r",size,"rw","rw",True),
                (size-1,"r",size,"rw","rw",False),(size,"w",size,"rw","rw",False),
                (size,"r",size-1,"rw","rw",False),(size,"r",size,"r","rw",False),
                (size,"r",size,"rw","r",False)):
                mem=Memory();gpu=GpuDevice(mem);dst=VRAM_SIZE-size
                mem.map(VRAM_BASE+SOURCE,ins,ip,raw[:ins])
                mem.map(VRAM_BASE+dst,outs,op,b"!"*outs)
                mem.map(VRAM_BASE+ARGS,4,cp,b"????")
                self.assertEqual(clip(gpu,mode,dst=dst),ok)
                if "r" in op:self.assertEqual(mem.read(VRAM_BASE+dst,outs),want if ok else b"!"*outs)
                if "r" in cp:self.assertEqual(mem.read(VRAM_BASE+ARGS,4),struct.pack("<I",1) if ok else b"????")
            mem=memory();gpu=GpuDevice(mem)
            mem.write(VRAM_BASE+SOURCE,pack((POINTS[0],POINTS[4],POINTS[1]),mode))
            mem.write(VRAM_BASE+DEST,b"!"*(size*3));mem.write(VRAM_BASE+ARGS,b"????")
            self.assertFalse(clip(gpu,mode,3,1))
            self.assertFalse(clip(gpu,mode,3,3,out=DEST+size*3-4))
            self.assertEqual(mem.read(VRAM_BASE+DEST,size*3),b"!"*(size*3))
            self.assertEqual(mem.read(VRAM_BASE+ARGS,4),b"????")

    def test_compaction_boundary_and_state_independence(self):
        for mode in range(3):
            mem=memory();gpu=GpuDevice(mem)
            gpu.set_viewport(0,0,0,0);gpu.set_scissor(63,63,1,1)
            gpu.set_color_mask(0);gpu.clear_stencil(9)
            # Guard equality and all six inclusive clip boundaries.
            points=POINTS[4:]+POINTS[:4]+((-256,256,0,256,-123,321,MAX),(256,-256,256,256,11,-22,MAX))
            raw=pack(points,mode);mem.write(VRAM_BASE+SOURCE,raw)
            mem.write(VRAM_BASE+DEST,b"!"*len(raw))
            self.assertTrue(clip(gpu,mode,len(points),len(points)))
            want=expected(points,mode)
            self.assertEqual(count(mem),6)
            self.assertEqual(mem.read(VRAM_BASE+DEST,len(raw)),want+b"!"*(len(raw)-len(want)))
            self.assertTrue(clip(gpu,mode,len(points),1,guard=513))
            self.assertEqual(count(mem),0)
            for kwargs in ({"n":0},{"cap":0},{"n":MAX_VERTICES+1},{"guard":0},{"guard":True},
                           {"guard":1<<31},{"src":SOURCE+1},{"dst":DEST+1},{"out":DEST},
                           {"view":(0,0,0,1)},{"view":(0x7fffffff,0,1,1)}):
                self.assertFalse(clip(gpu,mode,**kwargs))
            self.assertEqual(mem.read(VRAM_BASE+DEST,len(raw)),want+b"!"*(len(raw)-len(want)))
            self.assertEqual(count(mem),0)
            self.assertEqual(gpu.viewport,(0,0,0,0));self.assertEqual(gpu.scissor,(63,63,1,1))
            self.assertEqual(gpu.stencil,bytearray([9])*4096)
            self.assertEqual(gpu.present(),bytes(16384));self.assertEqual(gpu.depth,[MAX]*4096)

    def test_full_depth_and_color_planes_at_three_thresholds(self):
        for mode in range(3):
            for guard in (256,512,513):
                mem=memory();gpu=GpuDevice(mem)
                mem.write(VRAM_BASE+SOURCE,pack(POINTS,mode))
                mem.write(VRAM_BASE+ARGS,struct.pack("<4I",0,1,0,0))
                mem.write(VRAM_BASE+INST,bytes(8))
                mem.write(VRAM_BASE+TEX,struct.pack("<2I",*PALETTE))
                self.assertTrue(gpu.set_texture(TEX,2,1))
                self.assertTrue(gpu.set_primitive_topology(TOPOLOGY_POINTS,0))
                self.assertTrue(clip(gpu,mode,len(POINTS),len(POINTS),guard=guard))
                self.assertTrue(gpu.draw_vertices_indirect(DEST,INST,ARGS,mode+1,0))
                confirm(self,gpu,mode,guard)

    def test_wrapped_retry_and_authored_guest_all_modes(self):
        for mode,cmd in enumerate(COMMANDS_BY_MODE):
            mem=memory();gpu=GpuDevice(mem)
            raw=pack(POINTS,mode);mem.write(VRAM_BASE+SOURCE,raw)
            mem.write(VRAM_BASE+ARGS,b"????")
            ring=CommandRing(gpu,COMMANDS,16);ring.read_pointer=ring.write_pointer=12
            packet=[cmd,SOURCE,DEST,len(POINTS),len(POINTS),ARGS,*VIEW,0]
            if mode==0:packet.append(COLOR)
            packet.extend((CMD_FENCE,cmd))
            for i,v in enumerate(packet):
                mem.write(COMMANDS+4*((12+i)%16),struct.pack("<I",v))
            ring.write_pointer=(12+len(packet))%16
            self.assertEqual(ring.doorbell(),0);self.assertEqual(ring.read_pointer,12)
            self.assertEqual(mem.read(VRAM_BASE+ARGS,4),b"????")
            mem.write(COMMANDS+4*((12+10)%16),struct.pack("<I",256))
            self.assertEqual(ring.doorbell(),2);self.assertEqual(gpu.fence,cmd)
            commands=[CMD_SET_PRIMITIVE_TOPOLOGY,TOPOLOGY_POINTS,0,CMD_SET_TEXTURE,TEX,2,1]
            for guard in (256,513):
                commands.extend((cmd,SOURCE,DEST,len(POINTS),len(POINTS),ARGS,*VIEW,guard))
                if mode==0:commands.append(COLOR)
                commands.extend((CMD_DRAW_VERTICES_INDIRECT,DEST,INST,ARGS,mode+1,0))
            commands.extend((CMD_FENCE,cmd,CMD_END))
            image=parse_pe(make_gpu_pe(commands))
            for backend in backends():
                cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
                try:
                    cpu.memory.write(VRAM_BASE+SOURCE,raw)
                    cpu.memory.write(VRAM_BASE+ARGS,struct.pack("<4I",0,1,0,0))
                    cpu.memory.write(VRAM_BASE+INST,bytes(8))
                    cpu.memory.write(VRAM_BASE+TEX,struct.pack("<2I",*PALETTE))
                    cpu.run(100)
                    self.assertEqual(cpu.regs["rax"],1)
                    self.assertEqual(cpu.gpu.fence,cmd);self.assertEqual(count(cpu.memory),0)
                    confirm(self,cpu.gpu,mode,256)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
