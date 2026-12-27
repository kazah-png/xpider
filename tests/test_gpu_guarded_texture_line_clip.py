"""Guarded line pairs carrying perspective UV and four tint channels."""

from fractions import Fraction
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe
from tests.test_gpu_depth_clip import count
from tests.test_gpu_guarded_line_clip import (
    SOURCE, DEST, ARGS, INST, VIEW, MAX, CROSSING, LATERAL, DEPTH, BEHIND,
    oracle as line_oracle, project,
)
from tests.test_gpu_resolve import COMMANDS, memory
from tests.test_gpu_texture_clip import PALETTE, round_half_up
from tests.test_gpu_tinted_clip import channels, rgba8
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_CLIP_PROJECT_GUARDED_TEXTURE_LINES, CMD_CLIP_PROJECT_GUARDED_TINTED_LINES,
    CMD_DRAW_VERTICES_INDIRECT, CMD_SET_PRIMITIVE_TOPOLOGY, CMD_SET_TEXTURE,
    CMD_FENCE, CMD_END, CommandRing, GpuDevice, MAX_VERTICES, TOPOLOGY_LINES,
    VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.gpu_clip import screen_guarded_texture_line_list
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

TEX=0x62000
TOP,BOTTOM=0xb45a3c1e,0xf0f01ed2
GRADIENT=((*CROSSING[0],0,0,TOP),(*CROSSING[1],2304,0,BOTTOM))
OVERFLOW=((-336689342,-1553080526,513915260,1729063510,-3996337,-675086145,TOP),
          (-1793396592,1309523452,1572243980,-1454360414,706273110,1382627073,BOTTOM))


def decorated(v):
    return ((*v[0],-1024,2048,TOP),(*v[1],4096,-123,BOTTOM))


def pack(vertices,tint):
    fmt="<iiiiiiI" if tint else "<iiiiii"
    return b"".join(struct.pack(fmt,*(p if tint else p[:6])) for p in vertices)


def clip(gpu,tint,n=2,cap=2,src=SOURCE,dst=DEST,out=ARGS,view=VIEW,guard=256):
    x,y,w,h=view
    method=gpu.clip_project_guarded_tinted_lines if tint else gpu.clip_project_guarded_texture_lines
    return method(src,dst,n,cap,out,x&MAX,y&MAX,w,h,guard)


def reference(vertices,view,guard,tint):
    a,b=vertices
    points=line_oracle((a[:4],b[:4]),guard)
    xy=project(points,view)
    if not xy:
        return []
    axis=next(i for i in range(4) if a[i]!=b[i])
    ratio=points[1][3]/points[0][3]
    weights=(ratio.denominator,ratio.numerator)
    if max(weights)>MAX:
        return None
    out=[]
    for p,q,w in zip(points,xy,weights):
        t=(p[axis]-a[axis])/(b[axis]-a[axis])
        uv=tuple(round_half_up(a[i]+t*(b[i]-a[i])) for i in (4,5))
        point=(*q,*uv,w)
        if tint:
            point+=(rgba8([u+t*(v-u) for u,v in zip(channels(a[6]),channels(b[6]))]),)
        out.append(point)
    return out


def packed_output(vertices,view,guard,tint):
    fmt="<iiIiiII" if tint else "<iiIiiI"
    return b"".join(struct.pack(fmt,*p) for p in reference(vertices,view,guard,tint))


def confirm_line(test,gpu,guard,tint):
    end={256:8,384:3,512:-1}[guard]
    for y in range(64):
        for x in range(64):
            hit=y==8 and 0<=x<=end
            color=0
            if hit:
                t=Fraction(x,end)
                h=(t/guard)/((1-t)/512+t/guard)
                lower={256:Fraction(1,3),384:Fraction(1,6)}[guard]
                u=round_half_up(h*lower*2304)
                color=PALETTE[min(7,(u+128)//256)]
                if tint:
                    # Quantize the clipped endpoint before raster interpolation.
                    end_channels=[round_half_up(a+lower*(b-a))
                                  for a,b in zip(channels(TOP),channels(BOTTOM))]
                    tint_channels=[round_half_up(a+h*(b-a))
                                   for a,b in zip(channels(TOP),end_channels)]
                    color=sum(((a*b+127)//255)<<(8*i)
                              for i,(a,b) in enumerate(zip(channels(color),tint_channels)))
            test.assertEqual(gpu.pixel(x,y),color,(x,y,guard,tint))
            test.assertEqual(gpu.depth[y*64+x],0x80000000 if hit else MAX)


class GuardedTextureLineTests(unittest.TestCase):
    def test_exact_varying_reference_both_orders_and_overflow(self):
        rng=random.Random(11101)
        cases=[(v,g) for v in (GRADIENT,OVERFLOW,decorated(LATERAL),decorated(DEPTH),
                               decorated(BEHIND)) for g in (1,128,256,384,512)]
        cases.extend((tuple((*[rng.randint(-2048,2048) for _ in range(4)],
                             rng.randint(-2**31,2**31-1),rng.randint(-2**31,2**31-1),
                             rng.getrandbits(32)) for _ in range(2)),
                      rng.choice((1,7,128,256,1024))) for _ in range(2048))
        cases.extend((tuple((*[rng.randint(-2**31,2**31-1) for _ in range(6)],
                             rng.getrandbits(32)) for _ in range(2)),1) for _ in range(256))
        accepted=rejected=0
        for vertices,guard in cases:
            for v in (vertices,vertices[::-1]):
                view=(-123,97,2**28,2**28)
                for tint in (False,True):
                    want=reference(v,view,guard,tint)
                    actual=screen_guarded_texture_line_list(
                        v if tint else tuple(p[:6] for p in v),*view,guard,tint=tint)
                    self.assertEqual(actual,want,(v,guard,tint))
                    accepted+=bool(want);rejected+=want is None
        self.assertGreater(accepted,100)
        self.assertGreater(rejected,10)
        self.assertIsNone(reference(OVERFLOW,VIEW,1,True))

    def test_maximum_aliasing_batches_and_order(self):
        mem=memory();gpu=GpuDevice(mem);n=MAX_VERTICES//4*4
        vertices=decorated(LATERAL)+decorated(DEPTH)
        for tint in (False,True):
            raw=pack(vertices*(n//4),tint)
            expected=(packed_output(vertices[:2],VIEW,256,tint)+
                      packed_output(vertices[2:],VIEW,256,tint))*(n//4)
            self.assertEqual(len(expected),n*(28 if tint else 24))
            for dst,out in ((SOURCE,ARGS),(SOURCE+4,ARGS),(DEST,SOURCE),(SOURCE-4,ARGS)):
                mem.write(VRAM_BASE+SOURCE-4,b"!"*4+raw+b"!"*4)
                self.assertTrue(clip(gpu,tint,n,n,dst=dst,out=out))
                self.assertEqual(count(mem,out),n)
                self.assertEqual(mem.read(VRAM_BASE+dst,len(expected)),expected)

    def test_exact_permissions_and_transactional_late_weight_failure(self):
        for tint in (False,True):
            raw=pack(GRADIENT,tint);size=len(raw)
            expected=packed_output(GRADIENT,VIEW,256,tint)
            for ins,ip,outs,op,cp,ok in (
                    (size,"r",size,"w","w",True),(size,"r",size,"rw","rw",True),
                    (size-1,"r",size,"rw","rw",False),(size,"w",size,"rw","rw",False),
                    (size,"r",size-1,"rw","rw",False),(size,"r",size,"r","rw",False),
                    (size,"r",size,"rw","r",False)):
                mem=Memory();gpu=GpuDevice(mem);dst=VRAM_SIZE-size
                mem.map(VRAM_BASE+SOURCE,ins,ip,raw[:ins])
                mem.map(VRAM_BASE+dst,outs,op,b"!"*outs)
                mem.map(VRAM_BASE+ARGS,4,cp,b"????")
                self.assertEqual(clip(gpu,tint,dst=dst),ok)
                if "r" in op:
                    self.assertEqual(mem.read(VRAM_BASE+dst,outs),expected if ok else b"!"*outs)
                if "r" in cp:
                    self.assertEqual(mem.read(VRAM_BASE+ARGS,4),struct.pack("<I",2) if ok else b"????")
            mem=memory();gpu=GpuDevice(mem)
            mem.write(VRAM_BASE+SOURCE,pack(GRADIENT+OVERFLOW,tint))
            mem.write(VRAM_BASE+DEST,b"!"*(size*2));mem.write(VRAM_BASE+ARGS,b"????")
            self.assertFalse(clip(gpu,tint,4,4,guard=1))
            self.assertFalse(clip(gpu,tint,4,4,out=DEST+size*2-4))
            self.assertEqual(mem.read(VRAM_BASE+DEST,size*2),b"!"*(size*2))
            self.assertEqual(mem.read(VRAM_BASE+ARGS,4),b"????")
            mem.write(VRAM_BASE+SOURCE,pack(GRADIENT+decorated(LATERAL),tint))
            self.assertFalse(clip(gpu,tint,4,2))
            self.assertEqual(mem.read(VRAM_BASE+DEST,size*2),b"!"*(size*2))
            self.assertEqual(mem.read(VRAM_BASE+ARGS,4),b"????")
            # A nonrepresentable ratio need not be encoded if XY collapses.
            mem.write(VRAM_BASE+SOURCE,pack(OVERFLOW,tint))
            self.assertTrue(clip(gpu,tint,2,2,guard=1,view=(0,0,1,1)))
            self.assertEqual(count(mem),0)
            self.assertEqual(mem.read(VRAM_BASE+DEST,size*2),b"!"*(size*2))

    def test_empty_compaction_and_rejected_arguments(self):
        for tint in (False,True):
            mem=memory();gpu=GpuDevice(mem)
            vs=decorated(BEHIND)+GRADIENT+decorated(BEHIND)
            mem.write(VRAM_BASE+SOURCE,pack(vs,tint))
            size=len(pack(vs,tint));mem.write(VRAM_BASE+DEST,b"!"*size)
            self.assertTrue(clip(gpu,tint,6,6))
            self.assertEqual(count(mem),2)
            expected=packed_output(GRADIENT,VIEW,256,tint)
            self.assertEqual(mem.read(VRAM_BASE+DEST,size),expected+b"!"*(size-len(expected)))
            self.assertTrue(clip(gpu,tint,6,2,guard=512));self.assertEqual(count(mem),0)
            for kwargs in ({"n":3},{"cap":3},{"guard":0},{"guard":True},{"guard":1<<31},
                           {"src":SOURCE+1},{"dst":DEST+1},{"out":DEST},{"view":(0,0,0,1)}):
                self.assertFalse(clip(gpu,tint,**kwargs))
            self.assertEqual(mem.read(VRAM_BASE+DEST,size),expected+b"!"*(size-len(expected)))

    def test_perspective_line_depth_and_color(self):
        for tint in (False,True):
            for guard in (256,384,512):
                mem=memory();gpu=GpuDevice(mem)
                mem.write(VRAM_BASE+SOURCE,pack(GRADIENT,tint))
                mem.write(VRAM_BASE+ARGS,struct.pack("<4I",0,1,0,0))
                mem.write(VRAM_BASE+INST,bytes(8))
                mem.write(VRAM_BASE+TEX,struct.pack("<8I",*PALETTE))
                self.assertTrue(gpu.set_texture(TEX,8,1))
                self.assertTrue(gpu.set_primitive_topology(TOPOLOGY_LINES,0))
                self.assertTrue(clip(gpu,tint,guard=guard))
                self.assertTrue(gpu.draw_vertices_indirect(DEST,INST,ARGS,3 if tint else 2,0))
                confirm_line(self,gpu,guard,tint)

    def test_wrapped_retry_and_authored_guests(self):
        for tint,command in ((False,CMD_CLIP_PROJECT_GUARDED_TEXTURE_LINES),
                             (True,CMD_CLIP_PROJECT_GUARDED_TINTED_LINES)):
            mem=memory();gpu=GpuDevice(mem)
            mem.write(VRAM_BASE+SOURCE,pack(GRADIENT,tint));mem.write(VRAM_BASE+ARGS,b"????")
            ring=CommandRing(gpu,COMMANDS,16);ring.read_pointer=ring.write_pointer=12
            packet=[command,SOURCE,DEST,2,2,ARGS,*VIEW,0,CMD_FENCE,command]
            for i,v in enumerate(packet):
                mem.write(COMMANDS+4*((12+i)%16),struct.pack("<I",v))
            ring.write_pointer=(12+len(packet))%16
            self.assertEqual(ring.doorbell(),0);self.assertEqual(ring.read_pointer,12)
            self.assertEqual(mem.read(VRAM_BASE+ARGS,4),b"????")
            mem.write(COMMANDS+4*((12+10)%16),struct.pack("<I",256))
            self.assertEqual(ring.doorbell(),2);self.assertEqual(gpu.fence,command)
            mode=3 if tint else 2
            commands=[CMD_SET_PRIMITIVE_TOPOLOGY,TOPOLOGY_LINES,0,CMD_SET_TEXTURE,TEX,8,1,
                      command,SOURCE,DEST,2,2,ARGS,*VIEW,256,
                      CMD_DRAW_VERTICES_INDIRECT,DEST,INST,ARGS,mode,0,
                      command,SOURCE,DEST,2,2,ARGS,*VIEW,512,
                      CMD_DRAW_VERTICES_INDIRECT,DEST,INST,ARGS,mode,0,CMD_FENCE,command,CMD_END]
            image=parse_pe(make_gpu_pe(commands))
            for backend in backends():
                cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
                try:
                    cpu.memory.write(VRAM_BASE+SOURCE,pack(GRADIENT,tint))
                    cpu.memory.write(VRAM_BASE+ARGS,struct.pack("<4I",0,1,0,0))
                    cpu.memory.write(VRAM_BASE+INST,bytes(8))
                    cpu.memory.write(VRAM_BASE+TEX,struct.pack("<8I",*PALETTE))
                    cpu.run(100)
                    self.assertEqual(cpu.regs["rax"],1)
                    self.assertEqual(cpu.gpu.fence,command)
                    self.assertEqual(count(cpu.memory),0)
                    confirm_line(self,cpu.gpu,256,tint)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
