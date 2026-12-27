"""Perspective UV and RGBA clipping through the shared textured fragment path."""
from fractions import Fraction
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe
from tests.test_gpu_clip import area, hull
from tests.test_gpu_depth_clip import oracle, INSIDE, OUTSIDE, FAR, QUAD, count
from tests.test_gpu_resolve import COMMANDS, memory
from tests.test_gpu_texture_clip import (RECT, OVERFLOW, PALETTE, textured, interpolate,
                                         round_half_up)
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_CLIP_PROJECT_TINTED_TRIANGLES, CMD_DRAW_VERTICES_INDIRECT, CMD_SET_TEXTURE,
    CMD_FENCE, CMD_END, CommandRing, DEPTH_MAX, GpuDevice, MAX_VERTICES, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.gpu_clip import (
    clip_triangle_uv_rgba, screen_tinted_triangle_list, screen_texture_triangle_list,
)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

SOURCE,DEST,ARGS,INST,TEX = 0x20000,0x40000,0x60000,0x61000,0x62000
VIEW = (0,0,16,16)
MAX = DEPTH_MAX
CAP = 21
LEFT,RIGHT = 0xb95a2300,0xff5aaf8c
TINT_RECT = tuple((*p,LEFT if p[0]<0 else RIGHT) for p in RECT)


def colorize(vertices, colors=(0x00010203,0xffeeddcc,0x81726354)):
    return tuple((*p,c) for p,c in zip(vertices,colors))


def pack(vertices):
    return b"".join(struct.pack("<iiiIiiI",*p) for p in vertices)


def clip(gpu,n=3,cap=CAP,src=SOURCE,dst=DEST,out=ARGS,view=VIEW):
    x,y,w,h = view
    return gpu.clip_project_tinted_triangles(src,dst,n,cap,out,x&MAX,y&MAX,w,h)


def channels(c):
    return tuple(c>>shift&255 for shift in (0,8,16,24))


def tint_at(x,y,t,vertices):
    values = [channels(p[6]) for p in vertices]
    # The independent divided-space 1/W calculation is reused for each
    # pair of channels, not the production homogeneous interpolation.
    rg = [(*p[:4],*c[:2]) for p,c in zip(vertices,values)]
    ba = [(*p[:4],*c[2:]) for p,c in zip(vertices,values)]
    return (*interpolate(x,y,t,rg)[:2],*interpolate(x,y,t,ba)[:2])


def rgba8(values):
    return sum(round_half_up(c) << (8*i) for i,c in enumerate(values))


def confirm_rectangle(test,gpu):
    for y in range(64):
        for x in range(64):
            inside = x<16 and y<16
            t = Fraction(2*x+17,64)
            # Original screen parameter t and W-left/W-right=1/2.
            perspective = t/(2-t)
            u = round_half_up(2240*perspective)
            tint = tuple(round_half_up(a+(b-a)*perspective)
                         for a,b in zip(channels(LEFT),channels(RIGHT)))
            texel = channels(PALETTE[min(7,(u+128)//256)]) if inside else (0,0,0,0)
            value = sum(((a*b+127)//255) << (8*i)
                        for i,(a,b) in enumerate(zip(texel,tint)))
            test.assertEqual(gpu.pixel(x,y),value,(x,y,u,tint))
            test.assertEqual(gpu.depth[y*64+x],0x80000000 if inside else MAX)


class TintedClipTests(unittest.TestCase):
    def test_exact_varyings_against_independent_perspective_barycentrics(self):
        rng = random.Random(10401)
        cases = [colorize(textured(v)) for v in (INSIDE,OUTSIDE,FAR,QUAD[:3],QUAD[3:])]
        cases += [TINT_RECT[:3],TINT_RECT[3:],colorize(OVERFLOW)]
        cases.extend(tuple((*[rng.randint(-2048,2048) for _ in range(3)],
                            rng.choice((1,7,128,256,1024,MAX)),rng.randint(-2**31,2**31-1),
                            rng.randint(-2**31,2**31-1),rng.getrandbits(32))
                           for _ in range(3)) for _ in range(2048))
        for vertices in cases:
            candidates,t = oracle([p[:4] for p in vertices])
            winding = area([p[:2] for p in t])
            actual = [(x/w,y/w,z/w,u,v,tuple(rgba),w)
                      for x,y,z,u,v,*rgba,w in clip_triangle_uv_rgba(vertices)]
            if winding:
                self.assertEqual(hull([p[:2] for p in actual]),hull(list(candidates)),vertices)
                self.assertLessEqual(len(actual),9)
                for x,y,z,u,v,rgba,w in actual:
                    self.assertEqual((u,v,w),interpolate(x,y,t,vertices))
                    self.assertEqual(rgba,tint_at(x,y,t,vertices))
                    self.assertTrue(all(0<=c<=255 for c in rgba))
            else:
                self.assertEqual(screen_tinted_triangle_list(vertices,*VIEW),[])

    def test_quantized_colors_and_unchanged_uv_weight_geometry(self):
        rng = random.Random(10402)
        cases = [TINT_RECT[:3],TINT_RECT[3:],colorize(textured(QUAD[:3])),
                 colorize(textured(QUAD[3:])),colorize(OVERFLOW),
                 ((-4,2,1,2,-1,-3,0x03030303),(0,4,2,4,1,3,0x06060606),
                  (0,-4,2,4,3,-7,0x09090909))]
        cases.extend(tuple((*[rng.randint(-256,256) for _ in range(3)],
                            rng.choice((7,13,64,127,256,1024,MAX)),
                            rng.randint(-65536,65536),rng.randint(-65536,65536),rng.getrandbits(32))
                           for _ in range(3)) for _ in range(384))
        checked=0
        for vertices in cases:
            for v in (vertices,vertices[::-1]):
                view=(-123,97,2**28,2**28)
                actual=screen_tinted_triangle_list(v,*view)
                plain=screen_texture_triangle_list([p[:6] for p in v],*view)
                if plain is None:
                    self.assertIsNone(actual)
                    continue
                self.assertEqual([p[:6] for p in actual],plain)
                candidates,t=oracle([p[:4] for p in v])
                expected={}
                x,y,w,h=view
                for (px,py),z in candidates.items():
                    u,uv,_=interpolate(px,py,t,v)
                    key=(round_half_up(x+(1+px)*w/2),round_half_up(y+(1-py)*h/2),
                         round_half_up(z*MAX),round_half_up(u),round_half_up(uv))
                    expected.setdefault(key,set()).add(rgba8(tint_at(px,py,t,v)))
                for p in actual:
                    self.assertIn(p[6],expected[p[:5]])
                    checked+=1
        self.assertGreater(checked,700)
        # At x=-W between projected x=-2 and 0, the homogeneous edge
        # parameter is 1/3 (W=2 vs W=4), not the screen fraction 1/2.
        tie=screen_tinted_triangle_list(cases[5],*VIEW)
        self.assertTrue(any(p[:2]==(0,0) and p[6]==0x04040404 for p in tie))

    def test_maximum_batch_and_input_aliases(self):
        mem=memory();gpu=GpuDevice(mem)
        n=MAX_VERTICES//3*3
        v=colorize(textured(INSIDE))
        raw=pack(v*(n//3))
        want=b"".join(struct.pack("<iiIiiII",x,y,z,p[4],p[5],1,p[6])
                      for (x,y,z),p in zip(((0,0,0),(16,0,MAX),(0,16,0x80000000)),v))*(n//3)
        for dst,out in ((SOURCE,ARGS),(SOURCE+4,ARGS),(DEST,SOURCE),(SOURCE-4,ARGS)):
            mem.write(VRAM_BASE+SOURCE-4,b"!"*4+raw+b"!"*4)
            self.assertTrue(clip(gpu,n,n,dst=dst,out=out))
            self.assertEqual(count(mem,out),n)
            self.assertEqual(mem.read(VRAM_BASE+dst,len(want)),want)

    def test_exact_spans_and_rollback(self):
        v=TINT_RECT[:3];raw=pack(v);size=CAP*28
        points=screen_tinted_triangle_list(v,*VIEW)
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
        raw=pack(colorize(textured(INSIDE))+TINT_RECT[:3])
        mem.write(VRAM_BASE+SOURCE,raw)
        mem.write(VRAM_BASE+DEST,b"!"*size)
        mem.write(VRAM_BASE+ARGS,b"?"*4)
        self.assertFalse(clip(gpu,6,3))
        self.assertFalse(clip(gpu,6,CAP,out=DEST+size-4))
        mem.write(VRAM_BASE+SOURCE+len(raw)-16,bytes(4))
        self.assertFalse(clip(gpu,6,CAP))
        mem.write(VRAM_BASE+SOURCE,pack(colorize(textured(INSIDE))+colorize(OVERFLOW)))
        self.assertFalse(clip(gpu,6,CAP,view=(0,0,64,64)))
        self.assertEqual(mem.read(VRAM_BASE+DEST,size),b"!"*size)
        self.assertEqual(mem.read(VRAM_BASE+ARGS,4),b"????")
        for outside in (OUTSIDE,FAR):
            mem.write(VRAM_BASE+SOURCE,pack(colorize(textured(outside))))
            self.assertTrue(clip(gpu,cap=3))
            self.assertEqual(count(mem),0)
            self.assertEqual(mem.read(VRAM_BASE+DEST,size),b"!"*size)

    def test_full_tinted_rectangle_and_state_isolation(self):
        mem=memory();gpu=GpuDevice(mem)
        mem.write(VRAM_BASE+TEX,struct.pack("<8I",*PALETTE))
        self.assertTrue(gpu.set_texture(TEX,8,1))
        gpu.set_viewport(0,0,0,0)
        gpu.set_scissor(63,63,1,1)
        gpu.set_depth_range(17,19)
        gpu.clear_stencil(9)
        mem.write(VRAM_BASE+SOURCE,pack(TINT_RECT))
        self.assertTrue(clip(gpu,6,42))
        self.assertEqual(gpu.viewport,(0,0,0,0))
        self.assertEqual(gpu.scissor,(63,63,1,1))
        self.assertEqual(gpu.depth_range,(17,19))
        self.assertEqual(gpu.stencil,bytearray([9])*4096)
        self.assertEqual(gpu.present(),bytes(16384))
        gpu.set_viewport(0,0,64,64)
        gpu.set_scissor(0,0,64,64)
        gpu.set_depth_range(0,MAX)
        self.assertTrue(gpu.draw_textured_shaded_vertices(DEST,0,count(mem)))
        confirm_rectangle(self,gpu)

    def test_wrapped_retry_and_authored_guest(self):
        mem=memory();gpu=GpuDevice(mem);raw=pack(TINT_RECT)
        mem.write(VRAM_BASE+SOURCE,raw[:-16]+bytes(4)+raw[-12:])
        mem.write(VRAM_BASE+DEST,b"!"*(42*28))
        mem.write(VRAM_BASE+ARGS,b"?"*4)
        ring=CommandRing(gpu,COMMANDS,16)
        ring.read_pointer=ring.write_pointer=12
        packet=[CMD_CLIP_PROJECT_TINTED_TRIANGLES,SOURCE,DEST,6,42,ARGS,*VIEW,CMD_FENCE,104]
        for i,v in enumerate(packet):
            mem.write(COMMANDS+4*((12+i)%16),struct.pack("<I",v))
        ring.write_pointer=(12+len(packet))%16
        self.assertEqual(ring.doorbell(),0)
        self.assertEqual(ring.read_pointer,12)
        self.assertEqual(mem.read(VRAM_BASE+ARGS,4),b"????")
        mem.write(VRAM_BASE+SOURCE,raw)
        self.assertEqual(ring.doorbell(),2)
        self.assertEqual(gpu.fence,104)
        commands=[CMD_SET_TEXTURE,TEX,8,1,
                  CMD_CLIP_PROJECT_TINTED_TRIANGLES,SOURCE,DEST,6,42,ARGS,*VIEW,
                  CMD_DRAW_VERTICES_INDIRECT,DEST,INST,ARGS,3,0,
                  CMD_CLIP_PROJECT_TINTED_TRIANGLES,SOURCE+168,DEST,3,21,ARGS,*VIEW,
                  CMD_DRAW_VERTICES_INDIRECT,DEST,INST,ARGS,3,0,CMD_FENCE,104,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.memory.write(VRAM_BASE+SOURCE,pack(TINT_RECT+colorize(textured(OUTSIDE))))
                cpu.memory.write(VRAM_BASE+TEX,struct.pack("<8I",*PALETTE))
                cpu.memory.write(VRAM_BASE+ARGS,struct.pack("<4I",0,1,0,0))
                cpu.memory.write(VRAM_BASE+INST,bytes(8))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,104)
                self.assertEqual(count(cpu.memory),0)
                confirm_rectangle(self,cpu.gpu)
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
