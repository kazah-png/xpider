"""Positive-W textured clipping and exact representability of relative W."""
from fractions import Fraction
import math
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe
from tests.test_gpu_clip import area, cross, hull
from tests.test_gpu_depth_clip import oracle, INSIDE, OUTSIDE, FAR, QUAD, count
from tests.test_gpu_resolve import COMMANDS, memory
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_CLIP_PROJECT_TEXTURE_TRIANGLES, CMD_DRAW_VERTICES_INDIRECT, CMD_SET_TEXTURE,
    CMD_FENCE, CMD_END, CommandRing, DEPTH_MAX, GpuDevice, MAX_VERTICES, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.gpu_clip import clip_triangle_uv, screen_texture_triangle_list, screen_depth_triangle_list
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

SOURCE, DEST, ARGS, INST, TEX = 0x20000, 0x40000, 0x60000, 0x61000, 0x62000
VIEW = (0, 0, 16, 16)
MAX = DEPTH_MAX
CAP = 21

# Equal W on each vertical edge, but the left and right weights differ.
# Divided span x=-8..24. Generated edge UVs are exactly 320 and 1344.
RECT = ((-512,256,128,256,0,0), (1024,512,256,512,2240,0), (-512,-256,128,256,0,0),
        (1024,512,256,512,2240,0), (1024,-512,256,512,2240,0), (-512,-256,128,256,0,0))
OVERFLOW = ((42535835,1398753908,910437994,3894473346,0,0),
            (1694631043,122702495,-874072434,2068329526,0,0),
            (1429354161,-1584139151,55043028,3949378154,0,0))
PALETTE = tuple(0xff000000 | i*0x172b0d for i in range(8))


def textured(vertices):
    return tuple((*p, u, v) for p,(u,v) in zip(vertices,((-1024,2048),(4096,-123),(-1,777))))


def pack(vertices):
    return b"".join(struct.pack("<iiiIii", *p) for p in vertices)


def clip(gpu,n=3,cap=CAP,src=SOURCE,dst=DEST,out=ARGS,view=VIEW):
    x,y,w,h = view
    return gpu.clip_project_texture_triangles(src,dst,n,cap,out,x&MAX,y&MAX,w,h)


def interpolate(x,y,t,vertices):
    """Independent projected barycentric interpolation of inverse W and UV/W."""
    a,b,c = t
    det = cross(a,b,c)
    u = ((x-a[0])*(c[1]-a[1])-(y-a[1])*(c[0]-a[0]))/det
    v = ((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))/det
    weights = [(1-u-v)/vertices[0][3],u/vertices[1][3],v/vertices[2][3]]
    denominator = sum(weights)
    return (sum(w*p[4] for w,p in zip(weights,vertices))/denominator,
            sum(w*p[5] for w,p in zip(weights,vertices))/denominator,
            1/denominator)


def round_half_up(v):
    return math.floor(v+Fraction(1,2))


def projected_candidates(vertices,view):
    candidates,t = oracle([p[:4] for p in vertices])
    x,y,w,h = view
    ledger = {}
    for (px,py),z in candidates.items():
        key = (round_half_up(x+(1+px)*w/2),round_half_up(y+(1-py)*h/2),
               round_half_up(z*MAX))
        u,v,weight = interpolate(px,py,t,vertices)
        ledger.setdefault(key,set()).add((round_half_up(u),round_half_up(v),weight))
    return ledger


def ratio_integers(weights):
    # Independent reference: divide by the first weight and clear the
    # pairwise ratio denominators with their product, then reduce.
    ratios = [w/weights[0] for w in weights]
    scale = math.prod(v.denominator for v in ratios)
    ns = [int(v*scale) for v in ratios]
    divisor = math.gcd(math.gcd(ns[0],ns[1]),ns[2])
    return tuple(n//divisor for n in ns)


def projected_reference(vertices,view):
    ledger = projected_candidates(vertices,view)
    geometry = screen_depth_triangle_list([p[:4] for p in vertices],*view)
    points = []
    for p in geometry:
        # Distinct exact vertices quantizing to the same full position
        # and depth are ambiguous to this independent unordered ledger.
        if len(ledger[p]) != 1:
            return False,None
        points.append((*p,*next(iter(ledger[p]))))
    result = []
    for at in range(0,len(points),3):
        triangle = points[at:at+3]
        weights = ratio_integers([p[-1] for p in triangle])
        if max(weights)>MAX:
            return True,None
        result.extend((*p[:-1],w) for p,w in zip(triangle,weights))
    return True,result


def confirm_rectangle(test,gpu):
    for y in range(64):
        for x in range(64):
            inside = x<16 and y<16
            # At screen center x+1/2, parameter along original
            # [-8,24] edge is t; perspective correction uses 256/512.
            t = Fraction(2*x+17,64)
            u = round_half_up(2240*t/(2-t))
            value = PALETTE[min(7,(u+128)//256)] if inside else 0
            test.assertEqual(gpu.pixel(x,y),value,(x,y,u))
            test.assertEqual(gpu.depth[y*64+x],0x80000000 if inside else MAX)


class TextureClipTests(unittest.TestCase):
    def test_exact_perspective_against_independent_divided_halfspaces(self):
        rng = random.Random(10301)
        cases = [textured(v) for v in (INSIDE,OUTSIDE,FAR,QUAD[:3],QUAD[3:])]
        cases += [RECT[:3],RECT[3:],OVERFLOW,
                  ((-2**31,0,-2**31,1,-2**31,2**31-1),
                   (0,2**31-1,2**31-1,MAX,2**31-1,-2**31),
                   (2**31-1,-1,1,1,1,-1))]
        cases.extend(tuple((*[rng.randint(-2048,2048) for _ in range(3)],
                            rng.choice((1,7,128,256,1024,MAX)),
                            rng.randint(-2**31,2**31-1),rng.randint(-2**31,2**31-1))
                           for _ in range(3)) for _ in range(2048))
        for vertices in cases:
            candidates,t = oracle([p[:4] for p in vertices])
            winding = area([p[:2] for p in t])
            actual = [(x/w,y/w,z/w,u,v,w) for x,y,z,u,v,w in clip_triangle_uv(vertices)]
            if winding:
                self.assertEqual(hull([p[:2] for p in actual]),hull(list(candidates)),vertices)
                self.assertLessEqual(len(actual),9)
                for x,y,z,u,v,w in actual:
                    self.assertEqual((u,v,w),interpolate(x,y,t,vertices))
            else:
                self.assertEqual(screen_texture_triangle_list(vertices,*VIEW),[])

    def test_quantization_and_exact_integer_weight_ratios(self):
        rng = random.Random(10302)
        cases = [RECT[:3],RECT[3:],OVERFLOW,textured(QUAD[:3]),textured(QUAD[3:]),
                 ((-4,2,1,2,-1,-3),(0,4,2,4,1,3),(0,-4,2,4,3,-7))]
        cases.extend(tuple((*[rng.randint(-256,256) for _ in range(3)],
                            rng.choice((7,13,64,127,256,1024,MAX)),
                            rng.randint(-65536,65536),rng.randint(-65536,65536))
                           for _ in range(3)) for _ in range(384))
        accepted = rejected = checked = 0
        for vertices in cases:
            for v in (vertices,vertices[::-1]):
                view = (-123,97,2**28,2**28)
                unique,wanted = projected_reference(v,view)
                if not unique:
                    continue
                actual = screen_texture_triangle_list(v,*view)
                self.assertEqual(actual,wanted,v)
                checked += 1
                if wanted is None:
                    rejected += 1
                elif actual:
                    accepted += 1
                    for i in range(0,len(actual),3):
                        self.assertEqual(math.gcd(*(p[5] for p in actual[i:i+3])),1)
        self.assertGreater(checked,700)
        self.assertGreater(accepted,100)
        self.assertGreater(rejected,10)
        self.assertIsNone(screen_texture_triangle_list(OVERFLOW,0,0,64,64))
        self.assertEqual(screen_texture_triangle_list(OVERFLOW,0,0,1,1),[])
        # W=1 and W=2^32-1 are both representable, without narrowing.
        v = ((-1,1,0,1,-2**31,2**31-1),(MAX//2,MAX//2,0,MAX,0,0),
             (0,-1,0,1,2**31-1,-2**31))
        points = screen_texture_triangle_list(v,*VIEW)
        self.assertEqual([p[5] for p in points],[1,MAX,1])

    def test_maximum_batch_and_input_aliases(self):
        mem = memory(); gpu = GpuDevice(mem)
        n = MAX_VERTICES//3*3
        v = textured(INSIDE)
        raw = pack(v*(n//3))
        want = b"".join(struct.pack("<iiIiiI",x,y,z,p[4],p[5],1)
                        for (x,y,z),p in zip(((0,0,0),(16,0,MAX),(0,16,0x80000000)),v))*(n//3)
        for dst,out in ((SOURCE,ARGS),(SOURCE+4,ARGS),(DEST,SOURCE),(SOURCE-4,ARGS)):
            mem.write(VRAM_BASE+SOURCE-4,b"!"*4+raw+b"!"*4)
            self.assertTrue(clip(gpu,n,n,dst=dst,out=out))
            self.assertEqual(count(mem,out),n)
            self.assertEqual(mem.read(VRAM_BASE+dst,len(want)),want)

    def test_exact_spans_and_transactional_rollback(self):
        v = RECT[:3]; raw = pack(v); size = CAP*24
        points = screen_texture_triangle_list(v,*VIEW)
        packed = b"".join(struct.pack("<iiIiiI",*p) for p in points)
        for input_size,input_perm,dst_size,dst_perm,out_perm,ok in (
                (72,"r",size,"w","w",True),(72,"r",size,"rw","rw",True),
                (71,"r",size,"rw","rw",False),(72,"w",size,"rw","rw",False),
                (72,"r",size-1,"rw","rw",False),(72,"r",size,"r","rw",False),
                (72,"r",size,"rw","r",False)):
            mem = Memory(); gpu = GpuDevice(mem); dst = VRAM_SIZE-size
            mem.map(VRAM_BASE+SOURCE,input_size,input_perm,raw[:input_size])
            mem.map(VRAM_BASE+dst,dst_size,dst_perm,b"!"*dst_size)
            mem.map(VRAM_BASE+ARGS,4,out_perm,b"?"*4)
            self.assertEqual(clip(gpu,dst=dst),ok)
            if "r" in dst_perm:
                want = packed if ok else b""
                self.assertEqual(mem.read(VRAM_BASE+dst,dst_size),want+b"!"*(dst_size-len(want)))
            if "r" in out_perm:
                self.assertEqual(mem.read(VRAM_BASE+ARGS,4),struct.pack("<I",len(points)) if ok else b"????")
        mem = memory(); gpu = GpuDevice(mem)
        raw = pack(textured(INSIDE)+RECT[:3])
        mem.write(VRAM_BASE+SOURCE,raw)
        mem.write(VRAM_BASE+DEST,b"!"*size)
        mem.write(VRAM_BASE+ARGS,b"?"*4)
        self.assertFalse(clip(gpu,6,3))
        self.assertFalse(clip(gpu,6,CAP,out=DEST+size-4))
        mem.write(VRAM_BASE+SOURCE+len(raw)-12,bytes(4))
        self.assertFalse(clip(gpu,6,CAP))
        mem.write(VRAM_BASE+SOURCE,pack(textured(INSIDE)+OVERFLOW))
        self.assertFalse(clip(gpu,6,CAP,view=(0,0,64,64)))
        self.assertEqual(mem.read(VRAM_BASE+DEST,size),b"!"*size)
        self.assertEqual(mem.read(VRAM_BASE+ARGS,4),b"????")
        for outside in (OUTSIDE,FAR):
            mem.write(VRAM_BASE+SOURCE,pack(textured(outside)))
            self.assertTrue(clip(gpu,cap=3))
            self.assertEqual(count(mem),0)
            self.assertEqual(mem.read(VRAM_BASE+DEST,size),b"!"*size)

    def test_full_perspective_rectangle_and_state_isolation(self):
        mem = memory(); gpu = GpuDevice(mem)
        mem.write(VRAM_BASE+TEX,struct.pack("<8I",*PALETTE))
        self.assertTrue(gpu.set_texture(TEX,8,1))
        gpu.set_viewport(0,0,0,0)
        gpu.set_scissor(63,63,1,1)
        gpu.set_depth_range(17,19)
        gpu.clear_stencil(9)
        mem.write(VRAM_BASE+SOURCE,pack(RECT))
        self.assertTrue(clip(gpu,6,42))
        self.assertEqual(gpu.viewport,(0,0,0,0))
        self.assertEqual(gpu.depth_range,(17,19))
        self.assertEqual(gpu.scissor,(63,63,1,1))
        self.assertEqual(gpu.stencil,bytearray([9])*4096)
        self.assertEqual(gpu.present(),bytes(16384))
        gpu.set_viewport(0,0,64,64)
        gpu.set_scissor(0,0,64,64)
        gpu.set_depth_range(0,MAX)
        self.assertTrue(gpu.draw_textured_vertices(DEST,0,count(mem)))
        confirm_rectangle(self,gpu)

    def test_wrapped_retry_and_authored_guest(self):
        mem = memory(); gpu = GpuDevice(mem); raw = pack(RECT)
        mem.write(VRAM_BASE+SOURCE,raw[:-12]+bytes(4)+raw[-8:])
        mem.write(VRAM_BASE+DEST,b"!"*(42*24))
        mem.write(VRAM_BASE+ARGS,b"?"*4)
        ring = CommandRing(gpu,COMMANDS,16)
        ring.read_pointer = ring.write_pointer = 12
        packet = [CMD_CLIP_PROJECT_TEXTURE_TRIANGLES,SOURCE,DEST,6,42,ARGS,*VIEW,CMD_FENCE,103]
        for i,v in enumerate(packet):
            mem.write(COMMANDS+4*((12+i)%16),struct.pack("<I",v))
        ring.write_pointer = (12+len(packet))%16
        self.assertEqual(ring.doorbell(),0)
        self.assertEqual(ring.read_pointer,12)
        self.assertEqual(mem.read(VRAM_BASE+ARGS,4),b"????")
        mem.write(VRAM_BASE+SOURCE,raw)
        self.assertEqual(ring.doorbell(),2)
        self.assertEqual(gpu.fence,103)
        commands = [CMD_SET_TEXTURE,TEX,8,1,
                    CMD_CLIP_PROJECT_TEXTURE_TRIANGLES,SOURCE,DEST,6,42,ARGS,*VIEW,
                    CMD_DRAW_VERTICES_INDIRECT,DEST,INST,ARGS,2,0,
                    CMD_CLIP_PROJECT_TEXTURE_TRIANGLES,SOURCE+144,DEST,3,21,ARGS,*VIEW,
                    CMD_DRAW_VERTICES_INDIRECT,DEST,INST,ARGS,2,0,CMD_FENCE,103,CMD_END]
        image = parse_pe(make_gpu_pe(commands))
        for backend in backends():
            cpu = create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.memory.write(VRAM_BASE+SOURCE,pack(RECT+textured(OUTSIDE)))
                cpu.memory.write(VRAM_BASE+TEX,struct.pack("<8I",*PALETTE))
                cpu.memory.write(VRAM_BASE+ARGS,struct.pack("<4I",0,1,0,0))
                cpu.memory.write(VRAM_BASE+INST,bytes(8))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,103)
                self.assertEqual(count(cpu.memory),0)
                confirm_rectangle(self,cpu.gpu)
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
