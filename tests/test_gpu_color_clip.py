"""Six-plane color clipping preserves affine attributes in divided coordinates."""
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
    CMD_CLIP_PROJECT_COLOR_TRIANGLES, CMD_DRAW_VERTICES_INDIRECT, CMD_END,
    CMD_FENCE, CommandRing, DEPTH_MAX, GpuDevice, MAX_VERTICES, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.gpu_clip import (
    clip_triangle_rgba, screen_color_triangle_list, screen_depth_triangle_list,
)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

SOURCE, DEST, ARGS, INST = 0x20000, 0x40000, 0x60000, 0x61000
VIEW = (0, 0, 16, 16)
MAX = DEPTH_MAX
CAP = 21


def colorize(vertices, colors=(0x00010203, 0xffeeddcc, 0x81726354)):
    return tuple((*v, c) for v, c in zip(vertices, colors))


# The divided rectangle spans x=-8..24 and y=0..16, with color
# gradients of four and eight units per screen pixel; W varies.
RECT = ((-512, 256, 128, 256, 0xff140000),
        (1024, 512, 256, 512, 0xff140080),
        (-768, -384, 192, 384, 0xff148000),
        (1024, 512, 256, 512, 0xff140080),
        (1536, -768, 384, 768, 0xff148080),
        (-768, -384, 192, 384, 0xff148000))


def pack(vertices):
    return b"".join(struct.pack("<iiiII", *p) for p in vertices)


def clip(gpu, n=3, cap=CAP, src=SOURCE, dst=DEST, out=ARGS, view=VIEW):
    x, y, w, h = view
    return gpu.clip_project_color_triangles(src, dst, n, cap, out, x & MAX, y & MAX, w, h)


def components(c):
    return tuple(c >> shift & 255 for shift in (0, 8, 16, 24))


def affine_at(x, y, triangle, values):
    """Solve independent two-dimensional barycentric weights."""
    a, b, c = triangle
    det = cross(a, b, c)
    u = ((x-a[0])*(c[1]-a[1])-(y-a[1])*(c[0]-a[0]))/det
    v = ((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))/det
    return tuple((1-u-v)*a + u*b + v*c for a, b, c in zip(*values))


def rgba8(values):
    return sum(math.floor(v+Fraction(1, 2)) << (8*i) for i, v in enumerate(values))


def confirm_rectangle(test, gpu):
    for y in range(64):
        for x in range(64):
            inside = x < 16 and y < 16
            value = (0xff140000 | ((4+8*y)<<8) | (34+4*x)) if inside else 0
            test.assertEqual(gpu.pixel(x, y), value, (x, y))
            test.assertEqual(gpu.depth[y*64+x], 0x80000000 if inside else MAX)


class ColorClipTests(unittest.TestCase):
    def test_exact_affine_colors_against_independent_divided_halfspaces(self):
        rng = random.Random(10201)
        cases = [colorize(v) for v in (INSIDE, OUTSIDE, FAR, QUAD[:3], QUAD[3:])]
        cases += [RECT[:3], RECT[3:],
                  colorize(((-2**31,0,-2**31,1),(0,2**31-1,2**31-1,MAX),
                            (2**31-1,-1,1,1))),
                  colorize(((-2**31,0,2**31-1,MAX),(0,2**31-1,-1,1),(0,-2**31,0,1)))]
        cases.extend(tuple((*[rng.randint(-2048, 2048) for _ in range(3)],
                            rng.choice((1, 7, 128, 256, 1024, MAX)), rng.getrandbits(32))
                           for _ in range(3)) for _ in range(2048))
        for vertices in cases:
            xyz = [v[:4] for v in vertices]
            candidates, t = oracle(xyz)
            colors = [components(v[4]) for v in vertices]
            winding = area([p[:2] for p in t])
            actual = [(x/w, y/w, z/w, tuple(v/w for v in attrs))
                      for x, y, z, *attrs, w in clip_triangle_rgba(vertices)]
            if winding:
                self.assertEqual(hull([p[:2] for p in actual]), hull(list(candidates)), vertices)
                self.assertLessEqual(len(actual), 9)
                for x, y, z, rgba in actual:
                    self.assertEqual(rgba, affine_at(x, y, t, colors))
                    self.assertEqual(z, affine_at(x, y, t, [(p[2],) for p in t])[0])
                    self.assertTrue(all(0 <= v <= 255 for v in rgba))
            else:
                self.assertEqual(screen_color_triangle_list(vertices, *VIEW), [])

    def test_round_once_color_and_same_geometry_as_flat_depth(self):
        rng = random.Random(10202)
        cases = [RECT[:3], RECT[3:], colorize(QUAD[:3]), colorize(QUAD[3:]),
                 colorize(((-512,512,-9,256),(1024,1024,641,512),(0,-768,100,384)))]
        # A half-byte crossing lies at x=-W between one outside and one
        # inside vertex. Different W values make clip-linear C incorrect.
        cases.append(((-4, 2, 1, 2, 0x03030303), (0, 4, 2, 4, 0x04040404),
                      (0, -4, 2, 4, 0x06060606)))
        for vertices in cases:
            for v in (vertices, vertices[::-1]):
                xyz = [p[:4] for p in v]
                candidates, t = oracle(xyz)
                colors = [components(p[4]) for p in v]
                for _ in range(16):
                    x, y = rng.randint(-64,64), rng.randint(-64,64)
                    w, h = rng.randrange(1,65), rng.randrange(1,65)
                    actual = screen_color_triangle_list(v, x, y, w, h)
                    self.assertEqual([p[:3] for p in actual],
                                     screen_depth_triangle_list(xyz, x, y, w, h))
                    expected = {(math.floor(x+(1+px)*w/2+Fraction(1,2)),
                                 math.floor(y+(1-py)*h/2+Fraction(1,2)),
                                 math.floor(z*MAX+Fraction(1,2)),
                                 rgba8(affine_at(px, py, t, colors)))
                                for (px, py), z in candidates.items()}
                    for p in actual:
                        self.assertIn(p, expected)
        tie = screen_color_triangle_list(cases[-1], *VIEW)
        self.assertIn((0,0,0x80000000,0x04040404), tie)

    def test_maximum_batch_and_input_aliases(self):
        mem = memory()
        gpu = GpuDevice(mem)
        n = MAX_VERTICES//3*3
        v = colorize(INSIDE)
        raw = pack(v*(n//3))
        want = b"".join(struct.pack("<iiII", x, y, z, p[4])
                        for (x, y, z), p in zip(((0,0,0),(16,0,MAX),(0,16,0x80000000)), v))*(n//3)
        for dst, out in ((SOURCE, ARGS), (SOURCE+4, ARGS), (DEST, SOURCE), (SOURCE-4, ARGS)):
            mem.write(VRAM_BASE+SOURCE-4, b"!"*4+raw+b"!"*4)
            self.assertTrue(clip(gpu, n, n, dst=dst, out=out))
            self.assertEqual(count(mem,out), n)
            self.assertEqual(mem.read(VRAM_BASE+dst,len(want)), want)

    def test_exact_spans_and_transactional_rollback(self):
        v = RECT[:3]
        raw = pack(v)
        size = CAP*16
        points = screen_color_triangle_list(v, *VIEW)
        packed = b"".join(struct.pack("<iiII", *p) for p in points)
        for input_size, input_perm, dst_size, dst_perm, out_perm, ok in (
                (60,"r",size,"w","w",True), (60,"r",size,"rw","rw",True),
                (59,"r",size,"rw","rw",False), (60,"w",size,"rw","rw",False),
                (60,"r",size-1,"rw","rw",False), (60,"r",size,"r","rw",False),
                (60,"r",size,"rw","r",False)):
            mem = Memory(); gpu = GpuDevice(mem)
            dst = VRAM_SIZE-size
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
        raw = pack(colorize(INSIDE)+RECT[:3])
        mem.write(VRAM_BASE+SOURCE,raw)
        mem.write(VRAM_BASE+DEST,b"!"*size)
        mem.write(VRAM_BASE+ARGS,b"?"*4)
        self.assertFalse(clip(gpu,6,3))
        self.assertFalse(clip(gpu,6,CAP,out=DEST+size-4))
        mem.write(VRAM_BASE+SOURCE+len(raw)-8,bytes(4))  # final W, not color
        self.assertFalse(clip(gpu,6,CAP))
        self.assertEqual(mem.read(VRAM_BASE+DEST,size),b"!"*size)
        self.assertEqual(mem.read(VRAM_BASE+ARGS,4),b"????")
        args = [SOURCE,DEST,3,CAP,ARGS,0,0,16,16]
        for i,bad in ((0,0),(0,SOURCE+1),(1,DEST+1),(2,0),(2,4),(2,4096),
                      (3,True),(3,2),(4,VRAM_SIZE),(4,ARGS+2),(5,-1),
                      (6,1<<32),(7,0),(8,1<<31),(5,0x7fffffff)):
            invalid = args.copy(); invalid[i] = bad
            self.assertFalse(gpu.clip_project_color_triangles(*invalid))
        for outside in (OUTSIDE, FAR):
            mem.write(VRAM_BASE+SOURCE,pack(colorize(outside)))
            self.assertTrue(clip(gpu,cap=3))
            self.assertEqual(count(mem),0)
            self.assertEqual(mem.read(VRAM_BASE+DEST,size),b"!"*size)

    def test_gradient_raster_and_state_isolation(self):
        mem = memory(); gpu = GpuDevice(mem)
        gpu.set_viewport(0,0,0,0)
        gpu.set_scissor(63,63,1,1)
        gpu.set_color_mask(0)
        gpu.set_depth_range(17,19)
        gpu.clear_stencil(9)
        mem.write(VRAM_BASE+SOURCE,pack(RECT))
        self.assertTrue(clip(gpu,6,42))
        self.assertEqual(gpu.viewport,(0,0,0,0))
        self.assertEqual(gpu.scissor,(63,63,1,1))
        self.assertEqual(gpu.stencil,bytearray([9])*4096)
        self.assertEqual(gpu.depth_range,(17,19))
        self.assertEqual(gpu.present(),bytes(16384))
        gpu.set_viewport(0,0,64,64)
        gpu.set_scissor(0,0,64,64)
        gpu.set_color_mask(15)
        gpu.set_depth_range(0,MAX)
        self.assertTrue(gpu.draw_shaded_vertices(DEST,0,count(mem)))
        confirm_rectangle(self,gpu)

    def test_wrapped_retry_and_authored_guest(self):
        mem = memory(); gpu = GpuDevice(mem)
        raw = pack(RECT)
        mem.write(VRAM_BASE+SOURCE,raw[:-8]+bytes(4)+raw[-4:])
        mem.write(VRAM_BASE+DEST,b"!"*(42*16))
        mem.write(VRAM_BASE+ARGS,b"?"*4)
        ring = CommandRing(gpu,COMMANDS,16)
        ring.read_pointer = ring.write_pointer = 12
        packet = [CMD_CLIP_PROJECT_COLOR_TRIANGLES,SOURCE,DEST,6,42,ARGS,*VIEW,CMD_FENCE,102]
        for i,v in enumerate(packet):
            mem.write(COMMANDS+4*((12+i)%16),struct.pack("<I",v))
        ring.write_pointer = (12+len(packet))%16
        self.assertEqual(ring.doorbell(),0)
        self.assertEqual(ring.read_pointer,12)
        self.assertEqual(mem.read(VRAM_BASE+ARGS,4),b"????")
        mem.write(VRAM_BASE+SOURCE,raw)
        self.assertEqual(ring.doorbell(),2)
        self.assertEqual(gpu.fence,102)
        commands = [CMD_CLIP_PROJECT_COLOR_TRIANGLES,SOURCE,DEST,6,42,ARGS,*VIEW,
                    CMD_DRAW_VERTICES_INDIRECT,DEST,INST,ARGS,1,0,
                    CMD_CLIP_PROJECT_COLOR_TRIANGLES,SOURCE+120,DEST,3,21,ARGS,*VIEW,
                    CMD_DRAW_VERTICES_INDIRECT,DEST,INST,ARGS,1,0,CMD_FENCE,102,CMD_END]
        image = parse_pe(make_gpu_pe(commands))
        for backend in backends():
            cpu = create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.memory.write(VRAM_BASE+SOURCE,pack(RECT+colorize(OUTSIDE)))
                cpu.memory.write(VRAM_BASE+ARGS,struct.pack("<4I",0,1,0,0))
                cpu.memory.write(VRAM_BASE+INST,bytes(8))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,102)
                self.assertEqual(count(cpu.memory),0)
                confirm_rectangle(self,cpu.gpu)
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
