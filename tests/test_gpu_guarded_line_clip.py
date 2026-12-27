"""Ordered homogeneous line pairs, independently checked in parameter space."""

from fractions import Fraction
import math
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe
from tests.test_gpu_guarded_clip import SOURCE, DEST, ARGS, INST, VIEW, MAX, COLOR, pack
from tests.test_gpu_depth_clip import count
from tests.test_gpu_resolve import COMMANDS, memory
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_CLIP_PROJECT_GUARDED_LINES, CMD_DRAW_VERTICES_INDIRECT,
    CMD_SET_PRIMITIVE_TOPOLOGY, CMD_FENCE, CMD_END, CommandRing,
    GpuDevice, MAX_VERTICES, TOPOLOGY_LINES, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.gpu_clip import clip_line_guarded_xyz, screen_guarded_line_list
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

CROSSING = ((-512, 0, 256, 512), (1024, 0, -128, -256))
LATERAL = ((-768, 0, 128, 256), (768, 0, 128, 256))
DEPTH = ((-256, 0, -128, 256), (256, 0, 384, 256))
BEHIND = ((-1, 0, 0, 0), (1, 0, -1, -1))


def oracle(vertices, guard):
    """Enumerate all candidate boundary parameters, then filter all seven planes."""
    a, b = vertices
    slopes = tuple(v-u for u, v in zip(a, b))
    # Each tuple is one linear expression c + m*t >= 0.
    x, y, z, w = a
    dx, dy, dz, dw = slopes
    planes = ((w-guard, dw), (w+x, dw+dx), (w-x, dw-dx),
              (w+y, dw+dy), (w-y, dw-dy), (z, dz), (w-z, dw-dz))
    candidates = {Fraction(0), Fraction(1)}
    candidates.update(Fraction(-c, m) for c, m in planes if m)
    good = sorted(t for t in candidates if 0 <= t <= 1
                  and all(c+m*t >= 0 for c, m in planes))
    return tuple(tuple(u + m*t for u, m in zip(a, slopes))
                 for t in (good[0], good[-1])) if good else ()


def project(points, view):
    x, y, width, height = view
    result = [(math.floor(x + (1+px/w)*width/2 + Fraction(1,2)),
               math.floor(y + (1-py/w)*height/2 + Fraction(1,2)),
               math.floor(z/w*MAX + Fraction(1,2))) for px, py, z, w in points]
    return result if result and result[0][:2] != result[-1][:2] else []


def clip(gpu, n=2, cap=2, src=SOURCE, dst=DEST, out=ARGS, view=VIEW, guard=256):
    x,y,w,h = view
    return gpu.clip_project_guarded_lines(src,dst,n,cap,out,x&MAX,y&MAX,w,h,guard,COLOR)


def confirm_line(test, gpu, last):
    for y in range(64):
        for x in range(64):
            hit = y == 8 and 0 <= x <= last
            test.assertEqual(gpu.pixel(x,y), COLOR if hit else 0, (x,y))
            test.assertEqual(gpu.depth[y*64+x], 0x80000000 if hit else MAX, (x,y))


class GuardedLineClipTests(unittest.TestCase):
    def test_exact_intervals_and_projection_for_both_endpoint_orders(self):
        rng = random.Random(10901)
        cases = [(v, g) for v in (CROSSING,LATERAL,DEPTH,BEHIND,
                 ((-2**31,0,0,-2**31),(2**31-1,0,2**31-1,2**31-1)),
                 ((-256,256,0,256),(-512,512,512,512)),
                 ((-512,-512,0,256),(-256,-256,0,256)),
                 ((0,-768,128,256),(0,768,128,256)))
                 for g in (1,128,256,384,512,2**31-1)]
        cases.extend((tuple(tuple(rng.randint(-2048,2048) for _ in range(4))
                            for _ in range(2)), rng.choice((1,7,128,256,1024)))
                     for _ in range(2048))
        for vertices, guard in cases:
            for v in (vertices, vertices[::-1]):
                expected = oracle(v, guard)
                self.assertEqual(clip_line_guarded_xyz(v,guard), expected, (v,guard))
                view = (rng.randint(-64,64),rng.randint(-64,64),
                        rng.randint(1,64),rng.randint(1,64))
                self.assertEqual(screen_guarded_line_list(v,*view,guard),
                                 project(expected,view), (v,guard,view))
        for invalid in (0,-1,True,1<<31):
            with self.assertRaises(ValueError):
                clip_line_guarded_xyz(CROSSING,invalid)
        self.assertEqual(screen_guarded_line_list(CROSSING,*VIEW,512),[])
        self.assertEqual(screen_guarded_line_list(BEHIND,*VIEW,1),[])

    def test_maximum_aliasing_batches_and_order(self):
        mem=memory();gpu=GpuDevice(mem)
        n=MAX_VERTICES//2*2
        raw=pack((LATERAL+DEPTH)*(n//4))
        expected=b"".join(struct.pack("<iiII",*point,COLOR)
                          for v in (LATERAL,DEPTH)
                          for point in project(oracle(v,256),VIEW))*(n//4)
        self.assertEqual(len(expected),n*16)
        for dst,out in ((SOURCE,ARGS),(SOURCE+4,ARGS),(DEST,SOURCE),(SOURCE-4,ARGS)):
            mem.write(VRAM_BASE+SOURCE-4,b"!"*4+raw+b"!"*4)
            self.assertTrue(clip(gpu,n,n,dst=dst,out=out))
            self.assertEqual(count(mem,out),n)
            self.assertEqual(mem.read(VRAM_BASE+dst,len(expected)),expected)

    def test_exact_permissions_and_transactional_capacity_failure(self):
        raw=pack(CROSSING); expected=b"".join(struct.pack("<iiII",*p,COLOR)
                                            for p in project(oracle(CROSSING,256),VIEW))
        for ins,ip,outs,op,cp,ok in (
                (32,"r",32,"w","w",True),(32,"r",32,"rw","rw",True),
                (31,"r",32,"rw","rw",False),(32,"w",32,"rw","rw",False),
                (32,"r",31,"rw","rw",False),(32,"r",32,"r","rw",False),
                (32,"r",32,"rw","r",False)):
            mem=Memory();gpu=GpuDevice(mem);dst=VRAM_SIZE-32
            mem.map(VRAM_BASE+SOURCE,ins,ip,raw[:ins])
            mem.map(VRAM_BASE+dst,outs,op,b"!"*outs)
            mem.map(VRAM_BASE+ARGS,4,cp,b"????")
            self.assertEqual(clip(gpu,dst=dst),ok)
            if "r" in op:
                self.assertEqual(mem.read(VRAM_BASE+dst,outs),expected if ok else b"!"*outs)
            if "r" in cp:
                self.assertEqual(mem.read(VRAM_BASE+ARGS,4),struct.pack("<I",2) if ok else b"????")
        mem=memory();gpu=GpuDevice(mem)
        mem.write(VRAM_BASE+SOURCE,pack(CROSSING+LATERAL))
        mem.write(VRAM_BASE+DEST,b"!"*64)
        mem.write(VRAM_BASE+ARGS,b"????")
        self.assertFalse(clip(gpu,4,2))
        self.assertFalse(clip(gpu,4,4,out=DEST+60))
        args=[SOURCE,DEST,2,2,ARGS,*VIEW,256,COLOR]
        for i,bad in ((0,0),(0,SOURCE+1),(1,DEST+1),(2,0),(2,3),(2,MAX_VERTICES+2),
                      (3,1),(3,3),(3,True),(4,VRAM_SIZE),(4,ARGS+2),(5,-1),
                      (5,0x7fffffff),(6,1<<32),(7,0),(8,1<<31),
                      (9,0),(9,True),(9,1<<31),(10,-1),(10,True),(10,1<<32)):
            invalid=args.copy();invalid[i]=bad
            self.assertFalse(gpu.clip_project_guarded_lines(*invalid))
        self.assertEqual(mem.read(VRAM_BASE+DEST,64),b"!"*64)
        self.assertEqual(mem.read(VRAM_BASE+ARGS,4),b"????")

    def test_empty_and_compacted_pairs_preserve_unused_bytes(self):
        mem=memory();gpu=GpuDevice(mem)
        mem.write(VRAM_BASE+SOURCE,pack(BEHIND+CROSSING+BEHIND))
        mem.write(VRAM_BASE+DEST,b"!"*96)
        self.assertTrue(clip(gpu,6,6))
        self.assertEqual(count(mem),2)
        expected=b"".join(struct.pack("<iiII",*p,COLOR) for p in project(oracle(CROSSING,256),VIEW))
        self.assertEqual(mem.read(VRAM_BASE+DEST,96),expected+b"!"*64)
        self.assertTrue(clip(gpu,6,2,guard=512))
        self.assertEqual(count(mem),0)
        self.assertEqual(mem.read(VRAM_BASE+DEST,96),expected+b"!"*64)

    def test_threshold_raster_and_state_isolation(self):
        for guard,last in ((256,8),(384,3),(512,-1)):
            mem=memory();gpu=GpuDevice(mem)
            gpu.set_viewport(0,0,0,0);gpu.set_scissor(63,63,1,1)
            gpu.set_color_mask(0);gpu.clear_stencil(9)
            mem.write(VRAM_BASE+SOURCE,pack(CROSSING))
            self.assertTrue(clip(gpu,guard=guard))
            self.assertEqual(gpu.viewport,(0,0,0,0))
            self.assertEqual(gpu.scissor,(63,63,1,1))
            self.assertEqual(gpu.stencil,bytearray([9])*4096)
            self.assertEqual(gpu.present(),bytes(16384))
            self.assertEqual(gpu.depth,[MAX]*4096)
            gpu.set_viewport(0,0,64,64);gpu.set_scissor(0,0,64,64)
            gpu.set_color_mask(15);gpu.set_primitive_topology(TOPOLOGY_LINES,0)
            if last >= 0:
                self.assertTrue(gpu.draw_shaded_vertices(DEST,0,count(mem)))
            else:
                self.assertEqual(count(mem),0)
            confirm_line(self,gpu,last)

    def test_wrapped_retry_and_authored_guest(self):
        mem=memory();gpu=GpuDevice(mem);mem.write(VRAM_BASE+SOURCE,pack(CROSSING))
        mem.write(VRAM_BASE+ARGS,b"????")
        ring=CommandRing(gpu,COMMANDS,16)
        ring.read_pointer=ring.write_pointer=12
        packet=[CMD_CLIP_PROJECT_GUARDED_LINES,SOURCE,DEST,2,2,ARGS,*VIEW,0,COLOR,CMD_FENCE,109]
        for i,v in enumerate(packet):
            mem.write(COMMANDS+4*((12+i)%16),struct.pack("<I",v))
        ring.write_pointer=(12+len(packet))%16
        self.assertEqual(ring.doorbell(),0);self.assertEqual(ring.read_pointer,12)
        self.assertEqual(mem.read(VRAM_BASE+ARGS,4),b"????")
        mem.write(COMMANDS+4*((12+10)%16),struct.pack("<I",256))
        self.assertEqual(ring.doorbell(),2);self.assertEqual(gpu.fence,109)
        commands=[CMD_SET_PRIMITIVE_TOPOLOGY,TOPOLOGY_LINES,0,
                  CMD_CLIP_PROJECT_GUARDED_LINES,SOURCE,DEST,2,2,ARGS,*VIEW,256,COLOR,
                  CMD_DRAW_VERTICES_INDIRECT,DEST,INST,ARGS,1,0,
                  CMD_CLIP_PROJECT_GUARDED_LINES,SOURCE,DEST,2,2,ARGS,*VIEW,512,0xffffffff,
                  CMD_DRAW_VERTICES_INDIRECT,DEST,INST,ARGS,1,0,CMD_FENCE,109,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.memory.write(VRAM_BASE+SOURCE,pack(CROSSING))
                cpu.memory.write(VRAM_BASE+ARGS,struct.pack("<4I",0,1,0,0))
                cpu.memory.write(VRAM_BASE+INST,bytes(8))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,109)
                self.assertEqual(count(cpu.memory),0)
                confirm_line(self,cpu.gpu,8)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
