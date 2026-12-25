"""Per-sample D32/S8 planes: compare colour, depth and stencil byte for byte."""
import operator
import random
import struct
import unittest
from fractions import Fraction

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands
from tests.test_gpu_multisample import POSITIONS, coverage, determinant
from tests.test_gpu_resolve import SIZE, SOURCE, COMMANDS, memory
from xpider_emu import codegen
from xpider_emu.gpu import (
    CMD_END, CMD_FENCE, CMD_CLEAR_MULTISAMPLE_DEPTH_STENCIL,
    CMD_DRAW_MULTISAMPLE_TRIANGLE_Z, CMD_RESOLVE_COLOR_RECT, CommandRing, DEPTH_MAX,
    GpuDevice, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu

DS = 0x50000
DS_SIZE = SIZE * 2
PIXELS = SIZE // 4
COMPARE = (lambda a,b: False, operator.lt, operator.eq, operator.le,
           operator.gt, operator.ne, operator.ge, lambda a,b: True)


def encode(vertices):
    return [v & 0xFFFFFFFF for vertex in vertices for v in vertex]


def stencil_op(op, old, ref):
    return (old, 0, ref, min(old+1, 255), max(old-1, 0),
            255-old, (old+1)%256, (old-1)%256)[op]


def rounded(value):
    return int(abs(value) + Fraction(1, 2)) * (-1 if value < 0 else 1)


def depth_at(vertices, position, x, y, constant, factor):
    a,b,c = [(8*vx,8*vy) for vx,vy,_ in vertices]
    p = (8*x+position[0],8*y+position[1])
    z0,z1,z2 = (z for _,_,z in vertices)
    den = determinant(a,b,c)
    z = Fraction(z0*determinant(p,b,c)+z1*determinant(a,p,c)
                 +z2*determinant(a,b,p),den)
    # Derive the slope by evaluating the same affine interpolant one
    # whole pixel from the sample, independently of the runtime's bias code.
    px,py = (p[0]+8,p[1]),(p[0],p[1]+8)
    zx = Fraction(z0*determinant(px,b,c)+z1*determinant(a,px,c)
                  +z2*determinant(a,b,px),den)
    zy = Fraction(z0*determinant(py,b,c)+z1*determinant(a,py,c)
                  +z2*determinant(a,b,py),den)
    bias = constant+rounded(max(abs(zx-z),abs(zy-z))*Fraction(factor,256))
    return max(0,min(DEPTH_MAX,rounded(z)+bias))


class MultisampleDepthTests(unittest.TestCase):
    def test_seeded_fragments_with_independent_depth_stencil_oracle(self):
        rng = random.Random(66100)
        mem = memory()
        gpu = GpuDevice(mem)
        gpu.clear_depth(137)
        gpu.clear_stencil(42)
        gpu.set_blend(1)
        gpu.set_alpha_state(0,255)
        display = gpu.present()
        for samples, positions in POSITIONS.items():
            for case in range(32):
                verts = ((rng.randrange(-3,6),rng.randrange(-3,6),rng.randrange(256)),
                         (rng.randrange(8,16),rng.randrange(-3,6),rng.randrange(256)),
                         (rng.randrange(-3,6),rng.randrange(8,16),rng.randrange(256)))
                if case%2:
                    verts = verts[::-1]
                xy = tuple((x,y) for x,y,_ in verts)
                back = determinant(*xy)<0
                cull = case%3
                comp = case%8
                depth_write = (case//2)%2
                mask = case%16
                constant, factor = case%9-4, (case%5-2)*128
                gpu.set_cull(cull)
                gpu.set_color_mask(mask)
                gpu.set_depth_state(comp,depth_write)
                gpu.set_depth_bias(constant&0xffffffff,factor&0xffffffff)
                gpu.set_viewport(0,0,17,17)
                gpu.set_scissor(1,2,14,13)
                face_states=[]
                for face in (0,1):
                    enabled = (case+face)%4 != 0
                    comparison = (case+3*face)%8
                    ref = rng.randrange(256)
                    read = (0xff,0x0f,0xf0,0)[case%4]
                    write = (0xff,0x0f,0xf0,0)[(case+face)%4]
                    ops = ((case+face)%8,(case+2+face)%8,(case+4+face)%8)
                    gpu.set_stencil_face(face,int(enabled),comparison,ref,read,write,*ops)
                    face_states.append((enabled,comparison,ref,read,write,ops))
                initial_color=rng.randbytes(samples*SIZE)
                initial_ds=bytearray(samples*DS_SIZE)
                for i in range(samples*PIXELS):
                    struct.pack_into("<II",initial_ds,8*i,rng.randrange(256),rng.randrange(256))
                mem.write(VRAM_BASE+SOURCE,initial_color)
                mem.write(VRAM_BASE+DS,initial_ds)
                want_color=bytearray(initial_color)
                want_ds=bytearray(initial_ds)
                color=rng.randrange(1<<32)
                color_bytes=color.to_bytes(4,"little")
                enabled,comparison,ref,read,write,ops=face_states[int(back)]
                for i,pos in enumerate(positions):
                    for y in range(2,15):
                        for x in range(1,15):
                            if not coverage(xy,pos,x,y,cull):
                                continue
                            z=depth_at(verts,pos,x,y,constant,factor)
                            index=i*PIXELS+y*64+x
                            stored,old=struct.unpack_from("<II",initial_ds,index*8)
                            pass_z=COMPARE[comp](z,stored)
                            pass_s=not enabled or COMPARE[comparison](ref&read,old&read)
                            if enabled:
                                op=ops[0 if not pass_s else 1 if not pass_z else 2]
                                new=(old&~write)|(stencil_op(op,old,ref)&write)
                            else:
                                new=old
                            passed=pass_s and pass_z
                            struct.pack_into("<II",want_ds,index*8,
                                             z if passed and depth_write else stored,new)
                            if passed:
                                for channel in range(4):
                                    if mask&(1<<channel):
                                        want_color[index*4+channel]=color_bytes[channel]
                self.assertTrue(gpu.draw_multisample_triangle_z(SOURCE,DS,samples,
                                                               *encode(verts),color))
                self.assertEqual(mem.read(VRAM_BASE+SOURCE,len(initial_color)),want_color,
                                 (samples,case,"colour"))
                self.assertEqual(mem.read(VRAM_BASE+DS,len(initial_ds)),want_ds,
                                 (samples,case,"depth/stencil"))
        self.assertEqual(gpu.present(),display)
        self.assertEqual(gpu.depth,[137]*PIXELS)
        self.assertEqual(gpu.stencil,bytearray([42])*PIXELS)
        self.assertEqual(gpu.target_offset,0)

    def test_separate_coverage_depth_and_zero_colour_mask(self):
        mem=memory()
        gpu=GpuDevice(mem)
        self.assertTrue(gpu.clear_multisample_depth_stencil(DS,4,DEPTH_MAX,0))
        first=((0,0,10),(1,0,10),(0,1,10))
        full=((0,0,20),(2,0,20),(0,2,20))
        self.assertTrue(gpu.draw_multisample_triangle_z(SOURCE,DS,4,*encode(first),0xff0000ff))
        self.assertTrue(gpu.draw_multisample_triangle_z(SOURCE,DS,4,*encode(full),0xff00ff00))
        self.assertEqual([struct.unpack("<II",mem.read(VRAM_BASE+DS+i*DS_SIZE,8))
                          for i in range(4)],[(10,0),(20,0),(20,0),(20,0)])
        self.assertTrue(gpu.resolve_color_rect(SOURCE,4,0,0,0,0,1,1))
        self.assertEqual(gpu.pixel(0,0),0xff00bf40)
        gpu.set_color_mask(0)
        gpu.set_stencil_state(1,7,0,255,255,0,0,3)
        color=mem.read(VRAM_BASE+SOURCE,4*SIZE)
        near=tuple((x,y,1) for x,y,_ in full)
        self.assertTrue(gpu.draw_multisample_triangle_z(SOURCE,DS,4,*encode(near),0))
        self.assertEqual([struct.unpack("<II",mem.read(VRAM_BASE+DS+i*DS_SIZE,8))
                          for i in range(4)],[(1,1)]*4)
        self.assertEqual(mem.read(VRAM_BASE+SOURCE,4*SIZE),color)

    def test_clear_exact_span_and_reject_invalid_spans(self):
        for size in (2,4,8):
            mem=memory()
            gpu=GpuDevice(mem)
            off=VRAM_SIZE-size*DS_SIZE
            mem.write(VRAM_BASE+off-4,b"keep")
            self.assertTrue(gpu.clear_multisample_depth_stencil(off,size,0x12345678,129))
            self.assertEqual(mem.read(VRAM_BASE+off,size*DS_SIZE),
                             struct.pack("<II",0x12345678,129)*(size*PIXELS))
            self.assertEqual(mem.read(VRAM_BASE+off-4,4),b"keep")
            old=mem.read(VRAM_BASE+off,size*DS_SIZE)
            for args in ((off+4,size,0,0),(off+1,size,0,0),(0,size,0,0),
                         (off,size,-1,0),(off,size,0,256),(off,size,0,True),
                         (off,3,0,0)):
                self.assertFalse(gpu.clear_multisample_depth_stencil(*args))
                self.assertEqual(mem.read(VRAM_BASE+off,len(old)),old)

    def test_invalid_depth_record_overlap_and_late_span_no_writes(self):
        mem=memory()
        gpu=GpuDevice(mem)
        self.assertTrue(gpu.clear_multisample_depth_stencil(DS,2,DEPTH_MAX,1))
        args=encode(((0,0,10),(2,0,10),(0,2,10)))+[0xffffffff]
        before=mem.read(VRAM_BASE+SOURCE,2*SIZE)
        mem.write(VRAM_BASE+DS+2*DS_SIZE-4,struct.pack("<I",256))
        old=mem.read(VRAM_BASE+DS,2*DS_SIZE)
        self.assertFalse(gpu.draw_multisample_triangle_z(SOURCE,DS,2,*args))
        self.assertEqual(mem.read(VRAM_BASE+DS,len(old)),old)
        self.assertEqual(mem.read(VRAM_BASE+SOURCE,len(before)),before)
        self.assertTrue(gpu.clear_multisample_depth_stencil(DS,2,DEPTH_MAX,1))
        for src,ds,samples in ((SOURCE,SOURCE+SIZE,2),(SOURCE,0,2),
                               (SOURCE,VRAM_SIZE-2*DS_SIZE+4,2),(SOURCE,DS,3)):
            self.assertFalse(gpu.draw_multisample_triangle_z(src,ds,samples,*args))
            self.assertEqual(mem.read(VRAM_BASE+SOURCE,len(before)),before)
        for missing in ("colour","depth","readonly"):
            m=Memory()
            m.map(VRAM_BASE,SIZE,"rw")
            m.map(VRAM_BASE+SOURCE,2*SIZE-(missing=="colour"),"rw")
            m.map(VRAM_BASE+DS,2*DS_SIZE-(missing=="depth"),
                  "r" if missing=="readonly" else "rw")
            dev=GpuDevice(m)
            self.assertFalse(dev.draw_multisample_triangle_z(SOURCE,DS,2,*args))
            self.assertEqual(m.read(VRAM_BASE+SOURCE,4),bytes(4))
            self.assertEqual(m.read(VRAM_BASE+DS,8),bytes(8))

    def test_depth_extremes_bias_rounding_and_active_target_rejection(self):
        mem=memory()
        gpu=GpuDevice(mem)
        verts=((-1,-1,0),(3,-1,DEPTH_MAX),(-1,3,DEPTH_MAX))
        xy=tuple((x,y) for x,y,_ in verts)
        gpu.set_depth_state(7,1)
        for constant,factor in ((-0x80000000,-256),(0x7fffffff,256),(0,0)):
            gpu.set_depth_bias(constant&0xffffffff,factor&0xffffffff)
            self.assertTrue(gpu.clear_multisample_depth_stencil(DS,8,7,23))
            self.assertTrue(gpu.draw_multisample_triangle_z(SOURCE,DS,8,
                                                            *encode(verts),0xff00ff00))
            for plane,pos in enumerate(POSITIONS[8]):
                for y in range(4):
                    for x in range(4):
                        want=depth_at(verts,pos,x,y,constant,factor) if coverage(xy,pos,x,y,0) else 7
                        self.assertEqual(struct.unpack("<II",mem.read(
                            VRAM_BASE+DS+plane*DS_SIZE+(y*64+x)*8,8)),(want,23))
        self.assertTrue(gpu.set_render_target(DS))
        snapshot=mem.read(VRAM_BASE+DS,8*DS_SIZE)
        before_color=mem.read(VRAM_BASE+SOURCE,8*SIZE)
        self.assertFalse(gpu.clear_multisample_depth_stencil(DS,8,0,0))
        self.assertFalse(gpu.draw_multisample_triangle_z(SOURCE,DS,8,*encode(verts),0))
        self.assertEqual(mem.read(VRAM_BASE+DS,len(snapshot)),snapshot)
        self.assertEqual(mem.read(VRAM_BASE+SOURCE,len(before_color)),before_color)

    def test_ring_and_truncated_commands_preserve_samples(self):
        mem=memory()
        gpu=GpuDevice(mem)
        self.assertTrue(gpu.clear_multisample_depth_stencil(DS,2,DEPTH_MAX,0))
        packet=[CMD_DRAW_MULTISAMPLE_TRIANGLE_Z,SOURCE,DS,2,*encode(((0,0,1),(1,0,1),(0,1,1))),0xffffffff]
        for length in range(1,len(packet)):
            write_commands(mem,packet[:length],COMMANDS)
            self.assertEqual(gpu.submit(COMMANDS,length),0)
            self.assertEqual(mem.read(VRAM_BASE+SOURCE,4),bytes(4))
            self.assertEqual(mem.read(VRAM_BASE+DS,8),struct.pack("<II",DEPTH_MAX,0))
        ring=CommandRing(gpu,COMMANDS,32)
        ring.read_pointer=ring.write_pointer=29
        for i,word in enumerate(packet):
            write_commands(mem,[word],COMMANDS+(29+i)%32*4)
            ring.write_pointer=(30+i)%32
            self.assertEqual(ring.doorbell(),int(i==len(packet)-1))
        self.assertEqual(ring.read_pointer,(29+len(packet))%32)
        self.assertEqual(mem.read(VRAM_BASE+SOURCE,4),b"\xff"*4)
        self.assertEqual(mem.read(VRAM_BASE+DS,8),struct.pack("<II",1,0))

    def test_guest_clear_draw_resolve_and_fence_all_backend_selections(self):
        packet=[CMD_CLEAR_MULTISAMPLE_DEPTH_STENCIL,DS,4,DEPTH_MAX,0,
                CMD_DRAW_MULTISAMPLE_TRIANGLE_Z,SOURCE,DS,4,*encode(((0,0,7),(1,0,7),(0,1,7))),0xffffffff,
                CMD_RESOLVE_COLOR_RECT,SOURCE,4,0,0,7,8,1,1,CMD_FENCE,66,CMD_END]
        image=parse_pe(make_gpu_pe(packet))
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.run(max_steps=100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,66)
                self.assertEqual(cpu.gpu.pixel(7,8),0x40404040)
                self.assertEqual(cpu.memory.read(VRAM_BASE+DS,8),struct.pack("<II",7,0))
                self.assertEqual(cpu.memory.read(VRAM_BASE+DS+DS_SIZE,8),
                                 struct.pack("<II",DEPTH_MAX,0))
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()


if __name__=="__main__":
    unittest.main()
