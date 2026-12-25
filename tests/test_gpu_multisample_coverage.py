"""Explicit synthetic coverage masks precede every sample fragment side effect."""
from fractions import Fraction
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands
from tests.test_gpu_multisample import POSITIONS, coverage, determinant
from tests.test_gpu_multisample_depth import DS, DS_SIZE, PIXELS
from tests.test_gpu_multisample_indexed import surfaces
from tests.test_gpu_multisample_instanced import INST, instances_bytes
from tests.test_gpu_multisample_texture import COMMANDS, INDEX, TEX, VERT, vertex_bytes
from tests.test_gpu_resolve import SIZE, SOURCE, memory
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_SET_MULTISAMPLE_COVERAGE, CMD_DRAW_MULTISAMPLE_TRIANGLE_Z,
    CMD_CLEAR_MULTISAMPLE_DEPTH_STENCIL, CMD_RESOLVE_COLOR_RECT, CMD_FENCE, CMD_END,
    CommandRing, DEPTH_MAX, GpuDevice, VRAM_BASE,
)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

XY = ((0,0),(2,0),(0,2))


def count(alpha, samples):
    # Odd denominator: no exact half-integer ties.
    return round(Fraction(alpha*samples,255))


def color_at(mem, plane, x=0, y=0):
    return struct.unpack("<I",mem.read(VRAM_BASE+SOURCE+plane*SIZE+(y*64+x)*4,4))[0]


def depth_at(mem, plane, x=0, y=0):
    return struct.unpack("<II",mem.read(VRAM_BASE+DS+plane*DS_SIZE+(y*64+x)*8,8))


def install(mem,gpu,alpha):
    color = (alpha<<24)|0x403020
    mem.write(VRAM_BASE+TEX,struct.pack("<II",color,color))
    mem.write(VRAM_BASE+VERT,vertex_bytes(tuple((x,y,3,0,0,256) for x,y in XY)))
    mem.write(VRAM_BASE+INDEX,struct.pack("<3I",0,1,2))
    mem.write(VRAM_BASE+INST,instances_bytes(((0,0,1),)))
    assert gpu.set_texture_array(TEX,1,1,1,0,2)
    assert gpu.set_alpha_state(7,0)
    assert gpu.set_depth_state(7,1)
    assert gpu.set_stencil_state(1,7,0,255,255,0,0,3)
    return color


def draw(mem,gpu,samples,path,color):
    if path == 0:
        return gpu.draw_multisample_triangle(SOURCE,samples,0,0,2,0,0,2,color)
    if path == 1:
        return gpu.draw_multisample_triangle_z(SOURCE,DS,samples,0,0,3,2,0,3,0,2,3,color)
    if path == 2:
        return gpu.draw_multisample_textured_triangle(SOURCE,DS,samples,VERT,0)
    if path == 3:
        return gpu.draw_multisample_textured_indexed(SOURCE,DS,samples,VERT,INDEX,3,0)
    if path == 4:
        return gpu.draw_multisample_textured_array_instanced(SOURCE,DS,samples,VERT,INDEX,3,INST,1,0)
    mem.write(VRAM_BASE+VERT,b"".join(struct.pack("<iiII",x,y,3,color) for x,y in XY))
    return gpu.draw_multisample_shaded_indexed(SOURCE,DS,samples,VERT,INDEX,3)


class MultisampleCoverageTests(unittest.TestCase):
    def test_every_alpha_level_and_seeded_masks_for_all_sample_counts(self):
        mem=memory();gpu=GpuDevice(mem);rng=random.Random(72001)
        for samples in (2,4,8):
            for alpha in range(256):
                mask=rng.randrange(256)
                self.assertTrue(gpu.set_multisample_coverage(mask,1))
                color=(alpha<<24)|0xffffff
                for plane in range(samples):
                    mem.write(VRAM_BASE+SOURCE+plane*SIZE,bytes(4))
                self.assertTrue(draw(mem,gpu,samples,0,color))
                for plane in range(samples):
                    self.assertEqual(color_at(mem,plane),
                                     color if (mask>>plane)&1 and plane<count(alpha,samples) else 0)

    def test_all_six_draw_routes_and_full_surface_preservation(self):
        rng=random.Random(72191)
        for samples in (2,4,8):
            for path in range(6):
                for alpha,mask,enable in ((0,255,1),(255,0,1),(96,0x55,1),
                                          (192,0xaa,1),(37,0xf2,0)):
                    initial=rng.randbytes(samples*SIZE)
                    initial_ds=struct.pack("<II",DEPTH_MAX,15)*(samples*PIXELS)
                    mem=memory();gpu=GpuDevice(mem)
                    color=install(mem,gpu,alpha)
                    mem.write(VRAM_BASE+SOURCE,initial);mem.write(VRAM_BASE+DS,initial_ds)
                    self.assertTrue(draw(mem,gpu,samples,path,color))
                    full,full_ds=surfaces(mem,samples)
                    mem.write(VRAM_BASE+SOURCE,initial);mem.write(VRAM_BASE+DS,initial_ds)
                    self.assertTrue(gpu.set_multisample_coverage(mask,enable))
                    self.assertTrue(draw(mem,gpu,samples,path,color))
                    eligible=[bool(mask&(1<<i)) and (not enable or i<count(alpha,samples))
                              for i in range(samples)]
                    expected=b"".join((full if keep else initial)[i*SIZE:(i+1)*SIZE]
                                       for i,keep in enumerate(eligible))
                    expected_ds=b"".join((full_ds if keep else initial_ds)[i*DS_SIZE:(i+1)*DS_SIZE]
                                          for i,keep in enumerate(eligible))
                    self.assertEqual(surfaces(mem,samples),(expected,expected_ds),
                                     (samples,path,alpha,mask,enable))

    def test_interpolated_alpha_controls_stencil_even_without_color_writes(self):
        verts=((0,0,4,0),(5,0,4,255),(0,5,4,128))
        for samples,positions in POSITIONS.items():
            for winding in (verts,verts[::-1]):
                mem=memory();gpu=GpuDevice(mem)
                mem.write(VRAM_BASE+VERT,b"".join(struct.pack("<iiII",x,y,z,(a<<24)|0xffffff)
                                                 for x,y,z,a in winding))
                mem.write(VRAM_BASE+INDEX,struct.pack("<3I",0,1,2))
                gpu.set_alpha_state(6,60) # >= independently of coverage
                gpu.set_color_mask(0)
                gpu.set_stencil_state(1,7,0,255,255,0,0,3)
                gpu.set_stencil_face(1,1,7,0,255,255,0,0,3)
                gpu.clear_multisample_depth_stencil(DS,samples,DEPTH_MAX,7)
                gpu.set_multisample_coverage(0xad,1)
                self.assertTrue(gpu.draw_multisample_shaded_indexed(SOURCE,DS,samples,VERT,INDEX,3))
                xy=tuple(v[:2] for v in verts)
                a,b,c=[(8*x,8*y) for x,y in xy]; den=determinant(a,b,c)
                for plane,pos in enumerate(positions):
                    for y in range(6):
                        for x in range(6):
                            eligible=False
                            if coverage(xy,pos,x,y,0):
                                p=(8*x+pos[0],8*y+pos[1])
                                alpha=int(Fraction(sum(n*v[3] for n,v in zip(
                                    (determinant(p,b,c),determinant(a,p,c),determinant(a,b,p)),verts)),
                                    den)+Fraction(1,2))
                                eligible=alpha>=60 and bool(0xad&(1<<plane)) and plane<count(alpha,samples)
                            self.assertEqual(depth_at(mem,plane,x,y),(4,8) if eligible else (DEPTH_MAX,7))
                self.assertEqual(mem.read(VRAM_BASE+SOURCE,samples*SIZE),bytes(samples*SIZE))

    def test_texture_tint_alpha_precedes_blend_and_depth_failure(self):
        mem=memory();gpu=GpuDevice(mem)
        # 128 times 128 / 255 -> 64, two of eight samples; if the raw
        # texture/tint alpha or blended alpha were used, four or more pass.
        mem.write(VRAM_BASE+TEX,struct.pack("<I",0x80ffffff))
        mem.write(VRAM_BASE+VERT,vertex_bytes(tuple((x,y,3,0,0,256,0x80ffffff) for x,y in XY)))
        self.assertTrue(gpu.set_texture(TEX,1,1))
        gpu.set_multisample_coverage(255,1)
        gpu.set_depth_state(1,1)
        gpu.set_stencil_state(1,7,0,255,255,0,3,2) # fail increment, pass replace
        gpu.clear_multisample_depth_stencil(DS,8,2,9)
        mem.write(VRAM_BASE+SOURCE,struct.pack("<I",0xff000000)*(8*PIXELS))
        gpu.set_blend(1)
        self.assertTrue(gpu.draw_multisample_textured_triangle(SOURCE,DS,8,VERT,1))
        for i in range(8):
            self.assertEqual(depth_at(mem,i),(2,10 if i<2 else 9))
            self.assertEqual(color_at(mem,i),0xff000000)
        gpu.clear_multisample_depth_stencil(DS,8,DEPTH_MAX,9)
        self.assertTrue(gpu.draw_multisample_textured_triangle(SOURCE,DS,8,VERT,1))
        for i in range(8):
            self.assertEqual(depth_at(mem,i),(3,0) if i<2 else (DEPTH_MAX,9))
            self.assertEqual(color_at(mem,i)!=0xff000000,i<2)

    def test_mask_does_not_change_ordinary_draw_clear_resolve_or_validation(self):
        mem=memory();gpu=GpuDevice(mem)
        self.assertTrue(gpu.set_multisample_coverage(0,1))
        gpu.draw_triangle(0,0,2,0,0,2,0)
        gpu.draw_triangle(0,0,2,0,0,2,0x11223344)
        self.assertEqual(gpu.pixel(0,0),0x11223344)
        self.assertTrue(gpu.clear_multisample_depth_stencil(DS,4,77,6))
        for i in range(4):
            self.assertEqual(depth_at(mem,i),(77,6))
            mem.write(VRAM_BASE+SOURCE+i*SIZE,struct.pack("<I",i*4))
        self.assertTrue(gpu.resolve_color_rect(SOURCE,4,0,0,0,0,1,1))
        self.assertEqual(gpu.pixel(0,0),6)
        mem.write(VRAM_BASE+DS+4*DS_SIZE-4,struct.pack("<I",256))
        before=surfaces(mem,4)
        self.assertFalse(draw(mem,gpu,4,1,0xffffffff))
        self.assertEqual(surfaces(mem,4),before)
        self.assertFalse(gpu.draw_multisample_triangle(SOURCE+1,4,0,0,2,0,0,2,0xffffffff))
        for mask,alpha in ((256,0),(-1,0),(1,2),(True,0),(1,False),(1,1.0)):
            self.assertFalse(gpu.set_multisample_coverage(mask,alpha))
            self.assertEqual((gpu.sample_mask,gpu.alpha_to_coverage),(0,True))

    def test_split_ring_and_rejected_state_are_not_consumed(self):
        mem=memory();gpu=GpuDevice(mem)
        ring=CommandRing(gpu,COMMANDS,8)
        ring.read_pointer=ring.write_pointer=6
        for j,word in enumerate((CMD_SET_MULTISAMPLE_COVERAGE,0x5a,2)):
            write_commands(mem,[word],COMMANDS+((6+j)%8)*4)
            ring.write_pointer=(7+j)%8
            self.assertEqual(ring.doorbell(),0)
            self.assertEqual(ring.read_pointer,6)
            self.assertEqual((gpu.sample_mask,gpu.alpha_to_coverage),(255,False))
        write_commands(mem,[1],COMMANDS)
        self.assertEqual(ring.doorbell(),1)
        self.assertEqual(ring.read_pointer,1)
        self.assertEqual((gpu.sample_mask,gpu.alpha_to_coverage),(0x5a,True))
        write_commands(mem,[CMD_SET_MULTISAMPLE_COVERAGE,256,0],COMMANDS+4)
        self.assertEqual(gpu.submit(COMMANDS+4,3),0)
        self.assertEqual((gpu.sample_mask,gpu.alpha_to_coverage),(0x5a,True))

    def test_guest_mask_alpha_and_resolve_all_engines(self):
        packet=[CMD_CLEAR_MULTISAMPLE_DEPTH_STENCIL,DS,4,DEPTH_MAX,0,
                CMD_SET_MULTISAMPLE_COVERAGE,0b1010,1,
                CMD_DRAW_MULTISAMPLE_TRIANGLE_Z,SOURCE,DS,4,0,0,3,2,0,3,0,2,3,0x80ffffff,
                CMD_RESOLVE_COLOR_RECT,SOURCE,4,0,0,7,8,1,1,CMD_FENCE,72,CMD_END]
        image=parse_pe(make_gpu_pe(packet))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,72)
                self.assertEqual(cpu.gpu.pixel(7,8),0x20404040)
                self.assertEqual([depth_at(cpu.memory,i) for i in range(4)],
                                 [(DEPTH_MAX,0),(3,0),(DEPTH_MAX,0),(DEPTH_MAX,0)])
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
