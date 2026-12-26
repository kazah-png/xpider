"""Stored-depth bounds are independent of incoming depth and stencil outcomes."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests import test_gpu
from tests.test_gpu import make_gpu_pe
from tests.test_gpu_multisample_coverage import install, draw
from tests.test_gpu_multisample_depth import DS, DS_SIZE, PIXELS
from tests.test_gpu_multisample_indexed import surfaces
from tests.test_gpu_multisample_shaded_instances import INST as SH_INST, instance_bytes
from tests.test_gpu_multisample_texture import VERT, INDEX, TEX, vertex_bytes
from tests.test_gpu_resolve import SIZE, SOURCE, memory
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_SET_DEPTH_BOUNDS, CMD_CLEAR_DEPTH, CMD_DRAW_TRIANGLE_Z,
    CMD_FENCE, CMD_END, DEPTH_MAX, GpuDevice, TOPOLOGY_LINES,
    TOPOLOGY_POINTS, VRAM_BASE,
)
from xpider_emu.pe_runner import create_pe_cpu

COLOR = 0xff443322
BACKGROUND = 0xff090807


def tri(gpu, depth, color=COLOR):
    gpu.draw_triangle_z(0,0,depth,4,0,depth,0,4,depth,color)


def draw_path(mem,gpu,samples,path,color):
    if path < 6:
        return draw(mem,gpu,samples,path,color)
    if path == 6:
        mem.write(VRAM_BASE+VERT,b"".join(struct.pack("<iiII",x,y,3,color)
                                          for x,y in ((0,0),(2,0),(0,2))))
        mem.write(VRAM_BASE+SH_INST,instance_bytes(((0,0),)))
        return gpu.draw_multisample_shaded_instanced(SOURCE,DS,samples,VERT,INDEX,3,SH_INST,1)
    gpu.set_primitive_topology(TOPOLOGY_LINES if path == 7 else TOPOLOGY_POINTS,0)
    if path == 7:
        mem.write(VRAM_BASE+VERT,b"".join(struct.pack("<iiII",x,y,3,color)
                                          for x,y in ((0,0),(2,2))))
        return gpu.draw_multisample_shaded_points_lines(SOURCE,DS,samples,VERT,INDEX,2)
    return gpu.draw_multisample_textured_points_lines(SOURCE,DS,samples,VERT,INDEX,3,0)


class DepthBoundsTests(unittest.TestCase):
    def test_inclusive_stored_boundaries_and_new_depth_not_retested(self):
        for lo,hi in ((0,0),(0,DEPTH_MAX),(10,20),(DEPTH_MAX,DEPTH_MAX)):
            for stored in (0,1,9,10,15,20,21,DEPTH_MAX-1,DEPTH_MAX):
                mem=memory();gpu=GpuDevice(mem)
                gpu.clear(BACKGROUND);gpu.clear_depth(stored)
                gpu.set_depth_state(7,1)
                self.assertTrue(gpu.set_depth_bounds(1,lo,hi))
                # Incoming depth is always far outside the singleton bounds.
                incoming=0 if lo else DEPTH_MAX
                tri(gpu,incoming)
                passed=lo<=stored<=hi
                self.assertEqual((gpu.pixel(0,0),gpu.depth[0]),
                                 (COLOR,incoming) if passed else (BACKGROUND,stored))
                self.assertEqual((gpu.pixel(63,63),gpu.depth[-1]),(BACKGROUND,stored))

    def test_gate_precedes_front_back_stencil_and_depth_fail(self):
        for reverse in (False,True):
            for comparison,stencil_comparison,operation in ((7,0,2),(0,7,3),(7,7,4)):
                mem=memory();gpu=GpuDevice(mem)
                gpu.clear(BACKGROUND);gpu.clear_depth(40);gpu.clear_stencil(20)
                gpu.set_depth_state(comparison,1)
                # Front/back state deliberately different; a failed bounds
                # test is neither a stencil failure nor a depth failure.
                gpu.set_stencil_face(int(reverse),1,stencil_comparison,11,255,255,2,3,4)
                gpu.set_stencil_face(1-int(reverse),1,7,99,255,255,2,2,2)
                gpu.set_depth_bounds(1,41,60)
                def draw_tri():
                    if reverse:
                        gpu.draw_triangle_z(0,0,9,0,4,9,4,0,9,COLOR)
                    else:
                        tri(gpu,9)
                draw_tri()
                self.assertEqual((gpu.pixel(0,0),gpu.depth[0],gpu.stencil[0]),
                                 (BACKGROUND,40,20))
                gpu.set_depth_bounds(1,40,40)
                draw_tri()
                expected={2:(BACKGROUND,40,11),3:(BACKGROUND,40,21),4:(COLOR,9,19)}[operation]
                self.assertEqual((gpu.pixel(0,0),gpu.depth[0],gpu.stencil[0]),expected)

    def test_every_sample_route_full_surfaces_against_stored_depth_gate(self):
        rng=random.Random(0x77de97)
        for samples in (2,4,8):
            for path in range(9):
                for lo,hi in ((5,10),(10,10),(0,DEPTH_MAX)):
                    mem=memory();gpu=GpuDevice(mem)
                    color=install(mem,gpu,255)
                    initial=rng.randbytes(samples*SIZE)
                    prior=[(rng.choice((0,4,5,7,10,11,DEPTH_MAX)),rng.randrange(256))
                           for _ in range(samples*PIXELS)]
                    initial_ds=b"".join(struct.pack("<II",*item) for item in prior)
                    # Keep incoming depth outside the interval but enable depth
                    # writes even when stored depth is smaller.
                    gpu.set_depth_state(7,1)
                    gpu.set_stencil_state(1,7,0,255,255,2,3,3)
                    mem.write(VRAM_BASE+SOURCE,initial);mem.write(VRAM_BASE+DS,initial_ds)
                    self.assertTrue(draw_path(mem,gpu,samples,path,color))
                    full,full_ds=surfaces(mem,samples)
                    mem.write(VRAM_BASE+SOURCE,initial);mem.write(VRAM_BASE+DS,initial_ds)
                    gpu.set_depth_bounds(1,lo,hi)
                    self.assertTrue(draw_path(mem,gpu,samples,path,color))
                    # The new stage's expected effect is exclusively gating
                    # the original per-pixel/per-plane depth-bearing writes.
                    expected=bytearray(initial);expected_ds=bytearray(initial_ds)
                    for i,(stored,_) in enumerate(prior):
                        if path==0 or lo<=stored<=hi:
                            expected[4*i:4*i+4]=full[4*i:4*i+4]
                            expected_ds[8*i:8*i+8]=full_ds[8*i:8*i+8]
                    out,ds=surfaces(mem,samples)
                    self.assertTrue(out==expected and ds==expected_ds,(samples,path,lo,hi))
                    self.assertEqual(gpu.depth,[DEPTH_MAX]*PIXELS)

    def test_ordinary_affine_and_textured_gate_with_alpha_and_stencil(self):
        for textured in (False,True):
            for stencil in (0,1):
                mem=memory();gpu=GpuDevice(mem)
                gpu.set_depth_state(7,1)
                gpu.set_stencil_state(stencil,7,0,255,255,0,0,3)
                gpu.set_alpha_state(6,128)
                gpu.clear(BACKGROUND);gpu.clear_depth(40);gpu.clear_stencil(7)
                gpu.set_depth_bounds(1,41,42)
                mem.write(VRAM_BASE+INDEX,struct.pack("<3I",0,1,2))
                xy=((0,0),(4,0),(0,4))
                if textured:
                    self.assertTrue(gpu.set_texture(TEX,1,1))
                    mem.write(VRAM_BASE+VERT,vertex_bytes(tuple((x,y,3,0,0,256) for x,y in xy)))
                def emit(color):
                    if textured:
                        mem.write(VRAM_BASE+TEX,struct.pack("<I",color))
                        return gpu.draw_textured_triangles(VERT,INDEX,3)
                    mem.write(VRAM_BASE+VERT,b"".join(struct.pack("<iiII",x,y,3,color) for x,y in xy))
                    return gpu.draw_indexed_shaded(VERT,INDEX,3)
                self.assertTrue(emit(COLOR))
                self.assertEqual((gpu.pixel(0,0),gpu.depth[0],gpu.stencil[0]),(BACKGROUND,40,7))
                gpu.set_depth_bounds(1,40,40)
                self.assertTrue(emit(0x00332211))
                self.assertEqual((gpu.pixel(0,0),gpu.depth[0],gpu.stencil[0]),(BACKGROUND,40,7))
                self.assertTrue(emit(COLOR))
                self.assertEqual((gpu.pixel(0,0),gpu.depth[0],gpu.stencil[0]),(COLOR,3,7+stencil))

    def test_multisample_retests_updated_depth_between_instances(self):
        mem=memory();gpu=GpuDevice(mem)
        verts=((0,0,3,COLOR),(2,0,3,COLOR),(0,2,3,COLOR))
        mem.write(VRAM_BASE+VERT,b"".join(struct.pack("<iiII",*v) for v in verts))
        mem.write(VRAM_BASE+INDEX,struct.pack("<3I",0,1,2))
        mem.write(VRAM_BASE+SH_INST,instance_bytes(((0,0),(0,0))))
        gpu.set_depth_state(7,1)
        gpu.set_stencil_state(1,7,0,255,255,2,2,3)
        gpu.set_depth_bounds(1,9,9)
        for samples in (2,4,8):
            for write in (0,1):
                gpu.set_depth_state(7,write)
                gpu.clear_multisample_depth_stencil(DS,samples,9,4)
                self.assertTrue(gpu.draw_multisample_shaded_instanced(
                    SOURCE,DS,samples,VERT,INDEX,3,SH_INST,2))
                for plane in range(samples):
                    at=VRAM_BASE+DS+plane*DS_SIZE
                    self.assertEqual(struct.unpack("<II",mem.read(at,8)),
                                     (3,5) if write else (9,6))

    def test_validation_clear_switch_and_non_depth_routes(self):
        mem=memory();gpu=GpuDevice(mem)
        self.assertIsNone(gpu.depth_bounds)
        gpu.set_depth_bounds(1,5,6)
        for args in ((2,0,1),(True,0,1),(1,True,1),(1,0,False),(1,7,6),
                     (1,-1,2),(1,0,DEPTH_MAX+1),(1,0,1.0),(0,7,6)):
            self.assertFalse(gpu.set_depth_bounds(*args))
            self.assertEqual(gpu.depth_bounds,(5,6))
        gpu.clear_depth(55);gpu.clear_stencil(12);gpu.clear(BACKGROUND)
        gpu.draw_triangle(0,0,4,0,0,4,COLOR)
        self.assertEqual((gpu.pixel(0,0),gpu.depth[0],gpu.stencil[0]),(COLOR,55,12))
        gpu.set_depth_stencil_attachment(1)
        gpu.clear_depth(5);gpu.set_depth_state(7,1)
        gpu.clear(BACKGROUND);tri(gpu,3)
        self.assertEqual((gpu.pixel(0,0),gpu.depth[0]),(COLOR,3))
        gpu.set_depth_stencil_attachment(0);gpu.clear(BACKGROUND);tri(gpu,3)
        self.assertEqual((gpu.pixel(0,0),gpu.depth[0]),(BACKGROUND,55))
        gpu.set_depth_bounds(0,0,DEPTH_MAX);tri(gpu,3)
        self.assertEqual((gpu.pixel(0,0),gpu.depth[0]),(COLOR,3))
        self.assertIsNone(gpu.depth_bounds)
        gpu.set_depth_bounds(1,0,0)
        gpu.clear_multisample_depth_stencil(DS,2,9,7)
        mem.write(VRAM_BASE+DS+2*DS_SIZE-4,struct.pack("<I",256))
        before=surfaces(mem,2)
        self.assertFalse(gpu.draw_multisample_triangle_z(SOURCE,DS,2,0,0,3,2,0,3,0,2,3,COLOR))
        self.assertTrue(surfaces(mem,2)==before)

    def test_wrapped_ring_waits_for_complete_range(self):
        helper=test_gpu.GpuRingTests()
        mem,gpu,rings,api=helper.build(8)
        handle=api["gpu.dll","CreateRing"](helper.RING,8)
        ring=rings[0];ring.read_pointer=ring.write_pointer=6
        helper.write(mem,ring,6,[CMD_SET_DEPTH_BOUNDS,1])
        helper.write(mem,ring,0,[7])
        ring.write_pointer=1
        self.assertEqual(api["gpu.dll","RingDoorbell"](handle),0)
        self.assertIsNone(gpu.depth_bounds)
        helper.write(mem,ring,1,[9]);ring.write_pointer=2
        self.assertEqual(api["gpu.dll","RingDoorbell"](handle),1)
        self.assertEqual((ring.read_pointer,gpu.depth_bounds),(2,(7,9)))

    def test_guest_draw_selects_stored_depth_and_disables_bounds(self):
        def command(z,color,x=0):
            return [CMD_DRAW_TRIANGLE_Z,x,0,z,x+4,0,z,x,4,z,color]
        commands=([CMD_CLEAR_DEPTH,40,CMD_SET_DEPTH_BOUNDS,1,40,40]
                  +command(10,COLOR)+command(5,0xff00ff00)
                  +[CMD_SET_DEPTH_BOUNDS,0,0,DEPTH_MAX]+command(1,0xff010203,4)
                  +[CMD_FENCE,77,CMD_END])
        image=parse_pe(make_gpu_pe(commands))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,77)
                self.assertEqual((cpu.gpu.pixel(0,0),cpu.gpu.depth[0]),(COLOR,10))
                self.assertEqual((cpu.gpu.pixel(4,0),cpu.gpu.depth[4]),(0xff010203,1))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
