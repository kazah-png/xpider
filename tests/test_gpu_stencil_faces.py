"""Independent front/back stencil state on the bounded fragment pipeline."""
import itertools
import operator
import random
import struct
import unittest

from pe_loader import parse_pe
from tests import test_gpu
from tests.test_gpu import (make_memory, make_gpu_pe, put_indices, write_commands,
                            BUFFER, TEXTURE_ADDRESS, TEXTURE_OFFSET,
                            VERTEX_OFFSET, INDEX_OFFSET)
from tests.test_gpu_geometry import put_index_buffer
from xpider_emu.gpu import (GpuDevice, VRAM_BASE, DEPTH_MAX, CMD_DRAW_TRIANGLE_Z,
                            CMD_END, CMD_FENCE)
from xpider_emu.pe_runner import create_pe_cpu

FACE = 53
RED, BLUE = 0xff0000ff, 0xffff0000
WHITE = 0xffffffff


def oracle(state, old, incoming, depth):
    enabled, compare, ref, read_mask, write_mask, fail, depth_fail, passed = state
    depth_ok = incoming < depth
    if not enabled:
        return old, depth_ok
    predicate = (lambda a,b: False, operator.lt, operator.eq, operator.le,
                 operator.gt, operator.ne, operator.ge, lambda a,b: True)[compare]
    stencil_ok = predicate(ref & read_mask, old & read_mask)
    op = passed if stencil_ok and depth_ok else depth_fail if stencil_ok else fail
    values = (old, 0, ref, min(255,old+1), max(0,old-1), 255-old,
              (old+1)%256, (old-1)%256)
    value = sum((values[op] if write_mask & (1<<bit) else old) & (1<<bit)
                for bit in range(8))
    return value, stencil_ok and depth_ok


class StencilFaceTests(unittest.TestCase):
    def make(self):
        memory = make_memory()
        gpu = GpuDevice(memory)
        memory.write(TEXTURE_ADDRESS,struct.pack("<I",WHITE))
        self.assertTrue(gpu.set_texture(TEXTURE_OFFSET,1,1))
        put_indices(memory,INDEX_OFFSET,[0,1,2])
        return memory,gpu

    def draw(self,memory,gpu,vertices,path,color=RED):
        if path=="solid":
            gpu.draw_triangle_z(*(v for row in vertices for v in row),color)
            return
        if path=="color":
            fmt,rows,fn = "<iiII",[(*v,color) for v in vertices],gpu.draw_indexed_shaded
        elif path=="textured":
            memory.write(TEXTURE_ADDRESS,struct.pack("<I",color))
            fmt,rows,fn = "<iiIiiI",[(*v,0,0,256) for v in vertices],gpu.draw_textured_triangles
        else:
            memory.write(TEXTURE_ADDRESS,struct.pack("<I",WHITE))
            fmt,rows,fn = "<iiIiiII",[(*v,0,0,256,color) for v in vertices],gpu.draw_textured_shaded
        memory.write(VRAM_BASE+VERTEX_OFFSET,b"".join(struct.pack(fmt,*v) for v in rows))
        put_indices(memory,INDEX_OFFSET,list(range(len(rows))))
        self.assertTrue(fn(VERTEX_OFFSET,INDEX_OFFSET,len(rows)))

    def test_seeded_independent_face_states_all_fragment_paths(self):
        rng = random.Random(0x53)
        paths = ("solid","color","textured","modulated")
        memory,gpu = self.make()
        for compare in range(8):
            for op in range(8):
                for _ in range(3):
                    front = (1,compare,rng.randrange(256),rng.randrange(256),rng.randrange(256),
                             op,(op+1)%8,(op+2)%8)
                    back = (1,7-compare,rng.randrange(256),rng.randrange(256),rng.randrange(256),
                            (op+3)%8,(op+4)%8,(op+5)%8)
                    self.assertTrue(gpu.set_stencil_face(0,*front))
                    self.assertTrue(gpu.set_stencil_face(1,*back))
                    for depth,old in ((10,0),(30,255),(10,rng.randrange(256))):
                        for face,path in itertools.product((0,1),paths):
                            gpu.clear(0);gpu.clear_depth(20);gpu.clear_stencil(old)
                            vertices = [(0,0,depth),(2,0,depth),(0,2,depth)]
                            if face:
                                vertices[1],vertices[2] = vertices[2],vertices[1]
                            self.draw(memory,gpu,vertices,path)
                            stencil,passed = oracle((front,back)[face],old,depth,20)
                            self.assertEqual((gpu.stencil[0],gpu.depth[0],gpu.pixel(0,0)),
                                             (stencil,depth if passed else 20,RED if passed else 0),
                                             (face,path,front,back,old,depth))
                            self.assertEqual((gpu.stencil[2],gpu.depth[2],gpu.pixel(2,0)),(old,20,0))

    def test_alpha_precedes_active_face_and_disabled_face_early_depth(self):
        memory,gpu = self.make()
        state = (1,7,9,255,255,0,3,2)
        for enabled_face in (0,1):
            gpu.set_stencil_state(0,0,0,0,0,0,0,0)
            self.assertTrue(gpu.set_stencil_face(enabled_face,*state))
            for path,face in itertools.product(("textured","modulated","color"),(0,1)):
                gpu.clear(0);gpu.clear_depth(5);gpu.clear_stencil(12)
                near = [(0,0,3),(2,0,3),(0,2,3)]
                far = [(x,y,7) for x,y,_ in near]
                if face:
                    near.reverse();far.reverse()
                self.draw(memory,gpu,near,path,0x00010203)
                self.assertEqual((gpu.stencil[0],gpu.depth[0],gpu.pixel(0,0)),(12,5,0))
                self.draw(memory,gpu,far,path,BLUE)
                self.assertEqual((gpu.stencil[0],gpu.depth[0],gpu.pixel(0,0)),
                                 (13 if face==enabled_face else 12,5,0))
                self.draw(memory,gpu,near,path,RED)
                self.assertEqual((gpu.stencil[0],gpu.depth[0],gpu.pixel(0,0)),
                                 (9 if face==enabled_face else 12,3,RED))

    def test_cull_and_attachment_persistence(self):
        memory,gpu = self.make()
        gpu.set_stencil_face(0,1,7,4,255,255,0,0,2)
        gpu.set_stencil_face(1,1,7,8,255,255,0,0,2)
        gpu.set_depth_state(7,1)
        front=[(0,0,5),(2,0,5),(0,2,5)]
        back=front[::-1]
        gpu.set_cull(1)
        self.draw(memory,gpu,back,"solid")
        self.assertEqual((gpu.stencil[0],gpu.depth[0]),(0,DEPTH_MAX))
        self.draw(memory,gpu,front,"solid")
        self.assertEqual(gpu.stencil[0],4)
        gpu.set_depth_stencil_attachment(1)
        gpu.set_cull(2)
        self.draw(memory,gpu,front,"modulated")
        self.assertEqual(gpu.stencil[0],0)
        self.draw(memory,gpu,back,"modulated")
        self.assertEqual(gpu.stencil[0],8)
        gpu.set_depth_stencil_attachment(0)
        self.assertEqual(gpu.stencil[0],4)
        self.draw(memory,gpu,back,"modulated")
        self.assertEqual(gpu.stencil[0],8)

    def test_strip_parity_and_restart_preserve_assembled_face(self):
        memory,gpu = self.make()
        gpu.set_stencil_face(0,1,7,0,255,255,0,0,3)
        gpu.set_stencil_face(1,1,7,0,255,255,0,0,4)
        gpu.set_depth_state(7,1)
        gpu.set_primitive_topology(1,1)
        # Second rectangle's first triangle is back facing. Restart resets parity.
        vertices=[(0,0),(4,0),(0,4),(4,4),(6,0),(6,4),(10,0),(10,4)]
        rows=[(x,y,5,RED) for x,y in vertices]
        memory.write(VRAM_BASE+VERTEX_OFFSET,b"".join(struct.pack("<iiII",*v) for v in rows))
        for width in (2,4):
            gpu.clear(0);gpu.clear_stencil(20)
            gpu.set_index_format(width)
            indices=[0,1,2,3,2**(8*width)-1,4,5,6,7]
            put_index_buffer(memory,width,indices)
            self.assertTrue(gpu.draw_indexed_shaded(VERTEX_OFFSET,INDEX_OFFSET,len(indices)))
            for y in range(5):
                for x in range(11):
                    expected=21 if y<4 and x<4 else 19 if y<4 and 6<=x<10 else 20
                    self.assertEqual(gpu.stencil[y*64+x],expected,(width,x,y))

    def test_points_lines_front_state_and_nondepth_draws_unchanged(self):
        memory,gpu = self.make()
        gpu.set_stencil_face(0,1,7,12,255,255,0,0,2)
        gpu.set_stencil_face(1,1,0,99,255,255,2,0,0)
        gpu.set_depth_state(7,1)
        gpu.set_primitive_topology(2,0)
        self.draw(memory,gpu,[(0,0,5)],"color")
        self.assertEqual((gpu.stencil[0],gpu.pixel(0,0)),(12,RED))
        gpu.set_primitive_topology(3,0)
        self.draw(memory,gpu,[(0,1,8),(2,1,8)],"modulated")
        self.assertEqual(list(gpu.stencil[64:67]),[12]*3)
        gpu.draw_triangle(0,2,2,2,0,4,BLUE)
        gpu.draw_shaded_triangle(3,2,BLUE,5,2,BLUE,3,4,BLUE)
        self.assertTrue(gpu.draw_textured_quad(0,4,2,2))
        self.assertEqual((gpu.stencil[128],gpu.stencil[131],gpu.stencil[256]),(0,0,0))
        self.assertEqual((gpu.depth[128],gpu.pixel(0,2)),(DEPTH_MAX,BLUE))

    def test_invalid_face_fields_atomic_legacy_reset_and_ring_wrap(self):
        memory,gpu = self.make()
        gpu.set_stencil_face(0,1,7,4,255,255,0,0,2)
        gpu.set_stencil_face(1,1,7,8,255,255,0,0,2)
        for index,bad in ((0,2),(1,2),(2,8),(3,256),(4,256),(5,256),(6,8),(7,8),(8,8)):
            for value in (bad,-1,True,1.0):
                args=[1,1,7,16,255,255,0,0,2]
                args[index]=value
                self.assertFalse(gpu.set_stencil_face(*args))
        gpu.set_depth_state(7,1)
        front=[(0,0,5),(2,0,5),(0,2,5)]
        for face,vertices in ((0,front),(1,front[::-1])):
            self.draw(memory,gpu,vertices,"solid")
            self.assertEqual(gpu.stencil[0],(4,8)[face])
        gpu.set_stencil_state(1,7,33,255,255,0,0,2)
        for vertices in (front,front[::-1]):
            self.draw(memory,gpu,vertices,"solid")
            self.assertEqual(gpu.stencil[0],33)
        helper=test_gpu.GpuRingTests()
        memory,gpu,rings,services=helper.build(16)
        handle=services["gpu.dll","CreateRing"](helper.RING,16)
        ring=rings[0]
        ring.read_pointer=ring.write_pointer=14
        command=[FACE,1,1,7,44,255,255,0,0,2]
        helper.write(memory,ring,14,command[:5])
        ring.write_pointer=3
        self.assertEqual(services["gpu.dll","RingDoorbell"](handle),0)
        self.assertEqual(ring.read_pointer,14)
        helper.write(memory,ring,3,command[5:])
        ring.write_pointer=8
        self.assertEqual(services["gpu.dll","RingDoorbell"](handle),1)
        gpu.draw_triangle_z(0,0,1,0,2,1,2,0,1,RED)
        self.assertEqual(gpu.stencil[0],44)

    def test_actual_guest_sets_both_faces(self):
        # A PE with compact commands and two opposite-winding triangles.
        commands=[FACE,0,1,7,13,255,255,0,0,2,
                  FACE,1,1,7,27,255,255,0,0,2,
                  CMD_DRAW_TRIANGLE_Z,0,0,5,2,0,5,0,2,5,RED,
                  CMD_DRAW_TRIANGLE_Z,4,0,7,4,2,7,6,0,7,BLUE,
                  CMD_FENCE,73,CMD_END]
        cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,gpu=True)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"],1)
        self.assertEqual(cpu.gpu.fence,73)
        self.assertEqual((cpu.gpu.stencil[0],cpu.gpu.stencil[4]),(13,27))
        self.assertEqual((cpu.gpu.depth[0],cpu.gpu.depth[4]),(5,7))
        self.assertEqual((cpu.gpu.pixel(0,0),cpu.gpu.pixel(4,0)),(RED,BLUE))
