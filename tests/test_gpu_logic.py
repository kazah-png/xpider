"""Synthetic RGBA truth-table operations share the fragment output stage."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests import test_gpu
from tests.test_gpu import (make_memory, make_gpu_pe, put_indices, put_vertices,
                            write_texels, TEXTURE_OFFSET, TEXTURE_ADDRESS,
                            VERTEX_OFFSET, INDEX_OFFSET)
from tests.test_gpu_indexed_color import put as put_color
from xpider_emu.gpu import (GpuDevice, BLEND_LOGIC, CMD_SET_LOGIC_OP, CMD_CLEAR,
                            CMD_SET_TEXTURE, CMD_DRAW_TEXTURED_QUAD, CMD_END,
                            DEPTH_MAX, VRAM_BASE, FRAMEBUFFER_BYTES)
from xpider_emu.pe_runner import create_pe_cpu


def reference(table, src, dst, mask=15):
    result=0
    for bit in range(32):
        s=(src>>bit)&1
        d=(dst>>bit)&1
        value=(table>>(2*s+d))&1 if mask & (1<<(bit//8)) else d
        result |= value << bit
    return result


class LogicTests(unittest.TestCase):
    def make(self):
        memory=make_memory()
        gpu=GpuDevice(memory)
        gpu.set_texture(TEXTURE_OFFSET,1,1)
        gpu.set_primitive_topology(2,0)
        gpu.set_depth_state(7,1)
        gpu.set_alpha_state(7,0)
        put_indices(memory,INDEX_OFFSET,[0])
        return memory,gpu

    def test_all_tables_channel_masks_and_four_fragment_paths(self):
        mem,gpu=self.make()
        rng=random.Random(541)
        pairs=[(0,0xffffffff),(0xffffffff,0),(0x55555555,0xaaaaaaaa),
               (rng.getrandbits(32),rng.getrandbits(32))]
        for table in range(16):
            self.assertTrue(gpu.set_logic_op(table))
            for channels in range(16):
                gpu.set_color_mask(channels)
                for src,dst in pairs:
                    write_texels(mem,TEXTURE_ADDRESS,1,1,[src])
                    for path in range(4):
                        mem.write(VRAM_BASE,struct.pack("<I",dst))
                        gpu.depth[0]=DEPTH_MAX
                        if path==0:
                            self.assertTrue(gpu.draw_textured_quad(0,0,1,1))
                        elif path==1:
                            put_vertices(mem,VERTEX_OFFSET,[(0,0,7,0,0,256)])
                            self.assertTrue(gpu.draw_textured_triangles(VERTEX_OFFSET,INDEX_OFFSET,1))
                        elif path==2:
                            put_color(mem,[(0,0,7,src)])
                            self.assertTrue(gpu.draw_indexed_shaded(VERTEX_OFFSET,INDEX_OFFSET,1))
                        else:
                            mem.write(VRAM_BASE+VERTEX_OFFSET,struct.pack("<iiIiiII",
                                                                         0,0,7,0,0,256,0xffffffff))
                            self.assertTrue(gpu.draw_textured_shaded(VERTEX_OFFSET,INDEX_OFFSET,1))
                        self.assertEqual(gpu.pixel(0,0),reference(table,src,dst,channels),
                                         (table,channels,src,dst,path))
                        self.assertEqual(gpu.depth[0],DEPTH_MAX if path==0 else 7)

    def test_alpha_depth_stencil_and_color_mask_order(self):
        mem,gpu=self.make()
        put_indices(mem,INDEX_OFFSET,[0])
        gpu.set_logic_op(15)
        gpu.clear(0x12345678)
        gpu.clear_depth(30)
        gpu.set_depth_state(1,1)
        gpu.set_stencil_state(1,7,9,255,255,0,3,2)
        gpu.set_alpha_state(4,128)
        gpu.set_color_mask(5)
        for color,z,expected in ((0x80000000,10,(0x12345678,30,0)),
                                 (0xff000000,40,(0x12345678,30,1)),
                                 (0xff000000,20,(0x12ff56ff,20,9))):
            put_color(mem,[(0,0,z,color)])
            self.assertTrue(gpu.draw_indexed_shaded(VERTEX_OFFSET,INDEX_OFFSET,1))
            self.assertEqual((gpu.pixel(0,0),gpu.depth[0],gpu.stencil[0]),expected)
        gpu.set_color_mask(0)
        put_color(mem,[(0,0,10,0xff123456)])
        self.assertTrue(gpu.draw_indexed_shaded(VERTEX_OFFSET,INDEX_OFFSET,1))
        self.assertEqual((gpu.pixel(0,0),gpu.depth[0],gpu.stencil[0]),(0x12ff56ff,10,9))

    def test_state_switches_and_rejected_selectors(self):
        mem,gpu=self.make()
        src,dst=0x77553311,0x99aabbcc
        write_texels(mem,TEXTURE_ADDRESS,1,1,[src])
        gpu.set_blend_equation(0,1,1,0,1,1)
        gpu.set_logic_op(6)
        self.assertIsNone(gpu.blend_equation)
        for bad in (-1,16,0xffffffff,True,6.0):
            self.assertFalse(gpu.set_logic_op(bad))
            self.assertEqual((gpu.blend,gpu.logic_op),(BLEND_LOGIC,6))
        for bad in (4,5,16):
            self.assertFalse(gpu.set_blend(bad))
        self.assertFalse(gpu.set_blend_equation(5,0,0,0,0,0))
        mem.write(VRAM_BASE,struct.pack("<I",dst))
        self.assertTrue(gpu.draw_textured_quad(0,0,1,1))
        self.assertEqual(gpu.pixel(0,0),src^dst)
        self.assertTrue(gpu.set_blend(0))
        self.assertIsNone(gpu.logic_op)
        self.assertTrue(gpu.draw_textured_quad(0,0,1,1))
        self.assertEqual(gpu.pixel(0,0),src)
        self.assertTrue(gpu.set_logic_op(0))
        self.assertTrue(gpu.set_blend_equation(0,1,0,0,1,0))
        self.assertIsNone(gpu.logic_op)
        self.assertTrue(gpu.draw_textured_quad(0,0,1,1))
        self.assertEqual(gpu.pixel(0,0),src)

    def test_rebind_and_raw_operations_ignore_logic(self):
        mem,gpu=self.make()
        src,dst=0xff556677,0x12341234
        write_texels(mem,TEXTURE_ADDRESS,1,1,[src])
        gpu.set_logic_op(0)
        gpu.clear(dst)
        gpu.fill_rect(0,0,1,1,src)
        gpu.draw_triangle(2,0,4,0,2,2,src)
        self.assertEqual((gpu.pixel(0,0),gpu.pixel(2,0)),(src,src))
        # Bind a disjoint surface and copy exact bytes despite active logic.
        mem.map(VRAM_BASE+2*FRAMEBUFFER_BYTES,FRAMEBUFFER_BYTES,"rw")
        self.assertTrue(gpu.set_render_target(2*FRAMEBUFFER_BYTES))
        gpu.clear(dst)
        self.assertTrue(gpu.copy_color_rect(0,0,0,0,0,1,1))
        self.assertEqual(gpu.pixel(0,0),src)
        self.assertEqual(gpu.logic_op,0)
        self.assertTrue(gpu.draw_textured_quad(0,0,1,1))
        self.assertEqual(gpu.pixel(0,0),0)
        self.assertEqual(struct.unpack("<I",gpu.present()[:4])[0],src)

    def test_filtered_source_and_scissor(self):
        mem,gpu=self.make()
        gpu.set_texture(TEXTURE_OFFSET,2,1)
        gpu.set_filter(1)
        write_texels(mem,TEXTURE_ADDRESS,2,1,[0x40001450,0xc0a06428])
        gpu.set_logic_op(6)
        gpu.clear(0x12345678)
        gpu.set_scissor(1,0,1,1)
        put_vertices(mem,VERTEX_OFFSET,[(0,0,7,128,0,256),
                                        (1,0,7,128,0,256)])
        put_indices(mem,INDEX_OFFSET,[0,1])
        self.assertTrue(gpu.draw_textured_triangles(VERTEX_OFFSET,INDEX_OFFSET,2))
        self.assertEqual(gpu.pixel(0,0),0x12345678)
        self.assertEqual(gpu.pixel(1,0),reference(6,0x80503c3c,0x12345678))

    def test_ring_wrap_and_invalid_command(self):
        helper=test_gpu.GpuRingTests()
        memory,gpu,rings,services=helper.build(16)
        handle=services[("gpu.dll","CreateRing")](helper.RING,16)
        ring=rings[0]
        ring.read_pointer=ring.write_pointer=15
        helper.write(memory,ring,15,[CMD_SET_LOGIC_OP])
        ring.write_pointer=0
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),0)
        self.assertEqual((gpu.blend,ring.read_pointer),(0,15))
        helper.write(memory,ring,0,[16])
        ring.write_pointer=1
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),0)
        self.assertEqual((gpu.blend,ring.read_pointer),(0,15))
        helper.write(memory,ring,0,[6])
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),1)
        self.assertEqual((gpu.blend,gpu.logic_op,ring.read_pointer),(BLEND_LOGIC,6,1))

    def test_guest_draws_all_truth_tables(self):
        src,dst=0x91827364,0xaabbccdd
        for start in range(0,16,4):
            commands=[CMD_CLEAR,dst,CMD_SET_TEXTURE,TEXTURE_OFFSET,1,1]
            for i,table in enumerate(range(start,start+4)):
                commands += [CMD_SET_LOGIC_OP,table,CMD_DRAW_TEXTURED_QUAD,i,0,1,1]
            commands += [CMD_END]
            cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,gpu=True)
            write_texels(cpu.memory,TEXTURE_ADDRESS,1,1,[src])
            cpu.run(max_steps=100)
            self.assertEqual(cpu.regs["rax"],1)
            self.assertEqual(cpu.gpu.present()[:16],b"".join(
                struct.pack("<I",reference(table,src,dst)) for table in range(start,start+4)))
