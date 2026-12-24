"""Consecutive and instanced RGBA/depth geometry shares the indexed fragment path."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests import test_gpu
from tests.test_gpu import (TEXTURE_ADDRESS, TEXTURE_OFFSET, VERTEX_OFFSET,
                            INDEX_OFFSET, make_gpu_pe, make_memory)
from tests.test_gpu_geometry import put_index_buffer
from tests.test_gpu_instances import INSTANCES, put_instances
from xpider_emu.gpu import DEPTH_MAX, GpuDevice, MAX_VERTICES, VRAM_BASE, VRAM_SIZE
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

WHITE = 0xffffffff
COLOR = 0x7f503010
RANGE = (55, 56)
INSTANCE = (57, 58)


def vertex(textured, x, y, z=3, color=COLOR, u=0, v=0, w=256):
    return (x, y, z, u, v, w, color) if textured else (x, y, z, color)


def pack(memory, textured, vertices, offset=VERTEX_OFFSET):
    fmt = "<iiIiiII" if textured else "<iiII"
    memory.write(VRAM_BASE+offset, b"".join(struct.pack(fmt, *v) for v in vertices))


def indexed(gpu, textured, count):
    fn = gpu.draw_textured_shaded if textured else gpu.draw_indexed_shaded
    return fn(VERTEX_OFFSET, INDEX_OFFSET, count)


def consecutive(gpu, textured, first, count, offset=VERTEX_OFFSET):
    fn = gpu.draw_textured_shaded_vertices if textured else gpu.draw_shaded_vertices
    return fn(offset, first, count)


def instanced(gpu, textured, count, copies, offset=VERTEX_OFFSET, instance_offset=INSTANCES):
    fn = gpu.draw_textured_shaded_instanced if textured else gpu.draw_indexed_shaded_instanced
    return fn(offset, INDEX_OFFSET, count, instance_offset, copies)


def snapshot(gpu):
    return gpu.present(), tuple(gpu.depth), tuple(gpu.stencil)


class ShadedBatchTests(unittest.TestCase):
    def build(self, memory=None):
        memory = make_memory() if memory is None else memory
        gpu = GpuDevice(memory)
        memory.write(TEXTURE_ADDRESS, struct.pack("<I", WHITE))
        self.assertTrue(gpu.set_texture(TEXTURE_OFFSET, 1, 1))
        gpu.set_depth_state(7, 1)
        gpu.set_stencil_state(1, 7, 0, 255, 255, 0, 3, 3)
        return memory, gpu

    def init_pair(self):
        ma, a = self.build()
        mb, b = self.build()
        for mem, gpu in ((ma, a), (mb, b)):
            mem.write(TEXTURE_ADDRESS, struct.pack("<5I", 0x305b3f21, 0xcdaefdec,
                                                  0x789abcde, 0xffedcba9, 0xc1234567))
            self.assertTrue(gpu.set_texture_mips(TEXTURE_OFFSET, 2, 2, 2))
            gpu.set_filter(1)
            gpu.set_texture_lod(96)
            gpu.set_wrap_axes(2, 3)
            gpu.set_border_color(0x80112233)
            gpu.set_alpha_state(4, 15)
            self.assertTrue(gpu.set_stencil_face(1,1,7,9,255,255,0,2,2))
            gpu.set_scissor(1, 1, 20, 20)
        return ma, a, mb, b

    def reset(self, gpu, case):
        gpu.set_cull(case%3)
        self.assertTrue(gpu.set_depth_bias((case%5-2)&0xffffffff, 128))
        if case%4 == 3:
            gpu.set_logic_op(6)
        else:
            gpu.set_blend(case%4)
        gpu.clear(0x88443322)
        gpu.clear_depth()
        gpu.clear_stencil(0)

    @staticmethod
    def random_vertices(rng, textured, count):
        return [vertex(textured, rng.randrange(-4, 16), rng.randrange(-4, 16),
                       z=rng.randrange(100), color=rng.getrandbits(32),
                       u=rng.randrange(-512, 768), v=rng.randrange(-512, 768),
                       w=rng.randrange(1, 1024)) for _ in range(count)]

    def test_seeded_consecutive_ranges_match_indexed_all_topologies(self):
        rng = random.Random(919)
        for textured in (False, True):
            ma, a, mb, b = self.init_pair()
            for width in (2, 4):
                for topology, count in ((0, 6), (1, 7), (2, 5), (3, 8), (4, 5), (5, 6)):
                    for case in range(6):
                        first = rng.randrange(1, 5)
                        selected = self.random_vertices(rng, textured, count)
                        # Ignored prefix/suffix deliberately contain invalid w.
                        pack(ma, textured, [vertex(textured, 25, 25, w=0)]*first
                             +selected+[vertex(textured, 30, 30, w=0)])
                        pack(mb, textured, selected)
                        put_index_buffer(mb, width, range(count))
                        for gpu in (a, b):
                            gpu.set_index_format(width)
                            gpu.set_primitive_topology(topology, int(topology in (1, 4, 5)))
                            self.reset(gpu, case)
                        a.set_base_vertex(0x80000000)
                        self.assertTrue(consecutive(a, textured, first, count))
                        self.assertTrue(indexed(b, textured, count))
                        self.assertEqual(snapshot(a), snapshot(b))

    def test_seeded_instancing_matches_repeated_translated_indexed_draws(self):
        rng = random.Random(920)
        for textured in (False, True):
            ma, a, mb, b = self.init_pair()
            for width in (2, 4):
                stop = (1 << (width*8))-1
                for topology, restart, indices in (
                    (0,0,(2,3,4,4,3,5)), (1,1,(2,3,4,5,stop,2,3,4)),
                    (2,0,(2,3,5)), (3,0,(2,3,4,5)),
                    (4,1,(2,3,4,stop,3,5)), (5,1,(2,3,4,5,stop,3,4,5))):
                    for gpu in (a, b):
                        gpu.set_index_format(width)
                        gpu.set_base_vertex(0xfffffffe)
                        gpu.set_primitive_topology(topology, restart)
                    for mem in (ma, mb):
                        put_index_buffer(mem, width, indices)
                    for case in range(6):
                        vertices = self.random_vertices(rng, textured, 4)
                        translations = [(rng.randrange(-5, 9), rng.randrange(-4, 10))
                                        for _ in range(case+1)]
                        pack(ma, textured, vertices)
                        put_instances(ma, translations)
                        for gpu in (a, b):
                            self.reset(gpu, case)
                        self.assertTrue(instanced(a, textured, len(indices), len(translations)))
                        for dx, dy in translations:
                            pack(mb, textured, [(v[0]+dx, v[1]+dy, *v[2:]) for v in vertices])
                            self.assertTrue(indexed(b, textured, len(indices)))
                        self.assertEqual(snapshot(a), snapshot(b))

    def test_selected_end_records_and_invalid_ranges(self):
        for textured in (False, True):
            stride = 28 if textured else 16
            memory = Memory()
            memory.map(VRAM_BASE, 64*64*4, "rw")
            memory.map(TEXTURE_ADDRESS, 4, "rw")
            start = VRAM_SIZE-2*stride
            memory.map(VRAM_BASE+start, 2*stride, "rw")
            _, gpu = self.build(memory)
            pack(memory, textured, [vertex(textured, 3, 2), vertex(textured, 7, 2)], start)
            gpu.set_primitive_topology(2, 0)
            base = VRAM_SIZE-MAX_VERTICES*stride
            self.assertTrue(consecutive(gpu, textured, MAX_VERTICES-2, 2, base))
            self.assertEqual((gpu.pixel(3, 2), gpu.pixel(7, 2)), (COLOR, COLOR))
            saved = snapshot(gpu)
            memory.map(VRAM_BASE+VRAM_SIZE, stride, "rw")
            for first, count, offset in ((MAX_VERTICES-2,2,base+stride),
                                         (MAX_VERTICES-3,3,base), (-1,1,base),
                                         (0,0,base), (True,1,base), (0,1.0,base),
                                         (4096,1,base), (0,1,-1)):
                self.assertFalse(consecutive(gpu, textured, first, count, offset))
                self.assertEqual(snapshot(gpu), saved)
            gpu.set_primitive_topology(0, 0)
            self.assertFalse(consecutive(gpu, textured, MAX_VERTICES-2, 2, base))
            self.assertEqual(snapshot(gpu), saved)

    def test_all_instance_inputs_are_checked_even_late(self):
        for textured in (False, True):
            memory, gpu = self.build()
            gpu.set_primitive_topology(2,0)
            vertices = [vertex(textured, -1, 0), vertex(textured, 4, 0)]
            pack(memory, textured, vertices)
            put_index_buffer(memory, 4, (0,1))
            gpu.clear(0)
            saved = snapshot(gpu)
            for translations in (((0,0),(0x7fffffff,0)), ((0,0),(-0x80000000,0))):
                put_instances(memory, translations)
                self.assertFalse(instanced(gpu, textured, 2, 2))
                self.assertEqual(snapshot(gpu), saved)
            put_instances(memory, ((1,0),(6,0)))
            for count, copies, offset in ((2,0,INSTANCES), (2,65,INSTANCES),
                                          (4096,2,INSTANCES), (2,2,VRAM_SIZE-8),
                                          (2,True,INSTANCES), (2,1.0,INSTANCES)):
                self.assertFalse(instanced(gpu,textured,count,copies,instance_offset=offset))
                self.assertEqual(snapshot(gpu), saved)
            put_index_buffer(memory, 4, (0,4096))
            self.assertFalse(instanced(gpu,textured,2,2))
            self.assertEqual(snapshot(gpu), saved)
            put_index_buffer(memory, 4, (0,1))
            if textured:
                pack(memory, True, [vertices[0], vertex(True,4,0,w=0)])
                self.assertFalse(instanced(gpu, True, 2, 2))
                self.assertFalse(consecutive(gpu, True, 0, 2))
                self.assertEqual(snapshot(gpu), saved)
                pack(memory, True, vertices)
                gpu.set_texture(0, 1, 1)
                self.assertFalse(instanced(gpu, True, 2, 2))
                self.assertFalse(consecutive(gpu, True, 0, 2))
                self.assertEqual(snapshot(gpu), saved)

    def test_snapshot_aliases_vertices_and_translations(self):
        for textured in (False, True):
            memory, gpu = self.build()
            gpu.set_primitive_topology(2, 0)
            stride = 28 if textured else 16
            first_x = stride//4
            pack(memory, textured, [vertex(textured, first_x, 0), vertex(textured, 20, 0)], 0)
            self.assertTrue(consecutive(gpu, textured, 0, 2, 0))
            self.assertEqual((gpu.pixel(first_x,0), gpu.pixel(20,0)), (COLOR,COLOR))
            gpu.clear(0)
            pack(memory, textured, [vertex(textured,2,0)])
            put_index_buffer(memory, 4, (0,))
            # First point overwrites the x field of the second instance.
            put_instances(memory, ((0,0),(6,0)), 0)
            self.assertTrue(instanced(gpu, textured, 1, 2, instance_offset=0))
            self.assertEqual((gpu.pixel(2,0),gpu.pixel(8,0)), (COLOR,COLOR))

    def test_short_connected_batch_still_validates_every_record(self):
        for textured in (False,True):
            memory,gpu=self.build()
            gpu.set_primitive_topology(5,1)
            pack(memory,textured,[vertex(textured,1,1),vertex(textured,2,2)])
            self.assertTrue(consecutive(gpu,textured,0,2))
            self.assertFalse(consecutive(gpu,textured,0,2,0x9000))
            put_index_buffer(memory, 2, (0xffff,0xffff))
            gpu.set_index_format(2)
            put_instances(memory,((0,0),))
            self.assertTrue(instanced(gpu,textured,2,1))
            self.assertFalse(instanced(gpu,textured,2,1,instance_offset=0x9000))
            self.assertEqual(gpu.present(), bytes(64*64*4))
            self.assertTrue(all(z==DEPTH_MAX for z in gpu.depth))
            self.assertFalse(any(gpu.stencil))

    def test_ring_split_shaded_draw_retries_without_partial_output(self):
        helper=test_gpu.GpuRingTests()
        memory,gpu,rings,services=helper.build(16)
        handle=services[("gpu.dll","CreateRing")](helper.RING,16)
        ring=rings[0]
        ring.read_pointer=ring.write_pointer=14
        gpu.set_primitive_topology(2,0)
        pack(memory,False,[vertex(False,2,3)])
        command=[RANGE[0],VERTEX_OFFSET,0,1]
        helper.write(memory,ring,14,command[:3])
        ring.write_pointer=1
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),0)
        self.assertEqual(ring.read_pointer,14)
        helper.write(memory,ring,1,[0])
        ring.write_pointer=2
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),0)
        self.assertEqual(ring.read_pointer,14)
        self.assertEqual(gpu.present(),bytes(64*64*4))
        helper.write(memory,ring,1,[1])
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),1)
        self.assertEqual(ring.read_pointer,2)
        self.assertEqual(gpu.pixel(2,3),COLOR)

    def test_guest_draws_all_four_new_commands(self):
        solid=0x4200
        commands=[42,2,43,2,0,7,TEXTURE_OFFSET,1,1,
                  RANGE[0],solid,1,1,RANGE[1],VERTEX_OFFSET,1,1,
                  INSTANCE[0],solid,INDEX_OFFSET,1,INSTANCES,2,
                  INSTANCE[1],VERTEX_OFFSET,INDEX_OFFSET,1,INSTANCES,2,
                  3,109,0xffffffff]
        cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,gpu=True)
        pack(cpu.memory,False,[vertex(False,1,0,z=1),vertex(False,1,2,z=2)],solid)
        pack(cpu.memory,True,[vertex(True,3,0,z=3),vertex(True,3,2,z=4)])
        put_index_buffer(cpu.memory,2,(0,))
        put_instances(cpu.memory,((0,4),(8,4)))
        cpu.memory.write(TEXTURE_ADDRESS,struct.pack("<I",0x80ffffff))
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"],1)
        self.assertEqual(cpu.gpu.fence,109)
        tinted=0x40503010
        expected={(1,2):(COLOR,2),(3,2):(tinted,4),
                  (1,4):(COLOR,1),(9,4):(COLOR,1),
                  (3,4):(tinted,3),(11,4):(tinted,3)}
        for y in range(6):
            for x in range(12):
                color,z=expected.get((x,y),(0,DEPTH_MAX))
                self.assertEqual(cpu.gpu.pixel(x,y),color)
                self.assertEqual(cpu.gpu.depth[y*64+x],z)


if __name__=="__main__":
    unittest.main()
