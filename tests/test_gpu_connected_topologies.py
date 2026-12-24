"""Line strips and triangle fans assemble bounded independent primitive groups."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests import test_gpu
from tests.test_gpu import (INDEX_OFFSET, TEXTURE_ADDRESS, TEXTURE_OFFSET,
                            VERTEX_OFFSET, make_gpu_pe, make_memory, put_vertices)
from tests.test_gpu_base_vertex import put_vertices as put_mode, draw as draw_mode
from tests.test_gpu_geometry import COLOR, put_index_buffer
from tests.test_gpu_instances import put_instances
from tests.test_gpu_vertices import consecutive
from xpider_emu.gpu import DEPTH_MAX, GpuDevice, VRAM_BASE, VRAM_SIZE
from xpider_emu.pe_runner import create_pe_cpu

LINE_STRIP, FAN = 4, 5
MASK = 0xffffffff


def expanded(topology, stream, cut):
    """Separate groups first, then flatten a reference list explicitly."""
    groups = [[]]
    for index in stream:
        if index == cut:
            groups.append([])
        else:
            groups[-1].append(index)
    if topology == LINE_STRIP:
        return [v for group in groups for a, b in zip(group, group[1:]) for v in (a,b)]
    return [v for group in groups for i in range(1,len(group)-1)
            for v in (group[0],group[i],group[i+1])]


def build(mode, points):
    mem = make_memory()
    gpu = GpuDevice(mem)
    mem.write(TEXTURE_ADDRESS, struct.pack("<I", COLOR))
    gpu.set_texture(TEXTURE_OFFSET, 1, 1)
    put_instances(mem, ((0,0),(12,0)))
    if mode == 5:
        mem.write(VRAM_BASE+VERTEX_OFFSET, b"".join(struct.pack(
            "<iiIiiII", x,y,i+1, 0,0,256+i*31,0xffcccccc ^ (i*0x00010101))
            for i,(x,y) in enumerate(points)))
    else:
        put_mode(mem, mode, points)
    return mem,gpu


def draw(gpu,mode,count):
    if mode == 5:
        return gpu.draw_textured_shaded(VERTEX_OFFSET, INDEX_OFFSET, count)
    return draw_mode(gpu,mode,count)


class ConnectedTopologyTests(unittest.TestCase):
    def test_seeded_indexed_streams_match_explicit_lists_in_six_paths(self):
        rng = random.Random(0x5FA4)
        for mode in range(6):
            points=[(rng.randrange(-3,12),rng.randrange(-3,12)) for _ in range(12)]
            ma,a=build(mode,points)
            mb,b=build(mode,points)
            for width in (2,4):
                stop=(1<<(width*8))-1
                for topology,list_topology in ((LINE_STRIP,3),(FAN,0)):
                    for n in range(8):
                        # Include cuts with no complete primitive, repeats,
                        # and enough primitives to test ordering and winding.
                        stream=[stop,1,stop,2,3,stop,0,1,1,2,3,4,stop]
                        stream += [rng.randrange(12) if rng.randrange(4) else stop for _ in range(15)]
                        ref=expanded(topology,stream,stop)
                        base=-rng.randrange(1,100) if n%2 else 0
                        raw=[i if i==stop else i-base for i in stream]
                        put_index_buffer(ma,width,raw)
                        put_index_buffer(mb,width,ref)
                        for g,top,restart in ((a,topology,1),(b,list_topology,0)):
                            self.assertTrue(g.set_primitive_topology(top,restart))
                            g.set_index_format(width)
                            g.set_cull(n%3)
                            g.set_scissor(0,0,20,12)
                            g.set_depth_state(7,1)
                            g.set_stencil_state(1,7,0,255,255,0,3,3)
                            g.set_blend(2)
                            g.clear(0);g.clear_depth();g.clear_stencil(0)
                        a.set_base_vertex(base&MASK)
                        self.assertTrue(draw(a,mode,len(raw)))
                        self.assertTrue(draw(b,mode,len(ref)))
                        self.assertEqual(a.present(),b.present(),(mode,width,topology,n))
                        self.assertEqual(a.depth,b.depth)
                        self.assertEqual(a.stencil,b.stencil)

    def test_consecutive_draw_starts_fresh_group_and_ignores_restart_and_base(self):
        rng=random.Random(44)
        for mode in (0,1):
            for topology,list_topology in ((LINE_STRIP,3),(FAN,0)):
                for n in range(8):
                    first=rng.randrange(1,6)
                    chosen=[(rng.randrange(2,12),rng.randrange(2,12)) for _ in range(6)]
                    ma,a=build(mode,[(30,30)]*first+chosen+[(40,40)])
                    mb,b=build(mode,chosen)
                    stride=24 if mode else 8
                    mb.write(VRAM_BASE+VERTEX_OFFSET, ma.read(
                        VRAM_BASE+VERTEX_OFFSET+first*stride, len(chosen)*stride))
                    put_index_buffer(mb,2,expanded(topology,list(range(6)),None))
                    self.assertTrue(a.set_primitive_topology(topology,1))
                    a.set_base_vertex(0x80000000)
                    b.set_index_format(2)
                    b.set_primitive_topology(list_topology,0)
                    for g in (a,b):
                        g.set_depth_state(7,1)
                        g.set_stencil_state(1,7,0,255,255,0,3,3)
                    self.assertTrue(consecutive(a,bool(mode),first,6))
                    self.assertTrue(draw(b,mode,len(expanded(topology,list(range(6)),None))))
                    self.assertEqual(a.present(),b.present())
                    self.assertEqual(a.stencil,b.stencil)
                    self.assertEqual(a.depth,b.depth)

    def test_shared_line_endpoints_follow_existing_inclusive_rule(self):
        mem,gpu=build(1,[(1,1),(4,1),(4,4)])
        gpu.set_primitive_topology(LINE_STRIP,0)
        gpu.set_depth_state(7,1)
        gpu.set_stencil_state(1,7,0,255,255,0,3,3)
        put_index_buffer(mem,4,[0,1,2])
        self.assertTrue(draw(gpu,1,3))
        self.assertEqual(gpu.stencil[1*64+1],1)
        self.assertEqual(gpu.stencil[1*64+4],2)
        self.assertEqual(gpu.stencil[4*64+4],1)
        self.assertEqual(gpu.stencil[2*64+2],0)

    def test_cut_before_rebase_and_empty_groups_are_checked(self):
        for width in (2,4):
            cut=(1<<(width*8))-1
            for topology,min_count in ((LINE_STRIP,2),(FAN,3)):
                mem,gpu=build(0,[(3,3),(6,3),(3,6)])
                gpu.set_index_format(width)
                self.assertTrue(gpu.set_primitive_topology(topology,1))
                gpu.set_base_vertex((-cut)&MASK if width==2 else 0x80000000)
                put_index_buffer(mem,width,[cut]*min_count)
                self.assertTrue(draw(gpu,0,min_count))
                self.assertFalse(any(gpu.present()))
                # Without cuts the marker is ordinary, and rebases to 0.
                self.assertTrue(gpu.set_primitive_topology(topology,0))
                self.assertEqual(draw(gpu,0,min_count), width==2)
                # A 16-bit marker can rebase to 0; a 32-bit marker cannot.
                self.assertEqual(gpu.pixel(3,3),COLOR if width==2 and topology==LINE_STRIP else 0)
                gpu.clear(0)
                gpu.set_base_vertex(0)
                gpu.set_primitive_topology(topology,1)
                put_index_buffer(mem,width,[0,cut,1,cut])
                self.assertTrue(draw(gpu,0,4))
                self.assertFalse(any(gpu.present()))

    def test_invalid_tail_and_late_texture_feedback_do_not_write(self):
        for topology in (LINE_STRIP,FAN):
            for mode in range(6):
                mem,gpu=build(mode,[(1,1),(4,1),(1,4)])
                self.assertTrue(gpu.set_primitive_topology(topology,1))
                for bad in ((0,1,2,4096),(0,1,2,MASK,4096)):
                    put_index_buffer(mem,4,bad)
                    self.assertFalse(draw(gpu,mode,len(bad)))
                    self.assertFalse(any(gpu.present()))
                    self.assertTrue(all(z==DEPTH_MAX for z in gpu.depth))
                for invalid in (-1,6,True,4.0):
                    self.assertFalse(gpu.set_primitive_topology(invalid,0))
                    self.assertEqual(gpu.primitive_topology,topology)
                self.assertFalse(gpu.set_primitive_topology(topology,2))
                self.assertTrue(gpu.primitive_restart)
                if mode in (1,4,5):
                    put_index_buffer(mem,4,[0,1,2])
                    self.assertTrue(gpu.set_texture(0,1,1))
                    self.assertFalse(draw(gpu,mode,3))
                    self.assertFalse(any(gpu.present()))

    def test_short_groups_still_require_valid_vertex_and_attribute_spans(self):
        for topology in (LINE_STRIP,FAN):
            mem,gpu=build(1,[(1,1),(4,1),(1,4)])
            gpu.set_primitive_topology(topology,1)
            # Even a vertex in a group shorter than arity must validate.
            put_vertices(mem,VERTEX_OFFSET,[(1,1,1,0,0,0)])
            put_index_buffer(mem,4,[0,MASK])
            self.assertFalse(draw(gpu,1,2))
            self.assertFalse(consecutive(gpu,True,0,1))
            self.assertFalse(gpu.draw_textured_vertices(VRAM_SIZE-23,0,1))
            put_vertices(mem,VERTEX_OFFSET,[(1,1,1,0,0,256)])
            self.assertTrue(draw(gpu,1,2))
            self.assertTrue(consecutive(gpu,True,0,1))
            self.assertFalse(any(gpu.present()))

    def test_split_topology_command_at_ring_wrap(self):
        helper=test_gpu.GpuRingTests()
        memory,gpu,rings,services=helper.build(16)
        handle=services[("gpu.dll","CreateRing")](helper.RING,16)
        ring=rings[0]
        ring.read_pointer=ring.write_pointer=15
        helper.write(memory,ring,15,[43,LINE_STRIP])
        ring.write_pointer=1
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),0)
        self.assertEqual(ring.read_pointer,15)
        self.assertEqual(gpu.primitive_topology,0)
        helper.write(memory,ring,1,[1])
        ring.write_pointer=2
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),1)
        self.assertEqual(ring.read_pointer,2)
        self.assertEqual(gpu.primitive_topology,LINE_STRIP)
        self.assertTrue(gpu.primitive_restart)

    def test_guest_commands_render_line_and_fan(self):
        fan_offset=0x4200
        commands=[42,2,43,LINE_STRIP,1,6,VERTEX_OFFSET,INDEX_OFFSET,3,0xff00ff00,
                  43,FAN,0,48,fan_offset,0,4,COLOR,3,55,MASK]
        cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,gpu=True)
        put_mode(cpu.memory,0,[(1,1),(4,1),(4,4)])
        put_index_buffer(cpu.memory,2,[0,1,2])
        put_mode(cpu.memory,0,[(8,0),(12,0),(12,4),(8,4)],fan_offset)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"],1)
        self.assertEqual(cpu.gpu.fence,55)
        for y in range(6):
            for x in range(14):
                expected=0xff00ff00 if (y==1 and 1<=x<=4) or (x==4 and 1<=y<=4) else (
                         COLOR if 8<=x<12 and 0<=y<4 else 0)
                self.assertEqual(cpu.gpu.pixel(x,y),expected,(x,y))
