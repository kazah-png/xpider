"""Per-instance texture layer records over the bounded indexed raster paths."""
import itertools
import random
import struct
import unittest

from pe_loader import parse_pe
from tests import test_gpu
from tests.test_gpu import (TEXTURE_OFFSET,TEXTURE_ADDRESS,VERTEX_OFFSET,INDEX_OFFSET,
                            make_memory,make_gpu_pe)
from tests.test_gpu_geometry import put_index_buffer
from tests.test_gpu_instances import INSTANCES
from tests.test_gpu_texture_array import state
from xpider_emu import codegen
from xpider_emu.gpu import GpuDevice, VRAM_BASE, VRAM_SIZE, FRAMEBUFFER_BYTES
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu

DRAW, SHADED = 61,62
WHITE=0xffffffff


def pack_vertices(mem,shaded,vertices,offset=VERTEX_OFFSET):
    fmt="<iiIiiII" if shaded else "<iiIiiI"
    mem.write(VRAM_BASE+offset,b"".join(struct.pack(fmt,*v) for v in vertices))


def point(shaded,x,y,z=4,color=WHITE):
    return (x,y,z,0,0,256,color) if shaded else (x,y,z,0,0,256)


def records(mem,items,offset=INSTANCES):
    mem.write(VRAM_BASE+offset,b"".join(struct.pack("<iiI",*item) for item in items))


def draw(gpu,shaded,count,copies,offset=INSTANCES,vertices=VERTEX_OFFSET):
    fn=gpu.draw_textured_array_shaded_instanced if shaded else gpu.draw_textured_array_instanced
    return fn(vertices,INDEX_OFFSET,count,offset,copies)


def snapshot(gpu):
    return gpu.present(),tuple(gpu.depth),tuple(gpu.stencil),state(gpu)


class LayeredInstanceTests(unittest.TestCase):
    def build(self,mem=None):
        mem=make_memory() if mem is None else mem
        gpu=GpuDevice(mem)
        texels=[0xff0000ff,0xff00ff00,0xffff0000]
        mem.write(TEXTURE_ADDRESS,struct.pack("<3I",*texels))
        self.assertTrue(gpu.set_texture_array(TEXTURE_OFFSET,1,1,1,0,3))
        self.assertTrue(gpu.set_texture_layer(2))
        gpu.set_primitive_topology(2,0); gpu.set_depth_state(7,1)
        gpu.set_stencil_state(1,7,0,255,255,0,3,3)
        put_index_buffer(mem,4,[0])
        return mem,gpu

    def test_seeded_batches_match_repeated_independent_layer_binds(self):
        rng=random.Random(61062)
        # Three 2x2 RGBA base levels plus one 1x1 in each chain.
        texels=bytes(rng.randrange(256) for _ in range(60))
        for shaded,width in itertools.product((False,True),(2,4)):
            ma,mb=make_memory(),make_memory()
            a,b=GpuDevice(ma),GpuDevice(mb)
            ma.write(TEXTURE_ADDRESS,texels); mb.write(TEXTURE_ADDRESS,texels)
            self.assertTrue(a.set_texture_array(TEXTURE_OFFSET,2,2,2,0,3))
            self.assertTrue(a.set_texture_layer(2)); self.assertTrue(a.set_texture_lod(96))
            initial=state(a)
            cut=(1<<(width*8))-1
            for topology,restart,indices in (
                (0,0,(2,3,4,4,3,5)),(1,1,(2,3,4,5,cut,2,3,4)),
                (2,0,(2,3,5)),(3,0,(2,3,4,5)),
                (4,1,(2,3,4,cut,3,5)),(5,1,(2,3,4,5,cut,3,4,5))):
                for gpu,mem in ((a,ma),(b,mb)):
                    gpu.set_index_format(width); gpu.set_base_vertex(0xfffffffe)
                    gpu.set_primitive_topology(topology,restart)
                    put_index_buffer(mem,width,indices)
                    gpu.set_filter(1); gpu.set_wrap_axes(2,3)
                    gpu.set_border_color(0x80112233); gpu.set_alpha_state(4,15)
                    gpu.set_depth_state(7,1)
                    gpu.set_stencil_state(1,7,0,255,255,0,3,3)
                    gpu.set_stencil_face(1,1,7,9,255,255,0,2,2)
                    gpu.set_scissor(1,1,20,20)
                for case in range(6):
                    vertices=[]
                    for _ in range(4):
                        v=(rng.randrange(-4,16),rng.randrange(-4,16),rng.randrange(100),
                           rng.randrange(-512,768),rng.randrange(-512,768),rng.randrange(1,1024))
                        vertices.append(v+(rng.getrandbits(32),) if shaded else v)
                    items=[(rng.randrange(-5,9),rng.randrange(-4,10),rng.randrange(3))
                           for _ in range(case+1)]
                    pack_vertices(ma,shaded,vertices); records(ma,items)
                    for gpu in (a,b):
                        gpu.set_cull(case%3); gpu.set_depth_bias((case%5-2)&0xffffffff,128)
                        if case%4==3: gpu.set_logic_op(6)
                        else: gpu.set_blend(case%4)
                        gpu.clear(0x88443322); gpu.clear_depth(); gpu.clear_stencil(0)
                    self.assertTrue(draw(a,shaded,len(indices),len(items)))
                    for dx,dy,layer in items:
                        self.assertTrue(b.set_texture_mips(TEXTURE_OFFSET+20*layer,2,2,2))
                        self.assertTrue(b.set_texture_lod(96))
                        pack_vertices(mb,shaded,[(v[0]+dx,v[1]+dy,*v[2:]) for v in vertices])
                        fn=b.draw_textured_shaded if shaded else b.draw_textured_triangles
                        self.assertTrue(fn(VERTEX_OFFSET,INDEX_OFFSET,len(indices)))
                    self.assertEqual(snapshot(a)[:3],snapshot(b)[:3])
                    self.assertEqual(state(a),initial)

    def test_layer_records_snapshotted_before_target_writes(self):
        for shaded in (False,True):
            mem,gpu=self.build()
            pack_vertices(mem,shaded,[point(shaded,0,0)])
            # First pixel at offset 12 overwrites the next record's x.
            records(mem,[(3,0,0),(7,0,1),(9,0,2)],0)
            self.assertTrue(draw(gpu,shaded,1,3,0))
            self.assertEqual([gpu.pixel(x,0) for x in (3,7,9)],
                             [0xff0000ff,0xff00ff00,0xffff0000])
            self.assertEqual(gpu.texture_layer,2)

    def test_late_invalid_layer_geometry_or_translation_changes_nothing(self):
        for shaded in (False,True):
            mem,gpu=self.build(); pack_vertices(mem,shaded,[point(shaded,2,2)])
            before=snapshot(gpu)
            for items in ([(0,0,0),(1,1,3)],[(0,0,0),(0,0,0xffffffff)],
                          [(0,0,0),(0x7fffffff,0,1)]):
                records(mem,items)
                self.assertFalse(draw(gpu,shaded,1,2))
                self.assertEqual(snapshot(gpu),before)
            records(mem,[(0,0,0),(1,0,1)])
            v=list(point(shaded,3,4)); v[5]=0
            pack_vertices(mem,shaded,[point(shaded,2,2),tuple(v)])
            put_index_buffer(mem,4,[0,1])
            self.assertFalse(draw(gpu,shaded,2,2))
            self.assertEqual(snapshot(gpu),before)
            pack_vertices(mem,shaded,[point(shaded,2,2)]); put_index_buffer(mem,4,[0])
            for count,copies,offset in ((0,1,INSTANCES),(1,0,INSTANCES),(1,65,INSTANCES),
                                      (65,64,INSTANCES),(1,2,VRAM_SIZE-23),(1,2,0x8000)):
                self.assertFalse(draw(gpu,shaded,count,copies,offset))
                self.assertEqual(snapshot(gpu),before)

    def test_exact_record_span_and_maximum_instances(self):
        mem=Memory(); mem.map(VRAM_BASE,VRAM_SIZE,"rw"); mem,gpu=self.build(mem)
        pack_vertices(mem,False,[point(False,0,0)])
        off=VRAM_SIZE-64*12
        records(mem,[(i,0,i%3) for i in range(64)],off)
        self.assertTrue(draw(gpu,False,1,64,off))
        self.assertEqual([gpu.pixel(i,0) for i in range(64)],
                         [(0xff0000ff,0xff00ff00,0xffff0000)[i%3] for i in range(64)])
        before=snapshot(gpu)
        self.assertFalse(draw(gpu,False,1,64,off+1))
        self.assertEqual(snapshot(gpu),before)

    def test_only_used_layers_are_checked_and_late_feedback_is_atomic(self):
        mem=Memory(); mem.map(VRAM_BASE,VRAM_SIZE,"rw"); gpu=GpuDevice(mem)
        # Lower level of layer 0 overlaps the display; layer 1 is disjoint.
        off=FRAMEBUFFER_BYTES-8
        mem.write(VRAM_BASE+off,struct.pack("<6I",*([0xff112233]*3+[0xff334455]*3)))
        self.assertTrue(gpu.set_texture_array(off,2,1,2,0,2))
        gpu.set_primitive_topology(2,0); gpu.set_depth_state(7,1)
        pack_vertices(mem,False,[point(False,4,4)],0x9000); put_index_buffer(mem,4,[0])
        records(mem,[(0,0,1)])
        self.assertTrue(draw(gpu,False,1,1,vertices=0x9000))
        self.assertEqual(gpu.pixel(4,4),0xff334455)
        self.assertEqual(gpu.texture_layer,0)
        before=snapshot(gpu)
        records(mem,[(1,0,1),(2,0,0)])
        self.assertFalse(draw(gpu,False,1,2,vertices=0x9000))
        self.assertEqual(snapshot(gpu),before)

        # A lower level can be disjoint even when its fractional upper
        # level overlaps the target. A safe first instance must not draw.
        off=0x10000
        self.assertTrue(gpu.set_texture_array(off,64,64,2,0,3))
        self.assertTrue(gpu.set_render_target(off+FRAMEBUFFER_BYTES))
        records(mem,[(0,0,2),(1,0,0)])
        self.assertTrue(gpu.set_texture_lod(128))
        before=(mem.read(VRAM_BASE+gpu.target_offset,FRAMEBUFFER_BYTES),
                tuple(gpu.depth),tuple(gpu.stencil),state(gpu))
        self.assertFalse(draw(gpu,False,1,2,vertices=0x9000))
        self.assertEqual((mem.read(VRAM_BASE+gpu.target_offset,FRAMEBUFFER_BYTES),
                          tuple(gpu.depth),tuple(gpu.stencil),state(gpu)),before)
        self.assertTrue(gpu.set_texture_level(0))
        self.assertTrue(draw(gpu,False,1,2,vertices=0x9000))

    def test_used_layer_must_still_be_readable_at_draw_time(self):
        mem=Memory(); mem.map(VRAM_BASE,FRAMEBUFFER_BYTES,"rw")
        mem.map(VRAM_BASE+VERTEX_OFFSET,24,"rw")
        mem.map(VRAM_BASE+INDEX_OFFSET,4,"rw")
        mem.map(VRAM_BASE+INSTANCES,24,"rw")
        mem.map(TEXTURE_ADDRESS,8,"r",struct.pack("<2I",0xff0000ff,0xff00ff00))
        gpu=GpuDevice(mem); gpu.set_primitive_topology(2,0)
        self.assertTrue(gpu.set_texture_array(TEXTURE_OFFSET,1,1,1,0,2))
        pack_vertices(mem,False,[point(False,2,2)]); put_index_buffer(mem,4,[0])
        records(mem,[(0,0,0),(1,0,1)])
        mem.unmap(TEXTURE_ADDRESS,8)
        mem.map(TEXTURE_ADDRESS,4,"r",struct.pack("<I",0xff0000ff))
        before=snapshot(gpu)
        self.assertFalse(draw(gpu,False,1,2))
        self.assertEqual(snapshot(gpu),before)
        self.assertTrue(draw(gpu,False,1,1))
        self.assertEqual(gpu.pixel(2,2),0xff0000ff)

    def test_split_ring_draw(self):
        helper=test_gpu.GpuRingTests()
        memory,device,rings,services=helper.build(16)
        handle=services[("gpu.dll","CreateRing")](helper.RING,16)
        ring=rings[0]; ring.read_pointer=ring.write_pointer=14
        memory.write(TEXTURE_ADDRESS,struct.pack("<2I",0xff0000ff,0xff00ff00))
        self.assertTrue(device.set_texture_array(TEXTURE_OFFSET,1,1,1,0,2))
        device.set_primitive_topology(2,0)
        pack_vertices(memory,False,[point(False,2,3)])
        memory.write(VRAM_BASE+0x5200,struct.pack("<I",0))
        records(memory,[(0,0,1)])
        command=[DRAW,VERTEX_OFFSET,0x5200,1,INSTANCES,1]
        helper.write(memory,ring,14,command[:-1]); ring.write_pointer=3
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),0)
        self.assertEqual(ring.read_pointer,14); self.assertEqual(device.pixel(2,3),0)
        helper.write(memory,ring,3,[1]); ring.write_pointer=4
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),1)
        self.assertEqual(device.pixel(2,3),0xff00ff00); self.assertEqual(device.texture_layer,0)

    def test_guest_draws_both_layered_forms_on_all_backends(self):
        shaded_offset=0x4400
        commands=[59,TEXTURE_OFFSET,1,1,1,0,3,60,2,43,2,0,18,7,1,
                  DRAW,VERTEX_OFFSET,INDEX_OFFSET,1,INSTANCES,3,
                  SHADED,shaded_offset,INDEX_OFFSET,1,INSTANCES,3,3,132,0xffffffff]
        image=parse_pe(make_gpu_pe(commands))
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.memory.write(TEXTURE_ADDRESS,struct.pack("<3I",0xff0000ff,0xff00ff00,0xffff0000))
                pack_vertices(cpu.memory,False,[point(False,1,0)])
                pack_vertices(cpu.memory,True,[point(True,1,2,color=0xff808080)],shaded_offset)
                put_index_buffer(cpu.memory,4,[0]); records(cpu.memory,[(0,0,0),(2,0,1),(4,0,2)])
                cpu.run(max_steps=100)
                self.assertEqual(cpu.regs["rax"],1); self.assertEqual(cpu.gpu.fence,132)
                self.assertEqual([cpu.gpu.pixel(x,0) for x in (1,3,5)],
                                 [0xff0000ff,0xff00ff00,0xffff0000])
                self.assertEqual([cpu.gpu.pixel(x,2) for x in (1,3,5)],
                                 [0xff000080,0xff008000,0xff800000])
                self.assertEqual(cpu.gpu.texture_layer,2)
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()


if __name__=="__main__": unittest.main()
