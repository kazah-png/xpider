"""Nonindexed instanced indirect draws, including GPU-produced vertex counts."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe
from tests.test_gpu_clip import TRIANGLES, pack
from tests.test_gpu_indirect import (ARGS, INST, COLOR, geometry, instance_bytes,
                                    configure, direct)
from tests.test_gpu_multisample_indexed import VERTICES, index_bytes
from tests.test_gpu_multisample_texture import VERT, INDEX
from tests.test_gpu_resolve import COMMANDS, SIZE, memory
from tests.test_gpu_texture_array import state
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_DRAW_VERTICES_INDIRECT, CMD_CLIP_PROJECT_TRIANGLES, CMD_END, CMD_FENCE,
    CommandRing, DEPTH_MAX, GpuDevice, MAX_VERTICES, MAX_INSTANCES,
    TOPOLOGY_TRIANGLES, TOPOLOGY_STRIP, TOPOLOGY_POINTS, TOPOLOGY_LINES,
    TOPOLOGY_LINE_STRIP, TOPOLOGY_FAN, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

CLIP = 0x30000
CLIPPED = 0x40000
MAX = 0x7fffffff


def argument(count, instances, first=0, first_instance=0):
    return struct.pack("<4I",count,instances,first,first_instance)


class VerticesIndirectTests(unittest.TestCase):
    def test_six_layouts_and_topologies_match_independent_compact_indexed_batches(self):
        rng=random.Random(10001)
        cases=((TOPOLOGY_TRIANGLES,(0,1,2,2,1,3)),
               (TOPOLOGY_STRIP,(0,1,2,3)),
               (TOPOLOGY_FAN,(0,1,3,2)),
               (TOPOLOGY_POINTS,(0,1,4)),
               (TOPOLOGY_LINES,(0,1,2,3)),
               (TOPOLOGY_LINE_STRIP,(0,1,3,2,4)))
        checks=0
        for mode in range(6):
            for topology,indices in cases:
                for width in (2,4):
                    for case in range(2):
                        mem,ref_mem=memory(),memory()
                        gpu,ref=GpuDevice(mem),GpuDevice(ref_mem)
                        initial=rng.randbytes(SIZE)
                        for m,g in ((mem,gpu),(ref_mem,ref)):
                            m.write(VRAM_BASE,initial)
                            configure(m,g,case+checks,topology,width)
                        selected=tuple(VERTICES[i] for i in indices)
                        bad=(MAX,MAX,0,0,0,0,0)
                        instances=((-1,2,1),(3,-1,0),(1,0,1))
                        first=case+1;first_instance=2-case
                        mem.write(VRAM_BASE+VERT,geometry(mode,(bad,)*first+selected+(bad,)))
                        poison=(MAX,MAX,0xffffffff)
                        mem.write(VRAM_BASE+INST+1,instance_bytes(mode,(poison,)*first_instance+instances+(poison,)))
                        args=argument(len(selected),len(instances),first,first_instance)
                        mem.write(VRAM_BASE+ARGS,args)
                        ref_mem.write(VRAM_BASE+VERT,geometry(mode,selected))
                        ref_mem.write(VRAM_BASE+INDEX,index_bytes(tuple(range(len(selected))),width))
                        ref_mem.write(VRAM_BASE+INST,instance_bytes(mode,instances))
                        self.assertTrue(gpu.set_base_vertex(0x7fffffff))
                        old=state(gpu)
                        self.assertTrue(gpu.draw_vertices_indirect(VERT,INST+1,ARGS,mode,COLOR))
                        self.assertTrue(direct(ref,mode,len(selected),len(instances)))
                        self.assertTrue(gpu.present()==ref.present(),(mode,topology,width,case))
                        self.assertEqual(gpu.depth,ref.depth)
                        self.assertEqual(gpu.stencil,ref.stencil)
                        self.assertEqual(state(gpu),old)
                        self.assertEqual(gpu.base_vertex,MAX)
                        self.assertEqual(mem.read(VRAM_BASE+ARGS,16),args)
                        checks+=1
        self.assertEqual(checks,144)

    def test_zero_counts_require_only_complete_argument_record(self):
        off=VRAM_SIZE-16
        for length,perm in ((15,"r"),(16,"w"),(16,"r")):
            mem=Memory();mem.map(VRAM_BASE+off,length,perm,argument(0,64,DEPTH_MAX,DEPTH_MAX)[:length])
            gpu=GpuDevice(mem)
            for mode in range(6):
                self.assertEqual(gpu.draw_vertices_indirect(1,2,off,mode,COLOR),length==16 and perm=="r")
        mem=memory();gpu=GpuDevice(mem)
        for n,m,ok in ((0,0,True),(MAX_VERTICES,0,True),(0,MAX_INSTANCES,True),
                       (MAX_VERTICES+1,0,False),(0,MAX_INSTANCES+1,False)):
            mem.write(VRAM_BASE+ARGS,argument(n,m,DEPTH_MAX,DEPTH_MAX))
            self.assertEqual(gpu.draw_vertices_indirect(1,2,ARGS,5,COLOR),ok)

    def test_exact_selected_spans_skip_unmapped_prefix(self):
        # Only selected bytes are mapped, not the preceding vertex/instance records.
        offset=0x50000
        start=4093
        first_instance=31
        vertices=struct.pack("<6i",1,1,7,1,1,7)
        for vertex_size,instance_size,ok in ((24,8,True),(23,8,False),(24,7,False)):
            mem=Memory()
            mem.map(VRAM_BASE,SIZE,"rw")
            mem.map(VRAM_BASE+offset+start*8,vertex_size,"r",vertices[:vertex_size])
            mem.map(VRAM_BASE+INST+first_instance*8,instance_size,"r",bytes(instance_size))
            mem.map(VRAM_BASE+ARGS,16,"r",argument(3,1,start,first_instance))
            gpu=GpuDevice(mem)
            self.assertEqual(gpu.draw_vertices_indirect(offset,INST,ARGS,0,COLOR),ok)
            self.assertEqual(gpu.pixel(2,2),COLOR if ok else 0)

    def test_bad_arguments_and_late_instance_preflight_no_partial_draw(self):
        mem=memory();gpu=GpuDevice(mem)
        configure(mem,gpu,0,TOPOLOGY_TRIANGLES,2)
        mem.write(VRAM_BASE+VERT,geometry(5,VERTICES[:3]))
        mem.write(VRAM_BASE+INST,instance_bytes(5,((0,0,0),(4,4,0))))
        gpu.clear(0x11223344)
        before=(gpu.present(),gpu.depth[:],gpu.stencil[:],state(gpu))
        for record in (argument(3,1,DEPTH_MAX),argument(3,1,0,DEPTH_MAX),
                       argument(MAX_VERTICES,2),argument(3,MAX_INSTANCES+1),
                       argument(2,1),argument(3,1,MAX_VERTICES-2)):
            mem.write(VRAM_BASE+ARGS,record)
            self.assertFalse(gpu.draw_vertices_indirect(VERT,INST,ARGS,5,COLOR))
        mem.write(VRAM_BASE+ARGS,argument(3,2))
        for index,bad in ((0,-1),(1,VRAM_SIZE),(0,True),(2,ARGS+1),(2,VRAM_SIZE-15),
                          (3,6),(3,True),(4,DEPTH_MAX+1)):
            args=[VERT,INST,ARGS,5,COLOR];args[index]=bad
            self.assertFalse(gpu.draw_vertices_indirect(*args))
        for second in ((MAX,0,0),(0,0,2)):
            mem.write(VRAM_BASE+INST,instance_bytes(5,((0,0,0),second)))
            self.assertFalse(gpu.draw_vertices_indirect(VERT,INST,ARGS,5,COLOR))
        mem.write(VRAM_BASE+INST,instance_bytes(5,((0,0,0),(4,4,0))))
        bad=bytearray(geometry(5,VERTICES[:3]));bad[-8:-4]=bytes(4)
        mem.write(VRAM_BASE+VERT,bad)
        self.assertFalse(gpu.draw_vertices_indirect(VERT,INST,ARGS,5,COLOR))
        self.assertEqual((gpu.present(),gpu.depth,gpu.stencil,state(gpu)),before)

    def test_argument_alias_and_wrapped_retry(self):
        mem=memory();gpu=GpuDevice(mem)
        mem.write(VRAM_BASE+VERT,struct.pack("<6i",0,0,6,0,0,6))
        mem.write(VRAM_BASE+INST,struct.pack("<4i",0,0,20,0))
        mem.write(VRAM_BASE,argument(3,2))
        self.assertTrue(gpu.draw_vertices_indirect(VERT,INST,0,0,COLOR))
        self.assertEqual((gpu.pixel(0,0),gpu.pixel(20,0)),(COLOR,COLOR))
        gpu.clear(0)
        mem.write(VRAM_BASE+ARGS,argument(3,2,MAX_VERTICES))
        ring=CommandRing(gpu,COMMANDS,16)
        ring.read_pointer=ring.write_pointer=14
        words=[CMD_DRAW_VERTICES_INDIRECT,VERT,INST,ARGS,0,COLOR,CMD_FENCE,100]
        for i,v in enumerate(words):
            mem.write(COMMANDS+4*((14+i)%16),struct.pack("<I",v))
        ring.write_pointer=(14+len(words))%16
        self.assertEqual(ring.doorbell(),0)
        self.assertEqual(ring.read_pointer,14)
        self.assertEqual(gpu.present(),bytes(SIZE))
        mem.write(VRAM_BASE+ARGS,argument(3,2))
        self.assertEqual(ring.doorbell(),2)
        self.assertEqual(gpu.fence,100)
        self.assertEqual((gpu.pixel(0,0),gpu.pixel(20,0)),(COLOR,COLOR))

    def test_authored_pe_clipping_produces_indirect_count_without_cpu_readback(self):
        commands=[CMD_CLIP_PROJECT_TRIANGLES,CLIP,CLIPPED+8,3,15,ARGS,0,0,16,16,
                  CMD_DRAW_VERTICES_INDIRECT,CLIPPED,INST,ARGS,0,COLOR,
                  CMD_CLIP_PROJECT_TRIANGLES,CLIP+36,CLIPPED+8,3,15,ARGS,0,0,16,16,
                  CMD_DRAW_VERTICES_INDIRECT,CLIPPED,INST,ARGS,0,0xffffffff,
                  CMD_FENCE,100,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.memory.write(VRAM_BASE+CLIP,pack(TRIANGLES[1]+TRIANGLES[4]))
                cpu.memory.write(VRAM_BASE+ARGS,argument(0,2,1,1))
                cpu.memory.write(VRAM_BASE+INST,struct.pack("<6i",MAX,MAX,0,0,20,0))
                cpu.gpu.set_base_vertex(MAX)
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,100)
                self.assertEqual(cpu.gpu.base_vertex,MAX)
                self.assertEqual(cpu.memory.read(VRAM_BASE+ARGS,16),argument(0,2,1,1))
                for y in range(64):
                    for x in range(64):
                        self.assertEqual(cpu.gpu.pixel(x,y),COLOR if y<16 and (x<8 or 20<=x<28) else 0)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
