"""Nonindexed indirect translated batches into explicit sample planes."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe
from tests.test_gpu_guarded_clip import CROSSING, pack
from tests.test_gpu_indirect import ARGS, INST, COLOR, geometry, instance_bytes, configure
from tests.test_gpu_multisample_depth import DS, DS_SIZE, PIXELS
from tests.test_gpu_multisample_indexed import VERTICES, index_bytes, surfaces
from tests.test_gpu_multisample_texture import VERT, INDEX
from tests.test_gpu_resolve import COMMANDS, SIZE, SOURCE, memory
from tests.test_gpu_texture_array import state
from tests.test_gpu_vertices_indirect import argument
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_DRAW_MULTISAMPLE_VERTICES_INDIRECT, CMD_CLIP_PROJECT_GUARDED_TRIANGLES,
    CMD_FENCE, CMD_END, CommandRing, DEPTH_MAX, GpuDevice, MAX_MULTISAMPLE_INDICES,
    MAX_VERTICES, MAX_INSTANCES, TOPOLOGY_TRIANGLES, TOPOLOGY_STRIP, TOPOLOGY_FAN,
    TOPOLOGY_POINTS, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

MAX=0x7fffffff
CLIP,CLIPPED=0x30000,0x40000


def direct(gpu,mode,samples,count,instances):
    if mode==1:
        return gpu.draw_multisample_shaded_instanced(SOURCE,DS,samples,VERT,INDEX,count,INST,instances)
    return gpu.draw_multisample_textured_array_instanced(
        SOURCE,DS,samples,VERT,INDEX,count,INST,instances,int(mode==5))


class MultisampleVerticesIndirectTests(unittest.TestCase):
    def test_all_three_modes_and_patterns_match_compact_indexed_batches(self):
        rng=random.Random(10801)
        cases=((TOPOLOGY_TRIANGLES,(0,1,2,2,1,3)),
               (TOPOLOGY_STRIP,(0,1,2,3)),
               (TOPOLOGY_FAN,(0,1,3,2)))
        checks=0
        for samples in (2,4,8):
            for mode in (1,4,5):
                for topology,indices in cases:
                    for width in (2,4):
                        for case in range(2):
                            mem,ref_mem=memory(),memory();gpu,ref=GpuDevice(mem),GpuDevice(ref_mem)
                            initial=rng.randbytes(samples*SIZE)
                            ds=struct.pack("<II",DEPTH_MAX,17)*(samples*PIXELS)
                            positions=rng.sample([(x,y) for x in range(8) for y in range(8)],samples)
                            for m,g in ((mem,gpu),(ref_mem,ref)):
                                configure(m,g,case+checks,topology,width)
                                m.write(VRAM_BASE+0x1d000,bytes(v for pos in positions for v in pos))
                                self.assertTrue(g.set_multisample_positions(samples,0x1d000))
                                m.write(VRAM_BASE+SOURCE,initial)
                                m.write(VRAM_BASE+DS,ds)
                            selected=tuple(VERTICES[i] for i in indices)
                            bad=(MAX,MAX,0,0,0,0,0)
                            instances=((-1,2,1),(3,-1,0))
                            first,first_instance=case+1,2-case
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
                            self.assertTrue(gpu.draw_multisample_vertices_indirect(
                                SOURCE,DS,samples,VERT,INST+1,ARGS,mode))
                            self.assertTrue(direct(ref,mode,samples,len(selected),len(instances)))
                            self.assertEqual(surfaces(mem,samples),surfaces(ref_mem,samples),
                                             (mode,samples,topology,width,case))
                            self.assertEqual(state(gpu),old)
                            self.assertEqual(gpu.base_vertex,MAX)
                            self.assertEqual(gpu.present(),bytes(SIZE))
                            self.assertEqual(gpu.depth,[DEPTH_MAX]*PIXELS)
                            self.assertEqual(gpu.stencil,bytearray(PIXELS))
                            self.assertEqual(mem.read(VRAM_BASE+ARGS,16),args)
                            checks+=1
        self.assertEqual(checks,108)

    def test_zero_counts_require_only_complete_argument_and_structural_planes(self):
        off=VRAM_SIZE-16
        for length,perm in ((15,"r"),(16,"w"),(16,"r")):
            mem=Memory();mem.map(VRAM_BASE+off,length,perm,argument(0,64,DEPTH_MAX,DEPTH_MAX)[:length])
            gpu=GpuDevice(mem)
            for mode in (1,4,5):
                self.assertEqual(gpu.draw_multisample_vertices_indirect(SOURCE,DS,4,VERT,INST,off,mode),
                                 length==16 and perm=="r")
        mem=memory();gpu=GpuDevice(mem)
        for n,m,ok in ((0,0,True),(MAX_MULTISAMPLE_INDICES,0,True),(0,MAX_INSTANCES,True),
                       (MAX_MULTISAMPLE_INDICES+1,0,False),(0,MAX_INSTANCES+1,False)):
            mem.write(VRAM_BASE+ARGS,argument(n,m,DEPTH_MAX,DEPTH_MAX))
            self.assertEqual(gpu.draw_multisample_vertices_indirect(SOURCE,DS,4,VERT,INST,ARGS,5),ok)
        mem.write(VRAM_BASE+ARGS,argument(0,0))
        for args in ((SOURCE,SOURCE,4,VERT,INST,ARGS,1),
                     (SOURCE,DS,3,VERT,INST,ARGS,1),
                     (SOURCE,DS,4,VERT+1,INST,ARGS,1),
                     (SOURCE,DS,4,VERT,INST,ARGS,2),
                     (SOURCE,DS,4,VERT,INST,ARGS+1,1)):
            self.assertFalse(gpu.draw_multisample_vertices_indirect(*args))
        self.assertTrue(gpu.set_primitive_topology(TOPOLOGY_POINTS,0))
        self.assertFalse(gpu.draw_multisample_vertices_indirect(SOURCE,DS,4,VERT,INST,ARGS,1))

    def test_exact_selected_spans_skip_unmapped_prefix(self):
        offset=0x80000
        start=4093
        first_instance=31
        vertices=b"".join(struct.pack("<iiII",x,y,1,COLOR) for x,y in ((1,1),(7,1),(1,7)))
        for vertex_size,instance_size,ok in ((48,8,True),(47,8,False),(48,7,False)):
            mem=Memory()
            mem.map(VRAM_BASE,SIZE,"rw")
            mem.map(VRAM_BASE+SOURCE,2*SIZE,"rw")
            mem.map(VRAM_BASE+DS,2*DS_SIZE,"rw",struct.pack("<II",DEPTH_MAX,0)*(2*PIXELS))
            mem.map(VRAM_BASE+offset+start*16,vertex_size,"r",vertices[:vertex_size])
            mem.map(VRAM_BASE+INST+first_instance*8,instance_size,"r",bytes(instance_size))
            mem.map(VRAM_BASE+ARGS,16,"r",argument(3,1,start,first_instance))
            gpu=GpuDevice(mem)
            self.assertEqual(gpu.draw_multisample_vertices_indirect(SOURCE,DS,2,offset,INST,ARGS,1),ok)
            for plane in range(2):
                self.assertEqual(mem.read(VRAM_BASE+SOURCE+plane*SIZE+(2*64+2)*4,4),
                                 struct.pack("<I",COLOR if ok else 0))

    def test_bad_arguments_and_late_instance_preflight_no_partial_publication(self):
        mem=memory();gpu=GpuDevice(mem)
        configure(mem,gpu,0,TOPOLOGY_TRIANGLES,2)
        mem.write(VRAM_BASE+VERT,geometry(5,VERTICES[:3]))
        mem.write(VRAM_BASE+INST,instance_bytes(5,((0,0,0),(4,4,0))))
        mem.write(VRAM_BASE+SOURCE,b"!"*(4*SIZE))
        mem.write(VRAM_BASE+DS,struct.pack("<II",DEPTH_MAX,6)*(4*PIXELS))
        before=(surfaces(mem,4),gpu.present(),state(gpu))
        for record in (argument(3,1,DEPTH_MAX),argument(3,1,0,DEPTH_MAX),
                       argument(MAX_MULTISAMPLE_INDICES,2),argument(3,MAX_INSTANCES+1),
                       argument(2,1),argument(3,1,MAX_VERTICES-2)):
            mem.write(VRAM_BASE+ARGS,record)
            self.assertFalse(gpu.draw_multisample_vertices_indirect(SOURCE,DS,4,VERT,INST,ARGS,5))
        mem.write(VRAM_BASE+ARGS,argument(3,2))
        for second in ((MAX,0,0),(0,0,2)):
            mem.write(VRAM_BASE+INST,instance_bytes(5,((0,0,0),second)))
            self.assertFalse(gpu.draw_multisample_vertices_indirect(SOURCE,DS,4,VERT,INST,ARGS,5))
        mem.write(VRAM_BASE+INST,instance_bytes(5,((0,0,0),(4,4,0))))
        bad=bytearray(geometry(5,VERTICES[:3]));bad[-8:-4]=bytes(4)
        mem.write(VRAM_BASE+VERT,bad)
        self.assertFalse(gpu.draw_multisample_vertices_indirect(SOURCE,DS,4,VERT,INST,ARGS,5))
        self.assertEqual((surfaces(mem,4),gpu.present(),state(gpu)),before)
        mem.write(VRAM_BASE+VERT,geometry(5,VERTICES[:3]))
        mem.write(VRAM_BASE+DS+4*DS_SIZE-4,struct.pack("<I",256))
        malformed=surfaces(mem,4)
        self.assertFalse(gpu.draw_multisample_vertices_indirect(SOURCE,DS,4,VERT,INST,ARGS,5))
        self.assertEqual(surfaces(mem,4),malformed)

    def test_argument_geometry_and_instance_alias_and_wrapped_retry(self):
        mem,ref_mem=memory(),memory();gpu,ref=GpuDevice(mem),GpuDevice(ref_mem)
        raw=b"".join(struct.pack("<iiII",*v,1,COLOR) for v in ((0,0),(6,0),(0,6)))
        translations=struct.pack("<4i",0,0,20,0)
        for m,g in ((mem,gpu),(ref_mem,ref)):
            m.write(VRAM_BASE+DS,struct.pack("<II",DEPTH_MAX,0)*(2*PIXELS))
            m.write(VRAM_BASE+SOURCE,argument(3,2))
            m.write(VRAM_BASE+SOURCE+16,raw)
            m.write(VRAM_BASE+SOURCE+64,translations)
        ref_mem.write(VRAM_BASE+VERT,raw)
        ref_mem.write(VRAM_BASE+INDEX,index_bytes((0,1,2),4))
        ref_mem.write(VRAM_BASE+INST,translations)
        self.assertTrue(gpu.draw_multisample_vertices_indirect(SOURCE,DS,2,SOURCE+16,SOURCE+64,SOURCE,1))
        self.assertTrue(direct(ref,1,2,3,2))
        self.assertEqual(surfaces(mem,2),surfaces(ref_mem,2))
        mem.write(VRAM_BASE+SOURCE,bytes(2*SIZE))
        mem.write(VRAM_BASE+DS,struct.pack("<II",DEPTH_MAX,0)*(2*PIXELS))
        mem.write(VRAM_BASE+VERT,raw)
        mem.write(VRAM_BASE+INST,translations)
        mem.write(VRAM_BASE+ARGS,argument(3,2,MAX_VERTICES))
        ring=CommandRing(gpu,COMMANDS,16)
        ring.read_pointer=ring.write_pointer=14
        words=[CMD_DRAW_MULTISAMPLE_VERTICES_INDIRECT,SOURCE,DS,2,VERT,INST,ARGS,1,CMD_FENCE,108]
        old=surfaces(mem,2)
        for i,v in enumerate(words):
            mem.write(COMMANDS+4*((14+i)%16),struct.pack("<I",v))
        ring.write_pointer=(14+len(words))%16
        self.assertEqual(ring.doorbell(),0)
        self.assertEqual(ring.read_pointer,14)
        self.assertEqual(surfaces(mem,2),old)
        mem.write(VRAM_BASE+ARGS,argument(3,2))
        self.assertEqual(ring.doorbell(),2)
        self.assertEqual(gpu.fence,108)
        for plane in range(2):
            for x in (0,20):
                self.assertEqual(mem.read(VRAM_BASE+SOURCE+plane*SIZE+4*x,4),struct.pack("<I",COLOR))

    def test_authored_guarded_clip_count_drives_sample_planes(self):
        commands=[CMD_CLIP_PROJECT_GUARDED_TRIANGLES,CLIP,CLIPPED+16,3,24,ARGS,0,0,16,16,256,COLOR,
                  CMD_DRAW_MULTISAMPLE_VERTICES_INDIRECT,SOURCE,DS,2,CLIPPED,INST,ARGS,1,
                  CMD_CLIP_PROJECT_GUARDED_TRIANGLES,CLIP,CLIPPED+16,3,24,ARGS,0,0,16,16,512,0xffffffff,
                  CMD_DRAW_MULTISAMPLE_VERTICES_INDIRECT,SOURCE,DS,2,CLIPPED,INST,ARGS,1,
                  CMD_FENCE,108,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.memory.write(VRAM_BASE+CLIP,pack(CROSSING))
                cpu.memory.write(VRAM_BASE+ARGS,argument(0,2,1,1))
                cpu.memory.write(VRAM_BASE+INST,struct.pack("<6i",MAX,MAX,0,0,20,0))
                cpu.memory.write(VRAM_BASE+DS,struct.pack("<II",DEPTH_MAX,0)*(2*PIXELS))
                cpu.gpu.set_base_vertex(MAX)
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,108)
                self.assertEqual(cpu.gpu.base_vertex,MAX)
                self.assertEqual(cpu.memory.read(VRAM_BASE+ARGS,16),argument(0,2,1,1))
                for plane in range(2):
                    colors=cpu.memory.read(VRAM_BASE+SOURCE+plane*SIZE,SIZE)
                    records=cpu.memory.read(VRAM_BASE+DS+plane*DS_SIZE,DS_SIZE)
                    for y in range(64):
                        for x in range(64):
                            inside=y<16 and (x<16 or 20<=x<36)
                            self.assertEqual(struct.unpack_from("<I",colors,4*(64*y+x))[0],
                                             COLOR if inside else 0)
                            self.assertEqual(struct.unpack_from("<II",records,8*(64*y+x)),
                                             (0x80000000 if inside else DEPTH_MAX,0))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
