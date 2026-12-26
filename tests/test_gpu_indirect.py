"""Checked memory-sourced draw arguments, compared to compact direct batches."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands
from tests.test_gpu_multisample_depth import DS, DS_SIZE, PIXELS
from tests.test_gpu_multisample_indexed import CASES, VERTICES, index_bytes, surfaces
from tests.test_gpu_multisample_texture import INDEX, TEX, VERT, vertex_bytes
from tests.test_gpu_resolve import COMMANDS, SIZE, SOURCE, memory
from tests.test_gpu_texture_array import state
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_DRAW_INDEXED_INDIRECT, CMD_DRAW_MULTISAMPLE_INDEXED_INDIRECT, CMD_END,
    CMD_FENCE, CMD_RUN_SCALAR, CMD_SET_DEPTH_STATE, CommandRing, DEPTH_MAX, GpuDevice, MAX_INDICES,
    MAX_INSTANCES, MAX_MULTISAMPLE_INDICES, TOPOLOGY_FAN, TOPOLOGY_LINES,
    TOPOLOGY_POINTS, TOPOLOGY_STRIP, TOPOLOGY_TRIANGLES, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

INST=0x1a000
ARGS=0x1b000
CODE=0x1c000
COLOR=0xff405060
TRIANGLE=((2,2),(10,2),(2,10))


def argument(indices,instances,first_index=0,base=0,first_instance=0):
    return struct.pack("<IIIiI",indices,instances,first_index,base,first_instance)


def geometry(mode,vertices):
    if mode==0:return b"".join(struct.pack("<ii",*v[:2]) for v in vertices)
    if mode==1:return b"".join(struct.pack("<iiII",*v[:3],v[6]) for v in vertices)
    return vertex_bytes(tuple(v if mode in (3,5) else v[:6] for v in vertices))


def instance_bytes(mode,values):
    return b"".join(struct.pack("<iiI",*i) if mode>=4 else struct.pack("<ii",*i[:2])
                    for i in values)


def direct(gpu,mode,n,m):
    args=(VERT,INDEX,n,INST,m)
    calls=(lambda *a:gpu.draw_indexed_instanced(*a,COLOR),
           gpu.draw_indexed_shaded_instanced,gpu.draw_textured_instanced,
           gpu.draw_textured_shaded_instanced,gpu.draw_textured_array_instanced,
           gpu.draw_textured_array_shaded_instanced)
    return calls[mode](*args)


def configure(mem,gpu,case,topology,width):
    mem.write(VRAM_BASE+TEX,bytes((20,40,60,255,90,120,110,255,
                                  80,70,30,255,190,20,170,255,
                                  110,10,220,255,10,40,120,255,
                                  20,170,90,255,70,60,10,255)))
    assert gpu.set_texture_array(TEX,2,2,1,0,2)
    assert gpu.set_texture_layer(1)
    assert gpu.set_index_format(width)
    assert gpu.set_primitive_topology(topology,int(topology in (TOPOLOGY_STRIP,TOPOLOGY_FAN)))
    assert gpu.set_depth_state(7,1)
    assert gpu.set_stencil_state(1,7,0,255,255,0,0,3)
    assert gpu.set_blend(case%4)
    assert gpu.set_fill_mode(case%2)
    gpu.set_scissor(0,0,19,17)


def prepare(mem,ref_mem,mode,logical,width,base,instances,first_index,first_instance):
    # Independently build a compact direct reference containing just the
    # selected geometry. Skipped index and instance records are invalid.
    prefix=(VERTICES[0],)*max(base,0)
    indices=tuple(None if i is None else i+max(-base,0) for i in logical)
    mem.write(VRAM_BASE+VERT,geometry(mode,prefix+VERTICES))
    mem.write(VRAM_BASE+INDEX+1,index_bytes((0xfff0,)*first_index+indices+(0xfff0,),width))
    bad=(0x7fffffff,0x7fffffff,0xffff)
    mem.write(VRAM_BASE+INST+1,instance_bytes(mode,(bad,)*first_instance+instances+(bad,)))
    mem.write(VRAM_BASE+ARGS,argument(len(indices),len(instances),first_index,base,first_instance))
    ref_mem.write(VRAM_BASE+VERT,geometry(mode,VERTICES))
    ref_mem.write(VRAM_BASE+INDEX,index_bytes(logical,width))
    ref_mem.write(VRAM_BASE+INST,instance_bytes(mode,instances))


class IndirectTests(unittest.TestCase):
    def test_all_six_layouts_and_selected_ranges_match_compact_direct_draw(self):
        rng=random.Random(84001)
        cases=CASES+((TOPOLOGY_POINTS,(0,1,4),()),(TOPOLOGY_LINES,(0,1,2,3),()))
        count=0
        for mode in range(6):
            for width in (2,4):
                for topology,logical,_ in cases:
                    for base in (-2,2):
                        mem,ref_mem=memory(),memory();gpu,ref=GpuDevice(mem),GpuDevice(ref_mem)
                        initial=rng.randbytes(SIZE)
                        for m,g in ((mem,gpu),(ref_mem,ref)):
                            m.write(VRAM_BASE,initial)
                            configure(m,g,count,topology,width)
                        instances=((-1,2,1),(3,-1,0),(1,0,1))
                        prepare(mem,ref_mem,mode,logical,width,base,instances,2,1)
                        old_state=state(gpu);gpu.set_base_vertex(0x7fffffff)
                        self.assertTrue(gpu.draw_indexed_indirect(VERT,INDEX+1,INST+1,ARGS,mode,COLOR))
                        self.assertTrue(direct(ref,mode,len(logical),len(instances)))
                        self.assertTrue(gpu.present()==ref.present(),(mode,width,topology,base))
                        self.assertEqual(gpu.depth,ref.depth)
                        self.assertEqual(gpu.stencil,ref.stencil)
                        self.assertEqual(gpu.base_vertex,0x7fffffff)
                        self.assertEqual(state(gpu),old_state)
                        self.assertEqual(mem.read(VRAM_BASE+ARGS,20),argument(len(logical),3,2,base,1))
                        count+=1
        self.assertEqual(count,120)

    def test_all_three_sample_layouts_and_patterns_match_compact_direct_draw(self):
        rng=random.Random(85001);count=0
        for samples in (2,4,8):
            for mode in (1,4,5):
                for width in (2,4):
                    for topology,logical,_ in CASES:
                        for base in (-2,2):
                            mem,ref_mem=memory(),memory();gpu,ref=GpuDevice(mem),GpuDevice(ref_mem)
                            initial=rng.randbytes(samples*SIZE)
                            ds=struct.pack("<II",DEPTH_MAX,17)*(samples*PIXELS)
                            positions=rng.sample([(x,y) for x in range(8) for y in range(8)],samples)
                            for m,g in ((mem,gpu),(ref_mem,ref)):
                                configure(m,g,count,topology,width)
                                m.write(VRAM_BASE+0x1d000,bytes(v for pos in positions for v in pos))
                                self.assertTrue(g.set_multisample_positions(samples,0x1d000))
                                m.write(VRAM_BASE+SOURCE,initial);m.write(VRAM_BASE+DS,ds)
                            instances=((-2,1,0),(4,-1,1))
                            prepare(mem,ref_mem,mode,logical,width,base,instances,3,2)
                            gpu.set_base_vertex(0xffffffff);old=state(gpu)
                            self.assertTrue(gpu.draw_multisample_indexed_indirect(
                                SOURCE,DS,samples,VERT,INDEX+1,INST+1,ARGS,mode))
                            if mode==1:
                                self.assertTrue(ref.draw_multisample_shaded_instanced(
                                    SOURCE,DS,samples,VERT,INDEX,len(logical),INST,2))
                            else:
                                self.assertTrue(ref.draw_multisample_textured_array_instanced(
                                    SOURCE,DS,samples,VERT,INDEX,len(logical),INST,2,int(mode==5)))
                            self.assertTrue(surfaces(mem,samples)==surfaces(ref_mem,samples),
                                            (mode,samples,width,topology,base))
                            self.assertEqual(gpu.base_vertex,-1);self.assertEqual(state(gpu),old)
                            self.assertEqual(gpu.present(),bytes(SIZE))
                            count+=1
        self.assertEqual(count,108)

    def test_zero_counts_exact_argument_permissions_and_no_other_access(self):
        off=VRAM_SIZE-20
        for length,perms in ((19,"r"),(20,"w"),(20,"r")):
            mem=Memory();mem.map(VRAM_BASE+off,length,perms,argument(0,64,0xffffffff,-7,0xffffffff)[:length])
            gpu=GpuDevice(mem);gpu.set_base_vertex(123)
            self.assertEqual(gpu.draw_indexed_indirect(1,2,3,off,5,COLOR),
                             length==20 and perms=="r")
            self.assertEqual(gpu.base_vertex,123)
            self.assertEqual(gpu.draw_multisample_indexed_indirect(
                SOURCE,DS,4,VERT,INDEX,INST,off,5),length==20 and perms=="r")
        mem=memory();gpu=GpuDevice(mem)
        for n,m,ok in ((0,0,True),(MAX_INDICES,0,True),(0,MAX_INSTANCES,True),
                       (MAX_INDICES+1,0,False),(0,MAX_INSTANCES+1,False)):
            mem.write(VRAM_BASE+ARGS,argument(n,m,0xffffffff,-1,0xffffffff))
            self.assertEqual(gpu.draw_indexed_indirect(1,2,3,ARGS,0,COLOR),ok)

    def test_bad_arguments_leave_outputs_and_base_unchanged(self):
        mem=memory();gpu=GpuDevice(mem)
        mem.write(VRAM_BASE+VERT,b"".join(struct.pack("<ii",*v) for v in TRIANGLE))
        mem.write(VRAM_BASE+INDEX,struct.pack("<3I",0,1,2))
        mem.write(VRAM_BASE+INST,struct.pack("<ii",0,0))
        gpu.clear(0x12345678);gpu.set_base_vertex(23)
        old=gpu.present()
        for record in (argument(3,1,0xffffffff),argument(3,1,0,0,0xffffffff),
                       argument(3,1,0,-1),argument(3,1,0,0x7fffffff),
                       argument(MAX_INDICES,2),argument(3,MAX_INSTANCES+1),
                       argument(2,1)):
            mem.write(VRAM_BASE+ARGS,record)
            self.assertFalse(gpu.draw_indexed_indirect(VERT,INDEX,INST,ARGS,0,COLOR))
            self.assertEqual(gpu.present(),old);self.assertEqual(gpu.base_vertex,23)
        mem.write(VRAM_BASE+ARGS,argument(3,1))
        for index,bad in ((0,-1),(1,VRAM_SIZE),(2,True),(3,ARGS+1),(3,VRAM_SIZE-16),
                          (4,6),(4,True),(5,0x100000000)):
            args=[VERT,INDEX,INST,ARGS,0,COLOR];args[index]=bad
            self.assertFalse(gpu.draw_indexed_indirect(*args))
        mem.write(VRAM_BASE+ARGS,argument(MAX_MULTISAMPLE_INDICES,2))
        self.assertFalse(gpu.draw_multisample_indexed_indirect(SOURCE,DS,4,VERT,INDEX,INST,ARGS,1))
        mem.write(VRAM_BASE+ARGS,argument(0,0))
        self.assertFalse(gpu.draw_multisample_indexed_indirect(SOURCE,SOURCE,4,VERT,INDEX,INST,ARGS,1))
        self.assertFalse(gpu.draw_multisample_indexed_indirect(SOURCE,DS,4,VERT+1,INDEX,INST,ARGS,1))
        self.assertFalse(gpu.draw_multisample_indexed_indirect(SOURCE,DS,4,VERT,INDEX,INST,ARGS,2))
        self.assertEqual(gpu.present(),old)

    def test_alias_snapshot_and_wrapped_ring_retry(self):
        mem=memory();gpu=GpuDevice(mem);gpu.set_base_vertex(17)
        mem.write(VRAM_BASE+VERT,b"".join(struct.pack("<ii",*v) for v in ((0,0),(6,0),(0,6))))
        mem.write(VRAM_BASE+INDEX,struct.pack("<3I",0,1,2))
        mem.write(VRAM_BASE+INST,struct.pack("<4i",0,0,20,0))
        # The first primitive overwrites its own argument record. Both
        # instances nevertheless use the snapshotted original count/base.
        mem.write(VRAM_BASE,argument(3,2))
        self.assertTrue(gpu.draw_indexed_indirect(VERT,INDEX,INST,0,0,COLOR))
        self.assertEqual(gpu.pixel(0,0),COLOR);self.assertEqual(gpu.pixel(20,0),COLOR)
        self.assertEqual(gpu.base_vertex,17)
        gpu.clear(0);mem.write(VRAM_BASE+ARGS,argument(3,2,0,-1))
        words=[CMD_DRAW_INDEXED_INDIRECT,VERT,INDEX,INST,ARGS,0,COLOR]
        ring=CommandRing(gpu,COMMANDS,16);ring.read_pointer=ring.write_pointer=14
        for i,v in enumerate(words):
            write_commands(mem,[v],COMMANDS+(14+i)%16*4)
            ring.write_pointer=(15+i)%16
            self.assertEqual(ring.doorbell(),0)
            self.assertEqual(gpu.present(),bytes(SIZE));self.assertEqual(gpu.base_vertex,17)
        mem.write(VRAM_BASE+ARGS,argument(3,2))
        self.assertEqual(ring.doorbell(),1)
        self.assertEqual(gpu.pixel(20,0),COLOR);self.assertEqual(gpu.base_vertex,17)

    def test_authored_guest_generates_index_count_before_draw(self):
        # s_mov_b32 s0, 3 / s_endpgm writes an actual scalar dispatch result
        # into the record. A second zero-count dispatch suppresses a draw.
        commands=[CMD_RUN_SCALAR,CODE,2,ARGS,
                  CMD_DRAW_INDEXED_INDIRECT,VERT,INDEX,INST,ARGS,0,COLOR,
                  CMD_SET_DEPTH_STATE,7,1,
                  CMD_DRAW_MULTISAMPLE_INDEXED_INDIRECT,SOURCE,DS,2,VERT+0x100,INDEX,INST,ARGS,1,
                  CMD_RUN_SCALAR,CODE+8,1,ARGS,
                  CMD_DRAW_INDEXED_INDIRECT,VERT,INDEX,INST,ARGS,0,0xffffffff,
                  CMD_FENCE,84,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.memory.write(VRAM_BASE+VERT,b"".join(struct.pack("<ii",*v) for v in TRIANGLE))
                cpu.memory.write(VRAM_BASE+VERT+0x100,b"".join(struct.pack("<iiII",*v,1,COLOR) for v in TRIANGLE))
                cpu.memory.write(VRAM_BASE+INDEX,struct.pack("<3I",2,3,4))
                cpu.memory.write(VRAM_BASE+INST,struct.pack("<ii",0,0))
                cpu.memory.write(VRAM_BASE+ARGS,argument(0,1,0,-2,0))
                cpu.memory.write(VRAM_BASE+CODE,struct.pack("<3I",0xbe800383,0xbf810000,0xbf810000))
                cpu.gpu.set_base_vertex(123)
                cpu.run(max_steps=100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,84)
                self.assertEqual(cpu.gpu.pixel(3,3),COLOR)
                for plane in range(2):
                    self.assertEqual(cpu.memory.read(VRAM_BASE+SOURCE+plane*SIZE+(3*64+3)*4,4),
                                     struct.pack("<I",COLOR))
                self.assertEqual(cpu.gpu.base_vertex,123)
                self.assertEqual(cpu.memory.read(VRAM_BASE+ARGS,20),argument(0,1,0,-2,0))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()


if __name__=="__main__":
    unittest.main()
