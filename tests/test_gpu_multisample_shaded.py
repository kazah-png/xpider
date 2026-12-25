"""Indexed affine RGBA and depth at explicit independent sample positions."""
from fractions import Fraction
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands
from tests.test_gpu_multisample import POSITIONS, determinant, coverage
from tests.test_gpu_multisample_depth import DS, DS_SIZE, PIXELS
from tests.test_gpu_multisample_indexed import CASES, index_bytes, surfaces
from tests.test_gpu_multisample_texture import COMMANDS, INDEX, VERT
from tests.test_gpu_resolve import SIZE, SOURCE, memory
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_CLEAR_MULTISAMPLE_DEPTH_STENCIL, CMD_DRAW_MULTISAMPLE_SHADED_INDEXED,
    CMD_END, CMD_FENCE, CMD_RESOLVE_COLOR_RECT, CMD_SET_INDEX_FORMAT,
    CommandRing, DEPTH_MAX, GpuDevice, MAX_MULTISAMPLE_INDICES,
    TOPOLOGY_LINES, TOPOLOGY_POINTS, TOPOLOGY_LINE_STRIP, TOPOLOGY_STRIP,
    TOPOLOGY_TRIANGLES, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

VERTICES = ((0,0,51,0xff8080ff),(9,0,177,0x8090ff00),(0,9,91,0x9000ffff),
            (9,9,23,0xe0ff00ff),(4,3,11,0xff00ff80))


def vertex_bytes(vertices):
    return b"".join(struct.pack("<iiII",*v) for v in vertices)


def configure(gpu,case,sx=1,sy=1):
    assert gpu.set_alpha_state(case%8,case*19%256)
    assert gpu.set_depth_state((case+3)%8,case//2%2)
    assert gpu.set_depth_bias((case%5-2)&0xffffffff,0)
    assert gpu.set_color_mask(case%16)
    assert gpu.set_cull(case%3)
    gpu.set_viewport(sx,sy,7*sx,7*sy)
    gpu.set_scissor(2*sx,sy,5*sx,5*sy)
    if case%6<4:
        assert gpu.set_blend(case%6)
    elif case%6==4:
        assert gpu.set_logic_op(6)
    else:
        assert gpu.set_blend_equation(0,6,7,2,1,1)
    for face in (0,1):
        assert gpu.set_stencil_face(face,int((case+face)%3!=0),(case+face)%8,
                                   117,0xf0,0x0f,3,7,2)


class MultisampleShadedTests(unittest.TestCase):
    def test_scaled_ordinary_reference_all_topologies_and_index_widths(self):
        rng=random.Random(71409)
        case=0
        for samples,positions in POSITIONS.items():
            sx,sy=(4 if samples==8 else 2),2
            for width in (2,4):
                for mode,logical,triangles in CASES:
                    for base in (-2,2):
                        # Compare topology assembly with an independent explicit
                        # triangle sequence and per-sample fragment work with a
                        # scaled ordinary one-sample render.
                        verts=VERTICES if case%2==0 else VERTICES[::-1]
                        prefix=(verts[0],)*max(base,0)
                        indices=tuple(None if i is None else i+max(-base,0) for i in logical)
                        initial=rng.randbytes(samples*SIZE)
                        initial_ds=b"".join(struct.pack("<II",rng.randrange(256),rng.randrange(256))
                                            for _ in range(samples*PIXELS))
                        mem=memory();gpu=GpuDevice(mem)
                        mem.write(VRAM_BASE+VERT,vertex_bytes(prefix+verts))
                        mem.write(VRAM_BASE+INDEX+1,index_bytes(indices,width))
                        mem.write(VRAM_BASE+SOURCE,initial)
                        mem.write(VRAM_BASE+DS,initial_ds)
                        configure(gpu,case)
                        self.assertTrue(gpu.set_index_format(width))
                        self.assertTrue(gpu.set_base_vertex(base&0xffffffff))
                        self.assertTrue(gpu.set_primitive_topology(mode,int(mode!=TOPOLOGY_TRIANGLES)))
                        want=bytearray(initial);want_ds=bytearray(initial_ds)
                        for plane,pos in enumerate(positions):
                            ref_mem=memory();ref=GpuDevice(ref_mem)
                            configure(ref,case,sx,sy)
                            scaled=tuple((v[0]*sx,v[1]*sy,*v[2:]) for v in verts)
                            ref_mem.write(VRAM_BASE+VERT,vertex_bytes(scaled))
                            flat=tuple(i for tri in triangles for i in tri)
                            ref_mem.write(VRAM_BASE+INDEX,index_bytes(flat,4))
                            fx,fy=pos[0]*sx//8,pos[1]*sy//8
                            color=bytearray(SIZE)
                            for y in range(64//sy):
                                for x in range(64//sx):
                                    src=plane*PIXELS+y*64+x
                                    dst=(y*sy+fy)*64+x*sx+fx
                                    color[dst*4:dst*4+4]=initial[src*4:src*4+4]
                                    ref.depth[dst],ref.stencil[dst]=struct.unpack_from("<II",initial_ds,src*8)
                            ref_mem.write(VRAM_BASE,color)
                            self.assertTrue(ref.draw_indexed_shaded(VERT,INDEX,len(flat)))
                            picture=ref.present()
                            for y in range(64//sy):
                                for x in range(64//sx):
                                    dst=plane*PIXELS+y*64+x
                                    src=(y*sy+fy)*64+x*sx+fx
                                    want[dst*4:dst*4+4]=picture[src*4:src*4+4]
                                    struct.pack_into("<II",want_ds,dst*8,ref.depth[src],ref.stencil[src])
                        self.assertTrue(gpu.draw_multisample_shaded_indexed(
                            SOURCE,DS,samples,VERT,INDEX+1,len(indices)))
                        self.assertEqual(surfaces(mem,samples),(want,want_ds),(samples,width,mode,base,case))
                        self.assertEqual(gpu.present(),bytes(SIZE))
                        self.assertEqual(gpu.depth,[DEPTH_MAX]*PIXELS)
                        self.assertEqual(gpu.stencil,bytearray(PIXELS))
                        case+=1
        self.assertEqual(case,36)

    def test_independent_affine_color_depth_and_alpha(self):
        verts=((0,0,3,0x010000ff),(4,0,97,0xfe00ff00),(0,4,311,0x80ff0000))
        for samples,positions in POSITIONS.items():
            for winding in (verts,verts[::-1]):
                mem=memory();gpu=GpuDevice(mem)
                mem.write(VRAM_BASE+VERT,vertex_bytes(winding))
                mem.write(VRAM_BASE+INDEX,index_bytes((0,1,2),4))
                self.assertTrue(gpu.clear_multisample_depth_stencil(DS,samples,DEPTH_MAX,0))
                self.assertTrue(gpu.set_alpha_state(6,128)) # >=
                self.assertTrue(gpu.draw_multisample_shaded_indexed(SOURCE,DS,samples,VERT,INDEX,3))
                xy=tuple(v[:2] for v in verts)
                a,b,c=[(8*x,8*y) for x,y in xy]
                den=determinant(a,b,c)
                for plane,pos in enumerate(positions):
                    for y in range(5):
                        for x in range(5):
                            color=bytes(4);depth=DEPTH_MAX
                            if coverage(xy,pos,x,y,0):
                                p=(8*x+pos[0],8*y+pos[1])
                                w=(Fraction(determinant(p,b,c),den),
                                   Fraction(determinant(a,p,c),den),
                                   Fraction(determinant(a,b,p),den))
                                channels=bytes(int(sum(weight*((v[3]>>shift)&255)
                                    for weight,v in zip(w,verts))+Fraction(1,2)) for shift in (0,8,16,24))
                                if channels[3]>=128:
                                    color=channels
                                    depth=int(sum(weight*v[2] for weight,v in zip(w,verts))+Fraction(1,2))
                            at=plane*PIXELS+y*64+x
                            self.assertEqual(mem.read(VRAM_BASE+SOURCE+at*4,4),color)
                            self.assertEqual(mem.read(VRAM_BASE+DS+at*8,8),struct.pack("<II",depth,0))

    def test_ordered_blend_stencil_and_aliased_inputs_ignore_texture_binding(self):
        mem=memory();gpu=GpuDevice(mem)
        verts=((0,0,5,0xff3c2814),(2,0,5,0xff3c2814),(0,2,5,0xff3c2814))
        raw=vertex_bytes(verts);idx=index_bytes((0,1,2)*2,4)
        mem.write(VRAM_BASE+SOURCE,raw)
        mem.write(VRAM_BASE+SOURCE+256,idx)
        self.assertTrue(gpu.set_texture(SOURCE,1,1)) # no texture sampling, no feedback
        self.assertTrue(gpu.set_blend(2))
        self.assertTrue(gpu.set_stencil_state(1,7,0,255,255,0,4,3))
        self.assertTrue(gpu.set_depth_state(7,1))
        self.assertTrue(gpu.clear_multisample_depth_stencil(DS,4,DEPTH_MAX,5))
        initial=mem.read(VRAM_BASE+SOURCE,4*SIZE)
        self.assertTrue(gpu.draw_multisample_shaded_indexed(SOURCE,DS,4,SOURCE,SOURCE+256,6))
        for plane in range(4):
            # Each sample sees both additive draws, including the original
            # destination bytes in the aliased vertex table.
            prior=initial[plane*SIZE:plane*SIZE+4]
            expected=bytes(min(255,a+2*b) for a,b in zip(prior,(20,40,60,255)))
            self.assertEqual(mem.read(VRAM_BASE+SOURCE+plane*SIZE,4),expected)
            self.assertEqual(mem.read(VRAM_BASE+DS+plane*DS_SIZE,8),struct.pack("<II",5,7))

    def test_invalid_inputs_and_late_stencil_do_not_publish(self):
        mem=memory();gpu=GpuDevice(mem)
        self.assertTrue(gpu.clear_multisample_depth_stencil(DS,2,DEPTH_MAX,0))
        mem.write(VRAM_BASE+VERT,vertex_bytes(VERTICES[:4]))
        mem.write(VRAM_BASE+INDEX,index_bytes((0,1,2,2,1,4096),4))
        before=surfaces(mem,2)
        def reject(*args):
            self.assertFalse(gpu.draw_multisample_shaded_indexed(*args))
            self.assertEqual(surfaces(mem,2),before)
        reject(SOURCE,DS,2,VERT,INDEX,6)
        mem.write(VRAM_BASE+INDEX,index_bytes((0,1,2,2,1,3),4))
        for n in (0,True,5,MAX_MULTISAMPLE_INDICES+1,0xffffffff):
            reject(SOURCE,DS,2,VERT,INDEX,n)
        for mode in (TOPOLOGY_POINTS,TOPOLOGY_LINES,TOPOLOGY_LINE_STRIP):
            self.assertTrue(gpu.set_primitive_topology(mode,0))
            reject(SOURCE,DS,2,VERT,INDEX,6)
        self.assertTrue(gpu.set_primitive_topology(TOPOLOGY_TRIANGLES,0))
        for args in ((SOURCE,DS,3,VERT,INDEX,6),(SOURCE,SOURCE,2,VERT,INDEX,6),
                     (SOURCE,DS,2,VERT+1,INDEX,6),(SOURCE,DS,2,VERT,VRAM_SIZE-23,6)):
            reject(*args)
        mem.write(VRAM_BASE+DS+2*DS_SIZE-4,struct.pack("<I",256))
        before=surfaces(mem,2)
        reject(SOURCE,DS,2,VERT,INDEX,6)

    def test_exact_input_spans_restart_only_and_split_ring(self):
        mem=Memory();mem.map(VRAM_BASE,SIZE,"rw");mem.map(VRAM_BASE+SOURCE,2*SIZE,"rw")
        mem.map(VRAM_BASE+DS,2*DS_SIZE,"rw")
        verts=vertex_bytes(VERTICES[:3]);idx=index_bytes((0,1,2),2)
        mem.map(VRAM_BASE+VERT,len(verts)-1,"r",verts[:-1])
        mem.map(VRAM_BASE+INDEX,len(idx),"r",idx)
        mem.map(COMMANDS,64,"rw")
        gpu=GpuDevice(mem)
        self.assertTrue(gpu.set_index_format(2))
        self.assertTrue(gpu.clear_multisample_depth_stencil(DS,2,DEPTH_MAX,0))
        old=surfaces(mem,2)
        self.assertFalse(gpu.draw_multisample_shaded_indexed(SOURCE,DS,2,VERT,INDEX,3))
        self.assertEqual(surfaces(mem,2),old)
        mem.unmap(VRAM_BASE+VERT,len(verts)-1)
        mem.map(VRAM_BASE+VERT,len(verts),"r",verts)
        ring=CommandRing(gpu,COMMANDS,16)
        ring.read_pointer=ring.write_pointer=13
        packet=[CMD_DRAW_MULTISAMPLE_SHADED_INDEXED,SOURCE,DS,2,VERT,INDEX,3]
        for j,word in enumerate(packet):
            write_commands(mem,[word],COMMANDS+((13+j)%16)*4)
            ring.write_pointer=(14+j)%16
            self.assertEqual(ring.doorbell(),int(j==6))
            if j<6:self.assertEqual(surfaces(mem,2),old)
        self.assertNotEqual(surfaces(mem,2),old)
        self.assertEqual(ring.read_pointer,4)
        mem.unmap(VRAM_BASE+INDEX,len(idx))
        mem.map(VRAM_BASE+INDEX,2*MAX_MULTISAMPLE_INDICES,"r",b"\xff"*(2*MAX_MULTISAMPLE_INDICES))
        self.assertTrue(gpu.set_primitive_topology(TOPOLOGY_STRIP,1))
        old=surfaces(mem,2)
        self.assertTrue(gpu.draw_multisample_shaded_indexed(
            SOURCE,DS,2,VRAM_SIZE-4,INDEX,MAX_MULTISAMPLE_INDICES))
        self.assertFalse(gpu.draw_multisample_shaded_indexed(
            SOURCE,DS,2,VRAM_SIZE-4,INDEX,MAX_MULTISAMPLE_INDICES+1))
        self.assertEqual(surfaces(mem,2),old)

    def test_authored_guest_without_texture_all_engines(self):
        verts=((0,0,2,0xff0000ff),(1,0,2,0xff0000ff),(0,1,2,0xff0000ff),
               (1,0,3,0xff00ff00),(1,1,3,0xff00ff00),(0,1,3,0xff00ff00))
        packet=[CMD_CLEAR_MULTISAMPLE_DEPTH_STENCIL,DS,4,DEPTH_MAX,0,
                CMD_SET_INDEX_FORMAT,2,CMD_DRAW_MULTISAMPLE_SHADED_INDEXED,SOURCE,DS,4,VERT,INDEX,6,
                CMD_RESOLVE_COLOR_RECT,SOURCE,4,0,0,7,8,1,1,CMD_FENCE,71,CMD_END]
        image=parse_pe(make_gpu_pe(packet))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.memory.write(VRAM_BASE+VERT,vertex_bytes(verts))
                cpu.memory.write(VRAM_BASE+INDEX,index_bytes(range(6),2))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,71)
                self.assertEqual(cpu.gpu.pixel(7,8),0xff00bf40)
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()
