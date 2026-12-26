"""Synthetic indexed points/lines on the explicit sample attachments."""
from fractions import Fraction
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands
from tests.test_gpu_multisample import POSITIONS
from tests.test_gpu_multisample_depth import DS, DS_SIZE, PIXELS
from tests.test_gpu_multisample_indexed import index_bytes, surfaces
from tests.test_gpu_multisample_shaded import vertex_bytes
from tests.test_gpu_multisample_texture import COMMANDS, INDEX, VERT
from tests.test_gpu_resolve import SIZE, SOURCE, memory
from tests.test_sse41_extrema import backends
from xpider_emu import gpu as device
from xpider_emu.gpu import (
    CMD_CLEAR_MULTISAMPLE_DEPTH_STENCIL, CMD_END, CMD_FENCE,
    CMD_RESOLVE_COLOR_RECT, CMD_SET_INDEX_FORMAT, CMD_SET_PRIMITIVE_TOPOLOGY,
    CMD_SET_MULTISAMPLE_POSITIONS,
    CommandRing, DEPTH_MAX, GpuDevice, MAX_MULTISAMPLE_INDICES,
    TOPOLOGY_LINES, TOPOLOGY_POINTS, TOPOLOGY_LINE_STRIP, TOPOLOGY_TRIANGLES,
    VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

CMD = 75
PATTERN = 0x1a000
CASES = (
    (TOPOLOGY_POINTS, (0,1,2,3,4,0), ((0,),(1,),(2,),(3,),(4,),(0,))),
    (TOPOLOGY_LINES, (0,1,2,3,4,4,1,0), ((0,1),(2,3),(4,4),(1,0))),
    (TOPOLOGY_LINE_STRIP, (0,1,2,None,3,4,0,None,1,1),
     ((0,1),(1,2),(3,4),(4,0),(1,1))),
)
VERTICES = ((-3,1,19,0x2170a0ff),(7,5,170,0xff207010),(4,-4,54,0x8900ff00),
            (2,9,65,0xeeff0000),(3,3,90,0xcc442211))


def reference_weight(first, second, x, y, pos):
    ax,ay=first[:2]; bx,by=second[:2]
    if (ax,ay)==(bx,by):
        return Fraction(0) if (x,y)==(ax,ay) else None
    # Test membership independently at each pixel. Endpoints are centres;
    # nearest sample on the minor-axis grid wins, ties to the larger index.
    horizontal=abs(bx-ax)>=abs(by-ay)
    major,minor=(x,y) if horizontal else (y,x)
    start,end=(ax,bx) if horizontal else (ay,by)
    a,b=(ay,by) if horizontal else (ax,bx)
    u,v=pos if horizontal else pos[::-1]
    if not min(start,end)<=major<=max(start,end):
        return None
    q=Fraction(major,1)+Fraction(u-4,8)
    t=max(Fraction(0),min(Fraction(1),(q-start)/(end-start)))
    line=Fraction(a,1)+(b-a)*t
    delta=Fraction(minor,1)+Fraction(v-4,8)-line
    return t if -Fraction(1,2)<delta<=Fraction(1,2) else None


def rounded(value):
    return int(value+Fraction(1,2))


def reference_pixel(first,second,t):
    depth=rounded(first[2]*(1-t)+second[2]*t)
    a=first[3].to_bytes(4,"little"); b=second[3].to_bytes(4,"little")
    color=bytes(rounded(i*(1-t)+j*t) for i,j in zip(a,b))
    return depth,color


class MultisampleLineTests(unittest.TestCase):
    def test_seeded_patterns_full_planes_and_independent_fragment_oracle(self):
        rng=random.Random(75001)
        ordinal=0
        for samples in (2,4,8):
            for width in (2,4):
                for topology,indices,primitives in CASES:
                    for base in (-2,2):
                        pos=tuple(rng.sample([(x,y) for x in range(8) for y in range(8)],samples))
                        mem=memory();gpu=GpuDevice(mem)
                        self.assertTrue(gpu.set_primitive_topology(topology,int(topology==TOPOLOGY_LINE_STRIP)))
                        self.assertTrue(gpu.set_index_format(width))
                        self.assertTrue(gpu.set_base_vertex(base&0xffffffff))
                        verts=VERTICES if ordinal%2 else VERTICES[::-1]
                        uploaded=(verts[0],)*max(0,base)+verts
                        rebased=tuple(None if index is None else index+max(0,-base) for index in indices)
                        mem.write(VRAM_BASE+VERT,vertex_bytes(uploaded))
                        mem.write(VRAM_BASE+INDEX+1,index_bytes(rebased,width))
                        mem.write(VRAM_BASE+PATTERN+1,bytes(channel for xy in pos for channel in xy))
                        self.assertTrue(gpu.set_multisample_positions(samples,PATTERN+1))
                        initial=rng.randbytes(samples*SIZE)
                        initial_ds=struct.pack("<II",100,5)*(samples*PIXELS)
                        mem.write(VRAM_BASE+SOURCE,initial)
                        mem.write(VRAM_BASE+DS,initial_ds)
                        gpu.set_viewport(0,0,9,9)
                        gpu.set_scissor(1,1,7,7)
                        gpu.set_cull(ordinal%3)
                        gpu.set_depth_state(1,1) # <
                        gpu.set_depth_bias((-3)&0xffffffff,0x7fffffff)
                        gpu.set_alpha_state(6,80) # >=
                        gpu.set_stencil_face(0,1,7,0,255,255,0,3,3)
                        gpu.set_stencil_face(1,1,0,0,255,255,0,0,0)
                        gpu.set_blend(2) # saturating add
                        mask=ordinal%16
                        gpu.set_color_mask(mask)
                        sample_mask=rng.randrange(256)
                        a2c=ordinal%2
                        gpu.set_multisample_coverage(sample_mask,a2c)
                        expected=bytearray(initial); expected_ds=bytearray(initial_ds)
                        for primitive in primitives:
                            first,second=verts[primitive[0]],verts[primitive[-1]]
                            for plane,sample in enumerate(pos):
                                if not sample_mask&(1<<plane): continue
                                for y in range(1,8):
                                    for x in range(1,8):
                                        weight=reference_weight(first,second,x,y,sample)
                                        if weight is None: continue
                                        depth,color=reference_pixel(first,second,weight)
                                        depth=max(0,depth-3)
                                        if color[3]<80 or (a2c and plane>=round(Fraction(color[3]*samples,255))):
                                            continue
                                        pixel=plane*PIXELS+y*64+x
                                        old_z,old_s=struct.unpack_from("<II",expected_ds,pixel*8)
                                        passed=depth<old_z
                                        struct.pack_into("<II",expected_ds,pixel*8,depth if passed else old_z,
                                                         min(255,old_s+1))
                                        if passed:
                                            for c in range(4):
                                                if mask&(1<<c):
                                                    at=pixel*4+c
                                                    contribution=color[c] if c==3 else round(Fraction(color[c]*color[3],255))
                                                    expected[at]=min(255,expected[at]+contribution)
                        self.assertTrue(gpu.draw_multisample_shaded_points_lines(
                            SOURCE,DS,samples,VERT,INDEX+1,len(indices)))
                        for label,actual,wanted in zip(("color","depth/stencil"),surfaces(mem,samples),
                                                       (expected,expected_ds)):
                            if actual != wanted:
                                at=next(i for i,(a,b) in enumerate(zip(actual,wanted)) if a!=b)
                                self.fail((samples,width,topology,base,ordinal,label,at,
                                           actual[at:at+8],wanted[at:at+8]))
                        self.assertEqual(gpu.present(),bytes(SIZE))
                        self.assertEqual(gpu.depth,[DEPTH_MAX]*PIXELS)
                        self.assertEqual(gpu.stencil,bytearray(PIXELS))
                        ordinal+=1
        self.assertEqual(ordinal,36)

    def test_default_positions_with_signed_extreme_endpoints(self):
        pairs=(
            ((-0x80000000,-0x80000000,0,0xff0000ff),(0x7fffffff,0x7fffffff,DEPTH_MAX,0xffff0000)),
            ((0x7fffffff,1,100,0xffffffff),(-0x80000000,1,0,0xff000000)),
            ((3,0x7fffffff,10,0xffffffff),(2,-0x80000000,40,0xff000000)),
            ((1,1,40,0xff123456),(1,1,99,0xff654321)),
        )
        for first,second in pairs:
            for samples,pos in POSITIONS.items():
                mem=memory();gpu=GpuDevice(mem)
                gpu.set_viewport(0,0,8,8)
                gpu.set_primitive_topology(TOPOLOGY_LINES,0)
                mem.write(VRAM_BASE+VERT,vertex_bytes((first,second)))
                mem.write(VRAM_BASE+INDEX,index_bytes((0,1),4))
                self.assertTrue(gpu.clear_multisample_depth_stencil(DS,samples,DEPTH_MAX,0))
                self.assertTrue(gpu.draw_multisample_shaded_points_lines(SOURCE,DS,samples,VERT,INDEX,2))
                for plane,sample in enumerate(pos):
                    for y in range(8):
                        for x in range(8):
                            t=reference_weight(first,second,x,y,sample)
                            expected=reference_pixel(first,second,t) if t is not None else (DEPTH_MAX,bytes(4))
                            at=plane*PIXELS+y*64+x
                            self.assertEqual(mem.read(VRAM_BASE+SOURCE+at*4,4),expected[1])
                            self.assertEqual(mem.read(VRAM_BASE+DS+at*8,8),struct.pack("<II",expected[0],0))

    def test_alias_snapshots_and_point_order(self):
        mem=memory();gpu=GpuDevice(mem)
        verts=((0,0,5,0xff102030),(0,0,3,0xff203040))
        mem.write(VRAM_BASE+SOURCE,vertex_bytes(verts))
        mem.write(VRAM_BASE+SOURCE+256,index_bytes((0,1,0),4))
        gpu.set_texture(SOURCE,1,1) # No sampling or feedback.
        gpu.set_primitive_topology(TOPOLOGY_POINTS,0)
        gpu.set_depth_state(7,1)
        gpu.set_blend(2)
        gpu.set_stencil_state(1,7,0,255,255,0,0,3)
        gpu.clear_multisample_depth_stencil(DS,4,DEPTH_MAX,1)
        initial=mem.read(VRAM_BASE+SOURCE,4*SIZE)
        self.assertTrue(gpu.draw_multisample_shaded_points_lines(SOURCE,DS,4,SOURCE,SOURCE+256,3))
        for plane in range(4):
            old=initial[plane*SIZE:plane*SIZE+4]
            expected=bytes(min(255,a+b+c+b) for a,b,c in zip(old,b"\x30\x20\x10\xff",b"\x40\x30\x20\xff"))
            self.assertEqual(mem.read(VRAM_BASE+SOURCE+plane*SIZE,4),expected)
            self.assertEqual(mem.read(VRAM_BASE+DS+plane*DS_SIZE,8),struct.pack("<II",5,4))

    def test_reject_invalid_geometry_or_attachment_even_with_empty_mask(self):
        mem=memory();gpu=GpuDevice(mem)
        gpu.set_multisample_coverage(0,1)
        gpu.set_primitive_topology(TOPOLOGY_LINES,0)
        mem.write(VRAM_BASE+VERT,vertex_bytes(VERTICES))
        mem.write(VRAM_BASE+INDEX,index_bytes((0,1,2,4096),4))
        self.assertTrue(gpu.clear_multisample_depth_stencil(DS,2,DEPTH_MAX,0))
        before=surfaces(mem,2)
        def reject(*args):
            self.assertFalse(gpu.draw_multisample_shaded_points_lines(*args))
            self.assertEqual(surfaces(mem,2),before)
        reject(SOURCE,DS,2,VERT,INDEX,4)
        mem.write(VRAM_BASE+INDEX,index_bytes((0,1,2,3),4))
        for n in (0,True,3,MAX_MULTISAMPLE_INDICES+1,0xffffffff):
            reject(SOURCE,DS,2,VERT,INDEX,n)
        reject(SOURCE,DS,2,VERT+1,INDEX,4)
        reject(SOURCE,DS,2,VRAM_SIZE-4,INDEX,4)
        reject(SOURCE,SOURCE,2,VERT,INDEX,4)
        reject(SOURCE,DS,3,VERT,INDEX,4)
        gpu.set_primitive_topology(TOPOLOGY_TRIANGLES,0)
        reject(SOURCE,DS,2,VERT,INDEX,3)
        gpu.set_primitive_topology(TOPOLOGY_LINES,0)
        mem.write(VRAM_BASE+DS+2*DS_SIZE-4,struct.pack("<I",256))
        before=surfaces(mem,2)
        reject(SOURCE,DS,2,VERT,INDEX,4)

    def test_exact_input_spans_restart_only_and_split_ring(self):
        mem=Memory();mem.map(VRAM_BASE,SIZE,"rw");mem.map(VRAM_BASE+SOURCE,2*SIZE,"rw")
        mem.map(VRAM_BASE+DS,2*DS_SIZE,"rw")
        verts=vertex_bytes(((0,0,9,0xffffffff),(2,2,4,0xff0000ff)))
        idx=index_bytes((0,1),2)
        mem.map(VRAM_BASE+VERT,len(verts)-1,"r",verts[:-1])
        mem.map(VRAM_BASE+INDEX,len(idx),"r",idx)
        mem.map(COMMANDS,64,"rw")
        gpu=GpuDevice(mem)
        gpu.set_index_format(2)
        gpu.set_primitive_topology(TOPOLOGY_LINES,0)
        gpu.clear_multisample_depth_stencil(DS,2,DEPTH_MAX,0)
        old=surfaces(mem,2)
        self.assertFalse(gpu.draw_multisample_shaded_points_lines(SOURCE,DS,2,VERT,INDEX,2))
        self.assertEqual(surfaces(mem,2),old)
        mem.unmap(VRAM_BASE+VERT,len(verts)-1)
        mem.map(VRAM_BASE+VERT,len(verts),"r",verts)
        ring=CommandRing(gpu,COMMANDS,16)
        ring.read_pointer=ring.write_pointer=13
        packet=[CMD,SOURCE,DS,2,VERT,INDEX,2]
        for j,word in enumerate(packet):
            write_commands(mem,[word],COMMANDS+((13+j)%16)*4)
            ring.write_pointer=(14+j)%16
            self.assertEqual(ring.doorbell(),int(j==6))
            if j<6:self.assertEqual(surfaces(mem,2),old)
        self.assertNotEqual(surfaces(mem,2),old)
        self.assertEqual(ring.read_pointer,4)
        mem.unmap(VRAM_BASE+INDEX,len(idx))
        mem.map(VRAM_BASE+INDEX,2*MAX_MULTISAMPLE_INDICES,"r",b"\xff"*(2*MAX_MULTISAMPLE_INDICES))
        gpu.set_primitive_topology(TOPOLOGY_LINE_STRIP,1)
        old=surfaces(mem,2)
        self.assertTrue(gpu.draw_multisample_shaded_points_lines(
            SOURCE,DS,2,VRAM_SIZE-4,INDEX,MAX_MULTISAMPLE_INDICES))
        self.assertFalse(gpu.draw_multisample_shaded_points_lines(
            SOURCE,DS,2,VRAM_SIZE-4,INDEX,MAX_MULTISAMPLE_INDICES+1))
        self.assertEqual(surfaces(mem,2),old)

    def test_authored_guest_resolves_programmed_line_across_engines(self):
        self.assertEqual(device.CMD_DRAW_MULTISAMPLE_SHADED_POINTS_LINES,CMD)
        # Two samples at the upper pixel boundary select the next row
        # on a horizontal tie; the two centred samples cover y=2.
        verts=((0,2,3,0xff0000ff),(3,2,3,0xff0000ff))
        packet=[CMD_CLEAR_MULTISAMPLE_DEPTH_STENCIL,DS,4,DEPTH_MAX,0,
                CMD_SET_INDEX_FORMAT,2,CMD_SET_PRIMITIVE_TOPOLOGY,TOPOLOGY_LINES,0,
                CMD_SET_MULTISAMPLE_POSITIONS,4,PATTERN,CMD,SOURCE,DS,4,VERT,INDEX,2,
                CMD_RESOLVE_COLOR_RECT,SOURCE,4,0,2,0,0,4,1,CMD_FENCE,75,CMD_END]
        image=parse_pe(make_gpu_pe(packet))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.memory.write(VRAM_BASE+VERT,vertex_bytes(verts))
                cpu.memory.write(VRAM_BASE+INDEX,index_bytes((0,1),2))
                cpu.memory.write(VRAM_BASE+PATTERN,bytes((0,0,4,0,0,4,4,4)))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,75)
                self.assertEqual(cpu.gpu.present()[:16],b"\x80\0\0\x80"*4)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
