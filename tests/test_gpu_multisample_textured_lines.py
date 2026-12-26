"""Textured points and inclusive lines in explicit colour/depth sample planes."""
from fractions import Fraction
import math
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands
from tests.test_gpu_multisample import POSITIONS
from tests.test_gpu_multisample_depth import DS, DS_SIZE, PIXELS
from tests.test_gpu_multisample_indexed import index_bytes, surfaces
from tests.test_gpu_multisample_lines import CASES, PATTERN, reference_weight
from tests.test_gpu_multisample_texture import COMMANDS, INDEX, TEX, VERT, vertex_bytes
from tests.test_gpu_resolve import SIZE, SOURCE, memory
from tests.test_sse41_extrema import backends
from xpider_emu import gpu as device
from xpider_emu.gpu import (
    CMD_CLEAR_MULTISAMPLE_DEPTH_STENCIL, CMD_END, CMD_FENCE, CMD_RESOLVE_COLOR_RECT,
    CMD_SET_INDEX_FORMAT, CMD_SET_MULTISAMPLE_POSITIONS, CMD_SET_PRIMITIVE_TOPOLOGY,
    CMD_SET_TEXTURE, CommandRing, DEPTH_MAX, GpuDevice, MAX_MULTISAMPLE_INDICES,
    TOPOLOGY_LINES, TOPOLOGY_LINE_STRIP, TOPOLOGY_POINTS, TOPOLOGY_TRIANGLES,
    TEXTURE_BC3_SRGB, TEXTURE_D32S8, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

CMD = 76
VERTICES = (
    (-3,1,19,-321,61,147,0x2170a0ff),
    (7,5,170,1131,862,561,0xff207010),
    (4,-4,54,102,1241,255,0x8900ff00),
    (2,9,65,737,-217,997,0xeeff0000),
    (3,3,90,-193,-129,423,0xcc442211),
)


def nearest(value):
    return math.floor(value + Fraction(1,2))


def filter_sample(texels, width, u, v, filtered, repeat_u, repeat_v):
    def texel(x,y):
        x = x % width if repeat_u else max(0,min(width-1,x))
        y = y % width if repeat_v else max(0,min(width-1,y))
        return texels[y*width+x]
    x,y=Fraction(u,256),Fraction(v,256)
    if not filtered:
        return texel(nearest(x),nearest(y))
    i,j=math.floor(x),math.floor(y)
    a,b=x-i,y-j
    taps=[texel(i,j),texel(i+1,j),texel(i,j+1),texel(i+1,j+1)]
    weights=[(1-a)*(1-b),a*(1-b),(1-a)*b,a*b]
    return bytes(math.floor(sum(w*t[c] for w,t in zip(weights,taps))) for c in range(4))


def reference_source(first,second,t,levels,lod,filtered,repeat_u,repeat_v,shaded):
    a,b=(1-t)/first[5],t/second[5]
    def attr(i): return nearest((a*first[i]+b*second[i])/(a+b))
    u,v=attr(3),attr(4)
    if lod==256:
        color=filter_sample(levels[1],2,u,v,filtered,repeat_u,repeat_v)
    else:
        color=filter_sample(levels[0],4,u,v,filtered,repeat_u,repeat_v)
        if lod:
            upper=filter_sample(levels[1],2,(u+128)//2-128,(v+128)//2-128,
                                filtered,repeat_u,repeat_v)
            color=bytes(nearest(Fraction(x*(256-lod)+y*lod,256)) for x,y in zip(color,upper))
    if shaded:
        tint=[nearest((a*x+b*y)/(a+b)) for x,y in
              zip(first[6].to_bytes(4,"little"),second[6].to_bytes(4,"little"))]
        color=bytes(nearest(Fraction(x*y,255)) for x,y in zip(color,tint))
    return color


class TexturedSampleLineTests(unittest.TestCase):
    def test_seeded_full_planes_against_rational_texture_and_fragment_ledger(self):
        rng=random.Random(76011)
        case=0
        for samples in (2,4,8):
            for width in (2,4):
                for topology,indices,primitives in CASES:
                    for shaded in (0,1):
                        mem=memory();gpu=GpuDevice(mem)
                        self.assertTrue(gpu.set_primitive_topology(topology,int(topology==TOPOLOGY_LINE_STRIP)))
                        self.assertTrue(gpu.set_index_format(width))
                        self.assertTrue(gpu.set_base_vertex(2 if shaded else 0xfffffffe))
                        verts=VERTICES if case%2 else VERTICES[::-1]
                        uploaded=(verts[0],)*2+verts if shaded else verts
                        raw=vertex_bytes(uploaded if shaded else tuple(v[:6] for v in uploaded))
                        rebased=tuple(None if i is None else i+(0 if shaded else 2) for i in indices)
                        mem.write(VRAM_BASE+VERT,raw)
                        mem.write(VRAM_BASE+INDEX+1,index_bytes(rebased,width))
                        layers=[[[rng.randbytes(4) for _ in range(n*n)] for n in (4,2)] for _ in range(2)]
                        data=b"".join(t for layer in layers for mip in layer for t in mip)
                        mem.write(VRAM_BASE+TEX,data)
                        self.assertTrue(gpu.set_texture_array(TEX,4,4,2,0,2))
                        layer=(case//2)%2; lod=(0,131,256)[(case//3)%3]
                        filtered=(case//2)%2; repeat_u=(case//3)%2; repeat_v=(case//5)%2
                        gpu.set_texture_layer(layer);gpu.set_texture_lod(lod);gpu.set_filter(filtered)
                        gpu.set_wrap_axes(repeat_u,repeat_v)
                        positions=tuple(rng.sample([(x,y) for x in range(8) for y in range(8)],samples))
                        mem.write(VRAM_BASE+PATTERN,bytes(c for pair in positions for c in pair))
                        self.assertTrue(gpu.set_multisample_positions(samples,PATTERN))
                        initial=rng.randbytes(samples*SIZE)
                        ds=struct.pack("<II",100,5)*(samples*PIXELS)
                        mem.write(VRAM_BASE+SOURCE,initial);mem.write(VRAM_BASE+DS,ds)
                        gpu.set_viewport(0,0,9,9);gpu.set_scissor(1,1,7,7)
                        gpu.set_depth_state(1,1);gpu.set_depth_bias(0xfffffffd,0x7fffffff)
                        gpu.set_cull(case%3);gpu.set_alpha_state(6,80)
                        gpu.set_stencil_face(0,1,7,0,255,255,0,3,3)
                        gpu.set_stencil_face(1,1,0,0,255,255,0,0,0)
                        gpu.set_blend(2)
                        mask=case%16;sample_mask=rng.randrange(256);a2c=(case//2)%2
                        gpu.set_color_mask(mask);gpu.set_multisample_coverage(sample_mask,a2c)
                        expected=bytearray(initial);expected_ds=bytearray(ds)
                        for primitive in primitives:
                            first,second=verts[primitive[0]],verts[primitive[-1]]
                            for plane,pos in enumerate(positions):
                                if not sample_mask&(1<<plane): continue
                                for y in range(1,8):
                                    for x in range(1,8):
                                        t=reference_weight(first,second,x,y,pos)
                                        if t is None:continue
                                        color=reference_source(first,second,t,layers[layer],lod,filtered,
                                                               repeat_u,repeat_v,shaded)
                                        depth=max(0,nearest(first[2]*(1-t)+second[2]*t)-3)
                                        if color[3]<80 or (a2c and plane>=nearest(Fraction(color[3]*samples,255))):
                                            continue
                                        pixel=plane*PIXELS+y*64+x
                                        old_z,old_s=struct.unpack_from("<II",expected_ds,pixel*8)
                                        passed=depth<old_z
                                        struct.pack_into("<II",expected_ds,pixel*8,
                                                         depth if passed else old_z,min(255,old_s+1))
                                        if passed:
                                            for c in range(4):
                                                if mask&(1<<c):
                                                    at=pixel*4+c
                                                    contribution=color[c] if c==3 else nearest(Fraction(color[c]*color[3],255))
                                                    expected[at]=min(255,expected[at]+contribution)
                        self.assertTrue(gpu.draw_multisample_textured_points_lines(
                            SOURCE,DS,samples,VERT,INDEX+1,len(indices),shaded))
                        for label,actual,wanted in zip(("color","depth/stencil"),surfaces(mem,samples),(expected,expected_ds)):
                            if actual!=wanted:
                                at=next(i for i,(a,b) in enumerate(zip(actual,wanted)) if a!=b)
                                self.fail((case,samples,width,topology,shaded,label,at,actual[at:at+8],wanted[at:at+8]))
                        self.assertEqual(mem.read(VRAM_BASE+TEX,len(data)),data)
                        self.assertEqual(gpu.present(),bytes(SIZE))
                        self.assertEqual(gpu.depth,[DEPTH_MAX]*PIXELS)
                        case+=1
        self.assertEqual(case,36)

    def test_feedback_and_invalid_inputs_even_with_no_coverage(self):
        mem=memory();gpu=GpuDevice(mem)
        gpu.set_primitive_topology(TOPOLOGY_LINES,0)
        gpu.set_multisample_coverage(0,1)
        gpu.clear_multisample_depth_stencil(DS,4,DEPTH_MAX,0)
        mem.write(VRAM_BASE+VERT,vertex_bytes(VERTICES))
        mem.write(VRAM_BASE+INDEX,index_bytes((0,1),4))
        old=surfaces(mem,4)
        def reject(*args):
            self.assertFalse(gpu.draw_multisample_textured_points_lines(*args))
            self.assertEqual(surfaces(mem,4),old)
        args=(SOURCE,DS,4,VERT,INDEX,2,1)
        reject(*args) # no texture
        for target in (SOURCE,DS):
            gpu.set_texture_mips(target-8,2,1,2);gpu.set_texture_lod(1)
            reject(*args)
            gpu.set_texture_level(0)
            self.assertTrue(gpu.draw_multisample_textured_points_lines(*args))
        gpu.set_texture(TEX,1,1)
        for n in (0,True,3,MAX_MULTISAMPLE_INDICES+1):reject(*args[:5],n,1)
        reject(*args[:6],True);reject(*args[:6],2)
        reject(SOURCE,SOURCE,4,VERT,INDEX,2,1)
        reject(SOURCE,DS,4,VERT+1,INDEX,2,1)
        gpu.set_primitive_topology(TOPOLOGY_TRIANGLES,0);reject(*args)
        gpu.set_primitive_topology(TOPOLOGY_LINES,0)
        mem.write(VRAM_BASE+VERT+2*28+20,bytes(4))
        mem.write(VRAM_BASE+INDEX,index_bytes((1,3),4)) # unused loaded vertex has w=0
        reject(*args)
        mem.write(VRAM_BASE+VERT,vertex_bytes(VERTICES))
        mem.write(VRAM_BASE+DS+4*DS_SIZE-4,struct.pack("<I",256));old=surfaces(mem,4)
        reject(*args)

    def test_exact_input_and_texture_spans_cut_only_and_ring(self):
        mem=Memory();mem.map(VRAM_BASE,SIZE,"rw");mem.map(VRAM_BASE+SOURCE,2*SIZE,"rw")
        mem.map(VRAM_BASE+DS,2*DS_SIZE,"rw")
        raw=vertex_bytes(tuple(v[:6] for v in VERTICES[:2]))
        mem.map(VRAM_BASE+VERT,len(raw),"r",raw)
        mem.map(VRAM_BASE+INDEX,4,"r",index_bytes((0,1),2))
        mem.map(VRAM_BASE+TEX,3,"r",b"\xff"*3);mem.map(COMMANDS,64,"rw")
        gpu=GpuDevice(mem);gpu.set_texture(TEX,1,1)
        gpu.set_index_format(2);gpu.set_primitive_topology(TOPOLOGY_LINES,0)
        gpu.clear_multisample_depth_stencil(DS,2,DEPTH_MAX,0)
        old=surfaces(mem,2)
        args=(SOURCE,DS,2,VERT,INDEX,2,0)
        self.assertFalse(gpu.draw_multisample_textured_points_lines(*args))
        self.assertEqual(surfaces(mem,2),old)
        mem.unmap(VRAM_BASE+TEX,3);mem.map(VRAM_BASE+TEX,4,"r",b"\xff"*4)
        mem.unmap(VRAM_BASE+VERT,len(raw));mem.map(VRAM_BASE+VERT,len(raw)-1,"r",raw[:-1])
        self.assertFalse(gpu.draw_multisample_textured_points_lines(*args))
        self.assertEqual(surfaces(mem,2),old)
        mem.unmap(VRAM_BASE+VERT,len(raw)-1);mem.map(VRAM_BASE+VERT,len(raw),"r",raw)
        ring=CommandRing(gpu,COMMANDS,16);ring.read_pointer=ring.write_pointer=13
        for i,word in enumerate((CMD,*args)):
            write_commands(mem,[word],COMMANDS+((13+i)%16)*4)
            ring.write_pointer=(14+i)%16
            self.assertEqual(ring.doorbell(),int(i==7))
            if i<7:self.assertEqual(surfaces(mem,2),old)
        self.assertNotEqual(surfaces(mem,2),old)
        self.assertEqual(ring.read_pointer,5)
        mem.unmap(VRAM_BASE+INDEX,4)
        mem.map(VRAM_BASE+INDEX,2*MAX_MULTISAMPLE_INDICES,"r",b"\xff"*(2*MAX_MULTISAMPLE_INDICES))
        gpu.set_primitive_topology(TOPOLOGY_LINE_STRIP,1)
        old=surfaces(mem,2)
        self.assertTrue(gpu.draw_multisample_textured_points_lines(
            SOURCE,DS,2,VRAM_SIZE-4,INDEX,MAX_MULTISAMPLE_INDICES,0))
        self.assertEqual(surfaces(mem,2),old)

    def test_aliased_input_snapshots_and_point_order(self):
        mem=memory();gpu=GpuDevice(mem)
        verts=((0,0,5,0,0,256,0xff102030),(0,0,3,0,0,512,0xff203040))
        mem.write(VRAM_BASE+SOURCE,vertex_bytes(verts))
        mem.write(VRAM_BASE+SOURCE+256,index_bytes((0,1,0),4))
        mem.write(VRAM_BASE+TEX,b"\xff"*4)
        gpu.set_texture(TEX,1,1);gpu.set_primitive_topology(TOPOLOGY_POINTS,0)
        gpu.set_depth_state(7,1);gpu.set_blend(2)
        gpu.set_stencil_state(1,7,0,255,255,0,0,3)
        gpu.clear_multisample_depth_stencil(DS,4,DEPTH_MAX,1)
        initial=mem.read(VRAM_BASE+SOURCE,4*SIZE)
        self.assertTrue(gpu.draw_multisample_textured_points_lines(SOURCE,DS,4,SOURCE,SOURCE+256,3,1))
        for plane in range(4):
            old=initial[plane*SIZE:plane*SIZE+4]
            expected=bytes(min(255,a+b+c+b) for a,b,c in zip(old,b"\x30\x20\x10\xff",b"\x40\x30\x20\xff"))
            self.assertEqual(mem.read(VRAM_BASE+SOURCE+plane*SIZE,4),expected)
            self.assertEqual(mem.read(VRAM_BASE+DS+plane*DS_SIZE,8),struct.pack("<II",5,4))

    def test_compressed_and_depth_views_with_signed_extreme_endpoints(self):
        # The line remains clipped to eight pixels even though the endpoints
        # are at opposite signed DWORD limits. A solid BC3 sRGB block has
        # exactly red 255 and independent alpha 128; a D32 comparison is opaque.
        verts=((-0x80000000,1,7,-0x80000000,0,1),
               (0x7fffffff,1,7,0x7fffffff,0,0xffffffff))
        for samples,pos in POSITIONS.items():
            for fmt,raw,pitch,want in (
                (TEXTURE_BC3_SRGB,bytes((128,0))+bytes(6)+struct.pack("<HHI",0xf800,0,0),
                 16,b"\xff\x00\x00\x80"),
                (TEXTURE_D32S8,struct.pack("<II",100,3),8,b"\xff"*4),
            ):
                mem=memory();gpu=GpuDevice(mem)
                mem.write(VRAM_BASE+TEX,raw)
                mem.write(VRAM_BASE+VERT,vertex_bytes(verts))
                mem.write(VRAM_BASE+INDEX,index_bytes((0,1),2))
                self.assertTrue(gpu.set_texture_format(TEX,1,1,pitch,fmt))
                if fmt==TEXTURE_D32S8:
                    self.assertTrue(gpu.set_depth_texture_compare(1,1,99,0))
                gpu.set_primitive_topology(TOPOLOGY_LINES,0);gpu.set_index_format(2)
                gpu.set_viewport(0,0,8,8)
                gpu.clear_multisample_depth_stencil(DS,samples,DEPTH_MAX,0)
                self.assertTrue(gpu.draw_multisample_textured_points_lines(SOURCE,DS,samples,VERT,INDEX,2,0))
                for plane,sample in enumerate(pos):
                    for y in range(8):
                        for x in range(8):
                            covered=reference_weight(*verts,x,y,sample) is not None
                            at=plane*PIXELS+y*64+x
                            self.assertEqual(mem.read(VRAM_BASE+SOURCE+4*at,4),want if covered else bytes(4))
                            self.assertEqual(mem.read(VRAM_BASE+DS+8*at,8),
                                             struct.pack("<II",7 if covered else DEPTH_MAX,0))

    def test_authored_guest_resolves_textured_line_in_all_execution_paths(self):
        self.assertEqual(device.CMD_DRAW_MULTISAMPLE_TEXTURED_POINTS_LINES,CMD)
        verts=((0,2,3,0,0,128),(3,2,3,0,0,512))
        packet=[CMD_CLEAR_MULTISAMPLE_DEPTH_STENCIL,DS,4,DEPTH_MAX,0,
                CMD_SET_TEXTURE,TEX,1,1,CMD_SET_INDEX_FORMAT,2,CMD_SET_PRIMITIVE_TOPOLOGY,TOPOLOGY_LINES,0,
                CMD_SET_MULTISAMPLE_POSITIONS,4,PATTERN,CMD,SOURCE,DS,4,VERT,INDEX,2,0,
                CMD_RESOLVE_COLOR_RECT,SOURCE,4,0,2,0,0,4,1,CMD_FENCE,76,CMD_END]
        image=parse_pe(make_gpu_pe(packet))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.memory.write(VRAM_BASE+TEX,b"\x20\x60\xa0\xff")
                cpu.memory.write(VRAM_BASE+VERT,vertex_bytes(verts))
                cpu.memory.write(VRAM_BASE+INDEX,index_bytes((0,1),2))
                cpu.memory.write(VRAM_BASE+PATTERN,bytes((0,0,4,0,0,4,4,4)))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,76)
                self.assertEqual(cpu.gpu.present()[:16],b"\x10\x30\x50\x80"*4)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
