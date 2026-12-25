"""Texture and fragment operations at explicit sample positions."""
import random
import struct
import unittest
from fractions import Fraction

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands
from tests.test_gpu_multisample import POSITIONS, determinant, coverage
from tests.test_gpu_multisample_depth import DS, DS_SIZE, PIXELS
from tests.test_gpu_resolve import SIZE, SOURCE, memory
from tests.test_gpu_srgb import encode as encode_srgb
from xpider_emu import codegen
from xpider_emu.gpu import (
    CMD_END, CMD_FENCE, CMD_RESOLVE_COLOR_RECT, CMD_CLEAR_MULTISAMPLE_DEPTH_STENCIL,
    CMD_SET_TEXTURE, CMD_DRAW_MULTISAMPLE_TEXTURED_TRIANGLE, GpuDevice, CommandRing, DEPTH_MAX, VRAM_BASE,
    TEXTURE_BC3_SRGB, TEXTURE_D32S8,
)
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu

TEX=0x10000
VERT=0x18000
INDEX=0x19000
COMMANDS=VRAM_BASE+0xa0000


def vertex_bytes(vertices):
    return b"".join(struct.pack("<iiIiiI",*v[:6])+
                    (struct.pack("<I",v[6]) if len(v)==7 else b"") for v in vertices)


def texture_bytes(rng,fmt):
    data=bytearray()
    for _ in range(2):
        for size in (4,2):
            if fmt==TEXTURE_BC3_SRGB:
                raw,_=encode_srgb(rng,fmt,size,size,16)
            elif fmt==TEXTURE_D32S8:
                raw=b"".join(struct.pack("<II",rng.getrandbits(32),rng.randrange(256))
                             for _ in range(size*size))
            else:
                raw=rng.randbytes(size*size*4)
            data+=raw
    return bytes(data)


def configure(gpu,fmt,case,sx=1,sy=1):
    assert gpu.set_texture_array(TEX,4,4,2,fmt,2)
    assert gpu.set_texture_layer(case%2)
    assert gpu.set_texture_lod((0,127,256)[case%3])
    assert gpu.set_filter(case%2)
    assert gpu.set_wrap_axes(case%4,(case+1)%4)
    assert gpu.set_border_color(0x90654321)
    assert gpu.set_texture_swizzle(*(range(4) if case%2==0 else (3,1,0,2)))
    assert gpu.set_depth_texture_compare(int(fmt==TEXTURE_D32S8),1,0x80000000,0x40000000)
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


class MultisampleTextureTests(unittest.TestCase):
    def test_scaled_single_sample_reference_for_168_sample_planes(self):
        rng=random.Random(67100)
        for samples,positions in POSITIONS.items():
            sx,sy=(4 if samples==8 else 2),2
            for case in range(12):
                fmt=(0,TEXTURE_BC3_SRGB,TEXTURE_D32S8)[case%3]
                raw=texture_bytes(rng,fmt)
                vertices=((0,0,23,-128,-256,128,0xff8080ff),
                          (9,0,177,1280,64,512,0x8090ff00),
                          (0,9,91,128,1152,256,0x9000ffff))
                if case%2: vertices=vertices[::-1]
                shaded=case%2
                if not shaded: vertices=tuple(v[:6] for v in vertices)
                initial=rng.randbytes(samples*SIZE)
                initial_ds=b"".join(struct.pack("<II",rng.randrange(256),rng.randrange(256))
                                    for _ in range(samples*PIXELS))
                mem=memory()
                gpu=GpuDevice(mem)
                mem.write(VRAM_BASE+TEX,raw)
                mem.write(VRAM_BASE+VERT,vertex_bytes(vertices))
                mem.write(VRAM_BASE+SOURCE,initial)
                mem.write(VRAM_BASE+DS,initial_ds)
                configure(gpu,fmt,case)
                want=bytearray(initial)
                want_ds=bytearray(initial_ds)
                for plane,pos in enumerate(positions):
                    # A high-resolution single-sample draw maps each given
                    # fractional sample to one exact ordinary pixel centre.
                    ref_mem=memory(); ref=GpuDevice(ref_mem)
                    ref_mem.write(VRAM_BASE+TEX,raw)
                    scaled=tuple((v[0]*sx,v[1]*sy,*v[2:]) for v in vertices)
                    ref_mem.write(VRAM_BASE+VERT,vertex_bytes(scaled))
                    ref_mem.write(VRAM_BASE+INDEX,struct.pack("<III",0,1,2))
                    configure(ref,fmt,case,sx,sy)
                    fx,fy=pos[0]*sx//8,pos[1]*sy//8
                    color=bytearray(SIZE)
                    for y in range(64//sy):
                        for x in range(64//sx):
                            src=plane*PIXELS+y*64+x
                            dst=(y*sy+fy)*64+x*sx+fx
                            color[dst*4:dst*4+4]=initial[src*4:src*4+4]
                            ref.depth[dst],ref.stencil[dst]=struct.unpack_from("<II",initial_ds,src*8)
                    ref_mem.write(VRAM_BASE,color)
                    if shaded:
                        self.assertTrue(ref.draw_textured_shaded(VERT,INDEX,3))
                    else:
                        self.assertTrue(ref.draw_textured_triangles(VERT,INDEX,3))
                    picture=ref.present()
                    for y in range(64//sy):
                        for x in range(64//sx):
                            dst=plane*PIXELS+y*64+x
                            src=(y*sy+fy)*64+x*sx+fx
                            want[dst*4:dst*4+4]=picture[src*4:src*4+4]
                            struct.pack_into("<II",want_ds,dst*8,ref.depth[src],ref.stencil[src])
                self.assertTrue(gpu.draw_multisample_textured_triangle(SOURCE,DS,samples,VERT,shaded))
                self.assertEqual(mem.read(VRAM_BASE+SOURCE,len(initial)),want,(samples,case,"color"))
                self.assertEqual(mem.read(VRAM_BASE+DS,len(initial_ds)),want_ds,(samples,case,"depth"))
                self.assertEqual(mem.read(VRAM_BASE+TEX,len(raw)),raw)
                self.assertEqual(gpu.present(),bytes(SIZE))
                self.assertEqual(gpu.depth,[DEPTH_MAX]*PIXELS)
                self.assertEqual(gpu.stencil,bytearray(PIXELS))

    def test_independent_rational_perspective_and_tint(self):
        mem=memory(); gpu=GpuDevice(mem)
        # Unique opaque texels, nearest and clamp, then nonuniform vertex tint.
        texels=[(x*60,y*60,(x+y)*30,255) for y in range(4) for x in range(4)]
        mem.write(VRAM_BASE+TEX,bytes(c for t in texels for c in t))
        self.assertTrue(gpu.set_texture(TEX,4,4))
        verts=((0,0,5,0,0,128,0xff0000ff),(3,0,5,768,0,512,0xff00ff00),
               (0,3,5,0,768,256,0xffff0000))
        mem.write(VRAM_BASE+VERT,vertex_bytes(verts))
        self.assertTrue(gpu.clear_multisample_depth_stencil(DS,8,DEPTH_MAX,0))
        self.assertTrue(gpu.draw_multisample_textured_triangle(SOURCE,DS,8,VERT,1))
        xy=tuple(v[:2] for v in verts)
        a,b,c=[(8*x,8*y) for x,y in xy]
        den=determinant(a,b,c)
        for plane,pos in enumerate(POSITIONS[8]):
            for y in range(4):
                for x in range(4):
                    wanted=bytes(4)
                    if coverage(xy,pos,x,y,0):
                        p=(8*x+pos[0],8*y+pos[1])
                        lambdas=(Fraction(determinant(p,b,c),den),
                                 Fraction(determinant(a,p,c),den),
                                 Fraction(determinant(a,b,p),den))
                        weights=[l/v[5] for l,v in zip(lambdas,verts)]
                        total=sum(weights)
                        def attr(i): return int(sum(w*v[i] for w,v in zip(weights,verts))/total+Fraction(1,2))
                        u,v=((attr(i)+128)//256 for i in (3,4))
                        t=texels[max(0,min(3,v))*4+max(0,min(3,u))]
                        tint=[int(sum(w*((v[6]>>shift)&255) for w,v in zip(weights,verts))/total
                                  +Fraction(1,2)) for shift in (0,8,16,24)]
                        wanted=bytes((a*b+127)//255 for a,b in zip(t,tint))
                    self.assertEqual(mem.read(VRAM_BASE+SOURCE+plane*SIZE+(y*64+x)*4,4),wanted)

    def test_feedback_all_encoded_planes_and_fractional_mip(self):
        mem=memory(); gpu=GpuDevice(mem)
        self.assertTrue(gpu.clear_multisample_depth_stencil(DS,4,DEPTH_MAX,7))
        verts=((0,0,1,0,0,256),(1,0,1,0,0,256),(0,1,1,0,0,256))
        mem.write(VRAM_BASE+VERT,vertex_bytes(verts))
        # The lower level ends precisely before a sample plane; the upper
        # overlaps it. Feedback must reject even a completely clipped draw.
        gpu.set_scissor(0,0,0,0)
        for target in (SOURCE,DS):
            self.assertTrue(gpu.set_texture_mips(target-8,2,1,2))
            self.assertTrue(gpu.set_texture_lod(1))
            old=mem.read(VRAM_BASE+SOURCE,4*SIZE)
            old_ds=mem.read(VRAM_BASE+DS,4*DS_SIZE)
            self.assertFalse(gpu.draw_multisample_textured_triangle(SOURCE,DS,4,VERT,0))
            self.assertEqual(mem.read(VRAM_BASE+SOURCE,len(old)),old)
            self.assertEqual(mem.read(VRAM_BASE+DS,len(old_ds)),old_ds)
            self.assertTrue(gpu.set_texture_level(0))
            self.assertTrue(gpu.draw_multisample_textured_triangle(SOURCE,DS,4,VERT,0))
        for target in (SOURCE+3*SIZE,DS+DS_SIZE):
            self.assertTrue(gpu.set_texture(target,1,1))
            self.assertFalse(gpu.draw_multisample_textured_triangle(SOURCE,DS,4,VERT,0))

    def test_invalid_geometry_texture_span_and_overlap_are_atomic(self):
        mem=Memory(); mem.map(VRAM_BASE,SIZE,"rw")
        mem.map(VRAM_BASE+SOURCE,2*SIZE,"rw")
        mem.map(VRAM_BASE+DS,2*DS_SIZE,"rw")
        mem.map(VRAM_BASE+TEX,16,"r",b"\xff"*16)
        mem.map(VRAM_BASE+VERT,84,"rw")
        gpu=GpuDevice(mem)
        self.assertTrue(gpu.set_texture(TEX,2,2))
        verts=((0,0,1,0,0,256,0xffffffff),(2,0,1,0,0,256,0xffffffff),
               (0,2,1,0,0,0,0xffffffff))
        mem.write(VRAM_BASE+VERT,vertex_bytes(verts))
        self.assertTrue(gpu.clear_multisample_depth_stencil(DS,2,DEPTH_MAX,0))
        before=mem.read(VRAM_BASE+DS,2*DS_SIZE)
        self.assertFalse(gpu.draw_multisample_textured_triangle(SOURCE,DS,2,VERT,1))
        valid=verts[:2]+(verts[2][:5]+(256,0xffffffff),)
        mem.write(VRAM_BASE+VERT,vertex_bytes(valid))
        for args in ((SOURCE,DS,2,VERT,True),(SOURCE,DS,2,VERT+4,1),
                     (SOURCE,DS,2,VERT,2),(SOURCE,SOURCE,2,VERT,1)):
            self.assertFalse(gpu.draw_multisample_textured_triangle(*args))
        mem.unmap(VRAM_BASE+TEX,16)
        mem.map(VRAM_BASE+TEX,15,"r",b"\xff"*15)
        self.assertFalse(gpu.draw_multisample_textured_triangle(SOURCE,DS,2,VERT,1))
        self.assertEqual(mem.read(VRAM_BASE+SOURCE,2*SIZE),bytes(2*SIZE))
        self.assertEqual(mem.read(VRAM_BASE+DS,2*DS_SIZE),before)

    def test_aliased_vertices_and_split_ring_publish_only_complete_draw(self):
        verts=((0,0,2,0,0,256,0xffffffff),(2,0,2,0,0,256,0xffffffff),
               (0,2,2,0,0,256,0xffffffff))
        raw=vertex_bytes(verts)
        mem,ref_mem=memory(),memory()
        gpu,ref=GpuDevice(mem),GpuDevice(ref_mem)
        for m,g in ((mem,gpu),(ref_mem,ref)):
            m.write(VRAM_BASE+TEX,b"\xff"*4)
            m.write(VRAM_BASE+SOURCE,raw)
            m.write(VRAM_BASE+VERT,raw)
            self.assertTrue(g.set_texture(TEX,1,1))
            self.assertTrue(g.clear_multisample_depth_stencil(DS,2,DEPTH_MAX,0))
        self.assertTrue(ref.draw_multisample_textured_triangle(SOURCE,DS,2,VERT,1))
        old=mem.read(VRAM_BASE+SOURCE,2*SIZE)
        old_ds=mem.read(VRAM_BASE+DS,2*DS_SIZE)
        ring=CommandRing(gpu,COMMANDS,16)
        ring.read_pointer=ring.write_pointer=13
        packet=[CMD_DRAW_MULTISAMPLE_TEXTURED_TRIANGLE,SOURCE,DS,2,SOURCE,2]
        for i,word in enumerate(packet):
            write_commands(mem,[word],COMMANDS+(13+i)%16*4)
            ring.write_pointer=(14+i)%16
            self.assertEqual(ring.doorbell(),0)
            self.assertEqual(ring.read_pointer,13)
            self.assertEqual(mem.read(VRAM_BASE+SOURCE,len(old)),old)
            self.assertEqual(mem.read(VRAM_BASE+DS,len(old_ds)),old_ds)
        write_commands(mem,[1],COMMANDS+2*4)
        self.assertEqual(ring.doorbell(),1)
        self.assertEqual(ring.read_pointer,3)
        self.assertEqual(mem.read(VRAM_BASE+SOURCE,len(old)),ref_mem.read(VRAM_BASE+SOURCE,len(old)))
        self.assertEqual(mem.read(VRAM_BASE+DS,len(old_ds)),ref_mem.read(VRAM_BASE+DS,len(old_ds)))

    def test_guest_draw_resolve_and_fence_all_backend_selections(self):
        vertices=((0,0,2,0,0,256,0xffffffff),(1,0,2,0,0,256,0xffffffff),
                  (0,1,2,0,0,256,0xffffffff))
        packet=[CMD_CLEAR_MULTISAMPLE_DEPTH_STENCIL,DS,4,DEPTH_MAX,0,
                CMD_SET_TEXTURE,TEX,1,1,CMD_DRAW_MULTISAMPLE_TEXTURED_TRIANGLE,SOURCE,DS,4,VERT,1,
                CMD_RESOLVE_COLOR_RECT,SOURCE,4,0,0,7,8,1,1,CMD_FENCE,67,CMD_END]
        image=parse_pe(make_gpu_pe(packet))
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.memory.write(VRAM_BASE+TEX,b"\xff"*4)
                cpu.memory.write(VRAM_BASE+VERT,vertex_bytes(vertices))
                cpu.run(max_steps=100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,67)
                self.assertEqual(cpu.gpu.pixel(7,8),0x40404040)
                self.assertEqual(cpu.memory.read(VRAM_BASE+DS,8),struct.pack("<II",2,0))
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()


if __name__=="__main__":
    unittest.main()
