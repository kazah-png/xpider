"""Explicit synthetic sRGB output transfer with linear byte blending."""
from decimal import Decimal, ROUND_HALF_UP, localcontext
import random
import struct
import unittest

from pe_loader import parse_pe
from tests import test_gpu
from tests.test_gpu import make_gpu_pe, put_vertices, write_texels, TEXTURE_OFFSET, TEXTURE_ADDRESS, VERTEX_OFFSET, INDEX_OFFSET, put_indices
from tests.test_gpu_blend import pixel, reference as legacy
from tests.test_gpu_blend_constant import reference as custom
from tests.test_gpu_depth_bounds import draw_path
from tests.test_gpu_multisample_coverage import install
from tests.test_gpu_multisample_depth import DS, PIXELS
from tests.test_gpu_multisample_indexed import surfaces
from tests.test_gpu_resolve import SIZE, SOURCE, DEST, memory
from tests.test_gpu_srgb import LINEAR
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_CLEAR, CMD_DRAW_TEXTURED_QUAD, CMD_SET_BLEND, CMD_SET_TEXTURE,
    CMD_END, DEPTH_MAX, GpuDevice, VRAM_BASE, FILTER_BILINEAR,
    TEXTURE_RGBA8_SRGB,
)
from xpider_emu.pe_runner import create_pe_cpu

SET_TRANSFER = 79


def encoded_reference():
    with localcontext() as ctx:
        ctx.prec=70
        result=[]
        for value in range(256):
            c=Decimal(value)/255
            e=(c*Decimal("12.92") if c<=Decimal("0.0031308") else
               Decimal("1.055")*c**(Decimal(1)/Decimal("2.4"))-Decimal("0.055"))
            result.append(int((e*255).to_integral_value(rounding=ROUND_HALF_UP)))
        return tuple(result)


ENCODED=encoded_reference()


def convert(channels,table):
    return bytes([table[c] for c in channels[:3]]+[channels[3]])


def expected(mode,src,dst,state=None,constant=(255,)*4):
    if mode==0:
        return convert(src,ENCODED)
    linear=convert(dst,LINEAR)
    if mode==4:
        rgb=custom(state,src,linear,constant)
    elif src[3]:
        rgb=legacy(mode,src,linear)
    elif mode==1:
        # The explicit always-pass alpha test admits zero-alpha samples;
        # the legacy reference otherwise models default discard.
        rgb=(*linear[:3],255)
    elif mode==2:
        rgb=linear
    else:
        rgb=(*(min(255,s+d) for s,d in zip(src[:3],linear[:3])),linear[3])
    return convert(rgb,ENCODED)


class OutputTransferTests(unittest.TestCase):
    def test_every_linear_byte_through_raw_and_nonlinear_output_copy(self):
        mem=test_gpu.make_memory();gpu=GpuDevice(mem)
        gpu.set_texture(TEXTURE_OFFSET,1,1);gpu.set_alpha_state(7,0)
        self.assertEqual(ENCODED[0],0);self.assertEqual(ENCODED[255],255)
        self.assertEqual(ENCODED[128],188)
        for enabled in (0,1):
            self.assertTrue(gpu.set_color_transfer(enabled))
            for c in range(256):
                src=(c,255-c,(17*c)%256,c)
                write_texels(mem,TEXTURE_ADDRESS,1,1,[pixel(src)])
                self.assertTrue(gpu.draw_textured_quad(0,0,1,1))
                want=convert(src,ENCODED) if enabled else bytes(src)
                self.assertEqual(gpu.pixel(0,0),int.from_bytes(want,"little"))

    def test_seeded_linear_blend_then_encode_in_both_ordinary_paths(self):
        mem=test_gpu.make_memory();gpu=GpuDevice(mem)
        gpu.set_texture(TEXTURE_OFFSET,1,1);gpu.set_alpha_state(7,0)
        put_vertices(mem,VERTEX_OFFSET,[(1,0,3,0,0,256),(3,0,3,0,0,256),(1,2,3,0,0,256)])
        put_indices(mem,INDEX_OFFSET,[0,1,2])
        self.assertTrue(gpu.set_color_transfer(1))
        rng=random.Random(0x5B6B)
        for mode in range(5):
            if mode<4:
                self.assertTrue(gpu.set_blend(mode))
            for i in range(512):
                src,dst,c=(tuple(rng.randrange(256) for _ in range(4)) for _ in range(3))
                if i==0:
                    src,dst,c=(128,64,200,125),(128,200,64,75),(0,128,255,1)
                state=(i%5,rng.randrange(14),rng.randrange(14),(i+1)%5,
                       rng.randrange(14),rng.randrange(14))
                if mode==4:
                    self.assertTrue(gpu.set_blend_equation(*state))
                    self.assertTrue(gpu.set_blend_constant(pixel(c)))
                write_texels(mem,TEXTURE_ADDRESS,1,1,[pixel(src)])
                gpu.fill_rect(0,0,2,1,pixel(dst));gpu.depth[1]=DEPTH_MAX
                want=int.from_bytes(expected(mode,src,dst,state,c),"little")
                self.assertTrue(gpu.draw_textured_quad(0,0,1,1))
                self.assertTrue(gpu.draw_textured_triangles(VERTEX_OFFSET,INDEX_OFFSET,3))
                self.assertEqual((gpu.pixel(0,0),gpu.pixel(1,0)),(want,want),(mode,i))
                self.assertEqual(gpu.depth[1],3)
                # Repeated blends must read the actually encoded prior
                # output, not stale source bytes or the pre-encode value.
                if i%32==0:
                    next_want=expected(mode,src,want.to_bytes(4,"little"),state,c)
                    self.assertTrue(gpu.draw_textured_quad(0,0,1,1))
                    self.assertEqual(gpu.pixel(0,0),int.from_bytes(next_want,"little"))

    def test_sample_planes_against_independent_transfer_and_channel_mask(self):
        rng=random.Random(0x79a)
        for samples in (2,4,8):
            for path in range(9):
                for mode,mask in ((0,15),(1,9),(4,6)):
                    mem=memory();gpu=GpuDevice(mem)
                    color=install(mem,gpu,170)
                    initial=rng.randbytes(samples*SIZE)
                    initial_ds=struct.pack("<II",DEPTH_MAX,15)*(samples*PIXELS)
                    mem.write(VRAM_BASE+SOURCE,initial);mem.write(VRAM_BASE+DS,initial_ds)
                    self.assertTrue(draw_path(mem,gpu,samples,path,color))
                    full,full_ds=surfaces(mem,samples)
                    mem.write(VRAM_BASE+SOURCE,initial);mem.write(VRAM_BASE+DS,initial_ds)
                    color=install(mem,gpu,170);gpu.set_primitive_topology(0,0)
                    self.assertTrue(gpu.set_color_transfer(1))
                    state=(0,10,11,2,12,13);c=(19,200,71,90)
                    if mode==4:
                        gpu.set_blend_equation(*state);gpu.set_blend_constant(pixel(c))
                    else:
                        gpu.set_blend(mode)
                    gpu.set_color_mask(mask)
                    self.assertTrue(draw_path(mem,gpu,samples,path,color))
                    want=bytearray(initial)
                    for i in range(samples*PIXELS):
                        start=4*i
                        if path==0:
                            covered=full[start:start+4]!=initial[start:start+4]
                        else:
                            covered=full_ds[8*i:8*i+8]!=initial_ds[8*i:8*i+8]
                        if covered:
                            src=full[start:start+4];dst=initial[start:start+4]
                            value=src if path<2 else expected(mode,src,dst,state,c)
                            for ch in range(4):
                                if mask&1<<ch:
                                    want[start+ch]=value[ch]
                    out,ds=surfaces(mem,samples)
                    self.assertTrue(out==want and ds==full_ds,(samples,path,mode,mask))

    def test_srgb_texture_sampling_filtering_and_alpha_order(self):
        mem=test_gpu.make_memory();gpu=GpuDevice(mem)
        gpu.set_texture_format(TEXTURE_OFFSET,2,1,8,TEXTURE_RGBA8_SRGB)
        pixels=((12,128,240,64),(240,128,12,192))
        write_texels(mem,TEXTURE_ADDRESS,2,1,[pixel(p) for p in pixels])
        gpu.set_filter(FILTER_BILINEAR)
        put_vertices(mem,VERTEX_OFFSET,[(0,0,4,128,0,256),(2,0,4,128,0,256),(0,2,4,128,0,256)])
        put_indices(mem,INDEX_OFFSET,[0,1,2])
        dst=(201,140,50,77)
        gpu.set_color_transfer(1);gpu.set_blend(1);gpu.clear(pixel(dst));gpu.set_color_mask(9)
        gpu.set_stencil_state(1,7,9,255,255,0,0,2)
        gpu.set_alpha_state(4,128);gpu.draw_textured_triangles(VERTEX_OFFSET,INDEX_OFFSET,3)
        self.assertEqual((gpu.pixel(0,0),gpu.depth[0],gpu.stencil[0]),(pixel(dst),DEPTH_MAX,0))
        gpu.set_alpha_state(7,0);gpu.draw_textured_triangles(VERTEX_OFFSET,INDEX_OFFSET,3)
        linear=[convert(p,LINEAR) for p in pixels]
        src=tuple((a+b+1)//2 for a,b in zip(*linear))
        combined=expected(1,src,dst)
        self.assertEqual((gpu.pixel(0,0),gpu.depth[0],gpu.stencil[0]),
                         (pixel((combined[0],dst[1],dst[2],combined[3])),4,9))

    def test_raw_operations_rebind_and_unsupported_logic_combination(self):
        mem=memory();gpu=GpuDevice(mem);second=GpuDevice(memory())
        src=(190,70,200,125);dst=(30,160,40,230)
        gpu.set_texture(TEXTURE_OFFSET,1,1);write_texels(mem,TEXTURE_ADDRESS,1,1,[pixel(src)])
        self.assertTrue(gpu.set_logic_op(6))
        self.assertFalse(gpu.set_color_transfer(1))
        self.assertEqual(gpu.color_transfer,0);self.assertEqual(gpu.logic_op,6)
        self.assertTrue(gpu.set_blend(0));self.assertTrue(gpu.set_color_transfer(1))
        for bad in (-1,2,True,0.0,None):
            self.assertFalse(gpu.set_color_transfer(bad))
            self.assertEqual(gpu.color_transfer,1)
        self.assertFalse(gpu.set_logic_op(6))
        self.assertEqual(gpu.blend,0)
        gpu.set_render_target(DEST);gpu.clear(pixel(dst))
        self.assertEqual(gpu.pixel(0,0),pixel(dst))
        gpu.fill_rect(1,0,1,1,pixel(src));self.assertEqual(gpu.pixel(1,0),pixel(src))
        gpu.draw_textured_quad(0,0,1,1)
        self.assertEqual(gpu.pixel(0,0),int.from_bytes(convert(src,ENCODED),"little"))
        # Explicit byte-copy and resolve do not implicitly linearize or retag.
        mem.write(VRAM_BASE+SOURCE,bytes((20,40,60,80))*PIXELS+
                  bytes((80,60,40,20))*PIXELS)
        self.assertTrue(gpu.copy_color_rect(SOURCE,0,0,2,0,1,1))
        self.assertEqual(gpu.pixel(2,0),pixel((20,40,60,80)))
        self.assertTrue(gpu.resolve_color_rect(SOURCE,2,0,0,3,0,1,1))
        self.assertEqual(gpu.pixel(3,0),pixel((50,50,50,50)))
        gpu.set_render_target(0);self.assertEqual(gpu.color_transfer,1)
        self.assertEqual(second.color_transfer,0)
        self.assertTrue(gpu.set_color_transfer(0));self.assertTrue(gpu.set_logic_op(6))
        gpu.clear(pixel(dst));gpu.draw_textured_quad(0,0,1,1)
        self.assertEqual(gpu.pixel(0,0),pixel(src)^pixel(dst))

    def test_ring_and_guest_switch_transfer_independently_of_blend(self):
        helper=test_gpu.GpuRingTests()
        mem,gpu,rings,services=helper.build(16)
        handle=services[("gpu.dll","CreateRing")](helper.RING,16);ring=rings[0]
        ring.read_pointer=ring.write_pointer=15
        helper.write(mem,ring,15,[SET_TRANSFER]);ring.write_pointer=0
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),0)
        self.assertEqual((gpu.color_transfer,ring.read_pointer),(0,15))
        helper.write(mem,ring,0,[2]);ring.write_pointer=1
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),0)
        self.assertEqual((gpu.color_transfer,ring.read_pointer),(0,15))
        helper.write(mem,ring,0,[1])
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),1)
        self.assertEqual((gpu.color_transfer,ring.read_pointer),(1,1))

        src=(230,15,90,51);dst=(190,120,110,75)
        commands=[CMD_CLEAR,pixel(dst),CMD_SET_TEXTURE,TEXTURE_OFFSET,1,1,CMD_SET_BLEND,1]
        for x,e in enumerate((0,1,0)):
            commands += [SET_TRANSFER,e,CMD_DRAW_TEXTURED_QUAD,x,0,1,1]
        commands += [CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        want=bytes(legacy(1,src,dst))+expected(1,src,dst)+bytes(legacy(1,src,dst))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                write_texels(cpu.memory,TEXTURE_ADDRESS,1,1,[pixel(src)])
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.present()[:12],want)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
