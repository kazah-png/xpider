"""Dynamic RGBA blend constants in ordinary and explicit sample fragments."""
from fractions import Fraction
import random
import struct
import unittest

from pe_loader import parse_pe
from tests import test_gpu
from tests.test_gpu import make_gpu_pe, put_vertices, write_texels, TEXTURE_OFFSET, TEXTURE_ADDRESS, VERTEX_OFFSET, INDEX_OFFSET, put_indices
from tests.test_gpu_blend import pixel, reference as legacy_reference
from tests.test_gpu_depth_bounds import draw_path
from tests.test_gpu_multisample_coverage import install
from tests.test_gpu_multisample_depth import DS, PIXELS
from tests.test_gpu_multisample_indexed import surfaces
from tests.test_gpu_resolve import SIZE, SOURCE, memory
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_CLEAR, CMD_DRAW_TEXTURED_QUAD, CMD_SET_BLEND_EQUATION,
    CMD_SET_TEXTURE, CMD_END, DEPTH_MAX, GpuDevice, VRAM_BASE, FILTER_BILINEAR,
)
from xpider_emu.pe_runner import create_pe_cpu

SET_CONSTANT = 78


def reference(state, src, dst, constant):
    out=[]
    for i,(s,d,c) in enumerate(zip(src,dst,constant)):
        op,sf,df=state[3:] if i==3 else state[:3]
        factors=(0,255,s,255-s,d,255-d,src[3],255-src[3],dst[3],255-dst[3],
                 c,255-c,constant[3],255-constant[3])
        a,b=Fraction(s*factors[sf],255),Fraction(d*factors[df],255)
        result=(a+b,a-b,b-a,min(s,d),max(s,d))[op]
        out.append(max(0,min(255,int(result+Fraction(1,2)))))
    return bytes(out)


class BlendConstantTests(unittest.TestCase):
    def test_new_factor_pairs_in_quad_and_depth_tested_textured_triangle(self):
        mem=test_gpu.make_memory();gpu=GpuDevice(mem)
        gpu.set_texture(TEXTURE_OFFSET,1,1);gpu.set_alpha_state(7,0)
        put_vertices(mem,VERTEX_OFFSET,[(1,0,3,0,0,256),(3,0,3,0,0,256),(1,2,3,0,0,256)])
        put_indices(mem,INDEX_OFFSET,[0,1,2])
        rng=random.Random(0xB1E78)
        pairs=[((231,15,127,51),(211,190,1,75),(0,255,1,254)),
               ((0,128,255,0),(1,2,255,200),(255,0,128,127)),
               ((255,255,1,255),(255,0,32,0),(0,0,0,0)),
               ((17,128,222,127),(127,2,225,127),(255,255,255,255))]
        for op in range(5):
            for sf in range(14):
                for df in range(14):
                    if sf<10 and df<10:
                        continue
                    state=(op,sf,df,(op+1)%5,df,sf)
                    self.assertTrue(gpu.set_blend_equation(*state))
                    seeded=tuple(tuple(rng.randrange(256) for _ in range(4)) for _ in range(3))
                    for src,dst,c in pairs+[seeded]:
                        self.assertTrue(gpu.set_blend_constant(pixel(c)))
                        write_texels(mem,TEXTURE_ADDRESS,1,1,[pixel(src)])
                        gpu.fill_rect(0,0,2,1,pixel(dst));gpu.depth[1]=DEPTH_MAX
                        want=int.from_bytes(reference(state,src,dst,c),"little")
                        self.assertTrue(gpu.draw_textured_quad(0,0,1,1))
                        self.assertTrue(gpu.draw_textured_triangles(VERTEX_OFFSET,INDEX_OFFSET,3))
                        self.assertEqual((gpu.pixel(0,0),gpu.pixel(1,0)),(want,want),(state,src,dst,c))
                        self.assertEqual(gpu.depth[1],3)

    def test_default_and_persistence_across_pipeline_changes(self):
        mem=test_gpu.make_memory();gpu=GpuDevice(mem);second=GpuDevice(test_gpu.make_memory())
        src=(190,70,200,125);dst=(30,160,40,230);c=(23,111,200,48)
        state=(0,10,11,0,12,13)
        gpu.set_texture(TEXTURE_OFFSET,1,1);write_texels(mem,TEXTURE_ADDRESS,1,1,[pixel(src)])
        self.assertTrue(gpu.set_blend_equation(*state))
        gpu.clear(pixel(dst));gpu.draw_textured_quad(0,0,1,1)
        self.assertEqual(gpu.pixel(0,0),pixel(src))
        self.assertTrue(gpu.set_blend_constant(pixel(c)))
        for bad in (-1,1<<32,True,0.0,None):
            self.assertFalse(gpu.set_blend_constant(bad))
            self.assertEqual(gpu.blend_constant,pixel(c))
        for mode in range(4):
            self.assertTrue(gpu.set_blend(mode))
            gpu.fill_rect(0,0,1,1,pixel(dst));gpu.draw_textured_quad(0,0,1,1)
            self.assertEqual(gpu.pixel(0,0),pixel(legacy_reference(mode,src,dst)))
            self.assertEqual(gpu.blend_constant,pixel(c))
        gpu.set_logic_op(6);gpu.fill_rect(0,0,1,1,pixel(dst));gpu.draw_textured_quad(0,0,1,1)
        self.assertEqual(gpu.pixel(0,0),pixel(src)^pixel(dst))
        self.assertTrue(gpu.set_blend_equation(*state))
        for slot in range(6):
            bad=list(state);bad[slot]=5 if slot%3==0 else 14
            self.assertFalse(gpu.set_blend_equation(*bad))
        gpu.set_texture(TEXTURE_OFFSET,1,1)
        gpu.fill_rect(0,0,1,1,pixel(dst));gpu.draw_textured_quad(0,0,1,1)
        self.assertEqual(gpu.pixel(0,0),int.from_bytes(reference(state,src,dst,c),"little"))
        self.assertEqual(second.blend_constant,0xffffffff)
        mem.map(VRAM_BASE+SOURCE,SIZE,"rw")
        self.assertTrue(gpu.set_render_target(SOURCE))
        gpu.clear(pixel(dst));gpu.draw_textured_quad(0,0,1,1)
        self.assertEqual(gpu.pixel(0,0),int.from_bytes(reference(state,src,dst,c),"little"))
        self.assertTrue(gpu.set_render_target(0))
        self.assertEqual(gpu.blend_constant,pixel(c))
        gpu.clear(pixel(dst));gpu.fill_rect(1,0,1,1,pixel(src))
        self.assertEqual((gpu.pixel(0,0),gpu.pixel(1,0)),(pixel(dst),pixel(src)))

    def test_full_explicit_sample_surfaces_with_independent_destination_and_mask(self):
        rng=random.Random(0x78a)
        for samples in (2,4,8):
            for path in range(9):
                for state,c,mask in (
                    ((0,10,11,2,12,13),(5,100,253,127),15),
                    ((1,13,12,4,11,10),(255,2,0,80),9),
                    ((3,12,13,0,10,11),(50,1,130,200),6)):
                    mem=memory();gpu=GpuDevice(mem)
                    color=install(mem,gpu,170)
                    initial=rng.randbytes(samples*SIZE)
                    initial_ds=struct.pack("<II",DEPTH_MAX,15)*(samples*PIXELS)
                    mem.write(VRAM_BASE+SOURCE,initial);mem.write(VRAM_BASE+DS,initial_ds)
                    self.assertTrue(draw_path(mem,gpu,samples,path,color))
                    full,full_ds=surfaces(mem,samples)
                    mem.write(VRAM_BASE+SOURCE,initial);mem.write(VRAM_BASE+DS,initial_ds)
                    # Install restores vertex encoding and topology before
                    # repeating a path whose helper changes those fields.
                    color=install(mem,gpu,170)
                    gpu.set_primitive_topology(0,0)
                    self.assertTrue(gpu.set_blend_constant(pixel(c)))
                    self.assertTrue(gpu.set_blend_equation(*state))
                    self.assertTrue(gpu.set_color_mask(mask))
                    self.assertTrue(draw_path(mem,gpu,samples,path,color))
                    expected=bytearray(initial)
                    for i in range(samples*PIXELS):
                        start=4*i
                        if path==0:
                            covered=full[start:start+4]!=initial[start:start+4]
                        else:
                            covered=full_ds[8*i:8*i+8]!=initial_ds[8*i:8*i+8]
                        if covered:
                            src=full[start:start+4];dst=initial[start:start+4]
                            value=src if path<2 else reference(state,src,dst,c)
                            for ch in range(4):
                                if mask&1<<ch:
                                    expected[start+ch]=value[ch]
                    out,ds=surfaces(mem,samples)
                    self.assertTrue(out==expected and ds==full_ds,(samples,path,state,mask))

    def test_filtered_alpha_before_blend_and_mask_after_depth_stencil(self):
        mem=test_gpu.make_memory();gpu=GpuDevice(mem)
        dst=(201,140,50,77);c=(0,255,128,13);state=(0,10,11,0,13,12)
        gpu.set_texture(TEXTURE_OFFSET,2,1);gpu.set_filter(FILTER_BILINEAR)
        put_vertices(mem,VERTEX_OFFSET,[(0,0,4,128,0,256),(2,0,4,128,0,256),(0,2,4,128,0,256)])
        put_indices(mem,INDEX_OFFSET,[0,1,2])
        write_texels(mem,TEXTURE_ADDRESS,2,1,[pixel((80,20,0,64)),pixel((40,100,160,192))])
        gpu.set_blend_constant(pixel(c));gpu.set_blend_equation(*state)
        gpu.clear(pixel(dst));gpu.set_color_mask(9)
        gpu.set_stencil_state(1,7,9,255,255,0,0,2);gpu.set_alpha_state(4,128)
        gpu.draw_textured_triangles(VERTEX_OFFSET,INDEX_OFFSET,3)
        self.assertEqual((gpu.pixel(0,0),gpu.depth[0],gpu.stencil[0]),(pixel(dst),DEPTH_MAX,0))
        gpu.set_alpha_state(7,0);gpu.draw_textured_triangles(VERTEX_OFFSET,INDEX_OFFSET,3)
        mixed=reference(state,(60,60,80,128),dst,c)
        self.assertEqual((gpu.pixel(0,0),gpu.depth[0],gpu.stencil[0]),
                         (pixel((mixed[0],dst[1],dst[2],mixed[3])),4,9))

    def test_wrapped_ring_waits_for_complete_constant(self):
        helper=test_gpu.GpuRingTests()
        mem,gpu,rings,services=helper.build(16)
        handle=services[("gpu.dll","CreateRing")](helper.RING,16);ring=rings[0]
        ring.read_pointer=ring.write_pointer=15
        helper.write(mem,ring,15,[SET_CONSTANT]);ring.write_pointer=0
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),0)
        self.assertEqual((gpu.blend_constant,ring.read_pointer),(0xffffffff,15))
        helper.write(mem,ring,0,[0x12345678]);ring.write_pointer=1
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),1)
        self.assertEqual((gpu.blend_constant,ring.read_pointer),(0x12345678,1))

    def test_guest_changes_constant_without_rebinding_equation(self):
        src=(230,15,90,51);dst=(190,120,110,75)
        constants=((0,255,128,127),(255,0,127,128),(31,57,177,200))
        state=(0,10,11,0,12,13)
        commands=[CMD_CLEAR,pixel(dst),CMD_SET_TEXTURE,TEXTURE_OFFSET,1,1,
                  CMD_SET_BLEND_EQUATION,*state]
        for x,c in enumerate(constants):
            commands += [SET_CONSTANT,pixel(c),CMD_DRAW_TEXTURED_QUAD,x,0,1,1]
        commands += [CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                write_texels(cpu.memory,TEXTURE_ADDRESS,1,1,[pixel(src)])
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.present()[:12],b"".join(reference(state,src,dst,c) for c in constants))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
