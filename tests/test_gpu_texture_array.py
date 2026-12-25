"""Layer-major synthetic texture arrays, independent of the mip oracle."""

import itertools
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import (TEXTURE_OFFSET, TEXTURE_ADDRESS, VERTEX_OFFSET, INDEX_OFFSET,
                            make_gpu_pe, make_memory, put_vertices, put_indices)
from tests import test_gpu
from xpider_emu import codegen
from xpider_emu.gpu import GpuDevice, VRAM_BASE, VRAM_SIZE, FRAMEBUFFER_BYTES, DEPTH_MAX
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu

BIND, LAYER = 59, 60

# Independent format layout: texel/block edge and byte count.
LAYOUTS = ((1,4),(1,4),(1,1),(1,2),(1,8),(4,8),(4,16),(4,16),(4,8),(4,16),
           (1,4),(1,4),(4,8),(4,16),(4,16))


def chain_layout(width,height,levels,fmt):
    edge,size=LAYOUTS[fmt]
    offset=0
    chain=[]
    for level in range(levels):
        w=max(1,width//2**level); h=max(1,height//2**level)
        pitch=((w+edge-1)//edge)*size
        rows=(h+edge-1)//edge
        chain.append((offset,w,h,pitch))
        offset+=rows*pitch
    return tuple(chain),offset


def state(gpu):
    return (gpu.texture_layers,gpu.texture_layer,gpu.texture_levels,gpu.texture,
            gpu.texture_format,gpu.texture_level,gpu.texture_lod_fraction)


class TextureArrayTests(unittest.TestCase):
    def test_packed_layer_offsets_for_all_formats_and_odd_mips(self):
        mem=Memory(); mem.map(VRAM_BASE,VRAM_SIZE,"rw")
        gpu=GpuDevice(mem)
        for fmt,(width,height),layers in itertools.product(range(15),((7,9),(1,13),(17,1)),(1,3,16)):
            count=max(width,height).bit_length()
            chain,stride=chain_layout(width,height,count,fmt)
            self.assertTrue(gpu.set_texture_array(TEXTURE_OFFSET,width,height,count,fmt,layers))
            expected=tuple(tuple((TEXTURE_OFFSET+layer*stride+off,w,h,pitch)
                                 for off,w,h,pitch in chain) for layer in range(layers))
            self.assertEqual(gpu.texture_layers,expected)
            self.assertEqual(gpu.texture_layer,0)
            for layer in reversed(range(layers)):
                self.assertTrue(gpu.set_texture_lod(128))
                self.assertTrue(gpu.set_texture_layer(layer))
                self.assertEqual(gpu.texture_levels,expected[layer])
                self.assertEqual(gpu.texture,expected[layer][0])
                self.assertEqual(gpu.texture_lod_fraction,128)
                self.assertTrue(gpu.set_texture_level(count-1))
                self.assertEqual(gpu.texture,expected[layer][-1])
            self.assertEqual(gpu.texture_layer,0)

    def test_selected_layer_matches_separate_texture_for_both_raster_paths(self):
        rng=random.Random(60031)
        for fmt in range(15):
            actual_mem,ref_mem=make_memory(),make_memory()
            actual,ref=GpuDevice(actual_mem),GpuDevice(ref_mem)
            _,stride=chain_layout(7,9,4,fmt)
            raw=bytes(rng.randrange(256) for _ in range(stride*3))
            actual_mem.write(TEXTURE_ADDRESS,raw)
            self.assertTrue(actual.set_texture_array(TEXTURE_OFFSET,7,9,4,fmt,3))
            for mem in (actual_mem,ref_mem):
                put_vertices(mem,VERTEX_OFFSET,[(0,0,9,-256,0xffffff80,256),
                                                 (10,0,9,2048,128,384),(0,10,9,0,2560,256)])
                put_indices(mem,INDEX_OFFSET,[0,1,2])
            for layer,lod,filt in itertools.product((2,0,1),(0,127,384,768),(0,1)):
                self.assertTrue(actual.set_texture_lod(lod))
                self.assertTrue(actual.set_texture_layer(layer))
                self.assertEqual((actual.texture_level,actual.texture_lod_fraction),divmod(lod,256))
                ref_mem.write(TEXTURE_ADDRESS,raw[layer*stride:(layer+1)*stride])
                self.assertTrue(ref.set_texture_format_mips(TEXTURE_OFFSET,7,9,4,fmt))
                self.assertTrue(ref.set_texture_lod(lod))
                wrap=(layer,(layer+1)%4)
                for gpu in (actual,ref):
                    gpu.clear(0x44332211); gpu.clear_depth(DEPTH_MAX)
                    self.assertTrue(gpu.set_filter(filt))
                    self.assertTrue(gpu.set_wrap_axes(*wrap))
                    self.assertTrue(gpu.set_texture_swizzle(*(range(4) if layer!=1 else (1,0,2,5))))
                    self.assertTrue(gpu.set_border_color(0x6513ab1f))
                    if fmt==4:
                        self.assertTrue(gpu.set_depth_texture_compare(layer%2,3,0x80000000,0))
                    self.assertTrue(gpu.draw_textured_quad(12,0,9,11))
                    self.assertTrue(gpu.draw_textured_triangles(VERTEX_OFFSET,INDEX_OFFSET,3))
                self.assertEqual(actual.present(),ref.present(),(fmt,layer,lod,filt))
                self.assertEqual(actual.depth,ref.depth)
            self.assertEqual(actual_mem.read(TEXTURE_ADDRESS,len(raw)),raw)

    def test_layer_data_is_live_and_never_blends_across_layers(self):
        mem=make_memory(); gpu=GpuDevice(mem)
        # 2x1 + 1x1 in each of two layers, distinct uniform levels.
        colors=[0xff0000ff]*3+[0xff00ff00]*2+[0xffff0000]
        mem.write(TEXTURE_ADDRESS,struct.pack("<6I",*colors))
        self.assertTrue(gpu.set_texture_array(TEXTURE_OFFSET,2,1,2,0,2))
        self.assertTrue(gpu.set_texture_lod(128))
        self.assertTrue(gpu.draw_textured_quad(0,0,2,1))
        self.assertEqual(gpu.pixel(0,0),0xff0000ff)
        self.assertTrue(gpu.set_texture_layer(1))
        self.assertTrue(gpu.draw_textured_quad(2,0,2,1))
        self.assertEqual(gpu.pixel(2,0),0xff808000)
        mem.write(TEXTURE_ADDRESS+20,struct.pack("<I",0xffffffff))
        self.assertTrue(gpu.draw_textured_quad(4,0,2,1))
        self.assertEqual(gpu.pixel(4,0),0xff80ff80)
        self.assertTrue(gpu.set_texture_layer(0))
        self.assertTrue(gpu.draw_textured_quad(6,0,2,1))
        self.assertEqual(gpu.pixel(6,0),0xff0000ff)

    def test_invalid_array_or_layer_never_replaces_selected_state(self):
        mem=make_memory(); gpu=GpuDevice(mem)
        self.assertFalse(gpu.set_texture_layer(0))
        self.assertTrue(gpu.set_texture_array(TEXTURE_OFFSET,4,4,3,9,3))
        self.assertTrue(gpu.set_texture_layer(2)); self.assertTrue(gpu.set_texture_lod(383))
        before=state(gpu)
        for params in ((TEXTURE_OFFSET,4,4,3,9,0),(TEXTURE_OFFSET,4,4,3,9,17),
                       (TEXTURE_OFFSET,4,4,3,9,True),(TEXTURE_OFFSET,4,4,3,9,1.0),
                       (TEXTURE_OFFSET+1,4,4,3,9,2),(TEXTURE_OFFSET,4,4,4,9,2),
                       (TEXTURE_OFFSET,0,4,1,9,1),(TEXTURE_OFFSET,4,257,1,9,1),
                       (TEXTURE_OFFSET,4,4,1,15,2),(VRAM_SIZE-16,4,4,1,9,2),
                       (TEXTURE_OFFSET,256,256,1,0,16)):
            self.assertFalse(gpu.set_texture_array(*params),params)
            self.assertEqual(state(gpu),before)
        for layer in (-1,3,True,1.0,0xffffffff):
            self.assertFalse(gpu.set_texture_layer(layer))
            self.assertEqual(state(gpu),before)

    def test_exact_complete_span_and_feedback_on_selected_levels_only(self):
        # The whole array, including unselected layers, must be readable.
        mem=Memory(); mem.map(VRAM_BASE,FRAMEBUFFER_BYTES,"rw")
        offset=VRAM_SIZE-6*8
        data=bytes((17,23,0,0,0,0,0,0))*6
        mem.map(VRAM_BASE+offset,len(data),"r",data)
        gpu=GpuDevice(mem)
        self.assertTrue(gpu.set_texture_array(offset,4,4,2,8,3))
        self.assertTrue(gpu.set_texture_layer(2))
        self.assertTrue(gpu.draw_textured_quad(0,0,4,4))
        self.assertEqual(gpu.pixel(0,0),0xff000011)
        before=state(gpu)
        self.assertFalse(gpu.set_texture_array(offset+8,4,4,2,8,3))
        self.assertEqual(state(gpu),before)
        short=Memory(); short.map(VRAM_BASE,FRAMEBUFFER_BYTES,"rw")
        short.map(VRAM_BASE+offset,len(data)-1,"r",data[:-1])
        self.assertFalse(GpuDevice(short).set_texture_array(offset,4,4,2,8,3))

        mem=make_memory(); gpu=GpuDevice(mem)
        offset=FRAMEBUFFER_BYTES-8
        mem.write(VRAM_BASE+offset,struct.pack("<6I",*[0xff112233]*6))
        self.assertTrue(gpu.set_texture_array(offset,2,1,2,0,2))
        self.assertFalse(gpu.draw_textured_quad(0,0,2,1))
        self.assertTrue(gpu.set_texture_lod(128)); self.assertTrue(gpu.set_texture_layer(1))
        self.assertTrue(gpu.draw_textured_quad(0,0,2,1))
        self.assertEqual(gpu.pixel(0,0),0xff112233)
        self.assertTrue(gpu.set_render_target(FRAMEBUFFER_BYTES))
        self.assertTrue(gpu.set_texture_layer(0))
        previous=mem.read(VRAM_BASE+FRAMEBUFFER_BYTES,FRAMEBUFFER_BYTES)
        self.assertFalse(gpu.draw_textured_quad(0,0,2,1)) # second mip aliases
        self.assertEqual(mem.read(VRAM_BASE+FRAMEBUFFER_BYTES,FRAMEBUFFER_BYTES),previous)
        self.assertTrue(gpu.set_texture_level(0))
        self.assertTrue(gpu.draw_textured_quad(0,0,2,1))

    def test_existing_binds_reset_array_and_lod(self):
        gpu=GpuDevice(make_memory())
        binds=(lambda:gpu.set_texture(TEXTURE_OFFSET,2,2),
               lambda:gpu.set_texture_pitch(TEXTURE_OFFSET,2,2,12),
               lambda:gpu.set_texture_format(TEXTURE_OFFSET,2,2,2,2),
               lambda:gpu.set_texture_mips(TEXTURE_OFFSET,2,2,2),
               lambda:gpu.set_texture_format_mips(TEXTURE_OFFSET,2,2,2,3))
        for bind in binds:
            self.assertTrue(gpu.set_texture_array(TEXTURE_OFFSET,4,4,3,6,3))
            self.assertTrue(gpu.set_texture_layer(2)); self.assertTrue(gpu.set_texture_lod(300))
            self.assertTrue(bind())
            self.assertEqual(gpu.texture_layers,(gpu.texture_levels,))
            self.assertEqual((gpu.texture_layer,gpu.texture_level,gpu.texture_lod_fraction),(0,0,0))
            self.assertFalse(gpu.set_texture_layer(1)); self.assertTrue(gpu.set_texture_layer(0))

    def test_split_ring_array_bind_is_not_published_until_complete(self):
        helper=test_gpu.GpuRingTests()
        memory,gpu,rings,services=helper.build(16)
        handle=services[("gpu.dll","CreateRing")](helper.RING,16)
        ring=rings[0]; ring.read_pointer=ring.write_pointer=14
        command=[BIND,TEXTURE_OFFSET,2,2,2,0,3]
        helper.write(memory,ring,14,command[:-1]); ring.write_pointer=4
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),0)
        self.assertEqual(ring.read_pointer,14)
        self.assertEqual(gpu.texture_layers,())
        helper.write(memory,ring,4,[3]); ring.write_pointer=5
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),1)
        self.assertEqual(ring.read_pointer,5)
        helper.write(memory,ring,5,[LAYER,2]); ring.write_pointer=7
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),1)
        self.assertEqual(gpu.texture_layer,2)

    def test_guest_draws_selected_layers_on_all_engines(self):
        commands=[BIND,TEXTURE_OFFSET,2,1,2,0,2,8,0,0,2,1,
                  34,128,LAYER,1,8,2,0,2,1,30,1,8,4,0,2,1,3,131,0xffffffff]
        image=parse_pe(make_gpu_pe(commands))
        data=struct.pack("<6I",*([0xff0000ff]*3+[0xff00ff00]*2+[0xffff0000]))
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.memory.write(TEXTURE_ADDRESS,data)
                cpu.run(max_steps=100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,131)
                self.assertEqual([cpu.gpu.pixel(x,0) for x in range(6)],
                                 [0xff0000ff]*2+[0xff808000]*2+[0xffff0000]*2)
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()


if __name__=="__main__": unittest.main()
