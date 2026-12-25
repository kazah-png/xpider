"""Synthetic BC1 block textures: independent palette and RGBA raster oracles."""
import itertools
import random
import struct
import unittest
from fractions import Fraction

from pe_loader import parse_pe
from tests import test_gpu
from tests.test_gpu import (TEXTURE_OFFSET, TEXTURE_ADDRESS, VERTEX_OFFSET, INDEX_OFFSET,
                            make_gpu_pe, make_memory, put_vertices, put_indices)
from xpider_emu.gpu import (GpuDevice, VRAM_BASE, VRAM_SIZE, FRAMEBUFFER_BYTES,
                            DEPTH_MAX, TEXTURE_BC1, TEXTURE_RGBA8,
                            CMD_CLEAR, CMD_SET_TEXTURE_FORMAT, CMD_SET_TEXTURE_FORMAT_MIPS,
                            CMD_SET_TEXTURE_LOD, CMD_SET_TEXTURE_SWIZZLE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_FENCE, CMD_END)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu


def block(a,b,selectors):
    return struct.pack("<HHI",a,b,sum(i << (2*p) for p,i in enumerate(selectors)))


def palette(a,b):
    # Independent endpoint expansion using bit-string repetition; exact
    # rational interpolation followed by integer truncation in byte space.
    def channels(value):
        raw=f"{value:016b}"
        return tuple(int((bits*2)[:8],2) for bits in (raw[:5],raw[5:11],raw[11:]))+(255,)
    x,y=channels(a),channels(b)
    def blend(weight):
        return tuple(int(c*weight+d*(1-weight)) for c,d in zip(x,y))
    if a>b: return x,y,blend(Fraction(2,3)),blend(Fraction(1,3))
    return x,y,blend(Fraction(1,2)),(0,0,0,0)


def decode(raw,width,height,pitch):
    pixels=bytearray(width*height*4)
    for by in range((height+3)//4):
        for bx in range((width+3)//4):
            at=by*pitch+bx*8
            a,b,packed=struct.unpack_from("<HHI",raw,at)
            colors=palette(a,b)
            digits=[int(f"{packed:032b}"[i:i+2],2) for i in range(0,32,2)][::-1]
            for i,index in enumerate(digits):
                x,y=bx*4+i%4,by*4+i//4
                if x<width and y<height:
                    dest=(y*width+x)*4
                    pixels[dest:dest+4]=bytes(colors[index])
    return bytes(pixels)


def texture(rng,width,height,pitch):
    rows=(height+3)//4
    columns=(width+3)//4
    data=bytearray()
    for by in range(rows):
        for bx in range(columns):
            a,b=rng.randrange(65536),rng.randrange(65536)
            data+=block(a,b,[rng.randrange(4) for _ in range(16)])
        if by<rows-1: data+=bytes([0xe7])*(pitch-8*columns)
    return bytes(data)


class BC1Tests(unittest.TestCase):
    def test_seeded_block_palettes_all_selectors_against_independent_decoder(self):
        memory=make_memory()
        device=GpuDevice(memory)
        rng=random.Random(631)
        endpoints=[(0xf800,0x001f),(0x001f,0xf800),(0,0),(0xffff,0xffff),
                   (0x1234,0x1234),(0x07e0,0x0001),(0xa6c9,0x2257),(0x1234,0x5678)]
        endpoints.extend((rng.randrange(65536),rng.randrange(65536)) for _ in range(504))
        for a,b in endpoints:
            selectors=list(range(4))*4
            rng.shuffle(selectors)
            raw=block(a,b,selectors)
            memory.write(TEXTURE_ADDRESS,raw)
            self.assertTrue(device.set_texture_format(TEXTURE_OFFSET,4,4,8,TEXTURE_BC1))
            expected=decode(raw,4,4,8)
            self.assertEqual(bytes(v for y in range(4) for x in range(4)
                                   for v in device._texel(TEXTURE_OFFSET,8,x,y).to_bytes(4,"little")),expected)
            device.clear(0x44332211)
            self.assertTrue(device.draw_textured_quad(0,0,4,4))
            pixels=[expected[i:i+4] for i in range(0,64,4)]
            self.assertEqual([device.pixel(x,y) for y in range(4) for x in range(4)],
                             [int.from_bytes(p,"little") if p[3] else 0x44332211 for p in pixels])

    def test_odd_pitched_block_rows_and_no_stale_decoding(self):
        memory=make_memory(); device=GpuDevice(memory)
        rng=random.Random(632)
        for width,height,pitch in ((1,1,8),(5,7,24),(9,2,32),(3,13,16)):
            raw=texture(rng,width,height,pitch)
            memory.write(TEXTURE_ADDRESS,raw)
            self.assertTrue(device.set_texture_format(TEXTURE_OFFSET,width,height,pitch,TEXTURE_BC1))
            for revision in range(2):
                if revision:
                    raw=block(0xffff,0,[0]*16)+raw[8:]
                    memory.write(TEXTURE_ADDRESS,raw)
                decoded=decode(raw,width,height,pitch)
                device.clear(0x44332211)
                self.assertTrue(device.draw_textured_quad(0,0,width,height))
                expected=[int.from_bytes(p,"little") if p[3] else 0x44332211
                          for p in (decoded[i:i+4] for i in range(0,len(decoded),4))]
                self.assertEqual([device.pixel(x,y) for y in range(height) for x in range(width)],expected)
                self.assertEqual(memory.read(TEXTURE_ADDRESS,len(raw)),raw)

    def test_packed_mips_filter_wrap_swizzle_and_raster_paths_against_rgba(self):
        rng=random.Random(633)
        actual_mem,ref_mem=make_memory(),make_memory()
        actual,ref=GpuDevice(actual_mem),GpuDevice(ref_mem)
        encoded,expanded=bytearray(),bytearray()
        for w,h in ((7,9),(3,4),(1,2),(1,1)):
            pitch=(w+3)//4*8
            raw=texture(rng,w,h,pitch)
            encoded+=raw; expanded+=decode(raw,w,h,pitch)
        actual_mem.write(TEXTURE_ADDRESS,encoded)
        ref_mem.write(TEXTURE_ADDRESS,expanded)
        self.assertTrue(actual.set_texture_format_mips(TEXTURE_OFFSET,7,9,4,TEXTURE_BC1))
        self.assertTrue(ref.set_texture_mips(TEXTURE_OFFSET,7,9,4))
        self.assertEqual(actual.texture_levels,((TEXTURE_OFFSET,7,9,16),
            (TEXTURE_OFFSET+48,3,4,8),(TEXTURE_OFFSET+56,1,2,8),(TEXTURE_OFFSET+64,1,1,8)))
        vertices=[(0,0,4,-512,0xffffff80,256),(11,0,4,2304,128,384),(0,11,4,0,2816,256)]
        for memory in (actual_mem,ref_mem):
            put_vertices(memory,VERTEX_OFFSET,vertices); put_indices(memory,INDEX_OFFSET,[0,1,2])
        for lod,filter_id,wrap,swizzle in itertools.product((0,127,256,511,768),(0,1),
                ((0,0),(1,2),(2,1),(3,3)),((0,1,2,3),(2,0,3,5),(5,4,1,3))):
            for device in (actual,ref):
                device.clear(0x44332211); device.clear_depth(DEPTH_MAX)
                self.assertTrue(device.set_texture_lod(lod)); self.assertTrue(device.set_filter(filter_id))
                self.assertTrue(device.set_wrap_axes(*wrap)); self.assertTrue(device.set_texture_swizzle(*swizzle))
                self.assertTrue(device.set_border_color(0x557799bb))
                self.assertTrue(device.draw_textured_quad(12,0,9,11))
                self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET,INDEX_OFFSET,3))
            self.assertEqual(actual.present(),ref.present(),(lod,filter_id,wrap,swizzle))
            self.assertEqual(actual.depth,ref.depth)
        self.assertEqual(actual_mem.read(TEXTURE_ADDRESS,len(encoded)),encoded)

    def test_exact_last_block_and_invalid_binding_preserve_state(self):
        mem=Memory(); mem.map(VRAM_BASE,FRAMEBUFFER_BYTES,"rw")
        raw=block(0xf800,0,[0]*16)
        mem.map(VRAM_BASE+VRAM_SIZE-16,16,"r",raw+raw)
        device=GpuDevice(mem)
        self.assertTrue(device.set_texture_format_mips(VRAM_SIZE-16,2,2,2,TEXTURE_BC1))
        self.assertTrue(device.set_texture_lod(128))
        state=(device.texture_levels,device.texture,device.texture_format,device.texture_level,device.texture_lod_fraction)
        for args in ((VRAM_SIZE-8,5,1,16,TEXTURE_BC1),(VRAM_SIZE-8,1,5,8,TEXTURE_BC1),
                     (VRAM_SIZE-7,1,1,8,TEXTURE_BC1),(VRAM_SIZE-8,1,1,7,TEXTURE_BC1),
                     (VRAM_SIZE-8,1,1,9,TEXTURE_BC1),(VRAM_SIZE-8,1,1,8,15),
                     (VRAM_SIZE-24,1,1,8,TEXTURE_BC1)):
            self.assertFalse(device.set_texture_format(*args))
        self.assertFalse(device.set_texture_format_mips(VRAM_SIZE-8,2,2,2,TEXTURE_BC1))
        self.assertEqual((device.texture_levels,device.texture,device.texture_format,device.texture_level,
                          device.texture_lod_fraction),state)
        self.assertTrue(device.set_texture_level(1)); self.assertTrue(device.draw_textured_quad(0,0,1,1))
        self.assertEqual(device.pixel(0,0),0xff0000ff)
        # Even a constant swizzle must bind a complete compressed block.
        short=Memory(); short.map(VRAM_BASE,FRAMEBUFFER_BYTES,"rw")
        short.map(VRAM_BASE+VRAM_SIZE-8,7,"r",raw[:7])
        other=GpuDevice(short); other.set_texture_swizzle(5,5,5,5)
        self.assertFalse(other.set_texture_format(VRAM_SIZE-8,1,1,8,TEXTURE_BC1))

    def test_feedback_spans_use_stored_blocks_and_both_selected_levels(self):
        memory=Memory(); memory.map(VRAM_BASE,VRAM_SIZE,"rw")
        device=GpuDevice(memory)
        self.assertTrue(device.set_render_target(FRAMEBUFFER_BYTES))
        offset=FRAMEBUFFER_BYTES-8
        memory.write(VRAM_BASE+offset,block(0xf800,0,[0]*16))
        self.assertTrue(device.set_texture_format(offset,4,4,8,TEXTURE_BC1))
        self.assertTrue(device.draw_textured_quad(0,0,4,4))
        self.assertEqual(device.pixel(0,0),0xff0000ff)
        self.assertTrue(device.set_texture_format_mips(offset,4,4,2,TEXTURE_BC1))
        self.assertTrue(device.set_texture_lod(1))
        before=device.present()
        self.assertFalse(device.draw_textured_quad(0,0,4,4))
        self.assertEqual(device.present(),before)
        self.assertTrue(device.set_texture_level(0)); self.assertTrue(device.draw_textured_quad(0,0,4,4))
        self.assertTrue(device.set_texture(TEXTURE_OFFSET,1,1)); self.assertEqual(device.texture_format,TEXTURE_RGBA8)

    def test_transparent_selector_and_depth_compare_scope(self):
        memory=make_memory(); device=GpuDevice(memory)
        memory.write(TEXTURE_ADDRESS,block(0,0xffff,[3]*16))
        self.assertTrue(device.set_texture_format(TEXTURE_OFFSET,1,1,8,TEXTURE_BC1))
        device.clear(0x44332211)
        self.assertTrue(device.draw_textured_quad(0,0,1,1)); self.assertEqual(device.pixel(0,0),0x44332211)
        self.assertTrue(device.set_texture_swizzle(5,5,5,5))
        self.assertTrue(device.draw_textured_quad(0,0,1,1)); self.assertEqual(device.pixel(0,0),0xffffffff)
        self.assertTrue(device.set_depth_texture_compare(1,7,0,0))
        self.assertFalse(device.draw_textured_quad(0,0,1,1))
        self.assertEqual(device.pixel(0,0),0xffffffff)

    def test_split_ring_binds_bc1_only_after_complete_packet(self):
        helper=test_gpu.GpuRingTests()
        memory,device,rings,services=helper.build()
        handle=services[("gpu.dll","CreateRing")](helper.RING,16)
        ring=rings[0]; ring.read_pointer=ring.write_pointer=14
        helper.write(memory,ring,14,[CMD_SET_TEXTURE_FORMAT,TEXTURE_OFFSET])
        helper.write(memory,ring,0,[4,4,8]); ring.write_pointer=3
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),0)
        self.assertIsNone(device.texture)
        helper.write(memory,ring,3,[TEXTURE_BC1]); ring.write_pointer=4
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),1)
        self.assertEqual(device.texture_format,TEXTURE_BC1)
        self.assertEqual(ring.read_pointer,4)

    def test_guest_draws_both_bc1_modes_and_mip_alpha(self):
        background=0x44332211
        commands=[CMD_CLEAR,background,CMD_SET_TEXTURE_FORMAT_MIPS,TEXTURE_OFFSET,4,4,2,TEXTURE_BC1,
                  CMD_DRAW_TEXTURED_QUAD,0,0,4,4,CMD_SET_TEXTURE_LOD,256,
                  CMD_DRAW_TEXTURED_QUAD,4,0,2,2,CMD_SET_TEXTURE_SWIZZLE,0,1,2,5,
                  CMD_DRAW_TEXTURED_QUAD,6,0,2,2,CMD_FENCE,97,CMD_END]
        cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,gpu=True)
        data=block(0xf800,0x001f,list(range(4))*4)+block(0,0xffff,[3]*16)
        cpu.memory.write(TEXTURE_ADDRESS,data)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"],1); self.assertEqual(cpu.gpu.fence,97)
        self.assertEqual([cpu.gpu.pixel(x,0) for x in range(8)],
                         [0xff0000ff,0xffff0000,0xff5500aa,0xffaa0055,background,background,0xff000000,0xff000000])
        self.assertEqual(cpu.memory.read(TEXTURE_ADDRESS,len(data)),data)


if __name__=="__main__": unittest.main()
