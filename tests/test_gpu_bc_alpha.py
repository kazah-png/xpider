"""Straight-alpha compressed views: independent byte and expanded RGBA oracles."""
import itertools
import random
import unittest
from fractions import Fraction

from pe_loader import parse_pe
from tests.test_gpu import (TEXTURE_OFFSET, TEXTURE_ADDRESS, VERTEX_OFFSET, INDEX_OFFSET,
                            make_gpu_pe, make_memory, put_vertices, put_indices)
from tests.test_gpu_bc1 import block
from xpider_emu.gpu import (GpuDevice, VRAM_BASE, VRAM_SIZE, FRAMEBUFFER_BYTES,
                            DEPTH_MAX, TEXTURE_BC2, TEXTURE_BC3,
                            CMD_CLEAR, CMD_SET_TEXTURE_FORMAT_MIPS, CMD_SET_TEXTURE_LOD,
                            CMD_SET_TEXTURE_SWIZZLE, CMD_DRAW_TEXTURED_QUAD,
                            CMD_FENCE, CMD_END)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu


def pack_alpha(fmt, endpoints, selectors):
    if fmt == TEXTURE_BC2:
        return bytes(selectors[i] + 16 * selectors[i+1] for i in range(0, 16, 2))
    return bytes(endpoints) + sum(v * 8**i for i, v in enumerate(selectors)).to_bytes(6, "little")


def unpack_digits(raw, bits):
    bitstring = "".join(f"{b:08b}" for b in reversed(raw))
    return [int(bitstring[i:i+bits], 2)
            for i in range(0, len(bitstring), bits)][::-1]


def decode(raw, w, h, pitch, fmt):
    """Expand using independent bit-string selectors and rational palettes."""
    result = bytearray(w*h*4)
    for by, bx in itertools.product(range((h+3)//4), range((w+3)//4)):
        at = by*pitch + bx*16
        alpha_data, rgb_data = raw[at:at+8], raw[at+8:at+16]
        if fmt == TEXTURE_BC2:
            alphas = [v*17 for v in unpack_digits(alpha_data, 4)]
        else:
            a, b = alpha_data[:2]
            count = 7 if a>b else 5
            values = [a,b]
            for i in range(1, count):
                values.append(int(Fraction((count-i)*a+i*b,count)+Fraction(1,2)))
            if count == 5:
                values.extend((0,255))
            alphas = [values[v] for v in unpack_digits(alpha_data[2:], 3)]
        endpoints = []
        for off in (0,2):
            val = f"{int.from_bytes(rgb_data[off:off+2],'little'):016b}"
            endpoints.append(tuple(int((v*2)[:8],2) for v in (val[:5],val[5:11],val[11:])))
        a,b = endpoints
        colors = [a,b]+[tuple(int(Fraction(c*n+d*(3-n),3)) for c,d in zip(a,b))
                         for n in (2,1)]
        for i, selector in enumerate(unpack_digits(rgb_data[4:],2)):
            x,y = bx*4+i%4, by*4+i//4
            if x<w and y<h:
                pos = (y*w+x)*4
                result[pos:pos+4] = bytes(colors[selector]+(alphas[i],))
    return bytes(result)


def random_block(rng, fmt, endpoints=None):
    selectors = list(range(16)) if fmt == TEXTURE_BC2 else list(range(8))*2
    colors = list(range(4))*4
    rng.shuffle(selectors); rng.shuffle(colors)
    a,b,c,d = endpoints or (rng.randrange(256),rng.randrange(256),
                             rng.randrange(65536),rng.randrange(65536))
    return pack_alpha(fmt, (a,b), selectors)+block(c,d,colors)


def texture(rng,w,h,pitch,fmt):
    rows, cols = (h+3)//4, (w+3)//4
    return b"".join(b"".join(random_block(rng,fmt) for _ in range(cols))+
                    (b"\xe7"*(pitch-cols*16) if row<rows-1 else b"")
                    for row in range(rows))


class BCAlphaTests(unittest.TestCase):
    def test_all_selectors_against_independent_palettes(self):
        rng=random.Random(9217)
        mem=make_memory(); gpu=GpuDevice(mem)
        endpoints=[(a,b,c,d) for (a,b),(c,d) in itertools.product(
            ((0,0),(255,255),(0,255),(255,0),(12,13),(13,12),(73,170),(170,73)),
            ((0,0),(0,65535),(65535,0),(0xf800,0x1f),(0x1f,0xf800),(0x1234,0x1234)))]
        endpoints += [(rng.randrange(256),rng.randrange(256),rng.randrange(65536),rng.randrange(65536))
                      for _ in range(464)]
        for fmt in (TEXTURE_BC2,TEXTURE_BC3):
            for values in endpoints:
                raw=random_block(rng,fmt,values)
                mem.write(TEXTURE_ADDRESS,raw)
                self.assertTrue(gpu.set_texture_format(TEXTURE_OFFSET,4,4,16,fmt))
                expected=decode(raw,4,4,16,fmt)
                self.assertEqual(b"".join(gpu._texel(TEXTURE_OFFSET,16,x,y).to_bytes(4,"little")
                                          for y in range(4) for x in range(4)),expected)

    def test_rgb_mode_never_uses_bc1_transparent_selector(self):
        mem=make_memory(); gpu=GpuDevice(mem)
        for fmt, alpha in ((TEXTURE_BC2,pack_alpha(TEXTURE_BC2,(0,0),[15]*16)),
                           (TEXTURE_BC3,pack_alpha(TEXTURE_BC3,(0,0),[7]*16))):
            for endpoints,expected in (((0x1f,0xf800),0xff5500aa),
                                       ((0x1f,0x1f),0xffff0000)):
                mem.write(TEXTURE_ADDRESS,alpha+block(*endpoints,[3]*16))
                self.assertTrue(gpu.set_texture_format(TEXTURE_OFFSET,1,1,16,fmt))
                self.assertTrue(gpu.draw_textured_quad(0,0,1,1))
                self.assertEqual(gpu.pixel(0,0),expected)

    def test_pitched_odd_blocks_and_live_alpha(self):
        rng=random.Random(9218)
        mem=make_memory(); gpu=GpuDevice(mem)
        for fmt,(w,h,pitch) in itertools.product((TEXTURE_BC2,TEXTURE_BC3),
                                                 ((1,1,16),(5,7,48),(9,2,64),(3,13,32))):
            raw=texture(rng,w,h,pitch,fmt)
            mem.write(TEXTURE_ADDRESS,raw)
            self.assertTrue(gpu.set_texture_format(TEXTURE_OFFSET,w,h,pitch,fmt))
            for revision in range(2):
                if revision:
                    raw=b"\xff"*8+raw[8:]
                    mem.write(TEXTURE_ADDRESS,raw)
                expected=decode(raw,w,h,pitch,fmt)
                gpu.clear(0x44332211)
                self.assertTrue(gpu.draw_textured_quad(0,0,w,h))
                pixels=[expected[i:i+4] for i in range(0,len(expected),4)]
                self.assertEqual([gpu.pixel(x,y) for y in range(h) for x in range(w)],
                                 [int.from_bytes(p,"little") if p[3] else 0x44332211 for p in pixels])
                self.assertEqual(mem.read(TEXTURE_ADDRESS,len(raw)),raw)

    def test_mips_filtered_and_swizzled_raster_against_expanded_rgba(self):
        rng=random.Random(9219)
        for fmt in (TEXTURE_BC2,TEXTURE_BC3):
            actual_mem,ref_mem=make_memory(),make_memory()
            actual,ref=GpuDevice(actual_mem),GpuDevice(ref_mem)
            encoded,expanded=bytearray(),bytearray()
            for w,h in ((7,9),(3,4),(1,2),(1,1)):
                pitch=(w+3)//4*16
                raw=texture(rng,w,h,pitch,fmt)
                encoded+=raw; expanded+=decode(raw,w,h,pitch,fmt)
            actual_mem.write(TEXTURE_ADDRESS,encoded); ref_mem.write(TEXTURE_ADDRESS,expanded)
            self.assertTrue(actual.set_texture_format_mips(TEXTURE_OFFSET,7,9,4,fmt))
            self.assertTrue(ref.set_texture_mips(TEXTURE_OFFSET,7,9,4))
            self.assertEqual(actual.texture_levels,((TEXTURE_OFFSET,7,9,32),
                (TEXTURE_OFFSET+96,3,4,16),(TEXTURE_OFFSET+112,1,2,16),(TEXTURE_OFFSET+128,1,1,16)))
            for mem in (actual_mem,ref_mem):
                put_vertices(mem,VERTEX_OFFSET,[(0,0,4,-512,0xffffff80,256),
                                                 (11,0,4,2304,128,384),(0,11,4,0,2816,256)])
                put_indices(mem,INDEX_OFFSET,[0,1,2])
            for lod,filt,wrap,swizzle in itertools.product((0,127,256,511,768),(0,1),
                  ((0,0),(1,2),(2,1),(3,3)),((0,1,2,3),(2,0,3,5),(5,4,1,3))):
                for gpu in (actual,ref):
                    gpu.clear(0x44332211); gpu.clear_depth(DEPTH_MAX)
                    self.assertTrue(gpu.set_texture_lod(lod)); self.assertTrue(gpu.set_filter(filt))
                    self.assertTrue(gpu.set_wrap_axes(*wrap)); self.assertTrue(gpu.set_texture_swizzle(*swizzle))
                    self.assertTrue(gpu.set_border_color(0x557799bb))
                    self.assertTrue(gpu.draw_textured_quad(12,0,9,11))
                    self.assertTrue(gpu.draw_textured_triangles(VERTEX_OFFSET,INDEX_OFFSET,3))
                self.assertEqual(actual.present(),ref.present(),(fmt,lod,filt,wrap,swizzle))
                self.assertEqual(actual.depth,ref.depth)
            self.assertEqual(actual_mem.read(TEXTURE_ADDRESS,len(encoded)),encoded)

    def test_alpha_comparison_and_blending_after_decode(self):
        rng=random.Random(9220)
        for fmt in (TEXTURE_BC2,TEXTURE_BC3):
            actual_mem,ref_mem=make_memory(),make_memory()
            actual,ref=GpuDevice(actual_mem),GpuDevice(ref_mem)
            raw=random_block(rng,fmt,(0,255,0,65535))
            actual_mem.write(TEXTURE_ADDRESS,raw)
            ref_mem.write(TEXTURE_ADDRESS,decode(raw,4,4,16,fmt))
            self.assertTrue(actual.set_texture_format(TEXTURE_OFFSET,4,4,16,fmt))
            self.assertTrue(ref.set_texture(TEXTURE_OFFSET,4,4))
            for blend,comparison,threshold in itertools.product(range(4),range(8),(0,128,255)):
                for gpu in (actual,ref):
                    gpu.clear(0x44332211)
                    self.assertTrue(gpu.set_blend(blend))
                    self.assertTrue(gpu.set_alpha_state(comparison,threshold))
                    self.assertTrue(gpu.draw_textured_quad(0,0,4,4))
                self.assertEqual(actual.present(),ref.present(),(fmt,blend,comparison,threshold))
            self.assertTrue(actual.set_depth_texture_compare(1,7,0,0))
            before=actual.present()
            self.assertFalse(actual.draw_textured_quad(0,0,4,4))
            self.assertEqual(actual.present(),before)

    def test_complete_block_and_mip_extent_required(self):
        for fmt in (TEXTURE_BC2,TEXTURE_BC3):
            mem=Memory(); mem.map(VRAM_BASE,FRAMEBUFFER_BYTES,"rw")
            raw=b"\xff"*8+block(0xf800,0,[0]*16)
            mem.map(VRAM_BASE+VRAM_SIZE-32,32,"r",raw+raw)
            gpu=GpuDevice(mem)
            self.assertTrue(gpu.set_texture_format_mips(VRAM_SIZE-32,2,2,2,fmt))
            self.assertTrue(gpu.set_texture_lod(128))
            state=(gpu.texture_levels,gpu.texture,gpu.texture_format,gpu.texture_lod_fraction)
            for args in ((VRAM_SIZE-16,5,1,32,fmt),(VRAM_SIZE-16,1,5,16,fmt),
                         (VRAM_SIZE-24,1,1,16,fmt),(VRAM_SIZE-16,1,1,8,fmt),
                         (VRAM_SIZE-16,1,1,24,fmt),(VRAM_SIZE-48,1,1,16,fmt)):
                self.assertFalse(gpu.set_texture_format(*args))
            self.assertFalse(gpu.set_texture_format_mips(VRAM_SIZE-16,2,2,2,fmt))
            self.assertEqual((gpu.texture_levels,gpu.texture,gpu.texture_format,gpu.texture_lod_fraction),state)
            short=Memory(); short.map(VRAM_BASE,FRAMEBUFFER_BYTES,"rw")
            short.map(VRAM_BASE+VRAM_SIZE-16,15,"r",raw[:15])
            other=GpuDevice(short); other.set_texture_swizzle(5,5,5,5)
            self.assertFalse(other.set_texture_format(VRAM_SIZE-16,1,1,16,fmt))

    def test_feedback_for_fractional_level(self):
        for fmt in (TEXTURE_BC2,TEXTURE_BC3):
            mem=Memory(); mem.map(VRAM_BASE,VRAM_SIZE,"rw")
            gpu=GpuDevice(mem)
            self.assertTrue(gpu.set_render_target(FRAMEBUFFER_BYTES))
            off=FRAMEBUFFER_BYTES-16
            mem.write(VRAM_BASE+off,b"\xff"*8+block(0xf800,0,[0]*16))
            self.assertTrue(gpu.set_texture_format_mips(off,4,4,2,fmt))
            self.assertTrue(gpu.set_texture_lod(1))
            previous=gpu.present()
            self.assertFalse(gpu.draw_textured_quad(0,0,4,4))
            self.assertEqual(gpu.present(),previous)
            self.assertTrue(gpu.set_texture_level(0))
            self.assertTrue(gpu.draw_textured_quad(0,0,4,4))

    def test_guest_draws_both_alpha_encodings(self):
        background=0x44332211
        for fmt in (TEXTURE_BC2,TEXTURE_BC3):
            commands=[CMD_CLEAR,background,CMD_SET_TEXTURE_FORMAT_MIPS,TEXTURE_OFFSET,4,4,2,fmt,
                      CMD_DRAW_TEXTURED_QUAD,0,0,4,4,CMD_SET_TEXTURE_LOD,256,
                      CMD_DRAW_TEXTURED_QUAD,4,0,2,2,CMD_SET_TEXTURE_SWIZZLE,0,1,2,5,
                      CMD_DRAW_TEXTURED_QUAD,6,0,2,2,CMD_FENCE,129,CMD_END]
            selectors=[0,1,2,3]*4
            main=(pack_alpha(fmt,(0,255),selectors)+block(0x1f,0xf800,[3]*16))
            mip=(pack_alpha(fmt,(0,255),[0]*16)+block(0x1f,0xf800,[3]*16))
            cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,gpu=True)
            cpu.memory.write(TEXTURE_ADDRESS,main+mip)
            cpu.run(max_steps=100)
            self.assertEqual(cpu.regs["rax"],1); self.assertEqual(cpu.gpu.fence,129)
            expected_alpha=(0,17,34,51) if fmt==TEXTURE_BC2 else (0,255,51,102)
            self.assertEqual([cpu.gpu.pixel(x,0) for x in range(8)],
                [background if a==0 else (a<<24)|0x5500aa for a in expected_alpha]+
                 [background,background,0xff5500aa,0xff5500aa])
            self.assertEqual(cpu.memory.read(TEXTURE_ADDRESS,len(main+mip)),main+mip)


if __name__=="__main__":
    unittest.main()
