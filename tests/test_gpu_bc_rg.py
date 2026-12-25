"""One- and two-component compressed UNORM views of synthetic VRAM."""

import itertools
import random
import unittest
from fractions import Fraction

from pe_loader import parse_pe
from tests.test_gpu import (TEXTURE_OFFSET, TEXTURE_ADDRESS, VERTEX_OFFSET, INDEX_OFFSET,
                            make_gpu_pe, make_memory, put_vertices, put_indices)
from xpider_emu.gpu import (GpuDevice, VRAM_BASE, VRAM_SIZE, FRAMEBUFFER_BYTES,
                            DEPTH_MAX, CMD_CLEAR, CMD_SET_TEXTURE_FORMAT_MIPS,
                            CMD_SET_TEXTURE_LOD, CMD_SET_TEXTURE_SWIZZLE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_FENCE, CMD_END)
from xpider_emu import codegen
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu

# Public synthetic command values, independent of the decoder table.
BC4, BC5 = 8, 9


def pack_channel(a, b, selectors):
    word = "".join(f"{n:03b}" for n in reversed(selectors))
    return bytes((a, b)) + bytes.fromhex(f"{int(word, 2):012x}")[::-1]


def channel(raw):
    a, b = raw[:2]
    n = 7 if a > b else 5
    palette = [a, b]
    palette += [int(Fraction(a*(n-i)+b*i, n)+Fraction(1,2))
                for i in range(1, n)]
    if n == 5:
        palette += [0, 255]
    bits = "".join(f"{v:08b}" for v in raw[2:][::-1])
    selectors = [int(bits[i:i+3], 2) for i in range(0, 48, 3)][::-1]
    return [palette[index] for index in selectors]


def block(rng, fmt, endpoints=None):
    if endpoints is None:
        endpoints = [rng.randrange(256) for _ in range(4)]
    raw = bytearray()
    for i in range(1 if fmt == BC4 else 2):
        selectors = list(range(8))*2
        rng.shuffle(selectors)
        raw += pack_channel(*endpoints[i*2:i*2+2], selectors)
    return bytes(raw)


def texture(rng, w, h, pitch, fmt):
    size = 8 if fmt == BC4 else 16
    cols, rows = (w+3)//4, (h+3)//4
    return b"".join(b"".join(block(rng, fmt) for _ in range(cols)) +
                    (b"\x91"*(pitch-cols*size) if y<rows-1 else b"")
                    for y in range(rows))


def expand(raw, w, h, pitch, fmt):
    size = 8 if fmt == BC4 else 16
    output = bytearray(w*h*4)
    for by, bx in itertools.product(range((h+3)//4), range((w+3)//4)):
        start = by*pitch+bx*size
        r = channel(raw[start:start+8])
        g = channel(raw[start+8:start+16]) if fmt == BC5 else [0]*16
        for i, (red, green) in enumerate(zip(r, g)):
            x, y = bx*4+i%4, by*4+i//4
            if x<w and y<h:
                at = (y*w+x)*4
                output[at:at+4] = bytes((red, green, 0, 255))
    return bytes(output)


class BCChannelTests(unittest.TestCase):
    def test_selectors_and_independent_endpoint_orders(self):
        rng = random.Random(9501)
        mem = make_memory(); gpu = GpuDevice(mem)
        edges = ((0,0),(255,255),(0,255),(255,0),(12,13),(13,12),(73,170),(170,73))
        endpoints = [a+b for a,b in itertools.product(edges, repeat=2)]
        endpoints += [tuple(rng.randrange(256) for _ in range(4)) for _ in range(448)]
        for fmt, size in ((BC4,8),(BC5,16)):
            for pair in endpoints:
                raw = block(rng, fmt, pair)
                mem.write(TEXTURE_ADDRESS, raw)
                self.assertTrue(gpu.set_texture_format(TEXTURE_OFFSET,4,4,size,fmt))
                expected = expand(raw,4,4,size,fmt)
                self.assertEqual(b"".join(gpu._texel(TEXTURE_OFFSET,size,x,y).to_bytes(4,"little")
                                          for y in range(4) for x in range(4)),expected)

    def test_pitched_odd_edges_live_channels_and_opaque_alpha(self):
        rng = random.Random(9502)
        mem = make_memory(); gpu = GpuDevice(mem)
        for fmt, size in ((BC4,8),(BC5,16)):
            for w,h,columns in ((1,1,1),(5,7,3),(9,2,4),(3,13,2)):
                pitch = columns*size
                raw = texture(rng,w,h,pitch,fmt)
                mem.write(TEXTURE_ADDRESS,raw)
                self.assertTrue(gpu.set_texture_format(TEXTURE_OFFSET,w,h,pitch,fmt))
                for revision in range(2):
                    if revision:
                        raw = b"\x00"*size + raw[size:]
                        mem.write(TEXTURE_ADDRESS,raw)
                    expected = expand(raw,w,h,pitch,fmt)
                    gpu.clear(0x44332211)
                    self.assertTrue(gpu.draw_textured_quad(0,0,w,h))
                    self.assertEqual([gpu.pixel(x,y) for y in range(h) for x in range(w)],
                                     [int.from_bytes(expected[i:i+4],"little")
                                      for i in range(0,len(expected),4)])
                    self.assertEqual(mem.read(TEXTURE_ADDRESS,len(raw)),raw)

    def test_filter_mips_swizzle_and_both_raster_paths(self):
        rng = random.Random(9503)
        for fmt,size in ((BC4,8),(BC5,16)):
            actual_mem, ref_mem = make_memory(), make_memory()
            actual, ref = GpuDevice(actual_mem), GpuDevice(ref_mem)
            encoded, expanded, expected_levels = bytearray(), bytearray(), []
            for w,h in ((7,9),(3,4),(1,2),(1,1)):
                pitch = (w+3)//4*size
                expected_levels.append((TEXTURE_OFFSET+len(encoded),w,h,pitch))
                raw = texture(rng,w,h,pitch,fmt)
                encoded += raw; expanded += expand(raw,w,h,pitch,fmt)
            actual_mem.write(TEXTURE_ADDRESS,encoded); ref_mem.write(TEXTURE_ADDRESS,expanded)
            self.assertTrue(actual.set_texture_format_mips(TEXTURE_OFFSET,7,9,4,fmt))
            self.assertTrue(ref.set_texture_mips(TEXTURE_OFFSET,7,9,4))
            self.assertEqual(actual.texture_levels,tuple(expected_levels))
            for mem in (actual_mem,ref_mem):
                put_vertices(mem,VERTEX_OFFSET,[(0,0,4,-512,0xffffff80,256),
                                                 (11,0,4,2304,128,384),(0,11,4,0,2816,256)])
                put_indices(mem,INDEX_OFFSET,[0,1,2])
            for lod,filt,wrap,swizzle in itertools.product(
                (0,127,256,511,768),(0,1),((0,0),(1,2),(2,1),(3,3)),
                ((0,1,2,3),(1,4,5,0),(3,2,0,1))
            ):
                for gpu in (actual,ref):
                    gpu.clear(0x44332211); gpu.clear_depth(DEPTH_MAX)
                    self.assertTrue(gpu.set_texture_lod(lod)); self.assertTrue(gpu.set_filter(filt))
                    self.assertTrue(gpu.set_wrap_axes(*wrap)); self.assertTrue(gpu.set_texture_swizzle(*swizzle))
                    self.assertTrue(gpu.set_border_color(0x6593ab1f))
                    self.assertTrue(gpu.draw_textured_quad(12,0,9,11))
                    self.assertTrue(gpu.draw_textured_triangles(VERTEX_OFFSET,INDEX_OFFSET,3))
                self.assertEqual(actual.present(),ref.present(),(fmt,lod,filt,wrap,swizzle))
                self.assertEqual(actual.depth,ref.depth)
            self.assertEqual(actual_mem.read(TEXTURE_ADDRESS,len(encoded)),encoded)

    def test_alpha_swizzle_comparison_and_blending_after_decode(self):
        rng = random.Random(9504)
        for fmt,size in ((BC4,8),(BC5,16)):
            actual_mem, ref_mem = make_memory(), make_memory()
            actual, ref = GpuDevice(actual_mem), GpuDevice(ref_mem)
            raw = block(rng,fmt,(0,255,255,0))
            actual_mem.write(TEXTURE_ADDRESS,raw)
            ref_mem.write(TEXTURE_ADDRESS,expand(raw,4,4,size,fmt))
            self.assertTrue(actual.set_texture_format(TEXTURE_OFFSET,4,4,size,fmt))
            self.assertTrue(ref.set_texture(TEXTURE_OFFSET,4,4))
            for blend, comparison, threshold in itertools.product(range(4),range(8),(0,128,255)):
                for gpu in (actual,ref):
                    gpu.clear(0x44332211)
                    self.assertTrue(gpu.set_texture_swizzle(3,1,2,0))
                    self.assertTrue(gpu.set_blend(blend))
                    self.assertTrue(gpu.set_alpha_state(comparison,threshold))
                    self.assertTrue(gpu.draw_textured_quad(0,0,4,4))
                self.assertEqual(actual.present(),ref.present())
            self.assertTrue(actual.set_depth_texture_compare(1,7,0,0))
            before = actual.present()
            self.assertFalse(actual.draw_textured_quad(0,0,4,4))
            self.assertEqual(actual.present(),before)

    def test_exact_encoded_spans_and_invalid_rebinds(self):
        for fmt,size in ((BC4,8),(BC5,16)):
            raw = bytes([0x21,0x68])+bytes(size-2)
            mem = Memory(); mem.map(VRAM_BASE,FRAMEBUFFER_BYTES,"rw")
            mem.map(VRAM_BASE+VRAM_SIZE-size*2,size*2,"r",raw+raw)
            gpu = GpuDevice(mem)
            self.assertTrue(gpu.set_texture_format_mips(VRAM_SIZE-size*2,2,2,2,fmt))
            self.assertTrue(gpu.set_texture_lod(128))
            state = (gpu.texture_levels,gpu.texture,gpu.texture_format,gpu.texture_lod_fraction)
            for args in ((VRAM_SIZE-size,5,1,size*2,fmt),
                         (VRAM_SIZE-size,1,5,size,fmt),
                         (VRAM_SIZE-size+1,1,1,size,fmt),
                         (VRAM_SIZE-size,1,1,size-1,fmt),
                         (VRAM_SIZE-size,1,1,size+1,fmt),
                         (VRAM_SIZE-size,1,1,size,15),
                         (VRAM_SIZE-size*3,1,1,size,fmt)):
                self.assertFalse(gpu.set_texture_format(*args))
            self.assertFalse(gpu.set_texture_format_mips(VRAM_SIZE-size,2,2,2,fmt))
            self.assertEqual((gpu.texture_levels,gpu.texture,gpu.texture_format,
                              gpu.texture_lod_fraction),state)
            short = Memory(); short.map(VRAM_BASE,FRAMEBUFFER_BYTES,"rw")
            short.map(VRAM_BASE+VRAM_SIZE-size,size-1,"r",raw[:-1])
            other = GpuDevice(short)
            self.assertTrue(other.set_texture_swizzle(5,5,5,5))
            self.assertFalse(other.set_texture_format(VRAM_SIZE-size,1,1,size,fmt))

    def test_feedback_checks_both_selected_encoded_levels(self):
        for fmt,size in ((BC4,8),(BC5,16)):
            mem = Memory(); mem.map(VRAM_BASE,VRAM_SIZE,"rw")
            gpu = GpuDevice(mem)
            self.assertTrue(gpu.set_render_target(FRAMEBUFFER_BYTES))
            off = FRAMEBUFFER_BYTES-size
            mem.write(VRAM_BASE+off,bytes([0xff])*size)
            self.assertTrue(gpu.set_texture_format_mips(off,4,4,2,fmt))
            self.assertTrue(gpu.set_texture_lod(1))
            prior = gpu.present()
            self.assertFalse(gpu.draw_textured_quad(0,0,4,4))
            self.assertEqual(gpu.present(),prior)
            self.assertTrue(gpu.set_texture_level(0))
            self.assertTrue(gpu.draw_textured_quad(0,0,4,4))

    def test_guest_two_levels_and_missing_component_swizzle(self):
        for fmt,size in ((BC4,8),(BC5,16)):
            commands = [CMD_CLEAR,0x44332211,CMD_SET_TEXTURE_FORMAT_MIPS,TEXTURE_OFFSET,4,4,2,fmt,
                        CMD_DRAW_TEXTURED_QUAD,0,0,4,4,CMD_SET_TEXTURE_LOD,256,
                        CMD_SET_TEXTURE_SWIZZLE,1,0,3,5,
                        CMD_DRAW_TEXTURED_QUAD,4,0,2,2,CMD_FENCE,130,CMD_END]
            sel = [0,1,6,7]*4
            main = pack_channel(0,255,sel)
            mip = pack_channel(37,12,[0]*16)
            if fmt == BC5:
                main += pack_channel(255,0,list(reversed(sel)))
                mip += pack_channel(0,91,[1]*16)
            self.assertEqual(len(main+mip),size*2)
            image = parse_pe(make_gpu_pe(commands))
            for backend in ("interpreter","jit","native","block"):
                if backend == "native" and load_library() is None: continue
                if backend == "block" and not codegen.available(): continue
                cpu = create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
                try:
                    cpu.memory.write(TEXTURE_ADDRESS,main+mip)
                    cpu.run(max_steps=100)
                    self.assertEqual(cpu.regs["rax"],1); self.assertEqual(cpu.gpu.fence,130)
                    expected = expand(main,4,4,size,fmt)
                    self.assertEqual([cpu.gpu.pixel(x,0) for x in range(4)],
                                     [int.from_bytes(expected[i:i+4],"little") for i in range(0,16,4)])
                    self.assertEqual(cpu.gpu.pixel(4,0),0xffff2500 | (91 if fmt==BC5 else 0))
                    self.assertEqual(cpu.memory.read(TEXTURE_ADDRESS,len(main+mip)),main+mip)
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()



if __name__ == "__main__":
    unittest.main()
