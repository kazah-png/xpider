"""Packed unsigned floats, independently projected onto the byte sampler."""
from fractions import Fraction
import itertools
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import (TEXTURE_OFFSET, TEXTURE_ADDRESS, VERTEX_OFFSET, INDEX_OFFSET,
                            make_gpu_pe, make_memory, put_vertices, put_indices)
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (GpuDevice, VRAM_BASE, VRAM_SIZE, FRAMEBUFFER_BYTES, DEPTH_MAX,
                            CMD_CLEAR, CMD_SET_TEXTURE_FORMAT_MIPS, CMD_SET_TEXTURE_LOD,
                            CMD_SET_TEXTURE_SWIZZLE, CMD_DRAW_TEXTURED_QUAD, CMD_FENCE, CMD_END)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

FORMATS = (37, 38)


def nearest(value):
    return min(255, int(value*255 + Fraction(1, 2)))


def independent(raw, fraction_width):
    e, m = divmod(raw, 2**fraction_width)
    if e == 31:
        return 0 if m else 255
    fraction = Fraction(m, 2**fraction_width)
    if not e:
        return nearest(fraction * Fraction(2)**-14)
    return nearest((1+fraction) * Fraction(2)**(e-15))


def project(word, fmt):
    if fmt == 37:
        g, r = divmod(word, 2048)
        b, g = divmod(g, 2048)
        return bytes((independent(r, 6), independent(g, 6), independent(b, 5), 255))
    e, rgb = divmod(word, 2**27)
    gb, r = divmod(rgb, 512)
    b, g = divmod(gb, 512)
    factor = Fraction(2)**(e-24)
    return bytes((nearest(r*factor), nearest(g*factor), nearest(b*factor), 255))


def packed(words):
    return b"".join(struct.pack("<I", word) for word in words)


def texture(rng, fmt, width, height, pitch):
    raw, rgba = bytearray(), bytearray()
    for y in range(height):
        for x in range(width):
            word = (rng.getrandbits(32) if fmt == 37 else
                    rng.randrange(14, 19)*2**27 | rng.getrandbits(27))
            raw += packed((word,))
            rgba += project(word, fmt)
        if y != height-1:
            raw += b"!" * (pitch-width*4)
    return bytes(raw), bytes(rgba)


class PackedFloatTests(unittest.TestCase):
    def test_all_independent_components_and_shared_exponent_values(self):
        mem = Memory(); mem.map(VRAM_BASE, VRAM_SIZE, "rw"); gpu = GpuDevice(mem)
        # Permutations cover all 2048 red/green and 1024 blue encodings.
        independent_words = [i | ((2047-i)<<11) | (((i*313)%1024)<<22)
                             for i in range(2048)]
        # For each of 32 exponents, exhaust all 512 integer significands
        # independently in each of the three positions.
        shared_words = [r | ((511-r)<<9) | (((r*313)%512)<<18) | (e<<27)
                        for e in range(32) for r in range(512)]
        rng = random.Random(95210)
        for fmt, words in zip(FORMATS, (independent_words, shared_words)):
            words += [rng.getrandbits(32) for _ in range(8192)]
            raw = packed(words)
            mem.write(TEXTURE_ADDRESS, raw)
            self.assertTrue(gpu.set_texture_format(TEXTURE_OFFSET,256,len(words)//256,1024,fmt))
            actual = b"".join(gpu._texel(TEXTURE_OFFSET,1024,x,y).to_bytes(4,"little")
                              for y in range(len(words)//256) for x in range(256))
            self.assertEqual(actual, b"".join(project(word,fmt) for word in words))
            self.assertEqual(mem.read(TEXTURE_ADDRESS,len(raw)),raw)

    def test_live_padded_rows_alignment_and_full_span(self):
        rng = random.Random(95211)
        for fmt in FORMATS:
            mem = Memory(); mem.map(VRAM_BASE, VRAM_SIZE, "rw"); gpu = GpuDevice(mem)
            raw, expected = texture(rng,fmt,3,7,20)
            mem.write(TEXTURE_ADDRESS+4,raw)
            self.assertTrue(gpu.set_texture_format(TEXTURE_OFFSET+4,3,7,20,fmt))
            def decode():
                return b"".join(gpu._texel(TEXTURE_OFFSET+4,20,x,y).to_bytes(4,"little")
                                for y in range(7) for x in range(3))
            self.assertEqual(decode(),expected)
            mem.write(TEXTURE_ADDRESS+4,packed((0xffffffff,)))
            self.assertEqual(decode(),project(0xffffffff,fmt)+expected[4:])
            state=(gpu.texture,gpu.texture_layers,gpu.texture_format)
            for args in ((TEXTURE_OFFSET+2,3,7,20,fmt),(TEXTURE_OFFSET,3,7,13,fmt),
                         (VRAM_SIZE-4,2,1,8,fmt),(VRAM_SIZE-4,1,1,4,39)):
                self.assertFalse(gpu.set_texture_format(*args))
                self.assertEqual((gpu.texture,gpu.texture_layers,gpu.texture_format),state)
            short=Memory();short.map(VRAM_BASE,FRAMEBUFFER_BYTES,"rw")
            short.map(VRAM_BASE+VRAM_SIZE-4,3,"r",bytes(3))
            other=GpuDevice(short);other.set_texture_swizzle(5,5,5,5)
            self.assertFalse(other.set_texture_format(VRAM_SIZE-4,1,1,4,fmt))
            other=GpuDevice(mem);self.assertTrue(other.set_render_target(FRAMEBUFFER_BYTES))
            off=FRAMEBUFFER_BYTES-8
            mem.write(VRAM_BASE+off,bytes(12))
            self.assertTrue(other.set_texture_format_mips(off,2,1,2,fmt))
            self.assertTrue(other.set_texture_lod(1))
            old=other.present()
            self.assertFalse(other.draw_textured_quad(0,0,2,1))
            self.assertEqual(other.present(),old)
            self.assertTrue(other.set_texture_level(0))
            self.assertTrue(other.draw_textured_quad(0,0,2,1))

    def test_array_mips_and_both_raster_paths_match_byte_projection(self):
        rng = random.Random(95212)
        for fmt in FORMATS:
            raw, expanded = bytearray(), bytearray()
            for layer in range(2):
                for w,h in ((7,9),(3,4),(1,2),(1,1)):
                    a,b=texture(rng,fmt,w,h,w*4);raw+=a;expanded+=b
            mem,reference=make_memory(),make_memory()
            gpu,ref=GpuDevice(mem),GpuDevice(reference)
            mem.write(TEXTURE_ADDRESS,raw);reference.write(TEXTURE_ADDRESS,expanded)
            self.assertTrue(gpu.set_texture_array(TEXTURE_OFFSET,7,9,4,fmt,2))
            self.assertTrue(ref.set_texture_array(TEXTURE_OFFSET,7,9,4,0,2))
            self.assertEqual(gpu.texture_levels,ref.texture_levels)
            for memory in (mem,reference):
                put_vertices(memory,VERTEX_OFFSET,[(0,0,8,-256,0xffffff80,256),
                             (10,0,8,2048,128,384),(0,10,8,0,2560,256)])
                put_indices(memory,INDEX_OFFSET,[0,1,2])
            for layer,lod,filt,wrap in itertools.product((0,1),(0,127,384,768),
                                                        (0,1),((0,0),(1,2),(3,3))):
                for device in (gpu,ref):
                    device.clear(0x44332211);device.clear_depth(DEPTH_MAX)
                    self.assertTrue(device.set_texture_layer(layer))
                    self.assertTrue(device.set_texture_lod(lod))
                    self.assertTrue(device.set_filter(filt))
                    self.assertTrue(device.set_wrap_axes(*wrap))
                    self.assertTrue(device.set_border_color(0x90654321))
                    self.assertTrue(device.set_texture_swizzle(*(range(4) if layer==0 else (3,1,0,2))))
                    self.assertTrue(device.set_alpha_state(6,55))
                    self.assertTrue(device.draw_textured_quad(12,0,9,11))
                    self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET,INDEX_OFFSET,3))
                self.assertEqual(gpu.present(),ref.present(),(fmt,layer,lod,filt,wrap))
                self.assertEqual(gpu.depth,ref.depth)
            self.assertEqual(mem.read(TEXTURE_ADDRESS,len(raw)),raw)

    def test_sample_planes_match_preprojected_bytes(self):
        from tests.test_gpu_multisample_texture import (TEX, VERT, DS, SIZE, SOURCE,
                                                       memory, vertex_bytes)
        rng=random.Random(95213)
        for fmt in FORMATS:
            raw,expanded=texture(rng,fmt,4,4,16)
            vertices=((0,0,23,-128,-256,128),(9,0,177,1280,64,512),(0,9,91,128,1152,256))
            for samples in (2,4,8):
                out=[]
                for encoding,data in ((fmt,raw),(0,expanded)):
                    mem=memory();gpu=GpuDevice(mem)
                    mem.write(VRAM_BASE+TEX,data)
                    mem.write(VRAM_BASE+VERT,vertex_bytes(vertices))
                    self.assertTrue(gpu.set_texture_format_mips(TEX,4,4,1,encoding))
                    self.assertTrue(gpu.set_filter(1));self.assertTrue(gpu.set_wrap_axes(1,2))
                    self.assertTrue(gpu.set_texture_swizzle(1,0,3,5))
                    self.assertTrue(gpu.clear_multisample_depth_stencil(DS,samples,DEPTH_MAX,0))
                    self.assertTrue(gpu.draw_multisample_textured_triangle(SOURCE,DS,samples,VERT,0))
                    out.append((mem.read(VRAM_BASE+SOURCE,samples*SIZE),mem.read(VRAM_BASE+DS,samples*SIZE*2)))
                    self.assertNotEqual(out[-1][0],bytes(samples*SIZE))
                    self.assertEqual(mem.read(VRAM_BASE+TEX,len(data)),data)
                self.assertEqual(*out,(fmt,samples))

    def test_authored_guest_formats_all_engines(self):
        for fmt,first,second in ((37,0x380|(0x3c0<<11)|(0x1a0<<22),0xffffffff),
                                 (38,0x100|(0x80<<9)|(0x40<<18)|(15<<27),0x800000ff)):
            commands=[CMD_CLEAR,0x44332211,CMD_SET_TEXTURE_FORMAT_MIPS,TEXTURE_OFFSET,1,2,2,fmt,
                      CMD_DRAW_TEXTURED_QUAD,0,0,1,2,CMD_SET_TEXTURE_LOD,256,
                      CMD_SET_TEXTURE_SWIZZLE,1,0,3,5,CMD_DRAW_TEXTURED_QUAD,2,0,1,1,
                      CMD_FENCE,143,CMD_END]
            image=parse_pe(make_gpu_pe(commands))
            for backend in backends():
                cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
                try:
                    raw=packed((first,first,second))
                    cpu.memory.write(TEXTURE_ADDRESS,raw);cpu.run(max_steps=100)
                    self.assertEqual(cpu.regs["rax"],1);self.assertEqual(cpu.gpu.fence,143)
                    self.assertEqual(cpu.gpu.pixel(0,0),int.from_bytes(project(first,fmt),"little"))
                    r,g,b,a=project(second,fmt)
                    self.assertEqual(cpu.gpu.pixel(2,0),int.from_bytes(bytes((g,r,a,255)),"little"))
                    self.assertEqual(cpu.memory.read(TEXTURE_ADDRESS,12),raw)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
