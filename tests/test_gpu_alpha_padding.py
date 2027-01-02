"""Alpha-only and padded opaque views share the byte-domain sampler."""
import itertools
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import (TEXTURE_OFFSET, TEXTURE_ADDRESS, VERTEX_OFFSET, INDEX_OFFSET,
                            make_gpu_pe, make_memory, put_vertices, put_indices)
from tests.test_gpu_srgb import LINEAR
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (GpuDevice, VRAM_BASE, VRAM_SIZE, FRAMEBUFFER_BYTES, DEPTH_MAX,
                            CMD_CLEAR, CMD_SET_TEXTURE_FORMAT_MIPS, CMD_SET_TEXTURE_LOD,
                            CMD_SET_TEXTURE_SWIZZLE, CMD_DRAW_TEXTURED_QUAD, CMD_FENCE, CMD_END)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

FORMATS = (39, 40, 41)


def width_of(fmt):
    return 1 if fmt == 39 else 4


def project(fmt, raw):
    if fmt == 39:
        return bytes((0, 0, 0, raw[0]))
    b, g, r, _ = raw
    rgb = (r, g, b) if fmt == 40 else (LINEAR[r], LINEAR[g], LINEAR[b])
    return bytes((*rgb, 255))


def texture(rng, fmt, width, height, pitch):
    encoded, decoded = bytearray(), bytearray()
    bpp = width_of(fmt)
    for y in range(height):
        for _ in range(width):
            raw = bytes(rng.randrange(256) for _ in range(bpp))
            encoded += raw
            decoded += project(fmt, raw)
        if y != height - 1:
            encoded += b"!" * (pitch - width*bpp)
    return bytes(encoded), bytes(decoded)


class AlphaPaddingTests(unittest.TestCase):
    def test_all_alpha_codes_and_every_padding_byte(self):
        mem = Memory(); mem.map(VRAM_BASE, VRAM_SIZE, "rw"); gpu = GpuDevice(mem)
        for fmt in FORMATS:
            if fmt == 39:
                words = [bytes((i,)) for i in range(256)]
            else:
                # Cover all RGB bytes independently and all padding bytes
                # at each fixed permutation of colours.
                words = [bytes((i,255-i,(17*i)%256,x))
                         for i in range(256) for x in range(256)]
            raw = b"".join(words)
            mem.write(TEXTURE_ADDRESS,raw)
            bpp = width_of(fmt)
            rows = len(words)//256
            self.assertTrue(gpu.set_texture_format(TEXTURE_OFFSET,256,rows,256*bpp,fmt))
            for selectors in ((0,1,2,3),(3,2,1,0)):
                self.assertTrue(gpu.set_texture_swizzle(*selectors))
                expected = b"".join(bytes(project(fmt,w)[i] for i in selectors) for w in words)
                actual = b"".join(gpu._texel(TEXTURE_OFFSET,256*bpp,x,y).to_bytes(4,"little")
                                  for y in range(rows) for x in range(256))
                self.assertEqual(actual,expected)
            self.assertEqual(mem.read(TEXTURE_ADDRESS,len(raw)),raw)

    def test_live_pitched_span_and_feedback_include_padding(self):
        rng = random.Random(7874)
        for fmt in FORMATS:
            mem = Memory(); mem.map(VRAM_BASE,VRAM_SIZE,"rw"); gpu = GpuDevice(mem)
            bpp = width_of(fmt)
            pitch = 5*bpp
            raw,expanded = texture(rng,fmt,3,7,pitch)
            offset = TEXTURE_OFFSET+bpp
            mem.write(VRAM_BASE+offset,raw)
            self.assertTrue(gpu.set_texture_format(offset,3,7,pitch,fmt))
            def decode():
                return b"".join(gpu._texel(offset,pitch,x,y).to_bytes(4,"little")
                                for y in range(7) for x in range(3))
            self.assertEqual(decode(),expanded)
            changed = bytes(range(1,bpp+1))
            mem.write(VRAM_BASE+offset,changed)
            self.assertEqual(decode(),project(fmt,changed)+expanded[4:])
            before = (gpu.texture_layers,gpu.texture,gpu.texture_format)
            for args in ((offset,3,7,3*bpp-1,fmt),(VRAM_SIZE-bpp,2,1,2*bpp,fmt),
                         (offset,3,7,pitch,42)):
                self.assertFalse(gpu.set_texture_format(*args))
                self.assertEqual((gpu.texture_layers,gpu.texture,gpu.texture_format),before)
            if bpp == 4:
                self.assertFalse(gpu.set_texture_format(offset+1,3,7,pitch,fmt))
                self.assertFalse(gpu.set_texture_format(offset,3,7,pitch+1,fmt))
                short=Memory();short.map(VRAM_BASE,FRAMEBUFFER_BYTES,"rw")
                short.map(VRAM_BASE+VRAM_SIZE-bpp,bpp-1,"r",bytes(bpp-1))
                other=GpuDevice(short);other.set_texture_swizzle(5,5,5,5)
                self.assertFalse(other.set_texture_format(VRAM_SIZE-bpp,1,1,bpp,fmt))
            # The last encoded texel overlaps the selected render target,
            # even if the swizzle never selects a stored channel.
            other=GpuDevice(mem);self.assertTrue(other.set_render_target(FRAMEBUFFER_BYTES))
            off=FRAMEBUFFER_BYTES-bpp*2
            mem.write(VRAM_BASE+off,bytes(bpp*3))
            self.assertTrue(other.set_texture_format_mips(off,2,1,2,fmt))
            self.assertTrue(other.set_texture_swizzle(5,5,5,5))
            self.assertTrue(other.set_texture_lod(256))
            saved=other.present()
            self.assertFalse(other.draw_textured_quad(0,0,2,1))
            self.assertEqual(other.present(),saved)
            self.assertTrue(other.set_texture_level(0))
            self.assertTrue(other.draw_textured_quad(0,0,2,1))

    def test_mips_arrays_alpha_and_swizzle_match_expanded_bytes(self):
        rng=random.Random(7875)
        for fmt in FORMATS:
            raw,expanded=bytearray(),bytearray()
            for layer in range(2):
                for w,h in ((7,9),(3,4),(1,2),(1,1)):
                    a,b=texture(rng,fmt,w,h,w*width_of(fmt));raw+=a;expanded+=b
            mem,reference=make_memory(),make_memory()
            gpu,ref=GpuDevice(mem),GpuDevice(reference)
            mem.write(TEXTURE_ADDRESS,raw);reference.write(TEXTURE_ADDRESS,expanded)
            self.assertTrue(gpu.set_texture_array(TEXTURE_OFFSET,7,9,4,fmt,2))
            self.assertTrue(ref.set_texture_array(TEXTURE_OFFSET,7,9,4,0,2))
            for m in (mem,reference):
                put_vertices(m,VERTEX_OFFSET,[(0,0,8,-256,0xffffff80,256),
                             (10,0,8,2048,128,384),(0,10,8,0,2560,256)])
                put_indices(m,INDEX_OFFSET,[0,1,2])
            for layer,lod,filt,wrap in itertools.product((0,1),(0,127,384,768),
                                                        (0,1),((0,0),(1,2),(3,3))):
                for d in (gpu,ref):
                    d.clear(0x44332211);d.clear_depth(DEPTH_MAX)
                    self.assertTrue(d.set_texture_layer(layer))
                    self.assertTrue(d.set_texture_lod(lod))
                    self.assertTrue(d.set_filter(filt))
                    self.assertTrue(d.set_wrap_axes(*wrap))
                    self.assertTrue(d.set_border_color(0x90654321))
                    self.assertTrue(d.set_texture_swizzle(*(range(4) if layer==0 else (3,1,0,2))))
                    self.assertTrue(d.set_alpha_state(6,55))
                    self.assertTrue(d.draw_textured_quad(12,0,9,11))
                    self.assertTrue(d.draw_textured_triangles(VERTEX_OFFSET,INDEX_OFFSET,3))
                self.assertEqual(gpu.present(),ref.present(),(fmt,layer,lod,filt,wrap))
                self.assertEqual(gpu.depth,ref.depth)
            self.assertEqual(mem.read(TEXTURE_ADDRESS,len(raw)),raw)

    def test_sample_planes_match_expanded_bytes(self):
        from tests.test_gpu_multisample_texture import (TEX, VERT, DS, SIZE, SOURCE,
                                                       memory, vertex_bytes)
        rng=random.Random(7876)
        for fmt in FORMATS:
            raw,expanded=texture(rng,fmt,4,4,4*width_of(fmt))
            vertices=((0,0,23,-128,-256,128),(9,0,177,1280,64,512),(0,9,91,128,1152,256))
            for samples in (2,4,8):
                out=[]
                for encoding,data in ((fmt,raw),(0,expanded)):
                    mem=memory();gpu=GpuDevice(mem)
                    mem.write(VRAM_BASE+TEX,data)
                    mem.write(VRAM_BASE+VERT,vertex_bytes(vertices))
                    self.assertTrue(gpu.set_texture_format_mips(TEX,4,4,1,encoding))
                    self.assertTrue(gpu.set_filter(1));self.assertTrue(gpu.set_wrap_axes(1,2))
                    self.assertTrue(gpu.set_texture_swizzle(3,0,1,5))
                    self.assertTrue(gpu.clear_multisample_depth_stencil(DS,samples,DEPTH_MAX,0))
                    self.assertTrue(gpu.draw_multisample_textured_triangle(SOURCE,DS,samples,VERT,0))
                    out.append((mem.read(VRAM_BASE+SOURCE,samples*SIZE),mem.read(VRAM_BASE+DS,samples*SIZE*2)))
                    self.assertNotEqual(out[-1][0],bytes(samples*SIZE))
                    self.assertEqual(mem.read(VRAM_BASE+TEX,len(data)),data)
                self.assertEqual(*out,(fmt,samples))

    def test_authored_guest_formats_all_engines(self):
        for fmt in FORMATS:
            first,second = ((b"\x41",b"\xaf") if fmt==39 else
                            (b"\x21\x89\xaf\0",b"\x80\x06\xfe\xff"))
            commands=[CMD_CLEAR,0x44332211,CMD_SET_TEXTURE_FORMAT_MIPS,TEXTURE_OFFSET,1,2,2,fmt,
                      CMD_DRAW_TEXTURED_QUAD,0,0,1,2,CMD_SET_TEXTURE_LOD,256,
                      CMD_SET_TEXTURE_SWIZZLE,1,0,3,5,CMD_DRAW_TEXTURED_QUAD,2,0,1,1,
                      CMD_FENCE,143,CMD_END]
            image=parse_pe(make_gpu_pe(commands))
            for backend in backends():
                cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
                try:
                    raw=first+first+second
                    cpu.memory.write(TEXTURE_ADDRESS,raw);cpu.run(max_steps=100)
                    self.assertEqual(cpu.regs["rax"],1);self.assertEqual(cpu.gpu.fence,143)
                    self.assertEqual(cpu.gpu.pixel(0,0),int.from_bytes(project(fmt,first),"little"))
                    r,g,b,a=project(fmt,second)
                    self.assertEqual(cpu.gpu.pixel(2,0),int.from_bytes(bytes((g,r,a,255)),"little"))
                    self.assertEqual(cpu.memory.read(TEXTURE_ADDRESS,len(raw)),raw)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
