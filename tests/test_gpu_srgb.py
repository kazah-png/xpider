"""Nonlinear texture views: independently expanded linear byte rasters."""
import itertools
import random
import unittest
from decimal import Decimal, ROUND_HALF_UP, localcontext

from pe_loader import parse_pe
from tests import test_gpu_bc1, test_gpu_bc_alpha
from tests.test_gpu import (TEXTURE_OFFSET, TEXTURE_ADDRESS, VERTEX_OFFSET, INDEX_OFFSET,
                            make_gpu_pe, make_memory, put_vertices, put_indices)
from xpider_emu import codegen
from xpider_emu.gpu import (
    GpuDevice, VRAM_BASE, VRAM_SIZE, FRAMEBUFFER_BYTES, DEPTH_MAX,
    TEXTURE_RGBA8_SRGB, TEXTURE_BGRA8_SRGB, TEXTURE_BC1_SRGB,
    TEXTURE_BC2_SRGB, TEXTURE_BC3_SRGB, CMD_CLEAR, CMD_SET_TEXTURE_FORMAT,
    CMD_DRAW_TEXTURED_QUAD, CMD_SET_FILTER, CMD_FENCE, CMD_END,
)
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu

FORMATS = (TEXTURE_RGBA8_SRGB, TEXTURE_BGRA8_SRGB, TEXTURE_BC1_SRGB,
           TEXTURE_BC2_SRGB, TEXTURE_BC3_SRGB)
LAYOUTS = ((1, 4), (1, 4), (4, 8), (4, 16), (4, 16))


def linear_reference():
    # Direct high-precision decimal evaluation of the published curve,
    # independent of the runtime's integer comparisons and lookup table.
    with localcontext() as ctx:
        ctx.prec = 70
        values = []
        for byte in range(256):
            c = Decimal(byte) / 255
            if c <= Decimal("0.04045"):
                value = c / Decimal("12.92")
            else:
                value = ((c + Decimal("0.055")) / Decimal("1.055")) ** Decimal("2.4")
            values.append(int((value * 255).to_integral_value(rounding=ROUND_HALF_UP)))
        return tuple(values)


LINEAR = linear_reference()


def convert(raw):
    return bytes(c if i % 4 == 3 else LINEAR[c] for i, c in enumerate(raw))


def encode(rng, fmt, width, height, pitch):
    """Return stored bytes and an independently decompressed linear image."""
    if fmt in FORMATS[:2]:
        rgb = bytes(rng.randrange(256) for _ in range(width * height * 4))
        rows = []
        for y in range(height):
            row = rgb[y*width*4:(y+1)*width*4]
            if fmt == TEXTURE_BGRA8_SRGB:
                row = bytes(row[i+shift] for i in range(0, len(row), 4) for shift in (2,1,0,3))
            rows.append(row + (b"\xe7" * (pitch-width*4) if y<height-1 else b""))
        return b"".join(rows), convert(rgb)
    if fmt == TEXTURE_BC1_SRGB:
        raw = test_gpu_bc1.texture(rng, width, height, pitch)
        return raw, convert(test_gpu_bc1.decode(raw, width, height, pitch))
    base = 6 if fmt == TEXTURE_BC2_SRGB else 7
    raw = test_gpu_bc_alpha.texture(rng, width, height, pitch, base)
    return raw, convert(test_gpu_bc_alpha.decode(raw, width, height, pitch, base))


class SRGBTests(unittest.TestCase):
    def test_every_encoded_byte_both_channel_orders_and_alpha(self):
        mem = make_memory(); gpu = GpuDevice(mem)
        pixels = [(c, 255-c, (17*c)%256, c) for c in range(256)]
        self.assertEqual(LINEAR[0], 0); self.assertEqual(LINEAR[255], 255)
        self.assertEqual(LINEAR[128], 55)
        self.assertEqual(LINEAR[10:12], (1, 1))
        for fmt, order in zip(FORMATS[:2], ((0,1,2,3),(2,1,0,3))):
            data = bytes(p[i] for p in pixels for i in order)
            mem.write(TEXTURE_ADDRESS, data)
            self.assertTrue(gpu.set_texture_format(TEXTURE_OFFSET,256,1,1024,fmt))
            for selectors in ((0,1,2,3),(3,2,1,0),(5,4,0,3)):
                self.assertTrue(gpu.set_texture_swizzle(*selectors))
                for x,(r,g,b,a) in enumerate(pixels):
                    channels = (LINEAR[r],LINEAR[g],LINEAR[b],a,0,255)
                    self.assertEqual(gpu._texel(TEXTURE_OFFSET,1024,x,0),
                                     int.from_bytes(bytes(channels[i] for i in selectors),"little"))
            self.assertEqual(mem.read(TEXTURE_ADDRESS,len(data)),data)

    def test_pitched_odd_blocks_against_independent_palettes(self):
        rng = random.Random(10568)
        mem = make_memory(); gpu = GpuDevice(mem)
        for fmt,size in zip(FORMATS[2:],(8,16,16)):
            for _ in range(128):
                raw,expected = encode(rng,fmt,7,9,3*size)
                mem.write(TEXTURE_ADDRESS,raw)
                self.assertTrue(gpu.set_texture_format(TEXTURE_OFFSET,7,9,3*size,fmt))
                actual = b"".join(gpu._texel(TEXTURE_OFFSET,3*size,x,y).to_bytes(4,"little")
                                  for y in range(9) for x in range(7))
                self.assertEqual(actual,expected)
                self.assertEqual(mem.read(TEXTURE_ADDRESS,len(raw)),raw)

    def test_mips_layers_filters_borders_and_both_raster_paths(self):
        rng = random.Random(10569)
        for fmt,(edge,size) in zip(FORMATS,LAYOUTS):
            mem,reference = make_memory(),make_memory()
            gpu,ref = GpuDevice(mem),GpuDevice(reference)
            encoded,expanded = bytearray(),bytearray()
            for layer in range(2):
                for w,h in ((7,9),(3,4),(1,2),(1,1)):
                    pitch = (w+edge-1)//edge*size
                    raw,decoded = encode(rng,fmt,w,h,pitch)
                    encoded += raw; expanded += decoded
            mem.write(TEXTURE_ADDRESS,encoded)
            reference.write(TEXTURE_ADDRESS,expanded)
            self.assertTrue(gpu.set_texture_array(TEXTURE_OFFSET,7,9,4,fmt,2))
            self.assertTrue(ref.set_texture_array(TEXTURE_OFFSET,7,9,4,0,2))
            for memory in (mem,reference):
                put_vertices(memory,VERTEX_OFFSET,[(0,0,8,-256,0xffffff80,256),
                             (10,0,8,2048,128,384),(0,10,8,0,2560,256)])
                put_indices(memory,INDEX_OFFSET,[0,1,2])
            for layer,lod,filt,wrap in itertools.product((0,1),(0,127,384,768),
                                                        (0,1),((0,0),(1,2),(3,3))):
                for device in (gpu,ref):
                    device.clear(0x44332211); device.clear_depth(DEPTH_MAX)
                    self.assertTrue(device.set_texture_layer(layer))
                    self.assertTrue(device.set_texture_lod(lod))
                    self.assertTrue(device.set_filter(filt))
                    self.assertTrue(device.set_wrap_axes(*wrap))
                    self.assertTrue(device.set_border_color(0x90654321))
                    self.assertTrue(device.set_texture_swizzle(*(range(4) if layer==0 else (3,1,0,2))))
                    self.assertTrue(device.set_alpha_state(6,55))
                    self.assertTrue(device.set_blend(layer+1))
                    self.assertTrue(device.draw_textured_quad(12,0,9,11))
                    self.assertTrue(device.draw_textured_triangles(VERTEX_OFFSET,INDEX_OFFSET,3))
                self.assertEqual(gpu.present(),ref.present(),(fmt,layer,lod,filt,wrap))
                self.assertEqual(gpu.depth,ref.depth)
            self.assertEqual(mem.read(TEXTURE_ADDRESS,len(encoded)),encoded)

    def test_decode_before_filter_and_swizzle_alpha_and_border(self):
        mem=make_memory(); gpu=GpuDevice(mem)
        mem.write(TEXTURE_ADDRESS,bytes((0,0,0,128,255,255,255,128)))
        self.assertTrue(gpu.set_texture_format(TEXTURE_OFFSET,2,1,8,TEXTURE_RGBA8_SRGB))
        self.assertTrue(gpu.set_filter(1))
        self.assertTrue(gpu.draw_textured_quad(0,0,1,1))
        # Averaging encoded endpoints and converting afterwards gives 55,
        # not the linear halfway byte 127 (existing bilinear floor). Alpha remains 128.
        self.assertEqual(gpu.pixel(0,0),0x807f7f7f)
        self.assertTrue(gpu.set_border_color(0x807f4020))
        self.assertTrue(gpu.set_texture_swizzle(3,0,1,2))
        self.assertEqual(gpu._texel(TEXTURE_OFFSET,8,None,0),0x7f402080)
        self.assertEqual(gpu._texel(TEXTURE_OFFSET,8,0,0),0x00000080)
        # Dirty source is visible on the next tap, no decoded cache.
        mem.write(TEXTURE_ADDRESS,bytes((128,128,128,128)))
        self.assertEqual(gpu._texel(TEXTURE_OFFSET,8,0,0),0x37373780)

    def test_complete_encoded_span_and_rejected_rebind(self):
        for fmt,(edge,size) in zip(FORMATS,LAYOUTS):
            offset=VRAM_SIZE-size
            for available in (size-1,size):
                mem=Memory(); mem.map(VRAM_BASE,FRAMEBUFFER_BYTES,"rw")
                mem.map(VRAM_BASE+offset,available,"r",b"\xff"*available)
                gpu=GpuDevice(mem)
                self.assertTrue(gpu.set_texture_swizzle(5,5,5,5))
                self.assertEqual(gpu.set_texture_format(offset,1,1,size,fmt),available==size)
                if available==size:
                    before=(gpu.texture,gpu.texture_format,gpu.texture_layers)
                    self.assertFalse(gpu.set_texture_format(offset,1,1,size,15))
                    self.assertFalse(gpu.set_texture_format(offset+1,1,1,size,fmt))
                    self.assertFalse(gpu.set_texture_array(offset,1,1,1,fmt,2))
                    self.assertEqual((gpu.texture,gpu.texture_format,gpu.texture_layers),before)
                    self.assertTrue(gpu.draw_textured_quad(0,0,1,1))
                    self.assertEqual(gpu.pixel(0,0),0xffffffff)

    def test_feedback_for_fractional_level_uses_encoded_spans(self):
        for fmt,(edge,size) in zip(FORMATS,LAYOUTS):
            mem=Memory(); mem.map(VRAM_BASE,VRAM_SIZE,"rw")
            gpu=GpuDevice(mem)
            self.assertTrue(gpu.set_render_target(FRAMEBUFFER_BYTES))
            # One encoded block/texel at the smaller mip; level zero ends
            # exactly at the target, so selecting its neighbour must fail.
            width=4 if edge==4 else 2
            off=FRAMEBUFFER_BYTES-(1 if edge==4 else 2)*size
            self.assertTrue(gpu.set_texture_format_mips(off,width,1,2,fmt))
            self.assertTrue(gpu.set_texture_lod(1))
            old=gpu.present()
            self.assertFalse(gpu.draw_textured_quad(0,0,4,4))
            self.assertEqual(gpu.present(),old)
            self.assertTrue(gpu.set_texture_level(0))
            self.assertTrue(gpu.draw_textured_quad(0,0,4,4))

    def test_guest_sample_and_fence_all_backend_selections(self):
        rng=random.Random(10992)
        for fmt,(_,size) in zip(FORMATS,LAYOUTS):
            data,expected=encode(rng,fmt,1,1,size)
            commands=[CMD_CLEAR,0x44332211,CMD_SET_TEXTURE_FORMAT,TEXTURE_OFFSET,1,1,size,fmt,
                      CMD_SET_FILTER,1,CMD_DRAW_TEXTURED_QUAD,0,0,1,1,CMD_FENCE,141,CMD_END]
            image=parse_pe(make_gpu_pe(commands))
            for backend in ("interpreter","jit","native","block"):
                if backend=="native" and load_library() is None: continue
                if backend=="block" and not codegen.available(): continue
                cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
                try:
                    cpu.memory.write(TEXTURE_ADDRESS,data)
                    cpu.run(max_steps=100)
                    self.assertEqual(cpu.regs["rax"],1)
                    self.assertEqual(cpu.gpu.fence,141)
                    self.assertEqual(cpu.gpu.pixel(0,0),
                                     int.from_bytes(expected,"little") if expected[3] else 0x44332211)
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()


if __name__=="__main__":
    unittest.main()
