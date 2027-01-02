"""Wide linear UNORM inputs projected into the synthetic byte sampler."""
import itertools
import random
import struct
import unittest
from fractions import Fraction

from pe_loader import parse_pe
from tests.test_gpu import (TEXTURE_OFFSET, TEXTURE_ADDRESS, VERTEX_OFFSET, INDEX_OFFSET,
                            make_gpu_pe, make_memory, put_vertices, put_indices)
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (GpuDevice, VRAM_BASE, VRAM_SIZE, FRAMEBUFFER_BYTES, DEPTH_MAX,
                            CMD_CLEAR, CMD_SET_TEXTURE_FORMAT, CMD_SET_TEXTURE_FORMAT_MIPS,
                            CMD_SET_TEXTURE_LOD, CMD_SET_TEXTURE_SWIZZLE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_FENCE, CMD_END)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

# Public synthetic format IDs, independent of decoder symbols.
R16, RG16, RGBA16, RGB10A2 = 15, 16, 17, 18
B565, B5551, B4444 = 19, 20, 21
FORMATS = ((R16,2,2,(65535,)), (RG16,4,2,(65535,65535)),
           (RGBA16,8,2,(65535,)*4), (RGB10A2,4,4,(1023,1023,1023,3)),
           (B565,2,2,(31,63,31)), (B5551,2,2,(31,31,31,1)), (B4444,2,2,(15,)*4))


def encode(fmt, values):
    if fmt == RGB10A2:
        r,g,b,a = values
        return struct.pack("<I", r+g*1024+b*1048576+a*1073741824)
    if fmt == B565:
        r,g,b = values
        return struct.pack("<H", b+32*g+2048*r)
    if fmt == B5551:
        r,g,b,a = values
        return struct.pack("<H", b+32*g+1024*r+32768*a)
    if fmt == B4444:
        r,g,b,a = values
        return struct.pack("<H", b+16*g+256*r+4096*a)
    return struct.pack("<"+"H"*len(values), *values)


def project(values, maxima):
    rgba = [0,0,0,255]
    for i, (value, maximum) in enumerate(zip(values,maxima)):
        rgba[i] = round(Fraction(value*255, maximum))
    return bytes(rgba)


def texture(rng, fmt, size, maxima, w, h, pitch):
    encoded = bytearray()
    rgba = bytearray()
    for y in range(h):
        for x in range(w):
            values = tuple(rng.randrange(limit+1) for limit in maxima)
            encoded += encode(fmt,values)
            rgba += project(values,maxima)
        if y != h-1:
            encoded += b"\xe7"*(pitch-w*size)
    return bytes(encoded),bytes(rgba)


class WideUnormTests(unittest.TestCase):
    def test_exhaustive_wide_channel_projection_and_packed_bitfields(self):
        mem = Memory(); mem.map(VRAM_BASE,VRAM_SIZE,"rw"); gpu = GpuDevice(mem)
        # Exhaust every 16-bit value through each present word lane;
        # distinct modulo permutations also distinguish byte/lane order.
        for fmt,size,_,maxima in FORMATS[:4]:
            if fmt == RGB10A2:
                values = [(i,1023-i,(i*313)%1024,a)
                          for i in range(1024) for a in range(4)]
            else:
                values = [tuple((i*mul+offset)%65536
                                for mul,offset in ((1,0),(65535,65535),(313,127),(32769,32768))[:len(maxima)])
                          for i in range(65536)]
            w,h = 256,len(values)//256
            raw = b"".join(encode(fmt,row) for row in values)
            expected = b"".join(project(row,maxima) for row in values)
            mem.write(TEXTURE_ADDRESS,raw)
            self.assertTrue(gpu.set_texture_format(TEXTURE_OFFSET,w,h,w*size,fmt))
            got = b"".join(gpu._texel(TEXTURE_OFFSET,w*size,x,y).to_bytes(4,"little")
                           for y in range(h) for x in range(w))
            self.assertEqual(got,expected,fmt)
            self.assertEqual(mem.read(TEXTURE_ADDRESS,len(raw)),raw)

    def test_every_packed_word_matches_independent_channel_enumeration(self):
        mem = Memory(); mem.map(VRAM_BASE, VRAM_SIZE, "rw"); gpu = GpuDevice(mem)
        # Combinations enumerate the storage fields from most to least
        # significant, independent of the production decoder bit masks.
        for fmt, _, _, maxima in FORMATS[4:]:
            if fmt == B565:
                rows = ((r,g,b) for r,g,b in itertools.product(range(32),range(64),range(32)))
            elif fmt == B5551:
                rows = ((r,g,b,a) for a,r,g,b in itertools.product(range(2),range(32),range(32),range(32)))
            else:
                rows = ((r,g,b,a) for a,r,g,b in itertools.product(range(16),repeat=4))
            raw = b"".join(struct.pack("<H", word) for word in range(65536))
            expected = b"".join(project(row,maxima) for row in rows)
            self.assertEqual(len(expected),65536*4)
            mem.write(TEXTURE_ADDRESS,raw)
            self.assertTrue(gpu.set_texture_format(TEXTURE_OFFSET,256,256,512,fmt))
            got = b"".join(gpu._texel(TEXTURE_OFFSET,512,x,y).to_bytes(4,"little")
                           for y in range(256) for x in range(256))
            self.assertEqual(got,expected,fmt)
            self.assertEqual(mem.read(TEXTURE_ADDRESS,len(raw)),raw)

    def test_pitched_odd_edges_live_bytes_and_default_components(self):
        rng = random.Random(8360)
        mem = make_memory(); gpu = GpuDevice(mem)
        for fmt,size,alignment,maxima in FORMATS:
            for w,h in ((1,1),(3,7),(9,2)):
                pitch=w*size+3*alignment
                raw,expected=texture(rng,fmt,size,maxima,w,h,pitch)
                mem.write(TEXTURE_ADDRESS+alignment,raw)
                off=TEXTURE_OFFSET+alignment
                self.assertTrue(gpu.set_texture_format(off,w,h,pitch,fmt))
                for revision in range(2):
                    if revision:
                        replacement=encode(fmt,maxima)
                        raw=replacement+raw[size:]
                        expected=project(maxima,maxima)+expected[4:]
                        mem.write(TEXTURE_ADDRESS+alignment,replacement)
                    self.assertEqual(b"".join(gpu._texel(off,pitch,x,y).to_bytes(4,"little")
                                              for y in range(h) for x in range(w)),expected)
                    self.assertEqual(mem.read(TEXTURE_ADDRESS+alignment,len(raw)),raw)

    def test_array_mips_filters_borders_and_both_raster_paths(self):
        rng=random.Random(8361)
        for fmt,size,_,maxima in FORMATS:
            mem,reference=make_memory(),make_memory()
            gpu,ref=GpuDevice(mem),GpuDevice(reference)
            encoded,expanded=bytearray(),bytearray()
            for layer in range(2):
                for w,h in ((7,9),(3,4),(1,2),(1,1)):
                    raw,decoded=texture(rng,fmt,size,maxima,w,h,w*size)
                    encoded+=raw;expanded+=decoded
            mem.write(TEXTURE_ADDRESS,encoded)
            reference.write(TEXTURE_ADDRESS,expanded)
            self.assertTrue(gpu.set_texture_array(TEXTURE_OFFSET,7,9,4,fmt,2))
            self.assertTrue(ref.set_texture_array(TEXTURE_OFFSET,7,9,4,0,2))
            self.assertEqual(gpu.texture_levels,((TEXTURE_OFFSET,7,9,7*size),
                (TEXTURE_OFFSET+63*size,3,4,3*size),
                (TEXTURE_OFFSET+75*size,1,2,size),
                (TEXTURE_OFFSET+77*size,1,1,size)))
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
            self.assertEqual(mem.read(TEXTURE_ADDRESS,len(encoded)),encoded)

    def test_multisample_textured_planes_match_projected_bytes(self):
        from tests.test_gpu_multisample_texture import (TEX, VERT, DS, SIZE, SOURCE,
                                                       memory, vertex_bytes)
        rng=random.Random(8362)
        for fmt,size,_,maxima in FORMATS:
            raw,expanded=texture(rng,fmt,size,maxima,4,4,4*size)
            vertices=((0,0,23,-128,-256,128),
                      (9,0,177,1280,64,512),(0,9,91,128,1152,256))
            for samples in (2,4,8):
                out=[]
                for encoding,data in ((fmt,raw),(0,expanded)):
                    mem=memory(); gpu=GpuDevice(mem)
                    mem.write(VRAM_BASE+TEX,data)
                    mem.write(VRAM_BASE+VERT,vertex_bytes(vertices))
                    self.assertTrue(gpu.set_texture_format_mips(TEX,4,4,1,encoding))
                    self.assertTrue(gpu.set_filter(1))
                    self.assertTrue(gpu.set_wrap_axes(1,2))
                    self.assertTrue(gpu.set_texture_swizzle(1,0,3,5))
                    self.assertTrue(gpu.clear_multisample_depth_stencil(DS,samples,DEPTH_MAX,0))
                    self.assertTrue(gpu.draw_multisample_textured_triangle(SOURCE,DS,samples,VERT,0))
                    out.append((mem.read(VRAM_BASE+SOURCE,samples*SIZE),
                                mem.read(VRAM_BASE+DS,samples*SIZE*2)))
                    self.assertNotEqual(out[-1][0],bytes(samples*SIZE))
                    self.assertEqual(mem.read(VRAM_BASE+TEX,len(data)),data)
                self.assertEqual(*out,(fmt,samples))

    def test_exact_spans_binding_state_and_encoded_feedback(self):
        for fmt,size,alignment,maxima in FORMATS:
            raw=encode(fmt,maxima)
            mem=Memory();mem.map(VRAM_BASE,FRAMEBUFFER_BYTES,"rw")
            mem.map(VRAM_BASE+VRAM_SIZE-6*size,6*size,"r",raw*6)
            gpu=GpuDevice(mem)
            self.assertTrue(gpu.set_texture_array(VRAM_SIZE-6*size,2,1,2,fmt,2))
            self.assertTrue(gpu.set_texture_layer(1));self.assertTrue(gpu.set_texture_lod(128))
            state=(gpu.texture_layers,gpu.texture, gpu.texture_format,gpu.texture_layer,gpu.texture_lod_fraction)
            for args in ((VRAM_SIZE-size+1,1,1,size,fmt),(VRAM_SIZE-size,1,1,size-1,fmt),
                         (VRAM_SIZE-size,2,1,size*2,fmt),(VRAM_SIZE-size*2,1,2,size+1,fmt),
                         (VRAM_SIZE-size,1,1,size,39)):
                self.assertFalse(gpu.set_texture_format(*args))
            self.assertFalse(gpu.set_texture_array(VRAM_SIZE-6*size,2,1,2,fmt,3))
            self.assertEqual((gpu.texture_layers,gpu.texture,gpu.texture_format,
                              gpu.texture_layer,gpu.texture_lod_fraction),state)
            short=Memory();short.map(VRAM_BASE,FRAMEBUFFER_BYTES,"rw")
            short.map(VRAM_BASE+VRAM_SIZE-size,size-1,"r",raw[:-1])
            other=GpuDevice(short);other.set_texture_swizzle(5,5,5,5)
            self.assertFalse(other.set_texture_format(VRAM_SIZE-size,1,1,size,fmt))
            full=Memory();full.map(VRAM_BASE,VRAM_SIZE,"rw")
            other=GpuDevice(full);self.assertTrue(other.set_render_target(FRAMEBUFFER_BYTES))
            off=FRAMEBUFFER_BYTES-2*size
            full.write(VRAM_BASE+off,raw*2)
            self.assertTrue(other.set_texture_format_mips(off,2,1,2,fmt))
            self.assertTrue(other.set_texture_lod(1))
            previous=other.present()
            self.assertFalse(other.draw_textured_quad(0,0,2,1))
            self.assertEqual(other.present(),previous)
            self.assertTrue(other.set_texture_level(0))
            self.assertTrue(other.draw_textured_quad(0,0,2,1))

    def test_authored_guest_format_boundary_on_all_engines(self):
        for fmt,size,_,maxima in FORMATS:
            values=tuple(max(1,limit//3) for limit in maxima)
            # On RGBA inputs the first alpha is nonzero.
            commands=[CMD_CLEAR,0x44332211,CMD_SET_TEXTURE_FORMAT_MIPS,TEXTURE_OFFSET,1,2,2,fmt,
                      CMD_DRAW_TEXTURED_QUAD,0,0,1,2,CMD_SET_TEXTURE_LOD,256,
                      CMD_SET_TEXTURE_SWIZZLE,1,0,3,5,CMD_DRAW_TEXTURED_QUAD,2,0,1,1,
                      CMD_FENCE,142,CMD_END]
            image=parse_pe(make_gpu_pe(commands))
            for backend in backends():
                cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
                try:
                    first,second=encode(fmt,values),encode(fmt,maxima)
                    cpu.memory.write(TEXTURE_ADDRESS,first+first+second)
                    cpu.run(max_steps=100)
                    self.assertEqual(cpu.regs["rax"],1)
                    self.assertEqual(cpu.gpu.fence,142)
                    self.assertEqual(cpu.gpu.pixel(0,0),int.from_bytes(project(values,maxima),"little"))
                    r,g,b,a=project(maxima,maxima)
                    self.assertEqual(cpu.gpu.pixel(2,0),int.from_bytes(bytes((g,r,a,255)),"little"))
                    self.assertEqual(cpu.memory.read(TEXTURE_ADDRESS,size*3),first+first+second)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
