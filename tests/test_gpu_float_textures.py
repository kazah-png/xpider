"""Linear IEEE texture channels projected to the explicit byte-domain sampler."""
from fractions import Fraction
import itertools
import math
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

# Public synthetic IDs, separate from the decoder constants.
FORMATS=((22,2,1),(23,2,2),(24,2,4),(25,4,1),(26,4,2),(27,4,3),(28,4,4))


def pack(words,width):
    return b"".join(w.to_bytes(width,"little") for w in words)


def project(words,width):
    rgba=[0,0,0,255]
    for i,word in enumerate(words):
        value,=struct.unpack("<e" if width==2 else "<f",word.to_bytes(width,"little"))
        if math.isnan(value) or value<=0:
            rgba[i]=0
        elif value>=1:
            rgba[i]=255
        else:
            rgba[i]=int(Fraction(value)*255+Fraction(1,2))
    return bytes(rgba)


def texture(rng,width,count,w,h,pitch):
    raw,decoded=bytearray(),bytearray()
    for y in range(h):
        for x in range(w):
            words=tuple(int.from_bytes(struct.pack("<e" if width==2 else "<f",
                    rng.uniform(-0.2,1.2)),"little") for _ in range(count))
            raw+=pack(words,width);decoded+=project(words,width)
        if y!=h-1:raw+=b"\xe7"*(pitch-w*width*count)
    return bytes(raw),bytes(decoded)


class FloatTexturesTests(unittest.TestCase):
    def test_all_half_bit_patterns_and_directed_single_boundaries(self):
        mem=Memory();mem.map(VRAM_BASE,VRAM_SIZE,"rw");gpu=GpuDevice(mem)
        rng=random.Random(63182)
        singles=[0,0x80000000,1,0x80000001,0x007fffff,0x00800000,0x3f800000,
                 0x7f7fffff,0xff7fffff,0x7f800000,0xff800000,0x7fc00000,0x7f800001,
                 0xffc00001,0xff800001]
        # The nearest-byte boundary and adjacent binary32 encodings
        # on each side, plus arbitrary raw finite and nonfinite words.
        for n in range(255):
            word=int.from_bytes(struct.pack("<f",(n+0.5)/255),"little")
            singles.extend((word-1,word,word+1))
        singles.extend(rng.getrandbits(32) for _ in range(8192))
        for fmt,width,count in FORMATS:
            if width==2:
                values=[tuple((i*mul+offset)%65536
                    for mul,offset in ((1,0),(65535,65535),(313,127),(32769,32768))[:count])
                    for i in range(65536)]
            else:
                values=[tuple(singles[(i+j*193)%len(singles)] for j in range(count))
                        for i in range(len(singles))]
            # Width 256 and a complete padded final row.
            values.extend([(0,)*count]*((-len(values))%256))
            raw=b"".join(pack(row,width) for row in values)
            expected=b"".join(project(row,width) for row in values)
            pitch=256*width*count;h=len(values)//256
            mem.write(TEXTURE_ADDRESS,raw)
            self.assertTrue(gpu.set_texture_format(TEXTURE_OFFSET,256,h,pitch,fmt))
            got=b"".join(gpu._texel(TEXTURE_OFFSET,pitch,x,y).to_bytes(4,"little")
                         for y in range(h) for x in range(256))
            self.assertEqual(got,expected,fmt)
            self.assertEqual(mem.read(TEXTURE_ADDRESS,len(raw)),raw)

    def test_pitch_live_bytes_and_default_components(self):
        rng=random.Random(63183);mem=make_memory();gpu=GpuDevice(mem)
        for fmt,width,count in FORMATS:
            size=width*count
            for w,h in ((1,1),(3,7),(9,2)):
                pitch=w*size+3*width
                raw,want=texture(rng,width,count,w,h,pitch)
                offset=TEXTURE_OFFSET+width
                mem.write(VRAM_BASE+offset,raw)
                self.assertTrue(gpu.set_texture_format(offset,w,h,pitch,fmt))
                for revision in range(2):
                    if revision:
                        replacement=(0x7e01 if width==2 else 0x7fc00001,)*count
                        raw=pack(replacement,width)+raw[size:]
                        want=project(replacement,width)+want[4:]
                        mem.write(VRAM_BASE+offset,pack(replacement,width))
                    got=b"".join(gpu._texel(offset,pitch,x,y).to_bytes(4,"little")
                                 for y in range(h) for x in range(w))
                    self.assertEqual(got,want,(fmt,w,h,revision))
                    self.assertEqual(mem.read(VRAM_BASE+offset,len(raw)),raw)

    def test_arrays_mips_filters_borders_and_both_raster_paths(self):
        rng=random.Random(63184)
        for fmt,width,count in FORMATS:
            size=width*count
            mem,reference=make_memory(),make_memory()
            gpu,ref=GpuDevice(mem),GpuDevice(reference)
            encoded,expanded=bytearray(),bytearray()
            for layer in range(2):
                for w,h in ((7,9),(3,4),(1,2),(1,1)):
                    raw,decoded=texture(rng,width,count,w,h,w*size)
                    encoded+=raw;expanded+=decoded
            mem.write(TEXTURE_ADDRESS,encoded);reference.write(TEXTURE_ADDRESS,expanded)
            self.assertTrue(gpu.set_texture_array(TEXTURE_OFFSET,7,9,4,fmt,2))
            self.assertTrue(ref.set_texture_array(TEXTURE_OFFSET,7,9,4,0,2))
            self.assertEqual(gpu.texture_levels,((TEXTURE_OFFSET,7,9,7*size),
                  (TEXTURE_OFFSET+63*size,3,4,3*size),
                  (TEXTURE_OFFSET+75*size,1,2,size),(TEXTURE_OFFSET+77*size,1,1,size)))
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

    def test_multisample_matches_preprojected_bytes_opt_in(self):
        from tests.test_gpu_multisample_texture import (TEX, VERT, DS, SIZE, SOURCE,
                                                       memory, vertex_bytes)
        rng=random.Random(63185)
        for fmt,width,count in FORMATS:
            raw,expanded=texture(rng,width,count,4,4,4*width*count)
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

    def test_complete_span_alignment_state_and_feedback(self):
        for fmt,width,count in FORMATS:
            size=width*count;word=0x3c00 if width==2 else 0x3f800000
            raw=pack((word,)*count,width)
            mem=Memory();mem.map(VRAM_BASE,FRAMEBUFFER_BYTES,"rw")
            mem.map(VRAM_BASE+VRAM_SIZE-6*size,6*size,"r",raw*6)
            gpu=GpuDevice(mem)
            self.assertTrue(gpu.set_texture_array(VRAM_SIZE-6*size,2,1,2,fmt,2))
            self.assertTrue(gpu.set_texture_layer(1));self.assertTrue(gpu.set_texture_lod(128))
            state=(gpu.texture_layers,gpu.texture,gpu.texture_format,gpu.texture_layer,gpu.texture_lod_fraction)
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

    def test_authored_guest_formats_all_engines(self):
        for fmt,width,count in FORMATS:
            size=width*count
            one=0x3c00 if width==2 else 0x3f800000
            half=0x3800 if width==2 else 0x3f000000
            first=(half,)*count;second=(one,)*count
            commands=[CMD_CLEAR,0x44332211,CMD_SET_TEXTURE_FORMAT_MIPS,TEXTURE_OFFSET,1,2,2,fmt,
                      CMD_DRAW_TEXTURED_QUAD,0,0,1,2,CMD_SET_TEXTURE_LOD,256,
                      CMD_SET_TEXTURE_SWIZZLE,1,0,3,5,CMD_DRAW_TEXTURED_QUAD,2,0,1,1,
                      CMD_FENCE,143,CMD_END]
            image=parse_pe(make_gpu_pe(commands))
            for backend in backends():
                cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
                try:
                    raw=pack(first+first+second,width)
                    cpu.memory.write(TEXTURE_ADDRESS,raw)
                    cpu.run(max_steps=100)
                    self.assertEqual(cpu.regs["rax"],1)
                    self.assertEqual(cpu.gpu.fence,143)
                    self.assertEqual(cpu.gpu.pixel(0,0),int.from_bytes(project(first,width),"little"))
                    r,g,b,a=project(second,width)
                    self.assertEqual(cpu.gpu.pixel(2,0),int.from_bytes(bytes((g,r,a,255)),"little"))
                    self.assertEqual(cpu.memory.read(TEXTURE_ADDRESS,size*3),raw)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
