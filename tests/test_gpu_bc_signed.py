"""Signed BC4/BC5 decoded into the synthetic linear byte sampler."""
from fractions import Fraction
import itertools
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import (TEXTURE_OFFSET,TEXTURE_ADDRESS,VERTEX_OFFSET,INDEX_OFFSET,
                            make_gpu_pe,make_memory,put_vertices,put_indices)
from tests.test_gpu_bc_rg import pack_channel
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (GpuDevice,VRAM_BASE,VRAM_SIZE,FRAMEBUFFER_BYTES,DEPTH_MAX,
                            CMD_CLEAR,CMD_SET_TEXTURE_FORMAT_MIPS,CMD_SET_TEXTURE_LOD,
                            CMD_SET_TEXTURE_SWIZZLE,CMD_DRAW_TEXTURED_QUAD,CMD_FENCE,CMD_END)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

BC4,BC5=29,30


def palette(a,b):
    # Independent rational specification with signed byte ordering and
    # saturated normalized endpoint values. Round only after interpolation.
    start,end=(max(Fraction(-1),Fraction(v,127)) for v in (a,b))
    n=7 if a>b else 5
    values=[start,end]+[start+(end-start)*Fraction(i,n) for i in range(1,n)]
    if n==5:values.extend((Fraction(-1),Fraction(1)))
    return tuple(int(max(Fraction(0),v)*255+Fraction(1,2)) for v in values)


def channel(block):
    a,b=struct.unpack("<bb",block[:2])
    table=palette(a,b)
    bits="".join(f"{v:08b}" for v in block[2:][::-1])
    selectors=[int(bits[i:i+3],2) for i in range(0,48,3)][::-1]
    return [table[i] for i in selectors]


def raw_block(rng,fmt):
    data=bytearray()
    for _ in range(1 if fmt==BC4 else 2):
        selectors=list(range(8))*2;rng.shuffle(selectors)
        data+=pack_channel(rng.randrange(256),rng.randrange(256),selectors)
    return bytes(data)


def expand(raw,w,h,pitch,fmt):
    size=8 if fmt==BC4 else 16
    output=bytearray(w*h*4)
    for by,bx in itertools.product(range((h+3)//4),range((w+3)//4)):
        start=by*pitch+bx*size
        r=channel(raw[start:start+8])
        g=channel(raw[start+8:start+16]) if fmt==BC5 else [0]*16
        for i,(red,green) in enumerate(zip(r,g)):
            x,y=bx*4+i%4,by*4+i//4
            if x<w and y<h:
                at=(y*w+x)*4;output[at:at+4]=bytes((red,green,0,255))
    return bytes(output)


def texture(rng,w,h,pitch,fmt):
    size=8 if fmt==BC4 else 16
    cols,rows=(w+3)//4,(h+3)//4
    return b"".join(b"".join(raw_block(rng,fmt) for _ in range(cols))+
                    (b"\x91"*(pitch-cols*size) if y<rows-1 else b"")
                    for y in range(rows))


class BCSignedTests(unittest.TestCase):
    def test_every_signed_endpoint_pair_every_selector(self):
        selectors=list(range(8))*2
        selector_bytes=pack_channel(0,0,selectors)[2:]
        for a,b in itertools.product(range(-128,128),repeat=2):
            data=struct.pack("<bb",a,b)+selector_bytes
            actual=tuple(GpuDevice._bc_snorm_channel(data,i) for i in range(8))
            self.assertEqual(actual,palette(a,b),(a,b))
        # Do not clamp negative endpoints before interpolation. The
        # ambiguous -127/-128 order deterministically uses raw comparison.
        self.assertEqual(palette(-127,-128),(0,)*8)
        self.assertEqual(palette(-128,-127),(0,)*7+(255,))
        self.assertEqual(palette(127,-127),(255,0,182,109,36,0,0,0))

    def test_odd_pitched_live_blocks_and_independent_channels(self):
        rng=random.Random(63290)
        mem=make_memory();gpu=GpuDevice(mem)
        for fmt,size in ((BC4,8),(BC5,16)):
            for w,h,columns in ((1,1,1),(5,7,3),(9,2,4),(3,13,2)):
                pitch=columns*size;raw=texture(rng,w,h,pitch,fmt)
                mem.write(TEXTURE_ADDRESS,raw)
                self.assertTrue(gpu.set_texture_format(TEXTURE_OFFSET,w,h,pitch,fmt))
                for revision in range(2):
                    if revision:
                        replacement=pack_channel(0x80,0x7f,list(range(8))*2)
                        if fmt==BC5:replacement+=pack_channel(0x7f,0x80,list(reversed(range(8)))*2)
                        raw=replacement+raw[size:];mem.write(TEXTURE_ADDRESS,replacement)
                    expected=expand(raw,w,h,pitch,fmt)
                    gpu.clear(0x44332211)
                    self.assertTrue(gpu.draw_textured_quad(0,0,w,h))
                    self.assertEqual([gpu.pixel(x,y) for y in range(h) for x in range(w)],
                        [int.from_bytes(expected[i:i+4],"little") for i in range(0,len(expected),4)])
                    self.assertEqual(mem.read(TEXTURE_ADDRESS,len(raw)),raw)

    def test_arrays_mips_filter_swizzle_and_raster(self):
        rng=random.Random(63291)
        for fmt,size in ((BC4,8),(BC5,16)):
            mem,reference=make_memory(),make_memory()
            gpu,ref=GpuDevice(mem),GpuDevice(reference)
            encoded,expanded=bytearray(),bytearray()
            for layer in range(2):
                for w,h in ((7,9),(3,4),(1,2),(1,1)):
                    pitch=(w+3)//4*size
                    raw=texture(rng,w,h,pitch,fmt);encoded+=raw
                    expanded+=expand(raw,w,h,pitch,fmt)
            mem.write(TEXTURE_ADDRESS,encoded);reference.write(TEXTURE_ADDRESS,expanded)
            self.assertTrue(gpu.set_texture_array(TEXTURE_OFFSET,7,9,4,fmt,2))
            self.assertTrue(ref.set_texture_array(TEXTURE_OFFSET,7,9,4,0,2))
            for memory in (mem,reference):
                put_vertices(memory,VERTEX_OFFSET,[(0,0,8,-256,0xffffff80,256),
                             (10,0,8,2048,128,384),(0,10,8,0,2560,256)])
                put_indices(memory,INDEX_OFFSET,[0,1,2])
            for layer,lod,filt,wrap in itertools.product((0,1),(0,127,384,768),
                                                        (0,1),((0,0),(1,2),(3,3))):
                for dev in (gpu,ref):
                    dev.clear(0x44332211);dev.clear_depth(DEPTH_MAX)
                    self.assertTrue(dev.set_texture_layer(layer))
                    self.assertTrue(dev.set_texture_lod(lod))
                    self.assertTrue(dev.set_filter(filt))
                    self.assertTrue(dev.set_wrap_axes(*wrap))
                    self.assertTrue(dev.set_border_color(0x90654321))
                    self.assertTrue(dev.set_texture_swizzle(*(range(4) if layer==0 else (3,1,0,2))))
                    self.assertTrue(dev.set_alpha_state(6,55))
                    self.assertTrue(dev.draw_textured_quad(12,0,9,11))
                    self.assertTrue(dev.draw_textured_triangles(VERTEX_OFFSET,INDEX_OFFSET,3))
                self.assertEqual(gpu.present(),ref.present(),(fmt,layer,lod,filt,wrap))
                self.assertEqual(gpu.depth,ref.depth)
            self.assertEqual(mem.read(TEXTURE_ADDRESS,len(encoded)),encoded)

    def test_exact_spans_alignment_feedback_and_rollback(self):
        for fmt,size in ((BC4,8),(BC5,16)):
            raw=pack_channel(0x7f,0x80,[0]*16)*(size//8)
            mem=Memory();mem.map(VRAM_BASE,FRAMEBUFFER_BYTES,"rw")
            mem.map(VRAM_BASE+VRAM_SIZE-4*size,4*size,"r",raw*4)
            gpu=GpuDevice(mem)
            self.assertTrue(gpu.set_texture_array(VRAM_SIZE-4*size,2,2,2,fmt,2))
            self.assertTrue(gpu.set_texture_layer(1));self.assertTrue(gpu.set_texture_lod(128))
            state=(gpu.texture_layers,gpu.texture,gpu.texture_format,gpu.texture_layer,gpu.texture_lod_fraction)
            for args in ((VRAM_SIZE-size+1,1,1,size,fmt),(VRAM_SIZE-size,1,1,size-1,fmt),
                         (VRAM_SIZE-size,5,1,size*2,fmt),(VRAM_SIZE-size*2,1,5,size+1,fmt),
                         (VRAM_SIZE-size,1,1,size,31)):
                self.assertFalse(gpu.set_texture_format(*args))
            self.assertFalse(gpu.set_texture_array(VRAM_SIZE-4*size,2,2,2,fmt,3))
            self.assertEqual((gpu.texture_layers,gpu.texture,gpu.texture_format,gpu.texture_layer,
                              gpu.texture_lod_fraction),state)
            short=Memory();short.map(VRAM_BASE,FRAMEBUFFER_BYTES,"rw")
            short.map(VRAM_BASE+VRAM_SIZE-size,size-1,"r",raw[:-1])
            other=GpuDevice(short);other.set_texture_swizzle(5,5,5,5)
            self.assertFalse(other.set_texture_format(VRAM_SIZE-size,1,1,size,fmt))
            full=Memory();full.map(VRAM_BASE,VRAM_SIZE,"rw")
            other=GpuDevice(full);self.assertTrue(other.set_render_target(FRAMEBUFFER_BYTES))
            off=FRAMEBUFFER_BYTES-size;full.write(VRAM_BASE+off,raw*2)
            self.assertTrue(other.set_texture_format_mips(off,4,4,2,fmt))
            self.assertTrue(other.set_texture_lod(1))
            previous=other.present();self.assertFalse(other.draw_textured_quad(0,0,4,4))
            self.assertEqual(other.present(),previous)
            self.assertTrue(other.set_texture_level(0))
            self.assertTrue(other.draw_textured_quad(0,0,4,4))

    def test_guest_two_levels_and_missing_component_swizzle(self):
        for fmt,size in ((BC4,8),(BC5,16)):
            commands=[CMD_CLEAR,0x44332211,CMD_SET_TEXTURE_FORMAT_MIPS,TEXTURE_OFFSET,4,4,2,fmt,
                      CMD_DRAW_TEXTURED_QUAD,0,0,4,4,CMD_SET_TEXTURE_LOD,256,
                      CMD_SET_TEXTURE_SWIZZLE,1,0,3,5,CMD_DRAW_TEXTURED_QUAD,4,0,2,2,
                      CMD_FENCE,130,CMD_END]
            sel=[0,1,6,7]*4
            main=pack_channel(0x80,0x7f,sel)
            mip=pack_channel(0x40,0x80,[0]*16)
            if fmt==BC5:
                main+=pack_channel(0x7f,0x80,list(reversed(sel)))
                mip+=pack_channel(0x81,0x7f,[1]*16)
            image=parse_pe(make_gpu_pe(commands))
            for backend in backends():
                cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
                try:
                    cpu.memory.write(TEXTURE_ADDRESS,main+mip);cpu.run(max_steps=100)
                    self.assertEqual(cpu.regs["rax"],1);self.assertEqual(cpu.gpu.fence,130)
                    expected=expand(main,4,4,size,fmt)
                    self.assertEqual([cpu.gpu.pixel(x,0) for x in range(4)],
                        [int.from_bytes(expected[i:i+4],"little") for i in range(0,16,4)])
                    self.assertEqual(cpu.gpu.pixel(4,0),0xffff8100 | (255 if fmt==BC5 else 0))
                    self.assertEqual(cpu.memory.read(TEXTURE_ADDRESS,len(main+mip)),main+mip)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
