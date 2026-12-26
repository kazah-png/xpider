"""Checked authored XY projection into the existing screen-space vertex stream."""
from fractions import Fraction
import math
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands
from tests.test_gpu_resolve import COMMANDS, memory
from tests.test_gpu_multisample_depth import DS, DS_SIZE
from tests.test_gpu_multisample_texture import VERT, INDEX
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_PROJECT_VERTICES, CMD_DRAW_VERTICES, CMD_DRAW_TEXTURED_SHADED,
    CMD_SET_TEXTURE, CMD_END, CMD_FENCE, CommandRing, DEPTH_MAX, FRAMEBUFFER_BYTES,
    GpuDevice, MAX_VERTICES, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

SOURCE, DEST, TEX, MS = 0x20000, 0x40000, 0x70000, 0x60000
STRIDES = (8, 16, 24, 28)
MAX = 0x7fffffff
MIN = -0x80000000


def word(value):
    return value & DEPTH_MAX


def record(x, y, stride, w=256, *, salt=0):
    attrs = (word(0x1234+salt), word(0x80000000+salt),
             word(256+salt), w, word(0xffc08040+salt))
    return struct.pack("<ii" + "I"*((stride-8)//4), x, y, *attrs[:(stride-8)//4])


def expected(raw, stride, viewport):
    """Independent Fraction reference: divide before viewport scaling."""
    ox, oy, width, height = viewport
    result = bytearray()
    for at in range(0, len(raw), stride):
        x, y = struct.unpack_from("<ii", raw, at)
        w = int.from_bytes(raw[at+20:at+24], "little") if stride >= 24 else 256
        nx, ny = Fraction(x, w), Fraction(y, w)
        sx = math.floor(Fraction(ox) + (1+nx)*width/2 + Fraction(1, 2))
        sy = math.floor(Fraction(oy) + (1-ny)*height/2 + Fraction(1, 2))
        result.extend(struct.pack("<ii", sx, sy)+raw[at+8:at+stride])
    return bytes(result)


def project(gpu, src, dst, n, stride, viewport):
    x, y, w, h = viewport
    return gpu.project_vertices(src, dst, n, stride, word(x), word(y), w, h)


class ProjectionTests(unittest.TestCase):
    def test_exact_ratio_and_attributes_independent_of_draw_state(self):
        rng = random.Random(0x9898)
        mem = memory()
        gpu = GpuDevice(mem)
        gpu.set_viewport(0, 0, 0, 0)
        gpu.set_scissor(63, 63, 1, 1)
        gpu.set_depth_range(17, 91)
        gpu.set_color_mask(0)
        gpu.clear_depth(43)
        gpu.clear_stencil(7)
        before = gpu.present()
        for stride in STRIDES:
            for i in range(64):
                viewport = (rng.randrange(-1000, 1000), rng.randrange(-1000, 1000),
                            rng.randrange(1, 1024), rng.randrange(1, 1024))
                raw = bytearray()
                for j in range(32):
                    w = 256 if stride < 24 else rng.choice((1, 7, 256, 511, DEPTH_MAX))
                    x, y = rng.randrange(-2048, 2049), rng.randrange(-2048, 2049)
                    if j < 5:
                        x, y = ((-1, 1), (1, -1), (0, 0), (1, 1), (-1, -1))[j]
                        x *= min(w, MAX)
                        y *= min(w, MAX)
                    raw.extend(record(x,y,stride,w,salt=j))
                mem.write(VRAM_BASE+SOURCE,raw)
                mem.write(VRAM_BASE+DEST,b"!"*(len(raw)+4))
                self.assertTrue(project(gpu,SOURCE,DEST,32,stride,viewport))
                self.assertEqual(mem.read(VRAM_BASE+DEST,len(raw)+4),
                                 expected(raw,stride,viewport)+b"!!!!")
                self.assertEqual(mem.read(VRAM_BASE+SOURCE,len(raw)),raw)
        self.assertEqual(gpu.present(),before)
        self.assertEqual(gpu.viewport,(0,0,0,0))
        self.assertEqual(gpu.scissor,(63,63,1,1))
        self.assertEqual(gpu.depth_range,(17,91))
        self.assertEqual(gpu.depth,[43]*4096)
        self.assertEqual(gpu.stencil,bytearray([7])*4096)
        self.assertEqual(gpu._color_bits,0)

    def test_signed_ties_and_full_extreme_positions(self):
        mem = memory()
        gpu = GpuDevice(mem)
        # With W=256 and width one, x=-512 maps to -0.5 -> 0;
        # x=-1024 maps to -1.5 -> -1. The Y axis reverses.
        raw = b"".join(record(x,min(MAX,-x),8) for x in (-1024,-512,0,512,1024,MIN,MAX))
        mem.write(VRAM_BASE+SOURCE,raw)
        self.assertTrue(project(gpu,SOURCE,DEST,7,8,(0,0,1,1)))
        self.assertEqual(mem.read(VRAM_BASE+DEST,len(raw)),expected(raw,8,(0,0,1,1)))
        self.assertEqual(struct.unpack("<6i",mem.read(VRAM_BASE+DEST,24)),(-1,-1,0,0,1,1))
        for x,y in ((MIN,MIN),(MAX-1,MAX-1),(MIN,MAX-1)):
            viewport = (x,y,1,1)
            raw = record(-256,256,8)+record(256,-256,8)
            mem.write(VRAM_BASE+SOURCE,raw)
            self.assertTrue(project(gpu,SOURCE,DEST,2,8,viewport))
            self.assertEqual(mem.read(VRAM_BASE+DEST,len(raw)),expected(raw,8,viewport))

    def test_overlapping_streams_snapshot_original_and_maximum_count(self):
        rng = random.Random(9801)
        viewport = (-9,13,51,43)
        for stride in STRIDES:
            raw = b"".join(record(rng.randrange(-256,257),rng.randrange(-256,257),
                                  stride,256,salt=i) for i in range(MAX_VERTICES))
            want = expected(raw,stride,viewport)
            mem = memory()
            gpu = GpuDevice(mem)
            for move in (0,-4,4,stride):
                mem.write(VRAM_BASE+SOURCE-4,b"!"*4+raw+b"!"*stride)
                before = mem.read(VRAM_BASE+SOURCE-4,len(raw)+4+stride)
                self.assertTrue(project(gpu,SOURCE,SOURCE+move,MAX_VERTICES,stride,viewport))
                start = move+4
                self.assertEqual(mem.read(VRAM_BASE+SOURCE-4,len(before)),
                                 before[:start]+want+before[start+len(raw):])

    def test_exact_permissions_limits_and_late_failure_rollback(self):
        stride, count = 24, 2
        raw = record(-128,128,stride,256)+record(256,0,stride,256)
        end = VRAM_SIZE-len(raw)
        for in_size,in_perm,out_size,out_perm,ok in (
                (48,"r",48,"w",True),(48,"r",48,"rw",True),(47,"r",48,"w",False),(48,"w",48,"rw",False),
                (48,"r",47,"rw",False),(48,"r",48,"r",False)):
            mem = Memory()
            mem.map(VRAM_BASE+SOURCE,in_size,in_perm,raw[:in_size])
            mem.map(VRAM_BASE+end,out_size,out_perm,b"!"*out_size)
            gpu = GpuDevice(mem)
            self.assertEqual(project(gpu,SOURCE,end,count,stride,(0,0,8,8)),ok)
            if "r" in out_perm:
                self.assertEqual(mem.read(VRAM_BASE+end,out_size),
                                 expected(raw,stride,(0,0,8,8)) if ok else b"!"*out_size)
        mem = memory()
        gpu = GpuDevice(mem)
        mem.write(VRAM_BASE+SOURCE,raw)
        mem.write(VRAM_BASE+DEST,b"!"*48)
        valid = [SOURCE,DEST,count,stride,0,0,8,8]
        for i,bad in ((0,0),(0,True),(0,SOURCE+2),(0,VRAM_SIZE-4),
                      (1,DEST+1),(1,VRAM_SIZE-4),(2,0),(2,True),(2,MAX_VERTICES+1),
                      (3,12),(3,24.0),(4,-1),(4,1<<32),(5,True),
                      (6,0),(6,MAX+1),(7,0),(7,-1),(4,MAX)):
            args = valid.copy()
            args[i] = bad
            self.assertFalse(gpu.project_vertices(*args),args)
        for last in (record(0,0,stride,0),record(MAX,MAX,stride,1)):
            mem.write(VRAM_BASE+SOURCE,raw[:stride]+last)
            self.assertFalse(project(gpu,SOURCE,DEST,count,stride,(0,0,8,8)))
            self.assertEqual(mem.read(VRAM_BASE+DEST,48),b"!"*48)
            self.assertEqual(mem.read(VRAM_BASE+SOURCE,48),raw[:stride]+last)

    def test_projection_feeds_ordinary_and_multisample_textured_draws(self):
        # Four layouts share their screen-space bytes with the original
        # draw paths. Variant 1 changes W at each vertex; depth, UV and
        # tint must not be reprojected or otherwise altered.
        rng = random.Random(9802)
        for stride in STRIDES:
            for i in range(12):
                viewport = (rng.randrange(-4,5),rng.randrange(-4,5),
                            rng.randrange(8,21),rng.randrange(8,21))
                v = ((-256,256),(256,256),(-256,-256))
                records = []
                for j,(x,y) in enumerate(v):
                    w = 256 if stride < 24 else (256,512,768)[j]
                    attrs = (10+j*5, j*128, j*64, w, 0xffa0c0ff-j*0x00101000)
                    if stride == 16:
                        attrs = (attrs[0], attrs[-1])
                    records.append(struct.pack("<ii"+"I"*((stride-8)//4),
                                               x*w//256,y*w//256,*attrs[:(stride-8)//4]))
                raw = b"".join(records)
                outputs = []
                for converted in (False,True):
                    mem = memory()
                    gpu = GpuDevice(mem)
                    gpu.clear(0xff010203)
                    gpu.set_scissor(1,1,19,19)
                    gpu.set_viewport(0,0,20,20)
                    mem.write(VRAM_BASE+INDEX,struct.pack("<3I",0,1,2))
                    mem.write(VRAM_BASE+TEX,struct.pack("<4I",0xff0000ff,0xff00ff00,0xffff0000,0xffffffff))
                    self.assertTrue(gpu.set_texture(TEX,2,2))
                    if converted:
                        mem.write(VRAM_BASE+SOURCE,raw)
                        self.assertTrue(project(gpu,SOURCE,VERT,3,stride,viewport))
                    else:
                        mem.write(VRAM_BASE+VERT,expected(raw,stride,viewport))
                    if stride == 8:
                        self.assertTrue(gpu.draw_indexed(VERT,INDEX,3,0xffab9890))
                    elif stride == 16:
                        self.assertTrue(gpu.draw_indexed_shaded(VERT,INDEX,3))
                    elif stride == 24:
                        self.assertTrue(gpu.draw_textured_triangles(VERT,INDEX,3))
                    else:
                        self.assertTrue(gpu.draw_textured_shaded(VERT,INDEX,3))
                    if stride >= 16:
                        self.assertTrue(gpu.clear_multisample_depth_stencil(DS,2,DEPTH_MAX,0))
                        if stride == 16:
                            self.assertTrue(gpu.draw_multisample_shaded_indexed(MS,DS,2,VERT,INDEX,3))
                        else:
                            self.assertTrue(gpu.draw_multisample_textured_indexed(
                                MS,DS,2,VERT,INDEX,3,int(stride==28)))
                        extra = mem.read(VRAM_BASE+MS,2*FRAMEBUFFER_BYTES)+mem.read(VRAM_BASE+DS,2*DS_SIZE)
                    else:
                        extra = b""
                    outputs.append((gpu.present(),extra))
                self.assertEqual(outputs[0],outputs[1])
                self.assertTrue(any(outputs[1][0][j:j+4] != b"\x03\x02\x01\xff"
                                    for j in range(0,FRAMEBUFFER_BYTES,4)))

    def test_wrapped_retry_and_authored_guest(self):
        mem = memory()
        gpu = GpuDevice(mem)
        raw = record(0,0,24,0)
        mem.write(VRAM_BASE+SOURCE,raw)
        mem.write(VRAM_BASE+DEST,b"!"*24)
        ring = CommandRing(gpu,COMMANDS,16)
        ring.read_pointer=ring.write_pointer=12
        packet=[CMD_PROJECT_VERTICES,SOURCE,DEST,1,24,0,0,8,8,CMD_FENCE,17]
        for i,value in enumerate(packet):
            mem.write(COMMANDS+4*((12+i)%16),struct.pack("<I",value))
        ring.write_pointer=(12+len(packet))%16
        self.assertEqual(ring.doorbell(),0)
        self.assertEqual(ring.read_pointer,12)
        self.assertEqual(mem.read(VRAM_BASE+DEST,24),b"!"*24)
        raw=record(0,0,24,256)
        mem.write(VRAM_BASE+SOURCE,raw)
        self.assertEqual(ring.doorbell(),2)
        self.assertEqual(gpu.fence,17)
        self.assertEqual(mem.read(VRAM_BASE+DEST,24),expected(raw,24,(0,0,8,8)))
        solid=b"".join(record(x,y,8) for x,y in ((-256,256),(256,256),(-256,-256)))
        textured=b"".join(struct.pack("<iiIiiII",x,y,7,0,0,w,0xffffffff)
                          for x,y,w in ((-256,256,256),(512,512,512),(-768,-768,768)))
        vertices2 = SOURCE+64
        output2 = DEST+64
        commands=[CMD_PROJECT_VERTICES,SOURCE,DEST,3,8,0,0,8,8,
                  CMD_DRAW_VERTICES,DEST,0,3,0xff112233,
                  CMD_PROJECT_VERTICES,vertices2,output2,3,28,8,0,8,8,
                  CMD_SET_TEXTURE,TEX,1,1,CMD_DRAW_TEXTURED_SHADED,output2,INDEX,3,CMD_END]
        for backend in backends():
            cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,
                              gpu=True,backend=backend)
            try:
                cpu.memory.write(VRAM_BASE+SOURCE,solid)
                cpu.memory.write(VRAM_BASE+vertices2,textured)
                cpu.memory.write(VRAM_BASE+INDEX,struct.pack("<3I",0,1,2))
                cpu.memory.write(VRAM_BASE+TEX,struct.pack("<I",0xffedcba9))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.pixel(1,1),0xff112233)
                self.assertEqual(cpu.gpu.pixel(9,1),0xffedcba9)
                self.assertEqual(cpu.gpu.pixel(7,7),0)
                self.assertEqual(cpu.memory.read(VRAM_BASE+output2,len(textured)),
                                 expected(textured,28,(8,0,8,8)))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
