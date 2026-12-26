"""Checked programmable subpixel patterns apply to all seven sample draws."""
from fractions import Fraction
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands
from tests.test_gpu_multisample import POSITIONS, coverage, determinant, words
from tests.test_gpu_multisample_coverage import install, draw, count, color_at, depth_at, XY
from tests.test_gpu_multisample_depth import DS, DS_SIZE, PIXELS
from tests.test_gpu_multisample_indexed import surfaces
from tests.test_gpu_multisample_shaded import vertex_bytes
from tests.test_gpu_multisample_texture import COMMANDS, INDEX, VERT
from tests.test_gpu_multisample_instanced import INST
from tests.test_gpu_resolve import SIZE, SOURCE, memory
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_SET_MULTISAMPLE_POSITIONS, CMD_DRAW_MULTISAMPLE_TRIANGLE,
    CMD_RESOLVE_COLOR_RECT, CMD_FENCE, CMD_END, CommandRing, DEPTH_MAX,
    GpuDevice, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

TABLE=0x1b001
GRID=tuple((x,y) for y in range(8) for x in range(8))


def pattern_bytes(pattern):
    return bytes(c for p in pattern for c in p)


def set_pattern(mem,gpu,pattern,offset=TABLE):
    mem.write(VRAM_BASE+offset,pattern_bytes(pattern))
    assert gpu.set_multisample_positions(len(pattern),offset)


class SamplePositionTests(unittest.TestCase):
    def test_seeded_patterns_cover_every_grid_position_against_determinants(self):
        rng=random.Random(74125)
        mem=memory();gpu=GpuDevice(mem)
        for samples in (2,4,8):
            grid=list(GRID);rng.shuffle(grid)
            patterns=[tuple(grid[i:i+samples]) for i in range(0,64,samples)]
            patterns += [tuple(rng.sample(GRID,samples)) for _ in range(16)]
            for case,pattern in enumerate(patterns):
                set_pattern(mem,gpu,pattern)
                vertices=tuple((rng.randrange(-3,12),rng.randrange(-3,12)) for _ in range(3))
                if case%5==0:vertices=((0,0),(8,0),(0,8))
                if case%2:vertices=vertices[::-1]
                cull=case%3;mask=case%16
                gpu.set_cull(cull);gpu.set_color_mask(mask)
                gpu.set_viewport(1,1,11,11);gpu.set_scissor(2,0,9,10)
                initial=rng.randbytes(samples*SIZE)
                wanted=bytearray(initial)
                color=rng.randrange(1<<32)
                mem.write(VRAM_BASE+SOURCE,initial)
                for i,pos in enumerate(pattern):
                    for y in range(1,10):
                        for x in range(2,11):
                            if coverage(vertices,pos,x,y,cull):
                                at=i*SIZE+(y*64+x)*4
                                for channel in range(4):
                                    if mask&(1<<channel):
                                        wanted[at+channel]=(color>>(8*channel))&255
                self.assertTrue(gpu.draw_multisample_triangle(
                    SOURCE,samples,*words(vertices),color))
                self.assertEqual(mem.read(VRAM_BASE+SOURCE,len(initial)),wanted,
                                 (samples,case,pattern))
                self.assertEqual(gpu.present(),bytes(SIZE))

    def test_all_seven_paths_respect_programmed_positions_mask_and_alpha(self):
        rng=random.Random(74087)
        for samples in (2,4,8):
            for path in range(7):
                for alpha,mask in ((255,255),(128,0xad),(83,0x55)):
                    mem=memory();gpu=GpuDevice(mem)
                    color=install(mem,gpu,alpha)
                    pattern=tuple(rng.sample(GRID,samples))
                    set_pattern(mem,gpu,pattern)
                    self.assertTrue(gpu.set_multisample_coverage(mask,1))
                    initial=rng.randbytes(samples*SIZE)
                    initial_ds=struct.pack("<II",DEPTH_MAX,15)*(samples*PIXELS)
                    mem.write(VRAM_BASE+SOURCE,initial);mem.write(VRAM_BASE+DS,initial_ds)
                    if path==6:
                        mem.write(VRAM_BASE+VERT,vertex_bytes(tuple((x,y,3,color) for x,y in XY)))
                        mem.write(VRAM_BASE+INST,struct.pack("<ii",0,0))
                        self.assertTrue(gpu.draw_multisample_shaded_instanced(
                            SOURCE,DS,samples,VERT,INDEX,3,INST,1))
                    else:self.assertTrue(draw(mem,gpu,samples,path,color))
                    want=bytearray(initial);want_ds=bytearray(initial_ds)
                    for i,pos in enumerate(pattern):
                        if not mask&(1<<i) or i>=count(alpha,samples):continue
                        for y in range(3):
                            for x in range(3):
                                if not coverage(XY,pos,x,y,0):continue
                                at=i*PIXELS+y*64+x
                                struct.pack_into("<I",want,at*4,color)
                                if path:struct.pack_into("<II",want_ds,at*8,3,16)
                    self.assertEqual(surfaces(mem,samples),(want,want_ds),
                                     (samples,path,alpha,pattern))

    def test_affine_depth_and_rgba_weights_at_programmed_pixel_boundaries(self):
        rng=random.Random(74003)
        verts=((0,0,13,0x30402010),(4,0,415,0xd0ffff00),(0,4,911,0x80ff00ff))
        for samples in (2,4,8):
            for reverse in (False,True):
                mem=memory();gpu=GpuDevice(mem)
                pattern=tuple(rng.sample(GRID,samples-2))+((0,0),(7,7))
                if len(set(pattern))!=samples:
                    pattern=((0,0),(7,7))+tuple(p for p in GRID if p not in ((0,0),(7,7)))[:samples-2]
                set_pattern(mem,gpu,pattern)
                winding=verts[::-1] if reverse else verts
                mem.write(VRAM_BASE+VERT,vertex_bytes(winding))
                mem.write(VRAM_BASE+INDEX,struct.pack("<III",0,1,2))
                self.assertTrue(gpu.clear_multisample_depth_stencil(DS,samples,DEPTH_MAX,0))
                self.assertTrue(gpu.set_alpha_state(7,0))
                self.assertTrue(gpu.draw_multisample_shaded_indexed(SOURCE,DS,samples,VERT,INDEX,3))
                xy=tuple(v[:2] for v in verts)
                a,b,c=[(8*x,8*y) for x,y in xy]; den=determinant(a,b,c)
                for i,pos in enumerate(pattern):
                    for y in range(5):
                        for x in range(5):
                            rgba=0;depth=DEPTH_MAX
                            if coverage(xy,pos,x,y,0):
                                p=(8*x+pos[0],8*y+pos[1])
                                w=(Fraction(determinant(p,b,c),den),
                                   Fraction(determinant(a,p,c),den),
                                   Fraction(determinant(a,b,p),den))
                                depth=int(sum(q*v[2] for q,v in zip(w,verts))+Fraction(1,2))
                                for shift in (0,8,16,24):
                                    ch=int(sum(q*((v[3]>>shift)&255) for q,v in zip(w,verts))+Fraction(1,2))
                                    rgba|=ch<<shift
                            self.assertEqual(color_at(mem,i,x,y),rgba)
                            self.assertEqual(depth_at(mem,i,x,y),(depth,0))

    def test_state_snapshot_independent_counts_and_reset(self):
        mem=memory();gpu=GpuDevice(mem)
        patterns={2:((0,0),(7,7)),4:((0,0),(1,1),(2,2),(3,3)),
                  8:tuple((7,y) for y in range(8))}
        for n,pos in patterns.items():
            set_pattern(mem,gpu,pos,SOURCE) # aliases subsequent surface writes
            mem.write(VRAM_BASE+SOURCE,b"\xff"*(2*n))
        self.assertEqual(gpu._sample_positions,patterns)
        self.assertTrue(gpu.set_multisample_coverage(0xad,1))
        for n in (4,2,8):
            pattern=patterns[n]
            mem.write(VRAM_BASE+SOURCE,bytes(n*SIZE))
            self.assertTrue(gpu.draw_multisample_triangle(SOURCE,n,0,0,1,0,0,1,0xffffffff))
            for i,pos in enumerate(pattern):
                self.assertEqual(color_at(mem,i),0xffffffff if (0xad>>i)&1 and
                                 coverage(((0,0),(1,0),(0,1)),pos,0,0,0) else 0)
            self.assertTrue(gpu.set_multisample_positions(n,0xffffffff))
            patterns[n]=POSITIONS[n]
            self.assertEqual(gpu._sample_positions,patterns)
        self.assertEqual((gpu.sample_mask,gpu.alpha_to_coverage),(0xad,True))
        # A separate device starts with the unchanged defaults.
        self.assertEqual(GpuDevice(memory())._sample_positions,POSITIONS)
        # Ordinary centre sampling ignores programmable positions.
        set_pattern(mem,gpu,((0,0),(1,1)))
        gpu.draw_triangle(0,0,1,0,0,1,0xffffffff)
        self.assertEqual(gpu.pixel(0,0),0)

    def test_invalid_pattern_exact_span_and_wrapped_ring_retry(self):
        mem=Memory();mem.map(VRAM_BASE,SIZE,"rw");mem.map(COMMANDS,64,"rw")
        gpu=GpuDevice(mem)
        before=dict(gpu._sample_positions)
        edge=VRAM_SIZE-4
        raw=pattern_bytes(((0,0),(7,7)))
        mem.map(VRAM_BASE+edge,3,"r",raw[:3])
        self.assertFalse(gpu.set_multisample_positions(2,edge))
        mem.unmap(VRAM_BASE+edge,3)
        mem.map(VRAM_BASE+edge,4,"r",raw)
        self.assertTrue(gpu.set_multisample_positions(2,edge))
        before[2]=((0,0),(7,7))
        for n,offset in ((True,edge),(3,edge),(16,edge),(4,edge),(2,edge+1),
                         (2,-1),(2,1<<32),(2,True),(2,0x20000)):
            self.assertFalse(gpu.set_multisample_positions(n,offset))
            self.assertEqual(gpu._sample_positions,before)
        mem.map(VRAM_BASE+TABLE,8,"rw")
        for raw in (bytes((0,0,0,0,1,1,2,2)),bytes((8,0,1,1,2,2,3,3)),
                    bytes((0,0,1,1,2,2,3,255))):
            mem.write(VRAM_BASE+TABLE,raw)
            self.assertFalse(gpu.set_multisample_positions(4,TABLE))
            self.assertEqual(gpu._sample_positions,before)
        ring=CommandRing(gpu,COMMANDS,16)
        ring.read_pointer=ring.write_pointer=14
        for i,word in enumerate((CMD_SET_MULTISAMPLE_POSITIONS,4,TABLE)):
            write_commands(mem,[word],COMMANDS+((14+i)%16)*4)
            ring.write_pointer=(15+i)%16
            self.assertEqual(ring.doorbell(),0)
            self.assertEqual(ring.read_pointer,14)
            self.assertEqual(gpu._sample_positions,before)
        pattern=((0,0),(1,2),(3,4),(7,7))
        mem.write(VRAM_BASE+TABLE,pattern_bytes(pattern))
        self.assertEqual(ring.doorbell(),1)
        self.assertEqual(ring.read_pointer,1)
        before[4]=pattern;self.assertEqual(gpu._sample_positions,before)
        mem.map(VRAM_BASE+0x20000,4,"w")
        self.assertFalse(gpu.set_multisample_positions(2,0x20000))
        self.assertEqual(gpu._sample_positions,before)

    def test_guest_programmed_and_default_patterns_resolve_all_engines(self):
        pattern=((0,0),(1,1),(3,2),(7,7))
        packet=[CMD_SET_MULTISAMPLE_POSITIONS,4,TABLE,
                CMD_DRAW_MULTISAMPLE_TRIANGLE,SOURCE,4,0,0,1,0,0,1,0xffffffff,
                CMD_RESOLVE_COLOR_RECT,SOURCE,4,0,0,7,8,1,1,
                CMD_SET_MULTISAMPLE_POSITIONS,4,0xffffffff,
                CMD_DRAW_MULTISAMPLE_TRIANGLE,SOURCE,4,1,0,2,0,1,1,0xffffffff,
                CMD_RESOLVE_COLOR_RECT,SOURCE,4,1,0,8,8,1,1,CMD_FENCE,74,CMD_END]
        image=parse_pe(make_gpu_pe(packet))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.memory.write(VRAM_BASE+TABLE,pattern_bytes(pattern))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,74)
                self.assertEqual(cpu.gpu.pixel(7,8),0xbfbfbfbf)
                self.assertEqual(cpu.gpu.pixel(8,8),0x40404040)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
