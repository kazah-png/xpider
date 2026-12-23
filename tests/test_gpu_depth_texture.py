"""D32/S8 snapshot textures and pre-filter depth comparisons."""
from fractions import Fraction
from itertools import product
import operator
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import (TEXTURE_OFFSET, TEXTURE_ADDRESS, VERTEX_OFFSET,
                            INDEX_OFFSET, make_gpu_pe, make_memory,
                            put_vertices, put_indices)
from tests import test_gpu
from xpider_emu.gpu import (GpuDevice, VRAM_BASE, VRAM_SIZE, FRAMEBUFFER_BYTES,
                            DEPTH_MAX)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

FORMAT = 4
COMMAND = 45
MAX = 0xFFFFFFFF
COMPARES = (lambda r, d: False, operator.lt, operator.eq, operator.le,
            operator.gt, operator.ne, operator.ge, lambda r, d: True)


def records(depths):
    return b"".join(struct.pack("<II", d, 0xA5A50000 | i) for i, d in enumerate(depths))


def gray(value):
    return 0xFF000000 | value*0x010101


def address(i, size, mode):
    if mode == 0:
        return min(max(i, 0), size-1)
    if mode == 1:
        return i % size
    if mode == 2:
        return (list(range(size))+list(range(size-1,-1,-1)))[i % (2*size)]
    return i if 0 <= i < size else None


def oracle(depths, width, height, u, v, modes, linear, comparison, ref, border):
    def tap(x,y):
        x, y = address(x,width,modes[0]), address(y,height,modes[1])
        depth = border if x is None or y is None else depths[y*width+x]
        if comparison is None:
            return int(Fraction(depth*255,MAX)+Fraction(1,2))
        return 255 if COMPARES[comparison](ref,depth) else 0
    if not linear:
        return tap((u+128)//256,(v+128)//256)
    x, fu = divmod(u,256)
    y, fv = divmod(v,256)
    fx, fy = Fraction(fu,256), Fraction(fv,256)
    return int(sum(tap(x+i,y+j)*wx*wy for i, wx in enumerate((1-fx,fx))
                   for j, wy in enumerate((1-fy,fy))))


def sample(gpu, offset, width, height, pitch, u, v):
    x, fu = divmod(u,256)
    y, fv = divmod(v,256)
    return gpu._sample_texture(offset,width,height,pitch,x,x+1,fu,y,y+1,fv)


class DepthTextureTests(unittest.TestCase):
    def test_exact_unsigned_comparison_per_tap_with_all_address_modes(self):
        depths = [0, 0x80000000, 0x80000001, MAX, 17, 0x7fffffff]
        memory = make_memory()
        gpu = GpuDevice(memory)
        pitch = 32
        # The snapshot permits DWORD-aligned bases and padding between rows.
        offset = TEXTURE_OFFSET+4
        raw = records(depths[:3])+b"\xCC"*8+records(depths[3:])
        memory.write(VRAM_BASE+offset, raw)
        self.assertTrue(gpu.set_texture_format(offset,3,2,pitch,FORMAT))
        coords = [(-129,-128), (-1,0), (0,0), (128,128), (256,0),
                  (384,0), (511,129), (640,384), (768,512)]
        border = 0x80000001
        for comparison, ref in product(range(8), (0,17,0x80000000,0x80000001,MAX)):
            self.assertTrue(gpu.set_depth_texture_compare(1,comparison,ref,border))
            for modes, linear in product(product(range(4),repeat=2),(0,1)):
                gpu.set_wrap_axes(*modes)
                gpu.set_filter(linear)
                for u,v in coords:
                    want = oracle(depths,3,2,u,v,modes,linear,comparison,ref,border)
                    self.assertEqual(sample(gpu,offset,3,2,pitch,u,v),gray(want),
                                     (comparison,ref,modes,linear,u,v))
        # Stencil DWORDs and row padding are not a color channel.
        self.assertEqual(memory.read(VRAM_BASE+offset,len(raw)),raw)

    def test_disabled_comparison_quantizes_depth_and_handles_border(self):
        memory = make_memory()
        gpu = GpuDevice(memory)
        depths = [0,1,MAX//2,MAX//2+1,MAX-1,MAX]
        memory.write(TEXTURE_ADDRESS,records(depths))
        self.assertTrue(gpu.set_texture_format(TEXTURE_OFFSET,6,1,48,FORMAT))
        self.assertTrue(gpu.set_depth_texture_compare(0,7,0,MAX))
        gpu.set_wrap_axes(3,0)
        gpu.set_texture_swizzle(0,4,0,5)
        for x in range(-1,7):
            d = depths[x] if 0 <= x < 6 else MAX
            q = int(Fraction(d*255,MAX)+Fraction(1,2))
            self.assertEqual(sample(gpu,TEXTURE_OFFSET,6,1,48,x*256,0),
                             0xFF000000 | q | (q<<16))

    def test_depth_snapshot_render_and_rebind_are_independent(self):
        memory = Memory()
        memory.map(VRAM_BASE, VRAM_SIZE, "rw")
        gpu = GpuDevice(memory)
        low, high = 0x80000000, 0x80000001
        gpu.clear_depth(high)
        gpu.draw_triangle_z(0,0,low,4,0,low,0,4,low,0xFFFFFFFF)
        gpu.clear_stencil(123)
        offset = 0x10004
        self.assertTrue(gpu.read_depth_stencil(offset))
        gpu.clear_depth(17)
        gpu.clear_stencil(0)
        self.assertTrue(gpu.set_texture_format(offset,64,64,512,FORMAT))
        self.assertTrue(gpu.set_depth_texture_compare(1,2,low,0))
        self.assertTrue(gpu.draw_textured_quad(0,0,64,64))
        self.assertEqual(gpu.pixel(0,0),gray(255))
        self.assertEqual(gpu.pixel(63,63),gray(0))
        self.assertEqual((gpu.depth[0],gpu.stencil[0]),(17,0))
        gpu.set_texture(TEXTURE_OFFSET,1,1)
        self.assertFalse(gpu.draw_textured_quad(0,0,1,1))
        self.assertTrue(gpu.set_depth_texture_compare(0,2,low,0))
        memory.write(TEXTURE_ADDRESS,b"\x12\x34\x56\xff")
        self.assertTrue(gpu.draw_textured_quad(0,0,1,1))
        self.assertEqual(gpu.pixel(0,0),0xFF563412)

    def test_fractional_mip_and_alpha_depth_stencil_order_for_both_paths(self):
        memory = make_memory()
        gpu = GpuDevice(memory)
        ref = 0x80000000
        # First level [fail, pass], upper level [pass]; middle tap is 127
        # before a half-mip mix -> 191, not a comparison of averaged depth.
        memory.write(TEXTURE_ADDRESS,records([ref-1,ref,ref]))
        self.assertTrue(gpu.set_texture_format_mips(TEXTURE_OFFSET,2,1,2,FORMAT))
        gpu.set_filter(1)
        gpu.set_texture_lod(128)
        self.assertTrue(gpu.set_depth_texture_compare(1,2,ref,0))
        self.assertTrue(gpu.draw_textured_quad(0,0,1,1))
        self.assertEqual(gpu.pixel(0,0),gray(191))
        put_vertices(memory,VERTEX_OFFSET,[(4,0,7,128,0,256),(8,0,7,128,0,512),
                                          (4,4,7,128,0,768)])
        put_indices(memory,INDEX_OFFSET,[0,1,2])
        gpu.set_texture_swizzle(0,0,0,0)
        gpu.set_alpha_state(4,191)  # discard equal
        gpu.set_stencil_state(1,7,9,255,255,0,0,2)
        gpu.clear_depth(MAX)
        self.assertTrue(gpu.draw_textured_triangles(VERTEX_OFFSET,INDEX_OFFSET,3))
        self.assertEqual((gpu.pixel(4,0),gpu.depth[4],gpu.stencil[4]),(0,MAX,0))
        gpu.set_alpha_state(6,191)
        self.assertTrue(gpu.draw_textured_triangles(VERTEX_OFFSET,INDEX_OFFSET,3))
        self.assertEqual((gpu.pixel(4,0),gpu.depth[4],gpu.stencil[4]),(0xBFBFBFBF,7,9))

    def test_validated_spans_and_feedback_use_eight_bytes_per_record(self):
        memory = Memory()
        memory.map(VRAM_BASE,FRAMEBUFFER_BYTES,"rw")
        memory.map(VRAM_BASE+VRAM_SIZE-12,12,"r",records([12])+b"\x00"*4)
        gpu = GpuDevice(memory)
        self.assertTrue(gpu.set_texture_format(VRAM_SIZE-12,1,1,8,FORMAT))
        state = (gpu.texture,gpu.texture_format,gpu.texture_levels)
        for args in ((VRAM_SIZE-4,1,1,8,FORMAT),(VRAM_SIZE-12,2,1,16,FORMAT),
                     (VRAM_SIZE-10,1,1,8,FORMAT),(VRAM_SIZE-12,1,1,9,FORMAT),
                     (VRAM_SIZE-12,1,1,8,FORMAT+1)):
            self.assertFalse(gpu.set_texture_format(*args))
            self.assertEqual((gpu.texture,gpu.texture_format,gpu.texture_levels),state)
        gpu = GpuDevice(make_memory())
        self.assertTrue(gpu.set_render_target(FRAMEBUFFER_BYTES))
        self.assertTrue(gpu.set_texture_format(FRAMEBUFFER_BYTES-4,1,1,8,FORMAT))
        self.assertFalse(gpu.draw_textured_quad(0,0,1,1))
        self.assertTrue(gpu.set_texture_format_mips(FRAMEBUFFER_BYTES-16,2,1,2,FORMAT))
        self.assertTrue(gpu.set_texture_level(0))
        self.assertTrue(gpu.draw_textured_quad(0,0,1,1))
        self.assertTrue(gpu.set_texture_lod(1))
        self.assertFalse(gpu.draw_textured_quad(0,0,1,1))

    def test_invalid_and_split_ring_compare_packets_preserve_state(self):
        helper = test_gpu.GpuRingTests()
        memory,gpu,rings,services = helper.build(16)
        handle = services[("gpu.dll","CreateRing")](helper.RING,16)
        ring = rings[0]
        ring.read_pointer = ring.write_pointer = 14
        command = [COMMAND,1,2,123,456]
        old = gpu.depth_texture_compare
        for fields in ((2,2,0,0),(1,8,0,0),(1,0,-1,0),(1,0,0,MAX+1),
                       (True,0,0,0),(1,0,1.0,0)):
            self.assertFalse(gpu.set_depth_texture_compare(*fields))
            self.assertEqual(gpu.depth_texture_compare,old)
        helper.write(memory,ring,14,command[:2])
        ring.write_pointer=0
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),0)
        helper.write(memory,ring,0,[8,123,456])
        ring.write_pointer=3
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),0)
        self.assertEqual((gpu.depth_texture_compare,ring.read_pointer),(old,14))
        helper.write(memory,ring,0,command[2:])
        self.assertEqual(services[("gpu.dll","RingDoorbell")](handle),1)
        self.assertEqual((gpu.depth_texture_compare,ring.read_pointer),(tuple(command[1:]),3))

    def test_guest_draws_exact_depth_comparison_and_filter(self):
        commands = [36,TEXTURE_OFFSET,2,1,16,FORMAT,
                    COMMAND,1,2,0x80000000,0,
                    8,0,0,2,1,10,1,8,2,0,1,1,
                    COMMAND,0,2,0,0,8,3,0,1,1,3,81,0xffffffff]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,gpu=True)
        cpu.memory.write(TEXTURE_ADDRESS,records([0x80000000,0x80000001]))
        cpu.run(100)
        self.assertEqual(cpu.regs["rax"],1)
        self.assertEqual(cpu.gpu.fence,81)
        self.assertEqual(struct.unpack("<4I",cpu.gpu.present()[:16]),
                         (gray(255),gray(0),gray(127),gray(128)))

    def test_guest_reads_snapshot_then_samples_it_after_depth_change(self):
        offset = 0x10004
        low, high = 0x80000000, 0x80000001
        commands = [14,low,19,0xa5,32,offset,14,high,19,0,
                    36,offset,64,64,512,FORMAT,
                    COMMAND,1,2,low,0,8,0,0,2,1,
                    3,82,0xffffffff]
        cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,gpu=True)
        cpu.run(100)
        self.assertEqual(cpu.regs["rax"],1)
        self.assertEqual(cpu.gpu.fence,82)
        self.assertEqual(cpu.gpu.present()[:8],b"\xff"*8)
        self.assertEqual(cpu.memory.read(VRAM_BASE+offset,8),struct.pack("<II",low,0xa5))
        self.assertEqual((cpu.gpu.depth[0],cpu.gpu.stencil[0]),(high,0))
