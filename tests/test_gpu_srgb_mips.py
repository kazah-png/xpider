"""Linear-light area reduction of authored packed RGBA8 textures."""
from bisect import bisect_right
from fractions import Fraction
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import (TEXTURE_ADDRESS, TEXTURE_OFFSET, make_gpu_pe,
                            make_memory, write_commands)
from tests.test_gpu_srgb_resolve import LINEAR, THRESHOLDS, equal_bytes
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_DRAW_TEXTURED_QUAD, CMD_END, CMD_FENCE, CMD_GENERATE_TEXTURE_MIPS,
    CMD_GENERATE_TEXTURE_MIPS_SRGB, CMD_SET_TEXTURE_FORMAT_MIPS,
    CMD_SET_TEXTURE_LEVEL, CommandRing, GpuDevice, TEXTURE_RGBA8_SRGB,
    VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu


def reference_chain(base, width, height, levels, srgb=True):
    """Integrate intersections of rational rectangles, independently of implementation."""
    chain = bytearray(base)
    previous = base
    for _ in range(1, levels):
        w, h = max(1, width // 2), max(1, height // 2)
        image = bytearray()
        for y in range(h):
            top, bottom = Fraction(y * height, h), Fraction((y+1) * height, h)
            for x in range(w):
                left, right = Fraction(x * width, w), Fraction((x+1) * width, w)
                totals = [Fraction(0)] * 4
                for sy in range(height):
                    dy = min(bottom, sy+1) - max(top, sy)
                    if dy <= 0:
                        continue
                    for sx in range(width):
                        dx = min(right, sx+1) - max(left, sx)
                        if dx <= 0:
                            continue
                        for c, v in enumerate(previous[(sy*width+sx)*4:(sy*width+sx)*4+4]):
                            totals[c] += (LINEAR[v] if srgb and c < 3 else v) * dx * dy
                mean = [int(t / ((right-left)*(bottom-top)) + Fraction(1, 2)) for t in totals]
                if srgb:
                    mean[:3] = [bisect_right(THRESHOLDS, v) for v in mean[:3]]
                image.extend(mean)
        chain.extend(image)
        previous, width, height = image, w, h
    return bytes(chain)


class SrgbMipTests(unittest.TestCase):
    def test_seeded_full_chains_and_raw_legacy_filter(self):
        random_source = random.Random(0x82C0)
        mem = make_memory()
        gpu = GpuDevice(mem)
        # Odd edges, one-dimensional chains, and partial chains.
        for w in range(1, 10):
            for h in range(1, 10):
                for levels in range(2, max(w, h).bit_length()+1):
                    base = random_source.randbytes(w*h*4)
                    for srgb, generate in ((True, gpu.generate_texture_mips_srgb),
                                           (False, gpu.generate_texture_mips)):
                        expected = reference_chain(base, w, h, levels, srgb)
                        mem.write(TEXTURE_ADDRESS, base + b"!"*(len(expected)-len(base)+4))
                        self.assertTrue(generate(TEXTURE_OFFSET, w, h, levels))
                        equal_bytes(self, mem.read(TEXTURE_ADDRESS, len(expected)+4),
                                    expected + b"!"*4)

    def test_all_constant_codes_and_independent_alpha(self):
        mem = make_memory()
        gpu = GpuDevice(mem)
        # Every encoded byte is constant within one 2x2 block; in each block
        # alpha varies independently (0, 1, 254, 255), including zero alpha.
        base = bytes(v for y in range(32) for x in range(32)
                     for v in (16*(y//2)+x//2, 255-(16*(y//2)+x//2),
                               (16*(y//2)+x//2)^85, (0, 1, 254, 255)[(y%2)*2+x%2]))
        expected = bytes(v for i in range(256) for v in (i,255-i,i^85,128))
        mem.write(TEXTURE_ADDRESS, base + b"!"*len(expected))
        self.assertTrue(gpu.generate_texture_mips_srgb(TEXTURE_OFFSET, 32, 32, 2))
        equal_bytes(self, mem.read(TEXTURE_ADDRESS+len(base), len(expected)), expected)
        mem.write(TEXTURE_ADDRESS, bytes(4)+b"\xff"*4)
        self.assertTrue(gpu.generate_texture_mips_srgb(TEXTURE_OFFSET, 2, 1, 2))
        self.assertEqual(mem.read(TEXTURE_ADDRESS+8, 4), b"\xbc\xbc\xbc\x80")
        self.assertTrue(gpu.generate_texture_mips(TEXTURE_OFFSET, 2, 1, 2))
        self.assertEqual(mem.read(TEXTURE_ADDRESS+8, 4), b"\x80"*4)

    def test_binding_and_draw_state_unchanged_one_write(self):
        mem = make_memory()
        gpu = GpuDevice(mem)
        base = random.Random(0x8282).randbytes(5*7*4)
        expected = reference_chain(base, 5, 7, 3)
        mem.write(TEXTURE_ADDRESS, base+b"!"*(len(expected)-len(base)))
        self.assertTrue(gpu.set_texture_array(TEXTURE_OFFSET, 5, 7, 3, TEXTURE_RGBA8_SRGB, 2))
        self.assertTrue(gpu.set_texture_layer(1))
        self.assertTrue(gpu.set_texture_lod(384))
        selected = (gpu.texture, gpu.texture_format, gpu.texture_layer, gpu.texture_lod_fraction)
        self.assertTrue(gpu.set_color_transfer(1))
        gpu.set_color_mask(0)
        gpu.set_viewport(0,0,0,0)
        gpu.clear_stencil(42)
        gpu.clear_depth(17)
        written = []
        mem.add_write_hook(lambda addr, size: written.append((addr,size)))
        self.assertTrue(gpu.generate_texture_mips_srgb(TEXTURE_OFFSET,5,7,3))
        self.assertEqual(written, [(TEXTURE_ADDRESS+len(base),len(expected)-len(base))])
        equal_bytes(self, mem.read(TEXTURE_ADDRESS,len(expected)), expected)
        self.assertEqual(selected, (gpu.texture, gpu.texture_format, gpu.texture_layer,
                                   gpu.texture_lod_fraction))
        self.assertEqual(gpu.depth,[17]*4096)
        self.assertEqual(gpu.stencil,bytearray([42])*4096)

    def test_exact_span_invalid_and_maximum_chain(self):
        size = sum(max(1,256>>i)**2*4 for i in range(9))
        offset = VRAM_SIZE - size
        color = b"\x01\x89\xfe\x49"
        for length, perms in ((size-1,"rw"),(size,"r"),(size,"w"),(size,"rw")):
            mem = Memory()
            mem.map(VRAM_BASE+offset,length,perms,color*(length//4)+b"!"*(length%4))
            gpu = GpuDevice(mem)
            valid = length == size and perms == "rw"
            self.assertEqual(gpu.generate_texture_mips_srgb(offset,256,256,9),valid)
            if "r" in perms:
                self.assertEqual(mem.read(VRAM_BASE+offset,length),
                                 color*(length//4)+b"!"*(length%4))
        mem = make_memory()
        gpu = GpuDevice(mem)
        mem.write(TEXTURE_ADDRESS,b"!"*84)
        for args in ((TEXTURE_OFFSET,4,4,1),(TEXTURE_OFFSET,4,4,4),
                     (TEXTURE_OFFSET+1,4,4,3),(TEXTURE_OFFSET,0,4,2),
                     (TEXTURE_OFFSET,257,4,2),(TEXTURE_OFFSET,4,4,True),
                     (VRAM_SIZE-80,4,4,3),(0x7fb0,4,4,3),(0x3ff0,2,2,2)):
            self.assertFalse(gpu.generate_texture_mips_srgb(*args),args)
        self.assertTrue(gpu.set_render_target(0x4000))
        self.assertFalse(gpu.generate_texture_mips_srgb(TEXTURE_OFFSET,4,4,3))
        self.assertEqual(mem.read(TEXTURE_ADDRESS,84),b"!"*84)

    def test_truncated_commands_and_wrapped_ring_retry(self):
        mem = make_memory()
        gpu = GpuDevice(mem)
        base = b"\x00\x00\x00\xff"+b"\xff"*4
        mem.write(TEXTURE_ADDRESS,base+b"!!!!")
        words = [CMD_GENERATE_TEXTURE_MIPS_SRGB,TEXTURE_OFFSET,2,1,2]
        address = VRAM_BASE+0x100
        for n in range(1,len(words)):
            write_commands(mem,words[:n],address)
            self.assertEqual(gpu.submit(address,n),0)
            self.assertEqual(mem.read(TEXTURE_ADDRESS,12),base+b"!!!!")
        ring = CommandRing(gpu,address,16)
        ring.read_pointer=ring.write_pointer=14
        for i,word in enumerate(words):
            write_commands(mem,[word if i != 4 else 3],address+(14+i)%16*4)
            ring.write_pointer=(15+i)%16
            self.assertEqual(ring.doorbell(),0)
            self.assertEqual(ring.read_pointer,14)
            self.assertEqual(mem.read(TEXTURE_ADDRESS,12),base+b"!!!!")
        write_commands(mem,[2],address+2*4)
        self.assertEqual(ring.doorbell(),1)
        self.assertEqual(ring.read_pointer,3)
        self.assertEqual(mem.read(TEXTURE_ADDRESS,12),base+b"\xbc\xbc\xbc\xff")

    def test_guest_authored_srgb_and_raw_mips_all_backends(self):
        commands = [CMD_GENERATE_TEXTURE_MIPS_SRGB,TEXTURE_OFFSET,2,1,2,
                    CMD_SET_TEXTURE_FORMAT_MIPS,TEXTURE_OFFSET,2,1,2,TEXTURE_RGBA8_SRGB,
                    CMD_SET_TEXTURE_LEVEL,1,CMD_DRAW_TEXTURED_QUAD,0,0,1,1,
                    CMD_GENERATE_TEXTURE_MIPS,TEXTURE_OFFSET,2,1,2,
                    CMD_DRAW_TEXTURED_QUAD,1,0,1,1,CMD_FENCE,82,CMD_END]
        image = parse_pe(make_gpu_pe(commands))
        for backend in backends():
            cpu = create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.memory.write(TEXTURE_ADDRESS,b"\x00\x00\x00\xff"+b"\xff"*4)
                cpu.run(max_steps=100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,82)
                # The sRGB texture view independently decodes stored bytes to linear RGBA8.
                self.assertEqual(cpu.gpu.pixel(0,0),0xff808080)
                self.assertEqual(cpu.gpu.pixel(1,0),0xff373737)
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()


if __name__ == "__main__":
    unittest.main()
