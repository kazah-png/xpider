"""Broadcast ordinary colour/depth snapshots into explicit synthetic sample planes."""
import random
import struct
import unittest

from tests.test_gpu import write_commands
from tests.test_repeated_device_imports import fixture
from tests.test_gpu_resolve import memory
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_DRAW_MULTISAMPLE_TRIANGLE_Z, CMD_END, CMD_EXPAND_COLOR_RECT as COLOR,
    CMD_EXPAND_DEPTH_STENCIL_RECT as DEPTH, CMD_FENCE, CMD_RESOLVE_COLOR_RECT,
    CMD_RESOLVE_DEPTH_STENCIL, CMD_SET_SCISSOR, CMD_SET_STENCIL_STATE,
    CommandRing, DEPTH_MAX, FRAMEBUFFER_BYTES as C_SIZE,
    DEPTH_STENCIL_READBACK_BYTES as D_SIZE, GpuDevice, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

CS, CD, DS, DD = 0x10000, 0x20000, 0x48000, 0x60000
COMMANDS = VRAM_BASE+0xf0000
PIXELS=64*64


def depth_bytes(rng):
    return b"".join(struct.pack("<II",rng.getrandbits(32),rng.randrange(256)) for _ in range(PIXELS))


def expected(src,dst,samples,unit,sx,sy,dx,dy,w,h):
    result=bytearray(dst)
    for plane in range(samples):
        for y in range(h):
            for x in range(w):
                a=((sy+y)*64+sx+x)*unit
                b=(plane*PIXELS+(dy+y)*64+dx+x)*unit
                result[b:b+unit]=src[a:a+unit]
    return bytes(result)


class ExpansionTests(unittest.TestCase):
    def test_seeded_partial_rectangles_and_draw_state_independence(self):
        rng=random.Random(243129)
        mem=memory();g=GpuDevice(mem)
        g.set_render_target(0x4000);g.set_depth_stencil_attachment(3)
        g.clear_depth(17);g.clear_stencil(42)
        g.set_color_mask(0);g.set_scissor(0,0,0,0);g.set_viewport(0,0,0,0)
        g.set_multisample_coverage(0,1)
        mem.write(VRAM_BASE+0x4000,b"!"*C_SIZE)
        for samples in (2,4,8):
            for unit,src,dst,method in ((4,CS,CD,g.expand_color_rect),(8,DS,DD,g.expand_depth_stencil_rect)):
                size=PIXELS*unit
                original=rng.randbytes(size) if unit==4 else depth_bytes(rng)
                initial=rng.randbytes(samples*size)
                mem.write(VRAM_BASE+src,original)
                mem.write(VRAM_BASE+dst-4,b"head"+initial+b"tail")
                result=initial
                for _ in range(16):
                    w,h=rng.randrange(1,65),rng.randrange(1,65)
                    sx,dx=(rng.randrange(65-w) for _ in range(2))
                    sy,dy=(rng.randrange(65-h) for _ in range(2))
                    self.assertTrue(method(src,dst,samples,sx,sy,dx,dy,w,h))
                    result=expected(original,result,samples,unit,sx,sy,dx,dy,w,h)
                    self.assertEqual(mem.read(VRAM_BASE+dst-4,samples*size+8),b"head"+result+b"tail")
                    self.assertEqual(mem.read(VRAM_BASE+src,size),original)
        self.assertEqual(g.target_offset,0x4000)
        self.assertEqual(mem.read(VRAM_BASE+0x4000,C_SIZE),b"!"*C_SIZE)
        self.assertEqual(g.depth,[17]*PIXELS)
        self.assertEqual(g.stencil,bytearray([42])*PIXELS)
        self.assertEqual(g.sample_mask,0)
        self.assertEqual(g.viewport,(0,0,0,0))

    def test_alias_snapshots_and_last_byte(self):
        rng=random.Random(554)
        mem=memory();g=GpuDevice(mem)
        for unit,method in ((4,g.expand_color_rect),(8,g.expand_depth_stencil_rect)):
            size=PIXELS*unit
            for samples in (2,4,8):
                dest=VRAM_SIZE-samples*size
                for displacement in (0,4,size, (samples-1)*size):
                    src=dest+displacement
                    initial=rng.randbytes(samples*size) if unit==4 else depth_bytes(rng)*samples
                    if unit==8 and displacement==4:
                        # At a half-record alias, both words must fit stencil
                        # constraints for the selected source view.
                        initial=struct.pack("<II",17,42)*PIXELS*samples
                    mem.write(VRAM_BASE+dest,initial)
                    original=initial[displacement:displacement+size]
                    self.assertTrue(method(src,dest,samples,1,2,3,4,57,51))
                    self.assertEqual(mem.read(VRAM_BASE+dest,len(initial)),
                                     expected(original,initial,samples,unit,1,2,3,4,57,51))
        # Display source is a normal RGBA surface; explicit destination
        # does not change the ordinary colour binding.
        mem.write(VRAM_BASE,b"\x01\x02\x03\x04"*PIXELS)
        self.assertTrue(g.expand_color_rect(0,CD,2,0,0,0,0,64,64))
        self.assertEqual(mem.read(VRAM_BASE+CD,2*C_SIZE),b"\x01\x02\x03\x04"*PIXELS*2)

    def test_roundtrip_all_resolve_modes(self):
        rng=random.Random(309)
        mem=memory();g=GpuDevice(mem)
        color=rng.randbytes(C_SIZE);depth=depth_bytes(rng)
        mem.write(VRAM_BASE+CS,color);mem.write(VRAM_BASE+DS,depth)
        for samples in (2,4,8):
            self.assertTrue(g.expand_color_rect(CS,CD,samples,0,0,0,0,64,64))
            self.assertTrue(g.resolve_color_rect(CD,samples,0,0,0,0,64,64))
            self.assertEqual(g.present(),color)
            self.assertTrue(g.resolve_color_rect_srgb(CD,samples,0,0,0,0,64,64))
            self.assertEqual(g.present(),color)
            self.assertTrue(g.expand_depth_stencil_rect(DS,DD,samples,0,0,0,0,64,64))
            for dm in (0,1,2):
                for sm in range(4):
                    self.assertTrue(g.resolve_depth_stencil(DD,samples,DS,dm,sm))
                    self.assertEqual(mem.read(VRAM_BASE+DS,D_SIZE),depth)

    def test_checked_whole_spans_late_record_and_write_only_destination(self):
        mem=memory();g=GpuDevice(mem)
        for method,src,dst,size in ((g.expand_color_rect,CS,CD,C_SIZE),
                                    (g.expand_depth_stencil_rect,DS,DD,D_SIZE)):
            mem.write(VRAM_BASE+dst,b"!"*(2*size))
            for args in ((src+2,dst,2,0,0,0,0,1,1),(src,dst+2,2,0,0,0,0,1,1),
                         (src,dst,3,0,0,0,0,1,1),(src,dst,True,0,0,0,0,1,1),
                         (src,dst,2,64,0,0,0,1,1),(src,dst,2,0,63,0,0,1,2),
                         (src,dst,2,0,0,63,0,2,1),(src,dst,2,0,0,0,0,0,1),
                         (src,dst,2,0,0,0,True,1,1),
                         (VRAM_SIZE-size+4,dst,2,0,0,0,0,1,1),
                         (src,VRAM_SIZE-2*size+4,2,0,0,0,0,1,1)):
                self.assertFalse(method(*args),args)
                self.assertEqual(mem.read(VRAM_BASE+dst,2*size),b"!"*(2*size))
        # Every logical stencil word in the complete source is validated,
        # even outside the selected rectangle.
        mem.write(VRAM_BASE+DS+D_SIZE-4,struct.pack("<I",256))
        self.assertFalse(g.expand_depth_stencil_rect(DS,DD,2,0,0,0,0,1,1))
        self.assertEqual(mem.read(VRAM_BASE+DD,2*D_SIZE),b"!"*(2*D_SIZE))
        self.assertFalse(g.expand_depth_stencil_rect(0,DD,2,0,0,0,0,1,1))
        g.set_render_target(DS)
        self.assertFalse(g.expand_depth_stencil_rect(DS,DD,2,0,0,0,0,1,1))
        g.set_render_target(DD)
        self.assertFalse(g.expand_depth_stencil_rect(DS,DD,2,0,0,0,0,1,1))
        mem=Memory();g=GpuDevice(mem)
        for src,dst,size,method in ((CS,CD,C_SIZE,g.expand_color_rect),
                                    (DS,DD,D_SIZE,g.expand_depth_stencil_rect)):
            mem.map(VRAM_BASE+src,size,"r")
            mem.map(VRAM_BASE+dst,2*size-4,"rw",b"!"*(2*size-4))
            mem.map(VRAM_BASE+dst+2*size-4,4,"r")
            self.assertFalse(method(src,dst,2,0,0,0,0,1,1))
            self.assertEqual(mem.read(VRAM_BASE+dst,2*size-4),b"!"*(2*size-4))
            # A separate write-only extent demonstrates the transfer
            # requires no destination reads; observe only write hooks.
            output=0x38000 if size==C_SIZE else 0x90000
            mem.map(VRAM_BASE+output,2*size,"w")
            writes=[]
            mem.add_write_hook(lambda addr,count,log=writes:log.append((addr,count)))
            self.assertTrue(method(src,output,2,1,2,3,4,2,2))
            unit=size//PIXELS
            self.assertEqual(writes,[(VRAM_BASE+output+i*size+(y*64+3)*unit,2*unit)
                                     for i in range(2) for y in (4,5)])

        # A readable prefix alone is insufficient even when the copied
        # rectangle fits it; complete source-span validation is atomic.
        for unit in (4,8):
            mem=Memory();g=GpuDevice(mem);size=PIXELS*unit
            method=g.expand_color_rect if unit==4 else g.expand_depth_stencil_rect
            mem.map(VRAM_BASE+CS,size-4,"r")
            mem.map(VRAM_BASE+CS+size-4,4,"w")
            mem.map(VRAM_BASE+CD,2*size,"rw",b"!"*(2*size))
            self.assertFalse(method(CS,CD,2,0,0,0,0,1,1))
            self.assertEqual(mem.read(VRAM_BASE+CD,2*size),b"!"*(2*size))

    def test_ring_partial_and_rejected_command(self):
        mem=memory();g=GpuDevice(mem)
        mem.write(VRAM_BASE+CS,b"\x01\x02\x03\x04"*PIXELS)
        raw=[COLOR,CS,CD,2,0,0,0,0,1,1,CMD_FENCE,44]
        ring=CommandRing(g,COMMANDS,32)
        ring.read_pointer=ring.write_pointer=27
        for i,word in enumerate(raw):
            mem.write(COMMANDS+4*((27+i)%32),struct.pack("<I",word))
        ring.write_pointer=(27+9)%32
        self.assertEqual(ring.doorbell(),0);self.assertEqual(ring.read_pointer,27)
        self.assertEqual(mem.read(VRAM_BASE+CD,4),b"\0"*4)
        ring.write_pointer=(27+len(raw))%32
        self.assertEqual(ring.doorbell(),2);self.assertEqual(g.queue_fence(),44)
        self.assertEqual(mem.read(VRAM_BASE+CD+C_SIZE,4),b"\x01\x02\x03\x04")
        bad=[DEPTH,DS,DD,4,0,0,0,0,65,1,CMD_END]
        write_commands(mem,bad,COMMANDS)
        self.assertEqual(g.submit(COMMANDS,len(bad)),0)
        self.assertEqual(mem.read(VRAM_BASE+DD,4*D_SIZE),bytes(4*D_SIZE))

    def test_authored_expanded_data_affects_sample_depth_stencil_and_resolve(self):
        color=0xff112233;draw=0xff445566
        colors=struct.pack("<I",color)*PIXELS
        records=[(200,7)]*PIXELS
        records[0]=(50,7);records[64]=(200,6)
        depth=b"".join(struct.pack("<II",*item) for item in records)
        commands=[COLOR,CS,CD,2,0,0,0,0,64,64,
                  DEPTH,DS,DD,2,0,0,0,0,64,64,CMD_SET_SCISSOR,0,0,2,2,
                  CMD_SET_STENCIL_STATE,1,2,7,255,255,0,0,3,
                  CMD_DRAW_MULTISAMPLE_TRIANGLE_Z,CD,DD,2,0,0,100,8,0,100,0,8,100,draw,
                  CMD_RESOLVE_COLOR_RECT,CD,2,0,0,0,0,2,2,
                  CMD_RESOLVE_DEPTH_STENCIL,DD,2,DS,1,1,CMD_FENCE,63,CMD_END]
        code=bytearray.fromhex("48 83 ec 28 48 b9")
        code.extend(struct.pack("<Q",COMMANDS))
        code.extend(b"\xba"+struct.pack("<I",len(commands)))
        code.extend(bytes.fromhex("45 31 c0 ff 15"))
        code.extend(struct.pack("<i",0x2200-(0x1000+len(code)+4)))
        code.extend(bytes.fromhex("48 83 c4 28 c3"))
        image,_=fixture("gpu.dll",("SubmitCommands",),bytes(code))
        for backend in backends():
            cpu=create_pe_cpu(image,gpu=True,
                              backend=backend,return_from_entry=True)
            try:
                cpu.memory.write(VRAM_BASE+CS,colors);cpu.memory.write(VRAM_BASE+DS,depth)
                write_commands(cpu.memory,commands,COMMANDS)
                cpu.run(1000)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.queue_fence(),63)
                self.assertEqual([cpu.gpu.pixel(x,y) for y in range(2) for x in range(2)],
                                 [color,draw,color,draw])
                for i,want in ((0,(50,7)),(1,(100,8)),(64,(200,6)),(65,(100,8))):
                    self.assertEqual(struct.unpack("<II",cpu.memory.read(VRAM_BASE+DS+i*8,8)),want)
                    for plane in range(2):
                        self.assertEqual(struct.unpack("<II",cpu.memory.read(VRAM_BASE+DD+plane*D_SIZE+i*8,8)),want)
                self.assertEqual(cpu.memory.read(VRAM_BASE+CS,C_SIZE),colors)
                self.assertEqual(cpu.gpu.depth,[DEPTH_MAX]*PIXELS)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
