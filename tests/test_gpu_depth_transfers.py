"""Checked bidirectional rectangular D32/S8 transfers for private attachments."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands
from tests.test_gpu_resolve import memory, SIZE, SOURCE, DEST, COMMANDS
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (GpuDevice, CommandRing, DEPTH_MAX, VRAM_BASE, VRAM_SIZE,
                            CMD_UPLOAD_DEPTH_STENCIL_RECT, CMD_DOWNLOAD_DEPTH_STENCIL_RECT,
                            CMD_SET_DEPTH_STENCIL_ATTACHMENT, CMD_SET_SCISSOR,
                            CMD_SET_DEPTH_STATE, CMD_SET_STENCIL_STATE,
                            CMD_DRAW_TRIANGLE_Z,CMD_FENCE,CMD_END)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

UP, DOWN=CMD_UPLOAD_DEPTH_STENCIL_RECT,CMD_DOWNLOAD_DEPTH_STENCIL_RECT
PIXELS=64*64


def records(values,width,height,pitch,pad=b"!"):
    raw=bytearray(pad*((height-1)*pitch+width*8))
    for y in range(height):
        for x in range(width):
            struct.pack_into("<II",raw,y*pitch+x*8,*values[y*width+x])
    return bytes(raw)


class DepthTransfers(unittest.TestCase):
    def test_seeded_four_attachment_rectangle_ledger(self):
        rng=random.Random(63111)
        mem=memory()
        gpu=GpuDevice(mem)
        expected=[[(DEPTH_MAX,0)]*PIXELS for _ in range(4)]
        self.assertTrue(gpu.set_render_target(0x4000))
        mem.write(VRAM_BASE+0x4000,b"z"*SIZE)
        gpu.set_color_mask(0)
        gpu.set_scissor(0,0,0,0)
        gpu.set_viewport(0,0,0,0)
        gpu.set_depth_state(0,0)
        gpu.set_stencil_state(1,0,3,0,0,3,3,3)
        for i in range(160):
            slot=rng.randrange(4)
            self.assertTrue(gpu.set_depth_stencil_attachment(slot))
            w,h=(64,64) if i<4 else (rng.randrange(1,33),rng.randrange(1,33))
            x,y=rng.randrange(65-w),rng.randrange(65-h)
            pitch=w*8+rng.randrange(32)*4
            aspect=rng.randrange(1,4)
            data=[(rng.choice((0,0x80000000,DEPTH_MAX,rng.getrandbits(32))),rng.randrange(256))
                  for _ in range(w*h)]
            src=records(data,w,h,pitch)
            mem.write(VRAM_BASE+SOURCE-4,b"!!!!"+src+b"!!!!")
            self.assertTrue(gpu.upload_depth_stencil_rect(SOURCE,pitch,x,y,w,h,aspect))
            for row in range(h):
                for col in range(w):
                    index=(y+row)*64+x+col
                    old=expected[slot][index]
                    new=data[row*w+col]
                    expected[slot][index]=(new[0] if aspect&1 else old[0],
                                           new[1] if aspect&2 else old[1])
            self.assertEqual(list(zip(gpu.depth,gpu.stencil)),expected[slot])
            self.assertEqual(mem.read(VRAM_BASE+SOURCE-4,len(src)+8),b"!!!!"+src+b"!!!!")
            pw,ph=rng.randrange(1,65),rng.randrange(1,65)
            px,py=rng.randrange(65-pw),rng.randrange(65-ph)
            dp=pw*8+rng.randrange(32)*4
            subset=[expected[slot][(py+row)*64+px+col] for row in range(ph) for col in range(pw)]
            want=records(subset,pw,ph,dp,pad=b"?")
            mem.write(VRAM_BASE+DEST-4,b"?"*(len(want)+8))
            self.assertTrue(gpu.download_depth_stencil_rect(DEST,dp,px,py,pw,ph))
            self.assertEqual(mem.read(VRAM_BASE+DEST-4,len(want)+8),b"????"+want+b"????")
        for slot in range(4):
            self.assertTrue(gpu.set_depth_stencil_attachment(slot))
            self.assertEqual(list(zip(gpu.depth,gpu.stencil)),expected[slot])
        self.assertEqual(mem.read(VRAM_BASE+0x4000,SIZE),b"z"*SIZE)
        self.assertEqual(gpu.viewport,(0,0,0,0))
        self.assertEqual(gpu.scissor,(0,0,0,0))

    def test_complete_span_checks_and_late_record_rejection(self):
        mem=memory()
        gpu=GpuDevice(mem)
        gpu.clear_depth(17)
        gpu.clear_stencil(42)
        src=records([(i,i) for i in range(6)],3,2,32)
        mem.write(VRAM_BASE+SOURCE,src)
        mem.write(VRAM_BASE+DEST,b"?"*len(src))
        for args in ((SOURCE,20,0,0,3,2),(SOURCE,26,0,0,3,2),(SOURCE,32,62,0,3,2),
                     (SOURCE,32,0,63,3,2),(SOURCE,32,-1,0,3,2),(SOURCE,32,0,0,0,2),
                     (SOURCE,32,0,0,3,0),(SOURCE+2,32,0,0,3,2),(SOURCE,32,True,0,3,2),
                     (SOURCE,VRAM_SIZE+4,0,0,3,2),(0,32,0,0,3,2),
                     (VRAM_SIZE-len(src)+4,32,0,0,3,2)):
            self.assertFalse(gpu.upload_depth_stencil_rect(*args,3),args)
            self.assertFalse(gpu.download_depth_stencil_rect(*args),args)
        for aspect in (0,4,255,True,-1):
            self.assertFalse(gpu.upload_depth_stencil_rect(SOURCE,32,0,0,3,2,aspect))
        self.assertTrue(gpu.set_render_target(SOURCE))
        self.assertFalse(gpu.upload_depth_stencil_rect(SOURCE,32,0,0,3,2,3))
        self.assertTrue(gpu.set_render_target(DEST))
        self.assertFalse(gpu.download_depth_stencil_rect(DEST,32,0,0,3,2))
        gpu.set_render_target(0)
        # Invalid high word in last logical record, even on depth-only load.
        mem.write(VRAM_BASE+SOURCE+len(src)-4,struct.pack("<I",256))
        for aspect in (1,2,3):
            self.assertFalse(gpu.upload_depth_stencil_rect(SOURCE,32,0,0,3,2,aspect))
            self.assertEqual(gpu.depth,[17]*PIXELS)
            self.assertEqual(gpu.stencil,bytearray([42])*PIXELS)
        self.assertEqual(mem.read(VRAM_BASE+DEST,len(src)),b"?"*len(src))
        # Last valid byte may end exactly at VRAM end, with no trailing padding.
        last=VRAM_SIZE-len(src)
        mem.write(VRAM_BASE+last,src)
        self.assertTrue(gpu.upload_depth_stencil_rect(last,32,61,62,3,2,3))
        mem.write(VRAM_BASE+last,b"!"*len(src))
        self.assertTrue(gpu.download_depth_stencil_rect(last,32,61,62,3,2))
        self.assertEqual(mem.read(VRAM_BASE+last,len(src)),src)

    def test_missing_late_row_read_only_and_write_only_regions(self):
        mem=Memory()
        mem.map(VRAM_BASE,SIZE,"rw")
        src=records([(i,i) for i in range(6)],3,2,32)
        mem.map(VRAM_BASE+SOURCE,len(src)-4,"rw",src[:-4])
        mem.map(VRAM_BASE+SOURCE+len(src)-4,4,"rw",src[-4:])
        mem.map(VRAM_BASE+DEST,len(src),"r",src)
        writable=DEST+0x1000
        mem.map(VRAM_BASE+writable,len(src),"w")
        gpu=GpuDevice(mem)
        self.assertFalse(gpu.upload_depth_stencil_rect(SOURCE,32,0,0,3,2,3))
        self.assertFalse(gpu.download_depth_stencil_rect(SOURCE,32,0,0,3,2))
        self.assertFalse(gpu.download_depth_stencil_rect(DEST,32,0,0,3,2))
        self.assertFalse(gpu.upload_depth_stencil_rect(writable,32,0,0,3,2,3))
        self.assertEqual(gpu.depth,[DEPTH_MAX]*PIXELS)
        self.assertTrue(gpu.upload_depth_stencil_rect(DEST,32,0,0,3,2,3))
        # Write-only destination is enough: padding is never read or overwritten.
        writes=[]
        mem.add_write_hook(lambda addr,size:writes.append((addr,size)))
        self.assertTrue(gpu.download_depth_stencil_rect(writable,32,0,0,3,2))
        self.assertEqual(writes,[(VRAM_BASE+writable,24),(VRAM_BASE+writable+32,24)])

    def test_command_buffer_and_wrapping_partial_ring(self):
        mem=memory()
        gpu=GpuDevice(mem)
        raw=records([(5,6),(7,8),(9,10),(11,12)],2,2,24)
        mem.write(VRAM_BASE+SOURCE,raw)
        mem.write(VRAM_BASE+DEST,b"!"*len(raw))
        command=[UP,SOURCE,24,1,1,2,2,3,DOWN,DEST,24,1,1,2,2,CMD_FENCE,47,CMD_END]
        write_commands(mem,command,COMMANDS)
        self.assertEqual(gpu.submit(COMMANDS,len(command)),1)
        self.assertEqual(gpu.queue_fence(),47)
        self.assertEqual(mem.read(VRAM_BASE+DEST,len(raw)),raw)
        gpu.clear_depth(DEPTH_MAX)
        gpu.clear_stencil(0)
        ring=CommandRing(gpu,COMMANDS,32)
        ring.read_pointer=ring.write_pointer=29
        for i,word in enumerate(command[:-1]):
            mem.write(COMMANDS+4*((29+i)%32),struct.pack("<I",word))
        ring.write_pointer=(29+4)%32
        self.assertEqual(ring.doorbell(),0)
        self.assertEqual(ring.read_pointer,29)
        self.assertEqual(gpu.depth,[DEPTH_MAX]*PIXELS)
        ring.write_pointer=(29+len(command)-1)%32
        self.assertEqual(ring.doorbell(),3)
        self.assertEqual(ring.pending(),0)
        self.assertEqual(mem.read(VRAM_BASE+DEST,len(raw)),raw)
        self.assertEqual(gpu.depth[65],5)
        # Invalid aspect stops consumption at the first command.
        gpu.clear_depth(DEPTH_MAX)
        bad=[UP,SOURCE,24,0,0,2,2,4]
        write_commands(mem,bad+[CMD_END],COMMANDS)
        self.assertEqual(gpu.submit(COMMANDS,len(bad)+1),0)
        self.assertEqual(gpu.depth,[DEPTH_MAX]*PIXELS)

    def test_resolved_sample_data_reloads_at_different_attachment_position(self):
        mem=memory()
        gpu=GpuDevice(mem)
        first=[(i*3,11) for i in range(PIXELS)]
        second=[(i,22) for i in range(PIXELS)]
        raw=records(first,64,64,512)+records(second,64,64,512)
        mem.write(VRAM_BASE+SOURCE,raw)
        # MIN and matching-stencil select the second sample except for the
        # exact zero-depth tie, which selects the first sample.
        self.assertTrue(gpu.resolve_depth_stencil(SOURCE,2,DEST,1,1))
        self.assertTrue(gpu.set_depth_stencil_attachment(3))
        self.assertTrue(gpu.upload_depth_stencil_rect(DEST,512,7,9,3,2,3))
        expected=[(0,11),(1,22),(2,22),(64,22),(65,22),(66,22)]
        for y in range(2):
            start=(9+y)*64+7
            self.assertEqual(list(zip(gpu.depth[start:start+3],gpu.stencil[start:start+3])),
                             expected[y*3:y*3+3])
        mem.write(VRAM_BASE+DEST,b"!"*(64*64*8))
        self.assertTrue(gpu.download_depth_stencil_rect(DEST,24,7,9,3,2))
        self.assertEqual(mem.read(VRAM_BASE+DEST,48),records(expected,3,2,24))
        self.assertEqual(mem.read(VRAM_BASE+SOURCE,len(raw)),raw)

    def test_authored_guest_loaded_depth_and_stencil_drive_fragments(self):
        raw=records([(50,7),(200,7),(200,6),(200,7)],2,2,24)
        expected=records([(50,7),(100,8),(200,6),(100,8)],2,2,24)
        color=0xff123456
        commands=[CMD_SET_DEPTH_STENCIL_ATTACHMENT,1,UP,SOURCE,24,0,0,2,2,3,
                  CMD_SET_SCISSOR,0,0,2,2,CMD_SET_DEPTH_STATE,1,1,
                  CMD_SET_STENCIL_STATE,1,2,7,255,255,0,0,3,
                  CMD_DRAW_TRIANGLE_Z,0,0,100,8,0,100,0,8,100,color,
                  DOWN,DEST,24,0,0,2,2,CMD_FENCE,99,CMD_END]
        for backend in backends():
            cpu=create_pe_cpu(parse_pe(make_gpu_pe(commands)),gpu=True,
                              backend=backend,return_from_entry=True)
            try:
                cpu.memory.write(VRAM_BASE+SOURCE,raw)
                cpu.memory.write(VRAM_BASE+DEST,b"!"*len(raw))
                cpu.run(1000)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.queue_fence(),99)
                self.assertEqual(cpu.memory.read(VRAM_BASE+DEST,len(raw)),expected)
                self.assertEqual([cpu.gpu.pixel(x,y) for y in range(2) for x in range(2)],
                                 [0,color,0,color])
                self.assertEqual(cpu.memory.read(VRAM_BASE+SOURCE,len(raw)),raw)
                self.assertTrue(cpu.gpu.set_depth_stencil_attachment(0))
                self.assertEqual(cpu.gpu.depth,[DEPTH_MAX]*PIXELS)
                self.assertEqual(cpu.gpu.stencil,bytearray(PIXELS))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
