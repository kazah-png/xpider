"""Translated untextured affine instances share explicit sample attachments."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands
from tests.test_gpu_multisample_depth import DS, DS_SIZE, PIXELS
from tests.test_gpu_multisample_indexed import CASES, index_bytes, surfaces
from tests.test_gpu_multisample_shaded import VERTICES, configure, vertex_bytes
from tests.test_gpu_multisample_texture import COMMANDS, INDEX, VERT
from tests.test_gpu_resolve import SIZE, SOURCE, memory
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_CLEAR_MULTISAMPLE_DEPTH_STENCIL, CMD_DRAW_MULTISAMPLE_SHADED_INSTANCED,
    CMD_END, CMD_FENCE, CMD_RESOLVE_COLOR_RECT, CMD_SET_INDEX_FORMAT,
    CommandRing, DEPTH_MAX, GpuDevice, MAX_MULTISAMPLE_INDICES,
    TOPOLOGY_LINES, TOPOLOGY_POINTS, TOPOLOGY_LINE_STRIP, TOPOLOGY_STRIP,
    TOPOLOGY_TRIANGLES, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

INST = 0x1a000


def instance_bytes(instances):
    return b"".join(struct.pack("<ii", *v) for v in instances)


class ShadedInstanceTests(unittest.TestCase):
    def test_seeded_batches_match_separate_translated_triangles(self):
        rng = random.Random(73183)
        case = 0
        for samples in (2, 4, 8):
            for width in (2, 4):
                for mode, logical, triangles in CASES:
                    for base in (-2, 2):
                        verts = VERTICES if case % 2 == 0 else VERTICES[::-1]
                        prefix = (verts[0],) * max(base, 0)
                        indices = tuple(None if i is None else i+max(-base, 0) for i in logical)
                        moves = ((-1, 1), (2, -1), (1, 0))
                        initial = rng.randbytes(samples*SIZE)
                        depth = b"".join(struct.pack("<II", rng.randrange(256), rng.randrange(256))
                                         for _ in range(samples*PIXELS))
                        mem, ref_mem = memory(), memory()
                        gpu, ref = GpuDevice(mem), GpuDevice(ref_mem)
                        for m, g in ((mem, gpu), (ref_mem, ref)):
                            m.write(VRAM_BASE+SOURCE, initial)
                            m.write(VRAM_BASE+DS, depth)
                            configure(g, case)
                            self.assertTrue(g.set_multisample_coverage((0xff, 0x55, 0xaa)[case%3],
                                                                       case%2))
                            self.assertTrue(g.set_texture(SOURCE, 1, 1))
                        mem.write(VRAM_BASE+VERT, vertex_bytes(prefix+verts))
                        mem.write(VRAM_BASE+INDEX+1, index_bytes(indices, width))
                        mem.write(VRAM_BASE+INST+1, instance_bytes(moves))
                        self.assertTrue(gpu.set_index_format(width))
                        self.assertTrue(gpu.set_base_vertex(base & 0xffffffff))
                        self.assertTrue(gpu.set_primitive_topology(mode, int(mode!=TOPOLOGY_TRIANGLES)))
                        flat = tuple(i for tri in triangles for i in tri)
                        ref_mem.write(VRAM_BASE+INDEX, index_bytes(flat, 4))
                        for dx, dy in moves:
                            ref_mem.write(VRAM_BASE+VERT, vertex_bytes(
                                tuple((x+dx,y+dy,z,c) for x,y,z,c in verts)))
                            self.assertTrue(ref.draw_multisample_shaded_indexed(
                                SOURCE, DS, samples, VERT, INDEX, len(flat)))
                        self.assertTrue(gpu.draw_multisample_shaded_instanced(
                            SOURCE, DS, samples, VERT, INDEX+1, len(indices), INST+1, len(moves)))
                        self.assertEqual(surfaces(mem,samples), surfaces(ref_mem,samples),
                                         (samples,width,mode,base))
                        self.assertEqual(gpu.present(), bytes(SIZE))
                        self.assertEqual(gpu.depth, [DEPTH_MAX]*PIXELS)
                        self.assertEqual(gpu.stencil, bytearray(PIXELS))
                        case += 1
        self.assertEqual(case, 36)

    def test_aliased_instance_table_and_ordered_stencil(self):
        mem = memory(); gpu = GpuDevice(mem)
        verts = ((0,0,5,0xff3c2814),(3,0,5,0xff3c2814),(0,3,5,0xff3c2814))
        mem.write(VRAM_BASE+SOURCE, vertex_bytes(verts))
        mem.write(VRAM_BASE+SOURCE+256, index_bytes((0,1,2),4))
        mem.write(VRAM_BASE+SOURCE+512, instance_bytes(((0,0),(0,0),(1,0))))
        self.assertTrue(gpu.set_texture(SOURCE,1,1))
        self.assertTrue(gpu.set_blend(2))
        self.assertTrue(gpu.set_stencil_state(1,7,0,255,255,0,4,3))
        self.assertTrue(gpu.set_depth_state(7,1))
        self.assertTrue(gpu.clear_multisample_depth_stencil(DS,4,DEPTH_MAX,5))
        initial = mem.read(VRAM_BASE+SOURCE,4*SIZE)
        self.assertTrue(gpu.draw_multisample_shaded_instanced(
            SOURCE,DS,4,SOURCE,SOURCE+256,3,SOURCE+512,3))
        for plane in range(4):
            prior = initial[plane*SIZE:plane*SIZE+4]
            expected = bytes(min(255,a+2*b) for a,b in zip(prior,(20,40,60,255)))
            self.assertEqual(mem.read(VRAM_BASE+SOURCE+plane*SIZE,4),expected)
            self.assertEqual(mem.read(VRAM_BASE+DS+plane*DS_SIZE,8),struct.pack("<II",5,7))

    def test_late_invalid_translation_and_stencil_leave_both_outputs(self):
        mem = memory(); gpu = GpuDevice(mem)
        self.assertTrue(gpu.clear_multisample_depth_stencil(DS,2,DEPTH_MAX,0))
        mem.write(VRAM_BASE+VERT,vertex_bytes(VERTICES))
        mem.write(VRAM_BASE+INDEX,index_bytes((0,1,2,2,1,4),4))
        mem.write(VRAM_BASE+INST,instance_bytes(((0,0),(0x7fffffff,0))))
        args = [SOURCE,DS,2,VERT,INDEX,6,INST,2]
        before = surfaces(mem,2)
        def rejects(values):
            self.assertFalse(gpu.draw_multisample_shaded_instanced(*values))
            self.assertEqual(surfaces(mem,2),before)
        rejects(args)
        mem.write(VRAM_BASE+INST,instance_bytes(((0,0),(0,0))))
        for position, values in ((0,(DS,SOURCE+1)),(1,(SOURCE,DS+1)),(2,(3,True)),
                                 (3,(VERT+1,VRAM_SIZE)),(4,(VRAM_SIZE-23,)),
                                 (5,(0,True,5,MAX_MULTISAMPLE_INDICES//2+1)),(6,(-1,VRAM_SIZE-15)),(7,(0,True,65))):
            for value in values:
                bad = list(args); bad[position] = value; rejects(bad)
        for mode in (TOPOLOGY_POINTS,TOPOLOGY_LINES,TOPOLOGY_LINE_STRIP):
            self.assertTrue(gpu.set_primitive_topology(mode,0)); rejects(args)
        self.assertTrue(gpu.set_primitive_topology(TOPOLOGY_TRIANGLES,0))
        # Unreferenced vertices in the loaded prefix must fit too.
        verts=((0,0,0,0),(-0x80000000,0,0,0),(1,0,0,0),(0,1,0,0))
        mem.write(VRAM_BASE+VERT,vertex_bytes(verts))
        mem.write(VRAM_BASE+INDEX,index_bytes((0,2,3,3,2,0),4))
        mem.write(VRAM_BASE+INST,instance_bytes(((0,0),(-1,0))))
        rejects(args)
        mem.write(VRAM_BASE+VERT,vertex_bytes(VERTICES))
        mem.write(VRAM_BASE+INST,instance_bytes(((0,0),(0,0))))
        mem.write(VRAM_BASE+DS+2*DS_SIZE-4,struct.pack("<I",256))
        before=surfaces(mem,2); rejects(args)

    def test_full_table_exact_span_and_restart_budget(self):
        mem=Memory(); mem.map(VRAM_BASE,SIZE,"rw")
        mem.map(VRAM_BASE+SOURCE,2*SIZE,"rw"); mem.map(VRAM_BASE+DS,2*DS_SIZE,"rw")
        mem.map(VRAM_BASE+INDEX,10,"r",b"\xff"*10)
        raw=instance_bytes(tuple((i,-i) for i in range(64)))
        mem.map(VRAM_BASE+INST,len(raw)-1,"r",raw[:-1])
        gpu=GpuDevice(mem)
        self.assertTrue(gpu.set_index_format(2))
        self.assertTrue(gpu.set_primitive_topology(TOPOLOGY_STRIP,1))
        self.assertTrue(gpu.clear_multisample_depth_stencil(DS,2,DEPTH_MAX,0))
        before=surfaces(mem,2)
        args=(SOURCE,DS,2,VRAM_SIZE-4,INDEX,4,INST,64)
        self.assertFalse(gpu.draw_multisample_shaded_instanced(*args))
        mem.unmap(VRAM_BASE+INST,len(raw)-1)
        mem.map(VRAM_BASE+INST,len(raw),"r",raw)
        self.assertTrue(gpu.draw_multisample_shaded_instanced(*args))
        self.assertFalse(gpu.draw_multisample_shaded_instanced(
            SOURCE,DS,2,VRAM_SIZE-4,INDEX,5,INST,64))
        self.assertEqual(surfaces(mem,2),before)

    def test_wrapped_ring_waits_for_and_consumes_complete_packet(self):
        mem=memory(); gpu=GpuDevice(mem)
        self.assertTrue(gpu.clear_multisample_depth_stencil(DS,2,DEPTH_MAX,0))
        mem.write(VRAM_BASE+VERT,vertex_bytes(VERTICES[:3]))
        mem.write(VRAM_BASE+INDEX,index_bytes((0,1,2),4))
        mem.write(VRAM_BASE+INST,instance_bytes(((0,0),(1,0))))
        packet=[CMD_DRAW_MULTISAMPLE_SHADED_INSTANCED,SOURCE,DS,2,VERT,INDEX,3,INST,2]
        ring=CommandRing(gpu,COMMANDS,16)
        ring.read_pointer=ring.write_pointer=12
        before=surfaces(mem,2)
        for i, word in enumerate(packet):
            write_commands(mem,[word],COMMANDS+((12+i)%16)*4)
            ring.write_pointer=(13+i)%16
            self.assertEqual(ring.doorbell(),int(i==8))
            if i<8:self.assertEqual(surfaces(mem,2),before)
        self.assertEqual(ring.read_pointer,5)
        self.assertNotEqual(surfaces(mem,2),before)

    def test_guest_two_translated_triangles_resolve_all_engines(self):
        verts=((0,0,2,0xff0000ff),(1,0,2,0xff0000ff),(0,1,2,0xff0000ff))
        packet=[CMD_CLEAR_MULTISAMPLE_DEPTH_STENCIL,DS,4,DEPTH_MAX,0,
                CMD_SET_INDEX_FORMAT,2,CMD_DRAW_MULTISAMPLE_SHADED_INSTANCED,
                SOURCE,DS,4,VERT,INDEX,3,INST,2,
                CMD_RESOLVE_COLOR_RECT,SOURCE,4,0,0,8,9,3,1,CMD_FENCE,73,CMD_END]
        image=parse_pe(make_gpu_pe(packet))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.memory.write(VRAM_BASE+VERT,vertex_bytes(verts))
                cpu.memory.write(VRAM_BASE+INDEX,index_bytes((0,1,2),2))
                cpu.memory.write(VRAM_BASE+INST,instance_bytes(((0,0),(2,0))))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.gpu.fence,73)
                self.assertEqual([cpu.gpu.pixel(x,9) for x in range(8,11)],
                                 [0x40000040,0,0x40000040])
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()
