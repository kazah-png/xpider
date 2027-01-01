"""Numeric stereo plane samples across five additional PCM widths."""
import random
import struct
import unittest

from tests.test_audio import Clock, frames_of
from tests.test_audio_play_regions import descriptor, guest
from tests.test_audio_queued_loops import expected as loop_expected, descriptor as loop_descriptor
from tests.test_audio_loop_formats import guest as loop_guest
from tests.test_audio_source_formats import FORMATS
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.audio import AudioDevice, audio_service_placeholders, audio_services
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

NEW = tuple((suffix, fmt) for suffix, fmt in FORMATS if suffix in
            ("PlanarU8", "PlanarS24", "PlanarS32", "PlanarF32", "PlanarF64"))
MAX = (1 << 64)-1


def options(fmt):
    _, width, encoding, _ = fmt
    return dict(sample_bytes=width, float32=encoding == 3 and width == 4,
                float64=encoding == 3 and width == 8)


def quantize(raw, width, encoding):
    if encoding == 1:
        return (raw[0]-128)*256
    if encoding == 2:
        return int.from_bytes(raw, "little", signed=True)//(1 << (8*width-16))
    value, = struct.unpack("<f" if width == 4 else "<d", raw)
    return max(-32768, min(32767, round(max(-1., min(1., value))*32768)))


class PlanarWidthsTests(unittest.TestCase):
    def test_seeded_distinct_plane_bytes_and_numeric_projection(self):
        rng = random.Random(25317)
        for suffix, fmt in NEW:
            _, width, encoding, _ = fmt
            def sample():
                if encoding != 3:
                    return rng.getrandbits(width*8).to_bytes(width, "little")
                return struct.pack("<f" if width == 4 else "<d", rng.uniform(-1.5, 1.5))
            rows = [(sample(), sample()) for _ in range(4096)]
            if encoding == 3:
                rows += [(struct.pack("<f" if width == 4 else "<d", a),
                          struct.pack("<f" if width == 4 else "<d", b))
                         for a,b in ((-0.,0.), (2**-16,3*2**-16), (-3*2**-16,-2**-16),
                                     (1.,-1.), (1.5,-1.5), (2**-149,-2**-149))]
            planes = tuple(bytearray(b"".join(row[ch] for row in rows)) for ch in range(2))
            c = Clock(); d = AudioDevice(c); v = d.create_voice()
            want = [tuple(quantize(x,width,encoding) for x in row) for row in rows]
            self.assertTrue(d.submit_planar(v, planes, len(rows), tag=MAX, **options(fmt)), suffix)
            self.assertEqual(d.voice_source_formats(v).current, (MAX,len(rows),fmt))
            for plane in planes:
                plane[:] = bytes(len(plane))
            c.set_frames(len(rows)); d.sync()
            self.assertEqual(frames_of(d), want, suffix)
            self.assertEqual(d.completions(v), ((1,MAX,len(rows),len(rows)),))

    def test_checked_total_plane_bounds_and_nonfinite_outside_region(self):
        for suffix, fmt in NEW:
            _, width, encoding, _ = fmt
            c = Clock(); d = AudioDevice(c); v = d.create_voice(); m = Memory()
            self.assertTrue(d.submit(v, bytes(16), 4, tag=11))
            self.assertTrue(d.queue(v, bytes(8), 2, tag=12))
            c.set_frames(1)
            p, q, table, desc = 0x1001, 0x2001, 0x3001, 0x4001
            m.map(p, 3*width, "rw"); m.map(q, 3*width-1, "rw")
            m.map(table,16,"rw"); m.map(desc,48,"rw")
            m.write(table,struct.pack("<2Q",p,q))
            m.write(desc,descriptor(9,fmt,(0,1)))
            api = audio_services(d,m)
            for op in ("Submit","Queue"):
                for ending in ("Buffer","TaggedBuffer"):
                    self.assertEqual(api["audio.dll",op+suffix+ending](v,table,3,9),0)
                self.assertEqual(api["audio.dll",op+"PCMRegion"](v,table,3,desc),0)
                self.assertEqual(d.rendered,0)
            m.write(table,struct.pack("<2Q",p,p))
            for action in (d.submit_planar,d.queue_planar):
                self.assertFalse(action(v,(bytes(3*width),)*5,3,**options(fmt)))
                self.assertFalse(action(v,(bytes(3*width),bytes(3*width-1)),3,**options(fmt)))
            if encoding == 3:
                code = "<f" if width == 4 else "<d"
                for bad in (float("nan"),float("inf"),-float("inf")):
                    m.write(p+2*width,struct.pack(code,bad))
                    for op in ("Submit","Queue"):
                        self.assertEqual(api["audio.dll",op+"PCMRegion"](v,table,3,desc),0)
                        self.assertEqual(api["audio.dll",op+suffix+"TaggedBuffer"](v,table,3,9),0)
                    self.assertEqual(d.rendered,0)
            self.assertEqual(d.voices[v].tag,11)
            self.assertEqual(d.voices[v].pending[0][2],12)
            m.write(p,bytes(3*width))
            self.assertEqual(api["audio.dll","SubmitPCMRegion"](v,table,3,desc),1)
            self.assertEqual(d.voice_source_formats(v).current,(9,1,fmt))

    def test_authored_region_imports_with_every_new_planar_format(self):
        image = guest()
        for backend in backends():
            for _, fmt in NEW:
                cpu = create_pe_cpu(image, return_from_entry=True, audio=True,
                                    services=audio_service_placeholders(), backend=backend)
                try:
                    cpu.memory.write(IMAGE_BASE+0x3100,bytes(24))
                    cpu.memory.write(IMAGE_BASE+0x3120,struct.pack("<2Q",IMAGE_BASE+0x3100,IMAGE_BASE+0x3100))
                    cpu.memory.write(IMAGE_BASE+0x3130,descriptor(7,(2,4,3,1),(1,3),(0,2,1)))
                    cpu.memory.write(IMAGE_BASE+0x3160,descriptor(8,fmt,(0,1)))
                    cpu.memory.write(IMAGE_BASE+0x31b0,descriptor(MAX,(2,4,3,1),(2,3)))
                    cpu.run(10000)
                    self.assertEqual(struct.unpack("<6I",cpu.memory.read(IMAGE_BASE+0x3190,24)),(1,)*6)
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3000,128),
                                     loop_expected((7,2,(0,2,1)),((8,1,None),)))
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3080,128),loop_expected((MAX,1,None)))
                finally:
                    if cpu.native_runner is not None:
                        cpu.native_runner.close()

    def test_named_looped_planar_imports_on_all_engines(self):
        for suffix, _ in NEW:
            image = loop_guest(suffix)
            with self.assertRaises(PEExecutionError):
                create_pe_cpu(image, return_from_entry=True)
            for backend in backends():
                cpu = create_pe_cpu(image, return_from_entry=True, audio=True,
                                    services=audio_service_placeholders(), backend=backend)
                try:
                    cpu.memory.write(IMAGE_BASE+0x3100, bytes(16))
                    cpu.memory.write(IMAGE_BASE+0x3110, struct.pack(
                        "<2Q", IMAGE_BASE+0x3100, IMAGE_BASE+0x3100))
                    for addr,tag,plan in ((0x3120,7,(0,1,2)),(0x3138,8,(1,2,3)),(0x3150,MAX,(0,2,4))):
                        cpu.memory.write(IMAGE_BASE+addr,loop_descriptor(tag,plan))
                    cpu.run(10000)
                    self.assertEqual(struct.unpack("<6I",cpu.memory.read(IMAGE_BASE+0x3180,24)),(1,)*6)
                    for addr in (0x3000,0x3080):
                        self.assertEqual(cpu.memory.read(IMAGE_BASE+addr,128),
                                         loop_expected((MAX,2,(0,2,4))))
                finally:
                    if cpu.native_runner is not None:
                        cpu.native_runner.close()
