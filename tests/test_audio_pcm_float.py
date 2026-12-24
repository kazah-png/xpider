"""Little-endian binary32 PCM is quantized once at buffer submission."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_audio import Clock, frames_of
from tests.test_audio_pcm8 import make_guest, LAYOUT
from xpider_emu import codegen
from xpider_emu.audio import (AudioDevice, audio_service_placeholders, audio_services,
                              MAX_BUFFER_FRAMES, MAX_PENDING_BUFFERS)
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError


def pack(values):
    return struct.pack(f"<{len(values)}I", *values)


def fp(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def ref(bits):
    # Decode IEEE-754 fields directly, then round the exact scaled ratio.
    exponent = bits >> 23 & 255
    mantissa = bits & 0x7fffff
    assert exponent != 255
    if exponent:
        mantissa |= 1 << 23
    power = max(exponent, 1)-127-23+15
    if power >= 0:
        q = mantissa << power
    else:
        denominator = 1 << -power
        q, r = divmod(mantissa, denominator)
        q += int(2*r > denominator or (2*r == denominator and q % 2))
    q = -q if bits >> 31 else q
    return min(32767, max(-32768, q))


class FloatPcmTests(unittest.TestCase):
    def make(self):
        clock = Clock()
        device = AudioDevice(clock)
        return device, clock, device.create_voice()

    def test_exact_f32_fields_and_rounding_boundaries(self):
        rng = random.Random(0xF3216)
        values = [sign | (exponent << 23) | mantissa
                  for sign in (0, 1 << 31) for exponent in range(255)
                  for mantissa in (0, 1, 0x3fffff, 0x400000, 0x7fffff)]
        # The binary32 immediately below, at and above representative
        # s16 half-step boundaries, including negative values and clipping.
        for level in (0, 1, 2, 127, 128, 16383, 16384, 32766, 32767, 32768):
            bits = fp((level+0.5)/32768)
            values.extend(v | sign for sign in (0, 1 << 31)
                          for v in (bits-1, bits, bits+1))
        values += [v for _ in range(8192) if ((v := rng.getrandbits(32)) >> 23 & 255) != 255]
        for channels in (1, 2):
            device, clock, voice = self.make()
            samples = values if channels == 1 else [v for a in values for v in (a, a ^ 1 << 31)]
            source = bytearray(pack(samples))
            self.assertTrue(device.submit(voice, source, len(values), channels=channels,
                                          sample_bytes=4, float32=True))
            source[:] = bytes(len(source))
            clock.set_frames(len(values)+1)
            device.sync()
            expected = [(ref(a), ref(a if channels == 1 else a ^ 1 << 31)) for a in values]
            self.assertEqual(frames_of(device), expected+[(0, 0)])
            self.assertEqual(device.state(voice)[-2:], (len(values), 1))

    def test_every_s16_half_step_ties_to_even(self):
        device, clock, voice = self.make()
        samples = [v for code in range(32768)
                   for v in (fp((code+0.5)/32768), fp(-(code+0.5)/32768))]
        self.assertTrue(device.submit(voice, pack(samples), 32768,
                                      sample_bytes=4, float32=True))
        clock.set_frames(32768)
        device.sync()
        expected = [(min(32767, code+(code % 2)), -(code+(code % 2)))
                    for code in range(32768)]
        self.assertEqual(frames_of(device), expected)

    def test_mixed_format_queue_with_fractional_interpolation(self):
        device, clock, voice = self.make()
        device.set_sample_rate(voice, 24000)
        device.set_resampling_mode(voice, 1)
        self.assertTrue(device.submit(voice, pack([fp(4/32768)]), 1, channels=1,
                                      sample_bytes=4, float32=True, tag=1))
        self.assertTrue(device.queue(voice, struct.pack("<hh", 8, -8), 1, tag=2))
        self.assertTrue(device.queue(voice, pack([fp(-4/32768), fp(4/32768)]),
                                     1, sample_bytes=4, float32=True, tag=3))
        self.assertTrue(device.queue(voice, b"\x80", 1, channels=1, sample_bytes=1, tag=4))
        clock.set_frames(9)
        device.sync()
        self.assertEqual(frames_of(device), [(4,4),(6,-2),(8,-8),(2,-2),
                                             (-4,4),(-2,2),(0,0),(0,0),(0,0)])
        self.assertEqual(device.state(voice)[-2:], (4,4))
        events = []
        while device.read_completion(voice, events.append):
            pass
        self.assertEqual([entry[1:3] for entry in events], [(1,2),(2,4),(3,6),(4,8)])

    def test_nonfinite_or_malformed_source_rejected_before_sync(self):
        device, clock, voice = self.make()
        self.assertTrue(device.submit(voice, struct.pack("<hh", 1, -1), 1))
        self.assertTrue(device.queue(voice, struct.pack("<hh", 2, -2), 1))
        original = device.voices[voice]
        before = (original.pcm, tuple(original.pending), original.position, original.active)
        clock.set_frames(3)
        for func in (device.submit, device.queue):
            for bad in (0x7f800000, 0xff800000, 0x7fc00000, 0xffc00001,
                        0x7f800001, 0xffbfffff):
                self.assertFalse(func(voice, pack([fp(0.5), bad]), 1,
                                      sample_bytes=4, float32=True))
            for channels, width, floating, count in ((1,4,1,1),(1,4,"yes",1),
                                                       (1,2,True,1),(1,4,True,0),
                                                       (3,4,True,1),(1,4,True,2),
                                                       (1,4,True,MAX_BUFFER_FRAMES+1)):
                self.assertFalse(func(voice, pack([0]), count, channels=channels,
                                      sample_bytes=width, float32=floating))
            self.assertEqual(device.rendered, 0)
            self.assertEqual((original.pcm, tuple(original.pending), original.position,
                              original.active), before)
        device.sync()
        self.assertEqual(frames_of(device), [(1,-1),(2,-2),(0,0)])

    def test_all_four_imports_checked_exact_spans_and_queue_bounds(self):
        for channels in (1,2):
            device, clock, voice = self.make()
            memory = Memory()
            name = f"{'Mono' if channels == 1 else ''}F32Buffer"
            payload = pack([fp(1/32768)]*channels)
            memory.map(0x1000, len(payload), "rw", payload)
            memory.map(0x2000, len(payload), "w")
            memory.map(0x3000, len(payload), "r", pack([0x7fc00000]*channels))
            api = audio_services(device, memory)
            submit = api["audio.dll", "Submit"+name]
            queue = api["audio.dll", "Queue"+name]
            self.assertEqual(submit(voice, 0x1000, 1, 0), 1)
            for _ in range(MAX_PENDING_BUFFERS):
                self.assertEqual(queue(voice, 0x1000, 1), 1)
            self.assertEqual(queue(voice, 0x1000, 1), 0)
            memory.write(0x1000, bytes(len(payload)))
            clock.set_frames(1)
            for func in (submit, queue):
                for address, count in ((0x1001,1),(0x2000,1),(0x3000,1),
                                       (0x1000,0),(0x1000,MAX_BUFFER_FRAMES+1)):
                    self.assertEqual(func(voice, address, count), 0)
                    self.assertEqual(device.rendered, 0)
            clock.set_frames(6)
            device.sync()
            self.assertEqual(frames_of(device), [(1,1)]*5+[(0,0)])

    def test_loop_and_maximum_frame_size_after_conversion(self):
        device, clock, voice = self.make()
        for channels in (1,2):
            self.assertTrue(device.submit(voice, bytes(MAX_BUFFER_FRAMES*4*channels),
                                          MAX_BUFFER_FRAMES, channels=channels,
                                          sample_bytes=4, float32=True))
            self.assertEqual(len(device.voices[voice].pcm), MAX_BUFFER_FRAMES*4)
        device.set_sample_rate(voice, 96000)
        device.set_resampling_mode(voice, 2)
        device.set_channel_volumes(voice, 32768, 65536)
        values = [(-1,0),(0,0.5),(1/32,-1/32),(3/32,-3/32)]
        self.assertTrue(device.submit(voice, pack([fp(s) for pair in values for s in pair]),
                                      4, True, sample_bytes=4, float32=True))
        self.assertTrue(device.set_loop_region(voice, 2, 4))
        clock.set_frames(4)
        device.sync()
        self.assertEqual(frames_of(device), [(-8192,8192)]+[(1024,-2048)]*3)
        self.assertEqual(device.state(voice)[-2:], (8,0))

    def test_guest_mono_and_stereo_float_pcm_in_four_engines(self):
        image = parse_pe(make_guest(float_pcm=True))
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image, return_from_entry=True)
        backends = ["interpreter", "jit"]
        if load_library() is not None:
            backends.append("native")
            if codegen.available():
                backends.append("block")
        for backend in backends:
            cpu = create_pe_cpu(image, return_from_entry=True, audio=True,
                                services=audio_service_placeholders(), backend=backend)
            try:
                cpu.run(max_steps=10000)
                self.assertEqual(cpu.regs["rax"], 1)
                self.assertEqual(LAYOUT.unpack(cpu.memory.read(image.image_base+0x3140,48)),
                                 (0,0,2,2,0,48000,0,0,5,2))
                actual = [v for v in frames_of(cpu.audio) if v != (0,0)]
                self.assertEqual(actual,[(-32768,-32768),(-16384,-16384),(32767,32767),
                                         (32767,-32768),(2,-2)])
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
