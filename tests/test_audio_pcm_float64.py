"""Binary64 numeric PCM vectors, with an independent integer-field oracle."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_audio import Clock, frames_of, constant_pcm
from tests.test_audio_pcm8 import make_guest, LAYOUT
from xpider_emu import codegen
from xpider_emu.audio import (AudioDevice, audio_service_placeholders, audio_services,
                              MAX_BUFFER_FRAMES, MAX_PENDING_BUFFERS)
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

SIGN = 1 << 63


def pack(values):
    return struct.pack(f"<{len(values)}Q", *values)


def fp(value):
    return struct.unpack("<Q", struct.pack("<d", value))[0]


def ref(bits):
    exponent = bits >> 52 & 2047
    significand = bits & ((1 << 52) - 1)
    assert exponent != 2047
    if exponent:
        significand |= 1 << 52
    shift = max(1, exponent) - 1023 - 52 + 15
    if shift >= 0:
        q = significand << shift
    else:
        denominator = 1 << -shift
        q, r = divmod(significand, denominator)
        q += int(2*r > denominator or (2*r == denominator and q & 1))
    q = -q if bits & SIGN else q
    return max(-32768, min(32767, q))


class DoublePcmTests(unittest.TestCase):
    def make(self):
        clock = Clock()
        device = AudioDevice(clock)
        return device, clock, device.create_voice()

    def test_all_finite_exponents_random_fields_and_signed_extrema(self):
        rng = random.Random(0xF6416)
        values = [sign | (exp << 52) | fraction
                  for sign in (0, SIGN) for exp in range(2047)
                  for fraction in (0, 1, (1 << 51)-1, 1 << 51, (1 << 52)-1)]
        values += [v for _ in range(8192)
                   if ((v := rng.getrandbits(64)) >> 52 & 2047) != 2047]
        for channels in (1, 2):
            device, clock, h = self.make()
            payload = bytearray(pack(values if channels == 1 else
                                     [x for v in values for x in (v, v ^ SIGN)]))
            self.assertTrue(device.submit(h, payload, len(values), channels=channels,
                                          sample_bytes=8, float64=True))
            payload[:] = bytes(len(payload))
            clock.set_frames(len(values)+1)
            device.sync()
            self.assertEqual(frames_of(device),
                             [(ref(v), ref(v if channels == 1 else v ^ SIGN))
                              for v in values]+[(0, 0)])
            self.assertEqual(device.state(h)[-2:], (len(values), 1))

    def test_every_half_step_and_both_adjacent_binary64_values(self):
        device, _, h = self.make()
        for delta in (-1, 0, 1):
            values = [x for n in range(32768)
                      for x in (fp((n+0.5)/32768)+delta,
                                (fp((n+0.5)/32768)+delta) | SIGN)]
            self.assertTrue(device.submit(h, pack(values), 32768,
                                          sample_bytes=8, float64=True))
            self.assertEqual(list(struct.iter_unpack("<hh", device.voices[h].pcm)),
                             [(ref(a), ref(b)) for a,b in zip(values[::2],values[1::2])])

    def test_mixed_queue_fractional_cursor_and_completion_tags(self):
        device, clock, h = self.make()
        device.set_sample_rate(h, 24000)
        device.set_resampling_mode(h, 1)
        self.assertTrue(device.submit(h, struct.pack("<d", 4/32768), 1,
                                      channels=1, sample_bytes=8, float64=True, tag=1))
        self.assertTrue(device.queue(h, struct.pack("<ff", 8/32768,-8/32768), 1,
                                     sample_bytes=4, float32=True, tag=2))
        self.assertTrue(device.queue(h, struct.pack("<dd", -4/32768,4/32768), 1,
                                     sample_bytes=8, float64=True, tag=3))
        self.assertTrue(device.queue(h, b"\x80", 1, channels=1, sample_bytes=1, tag=4))
        clock.set_frames(9)
        device.sync()
        self.assertEqual(frames_of(device), [(4,4),(6,-2),(8,-8),(2,-2),
                                             (-4,4),(-2,2),(0,0),(0,0),(0,0)])
        self.assertEqual(device.completions(h), tuple((i,i,2*i,i) for i in range(1,5)))

    def test_nonfinite_and_bad_format_leave_timeline_and_queue_unchanged(self):
        device, clock, h = self.make()
        device.submit(h, constant_pcm(1,1,-1), 1)
        device.queue(h, constant_pcm(1,2,-2), 1)
        voice = device.voices[h]
        previous = voice.pcm, tuple(voice.pending), voice.position, voice.active
        clock.set_frames(3)
        for action in (device.submit, device.queue):
            for bad in (0x7ff0000000000000, 0x7ff0000000000001, 0x7ff8000000000000,
                        0xfff0000000000000, 0xfff8000000000000, 0xffffffffffffffff):
                self.assertFalse(action(h, pack([0,bad]), 1, sample_bytes=8, float64=True))
            for opts in (dict(sample_bytes=8), dict(sample_bytes=8,float64=1),
                         dict(sample_bytes=8,float64=True,float32=True),
                         dict(sample_bytes=4,float64=True),
                         dict(sample_bytes=8,float64=True,channels=3)):
                self.assertFalse(action(h, bytes(16), 1, **opts))
            self.assertFalse(action(h, bytes(15), 1, sample_bytes=8, float64=True))
            self.assertEqual(device.rendered, 0)
            self.assertEqual((voice.pcm, tuple(voice.pending), voice.position, voice.active), previous)
        device.sync()
        self.assertEqual(frames_of(device), [(1,-1),(2,-2),(0,0)])

    def test_untagged_imports_exact_bounds_queue_and_maximum_buffer(self):
        for channels in (1,2):
            device, clock, h = self.make()
            memory = Memory()
            name = ("Mono" if channels == 1 else "")+"F64Buffer"
            payload = pack([fp(1/32768)]*channels)
            memory.map(0x1000, len(payload), "rw", payload)
            memory.map(0x2000, len(payload), "w")
            memory.map(0x3000, len(payload), "r", pack([0x7ff0000000000001]*channels))
            api = audio_services(device, memory)
            submit, queue = (api["audio.dll", a+name] for a in ("Submit","Queue"))
            self.assertEqual(submit(h,0x1000,1,0),1)
            for _ in range(MAX_PENDING_BUFFERS):
                self.assertEqual(queue(h,0x1000,1),1)
            self.assertEqual(queue(h,0x1000,1),0)
            memory.write(0x1000,bytes(len(payload)))
            clock.set_frames(1)
            for action in (submit,queue):
                for address,count in ((0x1001,1),(0x2000,1),(0x3000,1),
                                      (0x1000,0),(0x1000,MAX_BUFFER_FRAMES+1)):
                    self.assertEqual(action(h,address,count),0)
                    self.assertEqual(device.rendered,0)
            clock.set_frames(6); device.sync()
            self.assertEqual(frames_of(device),[(1,1)]*5+[(0,0)])
            self.assertTrue(device.submit(h,bytes(MAX_BUFFER_FRAMES*8*channels),
                                          MAX_BUFFER_FRAMES,channels=channels,
                                          sample_bytes=8,float64=True))
            self.assertEqual(len(device.voices[h].pcm),MAX_BUFFER_FRAMES*4)

    def test_guest_binary64_imports_all_four_execution_paths(self):
        image = parse_pe(make_guest(double_pcm=True))
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,return_from_entry=True)
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            cpu=create_pe_cpu(image,return_from_entry=True,audio=True,
                              services=audio_service_placeholders(),backend=backend)
            try:
                cpu.run(max_steps=10000)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(LAYOUT.unpack(cpu.memory.read(image.image_base+0x3140,48)),
                                 (0,0,2,2,0,48000,0,0,5,2))
                self.assertEqual([v for v in frames_of(cpu.audio) if v!=(0,0)],
                                 [(-32768,-32768),(-16384,-16384),(32767,32767),
                                  (32767,-32768),(1,-3)])
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()
