"""Device-wide output gain over inert PCM arithmetic fixtures."""
from fractions import Fraction
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_audio import Clock, frames_of, constant_pcm
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image, IMAGE_BASE
from xpider_emu.audio import (AudioDevice, audio_services, audio_service_placeholders,
                              MAX_CAPTURE_FRAMES, MAX_VOLUME_RAMP_FRAMES, VOLUME_UNITY)
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

UNITY = VOLUME_UNITY


def rounded(value):
    magnitude = int(abs(value) + Fraction(1, 2))
    return -magnitude if value < 0 else magnitude


def scaled(value, gain):
    return rounded(Fraction(value * gain, UNITY))


def clip(value):
    return min(32767, max(-32768, value))


def ramp(start, target, elapsed, duration):
    f = min(Fraction(elapsed, duration), 1)
    return rounded(start + (target-start)*f)


class DeviceVolumeTests(unittest.TestCase):
    def make(self):
        clock = Clock()
        return AudioDevice(clock), clock

    def test_unclipped_sum_then_device_gain_and_signed_rounding(self):
        device, clock = self.make()
        a, b = device.create_voice(), device.create_voice()
        self.assertEqual(device.get_device_volume(), UNITY)
        device.submit(a, constant_pcm(1, 30001, -30001), 1, loop=True)
        device.submit(b, constant_pcm(1, 30000, -30000), 1, loop=True)
        clock.set_frames(1)
        device.set_device_volume(UNITY//2)
        clock.set_frames(2)
        device.sync()
        self.assertEqual(frames_of(device), [(32767, -32768), (30001, -30001)])
        self.assertEqual(device.voices[a].volume, UNITY)
        self.assertEqual(device.voices[b].volume, UNITY)
        self.assertEqual(device.state(a).consumed_frames, 2)
        self.assertEqual(device.state(b).consumed_frames, 2)
        device.set_device_volume(0)
        clock.set_frames(3)
        device.sync()
        self.assertEqual(frames_of(device)[-1], (0, 0))
        device.set_device_volume(0xfacebeef00020000)
        clock.set_frames(4)
        device.sync()
        self.assertEqual(frames_of(device)[-1], (32767, -32768))

    def test_independent_voice_gains_and_routed_sum(self):
        device, clock = self.make()
        a, b = device.create_voice(), device.create_voice()
        device.submit(a, constant_pcm(1, 19999, -23001), 1, loop=True)
        device.submit(b, constant_pcm(1, -12345, 21789), 1, loop=True)
        device.set_output_matrix(a, (0, -UNITY, UNITY, 0))
        device.set_channel_volumes(a, 52013, 41001)
        device.set_volume_ramp(b, 31005, 83)
        device.set_device_volume_ramp(5171, 109)
        clock.set_frames(128)
        device.sync()
        left_a = scaled(23001, 52013)
        right_a = scaled(19999, 41001)
        expected = []
        for n in range(128):
            gv = ramp(UNITY, 31005, n, 83)
            gd = ramp(UNITY, 5171, n, 109)
            expected.append((clip(scaled(left_a+scaled(-12345, gv), gd)),
                             clip(scaled(right_a+scaled(21789, gv), gd))))
        self.assertEqual(frames_of(device), expected)
        self.assertEqual(device.get_device_volume(), 5171)
        self.assertEqual(device.voices[b].volume, 31005)

    def test_retarget_pause_idle_queue_and_release(self):
        device, clock = self.make()
        self.assertTrue(device.set_device_volume_ramp(0, 8))
        clock.set_frames(2)
        h = device.create_voice()
        device.submit(h, constant_pcm(2, 8000, -8000), 2)
        device.queue(h, constant_pcm(1, 16000, -16000), 1)
        clock.set_frames(3)
        device.set_paused(h, True)
        clock.set_frames(5)
        pivot = device.get_device_volume()
        self.assertEqual(pivot, ramp(UNITY, 0, 5, 8))
        device.set_device_volume_ramp(UNITY, 4)
        device.set_paused(h, False)
        clock.set_frames(7)
        device.release_voice(h)
        replacement = device.create_voice()
        self.assertEqual(replacement, h)
        device.submit(replacement, constant_pcm(2, 24000, -24000), 2)
        clock.set_frames(8)
        device.set_device_volume(UNITY//4)
        clock.set_frames(9)
        device.sync()
        gains = [ramp(UNITY, 0, 2, 8),
                 ramp(pivot, UNITY, 0, 4), ramp(pivot, UNITY, 1, 4),
                 ramp(pivot, UNITY, 2, 4), UNITY//4]
        values = [8000, 8000, 16000, 24000, 24000]
        audible = [(scaled(v, g), scaled(-v, g)) for v, g in zip(values, gains)]
        self.assertEqual(frames_of(device), [(0, 0)]*2 + audible[:1] +
                         [(0, 0)]*2 + audible[1:])
        self.assertIsNone(device.device_volume_ramp)
        self.assertEqual(device.get_device_volume(), UNITY//4)
        self.assertEqual(device.voices[replacement].volume, UNITY)

    def test_seeded_volume_and_ramp_ledger(self):
        device, clock = self.make()
        h = device.create_voice()
        device.submit(h, constant_pcm(1, 23047, -31015), 1, loop=True)
        rng = random.Random(6031)
        expected = []
        start = target = UNITY
        epoch = duration = 0
        def at(n):
            return ramp(start, target, n-epoch, duration) if duration else target
        for n in range(2048):
            clock.set_frames(n)
            value = at(n)
            if rng.randrange(4) == 0:
                next_target = rng.randrange(UNITY+1)
                count = rng.randrange(32)
                self.assertTrue(device.set_device_volume_ramp(next_target, count))
                start, target, epoch, duration = value, next_target, n, count
            self.assertEqual(device.get_device_volume(), at(n))
            expected.append((scaled(23047, at(n)), scaled(-31015, at(n))))
        clock.set_frames(2048)
        device.sync()
        self.assertEqual(frames_of(device), expected)
        self.assertEqual(device.state(h).consumed_frames, 2048)

    def test_bulk_capture_window_and_validation(self):
        def run(bulk):
            device, clock = self.make()
            h = device.create_voice()
            device.submit(h, constant_pcm(1, 30001, -30003), 1, loop=True)
            api = audio_services(device, None)
            self.assertEqual(api["audio.dll", "SetDeviceVolumeRamp"](
                0xaaaa00000000, 0xbbbb00000000 | 150000), 1)
            end = 180000
            clock.set_frames(1)
            for target, frames in ((0, -1), (0, MAX_VOLUME_RAMP_FRAMES+1),
                                   (True, 1), (0, 1.5)):
                self.assertFalse(device.set_device_volume_ramp(target, frames))
            self.assertFalse(device.set_device_volume(True))
            self.assertEqual(device.rendered, 0)
            if not bulk:
                for n in range(4096, end, 4096):
                    clock.set_frames(n)
                    device.get_device_volume()
            clock.set_frames(end)
            self.assertEqual(device.get_device_volume(), 0)
            self.assertEqual(device.state(h).consumed_frames, end)
            self.assertEqual(device.rendered, end)
            return device.capture_pcm()
        expected = []
        for i in range(180000-MAX_CAPTURE_FRAMES, 180000):
            g = ramp(UNITY, 0, i, 150000)
            expected.append((scaled(30001, g), scaled(-30003, g)))
        expected_pcm = b"".join(struct.pack("<hh", *v) for v in expected)
        self.assertEqual(run(True), expected_pcm)
        self.assertEqual(run(False), expected_pcm)


def guest():
    names = ("CreateVoice", "SetDeviceVolume", "SubmitBuffer",
             "GetDeviceVolume", "SetDeviceVolumeRamp")
    code = bytearray.fromhex("48 83 ec 28")
    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s, target):
        emit(s)
        code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))
    def call(i): rel("ff 15", 0x2200+8*i)
    def save(i): rel("89 05", 0x3180+4*i)
    emit("b9 00 80 00 00"); call(1); save(0)
    call(0); emit("89 c6")
    emit("89 f1"); rel("48 8d 15", 0x3100)
    emit("41 b8 03 00 00 00 45 31 c9")
    call(2); save(1)
    emit("b9 00 04 00 00 ff c9 75 fc")
    call(3); save(2)
    emit("31 c9 ba 03 00 00 00"); call(4); save(3)
    emit("b9 00 04 00 00 ff c9 75 fc")
    call(3); save(4)
    emit("48 83 c4 28 31 c0 c3")
    data = build_image(code=bytes(code), callbacks=(), directory=(0,0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2100, 0, 0, 0x2300, 0x2200)
    struct.pack_into("<IIIII", data, 0x454, 0, 0, 0, 0, 0)
    data[0x700:0x70a] = b"audio.dll\0"
    for i, name in enumerate(names):
        rva = 0x2340+0x30*i
        struct.pack_into("<Q", data, 0x500+i*8, rva)
        struct.pack_into("<Q", data, 0x600+i*8, rva)
        raw = b"\0\0"+name.encode()+b"\0"
        at = 0x400+rva-0x2000
        data[at:at+len(raw)] = raw
    data[0xb00:0xb0c] = struct.pack("<6h", 30001, -30001, 1, -1, 20000, -20000)
    return parse_pe(data)


class DeviceVolumeGuestTests(unittest.TestCase):
    def test_guest_opt_in_and_all_execution_choices(self):
        image = guest()
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image, return_from_entry=True)
        for name in ("SetDeviceVolume", "SetDeviceVolumeRamp", "GetDeviceVolume"):
            self.assertIn(("audio.dll", name), audio_service_placeholders())
        for backend in backends():
            cpu = create_pe_cpu(image, return_from_entry=True, audio=True,
                                backend=backend, services=audio_service_placeholders())
            try:
                cpu.run(10000)
                self.assertEqual(struct.unpack("<5I", cpu.memory.read(IMAGE_BASE+0x3180, 20)),
                                 (1, 1, UNITY//2, 1, 0))
                self.assertEqual([frame for frame in frames_of(cpu.audio) if frame != (0, 0)],
                                 [(15001, -15001), (1, -1), (10000, -10000)])
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
