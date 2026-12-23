"""Frame-clock gain envelopes, with rational sample and WAV references."""

from fractions import Fraction
from pathlib import Path
import struct
import tempfile
import unittest

from tests.test_audio import Clock, frames_of, constant_pcm
from tests.test_cli import run_cli
from tests.test_tls import build_image
from xpider_emu.audio import (AudioDevice, audio_services, SAMPLE_RATE,
                              VOLUME_UNITY, MAX_CAPTURE_FRAMES)
from xpider_emu.wav import decode_wav


def gain(start, target, elapsed, duration):
    t = min(Fraction(elapsed, duration), 1)
    return int(start * (1 - t) + target * t + Fraction(1, 2))


def sample(value, master, channel=VOLUME_UNITY):
    exact = Fraction(abs(value) * master * channel, VOLUME_UNITY ** 2)
    return (1 if value >= 0 else -1) * int(exact + Fraction(1, 2))


class RampTests(unittest.TestCase):
    def make(self):
        clock = Clock()
        device = AudioDevice(clock)
        return device, clock, device.create_voice()

    def test_exact_fade_on_output_frames_with_independent_channel_gains(self):
        device, clock, handle = self.make()
        device.set_channel_volumes(handle, 40001, 50003)
        device.set_sample_rate(handle, 44100)
        device.submit(handle, constant_pcm(3, 30001, -30003), 3, loop=True)
        self.assertTrue(device.set_volume_ramp(handle, 4501, 109))
        clock.set_frames(113)
        device.sync()
        expected = [(sample(30001, g, 40001), sample(-30003, g, 50003))
                    for g in (gain(VOLUME_UNITY, 4501, n, 109) for n in range(113))]
        self.assertEqual(frames_of(device), expected)
        self.assertEqual(device.voices[handle].volume, 4501)
        self.assertIsNone(device.voices[handle].volume_ramp)
        self.assertEqual(device.position(handle), (113 * 44100 // SAMPLE_RATE) % 3)

    def test_retarget_and_immediate_change_begin_at_current_guest_time(self):
        device, clock, handle = self.make()
        device.submit(handle, constant_pcm(1, 16000, -16000), 1, loop=True)
        device.set_volume_ramp(handle, 0, 7)
        clock.set_frames(3)
        device.set_volume_ramp(handle, VOLUME_UNITY, 4)
        pivot = gain(VOLUME_UNITY, 0, 3, 7)
        clock.set_frames(5)
        device.set_volume(handle, 8192)  # cancel an in-flight fade
        clock.set_frames(8)
        device.sync()
        gains = ([gain(VOLUME_UNITY, 0, i, 7) for i in range(3)]
                 + [gain(pivot, VOLUME_UNITY, i, 4) for i in range(2)]
                 + [8192] * 3)
        self.assertEqual(frames_of(device),
                         [(sample(16000, g), sample(-16000, g)) for g in gains])
        self.assertIsNone(device.voices[handle].volume_ramp)

    def test_pause_idle_queue_and_reuse(self):
        device, clock, handle = self.make()
        device.set_volume_ramp(handle, 0, 8)
        clock.set_frames(2)  # ramp proceeds even with no buffer
        device.submit(handle, constant_pcm(2, 8000), 2)
        device.queue(handle, struct.pack("<h", -8000), 1, channels=1)
        clock.set_frames(3)
        device.set_paused(handle, True)
        clock.set_frames(5)
        device.set_paused(handle, False)
        clock.set_frames(7)
        device.sync()
        self.assertEqual(frames_of(device),
                         [(0, 0)] * 2 + [(6000, 6000)] + [(0, 0)] * 2
                         + [(3000, 3000), (-2000, -2000)])
        self.assertEqual(device.position(handle), 1)
        clock.set_frames(8)
        device.submit(handle, constant_pcm(1, 8000), 1, loop=True)
        clock.set_frames(9)
        device.sync()
        self.assertEqual(frames_of(device)[-1], (0, 0))
        device.release_voice(handle)
        self.assertEqual(device.create_voice(), handle)
        self.assertEqual(device.voices[handle].volume, VOLUME_UNITY)

    def test_bulk_clock_jump_matches_absolute_ramp_and_bounds(self):
        device, clock, handle = self.make()
        device.submit(handle, constant_pcm(1, 10000, -10000), 1, loop=True)
        service = audio_services(device, None)[("audio.dll", "SetVoiceVolumeRamp")]
        # Upper DWORDs of guest target and duration do not affect the ramp.
        self.assertEqual(service(handle, 0xDEADBEEF00000000, 0xCAFE00000000 | 150000), 1)
        clock.set_frames(180000)
        for args in ((99, 0, 1), (handle, 0, 480001), (handle, 0, -1),
                     (handle, 0.1, 1), (handle, 0, True)):
            self.assertFalse(device.set_volume_ramp(*args))
        self.assertEqual(device.rendered, 0)
        device.sync()
        expected = []
        for i in range(180000 - MAX_CAPTURE_FRAMES, 180000):
            g = gain(VOLUME_UNITY, 0, i, 150000)
            expected.append((sample(10000, g), sample(-10000, g)))
        self.assertEqual(frames_of(device), expected)
        self.assertEqual(device.rendered, 180000)
        self.assertTrue(device.set_volume_ramp(handle, 0x20000, 0))
        clock.set_frames(180001)
        device.sync()
        self.assertEqual(frames_of(device)[-1], (10000, -10000))


def make_ramp_pe():
    names = ("CreateVoice", "SetVoiceVolumeRamp", "SubmitBuffer")
    iat = {name: 0x20C0 + i * 8 for i, name in enumerate(names)}
    code = bytearray.fromhex("48 83 ec 28")

    def emit(hexstr):
        code.extend(bytes.fromhex(hexstr))

    def rel(prefix, target):
        emit(prefix)
        code.extend(struct.pack("<i", target - (0x1000 + len(code) + 4)))

    rel("ff 15", iat["CreateVoice"])
    emit("89 c6 89 f1 31 d2 41 b8 04 00 00 00")
    rel("ff 15", iat["SetVoiceVolumeRamp"])
    emit("89 f1")
    rel("48 8d 15", 0x3100)
    emit("41 b8 05 00 00 00 45 31 c9")
    rel("ff 15", iat["SubmitBuffer"])
    emit("b9 00 4e 00 00 ff c9 75 fc f4")
    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2100, 0x20C0)
    data[0x500:0x50A] = b"audio.dll\0"
    for i, name in enumerate(names):
        rva = 0x2120 + 0x20 * i
        struct.pack_into("<Q", data, 0x480 + i * 8, rva)
        struct.pack_into("<Q", data, 0x4C0 + i * 8, rva)
        offset = 0x400 + rva - 0x2000
        record = b"\0\0" + name.encode("ascii") + b"\0"
        data[offset:offset + len(record)] = record
    data[0xB00:0xB14] = constant_pcm(5, 8000, -8000)
    return data


class RampGuestTests(unittest.TestCase):
    def test_guest_ramp_preflight_and_exact_wav(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ramp.exe"
            path.write_bytes(make_ramp_pe())
            wav = Path(directory) / "capture.wav"
            checked = run_cli("check-pe", str(path), "--audio")
            result = run_cli("run-pe", str(path), "--audio", "--audio-wav", str(wav))
            self.assertEqual(checked.returncode, 0, checked.stderr + checked.stdout)
            self.assertEqual(result.returncode, 0, result.stderr)
            rate, channels, pcm = decode_wav(wav.read_bytes())
        self.assertEqual((rate, channels), (SAMPLE_RATE, 2))
        expected = [(n, -n) for n in (8000, 6000, 4000, 2000, 0)]
        self.assertEqual(list(struct.iter_unpack("<hh", pcm))[:6], expected + [(0, 0)])
