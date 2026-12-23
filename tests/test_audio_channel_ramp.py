"""Independent output gain envelopes on the deterministic audio clock."""

import struct
import tempfile
from pathlib import Path
import unittest

from tests.test_audio import Clock, frames_of, constant_pcm
from tests.test_audio_ramp import gain, sample
from tests.test_cli import run_cli
from tests.test_tls import build_image
from xpider_emu.audio import (AudioDevice, audio_services, SAMPLE_RATE,
                              VOLUME_UNITY, MAX_CAPTURE_FRAMES)
from xpider_emu.wav import decode_wav


class ChannelRampTests(unittest.TestCase):
    def make(self):
        clock = Clock()
        device = AudioDevice(clock)
        return device, clock, device.create_voice()

    def test_crossfade_with_simultaneous_master_envelope(self):
        device, clock, h = self.make()
        device.set_channel_volumes(h, 65536, 0)
        device.set_sample_rate(h, 44100)
        device.submit(h, constant_pcm(3, 30001, -30003), 3, loop=True)
        self.assertTrue(device.set_channel_volume_ramp(h, 3001, 60003, 109))
        self.assertTrue(device.set_volume_ramp(h, 23451, 73))
        clock.set_frames(113)
        device.sync()
        expected = []
        for n in range(113):
            master = gain(65536, 23451, n, 73)
            left = gain(65536, 3001, n, 109)
            right = gain(0, 60003, n, 109)
            expected.append((sample(30001, master, left), sample(-30003, master, right)))
        self.assertEqual(frames_of(device), expected)
        self.assertEqual(device.voices[h].channel_volumes, (3001, 60003))
        self.assertIsNone(device.voices[h].channel_volume_ramp)
        self.assertEqual(device.position(h), (113 * 44100 // SAMPLE_RATE) % 3)

    def test_retarget_cancel_master_and_channel_independently(self):
        device, clock, h = self.make()
        device.submit(h, constant_pcm(1, 16000, -16000), 1, loop=True)
        device.set_channel_volume_ramp(h, 0, 32768, 7)
        device.set_volume_ramp(h, 0, 10)
        clock.set_frames(3)
        device.set_channel_volume_ramp(h, 60000, 0, 4)
        l = gain(65536, 0, 3, 7)
        r = gain(65536, 32768, 3, 7)
        clock.set_frames(5)
        device.set_volume(h, 32768)  # cancel only master
        clock.set_frames(6)
        device.set_channel_volumes(h, 10000, 20000)
        clock.set_frames(9)
        device.sync()
        channels = ([(gain(65536, 0, n, 7), gain(65536, 32768, n, 7)) for n in range(3)]
                    + [(gain(l, 60000, n, 4), gain(r, 0, n, 4)) for n in range(3)]
                    + [(10000, 20000)] * 3)
        expected = [(sample(16000, gain(65536, 0, n, 10) if n < 5 else 32768, a),
                     sample(-16000, gain(65536, 0, n, 10) if n < 5 else 32768, b))
                    for n, (a, b) in enumerate(channels)]
        self.assertEqual(frames_of(device), expected)
        self.assertIsNone(device.voices[h].channel_volume_ramp)

    def test_idle_pause_delay_queue_and_handle_reuse(self):
        device, clock, h = self.make()
        device.set_channel_volumes(h, 65536, 0)
        device.set_channel_volume_ramp(h, 0, 65536, 8)
        clock.set_frames(2)
        device.submit(h, constant_pcm(2, 8000, -8000), 2)
        device.queue(h, struct.pack("<h", 8000), 1, channels=1)
        device.set_start_delay(h, 1)
        clock.set_frames(4)
        device.set_paused(h, True)
        clock.set_frames(5)
        device.set_paused(h, False)
        clock.set_frames(8)
        device.sync()
        self.assertEqual(frames_of(device), [(0, 0)] * 3 + [(5000, -3000), (0, 0),
                         (3000, -5000), (2000, 6000), (0, 0)])
        self.assertEqual(device.position(h), 1)
        device.set_channel_volume_ramp(h, 65536, 0, 3)
        device.release_voice(h)
        self.assertEqual(device.create_voice(), h)
        self.assertEqual(device.voices[h].channel_volumes, (65536, 65536))
        self.assertIsNone(device.voices[h].channel_volume_ramp)

    def test_bulk_clock_and_invalid_calls(self):
        device, clock, h = self.make()
        device.submit(h, constant_pcm(1, 10000, -12345), 1, loop=True)
        call = audio_services(device, None)[("audio.dll", "SetVoiceChannelVolumeRamp")]
        self.assertEqual(call(h, 0xDEADBEEF00000000, 0xCAFE0000FFFF, 0xFACE00000000 | 150000), 1)
        clock.set_frames(180000)
        for args in ((99, 0, 0, 1), (h, 0, 0, 480001), (h, 0, 0, -1),
                     (h, 0.1, 0, 1), (h, 0, True, 1), (h, 0, 0, True)):
            self.assertFalse(device.set_channel_volume_ramp(*args))
        self.assertEqual(device.rendered, 0)
        device.sync()
        expected = [(sample(10000, VOLUME_UNITY, gain(65536, 0, n, 150000)),
                     sample(-12345, VOLUME_UNITY, gain(65536, 65535, n, 150000)))
                    for n in range(180000 - MAX_CAPTURE_FRAMES, 180000)]
        self.assertEqual(frames_of(device), expected)
        self.assertEqual(device.rendered, 180000)
        self.assertTrue(device.set_channel_volume_ramp(h, 0x20000, 0, 0))
        clock.set_frames(180001)
        device.sync()
        self.assertEqual(frames_of(device)[-1], (10000, 0))

    def test_equal_channel_target_does_not_disturb_master(self):
        device, clock, h = self.make()
        device.set_volume_ramp(h, 0, 10)
        device.set_channel_volume_ramp(h, 65536, 65536, 100)
        self.assertIsNone(device.voices[h].channel_volume_ramp)
        self.assertIsNotNone(device.voices[h].volume_ramp)
        device.set_channel_volume_ramp(h, 0, 0, 1)
        clock.set_frames(1)
        device.sync()
        self.assertIsNone(device.voices[h].channel_volume_ramp)
        self.assertEqual(device.voices[h].channel_volumes, (0, 0))
        self.assertEqual(device.voices[h].volume, gain(65536, 0, 1, 10))


def make_channel_ramp_pe():
    names = ("CreateVoice", "SetVoiceChannelVolumes", "SetVoiceChannelVolumeRamp", "SubmitBuffer")
    iat = {name: 0x20C0 + i * 8 for i, name in enumerate(names)}
    code = bytearray.fromhex("48 83 ec 28")

    def emit(hexstr):
        code.extend(bytes.fromhex(hexstr))

    def rel(prefix, target):
        emit(prefix)
        code.extend(struct.pack("<i", target - (0x1000 + len(code) + 4)))

    rel("ff 15", iat["CreateVoice"])
    emit("89 c6 89 f1 ba 00 00 01 00 45 31 c0")
    rel("ff 15", iat["SetVoiceChannelVolumes"])
    emit("89 f1 31 d2 41 b8 00 00 01 00 41 b9 04 00 00 00")
    rel("ff 15", iat["SetVoiceChannelVolumeRamp"])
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
        rva = 0x2120 + 0x40 * i
        struct.pack_into("<Q", data, 0x480 + i * 8, rva)
        struct.pack_into("<Q", data, 0x4C0 + i * 8, rva)
        offset = 0x400 + rva - 0x2000
        record = b"\0\0" + name.encode("ascii") + b"\0"
        data[offset:offset + len(record)] = record
    data[0xB00:0xB14] = constant_pcm(5, 8000, -8000)
    return data


class ChannelRampGuestTests(unittest.TestCase):
    def test_guest_channel_crossfade_exact_wav(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "channel-ramp.exe"
            path.write_bytes(make_channel_ramp_pe())
            wav = Path(directory) / "capture.wav"
            checked = run_cli("check-pe", str(path), "--audio")
            result = run_cli("run-pe", str(path), "--audio", "--audio-wav", str(wav))
            self.assertEqual(checked.returncode, 0, checked.stderr + checked.stdout)
            self.assertEqual(result.returncode, 0, result.stderr)
            rate, channels, pcm = decode_wav(wav.read_bytes())
        self.assertEqual((rate, channels), (SAMPLE_RATE, 2))
        # The guest reaches the first output tick before submitting PCM.
        # The idle tick advances the envelope, so the first audible frame
        # is already one quarter of the way through it.
        self.assertEqual(list(struct.iter_unpack("<hh", pcm))[:7],
                         [(0, 0), (6000, -2000), (4000, -4000),
                          (2000, -6000), (0, -8000), (0, -8000), (0, 0)])
