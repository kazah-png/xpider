"""Frame-exact deferred PCM playback, including the guest import and WAV."""
from pathlib import Path
import struct
import tempfile
import unittest

from tests.test_audio import Clock, frames_of, constant_pcm
from tests.test_cli import run_cli
from tests.test_tls import build_image
from xpider_emu.audio import (AudioDevice, audio_services, RESAMPLE_LINEAR,
                              SAMPLE_RATE, MAX_CAPTURE_FRAMES)
from xpider_emu.wav import decode_wav


class DelayTests(unittest.TestCase):
    def make(self):
        clock = Clock()
        device = AudioDevice(clock)
        return device, clock, device.create_voice()

    def test_two_voices_start_together_after_separate_submissions(self):
        device, clock, a = self.make()
        b = device.create_voice()
        self.assertTrue(device.set_start_delay(a, 6))
        device.submit(a, constant_pcm(3, 1000, -1000), 3)
        clock.set_frames(2)
        self.assertTrue(device.set_start_delay(b, 4))
        device.submit(b, constant_pcm(2, 2000, 3000), 2)
        clock.set_frames(5)
        self.assertEqual(device.position(a), 0)
        self.assertEqual(device.position(b), 0)
        clock.set_frames(10)
        device.sync()
        self.assertEqual(frames_of(device),
                         [(0, 0)]*6 + [(3000, 2000)]*2 + [(1000, -1000), (0, 0)])
        self.assertEqual(device.position(a), 3)
        self.assertEqual(device.position(b), 2)

    def test_delay_is_independent_of_pause_ramp_and_buffer_replacement(self):
        device, clock, handle = self.make()
        device.set_start_delay(handle, 4)
        device.set_volume_ramp(handle, 0, 8)
        device.submit(handle, constant_pcm(4, 1), 4, loop=True)
        clock.set_frames(2)
        device.set_paused(handle, True)
        device.submit(handle, constant_pcm(2, 8000, -8000), 2)
        device.queue(handle, struct.pack("<h", 8000), 1, channels=1)
        clock.set_frames(6)
        self.assertEqual(device.position(handle), 0)
        device.set_paused(handle, False)
        clock.set_frames(10)
        device.sync()
        self.assertEqual(frames_of(device),
                         [(0, 0)]*6 + [(2000, -2000), (1000, -1000),
                                      (0, 0), (0, 0)])
        self.assertEqual(device.position(handle), 1)
        device.set_start_delay(handle, 100)
        device.release_voice(handle)
        self.assertEqual(device.create_voice(), handle)
        device.submit(handle, constant_pcm(1, 123), 1)
        clock.set_frames(11)
        device.sync()
        self.assertEqual(frames_of(device)[-1], (123, 123))

    def test_retarget_cancel_and_resume_fractional_source_cursor(self):
        device, clock, handle = self.make()
        device.set_sample_rate(handle, 24000)
        device.set_resampling_mode(handle, RESAMPLE_LINEAR)
        device.submit(handle, struct.pack("<hhhh", 100, -100, 300, -300), 2)
        clock.set_frames(1)
        device.set_start_delay(handle, 3)
        self.assertEqual(device.voices[handle].phase, SAMPLE_RATE//2)
        clock.set_frames(2)
        device.set_start_delay(handle, 5)
        clock.set_frames(4)
        device.set_start_delay(handle, 0)
        clock.set_frames(8)
        device.sync()
        self.assertEqual(frames_of(device), [(100, -100)] + [(0, 0)]*3 +
                         [(200, -200), (300, -300), (300, -300), (0, 0)])

    def test_bulk_jump_across_delay_and_loop_matches_incremental(self):
        def run(bulk):
            device, clock, handle = self.make()
            device.set_sample_rate(handle, 44100)
            device.set_resampling_mode(handle, RESAMPLE_LINEAR)
            device.set_start_delay(handle, 120007)
            device.submit(handle, struct.pack("<hhhhhh", 1, -3, 901, 643, -246, 147),
                          3, loop=True)
            device.set_loop_region(handle, 1, 3)
            end = 250000
            if not bulk:
                for n in range(4096, end, 4096):
                    clock.set_frames(n)
                    device.sync()
            clock.set_frames(end)
            device.sync()
            frames, phase = divmod((end-120007)*44100, SAMPLE_RATE)
            self.assertEqual(device.position(handle), 1+(frames-3)%2)
            self.assertEqual(device.voices[handle].phase, phase)
            self.assertEqual(len(device.capture_pcm()), MAX_CAPTURE_FRAMES*4)
            return device.capture_pcm()
        self.assertEqual(run(True), run(False))

    def test_idle_deadline_expiry_and_invalid_calls_do_not_synchronize(self):
        device, clock, handle = self.make()
        service = audio_services(device, None)[("audio.dll", "SetVoiceStartDelay")]
        self.assertEqual(service(handle, 0xDEADBEEF00000004), 1)
        clock.set_frames(6)
        for args in ((999, 0), (handle, -1), (handle, 480001), (handle, True),
                     (handle, 0.1)):
            self.assertFalse(device.set_start_delay(*args))
        self.assertEqual(service(handle, 480001), 0)
        self.assertEqual(device.rendered, 0)
        device.queue(handle, constant_pcm(1, 777), 1)
        clock.set_frames(8)
        device.sync()
        self.assertEqual(frames_of(device), [(0, 0)]*6 + [(777, 777), (0, 0)])


def make_delay_pe():
    names = ("CreateVoice", "SetVoiceStartDelay", "SubmitBuffer")
    iat = {name: 0x20C0 + i*8 for i, name in enumerate(names)}
    code = bytearray.fromhex("48 83 ec 28")

    def emit(hexstr):
        code.extend(bytes.fromhex(hexstr))

    def rel(prefix, target):
        emit(prefix)
        code.extend(struct.pack("<i", target - (0x1000 + len(code) + 4)))

    rel("ff 15", iat["CreateVoice"])
    emit("89 c6 89 f1 ba 04 00 00 00")
    rel("ff 15", iat["SetVoiceStartDelay"])
    emit("89 f1")
    rel("48 8d 15", 0x3100)
    emit("41 b8 03 00 00 00 45 31 c9")
    rel("ff 15", iat["SubmitBuffer"])
    emit("b9 00 4e 00 00 ff c9 75 fc f4")
    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2100, 0x20C0)
    data[0x500:0x50A] = b"audio.dll\0"
    for i, name in enumerate(names):
        rva = 0x2120 + 0x20*i
        struct.pack_into("<Q", data, 0x480+i*8, rva)
        struct.pack_into("<Q", data, 0x4C0+i*8, rva)
        offset = 0x400+rva-0x2000
        record = b"\0\0" + name.encode("ascii") + b"\0"
        data[offset:offset+len(record)] = record
    data[0xB00:0xB0C] = struct.pack("<hhhhhh", 1000, -1000, 2000, -2000, 3000, -3000)
    return data


class DelayGuestTests(unittest.TestCase):
    def test_guest_preflight_and_exact_delayed_wav(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"delay.exe"
            path.write_bytes(make_delay_pe())
            wav = Path(directory)/"capture.wav"
            checked = run_cli("check-pe", str(path), "--audio")
            self.assertEqual(checked.returncode, 0, checked.stderr+checked.stdout)
            result = run_cli("run-pe", str(path), "--audio", "--audio-wav", str(wav))
            self.assertEqual(result.returncode, 0, result.stderr)
            rate, channels, pcm = decode_wav(wav.read_bytes())
        self.assertEqual((rate, channels), (SAMPLE_RATE, 2))
        self.assertEqual(list(struct.iter_unpack("<hh", pcm))[:8],
                         [(0, 0)]*4 + [(1000, -1000), (2000, -2000),
                                       (3000, -3000), (0, 0)])
