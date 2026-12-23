"""Area-filtered downsampling: rational integration and guest WAV."""
from fractions import Fraction
from pathlib import Path
import struct
import tempfile
import unittest

from tests.test_audio import Clock, frames_of, make_linear_audio_pe
from tests.test_cli import run_cli
from xpider_emu.audio import (AudioDevice, RESAMPLE_BOX, RESAMPLE_LINEAR,
                              MAX_CAPTURE_FRAMES, SAMPLE_RATE, VOLUME_UNITY)
from xpider_emu.wav import decode_wav


def pack(samples):
    return b"".join(struct.pack("<hh", *sample) for sample in samples)


def nearest(value):
    return (-1 if value < 0 else 1) * int(abs(value) + Fraction(1, 2))


def average(stream, start, width):
    """Independent integral over half-open unit-width held source samples."""
    end = start + width
    first = start.numerator // start.denominator
    last = -(-end.numerator // end.denominator)
    totals = [Fraction(0), Fraction(0)]
    for index in range(first, last):
        overlap = min(end, index+1) - max(start, index)
        for channel, sample in enumerate(stream(index)):
            totals[channel] += overlap * sample
    return tuple(nearest(value / width) for value in totals)


class BoxTests(unittest.TestCase):
    def make(self):
        clock = Clock()
        device = AudioDevice(clock)
        handle = device.create_voice()
        self.assertTrue(device.set_resampling_mode(handle, RESAMPLE_BOX))
        return device, clock, handle

    def test_exact_box_removes_alternating_96k_component_preserving_dc(self):
        device, clock, handle = self.make()
        device.set_sample_rate(handle, 96000)
        data = [(20123, -20678), (-19877, 19322)] * 8
        device.submit(handle, pack(data), len(data), loop=True)
        clock.set_frames(17)
        device.sync()
        self.assertEqual(frames_of(device), [(123, -678)]*17)
        self.assertEqual(device.position(handle), 2)

    def test_area_weights_across_odd_partial_loop_with_fractional_phase(self):
        samples = [(100, -901), (32767, -32768), (-2345, 8793), (111, -112),
                   (-32768, 32767)]
        for rate in (48001, 64000, 88200, 95999, 96000):
            for start, end in ((1, 4), (2, 3), (0, 5)):
                with self.subTest(rate=rate, start=start, end=end):
                    device, clock, handle = self.make()
                    device.set_sample_rate(handle, 24000)
                    device.submit(handle, pack(samples), len(samples), loop=True)
                    device.set_loop_region(handle, start, end)
                    clock.set_frames(1)   # retain half a source frame
                    device.set_sample_rate(handle, rate)
                    clock.set_frames(103)
                    device.sync()
                    step = Fraction(rate, SAMPLE_RATE)
                    def stream(index):
                        return samples[index if index < end else start+(index-end) % (end-start)]
                    expected = [samples[0]] + [
                        average(stream, Fraction(1, 2) + n*step, step) for n in range(102)]
                    self.assertEqual(frames_of(device), expected)

    def test_crosses_two_short_queue_boundaries_and_holds_last_endpoint(self):
        device, clock, handle = self.make()
        device.set_sample_rate(handle, 24000)
        device.submit(handle, pack([(100, -100)]), 1)
        device.queue(handle, struct.pack("<h", 300), 1, channels=1)
        device.queue(handle, pack([(900, -900)]), 1)
        clock.set_frames(1)
        device.set_sample_rate(handle, 96000)
        self.assertEqual(len(device.voices[handle].pending), 2)
        clock.set_frames(2)
        device.set_paused(handle, True)
        self.assertEqual(device.voices[handle].phase, SAMPLE_RATE//2)
        self.assertEqual(len(device.voices[handle].pending), 0)
        clock.set_frames(4)
        device.set_paused(handle, False)
        clock.set_frames(6)
        device.sync()
        self.assertEqual(frames_of(device), [(100, -100), (400, -100), (0, 0), (0, 0),
                                             (900, -900), (0, 0)])
        self.assertEqual(device.position(handle), 1)

    def test_box_uses_linear_at_lower_rates_and_filter_precedes_gain(self):
        samples = [(1, -1), (2, -2), (7, -7)]
        for rate in (8000, 44100, 48000):
            outputs = []
            for mode in (RESAMPLE_BOX, RESAMPLE_LINEAR):
                device, clock, handle = self.make()
                device.set_resampling_mode(handle, mode)
                device.set_sample_rate(handle, rate)
                device.submit(handle, pack(samples), 3, loop=True)
                clock.set_frames(13)
                device.sync()
                outputs.append(frames_of(device))
            self.assertEqual(*outputs)
        device, clock, handle = self.make()
        device.set_sample_rate(handle, 96000)
        device.set_volume(handle, VOLUME_UNITY//2)
        device.submit(handle, pack([(1, -1), (0, 0)]), 2)
        clock.set_frames(1)
        device.sync()
        # The filter rounds +0.5/-0.5 to +1/-1 before the half gain.
        self.assertEqual(frames_of(device), [(1, -1)])

    def test_bulk_capture_matches_incremental_after_loop_and_rate_phase(self):
        def run(bulk):
            device, clock, handle = self.make()
            device.set_sample_rate(handle, 88200)
            device.submit(handle, pack([(123, 456), (987, -123), (-147, 753)]), 3, loop=True)
            end = MAX_CAPTURE_FRAMES+137
            if not bulk:
                for n in range(4096, end, 4096):
                    clock.set_frames(n)
                    device.sync()
            clock.set_frames(end)
            device.sync()
            return device.capture_pcm(), device.position(handle), device.voices[handle].phase
        self.assertEqual(run(True), run(False))


class BoxGuestTests(unittest.TestCase):
    def test_guest_selects_box_and_captures_two_exact_downsampled_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"box.exe"
            path.write_bytes(make_linear_audio_pe(rate=96000, mode=RESAMPLE_BOX))
            wav = Path(directory)/"capture.wav"
            checked = run_cli("check-pe", str(path), "--audio")
            result = run_cli("run-pe", str(path), "--audio", "--audio-wav", str(wav))
            self.assertEqual(checked.returncode, 0, checked.stderr + checked.stdout)
            self.assertEqual(result.returncode, 0, result.stderr)
            rate, channels, pcm = decode_wav(wav.read_bytes())
        self.assertEqual((rate, channels), (SAMPLE_RATE, 2))
        self.assertEqual(list(struct.iter_unpack("<hh", pcm))[:3],
                         [(1500, -1501), (3500, -3501), (0, 0)])


if __name__ == "__main__":
    unittest.main()
