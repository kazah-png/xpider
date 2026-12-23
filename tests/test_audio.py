import struct
import tempfile
import unittest
from pathlib import Path

from pe_loader import parse_pe
from tests.test_cli import run_cli
from tests.test_pe_loader import make_pe
from tests.test_tls import build_image
from xpider_emu.audio import (AUDIO_SYMBOLS, BYTES_PER_FRAME, CHANNELS,
                              MAX_BUFFER_FRAMES, MAX_CAPTURE_FRAMES,
                              MAX_PENDING_BUFFERS, MAX_VOICES,
                              RESAMPLE_HOLD, RESAMPLE_LINEAR, SAMPLE_RATE,
                              VOLUME_UNITY, AudioDevice,
                              audio_service_placeholders, audio_services)
from xpider_emu.memory import Memory
from xpider_emu.wav import decode_wav, encode_wav


BUFFER = 0x1000


class Clock:
    def __init__(self):
        self.ticks = 0

    def __call__(self):
        return self.ticks

    def set_frames(self, frames):
        """Move the clock just past the start of the given frame."""
        self.ticks = frames * 1_000_000 // SAMPLE_RATE + 1


def frames_of(device):
    pcm = device.capture_pcm()
    return [struct.unpack_from("<hh", pcm, at)
            for at in range(0, len(pcm), BYTES_PER_FRAME)]


def constant_pcm(frames, left, right=None):
    right = left if right is None else right
    return b"".join(struct.pack("<hh", left, right) for _ in range(frames))


class AudioDeviceTests(unittest.TestCase):
    def make(self):
        clock = Clock()
        return AudioDevice(clock), clock

    def test_voices_are_limited_and_reusable(self):
        device, _clock = self.make()
        handles = [device.create_voice() for _ in range(MAX_VOICES)]
        self.assertEqual(handles, list(range(1, MAX_VOICES + 1)))
        self.assertEqual(device.create_voice(), 0)
        self.assertTrue(device.release_voice(3))
        self.assertFalse(device.release_voice(3))
        self.assertEqual(device.create_voice(), 3)

    def test_submitted_buffer_plays_with_the_guest_clock(self):
        device, clock = self.make()
        handle = device.create_voice()
        self.assertTrue(device.submit(handle, constant_pcm(480, 1000), 480))
        self.assertEqual(device.capture_pcm(), b"")
        clock.set_frames(200)
        device.sync()
        self.assertEqual(len(frames_of(device)), 200)
        self.assertEqual(device.position(handle), 200)
        clock.set_frames(480)
        device.sync()
        played = frames_of(device)
        self.assertEqual(played[0], (1000, 1000))
        self.assertEqual(played[-1], (1000, 1000))
        self.assertEqual(device.position(handle), 480)
        # The voice is finished: later frames are silent and the position stays.
        clock.set_frames(600)
        device.sync()
        self.assertEqual(frames_of(device)[480:], [(0, 0)] * 120)
        self.assertEqual(device.position(handle), 480)
        self.assertEqual(device.frames_rendered(), 600)

    def test_volume_scales_with_symmetric_rounding(self):
        device, clock = self.make()
        handle = device.create_voice()
        device.submit(handle, constant_pcm(2, 1000, -1001), 2)
        self.assertTrue(device.set_volume(handle, VOLUME_UNITY // 2))
        clock.set_frames(2)
        device.sync()
        self.assertEqual(frames_of(device)[0], (500, -501))
        # Volumes above unity are clamped rather than amplified.
        self.assertTrue(device.set_volume(handle, 0x20000))
        self.assertTrue(device.submit(handle, constant_pcm(1, 1000), 1))
        clock.set_frames(3)
        device.sync()
        self.assertEqual(frames_of(device)[-1], (1000, 1000))
        # Silence is always silent.
        self.assertTrue(device.set_volume(handle, 0))
        self.assertTrue(device.submit(handle, constant_pcm(1, 1000), 1))
        clock.set_frames(4)
        device.sync()
        self.assertEqual(frames_of(device)[-1], (0, 0))
        self.assertFalse(device.set_volume(99, VOLUME_UNITY))

    def test_independent_channel_gains_compose_with_master_without_double_rounding(self):
        device, clock = self.make()
        handle = device.create_voice()
        # A quarter gain on +/-1 must round to zero, not to +/-1 from
        # performing two successive half-gain roundings.
        self.assertTrue(device.set_volume(handle, VOLUME_UNITY // 2))
        self.assertTrue(device.set_channel_volumes(handle, VOLUME_UNITY // 2, VOLUME_UNITY))
        self.assertTrue(device.submit(handle, struct.pack("<hhhhhh", 1, -1, -1, 1, -3, 3), 3))
        clock.set_frames(3)
        device.sync()
        self.assertEqual(frames_of(device), [(0, -1), (0, 1), (-1, 2)])
        self.assertTrue(device.set_channel_volumes(handle, 0x100000000, 0x20000))
        self.assertTrue(device.submit(handle, constant_pcm(1, 100, -100), 1))
        clock.set_frames(4)
        device.sync()
        self.assertEqual(frames_of(device)[-1], (0, -50))

    def test_channel_gain_changes_apply_only_to_later_frames_and_survive_queue_pause(self):
        device, clock = self.make()
        handle = device.create_voice()
        self.assertTrue(device.submit(handle, constant_pcm(3, 1000, -1001), 3))
        self.assertTrue(device.queue(handle, struct.pack("<hh", 300, -500), 2, channels=1))
        clock.set_frames(1)
        self.assertTrue(device.set_channel_volumes(handle, VOLUME_UNITY // 2, 0))
        clock.set_frames(2)
        self.assertTrue(device.set_paused(handle, True))
        clock.set_frames(4)
        self.assertTrue(device.set_channel_volumes(handle, 0, VOLUME_UNITY // 2))
        self.assertEqual(device.position(handle), 2)
        self.assertTrue(device.set_paused(handle, False))
        # Invalid updates leave the configuration and the playback clock unchanged.
        clock.set_frames(7)
        self.assertFalse(device.set_channel_volumes(99, 0, 0))
        self.assertFalse(device.set_channel_volumes(handle, 0.5, 0))
        self.assertEqual(len(frames_of(device)), 4)
        device.sync()
        self.assertEqual(frames_of(device), [
            (1000, -1001), (500, 0), (0, 0), (0, 0),
            (0, -501), (0, 150), (0, -250)])
        self.assertTrue(device.release_voice(handle))
        self.assertEqual(device.create_voice(), handle)
        self.assertTrue(device.submit(handle, constant_pcm(1, 100, -100), 1))
        clock.set_frames(8)
        device.sync()
        self.assertEqual(frames_of(device)[-1], (100, -100))

    def test_two_voices_can_mix_different_channel_gains_without_cross_talk(self):
        device, clock = self.make()
        first, second = device.create_voice(), device.create_voice()
        self.assertTrue(device.submit(first, constant_pcm(1, 32767, -32768), 1))
        self.assertTrue(device.submit(second, constant_pcm(1, 32767, -32768), 1))
        self.assertTrue(device.set_channel_volumes(first, VOLUME_UNITY, 0))
        self.assertTrue(device.set_channel_volumes(second, VOLUME_UNITY // 2, VOLUME_UNITY))
        clock.set_frames(1)
        device.sync()
        self.assertEqual(frames_of(device), [(32767, -32768)])

    def test_mixer_saturates_instead_of_wrapping(self):
        device, clock = self.make()
        first = device.create_voice()
        second = device.create_voice()
        device.submit(first, constant_pcm(1, 32767, -32768), 1)
        device.submit(second, constant_pcm(1, 32767, -32768), 1)
        clock.set_frames(1)
        device.sync()
        self.assertEqual(frames_of(device), [(32767, -32768)])

    def test_looping_voice_wraps(self):
        device, clock = self.make()
        handle = device.create_voice()
        pcm = b"".join(struct.pack("<hh", value, value) for value in (1, 2, 3))
        self.assertTrue(device.submit(handle, pcm, 3, loop=True))
        clock.set_frames(7)
        device.sync()
        self.assertEqual([frame[0] for frame in frames_of(device)],
                         [1, 2, 3, 1, 2, 3, 1])
        self.assertEqual(device.position(handle), 1)

    def test_partial_loop_plays_intro_once_and_never_plays_tail(self):
        device, clock = self.make()
        handle = device.create_voice()
        pcm = struct.pack("<5h", 10, 20, 30, 40, 50)
        self.assertTrue(device.submit(handle, pcm, 5, loop=True, channels=1))
        self.assertTrue(device.set_loop_region(handle, 1, 4))
        clock.set_frames(10)
        device.sync()
        self.assertEqual(frames_of(device),
                         [(x, x) for x in (10, 20, 30, 40, 20, 30, 40, 20, 30, 40)])
        self.assertEqual(device.position(handle), 1)
        self.assertFalse(device.queue(handle, constant_pcm(1, 99), 1))
        # Replacement resets the region, even on a looping replacement.
        self.assertTrue(device.submit(handle, pcm, 5, loop=True, channels=1))
        clock.set_frames(16)
        device.sync()
        self.assertEqual(frames_of(device)[10:],
                         [(x, x) for x in (10, 20, 30, 40, 50, 10)])

    def test_partial_loop_linear_seam_and_clocked_region_change(self):
        device, clock = self.make()
        handle = device.create_voice()
        device.set_sample_rate(handle, 24000)
        device.set_resampling_mode(handle, RESAMPLE_LINEAR)
        pcm = b"".join(constant_pcm(1, x, -x) for x in (10, 20, 40, 80))
        device.submit(handle, pcm, 4, loop=True)
        self.assertTrue(device.set_loop_region(handle, 1, 3))
        clock.set_frames(6)
        self.assertTrue(device.set_loop_region(handle, 2, 4))
        # Old region renders first; cursor is at frame 1, so it remains
        # in the intro rather than jumping to the new region's start.
        self.assertEqual(device.position(handle), 1)
        clock.set_frames(12)
        device.sync()
        self.assertEqual(frames_of(device), [(x, -x) for x in
                         (10, 15, 20, 30, 40, 30, 20, 30, 40, 60, 80, 60)])
        clock.set_frames(15)
        self.assertTrue(device.set_loop_region(handle, 0, 2))
        self.assertEqual(device.position(handle), 0)
        self.assertEqual(device.voices[handle].phase, 0)
        clock.set_frames(19)
        device.sync()
        self.assertEqual(frames_of(device)[15:], [(x, -x) for x in (10, 15, 20, 15)])

    def test_invalid_loop_regions_leave_buffer_and_clock_unchanged(self):
        device, clock = self.make()
        handle = device.create_voice()
        self.assertFalse(device.set_loop_region(handle, 0, 1))
        device.submit(handle, constant_pcm(4, 20), 4)
        self.assertFalse(device.set_loop_region(handle, 0, 2))
        device.submit(handle, constant_pcm(4, 20), 4, loop=True)
        clock.set_frames(3)
        for start, end in ((-1, 2), (2, 2), (3, 2), (0, 5), (True, 2), (1, 2.5)):
            self.assertFalse(device.set_loop_region(handle, start, end))
        self.assertFalse(device.set_loop_region(99, 0, 1))
        self.assertEqual(device.rendered, 0)
        self.assertEqual((device.voices[handle].loop_start, device.voices[handle].loop_end), (0, 4))
        self.assertTrue(device.set_paused(handle, True))
        self.assertTrue(device.set_loop_region(handle, 1, 2))
        clock.set_frames(5)
        self.assertTrue(device.set_paused(handle, False))
        self.assertEqual(device.position(handle), 1)
        clock.set_frames(9)
        device.sync()
        self.assertEqual(frames_of(device)[3:], [(0, 0)] * 2 + [(20, 20)] * 4)
        self.assertEqual(device.position(handle), 1)

    def test_partial_loop_bulk_fractional_cursor_matches_closed_form(self):
        def run(rate, bulk):
            device, clock = self.make()
            handle = device.create_voice()
            device.set_sample_rate(handle, rate)
            device.set_resampling_mode(handle, RESAMPLE_LINEAR)
            pcm = b"".join(constant_pcm(1, x, -x) for x in (100, 200, 400, 800, 1600))
            device.submit(handle, pcm, 5, loop=True)
            device.set_loop_region(handle, 1, 4)
            end = MAX_CAPTURE_FRAMES + 137
            if not bulk:
                for frame in range(1000, end, 1000):
                    clock.set_frames(frame)
                    device.sync()
            clock.set_frames(end)
            device.sync()
            cursor, phase = divmod(end * rate, SAMPLE_RATE)
            self.assertEqual(device.position(handle), 1 + (cursor - 4) % 3)
            self.assertEqual(device.voices[handle].phase, phase)
            return device.capture_pcm()
        for rate in (44100, 96000):
            with self.subTest(rate=rate):
                bulk = run(rate, True)
                self.assertEqual(bulk, run(rate, False))
                # An independent absolute-time oracle for the start of the
                # retained window, including fractional and multi-frame wraps.
                samples = (200, 400, 800)
                expected = []
                for frame in range(137, 147):
                    whole, fraction = divmod(frame * rate, SAMPLE_RATE)
                    index = (whole - 1) % 3
                    a, b = samples[index], samples[(index + 1) % 3]
                    value = (a * (SAMPLE_RATE - fraction) + b * fraction + SAMPLE_RATE // 2) // SAMPLE_RATE
                    expected.append((value, -value))
                self.assertEqual(list(struct.iter_unpack("<hh", bulk[:40])), expected)

    def test_pause_keeps_position_while_another_voice_keeps_mixing(self):
        device, clock = self.make()
        first = device.create_voice()
        second = device.create_voice()
        pcm = b"".join(constant_pcm(1, value) for value in (1, 2, 3))
        self.assertTrue(device.submit(first, pcm, 3, loop=True))
        self.assertTrue(device.submit(second, constant_pcm(1, 10), 1, loop=True))
        clock.set_frames(1)
        self.assertTrue(device.set_paused(first, True))
        clock.set_frames(4)
        self.assertTrue(device.set_paused(first, False))
        self.assertEqual(device.position(first), 1)
        clock.set_frames(7)
        device.sync()
        self.assertEqual([frame[0] for frame in frames_of(device)],
                         [11, 10, 10, 10, 12, 13, 11])

    def test_paused_voice_does_not_skip_samples_after_a_long_clock_jump(self):
        device, clock = self.make()
        handle = device.create_voice()
        self.assertTrue(device.set_paused(handle, True))
        self.assertTrue(device.submit(handle, constant_pcm(1, 5), 1))
        clock.set_frames(MAX_CAPTURE_FRAMES + 500)
        self.assertTrue(device.set_paused(handle, False))
        self.assertEqual(device.position(handle), 0)
        clock.set_frames(MAX_CAPTURE_FRAMES + 501)
        device.sync()
        self.assertEqual(struct.unpack("<hh", device.capture_pcm()[-4:]), (5, 5))

    def test_capture_keeps_only_the_latest_frames(self):
        device, clock = self.make()
        handle = device.create_voice()
        device.submit(handle, constant_pcm(1, 7), 1, loop=True)
        clock.ticks = 10_000_000                      # ten seconds of guest time
        device.sync()
        self.assertEqual(device.frames_rendered(), 10 * SAMPLE_RATE)
        self.assertEqual(len(device.capture_pcm()),
                         MAX_CAPTURE_FRAMES * BYTES_PER_FRAME)
        # Frames older than the capture window still advanced the loop.
        self.assertEqual(device.position(handle), 0)

    def test_queue_is_bounded_and_submit_replaces_it(self):
        device, clock = self.make()
        handle = device.create_voice()
        self.assertTrue(device.queue(handle, constant_pcm(1, 1), 1))
        for value in range(MAX_PENDING_BUFFERS):
            self.assertTrue(device.queue(handle, constant_pcm(1, 2 + value), 1))
        self.assertFalse(device.queue(handle, constant_pcm(1, 99), 1))
        clock.set_frames(1)
        self.assertEqual(device.position(handle), 0)
        self.assertTrue(device.queue(handle, constant_pcm(1, 88), 1))
        self.assertTrue(device.submit(handle, constant_pcm(1, 11), 1, loop=True))
        self.assertFalse(device.queue(handle, constant_pcm(1, 22), 1))
        clock.set_frames(3)
        device.sync()
        self.assertEqual(frames_of(device), [(1, 1), (11, 11), (11, 11)])

    def test_clock_jump_keeps_the_position_inside_queued_audio(self):
        device, clock = self.make()
        handle = device.create_voice()
        self.assertTrue(device.submit(handle, constant_pcm(2, 1), 2))
        queued = b"".join(constant_pcm(1, value) for value in (2, 3, 4))
        self.assertTrue(device.queue(handle, queued, 3))
        self.assertTrue(device.queue(handle, constant_pcm(1, 5), 1))
        clock.set_frames(MAX_CAPTURE_FRAMES + 3)
        self.assertEqual(device.sync(), MAX_CAPTURE_FRAMES + 3)
        self.assertEqual(device.position(handle), 1)
        self.assertEqual(device.capture_pcm()[:16],
                         constant_pcm(1, 3) + constant_pcm(1, 4)
                         + constant_pcm(1, 5) + constant_pcm(1, 0))

    def test_service_copies_queued_pcm_and_validates_the_frame_count(self):
        memory = Memory()
        memory.map(BUFFER, 0x1000, "rw")
        memory.write(BUFFER, constant_pcm(1, 20))
        device, clock = self.make()
        handle = device.create_voice()
        queue = audio_services(device, memory)[("audio.dll", "QueueBuffer")]
        self.assertTrue(device.submit(handle, constant_pcm(1, 10), 1))
        self.assertEqual(queue(handle, BUFFER, 1), 1)
        self.assertEqual(queue(handle, BUFFER, MAX_BUFFER_FRAMES + 1), 0)
        self.assertEqual(queue(handle, 0x5000, 1), 0)
        memory.write(BUFFER, constant_pcm(1, 99))
        clock.set_frames(3)
        device.sync()
        self.assertEqual(frames_of(device), [(10, 10), (20, 20), (0, 0)])

    def test_source_rate_repeats_or_skips_samples_without_drift(self):
        for rate, expected in ((24000, [1, 1, 2, 2, 3, 3, 4, 4]),
                               (96000, [1, 3])):
            with self.subTest(rate=rate):
                device, clock = self.make()
                handle = device.create_voice()
                self.assertTrue(device.set_sample_rate(handle, rate))
                pcm = b"".join(constant_pcm(1, value) for value in (1, 2, 3, 4))
                self.assertTrue(device.submit(handle, pcm, 4))
                clock.set_frames(len(expected) + 1)
                device.sync()
                self.assertEqual([frame[0] for frame in frames_of(device)], expected + [0])
                self.assertEqual(device.position(handle), 4)

    def test_fractional_phase_survives_queue_and_pause(self):
        device, clock = self.make()
        handle = device.create_voice()
        self.assertTrue(device.set_sample_rate(handle, 32000))
        self.assertTrue(device.submit(handle, constant_pcm(1, 1), 1))
        self.assertTrue(device.queue(handle, constant_pcm(1, 2), 1))
        self.assertTrue(device.queue(handle, constant_pcm(1, 3), 1))
        clock.set_frames(2)  # two output frames = 1 + 1/3 source frames
        self.assertTrue(device.set_paused(handle, True))
        self.assertEqual(device.position(handle), 0)
        clock.set_frames(5)
        self.assertTrue(device.set_paused(handle, False))
        clock.set_frames(9)
        device.sync()
        self.assertEqual([frame[0] for frame in frames_of(device)],
                         [1, 1, 0, 0, 0, 2, 3, 3, 0])
        self.assertEqual(device.position(handle), 1)

    def test_changing_rate_preserves_fractional_position(self):
        device, clock = self.make()
        handle = device.create_voice()
        device.set_sample_rate(handle, 24000)
        pcm = b"".join(constant_pcm(1, value) for value in (1, 2, 3))
        device.submit(handle, pcm, 3)
        clock.set_frames(1)  # half a source frame consumed
        device.set_sample_rate(handle, 48000)
        clock.set_frames(4)
        device.sync()
        self.assertEqual([frame[0] for frame in frames_of(device)], [1, 1, 2, 3])
        self.assertEqual(device.position(handle), 3)
        for rate in (0, 7999, 96001, -1, True):
            self.assertFalse(device.set_sample_rate(handle, rate))
        self.assertFalse(device.set_sample_rate(99, 48000))

    def test_bulk_clock_jump_preserves_the_fractional_loop_cursor(self):
        device, clock = self.make()
        handle = device.create_voice()
        rate = 44100
        device.set_sample_rate(handle, rate)
        pcm = b"".join(constant_pcm(1, value) for value in (1, 2, 3))
        device.submit(handle, pcm, 3, loop=True)
        end = MAX_CAPTURE_FRAMES + 137
        clock.set_frames(end)
        device.sync()
        start = end - MAX_CAPTURE_FRAMES
        expected = [(index * rate // SAMPLE_RATE) % 3 + 1
                    for index in range(start, start + 10)]
        self.assertEqual([frame[0] for frame in frames_of(device)[:10]], expected)
        self.assertEqual(device.position(handle), (end * rate // SAMPLE_RATE) % 3)

    def test_linear_interpolation_has_signed_rounding_and_endpoint_hold(self):
        device, clock = self.make()
        handle = device.create_voice()
        self.assertTrue(device.set_sample_rate(handle, 24000))
        self.assertTrue(device.set_resampling_mode(handle, RESAMPLE_LINEAR))
        self.assertTrue(device.submit(handle, struct.pack("<4h", 1, -1, 2, -2), 2))
        clock.set_frames(5)
        device.sync()
        self.assertEqual(frames_of(device),
                         [(1, -1), (2, -2), (2, -2), (2, -2), (0, 0)])
        self.assertEqual(device.position(handle), 2)

    def test_linear_interpolates_across_queue_and_keeps_fraction_when_paused(self):
        device, clock = self.make()
        handle = device.create_voice()
        device.set_sample_rate(handle, 32000)
        device.set_resampling_mode(handle, RESAMPLE_LINEAR)
        device.submit(handle, constant_pcm(1, 300, -300), 1)
        device.queue(handle, constant_pcm(1, 600, -600), 1)
        device.queue(handle, constant_pcm(1, 900, -900), 1)
        clock.set_frames(2)
        device.set_paused(handle, True)
        self.assertEqual(device.position(handle), 0)
        clock.set_frames(5)
        device.set_paused(handle, False)
        clock.set_frames(9)
        device.sync()
        self.assertEqual(frames_of(device), [(x, -x) for x in
                         (300, 500, 0, 0, 0, 700, 900, 900, 0)])
        self.assertEqual(device.position(handle), 1)

    def test_linear_loop_wrap_and_mode_change_are_clocked(self):
        device, clock = self.make()
        handle = device.create_voice()
        device.set_sample_rate(handle, 24000)
        device.submit(handle, struct.pack("<4h", 10, -10, 30, -30), 2,
                      loop=True)
        clock.set_frames(1)    # render a frame using the default hold
        device.set_resampling_mode(handle, RESAMPLE_LINEAR)
        clock.set_frames(4)    # second interpolation crosses the loop seam
        device.set_resampling_mode(handle, RESAMPLE_HOLD)
        clock.set_frames(6)
        device.sync()
        self.assertEqual(frames_of(device),
                         [(x, -x) for x in (10, 20, 30, 20, 10, 10)])
        for mode in (-1, 3, True, 0.5):
            self.assertFalse(device.set_resampling_mode(handle, mode))
        self.assertFalse(device.set_resampling_mode(99, RESAMPLE_LINEAR))

    def test_linear_rate_change_preserves_fraction_and_mixing_order(self):
        device, clock = self.make()
        handle = device.create_voice()
        device.set_sample_rate(handle, 24000)
        device.set_resampling_mode(handle, RESAMPLE_LINEAR)
        device.set_volume(handle, VOLUME_UNITY // 2)
        device.submit(handle, struct.pack("<6h", 0, 0, 4, -4, 8, -8), 3)
        clock.set_frames(1)
        device.set_sample_rate(handle, 48000)
        clock.set_frames(4)
        device.sync()
        self.assertEqual(frames_of(device),
                         [(0, 0), (1, -1), (3, -3), (4, -4)])

    def test_bulk_linear_loop_matches_incremental_capture(self):
        def run(bulk):
            device, clock = self.make()
            handle = device.create_voice()
            device.set_sample_rate(handle, 44100)
            device.set_resampling_mode(handle, RESAMPLE_LINEAR)
            device.submit(handle, struct.pack("<6h", 1, -1, 300, -300,
                                               -400, 400), 3, loop=True)
            end = MAX_CAPTURE_FRAMES + 137
            if not bulk:
                for frame in range(1000, end, 1000):
                    clock.set_frames(frame)
                    device.sync()
            clock.set_frames(end)
            device.sync()
            return device.capture_pcm(), device.position(handle), device.voices[handle].phase
        self.assertEqual(run(True), run(False))

    def test_linear_hold_lookahead_does_not_consume_a_queued_buffer(self):
        device, clock = self.make()
        handle = device.create_voice()
        device.set_sample_rate(handle, 24000)
        device.set_resampling_mode(handle, RESAMPLE_LINEAR)
        device.submit(handle, constant_pcm(1, 100), 1)
        device.queue(handle, constant_pcm(1, 300), 1)
        clock.set_frames(1)
        device.sync()
        self.assertEqual(device.position(handle), 0)
        self.assertEqual(len(device.voices[handle].pending), 1)
        clock.set_frames(2)
        device.sync()
        self.assertEqual(frames_of(device), [(100, 100), (200, 200)])
        self.assertEqual(device.position(handle), 0)
        clock.set_frames(5)
        device.sync()
        self.assertEqual(frames_of(device)[2:], [(300, 300), (300, 300), (0, 0)])

    def test_mono_sample_snapshot_mixes_with_stereo_and_loops(self):
        device, clock = self.make()
        mono = device.create_voice()
        stereo = device.create_voice()
        pcm = bytearray(struct.pack("<2h", 32767, -32768))
        self.assertTrue(device.submit(mono, pcm, 2, loop=True, channels=1))
        pcm[:] = bytes(len(pcm))
        self.assertTrue(device.submit(stereo, constant_pcm(1, 200, -200),
                                      1, loop=True))
        clock.set_frames(4)
        device.sync()
        self.assertEqual(frames_of(device),
                         [(32767, 32567), (-32568, -32768)] * 2)
        self.assertEqual(device.position(mono), 0)

    def test_linear_interpolation_crosses_mixed_format_queue_both_ways(self):
        device, clock = self.make()
        handle = device.create_voice()
        device.set_sample_rate(handle, 24000)
        device.set_resampling_mode(handle, RESAMPLE_LINEAR)
        self.assertTrue(device.submit(handle, struct.pack("<h", 100), 1,
                                      channels=1))
        self.assertTrue(device.queue(handle, constant_pcm(1, 300, -100), 1))
        self.assertTrue(device.queue(handle, struct.pack("<h", -100), 1,
                                     channels=1))
        clock.set_frames(7)
        device.sync()
        self.assertEqual(frames_of(device), [(100, 100), (200, 0), (300, -100),
                                             (100, -100), (-100, -100),
                                             (-100, -100), (0, 0)])
        self.assertEqual(device.position(handle), 1)

    def test_mono_rejections_leave_playing_buffer_and_queue_unchanged(self):
        device, clock = self.make()
        handle = device.create_voice()
        self.assertTrue(device.submit(handle, constant_pcm(1, 50, -50), 1))
        for channels in (0, 3, 1.0, True):
            self.assertFalse(device.submit(handle, b"\0\0", 1, channels=channels))
        self.assertFalse(device.submit(handle, b"\0", 1, channels=1))
        self.assertFalse(device.queue(handle, b"\0\0", 2, channels=1))
        self.assertFalse(device.queue(handle, b"", MAX_BUFFER_FRAMES + 1,
                                      channels=1))
        self.assertTrue(device.queue(handle, struct.pack("<h", 7), 1, channels=1))
        clock.set_frames(3)
        device.sync()
        self.assertEqual(frames_of(device), [(50, -50), (7, 7), (0, 0)])

    def test_mono_guest_memory_reads_only_two_bytes_per_frame(self):
        memory = Memory()
        memory.map(BUFFER, 0x1000, "rw")
        end = BUFFER + 0xffe
        memory.write(end, struct.pack("<h", -321))
        device, clock = self.make()
        services = audio_services(device, memory)
        handle = services[("audio.dll", "CreateVoice")]()
        submit = services[("audio.dll", "SubmitMonoBuffer")]
        queue = services[("audio.dll", "QueueMonoBuffer")]
        self.assertEqual(submit(handle, end, 2), 0)
        self.assertEqual(services[("audio.dll", "SubmitBuffer")](handle, end, 1), 0)
        self.assertEqual(submit(handle, end, 1), 1)
        self.assertEqual(queue(handle, end, 2), 0)
        self.assertEqual(queue(handle, end, 1), 1)
        memory.write(end, b"\0\0")
        clock.set_frames(3)
        device.sync()
        self.assertEqual(frames_of(device), [(-321, -321), (-321, -321), (0, 0)])

    def test_submit_rejects_bad_buffers(self):
        device, _clock = self.make()
        handle = device.create_voice()
        self.assertFalse(device.submit(handle, b"", 0))
        self.assertFalse(device.submit(handle, constant_pcm(1, 1), 2))
        self.assertFalse(device.submit(99, constant_pcm(1, 1), 1))
        self.assertFalse(device.submit(handle, constant_pcm(1, 1),
                                       MAX_BUFFER_FRAMES + 1))
        self.assertTrue(device.submit(handle, constant_pcm(1, 1), 1))
        self.assertEqual(device.position(99), -1)

    def test_services_drive_the_device(self):
        memory = Memory()
        memory.map(BUFFER, 0x1000, "rw")
        memory.write(BUFFER, constant_pcm(4, 100, -100))
        clock = Clock()
        device = AudioDevice(clock)
        services = audio_services(device, memory)
        handle = services[("audio.dll", "CreateVoice")]()
        self.assertEqual(handle, 1)
        self.assertEqual(services[("audio.dll", "SubmitBuffer")](handle, BUFFER, 4, 0), 1)
        self.assertEqual(services[("audio.dll", "SubmitBuffer")](handle, 0x9000, 4, 0), 0)
        self.assertEqual(services[("audio.dll", "SubmitBuffer")](handle, BUFFER, 0, 0), 0)
        self.assertEqual(services[("audio.dll", "SetVoiceVolume")](handle, VOLUME_UNITY), 1)
        self.assertEqual(services[("audio.dll", "SetVoiceVolume")](7, VOLUME_UNITY), 0)
        self.assertEqual(services[("audio.dll", "SetVoicePaused")](7, 1), 0)
        clock.set_frames(2)
        self.assertEqual(services[("audio.dll", "VoicePosition")](handle), 2)
        self.assertEqual(services[("audio.dll", "VoicePosition")](7), 0xFFFFFFFF)
        self.assertEqual(services[("audio.dll", "FramesRendered")](), 2)
        self.assertEqual(frames_of(device)[0], (100, -100))
        self.assertEqual(services[("audio.dll", "ReleaseVoice")](handle), 1)
        self.assertEqual(services[("audio.dll", "ReleaseVoice")](handle), 0)

    def test_placeholders_cover_every_symbol(self):
        placeholders = audio_service_placeholders()
        self.assertEqual({key[1] for key in placeholders}, set(AUDIO_SYMBOLS))
        for callback in placeholders.values():
            self.assertEqual(callback(), 0)


class AudioGuestTests(unittest.TestCase):
    def test_guest_voice_renders_to_a_wav(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audio.exe"
            path.write_bytes(make_audio_pe())
            wav = Path(directory) / "capture.wav"
            result = run_cli("run-pe", str(path), "--audio", "--audio-wav",
                             str(wav))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Audio:", result.stdout)
            self.assertIn("RAX: 1", result.stdout)
            sample_rate, channels, pcm = decode_wav(wav.read_bytes())
        self.assertEqual((sample_rate, channels), (SAMPLE_RATE, CHANNELS))
        frames = len(pcm) // BYTES_PER_FRAME
        self.assertGreater(frames, 1000)
        # The first submitted frame is a square wave at unity volume.
        self.assertEqual(struct.unpack_from("<hh", pcm, 0), (0x1000, -0x1000))

    def test_guest_pauses_and_resumes_audio_in_the_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paused-audio.exe"
            path.write_bytes(make_audio_pe(pause=True))
            wav = Path(directory) / "capture.wav"
            preflight = run_cli("check-pe", str(path), "--audio")
            result = run_cli("run-pe", str(path), "--audio", "--audio-wav",
                             str(wav))
            self.assertEqual(preflight.returncode, 0,
                             preflight.stdout + preflight.stderr)
            self.assertEqual(result.returncode, 0, result.stderr)
            _, _, pcm = decode_wav(wav.read_bytes())
        frames = list(struct.iter_unpack("<hh", pcm))
        self.assertEqual(frames[:20], [(0, 0)] * 20)
        played = [frame for frame in frames if frame != (0, 0)]
        self.assertEqual(played, [(0x1000, -0x1000), (-0x1000, 0x1000)] * 4)

    def test_guest_queues_a_second_buffer_without_a_gap(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "queued-audio.exe"
            path.write_bytes(make_audio_pe(queue=True))
            wav = Path(directory) / "capture.wav"
            preflight = run_cli("check-pe", str(path), "--audio")
            result = run_cli("run-pe", str(path), "--audio", "--audio-wav",
                             str(wav))
            self.assertEqual(preflight.returncode, 0,
                             preflight.stdout + preflight.stderr)
            self.assertEqual(result.returncode, 0, result.stderr)
            _, _, pcm = decode_wav(wav.read_bytes())
        frames = list(struct.iter_unpack("<hh", pcm))
        self.assertEqual(frames[:11], [(0x1000, -0x1000), (-0x1000, 0x1000)] * 4
                         + [(300, -400), (500, -600), (0, 0)])

    def test_guest_sets_the_source_rate_via_import(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rate-audio.exe"
            path.write_bytes(make_audio_pe(sample_rate=24000))
            wav = Path(directory) / "capture.wav"
            preflight = run_cli("check-pe", str(path), "--audio")
            result = run_cli("run-pe", str(path), "--audio", "--audio-wav", str(wav))
            self.assertEqual(preflight.returncode, 0, preflight.stdout + preflight.stderr)
            self.assertEqual(result.returncode, 0, result.stderr)
            rate, _, pcm = decode_wav(wav.read_bytes())
        self.assertEqual(rate, SAMPLE_RATE)
        played = [frame for frame in struct.iter_unpack("<hh", pcm) if frame != (0, 0)]
        self.assertEqual(played, ([(0x1000, -0x1000)] * 2
                                  + [(-0x1000, 0x1000)] * 2) * 4)

    def test_guest_selects_linear_resampling_and_captures_interpolated_wav(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "linear.exe"
            path.write_bytes(make_linear_audio_pe())
            wav = Path(directory) / "capture.wav"
            checked = run_cli("check-pe", str(path), "--audio")
            result = run_cli("run-pe", str(path), "--audio", "--audio-wav", str(wav))
            self.assertEqual(checked.returncode, 0, checked.stderr)
            self.assertEqual(result.returncode, 0, result.stderr)
            rate, channels, pcm = decode_wav(wav.read_bytes())
        self.assertEqual((rate, channels), (SAMPLE_RATE, CHANNELS))
        expected = [(value, -value - 1) for value in
                    (1000, 1500, 2000, 2500, 3000, 3500, 4000, 4000)]
        self.assertEqual(list(struct.iter_unpack("<hh", pcm))[:9],
                         expected + [(0, 0)])

    def test_guest_mono_and_stereo_queue_captures_interpolated_wav(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mono-stereo.exe"
            path.write_bytes(make_linear_audio_pe(mono=True))
            wav = Path(directory) / "capture.wav"
            checked = run_cli("check-pe", str(path), "--audio")
            result = run_cli("run-pe", str(path), "--audio", "--audio-wav", str(wav))
            self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
            self.assertEqual(result.returncode, 0, result.stderr)
            rate, channels, pcm = decode_wav(wav.read_bytes())
        self.assertEqual((rate, channels), (SAMPLE_RATE, CHANNELS))
        expected = [(100, 100), (200, 200), (300, 300), (400, 0),
                    (500, -300), (600, -400), (700, -500), (700, -500), (0, 0)]
        self.assertEqual(list(struct.iter_unpack("<hh", pcm))[:9], expected)

    def test_guest_channel_gains_and_master_volume_are_independent_in_wav(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "channel-gains.exe"
            path.write_bytes(make_linear_audio_pe(mono=True, channel_gains=True))
            wav = Path(directory) / "capture.wav"
            checked = run_cli("check-pe", str(path), "--audio")
            result = run_cli("run-pe", str(path), "--audio", "--audio-wav", str(wav))
            self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
            self.assertEqual(result.returncode, 0, result.stderr)
            rate, channels, pcm = decode_wav(wav.read_bytes())
        self.assertEqual((rate, channels), (SAMPLE_RATE, CHANNELS))
        expected = [(25, 50), (50, 100), (75, 150), (100, 0),
                    (125, -150), (150, -200), (175, -250), (175, -250)]
        captured = list(struct.iter_unpack("<hh", pcm))
        first = next(i for i, frame in enumerate(captured) if frame != (0, 0))
        self.assertEqual(captured[first:first + 9], expected + [(0, 0)])
        self.assertTrue(all(frame == (0, 0) for frame in captured[first + 8:]))

    def test_guest_sets_a_partial_loop_and_captures_the_exact_seam(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "loop.exe"
            path.write_bytes(make_linear_audio_pe(loop_region=True))
            wav = Path(directory) / "capture.wav"
            checked = run_cli("check-pe", str(path), "--audio")
            result = run_cli("run-pe", str(path), "--audio", "--audio-wav", str(wav))
            self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
            self.assertEqual(result.returncode, 0, result.stderr)
            rate, channels, pcm = decode_wav(wav.read_bytes())
        self.assertEqual((rate, channels), (SAMPLE_RATE, CHANNELS))
        actual = list(struct.iter_unpack("<hh", pcm))
        first = next(i for i, sample in enumerate(actual) if sample != (0, 0))
        values = [1000, 1500] + [2000, 2500, 3000, 2500] * 5
        self.assertEqual(actual[first:first + len(values)],
                         [(x, -x - 1) for x in values])

    def test_audio_wav_requires_the_device(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audio.exe"
            path.write_bytes(make_audio_pe())
            wav = Path(directory) / "capture.wav"
            result = run_cli("run-pe", str(path), "--audio-wav", str(wav))
            self.assertFalse(wav.exists())
        self.assertEqual(result.returncode, 1)
        self.assertIn("--audio-wav requires --audio", result.stderr)

    def test_audio_imports_stay_opt_in(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audio.exe"
            path.write_bytes(make_audio_pe())
            result = run_cli("run-pe", str(path))
        self.assertNotEqual(result.returncode, 0)


class WavTests(unittest.TestCase):
    def test_round_trip(self):
        pcm = constant_pcm(3, 1, -1)
        data = encode_wav(pcm, SAMPLE_RATE, CHANNELS)
        self.assertEqual(len(data), 44 + len(pcm))
        self.assertEqual(decode_wav(data), (SAMPLE_RATE, CHANNELS, pcm))
        self.assertEqual(data[:4], b"RIFF")
        self.assertEqual(data[8:16], b"WAVEfmt ")
        self.assertEqual(int.from_bytes(data[40:44], "little"), len(pcm))

    def test_mono_and_channel_counts_round_trip(self):
        pcm = b"".join(struct.pack("<h", value) for value in (1, -1, 2))
        self.assertEqual(decode_wav(encode_wav(pcm, 8000, 1)), (8000, 1, pcm))

    def test_bad_encoder_inputs_are_rejected(self):
        for pcm, rate, channels in ((b"\x00", SAMPLE_RATE, CHANNELS),
                                    (b"", 0, CHANNELS),
                                    (b"", SAMPLE_RATE, 0),
                                    (b"", SAMPLE_RATE, 9),
                                    ("x", SAMPLE_RATE, CHANNELS)):
            with self.subTest(pcm=pcm, rate=rate, channels=channels):
                self.assertRaises(ValueError, encode_wav, pcm, rate, channels)

    def test_bad_decoder_inputs_are_rejected(self):
        good = encode_wav(constant_pcm(2, 5), SAMPLE_RATE, CHANNELS)
        cases = {
            "empty": b"",
            "truncated header": good[:20],
            "truncated data": good[:-2],
            "not riff": b"RIFX" + good[4:],
            "fmt": good[:12] + b"FMT " + good[16:],
        }
        for name, payload in cases.items():
            with self.subTest(name):
                self.assertRaises(ValueError, decode_wav, payload)


def make_audio_pe(pause=False, queue=False, sample_rate=None):
    """Build a fixture that submits PCM and then changes or extends playback."""
    data = make_pe()
    IMAGE_BASE = 0x140000000
    # The import directory holds the descriptor and its null terminator, so the
    # lookup tables start after both of them (0x300 + 40 = 0x328).
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x1100, 40)
    struct.pack_into("<IIIII", data, 0x300, 0x1128, 0, 0, 0x1168, 0x1148)
    for start in (0x328, 0x348):                     # ILT and IAT
        struct.pack_into("<QQQQ", data, start, 0x1172, 0x1180, 0x1190, 0)
    data[0x368:0x372] = b"audio.dll\0"
    if sample_rate is not None:
        control = b"SetVoiceSampleRate\0"
    elif queue:
        control = b"QueueBuffer\0"
    else:
        control = b"SetVoicePaused\0" if pause else b"SetVoiceVolume\0"
    for start, name in ((0x372, b"CreateVoice\0"), (0x380, b"SubmitBuffer\0"),
                        (0x390, control)):
        struct.pack_into("<H", data, start, 0)
        data[start + 2:start + 2 + len(name)] = name
    pcm = b"".join(struct.pack("<hh", value, -value)
                   for value in (0x1000, -0x1000) * 4)
    if queue:
        pcm += struct.pack("<hhhh", 300, -400, 500, -600)
    data[0x3A8:0x3A8 + len(pcm)] = pcm

    code = bytearray(b"\x48\x83\xec\x28")          # sub rsp, 0x28

    def call(rva):
        start = IMAGE_BASE + 0x1000 + len(code)
        code.extend(b"\xff\x15\x00\x00\x00\x00")     # call [rip+disp32]
        struct.pack_into("<i", code, len(code) - 4,
                         IMAGE_BASE + rva - (start + 6))

    def lea_rdx(rva):
        start = IMAGE_BASE + 0x1000 + len(code)
        code.extend(b"\x48\x8d\x15\x00\x00\x00\x00")
        struct.pack_into("<i", code, len(code) - 4,
                         IMAGE_BASE + rva - (start + 7))

    call(0x1148)                                      # CreateVoice()
    code.extend(b"\x89\xc6")                          # mov esi, eax
    code.extend(b"\x89\xf1")                          # mov ecx, esi
    lea_rdx(0x11A8)                                   # lea rdx, [rip+pcm]
    code.extend(b"\x41\xb8\x08\x00\x00\x00")        # mov r8d, 8 frames
    code.extend(b"\x45\x31\xc9")                      # xor r9d, r9d
    call(0x1150)                                      # SubmitBuffer(...)
    code.extend(b"\x89\xf1")                       # mov ecx, esi
    if sample_rate is not None:
        code.extend(b"\xba" + struct.pack("<I", sample_rate))
        call(0x1158)                                  # SetVoiceSampleRate(...)
    elif queue:
        lea_rdx(0x11C8)                              # start of second buffer
        code.extend(bytes.fromhex("41 b8 02 00 00 00"))  # mov r8d, 2
        call(0x1158)                                  # QueueBuffer(...)
    elif pause:
        code.extend(b"\xba\x01\x00\x00\x00")     # mov edx, 1
        call(0x1158)                                  # SetVoicePaused(..., 1)
        code.extend(bytes.fromhex("b9 00 02 00 00 ff c9 75 fc"))  # wait 512 loops
        code.extend(b"\x89\xf1\x31\xd2")            # mov ecx, esi; xor edx, edx
        call(0x1158)                                  # SetVoicePaused(..., 0)
    else:
        code.extend(b"\xba\x00\x00\x01\x00")     # mov edx, 0x10000
        call(0x1158)                                  # SetVoiceVolume(...)
    code.extend(b"\x48\x89\xf0")                      # mov rax, rsi
    code.extend(b"\xb9\x00\x4e\x00\x00")             # mov ecx, 20000
    code.extend(b"\xff\xc9")                          # dec ecx
    code.extend(b"\x75\xfc")                          # jnz -4
    code.extend(b"\xf4")                              # hlt
    data[0x200:0x200 + len(code)] = code
    return data


def make_linear_audio_pe(mono=False, channel_gains=False, loop_region=False,
                         rate=24000, mode=RESAMPLE_LINEAR):
    """A synthetic PE sets the rate/mode before submitting a four-frame ramp."""
    names = ("CreateVoice", "SetVoiceSampleRate", "SetVoiceResamplingMode",
             "SubmitBuffer")
    if mono:
        names = names[:-1] + ("SubmitMonoBuffer", "QueueBuffer")
    if channel_gains:
        names += ("SetVoiceChannelVolumes", "SetVoiceVolume")
    if loop_region:
        names += ("SetVoiceLoopRegion",)
    iat = {name: 0x20C0 + index * 8 for index, name in enumerate(names)}
    code = bytearray.fromhex("48 83 ec 28")

    def emit(hex_code):
        code.extend(bytes.fromhex(hex_code))

    def relative(prefix, target):
        emit(prefix)
        code.extend(struct.pack("<i", target - (0x1000 + len(code) + 4)))

    def call(name):
        relative("ff 15", iat[name])

    call("CreateVoice")
    emit("89 c6 89 f1 ba" + struct.pack("<I", rate).hex())
    call("SetVoiceSampleRate")
    emit("89 f1 ba" + struct.pack("<I", mode).hex())
    call("SetVoiceResamplingMode")
    if channel_gains:
        emit("89 f1 ba 00 80 00 00 41 b8 00 00 01 00")
        call("SetVoiceChannelVolumes")
        emit("89 f1 ba 00 80 00 00")
        call("SetVoiceVolume")
    emit("89 f1")
    relative("48 8d 15", 0x3100)
    if mono:
        emit("41 b8 02 00 00 00 45 31 c9")
        call("SubmitMonoBuffer")
        emit("89 f1")
        relative("48 8d 15", 0x3104)
        emit("41 b8 02 00 00 00")
        call("QueueBuffer")
    else:
        emit("41 b8 04 00 00 00")
        emit("41 b9 01 00 00 00" if loop_region else "45 31 c9")
        call("SubmitBuffer")
    if loop_region:
        emit("89 f1 ba 01 00 00 00 41 b8 03 00 00 00")
        call("SetVoiceLoopRegion")
    emit("b9 00 4e 00 00 ff c9 75 fc f4")  # enough guest time to capture all
    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2100, 0x20C0)
    data[0x500:0x50A] = b"audio.dll\0"
    for index, name in enumerate(names):
        rva = 0x2120 + 0x20 * index
        struct.pack_into("<Q", data, 0x480 + index * 8, rva)
        struct.pack_into("<Q", data, 0x4C0 + index * 8, rva)
        offset = 0x400 + rva - 0x2000
        data[offset:offset + 2 + len(name) + 1] = b"\0\0" + name.encode("ascii") + b"\0"
    if mono:
        struct.pack_into("<6h", data, 0xB00, 100, 300, 500, -300, 700, -500)
    else:
        for index, value in enumerate((1000, 2000, 3000, 4000)):
            struct.pack_into("<hh", data, 0xB00 + index * 4, value, -value - 1)
    return data


if __name__ == "__main__":
    unittest.main()
