"""Explicit synthetic voice cancellation without fictitious completion records."""
import struct
import unittest

from pe_loader import parse_pe
from tests.test_audio import Clock, constant_pcm, frames_of
from tests.test_tls import build_image
from xpider_emu import codegen
from xpider_emu.native import load_library
from xpider_emu.audio import (AudioDevice, audio_service_placeholders, audio_services,
                              MAX_PENDING_BUFFERS, VOLUME_UNITY, VOICE_STATE_LAYOUT)
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

FLUSH = ("audio.dll", "FlushVoiceQueue")
STOP = ("audio.dll", "StopVoice")
INVALID = 0xffffffff


class QueueControlTests(unittest.TestCase):
    def make(self):
        clock = Clock()
        dev = AudioDevice(clock)
        return dev, clock, dev.create_voice()

    def test_flush_preserves_fractional_cursor_but_removes_linear_lookahead(self):
        dev, clock, voice = self.make()
        dev.set_sample_rate(voice, 24000)
        dev.set_resampling_mode(voice, 1)
        dev.submit(voice, constant_pcm(1, 100, -100), 1, tag=1)
        dev.queue(voice, constant_pcm(1, 300, -300), 1, tag=2)
        clock.set_frames(1)
        self.assertEqual(dev.flush_queue(voice), 1)
        state = dev.state(voice)
        self.assertEqual((state.pending, state.position, state.phase), (0, 0, 24000))
        self.assertEqual(dev.flush_queue(voice), 0)
        clock.set_frames(3)
        dev.sync()
        self.assertEqual(frames_of(dev), [(100, -100), (100, -100), (0, 0)])
        self.assertEqual(dev.completions(voice), ((1, 1, 2, 1),))
        self.assertEqual(dev.state(voice)[-2:], (1, 1))

    def test_flush_synchronizes_first_and_preserves_already_completed_records(self):
        dev, clock, voice = self.make()
        dev.set_sample_rate(voice, 96000)
        dev.set_resampling_mode(voice, 2)
        for tag, sample in enumerate((10, 30, 50, 70, 90), 1):
            self.assertTrue(dev.queue(voice, constant_pcm(1, sample), 1, tag=tag))
        clock.set_frames(1)
        # 1 and 2 have completed, 3 is current, only 4 and 5 are pending.
        self.assertEqual(dev.flush_queue(voice), 2)
        self.assertEqual(dev.completions(voice), ((1, 1, 1, 1), (2, 2, 1, 2)))
        self.assertEqual(dev.state(voice).pending, 0)
        clock.set_frames(3)
        dev.sync()
        self.assertEqual(frames_of(dev), [(20, 20), (50, 50), (0, 0)])
        self.assertEqual(dev.completions(voice)[-1], (3, 3, 2, 3))
        self.assertEqual(dev.state(voice)[-2:], (3, 3))

    def test_full_queue_flush_reclaims_capacity_without_touching_other_voice(self):
        dev, clock, voice = self.make()
        other = dev.create_voice()
        dev.submit(voice, constant_pcm(2, 10), 2, tag=1)
        dev.submit(other, constant_pcm(2, 100), 2, tag=99)
        dev.queue(other, constant_pcm(1, 200), 1, tag=100)
        dev.set_start_delay(voice, 4)
        dev.set_paused(voice, True)
        for tag in range(2, 2 + MAX_PENDING_BUFFERS):
            self.assertTrue(dev.queue(voice, constant_pcm(1, 1000), 1, tag=tag))
        self.assertFalse(dev.queue(voice, constant_pcm(1, 7), 1))
        self.assertEqual(dev.flush_queue(voice), MAX_PENDING_BUFFERS)
        self.assertEqual(dev.state(voice)[:7], (11, 0, 2, 0, 0, 48000, 4))
        self.assertEqual(dev.state(other).pending, 1)
        self.assertTrue(dev.queue(voice, constant_pcm(1, 20), 1, tag=10))
        clock.set_frames(3)
        dev.set_paused(voice, False)
        clock.set_frames(8)
        dev.sync()
        self.assertEqual(frames_of(dev), [(100, 100), (100, 100), (200, 200), (0, 0),
                                         (10, 10), (10, 10), (20, 20), (0, 0)])
        self.assertEqual(dev.completions(voice), ((1, 1, 6, 2), (2, 10, 7, 3)))
        self.assertEqual(dev.completions(other), ((1, 99, 2, 2), (2, 100, 3, 3)))

    def test_stop_discards_partial_current_and_queue_preserving_configuration(self):
        dev, clock, voice = self.make()
        dev.set_sample_rate(voice, 24000)
        dev.set_resampling_mode(voice, 1)
        dev.set_channel_volumes(voice, VOLUME_UNITY, VOLUME_UNITY//2)
        dev.submit(voice, constant_pcm(1, 100, 100), 1, tag=10)
        clock.set_frames(2)
        dev.sync()
        dev.submit(voice, constant_pcm(5, 200, 200), 5, tag=20)
        dev.queue(voice, constant_pcm(1, 300, 300), 1, tag=30)
        clock.set_frames(5)
        self.assertTrue(dev.stop_voice(voice))
        self.assertEqual(dev.state(voice), (0, 0, 5, 1, 24000, 24000, 0, 1, 2, 1))
        self.assertEqual(dev.voices[voice].pcm, b"")
        self.assertEqual(dev.completions(voice), ((1, 10, 2, 1),))
        clock.set_frames(7)
        self.assertTrue(dev.stop_voice(voice))
        self.assertTrue(dev.queue(voice, constant_pcm(1, 400, 400), 1, tag=40))
        clock.set_frames(10)
        dev.sync()
        self.assertEqual(frames_of(dev), [(100, 50)]*2+[(200, 100)]*3+[(0, 0)]*2+
                         [(400, 200)]*2+[(0, 0)])
        self.assertEqual(dev.completions(voice), ((1, 10, 2, 1), (2, 40, 9, 3)))
        self.assertEqual(dev.state(voice)[-2:], (3, 2))

    def test_stop_loop_preserves_gate_pause_and_output_clock_envelopes(self):
        dev, clock, voice = self.make()
        dev.submit(voice, constant_pcm(3, 800), 3, True, tag=5)
        dev.set_loop_region(voice, 1, 3)
        dev.set_volume_ramp(voice, 0, 8)
        clock.set_frames(2)
        self.assertEqual(dev.flush_queue(voice), 0)
        dev.set_paused(voice, True)
        dev.set_start_delay(voice, 6)
        clock.set_frames(3)
        self.assertTrue(dev.stop_voice(voice))
        self.assertEqual(dev.state(voice)[:7], (10, 0, 3, 2, 0, 48000, 5))
        self.assertEqual(dev.completions(voice), ())
        self.assertFalse(dev.set_loop_region(voice, 0, 1))
        clock.set_frames(5)
        dev.set_paused(voice, False)
        self.assertTrue(dev.queue(voice, constant_pcm(1, 800), 1, tag=6))
        clock.set_frames(10)
        dev.sync()
        self.assertEqual(frames_of(dev), [(800, 800), (700, 700)]+[(0, 0)]*8)
        self.assertEqual(dev.completions(voice), ((1, 6, 9, 3),))

    def test_invalid_controls_do_not_synchronize_and_idle_flush_is_distinct(self):
        dev, clock, voice = self.make()
        api = audio_services(dev, None)
        self.assertEqual(api[FLUSH](voice), 0)
        self.assertEqual(api[STOP](voice), 1)
        dev.submit(voice, constant_pcm(2, 100), 2)
        dev.queue(voice, constant_pcm(1, 200), 1)
        clock.set_frames(1)
        for handle in (0, 99, True, 1.0, None, []):
            self.assertIsNone(dev.flush_queue(handle))
            self.assertFalse(dev.stop_voice(handle))
            self.assertEqual(api[FLUSH](handle), INVALID)
            self.assertEqual(api[STOP](handle), 0)
        self.assertEqual(dev.rendered, 0)
        self.assertEqual(api[FLUSH](voice), 1)
        self.assertEqual(dev.rendered, 1)
        self.assertEqual(api[STOP](voice), 1)

    def test_bulk_jump_finishes_due_buffers_before_stop(self):
        dev, clock, voice = self.make()
        for tag in range(1, 4):
            dev.queue(voice, constant_pcm(1, tag), 1, tag=tag)
        clock.set_frames(200000)
        self.assertTrue(dev.stop_voice(voice))
        self.assertEqual(dev.completions(voice), tuple((i, i, i, i) for i in range(1, 4)))
        self.assertEqual(dev.state(voice)[-2:], (3, 3))


def guest():
    names = ("CreateVoice", "SubmitTaggedBuffer", "QueueTaggedBuffer", FLUSH[1],
             STOP[1], "GetVoiceState", "ReadVoiceCompletion")
    iat = {name: 0x20c0+i*8 for i, name in enumerate(names)}
    code = bytearray.fromhex("48 83 ec 28")

    def emit(s):
        code.extend(bytes.fromhex(s))

    def rel(s, target):
        emit(s)
        code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))

    def call(name):
        rel("ff 15", iat[name])

    def buffer(name, address, count, tag):
        emit("89 f1")
        rel("48 8d 15", address)
        emit("41 b8")
        code.extend(struct.pack("<I", count))
        emit("49 b9")
        code.extend(struct.pack("<Q", tag))
        call(name)

    call("CreateVoice")
    emit("89 c6")
    buffer("SubmitTaggedBuffer", 0x3000, 40, 10)
    buffer("QueueTaggedBuffer", 0x30a0, 2, 20)
    emit("89 f1")
    call(FLUSH[1])
    rel("89 05", 0x3180)
    # Allow a few output frames before stopping the current buffer.
    emit("b9 40 00 00 00 ff c9 75 fc")
    emit("89 f1")
    call(STOP[1])
    rel("89 05", 0x3184)
    buffer("QueueTaggedBuffer", 0x30b0, 2, 30)
    emit("b9 00 04 00 00 ff c9 75 fc")
    emit("89 f1")
    rel("48 8d 15", 0x3100)
    emit("41 b8 30 00 00 00")
    call("GetVoiceState")
    emit("89 f1")
    rel("48 8d 15", 0x3140)
    call("ReadVoiceCompletion")
    rel("89 05", 0x3188)
    emit("89 f1")
    rel("48 8d 15", 0x3160)
    call("ReadVoiceCompletion")
    rel("89 05", 0x318c)
    emit("48 83 c4 28 c3")

    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2100, 0x20c0)
    data[0x500:0x50a] = b"audio.dll\0"
    for i, name in enumerate(names):
        rva = 0x2120+0x40*i
        struct.pack_into("<Q", data, 0x480+i*8, rva)
        struct.pack_into("<Q", data, 0x4c0+i*8, rva)
        offset = 0x400+rva-0x2000
        record = b"\0\0"+name.encode("ascii")+b"\0"
        data[offset:offset+len(record)] = record
    data[0xa00:0xaa0] = constant_pcm(40, 100, -100)
    data[0xaa0:0xaa8] = constant_pcm(2, 200, -200)
    data[0xab0:0xab8] = constant_pcm(2, 300, -300)
    return data


class QueueControlGuestTests(unittest.TestCase):
    def test_guest_flush_stop_and_restart(self):
        image = parse_pe(guest())
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image, return_from_entry=True)
        for backend in ("interpreter", "jit", "native", "block"):
            if backend == "native" and load_library() is None:
                continue
            if backend == "block" and not codegen.available():
                continue
            with self.subTest(backend=backend):
                cpu = create_pe_cpu(image, return_from_entry=True, audio=True,
                                    services=audio_service_placeholders(), backend=backend)
                if cpu.native_runner is not None:
                    self.addCleanup(cpu.native_runner.close)
                cpu.run(max_steps=10000)
                self.assertEqual(struct.unpack("<4I", cpu.memory.read(image.image_base+0x3180, 16)),
                                 (1, 1, 1, 0))
                state = VOICE_STATE_LAYOUT.unpack(cpu.memory.read(image.image_base+0x3100, 48))
                first = state[-2]-2
                self.assertTrue(0 < first < 40)
                self.assertEqual(state, (0, 0, 2, 2, 0, 48000, 0, 0, first+2, 1))
                ordinal, tag, _, consumed = struct.unpack("<4Q", cpu.memory.read(image.image_base+0x3140, 32))
                self.assertEqual((ordinal, tag, consumed), (1, 30, first+2))
                self.assertEqual([frame for frame in frames_of(cpu.audio) if frame != (0, 0)],
                                 [(100, -100)]*first+[(300, -300)]*2)


if __name__ == "__main__":
    unittest.main()
