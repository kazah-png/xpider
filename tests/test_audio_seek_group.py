"""One-boundary rational cursors for groups of synthetic PCM voices."""
import random
import struct
import unittest
from unittest.mock import patch

from tests.test_audio import Clock, frames_of, constant_pcm
from tests.test_audio_seek import pcm
from tests.test_audio_voice_group import state_at, SIZE
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.audio import AudioDevice, MAX_BUFFER_FRAMES, audio_services, audio_service_placeholders
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

SET = "SetVoicePositionGroup"
SRC = 0x10000
HIGH = 0xfacebeef00000000


def encode(records):
    return b"".join(struct.pack("<4I", *r) for r in records)


class SeekGroupTests(unittest.TestCase):
    def make(self):
        clock = Clock()
        device = AudioDevice(clock)
        memory = Memory()
        memory.map(SRC, 256, "rw", b"!" * 256)
        return device, clock, memory, audio_services(device, memory)["audio.dll", SET]

    def test_seeded_cursor_and_pcm_ledger(self):
        d, c, m, seek = self.make()
        rng = random.Random(77351)
        handles = [d.create_voice() for _ in range(8)]
        values = [[(h * 61 + i * 19) * (-1 if h % 2 else 1) for i in range(7)] for h in handles]
        rates = [8000, 24000, 44100, 48000, 60000, 88200, 96000, 16000]
        cursors = [0] * 8
        crossings = [0] * 8
        for h, row, rate in zip(handles, values, rates):
            d.submit(h, pcm(row), 7, loop=True)
            d.set_loop_region(h, 2, 6)
            d.set_sample_rate(h, rate)
        frame = 0
        expected = []
        for _ in range(512):
            advance = rng.randrange(8)
            for _ in range(advance):
                sample = sum(values[i][x // 48000] for i, x in enumerate(cursors))
                expected.append((sample, -sample))
                for i, (x, rate) in enumerate(zip(cursors, rates)):
                    next_x = x + rate
                    crossings[i] += next_x // 48000 - x // 48000
                    if next_x >= 6 * 48000:
                        next_x = 2 * 48000 + (next_x - 6 * 48000) % (4 * 48000)
                    cursors[i] = next_x
            frame += advance
            c.set_frames(frame)
            records = []
            for h in rng.sample(handles, rng.randint(1, 8)):
                pos, phase = rng.randrange(6), rng.randrange(48000)
                records.append((h, pos, phase, 0))
                cursors[h - 1] = pos * 48000 + phase
            raw = encode(records)
            m.write(SRC + 1, raw)
            with patch.object(d, "sync", wraps=d.sync) as sync:
                self.assertEqual(seek(SRC + 1, HIGH | len(records)), 1)
                self.assertEqual(sync.call_count, 1)
            self.assertEqual(m.read(SRC + 1, len(raw)), raw)
            for h in handles:
                state = d.state(h)
                self.assertEqual(state[3:5], divmod(cursors[h - 1], 48000))
                self.assertEqual(state[-2:], (crossings[h - 1], 0))
        self.assertEqual(frames_of(d), expected)

    def test_dynamic_failure_after_queue_promotion_has_no_partial_seek(self):
        d, c, m, seek = self.make()
        a, b, other = [d.create_voice() for _ in range(3)]
        d.submit(a, pcm([10, 20, 30, 40]), 4, tag=1)
        d.submit(b, pcm([100]), 1, tag=2)
        d.queue(b, pcm([200, 300]), 2, tag=3)
        d.submit(other, constant_pcm(1, 7), 1, loop=True)
        c.set_frames(1)
        m.write(SRC, encode(((a, 3, 24000, 0), (b, 2, 0, 0))))
        with patch.object(d, "sync", wraps=d.sync) as sync:
            self.assertEqual(seek(SRC, 2), 0)
            self.assertEqual(sync.call_count, 1)
        self.assertEqual(d.state(a)[3:5], (1, 0))
        self.assertEqual(d.state(b)[3:5], (0, 0))
        self.assertEqual([x[1] for x in d.completions(b)], [2])
        m.write(SRC, encode(((a, 3, 24000, 0), (b, 1, 47999, 0))))
        self.assertEqual(seek(SRC, 2), 1)
        self.assertEqual(d.state(a)[3:5], (3, 24000))
        self.assertEqual(d.state(b)[3:5], (1, 47999))
        self.assertEqual(d.state(a)[-2:], (1, 0))
        self.assertEqual(d.state(other)[-2:], (1, 0))
        c.set_frames(2)
        self.assertEqual(seek(SRC, 2), 0)
        self.assertEqual(d.state(a)[-2:], (2, 1))
        self.assertEqual([x[1] for x in d.completions(b)], [2, 3])

    def test_paused_delay_loop_bounds_and_independent_metadata(self):
        d, c, m, seek = self.make()
        a, b = [d.create_voice() for _ in range(2)]
        d.submit(a, pcm([1, 2, 3, 4]), 4, loop=True, tag=99)
        d.set_loop_region(a, 1, 3)
        d.set_paused(a, True)
        d.set_start_delay(a, 12)
        d.queue(a, pcm([5, 6]), 2, tag=98)
        d.submit(b, pcm([20, 30, 40]), 3)
        before = (d.voice_source_formats(a), d.voice_loop_plan(a), d.voice_play_regions(a))
        c.set_frames(1)
        self.assertFalse(d.seek_voice_group(((b, 0, 0, 0), (a, 3, 0, 0))))
        self.assertEqual(d.state(b)[3:5], (1, 0))
        self.assertTrue(d.seek_voice_group(((a, 0, 47999, 0), (b, 2, 0, 0))))
        self.assertEqual(d.state(a)[3:5], (0, 47999))
        self.assertEqual(d.state(a).delay, 11)
        self.assertEqual(d.state(a)[-2:], (0, 0))
        self.assertEqual((d.voice_source_formats(a), d.voice_loop_plan(a), d.voice_play_regions(a)), before)

    def test_all_static_fields_and_spans_fail_before_sync(self):
        d, c, m, seek = self.make()
        a, b = [d.create_voice() for _ in range(2)]
        d.submit(a, constant_pcm(5, 3), 5, loop=True)
        raw = encode(((a, 1, 4, 0), (b, 2, 3, 0)))
        m.map(0x20000, 16, "r", raw[:16])
        m.map(0x20010, 16, "r", raw[16:])
        m.map(0x21000, 32, "w", raw)
        c.set_frames(2)
        with patch.object(d, "sync", wraps=d.sync) as sync:
            for bad in ((a, 0, 0, 0), (99, 0, 0, 0), (b, MAX_BUFFER_FRAMES, 0, 0),
                        (b, 0, 48000, 0), (b, 0, 0, 1)):
                m.write(SRC, encode(((a, 1, 4, 0), bad)))
                self.assertEqual(seek(SRC, 2), 0)
            m.write(SRC, raw)
            for ptr in (0, -1, True, 2**64-8, SRC+225, 0x20000, 0x21000, []):
                self.assertEqual(seek(ptr, 2), 0)
            for count in (0, 9, True, -1, 1<<64):
                self.assertEqual(seek(SRC, count), 0)
            for records in ([], ((a, True, 0, 0),), ((a, 0, 0, True),), (([], 0, 0, 0),)):
                self.assertFalse(d.seek_voice_group(records))
            self.assertEqual(sync.call_count, 0)
        self.assertEqual(d.rendered, 0)
        self.assertEqual(d.voices[a].position, 0)
        self.assertEqual(m.read(SRC, 32), raw)
        d.release_voice(b)
        with patch.object(d, "sync", wraps=d.sync) as sync:
            self.assertEqual(seek(SRC, 2), 0)
            self.assertEqual(sync.call_count, 0)

    def test_repeated_named_guest_imports_four_engines(self):
        names = ("CreateVoice", SET, "GetVoiceGroupState")
        code = bytearray.fromhex("48 83 ec 28")
        def emit(s): code.extend(bytes.fromhex(s))
        def rel(op, target):
            emit(op)
            code.extend(struct.pack("<i", target - (0x1000 + len(code) + 4)))
        # Handles are pre-created and armed below. Repeated imports exercise
        # service installation, IAT dispatch, and exact group cursor ABI.
        for i in range(2):
            rel("48 8d 0d", 0x3400 + i*32)
            emit("ba 02 00 00 00")
            rel("ff 15", 0x2208 + i*0x40)
            rel("89 05", 0x3100 + i*8)
            rel("48 8d 0d", 0x3600 + i*SIZE)
            emit("ba 90 01 00 00")
            rel("ff 15", 0x2210 + i*0x40)
            rel("89 05", 0x3104 + i*8)
        emit("48 83 c4 28 31 c0 c3")
        image, _ = fixture("audio.dll", names, bytes(code))
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image)
        for backend in backends():
            cpu = create_pe_cpu(image, return_from_entry=True, audio=True,
                                backend=backend, services=audio_service_placeholders())
            try:
                d = cpu.audio
                for _ in range(2):
                    h = d.create_voice()
                    d.set_paused(h, True)
                    d.submit(h, pcm([1, 2, 3, 4]), 4)
                for i in range(2):
                    cpu.memory.map(IMAGE_BASE+0x3400+i*32,32,"r",encode(((1,i,123,0),(2,i+1,456,0))))
                    cpu.memory.map(IMAGE_BASE+0x3600+i*SIZE,SIZE,"rw",b"!"*SIZE)
                cpu.run(1000)
                self.assertEqual(struct.unpack("<4I", cpu.memory.read(IMAGE_BASE+0x3100,16)), (1,)*4)
                for i in range(2):
                    raw = cpu.memory.read(IMAGE_BASE+0x3600+i*SIZE, SIZE)
                    self.assertEqual(state_at(raw,1)[3:5], (i,123))
                    self.assertEqual(state_at(raw,2)[3:5], (i+1,456))
                    self.assertEqual(state_at(raw,1)[-2:], (0,0))
                    self.assertEqual(state_at(raw,2)[-2:], (0,0))
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()
