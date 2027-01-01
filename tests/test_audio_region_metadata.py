"""Original source geometry survives trim admission, without retaining samples."""
import random
import struct
import unittest

from tests.test_audio import Clock
from tests.test_audio_play_regions import (
    SUBMIT, QUEUE, descriptor, admission, guest,
)
from tests.test_audio_loop_formats import fixture, prepare, SRC, TABLE, DESC, OUT, MAX
from tests.test_audio_source_formats import FORMATS
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.audio import AudioDevice, audio_service_placeholders, audio_services
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

NAME = "GetVoicePlayRegions"
SIZE = 128


def record(current=None, pending=()):
    result = struct.pack("<II", int(current is not None), len(pending))
    for item in (current, *pending):
        result += struct.pack("<Q4I", *(item or (0, 0, 0, 0)), 0)
    return result + bytes(24 * (4 - len(pending)))


class RegionMetadataTests(unittest.TestCase):
    def make(self):
        c = Clock()
        d = AudioDevice(c)
        v = d.create_voice()
        m = Memory()
        for address, size in ((SRC, 1024), (TABLE, 128), (DESC, 48), (OUT, 512)):
            m.map(address, size, "rw")
        return d, c, v, m, audio_services(d, m)

    def test_all_twenty_two_layouts_and_legacy_full_extent(self):
        for suffix, fmt in FORMATS:
            d, c, v, m, api = self.make()
            address = prepare(m, fmt, 7)
            m.write(DESC, descriptor(MAX, fmt, (2, 6), (0, 2, 1)))
            self.assertEqual(api["audio.dll", SUBMIT](v, address, 7, DESC), 1)
            m.write(DESC, descriptor(0, fmt, (4, 5)))
            self.assertEqual(api["audio.dll", QUEUE](v, address, 7, DESC), 1)
            self.assertTrue(admission(d, v, fmt, 3, fixture(fmt, range(3)), None,
                                      queue=True, tag=0))
            expected = ((MAX, 7, 2, 6), ((0, 7, 4, 5), (0, 3, 0, 3)))
            self.assertEqual(d.voice_play_regions(v), expected, suffix)
            self.assertEqual(api["audio.dll", NAME](v, OUT, SIZE), 1)
            self.assertEqual(m.read(OUT, SIZE), record(*expected))
            self.assertEqual(d.state(v).buffer_frames, 4)
            self.assertEqual(d.voice_source_formats(v).current.frames, 4)
            m.write(SRC, bytes(1024))
            m.write(TABLE, bytes(128))
            m.write(DESC, bytes(48))
            self.assertEqual(d.voice_play_regions(v), expected)
            c.set_frames(6)
            self.assertEqual(d.voice_play_regions(v),
                             ((0, 7, 4, 5), ((0, 3, 0, 3),)))
            c.set_frames(7)
            self.assertEqual(d.voice_play_regions(v), ((0, 3, 0, 3), ()))
            c.set_frames(10)
            self.assertEqual(d.voice_play_regions(v), (None, ()))
            self.assertIsNone(d.voices[v].play_region)

    def test_seeded_independent_fifo_geometry_and_retirement(self):
        d, c, v, m, api = self.make()
        rng = random.Random(0xB0A4D)
        ledger = []
        cursor = tick = 0
        paused = False
        for seq in range(4096):
            action = rng.randrange(8)
            if action < 4:
                _, fmt = rng.choice(FORMATS)
                n = rng.randrange(1, 16)
                lo = rng.randrange(n)
                hi = rng.randrange(lo + 1, n + 1)
                tag = rng.choice((0, seq, MAX))
                append = action != 0
                candidate = (tag, n, lo, hi)
                result = admission(d, v, fmt, n, fixture(fmt, range(n)), (lo, hi),
                                   queue=append, tag=tag)
                if not append:
                    ledger = [candidate]
                    cursor = 0
                    self.assertTrue(result)
                elif len(ledger) < 5:
                    ledger.append(candidate)
                    self.assertTrue(result)
                else:
                    self.assertFalse(result)
            elif action == 4:
                paused = not paused
                self.assertTrue(d.set_paused(v, paused))
            elif action == 5:
                self.assertEqual(d.flush_queue(v), max(0, len(ledger)-1))
                ledger = ledger[:1]
            elif action == 6:
                self.assertTrue(d.stop_voice(v))
                ledger = []
                cursor = 0
            else:
                position = rng.randrange(16)
                accepted = bool(ledger and position < ledger[0][3]-ledger[0][2])
                self.assertEqual(d.seek_voice(v, position), accepted)
                if accepted:
                    cursor = position
            elapsed = rng.randrange(10)
            tick += elapsed
            c.set_frames(tick)
            if not paused:
                for _ in range(elapsed):
                    if ledger:
                        cursor += 1
                        if cursor == ledger[0][3]-ledger[0][2]:
                            ledger.pop(0)
                            cursor = 0
            expected = (ledger[0] if ledger else None, tuple(ledger[1:]))
            self.assertEqual(d.voice_play_regions(v), expected)
            self.assertEqual(api["audio.dll", NAME](v, OUT, SIZE), 1)
            self.assertEqual(m.read(OUT, SIZE), record(*expected))

    def test_loop_lookahead_and_rate_controls_keep_original_geometry(self):
        d, c, v, _, _ = self.make()
        self.assertTrue(d.submit(v, bytes(48), 12, tag=MAX,
                                 play_region=(4, 9), loop_region=(1, 3, 4)))
        self.assertTrue(d.queue(v, bytes(40), 10, tag=MAX, play_region=(7, 10)))
        metadata = ((MAX, 12, 4, 9), ((MAX, 10, 7, 10),))
        self.assertTrue(d.set_sample_rate(v, 96000))
        self.assertTrue(d.set_resampling_mode(v, 2))
        c.set_frames(4)
        self.assertEqual(d.voice_play_regions(v), metadata)
        self.assertEqual(d.state(v).buffer_frames, 5)
        self.assertTrue(d.seek_voice(v, 1, 12000))
        self.assertEqual(d.voice_play_regions(v), metadata)
        self.assertEqual(d.flush_queue(v), 1)
        self.assertEqual(d.voice_play_regions(v), (metadata[0], ()))
        self.assertTrue(d.stop_voice(v))
        self.assertEqual(d.voice_play_regions(v), (None, ()))
        self.assertTrue(d.submit(v, bytes(8), 2))
        self.assertEqual(d.voice_play_regions(v), ((0, 2, 0, 2), ()))

    def test_invalid_span_and_size_never_sync_or_publish(self):
        d, c, v, m, api = self.make()
        call = api["audio.dll", NAME]
        self.assertTrue(d.submit(v, bytes(16), 4, play_region=(1, 3)))
        m.write(OUT, bytes([0xA5])*512)
        m.map(0x20000, 127, "rw")
        m.map(0x2007f, 1, "rw")
        m.map(0x21000, 128, "r")
        c.set_frames(2)
        for size in (0, True, 127, 129, (1 << 32)+SIZE, MAX+1, -1):
            self.assertEqual(call(v, OUT, size), 0)
        for addr in (0, True, 0x20000, 0x21000, MAX, MAX+1):
            self.assertEqual(call(v, addr, SIZE), 0)
        for handle in (True, 0, MAX):
            self.assertEqual(call(handle, OUT, SIZE), 0)
        self.assertEqual(d.rendered, 0)
        self.assertEqual(m.read(OUT, 512), bytes([0xA5])*512)
        self.assertEqual(call(v, OUT, SIZE), 1)
        self.assertEqual(m.read(OUT, SIZE), record())
        self.assertEqual(m.read(OUT+SIZE, 384), bytes([0xA5])*384)

    def test_duplicate_tags_snapshot_and_voice_release(self):
        d, c, v, m, api = self.make()
        call = api["audio.dll", NAME]
        self.assertTrue(d.submit(v, bytes(20), 5, tag=0, play_region=(1, 2)))
        prior = d.voice_play_regions(v)
        for i in range(4):
            self.assertTrue(d.queue(v, bytes(24), 6, tag=0, play_region=(i, i+2)))
        self.assertEqual(prior, ((0, 5, 1, 2), ()))
        self.assertFalse(d.queue(v, bytes(4), 1))
        m.map(MAX-SIZE+1, SIZE, "rw")
        self.assertEqual(call(v, MAX-SIZE+1, SIZE), 1)
        self.assertEqual(m.read(MAX-SIZE+1, SIZE),
                         record((0, 5, 1, 2), tuple((0, 6, i, i+2) for i in range(4))))
        self.assertTrue(d.release_voice(v))
        self.assertIsNone(d.voice_play_regions(v))
        self.assertEqual(call(v, OUT, SIZE), 0)
        w = d.create_voice()
        self.assertEqual(d.voice_play_regions(w), (None, ()))

    def test_authored_guest_queries_before_and_after_replacement(self):
        self.assertIn(("audio.dll", NAME), audio_service_placeholders())
        image = guest(NAME)
        for backend in backends():
            cpu = create_pe_cpu(image, return_from_entry=True, audio=True,
                                services=audio_service_placeholders(), backend=backend)
            try:
                cpu.memory.write(IMAGE_BASE+0x3100, bytes(24))
                cpu.memory.write(IMAGE_BASE+0x3120, struct.pack("<2Q", IMAGE_BASE+0x3100, IMAGE_BASE+0x3106))
                cpu.memory.write(IMAGE_BASE+0x3130, descriptor(7, (2,4,3,1), (1,3), (0,2,1)))
                cpu.memory.write(IMAGE_BASE+0x3160, descriptor(8, (2,2,2,2), (0,1)))
                cpu.memory.write(IMAGE_BASE+0x31b0, descriptor(MAX, (2,4,3,1), (2,3)))
                cpu.run(10000)
                self.assertEqual(struct.unpack("<6I", cpu.memory.read(IMAGE_BASE+0x3190,24)), (1,)*6)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3000, SIZE),
                                 record((7,3,1,3), ((8,3,0,1),)))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3080, SIZE), record((MAX,3,2,3)))
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
