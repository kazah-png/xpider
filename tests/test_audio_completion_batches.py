"""Bounded PCM completion batches share the single-record FIFO."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_audio import Clock, constant_pcm
from tests.test_audio_completion import guest, RECORD, U64, READ, STATS
from xpider_emu import codegen
from xpider_emu.audio import AudioDevice, audio_service_placeholders, audio_services
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

BATCH = ("audio.dll", "ReadVoiceCompletions")
OUT = 0x2000


class CompletionBatchTests(unittest.TestCase):
    def make(self):
        clock = Clock()
        device = AudioDevice(clock)
        memory = Memory()
        memory.map(OUT, 8192, "rw", b"!"*8192)
        return device, clock, memory, audio_services(device, memory)

    def test_partial_and_empty_reads(self):
        dev, clock, mem, api = self.make()
        voice = dev.create_voice()
        dev.set_sample_rate(voice, 96000)
        for tag in (U64, 22, 33):
            self.assertTrue(dev.queue(voice, constant_pcm(1, 0), 1, tag=tag))
        clock.set_frames(2)
        self.assertEqual(api[BATCH](voice, OUT, 2), 2)
        self.assertEqual(mem.read(OUT, 96), RECORD.pack(1, U64, 1, 1)
                         + RECORD.pack(2, 22, 1, 2) + b"!"*32)
        self.assertEqual(api[READ](voice, OUT+64), 1)
        self.assertEqual(mem.read(OUT+64, 32), RECORD.pack(3, 33, 2, 3))
        saved = mem.read(OUT, 96)
        self.assertEqual(api[BATCH](voice, OUT, 3), 0)
        self.assertEqual(mem.read(OUT, 96), saved)
        self.assertEqual(dev.completion_stats(voice), (0, 0))
        self.assertEqual(dev.state(voice)[-2:], (3, 3))

    def test_invalid_queries_check_full_capacity_before_sync(self):
        dev, clock, mem, api = self.make()
        voice = dev.create_voice()
        mem.map(0x5000, 64, "r")
        dev.queue(voice, constant_pcm(1, 0), 1, tag=5)
        clock.set_frames(1)
        for capacity in (0, -1, 257, U64, True, 1.0):
            self.assertEqual(api[BATCH](voice, OUT, capacity), 0)
        for handle in (0, 99, True, 1.0):
            self.assertEqual(api[BATCH](handle, OUT, 2), 0)
        for pointer in (0, OUT+8192-63, 0x5000, 0x6000):
            self.assertEqual(api[BATCH](voice, pointer, 2), 0)
        self.assertEqual(dev.rendered, 0)
        self.assertEqual(mem.read(OUT, 8192), b"!"*8192)
        self.assertEqual(api[BATCH](voice, OUT+8192-64, 2), 1)
        self.assertEqual(mem.read(OUT+8192-64, 64), RECORD.pack(1, 5, 1, 1)+b"!"*32)

    def test_failed_sink_preserves_fifo_and_invalid_capacity_does_not_sync(self):
        dev, clock, _, _ = self.make()
        voice = dev.create_voice()
        for tag in (1, 2, 3):
            dev.queue(voice, constant_pcm(1, 0), 1, tag=tag)
        clock.set_frames(3)
        def fail(_records):
            raise RuntimeError("sink rejected batch")
        for capacity in (0, -1, 257, True, 1.0):
            self.assertEqual(dev.read_completions(voice, capacity, fail), 0)
        self.assertEqual(dev.rendered, 0)
        with self.assertRaises(RuntimeError):
            dev.read_completions(voice, 3, fail)
        expected = tuple((i, i, i, i) for i in range(1, 4))
        self.assertEqual(dev.completions(voice), expected)
        rows = []
        self.assertEqual(dev.read_completions(voice, 256, rows.extend), 3)
        self.assertEqual(tuple(rows), expected)
        self.assertEqual(dev.read_completions(voice, 3, fail), 0)

    def test_full_batch_after_overflow_preserves_other_voice_and_loss(self):
        dev, clock, mem, api = self.make()
        voice, other = dev.create_voice(), dev.create_voice()
        dev.queue(other, constant_pcm(1, 0), 1, tag=99)
        for i in range(300):
            dev.queue(voice, constant_pcm(1, 0), 1, tag=i)
            clock.set_frames(i+1)
            dev.sync()
        self.assertEqual(api[BATCH](voice, OUT, 256), 256)
        self.assertEqual(mem.read(OUT, 8192), b"".join(
            RECORD.pack(i+1, i, i+1, i+1) for i in range(44, 300)))
        self.assertEqual(api[STATS](voice, OUT), 1)
        self.assertEqual(struct.unpack("<IIQ", mem.read(OUT, 16)), (0, 0, 44))
        self.assertEqual(dev.completions(other), ((1, 99, 1, 1),))
        self.assertEqual(api[BATCH](other, OUT, 1), 1)
        self.assertEqual(RECORD.unpack(mem.read(OUT, 32)), (1, 99, 1, 1))

    def test_seeded_batches_match_independent_single_drains(self):
        rng = random.Random(72)
        a, ac, _, _ = self.make()
        b, bc, _, _ = self.make()
        va = [a.create_voice() for _ in range(4)]
        vb = [b.create_voice() for _ in range(4)]
        tick = 0
        for i in range(2048):
            slot = rng.randrange(4)
            count = rng.randint(1, 9)
            rate = rng.choice((8000, 24000, 44100, 48000, 96000))
            for dev, voice in ((a, va[slot]), (b, vb[slot])):
                dev.set_sample_rate(voice, rate)
                dev.queue(voice, constant_pcm(count, 0), count, tag=i)
            tick += rng.randrange(0, 40)
            ac.set_frames(tick)
            bc.set_frames(tick)
            capacity = rng.randint(1, 8)
            batch, singles = [], []
            n = a.read_completions(va[slot], capacity, batch.extend)
            for _ in range(capacity):
                if not b.read_completion(vb[slot], singles.append):
                    break
            self.assertEqual(n, len(singles))
            self.assertEqual(batch, singles)
            for av, bv in zip(va, vb):
                self.assertEqual(a.completions(av), b.completions(bv))


class CompletionBatchGuestTests(unittest.TestCase):
    def test_guest_batch_and_stats_across_engines(self):
        image = parse_pe(guest(batch=True))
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
                cpu.run(max_steps=10000)
                out = image.image_base+0x3140
                first, second = [RECORD.unpack(cpu.memory.read(out+i*32, 32)) for i in range(2)]
                self.assertEqual((first[0], first[1], first[3]), (1, 0x123456789ABCDEF0, 3))
                self.assertEqual((second[0], second[1], second[3]), (2, U64, 5))
                self.assertEqual(second[2]-first[2], 2)
                self.assertEqual(struct.unpack("<IIQ", cpu.memory.read(out+64, 16)), (0, 0, 0))
                self.assertEqual(struct.unpack("<3I", cpu.memory.read(out+96, 12)), (2, 0, 1))


if __name__ == "__main__":
    unittest.main()
