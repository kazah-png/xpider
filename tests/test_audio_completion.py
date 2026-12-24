"""One-shot buffer completion records follow the emulated output clock."""
import struct
import unittest
from fractions import Fraction
from math import ceil

from pe_loader import parse_pe
from tests.test_audio import Clock, frames_of, constant_pcm
from tests.test_tls import build_image
from xpider_emu.audio import AudioDevice, audio_service_placeholders, audio_services
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

READ = ("audio.dll", "ReadVoiceCompletion")
STATS = ("audio.dll", "GetVoiceCompletionStats")
RECORD = struct.Struct("<4Q")
OUT = 0x2000
U64 = (1 << 64)-1


class CompletionTests(unittest.TestCase):
    def make(self):
        clock = Clock()
        device = AudioDevice(clock)
        return device, clock, device.create_voice()

    def test_multiple_buffer_completions_in_the_same_output_frame(self):
        dev, clock, voice = self.make()
        dev.set_sample_rate(voice, 96000)
        self.assertTrue(dev.submit(voice, constant_pcm(1, 10), 1, tag=U64))
        self.assertTrue(dev.queue(voice, constant_pcm(1, 20), 1, tag=2))
        self.assertTrue(dev.queue(voice, constant_pcm(3, 30), 3, tag=3))
        clock.set_frames(1)
        self.assertEqual(dev.completions(voice), ((1, U64, 1, 1), (2, 2, 1, 2)))
        clock.set_frames(10)
        self.assertEqual(dev.completions(voice),
                         ((1, U64, 1, 1), (2, 2, 1, 2), (3, 3, 3, 5)))
        self.assertEqual(dev.state(voice)[-2:], (5, 3))
        self.assertEqual(frames_of(dev)[:4], [(10, 10), (30, 30), (30, 30), (0, 0)])

    def test_bulk_and_incremental_clock_have_identical_completion_boundaries(self):
        lengths = (3, 1, 7, 2, 4)
        def run(bulk):
            dev, clock, voice = self.make()
            dev.set_sample_rate(voice, 44100)
            dev.set_resampling_mode(voice, 1)
            dev.set_start_delay(voice, 120007)
            for i, length in enumerate(lengths):
                self.assertTrue(dev.queue(voice, constant_pcm(length, 44), length, tag=i+1))
            end = 250000
            if not bulk:
                for tick in range(4096, end, 4096):
                    clock.set_frames(tick)
                    dev.completions(voice)
            clock.set_frames(end)
            rows = dev.completions(voice)
            total = 0
            expected = []
            for i, length in enumerate(lengths):
                total += length
                expected.append((i+1, i+1, 120007+ceil(Fraction(total*48000, 44100)), total))
            self.assertEqual(rows, tuple(expected))
            return rows, dev.capture_pcm()
        self.assertEqual(run(True), run(False))

    def test_delay_pause_rate_change_replace_and_loop_do_not_invent_completions(self):
        dev, clock, voice = self.make()
        dev.set_sample_rate(voice, 24000)
        dev.set_resampling_mode(voice, 1)
        dev.set_start_delay(voice, 4)
        dev.submit(voice, constant_pcm(1, 5), 1, tag=10)
        dev.queue(voice, constant_pcm(1, 7), 1, tag=20)
        clock.set_frames(5)
        self.assertEqual(dev.completions(voice), ())
        dev.set_paused(voice, True)
        clock.set_frames(10)
        self.assertEqual(dev.completions(voice), ())
        dev.set_sample_rate(voice, 96000)
        dev.set_paused(voice, False)
        clock.set_frames(11)
        self.assertEqual(dev.completions(voice), ((1, 10, 11, 1), (2, 20, 11, 2)))
        dev.submit(voice, constant_pcm(10, 99), 10, tag=30)
        dev.queue(voice, constant_pcm(1, 99), 1, tag=40)
        clock.set_frames(12)
        dev.submit(voice, constant_pcm(2, 5), 2, loop=True)
        clock.set_frames(20)
        self.assertEqual(len(dev.completions(voice)), 2)
        dev.submit(voice, constant_pcm(1, 6), 1)
        clock.set_frames(21)
        self.assertEqual(dev.completions(voice)[-1], (3, 0, 21, 21))
        self.assertTrue(dev.release_voice(voice))
        self.assertIsNone(dev.completions(voice))
        self.assertEqual(dev.create_voice(), voice)
        self.assertEqual(dev.completions(voice), ())

    def test_fifo_overflow_per_voice_and_saturation(self):
        dev, clock, voice = self.make()
        other = dev.create_voice()
        dev.submit(other, constant_pcm(1, 1), 1, tag=99)
        for i in range(300):
            dev.queue(voice, constant_pcm(1, 1), 1, tag=i)
            clock.set_frames(i+1)
            dev.sync()
        self.assertEqual(dev.completion_stats(voice), (256, 44))
        self.assertEqual(dev.completion_stats(other), (1, 0))
        self.assertEqual(dev.completions(other), ((1, 99, 1, 1),))
        self.assertEqual(dev.completions(voice),
                         tuple((i+1, i, i+1, i+1) for i in range(44, 300)))
        obj = dev.voices[voice]
        obj.completion_dropped = U64-1
        obj.consumed_frames = obj.completed_buffers = U64-1
        dev.queue(voice, constant_pcm(1, 1), 1, tag=500)
        dev.queue(voice, constant_pcm(1, 1), 1, tag=501)
        clock.set_frames(302)
        self.assertEqual(dev.completion_stats(voice), (256, U64))
        self.assertEqual(dev.completions(voice)[-2:],
                         ((U64, 500, 301, U64), (U64, 501, 302, U64)))

    def test_rejected_queue_and_failed_sink_preserve_records_at_clock_saturation(self):
        dev, clock, voice = self.make()
        dev.rendered = U64-1
        clock.set_frames(U64-1)
        dev.submit(voice, constant_pcm(1, 1), 1, tag=10)
        for tag in range(11, 15):
            self.assertTrue(dev.queue(voice, constant_pcm(1, 1), 1, tag=tag))
        self.assertFalse(dev.queue(voice, constant_pcm(1, 1), 1, tag=15))
        clock.set_frames(U64+4)
        expected = tuple((i+1, 10+i, U64, i+1) for i in range(5))
        self.assertEqual(dev.completions(voice), expected)
        def fail(_record):
            raise RuntimeError("sink rejected record")
        with self.assertRaises(RuntimeError):
            dev.read_completion(voice, fail)
        self.assertEqual(dev.completions(voice), expected)
        drained = []
        for _ in expected:
            self.assertTrue(dev.read_completion(voice, drained.append))
        self.assertEqual(tuple(drained), expected)
        self.assertFalse(dev.read_completion(voice, drained.append))
        self.assertEqual(dev.completion_stats(voice), (0, 0))

    def test_invalid_queries_and_tags_do_not_consume_or_sync(self):
        dev, clock, voice = self.make()
        memory = Memory()
        memory.map(OUT, 64, "rw", b"!"*64)
        memory.map(0x3000, 32, "r")
        api = audio_services(dev, memory)
        dev.submit(voice, constant_pcm(1, 1), 1, tag=77)
        clock.set_frames(1)
        for name, size in ((READ, 32), (STATS, 16)):
            for pointer in (0, OUT+65-size, 0x3000, 0x4000):
                self.assertEqual(api[name](voice, pointer), 0)
            for handle in (0, 99, True, 1.0):
                self.assertEqual(api[name](handle, OUT), 0)
        for tag in (-1, U64+1, True, 1.0):
            self.assertFalse(dev.queue(voice, constant_pcm(1, 7), 1, tag=tag))
        self.assertEqual(dev.rendered, 0)
        self.assertEqual(memory.read(OUT, 64), b"!"*64)
        self.assertEqual(api[STATS](voice, OUT), 1)
        self.assertEqual(struct.unpack("<IIQ", memory.read(OUT, 16)), (1, 0, 0))
        self.assertEqual(api[READ](voice, OUT+32), 1)
        self.assertEqual(RECORD.unpack(memory.read(OUT+32, 32)), (1, 77, 1, 1))
        saved = memory.read(OUT, 64)
        self.assertEqual(api[READ](voice, OUT), 0)
        self.assertEqual(memory.read(OUT, 64), saved)
        self.assertEqual(api[STATS](voice, OUT), 1)
        self.assertEqual(struct.unpack("<IIQ", memory.read(OUT, 16)), (0, 0, 0))


def guest(batch=False):
    read_symbol = "ReadVoiceCompletions" if batch else READ[1]
    names = ("CreateVoice", "SubmitTaggedBuffer", "QueueTaggedBuffer", read_symbol, STATS[1])
    iat = {name: 0x20C0+i*8 for i, name in enumerate(names)}
    code = bytearray.fromhex("48 83 ec 28")

    def emit(s):
        code.extend(bytes.fromhex(s))

    def rel(s, target):
        emit(s)
        code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))

    def call(name):
        rel("ff 15", iat[name])

    call("CreateVoice")
    emit("89 c6")
    for name, address, count, tag in (("SubmitTaggedBuffer", 0x3100, 3, 0x123456789ABCDEF0),
                                       ("QueueTaggedBuffer", 0x3110, 2, U64)):
        emit("89 f1")
        rel("48 8d 15", address)
        emit("41 b8")
        code.extend(struct.pack("<I", count))
        emit("49 b9")
        code.extend(struct.pack("<Q", tag))
        call(name)
    emit("b9 00 04 00 00 ff c9 75 fc")
    for i, name in enumerate((read_symbol, read_symbol, STATS[1])):
        emit("89 f1")
        rel("48 8d 15", 0x3140+(0 if batch and i == 1 else i)*32)
        if batch and name == read_symbol:
            emit("41 b8 02 00 00 00")
        call(name)
        rel("89 05", 0x31a0+i*4)
    emit("48 83 c4 28 c3")

    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2100, 0x20C0)
    data[0x500:0x50A] = b"audio.dll\0"
    for i, name in enumerate(names):
        rva = 0x2120+0x40*i
        struct.pack_into("<Q", data, 0x480+i*8, rva)
        struct.pack_into("<Q", data, 0x4C0+i*8, rva)
        offset = 0x400+rva-0x2000
        record = b"\0\0"+name.encode("ascii")+b"\0"
        data[offset:offset+len(record)] = record
    data[0xB00:0xB0C] = struct.pack("<6h", 100, -100, 200, -200, 300, -300)
    data[0xB10:0xB18] = struct.pack("<4h", 400, -400, 500, -500)
    return data


class CompletionGuestTests(unittest.TestCase):
    def test_guest_observes_tags_and_exact_capture(self):
        image = parse_pe(guest())
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image, return_from_entry=True)
        cpu = create_pe_cpu(image, return_from_entry=True, audio=True,
                            services=audio_service_placeholders())
        cpu.run(max_steps=10000)
        out = image.image_base+0x3140
        first, second = [RECORD.unpack(cpu.memory.read(out+i*32, 32)) for i in range(2)]
        self.assertEqual((first[0], first[1], first[3]), (1, 0x123456789ABCDEF0, 3))
        self.assertEqual((second[0], second[1], second[3]), (2, U64, 5))
        self.assertEqual(second[2]-first[2], 2)
        self.assertEqual(struct.unpack("<IIQ", cpu.memory.read(out+64, 16)), (0, 0, 0))
        self.assertEqual(struct.unpack("<3I", cpu.memory.read(out+96, 12)), (1, 1, 1))
        self.assertEqual([frame for frame in frames_of(cpu.audio) if frame != (0, 0)],
                         [(i, -i) for i in range(100, 501, 100)])


if __name__ == "__main__":
    unittest.main()
