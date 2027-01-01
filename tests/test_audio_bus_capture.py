"""Checked independent histories of unclipped synthetic mix-bus samples."""
import random
import struct
import unittest

from tests.test_audio import Clock, constant_pcm, frames_of
from tests.test_audio_mix_buses import clamp, scaled
from tests.test_audio_aux_sends import transformed
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.audio import AudioDevice, audio_services, audio_service_placeholders, MAX_CAPTURE_FRAMES
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

U = 65536
MAX = (1 << 64) - 1
HIGH = 0xfacebeef00000000
OUT = 0x10000
ENABLE, RANGE, READ = "SetMixBusCaptureEnabled", "GetMixBusCaptureRange", "ReadMixBusCapture"


def raw(frames):
    return b"".join(struct.pack("<ii", *pair) for pair in frames)


class MixBusCaptureTests(unittest.TestCase):
    def make(self):
        clock = Clock()
        device = AudioDevice(clock)
        memory = Memory()
        memory.map(OUT, 1024, "rw", b"!" * 1024)
        api = audio_services(device, memory)
        return device, clock, memory, lambda name, *args: api["audio.dll", name](*args)

    def test_seeded_four_bus_ledger_unclipped_and_device_independent(self):
        d, c, m, call = self.make()
        rng = random.Random(18534)
        samples = [(32767, -32768), (30001, -30001), (32767, 32767),
                   (-20001, 20001), (1, -1), (-32768, 32767), (20101, 12101), (10101, 16001)]
        voices = [d.create_voice() for _ in samples]
        for h, sample in zip(voices, samples):
            d.submit(h, constant_pcm(1, *sample), 1, loop=True)
        for bus in range(4):
            self.assertEqual(call(ENABLE, HIGH | bus, HIGH | 1), 1)
        histories = [[] for _ in range(4)]
        output = []
        for frame in range(320):
            c.set_frames(frame)
            primaries = [rng.randrange(4) for _ in samples]
            sends = [tuple(0 if i == b else rng.choice((0, 1, U//2, U))
                           for i in range(4)) for b in primaries]
            matrices = [tuple(rng.choice((-U, -32768, 0, 32768, U)) for _ in range(4))
                        for _ in range(4)]
            gains = [rng.choice((0, 32768, U)) for _ in range(4)]
            for h, b, send in zip(voices, primaries, sends):
                d.set_voice_bus(h, b)
                d.set_voice_aux_sends(h, send)
            sums = [[0, 0] for _ in range(4)]
            for sample, primary, send in zip(samples, primaries, sends):
                for b in range(4):
                    for ch in range(2):
                        sums[b][ch] += scaled(sample[ch], U if b == primary else send[b])
            for b in range(4):
                d.set_mix_bus_matrix(b, matrices[b])
                d.set_mix_bus_volume(b, gains[b])
                histories[b].append(transformed(sums[b], matrices[b], gains[b]))
            device_matrix = (U, -U, U, U)
            d.set_device_matrix(device_matrix)
            d.set_device_volume(32768)
            mix = [sum(row[-1][ch] for row in histories) for ch in range(2)]
            output.append(tuple(clamp(x) for x in transformed(mix, device_matrix, 32768)))
        c.set_frames(320)
        d.sync()
        self.assertEqual(frames_of(d), output)
        self.assertTrue(any(abs(x) > 32767 for row in histories for pair in row for x in pair))
        for bus in range(4):
            self.assertEqual(call(RANGE, bus, OUT, 16), 1)
            self.assertEqual(m.read(OUT, 16), struct.pack("<QQ", 0, 320))
            self.assertEqual(d.read_mix_bus_capture(bus, 0, 320), raw(histories[bus]))
            for start, count in ((13, 17), (318, 2), (13, 17)):
                self.assertEqual(call(READ, bus, start, HIGH | count, OUT + 17), 1)
                self.assertEqual(m.read(OUT + 17, 8 * count), raw(histories[bus][start:start+count]))
        self.assertEqual([d.state(h).consumed_frames for h in voices], [320]*8)

    def test_independent_activation_idempotence_and_release(self):
        d, c, m, call = self.make()
        h = d.create_voice()
        d.submit(h, constant_pcm(1, 20000, -30000), 1, loop=True)
        d.set_voice_aux_sends(h, (0, U, 0, 0))
        c.set_frames(10)
        self.assertEqual(call(RANGE, 0, OUT, 16), 0)
        self.assertEqual(d.rendered, 0)
        self.assertEqual(call(ENABLE, 0, 1), 1)
        self.assertEqual(d.mix_bus_capture_range(0), (10, 10))
        c.set_frames(12)
        self.assertEqual(call(ENABLE, 1, 1), 1)
        c.set_frames(14)
        self.assertEqual(call(ENABLE, 0, 1), 1)
        self.assertEqual(d.read_mix_bus_capture(0, 10, 4), raw([(20000, -30000)]*4))
        self.assertEqual(d.read_mix_bus_capture(1, 12, 2), raw([(20000, -30000)]*2))
        self.assertEqual(call(ENABLE, 0, 0), 1)
        self.assertIsNone(d.mix_bus_capture_range(0))
        self.assertIsNone(d.read_mix_bus_capture(0, 10, 1))
        c.set_frames(15)
        d.release_voice(h)
        c.set_frames(18)
        self.assertEqual(call(ENABLE, 0, 1), 1)
        self.assertEqual(d.mix_bus_capture_range(0), (18, 18))
        self.assertEqual(d.read_mix_bus_capture(1, 12, 6), raw([(20000, -30000)]*3 + [(0, 0)]*3))
        c.set_frames(19)
        self.assertEqual(d.read_mix_bus_capture(0, 18, 1), bytes(8))
        self.assertIsNone(d.read_mix_bus_capture(0, 17, 1))
        self.assertEqual(len(d.capture_pcm()), 19*4)

    def test_bulk_and_incremental_window_match_with_large_clock(self):
        end = (1 << 32) + 101
        for bulk in (True, False):
            d, c, _, _ = self.make()
            c.set_frames(end - MAX_CAPTURE_FRAMES - 24)
            d.set_mix_bus_capture_enabled(2, 1)
            h = d.create_voice()
            d.set_voice_bus(h, 2)
            d.submit(h, constant_pcm(1, -30000, 30000), 1, loop=True)
            d.set_mix_bus_matrix(2, (U, -U, -U, U))
            if not bulk:
                for f in range(end - MAX_CAPTURE_FRAMES, end, 4096):
                    c.set_frames(f)
                    d.sync()
            c.set_frames(end)
            begin = end - MAX_CAPTURE_FRAMES
            self.assertEqual(d.mix_bus_capture_range(2), (begin, end))
            self.assertEqual(d.read_mix_bus_capture(2, begin, MAX_CAPTURE_FRAMES),
                             raw([(-60000, 60000)]*MAX_CAPTURE_FRAMES))
            self.assertIsNone(d.read_mix_bus_capture(2, begin-1, 1))
            self.assertIsNone(d.read_mix_bus_capture(2, end-1, 2))
            self.assertEqual(d.read_mix_bus_capture(2, end-1, 1), raw([(-60000, 60000)]))
            c.set_frames(1)
            self.assertEqual(d.mix_bus_capture_range(2), (begin, end))

    def test_ramps_and_paused_voice_capture_at_exact_boundaries(self):
        d, c, _, _ = self.make()
        h = d.create_voice()
        d.submit(h, constant_pcm(1, 20000, -20000), 1, loop=True)
        d.set_voice_aux_send_ramps(h, (0, U, 0, 0), (0, 8, 0, 0))
        d.set_mix_bus_volume_ramp(1, 0, 8)
        d.set_mix_bus_capture_enabled(0, 1)
        d.set_mix_bus_capture_enabled(1, 1)
        c.set_frames(4)
        d.set_paused(h, True)
        c.set_frames(6)
        d.set_paused(h, False)
        c.set_frames(10)
        primary, aux = [], []
        for f in range(10):
            sample = 0 if 4 <= f < 6 else 20000
            gain = min(f, 8)*U//8
            result = scaled(scaled(sample, gain), U-gain)
            primary.append((sample, -sample))
            aux.append((result, -result))
        self.assertEqual(d.read_mix_bus_capture(0, 0, 10), raw(primary))
        self.assertEqual(d.read_mix_bus_capture(1, 0, 10), raw(aux))
        self.assertEqual(frames_of(d), [(clamp(p[0]+a[0]), clamp(p[1]+a[1]))
                                        for p, a in zip(primary, aux)])
        self.assertEqual(d.state(h).consumed_frames, 8)

    def test_argument_and_boundary_failures_do_not_publish_or_sync(self):
        d, c, m, call = self.make()
        self.assertEqual(call(ENABLE, 0, 1), 1)
        m.map(0x20000, 16, "r")
        m.map(0x21000, 15, "rw")
        m.map(MAX-15, 16, "rw")
        c.set_frames(3)
        for bus, enabled in ((4, 1), (0, 2), (0, -1), (True, 1), (-1, 0), (0, True)):
            self.assertEqual(call(ENABLE, bus, enabled), 0)
        for bus, p, size in ((4, OUT, 16), (0, 0, 16), (0, OUT, 15),
                             (0, 0x20000, 16), (0, 0x21000, 16), (0, MAX-14, 16), (1, OUT, 16)):
            self.assertEqual(call(RANGE, bus, p, size), 0)
        for bus, first, count, p in ((1, 0, 1, OUT), (4, 0, 1, OUT),
                                  (0, 0, 0, OUT), (0, 0, MAX_CAPTURE_FRAMES+1, OUT),
                                  (0, MAX, 1, OUT), (0, -1, 1, OUT), (0, True, 1, OUT),
                                  (0, 0, 1, 0), (0, 0, 1, 0x20000),
                                  (0, 0, 2, 0x21000), (0, 0, 2, MAX-14)):
            self.assertEqual(call(READ, bus, first, count, p), 0)
        self.assertEqual(d.rendered, 0)
        self.assertEqual(m.read(OUT, 1024), b"!"*1024)
        self.assertEqual(call(RANGE, 0, MAX-15, 16), 1)
        self.assertEqual(m.read(MAX-15, 16), struct.pack("<QQ", 0, 3))
        self.assertEqual(call(READ, 0, 1, 2, MAX-15), 1)
        self.assertEqual(m.read(MAX-15, 16), bytes(16))
        self.assertEqual(call(READ, 0, 2, 2, OUT), 0)
        self.assertEqual(m.read(OUT, 1024), b"!"*1024)

    def test_authored_four_argument_repeated_imports_across_engines(self):
        code = bytearray.fromhex("48 83 ec 28")
        def rel(op, target):
            code.extend(bytes.fromhex(op))
            code.extend(struct.pack("<i", target - (0x1000+len(code)+4)))
        # Activate via guest and read the same first retained interval twice.
        code.extend(bytes.fromhex("31 c9 ba 01 00 00 00"))
        rel("ff 15", 0x2200)
        rel("89 05", 0x31c0)
        code.extend(bytes.fromhex("b9 00 08 00 00 ff c9 75 fc"))
        for i in range(2):
            code.extend(bytes.fromhex("31 c9"))
            rel("48 8d 15", 0x3100 + 16*i)
            code.extend(bytes.fromhex("41 b8 10 00 00 00"))
            rel("ff 15", 0x2208 + 0x40*i)
            rel("89 05", 0x31c4 + 8*i)
            # Absolute first from returned range, count 8, fourth argument r9.
            code.extend(bytes.fromhex("31 c9"))
            rel("48 8b 15", 0x3100 + 16*i)
            code.extend(bytes.fromhex("41 b8 08 00 00 00"))
            rel("4c 8d 0d", 0x3140 + 64*i)
            rel("ff 15", 0x2210 + 0x40*i)
            rel("89 05", 0x31c8 + 8*i)
        code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
        image, _ = fixture("audio.dll", (ENABLE, RANGE, READ), bytes(code))
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image)
        for backend in backends():
            cpu = create_pe_cpu(image, return_from_entry=True, audio=True,
                                services=audio_service_placeholders(), backend=backend)
            try:
                for _ in range(2):
                    h = cpu.audio.create_voice()
                    cpu.audio.submit(h, constant_pcm(1, 30000, -30000), 1, loop=True)
                cpu.run(20000)
                self.assertEqual(struct.unpack("<5I", cpu.memory.read(IMAGE_BASE+0x31c0, 20)), (1,)*5)
                for i in range(2):
                    first, end = struct.unpack("<QQ", cpu.memory.read(IMAGE_BASE+0x3100+16*i, 16))
                    self.assertGreaterEqual(end-first, 8)
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3140+64*i, 64),
                                     raw([(60000, -60000)]*8))
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
