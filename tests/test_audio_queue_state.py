"""Non-consuming metadata snapshots of the bounded synthetic PCM FIFO."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_audio import Clock, constant_pcm
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image, IMAGE_BASE
from xpider_emu.audio import AudioDevice, audio_services, audio_service_placeholders
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

GET = "GetVoiceQueueState"
SIZE = 96
OUT = 0x10000
HIGH = 0xfacebeef00000000
MAX = (1 << 64) - 1


def expected(current=None, pending=(), loop=None):
    """Independent byte layout, with all absent and unused fields zero."""
    start, end, repeats = loop or (0, 0, 0)
    header = struct.pack("<IIII", int(current is not None), len(pending), start, end)
    tag, count = current or (0, 0)
    entries = [struct.pack("<QI", tag, count) + repeats.to_bytes(4, "little")]
    entries += [struct.pack("<QI", tag, count) + bytes(4) for tag, count in pending]
    return header + b"".join(entries) + bytes(16 * (5 - len(entries)))


class VoiceQueueStateTests(unittest.TestCase):
    def make(self):
        clock = Clock()
        device = AudioDevice(clock)
        memory = Memory()
        memory.map(OUT, 256, "rw", b"!" * 256)
        voice = device.create_voice()
        return device, clock, memory, voice, audio_services(device, memory)["audio.dll", GET]

    def check(self, device, memory, voice, get, current=None, pending=(), loop=None):
        self.assertEqual(get(voice, OUT + 1, HIGH | SIZE), 1)
        self.assertEqual(memory.read(OUT, 98), b"!" + expected(current, pending, loop) + b"!")
        self.assertEqual(device.queue_state(voice), (current, tuple(pending), loop))

    def test_fifo_tag_identity_crossings_and_completion_history(self):
        d, c, m, v, get = self.make()
        self.check(d, m, v, get)
        self.assertTrue(d.submit(v, constant_pcm(1, 0), 1, tag=MAX))
        self.assertTrue(d.queue(v, constant_pcm(1, 0), 1, tag=0))
        for tag, count in ((7, 3), (7, 2), (1 << 48, 4)):
            self.assertTrue(d.queue(v, constant_pcm(count, 0), count, tag=tag))
        self.assertFalse(d.queue(v, constant_pcm(1, 0), 1, tag=99))
        self.check(d, m, v, get, (MAX, 1), ((0, 1), (7, 3), (7, 2), (1 << 48, 4)))
        c.set_frames(2)
        self.check(d, m, v, get, (7, 3), ((7, 2), (1 << 48, 4)))
        original = d.completions(v)
        self.assertEqual([entry[1] for entry in original], [MAX, 0])
        for _ in range(3):
            self.check(d, m, v, get, (7, 3), ((7, 2), (1 << 48, 4)))
        self.assertEqual(d.completions(v), original)
        c.set_frames(11)
        self.check(d, m, v, get)
        self.assertEqual([entry[1] for entry in d.completions(v)], [MAX, 0, 7, 7, 1 << 48])
        self.assertEqual(d.state(v).buffer_frames, 4)  # historical state is separate

    def test_loop_traversal_pause_delay_and_tail(self):
        d, c, m, v, get = self.make()
        d.submit(v, constant_pcm(6, 0), 6, loop=True, tag=5)
        d.set_loop_region(v, 2, 4)
        self.check(d, m, v, get, (5, 6), (), (2, 4, 0xffffffff))
        d.set_loop_count(v, 2)
        d.queue(v, constant_pcm(3, 0), 3, tag=6)
        d.set_start_delay(v, 2)
        d.set_paused(v, True)
        c.set_frames(3)
        self.check(d, m, v, get, (5, 6), ((6, 3),), (2, 4, 2))
        d.set_paused(v, False)
        c.set_frames(7)
        self.check(d, m, v, get, (5, 6), ((6, 3),), (2, 4, 1))
        c.set_frames(9)
        self.check(d, m, v, get, (5, 6), ((6, 3),))
        c.set_frames(13)
        self.check(d, m, v, get, (6, 3))
        c.set_frames(16)
        self.check(d, m, v, get)

        # A long finite loop crosses the capture retention window.
        snapshots = []
        for bulk in (False, True):
            d, c, m, v, get = self.make()
            d.submit(v, constant_pcm(6, 0), 6, loop=True, tag=21)
            d.set_loop_region(v, 2, 4)
            d.set_loop_count(v, 100000)
            d.queue(v, constant_pcm(3, 0), 3, tag=22)
            if not bulk:
                for tick in range(4096, 180000, 4096):
                    c.set_frames(tick)
                    d.queue_state(v)
            c.set_frames(180000)
            self.check(d, m, v, get, (21, 6), ((22, 3),), (2, 4, 10001))
            c.set_frames(200006)
            self.check(d, m, v, get, (22, 3))
            snapshots.append((d.state(v), d.completions(v), d.capture_pcm()))
        self.assertEqual(*snapshots)

    def test_flush_stop_replace_and_handle_reuse(self):
        d, c, m, v, get = self.make()
        other = d.create_voice()
        d.submit(v, constant_pcm(10, 0), 10, tag=123)
        d.queue(v, constant_pcm(2, 0), 2, tag=456)
        d.submit(other, constant_pcm(20, 0), 20, tag=789)
        self.assertEqual(d.flush_queue(v), 1)
        self.check(d, m, v, get, (123, 10))
        d.queue(v, constant_pcm(1, 0), 1, tag=1)
        d.submit(v, constant_pcm(5, 0), 5, tag=2)
        self.check(d, m, v, get, (2, 5))
        self.assertTrue(d.stop_voice(v))
        self.check(d, m, v, get)
        self.assertEqual(d.completions(v), ())
        self.check(d, m, other, get, (789, 20))
        self.assertTrue(d.release_voice(v))
        self.assertIsNone(d.queue_state(v))
        self.assertEqual(get(v, OUT+1, SIZE), 0)
        self.assertEqual(d.create_voice(), v)
        self.check(d, m, v, get)

    def test_seeded_queue_ledger_and_backward_clock(self):
        d, c, m, v, get = self.make()
        rng = random.Random(0x515545)
        timeline = 0
        current = None
        position = 0
        pending = []
        completed = []
        for _ in range(2048):
            advance = rng.randrange(7)
            timeline += advance
            c.set_frames(timeline)
            while current is not None and advance >= current[1] - position:
                advance -= current[1] - position
                completed.append(current[0])
                current = pending.pop(0) if pending else None
                position = 0
            if current is not None:
                position += advance
            self.check(d, m, v, get, current, pending)
            op = rng.randrange(5)
            item = (rng.choice([0, MAX, rng.getrandbits(64)]), rng.randrange(1, 12))
            if op == 0:
                d.submit(v, constant_pcm(item[1], 0), item[1], tag=item[0])
                current, position, pending = item, 0, []
            elif op == 1:
                valid = len(pending) < 4
                self.assertEqual(d.queue(v, constant_pcm(item[1], 0), item[1], tag=item[0]), valid)
                if valid:
                    if current is None:
                        current, position = item, 0
                    else:
                        pending.append(item)
            elif op == 2:
                self.assertEqual(d.flush_queue(v), len(pending))
                pending = []
            elif op == 3:
                d.stop_voice(v)
                current, position, pending = None, 0, []
            else:
                c.set_frames(max(0, timeline-10))
            self.check(d, m, v, get, current, pending)
            self.assertEqual([e[1] for e in d.completions(v)], completed[-256:])

    def test_validate_exact_span_and_size_before_sync(self):
        d, c, m, v, get = self.make()
        d.submit(v, constant_pcm(3, 0), 3, tag=1)
        c.set_frames(3)
        m.map(0x20000, SIZE, "r", b"!" * SIZE)
        m.map(0x21000, SIZE-1, "rw", b"!" * (SIZE-1))
        m.map(0x22000, SIZE//2, "rw", b"!" * (SIZE//2))
        m.map(0x22000+SIZE//2, SIZE//2, "rw", b"!" * (SIZE//2))
        m.map((1 << 64)-SIZE, SIZE, "rw", b"!" * SIZE)
        for args in ((v, 0, SIZE), (v, OUT, SIZE-1), (v, OUT, SIZE+1),
                     (v, 0x20000, SIZE), (v, 0x21000, SIZE), (v, 0x22000, SIZE),
                     (v, (1 << 64)-SIZE+1, SIZE), (99, OUT, SIZE),
                     (True, OUT, SIZE), (v, True, SIZE), (v, OUT, -1), (v, OUT, True)):
            self.assertEqual(get(*args), 0)
            self.assertEqual(d.rendered, 0)
        self.assertEqual(m.read(OUT, 256), b"!" * 256)
        self.assertEqual(get(v, (1 << 64)-SIZE, SIZE), 1)
        self.assertEqual(m.read((1 << 64)-SIZE, SIZE), bytes(SIZE))
        self.assertEqual(d.rendered, 3)
        self.assertEqual([e[1] for e in d.completions(v)], [1])


def guest():
    names = ("CreateVoice", "SetVoicePaused", "SubmitTaggedBuffer", "QueueTaggedBuffer", GET, GET)
    code = bytearray.fromhex("48 83 ec 28")

    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s, target):
        emit(s)
        code.extend(struct.pack("<i", target - (0x1000 + len(code) + 4)))
    def call(i): rel("ff 15", 0x2200 + 8*i)
    def save(i): rel("89 05", 0x31e0 + 4*i)
    def voice(): emit("89 f1")

    call(0); emit("89 c6")
    voice(); emit("ba 01 00 00 00"); call(1); save(0)
    voice(); rel("48 8d 15", 0x3100); emit("41 b8 03 00 00 00")
    emit("49 b9 ff ff ff ff ff ff ff ff"); emit("48 c7 44 24 20 00 00 00 00")
    call(2); save(1)
    voice(); rel("48 8d 15", 0x3110); emit("41 b8 02 00 00 00 49 b9 01 00 00 00 00 00 00 80")
    call(3); save(2)
    voice(); rel("48 8d 15", 0x3120); emit("41 b8 60 00 00 00"); call(4); save(3)
    voice(); rel("48 8d 15", 0x3180); emit("41 b8 60 00 00 00"); call(5); save(4)
    emit("48 83 c4 28 31 c0 c3")

    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2100, 0, 0, 0x2300, 0x2200)
    struct.pack_into("<IIIII", data, 0x454, 0, 0, 0, 0, 0)
    data[0x700:0x70a] = b"audio.dll\0"
    for i, name in enumerate(names):
        rva = 0x2340+0x30*i
        struct.pack_into("<Q", data, 0x500+i*8, rva)
        struct.pack_into("<Q", data, 0x600+i*8, rva)
        raw = b"\0\0" + name.encode() + b"\0"
        at = 0x400+rva-0x2000
        data[at:at+len(raw)] = raw
    return parse_pe(data)


class VoiceQueueStateGuestTests(unittest.TestCase):
    def test_authored_guest_reads_repeated_imports(self):
        image = guest()
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image, return_from_entry=True)
        for backend in backends():
            cpu = create_pe_cpu(image, return_from_entry=True, audio=True,
                                services=audio_service_placeholders(), backend=backend)
            try:
                cpu.run(10000)
                self.assertEqual(struct.unpack("<5I", cpu.memory.read(IMAGE_BASE+0x31e0, 20)),
                                 (1, 1, 1, 1, 1))
                want = expected((MAX, 3), ((0x8000000000000001, 2),))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3120, SIZE), want)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3180, SIZE), want)
                self.assertEqual(cpu.audio.completions(1), ())
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
