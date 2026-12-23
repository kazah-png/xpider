"""Frame-exact voice snapshots across queues, loops and clock jumps."""
import struct
import unittest

from pe_loader import parse_pe
from tests.test_audio import Clock, frames_of, constant_pcm
from tests.test_tls import build_image
from xpider_emu.audio import (AudioDevice, audio_service_placeholders, audio_services,
                              SAMPLE_RATE, MAX_CAPTURE_FRAMES)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

LAYOUT = struct.Struct("<8I2Q")
ACTIVE, PAUSED, LOOP, DELAY = 1, 2, 4, 8


class VoiceStateTests(unittest.TestCase):
    def make(self):
        clock = Clock()
        device = AudioDevice(clock)
        return device, clock, device.create_voice()

    def test_queue_crossings_and_eof_at_double_rate(self):
        device, clock, voice = self.make()
        self.assertEqual(device.state(voice), (0, 0, 0, 0, 0, 48000, 0, 0, 0, 0))
        device.set_sample_rate(voice, 96000)
        device.submit(voice, constant_pcm(1, 10), 1)
        device.queue(voice, constant_pcm(1, 20), 1)
        device.queue(voice, constant_pcm(3, 30), 3)
        self.assertEqual(device.state(voice), (ACTIVE, 2, 1, 0, 0, 96000, 0, 0, 0, 0))
        clock.set_frames(1)
        self.assertEqual(device.state(voice), (ACTIVE, 0, 3, 0, 0, 96000, 0, 0, 2, 2))
        clock.set_frames(2)
        self.assertEqual(device.state(voice), (ACTIVE, 0, 3, 2, 0, 96000, 0, 0, 4, 2))
        clock.set_frames(3)
        self.assertEqual(device.state(voice), (0, 0, 3, 3, 0, 96000, 0, 0, 5, 3))
        clock.set_frames(10)
        self.assertEqual(device.state(voice), (0, 0, 3, 3, 0, 96000, 0, 0, 5, 3))
        self.assertEqual(frames_of(device)[:4], [(10, 10), (30, 30), (30, 30), (0, 0)])
        self.assertEqual(device.position(voice), 3)

    def test_fractional_phase_paused_delay_and_replacement(self):
        device, clock, voice = self.make()
        device.set_sample_rate(voice, 24000)
        device.set_resampling_mode(voice, 1)
        device.submit(voice, constant_pcm(5, 80), 5, loop=True)
        device.set_loop_region(voice, 2, 4)
        clock.set_frames(17)
        self.assertEqual(device.state(voice), (ACTIVE|LOOP, 0, 5, 2, 24000, 24000, 0, 1, 8, 0))
        device.set_start_delay(voice, 4)
        device.set_paused(voice, True)
        clock.set_frames(19)
        self.assertEqual(device.state(voice), (ACTIVE|LOOP|PAUSED|DELAY, 0, 5, 2, 24000,
                                               24000, 2, 1, 8, 0))
        clock.set_frames(23)
        self.assertEqual(device.state(voice), (ACTIVE|LOOP|PAUSED, 0, 5, 2, 24000,
                                               24000, 0, 1, 8, 0))
        # Replacement discards the old partial frame and any old loop,
        # but lifetime whole-frame and completion totals are retained.
        device.submit(voice, constant_pcm(1, 700), 1)
        self.assertEqual(device.state(voice), (ACTIVE|PAUSED, 0, 1, 0, 0, 24000, 0, 1, 8, 0))
        device.set_paused(voice, False)
        clock.set_frames(25)
        self.assertEqual(device.state(voice), (0, 0, 1, 1, 0, 24000, 0, 1, 9, 1))
        device.release_voice(voice)
        self.assertIsNone(device.state(voice))
        self.assertEqual(device.create_voice(), voice)
        self.assertEqual(device.state(voice), (0, 0, 0, 0, 0, 48000, 0, 0, 0, 0))

    def test_bulk_and_incremental_loop_clock_have_identical_state(self):
        def run(bulk):
            device, clock, voice = self.make()
            device.set_sample_rate(voice, 44100)
            device.set_resampling_mode(voice, 1)
            device.set_start_delay(voice, 120007)
            device.submit(voice, constant_pcm(7, 321), 7, loop=True)
            device.set_loop_region(voice, 2, 5)
            end = 250000
            if not bulk:
                for tick in range(4096, end, 4096):
                    clock.set_frames(tick)
                    device.state(voice)
            clock.set_frames(end)
            state = device.state(voice)
            whole, phase = divmod((end-120007)*44100, SAMPLE_RATE)
            self.assertEqual(state, (ACTIVE|LOOP, 0, 7, 2+(whole-5)%3, phase,
                                     44100, 0, 1, whole, 0))
            self.assertEqual(len(device.capture_pcm()), MAX_CAPTURE_FRAMES*4)
            return state, device.capture_pcm()
        self.assertEqual(run(True), run(False))

    def test_bulk_one_shot_counters_stop_at_queue_end_and_saturate(self):
        device, clock, voice = self.make()
        device.set_sample_rate(voice, 96000)
        device.submit(voice, constant_pcm(1, 321), 1)
        device.queue(voice, constant_pcm(2, 8), 2)
        device.queue(voice, constant_pcm(3, 18), 3)
        clock.set_frames(200000)
        self.assertEqual(device.state(voice), (0, 0, 3, 3, 0, 96000, 0, 0, 6, 3))
        self.assertTrue(all(v == 0 for v in device.capture_pcm()))
        # Test saturation directly rather than running for centuries.
        obj = device.voices[voice]
        obj.consumed_frames = obj.completed_buffers = (1<<64)-2
        device.submit(voice, constant_pcm(1, 1), 1)
        device.queue(voice, constant_pcm(1, 1), 1)
        clock.set_frames(200002)
        self.assertEqual(device.state(voice)[-2:], ((1<<64)-1,)*2)

    def test_validate_snapshot_span_before_sync_or_writes(self):
        device, clock, voice = self.make()
        memory = Memory()
        memory.map(0x1000, 64, "rw", b"!"*64)
        memory.map(0x2000, 48, "r")
        service = audio_services(device, memory)["audio.dll", "GetVoiceState"]
        device.submit(voice, constant_pcm(3, 1), 3)
        clock.set_frames(1)
        for args in ((voice, 0, 48), (voice, 0x1011, 48), (voice, 0x2000, 48),
                     (voice, 0x1000, 47), (voice, 0x1000, 49), (99, 0x1000, 48)):
            self.assertEqual(service(*args), 0)
            self.assertEqual(device.rendered, 0)
            self.assertEqual(memory.read(0x1000, 64), b"!"*64)
        self.assertEqual(service(voice, 0x1008, (1<<32)+48), 1)
        self.assertEqual(memory.read(0x1000, 8), b"!"*8)
        self.assertEqual(memory.read(0x1038, 8), b"!"*8)
        self.assertEqual(LAYOUT.unpack(memory.read(0x1008, 48)),
                         (ACTIVE, 0, 3, 1, 0, 48000, 0, 0, 1, 0))
        self.assertEqual(device.rendered, 1)


def make_guest():
    names = ("CreateVoice", "SubmitBuffer", "QueueBuffer", "GetVoiceState")
    iat = {name: 0x20C0+i*8 for i, name in enumerate(names)}
    code = bytearray.fromhex("48 83 ec 28")

    def emit(hexstr):
        code.extend(bytes.fromhex(hexstr))

    def relative(prefix, target):
        emit(prefix)
        code.extend(struct.pack("<i", target - (0x1000 + len(code) + 4)))

    def call(name):
        relative("ff 15", iat[name])

    def buffer(name, address, frames):
        emit("89 f1")
        relative("48 8d 15", address)
        emit("41 b8")
        code.extend(struct.pack("<I", frames))
        emit("45 31 c9")
        call(name)

    call("CreateVoice")
    emit("89 c6")
    buffer("SubmitBuffer", 0x3100, 3)
    buffer("QueueBuffer", 0x3110, 2)
    emit("b9 00 04 00 00 ff c9 75 fc")  # enough guest time to finish both
    emit("89 f1")
    relative("48 8d 15", 0x3140)
    emit("41 b8 30 00 00 00")
    call("GetVoiceState")
    emit("48 83 c4 28 c3")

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
    data[0xB00:0xB0C] = struct.pack("<hhhhhh", 100, -100, 200, -200, 300, -300)
    data[0xB10:0xB18] = struct.pack("<hhhh", 400, -400, 500, -500)
    return data


class VoiceStateGuestTests(unittest.TestCase):
    def test_guest_observes_completed_queue(self):
        image = parse_pe(make_guest())
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image, return_from_entry=True)
        cpu = create_pe_cpu(image, return_from_entry=True, audio=True,
                            services=audio_service_placeholders())
        cpu.run(max_steps=10000)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual(LAYOUT.unpack(cpu.memory.read(image.image_base+0x3140, 48)),
                         (0, 0, 2, 2, 0, 48000, 0, 0, 5, 2))
        # Exact consumed audio also remains available through the existing
        # capture interface, regardless of preceding/following silence.
        audible = [v for v in frames_of(cpu.audio) if v != (0, 0)]
        self.assertEqual(audible, [(i, -i) for i in range(100, 501, 100)])


if __name__ == "__main__":
    unittest.main()
