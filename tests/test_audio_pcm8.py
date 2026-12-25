"""Unsigned PCM input with an unchanged signed stereo render path."""
import struct
import unittest

from pe_loader import parse_pe
from tests.test_audio import Clock, frames_of
from tests.test_tls import build_image
from xpider_emu.audio import (AudioDevice, audio_service_placeholders, audio_services,
                              MAX_BUFFER_FRAMES, MAX_PENDING_BUFFERS)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

LAYOUT = struct.Struct("<8I2Q")


class Pcm8Tests(unittest.TestCase):
    def make(self):
        clock = Clock()
        device = AudioDevice(clock)
        return device, clock, device.create_voice()

    def test_every_unsigned_byte_in_both_channels(self):
        for channels in (1, 2):
            device, clock, voice = self.make()
            payload = bytearray(range(256)) if channels == 1 else bytearray(
                value for i in range(256) for value in (i, 255-i))
            self.assertTrue(device.submit(voice, payload, 256, channels=channels,
                                          sample_bytes=1))
            payload[:] = bytes(len(payload))  # input is a snapshot
            clock.set_frames(257)
            device.sync()
            # Offset binary is a signed high byte; low byte is zero.
            def signed_sample(i):
                return int.from_bytes(bytes((0, i ^ 128)), "little", signed=True)
            expected = [(signed_sample(i), signed_sample(i if channels == 1 else 255-i))
                        for i in range(256)] + [(0, 0)]
            self.assertEqual(frames_of(device), expected)
            self.assertEqual(device.state(voice)[-2:], (256, 1))

    def test_linear_interpolation_across_three_different_buffers(self):
        device, clock, voice = self.make()
        device.set_sample_rate(voice, 24000)
        device.set_resampling_mode(voice, 1)
        self.assertTrue(device.submit(voice, bytes((0,)), 1, channels=1, sample_bytes=1))
        self.assertTrue(device.queue(voice, struct.pack("<hh", 0, 1024), 1))
        self.assertTrue(device.queue(voice, bytes((130, 126)), 1, sample_bytes=1))
        clock.set_frames(7)
        device.sync()
        self.assertEqual(frames_of(device), [
            (-32768, -32768), (-16384, -15872), (0, 1024), (256, 256),
            (512, -512), (512, -512), (0, 0)])
        self.assertEqual(device.state(voice)[-2:], (3, 3))

    def test_loop_and_box_sampling_with_channel_gains(self):
        device, clock, voice = self.make()
        device.set_sample_rate(voice, 96000)
        device.set_resampling_mode(voice, 2)
        device.set_channel_volumes(voice, 32768, 65536)
        self.assertTrue(device.submit(voice, bytes((0, 130, 134, 138)), 4, True,
                                      channels=1, sample_bytes=1))
        self.assertTrue(device.set_loop_region(voice, 1, 3))
        clock.set_frames(4)
        device.sync()
        # First pair (-32768,512), then (1536,512) repeatedly.
        self.assertEqual(frames_of(device), [(-8064,-16128)] + [(512,1024)]*3)
        self.assertEqual(device.state(voice)[-2:], (8, 0))

    def test_bad_sizes_formats_and_counts_do_not_change_voice(self):
        device, clock, voice = self.make()
        self.assertTrue(device.submit(voice, b"\x80", 1, channels=1, sample_bytes=1))
        before = device.state(voice)
        clock.set_frames(1)
        for submit in (device.submit, device.queue):
            for pcm, count, channels, width in (
                (b"", 0, 1, 1), (b"xx", 1, 1, 1), (b"x", 1, 2, 1),
                (b"x", 1, 1, 3), (b"x", 1, True, 1), (b"x", 1, 1, True),
                (b"x", 1.0, 1, 1), (b"x", MAX_BUFFER_FRAMES+1, 1, 1)):
                self.assertFalse(submit(voice, pcm, count, channels=channels, sample_bytes=width))
                self.assertEqual(device.rendered, 0)
                self.assertEqual(device.voices[voice].pcm, b"\0"*4)
        self.assertEqual(before[-2:], (0, 0))

    def test_service_exact_spans_and_pending_bound(self):
        device, clock, voice = self.make()
        memory = Memory()
        memory.map(0x1000, 2, "rw", bytes((0, 255)))
        memory.map(0x2000, 1, "r", bytes((129,)))
        memory.map(0x3000, 1, "w")
        services = audio_services(device, memory)
        submit = services["audio.dll", "SubmitU8Buffer"]
        queue = services["audio.dll", "QueueMonoU8Buffer"]
        self.assertEqual(submit(voice, 0x1000, 1, 0), 1)
        for _ in range(MAX_PENDING_BUFFERS):
            self.assertEqual(queue(voice, 0x2000, 1), 1)
        self.assertEqual(queue(voice, 0x2000, 1), 0)
        memory.write(0x1000, b"\x80\x80")
        for address, count in ((0x1001, 1), (0x3000, 1), (0x2000, 1),
                               (0x1000, MAX_BUFFER_FRAMES+1)):
            self.assertEqual(submit(voice, address, count), 0)
            self.assertEqual(device.rendered, 0)
        clock.set_frames(6)
        device.sync()
        self.assertEqual(frames_of(device), [(-32768,32512)] + [(256,256)]*4 + [(0,0)])
        # Maximum frame count is valid; conversion does not increase queue count.
        raw = bytes((128,))*MAX_BUFFER_FRAMES
        self.assertTrue(device.submit(voice, raw, MAX_BUFFER_FRAMES, channels=1, sample_bytes=1))
        self.assertEqual(len(device.voices[voice].pcm), 4*MAX_BUFFER_FRAMES)


def make_guest(wide=False, float_pcm=False, double_pcm=False):
    first = ("SubmitMonoF64Buffer" if double_pcm else
             "SubmitMonoF32Buffer" if float_pcm else
             "SubmitMonoS24Buffer" if wide else "SubmitMonoU8Buffer")
    second = ("QueueF64Buffer" if double_pcm else
              "QueueF32Buffer" if float_pcm else
              "QueueS32Buffer" if wide else "QueueU8Buffer")
    names = ("CreateVoice", first, second, "GetVoiceState")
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
    buffer(first, 0x3100, 3)
    buffer(second, 0x3120 if double_pcm else 0x3110, 2)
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
    if double_pcm:
        data[0xB00:0xB18] = struct.pack("<3d", -1.0, -0.5, 1.0)
        data[0xB20:0xB40] = struct.pack("<4Q", 0x7fefffffffffffff, 0xffefffffffffffff,
                                      struct.unpack("<Q",struct.pack("<d",3/65536))[0]-1,
                                      struct.unpack("<Q",struct.pack("<d",-5/65536))[0]+1)
    elif float_pcm:
        data[0xB00:0xB0c] = struct.pack("<3f", -1.0, -0.5, 1.0)
        data[0xB10:0xB20] = struct.pack("<4f", 2.0, -2.0, 3/65536, -5/65536)
    elif wide:
        data[0xB00:0xB09] = b"".join(v.to_bytes(3, "little", signed=True)
                                      for v in (-8388608, -1, 8388607))
        data[0xB10:0xB20] = struct.pack("<4i", 2147483647, -2147483648, 65536, -65537)
    else:
        data[0xB00:0xB03] = bytes((0, 129, 255))
        data[0xB10:0xB14] = bytes((255, 0, 1, 254))
    return data


class Pcm8GuestTests(unittest.TestCase):
    def test_guest_mono_stereo_queue_and_capture(self):
        image = parse_pe(make_guest())
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image, return_from_entry=True)
        cpu = create_pe_cpu(image, return_from_entry=True, audio=True,
                            services=audio_service_placeholders())
        cpu.run(max_steps=10000)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual(LAYOUT.unpack(cpu.memory.read(image.image_base+0x3140, 48)),
                         (0, 0, 2, 2, 0, 48000, 0, 0, 5, 2))
        audible = [v for v in frames_of(cpu.audio) if v != (0, 0)]
        self.assertEqual(audible, [(-32768,-32768), (256,256), (32512,32512),
                                   (32512,-32768), (-32512,32256)])


if __name__ == "__main__":
    unittest.main()
