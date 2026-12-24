"""Signed packed 24/32-bit PCM reduces to normalized stereo s16."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_audio import Clock, frames_of
from tests.test_audio_pcm8 import make_guest, LAYOUT
from xpider_emu.audio import (AudioDevice, audio_service_placeholders, audio_services,
                              MAX_BUFFER_FRAMES, MAX_PENDING_BUFFERS)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError


def pack(values, width):
    return b"".join(v.to_bytes(width, "little", signed=True) for v in values)


def ref(value, width):
    # The quantization interval is 256 or 65536 consecutive source codes.
    return value // (256 ** (width-2))


class WidePcmTests(unittest.TestCase):
    def make(self):
        clock = Clock()
        device = AudioDevice(clock)
        return device, clock, device.create_voice()

    def test_signed_extrema_quantization_boundaries_and_random_samples(self):
        rng = random.Random(0x2416)
        for width in (3, 4):
            span = 256**(width-2)
            limit = 1 << (width*8-1)
            values = [-limit, -limit+1, limit-1, 0, -1, 1]
            for high in (-32768, -100, -1, 0, 1, 32767):
                lows = range(256) if width == 3 else (0,1,255,256,32767,32768,65534,65535)
                values += [high*span+lo for lo in lows]
            values += [rng.randrange(-limit,limit) for _ in range(4096)]
            for channels in (1, 2):
                device, clock, voice = self.make()
                samples = values if channels == 1 else [v for a in values for v in (a, -a-1)]
                pcm = bytearray(pack(samples, width))
                self.assertTrue(device.submit(voice, pcm, len(values), channels=channels,
                                              sample_bytes=width))
                pcm[:] = bytes(len(pcm))
                clock.set_frames(len(values)+1)
                device.sync()
                expected = [(ref(a,width), ref(a if channels==1 else -a-1,width)) for a in values]
                self.assertEqual(frames_of(device), expected+[(0,0)])
                self.assertEqual(device.state(voice)[-2:], (len(values),1))

    def test_mixed_format_queue_and_fractional_boundaries(self):
        device, clock, voice = self.make()
        device.set_sample_rate(voice, 24000)
        device.set_resampling_mode(voice, 1)
        self.assertTrue(device.submit(voice, pack([-256],3),1,channels=1,sample_bytes=3,tag=10))
        self.assertTrue(device.queue(voice, pack([65536,-65537],4),1,sample_bytes=4,tag=20))
        self.assertTrue(device.queue(voice, b"\x80",1,channels=1,sample_bytes=1,tag=30))
        self.assertTrue(device.queue(voice, struct.pack("<hh",4,-4),1,tag=40))
        clock.set_frames(9)
        device.sync()
        self.assertEqual(frames_of(device), [(-1,-1),(0,-2),(1,-2),(1,-1),(0,0),
                                             (2,-2),(4,-4),(4,-4),(0,0)])
        self.assertEqual(device.state(voice)[-2:], (4,4))
        events = []
        while device.read_completion(voice,events.append):
            pass
        self.assertEqual([entry[1:3] for entry in events],[(10,2),(20,4),(30,6),(40,8)])

    def test_loop_and_box_sampling_after_quantization(self):
        device, clock, voice = self.make()
        device.set_sample_rate(voice,96000)
        device.set_resampling_mode(voice,2)
        device.set_channel_volumes(voice,32768,65536)
        values = [(-32768,0),(0,32767),(1024,-1024),(3072,-3072)]
        raw = pack([s*65536+65535 for pair in values for s in pair],4)
        self.assertTrue(device.submit(voice,raw,4,True,sample_bytes=4))
        self.assertTrue(device.set_loop_region(voice,2,4))
        clock.set_frames(4)
        device.sync()
        self.assertEqual(frames_of(device),[(-8192,16384)]+[(1024,-2048)]*3)
        self.assertEqual(device.state(voice)[-2:],(8,0))

    def test_all_eight_imports_checked_exact_source_spans(self):
        for width in (3,4):
            for channels in (1,2):
                device,clock,voice=self.make()
                memory=Memory()
                name=f"{'Mono' if channels==1 else ''}S{width*8}Buffer"
                payload=pack([256**(width-2)]*channels,width)
                memory.map(0x1000,len(payload),"rw",payload)
                memory.map(0x2000,len(payload),"w")
                api=audio_services(device,memory)
                submit=api["audio.dll","Submit"+name]
                queue=api["audio.dll","Queue"+name]
                self.assertEqual(submit(voice,0x1000,1,0),1)
                for _ in range(MAX_PENDING_BUFFERS):
                    self.assertEqual(queue(voice,0x1000,1),1)
                self.assertEqual(queue(voice,0x1000,1),0)
                memory.write(0x1000,bytes(len(payload)))
                clock.set_frames(1)
                for func in (submit,queue):
                    for address,count in ((0x1001,1),(0x2000,1),(0x1000,0),(0x1000,MAX_BUFFER_FRAMES+1)):
                        self.assertEqual(func(voice,address,count),0)
                        self.assertEqual(device.rendered,0)
                clock.set_frames(6)
                device.sync()
                self.assertEqual(frames_of(device),[(1,1)]*5+[(0,0)])

    def test_bound_and_format_validation(self):
        device,clock,voice=self.make()
        for width in (3,4):
            for channels in (1,2):
                self.assertTrue(device.submit(voice,bytes(MAX_BUFFER_FRAMES*width*channels),
                                              MAX_BUFFER_FRAMES,channels=channels,sample_bytes=width))
                self.assertEqual(len(device.voices[voice].pcm),MAX_BUFFER_FRAMES*4)
        clock.set_frames(10)
        for func in (device.submit,device.queue):
            for count,channels,width in ((1,1,5),(1,1,True),(1,3,3),(1.0,1,4),(0,1,3)):
                self.assertFalse(func(voice,b"x",count,channels=channels,sample_bytes=width))
                self.assertEqual(device.rendered,0)


class WidePcmGuestTests(unittest.TestCase):
    def test_guest_mono_24_and_stereo_32_buffer(self):
        image=parse_pe(make_guest(wide=True))
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,return_from_entry=True)
        cpu=create_pe_cpu(image,return_from_entry=True,audio=True,
                          services=audio_service_placeholders())
        cpu.run(max_steps=10000)
        self.assertEqual(cpu.regs["rax"],1)
        self.assertEqual(LAYOUT.unpack(cpu.memory.read(image.image_base+0x3140,48)),
                         (0,0,2,2,0,48000,0,0,5,2))
        audible=[v for v in frames_of(cpu.audio) if v!=(0,0)]
        self.assertEqual(audible,[(-32768,-32768),(-1,-1),(32767,32767),
                                  (32767,-32768),(1,-2)])
