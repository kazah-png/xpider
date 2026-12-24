"""Synthetic source cursor repositioning, independent of elapsed consumption."""
from fractions import Fraction
import random
import struct
import unittest
from unittest.mock import patch

from pe_loader import parse_pe
from tests.test_audio import Clock, frames_of, constant_pcm
from tests.test_tls import build_image
from xpider_emu import codegen
from xpider_emu.audio import (AudioDevice, audio_service_placeholders, audio_services,
                              MAX_BUFFER_FRAMES, VOICE_STATE_LAYOUT, VOLUME_UNITY)
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

SEEK = ("audio.dll", "SetVoicePosition")
RATE = 48000


def pcm(values):
    return b"".join(struct.pack("<hh", n, -n) for n in values)


def nearest(value):
    """Independent Fraction rounding, ties away from zero."""
    return int(abs(value) + Fraction(1, 2)) * (-1 if value < 0 else 1)


class VoiceSeekTests(unittest.TestCase):
    def make(self):
        clock = Clock()
        dev = AudioDevice(clock)
        return dev, clock, dev.create_voice()

    def test_seek_forward_and_backward_does_not_count_skipped_frames(self):
        dev, clock, voice = self.make()
        dev.set_resampling_mode(voice, 1)
        dev.submit(voice, pcm([100, 200, 300, 400, 500]), 5, tag=11)
        clock.set_frames(2)
        self.assertTrue(dev.seek_voice(voice, 0, 0))
        self.assertEqual(dev.state(voice)[3:5], (0, 0))
        self.assertEqual(dev.state(voice)[-2:], (2, 0))
        clock.set_frames(3)
        self.assertTrue(dev.seek_voice(voice, 3, 24000))
        self.assertEqual(dev.state(voice)[-2:], (3, 0))
        self.assertEqual(dev.completions(voice), ())
        clock.set_frames(6)
        dev.sync()
        self.assertEqual(frames_of(dev), [(x, -x) for x in (100,200,100,450,500,0)])
        self.assertEqual(dev.state(voice)[3:5], (5, 0))
        self.assertEqual(dev.state(voice)[-2:], (5, 1))
        self.assertEqual(dev.completions(voice), ((1, 11, 5, 5),))

    def test_fractional_seek_all_modes_against_rational_loop_oracle(self):
        rng = random.Random(7319)
        values = [-300, 40, -177, 905, 1000]
        for mode in range(3):
            for rate in (8000, 24000, 44100, 48000, 88200, 96000):
                for _ in range(60):
                    start = rng.randrange(4)
                    end = rng.randrange(start+1, 6)
                    pos = rng.randrange(end)
                    phase = rng.randrange(RATE)
                    dev, clock, voice = self.make()
                    dev.submit(voice, pcm(values), 5, True)
                    dev.set_loop_region(voice, start, end)
                    dev.set_sample_rate(voice, rate)
                    dev.set_resampling_mode(voice, mode)
                    self.assertTrue(dev.seek_voice(voice, pos, phase))
                    def sample(index):
                        if index >= end:
                            index = start + (index-end) % (end-start)
                        return values[index]
                    x = Fraction(pos) + Fraction(phase, RATE)
                    width = Fraction(rate, RATE)
                    if mode == 0:
                        expected = sample(int(x))
                    elif mode == 1 or rate <= RATE:
                        part = x-int(x)
                        expected = nearest(sample(int(x))*(1-part)+sample(int(x)+1)*part)
                    else:
                        stop = x+width
                        total = Fraction()
                        at = x
                        while at < stop:
                            boundary = min(stop, int(at)+1)
                            total += sample(int(at))*(boundary-at)
                            at = boundary
                        expected = nearest(total/width)
                    clock.set_frames(1)
                    dev.sync()
                    self.assertEqual(frames_of(dev), [(expected, -expected)])
                    whole = int(x+width)
                    crossings = whole-pos
                    next_pos = whole if whole < end else start+(whole-end)%(end-start)
                    next_phase = int((x+width-whole)*RATE)
                    state = dev.state(voice)
                    self.assertEqual(state[3:5], (next_pos, next_phase))
                    self.assertEqual(state[-2:], (crossings, 0))
                    self.assertEqual(dev.completions(voice), ())

    def test_seek_uses_buffer_current_at_synchronized_boundary(self):
        dev, clock, voice = self.make()
        dev.set_sample_rate(voice, 96000)
        dev.set_resampling_mode(voice, 2)
        dev.submit(voice, pcm([10]), 1, tag=1)
        dev.queue(voice, pcm([100,200,300,400]), 4, tag=2)
        dev.queue(voice, pcm([500,600]), 2, tag=3)
        clock.set_frames(1)
        self.assertTrue(dev.seek_voice(voice, 3, 24000))
        self.assertEqual(dev.state(voice)[1:5], (1, 4, 3, 24000))
        self.assertEqual(dev.completions(voice), ((1,1,1,1),))
        self.assertEqual(dev.state(voice)[-2:], (2,1))
        clock.set_frames(2)
        dev.sync()
        # 0.5 of the previous buffer, then 1.5 of the next one.
        self.assertEqual(frames_of(dev), [(55,-55),(500,-500)])
        self.assertEqual(dev.state(voice)[3:5], (1,24000))
        self.assertEqual(dev.completions(voice), ((1,1,1,1),(2,2,2,3)))
        clock.set_frames(3)
        self.assertFalse(dev.seek_voice(voice, 0, 0))  # now idle
        self.assertEqual(dev.completions(voice)[-1], (3,3,3,5))
        self.assertEqual(dev.state(voice)[-2:], (5,3))

    def test_paused_delayed_seek_preserves_output_clock_and_queue(self):
        dev, clock, voice = self.make()
        other = dev.create_voice()
        dev.submit(other, constant_pcm(3, 10), 3)
        dev.submit(voice, pcm([100,200,300]), 3, tag=1)
        dev.queue(voice, pcm([400]), 1, tag=2)
        dev.set_paused(voice, True)
        dev.set_start_delay(voice, 4)
        dev.set_volume_ramp(voice, 0, 8)
        dev.set_channel_volume_ramp(voice, VOLUME_UNITY//2, 0, 8)
        clock.set_frames(2)
        self.assertTrue(dev.seek_voice(voice, 1, 12345))
        self.assertEqual(dev.state(voice), (11,1,3,1,12345,48000,2,0,0,0))
        self.assertEqual(dev.voices[voice].volume_ramp, (VOLUME_UNITY,0,8,2))
        self.assertEqual(dev.voices[voice].channel_volume_ramp[-1], 2)
        self.assertEqual(dev.state(other).position, 2)
        clock.set_frames(4)
        dev.set_paused(voice, False)
        self.assertEqual(dev.state(voice)[3:5], (1,12345))
        clock.set_frames(7)
        dev.sync()
        self.assertEqual(dev.completions(voice), ((1,1,6,2),(2,2,7,3)))

    def test_rejects_bad_fields_before_sync_and_dynamic_bounds_after_sync(self):
        dev, clock, voice = self.make()
        dev.submit(voice, constant_pcm(4, 100), 4, True)
        dev.set_loop_region(voice, 1, 3)
        api = audio_services(dev, None)[SEEK]
        clock.set_frames(1)
        for args in ((99,0,0),(True,0,0),(1.0,0,0),([],0,0),
                     (voice,True,0),(voice,1.0,0),(voice,-1,0),
                     (voice,MAX_BUFFER_FRAMES,0),(voice,0,True),
                     (voice,0,-1),(voice,0,RATE),(voice,0,1<<64)):
            self.assertFalse(dev.seek_voice(*args))
            self.assertEqual(api(*args),0)
        self.assertEqual(dev.rendered,0)
        self.assertEqual(api(voice,3,0),0)  # loop endpoint excluded
        self.assertEqual(dev.rendered,1)
        self.assertEqual(dev.state(voice)[3:5], (1,0))
        self.assertEqual(api(voice,0,47999),1)  # intro allowed
        self.assertEqual(dev.state(voice)[3:5], (0,47999))
        self.assertTrue(dev.stop_voice(voice))
        self.assertFalse(dev.seek_voice(voice,0,0))

    def test_bulk_and_incremental_after_fractional_seek(self):
        def run(bulk, loop):
            dev, clock, voice = self.make()
            dev.set_sample_rate(voice, 88200)
            dev.set_resampling_mode(voice, 2)
            dev.submit(voice, pcm([50,100,-200,300]), 4, loop, tag=1)
            if loop:
                dev.set_loop_region(voice, 1, 4)
            else:
                dev.queue(voice, pcm([600,700]), 2, tag=2)
                dev.queue(voice, pcm([800,900,1000]), 3, tag=3)
            dev.seek_voice(voice, 2, 47999)
            with patch("xpider_emu.audio.MAX_CAPTURE_FRAMES", 12):
                for at in ([100] if bulk else range(1,101)):
                    clock.set_frames(at)
                    dev.sync()
                return dev.state(voice), dev.completions(voice), dev.capture_pcm()
        for loop in (False,True):
            self.assertEqual(run(True,loop), run(False,loop))


def guest():
    names=("CreateVoice","SetVoicePaused","SubmitTaggedBuffer",SEEK[1],
           "GetVoiceState","ReadVoiceCompletion")
    iat={n:0x20c0+i*8 for i,n in enumerate(names)}
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s)
        code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(name): rel("ff 15",iat[name])
    call("CreateVoice")
    emit("89 c6 89 f1 ba 01 00 00 00")
    call("SetVoicePaused")
    emit("89 f1")
    rel("48 8d 15",0x3000)
    emit("41 b8 04 00 00 00 49 b9 77 00 00 00 00 00 00 00")
    call("SubmitTaggedBuffer")
    emit("89 f1 ba 02 00 00 00 45 31 c0")
    call(SEEK[1])
    rel("89 05",0x3180)
    emit("89 f1")
    rel("48 8d 15",0x3100)
    emit("41 b8 30 00 00 00")
    call("GetVoiceState")
    emit("89 f1 31 d2")
    call("SetVoicePaused")
    emit("b9 00 04 00 00 ff c9 75 fc")
    emit("89 f1")
    rel("48 8d 15",0x3140)
    call("ReadVoiceCompletion")
    rel("89 05",0x3184)
    emit("89 f1")
    rel("48 8d 15",0x3190)
    call("ReadVoiceCompletion")
    rel("89 05",0x3188)
    emit("48 83 c4 28 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2100,0x20c0)
    data[0x500:0x50a]=b"audio.dll\0"
    for i,name in enumerate(names):
        rva=0x2120+0x40*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4c0+i*8,rva)
        at=0x400+rva-0x2000
        record=b"\0\0"+name.encode("ascii")+b"\0"
        data[at:at+len(record)]=record
    data[0xa00:0xa10]=pcm([100,200,300,400])
    return data


class SeekGuestTests(unittest.TestCase):
    def test_guest_seek_while_paused_and_complete_only_remaining_frames(self):
        image=parse_pe(guest())
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,return_from_entry=True)
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            with self.subTest(backend=backend):
                cpu=create_pe_cpu(image,return_from_entry=True,audio=True,
                                  services=audio_service_placeholders(),backend=backend)
                try:
                    cpu.run(10000)
                    self.assertEqual(struct.unpack("<3I",cpu.memory.read(image.image_base+0x3180,12)),
                                     (1,1,0))
                    self.assertEqual(VOICE_STATE_LAYOUT.unpack(cpu.memory.read(image.image_base+0x3100,48)),
                                     (3,0,4,2,0,48000,0,0,0,0))
                    ordinal,tag,_,consumed=struct.unpack("<4Q",cpu.memory.read(image.image_base+0x3140,32))
                    self.assertEqual((ordinal,tag,consumed),(1,0x77,2))
                    self.assertEqual([x for x in frames_of(cpu.audio) if x!=(0,0)],
                                     [(300,-300),(400,-400)])
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()
