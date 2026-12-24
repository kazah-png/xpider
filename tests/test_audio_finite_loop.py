"""Finite wraps, tail playback and completion at exact source boundaries."""
from fractions import Fraction
import random
import struct
import unittest
from unittest.mock import patch

from pe_loader import parse_pe
from tests.test_audio import Clock, frames_of
from tests.test_audio_seek import pcm, nearest
from tests.test_tls import build_image
from xpider_emu import codegen
from xpider_emu.audio import AudioDevice, audio_services, audio_service_placeholders
from xpider_emu.native import load_library
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu

SET = ("audio.dll", "SetVoiceLoopCount")
GET = ("audio.dll", "VoiceLoopCount")
RATE = 48000
INFINITE = 0xffffffff
INVALID = (1<<64)-1


def make():
    clock = Clock()
    device = AudioDevice(clock)
    return device, clock, device.create_voice()


class FiniteLoopTests(unittest.TestCase):
    def test_intro_repeats_tail_and_pending_completion(self):
        dev, clock, voice = make()
        dev.submit(voice, pcm([10,20,30,40,50]), 5, True, tag=1)
        dev.set_loop_region(voice, 1, 3)
        self.assertEqual(dev.loop_count(voice), INFINITE)
        self.assertFalse(dev.queue(voice, pcm([60,70]), 2, tag=2))
        self.assertTrue(dev.set_loop_count(voice, 2))
        self.assertTrue(dev.queue(voice, pcm([60,70]), 2, tag=2))
        clock.set_frames(3)
        self.assertEqual(dev.loop_count(voice), 1)
        self.assertEqual(dev.state(voice).position, 1)
        clock.set_frames(5)
        self.assertEqual(dev.loop_count(voice), 0)
        self.assertEqual(dev.state(voice).flags, 1)
        self.assertEqual(dev.state(voice).position, 1)
        self.assertFalse(dev.completions(voice))
        clock.set_frames(12)
        dev.sync()
        self.assertEqual(frames_of(dev), [(x,-x) for x in
                         (10,20,30,20,30,20,30,40,50,60,70,0)])
        self.assertEqual(dev.state(voice)[-2:], (11,2))
        self.assertEqual(dev.completions(voice), ((1,1,9,9),(2,2,11,11)))

    def test_random_fractional_modes_against_expanded_sequence(self):
        rng = random.Random(8391)
        values = [-300,40,-177,905,1000]
        following = [60,-99]
        for mode in range(3):
            for rate in (8000,24000,44100,48000,88200,96000):
                for _ in range(20):
                    start = rng.randrange(4)
                    end = rng.randrange(start+1, 6)
                    pos = rng.randrange(end)
                    count = rng.randrange(4)
                    phase = rng.randrange(RATE)
                    dev, clock, voice = make()
                    dev.submit(voice, pcm(values), 5, True, tag=1)
                    self.assertTrue(dev.set_loop_region(voice, start, end))
                    self.assertTrue(dev.seek_voice(voice, pos, phase))
                    self.assertTrue(dev.set_loop_count(voice, count))
                    self.assertTrue(dev.queue(voice, pcm(following), 2, tag=2))
                    dev.set_sample_rate(voice, rate)
                    dev.set_resampling_mode(voice, mode)
                    initial = values[pos:] if count == 0 else (
                        values[pos:end] + values[start:end]*(count-1) + values[start:])
                    sequence = initial+following
                    origin = Fraction(phase, RATE)
                    width = Fraction(rate, RATE)
                    expected = []
                    def sample(i):
                        return sequence[min(i,len(sequence)-1)]
                    for frame in range(20):
                        x = origin+frame*width
                        if x >= len(sequence):
                            value = 0
                        elif mode == 0:
                            value = sample(int(x))
                        elif mode == 1 or rate <= RATE:
                            part = x-int(x)
                            value = nearest(sample(int(x))*(1-part)+sample(int(x)+1)*part)
                        else:
                            total = Fraction()
                            stop = x+width
                            while x < stop:
                                boundary = min(stop,int(x)+1)
                                total += sample(int(x))*(boundary-x)
                                x = boundary
                            value = nearest(total/width)
                        expected.append((value,-value))
                    clock.set_frames(20)
                    dev.sync()
                    self.assertEqual(frames_of(dev), expected, (mode,rate,start,end,pos,phase,count))
                    consumed = min(int(origin+20*width),len(sequence))
                    records = []
                    for ordinal, boundary in enumerate((len(initial),len(sequence)),1):
                        if boundary <= consumed:
                            elapsed = (boundary*RATE-phase+rate-1)//rate
                            records.append((ordinal,ordinal,elapsed,boundary))
                    self.assertEqual(dev.completions(voice), tuple(records))
                    self.assertEqual(dev.state(voice)[-2:], (consumed,len(records)))

    def test_count_retarget_pause_delay_and_seek_preserve_controls(self):
        dev, clock, voice = make()
        dev.submit(voice, pcm([1,2,3,4]), 4, True, tag=9)
        dev.set_loop_region(voice, 1, 3)
        dev.set_start_delay(voice, 3)
        dev.set_paused(voice, True)
        dev.set_loop_count(voice, 3)
        dev.set_volume_ramp(voice, 0, 9)
        clock.set_frames(3)
        self.assertEqual(dev.loop_count(voice),3)
        self.assertTrue(dev.seek_voice(voice,2,24000))
        self.assertEqual(dev.loop_count(voice),3)
        dev.set_paused(voice,False)
        clock.set_frames(4)
        self.assertEqual(dev.loop_count(voice),2)
        self.assertEqual(dev.state(voice)[3:5],(1,24000))
        self.assertTrue(dev.set_loop_count(voice,0))
        self.assertEqual(dev.state(voice)[3:5],(1,24000))
        self.assertFalse(dev.set_loop_count(voice,1))
        self.assertEqual(dev.voices[voice].volume_ramp[-1],4)
        clock.set_frames(7)
        dev.sync()
        self.assertEqual(dev.completions(voice),((1,9,7,4),))

    def test_large_finite_count_and_bulk_boundary(self):
        dev, clock, voice = make()
        dev.submit(voice, pcm([100,200]), 2, True, tag=8)
        dev.set_loop_region(voice,0,1)
        self.assertTrue(dev.set_loop_count(voice,INFINITE-1))
        self.assertTrue(dev.queue(voice,pcm([300]),1,tag=9))
        # Billions of wraps can be skipped in one arithmetic advance.
        with patch("xpider_emu.audio.MAX_CAPTURE_FRAMES", 4):
            clock.set_frames(INFINITE-2)
            dev.sync()
            self.assertEqual(dev.loop_count(voice),1)
            self.assertEqual(dev.state(voice).position,0)
            clock.set_frames(INFINITE+2)
            dev.sync()
            self.assertEqual(frames_of(dev),[(100,-100),(100,-100),(200,-200),(300,-300)])
        self.assertEqual(dev.completions(voice),((1,8,INFINITE+1,INFINITE+1),
                                               (2,9,INFINITE+2,INFINITE+2)))

    def test_bulk_and_incremental_match_across_loop_exit_and_queue(self):
        def run(bulk, rate, count):
            dev, clock, voice = make()
            dev.submit(voice,pcm([10,-30,50,120]),4,True,tag=1)
            dev.set_loop_region(voice,1,3)
            dev.seek_voice(voice,2,47999)
            dev.set_loop_count(voice,count)
            dev.queue(voice,pcm([43]),1,tag=2)
            dev.queue(voice,pcm([-44,55]),2,tag=3)
            dev.set_sample_rate(voice,rate)
            dev.set_resampling_mode(voice,2)
            dev.set_start_delay(voice,5)
            with patch("xpider_emu.audio.MAX_CAPTURE_FRAMES",12):
                for at in ([100] if bulk else range(1,101)):
                    clock.set_frames(at)
                    dev.sync()
            return dev.state(voice),dev.loop_count(voice),dev.completions(voice),dev.capture_pcm()
        for rate in (8000,44100,48000,96000):
            for count in (1,5,50):
                self.assertEqual(run(True,rate,count),run(False,rate,count))

    def test_invalid_args_and_region_change_after_loop_expires(self):
        dev, clock, voice = make()
        dev.submit(voice,pcm([10,20,30]),3,True)
        dev.set_loop_region(voice,1,2)
        api=audio_services(dev,None)
        self.assertEqual(api[GET](voice),INFINITE)
        clock.set_frames(1)
        for h,n in ((99,1),(True,1),([],1),(voice,-1),(voice,INFINITE),
                    (voice,INFINITE+1),(voice,True),(voice,1.0)):
            self.assertEqual(api[SET](h,n),0)
        self.assertEqual(api[GET](99),INVALID)
        self.assertEqual(dev.rendered,0)
        self.assertEqual(api[SET](voice,1),1)
        self.assertEqual(dev.state(voice).position,1)
        clock.set_frames(2)  # wraps once, then plays out the suffix
        self.assertFalse(dev.set_loop_region(voice,0,1))
        self.assertEqual(dev.state(voice).position,1)
        self.assertEqual(api[GET](voice),0)
        self.assertFalse(dev.set_loop_count(voice,3))
        dev.stop_voice(voice)
        self.assertEqual(api[GET](voice),0)
        dev.submit(voice,pcm([7]),1,True)
        self.assertEqual(api[GET](voice),INFINITE)


def guest():
    names=("CreateVoice","SetVoicePaused","SubmitBuffer","SetVoiceLoopRegion",
           SET[1],GET[1],"ReadVoiceCompletion")
    iat={name:0x20c0+i*8 for i,name in enumerate(names)}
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
    emit("41 b8 04 00 00 00 41 b9 01 00 00 00")
    call("SubmitBuffer")
    emit("89 f1 ba 01 00 00 00 41 b8 03 00 00 00")
    call("SetVoiceLoopRegion")
    emit("89 f1 ba 01 00 00 00")
    call(SET[1])
    rel("89 05",0x3180)
    emit("89 f1")
    call(GET[1])
    rel("48 89 05",0x3188)
    emit("89 f1 31 d2")
    call("SetVoicePaused")
    emit("b9 00 04 00 00 ff c9 75 fc")
    emit("89 f1")
    call(GET[1])
    rel("48 89 05",0x3190)
    emit("89 f1")
    rel("48 8d 15",0x3140)
    call("ReadVoiceCompletion")
    rel("89 05",0x3184)
    emit("48 83 c4 28 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2100,0x20c0)
    data[0x500:0x50a]=b"audio.dll\0"
    for i,name in enumerate(names):
        rva=0x2120+0x40*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4c0+i*8,rva)
        offset=0x400+rva-0x2000
        record=b"\0\0"+name.encode("ascii")+b"\0"
        data[offset:offset+len(record)]=record
    data[0xa00:0xa10]=pcm([10,20,30,40])
    return data


class FiniteLoopGuestTests(unittest.TestCase):
    def test_guest_observes_loop_count_and_tail_in_four_engines(self):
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
                    self.assertEqual(struct.unpack("<2I2Q",cpu.memory.read(image.image_base+0x3180,24)),
                                     (1,1,1,0))
                    ordinal,tag,_,consumed=struct.unpack("<4Q",cpu.memory.read(image.image_base+0x3140,32))
                    self.assertEqual((ordinal,tag,consumed),(1,0,6))
                    self.assertEqual([x for x in frames_of(cpu.audio) if x!=(0,0)],
                                     [(x,-x) for x in (10,20,30,20,30,40)])
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()
