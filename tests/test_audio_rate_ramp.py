"""Numerical PCM and exact output-clock source-rate automation fixtures."""
from fractions import Fraction
import random
import struct
import unittest
from unittest.mock import patch

from pe_loader import parse_pe
from tests.test_audio import Clock, frames_of, constant_pcm
from tests.test_tls import build_image
from tests.test_sse41_extrema import backends
from xpider_emu.audio import (AudioDevice, audio_service_placeholders, audio_services,
                              _floor_sum, _rate_units)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

RAMP="SetVoiceSampleRateRamp"
LIMIT=480000
RATE=48000


def rate_at(start,target,tick,duration):
    if tick>=duration:return target
    return int(Fraction(start*(duration-tick)+target*tick,duration)+Fraction(1,2))


def nearest(value):
    return int(value+Fraction(1,2)) if value>=0 else -int(-value+Fraction(1,2))


def pack(frames):
    return b"".join(struct.pack("<hh",*f) for f in frames)


def sample_at(pcm,pos,rate,mode):
    i=pos.numerator//pos.denominator
    if mode==0:return pcm[i%len(pcm)]
    if mode==2 and rate>RATE:
        width=Fraction(rate,RATE)
        end=pos+width
        totals=[Fraction(0),Fraction(0)]
        for k in range(i,-(-end.numerator//end.denominator)):
            weight=min(end,k+1)-max(pos,k)
            for ch in range(2):totals[ch]+=weight*pcm[k%len(pcm)][ch]
        return tuple(nearest(v/width) for v in totals)
    f=pos-i
    return tuple(nearest(a*(1-f)+b*f)
                 for a,b in zip(pcm[i%len(pcm)],pcm[(i+1)%len(pcm)]))


class RateRampTests(unittest.TestCase):
    def make(self):
        clock=Clock();dev=AudioDevice(clock)
        return dev,clock,dev.create_voice()

    def test_floor_sums_and_rounded_rate_subintervals(self):
        rng=random.Random(301037)
        for _ in range(4096):
            n=rng.randrange(65);m=rng.randrange(1,97)
            a=rng.randrange(-1000,1001);b=rng.randrange(-10000,10001)
            self.assertEqual(_floor_sum(n,m,a,b),sum((a*i+b)//m for i in range(n)))
        for _ in range(4096):
            start,target=rng.randrange(8000,96001),rng.randrange(8000,96001)
            d=rng.randrange(1,100);e=rng.randrange(d)
            skip,n=rng.randrange(128),rng.randrange(128)
            ramp=(start,target,d,e)
            self.assertEqual(_rate_units(rate_at(start,target,e,d),ramp,skip,n),
                             sum(rate_at(start,target,t,d) for t in range(e+skip,e+skip+n)))
        # Maximum duration and an arbitrarily large constant tail.
        for start,target in ((8000,96000),(96000,8000)):
            total=sum((start*(LIMIT-i)+target*i+LIMIT//2)//LIMIT for i in range(LIMIT))
            self.assertEqual(_rate_units(start,(start,target,LIMIT,0),0,LIMIT+10**12),
                             total+target*10**12)

    def test_numeric_pcm_all_resamplers_against_independent_rational_cursor(self):
        rng=random.Random(30173)
        dev,clock,h=self.make()
        expected=[];total=0
        for batch in range(64):
            start,target=rng.randrange(8000,96001),rng.randrange(8000,96001)
            duration=rng.randrange(1,65);mode=batch%3
            length=rng.randrange(1,17)
            pcm=[(rng.randrange(-32768,32768),rng.randrange(-32768,32768))
                 for _ in range(length)]
            initial=rng.randrange(length);phase=rng.randrange(RATE)
            self.assertTrue(dev.set_sample_rate(h,start))
            self.assertTrue(dev.set_resampling_mode(h,mode))
            self.assertTrue(dev.submit(h,pack(pcm),length,loop=True))
            self.assertTrue(dev.seek_voice(h,initial,phase))
            self.assertTrue(dev.set_sample_rate_ramp(h,target,duration))
            pos=Fraction(initial)+Fraction(phase,RATE)
            consumed=dev.state(h).consumed_frames
            for n in range(32):
                rate=rate_at(start,target,n,duration)
                expected.append(sample_at(pcm,pos,rate,mode))
                pos+=Fraction(rate,RATE)
            consumed+=pos.numerator//pos.denominator-initial
            pos%=length
            total+=32;clock.set_frames(total);dev.sync()
            state=dev.state(h)
            whole=pos.numerator//pos.denominator
            self.assertEqual((state.position,state.phase),(whole,int((pos-whole)*RATE)))
            self.assertEqual(state.consumed_frames,consumed)
            self.assertEqual(state.source_rate,rate_at(start,target,32,duration))
        self.assertEqual(frames_of(dev),expected)

    def test_bulk_matches_stepped_finite_loops_and_exact_completion_boundaries(self):
        rng=random.Random(43753)
        with patch("xpider_emu.audio.MAX_CAPTURE_FRAMES",16):
            for case in range(48):
                start,target=rng.randrange(8000,96001),rng.randrange(8000,96001)
                duration=rng.randrange(1,160);delay=rng.randrange(1,45)
                length=7;lo,hi=2,5;repeats=rng.randrange(1,9)
                queued=(1,3,2,8);phase=rng.randrange(RATE)
                bulk,clock,h=self.make();step,clock2,j=self.make()
                for dev,voice in ((bulk,h),(step,j)):
                    dev.set_sample_rate(voice,start)
                    dev.set_resampling_mode(voice,case%3)
                    dev.submit(voice,constant_pcm(length,case+1),length,loop=True,tag=10)
                    dev.set_loop_region(voice,lo,hi)
                    dev.set_loop_count(voice,repeats)
                    dev.seek_voice(voice,0,phase)
                    for tag,n in enumerate(queued,11):dev.queue(voice,constant_pcm(n,tag),n,tag=tag)
                    dev.set_start_delay(voice,delay)
                    dev.set_sample_rate_ramp(voice,target,duration)
                end=320
                clock.set_frames(end);bulk.sync()
                for t in range(1,end+1):
                    clock2.set_frames(t);step.sync()
                # Independently integrate the quantized rate only after the
                # delay and mark each whole-source completion boundary.
                lengths=(length+repeats*(hi-lo),*queued)
                expected=[];units=phase;threshold=0;idx=0
                for n in range(delay,end):
                    units+=rate_at(start,target,n,duration)
                    while idx<len(lengths) and units>=(threshold+lengths[idx])*RATE:
                        threshold+=lengths[idx]
                        expected.append((idx+1,10+idx,n+1,threshold));idx+=1
                self.assertEqual(len(expected),5)
                self.assertEqual(bulk.completions(h),tuple(expected),(case,start,target,duration))
                self.assertEqual(step.completions(j),tuple(expected))
                self.assertEqual(bulk.state(h),step.state(j))
                self.assertEqual(bulk.capture_pcm(),step.capture_pcm())
        # A long finite loop must finish during the skipped part of a
        # maximum-duration ramp; the constant tail can be much larger.
        with patch("xpider_emu.audio.MAX_CAPTURE_FRAMES",16):
            dev,clock,h=self.make()
            dev.set_sample_rate(h,8000)
            dev.submit(h,constant_pcm(3,12),3,loop=True,tag=17)
            dev.set_loop_count(h,10000)
            dev.set_sample_rate_ramp(h,96000,LIMIT)
            needed=30003*RATE;units=0
            for n in range(LIMIT):
                units+=(8000*(LIMIT-n)+96000*n+LIMIT//2)//LIMIT
                if units>=needed:break
            clock.set_frames(10**12);dev.sync()
            self.assertEqual(dev.completions(h),((1,17,n+1,30003),))
            self.assertEqual(dev.state(h).source_rate,96000)
            self.assertEqual(frames_of(dev),[(0,0)]*16)

    def test_two_independent_active_ramps_across_a_capture_skip(self):
        configurations=((8000,96000,211,[(100,-200),(300,-400),(-500,600)]),
                        (96000,11025,93,[(-700,800),(900,-1000)]))
        with patch("xpider_emu.audio.MAX_CAPTURE_FRAMES",16):
            dev,clock,h=self.make();other=dev.create_voice()
            for voice,(start,target,duration,pcm) in zip((h,other),configurations):
                dev.set_sample_rate(voice,start)
                dev.set_resampling_mode(voice,2)
                dev.submit(voice,pack(pcm),len(pcm),loop=True)
                dev.seek_voice(voice,0,12345)
                dev.set_sample_rate_ramp(voice,target,duration)
            positions=[Fraction(12345,RATE)]*2
            expected=[]
            for n in range(157):
                values=[]
                for i,(start,target,duration,pcm) in enumerate(configurations):
                    rate=rate_at(start,target,n,duration)
                    values.append(sample_at(pcm,positions[i],rate,2))
                    positions[i]+=Fraction(rate,RATE)
                expected.append(tuple(a+b for a,b in zip(*values)))
            clock.set_frames(157);dev.sync()
            self.assertEqual(frames_of(dev),expected[-16:])
            for voice,(start,target,duration,pcm),position in zip(
                    (h,other),configurations,positions):
                state=dev.state(voice)
                whole=position.numerator//position.denominator
                self.assertEqual((state.position,state.phase,state.consumed_frames),
                                 (whole%len(pcm),int((position-whole)*RATE),whole))
                self.assertEqual(state.source_rate,rate_at(start,target,157,duration))

    def test_idle_delay_pause_retarget_stop_and_release(self):
        dev,clock,h=self.make()
        dev.set_sample_rate(h,8000)
        self.assertTrue(dev.set_sample_rate_ramp(h,96000,8))
        clock.set_frames(2)
        dev.submit(h,constant_pcm(12,5),12,loop=True,tag=11)
        self.assertEqual(dev.state(h).source_rate,30000)
        dev.set_start_delay(h,2)
        clock.set_frames(3);dev.set_paused(h,True)
        clock.set_frames(5);dev.set_paused(h,False)
        self.assertEqual(dev.state(h).source_rate,63000)
        self.assertEqual((dev.state(h).position,dev.state(h).phase),(0,0))
        dev.set_volume_ramp(h,0,10)
        self.assertTrue(dev.set_sample_rate_ramp(h,24000,3))
        clock.set_frames(6);dev.sync()
        self.assertEqual((dev.state(h).position,dev.state(h).phase),(1,15000))
        self.assertEqual(dev.state(h).source_rate,50000)
        self.assertIsNotNone(dev.voices[h].volume_ramp)
        dev.stop_voice(h);clock.set_frames(8);dev.sync()
        self.assertEqual(dev.state(h).source_rate,24000)
        self.assertIsNone(dev.voices[h].source_rate_ramp)
        self.assertTrue(dev.set_sample_rate_ramp(h,96000,20))
        self.assertTrue(dev.set_sample_rate(h,44100))
        self.assertIsNone(dev.voices[h].source_rate_ramp)
        self.assertTrue(dev.set_sample_rate_ramp(h,44100,10))
        self.assertIsNone(dev.voices[h].source_rate_ramp)
        self.assertTrue(dev.set_sample_rate_ramp(h,8000,20))
        self.assertTrue(dev.set_sample_rate_ramp(h,96000,0))
        self.assertIsNone(dev.voices[h].source_rate_ramp)
        self.assertTrue(dev.release_voice(h));self.assertEqual(dev.create_voice(),h)
        self.assertEqual(dev.state(h).source_rate,RATE)

    def test_invalid_rate_ramp_does_not_sync_and_guest_width(self):
        dev,clock,h=self.make()
        callback=audio_services(dev,Memory())["audio.dll",RAMP]
        self.assertIn(("audio.dll",RAMP),audio_service_placeholders())
        dev.submit(h,constant_pcm(2,7),2,loop=True)
        dev.set_sample_rate_ramp(h,8000,20)
        prior=dev.voices[h].source_rate_ramp
        clock.set_frames(5)
        for args in ((99,8000,5),(True,8000,5),(h,7999,5),(h,96001,5),
                     (h,True,5),(h,8000.0,5),(h,8000,-1),(h,8000,True),
                     (h,8000,LIMIT+1),(h,8000,(1<<32)|LIMIT+1),(h,8000,1<<64),
                     (h,(1<<32)|8000,5)):
            self.assertEqual(callback(*args),0)
            self.assertEqual(dev.rendered,0)
            self.assertEqual(dev.voices[h].source_rate_ramp,prior)
        for args in ((h,8000,True),(h,8000,-1),(h,8000,LIMIT+1),(h,8000,1.5)):
            self.assertFalse(dev.set_sample_rate_ramp(*args))
        self.assertEqual(callback(h,96000,(7<<32)|3),1)
        self.assertEqual(dev.rendered,5)
        start=rate_at(RATE,8000,5,20)
        self.assertEqual(dev.state(h).source_rate,start)
        clock.set_frames(6)
        self.assertEqual(dev.state(h).source_rate,rate_at(start,96000,1,3))
        clock.set_frames(8)
        self.assertEqual(dev.state(h).source_rate,96000)


def guest():
    names=("CreateVoice","SubmitBuffer",RAMP,"GetVoiceState")
    iat={name:0x20c0+i*8 for i,name in enumerate(names)}
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(n):rel("ff 15",iat[n])
    call(names[0]);emit("89 c6")
    emit("89 f1");rel("48 8d 15",0x3140)
    emit("41 b8 08 00 00 00 45 31 c9")
    call(names[1]);rel("89 05",0x3170)
    emit("89 f1 ba 00 77 01 00 49 b8")
    code.extend(struct.pack("<Q",(2<<32)|4))
    call(RAMP);rel("89 05",0x3174)
    emit("b9 00 04 00 00 ff c9 75 fc")
    emit("89 f1");rel("48 8d 15",0x3100);emit("41 b8 30 00 00 00")
    call(names[3]);rel("89 05",0x3178)
    emit("48 83 c4 28 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2100,0x20c0)
    data[0x500:0x50a]=b"audio.dll\0"
    for i,name in enumerate(names):
        rva=0x2120+0x40*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4c0+i*8,rva)
        raw=b"\0\0"+name.encode("ascii")+b"\0";at=0x400+rva-0x2000
        data[at:at+len(raw)]=raw
    # Keep PCM separate from the 48-byte state output.
    values=[(i+1,-i-1) for i in range(8)]
    data[0xb40:0xb60]=pack(values)
    return parse_pe(data)


class RateRampGuestTests(unittest.TestCase):
    def test_guest_output_clock_ramp_and_state_all_engines(self):
        image=guest()
        with self.assertRaises(PEExecutionError):create_pe_cpu(image,return_from_entry=True)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,audio=True,backend=backend,
                              services=audio_service_placeholders())
            try:
                cpu.run(10000);cpu.audio.sync()
                self.assertEqual(struct.unpack("<3I",cpu.memory.read(image.image_base+0x3170,12)),
                                 (1,1,1))
                state=struct.unpack("<8I2Q",cpu.memory.read(image.image_base+0x3100,48))
                self.assertEqual(state,(0,0,8,8,0,96000,0,0,8,1))
                self.assertEqual([f for f in frames_of(cpu.audio) if f!=(0,0)],
                                 [(i,-i) for i in (1,2,3,4,6,8)])
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
