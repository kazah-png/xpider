"""Finite playback-distance observations using inert numeric PCM only."""
import random
import struct
import unittest
from unittest.mock import patch

from pe_loader import parse_pe
from tests.test_audio import Clock, constant_pcm
from tests.test_audio_play_regions import admission
from tests.test_audio_loop_formats import fixture
from tests.test_audio_source_formats import FORMATS
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image
from xpider_emu.audio import AudioDevice, audio_service_placeholders, audio_services
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

HORIZON = "GetVoicePlaybackHorizon"
SIZE = 40
RATE = 48000
MAX = (1 << 64)-1
OUT = 0x10000


def make():
    clock=Clock();device=AudioDevice(clock);voice=device.create_voice()
    memory=Memory();memory.map(OUT,128,"rw",b"!"*128)
    query=audio_services(device,memory)["audio.dll",HORIZON]
    return device,clock,voice,memory,query


def rate_at(start,target,duration,tick):
    if tick>=duration:return target
    return (start*(duration-tick)+target*tick+duration//2)//duration


def brute_drain(units,start,target,duration,delay):
    elapsed=delay
    while units>0:
        units-=rate_at(start,target,duration,elapsed)
        elapsed+=1
    return elapsed


def record(frame,flags,pending,units,output):
    whole,fraction=(MAX,0) if units is None else divmod(units,RATE)
    return (frame,flags,pending,fraction,RATE,whole,output)


class PlaybackHorizonTests(unittest.TestCase):
    def test_idle_paused_infinite_finite_and_fractional_cursor(self):
        d,c,v,m,q=make()
        self.assertEqual(q(v,OUT+1,SIZE),1)
        self.assertEqual(m.read(OUT,SIZE+2),b"!"+struct.pack("<Q4I2Q",*record(0,0,0,0,0))+b"!")
        d.submit(v,constant_pcm(5,0),5,loop=True,tag=10)
        d.set_loop_region(v,1,4);d.seek_voice(v,2,12345)
        d.set_start_delay(v,7)
        self.assertEqual(d.voice_playback_horizon(v),record(0,1|4|8|16|32,0,None,MAX))
        d.set_loop_count(v,3)
        d.queue(v,constant_pcm(4,0),4,loop_region=(1,3,2),tag=20)
        units=(5-2+3*3+4+2*2)*RATE-12345
        self.assertEqual(d.voice_playback_horizon(v),record(0,1|4|8,1,units,27))
        d.set_paused(v,True)
        self.assertEqual(d.voice_playback_horizon(v),record(0,1|2|4|8|32,1,units,MAX))
        c.set_frames(9)
        self.assertEqual(d.voice_playback_horizon(v),record(9,1|2|4|32,1,units,MAX))
        d.set_paused(v,False);d.stop_voice(v)
        self.assertEqual(d.voice_playback_horizon(v),record(9,0,0,0,0))
        self.assertEqual(d.completions(v),())
        d.set_start_delay(v,2);d.set_paused(v,True)
        self.assertEqual(d.voice_playback_horizon(v),record(9,2|8,0,0,0))
        # A rate ramp elapses while paused, as does the start gate;
        # resuming predicts from the new output-clock boundary.
        d.submit(v,constant_pcm(8,0),8,tag=30)
        d.set_sample_rate_ramp(v,8000,10)
        c.set_frames(14)
        self.assertEqual(d.voice_playback_horizon(v),record(14,1|2|32,0,8*RATE,MAX))
        d.set_paused(v,False)
        want=brute_drain(8*RATE,48000,8000,10,5)-5
        self.assertEqual(d.voice_playback_horizon(v),record(14,1,0,8*RATE,want))

    def test_seeded_rate_ramp_and_completion_boundary(self):
        rng=random.Random(92043)
        for case in range(1024):
            d,c,v,_,_=make()
            start,target=rng.randrange(8000,96001),rng.randrange(8000,96001)
            duration,delay=rng.randrange(1,80),rng.randrange(25)
            phase=rng.randrange(RATE)
            d.set_sample_rate(v,start);d.set_resampling_mode(v,case%3)
            lengths=[]
            for index in range(rng.randrange(1,6)):
                _,fmt=rng.choice(FORMATS)
                extent=rng.randrange(1,12)
                lo=rng.randrange(extent);hi=rng.randrange(lo+1,extent+1)
                length=hi-lo
                a=rng.randrange(length);b=rng.randrange(a+1,length+1);n=rng.randrange(1,5)
                plan=(a,b,n) if rng.randrange(2) else None
                if index==0:
                    pos=rng.randrange(b if plan else length)
                    lengths.append(length+(b-a)*n-pos if plan else length-pos)
                else:lengths.append(length+(b-a)*n if plan else length)
                self.assertTrue(admission(d,v,fmt,extent,fixture(fmt,range(extent)),(lo,hi),
                                          queue=index!=0,plan=plan,tag=index+1))
            self.assertTrue(d.seek_voice(v,pos,phase))
            d.set_start_delay(v,delay);d.set_sample_rate_ramp(v,target,duration)
            units=sum(lengths)*RATE-phase
            horizon=brute_drain(units,start,target,duration,delay)
            state=d.voice_playback_horizon(v)
            self.assertEqual(state[3:],record(0,0,0,units,horizon)[3:])
            self.assertEqual(state.pending,len(lengths)-1)
            tick=rng.randrange(horizon)
            c.set_frames(tick)
            consumed=sum(rate_at(start,target,duration,i) for i in range(delay,tick))
            remain=units-consumed
            state=d.voice_playback_horizon(v)
            self.assertEqual(state.frame,tick)
            self.assertEqual(state[3:],record(tick,0,0,remain,horizon-tick)[3:])
            before=d.completions(v)
            self.assertEqual(d.voice_playback_horizon(v),state)
            self.assertEqual(d.completions(v),before)
            c.set_frames(horizon-1)
            self.assertEqual(d.voice_playback_horizon(v).output_frames,1)
            self.assertTrue(d.state(v).flags&1)
            c.set_frames(horizon)
            self.assertEqual(d.voice_playback_horizon(v),record(horizon,0,0,0,0))
            self.assertEqual(d.completions(v)[-1],
                             (len(lengths),len(lengths),horizon,sum(lengths)))

    def test_maximum_queue_and_long_ramp_tail_without_iteration(self):
        d,c,v,_,_=make()
        repeats=0xfffffffe
        d.set_sample_rate(v,96000)
        for i in range(5):
            call=d.submit if i==0 else d.queue
            self.assertTrue(call(v,bytes(4*48000),48000,loop_region=(0,48000,repeats),tag=i+1))
        d.seek_voice(v,0,47999)
        d.set_start_delay(v,20)
        d.set_sample_rate_ramp(v,8000,137)
        units=5*48000*(repeats+1)*RATE-47999
        self.assertGreater(units,MAX)
        consumed=sum(rate_at(96000,8000,137,i) for i in range(20,137))
        horizon=137+(units-consumed+7999)//8000
        self.assertEqual(d.voice_playback_horizon(v),record(0,1|4|8,4,units,horizon))
        # The query and the actual bulk terminal event must agree even
        # when both distances are far larger than a DWORD.
        with patch("xpider_emu.audio.MAX_CAPTURE_FRAMES",8):
            c.set_frames(horizon-1)
            self.assertEqual(d.voice_playback_horizon(v).output_frames,1)
            c.set_frames(horizon)
            self.assertEqual(d.voice_playback_horizon(v),record(horizon,0,0,0,0))
            self.assertEqual(d.completions(v)[-1],(5,5,horizon,5*48000*(repeats+1)))

    def test_pending_edits_change_distance_without_consuming_records(self):
        d,c,v,_,_=make()
        d.submit(v,constant_pcm(10,0),10,tag=1)
        for tag in (2,3,4):
            d.queue(v,constant_pcm(6,0),6,loop_region=(1,3,2),tag=tag)
        self.assertEqual(d.voice_playback_horizon(v),record(0,1,3,40*RATE,40))
        c.set_frames(3)
        d.trim_queued_region(v,0,1,4)
        d.set_queued_loop_plan(v,1,None)
        d.move_queued_range(v,2,1,0)
        self.assertEqual(d.voice_playback_horizon(v),record(3,1,3,30*RATE,30))
        d.cancel_queued_tag(v,4)
        self.assertEqual(d.voice_playback_horizon(v),record(3,1,2,20*RATE,20))
        d.set_sample_rate(v,96000)
        self.assertEqual(d.voice_playback_horizon(v),record(3,1,2,20*RATE,10))
        self.assertEqual(d.completions(v),())
        c.set_frames(13)
        self.assertEqual(d.voice_playback_horizon(v),record(13,0,0,0,0))
        self.assertEqual(d.completions(v)[-1],(3,3,13,23))

    def test_exact_record_rejects_bad_span_before_sync(self):
        d,c,v,m,q=make()
        d.submit(v,constant_pcm(8,0),8,tag=7)
        m.map(0x20000,39,"rw")
        m.map(0x30000,20,"rw");m.map(0x30014,20,"rw")
        m.map(0x40000,40,"r")
        end=(1<<64)-SIZE;m.map(end,SIZE,"rw")
        c.set_frames(3)
        with patch.object(d,"sync",wraps=d.sync) as sync:
            for h in (True,0,MAX,1.0,[]):self.assertEqual(q(h,OUT,SIZE),0)
            for ptr in (0,-1,True,[],1<<64,end+1,0x20000,0x30000,0x40000):
                self.assertEqual(q(v,ptr,SIZE),0)
            for size in (0,39,41,1<<32|SIZE,True,40.0,[],1<<64):
                self.assertEqual(q(v,OUT,size),0)
            self.assertEqual(sync.call_count,0)
            self.assertEqual(d.rendered,0)
            self.assertEqual(q(v,end,SIZE),1)
            self.assertEqual(sync.call_count,1)
        self.assertEqual(m.read(end,SIZE),struct.pack("<Q4I2Q",*record(3,1,0,5*RATE,5)))
        self.assertEqual(m.read(OUT,128),b"!"*128)
        with patch("xpider_emu.audio.MAX_CAPTURE_FRAMES",8):
            c.set_frames(MAX+1)
            self.assertEqual(q(v,OUT,SIZE),0)
            self.assertEqual(d.voice_playback_horizon(v).frame,MAX+1)
            self.assertEqual(m.read(OUT,128),b"!"*128)
        d.release_voice(v)
        self.assertEqual(q(v,OUT,SIZE),0)


def guest():
    names=("CreateVoice","SetVoicePaused","SubmitTaggedBuffer","QueueTaggedBuffer",HORIZON)
    iat={name:0x20c0+i*8 for i,name in enumerate(names)}
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(name):rel("ff 15",iat[name])
    call("CreateVoice");emit("89 c6")
    emit("89 f1 ba 01 00 00 00");call("SetVoicePaused")
    for name,tag in (("SubmitTaggedBuffer",10),("QueueTaggedBuffer",20)):
        emit("89 f1");rel("48 8d 15",0x3000)
        emit("41 b8 04 00 00 00 49 b9");code.extend(struct.pack("<Q",tag));call(name)
    for i,cap in enumerate((SIZE,SIZE,1<<32|SIZE)):
        emit("89 f1");rel("48 8d 15",0x3040+48*i)
        emit("49 b8");code.extend(struct.pack("<Q",cap));call(HORIZON)
        rel("89 05",0x3100+4*i)
    emit("48 83 c4 28 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2100,0x20c0)
    data[0x500:0x50a]=b"audio.dll\0"
    for i,name in enumerate(names):
        rva=0x2120+0x40*i
        struct.pack_into("<Q",data,0x480+i*8,rva);struct.pack_into("<Q",data,0x4c0+i*8,rva)
        offset=0x400+rva-0x2000
        raw=bytes(2)+name.encode("ascii")+bytes(1)
        data[offset:offset+len(raw)]=raw
    return parse_pe(data)


class HorizonGuestTests(unittest.TestCase):
    def test_named_guest_queries_all_engines(self):
        image=guest()
        self.assertIn(("audio.dll",HORIZON),audio_service_placeholders())
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,audio=True,
                              services=audio_service_placeholders(),backend=backend)
            try:
                cpu.memory.write(image.image_base+0x3040,b"!"*144)
                cpu.run(10000)
                self.assertEqual(cpu.memory.read(image.image_base+0x3100,12),struct.pack("<3I",1,1,0))
                frames=[]
                for i in range(2):
                    raw=cpu.memory.read(image.image_base+0x3040+48*i,48)
                    values=struct.unpack("<Q4I2Q",raw[:SIZE])
                    frames.append(values[0])
                    self.assertEqual(values[1:],record(0,1|2|32,1,8*RATE,MAX)[1:])
                    self.assertEqual(raw[SIZE:],b"!"*8)
                self.assertLessEqual(*frames)
                self.assertEqual(cpu.memory.read(image.image_base+0x30a0,48),b"!"*48)
                self.assertEqual(cpu.audio.completions(1),())
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
