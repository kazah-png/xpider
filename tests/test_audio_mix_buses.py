"""Synthetic numeric PCM mix-bus routing and gain; no music or host device."""
from fractions import Fraction
import random
import struct
import unittest
from unittest.mock import patch

from pe_loader import parse_pe
from tests.test_audio import Clock, frames_of, constant_pcm
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image, IMAGE_BASE
from xpider_emu.audio import AudioDevice, audio_services, audio_service_placeholders
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

UNITY=65536
MAX=(1<<64)-1
HIGH=0xfacebeef00000000
OUT=0x10000
SIZE=24
NAMES=("SetVoiceBus","GetVoiceBus","SetMixBusVolume","SetMixBusVolumeRamp","GetMixBusState")


def rounded(value):
    v=int(abs(value)+Fraction(1,2))
    return -v if value<0 else v


def scaled(value,gain):
    return rounded(Fraction(value*gain,UNITY))


def clamp(value):
    return min(32767,max(-32768,value))


class Envelope:
    def __init__(self):
        self.target=self.start=UNITY
        self.first=self.end=0

    def snapshot(self,frame):
        if frame>=self.end:return self.target,self.target,0
        ratio=Fraction(frame-self.first,self.end-self.first)
        return rounded(self.start+(self.target-self.start)*ratio),self.target,self.end-frame

    def set(self,frame,target,duration):
        self.start=self.snapshot(frame)[0]
        self.target=target
        self.first=frame
        self.end=frame+(duration if self.start!=target else 0)


def record(frame,env,count):
    return struct.pack("<Q4I",frame,*env.snapshot(frame),count)


def mixed(samples,routes,voices,buses,device,frame):
    accum=[[0,0] for _ in range(4)]
    for i,((left,right),bus) in enumerate(zip(samples,routes)):
        g=voices[i].snapshot(frame)[0]
        accum[bus][0]+=scaled(left,g)
        accum[bus][1]+=scaled(right,g)
    gain=device.snapshot(frame)[0]
    return tuple(clamp(scaled(sum(scaled(v[c],buses[b].snapshot(frame)[0])
                                  for b,v in enumerate(accum)),gain)) for c in range(2))


class MixBusTests(unittest.TestCase):
    def make(self):
        c=Clock();d=AudioDevice(c);m=Memory()
        m.map(OUT,512,"rw",b"!"*512)
        api=audio_services(d,m)
        return d,c,m,lambda name,*args:api["audio.dll",name](*args)

    def test_unclipped_bus_sum_before_gain_and_final_saturation(self):
        d,c,m,call=self.make()
        a,b,extra=(d.create_voice() for _ in range(3))
        self.assertEqual(call(NAMES[1],a),0)
        self.assertEqual(call(NAMES[4],0,OUT+1,HIGH|SIZE),1)
        self.assertEqual(m.read(OUT,SIZE+2),b"!"+record(0,Envelope(),3)+b"!")
        for h,l,r in ((a,30001,-30001),(b,30001,-30001),(extra,-30000,30000)):
            self.assertTrue(d.submit(h,constant_pcm(1,l,r),1,loop=True))
        # Default routes reproduce the prior sum exactly.
        c.set_frames(1)
        self.assertEqual(call(NAMES[0],a,HIGH|1),1)
        self.assertEqual(call(NAMES[0],b,1),1)
        self.assertEqual(call(NAMES[0],extra,2),1)
        self.assertEqual(call(NAMES[2],1,HIGH|32768),1)
        c.set_frames(2);d.sync()
        # Two half ties would round independently to 30002 if gain
        # were incorrectly applied to each voice instead of the bus.
        self.assertEqual(frames_of(d),[(30002,-30002),(1,-1)])
        d.set_mix_bus_volume(1,UNITY)
        d.set_mix_bus_volume(2,0)
        d.set_device_volume(32768)
        c.set_frames(3);d.sync()
        self.assertEqual(frames_of(d)[-1],(30001,-30001))
        self.assertEqual([d.voices[h].volume for h in (a,b,extra)],[UNITY]*3)
        self.assertEqual([d.state(h).consumed_frames for h in (a,b,extra)],[3]*3)

        # Voice matrix/master/channel stages retain their original
        # single-rounding rule before a separate bus rounding.
        d,c,m,call=self.make()
        a,b=d.create_voice(),d.create_voice()
        d.submit(a,constant_pcm(1,19999,-23001),1,loop=True)
        d.submit(b,constant_pcm(1,-12345,21789),1,loop=True)
        d.set_output_matrix(a,(0,-UNITY,UNITY,0))
        d.set_volume(a,40001)
        d.set_channel_volumes(a,52013,41001)
        for h in (a,b):d.set_voice_bus(h,2)
        d.set_mix_bus_volume(2,32768)
        d.set_device_volume(0x9000)
        c.set_frames(1);d.sync()
        left=rounded(Fraction(23001*40001*52013,UNITY**2))-12345
        right=rounded(Fraction(19999*40001*41001,UNITY**2))+21789
        self.assertEqual(frames_of(d),[(clamp(scaled(scaled(left,32768),0x9000)),
                                        clamp(scaled(scaled(right,32768),0x9000)))])

    def test_routes_pause_delay_queue_release_and_retarget(self):
        d,c,m,call=self.make()
        h=d.create_voice()
        d.set_mix_bus_volume_ramp(2,0,8)
        d.submit(h,constant_pcm(2,10000,-10000),2,tag=7)
        d.queue(h,constant_pcm(3,20000,-20000),3,tag=8)
        c.set_frames(1)
        d.set_voice_bus(h,2)
        c.set_frames(2)
        d.set_paused(h,True)
        c.set_frames(4)
        self.assertEqual(d.mix_bus_state(2).gain,((32768,),(0,),4))
        d.set_mix_bus_volume_ramp(2,UNITY,4)
        self.assertEqual(d.mix_bus_state(2).gain,((32768,),(UNITY,),4))
        self.assertEqual(d.voice_bus(h),2)
        c.set_frames(6)
        d.set_start_delay(h,1)
        d.set_paused(h,False)
        c.set_frames(8);d.sync()
        self.assertEqual(frames_of(d),[(10000,-10000),(8750,-8750)]+[(0,0)]*5+[(17500,-17500)])
        self.assertEqual(d.state(h).consumed_frames,3)
        self.assertEqual(d.completions(h),((1,7,2,2),))
        self.assertEqual(d.voice_bus(h),2)
        self.assertTrue(d.stop_voice(h))
        self.assertEqual(d.voice_bus(h),2)
        self.assertTrue(d.release_voice(h))
        self.assertEqual(d.mix_bus_state(2).voices,0)
        h2=d.create_voice()
        self.assertEqual(h2,h)
        self.assertEqual(d.voice_bus(h2),0)
        self.assertEqual(d.mix_bus_state(0).voices,1)
        self.assertEqual(d.mix_bus_state(2).gain,((UNITY,),(UNITY,),0))

    def test_seeded_four_bus_ledger_with_independent_voice_and_device_ramps(self):
        d,c,m,call=self.make()
        rng=random.Random(92199)
        samples=[(30001,-30001),(32767,-32768),(-32768,32767),
                 (3,-1),(-20001,21003),(19011,-18017)]
        handles=[d.create_voice() for _ in samples]
        for h,(l,r) in zip(handles,samples):
            d.submit(h,constant_pcm(1,l,r),1,loop=True)
        voices=[Envelope() for _ in handles]
        buses=[Envelope() for _ in range(4)]
        device=Envelope()
        routes=[0]*len(handles)
        want=[]
        frame=0
        for _ in range(1024):
            new=frame+rng.randrange(9)
            want.extend(mixed(samples,routes,voices,buses,device,n) for n in range(frame,new))
            frame=new
            c.set_frames(frame)
            choice=rng.randrange(4)
            target=rng.randrange(UNITY+1);duration=rng.randrange(31)
            if choice==0:
                i=rng.randrange(len(handles));bus=rng.randrange(4)
                self.assertEqual(call(NAMES[0],handles[i],bus),1)
                routes[i]=bus
            elif choice==1:
                bus=rng.randrange(4)
                if rng.randrange(8)==0:target=buses[bus].snapshot(frame)[0]
                self.assertEqual(call(NAMES[3],bus,target,duration),1)
                buses[bus].set(frame,target,duration)
            elif choice==2:
                i=rng.randrange(len(handles))
                self.assertTrue(d.set_volume_ramp(handles[i],target,duration))
                voices[i].set(frame,target,duration)
            else:
                self.assertTrue(d.set_device_volume_ramp(target,duration))
                device.set(frame,target,duration)
            for bus in range(4):
                self.assertEqual(call(NAMES[4],bus,OUT,SIZE),1)
                self.assertEqual(m.read(OUT,SIZE),record(frame,buses[bus],routes.count(bus)))
            for h,bus in zip(handles,routes):
                self.assertEqual(call(NAMES[1],h),bus)
        self.assertEqual(frames_of(d),want)
        self.assertEqual([d.state(h).consumed_frames for h in handles],[frame]*len(handles))

    def test_bulk_skip_active_and_empty_bus_ramps(self):
        end=180000
        def run(bulk):
            d,c,m,call=self.make()
            h=d.create_voice()
            d.set_voice_bus(h,3)
            d.submit(h,constant_pcm(1,30001,-30003),1,loop=True)
            d.set_mix_bus_volume_ramp(3,0,150000)
            d.set_mix_bus_volume_ramp(1,123,180001)
            if not bulk:
                for frame in range(4096,end,4096):
                    c.set_frames(frame);d.sync()
            c.set_frames(end);d.sync()
            empty=Envelope();empty.set(0,123,180001)
            self.assertEqual(call(NAMES[4],1,OUT,SIZE),1)
            self.assertEqual(m.read(OUT,SIZE),record(end,empty,0))
            self.assertEqual(d.state(h).consumed_frames,end)
            c.set_frames(end-1)
            self.assertEqual(call(NAMES[4],1,OUT,SIZE),1)
            self.assertEqual(m.read(OUT,SIZE),record(end,empty,0))
            return d.capture_pcm()
        bus=Envelope();bus.set(0,0,150000)
        expected=b"".join(struct.pack("<hh",scaled(30001,bus.snapshot(i)[0]),
                                      scaled(-30003,bus.snapshot(i)[0]))
                          for i in range(end-96000,end))
        self.assertEqual(run(True),expected)
        self.assertEqual(run(False),expected)

    def test_exact_snapshot_spans_and_invalid_calls_do_not_sync(self):
        d,c,m,call=self.make()
        h=d.create_voice();d.submit(h,constant_pcm(1,123,-321),1,loop=True)
        c.set_frames(3)
        m.map(0x20000,12,"rw",b"!"*12);m.map(0x2000c,12,"rw",b"!"*12)
        m.map(0x21000,24,"r",b"!"*24)
        with patch.object(d,"sync",wraps=d.sync) as sync:
            for bus in (4,MAX,True,-1,1<<64,[]):
                self.assertEqual(call(NAMES[0],h,bus),0)
                self.assertEqual(call(NAMES[2],bus,UNITY),0)
                self.assertEqual(call(NAMES[3],bus,0,3),0)
                self.assertEqual(call(NAMES[4],bus,OUT,SIZE),0)
            for handle in (0,-1,MAX,True,[]):
                self.assertEqual(call(NAMES[0],handle,1),0)
                self.assertEqual(call(NAMES[1],handle),MAX)
            for number in (-1,True,1<<64,[]):
                self.assertEqual(call(NAMES[3],1,number,1),0)
                self.assertEqual(call(NAMES[3],1,0,number),0)
            self.assertEqual(call(NAMES[3],1,0,480001),0)
            for ptr in (0,MAX-10,0x20000,0x21000,True,[]):
                self.assertEqual(call(NAMES[4],1,ptr,SIZE),0)
            for size in (0,23,25,True,1<<64,-1):
                self.assertEqual(call(NAMES[4],1,OUT,size),0)
            self.assertEqual(sync.call_count,0)
            self.assertEqual(d.rendered,0)
            self.assertEqual(m.read(OUT,SIZE+2),b"!"*(SIZE+2))
            self.assertEqual(call(NAMES[4],0,OUT+1,HIGH|SIZE),1)
            self.assertEqual(sync.call_count,1)
        self.assertEqual(m.read(OUT,SIZE+2),b"!"+record(3,Envelope(),1)+b"!")
        self.assertEqual(d.voice_bus(h),0)
        self.assertEqual(call(NAMES[2],0,HIGH|0x20000),1)
        self.assertEqual(d.mix_bus_state(0).gain,((UNITY,),(UNITY,),0))
        top=(1<<64)-SIZE
        m.map(top,SIZE,"rw")
        self.assertEqual(call(NAMES[4],0,top,SIZE),1)
        self.assertEqual(m.read(top,SIZE),record(3,Envelope(),1))
        d.rendered=MAX+1
        self.assertEqual(call(NAMES[4],0,OUT,SIZE),0)
        self.assertEqual(m.read(OUT,SIZE+2),b"!"+record(3,Envelope(),1)+b"!")


def guest():
    names=("CreateVoice","SubmitBuffer","ReleaseVoice")+NAMES
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(name):rel("ff 15",0x2200+8*names.index(name))
    def save(i):rel("89 05",0x3180+4*i)
    def imm(prefix,value):emit(prefix+" "+struct.pack("<I",value).hex())
    call("CreateVoice");emit("89 c6")
    emit("89 f1");imm("ba",2);call(NAMES[0]);save(0)
    emit("89 f1");call(NAMES[1]);save(1)
    imm("b9",2);imm("ba",32768);call(NAMES[2]);save(2)
    emit("89 f1");rel("48 8d 15",0x3100);imm("41 b8",3);emit("45 31 c9")
    call("SubmitBuffer");save(3)
    emit("b9 00 04 00 00 ff c9 75 fc")
    imm("b9",2);rel("48 8d 15",0x3140);imm("41 b8",SIZE);call(NAMES[4]);save(4)
    imm("b9",2);emit("31 d2");imm("41 b8",3);call(NAMES[3]);save(5)
    emit("b9 00 04 00 00 ff c9 75 fc")
    imm("b9",2);rel("48 8d 15",0x3160);imm("41 b8",SIZE);call(NAMES[4]);save(6)
    emit("89 f1");call("ReleaseVoice");save(7)
    call("CreateVoice");emit("89 c1");call(NAMES[1]);save(8)
    emit("48 83 c4 28 31 c0 c3")
    assert len(code)<=0x200
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2100,0,0,0x2300,0x2200)
    struct.pack_into("<IIIII",data,0x454,0,0,0,0,0)
    data[0x700:0x70a]=b"audio.dll\0"
    for i,name in enumerate(names):
        rva=0x2340+0x30*i
        struct.pack_into("<Q",data,0x500+i*8,rva)
        struct.pack_into("<Q",data,0x600+i*8,rva)
        raw=b"\0\0"+name.encode()+b"\0"
        at=0x400+rva-0x2000
        data[at:at+len(raw)]=raw
    data[0xb00:0xb0c]=struct.pack("<6h",30001,-30001,1,-1,20000,-20000)
    return parse_pe(data)


class MixBusGuestTests(unittest.TestCase):
    def test_named_imports_repeated_snapshots_all_engines(self):
        image=guest()
        with self.assertRaises(PEExecutionError):create_pe_cpu(image,return_from_entry=True)
        for name in NAMES:self.assertIn(("audio.dll",name),audio_service_placeholders())
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,audio=True,
                              backend=backend,services=audio_service_placeholders())
            try:
                cpu.run(10000)
                self.assertEqual(struct.unpack("<9I",cpu.memory.read(IMAGE_BASE+0x3180,36)),
                                 (1,2,1,1,1,1,1,1,0))
                first=struct.unpack("<Q4I",cpu.memory.read(IMAGE_BASE+0x3140,SIZE))
                second=struct.unpack("<Q4I",cpu.memory.read(IMAGE_BASE+0x3160,SIZE))
                self.assertEqual(first[1:],(32768,32768,0,1))
                self.assertEqual(second[1:],(0,0,0,1))
                self.assertGreater(second[0],first[0])
                self.assertEqual([f for f in frames_of(cpu.audio) if f!=(0,0)],
                                 [(15001,-15001),(1,-1),(10000,-10000)])
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
