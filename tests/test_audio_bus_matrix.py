"""Numerical PCM bus matrix tests; no musical material or host audio."""
from fractions import Fraction
import random
import struct
import unittest
from unittest.mock import patch

from tests.test_audio import Clock, frames_of, constant_pcm
from tests.test_audio_mix_buses import Envelope, rounded, scaled, clamp
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.audio import AudioDevice, audio_services, audio_service_placeholders
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

UNITY=65536
MAX=(1<<64)-1
HIGH=0xfacebeef00000000
IDENTITY=(UNITY,0,0,UNITY)
MATRIX,OUT=0x10000,0x11000
SIZE=60
NAMES=("SetMixBusMatrix","SetMixBusMatrixRamp","GetMixBusAutomationState")


class MatrixEnvelope:
    def __init__(self):
        self.target=self.start=IDENTITY
        self.first=self.end=0

    def snapshot(self,frame):
        if frame>=self.end:return self.target,self.target,0
        ratio=Fraction(frame-self.first,self.end-self.first)
        return tuple(rounded(a+(b-a)*ratio) for a,b in zip(self.start,self.target)),self.target,self.end-frame

    def set(self,frame,target,duration):
        self.start=self.snapshot(frame)[0]
        self.target=target
        self.first=frame
        self.end=frame+(duration if self.start!=target else 0)


def record(frame,gain,matrix,count):
    current,target,remaining=matrix.snapshot(frame)
    return struct.pack("<Q3I8i2I",frame,*gain.snapshot(frame),*current,*target,remaining,count)


def pair(left,right,matrix,gain):
    ll,lr,rl,rr=matrix
    return (rounded(Fraction((left*ll+right*lr)*gain,UNITY**2)),
            rounded(Fraction((left*rl+right*rr)*gain,UNITY**2)))


def mix(samples,routes,voices,buses,matrices,device,frame):
    accum=[[0,0] for _ in range(4)]
    for i,((left,right),bus) in enumerate(zip(samples,routes)):
        g=voices[i].snapshot(frame)[0]
        accum[bus][0]+=scaled(left,g)
        accum[bus][1]+=scaled(right,g)
    routed=[pair(l,r,matrices[b].snapshot(frame)[0],buses[b].snapshot(frame)[0])
            for b,(l,r) in enumerate(accum)]
    return tuple(clamp(scaled(sum(v[c] for v in routed),device.snapshot(frame)[0]))
                 for c in range(2))


class BusMatrixTests(unittest.TestCase):
    def make(self):
        c=Clock();d=AudioDevice(c);m=Memory()
        m.map(MATRIX,256,"rw",b"!"*256)
        m.map(OUT,256,"rw",b"!"*256)
        api=audio_services(d,m)
        return d,c,m,lambda name,*args:api["audio.dll",name](*args)

    def test_bus_sum_matrix_and_gain_single_round(self):
        d,c,m,call=self.make()
        a,b,extra=(d.create_voice() for _ in range(3))
        for h,l,r in ((a,1,-1),(b,1,-1),(extra,-1,1)):
            self.assertTrue(d.submit(h,constant_pcm(1,l,r),1,loop=True))
        d.set_voice_bus(a,1);d.set_voice_bus(b,1);d.set_voice_bus(extra,2)
        m.write(MATRIX,struct.pack("<4i",32768,0,0,32768))
        self.assertEqual(call(NAMES[0],HIGH|1,MATRIX,HIGH|16),1)
        self.assertTrue(d.set_mix_bus_volume(1,32768))
        c.set_frames(1);d.sync()
        # Two 1-valued samples combine before the matrix and master
        # gain. Separate per-voice rounding would give zero instead.
        self.assertEqual(frames_of(d),[(0,0)])
        d.set_mix_bus_volume(2,0)
        c.set_frames(2);d.sync()
        self.assertEqual(frames_of(d)[-1],(1,-1))
        d.set_voice_bus(b,3)
        d.set_mix_bus_volume(3,0)
        c.set_frames(3);d.sync()
        # Applying the two half-gains with intermediate rounding would
        # incorrectly produce +/-1. One quarter rounds to zero.
        self.assertEqual(frames_of(d)[-1],(0,0))
        self.assertEqual([d.state(h).consumed_frames for h in (a,b,extra)],[3]*3)

    def test_signed_matrix_before_final_saturation_and_voice_controls(self):
        d,c,m,call=self.make()
        a,b,extra=(d.create_voice() for _ in range(3))
        d.submit(a,constant_pcm(1,30001,-30001),1,loop=True)
        d.submit(b,constant_pcm(1,30001,-30001),1,loop=True)
        d.submit(extra,constant_pcm(1,32767,32767),1,loop=True)
        d.set_output_matrix(a,(0,-UNITY,UNITY,0))
        d.set_volume(a,40001)
        d.set_channel_volumes(a,52013,41001)
        for h in (a,b):d.set_voice_bus(h,1)
        d.set_voice_bus(extra,3)
        matrix=(UNITY,-UNITY,-UNITY,UNITY)
        d.set_mix_bus_matrix(1,matrix)
        d.set_mix_bus_volume(1,32768)
        d.set_mix_bus_matrix(3,(-UNITY,0,0,0))
        d.set_device_volume(32768)
        c.set_frames(1);d.sync()
        left=rounded(Fraction(30001*40001*52013,UNITY**2))+30001
        right=rounded(Fraction(30001*40001*41001,UNITY**2))-30001
        l,r=pair(left,right,matrix,32768)
        self.assertEqual(frames_of(d),[(clamp(scaled(l-32767,32768)),clamp(scaled(r,32768)))])
        self.assertEqual(d.voices[a].output_matrix,(0,-UNITY,UNITY,0))
        self.assertEqual(d.voices[a].volume,40001)

    def test_seeded_four_bus_signed_matrix_and_gain_envelopes(self):
        d,c,m,call=self.make()
        rng=random.Random(301230)
        samples=[(30001,-30001),(32767,-32768),(-32768,32767),
                 (3,-1),(-20001,21003),(19011,-18017)]
        handles=[d.create_voice() for _ in samples]
        for h,(l,r) in zip(handles,samples):
            d.submit(h,constant_pcm(1,l,r),1,loop=True)
        voices=[Envelope() for _ in handles]
        buses=[Envelope() for _ in range(4)]
        matrices=[MatrixEnvelope() for _ in range(4)]
        device=Envelope()
        routes=[0]*len(handles);want=[];frame=0
        for _ in range(1024):
            new=frame+rng.randrange(9)
            want.extend(mix(samples,routes,voices,buses,matrices,device,n) for n in range(frame,new))
            frame=new;c.set_frames(frame)
            choice=rng.randrange(5)
            bus=rng.randrange(4);target=rng.randrange(UNITY+1);duration=rng.randrange(31)
            if choice==0:
                i=rng.randrange(len(handles))
                self.assertTrue(d.set_voice_bus(handles[i],bus));routes[i]=bus
            elif choice==1:
                self.assertTrue(d.set_mix_bus_volume_ramp(bus,target,duration))
                buses[bus].set(frame,target,duration)
            elif choice==2:
                target_matrix=tuple(rng.randrange(-UNITY,UNITY+1) for _ in range(4))
                if rng.randrange(8)==0:target_matrix=matrices[bus].snapshot(frame)[0]
                m.write(MATRIX,struct.pack("<4i",*target_matrix))
                self.assertEqual(call(NAMES[1],HIGH|bus,MATRIX,HIGH|16,HIGH|duration),1)
                matrices[bus].set(frame,target_matrix,duration)
            elif choice==3:
                i=rng.randrange(len(handles))
                self.assertTrue(d.set_volume_ramp(handles[i],target,duration))
                voices[i].set(frame,target,duration)
            else:
                self.assertTrue(d.set_device_volume_ramp(target,duration))
                device.set(frame,target,duration)
            for bus in range(4):
                self.assertEqual(call(NAMES[2],bus,OUT,SIZE),1)
                self.assertEqual(m.read(OUT,SIZE),record(frame,buses[bus],matrices[bus],routes.count(bus)))
        self.assertEqual(frames_of(d),want)
        self.assertEqual([d.state(h).consumed_frames for h in handles],[frame]*len(handles))

    def test_bulk_skip_active_and_empty_bus_matrices(self):
        end=100001;target=(-UNITY,1,-3,UNITY)
        def run(bulk):
            d,c,m,call=self.make()
            h=d.create_voice();d.set_voice_bus(h,3)
            d.submit(h,constant_pcm(1,30001,-30003),1,loop=True)
            d.set_mix_bus_matrix_ramp(3,target,100000)
            d.set_mix_bus_matrix_ramp(1,target,end+1)
            d.set_mix_bus_volume_ramp(3,123,100000)
            if not bulk:
                for frame in range(4096,end,4096):
                    c.set_frames(frame);d.sync()
            c.set_frames(end);d.sync()
            empty=MatrixEnvelope();empty.set(0,target,end+1)
            self.assertEqual(call(NAMES[2],1,OUT,SIZE),1)
            self.assertEqual(m.read(OUT,SIZE),record(end,Envelope(),empty,0))
            self.assertEqual(d.state(h).consumed_frames,end)
            c.set_frames(end-1)
            self.assertEqual(d.mix_bus_automation_state(1).frame,end)
            d.release_voice(h);self.assertEqual(d.mix_bus_automation_state(3).matrix.current,target)
            return d.capture_pcm()
        bus=Envelope();bus.set(0,123,100000)
        mat=MatrixEnvelope();mat.set(0,target,100000)
        expected=b"".join(struct.pack("<hh",*(clamp(x) for x in
                            pair(30001,-30003,mat.snapshot(i)[0],bus.snapshot(i)[0])))
                            for i in range(end-96000,end))
        self.assertEqual(run(True),expected)
        self.assertEqual(run(False),expected)

    def test_invalid_span_and_matrix_never_sync_before_validation(self):
        d,c,m,call=self.make()
        h=d.create_voice();d.submit(h,constant_pcm(1,123,-321),1,loop=True)
        c.set_frames(3)
        m.map(0x20000,8,"rw",b"!"*8);m.map(0x20008,52,"rw",b"!"*52)
        m.map(0x21000,60,"r",b"!"*60);m.map(0x22000,16,"x",bytes(16))
        m.write(MATRIX,struct.pack("<4i",*IDENTITY))
        with patch.object(d,"sync",wraps=d.sync) as sync:
            for bus in (4,MAX,True,-1,1<<64,[]):
                self.assertEqual(call(NAMES[0],bus,MATRIX,16),0)
                self.assertEqual(call(NAMES[1],bus,MATRIX,16,3),0)
                self.assertEqual(call(NAMES[2],bus,OUT,SIZE),0)
            for ptr in (0,-1,True,MAX-7,0x20000,0x22000,[]):
                self.assertEqual(call(NAMES[0],1,ptr,16),0)
            for size in (0,15,17,True,-1,1<<64):
                self.assertEqual(call(NAMES[1],1,MATRIX,size,3),0)
            for duration in (480001,True,-1,1<<64,[]):
                self.assertEqual(call(NAMES[1],1,MATRIX,16,duration),0)
            for matrix in ((UNITY+1,0,0,UNITY),(-UNITY-1,0,0,UNITY)):
                m.write(MATRIX,struct.pack("<4i",*matrix))
                self.assertEqual(call(NAMES[0],1,MATRIX,16),0)
            for ptr in (0,MAX-10,0x20000,0x21000,True,[]):
                self.assertEqual(call(NAMES[2],1,ptr,SIZE),0)
            for size in (0,59,61,True,1<<64,-1):
                self.assertEqual(call(NAMES[2],1,OUT,size),0)
            self.assertEqual(sync.call_count,0)
            self.assertEqual(d.rendered,0)
            self.assertEqual(m.read(OUT,SIZE+2),b"!"*(SIZE+2))
            self.assertEqual(call(NAMES[2],0,OUT+1,HIGH|SIZE),1)
            self.assertEqual(sync.call_count,1)
        want=record(3,Envelope(),MatrixEnvelope(),1)
        self.assertEqual(m.read(OUT,SIZE+2),b"!"+want+b"!")
        top=(1<<64)-SIZE;m.map(top,SIZE,"rw")
        self.assertEqual(call(NAMES[2],0,top,SIZE),1)
        self.assertEqual(m.read(top,SIZE),want)
        d.rendered=MAX+1
        self.assertEqual(call(NAMES[2],0,OUT,SIZE),0)
        self.assertEqual(m.read(OUT,SIZE+2),b"!"+want+b"!")


class BusMatrixGuestTests(unittest.TestCase):
    def test_all_new_named_imports_repeated_on_four_engines(self):
        code=bytearray.fromhex("48 83 ec 28")
        def rel(op,target):
            code.extend(bytes.fromhex(op))
            code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        def emit(s):code.extend(bytes.fromhex(s))
        # Two copies of each name, one per IAT descriptor. No PCM
        # is submitted: verify only the numeric automation snapshots.
        for i in range(2):
            emit("b9 02 00 00 00")
            rel("48 8d 15",0x3000+i*16)
            emit("41 b8 10 00 00 00")
            rel("ff 15",0x2200+i*0x40)
            rel("89 05",0x31c0+i*12)
            emit("b9 02 00 00 00")
            rel("48 8d 15",0x3020+i*16)
            emit("41 b8 10 00 00 00 45 31 c9")
            rel("ff 15",0x2208+i*0x40)
            rel("89 05",0x31c4+i*12)
            emit("b9 02 00 00 00")
            rel("48 8d 15",0x3100+i*SIZE)
            emit("41 b8 3c 00 00 00")
            rel("ff 15",0x2210+i*0x40)
            rel("89 05",0x31c8+i*12)
        emit("48 83 c4 28 31 c0 c3")
        image,_=fixture("audio.dll",NAMES,bytes(code))
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        mats=((0,UNITY,-UNITY,0),(-UNITY,3,7,UNITY))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,audio=True,
                              backend=backend,services=audio_service_placeholders())
            try:
                cpu.memory.write(IMAGE_BASE+0x3000,struct.pack("<8i",*IDENTITY,*IDENTITY))
                cpu.memory.write(IMAGE_BASE+0x3020,struct.pack("<8i",*mats[0],*mats[1]))
                cpu.run(1000)
                self.assertEqual(struct.unpack("<6I",cpu.memory.read(IMAGE_BASE+0x31c0,24)),(1,)*6)
                for i,mat in enumerate(mats):
                    raw=struct.unpack("<Q3I8i2I",cpu.memory.read(IMAGE_BASE+0x3100+i*SIZE,SIZE))
                    self.assertEqual(raw[1:],(UNITY,UNITY,0,*mat,*mat,0,0))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
