"""Transactional four-bus automation with inert numerical PCM witnesses."""
import random
import struct
import unittest
from unittest.mock import patch

from tests.test_audio import Clock, frames_of, constant_pcm
from tests.test_audio_mix_buses import Envelope
from tests.test_audio_bus_matrix import MatrixEnvelope, pair, record, mix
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
SRC,OUT=0x10000,0x11000
SET,GET="SetMixBusAutomationProfile","GetMixBusAutomationProfileState"
PROFILE,STATE=112,216


def encoded(plans):
    return b"".join(struct.pack("<II4iI",*p) for p in plans)


def expected(frame,gains,matrices,counts):
    return struct.pack("<Q",frame)+b"".join(record(frame,g,m,n)[8:]
        for g,m,n in zip(gains,matrices,counts))


class BusProfileTests(unittest.TestCase):
    def make(self):
        c=Clock();d=AudioDevice(c);m=Memory()
        m.map(SRC,256,"rw",b"!"*256)
        m.map(OUT,256,"rw",b"!"*256)
        api=audio_services(d,m)
        return d,c,m,lambda name,*args:api["audio.dll",name](*args)

    def test_seeded_four_bus_profiles_against_independent_numeric_ledger(self):
        d,c,m,call=self.make()
        rng=random.Random(652170)
        samples=[(20001,-17001),(-32768,32767),(3,-1),(29001,5003),(-7,9)]
        handles=[d.create_voice() for _ in samples]
        routes=[0,1,2,3,1]
        for h,(l,r),bus in zip(handles,samples,routes):
            d.submit(h,constant_pcm(1,l,r),1,loop=True)
            d.set_voice_bus(h,bus)
        gains=[Envelope() for _ in range(4)]
        matrices=[MatrixEnvelope() for _ in range(4)]
        voices=[Envelope() for _ in handles];device=Envelope()
        frame=0;want=[]
        for _ in range(768):
            new=frame+rng.randrange(9)
            want.extend(mix(samples,routes,voices,gains,matrices,device,n) for n in range(frame,new))
            frame=new;c.set_frames(frame)
            plans=[]
            for g,mat in zip(gains,matrices):
                target=rng.randrange(UNITY+1) if rng.randrange(5) else g.snapshot(frame)[0]
                coefficients=(tuple(rng.randrange(-UNITY,UNITY+1) for _ in range(4))
                              if rng.randrange(5) else mat.snapshot(frame)[0])
                duration,md=rng.randrange(31),rng.randrange(31)
                plans.append((target,duration,*coefficients,md))
                g.set(frame,target,duration);mat.set(frame,coefficients,md)
            m.write(SRC,encoded(plans))
            with patch.object(d,"sync",wraps=d.sync) as sync:
                self.assertEqual(call(SET,SRC,HIGH|PROFILE),1)
                self.assertEqual(sync.call_count,1)
                self.assertEqual(call(GET,OUT+1,HIGH|STATE),1)
                self.assertEqual(sync.call_count,2)
            self.assertEqual(m.read(OUT,STATE+2),b"!"+expected(frame,gains,matrices,
                             [routes.count(b) for b in range(4)])+b"!")
        self.assertEqual(frames_of(d),want)
        self.assertEqual([d.state(h).consumed_frames for h in handles],[frame]*len(handles))

    def test_same_boundary_legacy_retarget_and_unchanged_voice_device(self):
        d,c,m,call=self.make()
        h=d.create_voice();d.set_voice_bus(h,1)
        d.set_voice_aux_send_ramps(h,(0,0,UNITY,0),(0,0,0,0))
        d.submit(h,constant_pcm(1,1111,-2222),1,loop=True)
        d.set_device_volume_ramp(12345,100)
        d.set_mix_bus_volume_ramp(2,0,8)
        d.set_mix_bus_matrix_ramp(2,(-UNITY,0,0,-UNITY),16)
        c.set_frames(4)
        plans=[(UNITY,0,*IDENTITY,0)]*4
        plans[2]=(123,7,0,UNITY,UNITY,0,9)
        m.write(SRC,encoded(plans))
        self.assertEqual(call(SET,SRC,PROFILE),1)
        state=d.mix_bus_automation_profile_state()
        self.assertEqual(state[2].gain.words(),(UNITY//2,123,7))
        self.assertEqual(state[2].matrix.words(),(UNITY//2,0,0,UNITY//2,0,UNITY,UNITY,0,9))
        self.assertEqual(tuple(s.voices for s in state),(0,1,1,0))
        self.assertEqual(d.voices[h].mix_bus,1)
        self.assertEqual(d.voices[h].aux_sends,(0,0,UNITY,0))
        self.assertEqual(d.device_automation_state().gain.target,(12345,))
        self.assertTrue(d.set_mix_bus_volume(2,456))
        self.assertEqual(call(GET,OUT,STATE),1)
        for bus in range(4):
            single=d.mix_bus_automation_state(bus)
            raw=struct.pack("<3I8i2I",*single.gain.words(),*single.matrix.words(),single.voices)
            self.assertEqual(m.read(OUT+8+52*bus,52),raw)
        self.assertEqual(struct.unpack_from("<3I",m.read(OUT,STATE),8+52*2),(456,456,0))
        self.assertEqual(d.state(h).consumed_frames,4)

    def test_invalid_last_record_and_spans_never_synchronize(self):
        d,c,m,call=self.make()
        h=d.create_voice();d.submit(h,constant_pcm(1,123,-321),1,loop=True)
        c.set_frames(3)
        plans=[(UNITY,0,*IDENTITY,0)]*4
        raw=encoded(plans);m.write(SRC,raw)
        m.map(0x20000,56,"rw",raw[:56]);m.map(0x20038,56,"rw",raw[56:])
        m.map(0x21000,PROFILE,"w",raw)
        m.map(0x22000,STATE,"r",b"!"*STATE)
        m.map(0x23000,108,"rw",b"!"*108);m.map(0x2306c,108,"rw",b"!"*108)
        with patch.object(d,"sync",wraps=d.sync) as sync:
            for field,value in ((0,UNITY+1),(1,480001),(2,-UNITY-1),
                                (5,UNITY+1),(6,480001)):
                changed=list(plans);last=list(plans[3]);last[field]=value;changed[3]=tuple(last)
                m.write(SRC,encoded(changed))
                self.assertEqual(call(SET,SRC,PROFILE),0)
            for ptr in (0,-1,True,MAX-7,0x20000,0x21000,[]):
                self.assertEqual(call(SET,ptr,PROFILE),0)
            for size in (0,111,113,True,-1,1<<64):
                self.assertEqual(call(SET,SRC,size),0)
            for ptr in (0,-1,True,MAX-7,0x22000,0x23000,OUT+41,[]):
                self.assertEqual(call(GET,ptr,STATE),0)
            for size in (0,215,217,True,-1,1<<64):
                self.assertEqual(call(GET,OUT,size),0)
            for malformed in ([],plans[:3],plans+[plans[0]],plans[:3]+[(1,0,0)]):
                self.assertFalse(d.set_mix_bus_automation_profile(malformed))
            self.assertEqual(sync.call_count,0)
            self.assertEqual(d.rendered,0)
            self.assertEqual(d.mix_bus_volumes,[UNITY]*4)
            self.assertEqual(m.read(OUT,256),b"!"*256)
            m.write(SRC,raw)
            self.assertEqual(call(SET,SRC,PROFILE),1)
            self.assertEqual(sync.call_count,1)
        top=2**64-STATE
        m.map(top,STATE,"rw",b"!"*STATE)
        self.assertEqual(call(GET,top,STATE),1)
        snapshot=m.read(top,STATE)
        self.assertEqual(struct.unpack_from("<Q",snapshot)[0],3)
        d.rendered=MAX+1
        self.assertEqual(call(GET,top,STATE),0)
        self.assertEqual(m.read(top,STATE),snapshot)

    def test_bulk_empty_buses_and_exact_duration_end(self):
        d,c,m,call=self.make()
        plans=[(0,480000,-UNITY,UNITY,0,-UNITY,479999),
               (12345,245001,*IDENTITY,0),(UNITY,0,0,0,0,0,480000),
               (23456,200001,1,2,3,4,0)]
        m.write(SRC,encoded(plans))
        self.assertEqual(call(SET,SRC,PROFILE),1)
        gains=[Envelope() for _ in range(4)];matrices=[MatrixEnvelope() for _ in range(4)]
        for p,g,mat in zip(plans,gains,matrices):
            g.set(0,p[0],p[1]);mat.set(0,p[2:6],p[6])
        for frame in (0,1,199999,200001,245001,479999,480000,480001):
            c.set_frames(frame)
            self.assertEqual(call(GET,OUT,STATE),1)
            self.assertEqual(m.read(OUT,STATE),expected(frame,gains,matrices,[0]*4))


class BusProfileGuestTests(unittest.TestCase):
    def test_repeated_named_imports_four_engines(self):
        code=bytearray.fromhex("48 83 ec 28")
        def rel(op,target):
            code.extend(bytes.fromhex(op));code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        def emit(s):code.extend(bytes.fromhex(s))
        for i in range(2):
            rel("48 8d 0d",0x3400+i*PROFILE)
            emit("ba 70 00 00 00");rel("ff 15",0x2200+i*0x40);rel("89 05",0x3100+i*8)
            rel("48 8d 0d",0x3600+i*STATE)
            emit("ba d8 00 00 00");rel("ff 15",0x2208+i*0x40);rel("89 05",0x3104+i*8)
        emit("48 83 c4 28 31 c0 c3")
        image,_=fixture("audio.dll",(SET,GET),bytes(code))
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        profiles=[[(123+100*i+b,0,0,UNITY,-UNITY,0,0) for b in range(4)] for i in range(2)]
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,audio=True,
                              backend=backend,services=audio_service_placeholders())
            try:
                for i,plans in enumerate(profiles):
                    cpu.memory.map(IMAGE_BASE+0x3400+i*PROFILE,PROFILE,"r",encoded(plans))
                    cpu.memory.map(IMAGE_BASE+0x3600+i*STATE,STATE,"rw",b"!"*STATE)
                cpu.run(1000)
                self.assertEqual(struct.unpack("<4I",cpu.memory.read(IMAGE_BASE+0x3100,16)),(1,)*4)
                for i,plans in enumerate(profiles):
                    raw=cpu.memory.read(IMAGE_BASE+0x3600+i*STATE,STATE)
                    for bus,p in enumerate(plans):
                        self.assertEqual(struct.unpack_from("<3I8i2I",raw,8+52*bus),
                                         (p[0],p[0],0,*p[2:6],*p[2:6],0,0))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
