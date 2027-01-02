"""One-boundary voice automation profiles using inert numerical PCM only."""
import random
import struct
import unittest
from unittest.mock import patch

from tests.test_audio import Clock, frames_of, constant_pcm
from tests.test_audio_automation_state import Envelope, INITIAL, fixed, voice_bytes
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.audio import AudioDevice, audio_service_placeholders, audio_services
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

SET, GET = "SetVoiceAutomationProfile", "GetVoiceAutomationState"
SRC, OUT = 0x10000, 0x10100
UNITY, MAX, HIGH = 65536, (1<<64)-1, 0xfacebeef00000000
SIZE, VSIZE = 48, 88
DEFAULT = (UNITY,0,UNITY,UNITY,0,UNITY,0,0,UNITY,0,48000,0)


def encode(record):
    return struct.pack("<5I4i3I", *record)


def split(record):
    return ((record[0:1], record[1]), (record[2:4], record[4]),
            (record[5:9], record[9]), (record[10:11], record[11]))


class VoiceProfileTests(unittest.TestCase):
    def make(self):
        c=Clock();d=AudioDevice(c);m=Memory();h=d.create_voice()
        m.map(SRC,128,"rw",b"!"*128);m.map(OUT,128,"rw",b"!"*128)
        api=audio_services(d,m)
        return d,c,m,h,api["audio.dll",SET],api["audio.dll",GET]

    def test_seeded_four_envelope_ledger_and_single_sync(self):
        d,c,m,h,set_profile,get=self.make()
        other=d.create_voice()
        ledger=[Envelope(value) for value in INITIAL[:4]]
        rng=random.Random(582024); frame=0
        bounds=((0,UNITY),(0,UNITY),(-UNITY,UNITY),(8000,96000))
        for _ in range(1024):
            frame+=rng.randrange(11);c.set_frames(frame)
            items=[]
            for e,(lo,hi) in zip(ledger,bounds):
                target=(e.snapshot(frame)[0] if rng.randrange(5)==0 else
                        tuple(rng.randint(lo,hi) for _ in e.target))
                duration=rng.randrange(32)
                e.set(frame,target,duration)
                items.extend((*target,duration))
            m.write(SRC+1,encode(items))
            with patch.object(d,"sync",wraps=d.sync) as sync:
                self.assertEqual(set_profile(h,SRC+1,HIGH|SIZE),1)
                self.assertEqual(sync.call_count,1)
                self.assertEqual(get(h,OUT+1,VSIZE),1)
                self.assertEqual(sync.call_count,2)
            self.assertEqual(m.read(OUT,VSIZE+2),b"!"+voice_bytes(frame,[e.snapshot(frame)
                             for e in ledger])+b"!")
        self.assertEqual(d.voice_automation_state(other).master, fixed((UNITY,)))
        self.assertEqual(d.device_automation_state().gain,fixed((UNITY,)))
        self.assertFalse(d.voices[h].pending)

    def test_profile_matches_legacy_operations_during_numeric_playback(self):
        d,c,m,h,set_profile,get=self.make()
        legacy_clock=Clock();legacy=AudioDevice(legacy_clock);v=legacy.create_voice()
        for device,voice in ((d,h),(legacy,v)):
            device.submit(voice,constant_pcm(3,23456,-12345),3,loop=True)
            device.set_voice_bus(voice,2)
            device.set_voice_aux_send_ramps(voice,(0,123,0,0),(0,0,0,0))
            device.set_device_volume_ramp(12345,100)
        rng=random.Random(3102)
        for frame in range(0,800,7):
            c.set_frames(frame);legacy_clock.set_frames(frame)
            r=(rng.randrange(UNITY+1),rng.randrange(17),rng.randrange(UNITY+1),
               rng.randrange(UNITY+1),rng.randrange(17),
               *(rng.randrange(-UNITY,UNITY+1) for _ in range(4)),rng.randrange(17),
               rng.randrange(8000,96001),rng.randrange(17))
            m.write(SRC,encode(r));self.assertEqual(set_profile(h,SRC,SIZE),1)
            self.assertTrue(legacy.set_volume_ramp(v,r[0],r[1]))
            self.assertTrue(legacy.set_channel_volume_ramp(v,r[2],r[3],r[4]))
            self.assertTrue(legacy.set_output_matrix_ramp(v,r[5:9],r[9]))
            self.assertTrue(legacy.set_sample_rate_ramp(v,r[10],r[11]))
            self.assertEqual(d.voice_automation_state(h),legacy.voice_automation_state(v))
            self.assertEqual(d.state(h),legacy.state(v))
        self.assertEqual(frames_of(d),frames_of(legacy))
        self.assertEqual(d.voices[h].mix_bus,2)
        self.assertEqual(d.voices[h].aux_sends,(0,123,0,0))

    def test_invalid_last_fields_and_all_spans_before_sync(self):
        d,c,m,h,set_profile,get=self.make()
        d.submit(h,constant_pcm(2,17,-19),2,loop=True)
        c.set_frames(9)
        raw=encode(DEFAULT);m.write(SRC,raw)
        m.map(0x20000,24,"rw",raw[:24]);m.map(0x20018,24,"rw",raw[24:])
        m.map(0x21000,SIZE,"w",raw)
        top=2**64-SIZE;m.map(top,SIZE,"r",raw)
        with patch.object(d,"sync",wraps=d.sync) as sync:
            for field,value in ((0,UNITY+1),(1,480001),(2,UNITY+1),(3,UNITY+1),
                                (4,480001),(5,-UNITY-1),(6,UNITY+1),(7,-UNITY-1),
                                (8,UNITY+1),(9,480001),(10,7999),(10,96001),(11,480001)):
                record=list(DEFAULT);record[field]=value;m.write(SRC,encode(record))
                self.assertEqual(set_profile(h,SRC,SIZE),0)
            m.write(SRC,raw)
            for ptr in (0,-1,True,MAX-7,0x20000,0x21000,SRC+81,[]):
                self.assertEqual(set_profile(h,ptr,SIZE),0)
            for size in (0,47,49,True,-1,1<<64):
                self.assertEqual(set_profile(h,SRC,size),0)
            for handle in (0,True,999,[]):
                self.assertEqual(set_profile(handle,SRC,SIZE),0)
            for record in ([], DEFAULT[:-1], (*DEFAULT,0), (*DEFAULT[:-1],True)):
                self.assertFalse(d.set_voice_automation_profile(h,record))
            self.assertEqual(sync.call_count,0)
            self.assertEqual(d.rendered,0)
            self.assertEqual(d.voices[h].volume,UNITY)
            self.assertEqual(set_profile(h,top,SIZE),1)
            self.assertEqual(sync.call_count,1)
        self.assertEqual(m.read(top,SIZE),raw)

    def test_paused_bulk_exact_endpoints_and_scalar_retarget(self):
        d,c,m,h,set_profile,get=self.make()
        d.submit(h,constant_pcm(2,9,-11),2,tag=9)
        d.set_paused(h,True)
        r=(0,480000,123,456,479998,-UNITY,UNITY,0,-UNITY,479999,96000,480000)
        m.write(SRC,encode(r));self.assertEqual(set_profile(h,SRC,SIZE),1)
        ledger=[Envelope(value) for value in INITIAL[:4]]
        for e,(target,duration) in zip(ledger,split(r)):e.set(0,target,duration)
        for frame in (1,240000,479998,479999,480000,480001):
            c.set_frames(frame)
            self.assertEqual(get(h,OUT,VSIZE),1)
            self.assertEqual(m.read(OUT,VSIZE),voice_bytes(frame,[e.snapshot(frame) for e in ledger]))
        self.assertEqual(d.position(h),0)
        self.assertEqual(d.completions(h),())
        d.set_volume_ramp(h,UNITY,5)
        ledger[0].set(480001,(UNITY,),5)
        self.assertEqual(get(h,OUT,VSIZE),1)
        self.assertEqual(m.read(OUT,VSIZE),voice_bytes(480001,[e.snapshot(480001) for e in ledger]))

    def test_guest_repeated_named_imports_four_engines(self):
        code=bytearray.fromhex("48 83 ec 28")
        def emit(s):code.extend(bytes.fromhex(s))
        def rel(op,target):
            emit(op);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        rel("ff 15",0x2200);emit("89 c6")
        for i in range(2):
            emit("89 f1");rel("48 8d 15",0x3400+i*SIZE)
            emit("41 b8 30 00 00 00");rel("ff 15",0x2208+i*0x40);rel("89 05",0x3100+i*8)
            emit("89 f1");rel("48 8d 15",0x3600+i*VSIZE)
            emit("41 b8 58 00 00 00");rel("ff 15",0x2210+i*0x40);rel("89 05",0x3104+i*8)
        emit("48 83 c4 28 31 c0 c3")
        image,_=fixture("audio.dll",("CreateVoice",SET,GET),bytes(code))
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        records=[(100+i,0,200+i,300+i,0,-100,200,-300,400,0,8000+i,0) for i in range(2)]
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,audio=True,
                              backend=backend,services=audio_service_placeholders())
            try:
                for i,r in enumerate(records):
                    cpu.memory.map(IMAGE_BASE+0x3400+i*SIZE,SIZE,"r",encode(r))
                    cpu.memory.map(IMAGE_BASE+0x3600+i*VSIZE,VSIZE,"rw",b"!"*VSIZE)
                cpu.run(1000)
                self.assertEqual(struct.unpack("<4I",cpu.memory.read(IMAGE_BASE+0x3100,16)),(1,)*4)
                for i,r in enumerate(records):
                    raw=cpu.memory.read(IMAGE_BASE+0x3600+i*VSIZE,VSIZE)
                    frame=struct.unpack_from("<Q",raw)[0]
                    self.assertEqual(raw,voice_bytes(frame,[fixed(t) for t,_ in split(r)]))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
