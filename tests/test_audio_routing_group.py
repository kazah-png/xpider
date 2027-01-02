"""Coordinated synthetic voice routing and common-boundary observations."""
from fractions import Fraction
import random
import struct
import unittest
from unittest.mock import patch

from tests.test_audio import Clock, frames_of, constant_pcm
from tests.test_audio_mix_buses import clamp, rounded, scaled
from tests.test_audio_aux_sends import transformed
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.audio import AudioDevice, audio_service_placeholders, audio_services
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

SET, GET = "SetVoiceRoutingGroup", "GetVoiceRoutingGroupState"
U, MAX, HIGH = 65536, (1<<64)-1, 0xfacebeef00000000
SRC, OUT, SIZE = 0x10000, 0x11000, 464


def encode(records):
    return b"".join(struct.pack("<11I",*record) for record in records)


def plan(handle,primary,targets=(0,)*4,durations=(0,)*4,reserved=0):
    return (handle,primary,reserved,*targets,*durations)


def slot(raw,handle):
    return struct.unpack_from("<14I",raw,16+(handle-1)*56)


def value_at(ramp,frame):
    start,target,duration,begin=ramp
    elapsed=min(duration,frame-begin)
    return (target if not duration else
            rounded(Fraction(start*(duration-elapsed)+target*elapsed,duration)))


class RoutingGroupTests(unittest.TestCase):
    def make(self):
        c=Clock();d=AudioDevice(c);m=Memory()
        m.map(SRC,512,"rw",b"!"*512);m.map(OUT,512,"rw",b"!"*512)
        api=audio_services(d,m)
        self.assertEqual(set(api),set(audio_service_placeholders()))
        return d,c,m,api["audio.dll",SET],api["audio.dll",GET]

    def test_seeded_eight_voice_routing_ledger_and_samples(self):
        d,c,m,set_group,get=self.make();rng=random.Random(65279)
        handles=[d.create_voice() for _ in range(8)]
        samples=[(i*101-410,700-i*117) for i in handles]
        primaries=[0]*8;ramps=[[(0,0,0,0)]*4 for _ in handles]
        matrices=[(U,0,0,U),(0,-U,U,0),(U,32768,-U,U),(-U,0,0,-U)]
        volumes=[U,32768,24577,65535]
        for j,h in enumerate(handles):
            d.submit(h,constant_pcm(1,*samples[j]),1,loop=True)
        for k in range(4):
            d.set_mix_bus_matrix(k,matrices[k]);d.set_mix_bus_volume(k,volumes[k])
        expected=[]
        for frame in range(768):
            c.set_frames(frame)
            selected=rng.sample(handles,rng.randrange(1,9))
            records=[]
            for h in selected:
                j=h-1;old=primaries[j]
                current=[U if bus==old else value_at(r,frame) for bus,r in enumerate(ramps[j])]
                new=rng.randrange(4)
                targets=tuple(0 if k==new else rng.randrange(U+1) for k in range(4))
                durations=tuple(0 if k==new else rng.randrange(97) for k in range(4))
                records.append(plan(h,new,targets,durations))
                primaries[j]=new
                ramps[j]=[(0,0,0,frame) if k==new else (x,t,n,frame) if n and x!=t
                          else (t,t,0,frame) for k,(x,t,n) in enumerate(zip(current,targets,durations))]
            m.write(SRC+1,encode(records))
            with patch.object(d,"sync",wraps=d.sync) as sync:
                self.assertEqual(set_group(SRC+1,HIGH|len(records)),1)
                self.assertEqual(sync.call_count,1)
                self.assertEqual(get(OUT+1,HIGH|SIZE),1)
                self.assertEqual(sync.call_count,2)
            raw=m.read(OUT+1,SIZE)
            self.assertEqual(struct.unpack_from("<QII",raw),(frame,255,0))
            self.assertEqual(m.read(OUT,1),b"!");self.assertEqual(m.read(OUT+SIZE+1,1),b"!")
            sums=[[0,0] for _ in range(4)]
            for j,h in enumerate(handles):
                actual=tuple(value_at(r,frame) for r in ramps[j])
                final=tuple(r[1] for r in ramps[j])
                remaining=tuple(max(0,r[2]+r[3]-frame) for r in ramps[j])
                self.assertEqual(slot(raw,h),(primaries[j],0,*actual,*final,*remaining))
                legacy=d.voice_aux_send_automation_state(h)
                self.assertEqual(slot(raw,h),(legacy.primary,0,*legacy.current,*legacy.target,*legacy.remaining))
                for k in range(4):
                    gain=U if k==primaries[j] else actual[k]
                    for ch,x in enumerate(samples[j]):sums[k][ch]+=scaled(x,gain)
            cooked=[transformed(pair,mat,vol) for pair,mat,vol in zip(sums,matrices,volumes)]
            expected.append(tuple(clamp(sum(x[ch] for x in cooked)) for ch in range(2)))
        c.set_frames(768);d.sync()
        self.assertEqual(frames_of(d),expected)
        self.assertEqual([d.state(h).consumed_frames for h in handles],[768]*8)

    def test_group_promotion_pause_delay_and_cursor_independence(self):
        d,c,m,set_group,get=self.make()
        a,b,other=[d.create_voice() for _ in range(3)]
        d.set_sample_rate(a,24000);d.submit(a,constant_pcm(2,100,-101),2,tag=10)
        d.queue(a,constant_pcm(1,201,-202),1,tag=20)
        d.submit(b,constant_pcm(2,-300,301),2,tag=30);d.set_paused(b,True)
        d.set_voice_aux_send_ramps(a,(0,U,32768,0),(0,8,4,0))
        c.set_frames(2)
        before_a=d.state(a);before_b=d.state(b);before_other=d.voice_aux_send_automation_state(other)
        source=d.voice_source_formats(a)
        records=(plan(a,1,(0,0,U,0),(4,0,4,0)),plan(b,2,(0,0,0,U),(2,0,0,4)))
        m.write(SRC,encode(records));self.assertEqual(set_group(SRC,2),1)
        self.assertEqual(get(OUT,SIZE),1)
        raw=m.read(OUT,SIZE)
        self.assertEqual(slot(raw,a),(1,0,U,0,16384,0,0,0,U,0,4,0,4,0))
        self.assertEqual(slot(raw,b),(2,0,U,0,0,0,0,0,0,U,2,0,0,4))
        self.assertEqual(d.state(a),before_a);self.assertEqual(d.state(b),before_b)
        self.assertEqual(d.voice_source_formats(a),source)
        self.assertEqual(d.voice_aux_send_automation_state(other),before_other)
        c.set_frames(8);d.sync()
        self.assertEqual([x[1] for x in d.completions(a)],[10,20])
        self.assertEqual(d.completions(b),())
        self.assertEqual(d.voice_aux_send_automation_state(b).remaining,(0,)*4)

    def test_empty_sparse_reused_and_overflow_state(self):
        d,c,m,set_group,get=self.make()
        self.assertEqual(get(OUT,SIZE),1);self.assertEqual(m.read(OUT,SIZE),bytes(SIZE))
        hs=[d.create_voice() for _ in range(8)]
        for h in (2,4,7):self.assertTrue(d.release_voice(h))
        c.set_frames(5)
        records=(plan(8,3,(0,U,0,0),(480000,480000,0,0)),plan(1,1))
        m.write(SRC,encode(records));self.assertEqual(set_group(SRC,2),1)
        c.set_frames(6);self.assertEqual(get(OUT,SIZE),1)
        raw=m.read(OUT,SIZE);self.assertEqual(struct.unpack_from("<QII",raw),(6,0xff^(2|8|64),0))
        self.assertEqual(slot(raw,8),(3,0,U,0,0,0,0,U,0,0,479999,479999,0,0))
        for h in (2,4,7):self.assertEqual(slot(raw,h),(0,)*14)
        self.assertEqual(d.create_voice(),2)
        self.assertEqual(get(OUT,SIZE),1)
        raw=m.read(OUT,SIZE);self.assertEqual(slot(raw,2),(0,)*14)
        self.assertTrue(struct.unpack_from("<QII",raw)[1]&2)
        top=2**64-SIZE;m.map(top,SIZE,"rw",b"!"*SIZE)
        self.assertEqual(get(top,SIZE),1);self.assertEqual(m.read(top,SIZE),raw)
        d.rendered=MAX+1;self.assertEqual(get(top,SIZE),0)
        self.assertEqual(m.read(top,SIZE),raw)

    def test_invalid_last_record_before_sync_and_complete_spans(self):
        d,c,m,set_group,get=self.make()
        a,b=d.create_voice(),d.create_voice();d.submit(a,constant_pcm(1,17),1,loop=True)
        c.set_frames(7)
        first=plan(a,1,(0,0,U,0),(4,0,4,0));valid=plan(b,2)
        raw=encode((first,valid))
        m.map(0x20000,44,"r",raw[:44]);m.map(0x2002c,44,"r",raw[44:])
        m.map(0x21000,88,"w",raw)
        m.map(0x22000,SIZE,"r",b"!"*SIZE)
        m.map(0x23000,200,"rw",b"!"*200);m.map(0x230c8,SIZE-200,"rw",b"!"*(SIZE-200))
        with patch.object(d,"sync",wraps=d.sync) as sync:
            for bad in (plan(a,0),plan(999,0),plan(b,4),plan(b,2,reserved=1),
                        plan(b,2,(0,0,1,0)),plan(b,2,(0,U+1,0,0)),
                        plan(b,2,durations=(0,0,1,0)),plan(b,2,durations=(480001,0,0,0))):
                m.write(SRC,encode((first,bad)));self.assertEqual(set_group(SRC,2),0)
            m.write(SRC,raw)
            for ptr in (0,-1,True,MAX-7,0x20000,0x21000,SRC+425,[]):
                self.assertEqual(set_group(ptr,2),0)
            for count in (0,9,True,-1,1<<64):self.assertEqual(set_group(SRC,count),0)
            for ptr in (0,-1,True,MAX-7,0x22000,0x23000,OUT+49,[]):
                self.assertEqual(get(ptr,SIZE),0)
            for size in (0,SIZE-1,SIZE+1,True,-1,1<<64):self.assertEqual(get(OUT,size),0)
            for records in ([],[plan(a,True)],[(a,0,0)],[(a,0,False,*([0]*8))]):
                self.assertFalse(d.set_voice_routing_group(records))
            self.assertEqual(sync.call_count,0);self.assertEqual(d.rendered,0)
            self.assertEqual(d.voices[a].mix_bus,0)
            self.assertEqual(m.read(OUT,512),b"!"*512)
        self.assertTrue(d.release_voice(b))
        with patch.object(d,"sync",wraps=d.sync) as sync:
            self.assertEqual(set_group(SRC,2),0);self.assertEqual(sync.call_count,0)
        self.assertEqual(d.create_voice(),b);self.assertEqual(set_group(SRC,2),1)

    def test_repeated_named_guest_imports_four_engines(self):
        names=("CreateVoice",SET,GET)
        code=bytearray.fromhex("48 83 ec 28")
        def rel(op,target):
            code.extend(bytes.fromhex(op));code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        rel("ff 15",0x2200);rel("ff 15",0x2240)
        for i in range(2):
            rel("48 8d 0d",0x3400+i*88);code.extend(bytes.fromhex("ba 02 00 00 00"))
            rel("ff 15",0x2208+i*0x40);rel("89 05",0x3100+i*8)
            rel("48 8d 0d",0x3600+i*SIZE);code.extend(bytes.fromhex("ba d0 01 00 00"))
            rel("ff 15",0x2210+i*0x40);rel("89 05",0x3104+i*8)
        code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
        image,_=fixture("audio.dll",names,bytes(code))
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,audio=True,
                              backend=backend,services=audio_service_placeholders())
            try:
                for i in range(2):
                    cpu.memory.map(IMAGE_BASE+0x3400+i*88,88,"r",
                                   encode((plan(1,i),plan(2,1-i))))
                    cpu.memory.map(IMAGE_BASE+0x3600+i*SIZE,SIZE,"rw",b"!"*SIZE)
                cpu.run(1000)
                self.assertEqual(struct.unpack("<4I",cpu.memory.read(IMAGE_BASE+0x3100,16)),(1,)*4)
                frames=[]
                for i in range(2):
                    raw=cpu.memory.read(IMAGE_BASE+0x3600+i*SIZE,SIZE)
                    frame,live,reserved=struct.unpack_from("<QII",raw)
                    frames.append(frame);self.assertEqual((live,reserved),(3,0))
                    self.assertEqual(slot(raw,1),(i,0,*([0]*12)))
                    self.assertEqual(slot(raw,2),(1-i,0,*([0]*12)))
                    self.assertEqual(raw[128:],bytes(SIZE-128))
                self.assertEqual(frames,sorted(frames))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
