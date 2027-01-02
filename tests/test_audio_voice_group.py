"""Coordinated synthetic playback gates and one-boundary voice observations."""
import random
import struct
import unittest
from unittest.mock import patch

from tests.test_audio import Clock, frames_of, constant_pcm
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.audio import AudioDevice, audio_service_placeholders, audio_services
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

SET,GET="SetVoicePlaybackGates","GetVoiceGroupState"
SRC,OUT=0x10000,0x11000
SIZE,MAX,HIGH=400,(1<<64)-1,0xfacebeef00000000


def encode(records):
    return b"".join(struct.pack("<4I",*record) for record in records)


def state_at(raw,handle):
    return struct.unpack_from("<8I2Q",raw,16+(handle-1)*48)


class VoiceGroupTests(unittest.TestCase):
    def make(self):
        c=Clock();d=AudioDevice(c);m=Memory()
        m.map(SRC,256,"rw",b"!"*256);m.map(OUT,512,"rw",b"!"*512)
        api=audio_services(d,m)
        return d,c,m,api["audio.dll",SET],api["audio.dll",GET]

    def test_seeded_eight_voice_gates_against_independent_frame_ledger(self):
        d,c,m,set_profile,get=self.make();rng=random.Random(65200)
        handles=[d.create_voice() for _ in range(8)]
        samples=[(i*101-410,700-i*117) for i in handles]
        for h,(l,r) in zip(handles,samples):
            d.submit(h,constant_pcm(1,l,r),1,loop=True)
        paused=[False]*8;delays=[0]*8;consumed=[0]*8
        frame=0;wish=[]
        for _ in range(1024):
            new=frame+rng.randrange(9)
            for _ in range(frame,new):
                active=[i for i in range(8) if not paused[i] and delays[i]==0]
                wish.append(tuple(sum(samples[i][ch] for i in active) for ch in range(2)))
                for i in active:consumed[i]+=1
                delays=[max(0,x-1) for x in delays]
            frame=new;c.set_frames(frame)
            selected=rng.sample(handles,rng.randrange(1,9))
            records=[]
            for h in selected:
                p=rng.randrange(2);delay=rng.randrange(16)
                records.append((h,p,delay,0));paused[h-1]=bool(p);delays[h-1]=delay
            m.write(SRC+1,encode(records))
            with patch.object(d,"sync",wraps=d.sync) as sync:
                self.assertEqual(set_profile(SRC+1,HIGH|len(records)),1)
                self.assertEqual(sync.call_count,1)
                self.assertEqual(get(OUT+1,HIGH|SIZE),1)
                self.assertEqual(sync.call_count,2)
            raw=m.read(OUT+1,SIZE)
            self.assertEqual(struct.unpack_from("<QII",raw),(frame,255,0))
            self.assertEqual(m.read(OUT,1),b"!");self.assertEqual(m.read(OUT+SIZE+1,1),b"!")
            for h in handles:
                i=h-1;state=state_at(raw,h)
                self.assertEqual(state[0],5|(2 if paused[i] else 0)|(8 if delays[i] else 0))
                self.assertEqual(state[6],delays[i])
                self.assertEqual(state[-2:],(consumed[i],0))
                self.assertEqual(state,tuple(d.state(h)))
        self.assertEqual(frames_of(d),wish)

    def test_coincident_pause_delay_queue_and_fractional_cursor(self):
        d,c,m,set_profile,get=self.make()
        a,b,other=[d.create_voice() for _ in range(3)]
        d.set_sample_rate(a,24000);d.submit(a,constant_pcm(2,100,-101),2,tag=10)
        d.queue(a,constant_pcm(1,201,-202),1,tag=20)
        d.submit(b,constant_pcm(2,-300,301),2,tag=30)
        d.submit(other,constant_pcm(1,7,9),1,loop=True)
        c.set_frames(1)  # a is halfway through its first source frame
        m.write(SRC,encode(((a,1,2,0),(b,1,2,0))))
        self.assertEqual(set_profile(SRC,2),1)
        self.assertEqual(d.state(a).phase,24000)
        self.assertEqual(d.state(a).pending,1)
        c.set_frames(4)  # delay elapses while paused
        self.assertEqual(get(OUT,SIZE),1)
        for h in (a,b):
            self.assertEqual(state_at(m.read(OUT,SIZE),h)[6],0)
        self.assertEqual(d.state(a).phase,24000)
        before=d.voice_source_formats(a)
        m.write(SRC,encode(((b,0,1,0),(a,0,1,0))))
        self.assertEqual(set_profile(SRC,2),1)
        self.assertEqual(d.voice_source_formats(a),before)
        c.set_frames(12);self.assertEqual(get(OUT,SIZE),1)
        self.assertEqual(d.state(a).completed_buffers,2)
        self.assertEqual(d.state(b).completed_buffers,1)
        self.assertEqual([x[1] for x in d.completions(a)],[10,20])
        self.assertEqual([x[1] for x in d.completions(b)],[30])
        self.assertEqual(d.state(other).consumed_frames,12)
        # At frames 1..4 only the untouched third voice plays.
        self.assertEqual(frames_of(d)[1:5],[(7,9)]*4)

    def test_empty_sparse_reused_and_saturated_state(self):
        d,c,m,set_profile,get=self.make()
        self.assertEqual(get(OUT,SIZE),1)
        self.assertEqual(m.read(OUT,SIZE),bytes(SIZE))
        hs=[d.create_voice() for _ in range(8)]
        for h in (2,4,7):self.assertTrue(d.release_voice(h))
        c.set_frames(5)
        m.write(SRC,encode(((8,1,480000,0),(1,0,480000,0))))
        self.assertEqual(set_profile(SRC,2),1)
        d.voices[1].consumed_frames=MAX;d.voices[1].completed_buffers=MAX
        c.set_frames(6);self.assertEqual(get(OUT,SIZE),1)
        raw=m.read(OUT,SIZE)
        self.assertEqual(struct.unpack_from("<QII",raw),(6,0xff^(2|8|64),0))
        self.assertEqual(state_at(raw,1)[-2:],(MAX,MAX))
        self.assertEqual(state_at(raw,8)[6],479999)
        for h in (2,4,7):self.assertEqual(state_at(raw,h),(0,)*10)
        self.assertEqual(d.create_voice(),2)
        self.assertEqual(get(OUT,SIZE),1)
        raw=m.read(OUT,SIZE)
        self.assertEqual(state_at(raw,2),(0,0,0,0,0,48000,0,0,0,0))
        top=2**64-SIZE;m.map(top,SIZE,"rw",b"!"*SIZE)
        self.assertEqual(get(top,SIZE),1);self.assertEqual(m.read(top,SIZE),raw)
        d.rendered=MAX+1
        self.assertEqual(get(top,SIZE),0)
        self.assertEqual(m.read(top,SIZE),raw)

    def test_bad_final_record_entire_spans_and_no_partial_sync(self):
        d,c,m,set_profile,get=self.make()
        a,b=d.create_voice(),d.create_voice()
        d.submit(a,constant_pcm(1,17),1,loop=True)
        c.set_frames(7)
        raw=encode(((a,1,10,0),(b,0,20,0)));m.write(SRC,raw)
        m.map(0x20000,16,"rw",raw[:16]);m.map(0x20010,16,"rw",raw[16:])
        m.map(0x21000,32,"w",raw)
        m.map(0x22000,SIZE,"r",b"!"*SIZE)
        m.map(0x23000,200,"rw",b"!"*200);m.map(0x230c8,200,"rw",b"!"*200)
        with patch.object(d,"sync",wraps=d.sync) as sync:
            for bad in ((a,0,20,0),(999,0,20,0),(b,2,20,0),(b,0,480001,0),(b,0,20,1)):
                m.write(SRC,encode(((a,1,10,0),bad)))
                self.assertEqual(set_profile(SRC,2),0)
            m.write(SRC,raw)
            for ptr in (0,-1,True,MAX-7,0x20000,0x21000,SRC+225,[]):
                self.assertEqual(set_profile(ptr,2),0)
            for count in (0,9,True,-1,1<<64):self.assertEqual(set_profile(SRC,count),0)
            for ptr in (0,-1,True,MAX-7,0x22000,0x23000,OUT+113,[]):
                self.assertEqual(get(ptr,SIZE),0)
            for size in (0,SIZE-1,SIZE+1,True,-1,1<<64):self.assertEqual(get(OUT,size),0)
            for records in ([],[(a,True,0,0)],[(a,0,0,True)],[("a",0,0,0)]):
                self.assertFalse(d.set_voice_playback_gates(records))
            self.assertEqual(sync.call_count,0)
            self.assertEqual(d.rendered,0)
            self.assertFalse(d.voices[a].paused)
            self.assertEqual(d.voices[b].start_delay,0)
            self.assertEqual(m.read(OUT,512),b"!"*512)
            self.assertTrue(d.release_voice(b))
            # release_voice synchronizes by design; check the now-stale batch
            # does not modify the other already-reached voice.
        with patch.object(d,"sync",wraps=d.sync) as sync:
            self.assertEqual(set_profile(SRC,2),0)
            self.assertEqual(sync.call_count,0)
            self.assertFalse(d.voices[a].paused)
        self.assertEqual(d.create_voice(),b)
        self.assertEqual(set_profile(SRC,2),1)

    def test_repeated_named_guest_imports_four_engines(self):
        names=("CreateVoice",SET,GET)
        code=bytearray.fromhex("48 83 ec 28")
        def emit(s):code.extend(bytes.fromhex(s))
        def rel(op,target):
            emit(op);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        rel("ff 15",0x2200);rel("ff 15",0x2240)
        for i in range(2):
            rel("48 8d 0d",0x3400+i*32);emit("ba 02 00 00 00")
            rel("ff 15",0x2208+i*0x40);rel("89 05",0x3100+i*8)
            rel("48 8d 0d",0x3600+i*SIZE);emit("ba 90 01 00 00")
            rel("ff 15",0x2210+i*0x40);rel("89 05",0x3104+i*8)
        emit("48 83 c4 28 31 c0 c3")
        image,_=fixture("audio.dll",names,bytes(code))
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,audio=True,
                              backend=backend,services=audio_service_placeholders())
            try:
                for i in range(2):
                    cpu.memory.map(IMAGE_BASE+0x3400+i*32,32,"r",encode(((1,i,0,0),(2,1-i,0,0))))
                    cpu.memory.map(IMAGE_BASE+0x3600+i*SIZE,SIZE,"rw",b"!"*SIZE)
                cpu.run(1000)
                self.assertEqual(struct.unpack("<4I",cpu.memory.read(IMAGE_BASE+0x3100,16)),(1,)*4)
                frames=[]
                for i in range(2):
                    raw=cpu.memory.read(IMAGE_BASE+0x3600+i*SIZE,SIZE)
                    frame,live,reserved=struct.unpack_from("<QII",raw)
                    frames.append(frame);self.assertEqual((live,reserved),(3,0))
                    self.assertEqual(state_at(raw,1),(2*i,0,0,0,0,48000,0,0,0,0))
                    self.assertEqual(state_at(raw,2),(2*(1-i),0,0,0,0,48000,0,0,0,0))
                    self.assertEqual(raw[112:],bytes(SIZE-112))
                self.assertEqual(frames,sorted(frames))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
