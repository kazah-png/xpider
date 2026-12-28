"""Finite per-buffer loop plans in the synthetic PCM FIFO (inert samples)."""
from fractions import Fraction
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_audio import Clock, constant_pcm, frames_of
from tests.test_audio_box import average, nearest, pack
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image, IMAGE_BASE
from xpider_emu.audio import AudioDevice, audio_service_placeholders, audio_services
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

QUEUE, MONO, GET = "QueueLoopedBuffer", "QueueMonoLoopedBuffer", "GetVoiceLoopPlan"
SIZE = 128
PCM, DESC, OUT = 0x10000, 0x11000, 0x12000
HIGH = 0xfacebeef00000000
MAX = (1 << 64)-1


def descriptor(tag, plan, reserved=0):
    return struct.pack("<Q4I",tag,*plan,reserved)


def expected(current=None,pending=()):
    records=(current,*pending)
    data=struct.pack("<II",int(current is not None),len(pending))
    for item in records:
        data+=bytes(24) if item is None else struct.pack("<Q4I",item[0],item[1],*(item[2] or (0,0,0)))
    return data+bytes((5-len(records))*24)


class QueuedLoopTests(unittest.TestCase):
    def make(self):
        c=Clock();d=AudioDevice(c);v=d.create_voice();m=Memory()
        for address in (PCM,DESC,OUT):m.map(address,1024,"rw",b"!"*1024)
        return d,c,v,m,audio_services(d,m)

    def test_seeded_loop_fifo_against_frame_by_frame_ledger(self):
        d,c,v,m,api=self.make();rng=random.Random(82731)
        current=None;pending=[];position=0;consumed=0;completions=[];tick=0
        def step():
            nonlocal current,position,consumed
            if current is None:return
            tag,n,plan=current
            position+=1;consumed+=1
            if plan and position==plan[1]:
                start,end,count=plan;position=start
                current=(tag,n,(start,end,count-1) if count>1 else None)
            if position==n:
                completions.append((len(completions)+1,tag,tick,consumed))
                current=pending.pop(0) if pending else None;position=0
        for _ in range(2048):
            for i in range(rng.randrange(9)):
                tick+=1;step()
            c.set_frames(tick)
            self.assertEqual(api["audio.dll",GET](v,OUT,HIGH|SIZE),1)
            self.assertEqual(m.read(OUT,SIZE),expected(current,pending))
            state=d.state(v)
            self.assertEqual(state.consumed_frames,consumed)
            if current:self.assertEqual((state.position,state.phase),(position,0))
            self.assertEqual(d.completions(v),tuple(completions[-256:]))
            n=rng.randrange(1,10);start=rng.randrange(n);end=rng.randrange(start+1,n+1)
            item=(rng.choice((0,7,MAX)),n,(start,end,rng.randrange(1,6)))
            op=rng.randrange(6)
            if op<3:
                # The guest descriptor is a value snapshot, not borrowed storage.
                m.write(DESC,descriptor(item[0],item[2]));m.write(PCM,bytes(4*n))
                ok=api["audio.dll",QUEUE](v,PCM,n,DESC)
                self.assertEqual(ok,int(len(pending)<4))
                if ok:
                    if current is None:current,position=item,0
                    else:pending.append(item)
                m.write(DESC,bytes(24))
            elif op==3:
                self.assertEqual(d.flush_queue(v),len(pending));pending=[]
            elif op==4:
                self.assertTrue(d.stop_voice(v));current,pending,position=None,[],0
            else:
                d.submit(v,bytes(4*n),n,tag=item[0])
                current,pending,position=(item[0],n,None),[],0

    def test_lookahead_and_completion_across_promoted_loop_boundaries(self):
        # Numeric test vectors only: a one-frame starter, then two finite
        # regions of differing lengths, followed by a one-shot endpoint.
        original=[([(1,-1)],None), ([(100,-200)],(0,1,2)),
                  ([(500,600),(-9,8),(1000,-1000)],(1,2,3)),
                  ([(17,23)],None)]
        sequence=[];boundaries=[]
        for tag,(samples,plan) in enumerate(original):
            if plan:
                start,end,count=plan
                sequence+=samples[:end]+samples[start:end]*count+samples[end:]
            else:sequence+=samples
            boundaries.append((tag,len(sequence)))
        def value(index):return sequence[min(index,len(sequence)-1)]
        for rate in (8000,44100,48000,95999,96000):
            for mode in (0,1,2):
                d,c,v,_,_=self.make();d.set_sample_rate(v,rate);d.set_resampling_mode(v,mode)
                for tag,(samples,plan) in enumerate(original):
                    self.assertTrue(d.queue(v,pack(samples),len(samples),tag=tag,loop_region=plan))
                total=(len(sequence)*48000+rate-1)//rate
                c.set_frames(total+2);d.sync()
                result=[]
                for frame in range(total):
                    pos=Fraction(frame*rate,48000);index=int(pos);frac=pos-index
                    if mode==2 and rate>48000:
                        result.append(average(value,pos,Fraction(rate,48000)))
                    elif mode==0:result.append(value(index))
                    else:
                        result.append(tuple(nearest(a*(1-frac)+b*frac)
                                            for a,b in zip(value(index),value(index+1))))
                self.assertEqual(frames_of(d),result+[(0,0)]*2,(rate,mode))
                self.assertEqual(d.completions(v),tuple((i+1,tag,(end*48000+rate-1)//rate,end)
                                                        for i,(tag,end) in enumerate(boundaries)))
                self.assertEqual(d.voice_loop_plan(v),(None,()))

    def test_bulk_promotion_skips_multiple_long_loops_and_rate_ramp(self):
        snapshots=[]
        for bulk in (True,False):
            d,c,v,_,_=self.make()
            d.set_sample_rate(v,96000);d.set_sample_rate_ramp(v,48000,200000)
            d.set_start_delay(v,7);d.set_paused(v,True)
            d.queue(v,bytes(4),1,tag=1)
            d.queue(v,bytes(24),6,tag=2,loop_region=(2,4,100000))
            d.queue(v,bytes(12),3,tag=3,loop_region=(0,1,130000))
            d.queue(v,bytes(8),2,tag=4)
            c.set_frames(5);d.set_paused(v,False)
            for target in (100005,180000,260001,400000):
                if not bulk:
                    for tick in range(d.rendered+4096,target,4096):
                        c.set_frames(tick);d.sync()
                c.set_frames(target);d.sync()
                snapshots.append((bulk,target,d.state(v),d.voice_loop_plan(v),d.completions(v),d.capture_pcm()))
            self.assertEqual([e[1] for e in d.completions(v)],[1,2,3,4])
            self.assertEqual([e[3] for e in d.completions(v)],[1,200007,330010,330012])
        self.assertEqual([s[1:] for s in snapshots[:4]],[s[1:] for s in snapshots[4:]])

    def test_loop_controls_after_promotion_and_independent_metadata(self):
        d,c,v,m,api=self.make()
        self.assertTrue(d.submit(v,bytes(4),1,tag=7))
        self.assertTrue(d.queue(v,bytes(24),6,tag=7,loop_region=(1,3,2)))
        self.assertTrue(d.queue(v,bytes(12),3,tag=0,loop_region=(0,2,4)))
        self.assertEqual(d.queue_state(v),((7,1),((7,6),(0,3)),None))
        self.assertEqual([e.tag for e in d.voice_source_formats(v).pending],[7,0])
        c.set_frames(1);self.assertEqual(d.voice_loop_plan(v),((7,6,(1,3,2)),((0,3,(0,2,4)),)))
        self.assertTrue(d.set_loop_region(v,2,5));self.assertTrue(d.set_loop_count(v,1))
        self.assertEqual(d.voice_loop_plan(v),((7,6,(2,5,1)),((0,3,(0,2,4)),)))
        self.assertTrue(d.set_loop_count(v,0))
        c.set_frames(7);self.assertEqual(d.voice_loop_plan(v),((0,3,(0,2,4)),()))
        self.assertTrue(d.stop_voice(v));self.assertEqual(d.voice_loop_plan(v),(None,()))
        self.assertTrue(d.queue(v,bytes(8),2,tag=MAX,loop_region=(0,1,2)))
        self.assertEqual(d.voice_loop_plan(v),((MAX,2,(0,1,2)),()))
        self.assertTrue(d.release_voice(v));self.assertEqual(d.create_voice(),v)
        self.assertEqual(d.voice_loop_plan(v),(None,()))
        self.assertTrue(d.submit(v,bytes(4),1,loop=True))
        self.assertFalse(d.queue(v,bytes(4),1,loop_region=(0,1,1)))

    def test_checked_descriptors_and_exact_query_spans_before_sync(self):
        d,c,v,m,api=self.make();q=api["audio.dll",QUEUE];get=api["audio.dll",GET]
        d.submit(v,bytes(12),3,tag=7);c.set_frames(3)
        m.map(0x20000,23,"r",bytes(23));m.map(0x21000,12,"r",bytes(12))
        m.map(0x2100c,12,"r",bytes(12))
        m.map(0x22000,SIZE-1,"rw",b"!"*(SIZE-1))
        m.map(0x23000,SIZE,"r",b"!"*SIZE)
        m.map(0x24000,SIZE//2,"rw");m.map(0x24000+SIZE//2,SIZE//2,"rw")
        for plan,reserved in (((0,0,1),0),((1,2,1),0),((0,1,0),0),((0,1,0xffffffff),0),((0,1,1),1)):
            m.write(DESC,descriptor(1,plan,reserved));self.assertEqual(q(v,PCM,1,DESC),0)
            self.assertEqual(d.rendered,0)
        m.write(DESC,descriptor(0,(0,1,1)))
        for args in ((v,0,1,DESC),(v,PCM,1,0),(v,PCM,1,0x20000),(v,PCM,1,0x21000),
                     (v,0x20000,8,DESC),(99,PCM,1,DESC),(v,PCM,0,DESC)):
            self.assertEqual(q(*args),0);self.assertEqual(d.rendered,0)
        for args in ((v,OUT,SIZE-1),(v,0x22000,SIZE),(v,0x23000,SIZE),(v,0x24000,SIZE),
                     (99,OUT,SIZE),(True,OUT,SIZE),(v,True,SIZE),(v,OUT,True)):
            self.assertEqual(get(*args),0);self.assertEqual(d.rendered,0)
        self.assertEqual(m.read(OUT,SIZE),b"!"*SIZE)
        # Descriptor may alias PCM, and must be captured before rendering.
        m.write(PCM,descriptor(MAX,(0,1,2)))
        self.assertEqual(q(v,PCM,1,PCM),1)
        self.assertEqual(d.rendered,3)
        m.write(PCM,bytes(24))
        self.assertEqual(get(v,OUT,HIGH|SIZE),1)
        self.assertEqual(m.read(OUT,SIZE),expected((MAX,1,(0,1,2))))
        m.map((1<<64)-24,24,"r",descriptor(9,(0,1,3)))
        self.assertEqual(api["audio.dll",MONO](v,PCM,1,(1<<64)-24),1)
        self.assertEqual(d.voice_loop_plan(v),((MAX,1,(0,1,2)),((9,1,(0,1,3)),)))
        for bad in ((0,1,True),[0,1,1],(0,1,0xffffffff),(True,1,1)):
            self.assertFalse(d.queue(v,bytes(4),1,loop_region=bad))


def guest():
    names=("CreateVoice","SetVoicePaused",QUEUE,MONO,QUEUE,GET,GET)
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(i):rel("ff 15",0x2200+8*i)
    def save(i):rel("89 05",0x3180+4*i)
    def voice():emit("89 f1")
    call(0);emit("89 c6")
    voice();emit("ba 01 00 00 00");call(1);save(0)
    for i,(size,desc) in enumerate(((3,0x3120),(2,0x3138),(1,0x3150)),2):
        voice();rel("48 8d 15",0x3100);emit("41 b8");code.extend(struct.pack("<I",size))
        rel("4c 8d 0d",desc);call(i);save(i-1)
    for i,address in ((5,0x3000),(6,0x3080)):
        voice();rel("48 8d 15",address);emit("41 b8 80 00 00 00");call(i);save(i-1)
    emit("48 83 c4 28 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2100,0,0,0x2300,0x2200)
    struct.pack_into("<IIIII",data,0x454,0,0,0,0,0)
    data[0x700:0x70a]=b"audio.dll\0"
    for i,name in enumerate(names):
        rva=0x2340+0x30*i
        struct.pack_into("<Q",data,0x500+i*8,rva)
        struct.pack_into("<Q",data,0x600+i*8,rva)
        raw=b"\0\0"+name.encode()+b"\0";at=0x400+rva-0x2000
        data[at:at+len(raw)]=raw
    return parse_pe(data)


class QueuedLoopGuestTests(unittest.TestCase):
    def test_authored_guest_repeated_loop_imports_and_independent_plans(self):
        image=guest()
        with self.assertRaises(PEExecutionError):create_pe_cpu(image,return_from_entry=True)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,audio=True,
                              services=audio_service_placeholders(),backend=backend)
            try:
                cpu.memory.write(IMAGE_BASE+0x3100,bytes(12))
                for addr,tag,plan in ((0x3120,MAX,(1,3,2)),(0x3138,0,(0,1,3)),(0x3150,MAX,(0,1,4))):
                    cpu.memory.write(IMAGE_BASE+addr,descriptor(tag,plan))
                cpu.run(10000)
                self.assertEqual(struct.unpack("<6I",cpu.memory.read(IMAGE_BASE+0x3180,24)),(1,)*6)
                want=expected((MAX,3,(1,3,2)),((0,2,(0,1,3)),(MAX,1,(0,1,4))))
                for addr in (0x3000,0x3080):
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+addr,SIZE),want)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
