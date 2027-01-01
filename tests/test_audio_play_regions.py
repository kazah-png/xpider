"""Checked source-region admission with inert numeric PCM fixtures."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_audio import Clock, frames_of
from tests.test_audio_loop_formats import fixture, prepare, direct, SRC, TABLE, DESC, OUT, MAX
from tests.test_audio_source_formats import FORMATS, expected as source_expected
from tests.test_audio_queued_loops import expected as loop_expected
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image, IMAGE_BASE
from xpider_emu.audio import AudioDevice, audio_service_placeholders, audio_services
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

SUBMIT, QUEUE = "SubmitPCMRegion", "QueuePCMRegion"
SIZE = 48


def descriptor(tag, fmt, region, loop=None):
    return struct.pack("<Q10I",tag,*fmt,*region,*(loop or (0,0,0)),0)


def admission(device, voice, fmt, frames, data, region, *, queue=False, plan=None, tag=0, loop=False):
    channels,width,encoding,layout=fmt
    kwargs=dict(play_region=region,loop_region=plan,tag=tag)
    if not queue:kwargs["loop"]=loop
    if layout==2:
        return (device.queue_planar if queue else device.submit_planar)(voice,data,frames,sample_bytes=width,
            float32=encoding==3 and width==4,float64=encoding==3 and width==8,**kwargs)
    return (device.queue if queue else device.submit)(
        voice,data,frames,channels=channels,sample_bytes=width,
        float32=encoding==3 and width==4,float64=encoding==3 and width==8,**kwargs)


def expanded(first,last,plan):
    local=list(range(first,last))
    if plan is None:return local
    start,end,repeats=plan
    return local[:end]+local[start:end]*repeats+local[end:]


class AudioPlayRegionTests(unittest.TestCase):
    def make(self):
        c=Clock();d=AudioDevice(c);v=d.create_voice();m=Memory()
        for address,size in ((SRC,1024),(TABLE,128),(DESC,SIZE),(OUT,512)):
            m.map(address,size,"rw")
        return d,c,v,m,audio_services(d,m)

    def test_all_layouts_admission_fifo_and_query_lengths(self):
        for suffix,fmt in FORMATS:
            d,c,v,m,api=self.make()
            address=prepare(m,fmt,7)
            for name in (SUBMIT,QUEUE):
                self.assertIn(("audio.dll",name),audio_service_placeholders())
            self.assertTrue(d.submit(v,bytes(4),1,loop=True,tag=9))
            m.write(DESC,descriptor(MAX,fmt,(1,6),(1,4,2)))
            self.assertEqual(api["audio.dll",SUBMIT](v,address,7,DESC),1)
            m.write(DESC,descriptor(0,fmt,(3,6)))
            self.assertEqual(api["audio.dll",QUEUE](v,address,7,DESC),1)
            self.assertEqual(api["audio.dll","GetVoiceLoopPlan"](v,OUT,128),1)
            self.assertEqual(m.read(OUT,128),loop_expected((MAX,5,(1,4,2)),((0,3,None),)))
            self.assertEqual(api["audio.dll","GetVoiceSourceFormats"](v,OUT,168),1)
            self.assertEqual(m.read(OUT,168),source_expected((MAX,5,fmt),((0,3,fmt),)))
            self.assertEqual(d.state(v).buffer_frames,5)
            # Snapshots are independent of later descriptor, table and PCM edits.
            m.write(DESC,bytes(SIZE));m.write(SRC,bytes(1024));m.write(TABLE,bytes(128))
            e,k,w,_,_=self.make()
            paths=expanded(1,6,(1,4,2))+expanded(3,6,None)
            self.assertTrue(direct(e,w,fmt,len(paths),fixture(fmt,paths)))
            c.set_frames(len(paths));k.set_frames(len(paths));d.sync();e.sync()
            self.assertEqual(frames_of(d),frames_of(e),suffix)
            self.assertEqual(d.completions(v),((1,MAX,11,11),(2,0,14,14)))

    def test_expanded_numeric_playback_reference_rates_and_resamplers(self):
        for _,fmt in FORMATS:
            for rate in (8000,44100,48000,96000):
                for mode in (0,1,2):
                    d,c,v,_,_=self.make();e,k,w,_,_=self.make()
                    for obj,voice in ((d,v),(e,w)):
                        obj.set_sample_rate(voice,rate);obj.set_resampling_mode(voice,mode)
                    a=(1,3,2);b=None
                    self.assertTrue(admission(d,v,fmt,7,fixture(fmt,range(7)),(2,6),plan=a,tag=1))
                    self.assertTrue(admission(d,v,fmt,8,fixture(fmt,range(8)),(4,5),queue=True,plan=b,tag=2))
                    ax=expanded(2,6,a);bx=expanded(4,5,b)
                    self.assertTrue(direct(e,w,fmt,len(ax+bx),fixture(fmt,ax+bx)))
                    duration=(len(ax+bx)*48000+rate-1)//rate
                    c.set_frames(duration+2);k.set_frames(duration+2);d.sync();e.sync()
                    self.assertEqual(frames_of(d),frames_of(e),(fmt,rate,mode))
                    self.assertEqual(d.completions(v),((1,1,(len(ax)*48000+rate-1)//rate,len(ax)),
                                                         (2,2,duration,len(ax+bx))))

    def test_seeded_mixed_trimmed_buffer_equivalence(self):
        d,c,v,_,_=self.make();e,k,w,_,_=self.make();rng=random.Random(0x51EC7)
        tick=0
        for seq in range(2048):
            action=rng.randrange(9)
            if action<4:
                _,fmt=rng.choice(FORMATS);n=rng.randrange(1,12)
                lo=rng.randrange(n);hi=rng.randrange(lo+1,n+1)
                length=hi-lo;start=rng.randrange(length);end=rng.randrange(start+1,length+1)
                plan=(start,end,rng.randrange(1,5)) if rng.randrange(2) else None
                queue=action>0;tag=seq
                self.assertEqual(admission(d,v,fmt,n,fixture(fmt,range(n)),(lo,hi),queue=queue,plan=plan,tag=tag),
                                 direct(e,w,fmt,length,fixture(fmt,range(lo,hi)),queue=queue,plan=plan,tag=tag))
            elif action==4:
                phase=rng.randrange(48000);position=rng.randrange(10)
                self.assertEqual(d.seek_voice(v,position,phase),e.seek_voice(w,position,phase))
            elif action==5:
                pause=bool(rng.randrange(2))
                self.assertEqual(d.set_paused(v,pause),e.set_paused(w,pause))
            elif action==6:
                self.assertEqual(d.flush_queue(v),e.flush_queue(w))
            elif action==7:
                self.assertEqual(d.stop_voice(v),e.stop_voice(w))
            else:
                rate=rng.choice((8000,44100,48000,96000));mode=rng.randrange(3)
                for obj,voice in ((d,v),(e,w)):
                    obj.set_sample_rate(voice,rate);obj.set_resampling_mode(voice,mode)
            tick+=rng.randrange(7);c.set_frames(tick);k.set_frames(tick)
            self.assertEqual(d.state(v),e.state(w))
            self.assertEqual(d.voice_loop_plan(v),e.voice_loop_plan(w))
            self.assertEqual(d.voice_source_formats(v),e.voice_source_formats(w))
            self.assertEqual(d.completions(v),e.completions(w))
            self.assertEqual(d.capture_pcm(),e.capture_pcm())

    def test_invalid_descriptors_and_complete_source_spans_before_sync(self):
        d,c,v,m,api=self.make()
        self.assertTrue(d.submit(v,bytes(16),4,tag=7))
        self.assertTrue(d.queue(v,bytes(8),2,tag=8))
        good=descriptor(1,(2,2,2,1),(1,3),(0,2,1))
        m.map(0x20000,47,"rw",good[:-1]);m.map(0x2002f,1,"rw",good[-1:])
        m.map(0x21000,15,"rw");m.map(0x2100f,1,"rw")
        m.map(0x22000,16,"x")
        c.set_frames(2)
        for name in (SUBMIT,QUEUE):
            call=api["audio.dll",name]
            for field,value in ((1,0),(1,3),(2,8),(3,0),(4,2),(4,3),
                                (5,4),(6,5),(6,1),(7,2),(8,3),(9,0xffffffff),(10,1)):
                values=list(struct.unpack("<Q10I",good));values[field]=value
                m.write(DESC,struct.pack("<Q10I",*values))
                self.assertEqual(call(v,SRC,4,DESC),0,(name,field,value))
            m.write(DESC,descriptor(1,(2,2,2,1),(1,3),(1,2,0)))
            self.assertEqual(call(v,SRC,4,DESC),0)
            m.write(DESC,good)
            for ptr in (0,True,0x20000,0x20001,MAX,MAX+1):
                self.assertEqual(call(v,SRC,4,ptr),0)
            for ptr in (0,True,0x21000,0x22000,MAX):
                self.assertEqual(call(v,ptr,4,DESC),0)
            for n in (0,True,48001):self.assertEqual(call(v,SRC,n,DESC),0)
            self.assertEqual(call(True,SRC,4,DESC),0)
            # Nonfinite samples outside the selected interval still reject.
            for fmt,code in (((2,4,3,1),"<8f"),((2,8,3,1),"<8d")):
                m.write(DESC,descriptor(1,fmt,(1,3)))
                m.write(SRC,struct.pack(code,float("nan"),*([0.0]*7)))
                self.assertEqual(call(v,SRC,4,DESC),0)
            # The excluded tail of every plane, including 5.1 LFE, is required.
            m.write(DESC,descriptor(1,(6,2,2,2),(1,2)))
            m.write(TABLE,struct.pack("<6Q",SRC,SRC,SRC,MAX,SRC,SRC))
            self.assertEqual(call(v,TABLE,4,DESC),0)
            self.assertEqual(d.rendered,0)
        self.assertEqual(d.voice_loop_plan(v),((7,4,None),((8,2,None),)))
        self.assertEqual(d.state(v).position,2)

    def test_queue_replacement_seek_direct_region_validation_and_alias(self):
        d,c,v,m,api=self.make()
        self.assertTrue(d.submit(v,bytes(16),4,loop=True,tag=1,play_region=(1,3)))
        fmt=(2,2,2,1);m.write(DESC,descriptor(2,fmt,(1,3),(0,2,1)))
        self.assertEqual(api["audio.dll",QUEUE](v,SRC,4,DESC),0)
        self.assertEqual(api["audio.dll",SUBMIT](v,SRC,4,DESC),1)
        for tag in range(3,7):
            self.assertTrue(d.queue(v,bytes(16),4,tag=tag,play_region=(1,3)))
        self.assertEqual(api["audio.dll",QUEUE](v,SRC,4,DESC),0)
        c.set_frames(1)
        for feat in (True,[1,3],(0,0),(1,5),(True,2),(1,),(-1,2)):
            self.assertFalse(d.submit(v,bytes(16),4,play_region=feat))
            self.assertFalse(d.queue_planar(v,(bytes(8),bytes(8)),4,play_region=feat))
        self.assertFalse(d.submit(v,bytes(16),4,play_region=(1,3),loop_region=(0,3,1)))
        self.assertEqual(d.rendered,0)
        self.assertTrue(d.set_paused(v,True))
        # The descriptor may alias its PCM. The normalized selected region
        # and the finite plan are owned before synchronization.
        m.write(SRC,descriptor(MAX,fmt,(1,3),(0,2,1)))
        self.assertEqual(api["audio.dll",SUBMIT](v,SRC,4,SRC),1)
        m.write(SRC,bytes(SIZE))
        self.assertEqual(d.voice_loop_plan(v),((MAX,2,(0,2,1)),()))
        self.assertTrue(d.seek_voice(v,1,0))
        self.assertFalse(d.seek_voice(v,2,0))
        self.assertEqual(d.state(v).position,1)
        self.assertEqual(d.completions(v),())


def guest(query="GetVoiceLoopPlan"):
    names=("CreateVoice","SetVoicePaused",SUBMIT,QUEUE,SUBMIT,query,query)
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(i):rel("ff 15",0x2200+8*i)
    def save(i):rel("89 05",0x3190+4*i)
    def voice():emit("89 f1")
    call(0);emit("89 c6")
    voice();emit("ba 01 00 00 00");call(1);save(0)
    for i,address,desc in ((2,0x3100,0x3130),(3,0x3120,0x3160),(4,0x3100,0x31b0)):
        voice();rel("48 8d 15",address);emit("41 b8 03 00 00 00")
        rel("4c 8d 0d",desc);call(i);save(i-1)
        if i in (3,4):
            voice();rel("48 8d 15",0x3000 if i==3 else 0x3080)
            emit("41 b8 80 00 00 00");call(5 if i==3 else 6);save(i+1)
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


class AudioRegionGuestTests(unittest.TestCase):
    def test_authored_guest_repeated_generic_region_imports(self):
        image=guest()
        with self.assertRaises(PEExecutionError):create_pe_cpu(image,return_from_entry=True)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,audio=True,
                              services=audio_service_placeholders(),backend=backend)
            try:
                cpu.memory.write(IMAGE_BASE+0x3100,bytes(24))
                cpu.memory.write(IMAGE_BASE+0x3120,struct.pack("<2Q",IMAGE_BASE+0x3100,IMAGE_BASE+0x3106))
                cpu.memory.write(IMAGE_BASE+0x3130,descriptor(7,(2,4,3,1),(1,3),(0,2,1)))
                cpu.memory.write(IMAGE_BASE+0x3160,descriptor(8,(2,2,2,2),(0,1)))
                cpu.memory.write(IMAGE_BASE+0x31b0,descriptor(MAX,(2,4,3,1),(2,3)))
                cpu.run(10000)
                self.assertEqual(struct.unpack("<6I",cpu.memory.read(IMAGE_BASE+0x3190,24)),(1,)*6)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3000,128),
                                 loop_expected((7,2,(0,2,1)),((8,1,None),)))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3080,128),loop_expected((MAX,1,None)))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
