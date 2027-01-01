"""Finite loop descriptors across every inert synthetic PCM source layout."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_audio import Clock, frames_of
from tests.test_audio_queued_loops import descriptor, expected, SIZE
from tests.test_audio_source_formats import FORMATS, expected as expected_formats
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image, IMAGE_BASE
from xpider_emu.audio import AudioDevice, audio_service_placeholders, audio_services
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

SRC, TABLE, DESC, OUT = 0x10000, 0x12000, 0x14000, 0x16000
MAX = (1 << 64)-1
GET = "GetVoiceLoopPlan"
FMT = "GetVoiceSourceFormats"


def fixture(fmt, frames):
    channels, width, kind, layout = fmt
    # Inert small numeric samples with different frame and channel values.
    def sample(i, ch):
        n = (i*3+ch*7) % 31 - 15
        if kind == 1:
            return bytes((128+n,))
        if kind == 2:
            return (n << max(0, width*8-16)).to_bytes(width, "little", signed=True)
        return struct.pack("<f" if width == 4 else "<d", n / 256)
    planes = tuple(b"".join(sample(i, ch) for i in frames) for ch in range(channels))
    if layout == 2:
        return planes
    return b"".join(sample(i, ch) for i in frames for ch in range(channels))


def direct(d, v, fmt, frames, data, *, queue=False, plan=None, tag=0, loop=False):
    channels, width, kind, layout = fmt
    opts = dict(tag=tag, loop_region=plan)
    if not queue:
        opts["loop"] = loop
    if layout == 2:
        return (d.queue_planar if queue else d.submit_planar)(v, data, frames, sample_bytes=width,
            float32=kind == 3 and width == 4, float64=kind == 3 and width == 8, **opts)
    return (d.queue if queue else d.submit)(
        v, data, frames, channels=channels, sample_bytes=width,
        float32=kind == 3 and width == 4, float64=kind == 3 and width == 8, **opts)


def prepare(m, fmt, frames):
    channels, width, kind, layout = fmt
    pcm = fixture(fmt, range(frames))
    if layout == 2:
        pointers = tuple(SRC+128*i for i in range(channels))
        m.write(TABLE, struct.pack("<"+"Q"*channels, *pointers))
        for p, plane in zip(pointers, pcm):
            m.write(p, plane)
        return TABLE
    m.write(SRC, pcm)
    return SRC


class LoopFormatTests(unittest.TestCase):
    def make(self):
        c = Clock()
        d = AudioDevice(c)
        v = d.create_voice()
        m = Memory()
        for address, size in ((SRC, 1024), (TABLE, 128), (DESC, 24), (OUT, 512)):
            m.map(address, size, "rw")
        return d, c, v, m, audio_services(d, m)

    def test_all_submits_and_queues_preserve_plan_and_source_format(self):
        for suffix, fmt in FORMATS:
            d,c,v,m,api = self.make()
            address = prepare(m,fmt,5)
            submit, queue = ("audio.dll", "Submit"+suffix+"LoopedBuffer"), ("audio.dll", "Queue"+suffix+"LoopedBuffer")
            for key in (submit,queue):
                self.assertIn(key, audio_service_placeholders())
            d.submit(v,bytes(4),1,loop=True,tag=113)
            self.assertEqual(api[queue](v,address,5,DESC),0)  # malformed descriptor
            m.write(DESC,descriptor(MAX,(1,4,3)))
            self.assertEqual(api[submit](v,address,5,DESC),1)
            m.write(DESC,descriptor(0,(0,2,1)))
            self.assertEqual(api[queue](v,address,5,DESC),1)
            self.assertEqual(api["audio.dll",GET](v,OUT,SIZE),1)
            self.assertEqual(m.read(OUT,SIZE),expected((MAX,5,(1,4,3)),((0,5,(0,2,1)),)))
            self.assertEqual(api["audio.dll",FMT](v,OUT,168),1)
            self.assertEqual(m.read(OUT,168),expected_formats((MAX,5,fmt),((0,5,fmt),)))
            # Guest memory may be repurposed after either admission.
            m.write(DESC,bytes(24))
            m.write(SRC,bytes(1024))
            m.write(TABLE,bytes(128))
            c.set_frames(14)
            self.assertEqual(d.voice_loop_plan(v),((0,5,(0,2,1)),()))
            c.set_frames(21)
            self.assertEqual(d.voice_loop_plan(v),(None,()))
            self.assertEqual(d.completions(v),((1,MAX,14,14),(2,0,21,21)))

    def test_independent_expanded_numeric_sequence_all_layouts(self):
        for _,fmt in FORMATS:
            for rate in (8000,44100,48000,96000):
                for mode in (0,1,2):
                    # Expand the finite path independently at the raw
                    # source level, then use the existing one-shot mixer.
                    d,c,v,_,_ = self.make()
                    e,k,w,_,_ = self.make()
                    for obj,voice in ((d,v),(e,w)):
                        obj.set_sample_rate(voice,rate)
                        obj.set_resampling_mode(voice,mode)
                    a=(1,3,2);b=(0,2,1)
                    self.assertTrue(direct(d,v,fmt,5,fixture(fmt,range(5)),plan=a,tag=1))
                    self.assertTrue(direct(d,v,fmt,4,fixture(fmt,range(4)),queue=True,plan=b,tag=2))
                    ax=[0,1,2,1,2,1,2,3,4];bx=[0,1,0,1,2,3]
                    self.assertTrue(direct(e,w,fmt,len(ax)+len(bx),fixture(fmt,ax+bx)))
                    duration=(len(ax+bx)*48000+rate-1)//rate
                    c.set_frames(duration+2);k.set_frames(duration+2)
                    d.sync();e.sync()
                    self.assertEqual(frames_of(d),frames_of(e),(fmt,rate,mode))
                    self.assertEqual(d.completions(v),((1,1,(len(ax)*48000+rate-1)//rate,len(ax)),
                                                         (2,2,duration,len(ax+bx))))

    def test_seeded_mixed_format_replacement_and_fifo_ledger(self):
        d,c,v,m,api = self.make()
        rng = random.Random(0xB00F73)
        active=None;pending=[];position=0;consumed=0;completed=[];tick=0
        def step():
            nonlocal active,position,consumed
            if active is None:
                return
            tag,n,fmt,plan=active
            position+=1;consumed+=1
            if plan and position==plan[1]:
                start,end,count=plan;position=start
                active=(tag,n,fmt,(start,end,count-1) if count>1 else None)
            if position==n:
                completed.append((len(completed)+1,tag,tick,consumed))
                active=pending.pop(0) if pending else None;position=0
        def check():
            self.assertEqual(d.voice_loop_plan(v),(None if active is None else (active[0],active[1],active[3]),
                             tuple((i[0],i[1],i[3]) for i in pending)))
            self.assertEqual(d.voice_source_formats(v),(None if active is None else active[:3],
                             tuple(i[:3] for i in pending)))
            self.assertEqual(d.state(v).consumed_frames,consumed)
            self.assertEqual(d.completions(v),tuple(completed[-256:]))
        for _ in range(2048):
            for _ in range(rng.randrange(9)):
                tick+=1;step()
            c.set_frames(tick);check()
            suffix,fmt=rng.choice(FORMATS)
            n=rng.randrange(1,8);start=rng.randrange(n);end=rng.randrange(start+1,n+1)
            item=(rng.choice((0,MAX,rng.getrandbits(64))),n,fmt,(start,end,rng.randrange(1,8)))
            op=rng.randrange(6)
            if op<4:
                address=prepare(m,fmt,n)
                m.write(DESC,descriptor(item[0],item[3]))
                act="Submit" if op==0 else "Queue"
                self.assertEqual(api["audio.dll",act+suffix+"LoopedBuffer"](v,address,n,DESC),
                                 int(op==0 or len(pending)<4))
                if op==0:
                    active=item;pending=[];position=0
                elif active is None:
                    active=item;position=0
                elif len(pending)<4:
                    pending.append(item)
                m.write(DESC,bytes(24))
            elif op==4:
                self.assertEqual(d.flush_queue(v),len(pending));pending=[]
            else:
                d.stop_voice(v);active=None;pending=[];position=0
            check()

    def test_invalid_span_or_format_does_not_render_or_replace(self):
        d,c,v,m,api=self.make()
        d.submit(v,bytes(16),4,tag=7)
        d.queue(v,bytes(8),2,tag=8)
        c.set_frames(2)
        m.map(0x20000,23,"r",bytes(23))
        m.map(0x21000,12,"r",bytes(12));m.map(0x2100c,12,"r",bytes(12))
        m.map(0x22000,5,"r",bytes(5))
        m.map(0x23000,8,"r",bytes(8));m.map(0x23008,8,"r",bytes(8))
        for act in ("Submit","Queue"):
            for suffix,fmt in FORMATS:
                call=api["audio.dll",act+suffix+"LoopedBuffer"]
                address=prepare(m,fmt,2)
                for plan,reserved in (((0,0,1),0),((0,3,1),0),((0,1,0),0),((0,1,0xffffffff),0),((0,1,1),1)):
                    m.write(DESC,descriptor(9,plan,reserved))
                    self.assertEqual(call(v,address,2,DESC),0)
                    self.assertEqual(d.rendered,0)
                m.write(DESC,descriptor(9,(0,1,1)))
                for a,desc in ((0,DESC),(MAX,DESC),(address,0),(address,0x20000),(address,0x21000)):
                    self.assertEqual(call(v,a,2,desc),0)
                    self.assertEqual(d.rendered,0)
            for suffix,fmt in (("Planar", (2,2,2,2)),("PlanarSurround71",(8,2,2,2))):
                call=api["audio.dll",act+suffix+"LoopedBuffer"]
                self.assertEqual(call(v,0x23000,2,DESC),0)
                ch=fmt[0]
                m.write(TABLE,struct.pack("<"+"Q"*ch,*([SRC]*(ch-1)+[MAX])))
                self.assertEqual(call(v,TABLE,2,DESC),0)
            self.assertEqual(api["audio.dll",act+"F64LoopedBuffer"](v,0x22000,1,DESC),0)
            for suffix,code in (("F32","<2f"),("F64","<2d")):
                for value in (float("nan"),float("inf"),-float("inf")):
                    m.write(SRC,struct.pack(code,0,value))
                    self.assertEqual(api["audio.dll",act+suffix+"LoopedBuffer"](v,SRC,1,DESC),0)
            self.assertEqual(d.rendered,0)
        self.assertEqual(d.voice_loop_plan(v),((7,4,None),((8,2,None),)))
        self.assertEqual(d.state(v).position,2)

    def test_replace_unbounded_or_full_queue_and_direct_plan_validation(self):
        d,c,v,m,api=self.make()
        self.assertTrue(d.submit(v,bytes(4),1,loop=True,tag=1))
        m.write(DESC,descriptor(2,(0,1,1)))
        call=api["audio.dll","SubmitLoopedBuffer"]
        self.assertEqual(api["audio.dll","QueueLoopedBuffer"](v,SRC,1,DESC),0)
        self.assertEqual(call(v,SRC,1,DESC),1)
        for tag in range(3,7):
            self.assertTrue(d.queue(v,bytes(4),1,tag=tag,loop_region=(0,1,1)))
        self.assertEqual(len(d.voice_loop_plan(v).pending),4)
        c.set_frames(1)
        for _,fmt in FORMATS:
            data=fixture(fmt,range(2))
            self.assertFalse(direct(d,v,fmt,2,data,plan=(0,1,1),loop=True))
            self.assertFalse(direct(d,v,fmt,2,data,plan=(0,1,True)))
            self.assertFalse(direct(d,v,fmt,2,data,queue=True,plan=[0,1,1]))
            self.assertEqual(d.rendered,0)
        d.set_paused(v,True)
        m.write(SRC,descriptor(MAX,(0,1,3)))
        # PCM aliases its descriptor; both are captured before sync.
        self.assertEqual(call(v,SRC,1,SRC),1)
        m.write(SRC,bytes(24))
        self.assertEqual(d.voice_loop_plan(v),((MAX,1,(0,1,3)),()))
        self.assertTrue(d.state(v).flags & 2)
        self.assertEqual(d.completions(v),())
        d.set_paused(v,False);c.set_frames(5)
        self.assertEqual(d.completions(v),((1,MAX,5,5),))


def guest(planar="Planar"):
    names=("CreateVoice","SetVoicePaused","SubmitF32LoopedBuffer","Queue"+planar+"LoopedBuffer",
           "SubmitF32LoopedBuffer","GetVoiceLoopPlan","GetVoiceLoopPlan")
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(i):rel("ff 15",0x2200+8*i)
    def save(i):rel("89 05",0x3180+4*i)
    def voice():emit("89 f1")
    call(0);emit("89 c6")
    voice();emit("ba 01 00 00 00");call(1);save(0)
    for i,(address,frames,desc) in enumerate(((0x3100,2,0x3120),(0x3110,2,0x3138),
                                             (0x3100,2,0x3150)),2):
        voice();rel("48 8d 15",address);emit("41 b8");code.extend(struct.pack("<I",frames))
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


class LoopFormatGuestTests(unittest.TestCase):
    def test_authored_guest_repeated_submit_and_planar_queue(self):
        image=guest()
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,return_from_entry=True)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,audio=True,
                              services=audio_service_placeholders(),backend=backend)
            try:
                cpu.memory.write(IMAGE_BASE+0x3100,bytes(16))
                cpu.memory.write(IMAGE_BASE+0x3110,struct.pack("<2Q",IMAGE_BASE+0x3100,IMAGE_BASE+0x3104))
                for addr,tag,plan in ((0x3120,7,(0,1,2)),(0x3138,8,(1,2,3)),(0x3150,MAX,(0,2,4))):
                    cpu.memory.write(IMAGE_BASE+addr,descriptor(tag,plan))
                cpu.run(10000)
                self.assertEqual(struct.unpack("<6I",cpu.memory.read(IMAGE_BASE+0x3180,24)),(1,)*6)
                want=expected((MAX,2,(0,2,4)))
                for addr in (0x3000,0x3080):
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+addr,SIZE),want)
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
