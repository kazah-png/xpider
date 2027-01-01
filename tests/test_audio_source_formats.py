"""Original source-format metadata for inert, normalized synthetic PCM."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_audio import Clock
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image, IMAGE_BASE
from xpider_emu.audio import AudioDevice, audio_services, audio_service_placeholders
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

GET = "GetVoiceSourceFormats"
SIZE = 168
OUT = 0x10000
MAX = (1 << 64)-1
# channels, original bytes/sample, kind, layout
FORMATS = [(suffix, (ch, n, k, 1)) for name, n, k in
           (("",2,2),("U8",1,1),("S24",3,2),("S32",4,2),("F32",4,3),("F64",8,3))
           for suffix,ch in ((name,2),("Mono"+name,1))]
FORMATS += [("Surround51",(6,2,2,1)),("Surround71",(8,2,2,1)),
            ("Planar",(2,2,2,2)),("PlanarSurround51",(6,2,2,2)),("PlanarSurround71",(8,2,2,2))]
FORMATS += [("PlanarU8",(2,1,1,2)),("PlanarS24",(2,3,2,2)),
            ("PlanarS32",(2,4,2,2)),("PlanarF32",(2,4,3,2)),("PlanarF64",(2,8,3,2))]
FORMATS += [(layout_name + prefix + suffix, (ch,n,k,layout))
            for layout_name,layout in (("",1),("Planar",2))
            for prefix,ch in (("Surround51",6),("Surround71",8))
            for suffix,n,k in (("U8",1,1),("S24",3,2),("S32",4,2),("F32",4,3),("F64",8,3))]




def expected(current=None,pending=()):
    entries = [current, *pending] + [None]*(4-len(pending))
    return struct.pack("<II", int(current is not None), len(pending)) + b"".join(
        bytes(32) if item is None else struct.pack("<QI5I", item[0],item[1],*item[2],0)
        for item in entries)


def admission(device, voice, item, append=False, loop=False):
    tag,count,(ch,n,kind,layout)=item
    if layout==2:
        f=device.queue_planar if append else device.submit_planar
        args=(voice,tuple(bytes(count*n) for _ in range(ch)),count)
        kwargs=dict(tag=tag,sample_bytes=n,float32=kind==3 and n==4,
                    float64=kind==3 and n==8)
    else:
        f=device.queue if append else device.submit
        args=(voice,bytes(count*ch*n),count)
        kwargs=dict(channels=ch,sample_bytes=n,tag=tag,float32=kind==3 and n==4,
                    float64=kind==3 and n==8)
    if not append:kwargs["loop"]=loop
    return f(*args,**kwargs)


class SourceFormatTests(unittest.TestCase):
    def make(self):
        c=Clock();d=AudioDevice(c);v=d.create_voice();m=Memory()
        m.map(OUT,256,"rw",b"!"*256)
        return d,c,v,m,audio_services(d,m)["audio.dll",GET]

    def check(self,d,v,m,get,current=None,pending=()):
        before=d.completions(v)
        self.assertEqual(get(v,OUT+1,0xfacebeef00000000|SIZE),1)
        self.assertEqual(m.read(OUT,SIZE+2),b"!"+expected(current,pending)+b"!")
        self.assertEqual(d.voice_source_formats(v),(current,tuple(pending)))
        self.assertEqual(d.completions(v),before)
        self.assertEqual(d.queue_state(v)[:2],(None if current is None else current[:2],
                                                 tuple(item[:2] for item in pending)))

    def test_all_tagged_and_untagged_import_source_formats(self):
        for suffix,fmt in FORMATS:
            ch,n,kind,layout=fmt
            d,c,v,m,get=self.make()
            m.map(0x20000,256,"rw")
            address=0x20000
            if layout==2:
                m.write(address,struct.pack("<"+"Q"*ch,*(address+128+2*n*i for i in range(ch))))
            api=audio_services(d,m)
            for tag_setting in ("","Tagged"):
                a="Submit"+suffix+tag_setting+"Buffer"
                b="Queue"+suffix+tag_setting+"Buffer"
                self.assertIn(("audio.dll",a),audio_service_placeholders())
                self.assertIn(("audio.dll",b),audio_service_placeholders())
                tag=MAX if tag_setting else 0
                self.assertEqual(api["audio.dll",a](v,address,2,tag),1)
                self.assertEqual(api["audio.dll",b](v,address,2,tag),1)
                self.check(d,v,m,get,(tag,2,fmt),((tag,2,fmt),))
                d.stop_voice(v)
            self.check(d,v,m,get)

    def test_seeded_mixed_fifo_ledger(self):
        d,c,v,m,get=self.make();rng=random.Random(0x50c0)
        now=0;current=None;pending=[];position=0
        for _ in range(2048):
            advance=rng.randrange(7);now+=advance;c.set_frames(now)
            while current is not None and advance>=current[1]-position:
                advance-=current[1]-position
                current=pending.pop(0) if pending else None;position=0
            if current is not None:position+=advance
            self.check(d,v,m,get,current,pending)
            item=(rng.choice((0,MAX,rng.getrandbits(64))),rng.randrange(1,12),rng.choice(FORMATS)[1])
            action=rng.randrange(5)
            if action==0:
                self.assertTrue(admission(d,v,item));current=item;position=0;pending=[]
            elif action==1:
                valid=len(pending)<4
                self.assertEqual(admission(d,v,item,True),valid)
                if valid:
                    if current is None:current=item;position=0
                    else:pending.append(item)
            elif action==2:
                self.assertEqual(d.flush_queue(v),len(pending));pending=[]
            elif action==3:
                d.stop_voice(v);current=None;pending=[];position=0
            else:c.set_frames(max(0,now-7))
            self.check(d,v,m,get,current,pending)

    def test_finite_loop_bulk_crossings_and_independent_voice_controls(self):
        a=(MAX,6,(6,2,2,2));b=(0,3,(1,8,3,1));third=(MAX,4,(2,1,1,1))
        results=[]
        for bulk in (True,False):
            d,c,v,m,get=self.make();self.assertTrue(admission(d,v,a,loop=True))
            d.set_loop_region(v,2,4);d.set_loop_count(v,100000)
            self.assertTrue(admission(d,v,b,True));self.assertTrue(admission(d,v,third,True))
            d.set_start_delay(v,2);d.set_paused(v,True)
            c.set_frames(3);self.check(d,v,m,get,a,(b,third))
            d.set_paused(v,False);d.set_resampling_mode(v,2)
            if not bulk:
                for t in range(4096,180000,4096):c.set_frames(t);d.voice_source_formats(v)
            c.set_frames(180000);self.check(d,v,m,get,a,(b,third))
            c.set_frames(200009);self.check(d,v,m,get,b,(third,))
            c.set_frames(200012);self.check(d,v,m,get,third)
            c.set_frames(200016);self.check(d,v,m,get)
            results.append((d.state(v),d.completions(v),d.capture_pcm()))
        self.assertEqual(*results)

    def test_invalid_admissions_and_release_reuse_preserve_or_clear_metadata(self):
        d,c,v,m,get=self.make();a=(1,3,(2,3,2,1));b=(2,2,(8,2,2,2))
        self.assertTrue(admission(d,v,a));self.assertTrue(admission(d,v,b,True))
        self.check(d,v,m,get,a,(b,))
        c.set_frames(1)
        for f in (d.submit,d.queue):
            self.assertFalse(f(v,struct.pack("<f",float("nan")),1,channels=1,sample_bytes=4,float32=True))
            self.assertFalse(f(v,bytes(3),1,channels=2,sample_bytes=2))
            self.assertFalse(f(v,bytes(4),1,tag=MAX+1))
        for f in (d.submit_planar,d.queue_planar):
            self.assertFalse(f(v,(bytes(2),bytes(1)),1))
        self.assertEqual(d.rendered,0)
        self.check(d,v,m,get,a,(b,))
        self.assertTrue(d.release_voice(v));self.assertIsNone(d.voice_source_formats(v))
        self.assertEqual(get(v,OUT+1,SIZE),0)
        self.assertEqual(d.create_voice(),v);self.check(d,v,m,get)

    def test_exact_output_span_before_sync(self):
        d,c,v,m,get=self.make();a=(0,1,(1,1,1,1))
        self.assertTrue(admission(d,v,a));c.set_frames(1)
        m.map(0x20000,SIZE,"r",b"!"*SIZE)
        m.map(0x21000,SIZE-1,"rw",b"!"*(SIZE-1))
        m.map(0x22000,SIZE//2,"rw",b"!"*(SIZE//2))
        m.map(0x22000+SIZE//2,SIZE//2,"rw",b"!"*(SIZE//2))
        m.map((1<<64)-SIZE,SIZE,"rw",b"!"*SIZE)
        for args in ((v,0,SIZE),(v,OUT,SIZE-1),(v,OUT,SIZE+1),(v,0x20000,SIZE),
                     (v,0x21000,SIZE),(v,0x22000,SIZE),(v,(1<<64)-SIZE+1,SIZE),
                     (99,OUT,SIZE),(True,OUT,SIZE),(v,True,SIZE),(v,OUT,-1),(v,OUT,True)):
            self.assertEqual(get(*args),0);self.assertEqual(d.rendered,0)
        self.assertEqual(m.read(OUT,256),b"!"*256)
        self.assertEqual(get(v,(1<<64)-SIZE,SIZE),1)
        self.assertEqual(m.read((1<<64)-SIZE,SIZE),bytes(SIZE))
        self.assertEqual(d.rendered,1)

    def test_actual_repeated_imports_all_backends(self):
        image=guest()
        with self.assertRaises(PEExecutionError):create_pe_cpu(image,return_from_entry=True)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,audio=True,
                              services=audio_service_placeholders(),backend=backend)
            try:
                cpu.run(10000)
                self.assertEqual(struct.unpack("<5I",cpu.memory.read(IMAGE_BASE+0x31e0,20)),(1,1,1,1,1))
                want=expected((MAX,3,(1,8,3,1)),((0x8000000000000001,2,(2,3,2,1)),))
                for pointer in (0x3040,0x30e8):
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+pointer,SIZE),want)
                self.assertEqual(cpu.audio.completions(1),())
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()


def guest():
    names=("CreateVoice","SetVoicePaused","SubmitMonoF64TaggedBuffer","QueueS24TaggedBuffer",GET,GET)
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(i):rel("ff 15",0x2200+8*i)
    def save(i):rel("89 05",0x31e0+4*i)
    def voice():emit("89 f1")
    call(0);emit("89 c6")
    voice();emit("ba 01 00 00 00");call(1);save(0)
    voice();rel("48 8d 15",0x3008);emit("41 b8 03 00 00 00 49 b9 ff ff ff ff ff ff ff ff")
    call(2);save(1)
    voice();rel("48 8d 15",0x3020);emit("41 b8 02 00 00 00 49 b9 01 00 00 00 00 00 00 80")
    call(3);save(2)
    for i,ptr in ((4,0x3040),(5,0x30e8)):
        voice();rel("48 8d 15",ptr);emit("41 b8 a8 00 00 00");call(i);save(i-1)
    emit("48 83 c4 28 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2100,0,0,0x2300,0x2200)
    struct.pack_into("<IIIII",data,0x454,0,0,0,0,0)
    data[0x700:0x70a]=b"audio.dll\0"
    for i,name in enumerate(names):
        rva=0x2340+0x30*i
        struct.pack_into("<Q",data,0x500+i*8,rva);struct.pack_into("<Q",data,0x600+i*8,rva)
        raw=b"\0\0"+name.encode()+b"\0";at=0x400+rva-0x2000
        data[at:at+len(raw)]=raw
    return parse_pe(data)
