"""Inert wider-format surround PCM, normalized before the fixed stereo projection."""
from fractions import Fraction
import math
import random
import struct
import unittest

from tests.test_audio import Clock, frames_of
from tests.test_audio_play_regions import descriptor
from tests.test_audio_source_formats import FORMATS
from tests.test_audio_surround import reference
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.audio import AudioDevice, audio_service_placeholders, audio_services
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

NEW = tuple((suffix, fmt) for suffix, fmt in FORMATS
            if fmt[0] in (6,8) and fmt[1] != 2)
MAX = (1 << 64)-1


def quantize(raw, width, encoding):
    if encoding == 1:
        return (raw[0]-128)*256
    if encoding == 2:
        return int.from_bytes(raw,"little",signed=True)//(1 << (width*8-16))
    value, = struct.unpack("<f" if width==4 else "<d", raw)
    exact = max(Fraction(-1), min(Fraction(1), Fraction(value))) * 32768
    return max(-32768,min(32767,round(exact)))


def pack_rows(rows, layout):
    if layout == 1:
        return bytearray(b"".join(sample for row in rows for sample in row))
    return tuple(bytearray(b"".join(row[ch] for row in rows)) for ch in range(len(rows[0])))


def submit(d,v,fmt,rows,*,queue=False,tag=0,region=None):
    ch,width,kind,layout=fmt
    data=pack_rows(rows,layout)
    options=dict(sample_bytes=width,float32=kind==3 and width==4,
                 float64=kind==3 and width==8,tag=tag,play_region=region)
    if layout==2:
        return (d.queue_planar if queue else d.submit_planar)(v,data,len(rows),**options)
    return (d.queue if queue else d.submit)(v,data,len(rows),channels=ch,**options)


class SurroundWidthTests(unittest.TestCase):
    def test_seeded_formats_and_exact_independent_numeric_projection(self):
        self.assertEqual(len(NEW),20)
        rng=random.Random(517164)
        for suffix,fmt in NEW:
            ch,width,encoding,layout=fmt
            def sample():
                while True:
                    raw=rng.getrandbits(width*8).to_bytes(width,"little")
                    if encoding!=3 or math.isfinite(struct.unpack("<f" if width==4 else "<d",raw)[0]):
                        return raw
            rows=[tuple(sample() for _ in range(ch)) for _ in range(512)]
            if encoding==3:
                code="<f" if width==4 else "<d"
                for value in (0.,-0.,2**-16,-2**-16,3*2**-16,-3*2**-16,1.5,-1.5,2**-149,-2**-149):
                    for i in range(ch):
                        row=[struct.pack(code,0.)]*ch
                        row[i]=struct.pack(code,value);rows.append(tuple(row))
            want=[reference(tuple(quantize(x,width,encoding) for x in row)) for row in rows]
            clock=Clock();d=AudioDevice(clock);v=d.create_voice()
            payload=pack_rows(rows,layout)
            if layout==2:
                self.assertTrue(d.submit_planar(v,payload,len(rows),sample_bytes=width,
                    float32=encoding==3 and width==4,float64=encoding==3 and width==8,tag=MAX),suffix)
                for plane in payload:plane[:]=bytes(len(plane))
            else:
                self.assertTrue(d.submit(v,payload,len(rows),channels=ch,sample_bytes=width,
                    float32=encoding==3 and width==4,float64=encoding==3 and width==8,tag=MAX),suffix)
                payload[:]=bytes(len(payload))
            self.assertEqual(d.voice_source_formats(v).current,(MAX,len(rows),fmt))
            clock.set_frames(len(rows));d.sync()
            self.assertEqual(frames_of(d),want,suffix)
            self.assertEqual(d.completions(v),((1,MAX,len(rows),len(rows)),))

    def test_nonfinite_lfe_and_excluded_frames_and_exact_spans(self):
        for suffix,fmt in NEW:
            channels,width,kind,layout=fmt
            c=Clock();d=AudioDevice(c);v=d.create_voice();m=Memory()
            d.submit(v,bytes(16),4,tag=71);d.queue(v,bytes(4),1,tag=72)
            c.set_frames(1)
            src,table,desc=0x10000,0x20000,0x30000
            size=3*channels*width
            m.map(src,size,"rw");m.map(table,8*channels,"rw");m.map(desc,48,"rw")
            m.write(desc,descriptor(MAX,fmt,(0,1)))
            api=audio_services(d,m)
            if layout==2:
                pointers=[src+i*3*width for i in range(channels)]
                # LFE plane is truncated by one byte (one byte beyond the
                # total backing); all other planes have their full spans.
                short=list(pointers);short[3]=src+size-3*width+1
                m.write(table,struct.pack("<"+"Q"*channels,*short))
                address=table
            else:
                address=src+1
            for action in ("Submit","Queue"):
                for ending in ("Buffer","TaggedBuffer"):
                    self.assertEqual(api["audio.dll",action+suffix+ending](v,address,3,7),0)
                self.assertEqual(api["audio.dll",action+"PCMRegion"](v,address,3,desc),0)
                self.assertEqual(d.rendered,0)
            if layout==2:
                m.write(table,struct.pack("<"+"Q"*channels,*pointers))
                address=table
                last_lfe=pointers[3]+2*width
            else:
                address=src
                last_lfe=src+(2*channels+3)*width
            if kind==3:
                for bad in (float("nan"),float("inf"),-float("inf")):
                    m.write(last_lfe,struct.pack("<f" if width==4 else "<d",bad))
                    for action in ("Submit","Queue"):
                        self.assertEqual(api["audio.dll",action+suffix+"TaggedBuffer"](v,address,3,7),0)
                        self.assertEqual(api["audio.dll",action+"PCMRegion"](v,address,3,desc),0)
                        self.assertEqual(d.rendered,0)
            self.assertEqual(d.voices[v].tag,71)
            self.assertEqual(d.voices[v].pending[0][2],72)
            m.write(src,bytes(size))
            self.assertEqual(api["audio.dll","SubmitPCMRegion"](v,address,3,desc),1)
            self.assertEqual(d.voice_source_formats(v).current,(MAX,1,fmt))

    def test_mixed_wide_surround_queue_matches_independent_stereo(self):
        rng=random.Random(21337)
        for mode,rate in ((0,8000),(1,44100),(2,96000)):
            for offset in range(0,len(NEW),5):
                c=Clock();e=Clock();d=AudioDevice(c);ref=AudioDevice(e)
                v=d.create_voice();w=ref.create_voice()
                for obj,voice in ((d,v),(ref,w)):
                    obj.set_sample_rate(voice,rate);obj.set_resampling_mode(voice,mode)
                    obj.set_channel_volumes(voice,32000,49000)
                for n,(_,fmt) in enumerate(NEW[offset:offset+5]):
                    ch,width,kind,layout=fmt
                    rows=[]
                    for i in range(7):
                        if kind==3:
                            row=tuple(struct.pack("<f" if width==4 else "<d",rng.uniform(-1.5,1.5))
                                      for _ in range(ch))
                        else:
                            row=tuple(rng.getrandbits(width*8).to_bytes(width,"little") for _ in range(ch))
                        rows.append(row)
                    want=[reference(tuple(quantize(x,width,kind) for x in row)) for row in rows]
                    self.assertTrue(submit(d,v,fmt,rows,queue=n>0,tag=n,region=(1,6)))
                    self.assertTrue((ref.queue if n else ref.submit)(w,
                        b"".join(struct.pack("<hh",*x) for x in want[1:6]),5,tag=n))
                for tick in (1,2,7,15,50,180):
                    c.set_frames(tick);e.set_frames(tick)
                    self.assertEqual(d.state(v),ref.state(w))
                    self.assertEqual(d.completions(v),ref.completions(w))
                    self.assertEqual(frames_of(d),frames_of(ref))

    def test_repeated_named_wide_surround_imports_all_engines(self):
        for suffix,fmt in NEW:
            ch,width,kind,layout=fmt
            names=("SetVoicePaused","Submit"+suffix+"TaggedBuffer","Queue"+suffix+"TaggedBuffer")
            code=bytearray.fromhex("48 83 ec 28")
            def emit(s):code.extend(bytes.fromhex(s))
            def rel(op,target):
                emit(op);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
            emit("b9 01 00 00 00 ba 01 00 00 00")
            rel("ff 15",0x2200);rel("89 05",0x31c0)
            for i,(group,slot,tag) in enumerate(((0,1,7),(1,1,8),(0,2,9),(1,2,MAX))):
                emit("b9 01 00 00 00")
                rel("48 8d 15",0x3100 if layout==2 else 0x3000)
                emit("41 b8 02 00 00 00 49 b9")
                code.extend(struct.pack("<Q",tag))
                rel("ff 15",0x2200+group*0x40+slot*8)
                rel("89 05",0x31c4+4*i)
            emit("48 83 c4 28 31 c0 c3")
            image,_=fixture("audio.dll",names,bytes(code))
            with self.assertRaises(PEExecutionError):
                create_pe_cpu(image,return_from_entry=True)
            for backend in backends():
                cpu=create_pe_cpu(image,return_from_entry=True,audio=True,
                                  services=audio_service_placeholders(),backend=backend)
                try:
                    self.assertEqual(cpu.audio.create_voice(),1)
                    base=IMAGE_BASE
                    cpu.memory.write(base+0x3000,bytes(2*ch*width))
                    if layout==2:
                        cpu.memory.write(base+0x3100,struct.pack("<"+"Q"*ch,
                            *[base+0x3000+2*width*i for i in range(ch)]))
                    cpu.run(10000)
                    self.assertEqual(struct.unpack("<5I",cpu.memory.read(base+0x31c0,20)),(1,)*5)
                    self.assertEqual(cpu.audio.voice_source_formats(1),
                        ((8,2,fmt),((9,2,fmt),(MAX,2,fmt))))
                    self.assertEqual(cpu.audio.completions(1),())
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
