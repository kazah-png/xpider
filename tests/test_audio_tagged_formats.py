"""Numeric PCM fixtures for every tagged guest format and completion identity."""
import random
import struct
import unittest
from fractions import Fraction
from math import ceil

from pe_loader import parse_pe
from tests.test_audio import Clock, frames_of
from tests.test_audio_pcm_float import ref as float_reference
from tests.test_audio_pcm_float64 import ref as double_reference
from tests.test_tls import build_image
from xpider_emu import codegen
from xpider_emu.audio import AudioDevice, audio_service_placeholders, audio_services
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu

U64=(1<<64)-1
SRC=0x2000
OUT=0x4000
FORMATS=("", "Mono", "U8", "MonoU8", "S24", "MonoS24",
         "S32", "MonoS32", "F32", "MonoF32", "F64", "MonoF64")


def name(action, suffix):
    return ("audio.dll",f"{action}{suffix}TaggedBuffer")


def numeric_pcm(rng, suffix, frames):
    channels=1 if suffix.startswith("Mono") else 2
    fmt=suffix.removeprefix("Mono")
    width={"":2,"U8":1,"S24":3,"S32":4,"F32":4,"F64":8}[fmt]
    raw=bytearray()
    samples=[]
    for _ in range(frames*channels):
        bits=rng.getrandbits(width*8)
        if fmt=="F32":
            if bits>>23&255==255: bits &= ~(1<<23)
            sample=float_reference(bits)
        elif fmt=="F64":
            if bits>>52&2047==2047: bits &= ~(1<<52)
            sample=double_reference(bits)
        elif fmt=="U8":
            sample=(bits-128)*256
        else:
            signed=bits-(1<<(width*8)) if bits>>(width*8-1) else bits
            sample=signed//(1<<(8*(width-2)))
        raw.extend(bits.to_bytes(width,"little"))
        samples.append(sample)
    expected=[(samples[i],samples[i] if channels==1 else samples[i+1])
              for i in range(0,len(samples),channels)]
    return bytes(raw),expected


class TaggedFormatTests(unittest.TestCase):
    def make(self):
        clock=Clock()
        device=AudioDevice(clock)
        voice=device.create_voice()
        memory=Memory()
        memory.map(SRC,128,"rw")
        memory.map(OUT,256,"rw",b"!"*256)
        return device,clock,voice,memory,audio_services(device,memory)

    def test_all_twenty_four_imports_and_fourth_argument_is_tag_not_loop(self):
        for suffix in FORMATS:
            with self.subTest(suffix=suffix):
                device,clock,voice,memory,api=self.make()
                rng=random.Random(44)
                source,expected=numeric_pcm(rng,suffix,3)
                for action in ("Submit","Queue"):
                    self.assertIn(name(action,suffix),audio_service_placeholders())
                    self.assertIn(name(action,suffix),api)
                memory.write(SRC,source)
                self.assertEqual(api[name("Submit",suffix)](voice,SRC,3,U64),1)
                memory.write(SRC,bytes(len(source)))
                memory.write(SRC+64,source)
                self.assertEqual(api[name("Queue",suffix)](voice,SRC+64,3,1<<63),1)
                memory.write(SRC+64,bytes(len(source)))
                clock.set_frames(7)
                device.sync()
                self.assertEqual(frames_of(device),expected*2+[(0,0)])
                self.assertEqual(device.completions(voice),((1,U64,3,3),(2,1<<63,6,6)))

    def test_mixed_formats_and_fractional_completion_ledger(self):
        rng=random.Random(730)
        for rate in (8000,24000,44100,48000,88200,96000):
            for case in range(30):
                device,clock,voice,memory,api=self.make()
                device.set_sample_rate(voice,rate)
                lengths=[]
                tags=[]
                for i in range(5):
                    suffix=rng.choice(FORMATS)
                    length=rng.randrange(1,9)
                    tag=rng.getrandbits(64)
                    payload,_=numeric_pcm(rng,suffix,length)
                    memory.write(SRC,payload)
                    action="Submit" if i==0 else "Queue"
                    self.assertEqual(api[name(action,suffix)](voice,SRC,length,tag),1)
                    lengths.append(length)
                    tags.append(tag)
                clock.set_frames(ceil(Fraction(sum(lengths)*48000,rate))+1)
                records=[]
                total=0
                for i,(length,tag) in enumerate(zip(lengths,tags)):
                    total+=length
                    records.append((i+1,tag,ceil(Fraction(total*48000,rate)),total))
                self.assertEqual(device.completions(voice),tuple(records))
                self.assertEqual(api[("audio.dll","ReadVoiceCompletions")](voice,OUT,8),5)
                self.assertEqual(memory.read(OUT,256),b"".join(struct.pack("<4Q",*r) for r in records)+b"!"*96)
                self.assertEqual(device.completion_stats(voice),(0,0))

    def test_full_source_span_invalid_tags_and_nonfinite_do_not_sync(self):
        rng=random.Random(731)
        for suffix in FORMATS:
            device,clock,voice,memory,api=self.make()
            payload,_=numeric_pcm(rng,suffix,3)
            memory.write(SRC+128-len(payload),payload)
            device.submit(voice,struct.pack("<hh",1,-1),1,tag=7)
            clock.set_frames(1)
            for action in ("Submit","Queue"):
                cb=api[name(action,suffix)]
                for address,count,tag in ((SRC+129-len(payload),3,5),(0x5000,3,5),
                                          (SRC,0,5),(SRC,48001,5),(SRC,3,-1),
                                          (SRC,3,1<<64),(SRC,3,True),(SRC,3,1.0)):
                    self.assertEqual(cb(voice,address,count,tag),0)
                    self.assertEqual(device.rendered,0)
                if suffix.endswith(("F32","F64")):
                    channels=1 if suffix.startswith("Mono") else 2
                    invalid = ((0x7f800000,0xff800000,0x7fc00000) if suffix.endswith("F32")
                               else (0x7ff0000000000000,0xfff0000000000000,0x7ff8000000000000))
                    width=4 if suffix.endswith("F32") else 8
                    for bits in invalid:
                        memory.write(SRC,bits.to_bytes(width,"little")*channels)
                        self.assertEqual(cb(voice,SRC,1,7),0)
                        self.assertEqual(device.rendered,0)
            self.assertEqual(device.completions(voice),((1,7,1,1),))
            # Exact final source record, with no mapped suffix, is valid.
            self.assertEqual(api[name("Queue",suffix)](voice,SRC+128-len(payload),3,55),1)
            clock.set_frames(4)
            self.assertEqual(device.completions(voice)[-1],(2,55,4,4))

    def test_replacement_flush_stop_and_queue_capacity_keep_identity(self):
        device,clock,voice,memory,api=self.make()
        memory.write(SRC,bytes(4))
        for i,suffix in enumerate(FORMATS[:5]):
            self.assertEqual(api[name("Queue",suffix)](voice,SRC,1,100+i),1)
        self.assertEqual(api[name("Queue","MonoF32")](voice,SRC,1,999),0)
        clock.set_frames(1)
        self.assertEqual(device.flush_queue(voice),3)
        self.assertTrue(device.stop_voice(voice))
        self.assertEqual(device.completions(voice),((1,100,1,1),))
        self.assertEqual(api[name("Submit","MonoF32")](voice,SRC,1,201),1)
        self.assertEqual(api[name("Queue","MonoU8")](voice,SRC,1,202),1)
        self.assertEqual(api[name("Submit","MonoS32")](voice,SRC,1,203),1)
        clock.set_frames(3)
        self.assertEqual(device.completions(voice),((1,100,1,1),(2,203,2,2)))

    def test_idle_queue_and_legacy_zero_tag_share_history(self):
        device,clock,voice,memory,api=self.make()
        memory.write(SRC,struct.pack("<f",0.125))
        self.assertEqual(api[name("Queue","MonoF32")](voice,SRC,1,77),1)
        self.assertEqual(api[("audio.dll","QueueMonoBuffer")](voice,SRC,1),1)
        clock.set_frames(2)
        self.assertEqual(device.completions(voice),((1,77,1,1),(2,0,2,2)))


def guest(double_pcm=False):
    first="SubmitMonoS24TaggedBuffer"
    second="QueueF64TaggedBuffer" if double_pcm else "QueueF32TaggedBuffer"
    names=("CreateVoice",first,second,"ReadVoiceCompletions")
    iat={name:0x20c0+i*8 for i,name in enumerate(names)}
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s): code.extend(bytes.fromhex(s))
    def rel(op,target):
        emit(op); code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    rel("ff 15",iat["CreateVoice"])
    emit("89 c6")
    for symbol,pointer,count,tag,result in ((first,0x3100,2,U64,0x3170),
                                             (second,0x3110,2,0x1234567887654321,0x3174)):
        emit("89 f1")
        rel("48 8d 15",pointer)
        emit("41 b8"); code.extend(struct.pack("<I",count))
        emit("49 b9"); code.extend(struct.pack("<Q",tag))
        rel("ff 15",iat[symbol]); rel("89 05",result)
    emit("b9 00 04 00 00 ff c9 75 fc")
    emit("89 f1"); rel("48 8d 15",0x3130 if double_pcm else 0x3120); emit("41 b8 02 00 00 00")
    rel("ff 15",iat["ReadVoiceCompletions"])
    emit("48 83 c4 28 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2100,0x20c0)
    data[0x500:0x50a]=b"audio.dll\0"
    for i,symbol in enumerate(names):
        rva=0x2120+0x40*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4c0+i*8,rva)
        offset=0x400+rva-0x2000
        record=b"\0\0"+symbol.encode("ascii")+b"\0"
        data[offset:offset+len(record)]=record
    data[0xb00:0xb06]=b"".join(v.to_bytes(3,"little",signed=True) for v in (256,-257))
    if double_pcm:
        data[0xb10:0xb30]=struct.pack("<4d",0.125,-0.125,0.25,-0.25)
    else:
        data[0xb10:0xb20]=struct.pack("<4f",0.125,-0.125,0.25,-0.25)
    return data


class TaggedFormatGuestTests(unittest.TestCase):
    def test_mixed_numeric_pcm_and_full_tags_across_engines(self):
        for double_pcm in (False, True):
            self.check_guest(double_pcm)

    def check_guest(self,double_pcm):
        image=parse_pe(guest(double_pcm))
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,return_from_entry=True)
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            with self.subTest(backend=backend):
                cpu=create_pe_cpu(image,return_from_entry=True,audio=True,backend=backend, services=audio_service_placeholders())
                try:
                    cpu.run(max_steps=10000)
                    base=image.image_base
                    self.assertEqual(cpu.regs["rax"],2)
                    self.assertEqual(struct.unpack("<2I",cpu.memory.read(base+0x3170,8)),(1,1))
                    records=struct.unpack("<8Q",cpu.memory.read(base+(0x3130 if double_pcm else 0x3120),64))
                    self.assertEqual(records[:2],(1,U64))
                    self.assertEqual(records[3:6],(2,2,0x1234567887654321))
                    self.assertEqual(records[6]-records[2],2)
                    self.assertEqual(records[7],4)
                    self.assertEqual([frame for frame in frames_of(cpu.audio) if frame!=(0,0)],
                                     [(1,1),(-2,-2),(4096,-4096),(8192,-8192)])
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()


if __name__=="__main__":
    unittest.main()
