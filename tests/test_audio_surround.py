"""Inert numeric PCM frame fixtures for explicit six/eight-channel admission."""
from fractions import Fraction
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_audio import Clock, frames_of
from tests.test_tls import build_image
from tests.test_sse41_extrema import backends
from xpider_emu.audio import (AudioDevice, audio_service_placeholders, audio_services,
                              MAX_BUFFER_FRAMES, MAX_PENDING_BUFFERS)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

U64=(1<<64)-1


def reference(values):
    # Independent exact-rational matrix, one rounding away from zero at a
    # midpoint and saturation after the sum. LFE has a zero coefficient.
    six=len(values)==6
    half=Fraction(1,2)
    surround=Fraction(46341,65536)
    matrix=((1,0,surround,0,surround,0),
            (0,1,surround,0,0,surround)) if six else (
            (1,0,surround,0,half,0,half,0),
            (0,1,surround,0,0,half,0,half))
    result=[]
    for row in matrix:
        value=sum(v*c for v,c in zip(values,row))
        rounded=int(abs(value)+half)
        result.append(max(-32768,min(32767,-rounded if value<0 else rounded)))
    return tuple(result)


def pack(frames):
    return b"".join(struct.pack("<"+"h"*len(frame),*frame) for frame in frames)


class SurroundTests(unittest.TestCase):
    def make(self):
        clock=Clock()
        device=AudioDevice(clock)
        return device,clock,device.create_voice()

    def test_isolated_channels_and_directed_signed_boundaries(self):
        for channels in (6,8):
            values=[]
            for i in range(channels):
                for v in (-32768,-32767,-3,-1,0,1,3,32766,32767):
                    frame=[0]*channels
                    frame[i]=v
                    values.append(tuple(frame))
            values+= [tuple([32767]*channels),tuple([-32768]*channels),
                       tuple([32767,-32768,-32768,32767,32767,-32768]+([1,-1] if channels==8 else [])),
                       tuple([0,0,0,32767,0,0]+([0,0] if channels==8 else []))]
            device,clock,voice=self.make()
            payload=bytearray(pack(values))
            self.assertTrue(device.submit(voice,payload,len(values),channels=channels))
            payload[:]=bytes(len(payload))
            clock.set_frames(len(values)+1)
            device.sync()
            self.assertEqual(frames_of(device),[reference(v) for v in values]+[(0,0)])
            self.assertEqual(device.state(voice)[-2:],(len(values),1))

    def test_seeded_matrix_sums_round_once_and_saturate(self):
        rng=random.Random(0x5171)
        for channels in (6,8):
            cases=[tuple(rng.randrange(-32768,32768) for _ in range(channels))
                   for _ in range(4096)]
            # Force cancellation and opposite-sign terms around small
            # half-unit boundaries in the existing fixed-point projection.
            cases += [tuple([x,-x,1,-1,y,-y]+([z,-z] if channels==8 else []))
                      for x in (-7,-1,0,1,7) for y in (-7,-1,0,1,7) for z in (-3,-1,1,3)]
            device,clock,voice=self.make()
            self.assertTrue(device.submit(voice,pack(cases),len(cases),channels=channels))
            clock.set_frames(len(cases))
            device.sync()
            self.assertEqual(frames_of(device),[reference(v) for v in cases])
            self.assertEqual(device.completions(voice),((1,0,len(cases),len(cases)),))

    def test_mixed_queue_projection_precedes_resampling_and_voice_routing(self):
        # The reference device receives independently projected stereo
        # records. Compare time, queue/completion metadata and PCM output.
        rng=random.Random(0x741)
        for rate in (8000,24000,44100,48000,88200,96000):
            for mode in (0,1,2):
                surround,clock,h=self.make()
                stereo,ref_clock,r=self.make()
                for device,voice in ((surround,h),(stereo,r)):
                    self.assertTrue(device.set_sample_rate(voice,rate))
                    self.assertTrue(device.set_resampling_mode(voice,mode))
                    self.assertTrue(device.set_channel_volumes(voice,32768,65536))
                    self.assertTrue(device.set_output_matrix(voice,(0,65536,65536,0)))
                for i,channels in enumerate((6,2,8,1,6)):
                    cases=[tuple(rng.randrange(-32,33) for _ in range(channels)) for _ in range(i+2)]
                    projected=[reference(v) if channels in (6,8) else
                               (v[0],v[-1]) for v in cases]
                    tag=(U64-i)
                    submit=surround.submit if i==0 else surround.queue
                    ref_submit=stereo.submit if i==0 else stereo.queue
                    self.assertTrue(submit(h,pack(cases),len(cases),channels=channels,tag=tag))
                    self.assertTrue(ref_submit(r,pack(projected),len(cases),tag=tag))
                for boundary in (1,3,7,18,40,180):
                    clock.set_frames(boundary);ref_clock.set_frames(boundary)
                    self.assertEqual(surround.state(h),stereo.state(r))
                    self.assertEqual(surround.queue_state(h),stereo.queue_state(r))
                    self.assertEqual(surround.completions(h),stereo.completions(r))
                    self.assertEqual(frames_of(surround),frames_of(stereo))

    def test_all_eight_imports_checked_exact_spans_tags_and_loop(self):
        for channels,suffix in ((6,"Surround51"),(8,"Surround71")):
            device,clock,voice=self.make()
            mem=Memory()
            rows=[tuple(range(1,channels+1))]*2
            raw=pack(rows)
            size=len(raw)
            mem.map(0x1000,size,"rw",raw)
            mem.map(0x2000,size,"w")
            mem.map(0x3000,size//2,"r",raw[:size//2])
            mem.map(0x3000+size//2,size//2,"r",raw[size//2:])
            api=audio_services(device,mem)
            get=lambda action,tagged:api["audio.dll",action+suffix+("Tagged" if tagged else "")+"Buffer"]
            for action in ("Submit","Queue"):
                for tagged in (False,True):
                    name=("audio.dll",action+suffix+("Tagged" if tagged else "")+"Buffer")
                    self.assertIn(name,audio_service_placeholders())
            self.assertEqual(get("Submit",False)(voice,0x1000,2,1),1)
            self.assertEqual(device.state(voice).flags,5)
            self.assertTrue(device.set_loop_count(voice,1))
            self.assertEqual(get("Queue",False)(voice,0x1000,2),1)
            self.assertEqual(get("Queue",True)(voice,0x1000,2,U64),1)
            for _ in range(MAX_PENDING_BUFFERS-2):
                self.assertEqual(get("Queue",True)(voice,0x1000,2,11),1)
            self.assertEqual(get("Queue",True)(voice,0x1000,2,99),0)
            clock.set_frames(1)
            for action in ("Submit","Queue"):
                for tagged in (False,True):
                    cb=get(action,tagged)
                    for address,frames in ((0x1001,2),(0x2000,2),(0x3000,2),
                                           (0x1000,0),(0x1000,MAX_BUFFER_FRAMES+1)):
                        self.assertEqual(cb(voice,address,frames,7),0)
                        self.assertEqual(device.rendered,0)
                    if tagged:
                        for tag in (-1,1<<64,True,1.0):
                            self.assertEqual(cb(voice,0x1000,2,tag),0)
                            self.assertEqual(device.rendered,0)
            mem.write(0x1000,bytes(size))
            clock.set_frames(13)
            self.assertEqual([r[1] for r in device.completions(voice)],[0,0,U64,11,11])
            self.assertEqual(frames_of(device),[reference(rows[0])]*12+[(0,0)])
            # Tagged submit's fourth QWORD is not a loop selector.
            self.assertEqual(get("Submit",True)(voice,0x1000,2,U64),1)
            self.assertEqual(device.state(voice).flags,1)

    def test_layout_and_capacity_limits_preserve_previous_buffer(self):
        for channels in (6,8):
            device,clock,voice=self.make()
            raw=bytes(MAX_BUFFER_FRAMES*channels*2)
            self.assertTrue(device.submit(voice,raw,MAX_BUFFER_FRAMES,channels=channels))
            self.assertEqual(len(device.voices[voice].pcm),MAX_BUFFER_FRAMES*4)
            clock.set_frames(2)
            current=device.voices[voice].pcm
            for f in (device.submit,device.queue):
                for count,c,width,data in ((1,channels,1,bytes(channels)),
                                           (1,channels,3,bytes(channels*3)),
                                           (1,channels,4,bytes(channels*4)),
                                           (1,channels,8,bytes(channels*8)),
                                           (1,channels,2,bytes(channels*2-1)),
                                           (1,channels,2,bytes(channels*2+1)),
                                           (1,4,2,bytes(8)),(1,7,2,bytes(14)),
                                           (MAX_BUFFER_FRAMES+1,channels,2,raw)):
                    self.assertFalse(f(voice,data,count,channels=c,sample_bytes=width))
                    self.assertEqual(device.rendered,0)
                    self.assertIs(device.voices[voice].pcm,current)

    def test_actual_tagged_imports_across_all_four_cpu_choices(self):
        image,expected=guest()
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,return_from_entry=True)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,audio=True,
                              services=audio_service_placeholders(),backend=backend)
            try:
                cpu.run(10000)
                self.assertEqual(cpu.regs["rax"],2)
                records=struct.unpack("<8Q",cpu.memory.read(image.image_base+0x3100,64))
                self.assertEqual(records[:2],(1,U64))
                self.assertEqual(records[3:6],(2,2,0x1234567887654321))
                self.assertEqual(records[6]-records[2],2)
                self.assertEqual(records[7],4)
                self.assertEqual([x for x in frames_of(cpu.audio) if x!=(0,0)],expected)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()


def guest():
    names=("CreateVoice","SubmitSurround51TaggedBuffer","QueueSurround71TaggedBuffer",
           "ReadVoiceCompletions")
    iat={name:0x20c0+i*8 for i,name in enumerate(names)}
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(op,target):
        emit(op);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    rel("ff 15",iat[names[0]])
    emit("89 c6")
    for name,pointer,tag in ((names[1],0x3000,U64),(names[2],0x3040,0x1234567887654321)):
        emit("89 f1");rel("48 8d 15",pointer)
        emit("41 b8 02 00 00 00 49 b9");code.extend(struct.pack("<Q",tag))
        rel("ff 15",iat[name])
    emit("b9 00 04 00 00 ff c9 75 fc")
    emit("89 f1");rel("48 8d 15",0x3100);emit("41 b8 02 00 00 00")
    rel("ff 15",iat[names[3]]);emit("48 83 c4 28 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2100,0x20c0)
    data[0x500:0x50a]=b"audio.dll\0"
    for i,name in enumerate(names):
        rva=0x2120+0x40*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4c0+i*8,rva)
        encoded=b"\0\0"+name.encode()+b"\0"
        at=0x400+rva-0x2000
        data[at:at+len(encoded)]=encoded
    a=[(2,-3,4,999,1,-1),(7,-8,-2,-999,5,-4)]
    b=[(-1,5,4,32767,1,-2,2,3),(8,-9,-5,-32768,3,2,-1,-5)]
    data[0xa00:0xa00+24]=pack(a)
    data[0xa40:0xa40+32]=pack(b)
    return parse_pe(data),[reference(v) for v in a+b]
