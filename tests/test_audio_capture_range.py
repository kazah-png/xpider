"""Non-consuming reads of absolute retained synthetic mixer frame intervals."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_audio import Clock, frames_of, constant_pcm
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image, IMAGE_BASE
from xpider_emu.audio import (AudioDevice, audio_services, audio_service_placeholders,
                              MAX_CAPTURE_FRAMES, VOLUME_UNITY)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

RANGE, READ = "GetDeviceCaptureRange", "ReadDeviceCapture"
OUT = 0x10000
HIGH = 0xfacebeef00000000
MAX = (1<<64)-1


def pcm(frames):
    return b"".join(struct.pack("<hh",*v) for v in frames)


class CaptureRangeTests(unittest.TestCase):
    def make(self):
        clock=Clock()
        device=AudioDevice(clock)
        memory=Memory()
        memory.map(OUT,1024,"rw",b"!"*1024)
        return device,clock,memory,audio_services(device,memory)

    def test_silence_queued_pcm_and_independent_nonconsuming_reads(self):
        device,clock,mem,api=self.make()
        get,read=api["audio.dll",RANGE],api["audio.dll",READ]
        self.assertEqual(get(OUT,16),1)
        self.assertEqual(mem.read(OUT,16),struct.pack("<QQ",0,0))
        self.assertEqual(read(0,1,OUT+16),0)
        clock.set_frames(2)
        voice=device.create_voice()
        device.submit(voice,pcm([(31000,-30000),(1,-1)]),2,tag=7)
        device.queue(voice,constant_pcm(1,15000,-15000),1,tag=8)
        device.set_device_volume(VOLUME_UNITY//2)
        clock.set_frames(7)
        self.assertEqual(get(OUT,HIGH|16),1)
        self.assertEqual(mem.read(OUT,16),struct.pack("<QQ",0,7))
        expected=[(0,0),(0,0),(15500,-15000),(1,-1),(7500,-7500),(0,0),(0,0)]
        self.assertEqual(device.capture_pcm(),pcm(expected))
        state=device.state(voice);completions=device.completions(voice)
        for start,count in ((0,7),(2,3),(6,1),(3,2),(0,7)):
            before=mem.read(OUT+16,1008)
            self.assertEqual(read(start,HIGH|count,OUT+16),1)
            want=pcm(expected[start:start+count])
            self.assertEqual(mem.read(OUT+16,1008),want+before[len(want):])
        self.assertEqual(device.state(voice),state)
        self.assertEqual(device.completions(voice),completions)
        self.assertEqual(device.capture_pcm(),pcm(expected))
        self.assertEqual(device.capture_range(),(0,7))

    def test_exact_absolute_window_after_bulk_and_incremental_advances(self):
        pattern=[(100,-101),(222,-333),(-500,888),(32767,-32768),(0,1)]
        end=180007
        begin=end-MAX_CAPTURE_FRAMES
        wanted=pcm(pattern[i%len(pattern)] for i in range(begin,end))
        for bulk in (False,True):
            device,clock,_,_=self.make()
            v=device.create_voice()
            device.submit(v,pcm(pattern),len(pattern),loop=True)
            if not bulk:
                for n in range(8192,end,8192):
                    clock.set_frames(n)
                    device.capture_range()
            clock.set_frames(end)
            self.assertEqual(device.capture_range(),(begin,end))
            self.assertEqual(device.read_capture(begin,MAX_CAPTURE_FRAMES),wanted)
            self.assertEqual(device.capture_pcm(),wanted)
            for first,count in ((begin-1,1),(begin-1,2),(end,1),(end-1,2)):
                self.assertIsNone(device.read_capture(first,count))
            self.assertEqual(device.read_capture(end-1,1),wanted[-4:])
            clock.set_frames(end+1)
            self.assertIsNone(device.read_capture(begin,1))
            self.assertEqual(device.capture_range(),(begin+1,end+1))
            self.assertEqual(device.read_capture(begin+1,MAX_CAPTURE_FRAMES),
                             wanted[4:]+pcm([pattern[end%len(pattern)]]))

    def test_seeded_subranges_match_independent_frame_ledger(self):
        device,clock,mem,api=self.make()
        rng=random.Random(93842)
        frames=[(rng.randrange(-32768,32768),rng.randrange(-32768,32768)) for _ in range(97)]
        voice=device.create_voice()
        device.submit(voice,pcm(frames),len(frames),loop=True)
        for end in range(1,2049):
            clock.set_frames(end)
            first=rng.randrange(end)
            count=min(rng.randrange(1,64),end-first)
            self.assertEqual(api["audio.dll",READ](first,count,OUT+1),1)
            expected=pcm(frames[i%len(frames)] for i in range(first,first+count))
            self.assertEqual(mem.read(OUT+1,count*4),expected)
            self.assertEqual(device.capture_range(),(0,end))
            if end%16==0:
                before=mem.read(OUT,1024)
                self.assertEqual(api["audio.dll",READ](end-1,2,OUT),0)
                self.assertEqual(mem.read(OUT,1024),before)

    def test_validate_structural_arguments_and_exact_spans_before_sync(self):
        device,clock,mem,api=self.make()
        device.submit(device.create_voice(),constant_pcm(3,10,-10),3)
        clock.set_frames(3)
        get,read=api["audio.dll",RANGE],api["audio.dll",READ]
        mem.map(0x20000,16,"r",b"!"*16)
        mem.map(0x21000,15,"rw",b"!"*15)
        mem.map((1<<64)-16,16,"rw",b"!"*16)
        for ptr,size in ((0,16),(OUT,15),(OUT,17),(0x20000,16),(0x21000,16),
                         ((1<<64)-15,16),(OUT,-1),(OUT,True)):
            self.assertEqual(get(ptr,size),0)
            self.assertEqual(device.rendered,0)
        for first,count,ptr in ((0,0,OUT),(0,MAX_CAPTURE_FRAMES+1,OUT),
                                (-1,1,OUT),(MAX,1,OUT),(0,-1,OUT),(True,1,OUT),
                                (0,1,0),(0,1,0x20000),(0,4,0x21000),
                                (0,4,(1<<64)-15)):
            self.assertEqual(read(first,count,ptr),0)
            self.assertEqual(device.rendered,0)
        self.assertEqual(mem.read(OUT,1024),b"!"*1024)
        self.assertEqual(get((1<<64)-16,16),1)
        self.assertEqual(mem.read((1<<64)-16,16),struct.pack("<QQ",0,3))
        self.assertEqual(read(0,3,(1<<64)-12),1)
        self.assertEqual(mem.read((1<<64)-12,12),constant_pcm(3,10,-10))
        self.assertEqual(device.rendered,3)
        before=mem.read(OUT,1024)
        for first,count in ((3,1),(2,2),(0,4)):
            self.assertEqual(read(first,count,OUT),0)
        self.assertEqual(mem.read(OUT,1024),before)

    def test_qword_absolute_positions_and_backward_clock(self):
        device,clock,mem,api=self.make()
        end=(1<<32)+123
        clock.set_frames(end)
        get,read=api["audio.dll",RANGE],api["audio.dll",READ]
        self.assertEqual(get(OUT,16),1)
        self.assertEqual(mem.read(OUT,16),struct.pack("<QQ",end-MAX_CAPTURE_FRAMES,end))
        self.assertEqual(read(end-3,3,OUT+16),1)
        self.assertEqual(mem.read(OUT+16,12),bytes(12))
        self.assertEqual(read(120,1,OUT+32),0)  # low DWORD is stale, never wrapped
        clock.set_frames(1)
        self.assertEqual(get(OUT,16),1)
        self.assertEqual(mem.read(OUT,16),struct.pack("<QQ",end-MAX_CAPTURE_FRAMES,end))
        self.assertEqual(device.frames_rendered(),end)


def guest():
    names=("CreateVoice","SubmitBuffer",RANGE,READ)
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(i):rel("ff 15",0x2200+8*i)
    def save(i):rel("89 05",0x3180+4*i)
    call(0);emit("89 c1");rel("48 8d 15",0x3100)
    emit("41 b8 03 00 00 00 45 31 c9");call(1);save(0)
    emit("b9 00 04 00 00 ff c9 75 fc")
    rel("48 8d 0d",0x3140);emit("ba 10 00 00 00");call(2);save(1)
    emit("31 c9 ba 08 00 00 00");rel("4c 8d 05",0x3150);call(3);save(2)
    emit("31 c9 ba 08 00 00 00");rel("4c 8d 05",0x31a0);call(3);save(3)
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
    data[0xb00:0xb0c]=pcm([(1,-1),(32767,-32768),(-100,150)])
    return parse_pe(data)


class CaptureRangeGuestTests(unittest.TestCase):
    def test_authored_guest_reads_same_retained_bytes_twice(self):
        image=guest()
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,return_from_entry=True)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,audio=True,
                              services=audio_service_placeholders(),backend=backend)
            try:
                cpu.run(10000)
                self.assertEqual(struct.unpack("<4I",cpu.memory.read(IMAGE_BASE+0x3180,16)),
                                 (1,1,1,1))
                first,end=struct.unpack("<QQ",cpu.memory.read(IMAGE_BASE+0x3140,16))
                self.assertEqual(first,0)
                self.assertGreaterEqual(end,8)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3150,32),
                                 cpu.audio.capture_pcm()[:32])
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x31a0,32),
                                 cpu.audio.capture_pcm()[:32])
                self.assertEqual([frame for frame in frames_of(cpu.audio) if frame!=(0,0)],
                                 [(1,-1),(32767,-32768),(-100,150)])
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
