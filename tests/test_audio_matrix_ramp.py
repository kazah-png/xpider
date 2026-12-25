"""Exact numerical mixer fixtures for signed stereo matrix automation."""

from fractions import Fraction
import random
import struct
import unittest
from unittest.mock import patch

from pe_loader import parse_pe
from tests.test_audio import Clock, constant_pcm, frames_of
from tests.test_audio_matrix import IDENTITY, U, SRC, OUT, nearest, route, clip
from tests.test_audio_ramp import gain
from tests.test_tls import build_image
from xpider_emu import codegen
from xpider_emu.audio import AudioDevice, audio_services, audio_service_placeholders
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

RAMP = "SetVoiceOutputMatrixRamp"
SET = "SetVoiceOutputMatrix"
GET = "GetVoiceOutputMatrix"
TARGET = (0, U, -U, 0)
LIMIT = 480000


def matrix_at(start, target, tick, duration):
    ratio = Fraction(min(duration, tick), duration)
    return tuple(nearest(a+(b-a)*ratio) for a,b in zip(start,target))


class MatrixRampTests(unittest.TestCase):
    def make(self):
        clock = Clock()
        device = AudioDevice(clock)
        return device, clock, device.create_voice()

    def test_seeded_two_voice_automation_against_rational_model(self):
        rng = random.Random(27317)
        device, clock, h = self.make()
        second = device.create_voice()
        expected = []
        edge = (-U, -U+1, -32768, -1, 0, 1, 32768, U-1, U)
        for batch in range(64):
            outputs = []
            for handle in (h, second):
                start, target = (tuple(rng.choice(edge) if batch%2 else rng.randint(-U,U)
                                       for _ in range(4)) for _ in range(2))
                duration = rng.randrange(1, 24)
                master, end_master = (rng.randrange(U+1) for _ in range(2))
                channels = tuple(rng.randrange(U+1) for _ in range(2))
                end_channels = tuple(rng.randrange(U+1) for _ in range(2))
                master_time, channel_time = rng.randrange(1, 24), rng.randrange(1, 24)
                pcm = [tuple(rng.randrange(-32768, 32768) for _ in range(2)) for _ in range(16)]
                self.assertTrue(device.set_output_matrix(handle, start))
                self.assertTrue(device.set_output_matrix_ramp(handle, target, duration))
                self.assertTrue(device.set_volume(handle, master))
                self.assertTrue(device.set_volume_ramp(handle, end_master, master_time))
                self.assertTrue(device.set_channel_volumes(handle, *channels))
                self.assertTrue(device.set_channel_volume_ramp(handle, *end_channels, channel_time))
                self.assertTrue(device.submit(handle, b"".join(struct.pack("<hh", *f) for f in pcm), 16))
                outputs.append([route(frame, matrix_at(start, target, n, duration),
                                      gain(master,end_master,n,master_time),
                                      tuple(gain(a,b,n,channel_time) for a,b in zip(channels,end_channels)))
                                for n,frame in enumerate(pcm)])
            expected.extend(tuple(clip(a+b) for a,b in zip(x,y)) for x,y in zip(*outputs))
            clock.set_frames((batch+1)*16)
            device.sync()
        self.assertEqual(frames_of(device), expected)
        self.assertEqual(device.state(h).completed_buffers, 64)
        self.assertEqual(device.state(second).consumed_frames, 1024)

    def test_signed_half_ties_retarget_and_cancel_exactly(self):
        device, clock, h = self.make()
        zero = (0,0,0,0)
        end = (-1,1,-2,2)
        self.assertTrue(device.set_output_matrix(h, zero))
        self.assertTrue(device.set_output_matrix_ramp(h, end, 2))
        clock.set_frames(1)
        self.assertEqual(device.get_output_matrix(h), (-1,1,-1,1))
        # The new endpoints are the actual quantized boundary, not the
        # initial endpoints or the old target.
        new = (0,0,3,-3)
        self.assertTrue(device.set_output_matrix_ramp(h, new, 2))
        clock.set_frames(2)
        self.assertEqual(device.get_output_matrix(h), (-1,1,1,-1))
        clock.set_frames(3)
        self.assertEqual(device.get_output_matrix(h), new)
        self.assertIsNone(device.voices[h].output_matrix_ramp)
        self.assertTrue(device.set_output_matrix_ramp(h, TARGET, 20))
        self.assertTrue(device.set_output_matrix_ramp(h, new, 5))
        self.assertIsNone(device.voices[h].output_matrix_ramp)
        self.assertTrue(device.set_output_matrix_ramp(h, TARGET, 20))
        self.assertTrue(device.set_output_matrix(h, IDENTITY))
        self.assertIsNone(device.voices[h].output_matrix_ramp)
        clock.set_frames(10)
        self.assertEqual(device.get_output_matrix(h), IDENTITY)
        self.assertTrue(device.set_output_matrix_ramp(h, TARGET, 0))
        self.assertEqual(device.get_output_matrix(h), TARGET)

    def test_retarget_changes_no_master_and_channel_envelope(self):
        device, clock, h = self.make()
        device.submit(h, constant_pcm(1, 12000, -7000), 1, loop=True)
        device.set_output_matrix_ramp(h, TARGET, 9)
        device.set_volume_ramp(h, 30000, 13)
        device.set_channel_volume_ramp(h, 10000, 45000, 11)
        clock.set_frames(3)
        target2 = (U, -U, U//2, 0)
        self.assertTrue(device.set_output_matrix_ramp(h, target2, 5))
        midpoint = matrix_at(IDENTITY,TARGET,3,9)
        self.assertEqual(device.get_output_matrix(h), midpoint)
        clock.set_frames(6)
        self.assertTrue(device.set_output_matrix(h, IDENTITY))
        self.assertIsNotNone(device.voices[h].volume_ramp)
        self.assertIsNotNone(device.voices[h].channel_volume_ramp)
        clock.set_frames(14)
        device.sync()
        expected = []
        for n in range(14):
            matrix = (matrix_at(IDENTITY,TARGET,n,9) if n<3 else
                      matrix_at(midpoint,target2,n-3,5) if n<6 else IDENTITY)
            expected.append(route((12000,-7000),matrix,gain(U,30000,n,13),
                                  (gain(U,10000,n,11),gain(U,45000,n,11))))
        self.assertEqual(frames_of(device), expected)

    def test_idle_delay_pause_queue_stop_and_handle_reuse(self):
        device, clock, h = self.make()
        coefficients = list(TARGET)
        self.assertTrue(device.set_output_matrix_ramp(h, coefficients, 8))
        coefficients[1] = 0  # target was snapshotted
        clock.set_frames(2)
        device.submit(h, struct.pack("<h", 1000), 1, channels=1, tag=11)
        device.queue(h, constant_pcm(1, 2000, -500), 1, tag=12)
        device.set_start_delay(h, 1)
        clock.set_frames(4)
        device.set_paused(h, True)
        clock.set_frames(5)
        device.set_paused(h, False)
        clock.set_frames(6)
        device.stop_voice(h)
        clock.set_frames(8)
        device.sync()
        self.assertEqual(frames_of(device),
                         [(0,0)]*3+[route((1000,1000),matrix_at(IDENTITY,TARGET,3,8),U,(U,U)),
                                     (0,0),route((2000,-500),matrix_at(IDENTITY,TARGET,5,8),U,(U,U)),
                                     (0,0),(0,0)])
        self.assertEqual(device.completions(h), ((1,11,4,1),(2,12,6,2)))
        self.assertEqual(device.get_output_matrix(h), TARGET)
        self.assertIsNone(device.voices[h].output_matrix_ramp)
        self.assertTrue(device.set_output_matrix_ramp(h, IDENTITY, 100))
        self.assertTrue(device.release_voice(h))
        self.assertEqual(device.create_voice(), h)
        self.assertEqual(device.get_output_matrix(h), IDENTITY)
        self.assertIsNone(device.voices[h].output_matrix_ramp)

    def test_bulk_capture_skip_and_partitioning_preserve_original_endpoints(self):
        target = (-U, U-1, -3177, U//3)
        frame = (23123, -17001)
        with patch("xpider_emu.audio.MAX_CAPTURE_FRAMES", 64):
            bulk, clock, h = self.make()
            stepped, clock2, other = self.make()
            for device, handle in ((bulk,h),(stepped,other)):
                self.assertTrue(device.submit(handle,constant_pcm(1,*frame),1,loop=True))
                self.assertTrue(device.set_output_matrix_ramp(handle,target,211))
            clock.set_frames(257)
            bulk.sync()
            for n in range(1,258):
                clock2.set_frames(n)
                stepped.sync()
            expected = [tuple(clip(v) for v in route(frame,matrix_at(IDENTITY,target,n,211),U,(U,U)))
                        for n in range(257-64,257)]
            self.assertEqual(frames_of(bulk), expected)
            self.assertEqual(frames_of(stepped), expected)
            self.assertEqual(bulk.state(h), stepped.state(other))
            self.assertEqual(bulk.get_output_matrix(h), target)

            # A maximum-duration envelope can jump over almost its whole
            # extent without accumulating rounding or iterating source frames.
            self.assertTrue(bulk.set_output_matrix(h,IDENTITY))
            self.assertTrue(bulk.set_output_matrix_ramp(h,target,LIMIT))
            clock.set_frames(257+LIMIT+1)
            bulk.sync()
            expected = [tuple(clip(v) for v in route(frame,matrix_at(IDENTITY,target,n,LIMIT),U,(U,U)))
                        for n in range(LIMIT+1-64,LIMIT+1)]
            self.assertEqual(frames_of(bulk),expected)
            self.assertEqual(bulk.get_output_matrix(h),target)
            self.assertEqual(bulk.state(h).consumed_frames,257+LIMIT+1)

    def test_checked_guest_ramp_record_and_no_invalid_sync(self):
        device, clock, h = self.make()
        mem = Memory()
        mem.map(SRC,32,"rw")
        mem.map(OUT,32,"rw",b"!"*32)
        mem.map(OUT+64,16,"r",b"!"*16)
        callbacks = audio_services(device,mem)
        call = callbacks["audio.dll",RAMP]
        get = callbacks["audio.dll",GET]
        self.assertIn(("audio.dll",RAMP),audio_service_placeholders())
        mem.write(SRC+16,struct.pack("<4i",*TARGET))
        device.submit(h,constant_pcm(1,1000,-1000),1,loop=True)
        device.set_output_matrix_ramp(h,(U,0,0,0),10)
        old_ramp = device.voices[h].output_matrix_ramp
        clock.set_frames(3)
        for args in ((99,SRC,16,5),(True,SRC,16,5),(h,0,16,5),(h,SRC+17,16,5),
                     (h,SRC,15,5),(h,SRC,16.0,5),(h,SRC,16,LIMIT+1),
                     (h,SRC,16,(1<<32)|LIMIT+1),(h,SRC,16,-1),(h,SRC,16,True),
                     (h,SRC,16,1<<64)):
            self.assertEqual(call(*args),0)
        mem.write(SRC,struct.pack("<4i",-U-1,0,0,0))
        self.assertEqual(call(h,SRC,16,5),0)
        for args in ((h,(U+1,0,0,0),5),(h,(True,0,0,0),5),(h,TARGET,-1),
                     (h,TARGET,True),(h,(0,0,0),0)):
            self.assertFalse(device.set_output_matrix_ramp(*args))
        self.assertEqual(get(h,OUT+64,16),0)
        self.assertEqual(device.rendered,0)
        self.assertEqual(device.voices[h].output_matrix_ramp,old_ramp)
        self.assertEqual(device.voices[h].output_matrix,IDENTITY)
        self.assertEqual(mem.read(OUT,32),b"!"*32)
        self.assertEqual(call(h,SRC+16,(123<<32)|16,(456<<32)|4),1)
        self.assertEqual(device.rendered,3)
        start = matrix_at(IDENTITY,(U,0,0,0),3,10)
        self.assertEqual(device.get_output_matrix(h),start)
        mem.write(SRC+16,bytes(16))
        clock.set_frames(5)
        self.assertEqual(get(h,OUT+16,16),1)
        self.assertEqual(mem.read(OUT,32),b"!"*16+struct.pack("<4i",*matrix_at(start,TARGET,2,4)))
        clock.set_frames(7)
        self.assertEqual(device.get_output_matrix(h),TARGET)


def guest():
    names = ("CreateVoice", "SubmitBuffer", RAMP, GET)
    iat = {name: 0x20c0+i*8 for i,name in enumerate(names)}
    code = bytearray.fromhex("48 83 ec 28")

    def emit(s): code.extend(bytes.fromhex(s))

    def rel(s,target):
        emit(s)
        code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))

    rel("ff 15",iat["CreateVoice"]); emit("89 c6")
    # Submit the numerical PCM first; the ramp is installed before the
    # first output frame. The guest exercises all four Win64 arguments.
    for symbol,pointer,count,frames,result in (("SubmitBuffer",0x3120,5,0,0x3170),
                                                 (RAMP,0x3100,(1<<32)|16,(2<<32)|4,0x3174)):
        emit("89 f1"); rel("48 8d 15",pointer)
        emit("49 b8"); code.extend(struct.pack("<Q",count))
        emit("49 b9"); code.extend(struct.pack("<Q",frames))
        rel("ff 15",iat[symbol]); rel("89 05",result)
    emit("b9 00 04 00 00 ff c9 75 fc")
    emit("89 f1"); rel("48 8d 15",0x3110); emit("41 b8 10 00 00 00")
    rel("ff 15",iat[GET]); rel("89 05",0x3178)
    emit("48 83 c4 28 31 c0 c3")
    data = build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2100,0x20c0)
    data[0x500:0x50a] = b"audio.dll\0"
    for i,name in enumerate(names):
        rva=0x2120+0x40*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4c0+i*8,rva)
        raw=b"\0\0"+name.encode("ascii")+b"\0"
        at=0x400+rva-0x2000
        data[at:at+len(raw)]=raw
    data[0xb00:0xb10]=struct.pack("<4i",*TARGET)
    data[0xb20:0xb34]=constant_pcm(5,8000,-12000)
    return parse_pe(data)


class MatrixRampGuestTests(unittest.TestCase):
    def test_actual_win64_ramp_and_matrix_query_all_engines(self):
        image=guest()
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,return_from_entry=True)
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            with self.subTest(backend=backend):
                cpu=create_pe_cpu(image,return_from_entry=True,audio=True,backend=backend,
                                  services=audio_service_placeholders())
                try:
                    cpu.run(10000); cpu.audio.sync()
                    self.assertEqual(struct.unpack("<3I",cpu.memory.read(image.image_base+0x3170,12)),
                                     (1,1,1))
                    self.assertEqual(cpu.memory.read(image.image_base+0x3110,16),struct.pack("<4i",*TARGET))
                    expected=[route((8000,-12000),matrix_at(IDENTITY,TARGET,n,4),U,(U,U))
                              for n in range(5)]
                    self.assertEqual([f for f in frames_of(cpu.audio) if f!=(0,0)],expected)
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()
