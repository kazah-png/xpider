"""Numerical device stereo matrix tests, with no music or host audio."""
import random
import struct
import unittest
from unittest.mock import patch

from tests.test_audio import Clock, frames_of, constant_pcm
from tests.test_audio_mix_buses import Envelope, clamp
from tests.test_audio_bus_matrix import MatrixEnvelope, pair
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.audio import AudioDevice, audio_services, audio_service_placeholders
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

UNITY = 65536
MAX = (1 << 64) - 1
HIGH = 0xfacebeef00000000
IDENTITY = (UNITY, 0, 0, UNITY)
MATRIX, OUT = 0x10000, 0x11000
SIZE = 56
NAMES = ("SetDeviceMatrix", "SetDeviceMatrixRamp", "GetDeviceMatrixAutomationState")


def record(frame, gain, matrix):
    current, target, remaining = matrix.snapshot(frame)
    return struct.pack("<Q3I8iI", frame, *gain.snapshot(frame), *current, *target, remaining)


class DeviceMatrixTests(unittest.TestCase):
    def make(self):
        c = Clock(); d = AudioDevice(c); m = Memory()
        m.map(MATRIX, 64, "rw", b"!" * 64)
        m.map(OUT, 128, "rw", b"!" * 128)
        api = audio_services(d, m)
        return d, c, m, lambda name, *args: api["audio.dll", name](*args)

    def test_device_matrix_is_after_bus_sums_before_final_clipping(self):
        d, c, m, call = self.make()
        handles = [d.create_voice() for _ in range(3)]
        for h, bus, l, r in zip(handles, (0, 1, 2), (30001, 30001, -30001), (0, 0, 30001)):
            self.assertTrue(d.submit(h, constant_pcm(1, l, r), 1, loop=True))
            self.assertTrue(d.set_voice_bus(h, bus))
        # L and R are each 30001; invert and cross-mix only after the sum.
        mat = (UNITY, -UNITY, -UNITY, -UNITY)
        m.write(MATRIX, struct.pack("<4i", *mat))
        self.assertEqual(call(NAMES[0], MATRIX, HIGH | 16), 1)
        d.set_device_volume(32768)
        c.set_frames(1); d.sync()
        self.assertEqual(frames_of(d), [(0, -30001)])
        self.assertTrue(d.set_mix_bus_volume(2, 0))
        c.set_frames(2); d.sync()
        self.assertEqual(frames_of(d)[-1], (30001, -30001))
        self.assertEqual([d.state(h).consumed_frames for h in handles], [2]*3)
        # Applying half matrix then half gain would round a unit to 1;
        # one composed quarter scaling rounds to zero.
        for h in handles: d.release_voice(h)
        h = d.create_voice(); d.submit(h, constant_pcm(1, 1, -1), 1, loop=True)
        d.set_device_matrix((32768, 0, 0, 32768))
        c.set_frames(3); d.sync(); self.assertEqual(frames_of(d)[-1], (0, 0))

    def test_seeded_envelopes_and_legacy_gain_snapshot(self):
        d, c, m, call = self.make(); rng = random.Random(311226)
        h = d.create_voice(); d.submit(h, constant_pcm(1, 30001, -32768), 1, loop=True)
        gain = Envelope(); matrix = MatrixEnvelope(); frame = 0; want = []
        for _ in range(1024):
            n = frame + rng.randrange(8)
            want.extend(tuple(clamp(x) for x in pair(30001, -32768, matrix.snapshot(i)[0], gain.snapshot(i)[0]))
                        for i in range(frame, n))
            frame = n; c.set_frames(frame)
            duration = rng.randrange(32)
            if rng.randrange(2):
                target = rng.randrange(UNITY + 1)
                self.assertTrue(d.set_device_volume_ramp(target, duration)); gain.set(frame, target, duration)
            else:
                target = tuple(rng.randrange(-UNITY, UNITY + 1) for _ in range(4))
                if rng.randrange(8) == 0: target = matrix.snapshot(frame)[0]
                m.write(MATRIX, struct.pack("<4i", *target))
                self.assertEqual(call(NAMES[1], MATRIX, HIGH | 16, HIGH | duration), 1)
                matrix.set(frame, target, duration)
            self.assertEqual(call(NAMES[2], OUT, HIGH | SIZE), 1)
            self.assertEqual(m.read(OUT, SIZE), record(frame, gain, matrix))
            self.assertEqual(call("GetDeviceAutomationState", OUT + 64, 24), 1)
            self.assertEqual(m.read(OUT + 64, 24), struct.pack("<Q4I", frame, *gain.snapshot(frame), 0))
        self.assertEqual(frames_of(d), want); self.assertEqual(d.state(h).consumed_frames, frame)

    def test_bulk_skip_silent_and_active_envelopes(self):
        end = 100001; target = (-UNITY, 3, 5, UNITY)
        gain = Envelope(); gain.set(0, 123, 100000)
        matrix = MatrixEnvelope(); matrix.set(0, target, 100000)
        want = b"".join(struct.pack("<hh", *(clamp(x) for x in pair(30001, -30003, matrix.snapshot(i)[0], gain.snapshot(i)[0])))
                        for i in range(end-96000, end))
        for bulk in (True, False):
            d, c, m, call = self.make(); h = d.create_voice()
            d.submit(h, constant_pcm(1, 30001, -30003), 1, loop=True)
            d.set_device_volume_ramp(123, 100000); d.set_device_matrix_ramp(target, 100000)
            if not bulk:
                for i in range(4096, end, 4096): c.set_frames(i); d.sync()
            c.set_frames(end); d.sync(); self.assertEqual(d.capture_pcm(), want)
            self.assertEqual(d.state(h).consumed_frames, end)
            d.release_voice(h); self.assertTrue(d.set_device_matrix_ramp(IDENTITY, 5))
            c.set_frames(end + 5); d.sync()
            self.assertEqual(d.device_matrix_automation_state().matrix.current, IDENTITY)
            self.assertEqual(d.device_matrix_automation_state().matrix.remaining, 0)

    def test_bad_arguments_are_atomic_before_sync(self):
        d, c, m, call = self.make(); c.set_frames(3)
        m.map(0x20000, 8, "rw", b"!"*8); m.map(0x20008, 48, "rw", b"!"*48)
        m.map(0x21000, SIZE, "r", b"!"*SIZE); m.map(0x22000, 16, "x", b"!"*16)
        m.write(MATRIX, struct.pack("<4i", *IDENTITY))
        with patch.object(d, "sync", wraps=d.sync) as sync:
            for ptr in (0,-1,True,MAX-7,0x20000,0x22000,[]): self.assertEqual(call(NAMES[0],ptr,16),0)
            for size in (0,15,17,True,-1,1<<64): self.assertEqual(call(NAMES[1],MATRIX,size,3),0)
            for duration in (480001,True,-1,1<<64,[]): self.assertEqual(call(NAMES[1],MATRIX,16,duration),0)
            m.write(MATRIX, struct.pack("<4i", UNITY+1, 0, 0, UNITY)); self.assertEqual(call(NAMES[0],MATRIX,16),0)
            for ptr in (0,-1,MAX-10,0x20000,0x21000,True,[]): self.assertEqual(call(NAMES[2],ptr,SIZE),0)
            for size in (0,SIZE-1,SIZE+1,True,1<<64,-1): self.assertEqual(call(NAMES[2],OUT,size),0)
            self.assertEqual(sync.call_count,0); self.assertEqual(d.rendered,0)
            self.assertEqual(m.read(OUT,SIZE+2),b"!"*(SIZE+2))
            self.assertEqual(call(NAMES[2],OUT+1,HIGH|SIZE),1); self.assertEqual(sync.call_count,1)
        self.assertEqual(m.read(OUT,SIZE+2),b"!"+record(3,Envelope(),MatrixEnvelope())+b"!")
        d.rendered=MAX+1; self.assertEqual(call(NAMES[2],OUT,SIZE),0)


class DeviceMatrixGuestTests(unittest.TestCase):
    def test_repeated_named_imports_four_engines(self):
        code=bytearray.fromhex("48 83 ec 28")
        def rel(op,target):
            code.extend(bytes.fromhex(op)); code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))
        def emit(s): code.extend(bytes.fromhex(s))
        for i in range(2):
            rel("48 8d 0d",0x3000+i*16); emit("ba 10 00 00 00"); rel("ff 15",0x2200+i*0x40); rel("89 05",0x31c0+i*12)
            rel("48 8d 0d",0x3020+i*16); emit("ba 10 00 00 00 45 31 c0"); rel("ff 15",0x2208+i*0x40); rel("89 05",0x31c4+i*12)
            rel("48 8d 0d",0x3100+i*SIZE); emit("ba 38 00 00 00"); rel("ff 15",0x2210+i*0x40); rel("89 05",0x31c8+i*12)
        emit("48 83 c4 28 31 c0 c3")
        image,_=fixture("audio.dll",NAMES,bytes(code))
        with self.assertRaises(PEExecutionError): create_pe_cpu(image)
        mats=((0,UNITY,-UNITY,0),(-UNITY,3,7,UNITY))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,audio=True,backend=backend,services=audio_service_placeholders())
            try:
                cpu.memory.write(IMAGE_BASE+0x3000,struct.pack("<8i",*IDENTITY,*IDENTITY))
                cpu.memory.write(IMAGE_BASE+0x3020,struct.pack("<8i",*mats[0],*mats[1]))
                cpu.run(1000)
                self.assertEqual(struct.unpack("<6I",cpu.memory.read(IMAGE_BASE+0x31c0,24)),(1,)*6)
                for i,mat in enumerate(mats):
                    raw=struct.unpack("<Q3I8iI",cpu.memory.read(IMAGE_BASE+0x3100+i*SIZE,SIZE))
                    self.assertEqual(raw[1:],(UNITY,UNITY,0,*mat,*mat,0))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
