"""One source timeline with independent numeric stereo auxiliary sends."""
from fractions import Fraction
import random
import struct
import unittest
from unittest.mock import patch

from pe_loader import parse_pe
from tests.test_audio import Clock, frames_of, constant_pcm
from tests.test_audio_mix_buses import clamp, rounded, scaled
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image, IMAGE_BASE
from xpider_emu.audio import AudioDevice, audio_services, audio_service_placeholders
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

U = 65536
OUT = 0x10000
HIGH = 0xfacebeef00000000
MAX = (1 << 64) - 1
SET, GET = "SetVoiceAuxSends", "GetVoiceAuxSendState"


def transformed(pair, matrix, gain, channels=(U, U)):
    return tuple(rounded(Fraction((pair[0]*matrix[i*2] + pair[1]*matrix[i*2+1])
                                  * gain * channels[i], U**3)) for i in range(2))


class AuxSendTests(unittest.TestCase):
    def make(self):
        c = Clock()
        d = AudioDevice(c)
        m = Memory()
        m.map(OUT, 512, "rw", b"!"*512)
        api = audio_services(d, m)
        return d, c, m, lambda name, *args: api["audio.dll", name](*args)

    def test_seeded_fanout_ledger_with_independent_stages(self):
        d,c,m,call = self.make()
        rng = random.Random(0x5EED)
        samples = [(30001,-30001), (32767,-32768), (-32768,32767),
                   (3,-1), (-20001,21003), (19011,-18017)]
        handles = [d.create_voice() for _ in samples]
        matrices = [(0,-U,U,0), (U,0,0,U), (U,U,U,-U), (U,0,0,U),
                    (-U,0,0,-U), (U,30000,-20000,U)]
        gains = [rng.randrange(U+1) for _ in handles]
        channels = [(rng.randrange(U+1),rng.randrange(U+1)) for _ in handles]
        primaries = [0]*len(handles)
        sends = [(0,)*4 for _ in handles]
        bm = [(U,U,U,-U), (U,0,0,U), (0,-U,U,0), (-U,0,0,-U)]
        bg = [U,32768,49153,31337]
        dm = (U,49153,-40001,U)
        dg = 50001
        for i,h in enumerate(handles):
            d.submit(h,constant_pcm(1,*samples[i]),1,loop=True)
            d.set_output_matrix(h,matrices[i])
            d.set_volume(h,gains[i])
            d.set_channel_volumes(h,*channels[i])
        for bus in range(4):
            d.set_mix_bus_matrix(bus,bm[bus])
            d.set_mix_bus_volume(bus,bg[bus])
        d.set_device_matrix(dm)
        d.set_device_volume(dg)
        expected = []
        for frame in range(320):
            c.set_frames(frame)
            i = rng.randrange(len(handles))
            h = handles[i]
            if frame % 5 == 0:
                primaries[i] = rng.randrange(4)
                sends[i] = (0,)*4
                self.assertEqual(call("SetVoiceBus",h,primaries[i]),1)
            else:
                send = tuple(0 if b == primaries[i] else rng.choice(
                    (0,1,32768,65535,U,rng.randrange(U+1))) for b in range(4))
                m.write(OUT+1,struct.pack("<4I",*send))
                self.assertEqual(call(SET,h,OUT+1,HIGH|16),1)
                sends[i] = send
            # All snapshots share the one boundary and count connected
            # voices, even when effective audio gain happens to be zero.
            for j,h2 in enumerate(handles):
                self.assertEqual(call(GET,h2,OUT+64,HIGH|32),1)
                self.assertEqual(struct.unpack("<Q6I",m.read(OUT+64,32)),
                                 (frame,primaries[j],0,*sends[j]))
            for bus in range(4):
                count = sum(p == bus or ss[bus] != 0 for p,ss in zip(primaries,sends))
                self.assertEqual(d.mix_bus_state(bus).voices,count)
                self.assertEqual(d.mix_bus_automation_state(bus).voices,count)
            accum = [[0,0] for _ in range(4)]
            for j,pair in enumerate(samples):
                routed = transformed(pair,matrices[j],gains[j],channels[j])
                for bus in range(4):
                    send = U if bus == primaries[j] else sends[j][bus]
                    for ch in range(2):
                        accum[bus][ch] += scaled(routed[ch],send)
            mixed = [transformed(pair,matrix,gain) for pair,matrix,gain in zip(accum,bm,bg)]
            final = transformed(tuple(sum(x[ch] for x in mixed) for ch in range(2)),dm,dg)
            expected.append(tuple(map(clamp,final)))
        c.set_frames(320)
        d.sync()
        self.assertEqual(frames_of(d),expected)
        self.assertEqual([d.state(h).consumed_frames for h in handles],[320]*len(handles))

    def test_queue_pause_delay_and_release_do_not_duplicate_source_events(self):
        d,c,m,call = self.make()
        h = d.create_voice()
        d.submit(h,constant_pcm(2,10001,-10001),2,tag=7)
        d.queue(h,constant_pcm(3,12000,-12000),3,tag=8)
        d.set_voice_aux_sends(h,(0,32768,16384,0))
        c.set_frames(1)
        d.set_paused(h,True)
        c.set_frames(3)
        d.set_paused(h,False)
        d.set_start_delay(h,1)
        c.set_frames(5)
        self.assertEqual(d.state(h).consumed_frames,2)
        self.assertEqual(d.completions(h),((1,7,5,2),))
        self.assertEqual(frames_of(d),[(17502,-17502)]+[(0,0)]*3+[(17502,-17502)])
        self.assertEqual(d.voice_aux_send_state(h).gains,(0,32768,16384,0))
        # Moving the primary resets the old auxiliary vector even if the
        # primary index is unchanged; old frames retain their previous route.
        d.set_voice_bus(h,0)
        c.set_frames(8)
        self.assertEqual(d.state(h).consumed_frames,5)
        self.assertEqual(d.completions(h),((1,7,5,2),(2,8,8,5)))
        self.assertEqual(frames_of(d)[5:],[(12000,-12000)]*3)
        d.set_voice_aux_sends(h,(0,U,0,U))
        d.stop_voice(h)
        self.assertEqual(d.voice_aux_send_state(h).gains,(0,U,0,U))
        self.assertEqual([d.mix_bus_state(b).voices for b in range(4)],[1,1,0,1])
        d.release_voice(h)
        h2=d.create_voice()
        self.assertEqual(h,h2)
        self.assertEqual(d.voice_aux_send_state(h2).gains,(0,)*4)
        self.assertEqual([d.mix_bus_state(b).voices for b in range(4)],[1,0,0,0])

    def test_bulk_capture_skip_retains_fanout_and_independent_bus_ramp(self):
        end=110000
        def run(bulk):
            d,c,m,call=self.make()
            h=d.create_voice()
            d.submit(h,constant_pcm(1,10001,-10001),1,loop=True)
            self.assertTrue(d.set_voice_aux_sends(h,(0,32768,0,0)))
            d.set_mix_bus_volume_ramp(1,0,end)
            if not bulk:
                for frame in range(4096,end,4096):
                    c.set_frames(frame)
                    d.sync()
            c.set_frames(end)
            d.sync()
            self.assertEqual(d.state(h).consumed_frames,end)
            self.assertEqual(d.voice_aux_send_state(h).gains,(0,32768,0,0))
            return d.capture_pcm()
        expected=bytearray()
        for frame in range(end-96000,end):
            gain=rounded(Fraction(U*(end-frame),end))
            value=10001+scaled(5001,gain)
            expected.extend(struct.pack("<hh",value,-value))
        self.assertEqual(run(True),bytes(expected))
        self.assertEqual(run(False),bytes(expected))

    def test_invalid_span_and_gain_do_not_sync_or_mutate(self):
        d,c,m,call = self.make()
        h = d.create_voice()
        d.submit(h,constant_pcm(1,1,-1),1,loop=True)
        d.set_voice_bus(h,2)
        d.set_voice_aux_sends(h,(U,0,0,1))
        m.write(OUT,struct.pack("<4I",U,0,0,1))
        m.write(OUT+16,struct.pack("<4I",0,0,1,0))
        m.write(OUT+32,struct.pack("<4I",0,U+1,0,0))
        m.map(0x20000,8,"rw")
        m.map(0x20008,8,"rw")
        m.map(0x21000,32,"r")
        c.set_frames(4)
        with patch.object(d,"sync",wraps=d.sync) as sync:
            for ptr in (0,MAX-4,0x20000,True,[]):
                self.assertEqual(call(SET,h,ptr,16),0)
            for ptr in (0,MAX-4,0x20000,0x21000,True,[]):
                self.assertEqual(call(GET,h,ptr,32),0)
            for size in (0,15,17,True,-1,1<<64):
                self.assertEqual(call(SET,h,OUT,size),0)
            for size in (0,31,33,True,-1,1<<64):
                self.assertEqual(call(GET,h,OUT+64,size),0)
            for bad in (0,True,-1,MAX,[]):
                self.assertEqual(call(SET,bad,OUT,16),0)
                self.assertEqual(call(GET,bad,OUT+64,32),0)
            self.assertEqual(call(SET,h,OUT+16,16),0)
            self.assertEqual(call(SET,h,OUT+32,16),0)
            for vector in ((0,0,0), (0,0,True,0), (0,0,0,-1), (U+1,0,0,0)):
                self.assertFalse(d.set_voice_aux_sends(h,vector))
            self.assertEqual(sync.call_count,0)
            self.assertEqual(d.rendered,0)
            self.assertEqual(m.read(OUT+64,34),b"!"*34)
            self.assertEqual(call(GET,h,OUT+65,32),1)
            self.assertEqual(sync.call_count,1)
        self.assertEqual(m.read(OUT+64,34),
                         b"!"+struct.pack("<Q6I",4,2,0,U,0,0,1)+b"!")
        self.assertEqual(frames_of(d),[(2,-2)]*4)
        d.rendered=MAX+1
        self.assertEqual(call(GET,h,OUT+64,32),0)
        self.assertEqual(m.read(OUT+64,34),
                         b"!"+struct.pack("<Q6I",4,2,0,U,0,0,1)+b"!")


def guest():
    names=("CreateVoice","SubmitBuffer",SET,GET,"GetVoiceBus","GetMixBusState")
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(name):rel("ff 15",0x2200+8*names.index(name))
    def save(i):rel("89 05",0x3180+4*i)
    def imm(prefix,value):emit(prefix+" "+struct.pack("<I",value).hex())
    call("CreateVoice");emit("89 c6")
    emit("89 f1");rel("48 8d 15",0x3110);imm("41 b8",16);call(SET);save(0)
    emit("89 f1");rel("48 8d 15",0x3100);imm("41 b8",3);emit("45 31 c9")
    call("SubmitBuffer");save(1)
    emit("b9 00 04 00 00 ff c9 75 fc")
    emit("89 f1");rel("48 8d 15",0x3140);imm("41 b8",32);call(GET);save(2)
    emit("89 f1");call("GetVoiceBus");save(3)
    imm("b9",1);rel("48 8d 15",0x3160);imm("41 b8",24);call("GetMixBusState");save(4)
    emit("48 83 c4 28 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2100,0,0,0x2300,0x2200)
    data[0x700:0x70a]=b"audio.dll\0"
    for i,name in enumerate(names):
        rva=0x2340+0x30*i
        struct.pack_into("<Q",data,0x500+i*8,rva)
        struct.pack_into("<Q",data,0x600+i*8,rva)
        raw=b"\0\0"+name.encode()+b"\0"
        at=0x400+rva-0x2000
        data[at:at+len(raw)]=raw
    data[0xb00:0xb0c]=struct.pack("<6h",10001,-10001,1,-1,20000,-20000)
    data[0xb10:0xb20]=struct.pack("<4I",0,32768,16384,0)
    return parse_pe(data)


class AuxSendGuestTests(unittest.TestCase):
    def test_opt_in_and_named_imports_four_engines(self):
        image=guest()
        with self.assertRaises(PEExecutionError):create_pe_cpu(image,return_from_entry=True)
        for name in (SET,GET):self.assertIn(("audio.dll",name),audio_service_placeholders())
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,audio=True,
                              backend=backend,services=audio_service_placeholders())
            try:
                cpu.run(10000)
                self.assertEqual(struct.unpack("<5I",cpu.memory.read(IMAGE_BASE+0x3180,20)),
                                 (1,1,1,0,1))
                state=struct.unpack("<Q6I",cpu.memory.read(IMAGE_BASE+0x3140,32))
                self.assertEqual(state[1:],(0,0,0,32768,16384,0))
                bus=struct.unpack("<Q4I",cpu.memory.read(IMAGE_BASE+0x3160,24))
                self.assertEqual(bus[1:],(U,U,0,1))
                self.assertEqual([f for f in frames_of(cpu.audio) if f!=(0,0)],
                                 [(17502,-17502),(2,-2),(32767,-32768)])
                self.assertEqual(cpu.audio.state(1).consumed_frames,3)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
