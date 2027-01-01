"""Independent output-clock gain envelopes for the synthetic auxiliary routes."""
from fractions import Fraction
import random
import struct
import unittest
from unittest.mock import patch

from tests.test_audio import frames_of, constant_pcm, Clock
from tests.test_audio_mix_buses import clamp, rounded, scaled
from tests.test_audio_aux_sends import transformed
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.audio import (AudioDevice, audio_services, audio_service_placeholders,
                             MAX_VOLUME_RAMP_FRAMES, MAX_CAPTURE_FRAMES)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

U=65536
MAX=(1<<64)-1
HIGH=0xfedcba9800000000
SET,GET="SetVoiceAuxSendRamps","GetVoiceAuxSendAutomationState"
OUT=0x10000


def projection(ramp, frame):
    start,target,duration,begin=ramp
    elapsed=min(duration,max(0,frame-begin))
    return (target if not duration else
            rounded(Fraction(start*(duration-elapsed)+target*elapsed,duration)))


class AuxSendRamps(unittest.TestCase):
    def make(self):
        c=Clock()
        d=AudioDevice(c)
        m=Memory()
        m.map(OUT,512,"rw",b"!"*512)
        api=audio_services(d,m)
        return d,c,m,lambda name,*args:api["audio.dll",name](*args)

    def test_seeded_independent_route_ledger(self):
        d,c,m,call=self.make()
        rng=random.Random(31014)
        samples=[(10001,-15003),(20017,-23017),(-17011,22013),(3,-1)]
        handles=[d.create_voice() for _ in samples]
        primaries=[0,1,2,3]
        stages=[(U,0,0,U),(0,-U,U,0),(U,32768,-U,U),(-U,0,0,-U)]
        bus_gains=[U,32768,24577,65535]
        ramps=[[(0,0,0,0)]*4 for _ in handles]
        for j,h in enumerate(handles):
            d.set_voice_bus(h,primaries[j])
            d.submit(h,constant_pcm(1,*samples[j]),1,loop=True)
        for bus in range(4):
            d.set_mix_bus_matrix(bus,stages[bus])
            d.set_mix_bus_volume(bus,bus_gains[bus])
        expected=[]
        for frame in range(512):
            c.set_frames(frame)
            j=rng.randrange(4)
            h=handles[j]
            current=[projection(r,frame) for r in ramps[j]]
            if frame%19==0:
                primaries[j]=rng.randrange(4)
                self.assertEqual(call("SetVoiceBus",h,primaries[j]),1)
                ramps[j]=[(0,0,0,frame)]*4
            elif frame%11==0:
                target=tuple(0 if i==primaries[j] else rng.randrange(U+1) for i in range(4))
                self.assertTrue(d.set_voice_aux_sends(h,target))
                ramps[j]=[(t,t,0,frame) for t in target]
            else:
                target=tuple(0 if i==primaries[j] else rng.choice((0,1,U,32768,rng.randrange(U+1)))
                             for i in range(4))
                durations=tuple(0 if i==primaries[j] else rng.randrange(1,97) for i in range(4))
                m.write(OUT+1,struct.pack("<8I",*target,*durations))
                self.assertEqual(call(SET,h,OUT+1,HIGH|32),1)
                ramps[j]=[(a,t,n if a!=t else 0,frame) for a,t,n in zip(current,target,durations)]
            bus_sums=[[0,0] for _ in range(4)]
            counts=[0]*4
            for j,h in enumerate(handles):
                current=tuple(projection(r,frame) for r in ramps[j])
                targets=tuple(r[1] for r in ramps[j])
                remaining=tuple(max(0,r[2]-(frame-r[3])) for r in ramps[j])
                self.assertEqual(call(GET,h,OUT+65,HIGH|64),1)
                self.assertEqual(m.read(OUT+64,66),b"!"+struct.pack(
                    "<Q14I",frame,primaries[j],0,*current,*targets,*remaining)+b"!")
                self.assertEqual(d.voice_aux_send_state(h).gains,current)
                for bus in range(4):
                    gain=U if bus==primaries[j] else current[bus]
                    counts[bus]+=bool(gain)
                    for ch in range(2):
                        bus_sums[bus][ch]+=scaled(samples[j][ch],gain)
            self.assertEqual([d.mix_bus_state(b).voices for b in range(4)],counts)
            cooked=[transformed(pair,mat,vol) for pair,mat,vol in zip(bus_sums,stages,bus_gains)]
            expected.append(tuple(clamp(sum(x[ch] for x in cooked)) for ch in range(2)))
        c.set_frames(512)
        d.sync()
        self.assertEqual(frames_of(d),expected)
        self.assertEqual([d.state(h).consumed_frames for h in handles],[512]*4)

    def test_delay_pause_stop_and_exact_completion_timeline(self):
        d,c,m,call=self.make()
        h=d.create_voice()
        d.submit(h,constant_pcm(2,10001,-10001),2,tag=7)
        d.queue(h,constant_pcm(3,12000,-12000),3,tag=8)
        d.set_voice_aux_send_ramps(h,(0,U,32768,U),(0,4,8,2))
        c.set_frames(1)
        d.set_paused(h,True)
        c.set_frames(3)
        d.set_paused(h,False)
        d.set_start_delay(h,1)
        c.set_frames(5)
        self.assertEqual(d.state(h).consumed_frames,2)
        self.assertEqual(d.completions(h),((1,7,5,2),))
        self.assertEqual(d.voice_aux_send_automation_state(h).current,(0,U,20480,U))
        self.assertEqual(d.voice_aux_send_automation_state(h).remaining,(0,0,3,0))
        c.set_frames(8)
        self.assertEqual(d.completions(h),((1,7,5,2),(2,8,8,5)))
        self.assertEqual(d.state(h).consumed_frames,5)
        expected=[]
        for f in range(8):
            sample=10001 if f in (0,4) else 12000 if f>=5 else 0
            gains=(U,projection((0,U,4,0),f),projection((0,32768,8,0),f),
                   projection((0,U,2,0),f))
            n=sum(scaled(sample,g) for g in gains)
            expected.append((clamp(n),clamp(-n)))
        self.assertEqual(frames_of(d),expected)
        self.assertTrue(d.set_voice_aux_send_ramps(h,(0,0,U,0),(0,4,8,2)))
        d.stop_voice(h)
        c.set_frames(10)
        state=d.voice_aux_send_automation_state(h)
        self.assertEqual((state.current,state.remaining),((0,U//2,40960,0),(0,2,6,0)))
        self.assertTrue(d.set_voice_bus(h,0))
        self.assertEqual(d.voice_aux_send_automation_state(h).remaining,(0,)*4)
        self.assertEqual(d.voice_aux_send_state(h).gains,(0,)*4)
        self.assertTrue(d.set_voice_aux_send_ramps(h,(0,U,0,0),(0,100,0,0)))
        d.release_voice(h)
        h2=d.create_voice()
        state=d.voice_aux_send_automation_state(h2)
        self.assertEqual((state.current,state.target,state.remaining),((0,)*4,)*3)

    def test_bulk_skip_matches_chunking_and_full_retained_reference(self):
        end=110000
        def run(bulk):
            d,c,m,call=self.make()
            h=d.create_voice()
            d.submit(h,constant_pcm(1,10001,-10001),1,loop=True)
            d.set_voice_aux_send_ramps(h,(0,U,32768,0),(0,160000,32000,0))
            d.set_mix_bus_volume_ramp(1,32768,end)
            if not bulk:
                for f in range(4096,end,4096):
                    c.set_frames(f)
                    d.sync()
            c.set_frames(end)
            d.sync()
            self.assertEqual(d.state(h).consumed_frames,end)
            state=d.voice_aux_send_automation_state(h)
            self.assertEqual(state.current,(0,45056,32768,0))
            self.assertEqual(state.remaining,(0,50000,0,0))
            return d.capture_pcm()
        expected=bytearray()
        for f in range(end-MAX_CAPTURE_FRAMES,end):
            first=projection((0,U,160000,0),f)
            second=projection((0,32768,32000,0),f)
            gain=projection((U,32768,end,0),f)
            n=10001+scaled(scaled(10001,first),gain)+scaled(10001,second)
            expected.extend(struct.pack("<hh",clamp(n),clamp(-n)))
        self.assertEqual(run(True),bytes(expected))
        self.assertEqual(run(False),bytes(expected))

    def test_checked_spans_and_joint_rejection_before_sync(self):
        d,c,m,call=self.make()
        h=d.create_voice()
        d.set_voice_bus(h,2)
        d.set_voice_aux_send_ramps(h,(U,1,0,0),(9,2,0,0))
        valid=(U,0,0,0,12,0,0,0)
        m.write(OUT,struct.pack("<8I",*valid))
        for i,bad in enumerate(((0,0,1,0,0,0,0,0),(0,0,0,0,0,0,1,0),
                                (U+1,0,0,0,0,0,0,0),
                                (0,0,0,0,MAX_VOLUME_RAMP_FRAMES+1,0,0,0)),1):
            m.write(OUT+32*i,struct.pack("<8I",*bad))
        m.map(0x20000,16,"rw")
        m.map(0x20010,16,"rw")
        m.map(0x21000,64,"r")
        c.set_frames(4)
        with patch.object(d,"sync",wraps=d.sync) as sync:
            for i in range(1,5):self.assertEqual(call(SET,h,OUT+32*i,32),0)
            for ptr in (0,MAX-15,0x20000,True,[]):
                self.assertEqual(call(SET,h,ptr,32),0)
            for ptr in (0,MAX-15,0x20000,0x21000,True,[]):
                self.assertEqual(call(GET,h,ptr,64),0)
            for size in (0,31,33,True,-1,1<<64):
                self.assertEqual(call(SET,h,OUT,size),0)
            for size in (0,63,65,True,-1,1<<64):
                self.assertEqual(call(GET,h,OUT+256,size),0)
            for bad in (0,True,-1,MAX,[]):
                self.assertEqual(call(SET,bad,OUT,32),0)
                self.assertEqual(call(GET,bad,OUT+256,64),0)
            for durations in ((0,0,0),(False,0,0,0),(0,0,0,-1),None):
                self.assertFalse(d.set_voice_aux_send_ramps(h,valid[:4],durations))
            self.assertEqual(sync.call_count,0)
            self.assertEqual(d.rendered,0)
            self.assertEqual(m.read(OUT+255,66),b"!"*66)
            self.assertEqual(call(GET,h,OUT+256,64),1)
            self.assertEqual(sync.call_count,1)
        self.assertEqual(struct.unpack("<Q14I",m.read(OUT+256,64)),
                         (4,2,0,29127,1,0,0,U,1,0,0,5,0,0,0))
        self.assertEqual(call("SetVoiceAuxSends",h,OUT,16),1)
        self.assertEqual(d.voice_aux_send_automation_state(h).remaining,(0,)*4)
        d.rendered=MAX+1
        self.assertEqual(call(GET,h,OUT+256,64),0)

    def test_authored_repeated_imports_and_four_engines(self):
        code=bytearray.fromhex("48 83 ec 28")
        def rel(op,target):
            code.extend(bytes.fromhex(op))
            code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        # Retarget the same voice twice through separate import thunks;
        # capture the reached gain and remaining times after real guest work.
        for i in range(2):
            code.extend(bytes.fromhex("b9 01 00 00 00"))
            rel("48 8d 15",0x3180)
            code.extend(bytes.fromhex("41 b8 20 00 00 00"))
            rel("ff 15",0x2200+0x40*i)
            rel("89 05",0x31c0+8*i)
            code.extend(bytes.fromhex("b9 00 04 00 00 ff c9 75 fc"))
            code.extend(bytes.fromhex("b9 01 00 00 00"))
            rel("48 8d 15",0x3100+64*i)
            code.extend(bytes.fromhex("41 b8 40 00 00 00"))
            rel("ff 15",0x2208+0x40*i)
            rel("89 05",0x31c4+8*i)
        code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
        image,_=fixture("audio.dll",(SET,GET),bytes(code))
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,audio=True,backend=backend,
                              services=audio_service_placeholders())
            try:
                self.assertEqual(cpu.audio.create_voice(),1)
                cpu.memory.write(IMAGE_BASE+0x3180,struct.pack("<8I",0,U,32768,1,0,480,240,1))
                cpu.run(10000)
                self.assertEqual(struct.unpack("<4I",cpu.memory.read(IMAGE_BASE+0x31c0,16)),(1,)*4)
                first,second=[struct.unpack("<Q14I",cpu.memory.read(IMAGE_BASE+0x3100+i*64,64))
                              for i in range(2)]
                for state in (first,second):
                    self.assertEqual(state[1:3],(0,0))
                    self.assertEqual(state[7:11],(0,U,32768,1))
                    self.assertEqual(state[3],0)
                    self.assertEqual(state[6],1)
                    self.assertGreater(state[4],0)
                    self.assertGreater(state[11+1],0)
                self.assertGreater(second[0],first[0])
                self.assertGreater(second[4],first[4])
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
