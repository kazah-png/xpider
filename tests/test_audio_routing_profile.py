"""One-boundary synthetic primary promotion and auxiliary retargeting."""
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
                             MAX_VOLUME_RAMP_FRAMES)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

U = 65536
MAX = (1 << 64)-1
HIGH = 0xfedcba9800000000
SET, GET = "SetVoiceRoutingProfile", "GetVoiceAuxSendAutomationState"
OUT = 0x10000


def value_at(ramp, frame):
    start, target, duration, begin = ramp
    elapsed = min(duration, frame-begin)
    return (target if not duration else
            rounded(Fraction(start*(duration-elapsed)+target*elapsed, duration)))


def record(primary, targets, durations, reserved=0):
    return struct.pack("<10I",primary,reserved,*targets,*durations)


class RoutingProfileTests(unittest.TestCase):
    def make(self):
        clock=Clock()
        device=AudioDevice(clock)
        mem=Memory()
        mem.map(OUT,512,"rw",b"!"*512)
        api=audio_services(device,mem)
        return device,clock,mem,lambda name,*args:api["audio.dll",name](*args)

    def test_promoted_and_demoted_routes_and_same_boundary_retarget(self):
        d,c,m,call=self.make()
        h=d.create_voice()
        d.submit(h,constant_pcm(1,10001,-10003),1,loop=True)
        self.assertTrue(d.set_voice_aux_send_ramps(h,(0,U,32768,0),(0,8,4,0)))
        c.set_frames(2)
        m.write(OUT,record(1,(0,0,U,0),(4,0,4,0)))
        with patch.object(d,"sync",wraps=d.sync) as sync:
            self.assertEqual(call(SET,h,OUT,HIGH|40),1)
            self.assertEqual(sync.call_count,1)
        state=d.voice_aux_send_automation_state(h)
        self.assertEqual((state.primary,state.current,state.target,state.remaining),
                         (1,(U,0,16384,0),(0,0,U,0),(4,0,4,0)))
        self.assertTrue(d.set_voice_routing_profile(h,2,(0,0,0,1),(4,2,0,0)))
        state=d.voice_aux_send_automation_state(h)
        self.assertEqual((state.primary,state.current,state.target,state.remaining),
                         (2,(U,U,0,1),(0,0,0,1),(4,2,0,0)))
        c.set_frames(4)
        self.assertEqual(d.voice_aux_send_state(h).gains,(U//2,0,0,1))
        expected=[tuple(clamp(sum(scaled(x,g) for g in gains)) for x in (10001,-10003))
                  for gains in ((U,0,0,0),(U,U//8,8192,0),
                                (U,U,U,1),(3*U//4,U//2,U,1))]
        self.assertEqual(frames_of(d),expected)
        # Existing immediate SetVoiceBus still cancels every auxiliary.
        self.assertTrue(d.set_voice_bus(h,2))
        self.assertEqual(d.voice_aux_send_state(h).gains,(0,)*4)
        self.assertEqual(d.voice_aux_send_automation_state(h).remaining,(0,)*4)

    def test_seeded_four_voice_routing_ledger_and_device_samples(self):
        d,c,m,call=self.make()
        rng=random.Random(13521)
        samples=[(1001,-2003),(3007,4009),(-5011,6013),(7017,-8019)]
        handles=[d.create_voice() for _ in samples]
        primaries=[0,1,2,3]
        ramps=[[(0,0,0,0)]*4 for _ in handles]
        matrices=[(U,0,0,U),(0,-U,U,0),(U,32768,-U,U),(-U,0,0,-U)]
        volumes=[U,32768,24577,65535]
        for j,h in enumerate(handles):
            d.set_voice_bus(h,primaries[j])
            d.submit(h,constant_pcm(1,*samples[j]),1,loop=True)
            d.set_mix_bus_matrix(j,matrices[j])
            d.set_mix_bus_volume(j,volumes[j])
        expected=[]
        for frame in range(768):
            c.set_frames(frame)
            j=rng.randrange(4)
            h=handles[j]
            old=primaries[j]
            current=[U if bus==old else value_at(r,frame) for bus,r in enumerate(ramps[j])]
            new=rng.randrange(4)
            targets=tuple(0 if k==new else rng.randrange(U+1) for k in range(4))
            durations=tuple(0 if k==new else rng.randrange(97) for k in range(4))
            m.write(OUT+1,record(new,targets,durations))
            self.assertEqual(call(SET,h,OUT+1,HIGH|40),1)
            primaries[j]=new
            ramps[j]=[(0,0,0,frame) if k==new else (x,t,n,frame) if n and x!=t
                      else (t,t,0,frame) for k,(x,t,n) in enumerate(zip(current,targets,durations))]
            sums=[[0,0] for _ in range(4)]
            for j,h in enumerate(handles):
                actual=tuple(value_at(r,frame) for r in ramps[j])
                final=tuple(r[1] for r in ramps[j])
                remaining=tuple(max(0,r[2]+r[3]-frame) for r in ramps[j])
                self.assertEqual(call(GET,h,OUT+65,64),1)
                self.assertEqual(m.read(OUT+64,66),b"!" + struct.pack(
                    "<Q14I",frame,primaries[j],0,*actual,*final,*remaining)+b"!")
                for k in range(4):
                    gain=U if k==primaries[j] else actual[k]
                    for ch,x in enumerate(samples[j]):
                        sums[k][ch]+=scaled(x,gain)
            cooked=[transformed(pair,mat,vol) for pair,mat,vol in zip(sums,matrices,volumes)]
            expected.append(tuple(clamp(sum(x[ch] for x in cooked)) for ch in range(2)))
        c.set_frames(768)
        d.sync()
        self.assertEqual(frames_of(d),expected)
        self.assertEqual([d.state(h).consumed_frames for h in handles],[768]*4)

    def test_checked_joint_validation_before_any_synchronization(self):
        d,c,m,call=self.make()
        h=d.create_voice()
        d.set_voice_aux_send_ramps(h,(0,U,32768,0),(0,16,8,0))
        c.set_frames(4)
        valid=record(2,(0,U,0,1),(8,4,0,0))
        malformed=(record(4,(0,0,0,0),(0,0,0,0)),
                   record(2,(0,U,0,1),(8,4,0,0),1),
                   record(2,(0,U,1,1),(8,4,0,0)),
                   record(2,(0,U,0,1),(8,4,1,0)),
                   record(2,(U+1,U,0,1),(8,4,0,0)),
                   record(2,(0,U,0,1),(8,4,0,MAX_VOLUME_RAMP_FRAMES+1)))
        m.write(OUT,valid)
        for i,bad in enumerate(malformed,1):
            m.write(OUT+40*i,bad)
        m.map(0x20000,39,"r",valid[:-1])
        m.map(0x20027,1,"r",valid[-1:])
        m.map(0x21000,40,"x",valid)
        m.map(0x22000,40,"r",valid)
        with patch.object(d,"sync",wraps=d.sync) as sync:
            for i in range(1,len(malformed)+1):
                self.assertEqual(call(SET,h,OUT+40*i,40),0)
            for ptr in (0,-1,True,MAX-15,0x20000,0x21000):
                self.assertEqual(call(SET,h,ptr,40),0)
            for size in (0,39,41,-1,True,1<<64):
                self.assertEqual(call(SET,h,OUT,size),0)
            for handle in (0,True,-1,MAX,[]):
                self.assertEqual(call(SET,handle,OUT,40),0)
            for primary,tar,dur in ((True,(0,)*4,(0,)*4),(2,(0,)*3,(0,)*4),
                                    (2,(0,)*4,(0,0,0,-1))):
                self.assertFalse(d.set_voice_routing_profile(h,primary,tar,dur))
            self.assertEqual(sync.call_count,0)
            self.assertEqual(d.rendered,0)
            self.assertEqual(d.voices[h].mix_bus,0)
            self.assertEqual(call(SET,h,0x22000,HIGH|40),1)
            self.assertEqual(sync.call_count,1)
        self.assertEqual(d.rendered,4)
        self.assertEqual(d.voice_aux_send_state(h).gains,(U,U//4,0,1))
        self.assertEqual(m.read(0x22000,40),valid)

    def test_delay_pause_release_and_unchanged_source_ledger(self):
        d,c,m,call=self.make()
        h=d.create_voice()
        d.submit(h,constant_pcm(2,100,-101),2,tag=7)
        d.queue(h,constant_pcm(3,200,-201),3,tag=8)
        d.set_paused(h,True)
        d.set_voice_routing_profile(h,1,(0,0,0,0),(4,0,0,0))
        c.set_frames(2)
        self.assertEqual(d.state(h).consumed_frames,0)
        self.assertEqual(d.voice_aux_send_state(h).gains,(U//2,0,0,0))
        d.set_paused(h,False)
        d.set_start_delay(h,1)
        c.set_frames(5)
        self.assertEqual(d.state(h).consumed_frames,2)
        self.assertEqual(d.completions(h),((1,7,5,2),))
        c.set_frames(8)
        self.assertEqual(d.completions(h),((1,7,5,2),(2,8,8,5)))
        self.assertEqual(d.state(h).consumed_frames,5)
        self.assertEqual(d.voice_aux_send_state(h).gains,(0,)*4)
        self.assertTrue(d.release_voice(h))
        self.assertEqual(d.create_voice(),h)
        state=d.voice_aux_send_automation_state(h)
        self.assertEqual((state.primary,state.current,state.target,state.remaining),(0,(0,)*4,(0,)*4,(0,)*4))

    def test_repeated_named_imports_four_engines(self):
        code=bytearray.fromhex("48 83 ec 28")
        def rel(op,target):
            code.extend(bytes.fromhex(op))
            code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        for i in range(2):
            code.extend(bytes.fromhex("b9 01 00 00 00"))
            rel("48 8d 15",0x3180+40*i)
            code.extend(bytes.fromhex("41 b8 28 00 00 00"))
            rel("ff 15",0x2200+0x40*i)
            rel("89 05",0x31d0+8*i)
            code.extend(bytes.fromhex("b9 00 04 00 00 ff c9 75 fc"))
            code.extend(bytes.fromhex("b9 01 00 00 00"))
            rel("48 8d 15",0x3100+64*i)
            code.extend(bytes.fromhex("41 b8 40 00 00 00"))
            rel("ff 15",0x2208+0x40*i)
            rel("89 05",0x31d4+8*i)
        code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
        image,_=fixture("audio.dll",(SET,GET),bytes(code))
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,audio=True,backend=backend,
                              services=audio_service_placeholders())
            try:
                self.assertEqual(cpu.audio.create_voice(),1)
                cpu.memory.write(IMAGE_BASE+0x3180,record(1,(0,0,U,0),(480,0,240,0)))
                cpu.memory.write(IMAGE_BASE+0x31a8,record(2,(0,0,0,U),(480,480,0,240)))
                cpu.run(10000)
                self.assertEqual(struct.unpack("<4I",cpu.memory.read(IMAGE_BASE+0x31d0,16)),(1,)*4)
                first,second=[struct.unpack("<Q14I",cpu.memory.read(IMAGE_BASE+0x3100+i*64,64))
                              for i in range(2)]
                self.assertEqual((first[1],second[1]),(1,2))
                self.assertEqual(first[4],0)
                self.assertEqual(second[5],0)
                self.assertGreater(first[3],0)
                self.assertGreater(second[4],0)
                self.assertGreater(second[0],first[0])
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
