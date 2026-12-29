"""Pending-only loop edits with inert numeric PCM and a separate FIFO ledger."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_audio import Clock, frames_of
from tests.test_audio_box import pack
from tests.test_audio_loop_formats import fixture
from tests.test_audio_play_regions import admission
from tests.test_audio_source_formats import FORMATS
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image
from xpider_emu.audio import AudioDevice, audio_service_placeholders, audio_services
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

SET = "SetVoiceQueuedLoopPlan"
MAX = (1 << 64)-1
DESC = 0x10000


def make():
    clock=Clock();device=AudioDevice(clock);voice=device.create_voice()
    memory=Memory();memory.map(DESC,32,"rw")
    return device,clock,voice,memory,audio_services(device,memory)[("audio.dll",SET)]


class LoopEditTests(unittest.TestCase):
    def test_every_index_and_half_open_loop_in_short_selected_regions(self):
        for size in range(5):
            for index in range(5):
                d,c,v,m,edit=make()
                d.submit(v,bytes(16),4,tag=10)
                for i in range(size):
                    d.queue(v,bytes(32),8,tag=i,play_region=(2,6),
                            loop_region=(0,1,1))
                for start in range(6):
                    for end in range(6):
                        before=tuple(d.voices[v].pending)
                        m.write(DESC,struct.pack("<4I",start,end,2,0))
                        valid=index<size and 0<=start<end<=4
                        self.assertEqual(edit(v,index,DESC),int(valid))
                        expected=list(before)
                        if valid:
                            old=expected[index]
                            expected[index]=(*old[:4],(start,end,2),old[5])
                        self.assertEqual(tuple(d.voices[v].pending),tuple(expected))
                before=tuple(d.voices[v].pending)
                m.write(DESC,bytes(16))
                self.assertEqual(edit(v,index,DESC),int(index<size))
                if index<size:
                    self.assertIsNone(d.voices[v].pending[index][4])
                    self.assertEqual(d.voices[v].pending[index][:4],before[index][:4])
                self.assertEqual(d.voice_loop_plan(v).current,(10,4,None))
                self.assertEqual(d.completions(v),())

    def test_seeded_mixed_format_metadata_and_duration_ledger(self):
        rng=random.Random(9203)
        d,c,v,m,edit=make()
        ledger=[];elapsed=consumed=tick=0;paused=False;completed=[]
        for seq in range(4096):
            advance=rng.randrange(7)
            c.set_frames(tick+advance)
            for _ in range(advance):
                tick+=1
                if ledger and not paused:
                    elapsed+=1;consumed+=1
                    if elapsed==ledger[0][-1]:
                        completed.append((len(completed)+1,ledger[0][0],tick,consumed))
                        elapsed=0;ledger.pop(0)
            action=rng.randrange(8)
            if action<4:
                _,fmt=rng.choice(FORMATS)
                extent=rng.randrange(1,12)
                lo=rng.randrange(extent);hi=rng.randrange(lo+1,extent+1)
                length=hi-lo
                start=rng.randrange(length);end=rng.randrange(start+1,length+1)
                plan=(start,end,rng.randrange(1,4)) if rng.randrange(2) else None
                duration=length+(end-start)*plan[2] if plan else length
                tag=rng.choice((0,MAX,seq%7))
                item=(tag,extent,lo,hi,fmt,plan,duration)
                ok=admission(d,v,fmt,extent,fixture(fmt,range(extent)),(lo,hi),
                             queue=action!=0,plan=plan,tag=tag)
                if action==0:
                    self.assertTrue(ok);ledger=[item];elapsed=0
                elif len(ledger)<5:
                    self.assertTrue(ok);ledger.append(item)
                else:self.assertFalse(ok)
            elif action<6:
                idx=rng.randrange(4)
                start=rng.randrange(8);end=rng.randrange(start+1,12)
                plan=(start,end,rng.randrange(1,5)) if rng.randrange(2) else None
                m.write(DESC,struct.pack("<4I",*(plan or (0,0,0)),0))
                valid=idx+1<len(ledger) and (plan is None or end<=ledger[idx+1][3]-ledger[idx+1][2])
                self.assertEqual(edit(v,idx,DESC),int(valid))
                if valid:
                    item=ledger[idx+1];length=item[3]-item[2]
                    ledger[idx+1]=(*item[:5],plan,length+(end-start)*plan[2] if plan else length)
                m.write(DESC,b"!"*16)
            elif action==6:
                paused=not paused;self.assertTrue(d.set_paused(v,paused))
            else:
                self.assertTrue(d.stop_voice(v));ledger=[];elapsed=0
            info=tuple(item[:4] for item in ledger)
            self.assertEqual(d.voice_play_regions(v),(info[0] if info else None,info[1:]))
            self.assertEqual(d.voice_source_formats(v).pending,
                             tuple((i[0],i[3]-i[2],i[4]) for i in ledger[1:]))
            self.assertEqual(d.voice_loop_plan(v).pending,
                             tuple((i[0],i[3]-i[2],i[5]) for i in ledger[1:]))
            self.assertEqual(d.completions(v),tuple(completed[-256:]))
            self.assertEqual(d.completion_stats(v),(min(len(completed),256),max(0,len(completed)-256)))
            self.assertEqual(d.state(v)[-2:],(consumed,len(completed)))

    def test_future_lookahead_and_rate_modes_match_expanded_inert_sequence(self):
        # Compare editing to the independently expanded finite numeric
        # vector. The loop plan is set before any rendering whatsoever.
        samples=[(100,-100),(200,300),(400,-700)]
        expanded=samples[:2]+samples[1:2]*3+samples[2:]
        expected=[(10,20)]+expanded+[(800,-110)]
        for rate in (8000,44100,48000,95999,96000):
            for mode in (0,1,2):
                snapshots=[]
                for edit_mode in (True,False):
                    d,c,v,m,edit=make();d.set_sample_rate(v,rate);d.set_resampling_mode(v,mode)
                    if edit_mode:
                        d.queue(v,pack(expected[:1]),1,tag=1)
                        d.queue(v,pack(samples),3,tag=2)
                        d.queue(v,pack(expected[-1:]),1,tag=3,loop_region=(0,1,3))
                        m.write(DESC,struct.pack("<4I",1,2,3,0));self.assertEqual(edit(v,0,DESC),1)
                        m.write(DESC,bytes(16));self.assertEqual(edit(v,1,DESC),1)
                    else:
                        d.queue(v,pack(expected[:1]),1,tag=1)
                        d.queue(v,pack(expanded),len(expanded),tag=2)
                        d.queue(v,pack(expected[-1:]),1,tag=3)
                    c.set_frames((len(expected)*48000+rate-1)//rate+2)
                    d.sync()
                    snapshots.append((frames_of(d),d.completions(v),d.state(v).consumed_frames))
                self.assertEqual(*snapshots,(rate,mode))

    def test_post_sync_index_and_promotion_isolation(self):
        d,c,v,m,edit=make()
        w=d.create_voice();d.submit(w,bytes(24),6,tag=90)
        d.queue(w,bytes(12),3,tag=91,loop_region=(0,1,1))
        d.submit(v,bytes(4),1,tag=10)
        d.queue(v,bytes(12),3,tag=20,loop_region=(1,2,2))
        d.queue(v,bytes(8),2,tag=20)
        c.set_frames(1)
        m.write(DESC,struct.pack("<4I",0,2,4,0));self.assertEqual(edit(v,0,DESC),1)
        self.assertEqual(d.voice_loop_plan(v),((20,3,(1,2,2)),((20,2,(0,2,4)),)))
        self.assertEqual(d.voice_loop_plan(w).pending,((91,3,(0,1,1)),))
        self.assertEqual(d.completions(v),((1,10,1,1),))
        c.set_frames(6)
        # Second buffer is promoted at the sync boundary; no pending
        # record remains, and the active plan cannot be edited by index.
        m.write(DESC,bytes(16));self.assertEqual(edit(v,0,DESC),0)
        self.assertEqual(d.voice_loop_plan(v),((20,2,(0,2,4)),()))
        self.assertTrue(d.release_voice(v));self.assertEqual(edit(v,0,DESC),0)
        self.assertEqual(d.create_voice(),v);self.assertEqual(edit(v,0,DESC),0)

    def test_descriptor_errors_before_sync_and_exact_readable_span(self):
        d,c,v,m,edit=make()
        d.submit(v,bytes(16),4);d.queue(v,bytes(24),6,play_region=(1,4))
        d.set_paused(v,True);d.set_start_delay(v,5);c.set_frames(2)
        unchanged=tuple(d.voices[v].pending)
        for plan in ((0,1,0,0),(0,0,1,0),(1,0,1,0),(0,48001,1,0),
                     (0,1,0xffffffff,0),(0,1,1,1)):
            m.write(DESC,struct.pack("<4I",*plan))
            self.assertEqual(edit(v,0,DESC),0)
        m.write(DESC,struct.pack("<4I",0,1,1,0))
        m.map(0x20000,15,"r",bytes(15))
        m.map(0x21000,8,"r",bytes(8));m.map(0x21008,8,"r",bytes(8))
        m.map(0x22000,16,"w")
        m.map(MAX-15,16,"r",struct.pack("<4I",0,2,1,0))
        for h in (True,0,MAX,1.0,[]):
            self.assertEqual(edit(h,0,DESC),0)
        for idx in (True,-1,4,1<<32,0.0):
            self.assertEqual(edit(v,idx,DESC),0)
        for ptr in (True,0,MAX-14,0x20000,0x21000,0x22000):
            self.assertEqual(edit(v,0,ptr),0)
        for plan in ([0,1,1],(True,1,1),(0,1,True),(0,1,0),(0,1,MAX)):
            self.assertFalse(d.set_queued_loop_plan(v,0,plan))
        self.assertEqual(d.rendered,0);self.assertEqual(tuple(d.voices[v].pending),unchanged)
        m.write(DESC,struct.pack("<4I",0,4,1,0))
        self.assertEqual(edit(v,0,DESC),0)  # exceeds trimmed length after sync
        self.assertEqual(d.rendered,2);self.assertEqual(tuple(d.voices[v].pending),unchanged)
        self.assertEqual(d.state(v).delay,3)
        self.assertEqual(edit(v,0,MAX-15),1)
        self.assertEqual(d.voice_loop_plan(v).pending,((0,3,(0,2,1)),))
        self.assertEqual(d.completions(v),())

    def test_repeated_named_guest_imports(self):
        self.assertIn(("audio.dll",SET),audio_service_placeholders())
        names=("CreateVoice","SetVoicePaused","SubmitTaggedBuffer","QueueTaggedBuffer",SET)
        iat={name:0x20c0+i*8 for i,name in enumerate(names)}
        code=bytearray.fromhex("48 83 ec 28")
        def emit(s):code.extend(bytes.fromhex(s))
        def rel(s,target):
            emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        def call(name):rel("ff 15",iat[name])
        call("CreateVoice");emit("89 c6")
        emit("89 f1 ba 01 00 00 00");call("SetVoicePaused")
        for name,tag in (("SubmitTaggedBuffer",10),("QueueTaggedBuffer",20),("QueueTaggedBuffer",20)):
            emit("89 f1");rel("48 8d 15",0x3000)
            emit("41 b8 04 00 00 00");emit("49 b9");code.extend(struct.pack("<Q",tag));call(name)
        for i,(index,pointer) in enumerate(((0,0x3080),(1,0x3090),(0,0x30a0),(2,0x3090),(0,0x3090))):
            emit("89 f1 ba");code.extend(struct.pack("<I",index));rel("4c 8d 05",pointer)
            call(SET);rel("89 05",0x3100+4*i)
        emit("48 83 c4 28 31 c0 c3")
        data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
        struct.pack_into("<II",data,0x98+112+8,0x2040,40)
        struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2100,0x20c0)
        data[0x500:0x50a]=b"audio.dll\0"
        for i,name in enumerate(names):
            rva=0x2120+0x40*i
            struct.pack_into("<Q",data,0x480+i*8,rva);struct.pack_into("<Q",data,0x4c0+i*8,rva)
            offset=0x400+rva-0x2000
            record=b"\0\0"+name.encode("ascii")+b"\0"
            data[offset:offset+len(record)]=record
        struct.pack_into("<4I",data,0xa80,1,2,2,0)
        struct.pack_into("<4I",data,0xa90,0,3,4,0)
        struct.pack_into("<4I",data,0xaa0,0,0,0,0)
        image=parse_pe(data)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,audio=True,
                              services=audio_service_placeholders(),backend=backend)
            try:
                cpu.run(10000)
                self.assertEqual(struct.unpack("<5I",cpu.memory.read(image.image_base+0x3100,20)),
                                 (1,1,1,0,1))
                self.assertEqual(cpu.audio.voice_loop_plan(1),((10,4,None),
                                                               ((20,4,(0,3,4)),(20,4,(0,3,4)))))
                self.assertEqual(cpu.audio.completions(1),())
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
