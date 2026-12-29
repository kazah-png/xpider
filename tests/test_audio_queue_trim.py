"""Pending PCM trimming, using only inert numeric samples."""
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
from xpider_emu.pe_runner import create_pe_cpu

TRIM = "TrimVoiceQueuedRegion"
MAX = (1 << 64)-1


def make():
    clock=Clock(); device=AudioDevice(clock); voice=device.create_voice()
    return device,clock,voice,audio_services(device,None)[("audio.dll",TRIM)]


class QueueTrimTests(unittest.TestCase):
    def test_all_short_subintervals_with_and_without_loop(self):
        for plan in (None,(1,3,2)):
            for first in range(8):
                for last in range(8):
                    d,c,v,trim=make()
                    d.submit(v,bytes(4),1,tag=9)
                    d.queue(v,pack([(i,-i) for i in range(7)]),7,
                            tag=42,play_region=(1,6),loop_region=plan)
                    old=d.voices[v].pending[0]
                    valid=1<=first<last<=6 and (plan is None or first<=2 and last>=4)
                    self.assertEqual(trim(v,0,first,last),int(valid))
                    if valid:
                        newplan=(2-first,4-first,2) if plan else None
                        self.assertEqual(d.voices[v].pending[0],
                            (pack([(i,-i) for i in range(first,last)]),last-first,42,
                             old[3],newplan,(42,7,first,last)))
                    else:self.assertIs(d.voices[v].pending[0],old)
                    self.assertEqual(d.queue_state(v).current,(9,1))
                    self.assertEqual(d.completions(v),())

    def test_all_formats_repeated_trim_and_resampling(self):
        for suffix,fmt in FORMATS:
            for rate in (8000,44100,48000,95999,96000):
                for mode in (0,1,2):
                    outputs=[]
                    for edit in (True,False):
                        d,c,v,trim=make()
                        d.set_sample_rate(v,rate);d.set_resampling_mode(v,mode)
                        admission(d,v,fmt,1,fixture(fmt,[0]),(0,1),tag=1)
                        if edit:
                            self.assertTrue(admission(d,v,fmt,8,fixture(fmt,range(8)),(1,8),
                                            queue=True,plan=(2,4,2),tag=2))
                            self.assertEqual(trim(v,0,2,7),1)
                            self.assertEqual(trim(v,0,3,6),1)
                            self.assertEqual(trim(v,0,2,6),0)
                            self.assertEqual(d.voice_play_regions(v).pending,((2,8,3,6),))
                            self.assertEqual(d.voice_loop_plan(v).pending,((2,3,(0,2,2)),))
                        else:
                            values=[3,4,3,4,3,4,5]
                            self.assertTrue(admission(d,v,fmt,7,fixture(fmt,values),(0,7),
                                                      queue=True,tag=2))
                        c.set_frames(80);d.sync()
                        outputs.append((frames_of(d),d.completions(v),d.state(v).consumed_frames))
                    self.assertEqual(*outputs,(suffix,rate,mode))

    def test_seeded_mixed_format_metadata_and_duration_ledger(self):
        rng=random.Random(9204)
        d,c,v,trim=make();ledger=[];tick=consumed=elapsed=0
        paused=False;completed=[]
        for seq in range(4096):
            advance=rng.randrange(7);c.set_frames(tick+advance)
            for _ in range(advance):
                tick+=1
                if ledger and not paused:
                    elapsed+=1;consumed+=1
                    if elapsed==ledger[0][-1]:
                        completed.append((len(completed)+1,ledger[0][0],tick,consumed))
                        elapsed=0;ledger.pop(0)
            action=rng.randrange(10)
            if action<4:
                _,fmt=rng.choice(FORMATS)
                extent=rng.randrange(1,12);lo=rng.randrange(extent);hi=rng.randrange(lo+1,extent+1)
                length=hi-lo;start=rng.randrange(length);end=rng.randrange(start+1,length+1)
                plan=(start,end,rng.randrange(1,4)) if rng.randrange(2) else None
                duration=length+(end-start)*plan[2] if plan else length
                tag=rng.choice((0,MAX,seq%7))
                item=(tag,extent,lo,hi,fmt,plan,duration)
                result=admission(d,v,fmt,extent,fixture(fmt,range(extent)),(lo,hi),
                                 queue=action!=0,plan=plan,tag=tag)
                if action==0:
                    self.assertTrue(result);ledger=[item];elapsed=0
                elif len(ledger)<5:
                    self.assertTrue(result);ledger.append(item)
                else:
                    self.assertFalse(result)
            elif action<7:
                idx=rng.randrange(4)
                lo=rng.randrange(10);hi=rng.randrange(lo+1,12)
                valid=idx+1<len(ledger)
                if valid:
                    item=ledger[idx+1];old_lo,old_hi=item[2:4];plan=item[5]
                    valid=old_lo<=lo<hi<=old_hi
                    if plan:
                        absolute_start,absolute_end=old_lo+plan[0],old_lo+plan[1]
                        valid=valid and lo<=absolute_start<absolute_end<=hi
                self.assertEqual(trim(v,idx,lo,hi),int(valid))
                if valid:
                    newplan=(absolute_start-lo,absolute_end-lo,plan[2]) if plan else None
                    duration=hi-lo+(absolute_end-absolute_start)*plan[2] if plan else hi-lo
                    ledger[idx+1]=(item[0],item[1],lo,hi,item[4],newplan,duration)
            elif action==7:
                tag=rng.choice((0,MAX,seq%7));kept=[item for item in ledger[1:] if item[0]!=tag]
                self.assertEqual(d.cancel_queued_tag(v,tag),len(ledger[1:])-len(kept))
                ledger=ledger[:1]+kept
            elif action==8:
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

    def test_promotion_and_fractional_lookahead(self):
        d,c,v,trim=make()
        w=d.create_voice();d.submit(w,bytes(40),10);d.queue(w,bytes(20),5)
        d.set_sample_rate(v,24000);d.set_resampling_mode(v,1)
        d.submit(v,pack([(100,100)]),1,tag=10)
        d.queue(v,pack([(200,200),(400,400),(600,600)]),3,tag=20)
        d.queue(v,pack([(800,800),(1000,1000)]),2,tag=30)
        c.set_frames(1);self.assertEqual(trim(v,0,1,3),1)
        self.assertEqual(frames_of(d),[(100,100)])
        c.set_frames(2);self.assertEqual(trim(v,0,1,2),1)
        self.assertEqual(d.queue_state(v).current,(20,2))
        self.assertEqual(d.queue_state(v).pending,((30,1),))
        self.assertEqual(d.voice_play_regions(v).current,(20,3,1,3))
        self.assertEqual(d.voice_play_regions(w).pending,((0,5,0,5),))
        self.assertEqual(frames_of(d),[(100,100),(250,250)])
        self.assertEqual(d.completions(v),((1,10,2,1),))
        c.set_frames(10);self.assertEqual(trim(v,0,1,2),0)
        self.assertEqual(d.completions(v),((1,10,2,1),(2,20,6,3),(3,30,8,4)))

    def test_invalid_full_width_and_unrecoverable_region(self):
        d,c,v,trim=make()
        d.submit(v,bytes(16),4);d.queue(v,bytes(32),8,play_region=(2,6),loop_region=(1,3,2))
        old=d.voices[v].pending[0];c.set_frames(2)
        for h in (True,0,MAX,1.0,[]):self.assertEqual(trim(h,0,3,5),0)
        for idx,a,b in ((True,3,5),(-1,3,5),(4,3,5),(1<<32,3,5),(0,-1,5),(0,3,3),
                         (0,0,48001),(0,1<<32|3,5),(0,3,1<<32|5),(0,True,5),(0,3,5.0)):
            self.assertEqual(trim(v,idx,a,b),0)
        self.assertEqual(d.rendered,0)
        self.assertIs(d.voices[v].pending[0],old)
        for a,b in ((1,6),(2,7),(4,6),(2,4)):
            self.assertEqual(trim(v,0,a,b),0)
            self.assertIs(d.voices[v].pending[0],old)
        self.assertEqual(d.rendered,2)
        self.assertEqual(trim(v,0,2,6),1)
        self.assertIs(d.voices[v].pending[0],old)
        self.assertEqual(trim(v,0,3,5),1)
        self.assertEqual(trim(v,0,2,5),0)
        self.assertEqual(d.completions(v),())
        d.release_voice(v);self.assertEqual(trim(v,0,3,5),0)

    def test_repeated_named_guest_imports_all_backends(self):
        self.assertIn(("audio.dll",TRIM),audio_service_placeholders())
        names=("CreateVoice","SetVoicePaused","SubmitTaggedBuffer","QueueTaggedBuffer",TRIM)
        iat={name:0x20c0+i*8 for i,name in enumerate(names)}
        code=bytearray.fromhex("48 83 ec 28")
        def emit(s):code.extend(bytes.fromhex(s))
        def rel(s,target):
            emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        def call(name):rel("ff 15",iat[name])
        call("CreateVoice");emit("89 c6")
        emit("89 f1 ba 01 00 00 00");call("SetVoicePaused")
        for name,tag in (("SubmitTaggedBuffer",10),("QueueTaggedBuffer",20),
                         ("QueueTaggedBuffer",30),("QueueTaggedBuffer",40)):
            emit("89 f1");rel("48 8d 15",0x3000)
            emit("41 b8 04 00 00 00");emit("49 b9");code.extend(struct.pack("<Q",tag));call(name)
        for i,(index,first,last) in enumerate(((0,1,3),(1,0,2),(0,0,3),(0,2,2),(2,1,4))):
            emit("89 f1 ba");code.extend(struct.pack("<I",index))
            emit("41 b8");code.extend(struct.pack("<I",first))
            emit("41 b9");code.extend(struct.pack("<I",last))
            call(TRIM);rel("89 05",0x3100+4*i)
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
        image=parse_pe(data)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,audio=True,
                              services=audio_service_placeholders(),backend=backend)
            try:
                cpu.run(10000)
                self.assertEqual(struct.unpack("<5I",cpu.memory.read(image.image_base+0x3100,20)),
                                 (1,1,0,0,1))
                self.assertEqual(cpu.audio.queue_state(1).current,(10,4))
                self.assertEqual(cpu.audio.queue_state(1).pending,((20,2),(30,2),(40,3)))
                self.assertEqual(cpu.audio.completions(1),())
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
