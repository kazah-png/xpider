"""Whole pending PCM record relocation, using only inert numeric samples."""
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

MOVE = "MoveVoiceQueuedRange"
MAX = (1 << 64)-1


def make():
    clock=Clock(); device=AudioDevice(clock); voice=device.create_voice()
    return device,clock,voice,audio_services(device,None)[("audio.dll",MOVE)]


def permute(items, first, count, destination):
    # Independent reference, removing each selected record and inserting
    # the removed records in reverse at the destination.
    result=list(items)
    moving=[result.pop(first) for _ in range(count)]
    for item in reversed(moving):
        result.insert(destination,item)
    return result


class QueueMoveTests(unittest.TestCase):
    def test_every_contiguous_range_and_destination(self):
        for size in range(5):
            for first in range(5):
                for count in range(5):
                    for dest in range(5):
                        d,c,v,move=make()
                        self.assertTrue(d.submit(v,bytes(16),4,tag=10))
                        for i in range(size):
                            self.assertTrue(d.queue(v,pack([(i*11,0)]*4),4,tag=i%2,
                                                    play_region=(i%2,4),loop_region=(0,1,i+1)))
                        before=tuple(d.voices[v].pending)
                        valid=count>0 and first+count<=size and dest<=size-count
                        self.assertEqual(move(v,first,count,dest),int(valid))
                        expected=permute(before,first,count,dest) if valid else list(before)
                        self.assertEqual(list(d.voices[v].pending),expected)
                        self.assertTrue(all(any(x is y for y in before) for x in d.voices[v].pending))
                        self.assertEqual(d.queue_state(v).current,(10,4))
                        self.assertEqual(d.completions(v),())

    def test_seeded_mixed_format_metadata_and_duration_ledger(self):
        rng=random.Random(9204)
        d,c,v,move=make();ledger=[];tick=consumed=elapsed=0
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
                first=rng.randrange(4);count=rng.randrange(1,5-first)
                dest=rng.randrange(5-count)
                size=max(0,len(ledger)-1)
                valid=first+count<=size and dest<=size-count
                self.assertEqual(move(v,first,count,dest),int(valid))
                if valid: ledger=ledger[:1]+permute(ledger[1:],first,count,dest)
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

    def test_reordered_loop_lookahead_matches_explicit_admission(self):
        small=[([(100,-100)],None), ([(200,300),(400,-700)],(0,1,2)),
               ([(500,-500),(600,600),(700,800)],(1,3,1)), ([(900,-800)],None)]
        # Keep the first buffer current and move the last pending before
        # the two earlier entries. Compare actual numeric output and
        # completions with independently preordered admissions.
        for rate in (8000,44100,48000,95999,96000):
            for mode in (0,1,2):
                snapshots=[]
                for move_mode in (True,False):
                    d,c,v,move=make();d.set_sample_rate(v,rate);d.set_resampling_mode(v,mode)
                    order=(0,1,2,3) if move_mode else (0,3,1,2)
                    for i in order:
                        pcm,plan=small[i]
                        self.assertTrue(d.queue(v,pack(pcm),len(pcm),tag=i,loop_region=plan))
                    if move_mode:self.assertEqual(move(v,2,1,0),1)
                    c.set_frames(80);d.sync()
                    snapshots.append((frames_of(d),d.completions(v),d.state(v).consumed_frames))
                self.assertEqual(*snapshots,(rate,mode))

        d,c,v,move=make()
        d.set_sample_rate(v,24000);d.set_resampling_mode(v,1)
        for tag,value in ((10,100),(20,300),(30,500),(40,700)):
            self.assertTrue(d.queue(v,pack([(value,value)]),1,tag=tag))
        c.set_frames(1)
        self.assertEqual(move(v,0,1,2),1)
        self.assertEqual(d.state(v).phase,24000)
        self.assertEqual(frames_of(d),[(100,100)])
        c.set_frames(4);d.sync()
        self.assertEqual(frames_of(d),[(100,100),(300,300),(500,500),(600,600)])
        self.assertEqual(d.completions(v),((1,10,2,1),(2,30,4,2)))

    def test_promotion_uses_remaining_indices_and_keeps_other_voice(self):
        d,c,v,move=make();w=d.create_voice()
        d.submit(w,bytes(24),6,tag=90);d.queue(w,bytes(12),3,tag=91)
        d.submit(v,bytes(4),1,tag=10)
        d.queue(v,bytes(12),3,tag=20,loop_region=(1,2,2))
        d.queue(v,bytes(8),2,tag=30);d.queue(v,bytes(4),1,tag=40)
        c.set_frames(1)
        self.assertEqual(move(v,0,1,1),1)
        self.assertEqual(d.queue_state(v).current,(20,3))
        self.assertEqual(d.queue_state(v).pending,((40,1),(30,2)))
        self.assertEqual(d.queue_state(w).pending,((91,3),))
        self.assertEqual(d.completions(v),((1,10,1,1),))
        c.set_frames(6)
        self.assertEqual(move(v,0,2,0),0)
        self.assertEqual(d.queue_state(v).current,(40,1))
        self.assertEqual(d.queue_state(v).pending,((30,2),))
        self.assertTrue(d.release_voice(v));self.assertEqual(move(v,0,1,0),0)

    def test_invalid_full_width_arguments_do_not_synchronize(self):
        d,c,v,move=make();d.submit(v,bytes(16),4);d.queue(v,bytes(12),3,tag=1)
        before=tuple(d.voices[v].pending);c.set_frames(2)
        for h in (True,0,MAX,1.0,[]):self.assertEqual(move(h,0,1,0),0)
        for first,count,dest in ((True,1,0),(-1,1,0),(4,1,0),(0,0,0),(0,5,0),
                                 (3,2,0),(0,1,4),(1<<32,1,0),(0,1<<32|1,0),
                                 (0,1,1<<32),(0,True,0),(0,1,False),(0,1,0.0)):
            self.assertEqual(move(v,first,count,dest),0)
        self.assertEqual(d.rendered,0)
        self.assertEqual(tuple(d.voices[v].pending),before)
        self.assertEqual(move(v,0,1,1),0)  # legal shape, invalid live destination
        self.assertEqual(d.rendered,2)
        self.assertEqual(move(v,0,1,0),1)
        self.assertEqual(tuple(d.voices[v].pending),before)
        self.assertEqual(d.completions(v),())

    def test_repeated_named_guest_imports_all_backends(self):
        self.assertIn(("audio.dll",MOVE),audio_service_placeholders())
        names=("CreateVoice","SetVoicePaused","SubmitTaggedBuffer","QueueTaggedBuffer",MOVE)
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
        for i,(first,count,dest) in enumerate(((0,2,1),(1,1,0),(0,0,0),(0,1,3),(2,1,1))):
            emit("89 f1 ba");code.extend(struct.pack("<I",first))
            emit("41 b8");code.extend(struct.pack("<I",count))
            emit("41 b9");code.extend(struct.pack("<I",dest))
            call(MOVE);rel("89 05",0x3100+4*i)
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
                self.assertEqual(cpu.audio.queue_state(1).pending,((20,4),(30,4),(40,4)))
                self.assertEqual(cpu.audio.completions(1),())
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
