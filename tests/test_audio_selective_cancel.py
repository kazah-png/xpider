"""Selective pending cancellation with inert numeric PCM and exact FIFO metadata."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_audio import Clock, constant_pcm, frames_of
from tests.test_audio_loop_formats import fixture
from tests.test_audio_play_regions import admission
from tests.test_audio_source_formats import FORMATS
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image
from xpider_emu.audio import AudioDevice, audio_service_placeholders, audio_services
from xpider_emu.pe_runner import create_pe_cpu

RANGE = "CancelVoiceQueuedRange"
TAG = "CancelVoiceQueuedTag"
INVALID = 0xffffffff
MAX = (1 << 64)-1


def make():
    clock = Clock()
    device = AudioDevice(clock)
    return device, clock, device.create_voice()


class SelectiveCancellationTests(unittest.TestCase):
    def test_every_contiguous_range_and_all_duplicate_tag_subsets(self):
        for size in range(5):
            for first in range(5):
                for count in range(5):
                    d, _, v = make()
                    self.assertTrue(d.submit(v, bytes(16), 4, tag=1))
                    for i in range(size):
                        self.assertTrue(d.queue(v, bytes(16), 4, tag=i+2))
                    before = tuple(d.voices[v].pending)
                    valid = count > 0 and first + count <= size
                    self.assertEqual(d.cancel_queued_range(v, first, count), count if valid else None)
                    self.assertEqual(tuple(d.voices[v].pending),
                                     before[:first]+before[first+count:] if valid else before)
                    self.assertEqual(d.completions(v), ())
                    self.assertEqual(d.queue_state(v).current, (1, 4))
        for tag in (0, MAX):
            for mask in range(16):
                d, _, v = make()
                self.assertTrue(d.submit(v, bytes(16), 4, tag=tag))
                for i in range(4):
                    self.assertTrue(d.queue(v, bytes(16), 4, tag=tag if mask & (1<<i) else i+1,
                                            play_region=(i, i+1)))
                before = tuple(d.voices[v].pending)
                self.assertEqual(d.cancel_queued_tag(v, tag), mask.bit_count())
                self.assertEqual(tuple(d.voices[v].pending),
                                 tuple(item for i,item in enumerate(before) if not mask & (1<<i)))
                self.assertEqual(d.queue_state(v).current, (tag, 4))
                self.assertEqual(d.cancel_queued_tag(v, tag), 0)

    def test_seeded_mixed_format_queue_geometry_and_completion_ledger(self):
        rng = random.Random(0xCA11CE1)
        d, c, v = make()
        ledger = []
        paused = False
        elapsed_in_current = consumed = tick = 0
        completed = []
        for seq in range(4096):
            # Leave elapsed time unrendered until the selected operation.
            elapsed = rng.randrange(7)
            c.set_frames(tick+elapsed)
            for _ in range(elapsed):
                tick += 1
                if ledger and not paused:
                    elapsed_in_current += 1
                    consumed += 1
                    if elapsed_in_current == ledger[0][-1]:
                        completed.append((len(completed)+1, ledger[0][0], tick, consumed))
                        elapsed_in_current = 0
                        ledger.pop(0)
            action = rng.randrange(8)
            if action < 4:
                _, fmt = rng.choice(FORMATS)
                extent = rng.randrange(1, 12)
                lo = rng.randrange(extent)
                hi = rng.randrange(lo+1, extent+1)
                length = hi-lo
                start = rng.randrange(length)
                end = rng.randrange(start+1, length+1)
                plan = (start,end,rng.randrange(1,4)) if rng.randrange(2) else None
                duration = length + (plan[1]-plan[0])*plan[2] if plan else length
                tag = rng.choice((0, MAX, seq % 7))
                item = (tag, extent, lo, hi, fmt, plan, duration)
                result = admission(d,v,fmt,extent,fixture(fmt,range(extent)),(lo,hi),
                                   queue=action!=0,plan=plan,tag=tag)
                if action == 0:
                    self.assertTrue(result)
                    ledger = [item]
                    elapsed_in_current = 0
                elif len(ledger) < 5:
                    self.assertTrue(result)
                    ledger.append(item)
                else:
                    self.assertFalse(result)
            elif action == 4:
                first = rng.randrange(4)
                count = rng.randrange(1, 5-first)
                valid = first+count <= max(0,len(ledger)-1)
                self.assertEqual(d.cancel_queued_range(v,first,count),count if valid else None)
                if valid:
                    del ledger[first+1:first+1+count]
            elif action == 5:
                tag = rng.choice((0, MAX, seq % 7))
                kept = [item for item in ledger[1:] if item[0]!=tag]
                self.assertEqual(d.cancel_queued_tag(v,tag),len(ledger[1:])-len(kept))
                ledger = ledger[:1]+kept
            elif action == 6:
                paused = not paused
                self.assertTrue(d.set_paused(v,paused))
            else:
                self.assertTrue(d.stop_voice(v))
                ledger = []
                elapsed_in_current = 0
            info = tuple(item[:4] for item in ledger)
            self.assertEqual(d.voice_play_regions(v),(info[0] if info else None,info[1:]))
            self.assertEqual(d.voice_source_formats(v).pending,
                             tuple((i[0],i[3]-i[2],i[4]) for i in ledger[1:]))
            self.assertEqual(d.voice_loop_plan(v).pending,
                             tuple((i[0],i[3]-i[2],i[5]) for i in ledger[1:]))
            self.assertEqual(d.completions(v),tuple(completed[-256:]))
            self.assertEqual(d.completion_stats(v),(min(len(completed),256),max(0,len(completed)-256)))
            self.assertEqual(d.state(v)[-2:],(consumed,len(completed)))

    def test_fractional_lookahead_and_area_filter_skip_removed_entries(self):
        d,c,v = make()
        self.assertTrue(d.set_sample_rate(v,24000))
        self.assertTrue(d.set_resampling_mode(v,1))
        for tag,value in ((10,100),(20,300),(30,500)):
            self.assertTrue(d.queue(v, constant_pcm(1,value),1,tag=tag))
        c.set_frames(1)
        self.assertEqual(d.cancel_queued_range(v,0,1),1)
        self.assertEqual(d.state(v).phase,24000)
        self.assertEqual(frames_of(d),[(100,100)])
        c.set_frames(5)
        d.sync()
        self.assertEqual(frames_of(d),[(100,100),(300,300),(500,500),(500,500),(0,0)])
        self.assertEqual(d.completions(v),((1,10,2,1),(2,30,4,2)))
        d,c,v = make()
        self.assertTrue(d.set_sample_rate(v,96000))
        self.assertTrue(d.set_resampling_mode(v,2))
        for tag,value in ((10,100),(20,300),(30,500),(20,700),(40,900)):
            self.assertTrue(d.queue(v, constant_pcm(1,value),1,tag=tag))
        self.assertEqual(d.cancel_queued_tag(v,20),2)
        c.set_frames(3)
        d.sync()
        self.assertEqual(frames_of(d),[(300,300),(900,900),(0,0)])
        self.assertEqual(d.completions(v),((1,10,1,1),(2,30,1,2),(3,40,2,3)))

    def test_synchronized_boundary_promotion_and_other_voice_independence(self):
        d,c,v = make()
        w=d.create_voice()
        self.assertTrue(d.submit(w,bytes(40),10,tag=90))
        self.assertTrue(d.queue(w,bytes(12),3,tag=91))
        for tag in (10,20,20,30,40):
            self.assertTrue(d.queue(v,bytes(4),1,tag=tag))
        c.set_frames(1)
        # 20 became current and is not removed even when the tag matches.
        self.assertEqual(d.cancel_queued_tag(v,20),1)
        self.assertEqual(d.queue_state(v).current,(20,1))
        self.assertEqual(d.queue_state(v).pending,((30,1),(40,1)))
        self.assertEqual(d.completions(v),((1,10,1,1),))
        c.set_frames(2)
        # 30 becomes current; only one pending entry survives before the
        # cancellation, so the valid syntactic range must fail atomically.
        self.assertIsNone(d.cancel_queued_range(v,0,2))
        self.assertEqual(d.queue_state(v).current,(30,1))
        self.assertEqual(d.queue_state(v).pending,((40,1),))
        self.assertEqual(d.queue_state(w).pending,((91,3),))
        self.assertEqual(d.cancel_queued_range(v,0,1),1)
        self.assertEqual(d.completions(v),((1,10,1,1),(2,20,2,2)))
        self.assertTrue(d.queue(v,bytes(8),2,tag=100))
        c.set_frames(6)
        self.assertEqual(d.completions(v),((1,10,1,1),(2,20,2,2),(3,30,3,3),(4,100,5,5)))
        self.assertEqual(d.completions(w),())

    def test_invalid_full_width_fields_no_sync_and_release(self):
        d,c,v=make();api=audio_services(d,None)
        self.assertTrue(d.submit(v,bytes(16),4))
        self.assertTrue(d.queue(v,bytes(16),4,tag=MAX))
        self.assertTrue(d.set_paused(v,True))
        self.assertTrue(d.set_start_delay(v,6))
        self.assertTrue(d.set_volume_ramp(v,0,8))
        old=tuple(d.voices[v].pending)
        c.set_frames(2)
        for h in (True,0,MAX,1.0,[]):
            self.assertEqual(api["audio.dll",RANGE](h,0,1),INVALID)
            self.assertEqual(api["audio.dll",TAG](h,0),INVALID)
        for first,count in ((-1,1),(True,1),(4,1),(1<<32,1),(0,0),(0,True),
                            (0,5),(3,2),(0,(1<<32)+1)):
            self.assertEqual(api["audio.dll",RANGE](v,first,count),INVALID)
        for tag in (-1,MAX+1,False,0.0,None):
            self.assertEqual(api["audio.dll",TAG](v,tag),INVALID)
        self.assertEqual(d.rendered,0)
        self.assertEqual(tuple(d.voices[v].pending),old)
        self.assertEqual(api["audio.dll",TAG](v,MAX),1)
        self.assertEqual(d.rendered,2)
        self.assertEqual(d.state(v).delay,4)
        self.assertEqual(d.voice_automation_state(v).master.remaining,6)
        self.assertEqual(d.completions(v),())
        self.assertTrue(d.release_voice(v))
        self.assertEqual(api["audio.dll",TAG](v,MAX),INVALID)
        self.assertEqual(d.create_voice(),v)
        self.assertEqual(api["audio.dll",TAG](v,MAX),0)

    def test_repeated_named_guest_imports(self):
        self.assertIn(("audio.dll",RANGE),audio_service_placeholders())
        self.assertIn(("audio.dll",TAG),audio_service_placeholders())
        image=parse_pe(guest())
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,audio=True,
                              services=audio_service_placeholders(),backend=backend)
            try:
                cpu.run(10000)
                self.assertEqual(struct.unpack("<6I",cpu.memory.read(image.image_base+0x3100,24)),
                                 (1,2,1,0,INVALID,1))
                self.assertEqual(cpu.audio.queue_state(1).current,(0,40))
                self.assertEqual(cpu.audio.queue_state(1).pending,((99,1),))
                self.assertEqual(cpu.audio.completions(1),())
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()


def guest():
    names=("CreateVoice","SetVoicePaused","SubmitTaggedBuffer","QueueTaggedBuffer",
           RANGE,TAG)
    iat={name:0x20c0+i*8 for i,name in enumerate(names)}
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(name): rel("ff 15",iat[name])
    def buffer(name,frames,tag):
        emit("89 f1");rel("48 8d 15",0x3000)
        emit("41 b8");code.extend(struct.pack("<I",frames))
        emit("49 b9");code.extend(struct.pack("<Q",tag));call(name)
    call("CreateVoice");emit("89 c6")
    emit("89 f1 ba 01 00 00 00");call("SetVoicePaused")
    buffer("SubmitTaggedBuffer",40,0)
    for tag in (10,MAX,MAX,20):
        buffer("QueueTaggedBuffer",1,tag)
    def cancel_range(first,count,out):
        emit("89 f1 ba");code.extend(struct.pack("<I",first))
        emit("41 b8");code.extend(struct.pack("<I",count))
        call(RANGE);rel("89 05",out)
    def cancel_tag(tag,out):
        emit("89 f1 48 ba");code.extend(struct.pack("<Q",tag))
        call(TAG);rel("89 05",out)
    cancel_range(0,1,0x3100)
    cancel_tag(MAX,0x3104)
    cancel_range(0,1,0x3108)
    cancel_tag(0,0x310c)
    cancel_range(0,1,0x3110)
    buffer("QueueTaggedBuffer",1,99);rel("89 05",0x3114)
    emit("48 83 c4 28 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2100,0x20c0)
    data[0x500:0x50a]=b"audio.dll\0"
    for i,name in enumerate(names):
        rva=0x2120+0x40*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4c0+i*8,rva)
        offset=0x400+rva-0x2000
        rec=b"\0\0"+name.encode("ascii")+b"\0"
        data[offset:offset+len(rec)]=rec
    data[0xa00:0xaa0]=bytes(160)
    return data
