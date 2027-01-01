"""Transactional pending playback edits using exclusively inert numeric PCM."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_audio import Clock, frames_of
from tests.test_audio_box import pack
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image
from xpider_emu.audio import AudioDevice, audio_service_placeholders, audio_services
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

SET = "SetVoiceQueuedPlaybackPlan"
MAX = (1 << 64)-1
DESC = 0x10000


def make():
    clock = Clock()
    device = AudioDevice(clock)
    voice = device.create_voice()
    memory = Memory()
    memory.map(DESC, 128, "rw")
    return device, clock, voice, memory, audio_services(device, memory)[("audio.dll", SET)]


def encode(edits):
    return b"".join(struct.pack("<8I", *edit, 0, 0) for edit in edits)


def load(memory, edits):
    memory.write(DESC, encode(edits))


class PlaybackPlanTests(unittest.TestCase):
    def test_replace_incompatible_old_loops_and_trim_multiple_records(self):
        d,c,v,m,edit = make()
        d.submit(v,bytes(4),1,tag=9)
        for i in range(4):
            self.assertTrue(d.queue(v,pack([(j,-j) for j in range(8)]),8,
                                    tag=i,play_region=(1,7),loop_region=(0,2,2)))
        old = tuple(d.voices[v].pending)
        edits = ((3,4,7,0,2,3),(0,3,6,0,0,0),(2,1,7,0,2,2))
        load(m,edits)
        self.assertEqual(edit(v,DESC,len(edits)),1)
        new = tuple(d.voices[v].pending)
        for idx,lo,hi,start,end,repeats in edits:
            self.assertEqual(new[idx],(pack([(j,-j) for j in range(lo,hi)]),
                hi-lo,idx,old[idx][3],(start,end,repeats) if repeats else None,(idx,8,lo,hi)))
        self.assertIs(new[1],old[1])
        self.assertIs(new[2],old[2])
        self.assertEqual(m.read(DESC,96),encode(edits))
        self.assertEqual(d.queue_state(v).current,(9,1))
        self.assertEqual(d.completions(v),())
        # A first valid edit followed by a late invalid retained interval
        # must not narrow the first record or change any other record.
        load(m,((0,4,5,0,0,0),(3,2,7,0,0,0)))
        self.assertEqual(edit(v,DESC,2),0)
        self.assertEqual(tuple(d.voices[v].pending),new)

    def test_full_descriptor_validation_and_post_sync_promotion(self):
        d,c,v,m,edit = make()
        d.submit(v,bytes(4),1,tag=10)
        d.queue(v,bytes(16),4,tag=20)
        d.queue(v,bytes(24),6,tag=30,loop_region=(1,3,2))
        old = tuple(d.voices[v].pending)
        c.set_frames(1)
        good = (0,1,4,0,2,2)
        for invalid in ((good,good),((4,1,4,0,2,2),),((0,4,4,0,0,0),),
                        ((0,0,48001,0,1,1),),((0,0,1,0,1,0),),
                        ((0,1,4,0,4,1),),((0,1,4,1,1,1),),
                        ((0,1,4,0,1,0xffffffff),)):
            load(m,invalid)
            self.assertEqual(edit(v,DESC,len(invalid)),0)
        for word in (6,7):
            data=list((*good,0,0));data[word]=1
            m.write(DESC,struct.pack("<8I",*data))
            self.assertEqual(edit(v,DESC,1),0)
        load(m,(good,))
        m.map(0x20000,31,"r",bytes(31))
        m.map(0x21000,16,"r",bytes(16));m.map(0x21010,16,"r",bytes(16))
        m.map(0x22000,32,"w")
        m.map(MAX-31,32,"r",encode((good,)))
        for ptr in (True,0,MAX-30,0x20000,0x21000,0x22000):
            self.assertEqual(edit(v,ptr,1),0)
        for count in (True,0,5,1<<32,1.0):
            self.assertEqual(edit(v,DESC,count),0)
        for handle in (True,0,MAX,[],1.0):
            self.assertEqual(edit(handle,DESC,1),0)
        self.assertEqual(d.rendered,0)
        self.assertEqual(tuple(d.voices[v].pending),old)
        load(m,(good,(1,0,1,0,0,0)))
        self.assertEqual(edit(v,DESC,2),0)  # index 1 promoted away
        self.assertEqual(d.rendered,1)
        self.assertEqual(d.voice_loop_plan(v),((20,4,None),((30,6,(1,3,2)),)))
        self.assertEqual(edit(v,MAX-31,1),1)
        self.assertEqual(d.voice_play_regions(v).pending,((30,6,1,4),))
        self.assertEqual(d.voice_loop_plan(v).pending,((30,3,(0,2,2)),))
        self.assertEqual(d.completions(v),((1,10,1,1),))

    def test_numeric_lookahead_and_rate_modes(self):
        samples = [(100,-100),(200,300),(400,-700),(800,110),(900,-50)]
        # Select [1,4), loop the first two selected frames twice.
        expanded = samples[1:3]*3+samples[3:4]
        for rate in (8000,44100,48000,95999,96000):
            for mode in (0,1,2):
                snapshots=[]
                for transaction in (False,True):
                    d,c,v,m,edit=make()
                    d.set_sample_rate(v,rate);d.set_resampling_mode(v,mode)
                    d.submit(v,pack([(10,20)]),1,tag=1)
                    if transaction:
                        d.queue(v,pack(samples),5,tag=2,loop_region=(0,1,3))
                        d.queue(v,pack(samples),5,tag=3,loop_region=(0,2,2))
                        edits=((0,1,4,0,2,2),(1,3,5,0,0,0))
                        load(m,edits);self.assertEqual(edit(v,DESC,2),1)
                    else:
                        d.queue(v,pack(expanded),len(expanded),tag=2)
                        d.queue(v,pack(samples[3:5]),2,tag=3)
                    c.set_frames(100);d.sync()
                    snapshots.append((frames_of(d),d.completions(v),d.state(v).consumed_frames))
                self.assertEqual(*snapshots,(rate,mode))

    def test_seeded_four_record_transaction_ledger(self):
        rng=random.Random(9261)
        d,c,v,m,edit=make()
        d.set_paused(v,True)
        for sequence in range(1024):
            d.submit(v,bytes(4),1,tag=900)
            ledger=[]
            for idx in range(4):
                first=rng.randrange(4);last=rng.randrange(first+1,9)
                self.assertTrue(d.queue(v,pack([(j+idx,-j) for j in range(8)]),8,
                                        tag=idx,play_region=(first,last)))
                ledger.append((idx,8,first,last,None))
            for _ in range(3):
                indices=rng.sample(range(4),rng.randrange(1,5))
                entries=[]
                expected=ledger.copy()
                valid=True
                for idx in indices:
                    lo=rng.randrange(8);hi=rng.randrange(lo+1,9)
                    if rng.randrange(2):
                        # Deliberately include valid and invalid subintervals.
                        lo=rng.randrange(ledger[idx][2],ledger[idx][3])
                        hi=rng.randrange(lo+1,ledger[idx][3]+1)
                    length=hi-lo
                    wraps=rng.randrange(3)
                    start=rng.randrange(length) if wraps else 0
                    end=rng.randrange(start+1,length+1) if wraps else 0
                    entries.append((idx,lo,hi,start,end,wraps))
                    valid &= ledger[idx][2]<=lo<hi<=ledger[idx][3]
                    expected[idx]=(idx,8,lo,hi,(start,end,wraps) if wraps else None)
                load(m,entries)
                self.assertEqual(edit(v,DESC,len(entries)),int(valid),sequence)
                if valid:ledger=expected
                self.assertEqual(d.voice_play_regions(v).pending,tuple(i[:4] for i in ledger))
                self.assertEqual(d.voice_loop_plan(v).pending,tuple((i[0],i[3]-i[2],i[4]) for i in ledger))
                for i,item in enumerate(d.voices[v].pending):
                    self.assertEqual(item[0],pack([(j+i,-j) for j in range(ledger[i][2],ledger[i][3])]))
            self.assertEqual(d.completions(v),())

    def test_repeated_named_imports_four_engines(self):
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
        for name,tag in (("SubmitTaggedBuffer",10),("QueueTaggedBuffer",20),("QueueTaggedBuffer",30)):
            emit("89 f1");rel("48 8d 15",0x3000)
            emit("41 b8 04 00 00 00");emit("49 b9");code.extend(struct.pack("<Q",tag));call(name)
        for i,(pointer,count) in enumerate(((0x3040,2),(0x3080,2),(0x30c0,1))):
            emit("89 f1");rel("48 8d 15",pointer)
            emit("41 b8");code.extend(struct.pack("<I",count));call(SET);rel("89 05",0x3100+4*i)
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
        data[0xa40:0xa80]=encode(((1,1,4,0,2,3),(0,2,4,0,0,0)))
        data[0xa80:0xac0]=encode(((0,3,4,0,0,0),(1,0,4,0,0,0)))
        data[0xac0:0xae0]=encode(((1,2,3,0,1,1),))
        image=parse_pe(data)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,audio=True,
                              services=audio_service_placeholders(),backend=backend)
            try:
                cpu.run(10000)
                self.assertEqual(struct.unpack("<3I",cpu.memory.read(image.image_base+0x3100,12)),(1,0,1))
                self.assertEqual(cpu.audio.voice_play_regions(1).pending,((20,4,2,4),(30,4,2,3)))
                self.assertEqual(cpu.audio.voice_loop_plan(1).pending,((20,2,None),(30,1,(0,1,1))))
                self.assertEqual(cpu.audio.completions(1),())
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
