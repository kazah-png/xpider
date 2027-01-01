"""Non-consuming completion inspection and exact-prefix acknowledgement."""
import collections
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_audio import Clock, constant_pcm
from tests.test_audio_completion import RECORD, U64, READ, STATS
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image
from xpider_emu.audio import AudioDevice, AUDIO_SYMBOLS, audio_service_placeholders, audio_services
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

PEEK = ("audio.dll", "PeekVoiceCompletions")
ACK = ("audio.dll", "AcknowledgeVoiceCompletions")
BATCH = ("audio.dll", "ReadVoiceCompletions")
OUT = 0x10000


class CompletionAckTests(unittest.TestCase):
    def make(self):
        clock = Clock()
        device = AudioDevice(clock)
        memory = Memory()
        memory.map(OUT, 8192, "rw", b"!"*8192)
        return device, clock, memory, audio_services(device, memory)

    def test_exact_prefix_partial_and_every_field(self):
        dev, clock, mem, api = self.make()
        voice, other = dev.create_voice(), dev.create_voice()
        dev.queue(other, constant_pcm(1, 0), 1, tag=99)
        for tag in (U64, 22, 33):
            dev.queue(voice, constant_pcm(1, 0), 1, tag=tag)
        clock.set_frames(3)
        expected = ((1, U64, 1, 1), (2, 22, 2, 2), (3, 33, 3, 3))
        raw = b"".join(RECORD.pack(*row) for row in expected)
        for _ in range(3):
            self.assertEqual(api[PEEK](voice, OUT, 5), 3)
            self.assertEqual(mem.read(OUT, 160), raw+b"!"*64)
            self.assertEqual(dev.completions(voice), expected)
        for offset in range(0, 96, 8):
            mem.write(OUT, raw)
            mem.write(OUT+offset, (int.from_bytes(raw[offset:offset+8], "little") ^ 1).to_bytes(8, "little"))
            before = mem.read(OUT, 160)
            self.assertEqual(api[ACK](voice, OUT, 3), 0)
            self.assertEqual(mem.read(OUT, 160), before)
            self.assertEqual(dev.completions(voice), expected)
        mem.write(OUT, raw)
        self.assertEqual(api[ACK](voice, OUT, 4), 0)
        self.assertEqual(api[ACK](other, OUT, 1), 0)
        self.assertEqual(api[ACK](voice, OUT, 2), 1)
        self.assertEqual(mem.read(OUT, 96), raw)
        self.assertEqual(api[ACK](voice, OUT, 2), 0)
        self.assertEqual(api[READ](voice, OUT+128), 1)
        self.assertEqual(RECORD.unpack(mem.read(OUT+128, 32)), expected[2])
        self.assertEqual(api[PEEK](voice, OUT, 5), 0)
        self.assertEqual(dev.completions(voice), ())
        self.assertEqual(dev.completions(other), ((1, 99, 1, 1),))
        self.assertEqual(dev.state(voice)[-2:], (3, 3))

    def test_overflow_after_peek_and_new_tail_without_overflow(self):
        dev, clock, mem, api = self.make()
        voice = dev.create_voice()
        for i in range(256):
            dev.queue(voice, constant_pcm(1, 0), 1, tag=i)
            clock.set_frames(i+1)
            dev.sync()
        self.assertEqual(api[PEEK](voice, OUT, 256), 256)
        old = mem.read(OUT, 8192)
        dev.queue(voice, constant_pcm(1, 0), 1, tag=256)
        clock.set_frames(257)
        self.assertEqual(api[ACK](voice, OUT, 256), 0)
        self.assertEqual(mem.read(OUT, 8192), old)
        self.assertEqual(dev.completion_stats(voice), (256, 1))
        self.assertEqual(api[PEEK](voice, OUT, 256), 256)
        self.assertEqual(mem.read(OUT, 32), RECORD.pack(2, 1, 2, 2))
        self.assertEqual(api[ACK](voice, OUT, 255), 1)
        self.assertEqual(api[PEEK](voice, OUT, 1), 1)
        dev.queue(voice, constant_pcm(1, 0), 1, tag=257)
        clock.set_frames(258)
        self.assertEqual(api[ACK](voice, OUT, 1), 1)
        self.assertEqual(dev.completions(voice), ((258,257,258,258),))
        self.assertEqual(dev.completion_stats(voice), (1, 1))
        self.assertEqual(api[BATCH](voice, OUT, 1), 1)
        self.assertEqual(dev.completion_stats(voice), (0, 1))

    def test_full_spans_validation_and_failed_sink(self):
        dev, clock, mem, api = self.make()
        voice = dev.create_voice()
        dev.queue(voice, constant_pcm(1, 0), 1, tag=77)
        clock.set_frames(1)
        mem.map(0x20000, 64, "r", RECORD.pack(1,77,1,1)+bytes(32))
        mem.map(0x21000, 64, "w")
        mem.map(0x22000, 32, "rw")
        mem.map(0x22020, 32, "rw")
        for op in (PEEK, ACK):
            for count in (0,-1,257,U64,True,1.0):
                self.assertEqual(api[op](voice, OUT, count), 0)
            for handle in (0,99,True,1.0):
                self.assertEqual(api[op](handle, OUT, 2), 0)
            for pointer in (0,OUT+8192-63,0x22000,U64-62):
                self.assertEqual(api[op](voice, pointer, 2), 0)
        self.assertEqual(api[PEEK](voice,0x20000,2),0)
        self.assertEqual(api[ACK](voice,0x21000,2),0)
        for records in ([],(),((1,2,3),),((1,2,3,True),),((1,-1,3,4),),((1,U64+1,3,4),)):
            self.assertFalse(dev.acknowledge_completions(voice, records))
        self.assertEqual(dev.rendered, 0)
        with self.assertRaises(RuntimeError):
            dev.read_completions(voice, 1, lambda _: (_ for _ in ()).throw(RuntimeError()), consume=False)
        self.assertEqual(dev.completions(voice), ((1,77,1,1),))
        self.assertEqual(api[PEEK](voice,0x21000,1),1)
        self.assertEqual(api[ACK](voice,0x20000,1),1)
        self.assertEqual(dev.completions(voice), ())
        # Exact address-space endpoint, with read/write permissions.
        dev.queue(voice,constant_pcm(1,0),1,tag=88)
        clock.set_frames(2)
        mem.map((1<<64)-32,32,"rw")
        self.assertEqual(api[PEEK](voice,(1<<64)-32,1),1)
        self.assertEqual(api[ACK](voice,(1<<64)-32,1),1)
        self.assertEqual(dev.completions(voice), ())

    def test_seeded_four_voice_fifo_ledger(self):
        dev, clock, mem, api = self.make()
        voices = [dev.create_voice() for _ in range(4)]
        rows = [collections.deque(maxlen=256) for _ in voices]
        counters = [0]*4
        dropped = [0]*4
        cached = [() for _ in voices]
        rng = random.Random(0xA6C)
        tick=0
        for i in range(4096):
            slot=rng.randrange(4)
            v=voices[slot]
            op=rng.randrange(5)
            if op < 2:
                tag = rng.choice((0,U64,i))
                self.assertTrue(dev.queue(v, constant_pcm(1,0),1,tag=tag))
                tick+=1
                clock.set_frames(tick)
                dev.sync()
                counters[slot]+=1
                if len(rows[slot]) == 256:
                    dropped[slot]+=1
                rows[slot].append((counters[slot],tag,tick,counters[slot]))
            elif op == 2:
                capacity=rng.randint(1,256)
                expected=tuple(rows[slot])[:capacity]
                self.assertEqual(api[PEEK](v,OUT,capacity),len(expected))
                if expected:
                    self.assertEqual(mem.read(OUT,len(expected)*32),
                                     b"".join(RECORD.pack(*row) for row in expected))
                cached[slot]=expected
            elif op == 3 and cached[slot]:
                expected=cached[slot]
                mem.write(OUT,b"".join(RECORD.pack(*row) for row in expected))
                match=tuple(rows[slot])[:len(expected)]==expected
                self.assertEqual(api[ACK](v,OUT,len(expected)),int(match))
                if match:
                    for _ in expected: rows[slot].popleft()
            else:
                capacity=rng.randint(1,8)
                expected=tuple(rows[slot])[:capacity]
                self.assertEqual(api[BATCH](v,OUT,capacity),len(expected))
                for row in expected:
                    self.assertEqual(rows[slot].popleft(),row)
            for j, handle in enumerate(voices):
                self.assertEqual(dev.completions(handle),tuple(rows[j]))
                self.assertEqual(dev.completion_stats(handle),(len(rows[j]),dropped[j]))
        self.assertTrue(dev.release_voice(voices[0]))
        self.assertEqual(api[ACK](voices[0],OUT,1),0)
        self.assertEqual(dev.completions(dev.create_voice()),())

    def test_guest_peek_and_ack_repeated_bindings(self):
        image=parse_pe(guest())
        self.assertEqual(len(AUDIO_SYMBOLS),len(set(AUDIO_SYMBOLS)))
        for key in (PEEK,ACK):
            self.assertIn(key,audio_service_placeholders())
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,audio=True,
                              services=audio_service_placeholders(),backend=backend)
            try:
                cpu.run(max_steps=10000)
                out=image.image_base+0x3140
                first,second=[RECORD.unpack(cpu.memory.read(out+32*i,32)) for i in range(2)]
                self.assertEqual((first[0],first[1],first[3]),(1,0x123456789ABCDEF0,3))
                self.assertEqual((second[0],second[1],second[3]),(2,U64,5))
                self.assertEqual(second[2]-first[2],2)
                self.assertEqual(struct.unpack("<IIQ",cpu.memory.read(out+64,16)),(0,0,0))
                self.assertEqual(struct.unpack("<5I",cpu.memory.read(out+96,20)),(2,2,1,0,1))
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()


def guest():
    names=("CreateVoice","SubmitTaggedBuffer","QueueTaggedBuffer",PEEK[1],PEEK[1],ACK[1],STATS[1])
    iat=[0x20C0+i*8 for i in range(len(names))]
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s)
        code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(i): rel("ff 15",iat[i])
    call(0)
    emit("89 c6")
    for idx,addr,count,tag in ((1,0x3100,3,0x123456789ABCDEF0),(2,0x3110,2,U64)):
        emit("89 f1")
        rel("48 8d 15",addr)
        emit("41 b8");code.extend(struct.pack("<I",count))
        emit("49 b9");code.extend(struct.pack("<Q",tag))
        call(idx)
    emit("b9 00 04 00 00 ff c9 75 fc")
    for j,idx in enumerate((3,4,5,5,6)):
        emit("89 f1")
        rel("48 8d 15",0x3180 if idx==6 else 0x3140)
        emit("41 b8 02 00 00 00")
        call(idx)
        rel("89 05",0x31a0+4*j)
    emit("48 83 c4 28 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2100,0x20C0)
    data[0x500:0x50A]=b"audio.dll\0"
    for i,name in enumerate(names):
        rva=0x2120+0x40*i
        struct.pack_into("<Q",data,0x480+8*i,rva)
        struct.pack_into("<Q",data,0x4C0+8*i,rva)
        raw=b"\0\0"+name.encode("ascii")+b"\0"
        offset=0x400+rva-0x2000
        data[offset:offset+len(raw)]=raw
    data[0xB00:0xB0C]=struct.pack("<6h",100,-100,200,-200,300,-300)
    data[0xB10:0xB18]=struct.pack("<4h",400,-400,500,-500)
    return data
