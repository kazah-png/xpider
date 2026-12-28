"""Planar signed-16 admission using inert numeric frame records."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_audio import Clock, frames_of
from tests.test_audio_surround import pack, reference
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image, IMAGE_BASE
from xpider_emu.audio import (AudioDevice, audio_service_placeholders, audio_services,
                              MAX_BUFFER_FRAMES, MAX_PENDING_BUFFERS)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

FORMATS = ((2, "Planar"), (6, "PlanarSurround51"), (8, "PlanarSurround71"))
U64 = (1 << 64)-1


def planes(rows):
    return tuple(struct.pack("<"+"h"*len(rows), *column) for column in zip(*rows))


def projected(row):
    return row if len(row) == 2 else reference(row)


def make():
    clock = Clock()
    device = AudioDevice(clock)
    return device, clock, device.create_voice()


def inventory(memory, rows):
    pointers = tuple(0x2001 + 0x1000*i for i in range(len(rows[0])))
    for p, contents in zip(pointers, planes(rows)):
        memory.map(p, len(contents), "rw", contents)
    table = struct.pack("<"+"Q"*len(pointers), *pointers)
    memory.map(0x1003, len(table), "rw", table)
    return pointers, table


class PlanarTests(unittest.TestCase):
    def test_seeded_planes_and_snapshot_independent_of_guest_mutation(self):
        rng = random.Random(0x706c616e)
        for channels, suffix in FORMATS:
            rows = [tuple(rng.randrange(-32768, 32768) for _ in range(channels))
                    for _ in range(4096)]
            rows += [tuple(v if i == channel else 0 for i in range(channels))
                     for channel in range(channels) for v in (-32768,-1,0,1,32767)]
            d, clock, h = make()
            payload = tuple(bytearray(p) for p in planes(rows))
            self.assertTrue(d.submit_planar(h, payload, len(rows), tag=U64))
            for p in payload:
                p[:] = bytes(len(p))
            clock.set_frames(len(rows)+1)
            d.sync()
            self.assertEqual(frames_of(d), [projected(row) for row in rows]+[(0,0)])
            self.assertEqual(d.completions(h), ((1,U64,len(rows),len(rows)),))

    def test_planar_and_interleaved_fifo_equivalence(self):
        rng = random.Random(0x517100)
        for rate in (8000,24000,44100,48000,88200,96000):
            for mode in (0,1,2):
                d,c,h = make()
                ref,rc,r = make()
                for device,voice in ((d,h),(ref,r)):
                    self.assertTrue(device.set_sample_rate(voice,rate))
                    self.assertTrue(device.set_resampling_mode(voice,mode))
                    self.assertTrue(device.set_channel_volumes(voice,32768,65536))
                    self.assertTrue(device.set_output_matrix(voice,(0,65536,65536,0)))
                for i, channels in enumerate((6,2,8,2,6)):
                    rows = [tuple(rng.randrange(-100,101) for _ in range(channels)) for _ in range(i+2)]
                    p = planes(rows)
                    q = pack([projected(row) for row in rows])
                    tag = U64-i
                    if i == 0:
                        self.assertTrue(d.submit_planar(h,p,len(rows),True,tag=tag))
                        self.assertTrue(ref.submit(r,q,len(rows),True,tag=tag))
                        self.assertTrue(d.set_loop_count(h,2))
                        self.assertTrue(ref.set_loop_count(r,2))
                    elif i == 3:
                        self.assertTrue(d.queue(h,pack(rows),len(rows),tag=tag))
                        self.assertTrue(ref.queue(r,q,len(rows),tag=tag))
                    else:
                        self.assertTrue(d.queue_planar(h,p,len(rows),tag=tag))
                        self.assertTrue(ref.queue(r,q,len(rows),tag=tag))
                for boundary in (1,3,7,18,40,180):
                    c.set_frames(boundary);rc.set_frames(boundary)
                    self.assertEqual(d.state(h),ref.state(r))
                    self.assertEqual(d.queue_state(h),ref.queue_state(r))
                    self.assertEqual(d.completions(h),ref.completions(r))
                    self.assertEqual(frames_of(d),frames_of(ref))

    def test_direct_layout_limit_and_invalid_retention(self):
        d,c,h = make()
        self.assertTrue(d.submit_planar(h,(bytes(2),bytes(2)),1))
        previous=d.voices[h].pcm
        c.set_frames(1)
        for method in (d.submit_planar,d.queue_planar):
            for p,n in (((),1),((b"",),1),((b"",)*4,1),((b"00",)*7,1),
                        ((b"00",b"0"),1),((b"00",b"000"),1),((b"00",b"00"),True),
                        ((b"00",b"00"),0),((b"00",b"00"),MAX_BUFFER_FRAMES+1),
                        ((2,2),1),([b"00",b"00"],1)):
                self.assertFalse(method(h,p,n))
                self.assertEqual(d.rendered,0)
                self.assertIs(d.voices[h].pcm,previous)
        for channels,_ in FORMATS:
            self.assertTrue(d.submit_planar(h,(bytes(2*MAX_BUFFER_FRAMES),)*channels,
                                            MAX_BUFFER_FRAMES))
            self.assertEqual(len(d.voices[h].pcm),MAX_BUFFER_FRAMES*4)

    def test_twelve_imports_tags_loops_queue_and_aliases(self):
        for channels,suffix in FORMATS:
            d,c,h=make()
            rows=[tuple(range(1,channels+1))]*2
            mem=Memory()
            pointers,table=inventory(mem,rows)
            api=audio_services(d,mem)
            get=lambda action,tagged:api["audio.dll",action+suffix+("Tagged" if tagged else "")+"Buffer"]
            for action in ("Submit","Queue"):
                for tagged in (False,True):
                    self.assertIn(("audio.dll",action+suffix+("Tagged" if tagged else "")+"Buffer"),
                                  audio_service_placeholders())
            self.assertEqual(get("Submit",False)(h,0x1003,2,1),1)
            self.assertTrue(d.set_loop_count(h,1))
            self.assertEqual(get("Queue",False)(h,0x1003,2),1)
            self.assertEqual(get("Queue",True)(h,0x1003,2,U64),1)
            alias=struct.pack("<"+"Q"*channels,*([pointers[0]]*channels))
            mem.write(0x1003,alias)
            for _ in range(MAX_PENDING_BUFFERS-2):
                self.assertEqual(get("Queue",True)(h,0x1003,2,11),1)
            self.assertEqual(get("Queue",True)(h,0x1003,2,99),0)
            for p in pointers:
                mem.write(p,bytes(4))
            mem.write(0x1003,bytes(len(alias)))
            c.set_frames(13)
            self.assertEqual([r[1] for r in d.completions(h)],[0,0,U64,11,11])
            self.assertEqual(frames_of(d),[projected(rows[0])]*8+[projected((1,)*channels)]*4+[(0,0)])
            mem.write(0x1003,table)
            self.assertEqual(get("Submit",True)(h,0x1003,2,U64),1)
            self.assertEqual(d.state(h).flags,1)

    def test_all_table_and_plane_spans_before_clock_or_publication(self):
        for channels,suffix in FORMATS:
            rows=[tuple(range(1,channels+1))]*2
            d,c,h=make()
            self.assertTrue(d.submit(h,bytes(8),2))
            old=d.voices[h].pcm
            c.set_frames(1)
            mem=Memory()
            pointers,tab=inventory(mem,rows)
            size=len(tab)
            mem.map(0x100000,size-1,"r",tab[:-1])
            mem.map(0x110000,size,"w",tab)
            mem.map(0x120000,size//2,"r",tab[:size//2])
            mem.map(0x120000+size//2,size//2,"r",tab[size//2:])
            mem.map(0x130000,3,"r",b"abc")
            mem.map(0x140000,4,"w",b"abcd")
            mem.map(0x150000,2,"r",b"ab")
            mem.map(0x150002,2,"r",b"cd")
            mem.map(0,4,"r",b"abcd") # explicitly reject null even when mapped
            mem.map((1<<64)-3,3,"r",b"abc")
            api=audio_services(d,mem)
            for action in ("Submit","Queue"):
                for tagged in (False,True):
                    cb=api["audio.dll",action+suffix+("Tagged" if tagged else "")+"Buffer"]
                    for address,frames in ((0,2),(0x1004,2),(0x100000,2),(0x110000,2),
                                           (0x120000,2),(U64,2),(0x1003,0),
                                           (0x1003,MAX_BUFFER_FRAMES+1)):
                        self.assertEqual(cb(h,address,frames,7),0)
                        self.assertEqual(d.rendered,0)
                    for i in range(channels): # also check the muted LFE plane
                        for address in (0,0x130000,0x140000,0x150000,U64-2):
                            bad=list(pointers);bad[i]=address
                            mem.write(0x1003,struct.pack("<"+"Q"*channels,*bad))
                            self.assertEqual(cb(h,0x1003,2,7),0)
                            self.assertEqual(d.rendered,0)
                            self.assertIs(d.voices[h].pcm,old)
                        mem.write(0x1003,tab)
                    self.assertEqual(cb(h+99,0x1003,2,7),0)
                    if tagged:
                        for tag in (-1,1<<64,True,1.0):
                            self.assertEqual(cb(h,0x1003,2,tag),0)
                    self.assertEqual(d.rendered,0)
            self.assertFalse(d.voices[h].pending)

    def test_authored_pe_tagged_calls_all_backends(self):
        image,expected=guest()
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,return_from_entry=True)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,audio=True,
                              services=audio_service_placeholders(),backend=backend)
            try:
                cpu.run(10000)
                self.assertEqual(cpu.regs["rax"],2)
                records=struct.unpack("<8Q",cpu.memory.read(image.image_base+0x3100,64))
                self.assertEqual(records[:2],(1,U64))
                self.assertEqual(records[3:6],(2,2,0x1234567887654321))
                self.assertEqual(records[6]-records[2],2)
                self.assertEqual(records[7],4)
                self.assertEqual([x for x in frames_of(cpu.audio) if x!=(0,0)],expected)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()


def guest():
    names=("CreateVoice","SubmitPlanarSurround51TaggedBuffer","QueuePlanarSurround71TaggedBuffer",
           "ReadVoiceCompletions")
    iat={name:0x20c0+i*8 for i,name in enumerate(names)}
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(op,target):
        emit(op);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    rel("ff 15",iat[names[0]])
    emit("89 c6")
    for name,pointer,tag in ((names[1],0x3000,U64),(names[2],0x3040,0x1234567887654321)):
        emit("89 f1");rel("48 8d 15",pointer)
        emit("41 b8 02 00 00 00 49 b9");code.extend(struct.pack("<Q",tag))
        rel("ff 15",iat[name])
    emit("b9 00 04 00 00 ff c9 75 fc")
    emit("89 f1");rel("48 8d 15",0x3100);emit("41 b8 02 00 00 00")
    rel("ff 15",iat[names[3]]);emit("48 83 c4 28 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2100,0x20c0)
    data[0x500:0x50a]=b"audio.dll\0"
    for i,name in enumerate(names):
        rva=0x2120+0x40*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4c0+i*8,rva)
        encoded=b"\0\0"+name.encode()+b"\0"
        at=0x400+rva-0x2000
        data[at:at+len(encoded)]=encoded
    a=[(2,-3,4,999,1,-1),(7,-8,-2,-999,5,-4)]
    b=[(-1,5,4,32767,1,-2,2,3),(8,-9,-5,-32768,3,2,-1,-5)]
    for table, start, rows in ((0x3000,0x3080,a),(0x3040,0x30b0,b)):
        ptrs=[start+4*i for i in range(len(rows[0]))]
        struct.pack_into("<"+"Q"*len(ptrs),data,0xa00+table-0x3000,
                         *(IMAGE_BASE+p for p in ptrs))
        for p,plane in zip(ptrs,planes(rows)):
            at=0xa00+p-0x3000
            data[at:at+len(plane)]=plane
    return parse_pe(data),[reference(v) for v in a+b]
