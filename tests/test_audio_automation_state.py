"""Non-consuming synthetic PCM automation metadata, not audio content."""
from fractions import Fraction
import random
import struct
import unittest
from unittest.mock import patch

from pe_loader import parse_pe
from tests.test_audio import Clock, constant_pcm
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image, IMAGE_BASE
from xpider_emu.audio import AudioDevice, audio_service_placeholders, audio_services
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

VOICE = "GetVoiceAutomationState"
DEVICE = "GetDeviceAutomationState"
VSIZE, DSIZE = 88, 24
OUT, DEV = 0x10000, 0x10100
UNITY = 65536
MAX = (1 << 64)-1
HIGH = 0xfacebeef00000000
INITIAL = ((UNITY,), (UNITY, UNITY), (UNITY, 0, 0, UNITY), (48000,), (UNITY,))


def nearest(x):
    return int(x+Fraction(1,2)) if x>=0 else -int(-x+Fraction(1,2))


class Envelope:
    """Independent absolute-frame ledger; no device internals or sync calls."""
    def __init__(self, value):
        self.start = self.target = value
        self.first = self.end = 0

    def snapshot(self, frame):
        if frame >= self.end:
            return self.target, self.target, 0
        ratio = Fraction(frame-self.first, self.end-self.first)
        current = tuple(nearest(a+(b-a)*ratio) for a,b in zip(self.start,self.target))
        return current,self.target,self.end-frame

    def set(self, frame, target, duration):
        self.start = self.snapshot(frame)[0]
        self.target = target
        self.first = frame
        self.end = frame+(duration if self.start!=target else 0)


def voice_bytes(frame, snapshots):
    def group(snapshot,signed=False):
        now,target,remain=snapshot
        return b"".join(int(v).to_bytes(4,"little",signed=signed) for v in (*now,*target))+remain.to_bytes(4,"little")
    return (struct.pack("<Q",frame)+group(snapshots[0])+group(snapshots[1])
            +group(snapshots[2],True)+group(snapshots[3]))


def device_bytes(frame,snapshot):
    now,target,remain=snapshot
    return struct.pack("<QIIII",frame,now[0],target[0],remain,0)


def fixed(value):
    return value,value,0


class AutomationStateTests(unittest.TestCase):
    def make(self):
        c=Clock(); d=AudioDevice(c); m=Memory(); h=d.create_voice()
        m.map(OUT,512,"rw",b"!"*512)
        api=audio_services(d,m)
        return d,c,m,h,api["audio.dll",VOICE],api["audio.dll",DEVICE]

    def test_exact_default_records_and_sync_once(self):
        d,c,m,h,v,g=self.make()
        with patch.object(d,"sync",wraps=d.sync) as sync:
            self.assertEqual(v(h,OUT+1,HIGH|VSIZE),1)
            self.assertEqual(sync.call_count,1)
            self.assertEqual(g(DEV+1,HIGH|DSIZE),1)
            self.assertEqual(sync.call_count,2)
        self.assertEqual(m.read(OUT,VSIZE+2),b"!"+voice_bytes(0,list(map(fixed,INITIAL)))+b"!")
        self.assertEqual(m.read(DEV,DSIZE+2),b"!"+device_bytes(0,fixed(INITIAL[-1]))+b"!")
        self.assertEqual(d.voice_automation_state(h).frame,0)
        self.assertEqual(d.device_automation_state().gain,fixed(INITIAL[-1]))

    def test_seeded_independent_envelope_ledger(self):
        d,c,m,h,v,g=self.make()
        ledger=[Envelope(value) for value in INITIAL]
        rng=random.Random(0x4155544f)
        setters=(lambda target,n:d.set_volume_ramp(h,target[0],n),
                 lambda target,n:d.set_channel_volume_ramp(h,*target,n),
                 lambda target,n:d.set_output_matrix_ramp(h,target,n),
                 lambda target,n:d.set_sample_rate_ramp(h,target[0],n),
                 lambda target,n:d.set_device_volume_ramp(target[0],n))
        bounds=((0,UNITY), (0,UNITY), (-UNITY,UNITY), (8000,96000),(0,UNITY))
        frame=0
        for _ in range(2048):
            frame+=rng.randrange(12)
            c.set_frames(frame)
            i=rng.randrange(5)
            target=tuple(rng.randint(*bounds[i]) for _ in INITIAL[i])
            if rng.randrange(8)==0:target=ledger[i].snapshot(frame)[0]
            duration=rng.randrange(40)
            self.assertTrue(setters[i](target,duration))
            ledger[i].set(frame,target,duration)
            expected=[r.snapshot(frame) for r in ledger]
            self.assertEqual(v(h,OUT,VSIZE),1)
            self.assertEqual(g(DEV,DSIZE),1)
            self.assertEqual(m.read(OUT,VSIZE),voice_bytes(frame,expected))
            self.assertEqual(m.read(DEV,DSIZE),device_bytes(frame,expected[-1]))
        self.assertEqual(d.state(h).source_rate,expected[3][0][0])
        self.assertEqual(d.get_output_matrix(h),expected[2][0])
        self.assertEqual(d.get_device_volume(),expected[-1][0][0])

    def test_bulk_skip_pause_delay_idle_and_backward_clock(self):
        outputs=[]
        for bulk in (False,True):
            d,c,m,h,v,g=self.make()
            d.submit(h,constant_pcm(3,0),3,tag=7)
            d.set_paused(h,True)
            d.set_start_delay(h,120000)
            d.set_volume_ramp(h,0,180001)
            d.set_channel_volume_ramp(h,12345,54321,170000)
            d.set_output_matrix_ramp(h,(-UNITY,UNITY,-UNITY,0),180003)
            d.set_sample_rate_ramp(h,96000,210000)
            d.set_device_volume_ramp(100,190000)
            targets=((0,),(12345,54321),(-UNITY,UNITY,-UNITY,0),(96000,),(100,))
            durations=(180001,170000,180003,210000,190000)
            ledger=[Envelope(current) for current in INITIAL]
            for e,target,duration in zip(ledger,targets,durations):e.set(0,target,duration)
            snapshots=[]
            if not bulk:
                for frame in range(4096,180000,4096):
                    c.set_frames(frame)
                    d.voice_automation_state(h)
            for frame in (180000,180001,180003,210000):
                c.set_frames(frame)
                expected=[e.snapshot(frame) for e in ledger]
                self.assertEqual(v(h,OUT,VSIZE),1)
                self.assertEqual(g(DEV,DSIZE),1)
                self.assertEqual(m.read(OUT,VSIZE),voice_bytes(frame,expected))
                self.assertEqual(m.read(DEV,DSIZE),device_bytes(frame,expected[-1]))
                c.set_frames(frame-1)
                self.assertEqual(v(h,OUT,VSIZE),1)
                self.assertEqual(m.read(OUT,VSIZE),voice_bytes(frame,expected))
                snapshots.append((d.voice_automation_state(h),d.device_automation_state()))
            self.assertEqual(d.position(h),0)
            self.assertEqual(d.completions(h),())
            d.set_paused(h,False)
            c.set_frames(210002)
            self.assertEqual(v(h,OUT,VSIZE),1)
            self.assertFalse(d.voices[h].active)
            self.assertEqual(len(d.completions(h)),1)
            outputs.append((snapshots,d.completions(h),d.capture_pcm()))
        self.assertEqual(*outputs)

    def test_immediate_cancel_retarget_and_reused_voice(self):
        d,c,m,h,v,g=self.make()
        other=d.create_voice()
        d.set_volume_ramp(h,0,10)
        d.set_channel_volume_ramp(h,0,0,11)
        d.set_output_matrix_ramp(h,(-UNITY,0,0,-UNITY),12)
        d.set_sample_rate_ramp(h,8000,13)
        d.set_device_volume_ramp(0,20)
        c.set_frames(3)
        self.assertEqual(v(h,OUT,VSIZE),1)
        master=d.voice_automation_state(h).master.current
        self.assertTrue(d.set_volume_ramp(h,UNITY,2))
        self.assertEqual(d.voice_automation_state(h).master,(master,(UNITY,),2))
        d.set_channel_volumes(h,111,222)
        d.set_output_matrix(h,(3,-4,5,-6))
        d.set_sample_rate(h,9000)
        d.set_device_volume(123)
        expected=[(master,(UNITY,),2),fixed((111,222)),fixed((3,-4,5,-6)),fixed((9000,))]
        self.assertEqual(v(h,OUT,VSIZE),1)
        self.assertEqual(m.read(OUT,VSIZE),voice_bytes(3,expected))
        self.assertEqual(g(DEV,DSIZE),1)
        self.assertEqual(m.read(DEV,DSIZE),device_bytes(3,fixed((123,))))
        self.assertEqual(v(other,OUT,VSIZE),1)
        self.assertEqual(m.read(OUT,VSIZE),voice_bytes(3,list(map(fixed,INITIAL))))
        self.assertTrue(d.release_voice(h))
        self.assertIsNone(d.voice_automation_state(h))
        self.assertEqual(v(h,OUT,VSIZE),0)
        self.assertEqual(d.create_voice(),h)
        self.assertEqual(v(h,OUT,VSIZE),1)
        self.assertEqual(m.read(OUT,VSIZE),voice_bytes(3,list(map(fixed,INITIAL))))

    def test_invalid_span_before_sync_and_full_width_timestamp(self):
        d,c,m,h,v,g=self.make()
        for addr,size,perm in ((0x20000,88,"r"),(0x21000,87,"rw"),
                               (0x22000,44,"rw"),(0x2202c,44,"rw"),
                               (0x23000,23,"rw"),(0x24000,12,"rw"),(0x2400c,12,"rw"),
                               (2**64-VSIZE,VSIZE,"rw")):
            m.map(addr,size,perm,b"!"*size)
        c.set_frames(20)
        for args in ((h,0,VSIZE),(True,OUT,VSIZE),(99,OUT,VSIZE),(h,True,VSIZE),
                     (h,OUT,VSIZE-1),(h,OUT,VSIZE+1),(h,OUT,-1),(h,OUT,True),
                     (h,0x20000,VSIZE),(h,0x21000,VSIZE),(h,0x22000,VSIZE),
                     (h,2**64-VSIZE+1,VSIZE)):
            self.assertEqual(v(*args),0)
        for args in ((0,DSIZE),(True,DSIZE),(DEV,DSIZE-1),(DEV,DSIZE+1),(DEV,-1),
                     (DEV,True),(0x20000,DSIZE),(0x23000,DSIZE),(0x24000,DSIZE),
                     (2**64-DSIZE+1,DSIZE)):
            self.assertEqual(g(*args),0)
        self.assertEqual(d.rendered,0)
        self.assertEqual(m.read(OUT,512),b"!"*512)
        self.assertEqual(m.read(0x21000,87),b"!"*87)
        self.assertEqual(m.read(0x22000,44),b"!"*44)
        self.assertEqual(m.read(0x2202c,44),b"!"*44)
        self.assertEqual(m.read(0x23000,23),b"!"*23)
        self.assertEqual(m.read(0x24000,12),b"!"*12)
        self.assertEqual(m.read(0x2400c,12),b"!"*12)
        d.rendered=(1<<32)+123  # a previously synchronized absolute boundary
        self.assertEqual(v(h,2**64-VSIZE,VSIZE),1)
        self.assertEqual(m.read(2**64-VSIZE,VSIZE),voice_bytes(d.rendered,list(map(fixed,INITIAL))))
        self.assertEqual(g(2**64-DSIZE,DSIZE),1)
        self.assertEqual(m.read(2**64-DSIZE,DSIZE),device_bytes(d.rendered,fixed(INITIAL[-1])))
        d.rendered=MAX+1
        self.assertEqual(v(h,OUT,VSIZE),0)
        self.assertEqual(g(DEV,DSIZE),0)
        self.assertEqual(m.read(OUT,512),b"!"*512)

    def test_authored_guest_reads_repeated_imports(self):
        names=("CreateVoice","SetVoiceVolume","SetDeviceVolume",VOICE,VOICE,DEVICE,DEVICE)
        code=bytearray.fromhex("48 83 ec 28")
        def emit(s):code.extend(bytes.fromhex(s))
        def rel(s,target):
            emit(s)
            code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        def call(i):rel("ff 15",0x2200+8*i)
        def save(i):rel("89 05",0x31e0+4*i)
        call(0);emit("89 c6 89 f1 ba 7b 00 00 00");call(1);save(0)
        emit("b9 2c 01 00 00");call(2);save(1)
        for index,out in ((3,0x3000),(4,0x3058)):
            emit("89 f1")
            rel("48 8d 15",out);emit("41 b8 58 00 00 00");call(index);save(index-1)
        for index,out in ((5,0x30b0),(6,0x30c8)):
            rel("48 8d 0d",out);emit("ba 18 00 00 00");call(index);save(index-1)
        emit("48 83 c4 28 31 c0 c3")
        data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
        struct.pack_into("<II",data,0x98+112+8,0x2040,40)
        struct.pack_into("<IIIII",data,0x440,0x2100,0,0,0x2300,0x2200)
        struct.pack_into("<IIIII",data,0x454,0,0,0,0,0)
        data[0x700:0x70a]=b"audio.dll\0"
        for i,name in enumerate(names):
            rva=0x2340+0x30*i
            for table in (0x500,0x600):struct.pack_into("<Q",data,table+8*i,rva)
            raw=b"\0\0"+name.encode()+b"\0"
            at=rva-0x1c00;data[at:at+len(raw)]=raw
        image=parse_pe(data)
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,audio=True,
                              services=audio_service_placeholders(),backend=backend)
            try:
                cpu.run(10000)
                self.assertEqual(struct.unpack("<6I",cpu.memory.read(IMAGE_BASE+0x31e0,24)),(1,)*6)
                frames=[]
                for out in (0x3000,0x3058):
                    raw=cpu.memory.read(IMAGE_BASE+out,VSIZE)
                    frame=struct.unpack_from("<Q",raw)[0];frames.append(frame)
                    self.assertEqual(raw,voice_bytes(frame,[fixed((123,)),*map(fixed,INITIAL[1:4])]))
                for out in (0x30b0,0x30c8):
                    raw=cpu.memory.read(IMAGE_BASE+out,DSIZE)
                    frame=struct.unpack_from("<Q",raw)[0];frames.append(frame)
                    self.assertEqual(raw,device_bytes(frame,fixed((300,))))
                self.assertEqual(frames,sorted(frames))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
