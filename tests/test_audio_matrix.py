"""Numerical stereo routing records; no music or device playback."""
import random
import struct
import unittest
from fractions import Fraction

from pe_loader import parse_pe
from tests.test_audio import Clock, frames_of, constant_pcm
from tests.test_audio_ramp import gain
from tests.test_tls import build_image
from xpider_emu import codegen
from xpider_emu.audio import AudioDevice, audio_services, audio_service_placeholders
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

U = 65536
IDENTITY = (U, 0, 0, U)
SRC = 0x50000000
OUT = 0x50001000


def nearest(value):
    value = Fraction(value)
    if value < 0:
        return -nearest(-value)
    integer, rem = divmod(value.numerator, value.denominator)
    return integer + (2*rem >= value.denominator)


def route(frame, matrix, master, channels):
    return tuple(nearest(sum(Fraction(s*c,U) for s,c in zip(frame,row))
                         *Fraction(master,U)*Fraction(g,U))
                 for row,g in zip((matrix[:2],matrix[2:]),channels))


def clip(x):
    return max(-32768,min(32767,x))


class MatrixTests(unittest.TestCase):
    def make(self):
        clock=Clock()
        device=AudioDevice(clock)
        return device,clock,device.create_voice()

    def test_seeded_signed_matrices_and_final_mix_against_fraction(self):
        rng=random.Random(616)
        device,clock,h=self.make()
        second=device.create_voice()
        expected=[]
        edge=[-U,-U+1,-32768,-1,0,1,32768,U-1,U]
        for batch in range(128):
            frames=[]
            for handle in (h,second):
                matrix=tuple(rng.choice(edge) if batch%2 else rng.randint(-U,U) for _ in range(4))
                master=rng.randrange(U+1)
                channels=(rng.randrange(U+1),rng.randrange(U+1))
                pcm=[tuple(rng.randrange(-32768,32768) for _ in range(2)) for _ in range(8)]
                self.assertTrue(device.set_output_matrix(handle,matrix))
                self.assertTrue(device.set_volume(handle,master))
                self.assertTrue(device.set_channel_volumes(handle,*channels))
                self.assertTrue(device.submit(handle,b"".join(struct.pack("<hh",*f) for f in pcm),8))
                frames.append([route(f,matrix,master,channels) for f in pcm])
            expected.extend(tuple(clip(a+b) for a,b in zip(x,y)) for x,y in zip(*frames))
            clock.set_frames((batch+1)*8)
            device.sync()
        self.assertEqual(frames_of(device),expected)
        self.assertEqual(device.state(h).completed_buffers,128)
        self.assertEqual(device.state(second).consumed_frames,1024)

    def test_no_intermediate_clip_or_rounding(self):
        device,clock,h=self.make()
        second=device.create_voice()
        # First voice adds both inputs into both rows (outside s16);
        # second cancels most of that signal before the final clip.
        device.set_output_matrix(h,(U,U,-U,-U))
        device.set_output_matrix(second,(U,0,0,U))
        device.submit(h,constant_pcm(1,30000,30000),1)
        device.submit(second,constant_pcm(1,-30000,30000),1)
        clock.set_frames(1);device.sync()
        self.assertEqual(frames_of(device),[(30000,-30000)])
        # Each half contribution is exactly 0.5. Round the sum once,
        # including the signed negative midpoint, not each term.
        device.set_output_matrix(h,(U//2,U//2,-U//2,-U//2))
        device.submit(h,constant_pcm(1,1,1),1)
        clock.set_frames(2);device.sync()
        self.assertEqual(frames_of(device)[-1],(1,-1))
        device.set_volume(h,U//2)
        device.submit(h,constant_pcm(1,1,1),1)
        clock.set_frames(3);device.sync()
        self.assertEqual(frames_of(device)[-1],(1,-1))

    def test_matrix_change_with_ramps_delay_and_fractional_cursor(self):
        device,clock,h=self.make()
        device.set_sample_rate(h,24000);device.set_resampling_mode(h,1)
        pcm=[(12000,-10000),(20000,-3000),(-2000,3000),(7000,8000)]
        device.submit(h,b"".join(struct.pack("<hh",*f) for f in pcm),4,loop=True)
        device.set_volume_ramp(h,20000,12)
        device.set_channel_volume_ramp(h,32768,10000,8)
        device.set_start_delay(h,2)
        clock.set_frames(5)
        matrix=(0,U,-U,0)
        self.assertTrue(device.set_output_matrix(h,matrix))
        self.assertEqual(device.state(h).phase,24000)
        clock.set_frames(12);device.sync()
        expected=[(0,0),(0,0)]
        for n in range(2,12):
            q,r=divmod(n-2,2)
            a,b=pcm[q%4],pcm[(q+1)%4]
            frame=tuple(nearest(Fraction(x*(2-r)+y*r,2)) for x,y in zip(a,b))
            expected.append(route(frame,IDENTITY if n<5 else matrix,gain(U,20000,n,12),
                                  (gain(U,32768,n,8),gain(U,10000,n,8))))
        self.assertEqual(frames_of(device),expected)
        self.assertEqual(device.state(h).position,1)
        self.assertEqual(device.state(h).phase,0)

    def test_matrix_lifetime_pause_mono_queue_and_reuse(self):
        device,clock,h=self.make()
        coefficients=[U,-U,U//2,U//2]
        self.assertTrue(device.set_output_matrix(h,coefficients))
        coefficients[0]=0
        self.assertEqual(device.get_output_matrix(h),(U,-U,U//2,U//2))
        device.submit(h,struct.pack("<h",12345),1,channels=1)
        device.queue(h,constant_pcm(1,1000,2000),1)
        device.set_paused(h,True)
        clock.set_frames(2);device.set_paused(h,False)
        clock.set_frames(4);device.sync()
        self.assertEqual(frames_of(device),[(0,0),(0,0),(0,12345),(-1000,1500)])
        self.assertTrue(device.stop_voice(h))
        self.assertEqual(device.get_output_matrix(h),(U,-U,U//2,U//2))
        self.assertTrue(device.release_voice(h))
        self.assertEqual(device.create_voice(),h)
        self.assertEqual(device.get_output_matrix(h),IDENTITY)

    def test_checked_guest_records_and_no_invalid_sync(self):
        device,clock,h=self.make()
        mem=Memory();mem.map(SRC,32,"rw");mem.map(OUT,32,"rw",b"!"*32)
        mem.map(OUT+64,16,"r",b"!"*16)
        callbacks=audio_services(device,mem)
        setm=callbacks[("audio.dll","SetVoiceOutputMatrix")]
        getm=callbacks[("audio.dll","GetVoiceOutputMatrix")]
        matrix=(U,-U,0,U//2)
        mem.write(SRC+16,struct.pack("<4i",*matrix))
        device.submit(h,constant_pcm(1,1000,-1000),1,loop=True)
        clock.set_frames(1)
        for args in ((99,SRC,16),(True,SRC,16),(h,0,16),(h,SRC+17,16),
                     (h,SRC,15),(h,SRC,17),(h,SRC,-4294967280),(h,SRC,16.0)):
            self.assertEqual(setm(*args),0)
        for args in ((99,OUT,16),(h,0,16),(h,OUT+17,16),(h,OUT+64,16),(h,OUT,15)):
            self.assertEqual(getm(*args),0)
        for coeffs in ((U+1,0,0,0),(-U-1,0,0,0),(True,0,0,0),(1.2,0,0,0),(0,0,0)):
            self.assertFalse(device.set_output_matrix(h,coeffs))
        mem.write(SRC,struct.pack("<4i",U+1,0,0,0))
        self.assertEqual(setm(h,SRC,16),0)
        self.assertEqual(device.rendered,0)
        self.assertEqual(mem.read(OUT,32),b"!"*32)
        self.assertEqual(setm(h,SRC+16,(123<<32)|16),1)
        mem.write(SRC+16,bytes(16))  # input was snapshotted
        self.assertEqual(getm(h,OUT+16,16),1)
        self.assertEqual(mem.read(OUT,32),b"!"*16+struct.pack("<4i",*matrix))
        clock.set_frames(2);device.sync()
        self.assertEqual(frames_of(device),[(1000,-1000),(2000,-500)])

    def test_zero_matrix_still_consumes_and_preserves_completion(self):
        device,clock,h=self.make()
        device.set_output_matrix(h,(0,0,0,0))
        device.submit(h,constant_pcm(2,32767,-32768),2,tag=17)
        clock.set_frames(2);device.sync()
        self.assertEqual(frames_of(device),[(0,0)]*2)
        self.assertEqual(device.completions(h),((1,17,2,2),))


def guest():
    names=("CreateVoice","SetVoiceOutputMatrix","GetVoiceOutputMatrix","SubmitBuffer")
    iat={name:0x20c0+i*8 for i,name in enumerate(names)}
    code=bytearray.fromhex("48 83 ec 28")
    def emit(hexstr): code.extend(bytes.fromhex(hexstr))
    def rel(op,target):
        emit(op);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    rel("ff 15",iat["CreateVoice"]);emit("89 c6")
    for symbol,pointer,count,result in (("SetVoiceOutputMatrix",0x3100,16,0x3170),
                                         ("GetVoiceOutputMatrix",0x3110,16,0x3174),
                                         ("SubmitBuffer",0x3120,3,0x3178)):
        emit("89 f1");rel("48 8d 15",pointer);emit("41 b8");code.extend(struct.pack("<I",count))
        emit("45 31 c9");rel("ff 15",iat[symbol]);rel("89 05",result)
    emit("b9 00 04 00 00 ff c9 75 fc 48 83 c4 28 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2100,0x20c0)
    data[0x500:0x50a]=b"audio.dll\0"
    for i,symbol in enumerate(names):
        rva=0x2120+0x40*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4c0+i*8,rva)
        raw=b"\0\0"+symbol.encode("ascii")+b"\0"
        at=0x400+rva-0x2000
        data[at:at+len(raw)]=raw
    data[0xb00:0xb10]=struct.pack("<4i",0,U,-U,U//2)
    data[0xb20:0xb2c]=struct.pack("<6h",10,20,-30,40,50,-60)
    return parse_pe(data)


class MatrixGuestTests(unittest.TestCase):
    def test_guest_matrix_roundtrip_and_numeric_frames_all_engines(self):
        image=guest()
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,return_from_entry=True)
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            cpu=create_pe_cpu(image,return_from_entry=True,audio=True,backend=backend,
                              services=audio_service_placeholders())
            try:
                cpu.run(10000);cpu.audio.sync();base=image.image_base
                self.assertEqual(struct.unpack("<3I",cpu.memory.read(base+0x3170,12)),(1,1,1))
                self.assertEqual(cpu.memory.read(base+0x3110,16),struct.pack("<4i",0,U,-U,U//2))
                self.assertEqual([f for f in frames_of(cpu.audio) if f!=(0,0)],
                                 [(20,0),(40,50),(-60,-80)])
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()


if __name__=="__main__":unittest.main()
