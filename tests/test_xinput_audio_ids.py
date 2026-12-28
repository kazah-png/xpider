"""Absent virtual headset metadata, with no host audio access or identifiers."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_sse41_extrema import backends
from xpider_emu.input import InputDevice, input_services, input_service_placeholders, parse_script
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

NEW="XInputGetAudioDeviceIds"
OLD="XInputGetDSoundAudioDeviceGuids"
DLLS=("xinput1_4.dll","xinput1_3.dll","xinput9_1_0.dll")
BASE=0x10000
R,RC,C,CC=BASE+1,BASE+33,BASE+65,BASE+97
HIGH=0xfacebeef00000000


class AudioIdTests(unittest.TestCase):
    def setUp(self):
        self.tick=0
        self.d=InputDevice(now=lambda:self.tick)
        self.m=Memory()
        self.m.map(BASE,256,"rw",b"!"*256)
        self.api=input_services(self.d,self.m)

    def modern(self,index=0,r=R,rc=RC,c=C,cc=CC):
        return self.api[DLLS[0],NEW](index,r,rc,c,cc)

    def legacy(self,index=0,r=R,c=C,dll=DLLS[1]):
        return self.api[dll,OLD](index,r,c)

    def prepare(self,render=3,capture=3):
        data=bytearray(b"!"*256)
        struct.pack_into("<I",data,RC-BASE,render)
        struct.pack_into("<I",data,CC-BASE,capture)
        self.m.write(BASE,data)
        return data

    def test_all_optional_pairs_and_exact_capacity(self):
        # All pair selections: omitted, count only, zero-capacity buffer,
        # and a nonzero-capacity buffer (only one WCHAR need be written).
        options=(0,1,2,3)
        for slot in range(4):
            self.d.connect(slot,True)
            for a in options:
                for b in options:
                    for cap in (1,2,0xffffffff):
                        expected=self.prepare(0 if a==2 else cap,0 if b==2 else cap)
                        if a:expected[RC-BASE:RC-BASE+4]=bytes(4)
                        if b:expected[CC-BASE:CC-BASE+4]=bytes(4)
                        if a==3:expected[R-BASE:R-BASE+2]=bytes(2)
                        if b==3:expected[C-BASE:C-BASE+2]=bytes(2)
                        self.assertEqual(self.modern(HIGH|slot,R if a>=2 else 0,RC if a else 0,
                                                     C if b>=2 else 0,CC if b else 0),0)
                        self.assertEqual(self.m.read(BASE,256),expected)
            for dll in DLLS[1:]:
                expected=self.prepare()
                expected[R-BASE:R-BASE+16]=bytes(16)
                expected[C-BASE:C-BASE+16]=bytes(16)
                self.assertEqual(self.legacy(HIGH|slot,dll=dll),0)
                self.assertEqual(self.m.read(BASE,256),expected)

    def test_exact_spans_no_partial_publication_or_timeline(self):
        self.d.events=parse_script("1 0 connected=0")
        self.tick=1
        self.m.map(0x20000,2,"r",b"!!")
        self.m.map(0x21000,1,"rw",b"!")
        self.m.map(0x22000,2,"rw",b"!!")
        self.m.map(0x22002,2,"rw",b"!!")
        self.m.map(0x23000,4,"r",b"!!!!")
        self.m.map(0x24000,15,"rw",b"!"*15)
        self.m.map(2**64-16,16,"rw",b"!"*16)
        expected=self.prepare()
        for args in ((4,R,RC,C,CC),(True,R,RC,C,CC),(-1,R,RC,C,CC),
                     (0,R,0,C,CC),(0,R,RC,C,0),(0,True,RC,C,CC),
                     (0,R,RC,C,-1),(0,R,RC,2**64,CC),
                     (0,R,RC,0x20000,CC),(0,R,RC,0x21000,CC),
                     (0,R,RC,C,0x22000),(0,R,RC,C,0x23000),
                     (0,R,RC,R+1,CC),(0,R,RC,C,RC),
                     (0,RC+2,RC,C,CC),(0,R,CC-1,C,CC),
                     (0,R,RC,2**64-1,CC)):
            self.assertEqual(self.modern(*args),87,args)
            self.assertEqual(self.d.position,0)
            self.assertEqual(self.m.read(BASE,256),expected)
        for args in ((4,R,C),(0,0,C),(0,R,0),(0,R,R+15),(0,R,0x24000),
                     (0,R,0x23000),(0,R,2**64-15),(0,True,C)):
            self.assertEqual(self.legacy(*args),87,args)
            self.assertEqual(self.d.position,0)
            self.assertEqual(self.m.read(BASE,256),expected)
        self.assertEqual(self.modern(0,R,RC,C,CC),1167)
        self.assertEqual(self.d.position,1)
        self.assertEqual(self.m.read(BASE,256),expected)
        self.d.connect(0,True)
        self.assertEqual(self.legacy(0,R,2**64-16),0)
        self.assertEqual(self.m.read(2**64-16,16),bytes(16))
        self.prepare(1,1)
        self.assertEqual(self.modern(0,2**64-2,RC,C,CC),0)
        self.assertEqual(self.m.read(2**64-2,2),bytes(2))

    def test_null_and_zero_capacity_never_dereference_buffer(self):
        self.m.map(0x25000,4,"w",bytes(4))
        self.m.map(0x26000,4,"rw",bytes(4))
        # Count-only is an output; no input read is necessary.
        self.assertEqual(self.modern(0,0,0x25000,0,0),0)
        self.assertEqual(self.modern(0,0xdeadbeef,0x26000,0,0),0)
        self.assertEqual(self.m.read(0x26000,4),bytes(4))
        self.assertEqual(self.modern(0,0,0,0,0),0)
        self.assertEqual(self.modern(1,0,0,0,0),1167)
        self.assertEqual(self.modern(0,R,0x25000,C,CC),87)
        self.assertEqual(input_services(self.d,None)[DLLS[0],NEW](0,0,0,0,0),87)

    def test_seeded_four_slot_metadata_and_no_state_consumption(self):
        rng=random.Random(30130); connected=[True,False,False,False]
        for tick in range(2048):
            self.tick=tick; slot=rng.randrange(4); action=rng.randrange(4)
            if action==0:
                connected[slot]=bool(rng.randrange(2));self.d.connect(slot,connected[slot])
            elif action==1:self.d.apply(slot,{"buttons":rng.getrandbits(32),"rt":rng.randrange(256)})
            elif action==2:self.d.set_vibration(slot,rng.randrange(65536),rng.randrange(65536))
            else:self.api[DLLS[0],"XInputEnable"](rng.randrange(2))
            def snapshot():
                return (self.d.packet(slot),self.d.filtered_packet(slot),self.d.xinput_state(slot),
                        self.d.packet_events(slot),self.d.filtered_packet_events(slot),
                        self.d.button_events(slot),self.d.vibration_events(),self.d.vibration_event_stats(),
                        tuple(self.d._xinput_keystrokes))
            before=snapshot()
            for i,live in enumerate(connected):
                expected=self.prepare()
                if live:
                    for pointer,size in ((R,2),(RC,4),(C,2),(CC,4)):
                        expected[pointer-BASE:pointer-BASE+size]=bytes(size)
                self.assertEqual(self.modern(i),0 if live else 1167)
                self.assertEqual(self.m.read(BASE,256),expected)
                expected=self.prepare()
                if live:
                    for pointer in (R,C):expected[pointer-BASE:pointer-BASE+16]=bytes(16)
                self.assertEqual(self.legacy(i,dll=DLLS[1+tick%2]),0 if live else 1167)
                self.assertEqual(self.m.read(BASE,256),expected)
            self.assertEqual(snapshot(),before)

    def test_version_specific_import_inventory(self):
        placeholders=input_service_placeholders()
        for dll in DLLS:
            self.assertEqual((dll,NEW) in placeholders,dll==DLLS[0])
            self.assertEqual((dll,OLD) in placeholders,dll!=DLLS[0])
            self.assertEqual((dll,NEW) in self.api,dll==DLLS[0])
            self.assertEqual((dll,OLD) in self.api,dll!=DLLS[0])
        for bad in (DLLS[1],DLLS[2]):
            with self.assertRaises(PEExecutionError):
                create_pe_cpu(guest(bad),input_device=True,win32_threads=True)


def guest(modern_dll=DLLS[0]):
    groups=((modern_dll,(NEW,NEW)),(DLLS[1],(OLD,)),(DLLS[2],(OLD,)),
            ("kernel32.dll",("SetLastError","GetLastError")))
    iats=[0x2200+0x20*i for i in range(len(groups))]
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(i,slot=0):rel("ff 15",iats[i]+8*slot)
    def save(i):rel("89 05",0x31c0+4*i)
    emit("b9 7b 00 00 00");call(3)
    for i,index in enumerate((0,2,0)):
        emit("48 b9");code.extend(struct.pack("<Q",HIGH|index))
        offset=i*0x20
        rel("48 8d 15",0x3000+offset)
        rel("4c 8d 05",0x3008+offset)
        rel("4c 8d 0d",0x3010+offset)
        if i==2:emit("48 b8 ff ff ff ff ff ff ff ff")
        else:rel("48 8d 05",0x3018+offset)
        emit("48 89 44 24 20")
        call(0,int(i!=0));save(i)
    for i,dll in enumerate((1,2),3):
        emit("31 c9")
        rel("48 8d 15",0x3080+0x20*(i-3))
        rel("4c 8d 05",0x3090+0x20*(i-3))
        call(dll);save(i)
    call(3,1);save(5);emit("48 83 c4 28 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,20*(len(groups)+1))
    struct.pack_into("<IIIII",data,0x440+20*len(groups),0,0,0,0,0)
    for i,(dll,names) in enumerate(groups):
        ilt=0x2100+0x20*i; label=0x2300+0x20*i
        struct.pack_into("<IIIII",data,0x440+20*i,ilt,0,0,label,iats[i])
        raw=dll.encode()+b"\0";data[label-0x1c00:label-0x1c00+len(raw)]=raw
        for j,name in enumerate(names):
            rva=0x2400+0x60*i+0x30*j
            for table in (ilt,iats[i]):struct.pack_into("<Q",data,table-0x1c00+8*j,rva)
            raw=b"\0\0"+name.encode()+b"\0";data[rva-0x1c00:rva-0x1c00+len(raw)]=raw
    return parse_pe(data)


class AudioIdGuestTests(unittest.TestCase):
    def test_authored_fifth_stack_argument_and_repeated_iat_all_engines(self):
        image=guest()
        with self.assertRaises(PEExecutionError):create_pe_cpu(image,win32_threads=True)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,input_device=True,
                              win32_threads=True,backend=backend)
            try:
                raw=bytearray(b"!"*0xc0)
                for i in range(3):
                    struct.pack_into("<I",raw,i*0x20+8,3)
                    struct.pack_into("<I",raw,i*0x20+24,3)
                expected=raw.copy()
                for at,size in ((0,2),(8,4),(16,2),(24,4),(0x80,64)):
                    expected[at:at+size]=bytes(size)
                cpu.memory.write(IMAGE_BASE+0x3000,raw)
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3000,len(raw)),expected)
                self.assertEqual(struct.unpack("<6I",cpu.memory.read(IMAGE_BASE+0x31c0,24)),
                                 (0,1167,87,0,0,123))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
