"""Stateful filtered threshold routes over entirely synthetic controller input."""
import random
import struct
import unittest

from tests.test_input import Clock
from tests.test_input_calibration import DEFAULT, KEYS
from tests.test_input_button_map import BITS
from tests.test_input_analog_map import IDENTITY
from tests.test_input_radial import DEFAULT_RADIAL, both_bytes
from tests.test_input_axis_buttons import OFF, LIMITS, encode as encode_map
from tests.test_input_response import DEFAULT_CURVES, encode as encode_curves
from tests.test_input_packet_events import packet
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.input import InputDevice, input_services, input_service_placeholders, parse_script
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

SET,GET="SetControllerAxisButtonReleaseThresholds","GetControllerAxisButtonReleaseThresholds"
SET5,GET5="SetControllerFilterProfileV5","GetControllerFilterProfileV5"
OUT=0x2000
ZERO=(0,)*10


def profile(mapping, release, routes=IDENTITY):
    return (both_bytes((DEFAULT,BITS,routes),DEFAULT_RADIAL)+encode_map(mapping)
            +encode_curves(DEFAULT_CURVES)+struct.pack("<10H",*release))


class HysteresisTests(unittest.TestCase):
    def make(self,script=None):
        c=Clock();d=InputDevice(c,script);m=Memory()
        m.map(OUT,1024,"rw",b"!"*1024)
        api=input_services(d,m)
        return d,c,m,lambda name,*args:api["input.dll",name](*args)

    def test_all_ten_directions_endpoints_and_release_boundary(self):
        d,c,m,call=self.make()
        axes=("lt","rt","lx","lx","ly","ly","rx","rx","ry","ry")
        for i,(axis,limit) in enumerate(zip(axes,LIMITS)):
            sign=-1 if i>=2 and i%2 else 1
            routes=list(OFF);routes[i]=(limit,BITS[i])
            release=list(ZERO);release[i]=limit//2
            d.set_axis_button_map(0,routes)
            m.write(OUT,struct.pack("<10H",*release))
            self.assertEqual(call(SET,0,OUT,20),1)
            for magnitude,want in ((limit-1,0),(limit,BITS[i]),(limit-1,BITS[i]),
                    (limit//2,BITS[i]),(limit//2-1,0),(limit-1,0),(limit,BITS[i]),(0,0)):
                c.ticks+=1
                self.assertTrue(d.apply(0,{axis:sign*magnitude}))
                for _ in range(3):self.assertEqual(d.filtered_state(0).buttons,want)
                self.assertEqual(d.state(0).buttons,0)
                self.assertEqual(struct.unpack_from("<H",d.xinput_state(0),4)[0],0)
            self.assertEqual(call(GET,0,OUT+41,20),1)
            self.assertEqual(m.read(OUT+40,22),b"!"+struct.pack("<10H",*release)+b"!")

    def test_independent_latches_even_with_shared_destination_and_disconnect(self):
        d,c,m,call=self.make()
        routes=((100,0x1000),(120,0x1000))+OFF[2:]
        release=(50,60)+ZERO[2:]
        d.set_axis_button_map(0,routes);d.set_axis_button_release_thresholds(0,release)
        for t,change,want in (
            (1,{"lt":100,"buttons":0x1000},0x1000),
            (2,{"lt":80,"rt":120},0x1000),
            (3,{"lt":49,"buttons":0},0x1000),
            (4,{"rt":60,"lt":80},0x1000),
            (5,{"rt":59},0),
            (6,{"lt":100},0x1000),
            (7,{"lt":80},0x1000)):
            c.ticks=t;d.apply(0,change)
            self.assertEqual(d.filtered_state(0).buttons,want)
        c.ticks=8;d.connect(0,False)
        c.ticks=9;d.connect(0,True)
        self.assertEqual(d.filtered_state(0).buttons,0)
        self.assertEqual(d.axis_button_release_thresholds(0),release)
        self.assertEqual(d.filtered_button_events(0),
                         ((1,0x1000,0),(5,0,0x1000),(6,0x1000,0),(8,0,0x1000)))
        self.assertEqual(d.button_events(0),((1,0x1000,0),(3,0,0x1000)))
        self.assertEqual(d.state(0).left_trigger,80)

    def test_seeded_four_slot_state_machine_and_filtered_revisions(self):
        d,c,m,call=self.make();rng=random.Random(82615)
        raw=[(0,)*7]*4;connected=[True,False,False,False]
        maps=[OFF]*4;releases=[ZERO]*4;held=[[False]*10 for _ in range(4)]
        visible=[raw[0],None,None,None];rev=[0]*4;ticks=[0]*4
        histories=[[] for _ in range(4)];edges=[[] for _ in range(4)]
        for step in range(2048):
            i=rng.randrange(4);c.ticks=step//3;old=visible[i]
            op=rng.randrange(6)
            if op==0:
                mapping=tuple(rng.choice(((0,0),(rng.randint(1,limit),rng.choice(BITS))))
                              for limit in LIMITS)
                release=tuple(rng.randint(0,p) for p,_ in mapping)
                for j,((p,b),(q,a),r,s) in enumerate(zip(maps[i],mapping,releases[i],release)):
                    if (p,b,r)!=(q,a,s):held[i][j]=False
                maps[i],releases[i]=mapping,release
                m.write(OUT,profile(mapping,release))
                self.assertEqual(call(SET5,i,OUT,200),1)
            elif op==1:
                connected[i]=not connected[i];d.connect(i,connected[i])
                if not connected[i]:held[i]=[False]*10
            elif op==2:
                release=tuple(rng.randint(0,p) for p,_ in maps[i])
                for j,(a,b) in enumerate(zip(releases[i],release)):
                    if a!=b:held[i][j]=False
                releases[i]=release
                m.write(OUT,struct.pack("<10H",*release));self.assertEqual(call(SET,i,OUT,20),1)
            else:
                raw[i]=(rng.getrandbits(32),rng.randrange(256),rng.randrange(256),
                        *(rng.randrange(-32768,32768) for _ in range(4)))
                d.apply(i,dict(zip(("buttons",*KEYS),raw[i])))
            if not connected[i]:
                new=None;held[i]=[False]*10
            else:
                mask,*values=raw[i]
                magnitudes=(*values[:2],*(sign*v for v in values[2:] for sign in (1,-1)))
                for j,(value,(press,bit),release) in enumerate(zip(magnitudes,maps[i],releases[i])):
                    threshold=(release or press) if held[i][j] else press
                    held[i][j]=bool(bit and value>=threshold)
                    if held[i][j]:mask|=bit
                new=(mask,*values)
            visible[i]=new
            if old!=new:
                rev[i]+=1;ticks[i]=c.ticks
                histories[i].append(packet(rev[i],ticks[i],int(new is not None),*(new or (0,)*7)))
            before=old[0] if old else 0;after=new[0] if new else 0
            if before!=after:edges[i].append((c.ticks,after&~before,before&~after))
            for j in range(4):
                state=visible[j]
                self.assertEqual(d.filtered_packet(j),packet(rev[j],ticks[j],int(state is not None),*(state or (0,)*7)))
                self.assertEqual(d.filtered_packet_events(j),tuple(histories[j][-256:]))
                self.assertEqual(d.filtered_button_events(j),tuple(edges[j][-256:]))
                self.assertEqual(d.axis_button_release_thresholds(j),releases[j])

    def test_atomic_profile_legacy_map_compatibility_and_rollback(self):
        d,c,m,call=self.make(parse_script("1 0 lt=100\n2 0 lt=75\n3 0 rt=120"))
        routes=((100,0x1000),(120,0x2000))+OFF[2:];release=(50,60)+ZERO[2:]
        raw=profile(routes,release)
        m.write(OUT,raw);self.assertEqual(call(SET5,0,OUT,200),1)
        c.ticks=2
        # A nonpolling getter must not apply either queued update.
        self.assertEqual(call(GET5,0,OUT+210,200),1);self.assertEqual(m.read(OUT+210,200),raw)
        self.assertEqual(d.position,0)
        self.assertEqual(call("GetControllerFilterProfileV4",0,OUT+420,180),1)
        self.assertEqual(m.read(OUT+420,180),raw[:180])
        bad=list(release);bad[-1]=1
        m.write(OUT,profile(routes,bad))
        self.assertEqual(call(SET5,0,OUT,200),0);self.assertEqual(d.position,0)
        self.assertEqual(call("SetControllerFilterProfileV4",0,OUT+420,180),1)
        self.assertEqual(d.filtered_state(0).buttons,0x1000)
        self.assertEqual(d.axis_button_release_thresholds(0),release)
        c.ticks=3
        # The due RT press sees the old profile; this same-tick legacy map
        # change preserves LT's latch, clears RT's old release override.
        changed=(routes[0],(200,0x4000))+OFF[2:]
        d.set_axis_button_map(0,changed)
        self.assertEqual(d.filtered_state(0).buttons,0x1000)
        self.assertEqual(d.axis_button_release_thresholds(0),(50,)+ZERO[1:])
        self.assertEqual(d.filtered_button_events(0),
                         ((1,0x1000,0),(3,0x2000,0),(3,0,0x2000)))
        # Every invalid descriptor is checked before observing new time.
        d.events.append((4,0,{"lt":0}));c.ticks=4
        m.map(0x4000,100,"rw");m.map(0x4064,100,"rw")
        m.map(0x5000,200,"r",raw);m.map(0x6000,200,"w")
        for name,size in ((SET,20),(GET,20),(SET5,200),(GET5,200)):
            for idx in (-1,4,True,[]):self.assertEqual(call(name,idx,OUT,size),0)
            for ptr in (0,-1,True,(1<<64)-size+1):self.assertEqual(call(name,0,ptr,size),0)
            for bad_size in (size-1,size+1,True,1<<32|size):self.assertEqual(call(name,0,OUT,bad_size),0)
        self.assertEqual(call(SET5,0,0x4000,200),0)
        self.assertEqual(call(SET5,0,0x6000,200),0)
        self.assertEqual(call(GET5,0,0x5000,200),0)
        self.assertFalse(d.set_axis_button_release_thresholds(0,(101,)+ZERO[1:]))
        self.assertFalse(d.set_axis_button_release_thresholds(0,(True,)+ZERO[1:]))
        self.assertEqual(d.position,3)
        m.map((1<<64)-200,200,"rw")
        self.assertEqual(call(GET5,0,(1<<64)-200,200),1)
        self.assertEqual(d.position,3)
        self.assertEqual(d.filtered_state(0).buttons,0)

    def test_repeated_named_imports_four_engines(self):
        names=(SET5,GET5,GET)
        code=bytearray.fromhex("48 83 ec 28")
        def emit(s):code.extend(bytes.fromhex(s))
        def rel(op,target):
            emit(op);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        for group in range(2):
            for j,(address,size) in enumerate(((0x3400,200),(0x3600+group*200,200),(0x3a00+group*20,20))):
                emit("31 c9");rel("48 8d 15",address)
                emit("41 b8");code.extend(struct.pack("<I",size))
                rel("ff 15",0x2200+group*0x40+j*8);rel("89 05",0x3100+group*12+j*4)
        emit("48 83 c4 28 31 c0 c3")
        image,_=fixture("input.dll",names,bytes(code))
        raw=profile(((100,0x1000),)+OFF[1:],(50,)+ZERO[1:])
        for name in (SET,GET,SET5,GET5):self.assertIn(("input.dll",name),input_service_placeholders())
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,input_device=True,
                              input_script=parse_script("0 0 lt=100"),backend=backend)
            try:
                cpu.memory.map(IMAGE_BASE+0x3400,200,"r",raw)
                for group in range(2):
                    cpu.memory.map(IMAGE_BASE+0x3600+group*200,200,"rw",b"!"*200)
                    cpu.memory.map(IMAGE_BASE+0x3a00+group*20,20,"rw",b"!"*20)
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100,24),struct.pack("<6I",*([1]*6)))
                for group in range(2):
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3600+group*200,200),raw)
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3a00+group*20,20),raw[-20:])
                self.assertEqual(cpu.input.filtered_state(0).buttons,0x1000)
                self.assertEqual(cpu.input.button_events(0),())
                self.assertEqual(len(cpu.input.filtered_button_events(0)),1)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
