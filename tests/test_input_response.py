"""Monotone response curves on synthetic input, independent of raw history."""
from fractions import Fraction
import random
import struct
import unittest

from tests.test_input import Clock
from tests.test_input_calibration import CAL,DEFAULT,KEYS,calibrated
from tests.test_input_button_map import BITS,project as digital
from tests.test_input_analog_map import IDENTITY,project as analog
from tests.test_input_radial import DEFAULT_RADIAL,R,reference,both_bytes
from tests.test_input_axis_buttons import OFF,encode as encode_map
from tests.test_input_packet_events import packet
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.input import InputDevice,input_services,input_service_placeholders,parse_script,_response_curve
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

SET=("input.dll","SetControllerResponseCurves")
GET=("input.dll","GetControllerResponseCurves")
SET_V4=("input.dll","SetControllerFilterProfileV4")
GET_V4=("input.dll","GetControllerFilterProfileV4")
SET_V3=("input.dll","SetControllerFilterProfileV3")
OUT=0x2000
LINEAR=(16384,32768,49152)
DEFAULT_CURVES=(LINEAR,)*6
CURVES=((0,0,65536),(65536,65536,65536),(0,16384,32768),
        (32768,32768,49152),(0,0,0),(32768,49152,65536))


def encode(curves):
    return struct.pack("<18I",*(v for knots in curves for v in knots))


def expected(value,knots,limit):
    x=Fraction(abs(value),limit)
    points=(0,*knots,65536)
    for i in range(4):
        if x<=Fraction(i+1,4):
            t=x*4-i
            y=(points[i]*(1-t)+points[i+1]*t)/65536
            n=int(y*limit+Fraction(1,2))
            return -n if value<0 else n


def projection(raw,profile,radial,curves,mapping):
    cal,buttons,routes=profile
    lt,rt,lx,ly,rx,ry=calibrated(raw[1:],cal)
    pair=(lt,rt,*reference(lx,ly,radial[0]),*reference(rx,ry,radial[1]))
    curved=tuple(expected(v,k,255 if i<2 else 32768 if v<0 else 32767)
                 for i,(v,k) in enumerate(zip(pair,curves)))
    values=analog(curved,routes)
    mask=digital(raw[0],buttons)
    for threshold,target,value in zip((p[0] for p in mapping),(p[1] for p in mapping),
                                     (*values[:2],*(sign*v for v in values[2:] for sign in (1,-1)))):
        if target and value>=threshold:mask|=target
    return (mask,*values)


class ResponseTests(unittest.TestCase):
    def test_exact_exhaustive_axes_and_monotonicity(self):
        for knots in (LINEAR,*CURVES):
            for low,high in ((0,255),(-32768,32767)):
                previous=low
                for v in range(low,high+1):
                    limit=32768 if v<0 else high
                    got=_response_curve(v,knots,limit)
                    self.assertEqual(got,expected(v,knots,limit),(v,knots))
                    self.assertGreaterEqual(got,previous)
                    previous=got
                self.assertEqual(_response_curve(high,knots,high),high)
                if low<0:self.assertEqual(_response_curve(low,knots,-low),low)

    def test_seeded_four_slot_projection_packet_and_edge_ledger(self):
        c=Clock();d=InputDevice(c);rng=random.Random(63102)
        raw=[(0,)*7]*4;connected=[True,False,False,False]
        profiles=[(DEFAULT,BITS,IDENTITY)]*4;radials=[DEFAULT_RADIAL]*4
        curves=[DEFAULT_CURVES]*4;maps=[OFF]*4
        rev=[[0]*4 for _ in range(2)];tick=[[0]*4 for _ in range(2)]
        hist=[[[] for _ in range(4)] for _ in range(2)]
        edges=[[[] for _ in range(4)] for _ in range(2)]
        def visible(i,view):
            return ((projection(raw[i],profiles[i],radials[i],curves[i],maps[i]) if view else raw[i])
                    if connected[i] else None)
        def record(r,t,state):return packet(r,t,0) if state is None else packet(r,t,1,*state)
        for step in range(1536):
            i=rng.randrange(4);c.ticks=step//3
            old=[visible(i,v) for v in range(2)]
            operation=rng.randrange(6)
            new_curves=tuple(tuple(sorted(rng.randrange(65537) for _ in range(3))) for _ in range(6))
            if operation==0:
                curves[i]=new_curves;self.assertTrue(d.set_response_curves(i,curves[i]))
            elif operation==1:
                connected[i]=not connected[i];d.connect(i,connected[i])
            elif operation==2:
                profiles[i]=(rng.choice((DEFAULT,CAL)),tuple(rng.choice((0,*BITS)) for _ in BITS),
                             (2,1,*(rng.randrange(-4,5) for _ in range(4))))
                radials[i]=rng.choice((DEFAULT_RADIAL,R));curves[i]=new_curves
                maps[i]=((128,0x1000),(200,0x2000),(12000,0x4000))+OFF[3:]
                self.assertTrue(d.set_filter_profile(i,*profiles[i],radial=radials[i],axis_buttons=maps[i],response=curves[i]))
            elif operation==3:
                profiles[i]=(DEFAULT,BITS,IDENTITY)
                self.assertTrue(d.set_filter_profile(i,*profiles[i]))
            else:
                raw[i]=(rng.getrandbits(32),rng.randrange(256),rng.randrange(256),
                        *(rng.randrange(-32768,32768) for _ in range(4)))
                self.assertTrue(d.apply(i,dict(zip(("buttons",*KEYS),raw[i]))))
            for view in range(2):
                new=visible(i,view)
                if old[view]!=new:
                    rev[view][i]+=1;tick[view][i]=c.ticks
                    hist[view][i].append(record(rev[view][i],tick[view][i],new))
                before=old[view][0] if old[view] else 0;after=new[0] if new else 0
                if before!=after:edges[view][i].append((c.ticks,after&~before,before&~after))
                get=d.filtered_packet if view else d.packet
                for j in range(4):
                    self.assertEqual(get(j),record(rev[view][j],tick[view][j],visible(j,view)))
                    self.assertEqual((d.filtered_packet_events if view else d.packet_events)(j),tuple(hist[view][j][-256:]))
                    self.assertEqual((d.filtered_button_events if view else d.button_events)(j),tuple(edges[view][j][-256:]))
                    self.assertEqual(d.response_curves(j),curves[j])

    def test_profile_order_same_tick_and_raw_xinput_independence(self):
        c=Clock();d=InputDevice(c,parse_script("1 0 lt=64\n2 0 lt=100\n3 0 connected=0\n4 0 lt=255\n5 0 connected=1"))
        m=Memory();m.map(OUT,512,"rw",b"!"*512);api=input_services(d,m)
        d.set_axis_button_map(0,((80,0x1000),)+OFF[1:])
        c.ticks=2
        profile=(DEFAULT,BITS,(2,1,1,2,3,4))
        curves=((65536,65536,65536),)+DEFAULT_CURVES[1:]
        mapping=(OFF[0],(200,0x2000),*OFF[2:])
        raw=both_bytes(profile,DEFAULT_RADIAL)+encode_map(mapping)+encode(curves)
        m.write(OUT,raw)
        self.assertEqual(api[SET_V4](0,OUT,180),1)
        self.assertEqual(d.filtered_button_events(0),((2,0x1000,0),(2,0x2000,0x1000)))
        self.assertEqual(d.filtered_state(0).right_trigger,255)
        self.assertEqual(d.state(0).left_trigger,100)
        self.assertEqual(d.button_events(0),())
        before=d.xinput_state(0);keys=tuple(d._xinput_keystrokes)
        self.assertEqual(api[GET_V4](0,OUT+200,180),1)
        self.assertEqual(m.read(OUT+199,182),b"!"+raw+b"!")
        self.assertEqual(api[SET_V3](0,OUT,108),1)
        self.assertEqual(d.response_curves(0),curves)
        self.assertEqual(d.xinput_state(0),before);self.assertEqual(tuple(d._xinput_keystrokes),keys)
        c.ticks=4;self.assertTrue(d.set_response_curves(0,DEFAULT_CURVES))
        self.assertIsNone(d.filtered_state(0));c.ticks=5
        self.assertEqual(d.filtered_state(0).right_trigger,255)
        self.assertEqual(d.filtered_button_events(0)[-2:],((3,0,0x2000),(5,0x2000,0)))

    def test_invalid_span_and_final_curve_prevent_sync(self):
        c=Clock();d=InputDevice(c,parse_script("1 0 lt=255"));m=Memory();m.map(OUT,512,"rw")
        m.map(0x3000,90,"rw");m.map(0x305a,90,"rw");m.map(0x4000,180,"r");m.map(0x5000,180,"w")
        api=input_services(d,m);c.ticks=2
        raw=both_bytes((DEFAULT,BITS,IDENTITY),DEFAULT_RADIAL)+encode_map(OFF)+encode(DEFAULT_CURVES)
        m.write(OUT,raw)
        for key,size in ((SET,72),(GET,72),(SET_V4,180),(GET_V4,180)):
            for idx in (-1,4,True,[]):self.assertEqual(api[key](idx,OUT,size),0)
            for ptr in (0,-1,True,0x8000,(1<<64)-size+1):self.assertEqual(api[key](0,ptr,size),0)
            for wrong in (0,size-1,size+1,True,(1<<32)|size):self.assertEqual(api[key](0,OUT,wrong),0)
        self.assertEqual(api[SET_V4](0,0x3000,180),0)
        self.assertEqual(api[SET_V4](0,0x5000,180),0)
        self.assertEqual(api[GET_V4](0,0x4000,180),0)
        for bad in ((0,65536,65535),(0,0,65537),(1,0,1)):
            data=encode((*DEFAULT_CURVES[:5],bad));m.write(OUT,data)
            self.assertEqual(api[SET](0,OUT,72),0)
            m.write(OUT,raw[:108]+data);self.assertEqual(api[SET_V4](0,OUT,180),0)
        self.assertFalse(d.set_response_curves(0,((True,2,3),)+DEFAULT_CURVES[1:]))
        self.assertEqual(d.position,0);self.assertEqual(d.response_curves(0),DEFAULT_CURVES)
        m.map((1<<64)-72,72,"rw")
        self.assertEqual(api[GET](3,(1<<64)-72,72),1)
        self.assertEqual(m.read((1<<64)-72,72),encode(DEFAULT_CURVES))
        self.assertEqual(d.position,0)
        m.write(OUT,encode(CURVES));self.assertEqual(api[SET](0,OUT,72),1)
        self.assertEqual(d.filtered_state(0).left_trigger,255)

    def test_repeated_named_guest_imports_all_engines(self):
        names=(SET_V4[1],GET_V4[1],GET[1])
        code=bytearray.fromhex("48 83 ec 28")
        def rel(op,target):
            code.extend(bytes.fromhex(op));code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        for group in range(2):
            for j,(address,size) in enumerate(((0x5000,180),(0x50c0+group*192,180),(0x5240+group*80,72))):
                code.extend(bytes.fromhex("31 c9"));rel("48 8d 15",address)
                code.extend(bytes.fromhex("41 b8")+struct.pack("<I",size))
                rel("ff 15",0x2200+group*0x40+j*8);rel("89 05",0x52e0+group*12+j*4)
        code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
        image,_=fixture("input.dll",names,bytes(code))
        raw=both_bytes((DEFAULT,BITS,IDENTITY),DEFAULT_RADIAL)+encode_map(OFF)+encode(CURVES)
        for key in (SET,GET,SET_V4,GET_V4):self.assertIn(key,input_service_placeholders())
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,input_device=True,
                              input_script=parse_script("0 0 lt=100"),backend=backend)
            try:
                cpu.memory.map(IMAGE_BASE+0x5000,0x1000,"rw")
                cpu.memory.write(IMAGE_BASE+0x5000,raw);cpu.run(1000)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x52e0,24),struct.pack("<6I",*([1]*6)))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x50c0,180),raw)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x5180,180),raw)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x5240,72),encode(CURVES))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x5290,72),encode(CURVES))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
