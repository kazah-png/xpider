"""Deterministic radial stick projection of explicitly scripted input."""
from decimal import Decimal, localcontext
from fractions import Fraction
import random
import struct
import unittest

from tests.test_input import Clock
from tests.test_input_calibration import CAL, DEFAULT, KEYS, calibrated
from tests.test_input_button_map import BITS, project as digital
from tests.test_input_analog_map import IDENTITY, project as analog
from tests.test_input_filter_profile import encode
from tests.test_input_packet_events import packet
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.input import InputDevice, input_services, parse_script, _radial_calibration
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu

SET=("input.dll","SetControllerRadialCalibration")
GET=("input.dll","GetControllerRadialCalibration")
SET_EX=("input.dll","SetControllerFilterProfileEx")
GET_EX=("input.dll","GetControllerFilterProfileEx")
OLD_SET=("input.dll","SetControllerFilterProfile")
OLD_GET=("input.dll","GetControllerFilterProfile")
OUT=0x2000
DEFAULT_RADIAL=((0,0),(0,0))
R=((7000,26000),(1500,32767))


def reference(x,y,pair):
    low,high=pair
    if not high:
        return x,y
    with localcontext() as ctx:
        ctx.prec=60
        radius=Fraction(int((Decimal(x*x+y*y).sqrt()*65536)),65536)
    if radius<=low:
        return 0,0
    magnitude=min(Fraction(1), (radius-low)/(high-low))*32767
    return tuple((-1 if value<0 else 1)*min(32767,int(abs(value)*magnitude/radius+Fraction(1,2)))
                 for value in (x,y))


def projected(raw,profile,radial):
    cal,buttons,routes=profile
    lt,rt,lx,ly,rx,ry=calibrated(raw[1:],cal)
    pair=(*reference(lx,ly,radial[0]),*reference(rx,ry,radial[1]))
    return (digital(raw[0],buttons),*analog((lt,rt,*pair),routes))


def rad_bytes(radial):
    return struct.pack("<4H",*(v for pair in radial for v in pair))


def both_bytes(profile,radial):
    return encode(profile)+rad_bytes(radial)


class RadialTests(unittest.TestCase):
    def test_signed_axis_exhaustion_and_seeded_pair_reference(self):
        for value in range(-32768,32768):
            self.assertEqual(_radial_calibration(value,0,(0,0)),(value,0))
            expected=min(abs(value),32767)
            if value<0:expected=-expected
            self.assertEqual(_radial_calibration(value,0,(0,32767)),(expected,0))
        rng=random.Random(93811)
        pairs=[(0,0),(3,4),(-3,4),(3,-4),(32767,32767),(-32768,-32768),
               (32767,-32768),(-32768,0),(7000,0),(7001,0),(26000,0),
               (25999,0),(4200,5600),(4201,5600),(15600,20800)]
        pairs += [(rng.randrange(-32768,32768),rng.randrange(-32768,32768))
                  for _ in range(4096)]
        for x,y in pairs:
            for radial in ((0,0),(0,32767),(7000,26000),(4,5),
                           (32766,32767)):
                self.assertEqual(_radial_calibration(x,y,radial),reference(x,y,radial))

    def test_calibration_then_radial_then_routes_and_raw_history_unchanged(self):
        clock=Clock();d=InputDevice(clock)
        rng=random.Random(227)
        raw=[(0,)*7]*4;connected=[True,False,False,False]
        profiles=[(DEFAULT,BITS,IDENTITY)]*4;radials=[DEFAULT_RADIAL]*4
        rev=[[0]*4 for _ in range(2)];stamp=[[0]*4 for _ in range(2)]
        hist=[[[] for _ in range(4)] for _ in range(2)]
        def visible(i,view):return ((projected(raw[i],profiles[i],radials[i]) if view else raw[i])
                                    if connected[i] else None)
        def record(r,t,state):return packet(r,t,0) if state is None else packet(r,t,1,*state)
        for step in range(1024):
            i=rng.randrange(4);clock.ticks=step//2
            old=[visible(i,v) for v in range(2)]
            operation=rng.randrange(5)
            if operation==0:
                radials[i]=rng.choice((DEFAULT_RADIAL,R,((0,10000),(0,0))))
                self.assertTrue(d.set_radial_calibration(i,radials[i]))
            elif operation==1:
                connected[i]=not connected[i];d.connect(i,connected[i])
            elif operation==2:
                profiles[i]=(rng.choice((DEFAULT,CAL)),BITS,
                             (2,1,*(rng.randrange(-4,5) for _ in range(4))))
                radials[i]=rng.choice((DEFAULT_RADIAL,R))
                self.assertTrue(d.set_filter_profile(i,*profiles[i],radial=radials[i]))
            elif operation==3:
                profiles[i]=(rng.choice((DEFAULT,CAL)),BITS,IDENTITY)
                self.assertTrue(d.set_filter_profile(i,*profiles[i]))
            else:
                raw[i]=(rng.getrandbits(32),rng.randrange(256),rng.randrange(256),
                        *(rng.randrange(-32768,32768) for _ in range(4)))
                self.assertTrue(d.apply(i,dict(zip(("buttons",*KEYS),raw[i]))))
            for v in range(2):
                new=visible(i,v)
                if old[v]!=new:
                    rev[v][i]+=1;stamp[v][i]=clock.ticks
                    hist[v][i].append(record(rev[v][i],stamp[v][i],new))
                get=d.filtered_packet if v else d.packet
                events=d.filtered_packet_events if v else d.packet_events
                for j in range(4):
                    self.assertEqual(get(j),record(rev[v][j],stamp[v][j],visible(j,v)))
                    self.assertEqual(events(j),tuple(hist[v][j][-256:]))
                    self.assertEqual(d.radial_calibration(j),radials[j])

    def test_atomic_extended_profile_preserves_legacy_layout_and_old_script_projection(self):
        c=Clock();d=InputDevice(c,parse_script("1 0 lx=1000\n2 0 ly=1000\n3 0 connected=0\n4 0 lx=10000\n5 0 connected=1"))
        m=Memory();m.map(OUT,256,"rw",b"!"*256);api=input_services(d,m)
        suppressed=(DEFAULT,BITS,(1,2,0,0,3,4))
        d.set_filter_profile(0,*suppressed)
        c.ticks=2
        radial=((1500,30000),(0,0))
        profile=(DEFAULT,BITS,IDENTITY)
        m.write(OUT,both_bytes(profile,radial))
        self.assertEqual(api[SET_EX](0,OUT,68),1)
        # Both due samples were suppressed by the old routes; a joint
        # identity map + radial dead zone still yields neutral output.
        self.assertEqual(d.filtered_packet_events(0),())
        self.assertEqual(d.packet_event_stats(0),(2,0))
        self.assertEqual(api[GET_EX](0,OUT+81,68),1)
        self.assertEqual(m.read(OUT+80,70),b"!"+both_bytes(profile,radial)+b"!")
        self.assertEqual(api[OLD_GET](0,OUT,60),1)
        self.assertEqual(m.read(OUT,60),encode(profile))
        self.assertEqual(api[OLD_SET](0,OUT,60),1)
        self.assertEqual(d.radial_calibration(0),radial)
        before=d.xinput_state(0);keys=tuple(d._xinput_keystrokes)
        d.set_radial_calibration(0,DEFAULT_RADIAL)
        self.assertEqual(d.xinput_state(0),before)
        self.assertEqual(tuple(d._xinput_keystrokes),keys)
        self.assertEqual(d.filtered_packet_events(0),(packet(1,2,1,lx=1000,ly=1000),))
        c.ticks=4
        self.assertTrue(d.set_radial_calibration(0,R))
        self.assertEqual(d.filtered_packet(0),packet(2,3,0))
        c.ticks=5
        v=reference(10000,1000,R[0])
        self.assertEqual(d.filtered_packet(0),packet(3,5,1,lx=v[0],ly=v[1]))

    def test_invalid_span_or_profile_fails_before_sync_and_preserves_output(self):
        c=Clock();d=InputDevice(c,parse_script("1 0 lx=10000"))
        m=Memory();m.map(OUT,256,"rw",b"!"*256);api=input_services(d,m)
        m.map(0x3000,4,"rw",b"!"*4);m.map(0x3004,4,"rw",b"?"*4)
        m.map(0x4000,68,"r",b"!"*68)
        c.ticks=5
        profile=(DEFAULT,BITS,IDENTITY)
        m.write(OUT,both_bytes(profile,R))
        for key,size in ((SET,8),(GET,8),(SET_EX,68),(GET_EX,68)):
            for idx in (-1,4,True,[]):
                self.assertEqual(api[key](idx,OUT,size),0)
            for ptr in (0,-1,True,0x3000,0x8000,(1<<64)-size+1):
                self.assertEqual(api[key](0,ptr,size),0)
            for bad_size in (0,size-1,size+1,True,(1<<32)|size):
                self.assertEqual(api[key](0,OUT,bad_size),0)
        self.assertEqual(api[GET](0,0x4000,8),0)
        self.assertEqual(api[GET_EX](0,0x4000,68),0)
        for rad in (((0,32768),(0,0)),((2,2),(0,0)),((1,0),(0,0)),((0,10),(4,2))):
            m.write(OUT,rad_bytes(rad))
            self.assertEqual(api[SET](0,OUT,8),0)
            m.write(OUT,both_bytes(profile,rad))
            self.assertEqual(api[SET_EX](0,OUT,68),0)
        self.assertFalse(d.set_radial_calibration(0,((False,5),(0,0))))
        m.write(OUT,both_bytes(profile,R));m.write(OUT+58,b"\1\0")
        self.assertEqual(api[SET_EX](0,OUT,68),0)
        self.assertEqual(d.position,0)
        self.assertEqual(d.radial_calibration(0),DEFAULT_RADIAL)
        self.assertEqual(d.filter_profile(0),profile)
        self.assertEqual(api[GET](3,OUT+81,8),1)
        self.assertEqual(m.read(OUT+80,10),b"!"+bytes(8)+b"!")
        self.assertEqual(d.position,0)
        m.write(OUT,rad_bytes(R))
        self.assertEqual(api[SET](3,OUT,8),1)
        self.assertEqual(d.position,1)
        self.assertEqual(d.radial_calibration(3),R)
        self.assertEqual(d.radial_calibration(0),DEFAULT_RADIAL)


class RadialGuestTests(unittest.TestCase):
    def test_repeated_extended_profile_imports_on_all_engines(self):
        code=bytearray.fromhex("48 83 ec 28")
        def rel(op,target):
            code.extend(bytes.fromhex(op));code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        for i in range(2):
            for j in range(3):
                code.extend(bytes.fromhex("31 c9"))
                rel("48 8d 15",(0x3000,0x3050,0x30a0)[j])
                code.extend(bytes.fromhex("41 b8 44 00 00 00"))
                rel("ff 15",0x2200+i*0x40+j*8);rel("89 05",0x3100+i*12+j*4)
        code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
        image,_=fixture("input.dll",(SET_EX[1],GET_EX[1],"GetControllerFilteredState"),bytes(code))
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        raw=(0x80401000,20,100,-120,5600,1234,-32768)
        profile=(CAL,tuple(reversed(BITS)),(2,1,-4,3,0,-1))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,input_device=True,backend=backend)
            try:
                cpu.input.apply(0,dict(zip(("buttons",*KEYS),raw)))
                cpu.memory.write(IMAGE_BASE+0x3000,both_bytes(profile,R))
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3050,68),both_bytes(profile,R))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x30a0,16),
                                 struct.pack("<IBBhhhh2x",*projected(raw,profile,R)))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100,24),struct.pack("<6I",*([1]*6)))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
