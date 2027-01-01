"""Checked final analog-to-button routing in the synthetic controller view."""
import random
import struct
import unittest

from tests.test_input import Clock
from tests.test_input_calibration import CAL, DEFAULT, KEYS
from tests.test_input_button_map import BITS
from tests.test_input_analog_map import IDENTITY
from tests.test_input_radial import projected, both_bytes, DEFAULT_RADIAL, R
from tests.test_input_packet_events import packet
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.input import InputDevice, input_services, input_service_placeholders, parse_script
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

SET=("input.dll","SetControllerAxisButtonMap")
GET=("input.dll","GetControllerAxisButtonMap")
SET_V3=("input.dll","SetControllerFilterProfileV3")
GET_V3=("input.dll","GetControllerFilterProfileV3")
SET_EX=("input.dll","SetControllerFilterProfileEx")
GET_EX=("input.dll","GetControllerFilterProfileEx")
OUT=0x2000
OFF=((0,0),)*10
LIMITS=(255,255,32767,32768,32767,32768,32767,32768,32767,32768)


def encode(mapping):
    return struct.pack("<20H",*(v for pair in mapping for v in pair))


def projection(raw, profile, radial, mapping):
    buttons, lt, rt, lx, ly, rx, ry = projected(raw,profile,radial)
    fields=(lt,rt,lx,-lx,ly,-ly,rx,-rx,ry,-ry)
    for (threshold, target), v in zip(mapping,fields):
        if threshold and v >= threshold:
            buttons |= target
    return (buttons,lt,rt,lx,ly,rx,ry)


class AxisButtonTests(unittest.TestCase):
    def test_exact_threshold_endpoints_and_shared_destinations(self):
        c=Clock();d=InputDevice(c)
        axes=("lt","rt","lx","lx","ly","ly","rx","rx","ry","ry")
        for i,(axis,limit) in enumerate(zip(axes,LIMITS)):
            target=BITS[i]
            for threshold in (1,limit//2,limit):
                routes=list(OFF);routes[i]=(threshold,target)
                self.assertTrue(d.set_axis_button_map(0,routes))
                sign=-1 if i>=2 and i%2 else 1
                for magnitude in (0,threshold-1,threshold,limit):
                    self.assertTrue(d.apply(0,{axis:sign*magnitude}))
                    self.assertEqual(d.filtered_state(0).buttons,target if magnitude>=threshold else 0)
                    self.assertEqual(d.state(0).buttons,0)
                d.apply(0,{axis:0})
        rules=((10,0x1000),(20,0x1000),(1,0x1000))+OFF[3:]
        d.set_axis_button_map(0,rules);c.ticks=1
        d.apply(0,{"lt":10,"buttons":0x80000000})
        c.ticks=2;d.apply(0,{"rt":20,"lt":0})
        c.ticks=3;d.apply(0,{"buttons":0x80001000,"rt":0})
        c.ticks=4;d.apply(0,{"buttons":0x80000000,"lx":1})
        c.ticks=5;d.apply(0,{"lx":0})
        self.assertEqual(d.filtered_button_events(0)[-2:],((1,0x80001000,0),(5,0,0x1000)))
        self.assertEqual(d.button_events(0)[-3:],((1,0x80000000,0),(3,0x1000,0),(4,0,0x1000)))
        self.assertEqual(struct.unpack_from("<H",d.xinput_state(0),4)[0],0)

    def test_seeded_four_slot_projection_packet_and_edge_ledger(self):
        c=Clock();d=InputDevice(c);rng=random.Random(632184)
        raw=[(0,)*7]*4;connected=[True,False,False,False]
        profiles=[(DEFAULT,BITS,IDENTITY)]*4;radials=[DEFAULT_RADIAL]*4;maps=[OFF]*4
        rev=[[0]*4 for _ in range(2)];tick=[[0]*4 for _ in range(2)]
        packet_history=[[[] for _ in range(4)] for _ in range(2)]
        edges=[[[] for _ in range(4)] for _ in range(2)]
        def visible(i,view):
            return ((projection(raw[i],profiles[i],radials[i],maps[i]) if view else raw[i])
                    if connected[i] else None)
        def record(r,t,state):return packet(r,t,0) if state is None else packet(r,t,1,*state)
        def new_map():
            return tuple(rng.choice(((0,0),(1,rng.choice(BITS)),(rng.randint(1,limit),rng.choice(BITS))))
                         for limit in LIMITS)
        for step in range(2048):
            i=rng.randrange(4);c.ticks=step//3
            old=[visible(i,v) for v in range(2)]
            operation=rng.randrange(7)
            if operation==0:
                maps[i]=new_map();self.assertTrue(d.set_axis_button_map(i,maps[i]))
            elif operation==1:
                connected[i]=not connected[i];d.connect(i,connected[i])
            elif operation==2:
                profiles[i]=(rng.choice((DEFAULT,CAL)),tuple(rng.choice((0,*BITS)) for _ in BITS),
                             (2,1,*(rng.randrange(-4,5) for _ in range(4))))
                radials[i]=rng.choice((DEFAULT_RADIAL,R));maps[i]=new_map()
                self.assertTrue(d.set_filter_profile(i,*profiles[i],radial=radials[i],axis_buttons=maps[i]))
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
                    packet_history[view][i].append(record(rev[view][i],tick[view][i],new))
                before=old[view][0] if old[view] else 0
                after=new[0] if new else 0
                if before!=after:edges[view][i].append((c.ticks,after&~before,before&~after))
                get=d.filtered_packet if view else d.packet
                get_packet_events=d.filtered_packet_events if view else d.packet_events
                get_edges=d.filtered_button_events if view else d.button_events
                stats=d.filtered_button_event_stats if view else d.button_event_stats
                for j in range(4):
                    self.assertEqual(get(j),record(rev[view][j],tick[view][j],visible(j,view)))
                    self.assertEqual(get_packet_events(j),tuple(packet_history[view][j][-256:]))
                    self.assertEqual(get_edges(j),tuple(edges[view][j][-256:]))
                    self.assertEqual(stats(j),(min(256,len(edges[view][j])),max(0,len(edges[view][j])-256)))
                    self.assertEqual(d.axis_button_map(j),maps[j])

    def test_atomic_profile_same_tick_analog_routing_and_hidden_latches(self):
        c=Clock();d=InputDevice(c,parse_script("1 0 lt=10\n2 0 lt=20\n3 0 connected=0\n4 0 lt=255\n5 0 connected=1"))
        m=Memory();m.map(OUT,512,"rw",b"!"*512);api=input_services(d,m)
        old=((10,0x1000),)+OFF[1:];new=(OFF[0],(20,0x2000),*OFF[2:])
        d.set_axis_button_map(0,old)
        c.ticks=2
        profile=(DEFAULT,BITS,(2,1,1,2,3,4))
        raw=both_bytes(profile,DEFAULT_RADIAL)+encode(new)
        m.write(OUT,raw)
        self.assertEqual(api[SET_V3](0,OUT,108),1)
        self.assertEqual(d.filtered_button_events(0),((1,0x1000,0),(2,0x2000,0x1000)))
        self.assertEqual(d.filtered_packet_event_stats(0),(3,0))
        self.assertEqual(d.button_event_stats(0),(0,0))
        self.assertEqual(d.filtered_state(0).right_trigger,20)
        before=d.xinput_state(0);keys=tuple(d._xinput_keystrokes)
        self.assertEqual(api[GET_V3](0,OUT+120,108),1)
        self.assertEqual(m.read(OUT+119,110),b"!"+raw+b"!")
        self.assertEqual(api[GET_EX](0,OUT+250,68),1)
        self.assertEqual(api[SET_EX](0,OUT+250,68),1)
        self.assertEqual(d.axis_button_map(0),new)
        self.assertEqual(d.xinput_state(0),before)
        self.assertEqual(tuple(d._xinput_keystrokes),keys)
        c.ticks=4;d.set_axis_button_map(0,(OFF[0],(255,0x4000),*OFF[2:]))
        self.assertEqual(d.filtered_packet(0),packet(4,3,0))
        c.ticks=5
        self.assertEqual(d.filtered_state(0).buttons,0x4000)
        self.assertEqual(d.filtered_button_events(0)[-2:],((3,0,0x2000),(5,0x4000,0)))

    def test_invalid_span_and_final_field_reject_without_sync(self):
        c=Clock();d=InputDevice(c,parse_script("1 0 lt=255"))
        m=Memory();m.map(OUT,512,"rw",b"!"*512)
        m.map(0x3000,54,"rw");m.map(0x3036,54,"rw")
        m.map(0x4000,108,"r");m.map(0x5000,108,"w")
        api=input_services(d,m)
        c.ticks=2
        raw=both_bytes((DEFAULT,BITS,IDENTITY),DEFAULT_RADIAL)+encode(OFF)
        m.write(OUT,raw)
        for key,size in ((SET,40),(GET,40),(SET_V3,108),(GET_V3,108)):
            for idx in (-1,4,True,[]):
                self.assertEqual(api[key](idx,OUT,size),0)
            for ptr in (0,-1,True,0x8000,(1<<64)-size+1):
                self.assertEqual(api[key](0,ptr,size),0)
            for wrong_size in (0,size-1,size+1,True,(1<<32)|size):
                self.assertEqual(api[key](0,OUT,wrong_size),0)
        self.assertEqual(api[SET_V3](0,0x3000,108),0)
        self.assertEqual(api[SET_V3](0,0x5000,108),0)
        self.assertEqual(api[GET_V3](0,0x4000,108),0)
        for i,invalid in ((0,(256,1)),(2,(32768,1)),(3,(32769,1)),(9,(1,0)),
                          (9,(0,1)),(9,(1,0x0300)),(9,(1,0x0800))):
            route=list(OFF);route[i]=invalid
            m.write(OUT,encode(route))
            self.assertEqual(api[SET](0,OUT,40),0)
            m.write(OUT,raw[:68]+encode(route))
            self.assertEqual(api[SET_V3](0,OUT,108),0)
        self.assertFalse(d.set_axis_button_map(0,((True,1),)+OFF[1:]))
        m.write(OUT,raw);m.write(OUT+58,b"\1\0")
        self.assertEqual(api[SET_V3](0,OUT,108),0)
        self.assertEqual(d.position,0)
        self.assertEqual(d.filter_profile(0),(DEFAULT,BITS,IDENTITY))
        self.assertEqual(d.axis_button_map(0),OFF)
        m.map((1<<64)-40,40,"rw")
        self.assertEqual(api[GET](0,(1<<64)-40,40),1)
        self.assertEqual(m.read((1<<64)-40,40),bytes(40))
        self.assertEqual(d.position,0)
        m.write(OUT,encode(((255,1),)+OFF[1:]))
        self.assertEqual(api[SET](0,OUT,40),1)
        self.assertEqual(d.filtered_state(0).buttons,1)

    def test_repeated_named_guest_imports_all_engines(self):
        names=(SET_V3[1],GET_V3[1],GET[1])
        code=bytearray.fromhex("48 83 ec 28")
        def rel(op,target):
            code.extend(bytes.fromhex(op));code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        for group in range(2):
            for j,(address,size) in enumerate(((0x3000,108),(0x3070+group*112,108),(0x3150+group*48,40))):
                code.extend(bytes.fromhex("31 c9"))
                rel("48 8d 15",address)
                code.extend(bytes.fromhex("41 b8")+struct.pack("<I",size))
                rel("ff 15",0x2200+group*0x40+j*8)
                rel("89 05",0x31b0+group*12+j*4)
        code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
        image,_=fixture("input.dll",names,bytes(code))
        raw=both_bytes((DEFAULT,BITS,IDENTITY),DEFAULT_RADIAL)+encode(((50,0x2000),)+OFF[1:])
        for name in (SET,GET,SET_V3,GET_V3):
            self.assertIn(name,input_service_placeholders())
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,input_device=True,
                              input_script=parse_script("0 0 lt=100"),backend=backend)
            try:
                cpu.memory.write(IMAGE_BASE+0x3000,raw)
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x31b0,24),struct.pack("<6I",*([1]*6)))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3070,108),raw)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x30e0,108),raw)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3150,40),raw[68:])
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3180,40),raw[68:])
                self.assertEqual(cpu.input.filtered_state(0).buttons,0x2000)
                self.assertEqual(cpu.input.button_events(0),())
                self.assertEqual(len(cpu.input.filtered_button_events(0)),1)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
