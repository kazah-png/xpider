"""Checked filtered-only analog routing over the synthetic controller slots."""
import itertools
import random
import struct
import unittest

from tests.test_input import Clock
from tests.test_input_calibration import CAL, DEFAULT, KEYS, calibrated, state_values
from tests.test_input_packet_events import packet
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.input import InputDevice, input_services, parse_script
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu

IDENTITY=(1,2,1,2,3,4)
SET=("input.dll","SetControllerAnalogMap")
GET=("input.dll","GetControllerAnalogMap")
OUT=0x2000


def encode(mapping):
    return struct.pack("<2B4b",*mapping)


def project(values,mapping):
    # Independent table of all legal selectors; negation saturates just
    # one endpoint instead of wrapping a signed short.
    triggers=dict(enumerate((0,*values[:2])))
    sticks={0:0}
    for i,value in enumerate(values[2:],1):
        sticks[i]=value
        sticks[-i]=32767 if value==-32768 else -value
    return tuple(triggers[route] for route in mapping[:2])+tuple(sticks[route] for route in mapping[2:])


def event(revision,tick,visible):
    if visible is None:return packet(revision,tick,0)
    return struct.pack("<QQIIIBBhhhh2x",revision,tick,1,0,0,*visible)


class AnalogMapTests(unittest.TestCase):
    def test_all_59049_combinations_preserve_source_and_routes(self):
        d=InputDevice()
        values=(17,193,-32768,32767,3210,-117)
        self.assertTrue(d.apply(0,dict(zip(KEYS,values))))
        raw=d.packet(0);xinput=d.xinput_state(0)
        mapping=list(IDENTITY)
        self.assertTrue(d.set_analog_map(0,mapping))
        mapping[0]=0
        self.assertEqual(d.analog_map(0),IDENTITY)
        for mapping in itertools.product(range(3),range(3),*([range(-4,5)]*4)):
            self.assertTrue(d.set_analog_map(0,mapping))
            self.assertEqual(state_values(d.filtered_state(0)),project(values,mapping))
        self.assertEqual(d.packet(0),raw)
        self.assertEqual(d.xinput_state(0),xinput)

    def test_calibration_precedes_routing_and_saturating_negation(self):
        d=InputDevice()
        mapping=(2,1,-2,1,0,-1)
        self.assertTrue(d.set_analog_map(0,mapping))
        self.assertTrue(d.set_axis_calibration(0,CAL))
        for axis in (-32768,-32767,-10000,-200,-1,0,1,200,10000,32767):
            values=(150,90,axis,-axis if axis!=-32768 else 32767,1000,1234)
            self.assertTrue(d.apply(0,dict(zip(KEYS,values))))
            self.assertEqual(state_values(d.filtered_state(0)),project(calibrated(values,CAL),mapping))
        self.assertTrue(d.set_axis_calibration(0,DEFAULT))
        self.assertTrue(d.set_analog_map(0,(1,2,-1,-1,-1,-1)))
        for axis in range(-32768,32768):
            self.assertTrue(d.apply(0,{"lx":axis}))
            self.assertEqual(state_values(d.filtered_state(0))[2:],
                             ((32767 if axis==-32768 else -axis),)*4)

    def test_due_script_old_routes_disconnected_config_and_xinput_independence(self):
        c=Clock();d=InputDevice(c,parse_script(
            "1 0 lx=12000\n2 0 lx=16000\n3 0 connected=0\n4 0 lx=-20000\n5 0 connected=1"))
        c.ticks=2
        swap=(1,2,0,-1,0,0)
        self.assertTrue(d.set_analog_map(0,swap))
        self.assertEqual(d.filtered_packet_events(0),(
            packet(1,1,1,lx=12000),packet(2,2,1,lx=16000),
            packet(3,2,1,ly=-16000)))
        self.assertEqual(d.packet_event_stats(0),(2,0))
        keys=[]
        while d.read_xinput_keystroke(0,keys.append)==0:pass
        self.assertEqual(struct.unpack("<HHHBB",keys[0])[0],0x5822)
        self.assertEqual(len(keys),1)
        c.ticks=4
        self.assertTrue(d.set_analog_map(0,IDENTITY))
        self.assertEqual(d.filtered_packet(0),packet(4,3,0))
        c.ticks=5
        self.assertEqual(d.filtered_packet(0),packet(5,5,1,lx=-20000))
        self.assertEqual(d.packet(0),packet(4,5,1,lx=-20000))
        self.assertEqual(d.button_event_stats(0),(0,0))

    def test_seeded_four_slot_projection_and_packet_ledger(self):
        r=random.Random(0xA6A10)
        c=Clock();d=InputDevice(c)
        maps=[IDENTITY]*4;cal=[DEFAULT]*4;raw=[(0,)*6]*4
        connected=[True,False,False,False]
        history=[[[] for _ in range(4)] for _ in range(2)]
        rev=[[0]*4 for _ in range(2)];stamp=[[0]*4 for _ in range(2)]
        lost=[[0]*4 for _ in range(2)]
        def visible(i,view):
            return (project(calibrated(raw[i],cal[i]),maps[i]) if view else raw[i]) if connected[i] else None
        for seq in range(4096):
            i=r.randrange(4);c.ticks=seq//3
            old=[visible(i,v) for v in range(2)]
            operation=r.randrange(7)
            if operation==0:
                maps[i]=(r.randrange(3),r.randrange(3),*(r.randrange(-4,5) for _ in range(4)))
                self.assertTrue(d.set_analog_map(i,maps[i]))
            elif operation==1:
                connected[i]=not connected[i]
                self.assertTrue(d.connect(i,connected[i]))
            elif operation==2:
                cal[i]=r.choice((DEFAULT,CAL))
                self.assertTrue(d.set_axis_calibration(i,cal[i]))
            else:
                raw[i]=(r.randrange(256),r.randrange(256),*(r.randrange(-32768,32768) for _ in range(4)))
                self.assertTrue(d.apply(i,dict(zip(KEYS,raw[i]))))
            for view in range(2):
                new=visible(i,view)
                if old[view]!=new:
                    rev[view][i]+=1;stamp[view][i]=c.ticks
                    history[view][i].append(event(rev[view][i],c.ticks,new))
                    if len(history[view][i])>256:
                        history[view][i].pop(0);lost[view][i]+=1
                get=d.filtered_packet if view else d.packet
                events=d.filtered_packet_events if view else d.packet_events
                stats=d.filtered_packet_event_stats if view else d.packet_event_stats
                read=d.read_filtered_packet_events if view else d.read_packet_events
                if seq%41==0:
                    cap=r.randrange(1,10);got=[]
                    expected=history[view][i][:cap];del history[view][i][:cap]
                    self.assertEqual(read(i,cap,got.extend),len(expected))
                    self.assertEqual(got,expected)
                for j in range(4):
                    self.assertEqual(get(j),event(rev[view][j],stamp[view][j],visible(j,view)))
                    self.assertEqual(events(j),tuple(history[view][j]))
                    self.assertEqual(stats(j),(len(history[view][j]),lost[view][j]))
                    self.assertEqual(d.analog_map(j),maps[j])

    def test_exact_record_rejects_malformed_without_sync(self):
        c=Clock();d=InputDevice(c,parse_script("1 0 lx=10000"))
        m=Memory();m.map(OUT,64,"rw",b"!"*64)
        m.map(0x3000,5,"rw",b"?"*5);m.map(0x3005,6,"rw",b"X"*6)
        m.map(0x4000,6,"r",encode(IDENTITY));m.map(0x5000,6,"w")
        edge=(1<<64)-6;route=(2,1,0,-1,4,0)
        m.map(edge,6,"rw",encode(route));api=input_services(d,m)
        c.ticks=5
        for key in (SET,GET):
            for bad in (-1,4,True,None):
                self.assertEqual(api[key](bad,OUT,6),0)
            for ptr in (0,-1,True,0x3000,OUT+59,edge+1):
                self.assertEqual(api[key](0,ptr,6),0)
            for size in (0,5,7,True,6.0,(1<<32)+6):
                self.assertEqual(api[key](0,OUT,size),0)
        self.assertEqual(api[SET](0,0x5000,6),0)
        self.assertEqual(api[GET](0,0x4000,6),0)
        for i in range(6):
            valid=set(range(3)) if i<2 else set(range(5))|set(range(252,256))
            for value in range(256):
                if value in valid:continue
                raw=bytearray(encode(IDENTITY));raw[i]=value;m.write(OUT+1,raw)
                self.assertEqual(api[SET](0,OUT+1,6),0)
        for bad in (None,(),[0]*5,[0]*7,[0]*5+[True],[0]*5+[1.0],[0]*5+[-5],[-1]+[0]*5):
            self.assertFalse(d.set_analog_map(0,bad))
        self.assertEqual(d.position,0);self.assertEqual(d.analog_map(0),IDENTITY)
        self.assertEqual(m.read(0x3000,5),b"?"*5)
        self.assertEqual(m.read(0x3005,6),b"X"*6)
        self.assertEqual(api[GET](0,OUT+1,6),1);self.assertEqual(d.position,0)
        self.assertEqual(m.read(OUT+1,6),encode(IDENTITY))
        self.assertEqual(api[SET](3,edge,6),1);self.assertEqual(d.position,1)
        self.assertEqual(d.analog_map(3),route)
        self.assertEqual(api[GET](3,0x5000,6),1)
        self.assertEqual(d.filtered_packet_event_stats(3),(0,0))

    def test_real_repeated_guest_imports(self):
        code=bytearray.fromhex("48 83 ec 28")
        def rel(op,target):
            code.extend(bytes.fromhex(op));code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        for i in range(2):
            for j in range(3):
                code.extend(bytes.fromhex("31 c9"))
                rel("48 8d 15",(0x3100 if j==0 else 0x3120 if j==1 else 0x3140))
                code.extend(bytes.fromhex("41 b8 06 00 00 00"))
                rel("ff 15",0x2200+i*0x40+j*8);rel("89 05",0x3180+i*12+j*4)
        code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
        image,_=fixture("input.dll",(SET[1],GET[1],"GetControllerFilteredState"),bytes(code))
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        mapping=(2,1,-4,3,0,-1);values=(20,100,-120,56,1234,-32768)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,input_device=True,backend=backend)
            try:
                cpu.input.apply(0,dict(zip(KEYS,values)))
                cpu.memory.write(IMAGE_BASE+0x3100,encode(mapping))
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3120,6),encode(mapping))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3140,16),struct.pack("<IBBhhhh2x",0,*project(values,mapping)))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3180,24),struct.pack("<6I",*([1]*6)))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
