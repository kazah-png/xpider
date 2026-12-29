"""One checked profile for the synthetic filtered view, never host input."""
import random
import struct
import unittest

from tests.test_input import Clock
from tests.test_input_calibration import CAL, DEFAULT, KEYS, calibrated
from tests.test_input_button_map import BITS, project as digital
from tests.test_input_analog_map import IDENTITY, project as analog
from tests.test_input_packet_events import packet
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.input import InputDevice, input_services, parse_script
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu

SET=("input.dll","SetControllerFilterProfile")
GET=("input.dll","GetControllerFilterProfile")
OUT=0x2000
SIZE=60
DEFAULT_PROFILE=(DEFAULT,BITS,IDENTITY)
PROFILE=(CAL,tuple(reversed(BITS)),(2,1,-4,3,0,-1))


def encode(profile,reserved=0):
    cal,buttons,routes=profile
    return (struct.pack("<12H",*(v for pair in cal for v in pair))
            +struct.pack("<14H",*buttons)+struct.pack("<2B4b",*routes)
            +struct.pack("<H",reserved))


def projected(raw,profile):
    cal,buttons,routes=profile
    return (digital(raw[0],buttons),*analog(calibrated(raw[1:],cal),routes))


def event(revision,tick,visible):
    return packet(revision,tick,0) if visible is None else packet(revision,tick,1,*visible)


class FilterProfileTests(unittest.TestCase):
    def test_exact_immutable_profile_and_individual_api_coherence(self):
        d=InputDevice();m=Memory();m.map(OUT,128,"rw",b"!"*128);api=input_services(d,m)
        self.assertEqual(api[GET](0,OUT+1,SIZE),1)
        self.assertEqual(m.read(OUT,62),b"!"+encode(DEFAULT_PROFILE)+b"!")
        cal=[list(pair) for pair in CAL];buttons=list(PROFILE[1]);routes=list(PROFILE[2])
        self.assertTrue(d.set_filter_profile(0,cal,buttons,routes))
        cal[0][0]=0;buttons[0]=0;routes[0]=0
        self.assertEqual(d.filter_profile(0),PROFILE)
        self.assertEqual(d.filter_profile(1),DEFAULT_PROFILE)
        for key,expected in (("GetControllerAxisCalibration",encode(PROFILE)[:24]),
                             ("GetControllerButtonMap",encode(PROFILE)[24:52]),
                             ("GetControllerAnalogMap",encode(PROFILE)[52:58])):
            self.assertEqual(api["input.dll",key](0,OUT,len(expected)),1)
            self.assertEqual(m.read(OUT,len(expected)),expected)
        self.assertTrue(d.set_axis_calibration(0,DEFAULT))
        self.assertTrue(d.set_button_map(0,BITS))
        self.assertTrue(d.set_analog_map(0,IDENTITY))
        self.assertEqual(api[GET](0,OUT,SIZE),1)
        self.assertEqual(m.read(OUT,SIZE),encode(DEFAULT_PROFILE))
        m.write(OUT,encode(PROFILE))
        self.assertEqual(api[SET](3,OUT,SIZE),1)
        m.write(OUT,bytes(SIZE))
        self.assertEqual(d.filter_profile(3),PROFILE)
        self.assertEqual(d.filter_profile(0),DEFAULT_PROFILE)

    def test_no_intermediate_filtered_event_and_no_raw_changes(self):
        c=Clock();d=InputDevice(c)
        d.set_analog_map(0,(1,0,1,2,3,4))
        d.apply(0,{"lt":100,"rt":100})
        raw=d.packet(0);xinput=d.xinput_state(0);before=d.filtered_packet(0)
        history=d.filtered_packet_events(0);keys=tuple(d._xinput_keystrokes)
        motors=d.vibration(0);buttons=d.button_events(0)
        # Changing the calibration alone would zero LT, changing the
        # route next restores it from RT. Together there is no edge.
        cal=((100,255),)+DEFAULT[1:]
        c.ticks=7
        self.assertTrue(d.set_filter_profile(0,cal,(0,)*14,(2,0,1,2,3,4)))
        self.assertEqual(d.filtered_packet(0),before)
        self.assertEqual(d.filtered_packet_events(0),history)
        self.assertEqual(d.packet(0),raw);self.assertEqual(d.xinput_state(0),xinput)
        self.assertEqual(tuple(d._xinput_keystrokes),keys)
        self.assertEqual(d.vibration(0),motors);self.assertEqual(d.button_events(0),buttons)
        self.assertTrue(d.set_filter_profile(0,cal,BITS,(0,2,0,0,0,0)))
        self.assertEqual(d.filtered_packet(0),packet(2,7,1,rt=100))
        self.assertEqual(len(d.filtered_packet_events(0)),len(history)+1)

    def test_due_script_old_profile_and_hidden_latches(self):
        c=Clock();d=InputDevice(c,parse_script(
            "1 0 buttons=a lx=12000\n2 0 buttons=b lx=16000\n3 0 connected=0\n"
            "4 0 lx=-20000\n5 0 connected=1"))
        c.ticks=2
        self.assertTrue(d.set_filter_profile(0,*PROFILE))
        want=(0x2000,0,0,16000,0,0,0)
        final=projected(want,PROFILE)
        self.assertEqual(d.filtered_packet_events(0),(
            packet(1,1,1,0x1000,lx=12000),packet(2,2,1,0x2000,lx=16000),
            event(3,2,final)))
        self.assertEqual(d.packet_event_stats(0),(2,0))
        c.ticks=4
        self.assertTrue(d.set_filter_profile(0,*DEFAULT_PROFILE))
        self.assertEqual(d.filtered_packet(0),packet(4,3,0))
        c.ticks=5
        self.assertEqual(d.filtered_packet(0),packet(5,5,1,0x2000,lx=-20000))
        self.assertEqual(d.packet(0),packet(4,5,1,0x2000,lx=-20000))

    def test_seeded_four_slot_joint_and_individual_projection_ledger(self):
        r=random.Random(9218);c=Clock();d=InputDevice(c)
        profiles=[DEFAULT_PROFILE]*4;raw=[(0,)*7]*4;connected=[True,False,False,False]
        history=[[[] for _ in range(4)] for _ in range(2)]
        rev=[[0]*4 for _ in range(2)];stamp=[[0]*4 for _ in range(2)];lost=[[0]*4 for _ in range(2)]
        def visible(i,view):
            return (projected(raw[i],profiles[i]) if view else raw[i]) if connected[i] else None
        for seq in range(4096):
            i=r.randrange(4);c.ticks=seq//3;old=[visible(i,v) for v in range(2)]
            operation=r.randrange(8)
            cal=r.choice((DEFAULT,CAL))
            buttons=tuple(r.choice((0,*BITS)) for _ in range(14))
            routes=(r.randrange(3),r.randrange(3),*(r.randrange(-4,5) for _ in range(4)))
            if operation==0:
                profiles[i]=(cal,buttons,routes)
                self.assertTrue(d.set_filter_profile(i,*profiles[i]))
            elif operation==1:
                connected[i]=not connected[i];self.assertTrue(d.connect(i,connected[i]))
            elif operation==2:
                profiles[i]=(cal,*profiles[i][1:]);self.assertTrue(d.set_axis_calibration(i,cal))
            elif operation==3:
                profiles[i]=(profiles[i][0],buttons,profiles[i][2]);self.assertTrue(d.set_button_map(i,buttons))
            elif operation==4:
                profiles[i]=(*profiles[i][:2],routes);self.assertTrue(d.set_analog_map(i,routes))
            else:
                raw[i]=(r.getrandbits(32),r.randrange(256),r.randrange(256),
                        *(r.randrange(-32768,32768) for _ in range(4)))
                self.assertTrue(d.apply(i,dict(zip(("buttons",*KEYS),raw[i]))))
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
                    self.assertEqual(read(i,cap,got.extend),len(expected));self.assertEqual(got,expected)
                for j in range(4):
                    self.assertEqual(get(j),event(rev[view][j],stamp[view][j],visible(j,view)))
                    self.assertEqual(events(j),tuple(history[view][j]))
                    self.assertEqual(stats(j),(len(history[view][j]),lost[view][j]))
                    self.assertEqual(d.filter_profile(j),profiles[j])

    def test_bad_field_or_span_neither_synchronizes_nor_installs(self):
        c=Clock();d=InputDevice(c,parse_script("1 0 lx=10000"))
        m=Memory();m.map(OUT,128,"rw",b"!"*128)
        m.map(0x3000,30,"rw",b"?"*30);m.map(0x301e,30,"rw",b"X"*30)
        m.map(0x4000,SIZE,"r",encode(PROFILE));m.map(0x5000,SIZE,"w")
        edge=(1<<64)-SIZE;m.map(edge,SIZE,"rw",encode(PROFILE));api=input_services(d,m)
        c.ticks=5
        for key in (SET,GET):
            for bad in (-1,4,True,None,1<<32):
                self.assertEqual(api[key](bad,OUT,SIZE),0)
            for ptr in (0,-1,True,0x3000,OUT+69,edge+1):
                self.assertEqual(api[key](0,ptr,SIZE),0)
            for size in (0,59,61,True,60.0,(1<<32)+60):
                self.assertEqual(api[key](0,OUT,size),0)
        self.assertEqual(api[SET](0,0x5000,SIZE),0)
        self.assertEqual(api[GET](0,0x4000,SIZE),0)
        examples=((0,struct.pack("<H",255)),(22,struct.pack("<H",0)),
                  (24,struct.pack("<H",3)),(50,struct.pack("<H",0x0400)),
                  (52,b"\x03"),(57,b"\xfb"),(58,b"\x01"),(59,b"\x80"))
        for offset,replacement in examples:
            raw=bytearray(encode(PROFILE));raw[offset:offset+len(replacement)]=replacement
            m.write(OUT,raw);self.assertEqual(api[SET](0,OUT,SIZE),0)
        self.assertFalse(d.set_filter_profile(0,CAL,BITS,(*IDENTITY[:-1],True)))
        self.assertEqual(d.position,0);self.assertEqual(d.filter_profile(0),DEFAULT_PROFILE)
        self.assertEqual(m.read(0x3000,30),b"?"*30);self.assertEqual(m.read(0x301e,30),b"X"*30)
        self.assertEqual(api[GET](0,OUT+1,SIZE),1);self.assertEqual(d.position,0)
        self.assertEqual(m.read(OUT+1,SIZE),encode(DEFAULT_PROFILE))
        self.assertEqual(api[SET](3,edge,SIZE),1);self.assertEqual(d.position,1)
        self.assertEqual(d.filter_profile(3),PROFILE);self.assertEqual(api[GET](3,0x5000,SIZE),1)
        self.assertEqual(d.filtered_packet_event_stats(3),(0,0))

    def test_real_repeated_guest_imports(self):
        code=bytearray.fromhex("48 83 ec 28")
        def rel(op,target):
            code.extend(bytes.fromhex(op));code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        for i in range(2):
            for j in range(3):
                code.extend(bytes.fromhex("31 c9"))
                rel("48 8d 15",(0x3000 if j==0 else 0x3040 if j==1 else 0x3080))
                code.extend(bytes.fromhex("41 b8 3c 00 00 00"))
                rel("ff 15",0x2200+i*0x40+j*8);rel("89 05",0x3100+i*12+j*4)
        code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
        image,_=fixture("input.dll",(SET[1],GET[1],"GetControllerFilteredState"),bytes(code))
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        raw=(0x80401000,20,100,-120,56,1234,-32768)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,input_device=True,backend=backend)
            try:
                cpu.input.apply(0,dict(zip(("buttons",*KEYS),raw)))
                cpu.memory.write(IMAGE_BASE+0x3000,encode(PROFILE))
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3040,SIZE),encode(PROFILE))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3080,16),
                                 struct.pack("<IBBhhhh2x",*projected(raw,PROFILE)))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100,24),struct.pack("<6I",*([1]*6)))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
