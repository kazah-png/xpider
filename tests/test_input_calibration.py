"""Six independent synthetic threshold/saturation pairs and stable packet history."""
import random
import struct
import unittest
from fractions import Fraction

from pe_loader import parse_pe
from tests.test_input import Clock
from tests.test_input_packet_events import packet
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image
from xpider_emu.input import InputDevice, input_services, parse_script
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu

SET = ("input.dll", "SetControllerAxisCalibration")
GET = ("input.dll", "GetControllerAxisCalibration")
FILTER = ("input.dll", "GetControllerFilteredState")
RAW = ("input.dll", "GetControllerState")
DEFAULT = ((0,255),)*2+((0,32768),)*4
CAL = ((10,90),(60,180),(200,3000),(500,12000),(1000,16000),(1500,32768))
KEYS = ("lt","rt","lx","ly","rx","ry")
OUT = 0x2000


def packed(calibration):
    return struct.pack("<12H", *(v for pair in calibration for v in pair))


def scale(value, pair, trigger):
    threshold, end = pair
    limit = 255 if trigger else 32768 if value<0 else 32767
    if abs(value)<=threshold:
        return 0
    if abs(value)>=min(limit,end):
        return -limit if value<0 else limit
    ratio = Fraction(abs(value)-threshold,min(limit,end)-threshold)
    rounded = int(ratio*limit + Fraction(1,2))
    return -rounded if value<0 else rounded


def calibrated(values, config):
    return tuple(scale(v,c,i<2) for i,(v,c) in enumerate(zip(values,config)))


def state_values(state):
    return struct.unpack("<IBBhhhh2x",state.packed())[1:]


class AxisCalibrationTests(unittest.TestCase):
    def test_six_independent_ranges_and_legacy_reset(self):
        device=InputDevice()
        device.connect(1)
        values=(100,100,1000,-1000,32767,-32768)
        for i in range(2):
            device.apply(i,dict(zip(KEYS,values)))
        mutable=[list(pair) for pair in CAL]
        self.assertTrue(device.set_axis_calibration(0,mutable))
        mutable[0][1]=11
        self.assertEqual(device.axis_calibration(0),CAL)
        self.assertEqual(state_values(device.filtered_state(0)),calibrated(values,CAL))
        self.assertEqual(state_values(device.state(0)),values)
        self.assertEqual(state_values(device.filtered_state(1)),values)
        self.assertEqual(device.axis_calibration(1),DEFAULT)
        self.assertTrue(device.set_dead_zones(0,100,200,30))
        self.assertEqual(device.axis_calibration(0),((30,255),)*2+((100,32768),)*2+((200,32768),)*2)
        self.assertTrue(device.set_dead_zones(0,0,0,0))
        self.assertEqual(device.axis_calibration(0),DEFAULT)
        self.assertEqual(state_values(device.filtered_state(0)),values)

    def test_rational_sweep_every_trigger_and_signed_edges(self):
        rng=random.Random(5607)
        device=InputDevice()
        for config in (CAL,DEFAULT,((254,255),(0,1),(32766,32768),(0,1),(50,51),(300,32767))):
            self.assertTrue(device.set_axis_calibration(0,config))
            for n in range(1024):
                axes=[]
                for i,(lo,hi) in enumerate(config[2:]):
                    edges=[-32768,-32767,-hi-1,-hi,-hi+1,-lo-1,-lo,0,lo,lo+1,hi-1,hi,hi+1,32767]
                    v=edges[(n+i*5)%len(edges)] if n<128 else rng.randrange(-32768,32768)
                    axes.append(max(-32768,min(32767,v)))
                values=(n%256,255-n%256,*axes)
                self.assertTrue(device.apply(0,dict(zip(KEYS,values))))
                self.assertEqual(state_values(device.filtered_state(0)),calibrated(values,config))
                self.assertEqual(state_values(device.state(0)),values)

    def test_old_calibration_applies_to_due_script_before_replacement(self):
        clock=Clock()
        device=InputDevice(clock,parse_script("1 0 lx=2000\n2 0 lx=2500\n3 0 connected=0\n4 0 lx=-3000\n5 0 connected=1"))
        clock.ticks=2
        self.assertTrue(device.set_axis_calibration(0,CAL))
        expected=calibrated((0,0,2500,0,0,0),CAL)[2]
        self.assertEqual(device.filtered_packet_events(0),(
            packet(1,1,1,lx=2000),packet(2,2,1,lx=2500),packet(3,2,1,lx=expected)))
        self.assertEqual(device.packet_event_stats(0),(2,0))
        self.assertTrue(device.set_axis_calibration(0,CAL))
        self.assertEqual(device.filtered_packet_event_stats(0),(3,0))
        clock.ticks=4
        self.assertTrue(device.set_axis_calibration(0,DEFAULT))
        self.assertEqual(device.filtered_packet(0),packet(4,3,0))
        clock.ticks=5
        self.assertEqual(device.filtered_packet(0),packet(5,5,1,lx=-3000))
        self.assertEqual(device.packet(0),packet(4,5,1,lx=-3000))
        self.assertEqual(device.button_events(0),())
        self.assertEqual(device.vibration_events(),())

    def test_seeded_four_slot_calibration_and_packet_ledger(self):
        rng=random.Random(99523)
        clock=Clock()
        device=InputDevice(clock)
        configs=[DEFAULT]*4
        connected=[True,False,False,False]
        raw=[(0,)*6]*4
        history=[[[] for _ in range(4)] for _ in range(2)]
        counts=[[0]*4 for _ in range(2)]
        stamps=[[0]*4 for _ in range(2)]
        lost=[[0]*4 for _ in range(2)]
        def visible(i,view):
            return ((1,0,*(calibrated(raw[i],configs[i]) if view else raw[i]))
                    if connected[i] else (0,)*8)
        for n in range(2048):
            i=rng.randrange(4)
            clock.ticks=n//3
            old=[visible(i,v) for v in range(2)]
            operation=rng.randrange(5)
            if operation==0:
                pairs=[]
                for axis in range(6):
                    end=rng.randrange(1,256 if axis<2 else 32769)
                    pairs.append((rng.randrange(min(end,255 if axis<2 else 32767)),end))
                configs[i]=tuple(pairs)
                self.assertTrue(device.set_axis_calibration(i,configs[i]))
            elif operation==1:
                connected[i]=not connected[i]
                self.assertTrue(device.connect(i,connected[i]))
            elif operation==2:
                left,right,trigger=rng.randrange(32767),rng.randrange(32767),rng.randrange(255)
                configs[i]=((trigger,255),)*2+((left,32768),)*2+((right,32768),)*2
                self.assertTrue(device.set_dead_zones(i,left,right,trigger))
            else:
                raw[i]=(rng.randrange(256),rng.randrange(256),
                        *(rng.randrange(-32768,32768) for _ in range(4)))
                self.assertTrue(device.apply(i,dict(zip(KEYS,raw[i]))))
            for view in range(2):
                new=visible(i,view)
                if new!=old[view]:
                    counts[view][i]+=1
                    stamps[view][i]=clock.ticks
                    history[view][i].append(packet(counts[view][i],stamps[view][i],*new))
                    if len(history[view][i])>256:
                        history[view][i].pop(0);lost[view][i]+=1
                get=device.filtered_packet if view else device.packet
                events=device.filtered_packet_events if view else device.packet_events
                stats=device.filtered_packet_event_stats if view else device.packet_event_stats
                read=device.read_filtered_packet_events if view else device.read_packet_events
                if n%39==0:
                    cap=rng.randrange(1,7)
                    result=[]
                    expected=history[view][i][:cap]
                    del history[view][i][:cap]
                    self.assertEqual(read(i,cap,result.extend),len(expected))
                    self.assertEqual(result,expected)
                for j in range(4):
                    self.assertEqual(get(j),packet(counts[view][j],stamps[view][j],*visible(j,view)))
                    self.assertEqual(events(j),tuple(history[view][j]))
                    self.assertEqual(stats(j),(len(history[view][j]),lost[view][j]))
                    self.assertEqual(device.axis_calibration(j),configs[j])

    def test_checked_record_bounds_invalid_pairs_and_no_poll_on_read(self):
        clock=Clock()
        device=InputDevice(clock,parse_script("2 0 lx=900"))
        memory=Memory()
        memory.map(OUT, 49,"rw",b"!"*49)
        memory.map(0x3000,24,"r",packed(CAL))
        memory.map(0x4000,23,"r",packed(CAL)[:-1])
        memory.map(0x5000,24,"w")
        api=input_services(device,memory)
        clock.ticks=4
        self.assertEqual(api[GET](3,OUT+25,24),1)
        self.assertEqual(memory.read(OUT+25,24),packed(DEFAULT))
        self.assertEqual(device.position,0)
        for key in (SET,GET):
            for bad in (-1,4,0.0,True,2**32):
                self.assertEqual(api[key](bad,OUT,24),0)
            for ptr in (0,-1,True,0.0,2**64,OUT+26,0x4000):
                self.assertEqual(api[key](0,ptr,24),0)
            for size in (0,23,25,24.0,True,2**32+24):
                self.assertEqual(api[key](0,OUT,size),0)
        self.assertEqual(api[SET](0,0x5000,24),0)
        self.assertEqual(api[GET](0,0x3000,24),0)
        for axis in range(6):
            limit=255 if axis<2 else 32768
            positive=255 if axis<2 else 32767
            for bad in ((0,0),(1,1),(2,1),(0,limit+1),(positive,limit)):
                invalid=list(CAL);invalid[axis]=bad
                memory.write(OUT+1,packed(invalid))
                self.assertEqual(api[SET](0,OUT+1,24),0)
                self.assertEqual(device.axis_calibration(0),DEFAULT)
        for bad in (None,(),[(0,1)]*5,[(0,1)]*7,[(0,1)]*5+[(True,1)],
                    [(0,1)]*5+[(0,1.0)],[(0,1)]*5+[(-1,1)],[(0,1)]*5+[(0,1,2)]):
            self.assertFalse(device.set_axis_calibration(0,bad))
        self.assertEqual(device.position,0)
        before=memory.read(OUT,49)
        self.assertEqual(api[SET](0,0x3000,24),1)
        self.assertEqual(device.position,1)
        self.assertEqual(device.axis_calibration(0),CAL)
        self.assertEqual(api[GET](0,OUT+1,24),1)
        self.assertEqual(memory.read(OUT,49),before[:1]+packed(CAL)+before[25:])
        self.assertEqual(api[GET](0,0x5000,24),1)  # write-only destination

    def test_full_address_space_end_and_disconnected_slot(self):
        device=InputDevice()
        memory=Memory()
        edge=2**64-24
        memory.map(edge,24,"rw",packed(CAL))
        api=input_services(device,memory)
        self.assertEqual(api[SET](3,edge,24),1)
        self.assertEqual(device.axis_calibration(3),CAL)
        self.assertEqual(device.filtered_packet_event_stats(3),(0,0))
        self.assertEqual(api[GET](3,edge,24),1)
        self.assertEqual(memory.read(edge,24),packed(CAL))
        self.assertEqual(api[SET](3,edge+1,24),0)
        self.assertEqual(api[GET](3,edge+1,24),0)
        self.assertTrue(device.apply(3,{"lx":3000}))
        self.assertTrue(device.connect(3))
        self.assertEqual(device.filtered_packet(3),packet(1,0,1,lx=32767))
        self.assertEqual(device.packet(3),packet(1,0,1,lx=3000))


def guest():
    names=(SET[1],GET[1],FILTER[1],RAW[1])
    iat={name:0x20c0+i*8 for i,name in enumerate(names)}
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    for i,(name,addr) in enumerate(zip(names,(0x3000,0x3020,0x3040,0x3050))):
        emit("31 c9")
        rel("48 8d 15",addr)
        if i<2: emit("41 b8 18 00 00 00")
        rel("ff 15",iat[name])
        rel("89 05",0x3080+i*4)
    emit("48 83 c4 28 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2100,0x20c0)
    data[0x500:0x50a]=b"input.dll\0"
    for i,name in enumerate(names):
        rva=0x2120+0x40*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4c0+i*8,rva)
        at=0x400+rva-0x2000
        raw=b"\0\0"+name.encode("ascii")+b"\0"
        data[at:at+len(raw)]=raw
    return data


class AxisCalibrationGuestTests(unittest.TestCase):
    def test_guest_full_record_roundtrip_all_engines(self):
        image=parse_pe(guest())
        with self.assertRaisesRegex(PEExecutionError,"import"):
            create_pe_cpu(image)
        values=(80,100,1500,-12000,5000,-32768)
        script=parse_script("0 0 buttons=a "+" ".join(f"{k}={v}" for k,v in zip(KEYS,values)))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,input_device=True,
                              input_script=script,backend=backend)
            base=image.image_base
            cpu.memory.write(base+0x3000,packed(CAL))
            try:
                cpu.run(1000)
                self.assertEqual(struct.unpack("<4I",cpu.memory.read(base+0x3080,16)),(1,1,1,1))
                self.assertEqual(cpu.memory.read(base+0x3020,24),packed(CAL))
                self.assertEqual(struct.unpack("<IBBhhhh2x",cpu.memory.read(base+0x3040,16)),
                                 (0x1000,*calibrated(values,CAL)))
                self.assertEqual(struct.unpack("<IBBhhhh2x",cpu.memory.read(base+0x3050,16)),
                                 (0x1000,*values))
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()
