"""Coherent calibrated packet history, independent of raw input history."""
import random
import struct
import unittest
from fractions import Fraction

from pe_loader import parse_pe
from tests.test_input import Clock
from tests.test_input_packet_events import packet, U64
from tests.test_tls import build_image
from xpider_emu import codegen
from xpider_emu.input import InputDevice, input_services, parse_script
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu

GET=("input.dll","GetControllerFilteredPacket")
READ=("input.dll","ReadControllerFilteredPacketEvent")
BATCH=("input.dll","ReadControllerFilteredPacketEvents")
STATS=("input.dll","GetControllerFilteredPacketEventStats")
CAL=("input.dll","SetControllerDeadZones")
OUT=0x2000


def scale(value, threshold, maxval):
    magnitude=abs(value)
    if magnitude <= threshold:
        return 0
    exact=Fraction((magnitude-threshold)*maxval,maxval-threshold)
    rounded=int(exact+Fraction(1,2))
    return -rounded if value<0 else rounded


def calibrated(connected, values, zones):
    if not connected:
        return (0,)*8
    buttons,lt,rt,lx,ly,rx,ry=values
    left,right,trigger=zones
    return (1,buttons,scale(lt,trigger,255),scale(rt,trigger,255),
            scale(lx,left,32768 if lx<0 else 32767),
            scale(ly,left,32768 if ly<0 else 32767),
            scale(rx,right,32768 if rx<0 else 32767),
            scale(ry,right,32768 if ry<0 else 32767))


class FilteredPacketTests(unittest.TestCase):
    def test_deadzone_changes_emit_only_if_visible_calibrated_values_change(self):
        clock=Clock()
        device=InputDevice(clock)
        self.assertEqual(device.filtered_packet(0),packet(0,0,1))
        self.assertEqual(device.filtered_packet(2),packet(0,0,0))
        device.set_dead_zones(0,100,200,30)
        clock.ticks=1
        device.apply(0,{"lx":50,"rx":100,"lt":10})
        self.assertEqual(device.filtered_packet_events(0),())
        self.assertEqual(device.packet(0),packet(1,1,1,lx=50,rx=100,lt=10))
        clock.ticks=2
        device.set_dead_zones(0,0,0,0)
        expected=packet(1,2,1,lx=50,rx=100,lt=10)
        self.assertEqual(device.filtered_packet(0),expected)
        device.set_dead_zones(0,0,0,0)
        device.set_vibration(0,2,4)
        self.assertEqual(device.filtered_packet_events(0),(expected,))
        self.assertEqual(device.packet_event_stats(0),(1,0))
        self.assertEqual(device.button_events(0),())
        clock.ticks=3
        device.set_dead_zones(0,100,200,30)
        self.assertEqual(device.filtered_packet_events(0),(expected,packet(2,3,1)))
        self.assertEqual(device.packet(0),packet(1,1,1,lx=50,rx=100,lt=10))

    def test_due_script_precedes_configuration_and_hidden_latches_reappear_on_replug(self):
        clock=Clock()
        device=InputDevice(clock,parse_script(
            "2 0 lx=50\n2 0 lx=100\n3 0 connected=0\n4 0 lx=-1000\n5 0 connected=1\n"))
        clock.ticks=2
        device.set_dead_zones(0,100,0,0)
        self.assertEqual(device.filtered_packet_events(0),(
            packet(1,2,1,lx=50),packet(2,2,1,lx=100),packet(3,2,1)))
        clock.ticks=4
        device.set_dead_zones(0,500,0,0)
        self.assertEqual(device.filtered_packet(0),packet(4,3,0))
        clock.ticks=5
        self.assertEqual(device.filtered_packet(0),packet(5,5,1,lx=scale(-1000,500,32768)))
        self.assertEqual(device.packet(0),packet(4,5,1,lx=-1000))
        self.assertEqual(device.filtered_packet_event_stats(0),(5,0))

    def test_seeded_four_slot_dual_stream_ledger(self):
        rng=random.Random(6001)
        clock=Clock()
        device=InputDevice(clock)
        flags=[1,0,0,0]
        values=[[0]*7 for _ in range(4)]
        zones=[(0,0,0)]*4
        revisions=[[0]*4 for _ in range(2)]
        ticks=[[0]*4 for _ in range(2)]
        queues=[[[] for _ in range(4)] for _ in range(2)]
        lost=[[0]*4 for _ in range(2)]
        keys=("buttons","lt","rt","lx","ly","rx","ry")
        def visible(i,view):
            return calibrated(flags[i],values[i],zones[i]) if view else (
                (1,*values[i]) if flags[i] else (0,)*8)
        for n in range(4096):
            clock.ticks=n//3
            i=rng.randrange(4)
            before=[visible(i,v) for v in range(2)]
            if rng.randrange(4)==0:
                zones[i]=(rng.randrange(32767),rng.randrange(32767),rng.randrange(255))
                self.assertTrue(device.set_dead_zones(i,*zones[i]))
            else:
                changes={}
                for j in rng.sample(range(8),rng.randrange(1,7)):
                    if j==7:
                        flags[i]=changes["connected"]=rng.randrange(2)
                    else:
                        value=(rng.getrandbits(8) if j==0 else rng.randrange(256) if j<=2
                               else rng.randrange(-32768,32768))
                        values[i][j]=changes[keys[j]]=value
                self.assertTrue(device.apply(i,changes))
            for view in range(2):
                after=visible(i,view)
                if after!=before[view]:
                    revisions[view][i]+=1
                    ticks[view][i]=clock.ticks
                    queues[view][i].append(packet(revisions[view][i],ticks[view][i],*after))
                    if len(queues[view][i])>256:
                        queues[view][i].pop(0);lost[view][i]+=1
                read=(device.read_filtered_packet_events if view else device.read_packet_events)
                if n%31==0:
                    cap=rng.randrange(1,5)
                    expected=queues[view][i][:cap]
                    del queues[view][i][:cap]
                    actual=[]
                    self.assertEqual(read(i,cap,actual.extend),len(expected))
                    self.assertEqual(actual,expected)
            for view in range(2):
                get=device.filtered_packet if view else device.packet
                events=device.filtered_packet_events if view else device.packet_events
                stats=device.filtered_packet_event_stats if view else device.packet_event_stats
                for j in range(4):
                    self.assertEqual(get(j),packet(revisions[view][j],ticks[view][j],*visible(j,view)))
                    self.assertEqual(events(j),tuple(queues[view][j]))
                    self.assertEqual(stats(j),(len(queues[view][j]),lost[view][j]))
        self.assertTrue(all(lost[0]))
        self.assertTrue(all(lost[1]))

    def test_filtered_fifo_wrap_loss_independent_of_raw(self):
        clock=Clock()
        device=InputDevice(clock)
        device._filtered_packet_revision[0]=U64
        clock.ticks=U64+9
        device.apply(0,{"lx":10})
        self.assertEqual(device.filtered_packet(0),packet(0,8,1,lx=10))
        for n in range(255):
            device.set_dead_zones(0,10 if n%2==0 else 0,0,0)
        self.assertEqual(device.filtered_packet_event_stats(0),(256,0))
        device._filtered_packet_dropped[0]=U64-1
        device.set_dead_zones(0,0,0,0)
        device.set_dead_zones(0,10,0,0)
        self.assertEqual(device.filtered_packet_event_stats(0),(256,U64))
        self.assertEqual(device.packet_event_stats(0),(1,0))
        self.assertEqual(device.filtered_packet(0),packet(257,8,1))
        self.assertEqual(device.filtered_packet_event_stats(1),(0,0))

    def test_full_batch_after_overflow_preserves_snapshots_and_current_state(self):
        clock=Clock()
        device=InputDevice(clock)
        memory=Memory()
        memory.map(OUT,256*40,"rw")
        device.apply(0,{"lx":1})
        expected=[packet(1,0,1,lx=1)]
        for n in range(1,301):
            clock.ticks=n
            device.set_dead_zones(0,n%2,0,0)
            expected.append(packet(n+1,n,1,lx=0 if n%2 else 1))
        api=input_services(device,memory)
        self.assertEqual(device.filtered_packet_event_stats(0),(256,45))
        self.assertEqual(api[BATCH](0,OUT,256),256)
        self.assertEqual(memory.read(OUT,256*40),b"".join(expected[-256:]))
        self.assertEqual(device.filtered_packet_event_stats(0),(0,45))
        self.assertEqual(device.filtered_packet(0),expected[-1])
        self.assertEqual(device.packet_event_stats(0),(1,0))
        self.assertEqual(device.packet(0),packet(1,0,1,lx=1))

    def test_checked_guest_spans_sinks_and_no_queue_cross_talk(self):
        clock=Clock()
        memory=Memory()
        memory.map(OUT,160,"rw",b"!"*160)
        memory.map(0x3000,160,"r")
        device=InputDevice(clock,parse_script("1 0 lx=5\n2 0 lx=6\n3 0 lx=7"))
        clock.ticks=10
        api=input_services(device,memory)
        for key,size in ((GET,40),(READ,40),(STATS,16)):
            for addr in (0,OUT+161-size,0x3000,0x4000):
                self.assertEqual(api[key](0,addr),0)
            for index in (-1,4,True,0.0,2**32):
                self.assertEqual(api[key](index,OUT),0)
        for cap in (0,-1,257,True,1.0,2**64):
            self.assertEqual(api[BATCH](0,OUT,cap),0)
        self.assertEqual(api[BATCH](0,OUT+1,4),0)
        self.assertFalse(device.set_dead_zones(0,32767,0,0))
        self.assertEqual(device.position,0)
        self.assertEqual(memory.read(OUT,160),b"!"*160)
        self.assertEqual(api[STATS](0,OUT),1)
        self.assertEqual(struct.unpack("<IIQ",memory.read(OUT,16)),(3,0,0))
        def fail(_):
            raise RuntimeError("sink rejected")
        before=device.filtered_packet_events(0)
        with self.assertRaises(RuntimeError):
            device.read_filtered_packet_event(0,fail)
        with self.assertRaises(RuntimeError):
            device.read_filtered_packet_events(0,3,fail)
        self.assertEqual(device.filtered_packet_events(0),before)
        memory.write(OUT,b"!"*160)
        self.assertEqual(api[BATCH](0,OUT,4),3)
        self.assertEqual(memory.read(OUT,160),b"".join(before)+b"!"*40)
        self.assertEqual(api[READ](0,OUT),0)
        self.assertEqual(api[GET](0,OUT),1)
        self.assertEqual(memory.read(OUT,40),before[-1])
        self.assertEqual(device.packet_event_stats(0),(3,0))
        self.assertEqual(device.filtered_packet_event_stats(0),(0,0))


def guest():
    names=(GET[1],CAL[1],BATCH[1],READ[1],STATS[1])
    iat={name:0x20c0+i*8 for i,name in enumerate(names)}
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s)
        code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def service(name,address,result,capacity=None):
        emit("31 c9")
        rel("48 8d 15",address)
        if capacity is not None:
            emit("41 b8")
            code.extend(struct.pack("<I",capacity))
        rel("ff 15",iat[name])
        rel("89 05",result)
    # First capture raw-equivalent visible state, then calibrate.
    service(GET[1],0x3000,0x3180)
    emit("31 c9 ba 64 00 00 00 45 31 c0 45 31 c9")
    rel("ff 15",iat[CAL[1]])
    rel("89 05",0x3184)
    service(GET[1],0x3030,0x3188)
    service(STATS[1],0x3060,0x318c)
    service(BATCH[1],0x3080,0x3190,2)
    service(READ[1],0x30d0,0x3194)
    service(READ[1],0x3100,0x3198)
    service(STATS[1],0x3130,0x319c)
    emit("48 83 c4 28 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2100,0x20c0)
    data[0x500:0x50a]=b"input.dll\0"
    for i,name in enumerate(names):
        rva=0x2120+0x40*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4c0+i*8,rva)
        offset=0x400+rva-0x2000
        record=b"\0\0"+name.encode("ascii")+b"\0"
        data[offset:offset+len(record)]=record
    return data


class FilteredGuestTests(unittest.TestCase):
    def test_guest_calibration_transition_and_batch_in_all_engines(self):
        image=parse_pe(guest())
        script=parse_script("0 0 lx=40\n0 0 lx=50")
        with self.assertRaisesRegex(PEExecutionError,"import"):
            create_pe_cpu(image)
        base=image.image_base
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            with self.subTest(backend=backend):
                cpu=create_pe_cpu(image,return_from_entry=True,input_device=True,
                                  input_script=script,backend=backend)
                if cpu.native_runner is not None: self.addCleanup(cpu.native_runner.close)
                cpu.run(max_steps=1000)
                self.assertEqual(cpu.memory.read(base+0x3000,40),packet(2,0,1,lx=50))
                current=cpu.memory.read(base+0x3030,40)
                self.assertEqual(struct.unpack("<QQII",current[:24])[0],3)
                self.assertEqual(current[16:],packet(3,0,1)[16:])
                self.assertGreater(struct.unpack("<Q",current[8:16])[0],0)
                self.assertEqual(cpu.memory.read(base+0x3080,80),
                                 packet(1,0,1,lx=40)+packet(2,0,1,lx=50))
                self.assertEqual(cpu.memory.read(base+0x30d0,40),current)
                self.assertEqual(cpu.memory.read(base+0x3100,40),bytes(40))
                self.assertEqual(struct.unpack("<IIQ",cpu.memory.read(base+0x3060,16)),(3,0,0))
                self.assertEqual(struct.unpack("<IIQ",cpu.memory.read(base+0x3130,16)),(0,0,0))
                self.assertEqual(struct.unpack("<8I",cpu.memory.read(base+0x3180,32)),
                                 (1,1,1,1,2,1,0,1))
