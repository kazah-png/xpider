"""One observation boundary for all four independent virtual controller slots."""
import random
import struct
import unittest

from tests.test_input import Clock
from tests.test_input_packet_events import packet, U64
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.input import InputDevice, input_services, input_service_placeholders, parse_script
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

KEY = ("input.dll", "GetControllerDeviceSnapshot")
OUT, SIZE, SLOT = 0x10000, 400, 96
HIGH = 0xfacebeef00000000


def xi(revision, buttons=0, lt=0, rt=0, lx=0, ly=0, rx=0, ry=0):
    return struct.pack("<IHBBhhhh",revision,buttons,lt,rt,lx,ly,rx,ry)


def slot(raw,filtered,xinput=None):
    return raw + filtered + (xinput if xinput is not None else bytes(16))


def snapshot(tick,mask,enabled,*slots):
    return struct.pack("<QII",tick & U64,mask,int(enabled))+b"".join(slots)


EMPTY = slot(packet(0,0,0),packet(0,0,0))


class DeviceSnapshotTests(unittest.TestCase):
    def test_exactly_one_clock_observation_for_all_slots(self):
        class Advancing:
            def __init__(self):self.tick=5;self.calls=0
            def __call__(self):
                self.calls+=1
                value=self.tick
                self.tick+=1
                return value
        clock=Advancing()
        d=InputDevice(clock,parse_script("5 0 buttons=a\n5 2 connected=1 buttons=b\n6 0 buttons=x\n6 1 connected=1 buttons=y"))
        first=d.device_snapshot()
        a=packet(1,5,1,buttons=0x1000)
        b=packet(1,5,1,buttons=0x2000)
        self.assertEqual(first,snapshot(5,5,True,slot(a,a,xi(1,0x1000)),EMPTY,slot(b,b,xi(1,0x2000)),EMPTY))
        self.assertEqual(clock.calls,1);self.assertEqual(d.position,2)
        second=d.device_snapshot()
        x=packet(2,6,1,buttons=0x4000)
        y=packet(1,6,1,buttons=0x8000)
        self.assertEqual(second,snapshot(6,7,True,slot(x,x,xi(2,0x4000)),slot(y,y,xi(1,0x8000)),slot(b,b,xi(1,0x2000)),EMPTY))
        self.assertEqual(clock.calls,2);self.assertEqual(d.position,4)

    def test_independent_projections_and_disabled_xinput(self):
        c=Clock();d=InputDevice(c)
        d.set_dead_zones(0,100,0,30)
        c.ticks=4;d.apply(0,{"buttons":0x10001000,"lt":20,"lx":50})
        raw=packet(1,4,1,buttons=0x10001000,lt=20,lx=50)
        filtered=packet(1,4,1,buttons=0x10001000)
        self.assertEqual(d.device_snapshot(),snapshot(4,1,True,slot(raw,filtered,xi(1,0x1000,lt=20,lx=50)),EMPTY,EMPTY,EMPTY))
        c.ticks=5;d.xinput_enable(False)
        self.assertEqual(d.device_snapshot(),snapshot(5,1,False,slot(raw,filtered,xi(2)),EMPTY,EMPTY,EMPTY))
        c.ticks=6;d.connect(0,False)
        gone=packet(2,6,0)
        self.assertEqual(d.device_snapshot(),snapshot(6,0,False,slot(gone,gone),EMPTY,EMPTY,EMPTY))
        c.ticks=U64+7
        self.assertEqual(d.device_snapshot(),snapshot(6,0,False,slot(gone,gone),EMPTY,EMPTY,EMPTY))

    def test_seeded_four_slot_equivalence_and_nonconsuming(self):
        rng=random.Random(92643);c=Clock();d=InputDevice(c)
        enabled=True
        for n in range(1024):
            c.ticks=n//2
            i=rng.randrange(4);op=rng.randrange(5)
            if op==0:d.connect(i,bool(rng.randrange(2)))
            elif op==1:d.set_dead_zones(i,rng.randrange(32767),rng.randrange(32767),rng.randrange(255))
            elif op==2:
                enabled=not enabled;d.xinput_enable(enabled)
            else:d.apply(i,{"buttons":rng.getrandbits(32),"lt":rng.randrange(256),"lx":rng.randrange(-32768,32768)})
            expected=snapshot(c.ticks,sum(int(v)<<j for j,v in enumerate(d.connected)),enabled,
                              *(slot(d.packet(j),d.filtered_packet(j),d.xinput_state(j)) for j in range(4)))
            before=tuple((d.packet_events(j),d.filtered_packet_events(j),d.button_events(j)) for j in range(4))
            key_stats=d.xinput_keystroke_stats()
            self.assertEqual(d.device_snapshot(),expected)
            self.assertEqual(d.device_snapshot(),expected)
            self.assertEqual(tuple((d.packet_events(j),d.filtered_packet_events(j),d.button_events(j)) for j in range(4)),before)
            self.assertEqual(d.xinput_keystroke_stats(),key_stats)

    def test_exact_validated_guest_record_before_poll(self):
        c=Clock();d=InputDevice(c,parse_script("5 1 connected=1 buttons=b"))
        m=Memory();m.map(OUT,SIZE+2,"rw",b"!"*(SIZE+2));m.map(0x20000,200,"rw");m.map(0x200c8,200,"rw");m.map(0x30000,SIZE,"r")
        top=(1<<64)-SIZE;m.map(top,SIZE,"rw")
        call=input_services(d,m)[KEY];c.ticks=5
        for size in (0,399,401,True,-1,1<<64,[]):
            self.assertEqual(call(OUT+1,size),0)
        for pointer in (0,-1,True,[],1<<64,OUT+3,0x20000,0x30000,top+1):
            self.assertEqual(call(pointer,SIZE),0)
        self.assertEqual(d.position,0);self.assertEqual(m.read(OUT,SIZE+2),b"!"*(SIZE+2))
        self.assertEqual(call(OUT+1,HIGH|SIZE),1);self.assertEqual(d.position,1)
        expected=d.device_snapshot()
        self.assertEqual(m.read(OUT,SIZE+2),b"!"+expected+b"!")
        self.assertEqual(call(top,SIZE),1);self.assertEqual(m.read(top,SIZE),expected)


class DeviceSnapshotGuestTests(unittest.TestCase):
    def test_repeated_named_snapshot_all_execution_engines(self):
        code=bytearray.fromhex("48 83 ec 28")
        def rel(op,target):
            code.extend(bytes.fromhex(op));code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        for i in range(2):
            rel("48 8d 0d",0x3000)
            code.extend(bytes.fromhex("ba 90 01 00 00"))
            rel("ff 15",0x2200+0x40*i);rel("89 05",0x31a0+4*i)
        code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
        image,_=fixture("input.dll",(KEY[1],),bytes(code))
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        a=packet(1,0,1,buttons=0x1000);b=packet(1,0,1,buttons=0x2000)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,input_device=True,
                              input_script=parse_script("0 0 buttons=a\n0 3 connected=1 buttons=b"),
                              backend=backend,services=input_service_placeholders())
            try:
                cpu.memory.write(IMAGE_BASE+0x3000,b"!"*0x1b0)
                cpu.run(1000)
                observed=cpu.memory.read(IMAGE_BASE+0x3000,SIZE)
                tick=int.from_bytes(observed[:8],"little")
                self.assertGreater(tick,0)
                self.assertEqual(observed,snapshot(tick,9,True,slot(a,a,xi(1,0x1000)),EMPTY,EMPTY,slot(b,b,xi(1,0x2000))))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3190,24),b"!"*16+struct.pack("<II",1,1))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
