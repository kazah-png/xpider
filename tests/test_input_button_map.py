"""Checked digital routing for the synthetic filtered controller view only."""
import random
import struct
import unittest

from tests.test_input import Clock
from tests.test_input_packet_events import packet
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.input import InputDevice, input_services, parse_script
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu

BITS = (1,2,4,8,16,32,64,128,256,512,4096,8192,16384,32768)
KNOWN = 0xf3ff
IDENTITY = BITS
OUT = 0x2000
SET = ("input.dll", "SetControllerButtonMap")
GET = ("input.dll", "GetControllerButtonMap")


def encode(mapping):
    return struct.pack("<14H", *mapping)


def project(raw, mapping):
    # Independent set representation: all unknown positions pass through,
    # and the set of routed destination positions collapses repeated routes.
    high = {i for i in range(32) if raw & 2**i and 2**i not in BITS}
    targets = {mapping[i] for i, bit in enumerate(BITS) if raw & bit}
    return sum(2**i for i in high) + sum(targets)


class ButtonMapTests(unittest.TestCase):
    def test_all_digital_combinations_and_unmapped_raw_bits(self):
        device = InputDevice()
        self.assertEqual(device.button_map(0), IDENTITY)
        routing = tuple(reversed(BITS))
        for mapping in (IDENTITY, routing, (0,)*(14), (4096,)*14):
            self.assertTrue(device.set_button_map(0, mapping))
            for subset in range(1<<14):
                raw = sum(BITS[i] for i in range(14) if subset & 1<<i) | 0x80400c00
                self.assertTrue(device.apply(0, {"buttons":raw, "lx":-1234, "rt":81}))
                filtered = device.filtered_state(0)
                self.assertEqual(filtered.buttons, project(raw,mapping))
                self.assertEqual((filtered.left_x, filtered.right_trigger), (-1234,81))
                self.assertEqual(device.state(0).buttons, raw)
                self.assertEqual(struct.unpack_from("<H",device.xinput_state(0),4)[0], raw&KNOWN)

    def test_many_to_one_held_buttons_and_history_independence(self):
        clock = Clock()
        device = InputDevice(clock)
        mapping=list(IDENTITY)
        mapping[10]=mapping[11]=0x4000
        clock.ticks=1
        self.assertTrue(device.set_button_map(0,mapping))
        mapping[10]=0  # configuration is snapshotted
        self.assertEqual(device.button_map(0)[10],0x4000)
        self.assertEqual(device.filtered_packet_events(0),())
        clock.ticks=2
        device.apply(0,{"buttons":0x1000})
        clock.ticks=3
        device.apply(0,{"buttons":0x3000})
        clock.ticks=4
        device.apply(0,{"buttons":0x2000})
        clock.ticks=5
        device.apply(0,{"buttons":0})
        self.assertEqual(device.filtered_packet_events(0),(packet(1,2,1,0x4000),packet(2,5,1)))
        self.assertEqual(device.packet_event_stats(0),(4,0))
        self.assertEqual(device.button_event_stats(0),(4,0))
        self.assertEqual(struct.unpack_from("<I",device.xinput_state(0))[0],4)
        keys=[]
        while device.read_xinput_keystroke(0,keys.append)==0:
            pass
        self.assertEqual([struct.unpack("<HHHBB",k)[:3] for k in keys],
                         [(0x5800,0,1),(0x5801,0,1),(0x5800,0,2),(0x5801,0,2)])

    def test_old_map_applies_to_due_script_and_hidden_latches(self):
        clock=Clock()
        device=InputDevice(clock,parse_script("1 0 buttons=a\n2 0 buttons=b\n3 0 connected=0\n4 0 buttons=x\n5 0 connected=1"))
        mapping=tuple(reversed(BITS))
        clock.ticks=2
        self.assertTrue(device.set_button_map(0,mapping))
        self.assertEqual(device.filtered_packet_events(0),(
            packet(1,1,1,0x1000),packet(2,2,1,0x2000),
            packet(3,2,1,project(0x2000,mapping))))
        self.assertTrue(device.set_button_map(0,mapping))
        self.assertEqual(device.filtered_packet_event_stats(0),(3,0))
        clock.ticks=4
        self.assertTrue(device.set_button_map(0,IDENTITY))
        self.assertEqual(device.filtered_packet(0),packet(4,3,0))
        clock.ticks=5
        self.assertEqual(device.filtered_packet(0),packet(5,5,1,0x4000))
        self.assertEqual(device.packet(0),packet(4,5,1,0x4000))

    def test_seeded_four_slot_projection_and_packet_ledger(self):
        rng=random.Random(74189)
        clock=Clock()
        device=InputDevice(clock)
        maps=[IDENTITY]*4
        connected=[True,False,False,False]
        raw=[0]*4
        histories=[[[] for _ in range(4)] for _ in range(2)]
        revisions=[[0]*4 for _ in range(2)]
        stamps=[[0]*4 for _ in range(2)]
        lost=[[0]*4 for _ in range(2)]
        def visible(i,view):
            return (1,project(raw[i],maps[i]) if view else raw[i]) if connected[i] else (0,0)
        for n in range(4096):
            i=rng.randrange(4)
            clock.ticks=n//3
            old=[visible(i,v) for v in range(2)]
            operation=rng.randrange(7)
            if operation==0:
                maps[i]=tuple(rng.choice((0,*BITS)) for _ in BITS)
                self.assertTrue(device.set_button_map(i,maps[i]))
            elif operation==1:
                connected[i]=not connected[i]
                self.assertTrue(device.connect(i,connected[i]))
            else:
                raw[i]=rng.getrandbits(32)
                self.assertTrue(device.apply(i,{"buttons":raw[i]}))
            for view in range(2):
                new=visible(i,view)
                if old[view]!=new:
                    revisions[view][i]+=1
                    stamps[view][i]=clock.ticks
                    histories[view][i].append(packet(revisions[view][i],clock.ticks,*new))
                    if len(histories[view][i])>256:
                        histories[view][i].pop(0)
                        lost[view][i]+=1
                get=device.filtered_packet if view else device.packet
                events=device.filtered_packet_events if view else device.packet_events
                stats=device.filtered_packet_event_stats if view else device.packet_event_stats
                read=device.read_filtered_packet_events if view else device.read_packet_events
                if n%41==0:
                    cap=rng.randrange(1,8)
                    got=[]
                    expected=histories[view][i][:cap]
                    del histories[view][i][:cap]
                    self.assertEqual(read(i,cap,got.extend),len(expected))
                    self.assertEqual(got,expected)
                for j in range(4):
                    self.assertEqual(get(j),packet(revisions[view][j],stamps[view][j],*visible(j,view)))
                    self.assertEqual(events(j),tuple(histories[view][j]))
                    self.assertEqual(stats(j),(len(histories[view][j]),lost[view][j]))
                    self.assertEqual(device.button_map(j),maps[j])

    def test_exact_record_rejects_malformed_without_sync(self):
        clock=Clock()
        device=InputDevice(clock,parse_script("1 0 buttons=a"))
        memory=Memory()
        memory.map(OUT,64,"rw",b"!"*64)
        memory.map(0x3000,27,"rw",b"?"*27)
        memory.map(0x301b,28,"rw",b"X"*28)
        memory.map(0x4000,28,"r",encode(IDENTITY))
        memory.map(0x5000,28,"w")
        edge=(1<<64)-28
        memory.map(edge,28,"rw",encode(tuple(reversed(BITS))))
        api=input_services(device,memory)
        clock.ticks=5
        for key in (SET,GET):
            for bad in (-1,4,True,None):
                self.assertEqual(api[key](bad,OUT,28),0)
            for ptr in (0,-1,True,0x3000,OUT+37,edge+1):
                self.assertEqual(api[key](0,ptr,28),0)
            for size in (0,27,29,True,28.0,(1<<32)+28):
                self.assertEqual(api[key](0,OUT,size),0)
        self.assertEqual(api[SET](0,0x5000,28),0)
        self.assertEqual(api[GET](0,0x4000,28),0)
        for i in range(14):
            for bad in (3,0x400,0x800,0xffff):
                invalid=list(IDENTITY);invalid[i]=bad
                memory.write(OUT+1,encode(invalid))
                self.assertEqual(api[SET](0,OUT+1,28),0)
        for bad in (None,(),[0]*13,[0]*15,[0]*13+[True],[0]*13+[1.0],[0]*13+[-1]):
            self.assertFalse(device.set_button_map(0,bad))
        self.assertEqual(device.position,0)
        self.assertEqual(device.button_map(0),IDENTITY)
        self.assertEqual(memory.read(0x3000,27),b"?"*27)
        self.assertEqual(memory.read(0x301b,28),b"X"*28)
        self.assertEqual(api[GET](0,OUT+1,28),1)
        self.assertEqual(device.position,0)
        self.assertEqual(memory.read(OUT+1,28),encode(IDENTITY))
        self.assertEqual(api[SET](3,edge,28),1)
        self.assertEqual(device.position,1)
        self.assertEqual(device.button_map(3),tuple(reversed(BITS)))
        self.assertEqual(api[GET](3,0x5000,28),1)
        self.assertEqual(device.filtered_packet_event_stats(3),(0,0))

    def test_real_repeated_guest_imports(self):
        code=bytearray.fromhex("48 83 ec 28")
        def rel(op,target):
            code.extend(bytes.fromhex(op))
            code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        for i in range(2):
            for j in range(3):
                code.extend(bytes.fromhex("31 c9"))
                rel("48 8d 15",(0x3100 if j==0 else 0x3120 if j==1 else 0x3140))
                code.extend(bytes.fromhex("41 b8 1c 00 00 00"))
                rel("ff 15",0x2200+i*0x40+j*8)
                rel("89 05",0x3180+i*12+j*4)
        code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
        image,_=fixture("input.dll",("SetControllerButtonMap","GetControllerButtonMap","GetControllerFilteredState"),bytes(code))
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image)
        mapping=tuple(reversed(BITS))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,input_device=True,backend=backend)
            try:
                cpu.input.apply(0,{"buttons":0x1000})
                cpu.memory.write(IMAGE_BASE+0x3100,encode(mapping))
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3120,28),encode(mapping))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3140,16), struct.pack("<I12x",project(0x1000,mapping)))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3180,24),struct.pack("<6I",*([1]*6)))
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
