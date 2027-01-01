"""Independent, bounded digital transitions for the mapped controller view."""
import random
import struct
import unittest

from tests.test_input import Clock
from tests.test_input_button_map import BITS, IDENTITY, project
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.input import InputDevice, input_services, parse_script
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu

READ = ("input.dll", "ReadControllerFilteredButtonEvent")
BATCH = ("input.dll", "ReadControllerFilteredButtonEvents")
STATS = ("input.dll", "GetControllerFilteredButtonEventStats")
OUT = 0x2000
U64 = (1 << 64) - 1


def encode(events):
    return b"".join(struct.pack("<QII", *event) for event in events)


class FilteredButtonTests(unittest.TestCase):
    def test_many_to_one_hidden_latches_and_same_tick_map_change(self):
        clock = Clock()
        device = InputDevice(clock, parse_script(
            "1 0 buttons=a\n2 0 buttons=a+b\n2 0 buttons=b\n"
            "3 0 connected=0\n4 0 buttons=x\n5 0 connected=1"))
        mapping = list(IDENTITY)
        mapping[10] = mapping[11] = 0x4000
        device.set_button_map(0, mapping)
        clock.ticks = 2
        device.set_button_map(0, IDENTITY)
        # Due lines use the old map; only the final mapping emits the edge.
        self.assertEqual(device.filtered_button_events(0),
                         ((1, 0x4000, 0), (2, 0x2000, 0x4000)))
        clock.ticks = 4
        device.set_button_map(0, (0,) * 14)
        device.xinput_enable(False)
        clock.ticks = 5
        self.assertEqual(device.filtered_button_events(0),
                         ((1, 0x4000, 0), (2, 0x2000, 0x4000), (3, 0, 0x2000)))
        device.set_button_map(0, IDENTITY)
        device.set_dead_zones(0, 1, 2, 3)
        device.apply(0, {"lx": 123})
        device.set_vibration(0, 5, 6)
        self.assertEqual(device.filtered_button_events(0)[-1], (5, 0x4000, 0))
        self.assertEqual(device.filtered_button_event_stats(0), (4, 0))
        self.assertEqual(device.button_events(0), (
            (1, 0x1000, 0), (2, 0x2000, 0), (2, 0, 0x1000),
            (3, 0, 0x2000), (5, 0x4000, 0)))
        self.assertEqual(device.filtered_button_events(3), ())

    def test_seeded_four_slot_edge_ledger(self):
        rng = random.Random(89839)
        clock = Clock()
        device = InputDevice(clock)
        maps, raw, connected = [IDENTITY]*4, [0]*4, [True, False, False, False]
        queues = [[[] for _ in range(4)] for _ in range(2)]
        lost = [[0]*4 for _ in range(2)]
        def visible(i, mapped):
            return (project(raw[i], maps[i]) if mapped else raw[i]) if connected[i] else 0
        for n in range(4096):
            i = rng.randrange(4)
            clock.ticks = n//3
            old = [visible(i, view) for view in range(2)]
            operation = rng.randrange(8)
            if operation == 0:
                maps[i] = tuple(rng.choice((0,*BITS)) for _ in BITS)
                self.assertTrue(device.set_button_map(i, maps[i]))
            elif operation == 1:
                connected[i] = not connected[i]
                self.assertTrue(device.connect(i, connected[i]))
            elif operation == 2:
                self.assertTrue(device.apply(i, {"lx": rng.randrange(-32768,32768)}))
            else:
                raw[i] = rng.getrandbits(32)
                self.assertTrue(device.apply(i, {"buttons":raw[i]}))
            for view in range(2):
                new = visible(i, view)
                if old[view] != new:
                    q = queues[view][i]
                    q.append((clock.ticks, new & ~old[view], old[view] & ~new))
                    if len(q) > 256:
                        q.pop(0)
                        lost[view][i] += 1
                read = device.read_filtered_button_events if view else device.read_button_events
                events = device.filtered_button_events if view else device.button_events
                stats = device.filtered_button_event_stats if view else device.button_event_stats
                if n % 61 == 0:
                    cap = rng.randrange(1,8)
                    expected = queues[view][i][:cap]
                    del queues[view][i][:cap]
                    got = []
                    self.assertEqual(read(i,cap,got.extend),len(expected))
                    self.assertEqual(got,expected)
                for j in range(4):
                    self.assertEqual(events(j),tuple(queues[view][j]))
                    self.assertEqual(stats(j),(len(queues[view][j]),lost[view][j]))
        self.assertTrue(all(lost[0]))
        self.assertTrue(all(lost[1]))

    def test_profile_update_once_and_saturating_loss(self):
        clock = Clock()
        device = InputDevice(clock)
        device.apply(0, {"buttons":0x1000})
        calibration, _, analog = device.filter_profile(0)
        mapping = (0,)*14
        clock.ticks = U64 + 2
        for n in range(255):
            self.assertTrue(device.set_filter_profile(0, calibration,
                             mapping if n%2==0 else IDENTITY, analog))
        self.assertEqual(device.filtered_button_event_stats(0),(256,0))
        device._filtered_button_dropped[0] = U64-1
        device.set_button_map(0,IDENTITY)
        device.set_button_map(0,mapping)
        self.assertEqual(device.filtered_button_event_stats(0),(256,U64))
        self.assertEqual(device.filtered_button_events(0)[-2:],
                         ((1,0x1000,0),(1,0,0x1000)))
        self.assertEqual(device.button_event_stats(0),(1,0))
        before = device.filtered_packet_event_stats(0)
        got = []
        self.assertEqual(device.read_filtered_button_events(0,256,got.extend),256)
        self.assertEqual(device.filtered_button_event_stats(0),(0,U64))
        self.assertEqual(device.filtered_packet_event_stats(0),before)

    def test_checked_spans_and_sink_failure_are_non_consuming(self):
        clock = Clock()
        device = InputDevice(clock,parse_script("1 0 buttons=a\n2 0 buttons=b\n3 0 buttons=0"))
        memory = Memory()
        memory.map(OUT,64,"rw",b"!"*64)
        memory.map(0x3000,64,"r")
        memory.map(0x4000,64,"w")
        api = input_services(device,memory)
        clock.ticks = 5
        for name in (READ,STATS):
            for pointer in (0,OUT+49,0x3000,0x5000):
                self.assertEqual(api[name](0,pointer),0)
            for index in (-1,4,True,0.0,2**32):
                self.assertEqual(api[name](index,OUT),0)
        for capacity in (0,-1,257,True,1.0,2**32):
            self.assertEqual(api[BATCH](0,OUT,capacity),0)
        self.assertEqual(api[BATCH](0,OUT+1,4),0)
        self.assertEqual(device.position,0)
        self.assertEqual(memory.read(OUT,64),b"!"*64)
        self.assertEqual(api[STATS](0,OUT),1)
        self.assertEqual(memory.read(OUT,16),struct.pack("<IIQ",3,0,0))
        expected = device.filtered_button_events(0)
        def fail(_): raise RuntimeError("sink rejected")
        with self.assertRaises(RuntimeError):
            device.read_filtered_button_event(0,fail)
        with self.assertRaises(RuntimeError):
            device.read_filtered_button_events(0,3,fail)
        self.assertEqual(device.filtered_button_events(0),expected)
        memory.write(OUT,b"!"*64)
        self.assertEqual(api[BATCH](0,OUT,4),3)
        self.assertEqual(memory.read(OUT,64),encode(expected)+b"!"*16)
        self.assertEqual(api[READ](0,OUT+48),0)
        self.assertEqual(memory.read(OUT+48,16),b"!"*16)
        self.assertEqual(api[STATS](0,0x4000),1)
        self.assertEqual(device.button_event_stats(0),(3,0))
        self.assertEqual(device.filtered_packet_event_stats(0),(3,0))

    def test_repeated_named_guest_imports_all_engines(self):
        code = bytearray.fromhex("48 83 ec 28")
        def rel(op,target):
            code.extend(bytes.fromhex(op))
            code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        for group in range(2):
            for j in range(3):
                code.extend(bytes.fromhex("31 c9"))
                rel("48 8d 15",0x3100+group*64+j*16)
                code.extend(bytes.fromhex("41 b8 01 00 00 00"))
                rel("ff 15",0x2200+group*0x40+j*8)
                rel("89 05",0x3180+group*12+j*4)
        code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
        image,_ = fixture("input.dll",(STATS[1],READ[1],BATCH[1]),bytes(code))
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image)
        script = parse_script("0 0 buttons=a\n0 0 buttons=b\n0 0 buttons=0")
        for backend in backends():
            cpu = create_pe_cpu(image,return_from_entry=True,input_device=True,
                                input_script=script,backend=backend)
            try:
                cpu.run(1000)
                data = cpu.memory.read(IMAGE_BASE+0x3100,112)
                self.assertEqual(data[:48],struct.pack("<IIQ",3,0,0)+
                                 encode(((0,0x1000,0),(0,0x2000,0x1000))))
                self.assertEqual(data[64:112],struct.pack("<IIQ",1,0,0)+
                                 encode(((0,0,0x2000),))+bytes(16))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3180,24),struct.pack("<6I",1,1,1,1,1,0))
                self.assertEqual(cpu.input.button_event_stats(0),(3,0))
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
