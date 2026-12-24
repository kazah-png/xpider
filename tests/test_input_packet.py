"""One packet revision per effective raw controller update."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_input import Clock
from tests.test_tls import build_image
from xpider_emu.input import InputDevice, input_services, parse_script
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu

GET = ("input.dll", "GetControllerPacket")
OUT = 0x2000
U64 = (1 << 64)-1
FMT = "<QQIIIBBhhhh2x"


def unpack(data):
    return struct.unpack(FMT, data)


def read(device, index):
    return unpack(device.packet(index))


class PacketTests(unittest.TestCase):
    def test_initial_and_late_poll_with_transient_changes(self):
        clock = Clock()
        device = InputDevice(clock, parse_script(
            "2 0 lt=255 lx=-32768\n"
            "2 0 lt=0 lx=0\n"
            "3 0 connected=0\n"
            "4 0 buttons=b lx=8000\n"
            "5 0 connected=1 buttons=0 lx=0\n"
            "6 0 connected=1\n"
            "8 1 connected=1\n"
            "9 1 connected=0\n"))
        self.assertEqual(read(device, 0), (0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0))
        self.assertEqual(read(device, 1), (0,)*11)
        clock.ticks = 100
        self.assertEqual(read(device, 0), (4, 5, 1, 0, 0, 0, 0, 0, 0, 0, 0))
        self.assertEqual(read(device, 1), (2, 9)+(0,)*9)
        self.assertEqual(device.button_events(0), ())
        self.assertEqual(device.button_events(1), ())
        self.assertEqual(read(device, 2), (0,)*11)

    def test_hidden_changes_and_filtered_view_do_not_advance_raw_packet(self):
        clock = Clock()
        device = InputDevice(clock)
        clock.ticks = 20
        self.assertTrue(device.apply(2, {"buttons": 0x80000000, "lx": -32768, "rt": 255}))
        self.assertEqual(read(device, 2), (0,)*11)
        self.assertTrue(device.connect(2))
        self.assertEqual(read(device, 2), (1, 20, 1, 0, 0x80000000, 0, 255, -32768, 0, 0, 0))
        self.assertTrue(device.set_dead_zones(2, 100, 200, 30))
        self.assertTrue(device.set_vibration(2, 10, 20))
        self.assertTrue(device.read_button_event(2, lambda _event: None))
        clock.ticks = 21
        self.assertTrue(device.connect(2))
        self.assertTrue(device.apply(2, {"lx": -32768}))
        self.assertFalse(device.apply(2, {"lx": 100, "unknown": 1}))
        self.assertEqual(read(device, 2)[:2], (1, 20))
        self.assertTrue(device.connect(2, False))
        self.assertEqual(read(device, 2), (2, 21)+(0,)*9)
        self.assertTrue(device.apply(2, {"lt": 3, "rx": 32767}))
        clock.ticks = 22
        self.assertTrue(device.apply(2, {"connected": 1, "buttons": 0x2000}))
        self.assertEqual(read(device, 2), (3, 22, 1, 0, 0x2000, 3, 255, -32768, 0, 32767, 0))
        self.assertEqual(device.vibration(2), (0, 0))

    def test_four_slots_against_independent_model(self):
        rng = random.Random(20261224)
        clock = Clock()
        device = InputDevice(clock)
        connected = [1, 0, 0, 0]
        keys = ["buttons", "lt", "rt", "lx", "ly", "rx", "ry"]
        raw = [[0]*7 for _ in range(4)]
        rev = [0]*4
        last = [0]*4

        def visible(i):
            return (connected[i], *raw[i]) if connected[i] else (0,)*8

        for n in range(2048):
            clock.ticks = n//3
            i = rng.randrange(4)
            before = visible(i)
            changes = {}
            for k in rng.sample(keys+["connected"], rng.randrange(6)):
                if k == "connected":
                    connected[i] = changes[k] = rng.randrange(2)
                else:
                    j = keys.index(k)
                    values = ([0, 1, 0xffffffff] if j == 0 else
                              [0, 1, 255] if j <= 2 else [-32768, 0, 32767])
                    raw[i][j] = changes[k] = rng.choice(values)
            self.assertTrue(device.apply(i, changes))
            if visible(i) != before:
                rev[i] += 1
                last[i] = clock.ticks
            for j in range(4):
                flag, *state = visible(j)
                self.assertEqual(read(device, j), (rev[j], last[j], flag, 0, *state))

    def test_revision_and_tick_wrap(self):
        clock = Clock()
        device = InputDevice(clock)
        device._packet_revision[0] = U64
        clock.ticks = U64+9
        device.apply(0, {"ly": 1})
        self.assertEqual(read(device, 0)[:2], (0, 8))
        device.apply(0, {"ry": -1})
        self.assertEqual(read(device, 0)[:2], (1, 8))

    def test_full_writable_span_before_sync(self):
        clock = Clock()
        memory = Memory()
        memory.map(OUT, 80, "rw", b"!"*80)
        memory.map(0x3000, 40, "r")
        device = InputDevice(clock, parse_script("3 0 connected=0\n"))
        clock.ticks = 7
        api = input_services(device, memory)
        for pointer in (0, OUT+41, 0x3000, 0x4000):
            self.assertEqual(api[GET](0, pointer), 0)
        for index in (-1, 4, True, 0.0, 0x100000000):
            self.assertEqual(api[GET](index, OUT), 0)
        self.assertEqual(device.position, 0)
        self.assertEqual(memory.read(OUT, 80), b"!"*80)
        self.assertEqual(api[GET](0, OUT), 1)
        self.assertEqual(unpack(memory.read(OUT, 40)), (1, 3)+(0,)*9)
        self.assertEqual(memory.read(OUT+40, 40), b"!"*40)
        self.assertEqual(api[GET](1, OUT+40), 1)
        self.assertEqual(unpack(memory.read(OUT+40, 40)), (0,)*11)


def guest():
    code = bytearray()

    def emit(s):
        code.extend(bytes.fromhex(s))

    def rel(s, target):
        emit(s)
        code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))

    emit("48 83 ec 28")
    for slot in range(3):
        emit("b9")
        code.extend(struct.pack("<I", slot))
        rel("48 8d 15", 0x3100+40*slot)
        rel("ff 15", 0x20c0)
        rel("89 05", 0x3180+4*slot)
    emit("48 83 c4 28 31 c0 c3")
    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2100, 0x20c0)
    struct.pack_into("<Q", data, 0x480, 0x2120)
    struct.pack_into("<Q", data, 0x4c0, 0x2120)
    data[0x500:0x50a] = b"input.dll\0"
    name = b"\0\0GetControllerPacket\0"
    data[0x520:0x520+len(name)] = name
    return data


class PacketGuestTests(unittest.TestCase):
    def test_guest_observes_revision_and_connection_with_one_call(self):
        script = parse_script("0 0 lx=20\n0 0 lx=0\n0 0 lt=255\n"
                              "0 1 connected=1\n0 1 connected=0\n"
                              "0 2 connected=1 buttons=b ry=-32768")
        image = parse_pe(guest())
        with self.assertRaisesRegex(PEExecutionError, "import"):
            create_pe_cpu(image)
        cpu = create_pe_cpu(image, return_from_entry=True, input_device=True,
                            input_script=script)
        cpu.run(max_steps=100)
        out = 0x140003100
        self.assertEqual(struct.unpack("<3I", cpu.memory.read(out+0x80, 12)), (1,)*3)
        rows = [unpack(cpu.memory.read(out+40*i, 40)) for i in range(3)]
        self.assertEqual(rows, [(3, 0, 1, 0, 0, 255, 0, 0, 0, 0, 0),
                                (2,)+(0,)*10,
                                (1, 0, 1, 0, 0x2000, 0, 0, 0, 0, 0, -32768)])
