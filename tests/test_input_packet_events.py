"""Full raw controller transitions remain visible between guest polls."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_input import Clock
from tests.test_tls import build_image
from xpider_emu import codegen
from xpider_emu.input import InputDevice, input_services, parse_script
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu

READ = ("input.dll", "ReadControllerPacketEvent")
STATS = ("input.dll", "GetControllerPacketEventStats")
GET = ("input.dll", "GetControllerPacket")
OUT = 0x2000
U64 = (1 << 64)-1
FMT = "<QQIIIBBhhhh2x"


def packet(revision, tick, connected, buttons=0, lt=0, rt=0,
           lx=0, ly=0, rx=0, ry=0):
    return struct.pack(FMT, revision, tick, connected, 0,
                       buttons, lt, rt, lx, ly, rx, ry)


class PacketEventTests(unittest.TestCase):
    def test_same_tick_analog_reversals_and_connection_changes_are_snapshots(self):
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
        self.assertEqual(device.packet_events(0), ())
        clock.ticks = 100
        expected = (packet(1, 2, 1, lt=255, lx=-32768),
                    packet(2, 2, 1), packet(3, 3, 0), packet(4, 5, 1))
        self.assertEqual(device.packet_events(0), expected)
        self.assertEqual(device.packet(0), expected[-1])
        self.assertEqual(device.packet_events(1), (packet(1, 8, 1), packet(2, 9, 0)))
        self.assertEqual(device.packet_events(2), ())
        self.assertEqual(device.button_events(0), ())
        self.assertEqual(device.packet_event_stats(0), (4, 0))
        device.set_dead_zones(0, 100, 200, 30)
        device.set_vibration(0, 4, 5)
        self.assertEqual(device.packet_events(0), expected)

    def test_direct_change_set_single_revision_and_hidden_latches(self):
        clock = Clock()
        device = InputDevice(clock)
        clock.ticks = 10
        device.apply(2, {"buttons": 0x80000000, "rt": 255})
        self.assertEqual(device.packet_events(2), ())
        device.connect(2)
        device.apply(2, {"lx": 32767, "rt": 0, "buttons": 0})
        device.connect(2, True)
        device.connect(2, False)
        device.apply(2, {"ly": -32768})
        clock.ticks = 11
        device.apply(2, {"connected": 1, "buttons": 0x1000})
        expected = (packet(1, 10, 1, buttons=0x80000000, rt=255),
                    packet(2, 10, 1, lx=32767), packet(3, 10, 0),
                    packet(4, 11, 1, buttons=0x1000, lx=32767, ly=-32768))
        self.assertEqual(device.packet_events(2), expected)
        self.assertTrue(device.read_button_event(2, lambda _: None))
        self.assertEqual(device.packet_events(2), expected)
        drained = []
        self.assertTrue(device.read_packet_event(2, drained.append))
        self.assertEqual(drained, [expected[0]])
        self.assertEqual(device.packet_events(2), expected[1:])
        self.assertEqual(device.packet(2), expected[-1])

    def test_seeded_four_slot_model_including_drain_and_overflow(self):
        rng = random.Random(351)
        clock = Clock()
        device = InputDevice(clock)
        flags = [1, 0, 0, 0]
        axes = [[0]*7 for _ in range(4)]
        revisions = [0]*4
        dropped = [0]*4
        events = [[] for _ in range(4)]
        fields = ["buttons", "lt", "rt", "lx", "ly", "rx", "ry"]

        def visible(i):
            return (flags[i], *axes[i]) if flags[i] else (0,)*8

        for n in range(4096):
            clock.ticks = n//4
            i = rng.randrange(4)
            before = visible(i)
            changes = {}
            for key in rng.sample(fields+["connected"], rng.randrange(1, 7)):
                if key == "connected":
                    flags[i] = changes[key] = rng.randrange(2)
                else:
                    j = fields.index(key)
                    options = ([0, 1, 0xffffffff] if j == 0 else
                               [0, 1, 255] if j <= 2 else [-32768, 0, 32767])
                    axes[i][j] = changes[key] = rng.choice(options)
            self.assertTrue(device.apply(i, changes))
            after = visible(i)
            if after != before:
                revisions[i] += 1
                events[i].append(packet(revisions[i], clock.ticks, *after))
                if len(events[i]) > 256:
                    events[i].pop(0)
                    dropped[i] += 1
            if n % 17 == 0:
                actual = []
                wanted = events[i].pop(0) if events[i] else None
                self.assertEqual(device.read_packet_event(i, actual.append), wanted is not None)
                self.assertEqual(actual, [wanted] if wanted is not None else [])
            for j in range(4):
                self.assertEqual(device.packet_event_stats(j), (len(events[j]), dropped[j]))
                self.assertEqual(device.packet_events(j), tuple(events[j]))
        self.assertTrue(all(dropped))

    def test_revision_tick_wrap_and_independent_saturating_loss(self):
        clock = Clock()
        device = InputDevice(clock)
        device._packet_revision[0] = U64
        clock.ticks = U64+9
        device.apply(0, {"ly": 1})
        self.assertEqual(device.packet_events(0), (packet(0, 8, 1, ly=1),))
        for n in range(1, 256):
            device.apply(0, {"ly": n+1})
        device._packet_dropped[0] = U64-1
        device.apply(0, {"ly": -1})
        device.apply(0, {"ly": -2})
        self.assertEqual(device.packet_event_stats(0), (256, U64))
        self.assertEqual(device.packet_events(0)[-1], packet(257, 8, 1, ly=-2))
        self.assertEqual(device.packet_event_stats(1), (0, 0))
        self.assertEqual(device.button_event_stats(0), (0, 0))

    def test_invalid_span_or_slot_and_failed_sink_do_not_drain(self):
        clock = Clock()
        memory = Memory()
        memory.map(OUT, 80, "rw", b"!"*80)
        memory.map(0x3000, 40, "r")
        device = InputDevice(clock, parse_script("3 0 lx=42\n4 0 connected=0\n"))
        clock.ticks = 10
        api = input_services(device, memory)
        for key, size in ((READ, 40), (STATS, 16)):
            for pointer in (0, OUT+81-size, 0x3000, 0x4000):
                self.assertEqual(api[key](0, pointer), 0)
            for index in (-1, 4, True, 0.0, 0x100000000):
                self.assertEqual(api[key](index, OUT), 0)
        self.assertEqual(device.position, 0)
        self.assertEqual(memory.read(OUT, 80), b"!"*80)
        self.assertEqual(api[STATS](0, OUT), 1)
        self.assertEqual(struct.unpack("<IIQ", memory.read(OUT, 16)), (2, 0, 0))
        def fail(_record):
            raise RuntimeError("sink rejected")
        with self.assertRaises(RuntimeError):
            device.read_packet_event(0, fail)
        self.assertEqual(api[READ](0, OUT), 1)
        self.assertEqual(memory.read(OUT, 40), packet(1, 3, 1, lx=42))
        self.assertEqual(api[READ](0, OUT+40), 1)
        self.assertEqual(memory.read(OUT+40, 40), packet(2, 4, 0))
        saved = memory.read(OUT, 80)
        self.assertEqual(api[READ](0, OUT), 0)
        self.assertEqual(memory.read(OUT, 80), saved)
        self.assertEqual(device.packet(0), packet(2, 4, 0))
        self.assertEqual(api[STATS](0, OUT), 1)
        self.assertEqual(struct.unpack("<IIQ", memory.read(OUT, 16)), (0, 0, 0))

    def test_invalid_raw_changes_are_rejected_atomically_before_snapshot(self):
        device = InputDevice()
        for changes in ({"buttons": 1, "lx": 32768}, {"lx": -32769}, {"rt": 256},
                        {"lt": -1}, {"ly": 1.0}, {"buttons": -1},
                        {"buttons": 0x100000000}, {"connected": 2},
                        {"connected": 0, "unknown": 1}):
            self.assertFalse(device.apply(0, changes))
            self.assertEqual(device.packet_events(0), ())
            self.assertEqual(device.packet(0), packet(0, 0, 1))
            self.assertEqual(device.button_events(0), ())


def guest():
    names = (READ[1], STATS[1], GET[1])
    iat = {name: 0x20c0+i*8 for i, name in enumerate(names)}
    code = bytearray.fromhex("48 83 ec 28")

    def emit(s):
        code.extend(bytes.fromhex(s))

    def rel(s, target):
        emit(s)
        code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))

    def service(name, address, result):
        emit("31 c9")
        rel("48 8d 15", address)
        rel("ff 15", iat[name])
        rel("89 05", result)

    service(GET[1], 0x3000, 0x3180)
    service(STATS[1], 0x3030, 0x3184)
    for i in range(5):
        service(READ[1], 0x3040+i*40, 0x3188+i*4)
    service(STATS[1], 0x3120, 0x319c)
    emit("48 83 c4 28 31 c0 c3")
    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2100, 0x20c0)
    data[0x500:0x50a] = b"input.dll\0"
    for i, name in enumerate(names):
        rva = 0x2120+0x40*i
        struct.pack_into("<Q", data, 0x480+i*8, rva)
        struct.pack_into("<Q", data, 0x4c0+i*8, rva)
        offset = 0x400+rva-0x2000
        record = b"\0\0"+name.encode("ascii")+b"\0"
        data[offset:offset+len(record)] = record
    return data


class PacketEventGuestTests(unittest.TestCase):
    def test_guest_observes_full_transition_history_in_all_engines(self):
        image = parse_pe(guest())
        script = parse_script("0 0 lx=32767\n0 0 lx=0\n"
                              "0 0 connected=0\n0 0 connected=1 rt=255")
        with self.assertRaisesRegex(PEExecutionError, "import"):
            create_pe_cpu(image)
        expected = (packet(1, 0, 1, lx=32767), packet(2, 0, 1),
                    packet(3, 0, 0), packet(4, 0, 1, rt=255))
        base = image.image_base
        for backend in ("interpreter", "jit", "native", "block"):
            if backend == "native" and load_library() is None:
                continue
            if backend == "block" and not codegen.available():
                continue
            with self.subTest(backend=backend):
                cpu = create_pe_cpu(image, return_from_entry=True, input_device=True,
                                    input_script=script, backend=backend)
                if cpu.native_runner is not None:
                    self.addCleanup(cpu.native_runner.close)
                cpu.run(max_steps=1000)
                self.assertEqual(cpu.memory.read(base+0x3000, 40), expected[-1])
                self.assertEqual(struct.unpack("<IIQ", cpu.memory.read(base+0x3030, 16)), (4, 0, 0))
                self.assertEqual(tuple(cpu.memory.read(base+0x3040+i*40, 40) for i in range(4)), expected)
                self.assertEqual(cpu.memory.read(base+0x3040+4*40, 40), bytes(40))
                self.assertEqual(struct.unpack("<IIQ", cpu.memory.read(base+0x3120, 16)), (0, 0, 0))
                self.assertEqual(struct.unpack("<8I", cpu.memory.read(base+0x3180, 32)),
                                 (1, 1, 1, 1, 1, 1, 0, 1))


if __name__ == "__main__":
    unittest.main()
