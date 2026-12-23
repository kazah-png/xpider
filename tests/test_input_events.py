"""Buffered synthetic button changes retain transitions between polls."""
import struct
import unittest

from pe_loader import parse_pe
from tests.test_input import Clock
from tests.test_tls import build_image
from xpider_emu.input import InputDevice, input_services, parse_script
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu

OUT = 0x2000
READ = ("input.dll", "ReadControllerButtonEvent")
STATS = ("input.dll", "GetControllerButtonEventStats")


class ButtonEventTests(unittest.TestCase):
    def test_late_poll_retains_order_and_visible_edges(self):
        clock = Clock()
        device = InputDevice(clock, parse_script(
            "10 0 buttons=a\n"
            "10 0 buttons=a+b\n"
            "10 0 buttons=b\n"
            "11 0 buttons=b rt=255\n"
            "12 0 buttons=0\n"
            "13 0 buttons=0x80000000\n"
            "14 1 buttons=a\n"
            "15 1 connected=1 buttons=x\n"
            "16 1 buttons=b connected=0\n"
            "17 1 buttons=y\n"
            "18 1 connected=1\n"))
        clock.ticks = 100
        self.assertEqual(device.button_events(0),
                         ((10, 0x1000, 0), (10, 0x2000, 0),
                          (10, 0, 0x1000), (12, 0, 0x2000),
                          (13, 0x80000000, 0)))
        self.assertEqual(device.button_events(1),
                         ((15, 0x4000, 0), (16, 0, 0x4000), (18, 0x8000, 0)))
        self.assertEqual(device.state(1).buttons, 0x8000)
        self.assertEqual(device.button_events(2), ())
        self.assertEqual(device.button_events_dropped(1), 0)

    def test_explicit_connection_and_change_sets(self):
        clock = Clock()
        device = InputDevice(clock, parse_script("4 0 buttons=a\n"))
        clock.ticks = 8
        self.assertTrue(device.connect(0, False))
        self.assertTrue(device.apply(0, {"buttons": 0x2000}))
        self.assertTrue(device.connect(0, True))
        self.assertTrue(device.apply(0, {"buttons": 0x3000}))
        self.assertTrue(device.apply(0, {"rt": 17}))
        self.assertFalse(device.apply(0, {"buttons": 0, "unknown": 1}))
        self.assertEqual(device.state(0).buttons, 0x3000)
        self.assertEqual(device.button_events(0),
                         ((4, 0x1000, 0), (8, 0, 0x1000),
                          (8, 0x2000, 0), (8, 0x1000, 0)))
        self.assertTrue(device.connect(0, True))
        self.assertEqual(len(device.button_events(0)), 4)

    def test_fifo_overflow_per_channel_and_stats(self):
        clock = Clock()
        memory = Memory()
        memory.map(OUT, 40, "rw", b"!"*40)
        device = InputDevice(clock)
        device.connect(1)
        device.apply(1, {"buttons": 0x1000})
        for i in range(300):
            clock.ticks = i
            device.apply(0, {"buttons": 1 if i % 2 == 0 else 0})
        api = input_services(device, memory)
        self.assertEqual(api[STATS](0, OUT), 1)
        self.assertEqual(struct.unpack("<IIQ", memory.read(OUT, 16)), (256, 0, 44))
        self.assertEqual(api[STATS](1, OUT), 1)
        self.assertEqual(struct.unpack("<IIQ", memory.read(OUT, 16)), (1, 0, 0))
        for i in range(44, 300):
            self.assertEqual(api[READ](0, OUT), 1)
            self.assertEqual(struct.unpack("<QII", memory.read(OUT, 16)),
                             (i, int(i % 2 == 0), int(i % 2 == 1)))
        self.assertEqual(api[READ](0, OUT), 0)
        self.assertEqual(api[STATS](0, OUT), 1)
        self.assertEqual(struct.unpack("<IIQ", memory.read(OUT, 16)), (0, 0, 44))
        self.assertEqual(api[READ](1, OUT), 1)
        self.assertEqual(struct.unpack("<QII", memory.read(OUT, 16)), (0, 0x1000, 0))
        self.assertEqual(memory.read(OUT+16, 24), b"!"*24)

    def test_invalid_span_or_index_does_not_consume_or_sync(self):
        clock = Clock()
        memory = Memory()
        memory.map(OUT, 32, "rw", b"!"*32)
        memory.map(0x3000, 16, "r")
        device = InputDevice(clock, parse_script("2 0 buttons=a\n3 0 connected=0\n"))
        api = input_services(device, memory)
        clock.ticks = 9
        for key in (READ, STATS):
            for pointer in (0, OUT+17, 0x3000, 0x4000):
                self.assertEqual(api[key](0, pointer), 0)
            for index in (-1, 4, True, 0.0, 0x100000000):
                self.assertEqual(api[key](index, OUT), 0)
        self.assertEqual(device.position, 0)
        self.assertEqual(memory.read(OUT, 32), b"!"*32)
        # Disconnection produces a synthetic release, which is still
        # observable even though the current input state is hidden.
        self.assertEqual(api[READ](0, OUT), 1)
        self.assertIsNone(device.state(0))
        self.assertEqual(struct.unpack("<QII", memory.read(OUT, 16)), (2, 0x1000, 0))
        self.assertEqual(api[READ](0, OUT+17), 0)
        self.assertEqual(api[READ](0, OUT+16), 1)
        self.assertEqual(struct.unpack("<QII", memory.read(OUT+16, 16)), (3, 0, 0x1000))
        saved = memory.read(OUT, 32)
        self.assertEqual(api[READ](0, OUT), 0)
        self.assertEqual(memory.read(OUT, 32), saved)
        self.assertEqual(api[STATS](0, OUT), 1)
        self.assertEqual(struct.unpack("<IIQ", memory.read(OUT, 16)), (0, 0, 0))

    def test_wrap_timestamp_and_saturating_loss_count(self):
        clock = Clock()
        device = InputDevice(clock)
        clock.ticks = (1 << 64)+5
        device.apply(0, {"buttons": 0x80000000})
        self.assertEqual(device.button_events(0), ((5, 0x80000000, 0),))
        for i in range(255):
            device.apply(0, {"buttons": i+1})
        device._button_dropped[0] = (1 << 64)-2
        device.apply(0, {"buttons": 0})
        device.apply(0, {"buttons": 1})
        self.assertEqual(device.button_events_dropped(0), (1 << 64)-1)


def make_guest():
    names = (READ[1], STATS[1], "GetControllerButtons")
    iat = {name: 0x20C0+i*8 for i, name in enumerate(names)}
    result = 0x3100
    code = bytearray()

    def emit(hexstr):
        code.extend(bytes.fromhex(hexstr))

    def rel(prefix, target):
        emit(prefix)
        code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))

    def call(name):
        rel("ff 15", iat[name])

    def record(slot):
        rel("89 05", result+0x60+slot*4)

    emit("48 83 ec 28 31 c9")
    call("GetControllerButtons")
    record(0)
    # Timeline has already returned to zero, but all four changes
    # scheduled at tick zero remain individually available.
    for slot in range(5):
        emit("31 c9")
        rel("48 8d 15", result+0x10*slot)
        call(READ[1])
        record(slot+1)
    emit("31 c9")
    rel("48 8d 15", result+0x50)
    call(STATS[1])
    record(6)
    emit("48 83 c4 28 31 c0 c3")

    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2100, 0x20C0)
    data[0x500:0x50A] = b"input.dll\0"
    for i, name in enumerate(names):
        rva = 0x2120+0x40*i
        struct.pack_into("<Q", data, 0x480+i*8, rva)
        struct.pack_into("<Q", data, 0x4C0+i*8, rva)
        at = 0x400+rva-0x2000
        raw = b"\0\0"+name.encode("ascii")+b"\0"
        data[at:at+len(raw)] = raw
    return data


class ButtonEventGuestTests(unittest.TestCase):
    def test_guest_observes_press_release_even_when_current_mask_is_zero(self):
        script = parse_script("0 0 buttons=a\n0 0 buttons=b\n"
                              "0 0 buttons=x\n0 0 buttons=0\n")
        cpu = create_pe_cpu(parse_pe(make_guest()), return_from_entry=True,
                            input_device=True, input_script=script)
        cpu.run(max_steps=100)
        out = 0x140003100
        self.assertEqual(struct.unpack("<7I", cpu.memory.read(out+0x60, 28)),
                         (0, 1, 1, 1, 1, 0, 1))
        self.assertEqual([struct.unpack("<QII", cpu.memory.read(out+i*16, 16))
                          for i in range(4)],
                         [(0, 0x1000, 0), (0, 0x2000, 0x1000),
                          (0, 0x4000, 0x2000), (0, 0, 0x4000)])
        self.assertEqual(cpu.memory.read(out+0x40, 32), bytes(32))
        self.assertEqual(cpu.input.button_events(0), ())

    def test_imports_stay_opt_in(self):
        with self.assertRaisesRegex(PEExecutionError, "import"):
            create_pe_cpu(parse_pe(make_guest()))
