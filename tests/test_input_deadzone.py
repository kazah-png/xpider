"""Axial dead zones are an optional view, not a change to the input timeline."""
import struct
import unittest
from fractions import Fraction

from pe_loader import parse_pe
from tests.test_input import Clock
from tests.test_tls import build_image
from xpider_emu.input import InputDevice, input_services, parse_script
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu

SET = ("input.dll", "SetControllerDeadZones")
GET = ("input.dll", "GetControllerFilteredState")
RAW = ("input.dll", "GetControllerState")
OUT = 0x2000


def reference(value, threshold, limit):
    magnitude = abs(value)
    fraction = max(Fraction(0), Fraction(magnitude-threshold, limit-threshold))
    nearest = int(fraction*limit + Fraction(1, 2))
    return -nearest if value < 0 else nearest


def fields(data):
    return struct.unpack("<IBBhhhh2x", data)


class DeadZoneTests(unittest.TestCase):
    def test_default_view_and_independent_calibration(self):
        device = InputDevice(script=parse_script(
            "0 0 buttons=a lt=100 rt=200 lx=8000 ly=-8000 rx=-32768 ry=32767\n"
            "0 1 connected=1 buttons=b lt=100 rt=200 lx=8000 ly=-8000 rx=-32768 ry=32767"))
        self.assertEqual(device.filtered_state(0).packed(), device.packed(0))
        self.assertTrue(device.set_dead_zones(0, 8000, 16000, 100))
        self.assertEqual(fields(device.filtered_state(0).packed()),
                         (0x1000, 0, reference(200, 100, 255), 0, 0, -32768, 32767))
        self.assertEqual(fields(device.packed(0)), (0x1000, 100, 200, 8000, -8000, -32768, 32767))
        self.assertEqual(device.filtered_state(1).packed(), device.packed(1))
        self.assertEqual(device.button_events(0), ((0, 0x1000, 0),))
        self.assertTrue(device.set_dead_zones(0, 0, 0, 0))
        self.assertEqual(device.filtered_state(0).packed(), device.packed(0))

    def test_all_axes_and_trigger_values(self):
        device = InputDevice()
        # Sweep every signed 16-bit value through both stick signs and
        # several thresholds, including the last usable positive step.
        for zone in (0, 1, 7849, 32766):
            self.assertTrue(device.set_dead_zones(0, zone, zone, 31))
            last = -32769
            for value in range(-32768, 32768):
                device.apply(0, {"lx": value, "ry": value})
                filtered = device.filtered_state(0)
                expected = reference(value, zone, 32768 if value < 0 else 32767)
                self.assertEqual((filtered.left_x, filtered.right_y), (expected, expected))
                self.assertGreaterEqual(expected, last)
                last = expected
        for threshold in (0, 1, 30, 127, 254):
            self.assertTrue(device.set_dead_zones(0, 0, 0, threshold))
            for value in range(256):
                device.apply(0, {"lt": value, "rt": 255-value})
                f = device.filtered_state(0)
                self.assertEqual((f.left_trigger, f.right_trigger),
                                 (reference(value, threshold, 255), reference(255-value, threshold, 255)))

    def test_disconnected_latched_state_and_future_timeline(self):
        clock = Clock()
        device = InputDevice(clock, parse_script(
            "3 2 lx=10000 rt=255\n"
            "4 2 connected=1\n"
            "5 2 connected=0 lx=-32768\n"
            "6 2 connected=1"))
        self.assertTrue(device.set_dead_zones(2, 1000, 0, 200))
        self.assertIsNone(device.filtered_state(2))
        clock.ticks = 4
        self.assertEqual(device.filtered_state(2).left_x, reference(10000, 1000, 32767))
        clock.ticks = 5
        self.assertIsNone(device.filtered_state(2))
        clock.ticks = 6
        self.assertEqual(device.filtered_state(2).left_x, -32768)
        self.assertEqual(device.filtered_state(2).right_trigger, 255)
        self.assertEqual(device.button_events(2), ())

    def test_invalid_configuration_and_output_are_atomic(self):
        clock = Clock()
        memory = Memory()
        memory.map(OUT, 32, "rw", b"!"*32)
        memory.map(0x3000, 16, "r")
        device = InputDevice(clock, parse_script("3 0 lx=7000 buttons=b\n"))
        api = input_services(device, memory)
        self.assertEqual(api[SET](0, 7000, 0, 30), 1)
        clock.ticks = 7
        for args in ((4, 0, 0, 0), (True, 0, 0, 0), (0, -1, 0, 0),
                     (0, 0, 32767, 0), (0, 0, 0, 255), (0, 0, 0, True),
                     (0, 1.0, 0, 0), (0, 0, 0, 0x100000000)):
            self.assertEqual(api[SET](*args), 0)
        for pointer in (0, OUT+17, 0x3000, 0x4000):
            self.assertEqual(api[GET](0, pointer), 0)
        for index in (-1, 4, True, 0.0):
            self.assertEqual(api[GET](index, OUT), 0)
        self.assertEqual(device.position, 0)
        self.assertEqual(memory.read(OUT, 32), b"!"*32)
        self.assertEqual(api[GET](0, OUT), 1)
        self.assertEqual(fields(memory.read(OUT, 16)), (0x2000, 0, 0, 0, 0, 0, 0))
        self.assertEqual(api[GET](1, OUT+16), 0)
        self.assertEqual(memory.read(OUT+16, 16), b"!"*16)
        self.assertEqual(api[RAW](0, OUT+16), 1)
        self.assertEqual(fields(memory.read(OUT+16, 16)), (0x2000, 0, 0, 7000, 0, 0, 0))


def guest():
    names = (SET[1], GET[1], RAW[1])
    iat = {name: 0x20C0+i*8 for i, name in enumerate(names)}
    code = bytearray()

    def emit(s):
        code.extend(bytes.fromhex(s))

    def rel(s, target):
        emit(s)
        code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))

    emit("48 83 ec 28 31 c9 ba 40 1f 00 00 41 b8 10 27 00 00 41 b9 64 00 00 00")
    rel("ff 15", iat[SET[1]])
    rel("89 05", 0x3140)
    for i, name in enumerate((GET[1], RAW[1])):
        emit("31 c9")
        rel("48 8d 15", 0x3100+16*i)
        rel("ff 15", iat[name])
        rel("89 05", 0x3144+4*i)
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


class DeadZoneGuestTests(unittest.TestCase):
    def test_guest_calibrates_and_reads_both_views(self):
        script = parse_script("0 0 buttons=a lt=100 rt=255 lx=8000 ly=-32768 rx=20000 ry=-10000")
        cpu = create_pe_cpu(parse_pe(guest()), return_from_entry=True, input_device=True,
                            input_script=script)
        cpu.run(max_steps=100)
        out = 0x140003100
        self.assertEqual(struct.unpack("<3I", cpu.memory.read(out+0x40, 12)), (1, 1, 1))
        self.assertEqual(fields(cpu.memory.read(out, 16)),
                         (0x1000, 0, 255, 0, -32768, reference(20000, 10000, 32767), 0))
        self.assertEqual(fields(cpu.memory.read(out+16, 16)),
                         (0x1000, 100, 255, 8000, -32768, 20000, -10000))

    def test_imports_stay_opt_in(self):
        with self.assertRaisesRegex(PEExecutionError, "import"):
            create_pe_cpu(parse_pe(guest()))
