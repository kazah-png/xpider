"""Bounded controller FIFO batches preserve ordering and checked guest writes."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_input import Clock
from tests.test_input_packet_events import packet
from tests.test_tls import build_image
from xpider_emu import codegen
from xpider_emu.input import InputDevice, input_services, parse_script
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu

PACKETS = ("input.dll", "ReadControllerPacketEvents")
BUTTONS = ("input.dll", "ReadControllerButtonEvents")
OUT = 0x2000


def button(tick, pressed, released):
    return struct.pack("<QII", tick, pressed, released)


class InputBatchTests(unittest.TestCase):
    def test_partial_and_empty_reads_leave_unused_capacity_untouched(self):
        memory = Memory()
        memory.map(OUT, 160, "rw", b"!"*160)
        device = InputDevice(script=parse_script(
            "0 0 buttons=a lx=1\n0 0 lx=2\n0 0 buttons=0\n"))
        api = input_services(device, memory)
        self.assertEqual(api[PACKETS](0, OUT, 2), 2)
        self.assertEqual(memory.read(OUT, 160),
                         packet(1, 0, 1, buttons=0x1000, lx=1)
                         + packet(2, 0, 1, buttons=0x1000, lx=2) + b"!"*80)
        self.assertEqual(device.button_event_stats(0), (2, 0))
        self.assertEqual(api[PACKETS](0, OUT+80, 2), 1)
        self.assertEqual(memory.read(OUT+80, 80), packet(3, 0, 1, lx=2)+b"!"*40)
        saved = memory.read(OUT, 160)
        self.assertEqual(api[PACKETS](0, OUT, 4), 0)
        self.assertEqual(memory.read(OUT, 160), saved)
        self.assertEqual(api[BUTTONS](0, OUT, 4), 2)
        self.assertEqual(memory.read(OUT, 32), button(0, 0x1000, 0)+button(0, 0, 0x1000))
        self.assertEqual(memory.read(OUT+32, 128), saved[32:])
        self.assertEqual(device.packet(0), packet(3, 0, 1, lx=2))

    def test_full_requested_span_is_checked_before_timeline_sync(self):
        clock = Clock()
        memory = Memory()
        memory.map(OUT, 80, "rw", b"!"*80)
        memory.map(0x3000, 80, "r")
        device = InputDevice(clock, parse_script("1 0 buttons=a"))
        clock.ticks = 10
        api = input_services(device, memory)
        for key, size in ((PACKETS, 40), (BUTTONS, 16)):
            for capacity in (-1, 0, 257, 2**64, True, 1.0):
                self.assertEqual(api[key](0, OUT, capacity), 0)
            for index in (-1, 4, True, 0.0, 2**32):
                self.assertEqual(api[key](index, OUT, 1), 0)
            for pointer in (0, OUT+81-2*size, 0x3000, 0x4000):
                self.assertEqual(api[key](0, pointer, 2), 0)
        self.assertEqual(device.position, 0)
        self.assertEqual(memory.read(OUT, 80), b"!"*80)
        self.assertEqual(api[PACKETS](0, OUT, 2), 1)
        self.assertEqual(api[BUTTONS](0, OUT+64, 1), 1)
        self.assertEqual(memory.read(OUT+40, 24), b"!"*24)

    def test_consumer_failure_and_empty_batch(self):
        device = InputDevice(script=parse_script("0 0 buttons=a\n0 0 buttons=b"))
        def fail(_records):
            raise RuntimeError("consumer rejected batch")
        for read, events in ((device.read_packet_events, device.packet_events),
                             (device.read_button_events, device.button_events)):
            before = events(0)
            with self.assertRaises(RuntimeError):
                read(0, 2, fail)
            self.assertEqual(events(0), before)
            for capacity in (0, -1, 257, True, 1.0):
                self.assertEqual(read(0, capacity, fail), 0)
            drained = []
            self.assertEqual(read(0, 256, drained.extend), 2)
            self.assertEqual(tuple(drained), before)
            self.assertEqual(read(0, 256, fail), 0)

    def test_maximum_batch_after_overflow_and_independent_slots(self):
        memory = Memory()
        memory.map(OUT, 256*40, "rw")
        clock = Clock()
        device = InputDevice(clock)
        device.connect(1)
        for n in range(300):
            clock.ticks = n
            device.apply(0, {"buttons": 1 if n%2 == 0 else 0, "lx": n})
        api = input_services(device, memory)
        self.assertEqual(device.packet_event_stats(0), (256, 44))
        self.assertEqual(device.button_event_stats(0), (256, 44))
        expected_packets = tuple(packet(n+1, n, 1, buttons=1-n%2, lx=n)
                                 for n in range(44, 300))
        expected_buttons = tuple(button(n, 1-n%2, n%2) for n in range(44, 300))
        self.assertEqual(api[PACKETS](0, OUT, 256), 256)
        self.assertEqual(memory.read(OUT, 256*40), b"".join(expected_packets))
        self.assertEqual(api[BUTTONS](0, OUT, 256), 256)
        self.assertEqual(memory.read(OUT, 256*16), b"".join(expected_buttons))
        self.assertEqual(device.packet_event_stats(0), (0, 44))
        self.assertEqual(device.button_event_stats(0), (0, 44))
        self.assertEqual(device.packet_event_stats(1), (1, 0))

    def test_seeded_batches_match_single_record_consumers(self):
        rng = random.Random(1903)
        clock = Clock()
        device = InputDevice(clock)
        reference = InputDevice(clock)
        memory = Memory()
        memory.map(OUT, 256*40, "rw")
        api = input_services(device, memory)
        for n in range(2048):
            clock.ticks = n//4
            i = rng.randrange(4)
            changes = {"connected": rng.randrange(2), "buttons": rng.randrange(8),
                       "lx": rng.randrange(-32768, 32768)}
            for target in (device, reference):
                self.assertTrue(target.apply(i, changes))
            if n%7 != 0:
                continue
            for key, size, read, encode, stats in (
                (PACKETS, 40, reference.read_packet_event, lambda p:p, "packet_event_stats"),
                (BUTTONS, 16, reference.read_button_event, lambda p:button(*p), "button_event_stats"),
            ):
                cap = rng.randrange(1, 257)
                memory.write(OUT, b"!"*(cap*size))
                expected = []
                for _ in range(cap):
                    if not read(i, expected.append):
                        break
                self.assertEqual(api[key](i, OUT, cap), len(expected))
                self.assertEqual(memory.read(OUT, cap*size),
                                 b"".join(map(encode, expected))+b"!"*((cap-len(expected))*size))
                for j in range(4):
                    self.assertEqual(getattr(device, stats)(j), getattr(reference, stats)(j))


def guest():
    names = (PACKETS[1], BUTTONS[1])
    iat = {name: 0x20c0+i*8 for i, name in enumerate(names)}
    code = bytearray.fromhex("48 83 ec 28")
    def emit(s):
        code.extend(bytes.fromhex(s))
    def rel(s, target):
        emit(s)
        code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))
    def service(name, address, capacity, result):
        emit("31 c9")
        rel("48 8d 15", address)
        emit("41 b8")
        code.extend(struct.pack("<I", capacity))
        rel("ff 15", iat[name])
        rel("89 05", result)
    service(PACKETS[1], 0x3000, 2, 0x3180)
    service(PACKETS[1], 0x3050, 2, 0x3184)
    service(PACKETS[1], 0x30a0, 1, 0x3188)
    service(BUTTONS[1], 0x30d0, 4, 0x318c)
    service(BUTTONS[1], 0x3110, 1, 0x3190)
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


class InputBatchGuestTests(unittest.TestCase):
    def test_guest_reads_two_fifos_in_all_engines(self):
        image = parse_pe(guest())
        script = parse_script("0 0 buttons=a lx=7\n0 0 lx=8\n0 0 buttons=b")
        with self.assertRaisesRegex(PEExecutionError, "import"):
            create_pe_cpu(image)
        expected = (packet(1, 0, 1, buttons=0x1000, lx=7)
                    + packet(2, 0, 1, buttons=0x1000, lx=8)
                    + packet(3, 0, 1, buttons=0x2000, lx=8))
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
                self.assertEqual(cpu.memory.read(base+0x3000, 120), expected)
                self.assertEqual(cpu.memory.read(base+0x3078, 80), bytes(80))
                self.assertEqual(cpu.memory.read(base+0x30d0, 32),
                                 button(0, 0x1000, 0)+button(0, 0x2000, 0x1000))
                self.assertEqual(cpu.memory.read(base+0x30f0, 48), bytes(48))
                self.assertEqual(struct.unpack("<5I", cpu.memory.read(base+0x3180, 20)),
                                 (2, 1, 0, 2, 0))


if __name__ == "__main__":
    unittest.main()
