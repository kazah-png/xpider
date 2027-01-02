"""Non-consuming motor observations and exact-prefix confirmation."""
import random
import struct
import unittest

from tests.test_input import Clock
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.input import InputDevice, input_services, input_service_placeholders, parse_script
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu

PEEK = "PeekControllerVibrationEvents"
ACK = "AcknowledgeControllerVibrationEvents"
READ = "ReadControllerVibrationEvents"
OUT = 0x2000


def encode(records):
    return b"".join(struct.pack("<QIHH", *r) for r in records)


class VibrationConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.device = InputDevice(self.clock)
        self.memory = Memory()
        self.memory.map(OUT, 4096, "rw", b"!"*4096)
        self.api = input_services(self.device, self.memory)

    def call(self, name, pointer, count):
        return self.api["input.dll", name](pointer, count)

    def test_exact_prefix_all_field_corruptions_and_capture(self):
        self.device.connect(1)
        self.device.set_vibration(1, 200, 300)
        self.clock.ticks = 1
        self.device.set_vibration(0, 7, 8)
        self.clock.ticks = 2
        self.device.set_vibration(1, 100, 0)
        expected = encode(((0, 1, 200, 300), (1, 0, 7, 8)))
        capture = self.device.vibration_events()
        for i in range(len(expected)):
            self.assertEqual(self.call(PEEK, OUT, 2), 2)
            self.assertEqual(self.memory.read(OUT, 48), expected+b"!"*16)
            bad = bytearray(expected)
            bad[i] ^= 1
            self.memory.write(OUT, bad)
            self.assertEqual(self.call(ACK, OUT, 2), 0)
            self.assertEqual(self.memory.read(OUT, 32), bad)
            self.assertEqual(self.device.vibration_event_stats(), (3, 0))
        self.assertEqual(self.call(PEEK, OUT, 2), 2)
        self.assertEqual(self.call(ACK, OUT, 2), 1)
        self.assertEqual(self.call(ACK, OUT, 2), 0)
        self.assertEqual(self.call(READ, OUT, 2), 1)
        self.assertEqual(self.memory.read(OUT, 16), encode(((2, 1, 100, 0),)))
        self.assertEqual(self.call(PEEK, OUT, 256), 0)
        self.assertEqual(self.device.vibration_events(), capture)
        self.assertEqual(self.device.vibration(0), (7, 8))
        self.assertEqual(self.device.vibration(1), (100, 0))

    def test_due_transitions_new_tail_and_overflow_stale(self):
        self.device.set_vibration_sequence(0, ((5, 1, 2), (5, 3, 4)))
        self.assertEqual(self.call(PEEK, OUT, 1), 1)
        self.clock.ticks = 10
        self.assertEqual(self.call(ACK, OUT, 1), 1)
        self.assertEqual(self.call(PEEK, OUT, 2), 2)
        self.assertEqual(self.memory.read(OUT, 32), encode(((5, 0, 3, 4), (10, 0, 0, 0))))
        saved = self.memory.read(OUT, 32)
        for n in range(1, 257):
            self.clock.ticks = 10+n
            self.device.set_vibration(0, n, 0)
        self.assertEqual(self.device.vibration_event_stats(), (256, 2))
        self.assertEqual(self.call(ACK, OUT, 2), 0)
        self.assertEqual(self.memory.read(OUT, 32), saved)
        self.assertEqual(self.call(PEEK, OUT, 256), 256)
        self.assertEqual(self.call(ACK, OUT, 256), 1)
        self.assertEqual(self.device.vibration_event_stats(), (0, 2))
        self.assertEqual(len(self.device.vibration_events()), 256)

    def test_full_spans_before_sync_and_readonly_confirmation(self):
        self.device = InputDevice(self.clock, parse_script("1 0 connected=0"))
        self.device.set_vibration(0, 8, 9)
        self.api = input_services(self.device, self.memory)
        self.clock.ticks = 2
        self.memory.map(0x6000, 32, "r", encode(((0, 0, 8, 9), (1, 0, 0, 0))))
        self.memory.map(0x7000, 32, "w")
        self.memory.map(0x8000, 16, "rw")
        self.memory.map(0x8010, 16, "rw")
        for name in (PEEK, ACK):
            for count in (0, -1, 257, 2**64, True, 1.0):
                self.assertEqual(self.call(name, OUT, count), 0)
            for ptr in (0, -1, True, 1.0, 2**64-15, 0x8000, 0x9fff):
                self.assertEqual(self.call(name, ptr, 2), 0)
        self.assertEqual(self.call(PEEK, 0x6000, 2), 0)
        self.assertEqual(self.call(ACK, 0x7000, 2), 0)
        self.assertEqual(self.device.position, 0)
        self.assertEqual(self.memory.read(OUT, 4096), b"!"*4096)
        self.assertEqual(self.call(PEEK, 0x7000, 2), 2)
        self.assertEqual(self.call(ACK, 0x6000, 2), 1)
        self.assertEqual(self.device.vibration_event_stats(), (0, 0))
        self.assertEqual(self.memory.read(0x6000, 32), encode(((0, 0, 8, 9), (1, 0, 0, 0))))

    def test_seeded_four_slot_global_ledger(self):
        rng = random.Random(199170)
        for i in range(1, 4):
            self.device.connect(i)
        queue, capture, loss = [], [], 0
        for n in range(1, 2049):
            slot = rng.randrange(4)
            self.clock.ticks = n//3
            # Unique nonzero level on every request.
            self.assertTrue(self.device.set_vibration(slot, n, n//2))
            record = (n//3, slot, n, n//2)
            queue.append(record)
            capture.append(record)
            if len(queue) > 256:
                queue.pop(0)
                loss += 1
            if rng.randrange(9) == 0:
                cap = rng.randrange(1, 8)
                expected = queue[:cap]
                self.assertEqual(self.call(PEEK, OUT, cap), len(expected))
                self.assertEqual(self.memory.read(OUT, len(expected)*16), encode(expected))
                if rng.randrange(2):
                    self.assertEqual(self.call(ACK, OUT, len(expected)), 1)
                    del queue[:len(expected)]
            self.assertEqual(self.device.vibration_event_stats(), (len(queue), loss))
        self.assertEqual(self.call(READ, OUT, 256), len(queue))
        self.assertEqual(self.memory.read(OUT, len(queue)*16), encode(queue))
        self.assertEqual(self.device.vibration_events(), tuple(capture[-256:]))
        self.assertEqual(self.device.vibration_dropped, len(capture)-256)

    def test_repeated_named_imports_four_engines(self):
        names = PEEK, ACK
        self.assertTrue(all(("input.dll", name) in input_service_placeholders() for name in names))
        code = bytearray.fromhex("48 83 ec 28")
        def rel(op, target):
            code.extend(bytes.fromhex(op))
            code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))
        for group in range(2):
            for i in range(2):
                rel("48 8d 0d", 0x3100+group*16)
                code.extend(bytes.fromhex("ba 01 00 00 00"))
                rel("ff 15", 0x2200+group*0x40+i*8)
                rel("89 05", 0x3180+group*8+i*4)
        code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
        image, _ = fixture("input.dll", names, bytes(code))
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image)
        for backend in backends():
            cpu = create_pe_cpu(image, return_from_entry=True, input_device=True, backend=backend)
            try:
                cpu.input.connect(1)
                cpu.input.set_vibration(0, 12, 34)
                cpu.input.set_vibration(1, 56, 78)
                expected = encode(cpu.input.vibration_events())
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3180, 16), struct.pack("<4I",1,1,1,1))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100, 32), expected)
                self.assertEqual(cpu.input.vibration_event_stats(), (0, 0))
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
