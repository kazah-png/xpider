"""Non-consuming observations and exact-prefix confirmations of virtual input."""
import random
import struct
import unittest

from tests.test_input import Clock
from tests.test_input_packet_events import packet
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.input import InputDevice, input_services, input_service_placeholders, parse_script
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu

OUT = 0x2000
KINDS = tuple((view + kind, 40 if kind == "Packet" else 16)
              for view in ("", "Filtered") for kind in ("Packet", "Button"))


def encode_button(tick, pressed, released):
    return struct.pack("<QII", tick, pressed, released)


class InputConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.device = InputDevice(self.clock)
        self.memory = Memory()
        self.memory.map(OUT, 256*40, "rw", b"!"*(256*40))
        self.api = input_services(self.device, self.memory)

    def call(self, verb, kind, slot, pointer, count):
        return self.api["input.dll", verb+"Controller"+kind+"Events"](slot, pointer, count)

    def apply(self, n, slot=0):
        self.clock.ticks = n
        self.device.apply(slot, {"buttons": 0x1000 if n % 2 else 0, "lx": n})

    def test_exact_bytes_each_queue_and_every_corrupted_byte(self):
        for n in range(1, 4):
            self.apply(n)
        for kind, size in KINDS:
            expected = (b"".join(packet(n, n, 1, buttons=0x1000 if n%2 else 0, lx=n)
                                 for n in (1, 2)) if size == 40 else
                        encode_button(1, 0x1000, 0)+encode_button(2, 0, 0x1000))
            self.memory.write(OUT, b"!"*160)
            self.assertEqual(self.call("Peek", kind, 0, OUT, 2), 2)
            self.assertEqual(self.memory.read(OUT, 160), expected+b"!"*(160-2*size))
            for i in range(len(expected)):
                bad = bytearray(expected)
                bad[i] ^= 1
                self.memory.write(OUT, bad)
                self.assertEqual(self.call("Acknowledge", kind, 0, OUT, 2), 0)
                self.assertEqual(self.memory.read(OUT, len(bad)), bad)
                self.assertEqual(self.call("Peek", kind, 0, OUT, 2), 2)
                self.assertEqual(self.memory.read(OUT, len(expected)), expected)
            self.assertEqual(self.call("Acknowledge", kind, 0, OUT, 2), 1)
            self.assertEqual(self.call("Acknowledge", kind, 0, OUT, 2), 0)
            self.assertEqual(self.call("Peek", kind, 0, OUT, 4), 1)
            self.assertEqual(self.call("Acknowledge", kind, 0, OUT, 1), 1)
            saved = self.memory.read(OUT, 160)
            self.assertEqual(self.call("Peek", kind, 0, OUT, 4), 0)
            self.assertEqual(self.memory.read(OUT, 160), saved)

    def test_new_tail_is_allowed_but_lost_prefix_is_not(self):
        self.apply(1)
        for kind, size in KINDS:
            self.assertEqual(self.call("Peek", kind, 0, OUT, 1), 1)
            self.apply(2)
            self.assertEqual(self.call("Acknowledge", kind, 0, OUT, 1), 1)
        for n in range(3, 10):
            self.apply(n)
        for kind, size in KINDS:
            self.assertEqual(self.call("Peek", kind, 0, OUT, 2), 2)
            first = self.memory.read(OUT, size*2)
            for n in range(self.clock.ticks+1, self.clock.ticks+260):
                self.apply(n)
            self.assertEqual(self.call("Acknowledge", kind, 0, OUT, 2), 0)
            self.assertEqual(self.memory.read(OUT, size*2), first)
            self.assertEqual(self.call("Peek", kind, 0, OUT, 256), 256)
            self.assertEqual(self.call("Acknowledge", kind, 0, OUT, 256), 1)

    def test_full_spans_before_sync_and_read_only_confirmation(self):
        self.device = InputDevice(self.clock, parse_script("1 0 buttons=a lx=1"))
        self.api = input_services(self.device, self.memory)
        self.clock.ticks = 10
        self.memory.map(0x6000, 80, "r")
        self.memory.map(0x7000, 80, "w")
        self.memory.map(0x8000, 40, "rw")
        self.memory.map(0x8028, 40, "rw")
        for kind, size in KINDS:
            for verb in ("Peek", "Acknowledge"):
                for slot in (-1, 4, True, 0.0, 2**32):
                    self.assertEqual(self.call(verb, kind, slot, OUT, 1), 0)
                for count in (0, -1, 257, True, 1.0, 2**64):
                    self.assertEqual(self.call(verb, kind, 0, OUT, count), 0)
                for ptr in (0, True, -1, 1.0, 2**64-size+1, 0x8028-size//2):
                    self.assertEqual(self.call(verb, kind, 0, ptr, 2), 0)
            self.assertEqual(self.call("Peek", kind, 0, 0x6000, 1), 0)
            self.assertEqual(self.call("Acknowledge", kind, 0, 0x7000, 1), 0)
        self.assertEqual(self.device.position, 0)
        self.assertEqual(self.memory.read(OUT, 256*40), b"!"*(256*40))
        for n, (kind, size) in enumerate(KINDS):
            self.assertEqual(self.call("Peek", kind, 0, 0x7000, 2), 1)
            self.assertEqual(self.call("Peek", kind, 0, OUT, 1), 1)
            data = self.memory.read(OUT, size)
            pointer = 0x9000+n*0x1000
            self.memory.map(pointer, size, "r", data)
            self.assertEqual(self.call("Acknowledge", kind, 0, pointer, 1), 1)
            self.assertEqual(self.memory.read(pointer, size), data)

    def test_filtered_divergence_disconnect_and_rejected_sink(self):
        self.device = InputDevice(self.clock, parse_script(
            "1 0 buttons=a\n2 0 connected=0\n3 0 buttons=b\n4 0 connected=1"))
        self.api = input_services(self.device, self.memory)
        # Suppress all projected buttons. Only raw edges are visible;
        # the filtered packet FIFO still records the connection changes.
        self.assertTrue(self.device.set_button_map(0, (0,)*14))
        self.clock.ticks = 1
        self.assertEqual(self.call("Peek", "Button", 0, OUT, 2), 1)
        self.assertEqual(self.memory.read(OUT, 16), encode_button(1,0x1000,0))
        self.assertEqual(self.call("Peek", "FilteredButton", 0, OUT+64, 2), 0)
        self.assertEqual(self.call("Acknowledge", "FilteredButton", 0, OUT, 1), 0)
        self.clock.ticks = 2
        self.assertEqual(self.call("Acknowledge", "Button", 0, OUT, 1), 1)
        self.assertEqual(self.call("Peek", "Button", 0, OUT, 2), 1)
        self.assertEqual(self.memory.read(OUT, 16), encode_button(2,0,0x1000))
        self.assertEqual(self.call("Peek", "FilteredPacket", 0, OUT+64, 2), 1)
        self.assertEqual(self.memory.read(OUT+64, 40), packet(1,2,0))
        def reject(_):
            raise RuntimeError("sink rejected")
        before = self.device.filtered_packet_events(0)
        with self.assertRaises(RuntimeError):
            self.device.read_filtered_packet_events(0, 2, reject, consume=False)
        self.assertEqual(self.device.filtered_packet_events(0), before)
        self.clock.ticks = 4
        self.assertEqual(self.call("Acknowledge", "FilteredPacket", 0, OUT+64, 1), 1)
        self.assertEqual(self.call("Peek", "FilteredPacket", 0, OUT+64, 2), 1)
        self.assertEqual(self.memory.read(OUT+64, 40), packet(2,4,1))
        self.assertEqual(self.call("Acknowledge", "Button", 0, OUT, 1), 1)
        self.assertEqual(self.call("Peek", "Button", 0, OUT, 2), 1)
        self.assertEqual(self.memory.read(OUT, 16), encode_button(4,0x2000,0))
        self.assertEqual(self.device.filtered_button_event_stats(0), (0,0))
        self.assertEqual(self.device.packet_event_stats(0), (3,0))

    def test_seeded_four_slot_queue_ledger(self):
        rng = random.Random(273601)
        for slot in range(1, 4):
            self.device.connect(slot)
        # Clear initial connection packets to start the independent ledger.
        for kind, size in KINDS:
            for slot in range(4):
                self.call("Read", kind, slot, OUT, 256)
        revisions = [0, 1, 1, 1]
        previous = [0]*4
        queues = {k: [[] for _ in range(4)] for k, _ in KINDS}
        for n in range(1, 2049):
            slot = rng.randrange(4)
            self.clock.ticks = n
            new = 0x1000 if not previous[slot] else 0
            self.device.apply(slot, {"buttons": new, "lx": n})
            revisions[slot] += 1
            for kind, size in KINDS:
                q = queues[kind][slot]
                q.append(packet(revisions[slot], n, 1, buttons=new, lx=n) if size == 40
                         else encode_button(n, new & ~previous[slot], previous[slot] & ~new))
                if len(q) > 256:
                    q.pop(0)
                if rng.randrange(7) == 0:
                    cap = rng.randrange(1, 9)
                    expected = q[:cap]
                    self.assertEqual(self.call("Peek", kind, slot, OUT, cap), len(expected))
                    self.assertEqual(self.memory.read(OUT, len(expected)*size), b"".join(expected))
                    if rng.randrange(2):
                        self.assertEqual(self.call("Acknowledge", kind, slot, OUT, len(expected)), 1)
                        del q[:len(expected)]
            previous[slot] = new
        for kind, size in KINDS:
            for slot in range(4):
                expected = queues[kind][slot]
                self.assertEqual(self.call("Read", kind, slot, OUT, 256), len(expected))
                self.assertEqual(self.memory.read(OUT, len(expected)*size), b"".join(expected))

    def test_repeated_named_imports_all_four_engines(self):
        for kind, size in KINDS:
            names = tuple(verb+"Controller"+kind+"Events" for verb in ("Peek", "Acknowledge"))
            self.assertTrue(all(("input.dll", name) in input_service_placeholders() for name in names))
            code = bytearray.fromhex("48 83 ec 28")
            def rel(op, target):
                code.extend(bytes.fromhex(op))
                code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))
            for group in range(2):
                for i in range(2):
                    code.extend(bytes.fromhex("31 c9"))
                    rel("48 8d 15", 0x3100+group*64)
                    code.extend(bytes.fromhex("41 b8 01 00 00 00"))
                    rel("ff 15", 0x2200+group*0x40+i*8)
                    rel("89 05", 0x3180+group*8+i*4)
            code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
            image, _ = fixture("input.dll", names, bytes(code))
            with self.assertRaises(PEExecutionError):
                create_pe_cpu(image)
            for backend in backends():
                cpu = create_pe_cpu(image, return_from_entry=True, input_device=True,
                                    input_script=parse_script("0 0 buttons=a\n0 0 buttons=0"),
                                    backend=backend)
                try:
                    cpu.run(1000)
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3180,16), struct.pack("<4I",1,1,1,1))
                    expected = ((packet(1,0,1,buttons=0x1000), packet(2,0,1)) if size == 40 else
                                (encode_button(0,0x1000,0),encode_button(0,0,0x1000)))
                    for group in range(2):
                        self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100+group*64,size), expected[group])
                finally:
                    if cpu.native_runner is not None:
                        cpu.native_runner.close()
