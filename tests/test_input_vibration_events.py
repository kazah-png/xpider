"""Global guest motor transition FIFO, independent of host capture."""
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

SINGLE = ("input.dll", "ReadControllerVibrationEvent")
BATCH = ("input.dll", "ReadControllerVibrationEvents")
STATS = ("input.dll", "GetControllerVibrationEventStats")
OUT = 0x2000
U64 = (1 << 64) - 1


def encoded(events):
    return b"".join(struct.pack("<QIHH", *record) for record in events)


class VibrationEventTests(unittest.TestCase):
    def test_disconnect_order_and_host_snapshot_independence(self):
        clock = Clock()
        device = InputDevice(clock, parse_script(
            "0 1 connected=1 buttons=a\n10 1 connected=0\n"
            "10 0 connected=0\n11 0 connected=1\n"))
        self.assertTrue(device.set_vibration(1, 200, 300))
        self.assertTrue(device.set_vibration(0, 4, 5))
        self.assertTrue(device.set_vibration(0, 4, 5))
        clock.ticks = 12
        self.assertTrue(device.set_vibration(0, 6, 7))
        expected = ((0, 1, 200, 300), (0, 0, 4, 5), (10, 1, 0, 0),
                    (10, 0, 0, 0), (12, 0, 6, 7))
        host = device.vibration_events()
        self.assertEqual(host, expected)
        buttons = device.button_events(1)
        packets = device.packet_events(0)
        filtered = device.filtered_packet_events(0)
        memory = Memory()
        memory.map(OUT, 128, "rw", b"!"*128)
        api = input_services(device, memory)
        self.assertEqual(api[STATS](OUT+96), 1)
        self.assertEqual(memory.read(OUT+96, 16), struct.pack("<IIQ", 5, 0, 0))
        self.assertEqual(api[SINGLE](OUT), 1)
        self.assertEqual(api[BATCH](OUT+16, 5), 4)
        self.assertEqual(memory.read(OUT, 96), encoded(expected)+b"!"*16)
        self.assertEqual(api[SINGLE](OUT), 0)
        self.assertEqual(api[STATS](OUT+96), 1)
        self.assertEqual(memory.read(OUT+96, 16), bytes(16))
        self.assertEqual(device.vibration_events(), host)
        self.assertEqual(device.button_events(1), buttons)
        self.assertEqual(device.packet_events(0), packets)
        self.assertEqual(device.filtered_packet_events(0), filtered)
        self.assertEqual(device.vibration(0), (6, 7))
        self.assertIsNone(device.vibration(1))

    def test_full_span_and_fields_before_sync(self):
        clock = Clock()
        device = InputDevice(clock, parse_script("1 0 connected=0"))
        device.set_vibration(0, 8, 9)
        clock.ticks = 2
        memory = Memory()
        memory.map(OUT, 32, "rw", b"!"*32)
        memory.map(OUT+0x100, 32, "r")
        api = input_services(device, memory)
        for bad in (0, -1, 257, 2**64, True, 1.0):
            self.assertEqual(api[BATCH](OUT, bad), 0)
        for address in (0, -1, True, float(OUT), OUT+1, OUT+0x100, OUT+0x200):
            self.assertEqual(api[BATCH](address, 2), 0)
        for address in (0, -1, True, float(OUT), OUT+17, OUT+0x100, OUT+0x200):
            self.assertEqual(api[SINGLE](address), 0)
            self.assertEqual(api[STATS](address), 0)
        self.assertEqual(device.position, 0)
        self.assertEqual(memory.read(OUT, 32), b"!"*32)
        self.assertEqual(api[BATCH](OUT, 2), 2)
        self.assertEqual(memory.read(OUT, 32), encoded(((0, 0, 8, 9), (1, 0, 0, 0))))

    def test_failed_consumer_keeps_unread_records_and_empty_does_not_call(self):
        device = InputDevice()
        device.set_vibration(0, 8, 9)
        def fail(_):
            raise RuntimeError("sink rejected")
        with self.assertRaises(RuntimeError):
            device.read_vibration_events(256, fail)
        with self.assertRaises(RuntimeError):
            device.read_vibration_event(fail)
        self.assertEqual(device.vibration_event_stats(), (1, 0))
        for bad in (0, -1, 257, True, 1.0):
            self.assertEqual(device.read_vibration_events(bad, fail), 0)
        result = []
        self.assertTrue(device.read_vibration_event(result.append))
        self.assertEqual(result, [(0, 0, 8, 9)])
        self.assertFalse(device.read_vibration_event(fail))
        self.assertEqual(device.read_vibration_events(256, fail), 0)

    def test_overflow_loss_wrap_and_maximum_capacity(self):
        clock = Clock()
        device = InputDevice(clock)
        memory = Memory()
        memory.map(OUT, 4096, "rw")
        api = input_services(device, memory)
        for n in range(300):
            clock.ticks = n
            device.set_vibration(0, n+1, 65535-n)
        self.assertEqual(device.vibration_event_stats(), (256, 44))
        self.assertEqual(api[BATCH](OUT, 256), 256)
        self.assertEqual(memory.read(OUT, 4096), encoded(
            (n, 0, n+1, 65535-n) for n in range(44, 300)))
        self.assertEqual(device.vibration_event_stats(), (0, 44))
        self.assertEqual(device.vibration_dropped, 44)
        self.assertEqual(len(device.vibration_events()), 256)
        device._unread_vibration_dropped = U64
        clock.ticks = U64+5
        for n in range(257):
            device.set_vibration(0, n+1, 0)
        self.assertEqual(device.vibration_event_stats(), (256, U64))
        self.assertEqual(api[STATS](OUT), 1)
        self.assertEqual(memory.read(OUT, 16), struct.pack("<IIQ", 256, 0, U64))
        self.assertEqual(api[SINGLE](OUT), 1)
        self.assertEqual(memory.read(OUT, 16), encoded(((4, 0, 2, 0),)))

    def test_seeded_four_slot_global_ledger(self):
        rng = random.Random(813)
        clock = Clock()
        device = InputDevice(clock)
        connected, motors = [True, False, False, False], [(0, 0)]*4
        host, unread = [], []
        host_loss = guest_loss = 0
        memory = Memory()
        memory.map(OUT, 4096, "rw")
        api = input_services(device, memory)

        for n in range(4096):
            clock.ticks = n//4
            i = rng.randrange(4)
            before = motors[i]
            if rng.randrange(5) == 0:
                connected[i] = bool(rng.randrange(2))
                device.connect(i, connected[i])
                if not connected[i]:
                    motors[i] = (0, 0)
            else:
                levels = (rng.randrange(4), rng.randrange(4))
                self.assertEqual(device.set_vibration(i, *levels), connected[i])
                if connected[i]:
                    motors[i] = levels
            if motors[i] != before:
                record = (clock.ticks, i, *motors[i])
                host.append(record)
                unread.append(record)
                if len(host) > 256:
                    host.pop(0)
                    host_loss += 1
                if len(unread) > 256:
                    unread.pop(0)
                    guest_loss += 1
            if n%257 == 0 or n%509 == 0:
                cap = rng.randrange(1, 257)
                memory.write(OUT, b"!"*4096)
                expected, unread = unread[:cap], unread[cap:]
                self.assertEqual(api[BATCH](OUT, cap), len(expected))
                self.assertEqual(memory.read(OUT, 4096),
                                 encoded(expected)+b"!"*(4096-16*len(expected)))
            self.assertEqual(device.vibration_events(), tuple(host))
            self.assertEqual(device.vibration_dropped, host_loss)
            self.assertEqual(device.vibration_event_stats(), (len(unread), guest_loss))


def guest():
    names = (SINGLE[1], BATCH[1], STATS[1], "SetControllerVibration")
    iat = {name: 0x20c0+i*8 for i, name in enumerate(names)}
    code = bytearray.fromhex("48 83 ec 28")
    def emit(s):
        code.extend(bytes.fromhex(s))
    def rel(s, target):
        emit(s)
        code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))
    emit("31 c9 ba 34 12 00 00 41 b8 cd ab 00 00")
    rel("ff 15", iat[names[3]])
    def read(name, address, count, result):
        rel("48 8d 0d", address)
        emit("ba")
        code.extend(struct.pack("<I", count))
        rel("ff 15", iat[name])
        rel("89 05", result)
    read(STATS[1], 0x3040, 0, 0x3180)
    read(SINGLE[1], 0x3000, 0, 0x3184)
    read(BATCH[1], 0x3010, 2, 0x3188)
    read(STATS[1], 0x3050, 0, 0x318c)
    read(SINGLE[1], 0x3060, 0, 0x3190)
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


class VibrationEventGuestTests(unittest.TestCase):
    def test_all_backend_selections_use_checked_opt_in_abi(self):
        image = parse_pe(guest())
        with self.assertRaisesRegex(PEExecutionError, "import"):
            create_pe_cpu(image)
        base = image.image_base
        for backend in ("interpreter", "jit", "native", "block"):
            if backend == "native" and load_library() is None:
                continue
            if backend == "block" and not codegen.available():
                continue
            with self.subTest(backend=backend):
                cpu = create_pe_cpu(image, return_from_entry=True, input_device=True,
                                    backend=backend)
                if cpu.native_runner is not None:
                    self.addCleanup(cpu.native_runner.close)
                cpu.input.connect(1)
                cpu.input.set_vibration(1, 7, 8)
                cpu.run(max_steps=1000)
                host = cpu.input.vibration_events()
                self.assertEqual(tuple(r[1:] for r in host),
                                 ((1, 7, 8), (0, 0x1234, 0xabcd)))
                self.assertLess(host[0][0], host[1][0])
                self.assertEqual(cpu.memory.read(base+0x3000, 32), encoded(host))
                self.assertEqual(cpu.memory.read(base+0x3020, 16), bytes(16))
                self.assertEqual(cpu.memory.read(base+0x3040, 32),
                                 struct.pack("<IIQ", 2, 0, 0)+bytes(16))
                self.assertEqual(struct.unpack("<5I", cpu.memory.read(base+0x3180, 20)),
                                 (1, 1, 1, 1, 0))
                self.assertEqual(cpu.input.vibration_event_stats(), (0, 0))


if __name__ == "__main__":
    unittest.main()
