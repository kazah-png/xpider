"""Every repeated IAT entry must reach the same opted-in device callback."""
import struct
import unittest

from pe_loader import parse_pe
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image, IMAGE_BASE
from xpider_emu.audio import audio_service_placeholders
from xpider_emu.clock import clock_service_placeholders
from xpider_emu.gpu import gpu_service_placeholders
from xpider_emu.host_services import StackArgumentService
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.sync import sync_service_placeholders


def fixture(dll, names, code=None, *, separate=True):
    """Two copies of the imports, within one descriptor or across two."""
    groups = (names, names) if separate else (names + names,)
    data = build_image(code=code, callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 20*(len(groups)+1))
    records = {}
    iats = []
    for group, symbols in enumerate(groups):
        ilt, iat, label = 0x2100+0x40*group, 0x2200+0x40*group, 0x2300+0x20*group
        struct.pack_into("<IIIII", data, 0x440+20*group, ilt, 0, 0, label, iat)
        raw = (dll if not group else dll.upper()).encode()+b"\0"
        data[label-0x1c00:label-0x1c00+len(raw)] = raw
        for i, name in enumerate(symbols):
            if name not in records:
                rva = records[name] = 0x2340+0x30*len(records)
                raw = b"\0\0"+name.encode()+b"\0"
                data[rva-0x1c00:rva-0x1c00+len(raw)] = raw
            for table in (ilt, iat):
                struct.pack_into("<Q", data, table-0x1c00+8*i, records[name])
            iats.append(iat+8*i)
    struct.pack_into("<IIIII", data, 0x440+20*len(groups), 0, 0, 0, 0, 0)
    return parse_pe(data), iats


class RepeatedDeviceImportTests(unittest.TestCase):
    def assert_bound(self, placeholders, option):
        dll = next(iter(placeholders))[0]
        names = tuple(name for _, name in placeholders)
        # Three names at a time leave room for both sets and terminators.
        for start in range(0, len(names), 3):
            batch = names[start:start+3]
            for separate in (False, True):
                with self.subTest(batch=batch, separate=separate):
                    image, iats = fixture(dll, batch, separate=separate)
                    cpu = create_pe_cpu(image, services=placeholders, **{option: True})
                    addresses = [int.from_bytes(cpu.memory.read(IMAGE_BASE+rva, 8), "little")
                                 for rva in iats]
                    self.assertEqual(len(set(addresses)), len(iats))
                    for i, name in enumerate(batch):
                        first, second = (cpu._services[addresses[j]]
                                         for j in (i, i+len(batch)))
                        self.assertIs(first, second)
                        self.assertIsNot(first, placeholders[dll, name])
                        stack_counts = {"WaitForMultipleObjectsEx": 1, "SetWaitableTimer": 2, "SetWaitableTimerEx": 3,
                                        "DuplicateHandle": 3}
                        if name in stack_counts:
                            self.assertIsInstance(first, StackArgumentService)
                            self.assertEqual(first.count, stack_counts[name])

    def test_audio_every_named_import(self):
        self.assert_bound(audio_service_placeholders(), "audio")

    def test_gpu_every_named_import(self):
        self.assert_bound(gpu_service_placeholders(), "gpu")

    def test_clock_every_named_import(self):
        self.assert_bound(clock_service_placeholders(), "win32_clock")

    def test_sync_every_named_import(self):
        self.assert_bound(sync_service_placeholders(), "win32_sync")

    def test_disabled_devices_keep_explicit_trusted_callbacks(self):
        for placeholders in (audio_service_placeholders(), gpu_service_placeholders(),
                             clock_service_placeholders(), sync_service_placeholders()):
            dll, name = next(iter(placeholders))
            image, iats = fixture(dll, (name,))
            with self.assertRaises(PEExecutionError):
                create_pe_cpu(image)
            sentinel = lambda *_args: 123
            cpu = create_pe_cpu(image, services={(dll, name): sentinel})
            for rva in iats:
                address = int.from_bytes(cpu.memory.read(IMAGE_BASE+rva, 8), "little")
                self.assertIs(cpu._services[address], sentinel)

    def test_authored_guest_shared_state_across_all_execution_selections(self):
        for dll, name, option, args, expected in (
                ("audio.dll", "CreateVoice", "audio", "31 c9 31 d2 45 31 c0 45 31 c9", (1, 2)),
                ("gpu.dll", "CreateQueue", "gpu", "", (1, 2)),
                ("kernel32.dll", "CreateEventW", "win32_sync", "31 c9 31 d2 45 31 c0 45 31 c9", (1, 2)),
                ("kernel32.dll", "QueryPerformanceFrequency", "win32_clock", None, (1, 1))):
            code = bytearray.fromhex("48 83 ec 28")
            def rel(op, target):
                code.extend(bytes.fromhex(op))
                code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))
            for i in range(2):
                if args is None:
                    rel("48 8d 0d", 0x3100+8*i)
                else:
                    code.extend(bytes.fromhex(args))
                rel("ff 15", 0x2200+0x40*i)
                rel("89 05", 0x3180+4*i)
            code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
            image, _ = fixture(dll, (name,), bytes(code))
            for backend in backends():
                with self.subTest(name=name, backend=backend):
                    cpu = create_pe_cpu(image, services={(dll, name): lambda *_: 0},
                                        return_from_entry=True, backend=backend, **{option: True})
                    try:
                        cpu.run(1000)
                        self.assertEqual(struct.unpack("<II", cpu.memory.read(IMAGE_BASE+0x3180, 8)),
                                         expected)
                        if args is None:
                            self.assertEqual(struct.unpack("<QQ", cpu.memory.read(IMAGE_BASE+0x3100, 16)),
                                             (1_000_000, 1_000_000))
                    finally:
                        if cpu.native_runner is not None:
                            cpu.native_runner.close()
