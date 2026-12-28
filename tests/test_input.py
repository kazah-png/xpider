import struct
import tempfile
import unittest
from pathlib import Path

from pe_loader import parse_pe
from tests.test_cli import run_cli
from tests.test_pe_loader import make_pe
from tests.test_tls import build_image
from xpider_emu.input import (BUTTON_BITS, INPUT_SYMBOLS, XINPUT_MODULES, XINPUT_SYMBOLS, STATE_BYTES, VIBRATION_BYTES,
                              ControllerState, InputDevice,
                              input_service_placeholders, input_services,
                              parse_buttons, parse_script)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu


BUFFER = 0x2000


class Clock:
    def __init__(self):
        self.ticks = 0

    def __call__(self):
        return self.ticks


class ButtonParsingTests(unittest.TestCase):
    def test_names_hex_and_combinations(self):
        self.assertEqual(parse_buttons("a"), BUTTON_BITS["a"])
        self.assertEqual(parse_buttons("A+B"), BUTTON_BITS["a"] | BUTTON_BITS["b"])
        self.assertEqual(parse_buttons("0x1000"), BUTTON_BITS["a"])
        self.assertEqual(parse_buttons("0"), 0)
        self.assertEqual(parse_buttons("  start  "), BUTTON_BITS["start"])

    def test_bad_button_lists_are_rejected(self):
        for text in ("", "+", "a+", "menu", "0x100000000"):
            with self.subTest(text=text):
                self.assertRaises(ValueError, parse_buttons, text)


class ScriptParsingTests(unittest.TestCase):
    def test_comments_blank_lines_and_sorting(self):
        events = parse_script(
            "# initial state\n"
            "\n"
            "500 0 buttons=a\n"
            "0 0 buttons=0 lt=10  # press nothing yet\n"
            "1000 1 lx=-32768 ly=32767\n")
        self.assertEqual([event[0] for event in events], [0, 500, 1000])
        self.assertEqual(events[0][2], {"buttons": 0, "lt": 10})
        self.assertEqual(events[1][2], {"buttons": BUTTON_BITS["a"]})
        self.assertEqual(events[2][1], 1)
        self.assertEqual(events[2][2], {"lx": -32768, "ly": 32767})

    def test_bad_scripts_are_rejected(self):
        cases = {
            "missing fields": "0\n",
            "bad tick": "x 0 buttons=a\n",
            "negative tick": "-5 0 buttons=a\n",
            "controller": "0 9 buttons=a\n",
            "no equals": "0 0 buttons\n",
            "unknown key": "0 0 menu=1\n",
            "trigger range": "0 0 lt=256\n",
            "axis range": "0 0 lx=32768\n",
            "axis value": "0 0 rx=left\n",
            "bad connection number": "0 0 connected=2\n",
            "bad connection word": "0 0 connected=true\n",
        }
        for name, script in cases.items():
            with self.subTest(name):
                self.assertRaises(ValueError, parse_script, script)


class InputDeviceTests(unittest.TestCase):
    def test_default_state_and_connections(self):
        device = InputDevice()
        self.assertEqual(device.count(), 1)
        self.assertEqual(device.state(0), ControllerState())
        self.assertIsNone(device.state(1))
        self.assertIsNone(device.packed(1))
        self.assertTrue(device.connect(1))
        self.assertEqual(device.count(), 2)
        self.assertTrue(device.connect(0, False))
        self.assertEqual(device.count(), 1)
        self.assertIsNone(device.state(0))
        self.assertFalse(device.connect(9))
        self.assertFalse(device.apply(9, {"buttons": 1}))

    def test_script_changes_apply_with_guest_time(self):
        clock = Clock()
        events = parse_script("0 0 buttons=a\n"
                              "100 0 buttons=b lt=200 lx=-5\n"
                              "200 0 buttons=0\n")
        device = InputDevice(clock, events)
        self.assertEqual(device.state(0).buttons, BUTTON_BITS["a"])
        clock.ticks = 99
        self.assertEqual(device.sync(), 0)
        self.assertEqual(device.state(0).buttons, BUTTON_BITS["a"])
        clock.ticks = 100
        state = device.state(0)
        self.assertEqual(state.buttons, BUTTON_BITS["b"])
        self.assertEqual((state.left_trigger, state.left_x), (200, -5))
        clock.ticks = 250
        self.assertEqual(device.state(0).buttons, 0)
        self.assertEqual(device.sync(), 0)

    def test_scripted_reconnect_restores_latest_latched_state(self):
        clock = Clock()
        device = InputDevice(clock, parse_script(
            "10 1 connected=1 buttons=a\n"
            "20 1 connected=0\n"
            "30 1 buttons=b\n"
            "40 1 connected=1\n"
            "40 1 lt=17\n"))
        for tick, count, buttons in ((9, 1, None), (10, 2, BUTTON_BITS["a"]),
                                     (20, 1, None), (39, 1, None),
                                     (40, 2, BUTTON_BITS["b"])):
            with self.subTest(tick=tick):
                clock.ticks = tick
                self.assertEqual(device.count(), count)
                state = device.state(1)
                self.assertEqual(None if state is None else state.buttons,
                                 buttons)
        self.assertEqual(device.state(1).left_trigger, 17)
        self.assertEqual(device.state(0), ControllerState())

    def test_vibration_state_and_timestamped_disconnects(self):
        clock = Clock()
        device = InputDevice(clock, parse_script(
            "0 1 connected=1 buttons=a\n"
            "10 0 connected=0\n"
            "11 0 connected=1 buttons=b\n"
            "20 1 connected=0\n"
            "20 1 connected=1\n"))
        self.assertEqual(device.vibration(0), (0, 0))
        self.assertEqual(device.vibration(1), (0, 0))
        clock.ticks = 4
        self.assertTrue(device.set_vibration(0, 65535, 7))
        self.assertTrue(device.set_vibration(1, 21, 65535))
        self.assertTrue(device.set_vibration(0, 65535, 7))  # no new transition
        self.assertEqual(device.vibration(1), (21, 65535))
        self.assertFalse(device.set_vibration(2, 1, 2))
        clock.ticks = 15
        self.assertEqual(device.vibration(0), (0, 0))
        self.assertEqual(device.state(0).buttons, BUTTON_BITS["b"])
        self.assertEqual(device.vibration(1), (21, 65535))
        # Late synchronization records actual scheduled disconnect ticks.
        clock.ticks = 50
        self.assertEqual(device.vibration(1), (0, 0))
        self.assertEqual(device.vibration_events(),
                         ((4, 0, 65535, 7), (4, 1, 21, 65535),
                          (10, 0, 0, 0), (20, 1, 0, 0)))
        self.assertTrue(device.set_vibration(0, 3, 4))
        self.assertTrue(device.connect(0, False))
        self.assertIsNone(device.vibration(0))
        self.assertEqual(device.vibration_events()[-2:], ((50, 0, 3, 4), (50, 0, 0, 0)))

    def test_vibration_capture_is_bounded_and_reports_dropped_transitions(self):
        clock = Clock()
        device = InputDevice(clock)
        for k in range(300):
            clock.ticks = k
            self.assertTrue(device.set_vibration(0, k + 1, 65535 - k))
        captured = device.vibration_events()
        self.assertEqual(len(captured), 256)
        self.assertEqual(device.vibration_dropped, 44)
        self.assertEqual(captured[0], (44, 0, 45, 65491))
        self.assertEqual(captured[-1], (299, 0, 300, 65236))
        self.assertEqual(device.vibration(0), (300, 65236))
        for args in ((0, -1, 0), (0, 0, 65536), (4, 1, 2), (-1, 1, 2),
                     (True, 1, 2), (0, True, 2), (0, 1, 1.5)):
            self.assertFalse(device.set_vibration(*args))
        self.assertEqual(device.vibration_events(), captured)
        self.assertEqual(device.vibration_dropped, 44)

    def test_vibration_services_validate_memory_and_inputs(self):
        clock = Clock()
        memory = Memory()
        memory.map(BUFFER, 8, "rw", b"!" * 8)
        memory.map(0x3000, 4, "r")
        device = InputDevice(clock)
        services = input_services(device, memory)
        set_output = services[("input.dll", "SetControllerVibration")]
        get_output = services[("input.dll", "GetControllerVibration")]
        self.assertEqual(set_output(0, 0x1234, 0xABCD), 1)
        for pointer in (0, 0x3000, BUFFER + 5, 0x4000):
            self.assertEqual(get_output(0, pointer), 0)
        self.assertEqual(get_output(1, BUFFER), 0)
        self.assertEqual(set_output(1, 1, 2), 0)
        self.assertEqual(set_output(0, 0x10000, 0), 0)
        self.assertEqual(memory.read(BUFFER, 8), b"!" * 8)
        self.assertEqual(get_output(0, BUFFER), 1)
        self.assertEqual(memory.read(BUFFER, VIBRATION_BYTES), b"\x34\x12\xcd\xab")
        self.assertEqual(memory.read(BUFFER + VIBRATION_BYTES, 4), b"!!!!")
        self.assertEqual(set_output(0, 0, 0), 1)
        self.assertEqual(get_output(0, BUFFER), 1)
        self.assertEqual(memory.read(BUFFER, 8), bytes(4) + b"!!!!")

    def test_packed_layout_matches_the_guest_documentation(self):
        state = ControllerState(buttons=0x1000, left_trigger=0x40,
                                right_trigger=0xFF, left_x=-1, left_y=1,
                                right_x=-32768, right_y=32767)
        data = state.packed()
        self.assertEqual(len(data), STATE_BYTES)
        self.assertEqual(struct.unpack("<IBBhhhhH", data),
                         (0x1000, 0x40, 0xFF, -1, 1, -32768, 32767, 0))

    def test_services_read_and_write_guest_memory(self):
        memory = Memory()
        memory.map(BUFFER, 0x1000, "rw")
        device = InputDevice(Clock(), parse_script("0 0 buttons=x+start rt=17\n"))
        services = input_services(device, memory)
        self.assertEqual(services[("input.dll", "GetControllerCount")](), 1)
        expected = BUTTON_BITS["x"] | BUTTON_BITS["start"]
        self.assertEqual(services[("input.dll", "GetControllerButtons")](0), expected)
        self.assertEqual(services[("input.dll", "GetControllerButtons")](1), 0)
        self.assertEqual(services[("input.dll", "GetControllerState")](0, BUFFER), 1)
        self.assertEqual(struct.unpack("<IBBhhhhH", memory.read(BUFFER, STATE_BYTES)),
                         (expected, 0, 17, 0, 0, 0, 0, 0))
        self.assertEqual(services[("input.dll", "GetControllerState")](0, 0), 1)
        self.assertEqual(services[("input.dll", "GetControllerState")](1, BUFFER), 0)
        self.assertEqual(services[("input.dll", "GetControllerState")](0, 0x9000), 0)

    def test_placeholders_cover_every_symbol(self):
        placeholders = input_service_placeholders()
        self.assertEqual(set(placeholders), {("input.dll", name) for name in INPUT_SYMBOLS}
                         | {(module, name) for module in XINPUT_MODULES for name in XINPUT_SYMBOLS}
                         | {(module, name) for module in ("xinput1_4.dll", "xinput1_3.dll")
                            for name in ("XInputEnable", "XInputGetKeystroke", "XInputGetBatteryInformation")}
                         | {("xinput1_4.dll", "XInputGetAudioDeviceIds"),
                            ("xinput1_3.dll", "XInputGetDSoundAudioDeviceGuids"),
                            ("xinput9_1_0.dll", "XInputGetDSoundAudioDeviceGuids")})
        for (dll, name), callback in placeholders.items():
            self.assertEqual(callback(), 0 if dll == "input.dll" or name == "XInputEnable" else 1167)


class InputGuestTests(unittest.TestCase):
    def test_guest_reads_the_scripted_buttons(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.exe"
            path.write_bytes(make_input_pe())
            script = Path(directory) / "timeline.txt"
            script.write_text("0 0 buttons=a\n", encoding="utf-8")
            result = run_cli("run-pe", str(path), "--input",
                             "--input-script", str(script))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"RAX: {BUTTON_BITS['a']}", result.stdout)

    def test_guest_writes_and_reads_synthetic_vibration(self):
        data = make_vibration_pe()
        cpu = create_pe_cpu(parse_pe(data), return_from_entry=True, input_device=True)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], 0xABCD1234)
        self.assertEqual(cpu.input.vibration(0), (0x1234, 0xABCD))
        ((tick, index, left, right),) = cpu.input.vibration_events()
        self.assertGreater(tick, 0)
        self.assertLess(tick, cpu.tsc)
        self.assertEqual((index, left, right), (0, 0x1234, 0xABCD))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vibration.exe"
            path.write_bytes(data)
            checked = run_cli("check-pe", str(path), "--input")
            enabled = run_cli("run-pe", str(path), "--input")
            disabled = run_cli("run-pe", str(path))
        self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
        self.assertEqual(enabled.returncode, 0, enabled.stdout + enabled.stderr)
        self.assertIn(f"RAX: {0xABCD1234}", enabled.stdout)
        self.assertNotEqual(disabled.returncode, 0)

    def test_guest_observes_scripted_connection_and_disconnection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.exe"
            path.write_bytes(make_input_pe(controller=1))
            script = Path(directory) / "timeline.txt"
            for rows, value in (("0 1 connected=1 buttons=b\n", BUTTON_BITS["b"]),
                                ("0 1 connected=1 buttons=b\n0 1 connected=0\n", 0)):
                with self.subTest(rows=rows):
                    script.write_text(rows, encoding="utf-8")
                    result = run_cli("run-pe", str(path), "--input",
                                     "--input-script", str(script))
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn(f"RAX: {value}", result.stdout.splitlines())

    def test_invalid_scripts_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.exe"
            path.write_bytes(make_input_pe())
            script = Path(directory) / "timeline.txt"
            script.write_text("0 0 menu=1\n", encoding="utf-8")
            result = run_cli("run-pe", str(path), "--input",
                             "--input-script", str(script))
        self.assertEqual(result.returncode, 1)
        self.assertIn("unknown key", result.stderr)

    def test_input_imports_stay_opt_in(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.exe"
            path.write_bytes(make_input_pe())
            result = run_cli("run-pe", str(path))
        self.assertNotEqual(result.returncode, 0)


def make_input_pe(controller=0):
    """Build a fixture importing input.dll!GetControllerButtons."""
    data = make_pe()
    IMAGE_BASE = 0x140000000
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x1100, 40)
    struct.pack_into("<IIIII", data, 0x300, 0x1140, 0, 0, 0x1170, 0x1150)
    struct.pack_into("<QQ", data, 0x340, 0x1180, 0)
    struct.pack_into("<QQ", data, 0x350, 0x1180, 0)
    data[0x370:0x37A] = b"input.dll\0"
    struct.pack_into("<H", data, 0x380, 0)
    data[0x382:0x382 + 21] = b"GetControllerButtons\0"

    code = bytearray(b"\x48\x83\xec\x28")              # sub rsp, 0x28
    code.extend(b"\xb9" + struct.pack("<I", controller))  # mov ecx, index
    start = IMAGE_BASE + 0x1000 + len(code)
    code.extend(b"\xff\x15\x00\x00\x00\x00")             # call [rip+disp32]
    struct.pack_into("<i", code, len(code) - 4,
                     IMAGE_BASE + 0x1150 - (start + 6))
    code.extend(b"\x48\x83\xc4\x28")                   # add rsp, 0x28
    code.extend(b"\xf4")                               # hlt
    data[0x200:0x200 + len(code)] = code
    return data


def make_vibration_pe():
    """A synthetic PE sets two motor values, reads them back and returns the DWORD."""
    names = ("SetControllerVibration", "GetControllerVibration")
    iat = (0x20B0, 0x20B8)
    base = 0x140000000
    code = bytearray.fromhex("48 83 ec 28 31 c9 ba 34 12 00 00 41 b8 cd ab 00 00")

    def call(slot):
        code.extend(bytes.fromhex("ff 15"))
        code.extend(struct.pack("<i", iat[slot] - (0x1000 + len(code) + 4)))

    call(0)
    code.extend(bytes.fromhex("31 c9 48 ba"))
    code.extend(struct.pack("<Q", base + 0x3000))
    call(1)
    code.extend(bytes.fromhex("48 ba"))
    code.extend(struct.pack("<Q", base + 0x3000))
    code.extend(bytes.fromhex("8b 02 48 83 c4 28 f4"))
    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x20E0, iat[0])
    data[0x4E0:0x4EA] = b"input.dll\0"
    for index, name in enumerate(names):
        rva = 0x2100 + index * 0x40
        struct.pack_into("<Q", data, 0x480 + index * 8, rva)
        struct.pack_into("<Q", data, 0x4B0 + index * 8, rva)
        offset = 0x400 + rva - 0x2000
        data[offset:offset + 2 + len(name) + 1] = bytes(2) + name.encode("ascii") + bytes(1)
    return data


if __name__ == "__main__":
    unittest.main()
