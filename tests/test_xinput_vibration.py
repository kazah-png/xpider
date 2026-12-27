"""Named XInput motor writes share the virtual capture, never hardware."""
import random
import struct
import tempfile
import unittest
from pathlib import Path

from pe_loader import parse_pe
from tests.test_cli import run_cli
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_sse41_extrema import backends
from xpider_emu.input import InputDevice, input_services, parse_script, MAX_VIBRATION_EVENTS
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

DLLS = ("xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll")
SET = "XInputSetState"
OUT = 0x20000
HIGH = 0xfacebeef00000000


class XInputVibrationTests(unittest.TestCase):
    def setUp(self):
        self.tick = 0
        self.device = InputDevice(now=lambda: self.tick)
        self.mem = Memory()
        self.mem.map(OUT, 64, "rw", b"!" * 64)
        self.api = input_services(self.device, self.mem)

    def call(self, index, pointer=OUT, dll=DLLS[0]):
        return self.api[dll, SET](index, pointer)

    def test_exact_record_read_only_and_shared_motor_services(self):
        self.mem.map(0x40000, 4, "r", struct.pack("<HH", 65535, 32768))
        self.mem.map((1 << 64)-4, 4, "r", struct.pack("<HH", 1, 65534))
        self.assertEqual(self.call(HIGH, 0x40000), 0)
        self.assertEqual(self.call(0, 0x40000, DLLS[1]), 0)
        self.assertEqual(self.call(0, (1 << 64)-4, DLLS[2]), 0)
        self.assertEqual(self.mem.read(0x40000, 4), struct.pack("<HH", 65535, 32768))
        self.assertEqual(self.mem.read((1 << 64)-4, 4), struct.pack("<HH", 1, 65534))
        self.assertEqual(self.api["input.dll", "GetControllerVibration"](0, OUT+1), 1)
        self.assertEqual(self.mem.read(OUT, 64), b"!" + struct.pack("<HH", 1, 65534) + b"!"*59)
        self.assertEqual(self.device.vibration_events(), ((0, 0, 65535, 32768), (0, 0, 1, 65534)))
        self.assertEqual(self.device.xinput_state(0), bytes(16))

    def test_invalid_span_and_slot_before_synchronization(self):
        self.device.events = parse_script("1 0 connected=0")
        self.device.set_vibration(0, 7, 9)
        self.tick = 2
        self.mem.map(0x40000, 3, "r", b"123")
        self.mem.map(0x50000, 4, "w")
        self.mem.map((1 << 64)-4, 4, "r", b"1234")
        for index, pointer in ((0, 0), (0, -1), (0, True), (0, 0x40000),
                               (0, 0x50000), (0, (1 << 64)-3), (0, 1 << 64),
                               (4, OUT), (HIGH|4, OUT), (-1, OUT), (True, OUT)):
            self.assertEqual(self.call(index, pointer), 87)
            self.assertEqual(self.device.position, 0)
        self.assertEqual(input_services(self.device, None)[DLLS[0], SET](0, OUT), 87)
        self.assertEqual(self.device.position, 0)
        self.assertEqual(self.call(0, (1 << 64)-4), 1167)
        self.assertEqual(self.device.position, 1)
        self.assertEqual(self.device.vibration_events(), ((0, 0, 7, 9), (1, 0, 0, 0)))
        self.assertEqual(self.mem.read(OUT, 64), b"!"*64)

    def test_reconnect_and_packet_revision_independence(self):
        self.device.events = parse_script("5 0 connected=0\n7 0 connected=1")
        self.mem.write(OUT+1, struct.pack("<HH", 111, 222))
        self.assertEqual(self.call(0, OUT+1), 0)
        self.assertEqual(self.device.xinput_state(0), bytes(16))
        self.tick = 6
        self.assertEqual(self.call(0, OUT+1), 1167)
        self.assertIsNone(self.device.xinput_state(0))
        self.tick = 8
        self.assertEqual(self.device.vibration(0), (0, 0))
        self.assertEqual(self.call(0, OUT+1), 0)
        self.assertEqual(self.device.xinput_state(0), struct.pack("<I",2)+bytes(12))
        self.assertEqual(self.device.vibration_events(), ((0,0,111,222),(5,0,0,0),(8,0,111,222)))
        self.assertEqual(self.mem.read(OUT+1,4), struct.pack("<HH",111,222))

    def test_seeded_four_slot_output_ledger(self):
        rng = random.Random(9241)
        connected = [True, False, False, False]
        motors = [(0,0)]*4
        ledger = []
        revisions = [0]*4
        for tick in range(2048):
            self.tick = tick
            i = rng.randrange(4)
            if rng.randrange(4) == 0:
                value = bool(rng.randrange(2))
                if connected[i] != value:
                    revisions[i] += 1
                connected[i] = value
                if not value and motors[i] != (0,0):
                    motors[i] = (0,0)
                    ledger.append((tick,i,0,0))
                self.device.connect(i,value)
            else:
                levels = motors[i] if rng.randrange(4)==0 else (rng.randrange(65536), rng.randrange(65536))
                self.mem.write(OUT, struct.pack("<HH", *levels))
                self.assertEqual(self.call(i|HIGH, OUT, DLLS[tick%3]), 0 if connected[i] else 1167)
                if connected[i] and motors[i] != levels:
                    motors[i] = levels
                    ledger.append((tick,i,*levels))
            for slot in range(4):
                self.assertEqual(self.device.vibration(slot), motors[slot] if connected[slot] else None)
                expected = struct.pack("<I",revisions[slot])+bytes(12) if connected[slot] else None
                self.assertEqual(self.device.xinput_state(slot), expected)
        retained = tuple(ledger[-MAX_VIBRATION_EVENTS:])
        self.assertEqual(self.device.vibration_events(), retained)
        self.assertEqual(self.device.vibration_event_stats(), (len(retained),len(ledger)-len(retained)))
        drained = []
        self.assertEqual(self.device.read_vibration_events(MAX_VIBRATION_EVENTS, drained.extend),len(retained))
        self.assertEqual(tuple(drained),retained)
        self.assertEqual(self.device.vibration_events(),retained)


def guest():
    groups = ((DLLS[0], (SET,SET)), (DLLS[1], (SET,)), (DLLS[2], (SET,)),
              ("input.dll", ("GetControllerVibration",)),
              ("kernel32.dll", ("SetLastError","GetLastError")))
    iats = [0x2200+0x20*i for i in range(len(groups))]
    code = bytearray.fromhex("48 83 ec 28")
    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s)
        code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(i,slot=0): rel("ff 15",iats[i]+8*slot)
    def save(i): rel("89 05",0x3180+4*i)
    emit("b9 7b 00 00 00"); call(4)
    for i,(group,slot,index) in enumerate(((0,0,0),(0,1,2),(1,0,0),(2,0,2),(2,0,1))):
        emit("b9"); code.extend(struct.pack("<I",index))
        rel("48 8d 15",0x3100+4*i)
        call(group,slot); save(i)
    for i,index in enumerate((0,2)):
        emit("b9"); code.extend(struct.pack("<I",index))
        rel("48 8d 15",0x3140+4*i); call(3); save(5+i)
    call(4,1); save(7)
    emit("48 83 c4 28 31 c0 c3")
    data = build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,20*(len(groups)+1))
    for i,(dll,names) in enumerate(groups):
        ilt = 0x2100+0x20*i
        dll_rva = 0x2300+0x20*i
        struct.pack_into("<IIIII",data,0x440+20*i,ilt,0,0,dll_rva,iats[i])
        start = 0x400+dll_rva-0x2000
        raw = dll.encode()+b"\0"
        data[start:start+len(raw)] = raw
        for j,name in enumerate(names):
            name_rva = 0x2400+0x40*i+0x20*j
            struct.pack_into("<Q",data,0x400+ilt-0x2000+8*j,name_rva)
            struct.pack_into("<Q",data,0x400+iats[i]-0x2000+8*j,name_rva)
            start = 0x400+name_rva-0x2000
            raw = b"\0\0"+name.encode()+b"\0"
            data[start:start+len(raw)] = raw
    return data


class XInputVibrationGuestTests(unittest.TestCase):
    def test_all_aliases_duplicate_iats_and_last_error_in_guest(self):
        image = parse_pe(guest())
        script = parse_script("0 2 connected=1")
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image, win32_threads=True)
        for backend in backends():
            cpu = create_pe_cpu(image,return_from_entry=True,input_device=True,
                                win32_threads=True,input_script=script,backend=backend)
            try:
                payload = struct.pack("<10H",1,65535,77,88,2,65534,99,111,123,456)
                cpu.memory.write(IMAGE_BASE+0x3100,payload)
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100,20),payload)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3140,8),struct.pack("<4H",2,65534,99,111))
                self.assertEqual(struct.unpack("<8I",cpu.memory.read(IMAGE_BASE+0x3180,32)),
                                 (0,0,0,0,1167,1,1,123))
                self.assertEqual(tuple(event[1:] for event in cpu.input.vibration_events()),
                                 ((0,1,65535),(2,77,88),(0,2,65534),(2,99,111)))
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()

    def test_cli_preflight_keeps_input_opt_in(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"guest.exe"
            path.write_bytes(guest())
            denied = run_cli("check-pe",str(path),"--win32-threads")
            self.assertNotEqual(denied.returncode,0)
            for command in ("check-pe","run-pe"):
                result = run_cli(command,str(path),"--return-from-entry","--input","--win32-threads")
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
