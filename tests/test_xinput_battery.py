"""Fixed virtual XInput battery records: no physical battery or headset."""
import random
import struct
import tempfile
import unittest
from pathlib import Path

from pe_loader import parse_pe
from tests.test_cli import run_cli
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_sse41_extrema import backends
from xpider_emu.input import InputDevice, input_services, input_service_placeholders, parse_script
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

DLLS = ("xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll")
GET = "XInputGetBatteryInformation"
OUT = 0x20000
HIGH = 0xfacebeef00000000


class XInputBatteryTests(unittest.TestCase):
    def setUp(self):
        self.tick = 0
        self.device = InputDevice(now=lambda: self.tick)
        self.mem = Memory()
        self.mem.map(OUT, 16, "rw", b"!" * 16)
        self.api = input_services(self.device, self.mem)

    def call(self, index, kind, pointer=OUT+1, dll=DLLS[0]):
        return self.api[dll, GET](index, kind, pointer)

    def check(self, index, kind, status, data, dll=DLLS[0]):
        self.mem.write(OUT, b"!" * 16)
        self.assertEqual(self.call(index, kind, dll=dll), status)
        self.assertEqual(self.mem.read(OUT, 16), b"!" + data + b"!" * 13)

    def test_exact_record_all_slots_byte_argument_and_versions(self):
        for slot in range(4):
            self.device.connect(slot, True)
            for dll in DLLS[:2]:
                self.check(HIGH | slot, HIGH | 0x123400, 0, b"\x01\x00", dll)
                self.check(HIGH | slot, HIGH | 0xffffff01, 0, b"\x00\x00", dll)
        self.assertNotIn((DLLS[2], GET), self.api)
        self.assertNotIn((DLLS[2], GET), input_service_placeholders())

    def test_all_invalid_type_bytes_and_spans_before_timeline(self):
        self.device.events = parse_script("1 0 connected=0")
        self.tick = 1
        self.mem.map(0x40000, 1, "rw", b"!")
        self.mem.map(0x50000, 2, "r", b"!!")
        self.mem.map((1 << 64)-2, 2, "rw", b"!!")
        invalid = [(0, HIGH | t, OUT) for t in range(2, 256)]
        invalid += [(i, 0, OUT) for i in (4, HIGH|4, -1, True)]
        invalid += [(0, t, OUT) for t in (True, 1.0, -1)]
        invalid += [(0, 0, p) for p in (0, -1, True, 0x40000, 0x50000, (1<<64)-1, 1<<64)]
        for index, kind, pointer in invalid:
            self.assertEqual(self.call(index, kind, pointer), 87)
            self.assertEqual(self.device.position, 0)
        self.assertEqual(input_services(self.device, None)[DLLS[0], GET](0, 0, OUT), 87)
        self.assertEqual(self.device.position, 0)
        self.assertEqual(self.call(0, 0, (1<<64)-2), 1167)
        self.assertEqual(self.device.position, 1)
        self.assertEqual(self.mem.read((1<<64)-2, 2), b"!!")
        self.assertEqual(self.mem.read(OUT,16), b"!"*16)
        self.assertEqual(self.mem.read(0x40000,1),b"!")
        self.assertEqual(self.mem.read(0x50000,2),b"!!")
        self.device.connect(0, True)
        self.assertEqual(self.call(0, 0, (1<<64)-2), 0)
        self.assertEqual(self.mem.read((1<<64)-2, 2), b"\x01\x00")

    def test_metadata_independent_of_enable_and_other_projections(self):
        self.device.apply(0, {"buttons":0x1000, "lt":255,"rx":-32768})
        self.device.set_dead_zones(0, 100,200,30)
        self.device.set_vibration(0, 2,3)
        def snapshot():
            return (self.device.packet(0), self.device.filtered_packet(0),
                    self.device.xinput_state(0), self.device.button_events(0),
                    self.device.packet_events(0), self.device.filtered_packet_events(0),
                    self.device.vibration_events(),self.device.vibration_event_stats())
        for enabled in (1,0,1):
            self.api[DLLS[1],"XInputEnable"](enabled)
            before = snapshot()
            self.check(0, 0,0,b"\x01\x00")
            self.check(0, 1,0,b"\x00\x00")
            self.assertEqual(snapshot(),before)
        # Reenable queued fresh edges; battery reads did not consume them.
        record = []
        self.assertEqual(self.device.read_xinput_keystroke(0,record.append),0)
        self.assertEqual(struct.unpack("<HHHBB",record[0]),(0x5800,0,1,0,0))

    def test_seeded_four_slot_connection_ledger(self):
        rng = random.Random(12027)
        connected = [True,False,False,False]
        for tick in range(2048):
            self.tick=tick; slot=rng.randrange(4); action=rng.randrange(4)
            if action==0:
                connected[slot]=bool(rng.randrange(2));self.device.connect(slot,connected[slot])
            elif action==1:
                self.device.apply(slot,{"buttons":rng.getrandbits(32),"rt":rng.randrange(256)})
            elif action==2:
                self.device.set_vibration(slot,rng.randrange(65536),rng.randrange(65536))
            else:
                self.api[DLLS[tick%2],"XInputEnable"](rng.randrange(2))
            for i,live in enumerate(connected):
                for kind in (0,1):
                    self.check(i,kind,0 if live else 1167,
                               bytes((1-kind,0)) if live else b"!!",DLLS[tick%2])


def guest(reduced=False):
    groups=((DLLS[2] if reduced else DLLS[0],(GET,GET)),(DLLS[1],(GET,)),
            ("kernel32.dll",("SetLastError","GetLastError")))
    iats=[0x2200+0x20*i for i in range(len(groups))]
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(i,slot=0):rel("ff 15",iats[i]+8*slot)
    def save(i):rel("89 05",0x3180+4*i)
    emit("b9 7b 00 00 00");call(2)
    for i,(index,kind,group,slot) in enumerate(((0,0,0,0),(2,1,0,1),(2,0,1,0),(1,0,1,0),(0,2,0,0))):
        emit("48 b9");code.extend(struct.pack("<Q",HIGH|index))
        emit("48 ba");code.extend(struct.pack("<Q",HIGH|0xffff00|kind))
        rel("4c 8d 05",0x3100+2*i);call(group,slot);save(i)
    call(2,1);save(5);emit("48 83 c4 28 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,20*(len(groups)+1))
    struct.pack_into("<IIIII",data,0x440+20*len(groups),0,0,0,0,0)
    for i,(dll,names) in enumerate(groups):
        ilt=0x2100+0x20*i;dll_rva=0x2300+0x20*i
        struct.pack_into("<IIIII",data,0x440+20*i,ilt,0,0,dll_rva,iats[i])
        start=0x400+dll_rva-0x2000;raw=dll.encode()+b"\0";data[start:start+len(raw)]=raw
        for j,name in enumerate(names):
            name_rva=0x2400+0x40*i+0x20*j
            struct.pack_into("<Q",data,0x400+ilt-0x2000+8*j,name_rva)
            struct.pack_into("<Q",data,0x400+iats[i]-0x2000+8*j,name_rva)
            start=0x400+name_rva-0x2000;raw=b"\0\0"+name.encode()+b"\0"
            data[start:start+len(raw)]=raw
    return data


class XInputBatteryGuestTests(unittest.TestCase):
    def test_authored_guest_all_execution_choices(self):
        image=parse_pe(guest())
        with self.assertRaises(PEExecutionError):create_pe_cpu(image,win32_threads=True)
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(parse_pe(guest(True)),win32_threads=True,input_device=True)
        script=parse_script("0 2 connected=1")
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,input_device=True,
                              win32_threads=True,input_script=script,backend=backend)
            try:
                cpu.memory.write(IMAGE_BASE+0x3100,b"!"*12)
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100,12),b"\x01\x00\x00\x00\x01\x00!!!!!!")
                self.assertEqual(struct.unpack("<6I",cpu.memory.read(IMAGE_BASE+0x3180,24)),
                                 (0,0,0,1167,87,123))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()

    def test_cli_preflight_keeps_input_opt_in_and_version_boundary(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"guest.exe";path.write_bytes(guest())
            denied=run_cli("check-pe",str(path),"--win32-threads")
            self.assertNotEqual(denied.returncode,0)
            for command in ("check-pe","run-pe"):
                result=run_cli(command,str(path),"--return-from-entry","--input","--win32-threads")
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            path.write_bytes(guest(True))
            denied=run_cli("check-pe",str(path),"--input","--win32-threads")
            self.assertNotEqual(denied.returncode,0)
