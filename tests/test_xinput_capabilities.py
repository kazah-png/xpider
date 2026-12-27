"""Fixed virtual XInput gamepad capabilities, independent of live state."""
import random
import struct
import tempfile
import unittest
from pathlib import Path

from pe_loader import parse_pe
from tests.test_cli import run_cli
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_sse41_extrema import backends
from xpider_emu.input import InputDevice, input_services, parse_script
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

DLLS = ("xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll")
GET = "XInputGetCapabilities"
OUT = 0x20000
HIGH = 0xfacebeef00000000
# Type, subtype, feature flags, supported button bits, trigger/axis and
# motor resolution masks. The signed axes' bit patterns are all ones.
EXPECTED = bytes.fromhex("01 01 00 00 ff f3 ff ff ff ff ff ff ff ff ff ff ff ff ff ff")


class XInputCapabilitiesTests(unittest.TestCase):
    def setUp(self):
        self.tick = 0
        self.device = InputDevice(now=lambda: self.tick)
        self.mem = Memory()
        self.mem.map(OUT, 64, "rw", b"!"*64)
        self.api = input_services(self.device, self.mem)

    def call(self, index, flags=0, pointer=OUT, dll=DLLS[0]):
        return self.api[dll, GET](index, flags, pointer)

    def test_exact_record_all_slots_flags_and_aliases(self):
        for slot in range(4):
            self.device.connect(slot, True)
            self.device.apply(slot, {"buttons": 0xffffffff, "lt": slot, "lx": -32768})
            self.device.set_vibration(slot, 3, 5)
            self.device.set_dead_zones(slot, 100, 200, 30)
            for dll in DLLS:
                for flags in (0, 1):
                    self.mem.write(OUT,b"!"*64)
                    self.assertEqual(self.call(HIGH|slot,HIGH|flags,OUT+1,dll),0)
                    self.assertEqual(self.mem.read(OUT,64),b"!"+EXPECTED+b"!"*43)

    def test_invalid_span_and_flags_before_synchronization(self):
        self.device.events = parse_script("1 0 connected=0")
        self.tick = 1
        self.mem.map(0x40000,19,"rw",b"!"*19)
        self.mem.map(0x50000,20,"r",b"!"*20)
        self.mem.map((1<<64)-20,20,"rw",b"!"*20)
        arguments = [(0,0,x) for x in (0,-1,True,0x40000,0x50000,1<<64,(1<<64)-19)]
        arguments += [(i,0,OUT) for i in (4,HIGH|4,-1,True)]
        arguments += [(0,f,OUT) for f in (2,3,0xffffffff,HIGH|2,-1,True,1.0)]
        for index, flags, pointer in arguments:
            self.assertEqual(self.call(index,flags,pointer),87)
            self.assertEqual(self.device.position,0)
        self.assertEqual(input_services(self.device,None)[DLLS[0],GET](0,0,OUT),87)
        self.assertEqual(self.device.position,0)
        self.assertEqual(self.call(0,1,(1<<64)-20),1167)
        self.assertEqual(self.device.position,1)
        self.assertEqual(self.mem.read((1<<64)-20,20),b"!"*20)
        self.assertEqual(self.mem.read(0x40000,19),b"!"*19)
        self.assertEqual(self.mem.read(0x50000,20),b"!"*20)
        self.assertEqual(self.mem.read(OUT,64),b"!"*64)
        self.device.connect(0,True)
        self.assertEqual(self.call(0,0,(1<<64)-20),0)
        self.assertEqual(self.mem.read((1<<64)-20,20),EXPECTED)

    def test_query_is_independent_of_calibration_motor_and_event_state(self):
        self.device.apply(0,{"buttons":0x1000,"lt":127,"ly":-222})
        self.device.set_dead_zones(0,100,200,30)
        self.device.set_vibration(0,100,200)
        before=(self.device.packet(0),self.device.filtered_packet(0),
                self.device.xinput_state(0),self.device.button_events(0),
                self.device.packet_events(0),self.device.filtered_packet_events(0),
                self.device.vibration_events(),self.device.vibration_event_stats())
        for _ in range(10):
            self.assertEqual(self.call(0,1),0)
            self.assertEqual(self.mem.read(OUT,20),EXPECTED)
        self.assertEqual(before,(self.device.packet(0),self.device.filtered_packet(0),
                self.device.xinput_state(0),self.device.button_events(0),
                self.device.packet_events(0),self.device.filtered_packet_events(0),
                self.device.vibration_events(),self.device.vibration_event_stats()))
        self.device.connect(0,False)
        self.mem.write(OUT,b"?"*64)
        self.assertEqual(self.call(0),1167)
        self.assertEqual(self.mem.read(OUT,64),b"?"*64)
        self.device.connect(0,True)
        self.assertEqual(self.call(0),0)
        self.assertEqual(self.mem.read(OUT,20),EXPECTED)

    def test_seeded_four_slot_availability_ledger(self):
        rng=random.Random(92154)
        connected=[True,False,False,False]
        for tick in range(2048):
            self.tick=tick
            i=rng.randrange(4)
            action=rng.randrange(4)
            if action==0:
                connected[i]=bool(rng.randrange(2))
                self.device.connect(i,connected[i])
            elif action==1:
                self.device.apply(i,{"buttons":rng.getrandbits(32),"rt":rng.randrange(256),
                                     "rx":rng.randint(-32768,32767)})
            elif action==2:
                self.device.set_vibration(i,rng.randrange(65536),rng.randrange(65536))
            else:
                self.device.set_dead_zones(i,10,20,30)
            for slot in range(4):
                self.mem.write(OUT,b"!"*64)
                self.assertEqual(self.call(slot,tick&1,OUT,DLLS[tick%3]),0 if connected[slot] else 1167)
                self.assertEqual(self.mem.read(OUT,64),
                                 EXPECTED+b"!"*44 if connected[slot] else b"!"*64)


def guest():
    groups=((DLLS[0],(GET,GET)),(DLLS[1],(GET,)),(DLLS[2],(GET,)),
            ("kernel32.dll",("SetLastError","GetLastError")))
    iats=[0x2200+0x20*i for i in range(len(groups))]
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s)
        code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(i,slot=0): rel("ff 15",iats[i]+8*slot)
    def save(i): rel("89 05",0x3180+4*i)
    emit("b9 7b 00 00 00"); call(3)
    for i,(group,slot,index,flags) in enumerate(((0,0,0,0),(0,1,2,1),(1,0,0,1),(2,0,2,0),(2,0,1,0),(1,0,0,2))):
        emit("48 b9"); code.extend(struct.pack("<Q",HIGH|index))
        emit("48 ba"); code.extend(struct.pack("<Q",HIGH|flags))
        rel("4c 8d 05",0x3100+20*i)
        call(group,slot); save(i)
    call(3,1); save(6)
    emit("48 83 c4 28 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,20*(len(groups)+1))
    for i,(dll,names) in enumerate(groups):
        ilt=0x2100+0x20*i
        dll_rva=0x2300+0x20*i
        struct.pack_into("<IIIII",data,0x440+20*i,ilt,0,0,dll_rva,iats[i])
        start=0x400+dll_rva-0x2000
        raw=dll.encode()+b"\0"
        data[start:start+len(raw)]=raw
        for j,name in enumerate(names):
            name_rva=0x2400+0x40*i+0x20*j
            struct.pack_into("<Q",data,0x400+ilt-0x2000+8*j,name_rva)
            struct.pack_into("<Q",data,0x400+iats[i]-0x2000+8*j,name_rva)
            start=0x400+name_rva-0x2000
            raw=b"\0\0"+name.encode()+b"\0"
            data[start:start+len(raw)]=raw
    return data


class XInputCapabilitiesGuestTests(unittest.TestCase):
    def test_all_aliases_duplicate_iats_and_last_error_in_guest(self):
        image=parse_pe(guest())
        script=parse_script("0 2 connected=1 buttons=b ry=-32768")
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,win32_threads=True)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,input_device=True,
                              win32_threads=True,input_script=script,backend=backend)
            try:
                cpu.memory.write(IMAGE_BASE+0x3100,b"!"*120)
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100,120),EXPECTED*4+b"!"*40)
                self.assertEqual(struct.unpack("<7I",cpu.memory.read(IMAGE_BASE+0x3180,28)),
                                 (0,0,0,0,1167,87,123))
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()

    def test_cli_preflight_keeps_input_opt_in(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"guest.exe"
            path.write_bytes(guest())
            denied=run_cli("check-pe",str(path),"--win32-threads")
            self.assertNotEqual(denied.returncode,0)
            for command in ("check-pe","run-pe"):
                result=run_cli(command,str(path),"--return-from-entry","--input","--win32-threads")
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
