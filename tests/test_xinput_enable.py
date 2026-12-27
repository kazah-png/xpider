"""XInput reporting and virtual motor gating without native devices."""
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

DLLS=("xinput1_4.dll","xinput1_3.dll","xinput9_1_0.dll")
ENABLE="XInputEnable"
GET="XInputGetState"
SET="XInputSetState"
OUT=0x20000
HIGH=0xfacebeef00000000


class XInputEnableTests(unittest.TestCase):
    def setUp(self):
        self.tick=0
        self.device=InputDevice(now=lambda:self.tick)
        self.mem=Memory();self.mem.map(OUT,64,"rw",b"!"*64)
        self.api=input_services(self.device,self.mem)

    def toggle(self,value,dll=DLLS[0]):
        self.assertEqual(self.api[dll,ENABLE](value),0)

    def get(self,slot,dll=DLLS[0]):
        self.mem.write(OUT,b"!"*16)
        result=self.api[dll,GET](slot,OUT)
        return result,self.mem.read(OUT,16)

    def motors(self,slot,pair,dll=DLLS[0]):
        self.mem.write(OUT+32,struct.pack("<HH",*pair))
        return self.api[dll,SET](slot,OUT+32)

    def test_neutral_raw_independence_and_last_request(self):
        self.device.apply(0,{"buttons":0x1000,"lt":111,"lx":-123})
        self.assertEqual(self.motors(0,(5,7)),0)
        raw=self.device.packet(0);filtered=self.device.filtered_packet(0)
        buttons=self.device.button_events(0)
        self.toggle(HIGH)
        self.assertEqual(self.get(0,DLLS[2]),(0,struct.pack("<I",2)+bytes(12)))
        self.assertEqual(self.device.packet(0),raw);self.assertEqual(self.device.filtered_packet(0),filtered)
        self.assertEqual(self.device.button_events(0),buttons)
        self.assertEqual(self.device.vibration(0),(0,0))
        self.assertEqual(self.motors(0,(9,11),DLLS[2]),0)
        self.assertEqual(self.device.vibration(0),(0,0))
        self.assertEqual(self.api["input.dll","SetControllerVibration"](0,13,15),1)
        self.device.apply(0,{"buttons":0x2000,"rt":222})
        self.assertEqual(self.get(0),(0,struct.pack("<I",2)+bytes(12)))
        self.assertNotEqual(self.device.packet(0),raw)
        self.assertEqual(self.api[DLLS[1],"XInputGetCapabilities"](0,0,OUT+16),0)
        self.toggle(0,DLLS[1])
        self.assertEqual(self.device.vibration_events(),((0,0,5,7),(0,0,0,0)))
        self.toggle(HIGH|0x80000000,DLLS[1])
        expected=struct.pack("<IHBBhhhh",3,0x2000,111,222,-123,0,0,0)
        self.assertEqual(self.get(0),(0,expected))
        self.assertEqual(self.device.vibration(0),(13,15))
        self.toggle(1)
        self.assertEqual(self.device.vibration_events(),((0,0,5,7),(0,0,0,0),(0,0,13,15)))
        self.assertEqual(self.get(0),(0,expected))
        self.toggle(0)
        self.assertEqual(self.motors(0,(0,0)),0)
        self.toggle(1)
        self.assertEqual(self.device.vibration(0),(0,0))
        self.assertEqual(self.device.vibration_events()[-1],(0,0,0,0))
        self.assertEqual(self.get(0),(0,struct.pack("<I",5)+expected[4:]))
        self.assertNotIn((DLLS[2],ENABLE),self.api)
        self.assertNotIn((DLLS[2],ENABLE),input_service_placeholders())

    def test_script_boundary_disconnection_and_revision_wrap(self):
        self.device.events=parse_script("1 0 buttons=a\n2 0 connected=0\n3 0 connected=1\n4 0 buttons=b")
        self.device._xinput_revision[0]=0xfffffffe
        self.assertEqual(self.motors(0,(1,2)),0)
        self.tick=1;self.toggle(0)
        self.assertEqual(self.get(0),(0,bytes(16)))
        self.assertEqual(self.motors(0,(3,4)),0)
        self.tick=2
        self.assertEqual(self.get(0),(1167,b"!"*16))
        self.assertEqual(self.motors(0,(9,9)),1167)
        self.tick=3
        self.assertEqual(self.get(0),(0,struct.pack("<I",2)+bytes(12)))
        self.tick=4;self.toggle(1)
        self.assertEqual(self.get(0),(0,struct.pack("<IHBBhhhh",3,0x2000,0,0,0,0,0,0)))
        self.assertEqual(self.device.vibration(0),(0,0))
        self.assertEqual(self.device.vibration_events(),((0,0,1,2),(1,0,0,0)))

    def test_invalid_motor_record_does_not_replace_latched_request(self):
        self.assertEqual(self.motors(0,(9,10)),0);self.toggle(0)
        self.device.events=parse_script("5 0 buttons=a")
        self.tick=5
        self.mem.map(0x40000,3,"r",b"123")
        for pointer in (0,0x40000,(1<<64)-2):
            self.assertEqual(self.api[DLLS[0],SET](0,pointer),87)
            self.assertEqual(self.device.position,0)
        self.toggle(1)
        self.assertEqual(self.device.position,1)
        self.assertEqual(self.device.vibration(0),(9,10))
        self.assertEqual(self.get(0),(0,struct.pack("<IHBBhhhh",1,0x1000,0,0,0,0,0,0)))

    def test_seeded_four_slot_projection_and_motor_ledger(self):
        rng=random.Random(11202);enabled=True
        connected=[True,False,False,False];buttons=[0]*4
        requests=[(0,0)]*4;output=[(0,0)]*4;revision=[0]*4;ledger=[]
        def projection(i):
            return (buttons[i]&0xf3ff if enabled else 0) if connected[i] else None
        def emit(i,pair):
            if output[i]!=pair:
                output[i]=pair;ledger.append((self.tick,i,*pair))
        for tick in range(2048):
            self.tick=tick;i=rng.randrange(4);op=rng.randrange(4)
            before=[projection(j) for j in range(4)]
            if op==0:
                enabled=bool(rng.randrange(2));self.toggle(int(enabled),DLLS[tick%2])
                for j in range(4):
                    if connected[j]:emit(j,requests[j] if enabled else (0,0))
            elif op==1:
                connected[i]=bool(rng.randrange(2));self.device.connect(i,connected[i])
                if not connected[i]:
                    requests[i]=(0,0);emit(i,(0,0))
            elif op==2:
                buttons[i]=rng.getrandbits(32);self.device.apply(i,{"buttons":buttons[i]})
            else:
                pair=(rng.randrange(65536),rng.randrange(65536))
                self.assertEqual(self.motors(i,pair,DLLS[tick%3]),0 if connected[i] else 1167)
                if connected[i]:
                    requests[i]=pair
                    if enabled:emit(i,pair)
            for j in range(4):
                after=projection(j)
                revision[j]+=before[j]!=after
                wanted=(1167,b"!"*16) if after is None else (
                    0,struct.pack("<IHBBhhhh",revision[j],after,0,0,0,0,0,0))
                self.assertEqual(self.get(j,DLLS[(tick+j)%3]),wanted)
                self.assertEqual(self.device.vibration(j),output[j] if connected[j] else None)
                raw=self.device.state(j)
                self.assertEqual(None if raw is None else raw.buttons,buttons[j] if connected[j] else None)
        retained=tuple(ledger[-256:])
        self.assertEqual(self.device.vibration_events(),retained)
        self.assertEqual(self.device.vibration_event_stats(),(len(retained),len(ledger)-len(retained)))


def guest(reduced=False):
    groups=((DLLS[2] if reduced else DLLS[0],(ENABLE,SET)),
            (DLLS[1],(ENABLE,GET)),(DLLS[2],(GET,SET)),
            ("kernel32.dll",("SetLastError","GetLastError")))
    iats=[0x2200+0x20*i for i in range(len(groups))]
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(i,slot=0):rel("ff 15",iats[i]+8*slot)
    def save(i):rel("89 05",0x3180+4*i)
    def state(i,group,slot):
        emit("31 c9");rel("48 8d 15",0x3100+16*i);call(group,slot);save(i)
    emit("b9 7b 00 00 00");call(3)
    emit("31 c9");rel("48 8d 15",0x3160);call(0,1)
    state(0,1,1)
    emit("31 c9");call(0)
    state(1,2,0)
    emit("31 c9");rel("48 8d 15",0x3164);call(2,1);save(3)
    emit("b9 01 00 00 00");call(1)
    state(2,1,1)
    call(3,1);save(4)
    emit("48 83 c4 28 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,20*(len(groups)+1))
    for i,(dll,names) in enumerate(groups):
        ilt=0x2100+0x20*i;dll_rva=0x2300+0x20*i
        struct.pack_into("<IIIII",data,0x440+20*i,ilt,0,0,dll_rva,iats[i])
        start=0x400+dll_rva-0x2000
        raw=dll.encode()+b"\0";data[start:start+len(raw)]=raw
        for j,name in enumerate(names):
            name_rva=0x2400+0x40*i+0x20*j
            struct.pack_into("<Q",data,0x400+ilt-0x2000+8*j,name_rva)
            struct.pack_into("<Q",data,0x400+iats[i]-0x2000+8*j,name_rva)
            start=0x400+name_rva-0x2000;raw=b"\0\0"+name.encode()+b"\0"
            data[start:start+len(raw)]=raw
    return data


class XInputEnableGuestTests(unittest.TestCase):
    def test_guest_aliases_and_last_error(self):
        image=parse_pe(guest())
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,win32_threads=True)
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(parse_pe(guest(True)),win32_threads=True,input_device=True)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,input_device=True,
                              win32_threads=True,input_script=parse_script("0 0 buttons=a"),backend=backend)
            try:
                cpu.memory.write(IMAGE_BASE+0x3160,struct.pack("<4H",5,7,9,11))
                cpu.run(1000)
                data=cpu.memory.read(IMAGE_BASE+0x3100,48)
                self.assertEqual(data,struct.pack("<IHBBhhhh",1,0x1000,0,0,0,0,0,0)+
                                 struct.pack("<I",2)+bytes(12)+
                                 struct.pack("<IHBBhhhh",3,0x1000,0,0,0,0,0,0))
                self.assertEqual(struct.unpack("<5I",cpu.memory.read(IMAGE_BASE+0x3180,20)),
                                 (0,0,0,0,123))
                self.assertEqual(tuple(e[1:] for e in cpu.input.vibration_events()),
                                 ((0,5,7),(0,0,0),(0,9,11)))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()

    def test_cli_preflight_opt_in_and_reduced_version(self):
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
