"""Read-only XInput projection of the explicit synthetic controller timeline."""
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

DLLS=("xinput1_4.dll","xinput1_3.dll","xinput9_1_0.dll")
GET="XInputGetState"
OUT=0x20000
HIGH=0xfacebeef00000000
MASK=0xf3ff
BAD=87
DISCONNECTED=1167


def packet(revision, values):
    return struct.pack("<IHBBhhhh",revision,values[0]&MASK,*values[1:])


class XInputStateTests(unittest.TestCase):
    def setUp(self):
        self.tick=0
        self.device=InputDevice(now=lambda:self.tick)
        self.mem=Memory()
        self.mem.map(OUT,64,"rw",b"!"*64)
        self.api=input_services(self.device,self.mem)

    def call(self,index,pointer=OUT,dll=DLLS[0]):
        return self.api[dll,GET](index,pointer)

    def test_exact_record_all_buttons_axes_and_aliases(self):
        values=(0xffffffff,255,1,-32768,32767,-1,0)
        self.device.apply(0,dict(zip(("buttons","lt","rt","lx","ly","rx","ry"),values)))
        for dll in DLLS:
            self.mem.write(OUT,b"!"*64)
            self.assertEqual(self.call(HIGH,OUT+1,dll),0)
            self.assertEqual(self.mem.read(OUT,64),b"!"+packet(1,values)+b"!"*47)
        self.assertEqual(self.device.packet(0)[24:28],b"\xff"*4)
        self.assertEqual(self.device.button_events(0),( (0,0xffffffff,0), ))
        # XInput reports the raw axes, not the optional filtered view.
        self.assertTrue(self.device.set_dead_zones(0,1000,1000,20))
        self.assertEqual(self.call(0),0)
        self.assertEqual(self.mem.read(OUT,16),packet(1,values))
        self.assertEqual(self.device.filtered_state(0).right_trigger,0)

    def test_packet_projection_and_connection_transitions(self):
        values=(0x1000,0,0,0,0,0,0)
        self.device.apply(0,{"buttons":0x1000})
        self.assertEqual(self.call(0),0)
        self.assertEqual(self.mem.read(OUT,16),packet(1,values))
        for hidden in (0x10000400,0x80000800,0xffff0c00):
            self.device.apply(0,{"buttons":0x1000|hidden})
            self.assertEqual(self.call(0),0)
            self.assertEqual(self.mem.read(OUT,16),packet(1,values))
        self.device.apply(0,{"buttons":0})
        self.device.apply(0,{"buttons":0x1000})
        self.assertEqual(self.call(0),0)
        self.assertEqual(self.mem.read(OUT,16),packet(3,values))
        self.device.connect(0,False)
        before=self.mem.read(OUT,64)
        self.assertEqual(self.call(0),DISCONNECTED)
        self.assertEqual(self.mem.read(OUT,64),before)
        self.device.apply(0,{"buttons":0x2000,"lx":-123})
        self.device.connect(0,True)
        self.assertEqual(self.call(0),0)
        self.assertEqual(self.mem.read(OUT,16),packet(5,(0x2000,0,0,-123,0,0,0)))
        self.device._xinput_revision[0]=0xffffffff
        self.device.apply(0,{"lx":-124})
        self.assertEqual(self.call(0),0)
        self.assertEqual(self.mem.read(OUT,16),packet(0,(0x2000,0,0,-124,0,0,0)))

    def test_complete_output_and_invalid_arguments_before_sync(self):
        self.device.events=parse_script("1 0 buttons=b")
        self.tick=1
        self.mem.map(0x40000,15,"rw",b"!"*15)
        self.mem.map(0x50000,16,"r",b"!"*16)
        self.mem.map((1<<64)-16,16,"rw")
        for index,pointer in ((0,0),(0,0x40000),(0,0x50000),(0,1<<64),
                              (4,OUT),(HIGH|4,OUT),(-1,OUT),(True,OUT)):
            before=self.mem.read(OUT,64)
            self.assertEqual(self.call(index,pointer),BAD)
            self.assertEqual(self.mem.read(OUT,64),before)
            self.assertEqual(self.device.position,0)
        self.assertEqual(self.mem.read(0x40000,15),b"!"*15)
        self.assertEqual(self.mem.read(0x50000,16),b"!"*16)
        before=self.mem.read(OUT,64)
        self.assertEqual(self.call(1),DISCONNECTED)
        self.assertEqual(self.mem.read(OUT,64),before)
        self.assertEqual(self.device.position,1)
        self.assertEqual(self.call(0,(1<<64)-16),0)
        self.assertEqual(self.mem.read((1<<64)-16,16),packet(1,(0x2000,0,0,0,0,0,0)))
        self.assertEqual(self.call(0,(1<<64)-15),BAD)
        self.assertEqual(input_services(self.device,None)[DLLS[0],GET](0,OUT),BAD)

    def test_seeded_four_slot_projection_ledger(self):
        rng=random.Random(10404)
        connected=[True,False,False,False]
        raw=[[0]*7 for _ in range(4)]
        revisions=[0]*4
        def visible(i):
            return (raw[i][0]&MASK,*raw[i][1:]) if connected[i] else None
        for tick in range(2048):
            self.tick=tick
            i=rng.randrange(4)
            before=visible(i)
            action=rng.randrange(5)
            if action==0:
                connected[i]=bool(rng.randrange(2))
                self.device.connect(i,connected[i])
            elif action==1:
                raw[i][0]=rng.getrandbits(32)
                self.device.apply(i,{"buttons":raw[i][0]})
            elif action==2:
                axis=rng.randrange(1,7)
                raw[i][axis]=rng.randint(0,255) if axis<=2 else rng.randint(-32768,32767)
                self.device.apply(i,{("buttons","lt","rt","lx","ly","rx","ry")[axis]:raw[i][axis]})
            elif action==3:
                self.device.set_dead_zones(i,10,20,30)
            elif connected[i]:
                self.device.set_vibration(i,rng.randrange(65536),rng.randrange(65536))
            if before!=visible(i):
                revisions[i]+=1
            for slot in range(4):
                saved=self.mem.read(OUT,64)
                self.assertEqual(self.call(slot,OUT,DLLS[tick%3]),0 if connected[slot] else DISCONNECTED)
                if connected[slot]:
                    self.assertEqual(self.mem.read(OUT,16),packet(revisions[slot],raw[slot]))
                else:
                    self.assertEqual(self.mem.read(OUT,64),saved)


def guest():
    groups=((DLLS[0],(GET,GET)),(DLLS[1],(GET,)),(DLLS[2],(GET,)),
            ("input.dll",("GetControllerButtons",)),("kernel32.dll",("SetLastError","GetLastError")))
    iats=[0x2200+0x20*i for i in range(len(groups))]
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s); code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(i,slot=0):rel("ff 15",iats[i]+8*slot)
    def save(i):rel("89 05",0x3180+4*i)
    emit("b9 7b 00 00 00");call(4,0)
    # Both IAT entries for the same name and all three DLL aliases.
    for i,(group,slot,index) in enumerate(((0,0,0),(0,1,2),(1,0,0),(2,0,2),(2,0,1))):
        emit("b9");code.extend(struct.pack("<I",index))
        rel("48 8d 15",0x3100+16*i)
        call(group,slot);save(i)
    emit("31 c9");call(3);save(5)
    call(4,1);save(6)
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


class XInputGuestTests(unittest.TestCase):
    def test_all_dll_aliases_duplicate_iats_and_last_error_in_guest(self):
        image=parse_pe(guest())
        script=parse_script("0 0 buttons=0x10001000 lt=40 lx=-32768\n"
                            "0 0 buttons=0x80001000\n"
                            "0 2 connected=1 buttons=b ry=32767 rt=255")
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,win32_threads=True)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,input_device=True,
                              win32_threads=True,input_script=script,backend=backend)
            try:
                cpu.memory.write(IMAGE_BASE+0x3100,b"!"*80)
                cpu.run(1000)
                a=packet(1,(0x1000,40,0,-32768,0,0,0))
                b=packet(1,(0x2000,0,255,0,0,0,32767))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100,80),a+b+a+b+b"!"*16)
                self.assertEqual(struct.unpack("<7I",cpu.memory.read(IMAGE_BASE+0x3180,28)),
                                 (0,0,0,0,DISCONNECTED,0x80001000,123))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()

    def test_cli_preflight_keeps_input_opt_in(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"guest.exe"
            path.write_bytes(guest())
            denied=run_cli("check-pe",str(path),"--win32-threads")
            self.assertNotEqual(denied.returncode,0)
            for command in ("check-pe","run-pe"):
                result=run_cli(command,str(path),"--return-from-entry","--input","--win32-threads")
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
