"""Digital XInput event records from the existing synthetic controller timeline."""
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
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

DLLS=("xinput1_4.dll","xinput1_3.dll","xinput9_1_0.dll")
KEY="XInputGetKeystroke"
OUT=0x20000
ANY=0xff
HIGH=0xfacebeef00000000
# Independent VK_PAD table indexed by bit number.
CODES={0:0x5810,1:0x5811,2:0x5812,3:0x5813,4:0x5814,5:0x5815,
       6:0x5816,7:0x5817,8:0x5805,9:0x5804,12:0x5800,13:0x5801,
       14:0x5802,15:0x5803}


def record(slot,key,flags):
    return struct.pack("<HHHBB",key,0,flags,slot,0)


class XInputKeystrokeTests(unittest.TestCase):
    def setUp(self):
        self.tick=0
        self.device=InputDevice(now=lambda:self.tick)
        self.mem=Memory();self.mem.map(OUT,64,"rw",b"!"*64)
        self.api=input_services(self.device,self.mem)

    def call(self,slot,dll=DLLS[0],reserved=0,pointer=OUT+1):
        return self.api[dll,KEY](slot,reserved,pointer)

    def read(self,slot,dll=DLLS[0]):
        self.mem.write(OUT,b"!"*64)
        result=self.call(slot,dll)
        data=self.mem.read(OUT,64)
        self.assertEqual(data[:1]+data[9:],b"!"*56)
        return result,data[1:9]

    def test_all_digital_keys_order_and_exact_record(self):
        self.device.apply(0,{"buttons":0xffffffff,"lt":255,"lx":32767})
        for key in sorted(CODES.values()):
            self.assertEqual(self.read(HIGH|0),(0,record(0,key,1)))
        self.assertEqual(self.read(ANY),(4306,b"!"*8))
        raw=self.device.button_events(0);packet=self.device.packet(0)
        self.device.apply(0,{"buttons":0x0c00,"lt":0,"lx":0})
        for key in sorted(CODES.values()):
            self.assertEqual(self.read(ANY,DLLS[1]),(0,record(0,key,2)))
        self.assertEqual(self.read(0),(4306,b"!"*8))
        self.assertEqual(self.device.button_events(0)[:len(raw)],raw)
        self.assertNotEqual(self.device.packet(0),packet)
        self.assertNotIn((DLLS[2],KEY),self.api)
        self.assertNotIn((DLLS[2],KEY),input_service_placeholders())

    def test_wildcard_order_filtered_read_and_disconnect(self):
        self.device.events=parse_script("1 2 connected=1 buttons=b\n1 0 buttons=a\n1 2 buttons=x\n2 1 connected=1 buttons=y\n3 2 connected=0")
        self.tick=2
        self.assertEqual(self.read(0),(0,record(0,0x5800,1)))
        self.assertEqual(self.read(ANY),(0,record(2,0x5801,1)))
        self.assertEqual(self.read(2),(0,record(2,0x5801,2)))
        self.tick=3
        self.assertEqual(self.read(2),(1167,b"!"*8))
        self.assertEqual(self.read(ANY),(0,record(1,0x5803,1)))
        self.assertEqual(self.read(ANY),(4306,b"!"*8))
        self.device.connect(2,True)
        self.assertEqual(self.read(ANY),(0,record(2,0x5802,1)))
        self.device.connect(0,False);self.device.connect(1,False);self.device.connect(2,False)
        self.assertEqual(self.read(ANY),(4306,b"!"*8))

    def test_enable_gate_drops_stale_edges_and_reports_current_on_resume(self):
        self.device.apply(0,{"buttons":0x1000})
        self.device.apply(1,{"connected":1,"buttons":0x2000})
        before=self.device.button_events(0)
        self.api[DLLS[0],"XInputEnable"](0)
        self.assertEqual(self.read(ANY),(4306,b"!"*8))
        self.device.apply(0,{"buttons":0x4000})
        self.device.connect(1,False)
        self.device.apply(2,{"connected":1,"buttons":0x8000})
        self.assertEqual(self.read(0),(4306,b"!"*8))
        self.assertEqual(self.device.button_events(0)[:len(before)],before)
        self.api[DLLS[1],"XInputEnable"](1)
        self.assertEqual(self.read(ANY),(0,record(0,0x5802,1)))
        self.assertEqual(self.read(ANY),(0,record(2,0x5803,1)))
        self.assertEqual(self.read(ANY),(4306,b"!"*8))
        self.api[DLLS[1],"XInputEnable"](1)
        self.assertEqual(self.read(ANY),(4306,b"!"*8))

    def test_invalid_span_and_reserved_dont_advance_or_dequeue(self):
        self.device.events=parse_script("5 0 buttons=a")
        self.tick=5
        self.mem.map(0x40000,7,"rw",b"?"*7)
        self.mem.map(0x50000,8,"r",b"?"*8)
        self.mem.map((1<<64)-8,8,"rw",b"?"*8)
        for slot,reserved,pointer in ((4,0,OUT),(0x100,0,OUT),(True,0,OUT),(0,1,OUT),
                (0,True,OUT),(0,0,0),(0,0,-1),(0,0,True),(0,0,0x40000),
                (0,0,0x50000),(0,0,(1<<64)-7),(0,0,1<<64)):
            self.assertEqual(self.call(slot,reserved=reserved,pointer=pointer),87)
            self.assertEqual(self.device.position,0)
        self.assertEqual(input_services(self.device,None)[DLLS[0],KEY](0,0,OUT),87)
        def fail(_):raise MemoryFault("sink")
        with self.assertRaises(MemoryFault):
            self.device.read_xinput_keystroke(0,fail)
        self.assertEqual(self.device.position,1)
        self.assertEqual(self.call(HIGH|ANY,reserved=HIGH,pointer=(1<<64)-8),0)
        self.assertEqual(self.mem.read((1<<64)-8,8),record(0,0x5800,1))
        self.assertEqual(self.read(0),(4306,b"!"*8))

    def test_seeded_four_slot_queue_ledger_and_overflow(self):
        rng=random.Random(11301);enabled=True;connected=[True,False,False,False]
        masks=[0]*4;queue=[];dropped=0
        def visible(i):
            return {key for bit,key in CODES.items() if masks[i]&(1<<bit)} if enabled and connected[i] else set()
        for tick in range(2048):
            self.tick=tick;i=rng.randrange(4);op=rng.randrange(8)
            before=[visible(j) for j in range(4)]
            if op==0:
                enabled=bool(rng.randrange(2));self.api[DLLS[tick%2],"XInputEnable"](int(enabled))
                if not enabled:queue.clear()
            elif op==1:
                connected[i]=bool(rng.randrange(2));self.device.connect(i,connected[i])
                if not connected[i]:queue=[e for e in queue if e[0]!=i]
            else:
                masks[i]=rng.getrandbits(32);self.device.apply(i,{"buttons":masks[i],"lt":rng.randrange(256)})
            if enabled:
                for j in range(4):
                    if connected[j]:
                        after=visible(j)
                        for flags,keys in ((2,before[j]-after),(1,after-before[j])):
                            queue.extend((j,record(j,key,flags)) for key in sorted(keys))
                if len(queue)>256:
                    dropped+=len(queue)-256;queue=queue[-256:]
            if tick%7==0:
                slot=rng.choice((0,1,2,3,ANY))
                if slot!=ANY and not connected[slot]:
                    expected=(1167,b"!"*8)
                else:
                    at=next((k for k,e in enumerate(queue) if slot==ANY or e[0]==slot),None)
                    expected=(4306,b"!"*8) if at is None else (0,queue.pop(at)[1])
                self.assertEqual(self.read(slot,DLLS[tick%2]),expected)
            self.assertEqual(self.device.xinput_keystrokes_dropped,dropped)
        for _,raw in queue:self.assertEqual(self.read(ANY),(0,raw))
        self.assertEqual(self.read(ANY),(4306,b"!"*8))
        # Deliberately fill the global bounded queue without a reset.
        self.api[DLLS[0],"XInputEnable"](1);self.device.connect(0,True)
        self.device.apply(0,{"buttons":0})
        while self.read(ANY)[0]==0:pass
        dropped=self.device.xinput_keystrokes_dropped
        for n in range(300):self.device.apply(0,{"buttons":0x1000 if n%2==0 else 0})
        self.assertEqual(self.device.xinput_keystrokes_dropped,dropped+44)
        for n in range(256):
            self.assertEqual(self.read(ANY),(0,record(0,0x5800,1 if n%2==0 else 2)))
        self.assertEqual(self.read(ANY),(4306,b"!"*8))


def guest(reduced=False):
    groups=((DLLS[2] if reduced else DLLS[0],(KEY,KEY)),(DLLS[1],(KEY,)),
            ("kernel32.dll",("SetLastError","GetLastError")))
    iats=[0x2200+0x20*i for i in range(len(groups))]
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(i,slot=0):rel("ff 15",iats[i]+8*slot)
    def save(i):rel("89 05",0x3180+4*i)
    emit("b9 7b 00 00 00");call(2)
    for i,(index,group,slot) in enumerate(((0,0,0),(255,1,0),(255,0,1),(255,1,0),(1,0,0))):
        emit("b9");code.extend(struct.pack("<I",index))
        emit("31 d2");rel("4c 8d 05",0x3100+8*i);call(group,slot);save(i)
    call(2,1);save(5);emit("48 83 c4 28 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,20*(len(groups)+1))
    struct.pack_into("<IIIII",data,0x440+20*len(groups),0,0,0,0,0)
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


class XInputKeystrokeGuestTests(unittest.TestCase):
    def test_authored_guest_preflight_and_aliases(self):
        image=parse_pe(guest())
        with self.assertRaises(PEExecutionError):create_pe_cpu(image,win32_threads=True)
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(parse_pe(guest(True)),win32_threads=True,input_device=True)
        script=parse_script("0 2 connected=1 buttons=b\n0 0 buttons=a\n0 0 buttons=x")
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,input_device=True,
                              win32_threads=True,input_script=script,backend=backend)
            try:
                cpu.memory.write(IMAGE_BASE+0x3100,b"!"*40)
                cpu.run(1000)
                data=cpu.memory.read(IMAGE_BASE+0x3100,40)
                self.assertEqual(data,record(0,0x5800,1)+record(2,0x5801,1)+
                                 record(0,0x5800,2)+record(0,0x5802,1)+b"!"*8)
                self.assertEqual(struct.unpack("<6I",cpu.memory.read(IMAGE_BASE+0x3180,24)),
                                 (0,0,0,0,1167,123))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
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
