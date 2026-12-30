"""One-shot virtual motor deadlines, synthetic controller fixtures only."""
import random
import struct
import unittest
from unittest.mock import patch

from pe_loader import parse_pe
from tests.test_input import Clock
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image
from xpider_emu.input import InputDevice, input_services, input_service_placeholders, parse_script
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

TIMED, SNAPSHOT = "SetControllerVibrationFor","GetControllerVibrationSchedule"
SET = "SetControllerVibration"
BATCH = "ReadControllerVibrationEvents"
OUT = 0x20000
SIZE = 32
MAX = (1<<64)-1
HIGH = 0xfacebeef00000000


def record(tick,deadline,requested,effective,enabled):
    flags=int(deadline is not None)+2*enabled
    return struct.pack("<QQ4H2I",tick,deadline or 0,*requested,*effective,flags,0)


class VibrationScheduleTests(unittest.TestCase):
    def make(self,script=""):
        c=Clock();d=InputDevice(c,parse_script(script));m=Memory()
        m.map(OUT,512,"rw",b"!"*512)
        api=input_services(d,m)
        return d,c,m,api,lambda name,*args:api["input.dll",name](*args)

    def test_exact_expiry_order_across_slots_and_script_ties(self):
        d,c,m,api,call=self.make("20 3 connected=0\n20 0 connected=0\n25 0 connected=1")
        for i in range(1,4):d.connect(i)
        raw=d.packet(0);filtered=d.filtered_packet(0)
        self.assertEqual(call(TIMED,0,100,200,20),1)
        self.assertEqual(call(TIMED,1,7,8,10),1)
        self.assertEqual(call(TIMED,2,65535,65534,20),1)
        self.assertEqual(call(SET,3,9,10),1)
        self.assertEqual(d.packet(0),raw);self.assertEqual(d.filtered_packet(0),filtered)
        c.ticks=9
        self.assertEqual(call(SNAPSHOT,1,OUT+1,HIGH|SIZE),1)
        self.assertEqual(m.read(OUT,SIZE+2),b"!"+record(9,10,(7,8),(7,8),True)+b"!")
        c.ticks=1000000
        self.assertEqual(d.sync(),3)
        expected=((0,0,100,200),(0,1,7,8),(0,2,65535,65534),(0,3,9,10),
                  (10,1,0,0),(20,0,0,0),(20,2,0,0),(20,3,0,0))
        self.assertEqual(d.vibration_events(),expected)
        for i in (0,1,2):
            self.assertEqual(call(SNAPSHOT,i,OUT,SIZE),1)
            self.assertEqual(m.read(OUT,SIZE),record(c.ticks,None,(0,0),(0,0),True))
        self.assertIsNone(d.vibration(3))
        self.assertEqual(d.vibration_event_stats(),(len(expected),0))
        self.assertEqual(call(BATCH,OUT,len(expected)),len(expected))
        self.assertEqual(m.read(OUT,16*len(expected)),b"".join(struct.pack("<QIHH",*r) for r in expected))
        self.assertEqual(d.vibration_events(),expected)   # host-side capture is independent

    def test_gate_resume_expiration_retarget_and_ordinary_cancellation(self):
        d,c,m,api,call=self.make()
        toggle=api["xinput1_4.dll","XInputEnable"]
        old_set=api["xinput1_3.dll","XInputSetState"]
        self.assertEqual(call(TIMED,0,1,2,10),1)
        c.ticks=3;toggle(0)
        self.assertEqual(call(SNAPSHOT,0,OUT,SIZE),1)
        self.assertEqual(m.read(OUT,SIZE),record(3,10,(1,2),(0,0),False))
        c.ticks=4;toggle(1)
        self.assertEqual(d.vibration(0),(1,2))
        c.ticks=5;self.assertEqual(call(TIMED,0,1,2,10),1)  # renewal, no transition
        c.ticks=8;toggle(0)
        c.ticks=16;toggle(1)
        self.assertEqual(d.vibration(0),(0,0))
        self.assertEqual(call(SNAPSHOT,0,OUT,SIZE),1)
        self.assertEqual(m.read(OUT,SIZE),record(16,None,(0,0),(0,0),True))
        self.assertEqual(d.vibration_events(),((0,0,1,2),(3,0,0,0),(4,0,1,2),(8,0,0,0)))
        self.assertEqual(call(TIMED,0,3,4,10),1)
        c.ticks=17
        m.write(OUT+64,struct.pack("<HH",3,4))
        self.assertEqual(old_set(0,OUT+64),0)  # same level, cancels deadline
        c.ticks=100
        self.assertEqual(d.vibration(0),(3,4))
        self.assertEqual(call(SNAPSHOT,0,OUT,SIZE),1)
        self.assertEqual(m.read(OUT,SIZE),record(100,None,(3,4),(3,4),True))
        c.ticks=101;toggle(0)
        self.assertEqual(call(TIMED,0,5,6,6),1)  # requested while disabled
        c.ticks=102;toggle(1)
        self.assertEqual(d.vibration(0),(5,6))
        c.ticks=107
        self.assertEqual(call(TIMED,0,5,6,1),1)  # expiry then new request at same tick
        c.ticks=108
        self.assertEqual(d.vibration(0),(0,0))
        self.assertEqual(d.vibration_events()[-3:],((107,0,0,0),(107,0,5,6),(108,0,0,0)))

    def test_disconnect_cancels_timers_and_silent_requests(self):
        d,c,m,api,call=self.make("7 0 connected=0\n8 0 connected=1")
        self.assertEqual(call(TIMED,0,20,30,30),1)
        c.ticks=7
        self.assertEqual(call(SNAPSHOT,0,OUT,SIZE),0)
        self.assertEqual(m.read(OUT,SIZE),b"!"*SIZE)
        c.ticks=8
        self.assertEqual(call(SNAPSHOT,0,OUT,SIZE),1)
        self.assertEqual(m.read(OUT,SIZE),record(8,None,(0,0),(0,0),True))
        self.assertEqual(call(TIMED,0,0,0,5),1)
        self.assertEqual(call(SNAPSHOT,0,OUT,SIZE),1)
        self.assertEqual(m.read(OUT,SIZE),record(8,13,(0,0),(0,0),True))
        c.ticks=40;d.sync()
        self.assertEqual(d.vibration_events(),((0,0,20,30),(7,0,0,0)))
        self.assertEqual(call(SNAPSHOT,0,OUT,SIZE),1)
        self.assertEqual(m.read(OUT,SIZE),record(40,None,(0,0),(0,0),True))

    def test_seeded_four_slot_deadline_and_capture_ledger(self):
        d,c,m,api,call=self.make()
        rng=random.Random(92197)
        connected=[True,False,False,False];enabled=True
        requests=[(0,0)]*4;effective=[(0,0)]*4;deadlines=[None]*4
        ledger=[]
        def emit(tick,i,pair):
            if effective[i]!=pair:
                effective[i]=pair;ledger.append((tick,i,*pair))
        def expire(tick):
            # Independent ledger: process actual due absolute boundaries.
            while True:
                due=[t for t in deadlines if t is not None and t<=tick]
                if not due:return
                first=min(due)
                for i,t in enumerate(deadlines):
                    if t==first:
                        deadlines[i]=None;requests[i]=(0,0);emit(first,i,(0,0))
        for step in range(4096):
            c.ticks+=rng.randrange(16)
            expire(c.ticks)
            i=rng.randrange(4);op=rng.randrange(5)
            if op==0:
                enabled=bool(rng.randrange(2));d.xinput_enable(enabled)
                for j in range(4):
                    if connected[j]:emit(c.ticks,j,requests[j] if enabled else (0,0))
            elif op==1:
                connected[i]=bool(rng.randrange(2));d.connect(i,connected[i])
                if not connected[i]:
                    requests[i]=(0,0);deadlines[i]=None;emit(c.ticks,i,(0,0))
            elif op==2:
                pair=(rng.randrange(65536),rng.randrange(65536))
                duration=rng.randrange(1,100)
                self.assertEqual(call(TIMED,i,*pair,duration),int(connected[i]))
                if connected[i]:
                    requests[i]=pair;deadlines[i]=c.ticks+duration
                    if enabled:emit(c.ticks,i,pair)
            elif op==3:
                pair=requests[i] if rng.randrange(3)==0 else (rng.randrange(65536),rng.randrange(65536))
                self.assertEqual(call(SET,i,*pair),int(connected[i]))
                if connected[i]:
                    requests[i]=pair;deadlines[i]=None
                    if enabled:emit(c.ticks,i,pair)
            else:
                d.sync()
            for j in range(4):
                if connected[j]:
                    self.assertEqual(call(SNAPSHOT,j,OUT,SIZE),1)
                    self.assertEqual(m.read(OUT,SIZE),record(c.ticks,deadlines[j],requests[j],effective[j],enabled))
                else:self.assertEqual(call(SNAPSHOT,j,OUT,SIZE),0)
                self.assertEqual(d.vibration(j),effective[j] if connected[j] else None)
        c.ticks+=100;expire(c.ticks);d.sync()
        retained=tuple(ledger[-256:])
        self.assertEqual(d.vibration_events(),retained)
        self.assertGreater(len(ledger),256)
        self.assertEqual(d.vibration_event_stats(),(256,len(ledger)-256))
        observed=[]
        while d.read_vibration_events(31,lambda batch:observed.extend(batch)):
            pass
        self.assertEqual(tuple(observed),retained)
        self.assertEqual(d.vibration_events(),retained)

    def test_checked_arguments_span_no_poll_and_qword_deadline(self):
        d,c,m,api,call=self.make("10 0 buttons=a")
        c.ticks=10
        m.map(0x40000,16,"rw",b"!"*16);m.map(0x40010,16,"rw",b"!"*16)
        m.map(0x41000,32,"r",b"!"*32)
        with patch.object(d,"_sync_to",wraps=d._sync_to) as sync:
            for index in (4,-1,True,MAX,[]):
                self.assertEqual(call(TIMED,index,1,2,1),0)
                self.assertEqual(call(SNAPSHOT,index,OUT,SIZE),0)
            for value in (65536,-1,True,MAX,[]):
                self.assertEqual(call(TIMED,0,value,1,1),0)
                self.assertEqual(call(TIMED,0,1,value,1),0)
            for duration in (0,-1,True,MAX,10_000_001,[],None):
                self.assertEqual(call(TIMED,0,1,2,duration),0)
            for pointer in (0,True,MAX-15,0x40000,0x41000,[]):
                self.assertEqual(call(SNAPSHOT,0,pointer,SIZE),0)
            for size in (0,31,33,True,-1,1<<64,[]):
                self.assertEqual(call(SNAPSHOT,0,OUT,size),0)
            self.assertEqual(sync.call_count,0)
            self.assertEqual(d.position,0)
            self.assertEqual(m.read(OUT,SIZE),b"!"*SIZE)
            self.assertEqual(call(TIMED,0,7,8,1),1)
            self.assertEqual(sync.call_count,1)
        self.assertEqual(d.position,1)
        self.assertEqual(d.state(0).buttons,0x1000)
        c.ticks=MAX-5
        self.assertEqual(call(TIMED,0,9,10,6),0)
        self.assertEqual(call(TIMED,0,9,10,5),1)
        self.assertEqual(call(SNAPSHOT,0,OUT,SIZE),1)
        self.assertEqual(m.read(OUT,SIZE),record(MAX-5,MAX,(9,10),(9,10),True))
        top=(1<<64)-SIZE
        m.map(top,SIZE,"rw")
        c.ticks=MAX
        self.assertEqual(call(SNAPSHOT,0,top,SIZE),1)
        self.assertEqual(m.read(top,SIZE),record(MAX,None,(0,0),(0,0),True))
        self.assertEqual(d.vibration_events()[-1],(MAX,0,0,0))


def guest():
    names=(TIMED,SNAPSHOT,SET,BATCH)
    iat={name:0x2200+i*8 for i,name in enumerate(names)}
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(name):rel("ff 15",iat[name])
    def save(i):rel("89 05",0x3180+4*i)
    def imm(prefix,value):emit(prefix+" "+struct.pack("<I",value).hex())
    def start(duration):
        emit("31 c9");imm("ba",0x1234);imm("41 b8",0x5678)
        imm("41 b9",duration);call(TIMED)
    def snapshot(addr):
        emit("31 c9");rel("48 8d 15",addr);imm("41 b8",SIZE);call(SNAPSHOT)
    start(100);save(0);snapshot(0x3000);save(1)
    emit("b9 00 04 00 00 ff c9 75 fc")
    snapshot(0x3020);save(2)
    start(100);save(3)
    emit("31 c9");imm("ba",1);imm("41 b8",2);call(SET);save(4)
    emit("b9 00 04 00 00 ff c9 75 fc")
    snapshot(0x3040);save(5)
    rel("48 8d 0d",0x3080);imm("ba",8);call(BATCH);save(6)
    emit("48 83 c4 28 31 c0 c3")
    assert len(code)<=0x200
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2100,0,0,0x2300,0x2200)
    struct.pack_into("<IIIII",data,0x454,0,0,0,0,0)
    data[0x700:0x70a]=b"input.dll\0"
    for i,name in enumerate(names):
        rva=0x2340+0x40*i
        struct.pack_into("<Q",data,0x500+i*8,rva)
        struct.pack_into("<Q",data,0x600+i*8,rva)
        raw=b"\0\0"+name.encode()+b"\0"
        at=0x400+rva-0x2000
        data[at:at+len(raw)]=raw
    return parse_pe(data)


class VibrationScheduleGuestTests(unittest.TestCase):
    def test_named_timed_imports_and_event_records_all_engines(self):
        image=guest()
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        for name in (TIMED,SNAPSHOT):self.assertIn(("input.dll",name),input_service_placeholders())
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,input_device=True,backend=backend)
            try:
                cpu.run(10000);base=image.image_base
                self.assertEqual(struct.unpack("<7I",cpu.memory.read(base+0x3180,28)),
                                 (1,1,1,1,1,1,4))
                a,b,c=(struct.unpack("<QQ4H2I",cpu.memory.read(base+offset,SIZE))
                       for offset in (0x3000,0x3020,0x3040))
                host=cpu.input.vibration_events()
                self.assertEqual(a[1],host[0][0]+100)
                self.assertEqual(a[2:],(0x1234,0x5678,0x1234,0x5678,3,0))
                self.assertEqual(host[1],(a[1],0,0,0))
                self.assertGreaterEqual(b[0],a[1]);self.assertEqual(b[1:],(0,0,0,0,0,2,0))
                self.assertEqual(c[1:],(0,1,2,1,2,2,0))
                self.assertEqual(tuple(v[1:] for v in host),((0,0x1234,0x5678),(0,0,0),(0,0x1234,0x5678),(0,1,2)))
                self.assertEqual(cpu.memory.read(base+0x3080,64),b"".join(struct.pack("<QIHH",*v) for v in host))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
