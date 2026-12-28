"""Opt-in synthetic key-repeat timing, entirely within the virtual device."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_sse41_extrema import backends
from tests.test_xinput_keystroke import record, CODES, DLLS, KEY, ANY, OUT, HIGH
from xpider_emu.input import InputDevice, input_services, input_service_placeholders, parse_script
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

SET="SetXInputKeyRepeat"
GET="GetXInputKeyRepeat"
U64=(1<<64)-1


def drain(d):
    records=[]
    while d.read_xinput_keystroke(ANY, records.append)==0:
        pass
    return records


class RepeatTests(unittest.TestCase):
    def make(self,script=None):
        self.tick=0
        self.d=InputDevice(now=lambda:self.tick,script=script)
        self.m=Memory();self.m.map(OUT,64,"rw",b"!"*64)
        self.api=input_services(self.d,self.m)

    def test_exact_script_boundary_and_cross_slot_order(self):
        self.make(parse_script("0 0 buttons=a\n3 0 buttons=b\n4 1 connected=1 buttons=x\n"
                               "8 0 buttons=0\n8 1 buttons=y"))
        self.assertTrue(self.d.configure_xinput_repeat(3,2))
        self.tick=8
        self.assertEqual(drain(self.d),[
            record(0,0x5800,1),record(0,0x5800,2),record(0,0x5801,1),
            record(1,0x5802,1),record(0,0x5801,5),record(1,0x5802,5),
            record(0,0x5801,2),record(1,0x5802,2),record(1,0x5803,1)])
        self.tick=10;self.assertEqual(drain(self.d),[])
        self.tick=11;self.assertEqual(drain(self.d),[record(1,0x5803,5)])
        self.tick=15;self.assertEqual(drain(self.d),[record(1,0x5803,5)]*2)

    def test_repeat_only_changes_keystroke_queue_and_restarts_on_enable(self):
        self.make()
        self.assertTrue(self.d.configure_xinput_repeat(4,3))
        self.d.apply(0,{"buttons":0x1000,"lt":31,"lx":7849+1})
        expected=[0x5800,0x5806,0x5822]
        self.assertEqual(drain(self.d),[record(0,k,1) for k in expected])
        raw=self.d.packet(0);filtered=self.d.filtered_packet(0)
        state=self.d.xinput_state(0);edges=self.d.button_events(0)
        self.tick=4;self.assertEqual(drain(self.d),[record(0,k,5) for k in expected])
        self.assertEqual((self.d.packet(0),self.d.filtered_packet(0),
                          self.d.xinput_state(0),self.d.button_events(0)),(raw,filtered,state,edges))
        self.tick=5
        self.d.apply(0,{"lt":255,"lx":32767}) # same key regions
        self.tick=7;self.assertEqual(drain(self.d),[record(0,k,5) for k in expected])
        self.tick=8;self.d.xinput_enable(False)
        self.tick=50;self.assertEqual(drain(self.d),[])
        self.d.xinput_enable(True)
        self.assertEqual(drain(self.d),[record(0,k,1) for k in expected])
        self.tick=53;self.assertEqual(drain(self.d),[])
        self.tick=54;self.assertEqual(drain(self.d),[record(0,k,5) for k in expected])
        self.d.connect(0,False);self.tick=80
        self.assertEqual(drain(self.d),[])
        self.d.connect(0,True)
        self.assertEqual(drain(self.d),[record(0,k,1) for k in expected])
        self.tick=84;self.assertEqual(drain(self.d),[record(0,k,5) for k in expected])

    def test_bounded_bulk_repeat_tail_loss_and_backward_clock(self):
        self.make()
        self.assertTrue(self.d.configure_xinput_repeat(1,1))
        self.d.apply(0,{"buttons":0x1000})
        self.d.apply(1,{"connected":1,"buttons":0x2000})
        self.tick=1_000_000
        # Both keys repeat on each tick, and the two initial presses are
        # older than every retained repeat.
        self.d.sync()
        self.assertEqual(self.d.xinput_keystrokes_dropped,2+2_000_000-256)
        self.assertEqual(drain(self.d),[record(0,0x5800,5),record(1,0x5801,5)]*128)
        self.tick-=900_000;self.assertEqual(drain(self.d),[])
        self.tick=1_000_001
        self.assertEqual(drain(self.d),[record(0,0x5800,5),record(1,0x5801,5)])
        self.tick=U64+500
        self.d.sync()
        self.assertEqual(self.d.xinput_keystrokes_dropped,U64)
        self.assertEqual(drain(self.d),[record(0,0x5800,5),record(1,0x5801,5)]*128)
        self.tick+=1;self.assertEqual(drain(self.d),[record(0,0x5800,5),record(1,0x5801,5)])

    def test_seeded_script_against_independent_tick_ledger(self):
        rng=random.Random(0x5810)
        events=[]
        for _ in range(2048):
            t=rng.randrange(4096);slot=rng.randrange(4)
            if rng.randrange(6)==0:
                change={"connected":rng.randrange(2)}
            else:
                change={"buttons":rng.randrange(0,1<<16)&0xf30f}
            events.append((t,slot,change))
        events.sort(key=lambda e:e[0])
        self.make(events)
        self.assertTrue(self.d.configure_xinput_repeat(3,7))
        masks=[0]*4;connected=[True,False,False,False]
        due={};fifo=[];loss=0;cursor=0
        def append(item):
            nonlocal loss
            fifo.append(item)
            if len(fifo)>256:loss+=1;fifo.pop(0)
        def keys(slot):
            return {k for bit,k in CODES.items() if masks[slot]&(1<<bit)} if connected[slot] else set()
        for tick in range(4100):
            while cursor<len(events) and events[cursor][0]==tick:
                _,slot,ch=events[cursor];cursor+=1
                before=keys(slot)
                if "buttons" in ch:masks[slot]=ch["buttons"]
                if "connected" in ch:connected[slot]=bool(ch["connected"])
                after=keys(slot)
                if not connected[slot]:
                    fifo=[r for r in fifo if r[6]!=slot]
                    due={k:v for k,v in due.items() if k[0]!=slot}
                else:
                    for key in sorted(before-after):
                        append(record(slot,key,2));due.pop((slot,key),None)
                    for key in sorted(after-before):
                        append(record(slot,key,1));due[slot,key]=tick+3
            for slot,key in sorted(k for k,t in due.items() if t==tick):
                append(record(slot,key,5));due[slot,key]=tick+7
            if tick%113==0 or tick==4099:
                self.tick=tick
                self.d.sync()
                self.assertEqual(self.d.xinput_keystrokes_dropped,loss)
                self.assertEqual(drain(self.d),fifo)
                fifo=[]

    def test_config_abi_validation_and_nonconsuming_reads(self):
        self.make(parse_script("10 0 buttons=a"))
        set_repeat=self.api["input.dll",SET]
        get_repeat=self.api["input.dll",GET]
        self.assertIn(("input.dll",SET),input_service_placeholders())
        self.assertIn(("input.dll",GET),input_service_placeholders())
        self.tick=10
        for a,b in ((1,0),(0,1),(10000001,1),(1,10000001),(True,1),(-1,1),(1,-1)):
            self.assertEqual(set_repeat(a,b),0)
            self.assertEqual(self.d.position,0)
        for p in (0,-1,True,OUT+57,1<<64):
            self.assertEqual(get_repeat(p),0)
            self.assertEqual(self.d.position,0)
        self.assertEqual(get_repeat(OUT+1),1)
        self.assertEqual(self.m.read(OUT,10),b"!"+bytes(8)+b"!")
        self.assertEqual(self.d.position,0)
        self.assertEqual(set_repeat(HIGH|2,HIGH|4),1)
        self.assertEqual(self.d.position,1)
        self.assertEqual(drain(self.d),[record(0,0x5800,1)])
        self.tick=11;self.assertEqual(set_repeat(2,4),1) # no phase reset
        self.tick=12;self.assertEqual(drain(self.d),[record(0,0x5800,5)])
        self.tick=13;self.assertEqual(set_repeat(3,4),1) # restart delay
        self.tick=15;self.assertEqual(drain(self.d),[])
        self.tick=16
        self.assertEqual(self.api[DLLS[0],KEY](0,0,OUT+57),87)
        self.assertEqual(self.d._xinput_repeat_due[0,0x5800],16)
        self.assertEqual(drain(self.d),[record(0,0x5800,5)])
        self.assertEqual(set_repeat(0,0),1)
        self.tick=999;self.assertEqual(drain(self.d),[])

    def test_authored_guest_reads_repeats_all_backends(self):
        image=parse_pe(guest())
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,input_device=True,
                              input_script=parse_script("0 0 buttons=a"),backend=backend)
            try:
                cpu.run(1000)
                data=cpu.memory.read(IMAGE_BASE+0x3100,32)
                self.assertEqual(data,struct.pack("<II",10,10)+record(0,0x5800,1)+record(0,0x5800,5)*2)
                self.assertEqual(struct.unpack("<5I",cpu.memory.read(IMAGE_BASE+0x3180,20)),(1,1,0,0,0))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()


def guest():
    groups=(("input.dll",(SET,GET)),(DLLS[0],(KEY,KEY)),(DLLS[1],(KEY,)))
    iats=[0x2200+0x20*i for i in range(len(groups))]
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(i,slot=0):rel("ff 15",iats[i]+8*slot)
    def save(i):rel("89 05",0x3180+4*i)
    emit("b9 0a 00 00 00 ba 0a 00 00 00");call(0);save(0)
    rel("48 8d 0d",0x3100);call(0,1);save(1)
    emit("b9 20 00 00 00 ff c9 75 fc")
    for i,(group,slot) in enumerate(((1,0),(2,0),(1,1))):
        emit("31 c9 31 d2");rel("4c 8d 05",0x3108+8*i);call(group,slot);save(2+i)
    emit("48 83 c4 28 31 c0 c3")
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
