"""Coordinated virtual motors with no physical feedback or host timers."""
import random
import struct
import unittest
from unittest.mock import patch

from tests.test_input import Clock
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.input import InputDevice, input_services, input_service_placeholders, parse_script
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

SET,GET="SetControllerVibrationBank","GetControllerVibrationBank"
SRC,OUT,REQ,SIZE=0x2000,0x3000,32,176
MAX=(1<<64)-1
ZERO=(0,)*10


def pack(rows):
    return b"".join(struct.pack("<IHH",*row) for row in rows)


def unpack(blob):
    return (struct.unpack_from("<QII",blob),tuple(
        struct.unpack_from("<2Q2I4H2I",blob,16+40*i) for i in range(4)))


class VibrationBankTests(unittest.TestCase):
    def make(self,script=""):
        self.c=Clock();self.d=InputDevice(self.c,parse_script(script));self.m=Memory()
        self.m.map(SRC,REQ,"rw");self.m.map(OUT,SIZE,"rw",b"!"*SIZE)
        self.api=input_services(self.d,self.m)
        self.assertEqual(set(self.api),set(input_service_placeholders()))

    def call(self,name,*args):
        return self.api["input.dll",name](*args)

    def set(self,mask,rows):
        self.m.write(SRC,pack(rows))
        return self.call(SET,mask,SRC,REQ)

    def get(self):
        self.assertEqual(self.call(GET,OUT,SIZE),1)
        return unpack(self.m.read(OUT,SIZE))

    def test_group_updates_one_boundary_and_preserves_unselected_sequence(self):
        self.make("2 2 connected=1")
        d,c=self.d,self.c
        d.connect(1)
        self.assertTrue(d.set_vibration_sequence(1,[(3,11,12),(4,13,14)]))
        c.ticks=2
        requests=((8,30,40),(0,0,0),(0,50,60),(0,0,0))
        observed=[];real=d._set_motor_state
        def emit(slot,l,r,tick):
            if (l,r) in ((30,40),(50,60)):
                observed.append((slot,tick,tuple(d._motor_requests)))
            real(slot,l,r,tick)
        with patch.object(d,"_sync_to",wraps=d._sync_to) as sync, patch.object(d,"_set_motor_state",side_effect=emit):
            self.assertEqual(self.set(5,requests),1)
            self.assertEqual(sync.call_count,1)
        want=((30,40),(11,12),(50,60),(0,0))
        self.assertEqual(observed,[(0,2,want),(2,2,want)])
        self.m.write(SRC,b"?"*REQ)
        self.assertEqual(self.get(),((2,7,1),(
            (10,10,0,0,30,40,30,40,1,0),
            (3,7,0,2,11,12,11,12,5,0),
            (0,0,0,0,50,60,50,60,0,0),ZERO)))
        c.ticks=3
        self.assertEqual(self.get()[1][1],(7,7,1,2,13,14,13,14,5,0))
        c.ticks=10
        self.assertEqual(self.get()[1],(ZERO,ZERO,(0,0,0,0,50,60,50,60,0,0),ZERO))
        self.assertEqual(d.vibration_events(),((0,1,11,12),(2,0,30,40),(2,2,50,60),
            (3,1,13,14),(7,1,0,0),(10,0,0,0)))

    def test_disconnect_due_after_sync_does_not_replace_any_slot(self):
        self.make("5 1 connected=0\n8 1 connected=1")
        d,c=self.d,self.c;d.connect(1)
        self.assertEqual(self.set(3,((0,1,2),(0,3,4),(0,0,0),(0,0,0))),1)
        c.ticks=5
        with patch.object(d,"_sync_to",wraps=d._sync_to) as sync:
            self.assertEqual(self.set(3,((3,8,9),(3,10,11),(0,0,0),(0,0,0))),0)
            self.assertEqual(sync.call_count,1)
        self.assertEqual(self.get(),((5,1,1),((0,0,0,0,1,2,1,2,0,0),ZERO,ZERO,ZERO)))
        c.ticks=7;d.xinput_enable(False)
        c.ticks=8
        self.assertEqual(self.set(3,((2,7,8),(0,9,10),(0,0,0),(0,0,0))),1)
        self.assertEqual(self.get(),((8,3,0),(
            (10,10,0,0,7,8,0,0,1,0),(0,0,0,0,9,10,0,0,0,0),ZERO,ZERO)))
        c.ticks=11;d.xinput_enable(True)
        self.assertEqual(self.get(),((11,3,1),(ZERO,(0,0,0,0,9,10,9,10,0,0),ZERO,ZERO)))
        self.assertEqual(d.vibration_events(),((0,0,1,2),(0,1,3,4),(5,1,0,0),
                                               (7,0,0,0),(11,1,9,10)))

    def test_checked_masks_records_spans_and_overflow(self):
        self.make("10 0 buttons=a")
        d,c,m=self.d,self.c,self.m
        for i in range(1,4):d.connect(i)
        c.ticks=10
        good=((2,3,4),)*4
        m.write(SRC,pack(good))
        m.map(0x4000,REQ-1,"r");m.map(0x4000+REQ-1,1,"r")
        m.map(0x5000,SIZE,"r");m.map(0x6000,REQ,"w")
        m.map(MAX-SIZE+1,SIZE,"rw")
        with patch.object(d,"_sync_to",wraps=d._sync_to) as sync:
            for mask,ptr,size in ((0,SRC,REQ),(True,SRC,REQ),(16,SRC,REQ),(15,SRC,31),
                                  (15,0,REQ),(15,0x4000,REQ),(15,0x6000,REQ),
                                  (15,MAX-4,REQ),(15,True,REQ),(1,SRC,REQ)):
                self.assertEqual(self.call(SET,mask,ptr,size),0)
            self.assertEqual(self.set(15,good[:-1]+((10000001,0,0),)),0)
            for ptr,size in ((OUT,SIZE-1),(OUT,SIZE+1),(0,SIZE),(0x5000,SIZE),
                             (MAX-SIZE+2,SIZE),(True,SIZE)):
                self.assertEqual(self.call(GET,ptr,size),0)
            for row in ((True,0,0),(0,65536,0),(-1,0,0),(0,0),None):
                self.assertFalse(d.set_vibration_bank(15,good[:-1]+(row,)))
            c.ticks=MAX-1
            self.assertEqual(self.set(15,good),0)
            c.ticks=MAX+1
            self.assertEqual(self.call(GET,OUT,SIZE),0)
            self.assertEqual(sync.call_count,0)
            self.assertEqual(d.position,0)
            self.assertEqual(m.read(OUT,SIZE),b"!"*SIZE)
        c.ticks=MAX-2
        self.assertEqual(self.set(15,good),1)
        self.assertEqual(self.call(GET,MAX-SIZE+1,SIZE),1)
        self.assertEqual(unpack(m.read(MAX-SIZE+1,SIZE))[0],(MAX-2,15,1))
        c.ticks=MAX
        self.assertEqual(self.get(),((MAX,15,1),(ZERO,)*4))

    def test_seeded_four_slot_ledger_and_event_order(self):
        self.make();d,c=self.d,self.c
        for i in range(1,4):d.connect(i)
        rng=random.Random(30147);requests=[(0,0)]*4;deadlines=[0]*4
        expected=[];effective=[(0,0)]*4;enabled=True
        def edge(t,i,value):
            if effective[i]!=value:
                expected.append((t,i,*value));effective[i]=value
        def advance(a,b):
            for t in range(a+1,b+1):
                for i in range(4):
                    if deadlines[i] and deadlines[i]==t:
                        deadlines[i]=0;requests[i]=(0,0);edge(t,i,(0,0))
        for _ in range(512):
            old=c.ticks;c.ticks+=rng.randrange(1,12);advance(old,c.ticks)
            if rng.randrange(4)==0:
                enabled=not enabled;d.xinput_enable(enabled)
                for i in range(4):edge(c.ticks,i,requests[i] if enabled else (0,0))
            else:
                mask=rng.randrange(1,16)
                rows=tuple((rng.randrange(12),rng.randrange(16),rng.randrange(16))
                           if mask&1<<i else (0,0,0) for i in range(4))
                self.assertEqual(self.set(mask,rows),1)
                for i,(duration,left,right) in enumerate(rows):
                    if mask&1<<i:
                        deadlines[i]=c.ticks+duration if duration else 0
                        requests[i]=(left,right);edge(c.ticks,i,requests[i] if enabled else (0,0))
            before=d.vibration_event_stats()
            with patch.object(d,"_sync_to",wraps=d._sync_to) as sync:
                self.assertEqual(self.get(),((c.ticks,15,int(enabled)),tuple(
                    (deadlines[i],deadlines[i],0,0,*requests[i],*effective[i],int(bool(deadlines[i])),0)
                    for i in range(4))))
                self.assertEqual(sync.call_count,1)
            self.assertEqual(d.vibration_event_stats(),before)
        self.assertEqual(d.vibration_events(),tuple(expected[-256:]))

    def test_named_repeated_bank_imports_four_engines(self):
        code=bytearray.fromhex("48 83 ec 28")
        def emit(s):code.extend(bytes.fromhex(s))
        def rel(op,target):
            emit(op);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        def imm(op,value):
            emit(op);code.extend(struct.pack("<I",value))
        for g in range(2):
            imm("b9",5);rel("48 8d 15",0x3400);imm("41 b8",REQ)
            rel("ff 15",0x2200+0x40*g);rel("89 05",0x3100+g*8)
            rel("48 8d 0d",0x3800+g*0x400);imm("ba",SIZE)
            rel("ff 15",0x2208+0x40*g);rel("89 05",0x3104+g*8)
        emit("48 83 c4 28 31 c0 c3")
        image,_=fixture("input.dll",(SET,GET),bytes(code))
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,input_device=True,
                              input_script=parse_script("0 2 connected=1"),backend=backend)
            try:
                cpu.memory.map(IMAGE_BASE+0x3400,REQ,"r",pack(((1000,3,4),(0,0,0),(0,5,6),(0,0,0))))
                for g in range(2):cpu.memory.map(IMAGE_BASE+0x3800+g*0x400,SIZE,"rw")
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100,16),struct.pack("<4I",1,1,1,1))
                for g in range(2):
                    header,slots=unpack(cpu.memory.read(IMAGE_BASE+0x3800+g*0x400,SIZE))
                    self.assertEqual(header[1:],(5,1))
                    self.assertGreater(slots[0][0],header[0])
                    self.assertEqual(slots[0][2:],(0,0,3,4,3,4,1,0))
                    self.assertEqual(slots[1],ZERO)
                    self.assertEqual(slots[2],(0,0,0,0,5,6,5,6,0,0))
                    self.assertEqual(slots[3],ZERO)
                self.assertEqual(tuple(e[1:] for e in cpu.input.vibration_events()),((0,3,4),(2,5,6)))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
