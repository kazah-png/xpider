"""Bounded virtual key FIFO batches and occupancy, no host input."""
import random
import struct
import unittest
from unittest.mock import patch

from tests.test_xinput_keystroke import record, CODES, DLLS, KEY, ANY, OUT, HIGH
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.input import InputDevice, input_services, input_service_placeholders, parse_script
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

READ, PEEK, STATS = "ReadXInputKeystrokes", "PeekXInputKeystrokes", "GetXInputKeystrokeStats"
NAMES = (PEEK, READ, STATS)
MAX = (1 << 64)-1
SIZE = 32


def stats(fifo, loss, enabled=True):
    return struct.pack("<6IQ",len(fifo),*(sum(r[6]==i for r in fifo) for i in range(4)),int(enabled),loss)


class BatchTests(unittest.TestCase):
    def make(self, script=None):
        self.tick=0; self.d=InputDevice(now=lambda:self.tick,script=script)
        self.m=Memory(); self.m.map(OUT,4096,"rw",b"!"*4096)
        self.api=input_services(self.d,self.m)

    def call(self,name,*args): return self.api["input.dll",name](*args)

    def test_selective_batch_preserves_other_slots_and_peeks(self):
        self.make()
        self.d.apply(0,{"buttons":0x1000});self.d.apply(1,{"connected":1,"buttons":0x2000})
        self.d.apply(0,{"buttons":0x4000});self.d.apply(1,{"buttons":0x8000})
        f=[record(0,0x5800,1),record(1,0x5801,1),record(0,0x5800,2),record(0,0x5802,1),record(1,0x5801,2),record(1,0x5803,1)]
        snapshots=[self.d.packet(i) for i in range(2)]
        self.assertEqual(self.call(STATS,OUT+1,HIGH|SIZE),1);self.assertEqual(self.m.read(OUT+1,SIZE),stats(f,0))
        self.assertEqual(self.call(PEEK,HIGH|0,OUT+65,HIGH|4),3)
        self.assertEqual(self.m.read(OUT+64,34),b"!"+b"".join(f[i] for i in (0,2,3))+b"!"*9)
        self.assertEqual(self.call(READ,0,OUT+128,2),2)
        self.assertEqual(self.m.read(OUT+128,16),f[0]+f[2]);f=[f[i] for i in (1,3,4,5)]
        self.assertEqual(self.api[DLLS[0],KEY](ANY,0,OUT+160),0);self.assertEqual(self.m.read(OUT+160,8),f.pop(0))
        self.assertEqual(self.call(READ,ANY,OUT+192,5),len(f));self.assertEqual(self.m.read(OUT+192,8*len(f)),b"".join(f))
        self.assertEqual(self.call(STATS,OUT+1,SIZE),1);self.assertEqual(self.m.read(OUT+1,SIZE),stats([],0))
        self.assertEqual([self.d.packet(i) for i in range(2)],snapshots)

    def test_repeat_overflow_disconnect_disable_and_saturation(self):
        self.make();self.assertTrue(self.d.configure_xinput_repeat(1,1))
        self.d.apply(0,{"buttons":0x1000});self.d.apply(1,{"connected":1,"buttons":0x2000})
        self.tick=1_000_000;f=[record(0,0x5800,5),record(1,0x5801,5)]*128;loss=2+2_000_000-256
        self.assertEqual(self.call(STATS,OUT,SIZE),1);self.assertEqual(self.m.read(OUT,SIZE),stats(f,loss))
        self.assertEqual(self.call(PEEK,ANY,OUT+64,256),256);self.assertEqual(self.m.read(OUT+64,2048),b"".join(f))
        self.d.connect(0,False);f=f[1::2];self.assertEqual(self.call(READ,0,OUT+64,1),0)
        self.assertEqual(self.call(STATS,OUT,SIZE),1);self.assertEqual(self.m.read(OUT,SIZE),stats(f,loss))
        self.d.xinput_enable(False);self.assertEqual(self.call(STATS,OUT,SIZE),1);self.assertEqual(self.m.read(OUT,SIZE),stats([],loss,False))
        self.d.xinput_enable(True);self.tick=MAX+1_000_000
        self.assertEqual(self.call(STATS,OUT,SIZE),1);self.assertEqual(self.m.read(OUT,SIZE),stats([record(1,0x5801,5)]*256,MAX))

    def test_seeded_interleaved_digital_ledger(self):
        self.make();rng=random.Random(0x5812);fifo=[];loss=0;states=[0]*4;connected=[True,False,False,False]
        mask=sum(1<<n for n in CODES)
        for i in range(2048):
            slot=rng.randrange(4);op=rng.randrange(5)
            if op<3:
                before={k for bit,k in CODES.items() if states[slot]&(1<<bit) and connected[slot]}
                if op==0:
                    connected[slot]=not connected[slot];self.d.connect(slot,connected[slot])
                else:
                    states[slot]=rng.randrange(65536)&mask;self.d.apply(slot,{"buttons":states[slot]})
                after={k for bit,k in CODES.items() if states[slot]&(1<<bit) and connected[slot]}
                if not connected[slot]:fifo=[r for r in fifo if r[6]!=slot]
                else:
                    for changed,flag in ((before-after,2),(after-before,1)):
                        for k in sorted(changed):
                            fifo.append(record(slot,k,flag))
                            if len(fifo)>256:fifo.pop(0);loss+=1
            else:
                selector=ANY if rng.randrange(3)==0 else slot;capacity=rng.randrange(1,18)
                idx=[j for j,r in enumerate(fifo) if selector==ANY or r[6]==selector][:capacity]
                self.m.write(OUT+64,b"!"*(capacity*8+1))
                self.assertEqual(self.call(READ if op==3 else PEEK,selector,OUT+64,capacity),len(idx))
                self.assertEqual(self.m.read(OUT+64,capacity*8+1),b"".join(fifo[j] for j in idx)+b"!"*((capacity-len(idx))*8+1))
                if op==3:
                    for j in reversed(idx):fifo.pop(j)
            self.assertEqual(self.call(STATS,OUT,SIZE),1);self.assertEqual(self.m.read(OUT,SIZE),stats(fifo,loss))

    def test_validation_before_sync_and_rejecting_sink(self):
        self.make(parse_script("5 0 buttons=a\n5 1 connected=1 buttons=b"));self.tick=5
        self.m.map(0x30000,8,"rw",b"!"*8);self.m.map(0x30008,24,"rw",b"!"*24);self.m.map(0x31000,SIZE,"r",b"!"*SIZE)
        with patch.object(self.d,"sync",wraps=self.d.sync) as sync:
            for name in (READ,PEEK):
                for ix in (4,MAX,True,-1,1<<64,[]):self.assertEqual(self.call(name,ix,OUT,1),0)
                for cap in (0,257,True,-1,1<<64,[]):self.assertEqual(self.call(name,ANY,OUT,cap),0)
                for ptr in (0,-1,True,MAX-7,0x30000,0x31000,[]):self.assertEqual(self.call(name,ANY,ptr,2),0)
            for size in (0,31,33,True,-1,1<<64):self.assertEqual(self.call(STATS,OUT,size),0)
            for ptr in (0,-1,True,MAX-7,0x30000,0x31000,[]):self.assertEqual(self.call(STATS,ptr,SIZE),0)
            self.assertEqual(sync.call_count,0);self.assertEqual(self.d.position,0)
            self.assertEqual(self.m.read(OUT,SIZE),b"!"*SIZE)
        def reject(_):raise MemoryFault("test sink failure")
        with self.assertRaises(MemoryFault):self.d.read_xinput_keystrokes(ANY,2,reject)
        self.assertEqual(self.call(STATS,OUT,SIZE),1)
        f=[record(0,0x5800,1),record(1,0x5801,1)];self.assertEqual(self.m.read(OUT,SIZE),stats(f,0))
        self.assertEqual(self.call(READ,ANY,OUT+64,2),2);self.assertEqual(self.m.read(OUT+64,16),b"".join(f))


class GuestTests(unittest.TestCase):
    def test_repeated_named_batches_four_engines(self):
        code=bytearray.fromhex("48 83 ec 28")
        def rel(op,target):
            code.extend(bytes.fromhex(op));code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        def emit(s):code.extend(bytes.fromhex(s))
        for i in range(2):
            # Both copies resolve to one FIFO; peek then drain one selected slot.
            emit("b9 ff 00 00 00");rel("48 8d 15",0x3100+i*32);emit("41 b8 02 00 00 00");rel("ff 15",0x2200+i*0x40);rel("89 05",0x3180+i*12)
            emit("b9 ff 00 00 00");rel("48 8d 15",0x3110+i*32);emit("41 b8 01 00 00 00");rel("ff 15",0x2208+i*0x40);rel("89 05",0x3184+i*12)
            rel("48 8d 0d",0x3140+i*SIZE);emit("ba 20 00 00 00");rel("ff 15",0x2210+i*0x40);rel("89 05",0x3188+i*12)
        emit("48 83 c4 28 31 c0 c3")
        image,_=fixture("input.dll",NAMES,bytes(code))
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        a,b=record(0,0x5800,1),record(1,0x5801,1)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,input_device=True,input_script=parse_script("0 0 buttons=a\n0 1 connected=1 buttons=b"),backend=backend,services=input_service_placeholders())
            try:
                cpu.run(1000)
                self.assertEqual(struct.unpack("<6I",cpu.memory.read(IMAGE_BASE+0x3180,24)),(2,1,1,1,1,1))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100,16),a+b)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3110,8),a)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3120,8),b)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3130,8),b)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3140,SIZE),stats([b],0))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3160,SIZE),stats([],0))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
