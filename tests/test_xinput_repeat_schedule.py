"""Checked observation of synthetic held-key deadlines without consuming events."""
import struct
import random
import unittest
from unittest.mock import patch

from tests.test_input import Clock
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from tests.test_xinput_repeat import drain, record
from xpider_emu.input import InputDevice, input_services, input_service_placeholders, parse_script
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

GET = "GetXInputRepeatSchedule"
SET = "SetXInputKeyRepeat"
SIZE = 24 + 72 * 16
OUT = 0x3000
U64 = (1 << 64) - 1


def decode(data):
    header = struct.unpack_from("<Q4I", data)
    entries = [struct.unpack_from("<IHHQ", data, 24 + i*16)
               for i in range(header[3])]
    assert not any(data[24+len(entries)*16:])
    return header, entries


class RepeatScheduleTests(unittest.TestCase):
    def make(self, script=""):
        self.c = Clock()
        self.d = InputDevice(self.c, parse_script(script))
        self.m = Memory()
        self.m.map(OUT, SIZE+2, "rw", b"!"*(SIZE+2))
        self.api = input_services(self.d, self.m)
        self.get = self.api["input.dll", GET]
        self.assertIn(("input.dll", GET), input_service_placeholders())

    def observe(self):
        self.assertEqual(self.get(OUT+1, SIZE), 1)
        self.assertEqual(self.m.read(OUT, 1), b"!")
        self.assertEqual(self.m.read(OUT+SIZE+1, 1), b"!")
        return decode(self.m.read(OUT+1, SIZE))

    def test_exact_deadlines_and_nondestructive_snapshot(self):
        self.make("2 1 connected=1 buttons=b\n5 0 buttons=x\n8 1 connected=0")
        self.assertEqual(self.observe(), ((0,0,0,0,1), []))
        self.assertTrue(self.d.configure_xinput_repeat(3,4))
        self.d.apply(0, {"buttons":0x1000})
        self.c.ticks=4
        with patch.object(self.d,"_sync_to",wraps=self.d._sync_to) as sync:
            self.assertEqual(self.observe(), ((4,3,4,2,1),
                [(0,0x5800,0,7),(1,0x5801,0,5)]))
            self.assertEqual(sync.call_count,1)
        self.assertEqual(self.observe(), ((4,3,4,2,1),
                [(0,0x5800,0,7),(1,0x5801,0,5)]))
        self.assertEqual(drain(self.d), [record(0,0x5800,1), record(1,0x5801,1),
                                        record(0,0x5800,5)])
        self.c.ticks=8
        self.assertEqual(self.observe(), ((8,3,4,1,1),[(0,0x5802,0,12)]))
        self.d.xinput_enable(False)
        self.assertEqual(self.observe(), ((8,3,4,0,0),[]))
        self.d.xinput_enable(True)
        self.assertEqual(self.observe(), ((8,3,4,1,1),[(0,0x5802,0,11)]))

    def test_maximum_four_slot_records_and_sorted_keys(self):
        self.make()
        self.assertTrue(self.d.configure_xinput_repeat(1,2))
        for i in range(4):
            self.d.apply(i, {"connected":1,"buttons":0xffff,"lt":255,"rt":255,
                             "lx":32767,"ly":32767,"rx":-32768,"ry":-32768})
        head, entries=self.observe()
        self.assertEqual(head,(0,1,2,72,1))
        self.assertEqual(entries,sorted(entries))
        self.assertEqual([sum(row[0]==i for row in entries) for i in range(4)],[18]*4)
        self.assertTrue(all(row[2:]==(0,1) for row in entries))
        self.c.ticks=3
        self.assertEqual([row[3] for row in self.observe()[1]],[5]*72)
        self.d.configure_xinput_repeat(0,0)
        self.assertEqual(self.observe(),((3,0,0,0,1),[]))

    def test_seeded_four_slot_deadline_ledger(self):
        self.make()
        rng = random.Random(0x5812)
        keys = (0x5800,0x5801,0x5802,0x5803)
        held = [0]*4
        connected = [True,False,False,False]
        due = {}
        delay, period = 3, 5
        self.d.configure_xinput_repeat(delay,period)
        for _ in range(256):
            self.c.ticks += rng.randrange(0,21)
            now=self.c.ticks
            for k, deadline in list(due.items()):
                if deadline <= now:
                    due[k] = deadline + (1+(now-deadline)//period)*period
            slot=rng.randrange(4)
            before={keys[i] for i in range(4) if connected[slot] and held[slot]&1<<i}
            mask=rng.randrange(16)
            connected[slot]=bool(rng.randrange(3))
            held[slot]=mask
            after={keys[i] for i in range(4) if connected[slot] and mask&1<<i}
            self.d.apply(slot,{"connected":int(connected[slot]),"buttons":mask<<12})
            for k in before-after:due.pop((slot,k),None)
            for k in after-before:due[slot,k]=now+delay
            if rng.randrange(7)==0:
                new_delay,new_period=rng.randrange(1,8),rng.randrange(1,8)
                self.assertTrue(self.d.configure_xinput_repeat(new_delay,new_period))
                if (new_delay,new_period)!=(delay,period):
                    delay,period=new_delay,new_period
                    due={(j,keys[i]):now+delay for j in range(4)
                         for i in range(4) if connected[j] and held[j]&1<<i}
            self.assertEqual(self.observe(), ((now,delay,period,len(due),1),
                [(slot,key,0,deadline) for (slot,key),deadline in sorted(due.items())]))

    def test_invalid_span_and_unrepresentable_deadline(self):
        self.make("10 0 buttons=a")
        self.c.ticks=10
        with patch.object(self.d,"_sync_to",wraps=self.d._sync_to) as sync:
            for ptr,size in ((0,SIZE),(True,SIZE),(OUT,SIZE-1),(OUT,SIZE+1),
                             (OUT+3,SIZE),(U64-SIZE+2,SIZE),(OUT,-1)):
                self.assertEqual(self.get(ptr,size),0)
            self.assertEqual(sync.call_count,0)
        self.assertEqual(self.d.position,0)
        self.assertEqual(self.m.read(OUT,SIZE+2),b"!"*(SIZE+2))
        self.d.configure_xinput_repeat(10,10)
        self.c.ticks=U64
        self.assertEqual(self.get(OUT,SIZE),0)
        self.assertEqual(self.m.read(OUT,SIZE+2),b"!"*(SIZE+2))
        self.c.ticks=U64+1
        self.assertEqual(self.get(OUT,SIZE),0)

    def test_repeated_named_imports_four_engines(self):
        code=bytearray.fromhex("48 83 ec 28")
        def emit(s):code.extend(bytes.fromhex(s))
        def rel(op,target):
            emit(op);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        def imm(op,value):
            emit(op);code.extend(struct.pack("<I",value))
        for g in range(2):
            imm("b9",10000);imm("ba",10000)
            rel("ff 15",0x2200+0x40*g);rel("89 05",0x3100+g*8)
            rel("48 8d 0d",0x4000+g*0x800);imm("ba",SIZE)
            rel("ff 15",0x2208+0x40*g);rel("89 05",0x3104+g*8)
        emit("48 83 c4 28 31 c0 c3")
        image,_=fixture("input.dll",(SET,GET),bytes(code))
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,input_device=True,
                              input_script=parse_script("0 0 buttons=a"),backend=backend)
            try:
                for g in range(2):cpu.memory.map(IMAGE_BASE+0x4000+g*0x800,SIZE,"rw")
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100,16),struct.pack("<4I",1,1,1,1))
                first,second=[decode(cpu.memory.read(IMAGE_BASE+0x4000+g*0x800,SIZE))
                              for g in range(2)]
                for header,entries in (first,second):
                    self.assertEqual(header[1:],(10000,10000,1,1))
                    self.assertEqual(entries[0][:3],(0,0x5800,0))
                    self.assertGreater(entries[0][3],header[0])
                self.assertEqual(first[1],second[1])
                self.assertEqual(drain(cpu.input),[record(0,0x5800,1)])
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
