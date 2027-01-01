"""Finite virtual motor sequences and checked synthetic guest records."""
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

SET = "SetControllerVibrationSequence"
GET = "GetControllerVibrationSequenceState"
SINGLE = "SetControllerVibration"
TIMED = "SetControllerVibrationFor"
OUT, SRC, SIZE = 0x1200, 0x1400, 48
MAX = 2**64-1


class SequenceTests(unittest.TestCase):
    def make(self, script=""):
        self.clock = Clock()
        self.device = InputDevice(self.clock, parse_script(script))
        self.mem = Memory()
        self.mem.map(0x1000,0x1000,"rw")
        self.api = input_services(self.device,self.mem)
        self.mem.write(OUT,b"!"*SIZE)

    def call(self,name,*args):
        return self.api["input.dll",name](*args)

    def set(self,index,segments):
        self.mem.write(SRC,b"".join(struct.pack("<IHH",*row) for row in segments))
        return self.call(SET,index,SRC,len(segments))

    def observe(self,index):
        self.assertEqual(self.call(GET,index,OUT,SIZE),1)
        return struct.unpack("<3Q2I4H2I",self.mem.read(OUT,SIZE))

    def test_interleaved_boundaries_script_and_snapshot(self):
        self.make("7 1 connected=0\n8 1 connected=1")
        d,c = self.device,self.clock
        d.connect(1)
        self.assertEqual(self.set(0,[(2,5,6),(3,7,8),(2,0,0),(4,9,10)]),1)
        self.assertEqual(self.set(1,[(2,20,30),(1,40,50),(4,60,70),(1,80,90)]),1)
        # Later guest writes do not mutate saved future events.
        self.mem.write(SRC,b"?"*32)
        c.ticks=5
        self.assertEqual(self.observe(0),(5,7,11,2,4,0,0,0,0,3,0))
        self.assertEqual(self.observe(1),(5,7,8,2,4,60,70,60,70,3,0))
        self.assertEqual(d.vibration_schedule(0).deadline,7)
        c.ticks=12
        self.assertEqual(self.observe(0),(12,0,0,0,0,0,0,0,0,2,0))
        self.assertEqual(self.observe(1),(12,0,0,0,0,0,0,0,0,2,0))
        self.assertEqual(d.vibration_events(),((0,0,5,6),(0,1,20,30),(2,0,7,8),
                         (2,1,40,50),(3,1,60,70),(5,0,0,0),(7,0,9,10),
                         (7,1,80,90),(7,1,0,0),(11,0,0,0)))

    def test_disable_and_legacy_replacement(self):
        self.make()
        d,c=self.device,self.clock
        self.assertEqual(self.set(0,[(2,1,2),(4,3,4),(10,5,6)]),1)
        c.ticks=1;d.xinput_enable(False)
        c.ticks=5
        self.assertEqual(self.observe(0),(5,6,16,1,3,3,4,0,0,1,0))
        c.ticks=6;d.xinput_enable(True)
        self.assertEqual(self.observe(0),(6,16,16,2,3,5,6,5,6,3,0))
        self.assertEqual(self.call(TIMED,0,7,8,2),1)
        self.assertEqual(self.observe(0),(6,0,0,0,0,7,8,7,8,2,0))
        self.assertEqual(d.vibration_schedule(0).deadline,8)
        c.ticks=9;self.assertEqual(d.vibration(0),(0,0))
        self.assertEqual(self.set(0,[(1,1,1),(3,2,2)]),1)
        self.assertEqual(self.call(SINGLE,0,8,9),1)
        c.ticks=20
        self.assertEqual(self.observe(0),(20,0,0,0,0,8,9,8,9,2,0))
        self.assertEqual(d.vibration_events(),((0,0,1,2),(1,0,0,0),(6,0,5,6),
                            (6,0,7,8),(8,0,0,0),(9,0,1,1),(9,0,8,9)))

    def test_seeded_four_slot_tick_ledger(self):
        self.make()
        d,c=self.device,self.clock
        rng=random.Random(301014)
        connected=[True,False,False,False]
        enabled=True
        plans=[None]*4
        requested=[(0,0)]*4; effective=[(0,0)]*4
        events=[]
        def emit(tick,i,pair):
            if effective[i]!=pair:
                events.append((tick,i,*pair));effective[i]=pair
        def step(tick):
            # Independent per-tick simulation, not deadline heap selection.
            for i,plan in enumerate(plans):
                if plan is None:continue
                origin,segments=plan
                relative=tick-origin
                offset=0
                for n,left,right in segments:
                    offset+=n
                    if relative<offset:
                        requested[i]=(left,right);break
                else:
                    requested[i]=(0,0);plans[i]=None
                emit(tick,i,requested[i] if enabled else (0,0))
        for _ in range(1024):
            previous=c.ticks;c.ticks+=rng.randrange(1,17)
            for tick in range(previous+1,c.ticks+1):step(tick)
            i=rng.randrange(4);op=rng.randrange(4)
            if op==0:
                connected[i]=not connected[i];d.connect(i,connected[i])
                if not connected[i]:
                    plans[i]=None;requested[i]=(0,0);emit(c.ticks,i,(0,0))
            elif op==1:
                enabled=not enabled;d.xinput_enable(enabled)
                for j in range(4):
                    if connected[j]:emit(c.ticks,j,requested[j] if enabled else (0,0))
            else:
                segments=[(rng.randrange(1,9),rng.randrange(32),rng.randrange(32))
                          for _ in range(rng.randrange(1,33))]
                self.assertEqual(self.set(i,segments),int(connected[i]))
                if connected[i]:
                    plans[i]=(c.ticks,segments);requested[i]=tuple(segments[0][1:])
                    emit(c.ticks,i,requested[i] if enabled else (0,0))
            for j in range(4):
                if not connected[j]:
                    self.assertEqual(self.call(GET,j,OUT,SIZE),0)
                    continue
                plan=plans[j]
                ordinal=count=nxt=end=0
                if plan:
                    origin,seq=plan;count=len(seq);end=origin+sum(t[0] for t in seq)
                    nxt=origin
                    for ordinal,seg in enumerate(seq):
                        nxt+=seg[0]
                        if c.ticks<nxt:break
                self.assertEqual(self.observe(j),(c.ticks,nxt,end,ordinal,count,
                                  *requested[j],*effective[j],int(bool(plan))+2*enabled,0))
        for tick in range(c.ticks+1,c.ticks+300):step(tick)
        c.ticks+=299
        self.assertEqual(d.vibration_events(),tuple(events[-256:]))
        self.assertEqual(d.vibration_event_stats(),(256,len(events)-256))
        observed=[]
        while d.read_vibration_events(31,lambda batch:observed.extend(batch)):pass
        self.assertEqual(tuple(observed),tuple(events[-256:]))

    def test_atomic_validation_exact_spans_and_overflow(self):
        self.make("10 0 buttons=a")
        d,c=self.device,self.clock
        self.assertEqual(self.set(0,[(20,1,2),(5,3,4)]),1)
        c.ticks=10
        self.mem.write(SRC,struct.pack("<IHHIHH",4,1,2,0,3,4))
        self.mem.map(0x3000,8,"r",struct.pack("<IHH",1,2,3))
        self.mem.map(0x3008,8,"r",struct.pack("<IHH",1,2,3))
        self.mem.map(0x4000,48,"r")
        with patch.object(d,"_sync_to",wraps=d._sync_to) as sync:
            for index,pointer,count in ((0,SRC,2),(0,SRC,0),(0,SRC,33),(0,0,1),
                                        (0,0x3000,2),(0,MAX-3,1),(4,SRC,1),(True,SRC,1)):
                self.assertEqual(self.call(SET,index,pointer,count),0)
            for index,pointer,size in ((0,OUT,47),(0,0x4000,SIZE),(0,MAX-2,SIZE),(4,OUT,SIZE)):
                self.assertEqual(self.call(GET,index,pointer,size),0)
            for bad in ([],[(1,2,3),(10_000_001,2,3)],[(1,65536,0)],[(1,2,True)],
                        [(True,1,2)],[(1,2)]):
                self.assertFalse(d.set_vibration_sequence(0,bad))
            self.assertEqual(sync.call_count,0)
            self.assertEqual(d.position,0)
            self.assertEqual(self.mem.read(OUT,SIZE),b"!"*SIZE)
        self.assertEqual(self.observe(0),(10,20,25,0,2,1,2,1,2,3,0))
        c.ticks=MAX-4
        self.assertEqual(self.set(0,[(3,1,2),(2,3,4)]),0)
        self.assertEqual(self.set(0,[(2,1,2),(2,3,4)]),1)
        self.assertEqual(self.observe(0),(MAX-4,MAX-2,MAX,0,2,1,2,1,2,3,0))
        c.ticks=MAX
        self.assertEqual(self.observe(0),(MAX,0,0,0,0,0,0,0,0,2,0))
        self.assertEqual(d.vibration_events()[-1],(MAX,0,0,0))

    def test_maximum_sequence_and_equal_levels(self):
        self.make()
        d,c=self.device,self.clock
        self.assertEqual(self.set(0,[(10_000_000,65535,65535)]*32),1)
        c.ticks=319_999_999
        self.assertEqual(self.observe(0),(c.ticks,320_000_000,320_000_000,31,32,
                                         65535,65535,65535,65535,3,0))
        self.assertEqual(d.vibration_events(),((0,0,65535,65535),))
        c.ticks=320_000_000
        self.assertEqual(self.observe(0),(c.ticks,0,0,0,0,0,0,0,0,2,0))
        self.assertEqual(d.vibration_events(),((0,0,65535,65535),(c.ticks,0,0,0)))

    def test_repeated_named_imports_four_engines(self):
        for name in (SET,GET):self.assertIn(("input.dll",name),input_service_placeholders())
        code=bytearray.fromhex("48 83 ec 28")
        def rel(op,target):
            code.extend(bytes.fromhex(op))
            code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        for i in range(2):
            code.extend(bytes.fromhex("31 c9"))
            rel("48 8d 15",0x3100)
            code.extend(bytes.fromhex("41 b8 02 00 00 00"))
            rel("ff 15",0x2200+0x40*i)
            rel("89 05",0x3180+8*i)
            code.extend(bytes.fromhex("31 c9"))
            rel("48 8d 15",0x3000+48*i)
            code.extend(bytes.fromhex("41 b8 30 00 00 00"))
            rel("ff 15",0x2208+0x40*i)
            rel("89 05",0x3184+8*i)
        code.extend(bytes.fromhex("b9 00 04 00 00 ff c9 75 fc 31 c9"))
        rel("48 8d 15",0x3060)
        code.extend(bytes.fromhex("41 b8 30 00 00 00"))
        rel("ff 15",0x2208)
        rel("89 05",0x3190)
        code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
        image,_=fixture("input.dll",(SET,GET),bytes(code))
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,input_device=True,backend=backend)
            try:
                cpu.memory.write(IMAGE_BASE+0x3100,struct.pack("<IHHIHH",100,1,2,100,3,4))
                cpu.run(10000)
                self.assertEqual(struct.unpack("<5I",cpu.memory.read(IMAGE_BASE+0x3180,20)),(1,1,1,1,1))
                first,second,final=(struct.unpack("<3Q2I4H2I",cpu.memory.read(IMAGE_BASE+0x3000+i*48,48))
                                    for i in range(3))
                self.assertEqual(first[2]-first[1],100)
                self.assertGreater(second[1],first[1])
                self.assertEqual(first[3:],(0,2,1,2,1,2,3,0))
                self.assertEqual(second[3:],first[3:])
                self.assertEqual(final[1:],(0,0,0,0,0,0,0,0,2,0))
                host=cpu.input.vibration_events()
                self.assertEqual(tuple(e[1:] for e in host),((0,1,2),(0,3,4),(0,0,0)))
                self.assertEqual((host[1][0],host[2][0]),(second[1],second[2]))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
