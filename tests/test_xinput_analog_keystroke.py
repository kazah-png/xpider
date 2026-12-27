"""Synthetic analog VK_PAD edges using fixed raw per-axis thresholds."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import IMAGE_BASE
from tests.test_sse41_extrema import backends
from tests.test_xinput_keystroke import DLLS, KEY, OUT, ANY, CODES, record, guest
from xpider_emu.input import InputDevice, input_services, parse_script
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu

# Independent 3x3 truth table ordered by increasing Y then X.
REGIONS=((7,1,6),(3,None,2),(4,0,5))


def expected_keys(raw):
    b,lt,rt,lx,ly,rx,ry=raw
    keys={key for bit,key in CODES.items() if b&(1<<bit)}
    if lt>=31:keys.add(0x5806)
    if rt>=31:keys.add(0x5807)
    for x,y,t,base in ((lx,ly,7849,0x5820),(rx,ry,8689,0x5830)):
        xi=0 if x<=-t-1 else 2 if x>=t+1 else 1
        yi=0 if y<=-t-1 else 2 if y>=t+1 else 1
        code=REGIONS[yi][xi]
        if code is not None:keys.add(base+code)
    return keys


class AnalogKeystrokeTests(unittest.TestCase):
    def setUp(self):
        self.tick=0
        self.device=InputDevice(now=lambda:self.tick)
        self.mem=Memory();self.mem.map(OUT,64,"rw",b"!"*64)
        self.api=input_services(self.device,self.mem)

    def read(self,slot=ANY,dll=DLLS[0]):
        self.mem.write(OUT,b"!"*64)
        result=self.api[dll,KEY](slot,0,OUT+1)
        data=self.mem.read(OUT,64)
        self.assertEqual(data[:1]+data[9:],b"!"*56)
        return result,data[1:9]

    def drain(self):
        found=[]
        while True:
            status,data=self.read()
            if status==4306:
                self.assertEqual(data,b"!"*8);return found
            self.assertEqual(status,0)
            found.append(data)

    def test_every_stick_region_transition_and_threshold_boundary(self):
        for names,t,base in ((("lx","ly"),7849,0x5820),(("rx","ry"),8689,0x5830)):
            values=(-32768,-t-1,-t,-t+1,0,t-1,t,t+1,32767)
            for x in values:
                for y in values:
                    self.device.apply(0,{names[0]:0,names[1]:0});self.drain()
                    self.device.apply(0,{names[0]:x,names[1]:y})
                    region=REGIONS[0 if y<-t else 2 if y>t else 1][0 if x<-t else 2 if x>t else 1]
                    wanted=[] if region is None else [record(0,base+region,1)]
                    self.assertEqual(self.drain(),wanted,(names,x,y))
            # Every source region to every destination region.
            for xi,x in enumerate((-t-1,0,t+1)):
                for yi,y in enumerate((-t-1,0,t+1)):
                    before=REGIONS[yi][xi]
                    for zi,z in enumerate((-t-1,0,t+1)):
                        for wi,w in enumerate((-t-1,0,t+1)):
                            self.device.apply(0,{names[0]:x,names[1]:y});self.drain()
                            self.device.apply(0,{names[0]:z,names[1]:w})
                            after=REGIONS[wi][zi]
                            want=[]
                            if before!=after:
                                if before is not None:want.append(record(0,base+before,2))
                                if after is not None:want.append(record(0,base+after,1))
                            self.assertEqual(self.drain(),want,(names,x,y,z,w))
            self.device.apply(0,{names[0]:0,names[1]:0});self.drain()

    def test_trigger_threshold_and_order_with_digital_and_diagonal(self):
        for name,key in (("lt",0x5806),("rt",0x5807)):
            for before in (0,29,30,31,32,255):
                for after in (0,29,30,31,32,255):
                    self.device.apply(0,{name:before});self.drain()
                    self.device.apply(0,{name:after})
                    expected=[] if (before>30)==(after>30) else [record(0,key,1 if after>30 else 2)]
                    self.assertEqual(self.drain(),expected)
            self.device.apply(0,{name:0});self.drain()
        self.device.apply(0,{"buttons":0x1000,"lt":31,"rt":255,"lx":-32768,"ly":32767,"rx":32767,"ry":-32768})
        self.assertEqual(self.drain(),[record(0,key,1) for key in (0x5800,0x5806,0x5807,0x5824,0x5836)])
        self.device.apply(0,{"buttons":0x2000,"lt":30,"lx":32767,"ly":0,"rx":0,"ry":32767})
        self.assertEqual(self.drain(),[record(0,key,2) for key in (0x5800,0x5806,0x5824,0x5836)]+
                         [record(0,key,1) for key in (0x5801,0x5822,0x5830)])

    def test_calibration_changes_never_reclassify_raw_key_projection(self):
        self.device.apply(0,{"lt":31,"lx":8000,"ly":-8000})
        self.assertEqual(self.drain(),[record(0,k,1) for k in (0x5806,0x5826)])
        raw=self.device.packet(0);state=self.device.xinput_state(0)
        self.assertTrue(self.device.set_dead_zones(0,20000,20000,100))
        self.assertEqual(self.device.packet(0),raw)
        self.assertEqual(self.device.xinput_state(0),state)
        self.assertEqual(self.drain(),[])
        # Changing a magnitude within the same region advances raw state
        # but not a virtual-key edge.
        self.device.apply(0,{"lt":200,"lx":32767,"ly":-32768})
        self.assertNotEqual(self.device.xinput_state(0),state)
        self.assertEqual(self.drain(),[])
        self.tick=1000000;self.assertEqual(self.drain(),[]) # no key repeat

    def test_enable_reconnect_and_script_order(self):
        self.device.events=parse_script("1 0 lx=8000\n2 0 ly=8000\n3 0 connected=0\n4 0 connected=1 rt=31")
        self.tick=2
        self.assertEqual(self.drain(),[record(0,0x5822,1),record(0,0x5822,2),record(0,0x5825,1)])
        self.api[DLLS[0],"XInputEnable"](0)
        self.tick=4;self.assertEqual(self.drain(),[])
        self.api[DLLS[1],"XInputEnable"](1)
        self.assertEqual(self.drain(),[record(0,0x5807,1),record(0,0x5825,1)])
        self.device.apply(0,{"lx":0,"ly":0,"rt":0})
        self.device.connect(0,False)
        self.assertEqual(self.read(0),(1167,b"!"*8));self.assertEqual(self.drain(),[])
        self.device.connect(0,True)
        self.assertEqual(self.drain(),[])

    def test_seeded_four_slot_analog_and_digital_ledger(self):
        rng=random.Random(11401);enabled=True;connected=[True,False,False,False]
        raw=[(0,)*7 for _ in range(4)];queue=[];lost=0
        def visible(i):return expected_keys(raw[i]) if enabled and connected[i] else set()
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
                raw[i]=(rng.getrandbits(32),rng.choice((0,30,31,255)),
                        rng.choice((0,30,31,255)),*[rng.randint(-32768,32767) for _ in range(4)])
                self.device.apply(i,dict(zip(("buttons","lt","rt","lx","ly","rx","ry"),raw[i])))
            if enabled:
                for j in range(4):
                    if connected[j]:
                        after=visible(j)
                        for flags,keys in ((2,before[j]-after),(1,after-before[j])):
                            queue.extend((j,record(j,key,flags)) for key in sorted(keys))
                if len(queue)>256:
                    lost+=len(queue)-256;queue=queue[-256:]
            if tick%5==0:
                slot=rng.choice((0,1,2,3,ANY))
                if slot!=ANY and not connected[slot]:
                    expected=(1167,b"!"*8)
                else:
                    at=next((k for k,e in enumerate(queue) if slot==ANY or e[0]==slot),None)
                    expected=(4306,b"!"*8) if at is None else (0,queue.pop(at)[1])
                self.assertEqual(self.read(slot,DLLS[tick%2]),expected)
            self.assertEqual(self.device.xinput_keystrokes_dropped,lost)
        self.assertEqual(self.drain(),[event for _,event in queue])

    def test_authored_guest_reads_analog_records_across_aliases(self):
        image=parse_pe(guest())
        script=parse_script("0 2 connected=1 rt=31\n0 0 lx=7850\n0 0 ly=7850")
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,input_device=True,
                              win32_threads=True,input_script=script,backend=backend)
            try:
                cpu.memory.write(IMAGE_BASE+0x3100,b"!"*40)
                cpu.run(1000)
                data=cpu.memory.read(IMAGE_BASE+0x3100,40)
                self.assertEqual(data,record(0,0x5822,1)+record(2,0x5807,1)+
                                 record(0,0x5822,2)+record(0,0x5825,1)+b"!"*8)
                self.assertEqual(struct.unpack("<6I",cpu.memory.read(IMAGE_BASE+0x3180,24)),
                                 (0,0,0,0,1167,123))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
