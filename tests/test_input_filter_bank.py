"""Coordinated configuration of four entirely synthetic controller slots."""
import random
import struct
import unittest
from unittest.mock import patch

from tests.test_input import Clock
from tests.test_input_axis_buttons import OFF, LIMITS
from tests.test_input_button_map import BITS
from tests.test_input_hysteresis import profile, ZERO
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.input import InputDevice, input_services, input_service_placeholders, parse_script
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

SET, GET = "SetControllerFilterBank", "GetControllerFilterBank"
SET5, GET5 = "SetControllerFilterProfileV5", "GetControllerFilterProfileV5"
BUF, OUT = 0x2000, 0x3000
DEFAULT = profile(OFF,ZERO)
SIZE=800


def selected_profile(bit, press=100, release=50):
    return profile(((press,bit),)+OFF[1:],(release,)+ZERO[1:])


class FilterBankTests(unittest.TestCase):
    def make(self,script=None):
        clock=Clock();device=InputDevice(clock,script);memory=Memory()
        memory.map(BUF,SIZE,"rw");memory.map(OUT,SIZE,"rw",b"!"*SIZE)
        api=input_services(device,memory)
        self.assertEqual(set(api),set(input_service_placeholders()))
        return device,clock,memory,lambda name,*args:api["input.dll",name](*args)

    def test_mask_and_exact_configurations_including_disconnected_slots(self):
        d,c,m,call=self.make()
        for mask in range(1,16):
            raw=b"".join(selected_profile(BITS[i],press=mask+1,release=mask//2)
                         for i in range(4))
            previous=m.read(OUT,SIZE)
            if mask==1:previous=DEFAULT*4
            m.write(BUF,raw)
            self.assertEqual(call(SET,mask,BUF,SIZE),1)
            self.assertEqual(call(GET,OUT,SIZE),1)
            self.assertEqual(m.read(OUT,SIZE),
                             b"".join(raw[i*200:(i+1)*200] if mask&(1<<i)
                                      else previous[i*200:(i+1)*200] for i in range(4)))
            for i in range(4):
                self.assertEqual(call(GET5,i,BUF,200),1)
                self.assertEqual(m.read(BUF,200),m.read(OUT+i*200,200))
        # Unselected records need no internal validity; still read all bytes.
        m.write(BUF,selected_profile(0x1000)+b"\xff"*600)
        old=m.read(OUT,SIZE)
        self.assertEqual(call(SET,1,BUF,SIZE),1)
        self.assertEqual(call(GET,OUT,SIZE),1)
        self.assertEqual(m.read(OUT,SIZE),selected_profile(0x1000)+old[200:])

    def test_due_script_before_single_publication_all_selected_configurations_visible(self):
        script=parse_script("1 0 lt=100\n1 1 connected=1 lt=100\n2 0 lt=75\n2 1 lt=75")
        d,c,m,call=self.make(script)
        old=selected_profile(0x1000)*4
        m.write(BUF,old);self.assertEqual(call(SET,15,BUF,SIZE),1)
        new=selected_profile(0x2000,70,40)+selected_profile(0x4000,70,40)+old[400:]
        m.write(BUF,new);c.ticks=2
        self.assertEqual(call(GET,OUT,SIZE),1)
        self.assertEqual(m.read(OUT,SIZE),old);self.assertEqual(d.position,0)
        observed=[];real=d._record_filtered_packet
        def record(index,before,tick):
            if d.position==4:
                observed.append((index,tick,d.axis_button_map(0)[0],d.axis_button_map(1)[0]))
            return real(index,before,tick)
        with patch.object(d,"_sync_to",wraps=d._sync_to) as sync, patch.object(d,"_record_filtered_packet",side_effect=record):
            self.assertEqual(call(SET,3,BUF,SIZE),1)
            self.assertEqual(sync.call_count,1)
        self.assertEqual(observed,[(0,2,(70,0x2000),(70,0x4000)),(1,2,(70,0x2000),(70,0x4000))])
        self.assertEqual(d.filtered_button_events(0),((1,0x1000,0),(2,0x2000,0x1000)))
        self.assertEqual(d.filtered_button_events(1),((1,0x1000,0),(2,0x4000,0x1000)))
        self.assertEqual(d.button_events(0),());self.assertEqual(d.button_events(1),())
        self.assertEqual(call(GET,OUT,SIZE),1);self.assertEqual(m.read(OUT,SIZE),new)
        self.assertEqual(d.axis_button_release_thresholds(2),(50,)+ZERO[1:])

    def test_invalid_last_record_mask_and_spans_do_not_poll_or_publish(self):
        d,c,m,call=self.make(parse_script("1 0 lt=100"))
        valid=selected_profile(0x1000)*4
        # Corrupt each of the seven constituents and reserved field of last selected record.
        corruptions=((0,b"\xff\xff"),(24,b"\xff\xff"),(52,b"\xff"),
                     (58,b"\x01\0"),(60,b"\xff\xff"),(68,b"\xff\xff"),
                     (108,b"\xff\xff\xff\xff"),(180,b"\xff\xff"))
        c.ticks=1
        for offset,raw in corruptions:
            bad=bytearray(valid);bad[600+offset:600+offset+len(raw)]=raw
            m.write(BUF,bad)
            self.assertEqual(call(SET,15,BUF,SIZE),0,(offset,raw))
            self.assertEqual(d.position,0)
        m.write(BUF,valid)
        for mask in (0,-1,16,True,[],1<<32|1):
            self.assertEqual(call(SET,mask,BUF,SIZE),0)
        for size in (0,799,801,True,1<<32|SIZE):
            self.assertEqual(call(SET,1,BUF,size),0)
            self.assertEqual(call(GET,OUT,size),0)
        for ptr in (0,-1,True,(1<<64)-799):
            self.assertEqual(call(SET,1,ptr,SIZE),0)
            self.assertEqual(call(GET,ptr,SIZE),0)
        m.map(0x4000,799,"rw");m.map(0x4000+799,1,"rw")
        m.map(0x5000,SIZE,"r",valid);m.map(0x6000,SIZE,"w")
        self.assertEqual(call(SET,1,0x4000,SIZE),0)
        self.assertEqual(call(GET,0x4000,SIZE),0)
        self.assertEqual(call(SET,1,0x6000,SIZE),0)
        self.assertEqual(call(GET,0x5000,SIZE),0)
        self.assertEqual(d.position,0);self.assertEqual(m.read(OUT,SIZE),b"!"*SIZE)
        self.assertEqual(call(GET,0x6000,SIZE),1)
        m.map((1<<64)-SIZE,SIZE,"rw",valid)
        self.assertEqual(call(GET,(1<<64)-SIZE,SIZE),1)
        self.assertEqual(m.read((1<<64)-SIZE,SIZE),DEFAULT*4)
        self.assertEqual(d.position,0)

    def test_seeded_masks_match_legacy_slots_at_same_tick(self):
        d,c,m,call=self.make();ref,rc,rm,legacy=self.make()
        rng=random.Random(0x42414e4b)
        for step in range(1024):
            c.ticks=rc.ticks=step//3
            slot=rng.randrange(4)
            if step%5==0:
                connected=bool(rng.randrange(2));d.connect(slot,connected);ref.connect(slot,connected)
            elif step%3:
                update={"lt":rng.randrange(256),"rt":rng.randrange(256),"lx":rng.randrange(-32768,32768),"buttons":rng.getrandbits(32)}
                d.apply(slot,update);ref.apply(slot,update)
            else:
                mask=rng.randrange(1,16);profiles=[]
                for i in range(4):
                    routes=tuple(rng.choice(((0,0),(rng.randint(1,limit),rng.choice(BITS))))
                                 for limit in LIMITS)
                    release=tuple(rng.randint(0,p) for p,_ in routes)
                    profiles.append(profile(routes,release))
                m.write(BUF,b"".join(profiles))
                self.assertEqual(call(SET,mask,BUF,SIZE),1)
                for i,raw in enumerate(profiles):
                    if mask&(1<<i):
                        rm.write(BUF,raw);self.assertEqual(legacy(SET5,i,BUF,200),1)
            self.assertEqual(call(GET,OUT,SIZE),1)
            self.assertEqual(legacy(GET,OUT,SIZE),1)
            self.assertEqual(m.read(OUT,SIZE),rm.read(OUT,SIZE))
            for i in range(4):
                self.assertEqual(d.filtered_packet(i),ref.filtered_packet(i))
                self.assertEqual(d.filtered_button_events(i),ref.filtered_button_events(i))
                self.assertEqual(d.filtered_packet_events(i),ref.filtered_packet_events(i))
                self.assertEqual(d.packet(i),ref.packet(i))
                self.assertEqual(d.xinput_state(i),ref.xinput_state(i))

    def test_named_repeated_bank_imports_all_engines(self):
        code=bytearray.fromhex("48 83 ec 28")
        def emit(s):code.extend(bytes.fromhex(s))
        def rel(op,target):
            emit(op);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        def imm(op,value):
            emit(op);code.extend(struct.pack("<I",value))
        for group in range(2):
            imm("b9",15);rel("48 8d 15",0x3400);imm("41 b8",SIZE)
            rel("ff 15",0x2200+group*0x40);rel("89 05",0x3100+group*8)
            rel("48 8d 0d",0x3800+group*0x400);imm("ba",SIZE)
            rel("ff 15",0x2208+group*0x40);rel("89 05",0x3104+group*8)
        emit("48 83 c4 28 31 c0 c3")
        image,_=fixture("input.dll",(SET,GET),bytes(code))
        raw=b"".join(selected_profile(bit) for bit in (0x1000,0x2000,0x4000,0x8000))
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,input_device=True,
                              input_script=parse_script("0 0 lt=100"),backend=backend)
            try:
                cpu.memory.map(IMAGE_BASE+0x3400,SIZE,"r",raw)
                for g in range(2):
                    cpu.memory.map(IMAGE_BASE+0x3800+g*0x400,SIZE,"rw")
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100,16),struct.pack("<4I",1,1,1,1))
                for g in range(2):
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3800+g*0x400,SIZE),raw)
                self.assertEqual(cpu.input.filtered_state(0).buttons,0x1000)
                self.assertEqual(cpu.input.button_events(0),())
                self.assertEqual(len(cpu.input.filtered_button_events(0)),1)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
