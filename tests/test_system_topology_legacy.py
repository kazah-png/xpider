"""Checked legacy and NUMA projections of the fixed guest topology."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_sse41_extrema import backends
from xpider_emu.heap import GuestHeap, memory_services, memory_service_placeholders
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

OUT = 0x51000000
LENGTH = OUT+512
CURRENT = 0xffffffffffffffff
HIGH = 0xfacebeef00000000
LEGACY = "GetLogicalProcessorInformation"
GROUP = "GetProcessGroupAffinity"
HIGHEST = "GetNumaHighestNodeNumber"
MASK = "GetNumaNodeProcessorMask"
MASK_EX = "GetNumaNodeProcessorMaskEx"
NODE = "GetNumaProcessorNode"
NODE_EX = "GetNumaProcessorNodeEx"
NAMES = (LEGACY, GROUP, HIGHEST, MASK, MASK_EX, NODE, NODE_EX)
# x64 ABI: mask, relationship, 4-byte alignment pad, 16-byte union.
RECORD = b"".join(struct.pack("<QI", 1, relation)+bytes(20) for relation in (0, 1, 3))
AFFINITY = b"\x01"+bytes(15)


class LegacyTopologyTests(unittest.TestCase):
    def setUp(self):
        self.mem = Memory()
        self.mem.map(OUT, 1024, "rw", b"!"*1024)
        self.errors = [42]
        self.api = memory_services(GuestHeap(self.mem), set_last_error=self.errors.append)

    def call(self, name, *args):
        return self.api["kernel32.dll", name](*args)

    def test_exact_legacy_record_and_byte_size_queries(self):
        for capacity in (0, 1, 32, 95, 96, 97, 0xffffffff):
            self.mem.write(LENGTH, struct.pack("<I",capacity))
            before = self.mem.read(OUT, 512)
            prior = self.errors[:]
            enough = capacity >= 96
            self.assertEqual(self.call(LEGACY, OUT+3 if capacity else 0, LENGTH), int(enough))
            self.assertEqual(self.mem.read(LENGTH, 4), struct.pack("<I",96))
            self.assertEqual(self.mem.read(OUT,512),
                             before[:3]+RECORD+before[99:] if enough else before)
            self.assertEqual(self.errors, prior if enough else prior+[122])
        # Every legacy relationship agrees with the existing Ex record.
        for i, relation in enumerate((0,1,3)):
            self.mem.write(LENGTH, struct.pack("<I",48))
            self.assertEqual(self.call("GetLogicalProcessorInformationEx", relation, OUT+128, LENGTH),1)
            raw = self.mem.read(OUT+128,48)
            self.assertEqual(struct.unpack_from("<I", raw)[0], relation)
            self.assertEqual(raw[32:48],AFFINITY)
            self.assertEqual(struct.unpack_from("<Q",RECORD,i*32)[0],1)

    def test_group_capacity_is_word_elements_not_bytes(self):
        for capacity in (0, 1, 2, 0xffff):
            self.mem.write(LENGTH, struct.pack("<H",capacity)+b"!!")
            self.mem.write(OUT,b"!"*4)
            before = self.errors[:]
            self.assertEqual(self.call(GROUP,CURRENT,LENGTH,OUT if capacity else 0),int(bool(capacity)))
            self.assertEqual(self.mem.read(LENGTH,4),b"\x01\0!!")
            self.assertEqual(self.mem.read(OUT,4),b"\0\0!!" if capacity else b"!!!!")
            self.assertEqual(self.errors,before if capacity else before+[122])
        self.mem.write(LENGTH,struct.pack("<H",1))
        for handle in (0, 1, CURRENT-1, 0xffffffff):
            old = self.mem.read(OUT,1024)
            self.assertEqual(self.call(GROUP,handle,LENGTH,OUT),0)
            self.assertEqual(self.errors[-1],6)
            self.assertEqual(self.mem.read(OUT,1024),old)

    def test_exact_spans_overlap_and_atomic_length_updates(self):
        top=(1<<64)-96
        self.mem.map(top,96,"rw")
        self.mem.map(OUT+0x1000,4,"r",struct.pack("<I",96))
        self.mem.map(OUT+0x2000,4,"w",struct.pack("<I",96))
        self.mem.map(OUT+0x3000,96,"r")
        for name, size, count in ((LEGACY,96,96),(GROUP,2,1)):
            def query(out,length):
                return self.call(name,out,length) if name==LEGACY else self.call(name,CURRENT,length,out)
            width=4 if name==LEGACY else 2
            for out,length in ((OUT,0),(OUT,OUT+0x1000),(OUT,OUT+0x2000),
                               (OUT,OUT+1025-width),(0,LENGTH),(LENGTH-1,LENGTH),
                               (OUT+1025-size,LENGTH),(OUT+0x3000,LENGTH),
                               ((1<<64)-size+1,LENGTH)):
                self.mem.write(LENGTH,count.to_bytes(width,"little"))
                before=self.mem.read(OUT,1024)
                self.assertEqual(query(out,length),0)
                self.assertEqual(self.errors[-1],87)
                self.assertEqual(self.mem.read(OUT,1024),before)
            self.mem.write(LENGTH,count.to_bytes(width,"little"))
            self.assertEqual(query((1<<64)-size,LENGTH),1)
            self.assertEqual(self.mem.read((1<<64)-size,size),RECORD if name==LEGACY else bytes(2))
            self.assertEqual(query(LENGTH-size,LENGTH),1)
            self.assertEqual(self.mem.read(LENGTH-size,size),RECORD if name==LEGACY else bytes(2))
        self.mem.write(LENGTH,struct.pack("<I",8))
        before=self.mem.read(OUT,1024)
        self.assertEqual(self.call(LEGACY,LENGTH-2,LENGTH),0)
        self.assertEqual(self.errors[-1],87)
        self.assertEqual(self.mem.read(OUT,1024),before)

    def test_numa_masks_and_queries_checked_at_abi_width(self):
        for name,args,record in ((HIGHEST,(),bytes(4)),(MASK,(HIGH|0xff00,),AFFINITY[:8]),
                                 (MASK_EX,(HIGH|0xffff0000,),AFFINITY),
                                 (NODE,(HIGH|0x100,),bytes(1))):
            self.mem.write(OUT,b"!"*24)
            prior=self.errors[:]
            self.assertEqual(self.call(name,*args,OUT+1),1)
            self.assertEqual(self.mem.read(OUT,24),b"!"+record+b"!"*(23-len(record)))
            self.assertEqual(self.errors,prior)
        for name,width in ((MASK,8),(MASK_EX,16)):
            for bad in (1,255,1<<64,-1,True):
                before=self.mem.read(OUT,1024)
                self.assertEqual(self.call(name,bad,OUT),0)
                self.assertEqual(self.errors[-1],87)
                self.assertEqual(self.mem.read(OUT,1024),before)
            self.assertEqual(self.call(name,0,OUT+1025-width),0)
        for processor in range(1,256):
            self.mem.write(OUT,b"!!")
            self.assertEqual(self.call(NODE,HIGH|processor,OUT),0)
            self.assertEqual(self.mem.read(OUT,2),b"\xff!")
            self.assertEqual(self.errors[-1],87)
        for name, args in ((HIGHEST,()),(MASK,(0,)),(MASK_EX,(0,)),(NODE,(1,))):
            self.assertEqual(self.call(name,*args,0),0)
            self.assertEqual(self.errors[-1],87)

    def test_seeded_processor_number_and_aliasing_match_single_node(self):
        source=OUT+64
        self.mem.map(OUT+0x4000,3,"r",bytes(3))
        self.mem.map(OUT+0x5000,4,"w",bytes(4))
        self.mem.map(OUT+0x6000,2,"r")
        rng=random.Random(0x4e554d41)
        for i in range(2048):
            group=0 if i%2 else rng.randrange(65536)
            processor=0 if i%3 else rng.randrange(256)
            reserved=0 if i%5 else rng.randrange(1,256)
            raw=struct.pack("<HBB",group,processor,reserved)
            self.mem.write(source,raw)
            self.mem.write(OUT,b"!!!!")
            prior=self.errors[:]
            exists=group==processor==reserved==0
            self.assertEqual(self.call(NODE_EX,source,OUT+1),int(exists))
            expected=b"!!" if reserved else bytes(2) if exists else b"\xff\xff"
            self.assertEqual(self.mem.read(OUT,4),b"!"+expected+b"!")
            self.assertEqual(self.errors,prior if exists else prior+[87])
            self.assertEqual(self.mem.read(source,4),raw)
        self.mem.write(source,struct.pack("<HBB",1,2,0))
        self.assertEqual(self.call(NODE_EX,source,source+1),0)
        self.assertEqual(self.mem.read(source,4),b"\x01\xff\xff\0")
        for bad in (0,OUT+0x4000,OUT+0x5000,(1<<64)-3):
            old=self.mem.read(OUT,1024)
            self.assertEqual(self.call(NODE_EX,bad,OUT),0)
            self.assertEqual(self.mem.read(OUT,1024),old)
        self.mem.write(source,bytes(4))
        for bad in (0,OUT+0x6000,OUT+1023,(1<<64)-1):
            old=self.mem.read(OUT,1024)
            self.assertEqual(self.call(NODE_EX,source,bad),0)
            self.assertEqual(self.mem.read(OUT,1024),old)


def guest():
    names=(*NAMES,"GetLastError",GROUP)
    code=bytearray()
    def emit(s): code.extend(bytes.fromhex(s))
    def imm(s,value):
        emit(s)
        code.extend(struct.pack("<Q",value))
    def rel(s,target):
        emit(s)
        code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(i): rel("ff 15",0x2100+i*8)
    def save(i): rel("89 05",0x3100+4*i)
    emit("48 83 ec 28")
    emit("31 c9"); imm("48 ba",LENGTH); call(0); save(0); call(7); save(1)
    imm("48 b9",OUT); imm("48 ba",LENGTH); call(0); save(2)
    imm("48 b9",CURRENT); imm("48 ba",LENGTH+4); emit("45 31 c0"); call(1); save(3)
    call(7); save(4)
    imm("48 b9",CURRENT); imm("48 ba",LENGTH+4); imm("49 b8",OUT+128); call(8); save(5)
    imm("48 b9",OUT+136); call(2); save(6)
    emit("31 c9"); imm("48 ba",OUT+144); call(3); save(7)
    emit("31 c9"); imm("48 ba",OUT+160); call(4); save(8)
    emit("31 c9"); imm("48 ba",OUT+180); call(5); save(9)
    imm("48 b9",OUT+192); imm("48 ba",OUT+182); call(6); save(10)
    imm("48 b9",OUT+196); imm("48 ba",OUT+184); call(6); save(11); call(7); save(12)
    emit("48 83 c4 28 31 c0 c3")
    assert len(code)<=0x200
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2180,0x2100)
    data[0x580:0x58d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x21c0+0x30*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x500+i*8,rva)
        start=0x400+rva-0x2000
        raw=bytes(2)+name.encode("ascii")+bytes(1)
        data[start:start+len(raw)]=raw
    return parse_pe(data)


class LegacyTopologyGuestTests(unittest.TestCase):
    def test_guest_all_backends_and_memory_opt_in(self):
        image=guest()
        for name in NAMES:
            self.assertIn(("kernel32.dll",name),memory_service_placeholders())
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,win32_threads=True)
        for backend in backends():
            cpu=create_pe_cpu(image, return_from_entry=True,backend=backend,
                              win32_memory=True,win32_threads=True)
            try:
                cpu.memory.map(OUT,1024,"rw",b"!"*1024)
                cpu.memory.write(LENGTH,bytes(6))
                cpu.memory.write(OUT+192,bytes(4)+struct.pack("<HBB",1,0,0))
                cpu.run(1000)
                self.assertEqual(struct.unpack("<13I",cpu.memory.read(IMAGE_BASE+0x3100,52)),
                                 (0,122,1,0,122,1,1,1,1,1,1,0,87))
                self.assertEqual(cpu.memory.read(OUT,96),RECORD)
                self.assertEqual(cpu.memory.read(OUT+128,60),
                                 bytes(2)+b"!"*6+bytes(4)+b"!"*4+AFFINITY[:8]+b"!"*8+
                                 AFFINITY+b"!"*4+b"\0!\0\0\xff\xff!!")
                self.assertEqual(cpu.memory.read(LENGTH,6),struct.pack("<IH",96,1))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
