"""Checked synchronous reads at a guest-recorded explicit file position."""
import random
import struct
import unittest

from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import VirtualFiles, file_services, MAX_FILE_POSITION

OUT, COUNT, RECORD = 0x1100, 0x1200, 0x1300
HIGH = 0xfacebeef00000000


def record(offset, event=0):
    return struct.pack("<4Q", 0x1234, 0x5678, offset, event)


class PositionalReads(unittest.TestCase):
    def setUp(self):
        self.mem=Memory()
        self.mem.map(0x1000,0x1000,"rw")
        self.data=bytes(range(127))
        self.table=VirtualFiles({"d/a":self.data,"d/empty":b""},tree=True)
        self.h=self.table.open("d/a")
        self.errors=[123]
        self.api=file_services(self.table,self.mem,set_last_error=self.errors.append)

    def call(self,name,*args):
        return self.api["kernel32.dll",name](*args)

    def reset(self,offset,event=0):
        self.mem.write(OUT,b"!"*128)
        self.mem.write(COUNT,b"?"*8)
        self.mem.write(RECORD-1,b"#"+record(offset,event)+b"#")

    def read(self,h=None,buf=OUT,size=8,count=COUNT,overlap=RECORD):
        return self.call("ReadFile",self.h if h is None else h,buf,size,count,overlap)

    def position(self,h=None):
        return self.table.seek(self.h if h is None else h,0,1,allow_past_end=True)

    def test_seeded_positional_and_sequential_ledger(self):
        rng=random.Random(3017)
        for tree in (False,True):
            self.table=VirtualFiles({"a":self.data},tree=tree)
            self.h=self.table.open("a")
            self.api=file_services(self.table,self.mem,set_last_error=self.errors.append)
            alias,error=self.table.duplicate(self.h)
            self.assertEqual(error,0)
            independent=self.table.open("a")
            pos=0
            for i in range(2048):
                selected=rng.choice((self.h,alias))
                offset=rng.randrange(127)
                size=rng.randrange(160)
                self.reset(offset)
                count=COUNT if i%2 else 0
                wanted=self.data[offset:offset+size]
                self.assertEqual(self.read(selected,size=HIGH|size,count=count),1)
                pos=offset+len(wanted)
                self.assertEqual(self.mem.read(OUT,128),wanted+b"!"*(128-len(wanted)))
                self.assertEqual(self.mem.read(RECORD-1,34),
                                 b"#"+struct.pack("<4Q",0,len(wanted),pos,0)+b"#")
                self.assertEqual(self.mem.read(COUNT,8),
                                 struct.pack("<I",len(wanted))+b"?"*4 if count else b"?"*8)
                self.assertEqual((self.position(),self.position(alias),self.position(independent)),(pos,pos,0))
                # Resume ordinary sequential reads from the shared cursor.
                n=rng.randrange(8)
                wanted=self.data[pos:pos+n]
                self.mem.write(OUT,b"!"*128)
                self.assertEqual(self.read(selected,size=n,overlap=0),1)
                pos+=len(wanted)
                self.assertEqual(self.mem.read(OUT,128),wanted+b"!"*(128-len(wanted)))
                self.assertEqual((self.position(),self.position(alias),self.position(independent)),(pos,pos,0))
            self.assertEqual(self.table.close(self.h),1)
            self.assertEqual(self.position(alias),pos)
            self.assertEqual(self.table.close(alias),1)
        self.assertEqual(self.errors,[123])

    def test_eof_short_reads_and_large_offsets(self):
        self.table.seek(self.h,7)
        for offset in (127,128,2**32,MAX_FILE_POSITION):
            self.reset(offset)
            self.assertEqual(self.read(size=1),0)
            self.assertEqual(self.errors[-1],38)
            self.assertEqual(self.mem.read(RECORD,32),record(offset))
            self.assertEqual(self.mem.read(COUNT,8),b"?"*8)
            self.assertEqual(self.mem.read(OUT,128),b"!"*128)
            self.assertEqual(self.position(),7)
        for offset in (2**63,2**64-1):
            self.reset(offset)
            self.assertEqual(self.read(size=0),0)
            self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.position(),7)
        self.reset(126)
        self.assertEqual(self.read(size=0xffffffff,buf=0x1fff),1)
        self.assertEqual(self.mem.read(0x1fff,1),bytes((126,)))
        self.assertEqual(self.position(),127)
        self.assertEqual(self.mem.read(RECORD,32),struct.pack("<4Q",0,1,127,0))
        empty=self.table.open("d/empty")
        self.reset(0)
        self.assertEqual(self.read(empty,size=1),0)
        self.assertEqual(self.errors[-1],38)
        self.assertEqual(self.position(empty),0)

    def test_zero_length_and_optional_count(self):
        for offset in (0,1,127,2**32+7,MAX_FILE_POSITION):
            for count in (COUNT,0):
                self.reset(offset)
                self.assertEqual(self.read(buf=0,size=HIGH,count=count),1)
                self.assertEqual(self.mem.read(RECORD,32),struct.pack("<4Q",0,0,offset,0))
                self.assertEqual(self.mem.read(COUNT,8),bytes(4)+b"?"*4 if count else b"?"*8)
                self.assertEqual(self.position(),offset)
                self.assertEqual(self.mem.read(OUT,128),b"!"*128)
        self.assertEqual(self.errors,[123])

    def test_invalid_span_and_event_leave_all_state_unchanged(self):
        self.mem.map(0x3000,32,"r",record(0))
        self.mem.map(0x4000,32,"w",record(0))
        self.mem.map(0x5000,16,"rw",record(0)[:16])
        self.mem.map(0x5010,16,"rw",record(0)[16:])
        self.mem.map(2**64-32,32,"rw",record(2))
        self.table.seek(self.h,9)
        for overlap,buf,count in ((0x3000,OUT,COUNT),(0x4000,OUT,COUNT),
                                  (0x5000,OUT,COUNT),(0x1fe1,OUT,COUNT),
                                  (2**64-31,OUT,COUNT),(RECORD,RECORD+16,COUNT),
                                  (RECORD,OUT,RECORD+29),(RECORD,COUNT,COUNT),
                                  (RECORD,0x1ffa,COUNT),(RECORD,OUT,0x1ffe),
                                  (RECORD,OUT,0x3000),(RECORD,0,COUNT)):
            self.reset(2)
            before=self.mem.read(0x1000,0x1000)
            self.assertEqual(self.read(buf=buf,count=count,overlap=overlap),0)
            self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.mem.read(0x1000,0x1000),before)
            self.assertEqual(self.position(),9)
        for event in (1,0x20000,2**64-1):
            self.reset(2,event)
            before=self.mem.read(0x1000,0x1000)
            self.assertEqual(self.read(),0)
            self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.mem.read(0x1000,0x1000),before)
        self.reset(2)
        self.assertEqual(self.read(overlap=2**64-32),1)
        self.assertEqual(self.mem.read(2**64-32,32),struct.pack("<4Q",0,8,10,0))

    def test_wrong_kind_and_metadata_handles_are_rejected(self):
        meta=self.table.open("d/a",readable=False)
        directory,error=self.table.open_directory("d",read_attributes=True,list_directory=True)
        self.assertEqual(error,0)
        mapping,error=self.table.create_mapping(self.h,0)
        self.assertEqual(error,0)
        stale=self.table.open("d/a")
        self.assertEqual(self.table.close(stale),1)
        for handle,error in ((meta,5),(directory,5),(mapping,6),(stale,6),(0,6)):
            self.reset(2)
            before=self.mem.read(0x1000,0x1000)
            self.assertEqual(self.read(handle),0)
            self.assertEqual(self.errors[-1],error)
            self.assertEqual(self.mem.read(0x1000,0x1000),before)
            self.assertEqual(self.position(),0)

    def test_authored_repeated_iat_and_fifth_argument_all_backends(self):
        code=bytearray.fromhex("48 83 ec 28")
        def rel(op,target):
            code.extend(bytes.fromhex(op))
            code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        for i in range(2):
            # Handle is created in the virtual table before entry; both
            # named IAT thunks access it and consume the real fifth slot.
            code.extend(bytes.fromhex("b9 00 00 02 00"))
            rel("48 8d 15",0x3100+8*i)
            code.extend(bytes.fromhex("41 b8 03 00 00 00"))
            rel("4c 8d 0d",0x3110+4*i)
            rel("48 8d 05",0x3140+32*i)
            code.extend(bytes.fromhex("48 89 44 24 20"))
            rel("ff 15",0x2200+0x40*i)
            rel("89 05",0x3180+4*i)
        code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
        image,_=fixture("kernel32.dll",("ReadFile",),bytes(code))
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        for tree in (False,True):
            for backend in backends():
                cpu=create_pe_cpu(image,files={"a":b"abcdefghij"},file_tree=tree,
                                  return_from_entry=True,backend=backend)
                try:
                    h=cpu.files.open("a")
                    self.assertEqual(h,0x20000)
                    cpu.memory.write(IMAGE_BASE+0x3100,b"!"*16)
                    cpu.memory.write(IMAGE_BASE+0x3140,record(5)+record(1))
                    cpu.run(1000)
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100,16),b"fgh!!!!!bcd!!!!!")
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3110,8),struct.pack("<II",3,3))
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3140,64),
                                     struct.pack("<8Q",0,3,8,0,0,3,4,0))
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3180,8),struct.pack("<II",1,1))
                    self.assertEqual(cpu.files.seek(h,0,1,allow_past_end=True),4)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
