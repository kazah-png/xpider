"""Accounting only for completed synthetic ReadFile requests."""
import random
import struct
import unittest

from tests.test_threads import make_cpu, THREAD_FN_RVA
from tests.test_tls import IMAGE_BASE
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.sync import EventTable
from xpider_emu.threads import CURRENT_PROCESS, CURRENT_THREAD, thread_services
from xpider_emu.vfs import VirtualFiles, file_services, MAX_FILE_POSITION

OUT,DATA,COUNT,RECORD=0x510000,0x510100,0x510200,0x510300
MAX=(1<<64)-1
FILES={"a":bytes(range(127)),"empty":b""}
GET="GetProcessIoCounters"
PENDING="GetThreadIOPendingFlag"


def expected(operations,bytes_read):
    return struct.pack("<6Q",operations,0,0,bytes_read,0,0)


class ProcessIoCountersTests(unittest.TestCase):
    def setUp(self):
        self.cpu=make_cpu()
        self.scheduler=self.cpu.scheduler;self.mem=self.cpu.memory
        self.mem.map(OUT,1024,"rw",b"!"*1024)
        self.files=VirtualFiles(FILES)
        self.events=EventTable(self.scheduler)
        self.api=thread_services(self.scheduler,events=self.events,
                                 read_io_counters=lambda:self.files.read_io_counters())
        self.api.update(file_services(self.files,self.mem,set_last_error=self.api["kernel32.dll","SetLastError"]))
        self.call("SetLastError",123)

    def call(self,name,*args):
        return self.api["kernel32.dll",name](*args)

    def counters(self,operations,transferred):
        self.mem.write(OUT,b"!"*64)
        self.assertEqual(self.call(GET,CURRENT_PROCESS,OUT+1),1)
        self.assertEqual(self.mem.read(OUT,64),b"!"+expected(operations,transferred)+b"!"*15)
        self.assertEqual(self.files.read_io_counters(),(operations,transferred))

    def test_seeded_sequential_positioned_alias_and_reopen_ledger(self):
        rng=random.Random(61037)
        for tree in (False,True):
            self.files=VirtualFiles(FILES,tree=tree)
            self.api.update(file_services(self.files,self.mem,set_last_error=self.api["kernel32.dll","SetLastError"]))
            h=self.files.open("a")
            alias,err=self.files.duplicate(h);self.assertEqual(err,0)
            independent=self.files.open("a")
            cursor={h:0,independent:0}
            ops=transferred=0
            for i in range(4096):
                selected=rng.choice((h,alias,independent))
                key=h if selected==alias else selected
                pos=cursor[key]
                width=rng.randrange(151)
                mode=rng.randrange(6)
                if mode==0:
                    pos=rng.randrange(150)
                    self.assertEqual(self.files.seek(selected,pos,allow_past_end=True),pos)
                    cursor[key]=pos
                    self.counters(ops,transferred)
                    continue
                if mode in (1,2,3):
                    pos=rng.choice((rng.randrange(150),MAX_FILE_POSITION))
                    self.mem.write(RECORD,struct.pack("<4Q",1,2,pos,0))
                    overlap=RECORD
                else:overlap=0
                count=COUNT if not overlap or i%2 else 0
                want=FILES["a"][pos:pos+width]
                before=self.mem.read(DATA,128)
                if mode==3:
                    self.assertEqual(self.call("ReadFile",selected,DATA,width,RECORD+3,RECORD),0)
                    self.assertEqual(self.mem.read(DATA,128),before)
                elif overlap and width and not want:
                    self.assertEqual(self.call("ReadFile",selected,DATA,width,count,overlap),0)
                    self.assertEqual(self.call("GetLastError"),38)
                else:
                    self.assertEqual(self.call("ReadFile",selected,DATA,width,count,overlap),1)
                    self.assertEqual(self.mem.read(DATA,len(want)),want)
                    ops+=1;transferred+=len(want)
                    cursor[key]=pos+len(want)
                self.assertEqual(self.files.seek(h,0,1,allow_past_end=True),cursor[h])
                self.assertEqual(self.files.seek(alias,0,1,allow_past_end=True),cursor[h])
                self.assertEqual(self.files.seek(independent,0,1,allow_past_end=True),cursor[independent])
                self.counters(ops,transferred)
            for handle in (h,alias,independent):self.assertEqual(self.files.close(handle),1)
            self.counters(ops,transferred)
            h=self.files.open("a")
            self.assertEqual(self.call("ReadFile",h,DATA,1,COUNT,0),1)
            self.counters(ops+1,transferred+1)

    def test_failed_publication_metadata_mapping_and_direct_reads_do_not_count(self):
        h=self.files.open("a")
        empty=self.files.open("empty")
        meta=self.files.open("a",readable=False)
        self.mem.map(0x600000,7,"rw",b"!"*7)
        self.mem.map(0x600007,1,"rw",b"!")
        self.mem.map(0x610000,48,"r",b"!"*48)
        self.assertEqual(self.files.read(h,2,advance=False),b"\x00\x01")
        self.assertEqual(self.files.read(h,2),b"\x00\x01")
        self.assertEqual(self.files.size(h),127)
        mapping,err=self.files.create_mapping(h,0);self.assertEqual(err,0)
        view,err=self.files.map_view(self.mem,mapping,0,0);self.assertEqual(err,0)
        self.assertEqual(self.mem.read(view,3),b"\x00\x01\x02")
        for ptr,count in ((0x600000,COUNT),(DATA,DATA),(DATA,0x610000),(0,COUNT),(DATA,0)):
            self.assertEqual(self.call("ReadFile",h,ptr,8,count,0),0)
        self.mem.write(RECORD,struct.pack("<4Q",1,2,127,0))
        self.assertEqual(self.call("ReadFile",h,DATA,1,COUNT,RECORD),0)
        for f in (meta,mapping,0):
            self.assertEqual(self.call("ReadFile",f,DATA,1,COUNT,0),0)
        self.counters(0,0)
        self.assertEqual(self.call("ReadFile",empty,DATA,1,COUNT,0),1)
        self.assertEqual(self.call("ReadFile",h,0,0,COUNT,0),1)
        self.mem.write(RECORD,struct.pack("<4Q",1,2,MAX_FILE_POSITION,0))
        self.assertEqual(self.call("ReadFile",h,0,0,0,RECORD),1)
        self.counters(3,0)

    def test_exact_record_pointer_errors_and_independent_saturation(self):
        self.mem.map(0x600000,47,"rw",b"!"*47);self.mem.map(0x60002f,1,"rw",b"!")
        self.mem.map(0x610000,48,"r",b"!"*48)
        self.mem.map((1<<64)-48,48,"rw",b"!"*48)
        h=self.files.open("a")
        self.files._read_operations=MAX-1
        self.files._read_transfer_bytes=MAX-3
        self.assertEqual(self.call("ReadFile",h,DATA,2,COUNT,0),1)
        self.counters(MAX,MAX-1)
        self.assertEqual(self.call("ReadFile",h,DATA,3,COUNT,0),1)
        self.counters(MAX,MAX)
        for handle in (0,-1,CURRENT_THREAD,h,True):
            self.mem.write(OUT,b"!"*64)
            self.assertEqual(self.call(GET,handle,OUT),0)
            self.assertEqual(self.call("GetLastError"),6)
            self.assertEqual(self.mem.read(OUT,64),b"!"*64)
        for pointer in (0,-1,True,0x600000,0x610000,MAX-46,MAX+1):
            self.assertEqual(self.call(GET,CURRENT_PROCESS,pointer),0)
            self.assertEqual(self.call("GetLastError"),87)
            self.assertEqual(self.mem.read(OUT,64),b"!"*64)
        self.assertEqual(self.mem.read(0x600000,47),b"!"*47)
        self.assertEqual(self.mem.read(0x60002f,1),b"!")
        self.assertEqual(self.call(GET,CURRENT_PROCESS,MAX-47),1)
        self.assertEqual(self.mem.read(MAX-47,48),expected(MAX,MAX))
        self.assertEqual(self.call("GetLastError"),87)

    def test_process_wide_accounting_across_threads_and_pending_flag(self):
        h=self.files.open("a")
        worker=self.call("CreateThread",0,0,IMAGE_BASE+THREAD_FN_RVA,0,4)
        self.assertEqual(self.call("ReadFile",h,DATA,3,COUNT,0),1)
        self.counters(1,3)
        for handle in (worker,CURRENT_THREAD):
            self.mem.write(OUT,b"!"*64)
            self.assertEqual(self.call(PENDING,handle,OUT+1),1)
            self.assertEqual(self.mem.read(OUT,64),b"!"+bytes(4)+b"!"*59)
        self.assertEqual(self.call("ResumeThread",worker),1)
        self.assertTrue(self.scheduler.switch())
        self.assertEqual(self.scheduler.index,1)
        self.call("SetLastError",44)
        self.assertEqual(self.call("ReadFile",h,DATA,4,COUNT,0),1)
        self.counters(2,7)
        self.assertEqual(self.call(PENDING,CURRENT_THREAD,OUT),1)
        self.assertEqual(self.call("GetLastError"),44)
        self.scheduler.exit_current(77);self.assertTrue(self.scheduler.switch())
        self.assertEqual(self.scheduler.index,0);self.counters(2,7)
        self.assertEqual(self.call("GetLastError"),123)
        self.assertEqual(self.call(PENDING,worker,OUT),1)
        self.assertEqual(self.scheduler.close_thread_handle(worker,self.events),1)
        self.assertEqual(self.call(PENDING,worker,OUT),0)
        self.assertEqual(self.call("GetLastError"),6)

    def test_pending_exact_span_and_empty_optional_file_table(self):
        api=thread_services(self.scheduler)
        query=api["kernel32.dll",GET]
        self.assertEqual(query(CURRENT_PROCESS,OUT),1)
        self.assertEqual(self.mem.read(OUT,48),bytes(48))
        self.mem.map(0x600000,3,"rw",b"!!!");self.mem.map(0x600003,1,"rw",b"!")
        self.mem.map(0x610000,4,"r",b"!!!!")
        self.mem.map(MAX-3,4,"rw",b"!!!!")
        for handle in (CURRENT_PROCESS,True,0,self.files.open("a")):
            self.assertEqual(self.call(PENDING,handle,OUT),0)
            self.assertEqual(self.call("GetLastError"),6)
        for ptr in (0,-1,True,0x600000,0x610000,MAX-2,MAX+1):
            self.assertEqual(self.call(PENDING,CURRENT_THREAD,ptr),0)
            self.assertEqual(self.call("GetLastError"),87)
        self.assertEqual(self.mem.read(0x600000,3),b"!!!")
        self.assertEqual(self.call(PENDING,CURRENT_THREAD,MAX-3),1)
        self.assertEqual(self.mem.read(MAX-3,4),bytes(4))
        self.assertEqual(self.call("GetLastError"),87)


class ProcessIOGuestTests(unittest.TestCase):
    def test_repeated_named_iat_synchronous_reads_over_four_backends(self):
        code=bytearray.fromhex("48 83 ec 28")
        def rel(op,target):
            code.extend(bytes.fromhex(op));code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        def emit(s):code.extend(bytes.fromhex(s))
        def query(i,offset):
            emit("48 c7 c1 ff ff ff ff")
            rel("48 8d 15",offset);rel("ff 15",0x2200+0x40*i)
        query(0,0x3000)
        for i in range(2):
            emit("b9 00 00 02 00");rel("48 8d 15",0x3100+8*i)
            emit("41 b8 03 00 00 00");rel("4c 8d 0d",0x3110+4*i)
            if i==0:emit("48 c7 44 24 20 00 00 00 00")
            else:
                rel("48 8d 05",0x3140);emit("48 89 44 24 20")
            rel("ff 15",0x2208+0x40*i);rel("89 05",0x3180+4*i)
            query(1,0x3040+48*i)
            emit("48 c7 c1 fe ff ff ff");rel("48 8d 15",0x3190+4*i)
            rel("ff 15",0x2210+0x40*i);rel("89 05",0x31a0+4*i)
        emit("48 83 c4 28 31 c0 c3")
        image,_=fixture("kernel32.dll",(GET,"ReadFile",PENDING),bytes(code))
        with self.assertRaises(PEExecutionError):create_pe_cpu(image,files=FILES)
        for tree in (False,True):
            for backend in backends():
                cpu=create_pe_cpu(image,files=FILES,file_tree=tree,win32_threads=True,
                                  return_from_entry=True,backend=backend)
                try:
                    self.assertEqual(cpu.files.open("a"),0x20000)
                    cpu.memory.write(IMAGE_BASE+0x3140,struct.pack("<4Q",1,2,126,0))
                    cpu.memory.write(IMAGE_BASE+0x3190,b"!"*8)
                    cpu.run(1000)
                    for addr,op,n in ((0x3000,0,0),(0x3040,1,3),(0x3070,2,4)):
                        self.assertEqual(cpu.memory.read(IMAGE_BASE+addr,48),expected(op,n))
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3180,8),struct.pack("<2I",1,1))
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x31a0,8),struct.pack("<2I",1,1))
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3190,8),bytes(8))
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
