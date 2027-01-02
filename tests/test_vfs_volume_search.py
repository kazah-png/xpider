"""Typed enumeration of the single immutable virtual volume, never host I/O."""
import random
import struct
import unittest

from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from tests.test_vfs_volume_identity import GUID, text
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import VirtualFiles, file_services, file_service_placeholders

INVALID=(1<<64)-1
HIGH=0xfacebeef00000000
OUT,PATH,COUNT=0x10000,0x11000,0x12000


class VolumeSearchTests(unittest.TestCase):
    def make(self, files=None):
        self.table=VirtualFiles(files if files is not None else {"d/asset":b"abc"},tree=True)
        self.mem=Memory()
        for addr in (OUT,PATH,COUNT):self.mem.map(addr,1024,"rw",b"!"*1024)
        self.errors=[123]
        self.api=file_services(self.table,self.mem,set_last_error=self.errors.append)

    def call(self,name,*args):return self.api["kernel32.dll",name](*args)

    def start(self,wide=True,ptr=OUT,capacity=50):
        return self.call("FindFirstVolume"+("W" if wide else "A"),ptr,capacity)

    def next(self,h,wide=True,ptr=OUT,capacity=50):
        return self.call("FindNextVolume"+("W" if wide else "A"),h,ptr,capacity)

    def close(self,h):return self.call("FindVolumeClose",h)

    def test_exact_identity_empty_tree_and_cross_width_exhaustion(self):
        for files in ({},{"d/asset":b"abc"}):
            self.make(files)
            for name in ("FindFirstVolumeW","FindFirstVolumeA","FindNextVolumeW",
                         "FindNextVolumeA","FindVolumeClose"):
                key=("kernel32.dll",name)
                self.assertIn(key,self.api)
                self.assertIn(key,file_service_placeholders(tree=True))
                self.assertNotIn(key,file_service_placeholders())
                self.assertNotIn(key,file_services(VirtualFiles(files),self.mem))
            previous=0
            for wide in (False,True):
                data=text(GUID+"\0",wide)
                for size in (50,51,0xffffffff):
                    self.mem.write(OUT,b"!"*1024)
                    before=len(self.errors)
                    h=self.start(wide,OUT+1,HIGH|size)
                    self.assertGreater(h,previous);self.assertNotEqual(h,INVALID);previous=h
                    self.assertEqual(self.mem.read(OUT,1024),b"!"+data+b"!"*(1023-len(data)))
                    self.assertEqual(self.table.handle_count(),1)
                    self.assertEqual(self.errors[before:],[])
                    suffix="W" if wide else "A"
                    self.assertEqual(self.call("GetVolumePathNamesForVolumeName"+suffix,OUT+1,PATH,5,COUNT),1)
                    self.assertEqual(self.mem.read(PATH,len(text("C:\\\0\0",wide))),text("C:\\\0\0",wide))
                    self.assertEqual(self.mem.read(COUNT,4),struct.pack("<I",5))
                    exact=self.mem.read(OUT,1024)
                    for w in (wide,not wide):
                        self.assertEqual(self.next(h,w),0);self.assertEqual(self.errors[-1],18)
                        self.assertEqual(self.mem.read(OUT,1024),exact)
                    self.assertEqual(self.close(h),1)
                    self.assertEqual(self.table.handle_count(),0)
                    self.assertEqual(self.next(h),0);self.assertEqual(self.errors[-1],6)
                    self.assertEqual(self.close(h),0);self.assertEqual(self.errors[-1],6)

    def test_mixed_search_quota_and_typed_close(self):
        self.make()
        file=self.table.open("d/asset")
        mapping,error=self.table.create_mapping(file,0);self.assertEqual(error,0)
        self.mem.write(PATH,text("d/asset\0",True))
        streams=[self.call("FindFirstStreamW",PATH,0,OUT,0) for _ in range(10)]
        self.mem.write(PATH,text("d/*\0",True))
        files=[self.call("FindFirstFileW",PATH,OUT) for _ in range(11)]
        volumes=[self.start(bool(i%2)) for i in range(11)]
        self.assertEqual(len(set(streams+files+volumes)),32)
        self.assertNotIn(INVALID,streams+files+volumes)
        self.assertEqual(self.table.handle_count(),34)
        nxt=self.table._next_handle;before=self.mem.read(OUT,1024)
        self.assertEqual(self.start(),INVALID);self.assertEqual(self.errors[-1],4)
        self.assertEqual(self.call("FindFirstFileW",PATH,OUT),INVALID)
        self.assertEqual(self.errors[-1],4)
        self.mem.write(PATH,text("d/asset\0",True))
        self.assertEqual(self.call("FindFirstStreamW",PATH,0,OUT,0),INVALID)
        self.assertEqual(self.errors[-1],4)
        self.assertEqual(self.table._next_handle,nxt)
        self.assertEqual(self.mem.read(OUT,1024),before)
        for h in (file,mapping,files[0],streams[0],0,True,[],INVALID):
            self.assertEqual(self.next(h),0);self.assertEqual(self.errors[-1],6)
            self.assertEqual(self.close(h),0);self.assertEqual(self.errors[-1],6)
        for h in volumes:
            self.assertEqual(self.call("FindClose",h),0)
            self.assertEqual(self.call("CloseHandle",h),0)
            self.assertEqual(self.table.duplicate(h),(0,6))
            self.assertEqual(self.call("FindNextStreamW",h,OUT),0)
            self.assertEqual(self.errors[-1],6)
            self.assertEqual(self.call("FindNextFileW",h,OUT),0)
            self.assertEqual(self.errors[-1],6)
        self.assertEqual(self.close(volumes[0]),1)
        newest=self.call("FindFirstStreamW",PATH,0,OUT,0)
        self.assertGreater(newest,max(volumes));self.assertNotEqual(newest,INVALID)
        for h in volumes[1:]:self.assertEqual(self.close(h),1)
        for h in files+streams+[newest]:self.assertEqual(self.call("FindClose",h),1)
        self.assertEqual(self.table.handle_count(),2)
        self.assertEqual(self.table.close(file),1);self.assertEqual(self.table.close(mapping),1)

    def test_invalid_args_and_complete_output_before_allocation(self):
        for wide in (False,True):
            self.make();size=100 if wide else 50
            self.mem.map(0x20000,size-1,"rw",b"!"*(size-1))
            self.mem.map(0x21000,size,"r",b"!"*size)
            self.mem.map(0x22000,size//2,"rw",b"!"*(size//2))
            self.mem.map(0x22000+size//2,size-size//2,"rw",b"!"*(size-size//2))
            self.mem.map(0x23000,size,"w")
            top=(1<<64)-size;self.mem.map(top,size,"rw",b"!"*size)
            nxt=self.table._next_handle
            for ptr in (0,-1,True,1<<64,top+1,0x20000,0x21000,0x22000,[]):
                self.assertEqual(self.start(wide,ptr),INVALID)
                self.assertEqual(self.errors[-1],87)
            for capacity in (0,1,49,HIGH|49):
                self.assertEqual(self.start(wide,OUT,capacity),INVALID)
                self.assertEqual(self.errors[-1],122)
            for capacity in (-1,True,[],1<<64):
                self.assertEqual(self.start(wide,OUT,capacity),INVALID)
                self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.table._next_handle,nxt)
            self.assertEqual(self.table.handle_count(),0)
            self.assertEqual(self.mem.read(OUT,1024),b"!"*1024)
            self.assertEqual(self.mem.read(0x20000,size-1),b"!"*(size-1))
            for ptr in (0x23000,top):
                h=self.start(wide,ptr);self.assertNotEqual(h,INVALID)
                self.assertEqual(self.next(h,wide,0),0);self.assertEqual(self.errors[-1],87)
                self.assertEqual(self.next(h,wide,OUT,49),0);self.assertEqual(self.errors[-1],122)
                self.assertEqual(self.next(h,wide,ptr),0);self.assertEqual(self.errors[-1],18)
                self.assertEqual(self.close(h),1)
            self.assertEqual(self.mem.read(top,size),text(GUID+"\0",wide))
            self.table._next_handle=INVALID-1
            self.assertEqual(self.start(wide),INVALID);self.assertEqual(self.errors[-1],8)
            self.assertEqual(self.table.handle_count(),0)

    def test_seeded_search_lifetimes_and_existing_cursor(self):
        self.make()
        file=self.table.open("d/asset");self.table.read(file,1)
        self.assertEqual(self.table.change_directory("d"),0)
        rng=random.Random(65200);live=[];closed=[];previous=0
        for _ in range(2048):
            if not live or (len(live)<32 and rng.randrange(3)):
                h=self.start(bool(rng.randrange(2)))
                self.assertNotEqual(h,INVALID);self.assertGreater(h,previous);previous=h
                live.append(h)
            else:
                h=live.pop(rng.randrange(len(live)))
                self.assertEqual(self.close(h),1);closed.append(h)
            if live:
                self.assertEqual(self.next(rng.choice(live),bool(rng.randrange(2))),0)
                self.assertEqual(self.errors[-1],18)
            if closed:
                self.assertEqual(self.next(rng.choice(closed)),0)
                self.assertEqual(self.errors[-1],6)
            self.assertEqual(self.table.handle_count(),1+len(live))
        for h in live:self.assertEqual(self.close(h),1)
        self.assertEqual(self.table.read(file,3),b"bc")
        self.assertEqual(self.table.current_directory,"C:\\Xpider\\d")
        self.assertEqual(self.table.read_io_counters(),(0,0))

    def test_repeated_named_imports_four_engines(self):
        for wide in (False,True):
            suffix="W" if wide else "A"
            names=("FindFirstVolume"+suffix,"FindNextVolume"+suffix,"FindVolumeClose")
            code=bytearray.fromhex("48 83 ec 28")
            def emit(s):code.extend(bytes.fromhex(s))
            def rel(op,target):
                emit(op);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
            for group in range(2):
                rel("48 8d 0d",0x3400+group*0x80)
                emit("ba 32 00 00 00");rel("ff 15",0x2200+group*0x40)
                emit("48 89 c6");rel("48 89 05",0x3100+group*16)
                emit("48 89 f1");rel("48 8d 15",0x3600+group*0x80)
                emit("41 b8 32 00 00 00");rel("ff 15",0x2208+group*0x40)
                rel("89 05",0x3108+group*16)
                emit("48 89 f1");rel("ff 15",0x2210+group*0x40)
                rel("89 05",0x310c+group*16)
            emit("48 83 c4 28 31 c0 c3")
            image,_=fixture("kernel32.dll",names,bytes(code))
            for options in ({},{"files":{"asset":b"x"}}):
                with self.assertRaises(PEExecutionError):create_pe_cpu(image,**options)
            data=text(GUID+"\0",wide)
            for backend in backends():
                cpu=create_pe_cpu(image,return_from_entry=True,files={"asset":b"x"},file_tree=True,backend=backend)
                try:
                    for group in range(2):
                        cpu.memory.map(IMAGE_BASE+0x3400+group*0x80,len(data),"rw",b"!"*len(data))
                        cpu.memory.map(IMAGE_BASE+0x3600+group*0x80,len(data),"rw",b"!"*len(data))
                    cpu.run(1000)
                    records=struct.unpack("<QIIQII",cpu.memory.read(IMAGE_BASE+0x3100,32))
                    self.assertEqual(records[1:3],(0,1));self.assertEqual(records[4:],(0,1))
                    self.assertLess(records[0],records[3]);self.assertNotEqual(records[3],INVALID)
                    for group in range(2):
                        self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3400+group*0x80,len(data)),data)
                        self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3600+group*0x80,len(data)),b"!"*len(data))
                    self.assertEqual(cpu.files.handle_count(),0)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
