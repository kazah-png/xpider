"""Read-only virtual storage geometry, alignment and named extent queries."""

import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_sse41_extrema import backends
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import VirtualFiles, file_services, file_service_placeholders

EXT = "GetFileInformationByHandleEx"
A, W = "GetCompressedFileSizeA", "GetCompressedFileSizeW"
OUT, PATH = 0x1000, 0x2000
HIGH = 0xcafe123400000000
FAIL = 0xffffffff
RECORDS = {16: struct.pack("<7I",512,512,512,512,3,0,0),
           17: bytes(4)}


class StorageMetadataTests(unittest.TestCase):
    def setUp(self):
        self.mem = Memory()
        self.mem.map(OUT,128,"rw",b"!"*128)
        self.mem.map(PATH,1024,"rw")
        self.mem.map(0x3000,32,"r",b"?"*32)
        self.mem.map(0x4000,2,"rw",b"AA")
        self.mem.map(0x4002,30,"rw",b"B"*30)
        self.mem.map((1<<64)-32,32,"rw",b"?"*32)
        self.errors = [123]

    def setup_table(self, files, tree=False):
        self.table = VirtualFiles(files,tree=tree)
        self.api = file_services(self.table,self.mem,set_last_error=self.errors.append)

    def call(self,name,*args):
        return self.api["kernel32.dll",name](*args)

    def path(self,name,wide=True):
        self.mem.write(PATH,(name+"\0").encode("utf-16-le" if wide else "ascii"))
        return PATH

    def test_exact_records_independent_of_size_rights_and_handle_identity(self):
        for tree in (False,True):
            self.setup_table({"d/asset":b"abc","d/empty":b""},tree)
            for name in ("d/asset","d/empty"):
                for read,attrs in ((False,False),(False,True),(True,False),(True,True)):
                    h=self.table.open(name,readable=read,read_attributes=attrs)
                    alias,error=self.table.duplicate(h)
                    self.assertEqual(error,0)
                    for handle in (h,alias):
                        for cls,record in RECORDS.items():
                            for capacity in (len(record),HIGH|len(record),0xffffffff):
                                self.mem.write(OUT,b"!"*128)
                                self.assertEqual(self.call(EXT,handle,HIGH|cls,OUT+1,capacity),1)
                                self.assertEqual(self.mem.read(OUT,128),
                                                 b"!"+record+b"!"*(127-len(record)))
                        if read:
                            self.assertEqual(self.table.seek(handle,0,1),0)
                    self.table.close(h);self.table.close(alias)
            if tree:
                for attrs in (False,True):
                    for listing in (False,True):
                        d,error=self.table.open_directory("d",read_attributes=attrs,list_directory=listing)
                        self.assertEqual(error,0)
                        for cls,record in RECORDS.items():
                            self.assertEqual(self.call(EXT,d,cls,OUT,len(record)),1)
                            self.assertEqual(self.mem.read(OUT,len(record)),record)
                        self.table.close(d)
        self.assertEqual(self.errors,[123])

    def test_geometry_short_split_readonly_and_wrong_typed_handles(self):
        self.setup_table({"asset":b"abc"})
        h=self.table.open("asset")
        old=self.table.open("asset");self.table.close(old)
        search,_=self.table.find_first("*")
        mapping,error=self.table.create_mapping(h,0)
        self.assertEqual(error,0)
        for cls,record in RECORDS.items():
            n=len(record)
            for capacity in (0,n-1,1<<32):
                self.assertEqual(self.call(EXT,h,cls,OUT,capacity),0)
                self.assertEqual(self.errors[-1],87)
            for pointer in (0,-1,True,0x3000,0x4000,OUT+129-n,(1<<64)+1-n):
                self.assertEqual(self.call(EXT,h,cls,pointer,n),0)
                self.assertEqual(self.errors[-1],87)
            for bad in (0,old,search,mapping,FAIL):
                self.assertEqual(self.call(EXT,bad,cls,OUT,n),0)
                self.assertEqual(self.errors[-1],6)
            self.assertEqual(self.mem.read(OUT,128),b"!"*128)
            self.assertEqual(self.mem.read(0x4000,2),b"AA")
            self.assertEqual(self.mem.read(0x4002,30),b"B"*30)
            self.assertEqual(self.call(EXT,h,cls,(1<<64)-n,n),1)
            self.assertEqual(self.mem.read((1<<64)-n,n),record)
        self.assertEqual(self.table.seek(h,0,1),0)

    def test_named_extents_empty_alias_and_coherence_with_handle_information(self):
        for tree in (False,True):
            self.setup_table({"d/asset":b"abc","d/empty":b"","d/ñ":b"xy"},tree)
            for name,n in (("d/asset",3),("D/ASSET",3),("d/empty",0),("d/ñ",2)):
                h=self.table.open(name)
                for wide,api in ((False,A),(True,W)):
                    if not wide and "ñ" in name:
                        continue
                    p=self.path(name,wide)
                    self.mem.write(OUT,b"!"*128)
                    self.assertEqual(self.call(api,p,OUT+1),n)
                    self.assertEqual(self.mem.read(OUT,128),b"!"+bytes(4)+b"!"*123)
                    self.assertEqual(self.call(api,p,0),n)
                    self.assertEqual(self.call(EXT,h,8,OUT,16),1)
                    self.assertEqual(self.mem.read(OUT,16),struct.pack("<Q8x",n))
                    self.assertEqual(self.call(api,p,p),n)
                    self.assertEqual(self.mem.read(p,4),bytes(4))
                self.assertEqual(self.table.seek(h,0,1),0)
                self.table.close(h)
        self.assertEqual(self.errors,[123])

    def test_named_failures_preserve_bytes_and_no_archive_or_host_access(self):
        self.setup_table({"d/asset":b"abc"},True)
        for wide,api in ((False,A),(True,W)):
            for name,error in (("d/missing",2),("missing/no",3),("d",5),("../asset",87)):
                p=self.path(name,wide)
                self.assertEqual(self.call(api,p,OUT),FAIL)
                self.assertEqual(self.errors[-1],error,(name,wide))
            for p in (0,-1,True,0x5000,1<<64):
                self.assertEqual(self.call(api,p,OUT),FAIL)
                self.assertEqual(self.errors[-1],87)
            p=self.path("d/asset",wide)
            for output in (True,-1,1<<64,0x3000,0x4000,OUT+125,(1<<64)-3):
                self.assertEqual(self.call(api,p,output),FAIL)
                self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.mem.read(OUT,128),b"!"*128)
            self.assertEqual(self.mem.read(PATH,14 if wide else 7),
                             "d/asset".encode("utf-16-le" if wide else "ascii"))
            self.assertEqual(self.call(api,p,(1<<64)-4),3)
            self.assertEqual(self.mem.read((1<<64)-4,4),bytes(4))
        self.mem.write(PATH,b"\xff\0")
        self.assertEqual(self.call(A,PATH,OUT),FAIL)
        self.assertEqual(self.errors[-1],87)
        self.mem.write(PATH,b"\x00\xd8\0\0")
        self.assertEqual(self.call(W,PATH,OUT),FAIL)
        self.assertEqual(self.errors[-1],87)

    def test_seeded_named_extents_never_allocate_or_advance(self):
        rng=random.Random(0x160017)
        for tree in (False,True):
            files={f"d/a{i}":rng.randbytes(i) for i in range(32)}
            self.setup_table(files,tree)
            handles=[self.table.open(name) for name in files]
            positions=[rng.randrange(100) for _ in handles]
            for h,p in zip(handles,positions):
                self.table.seek(h,p,allow_past_end=True)
            nxt=self.table._next_handle
            for _ in range(2048):
                i=rng.randrange(32)
                name=f"D/A{i}"
                ap=rng.choice((A,W))
                ptr=self.path(name,ap==W)
                self.assertEqual(self.call(ap,ptr,OUT),i)
                self.assertEqual(self.mem.read(OUT,4),bytes(4))
                h=handles[i]
                self.assertEqual(self.call(EXT,h,8,OUT+8,16),1)
                self.assertEqual(self.mem.read(OUT+8,16),struct.pack("<Q8x",i))
                self.assertEqual(self.table.seek(h,0,1,allow_past_end=True),positions[i])
            self.assertEqual(self.table._next_handle,nxt)

    def test_real_repeated_iat_all_backends(self):
        image=parse_pe(guest())
        for name in (A,W):
            self.assertIn(("kernel32.dll",name),file_service_placeholders())
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,win32_threads=True,return_from_entry=True)
        for tree in (False,True):
            for backend in backends():
                cpu=create_pe_cpu(image,return_from_entry=True,win32_threads=True,
                                  files={"asset":b"abcdef"},file_tree=tree,backend=backend)
                try:
                    cpu.memory.write(IMAGE_BASE+0x3000,b"!"*0x100)
                    cpu.run(1000)
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3000,16),bytes(16))
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3020,28),RECORDS[16])
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3040,4),RECORDS[17])
                    self.assertEqual(struct.unpack("<7I",cpu.memory.read(IMAGE_BASE+0x3080,28)),
                                     (6,6,6,6,1,1,1),backend)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()


def guest():
    names=("CreateFileW",W,W,A,A,EXT,EXT,"CloseHandle")
    iats=[0x2200+8*i for i in range(len(names))]
    code=bytearray.fromhex("48 83 ec 38")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(i):rel("ff 15",iats[i])
    def save(i):rel("89 05",0x3080+4*i)
    rel("48 8d 0d",0x2580)
    emit("31 d2 45 31 c0 45 31 c9")
    emit("48 c7 44 24 20 03 00 00 00 48 c7 44 24 28 00 00 00 00 48 c7 44 24 30 00 00 00 00")
    call(0);emit("48 89 c3")
    for i in range(1,5):
        rel("48 8d 0d",0x2580 if i<=2 else 0x25a0)
        rel("48 8d 15",0x3000+4*(i-1))
        call(i);save(i-1)
    for i,cls,out,n in ((5,16,0x3020,28),(6,17,0x3040,4)):
        emit("48 89 d9 ba");code.extend(struct.pack("<I",cls))
        rel("4c 8d 05",out);emit("41 b9");code.extend(struct.pack("<I",n))
        call(i);save(i-1)
    emit("48 89 d9");call(7);save(6)
    emit("48 83 c4 38 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2100,0,0,0x2300,0x2200)
    struct.pack_into("<IIIII",data,0x454,0,0,0,0,0)
    data[0x700:0x70d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x2340+0x30*i
        struct.pack_into("<Q",data,0x500+i*8,rva)
        struct.pack_into("<Q",data,0x600+i*8,rva)
        raw=b"\0\0"+name.encode()+b"\0";at=0x400+rva-0x2000
        data[at:at+len(raw)]=raw
    data[0x980:0x98c]="asset\0".encode("utf-16-le")
    data[0x9a0:0x9a6]=b"asset\0"
    return data
