"""Specific immutable-file data/attribute rights and directory isolation."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_sse41_extrema import backends
from tests.test_vfs_time import STAMP
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import VirtualFiles, file_services, INVALID_HANDLE

DATA=1
ATTR=0x80
READ=0x80000000
BACKUP=0x02000000
HIGH=0xbadcafe000000000
CURRENT=(1<<64)-1
PATH=0x1000
OUT=0x2000
COUNT=0x3000
RIGHTS=(0,DATA,ATTR,DATA|ATTR,READ,READ|DATA,READ|ATTR,READ|DATA|ATTR)


class AccessTests(unittest.TestCase):
    def make(self, tree=False):
        self.mem=Memory()
        for addr,size in ((PATH,1024),(OUT,1024),(COUNT,64)):
            self.mem.map(addr,size,"rw",b"!"*size)
        self.table=VirtualFiles({"d/asset" if tree else "asset":b"abcdef"},tree=tree)
        self.errors=[123]
        self.api=file_services(self.table,self.mem,set_last_error=self.errors.append)

    def call(self,name,*args):return self.api["kernel32.dll",name](*args)

    def open(self,name,access,wide=False,flags=0):
        self.mem.write(PATH,(name+"\0").encode("utf-16-le" if wide else "ascii"))
        return self.call("CreateFileW" if wide else "CreateFileA",PATH,HIGH|access,
                         HIGH|7,0,HIGH|3,HIGH|flags,0)

    def duplicate(self,h):
        self.assertEqual(self.call("DuplicateHandle",CURRENT,h,CURRENT,COUNT+8,
                                   HIGH|READ,0,HIGH|2),1)
        return int.from_bytes(self.mem.read(COUNT+8,8),"little")

    def test_all_masks_flat_tree_and_narrow_wide(self):
        for tree in (False,True):
            self.make(tree)
            name="d/asset" if tree else "asset"
            for wide in (False,True):
                for access in RIGHTS:
                    h=self.open(name,access,wide)
                    self.assertNotEqual(h,INVALID_HANDLE)
                    data=bool(access&(READ|DATA));attrs=bool(access&(READ|ATTR))
                    self.mem.write(OUT,b"!"*1024)
                    self.mem.write(COUNT,b"!"*64)
                    before=self.errors[:]
                    self.assertEqual(self.call("GetFileSizeEx",h,OUT),1)
                    self.assertEqual(self.mem.read(OUT,8),struct.pack("<Q",6))
                    self.assertEqual(self.call("GetFileInformationByHandle",h,OUT+32),1)
                    self.assertEqual(self.errors,before)
                    self.assertEqual(self.call("GetFileTime",h,OUT+100,OUT+108,OUT+116),int(attrs))
                    self.assertEqual(self.mem.read(OUT+100,24),STAMP*3 if attrs else b"!"*24)
                    if not attrs:self.assertEqual(self.errors[-1],5)
                    self.assertEqual(self.call("ReadFile",h,OUT+200,2,COUNT,0),int(data))
                    self.assertEqual(self.mem.read(OUT+200,2),b"ab" if data else b"!!")
                    self.assertEqual(self.mem.read(COUNT,4),struct.pack("<I",2) if data else b"!"*4)
                    self.assertEqual(self.call("SetFilePointerEx",h,1,OUT+208,0),int(data))
                    if not data:
                        self.assertEqual(self.errors[-1],5)
                        self.assertEqual(self.mem.read(OUT+208,8),b"!"*8)
                    mapping=self.call("CreateFileMappingW",h,0,2,0,0,0)
                    self.assertEqual(bool(mapping),data)
                    if mapping:self.assertEqual(self.call("CloseHandle",mapping),1)
                    else:self.assertEqual(self.errors[-1],5)
                    self.assertEqual(self.call("CloseHandle",h),1)

    def test_distinct_rights_survive_aliases_without_upgrading(self):
        self.make(True)
        for access in RIGHTS:
            h=self.open("d/asset",access)
            dup=self.duplicate(h)
            data=bool(access&(READ|DATA));attrs=bool(access&(READ|ATTR))
            if data:
                self.assertEqual(self.table.read(h,2),b"ab")
                self.assertEqual(self.table.read(dup,2),b"cd")
                self.assertEqual(self.table.seek(h,0,1),4)
            else:
                self.assertIsNone(self.table.read(dup,2))
                self.assertIsNone(self.table.seek(h,0,1))
            self.assertEqual(self.table.close(h),1)
            self.assertEqual(self.call("GetFileTime",dup,0,0,0),int(attrs))
            if not attrs:self.assertEqual(self.errors[-1],5)
            self.assertEqual(self.table.read(dup,10),b"ef" if data else None)
            self.assertEqual(self.table.size(dup),6)
            self.assertEqual(self.table.close(dup),1)
            self.assertEqual(self.call("GetFileTime",dup,OUT,0,0),0)
            self.assertEqual(self.errors[-1],6)

    def test_directory_listing_and_attributes_independent(self):
        self.make(True)
        for wide in (False,True):
            for access in RIGHTS:
                h=self.open("d",access,wide,BACKUP)
                self.assertNotEqual(h,INVALID_HANDLE)
                data=bool(access&(READ|DATA));attrs=bool(access&(READ|ATTR))
                self.mem.write(OUT,b"!"*1024)
                self.assertEqual(self.call("GetFileTime",h,OUT,0,0),int(attrs))
                self.assertEqual(self.mem.read(OUT,8),STAMP if attrs else b"!"*8)
                self.assertEqual(self.call("GetFileInformationByHandleEx",h,23,OUT+16,4),int(attrs))
                self.assertEqual(self.mem.read(OUT+16,4),bytes(4) if attrs else b"!"*4)
                self.assertEqual(self.call("GetFileInformationByHandleEx",h,14,OUT+64,128),int(data))
                if data:self.assertEqual(self.mem.read(OUT+64+68,10),"asset".encode("utf-16-le"))
                else:self.assertEqual(self.mem.read(OUT+64,128),b"!"*128)
                self.assertEqual(self.call("ReadFile",h,OUT+256,1,COUNT,0),0)
                self.assertEqual(self.errors[-1],5)
                self.assertEqual(self.call("CreateFileMappingW",h,0,2,0,0,0),0)
                self.assertEqual(self.errors[-1],5)
                self.assertEqual(self.call("CloseHandle",h),1)

    def test_invalid_rights_and_exact_output_spans(self):
        for tree in (False,True):
            self.make(tree)
            before=self.table._next_handle
            name="d/asset" if tree else "asset"
            other_bits=[1<<i for i in range(32) if (1<<i)&(DATA|ATTR|READ)==0]
            for mask in other_bits:
                for wide in (False,True):
                    self.assertEqual(self.open(name,mask|ATTR,wide),INVALID_HANDLE)
                    self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.table._next_handle,before)
            h=self.open(name,ATTR)
            self.mem.map((1<<64)-8,8,"rw",b"?"*8)
            self.mem.map(0x4000,8,"r",b"?"*8)
            self.mem.map(0x5000,4,"rw",b"?"*4)
            self.mem.map(0x5004,4,"rw",b"?"*4)
            for ptr in (OUT+1017,(1<<64)-7,0x4000,0x5000):
                self.assertEqual(self.call("GetFileTime",h,OUT,ptr,0),0)
                self.assertEqual(self.errors[-1],87)
                self.assertEqual(self.mem.read(OUT,1024),b"!"*1024)
            self.assertEqual(self.call("GetFileTime",h,OUT,OUT+4,0),0)
            self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.call("GetFileTime",h,(1<<64)-8,0,0),1)
            self.assertEqual(self.mem.read((1<<64)-8,8),STAMP)

    def test_seeded_open_duplicate_close_and_cursor_ledger(self):
        rng=random.Random(0x1481)
        for tree in (False,True):
            self.make(tree)
            ids={};entries={};serial=0
            name="d/asset" if tree else "asset"
            for step in range(2048):
                if not ids or rng.randrange(5)==0:
                    access=rng.choice(RIGHTS)
                    h=self.open(name,access,bool(rng.getrandbits(1)))
                    self.assertNotEqual(h,INVALID_HANDLE)
                    ids[h]=serial
                    entries[serial]=[bool(access&(READ|DATA)),bool(access&(READ|ATTR)),0]
                    serial+=1
                else:
                    h=rng.choice(tuple(ids));entry=entries[ids[h]]
                    action=rng.randrange(4)
                    if action==0:
                        alias=self.duplicate(h)
                        ids[alias]=ids[h]
                    elif action==1:
                        n=rng.randrange(10);pos=entry[2]
                        want=b"abcdef"[pos:pos+n] if entry[0] else None
                        self.assertEqual(self.table.read(h,n),want)
                        if entry[0]:entry[2]+=len(want)
                    elif action==2:
                        pos=rng.randrange(10)
                        self.assertEqual(self.table.seek(h,pos,allow_past_end=True),pos if entry[0] else None)
                        if entry[0]:entry[2]=pos
                    else:
                        self.assertEqual(self.table.close(h),1)
                        del ids[h]
                for h,identifier in ids.items():
                    data,attrs,pos=entries[identifier]
                    self.assertEqual(self.table.seek(h,0,1,allow_past_end=True),pos if data else None)
                    self.assertEqual(self.call("GetFileTime",h,0,0,0),int(attrs))
                    self.assertEqual(self.table.size(h),6)

    def test_real_win64_specific_access_and_repeated_iat(self):
        image=guest()
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,win32_threads=True,
                              files={"asset":b"abcdef"},backend=backend)
            try:
                cpu.run(1000)
                base=IMAGE_BASE+0x3000
                self.assertEqual(struct.unpack("<8I",cpu.memory.read(base,32)),
                                 (1,0,1,0,1,5,5,1),backend)
                self.assertEqual(cpu.memory.read(base+0x40,8),STAMP)
                self.assertEqual(cpu.memory.read(base+0x50,2),b"ab")
                self.assertEqual(cpu.memory.read(base+0x60,8),bytes(8))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()


def guest():
    names=("CreateFileW","CreateFileW","ReadFile","GetFileTime","GetLastError","CloseHandle")
    code=bytearray.fromhex("48 83 ec 38")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(i):rel("ff 15",0x2200+i*8)
    def save(i):rel("89 05",0x3000+i*4)
    def opened(i,access):
        rel("48 8d 0d",0x2580)
        emit("48 ba");code.extend(struct.pack("<Q",HIGH|access))
        emit("45 31 c0 45 31 c9 48 c7 44 24 20 03 00 00 00 48 c7 44 24 28 00 00 00 00 48 c7 44 24 30 00 00 00 00")
        call(i);emit("48 89 c3")
    def time(out):
        emit("48 89 d9");rel("48 8d 15",out);emit("45 31 c0 45 31 c9");call(3)
    def read(out):
        emit("48 89 d9");rel("48 8d 15",out);emit("41 b8 02 00 00 00")
        rel("4c 8d 0d",0x3070);emit("48 c7 44 24 20 00 00 00 00");call(2)
    opened(0,ATTR);time(0x3040);save(0);read(0x3050);save(1)
    call(4);save(5);emit("48 89 d9");call(5);save(2)
    opened(1,DATA);time(0x3060);save(3);call(4);save(6)
    read(0x3050);save(4);emit("48 89 d9");call(5);save(7)
    emit("48 83 c4 38 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2100,0,0,0x2300,0x2200)
    data[0x700:0x70d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x2340+0x30*i
        struct.pack_into("<Q",data,0x500+i*8,rva)
        struct.pack_into("<Q",data,0x600+i*8,rva)
        raw=b"\0\0"+name.encode()+b"\0"
        at=0x400+rva-0x2000;data[at:at+len(raw)]=raw
    raw="asset\0".encode("utf-16-le")
    data[0x980:0x980+len(raw)]=raw
    return parse_pe(data)
