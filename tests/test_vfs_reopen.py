"""Reopen immutable virtual file identities with independent positions."""
import itertools
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from tests.test_sse41_extrema import backends
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import VirtualFiles, file_services, INVALID_HANDLE, MAX_FILE_HANDLES

READ,DATA,ATTR=0x80000000,1,0x80
ACCESS=(0,DATA,ATTR,DATA|ATTR,READ)
HIGH=0xfacebeef00000000
NAME,OUT=0x10000,0x20000


def rights(access):
    return 3 if access&READ else int(bool(access&DATA)) | (int(bool(access&ATTR))<<1)


class ReopenTests(unittest.TestCase):
    def make(self,tree=False):
        self.table=VirtualFiles({"d/a":b"abcdef","other/a":b"xyz"} if tree
                                else {"a":b"abcdef","b":b"xyz"},tree=tree)
        self.mem=Memory()
        self.mem.map(NAME,512,"rw")
        self.mem.map(OUT,512,"rw")
        self.err=[42]
        self.api=file_services(self.table,self.mem,set_last_error=self.err.append)

    def call(self,name,*args):
        return self.api["kernel32.dll",name](*args)

    def open(self,name,access,share,flags=0):
        self.mem.write(NAME,name.encode("utf-16-le")+bytes(2))
        return self.call("CreateFileW",NAME,HIGH|access,HIGH|share,0,3,flags,0)

    def reopen(self,handle,access,share,flags=0):
        return self.call("ReOpenFile",handle,HIGH|access,HIGH|share,HIGH|flags)

    def test_all_access_subsets_and_two_way_share_masks(self):
        for tree in (False,True):
            self.make(tree)
            for original,new,old_share,new_share in itertools.product(ACCESS,ACCESS,range(8),range(8)):
                h=self.open("d/a" if tree else "a",original,old_share)
                self.assertNotEqual(h,INVALID_HANDLE)
                before=self.table._next_handle
                errors=len(self.err)
                old,wanted=rights(original),rights(new)
                expected=(5 if wanted&~old else
                          32 if wanted&1 and not (old_share&1 and new_share&1) else 0)
                other=self.reopen(h,new,new_share)
                if expected:
                    self.assertEqual(other,INVALID_HANDLE)
                    self.assertEqual(self.err[errors:],[expected])
                    self.assertEqual(self.table._next_handle,before)
                else:
                    self.assertEqual(other,before)
                    self.assertEqual(len(self.err),errors)
                    self.assertEqual(self.table.information(h,18),self.table.information(other,18))
                    self.assertEqual(self.table.read(other,1),b"a" if wanted&1 else None)
                    self.assertEqual(self.table.close(other),1)
                self.assertEqual(self.table.handle_count(),1)
                self.assertEqual(self.table.close(h),1)

    def test_reopen_identity_after_cwd_change_and_independent_cursors(self):
        self.make(True)
        self.assertEqual(self.table.change_directory("d"),0)
        h=self.open("a",READ,1)
        self.assertEqual(self.table.read(h,2),b"ab")
        alias,error=self.table.duplicate(h)
        self.assertEqual(error,0)
        self.assertEqual(self.table.change_directory(r"C:\Xpider\other"),0)
        other=self.open("a",READ,1)
        self.assertEqual(self.table.read(other,3),b"xyz")
        fresh=self.reopen(alias,DATA,7)
        self.assertNotEqual(fresh,INVALID_HANDLE)
        self.assertEqual(self.table.final_path(h),self.table.final_path(fresh))
        self.assertNotEqual(self.table.final_path(other),self.table.final_path(fresh))
        self.assertEqual(self.table.read(fresh,3),b"abc")
        self.assertEqual(self.table.read(alias,2),b"cd")
        self.assertEqual(self.table.read(h,2),b"ef")
        self.assertEqual(self.table.close(h),1)
        self.assertEqual(self.table.close(alias),1)
        self.assertEqual(self.table.read(fresh,3),b"def")
        self.assertEqual(self.table.close(fresh),1)
        self.assertEqual(self.table.close(other),1)

    def test_reduced_rights_and_mapping_lifetime(self):
        self.make()
        h=self.open("a",READ,1)
        metadata=self.reopen(h,ATTR,0)
        zero=self.reopen(metadata,0,0)
        data=self.reopen(h,DATA,1)
        self.assertNotEqual(data,INVALID_HANDLE)
        self.assertEqual(self.table.read(metadata,1),None)
        self.assertEqual(self.table.read(zero,1),None)
        self.assertEqual(self.reopen(metadata,DATA,1),INVALID_HANDLE)
        self.assertEqual(self.err[-1],5)
        self.assertEqual(self.reopen(data,READ,1),INVALID_HANDLE)
        self.assertEqual(self.err[-1],5)
        self.assertEqual(self.call("GetFileTime",metadata,OUT,0,0),1)
        self.assertEqual(self.call("GetFileTime",data,OUT,0,0),0)
        self.assertEqual(self.err[-1],5)
        mapping,error=self.table.create_mapping(data,0)
        self.assertEqual(error,0)
        self.assertEqual(self.table.close(data),1)
        self.assertEqual(self.table.close(h),1)
        # A nonparticipating metadata reopen cannot constrain another
        # data open; mapping snapshots likewise remain independent.
        exclusive=self.open("a",DATA,0)
        self.assertNotEqual(exclusive,INVALID_HANDLE)
        self.assertEqual(self.reopen(exclusive,DATA,7),INVALID_HANDLE)
        self.assertEqual(self.err[-1],32)
        view,error=self.table.map_view(self.mem,mapping,0,6)
        self.assertEqual(error,0)
        self.assertEqual(self.mem.read(view,6),b"abcdef")
        for handle in (exclusive,metadata,zero,mapping):
            self.assertEqual(self.table.close(handle),1)

    def test_wrong_kind_unsupported_flags_and_nonallocating_failures(self):
        self.make(True)
        h=self.open("d/a",READ,1)
        directory=self.open("d",READ,1,0x02000000)
        mapping,error=self.table.create_mapping(h,0)
        self.assertEqual(error,0)
        closed=self.reopen(h,DATA,1)
        self.assertEqual(self.table.close(closed),1)
        before=self.table._next_handle
        for invalid in (0,INVALID_HANDLE,closed,mapping,h|HIGH):
            self.assertEqual(self.reopen(invalid,0,0),INVALID_HANDLE)
            self.assertEqual(self.err[-1],6)
        self.assertEqual(self.reopen(directory,0,0),INVALID_HANDLE)
        self.assertEqual(self.err[-1],87)
        for access,share,flags in ((0x40000000,1,0),(READ,8,0),
                                   *((READ,1,1<<bit) for bit in range(32))):
            self.assertEqual(self.reopen(h,access,share,flags),INVALID_HANDLE)
            self.assertEqual(self.err[-1],87)
        for share in (-1,8,True,[],1<<64):
            self.assertEqual(self.table.reopen_file(h,readable=True,read_attributes=True,
                                                    share=share),(INVALID_HANDLE,87))
        self.assertEqual(self.table._next_handle,before)
        self.assertEqual(self.table.handle_count(),3)
        self.assertEqual(self.table.seek(h,0,1),0)

    def test_shared_quota_and_no_reuse_after_close(self):
        self.make()
        first=self.open("a",READ,1)
        copies=[self.reopen(first,READ,1) for _ in range(MAX_FILE_HANDLES-1)]
        self.assertEqual(len(set(copies)),MAX_FILE_HANDLES-1)
        self.assertNotIn(INVALID_HANDLE,copies)
        before=self.table._next_handle
        self.assertEqual(self.reopen(first,0,0),INVALID_HANDLE)
        self.assertEqual(self.err[-1],8)
        self.assertEqual(self.table._next_handle,before)
        self.assertEqual(self.table.close(copies.pop()),1)
        self.assertEqual(self.reopen(first,DATA,1),before)
        self.assertEqual(self.table.handle_count(),MAX_FILE_HANDLES)


def guest(threads):
    names=("CreateFileW","ReOpenFile","ReadFile","CloseHandle")+(("GetLastError","SetLastError") if threads else ())
    iat={name:0x2200+i*8 for i,name in enumerate(names)}
    code=bytearray.fromhex("48 83 ec 38")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(name):rel("ff 15",iat[name])
    def save(i):rel("89 05",0x3100+4*i)
    def slot(offset,value):emit("48 c7 44 24 "+f"{offset:02x} "+struct.pack("<I",value).hex())
    def imm(prefix,value):emit(prefix+" "+struct.pack("<I",value).hex())
    def reopen(access,share):
        emit("48 89 d9");imm("ba",access);imm("41 b8",share);emit("45 31 c9")
        call("ReOpenFile")
    def read(reg,address):
        emit(reg);rel("48 8d 15",address);imm("41 b8",2)
        rel("4c 8d 0d",0x3080);slot(0x20,0);call("ReadFile")
    rel("48 8d 0d",0x3000)
    imm("ba",READ);imm("41 b8",1);emit("45 31 c9")
    slot(0x20,3);slot(0x28,0);slot(0x30,0)
    call("CreateFileW");emit("48 89 c3");save(0)
    read("48 89 d9",0x3060);save(1)
    reopen(DATA,0);save(2)
    if threads:call("GetLastError");save(3)
    if threads:imm("b9",42);call("SetLastError")
    reopen(DATA,1);emit("49 89 c4");save(4)
    if threads:call("GetLastError");save(5)
    read("4c 89 e1",0x3064);save(6)
    read("48 89 d9",0x3068);save(7)
    emit("48 89 d9");call("CloseHandle")
    read("4c 89 e1",0x306c);save(8)
    emit("4c 89 e1");call("CloseHandle")
    emit("48 83 c4 38 31 c0 c3")
    assert len(code)<=0x200
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2100,0,0,0x2300,0x2200)
    struct.pack_into("<IIIII",data,0x454,0,0,0,0,0)
    data[0x700:0x70d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x2340+0x30*i
        struct.pack_into("<Q",data,0x500+i*8,rva)
        struct.pack_into("<Q",data,0x600+i*8,rva)
        raw=b"\0\0"+name.encode()+b"\0"
        at=0x400+rva-0x2000
        data[at:at+len(raw)]=raw
    return parse_pe(data)


class ReopenGuestTests(unittest.TestCase):
    def test_named_reopen_on_four_engines_with_optional_last_error(self):
        for threads in (False,True):
            image=guest(threads)
            with self.assertRaises(PEExecutionError):create_pe_cpu(image,win32_threads=threads)
            for backend in backends():
                cpu=create_pe_cpu(image,return_from_entry=True,backend=backend,
                                  files={"asset":b"abcdef"},win32_threads=threads)
                try:
                    base=image.image_base
                    cpu.memory.write(base+0x3000,"ASSET".encode("utf-16-le")+bytes(2))
                    cpu.run(1000)
                    self.assertEqual(struct.unpack("<9I",cpu.memory.read(base+0x3100,36)),
                                     (0x20000,1,0xffffffff,32 if threads else 0,
                                      0x20001,42 if threads else 0,1,1,1))
                    self.assertEqual(cpu.memory.read(base+0x3060,14)[::4],b"aacc")
                    self.assertEqual([cpu.memory.read(base+addr,2) for addr in
                                      (0x3060,0x3064,0x3068,0x306c)],
                                     [b"ab",b"ab",b"cd",b"cd"])
                    self.assertEqual(cpu.files.handle_count(),0)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
