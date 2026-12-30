"""Read-only sharing over explicit file identities; never a host file lock."""
import itertools
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from tests.test_sse41_extrema import backends
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.threads import CURRENT_PROCESS
from xpider_emu.vfs import VirtualFiles, file_services, INVALID_HANDLE

A,W,OUT=0x10000,0x20000,0x30000
HIGH=0xfacebeef00000000
READ,DATA,ATTR=0x80000000,1,0x80
BACKUP=0x02000000
ACCESS=(0,ATTR,DATA,DATA|ATTR,READ)
READING=lambda access: bool(access&(READ|DATA))


class ShareTests(unittest.TestCase):
    def make(self,tree=False):
        self.mem=Memory()
        for address in (A,W,OUT):self.mem.map(address,512,"rw",b"!"*512)
        files={"d/a":b"abcdef","d/b":b"1234","other/a":b"xyz"} if tree else {"a":b"abcdef","b":b"1234"}
        self.table=VirtualFiles(files,tree=tree)
        self.errors=[42]
        self.api=file_services(self.table,self.mem,set_last_error=self.errors.append)

    def call(self,name,*args):return self.api["kernel32.dll",name](*args)

    def open(self,path,access,share,wide=True,directory=False):
        address=W if wide else A
        raw=path.encode("utf-16-le" if wide else "ascii")+(b"\0\0" if wide else b"\0")
        self.mem.write(address,raw)
        return self.call("CreateFileW" if wide else "CreateFileA",address,HIGH|access,
                         HIGH|share,0,HIGH|3,HIGH|(BACKUP if directory else 0),0)

    def duplicate(self,handle):
        self.assertEqual(self.call("DuplicateHandle",CURRENT_PROCESS,handle,CURRENT_PROCESS,
                                   OUT,0,0,2),1)
        return struct.unpack("<Q",self.mem.read(OUT,8))[0]

    def test_all_two_open_share_masks_and_access_pairs(self):
        for tree,directory,first_path,second_path in (
                (False,False,"C:/ignored/A","a"),
                (True,False,"d/a","C:/Xpider/D/A"),
                (True,True,"d","C:/Xpider/D")):
            self.make(tree)
            for a,b,first,second in itertools.product(ACCESS,ACCESS,range(8),range(8)):
                h=self.open(first_path,a,first,wide=True,directory=directory)
                self.assertNotEqual(h,INVALID_HANDLE)
                before=self.table._next_handle
                errors=len(self.errors)
                other=self.open(second_path,b,second,wide=False,directory=directory)
                compatible=not (READING(a) and READING(b)) or bool(first&1 and second&1)
                if compatible:
                    self.assertNotEqual(other,INVALID_HANDLE)
                    self.assertNotEqual(other,h)
                    self.assertEqual(self.table._next_handle,before+1)
                    self.assertEqual(len(self.errors),errors)
                    self.assertEqual(self.table.information(h,18),self.table.information(other,18))
                    self.assertEqual(self.table.close(other),1)
                else:
                    self.assertEqual(other,INVALID_HANDLE)
                    self.assertEqual(self.errors[errors:],[32])
                    self.assertEqual(self.table._next_handle,before)
                self.assertEqual(self.table.handle_count(),1)
                self.assertEqual(self.table.close(h),1)
                self.assertEqual(self.table.handle_count(),0)

    def test_exclusive_alias_lifetime_and_distinct_file_identity(self):
        self.make(True)
        h=self.open("d/a",READ,0)
        self.assertNotEqual(h,INVALID_HANDLE)
        dup=self.duplicate(h)
        metadata=self.open("d/a",ATTR,0,False)
        other=self.open("other/a",READ,0,False)
        self.assertEqual(self.table.read(other,3),b"xyz")
        self.assertEqual(self.table.read(h,2),b"ab")
        self.assertEqual(self.table.close(h),1)
        before=self.table._next_handle
        self.assertEqual(self.open(r"\\?\C:\Xpider\D\A",DATA,7),INVALID_HANDLE)
        self.assertEqual(self.errors[-1],32)
        self.assertEqual(self.table._next_handle,before)
        self.assertEqual(self.table.read(dup,2),b"cd")
        self.assertEqual(self.table.read(metadata,1),None)
        mapping,error=self.table.create_mapping(dup,0)
        self.assertEqual(error,0)
        self.assertEqual(self.table.close(dup),1)
        opened=self.open("d/a",READ,0,False)
        self.assertNotEqual(opened,INVALID_HANDLE)
        self.assertEqual(self.table.read(opened,6),b"abcdef")
        # Independent immutable mapping snapshots do not retain the
        # share mode of a closed file reference in this virtual model.
        view,error=self.table.map_view(self.mem,mapping,0,6)
        self.assertEqual(error,0)
        self.assertEqual(self.mem.read(view,6),b"abcdef")
        self.assertEqual(self.table.close(opened),1)
        self.assertEqual(self.table.close(metadata),1)
        self.assertEqual(self.table.close(other),1)
        self.assertEqual(self.table.close(mapping),1)

    def test_list_directory_sharing_independent_of_child_data(self):
        self.make(True)
        h=self.open("d",READ,0,directory=True)
        self.assertNotEqual(h,INVALID_HANDLE)
        dup=self.duplicate(h)
        meta=self.open("d",ATTR,0,False,True)
        child=self.open("d/a",READ,0,False)
        self.assertEqual(self.table.read(child,2),b"ab")
        self.assertEqual(self.table.close(h),1)
        self.assertEqual(self.open("C:/Xpider/d",DATA,7,directory=True),INVALID_HANDLE)
        self.assertEqual(self.errors[-1],32)
        self.assertEqual(self.table.close(dup),1)
        shared=self.open("d",DATA,1,directory=True)
        self.assertNotEqual(shared,INVALID_HANDLE)
        self.assertEqual(self.open("d",DATA,0,False,True),INVALID_HANDLE)
        self.assertEqual(self.errors[-1],32)
        self.assertNotEqual(self.open("d",DATA,3,False,True),INVALID_HANDLE)
        self.assertEqual(self.table.close(meta),1)

    def test_seeded_open_duplicate_close_and_cursor_ledger(self):
        rng=random.Random(92198)
        for tree in (False,True):
            self.make(tree)
            names=("d/a","d/b","other/a") if tree else ("a","b")
            data=(b"abcdef",b"1234",b"xyz") if tree else (b"abcdef",b"1234")
            refs={};objects={};serial=0;issued=set()
            for step in range(4096):
                op=rng.randrange(5)
                if not refs or (op==0 and len(refs)<64):
                    index=rng.randrange(len(names))
                    access=rng.choice(ACCESS);share=rng.randrange(8)
                    participating=[objects[serial_] for serial_ in set(refs.values())
                                   if objects[serial_][0]==index and objects[serial_][1]]
                    compatible=not READING(access) or not participating or (
                        bool(share&1) and all(obj[2]&1 for obj in participating))
                    before=self.table._next_handle;errors=len(self.errors)
                    alias=names[index].upper() if step%2 else names[index]
                    handle=self.open(alias,access,share,wide=bool(step%2))
                    if compatible:
                        self.assertNotEqual(handle,INVALID_HANDLE)
                        self.assertNotIn(handle,issued);issued.add(handle)
                        self.assertEqual(len(self.errors),errors)
                        refs[handle]=serial
                        objects[serial]=[index,READING(access),share,0];serial+=1
                    else:
                        self.assertEqual(handle,INVALID_HANDLE)
                        self.assertEqual(self.errors[errors:],[32])
                        self.assertEqual(self.table._next_handle,before)
                else:
                    handle=rng.choice(tuple(refs));obj=refs[handle];entry=objects[obj]
                    if op==1 and len(refs)<64:
                        dup=self.duplicate(handle)
                        self.assertNotIn(dup,issued);issued.add(dup);refs[dup]=obj
                    elif op==2:
                        size=rng.randrange(7)
                        expected=data[entry[0]][entry[3]:entry[3]+size] if entry[1] else None
                        self.assertEqual(self.table.read(handle,size),expected)
                        if entry[1]:entry[3]+=len(expected)
                    elif op==3:
                        pos=rng.randrange(11)
                        self.assertEqual(self.table.seek(handle,pos,allow_past_end=True),pos if entry[1] else None)
                        if entry[1]:entry[3]=pos
                    else:
                        self.assertEqual(self.table.close(handle),1)
                        self.assertEqual(self.table.close(handle),0)
                        del refs[handle]
                self.assertEqual(self.table.handle_count(),len(refs))
                for handle,obj in refs.items():
                    entry=objects[obj]
                    self.assertEqual(self.table.seek(handle,0,1,allow_past_end=True),entry[3] if entry[1] else None)
            for handle in refs:self.assertEqual(self.table.close(handle),1)
            self.assertEqual(self.table.handle_count(),0)

    def test_invalid_requests_preserve_share_state_and_allocator(self):
        self.make(True)
        h=self.open("d/a",READ,0);before=self.table._next_handle
        for share in (-1,8,True,[],1<<64):
            self.assertEqual(self.table.open_checked("d/a",share=share),(INVALID_HANDLE,87))
            self.assertEqual(self.table.open_directory("d",share=share),(INVALID_HANDLE,87))
        for path,error in (("missing",2),("x/a",3),("C:/foreign/a",87)):
            self.assertEqual(self.open(path,READ,1),INVALID_HANDLE)
            self.assertEqual(self.errors[-1],error)
        self.assertEqual(self.open("d/a",READ,8),INVALID_HANDLE)
        self.assertEqual(self.errors[-1],87)
        self.assertEqual(self.open("d/a",0x40000000,1),INVALID_HANDLE)
        self.assertEqual(self.errors[-1],87)
        self.assertEqual(self.table._next_handle,before)
        self.assertEqual(self.open("d/a",DATA,1),INVALID_HANDLE)
        self.assertEqual(self.errors[-1],32)
        self.assertEqual(self.table._next_handle,before)
        self.assertEqual(self.table.close(h),1)
        self.assertEqual(self.table.open_checked("d/a",share=0),(before,0))


def guest(threads):
    names=("CreateFileW","CreateFileA","DuplicateHandle","CloseHandle")+(("GetLastError","SetLastError") if threads else ())
    iat={name:0x2200+i*8 for i,name in enumerate(names)}
    code=bytearray.fromhex("48 83 ec 38")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(name):rel("ff 15",iat[name])
    def save(i):rel("89 05",0x3100+4*i)
    def slot(offset,value):emit("48 c7 44 24 "+f"{offset:02x} "+struct.pack("<I",value).hex())
    def imm(prefix,value):emit(prefix+" "+struct.pack("<I",value).hex())
    def open_(wide,access,share):
        rel("48 8d 0d",0x3000 if wide else 0x3040)
        imm("ba",access);imm("41 b8",share);emit("45 31 c9")
        slot(0x20,3);slot(0x28,0);slot(0x30,0)
        call("CreateFileW" if wide else "CreateFileA")
    open_(True,READ,0);emit("48 89 c3");save(0)
    open_(False,READ,1);save(1)
    if threads:call("GetLastError");save(2)
    open_(False,ATTR,0);emit("49 89 c4");save(3)
    emit("48 c7 c1 ff ff ff ff 48 89 da 49 c7 c0 ff ff ff ff")
    rel("4c 8d 0d",0x3060)
    slot(0x20,0);slot(0x28,0);slot(0x30,2);call("DuplicateHandle");save(4)
    emit("48 89 d9");call("CloseHandle")
    open_(False,READ,1);save(5)
    if threads:call("GetLastError");save(6)
    rel("48 8b 0d",0x3060);call("CloseHandle")
    if threads:imm("b9",42);call("SetLastError")
    open_(False,READ,1);save(7);emit("48 89 c1");call("CloseHandle")
    if threads:call("GetLastError");save(8)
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


class ShareGuestTests(unittest.TestCase):
    def test_named_opens_and_aliases_on_four_engines(self):
        for threads in (False,True):
            image=guest(threads)
            with self.assertRaises(PEExecutionError):create_pe_cpu(image,win32_threads=threads)
            for backend in backends():
                cpu=create_pe_cpu(image,return_from_entry=True,backend=backend,
                                  files={"asset":b"data"},win32_threads=threads)
                try:
                    base=image.image_base
                    cpu.memory.write(base+0x3000,"C:/guest/ASSET".encode("utf-16-le")+bytes(2))
                    cpu.memory.write(base+0x3040,b"asset\0")
                    cpu.run(1000)
                    self.assertEqual(struct.unpack("<9I",cpu.memory.read(base+0x3100,36)),
                                     (0x20000,0xffffffff,32 if threads else 0,
                                      0x20001,1,0xffffffff,32 if threads else 0,0x20003,42 if threads else 0))
                    self.assertEqual(cpu.files.handle_count(),0)
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
