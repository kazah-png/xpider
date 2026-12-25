"""Metadata-only directory handles in the explicit immutable guest tree."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_vfs import IMAGE_BASE
from tests.test_vfs_information import guest, PATH_RVA, expected_legacy, expected_extended
from tests.test_vfs_time import STAMP
from xpider_emu import codegen
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.vfs import INVALID_HANDLE, VirtualFiles, file_services

PATH=0x1000
OUT=0x2000
BACKUP=0x02000000
GENERIC_READ=0x80000000
READ_ATTRIBUTES=0x80
LEGACY="GetFileInformationByHandle"
EXTENDED="GetFileInformationByHandleEx"


def dir_legacy(index):
    return struct.pack("<I",0x10)+expected_legacy(0,index)[4:]


def dir_extended(cls,index):
    record=bytearray(expected_extended(cls,0,index))
    if cls==0:
        struct.pack_into("<I",record,32,0x10)
    if cls==1:
        record[21]=1
    return bytes(record)


class DirectoryHandlesTests(unittest.TestCase):
    def setUp(self):
        self.table=VirtualFiles({"A/x":b"x","a/sub/y":b"y","B/x":b"xx","root":b""},tree=True)
        self.mem=Memory();self.mem.map(PATH,1024,"rw");self.mem.map(OUT,1024,"rw",b"!"*1024)
        self.mem.map(OUT+2048,64,"r",b"!"*64)
        self.errors=[42]
        self.api=file_services(self.table,self.mem,set_last_error=self.errors.append)

    def call(self,name,*args):
        return self.api[("kernel32.dll",name)](*args)

    def path(self,name):
        self.mem.write(PATH,name.encode("utf-16-le")+bytes(2))
        return PATH

    def open(self,name,access=0,flags=BACKUP,share=0,disposition=3,security=0,template=0):
        return self.call("CreateFileW",self.path(name),access,share,security,disposition,flags,template)

    def test_exact_metadata_and_named_coherence(self):
        for name,index in ((".",5),("A",6),("a/sub",7),("B",8)):
            for access in (0,READ_ATTRIBUTES,GENERIC_READ):
                h=self.open(name,access,BACKUP|0x80,share=7)
                self.assertNotEqual(h,INVALID_HANDLE)
                self.assertEqual(self.call("GetFileType",h),1)
                self.assertEqual(self.call("GetFileAttributesExW",self.path(name),0,OUT),1)
                named=self.mem.read(OUT,36)
                self.mem.write(OUT,b"!"*1024)
                self.assertEqual(self.call(LEGACY,h,OUT+1),1)
                record=self.mem.read(OUT+1,52)
                self.assertEqual(record,dir_legacy(index))
                self.assertEqual(record[:28]+record[32:40],named)
                for cls in (0,1,18):
                    expected=dir_extended(cls,index)
                    self.mem.write(OUT,b"!"*1024)
                    self.assertEqual(self.call(EXTENDED,h,cls|(0xabc<<32),OUT+1,len(expected)+7),1)
                    self.assertEqual(self.mem.read(OUT,len(expected)+2),b"!"+expected+b"!")
                self.assertEqual(self.call("CloseHandle",h),1)
        self.assertEqual(self.errors,[42])

    def test_stable_ids_through_aliases_cwd_and_inventory_permutations(self):
        rng=random.Random(921)
        names=[f"d{i%4}/sub{i%3}/f{i:02}" for i in range(32)]
        dirs=sorted({""}|{n.rsplit("/",1)[0].replace("/","\\") for n in names}
                    |{n.split("/")[0] for n in names})
        for _ in range(24):
            order=names[:];rng.shuffle(order)
            self.table=VirtualFiles(dict.fromkeys(order,b"x"),tree=True)
            self.api=file_services(self.table,self.mem,set_last_error=self.errors.append)
            ids=set()
            for i,name in enumerate(dirs,33):
                for alias in (name or ".", "C:/Xpider"+("/"+name if name else "")):
                    h=self.open(alias.upper())
                    self.assertNotEqual(h,INVALID_HANDLE)
                    self.assertEqual(self.table.information(h,18),(dir_extended(18,i),0))
                    self.table.close(h)
                ids.add(i)
            for i,name in enumerate(sorted(names),1):
                h=self.table.open(name)
                self.assertEqual(self.table.information(h,18),(expected_extended(18,1,i),0))
                self.table.close(h)
                self.assertNotIn(i,ids)
            old=self.open("d0")
            self.assertEqual(self.table.change_directory("d1"),0)
            root=self.open("C:/Xpider")
            current=self.open(".")
            self.assertEqual(self.table.information(old,18),(dir_extended(18,33+dirs.index("d0")),0))
            self.assertEqual(self.table.information(current,18),(dir_extended(18,33+dirs.index("d1")),0))
            self.assertEqual(self.table.information(root,18),(dir_extended(18,33),0))

    def test_open_scope_and_error_codes(self):
        bad=[("a",0,0,0,3,0,0,5),("a/x",0,BACKUP,0,3,0,0,87),
             ("a",0x40000000,BACKUP,0,3,0,0,87),("a",0,BACKUP|0x40000000,0,3,0,0,87),
             ("a",0,BACKUP,8,3,0,0,87),("a",0,BACKUP,0,2,0,0,87),
             ("a",0,BACKUP,0,3,1,0,87),("a",0,BACKUP,0,3,0,1,87),
             ("missing",0,BACKUP,0,3,0,0,2),("missing/sub",0,BACKUP,0,3,0,0,3),
             ("a/../b",0,BACKUP,0,3,0,0,87),("D:/a",0,BACKUP,0,3,0,0,87)]
        for *args,error in bad:
            self.assertEqual(self.open(*args),INVALID_HANDLE,args)
            self.assertEqual(self.errors[-1],error)
        flat=VirtualFiles({"a":b"x"})
        self.api=file_services(flat,self.mem,set_last_error=self.errors.append)
        self.assertEqual(self.open("a"),INVALID_HANDLE)
        self.assertEqual(self.errors[-1],87)
        self.assertNotEqual(self.open("a",GENERIC_READ,0),INVALID_HANDLE)
        self.assertEqual(flat.open_directory("a"),(INVALID_HANDLE,87))

    def test_directory_data_operations_fail_but_times_are_explicit(self):
        for access in (0,READ_ATTRIBUTES,GENERIC_READ):
            h=self.open("a",access)
            before=self.mem.read(OUT,1024)
            for name,args,result in (("ReadFile",(h,OUT,1,OUT+16,0),0),
                                     ("SetFilePointer",(h,0,0,0),0xffffffff),
                                     ("SetFilePointerEx",(h,0,OUT,0),0),
                                     ("GetFileSize",(h,OUT),0xffffffff),
                                     ("GetFileSizeEx",(h,OUT),0),
                                     ("CreateFileMappingW",(h,0,2,0,0,0),0)):
                self.assertEqual(self.call(name,*args),result)
                self.assertEqual(self.errors[-1],5)
                self.assertEqual(self.mem.read(OUT,1024),before)
            self.assertIsNone(self.table.read(h,0))
            self.assertIsNone(self.table.size(h))
            self.assertEqual(self.call("GetFileTime",h,OUT,OUT+8,OUT+16),int(bool(access)))
            if access:
                self.assertEqual(self.mem.read(OUT,24),STAMP*3)
            else:
                self.assertEqual(self.errors[-1],5)
                self.assertEqual(self.mem.read(OUT,1024),before)
            self.assertEqual(self.call("CloseHandle",h),1)

    def test_type_isolation_exact_spans_and_closed_handles(self):
        h=self.open("a")
        file=self.table.open("a/x")
        mapping,error=self.table.create_mapping(file,0);self.assertEqual(error,0)
        search,_=self.table.find_first("a/*")
        self.assertEqual(self.call("GetFileType",file),1)
        before=self.mem.read(OUT,1024)
        self.assertEqual(self.call("FindClose",h),0)
        self.assertEqual(self.call("FindNextFileW",h,OUT),0)
        for cls in (0,1,18):
            record=dir_extended(cls,6)
            for pointer,capacity in ((OUT,len(record)-1),(OUT+1025-len(record),len(record)),
                                     (OUT+2048,len(record)),(0,40)):
                self.assertEqual(self.call(EXTENDED,h,cls,pointer,capacity),0)
                self.assertEqual(self.errors[-1],87)
        self.assertEqual(self.call(LEGACY,h,OUT+973),0)
        self.assertEqual(self.mem.read(OUT,1024),before)
        self.assertEqual(self.call("CloseHandle",h),1)
        for handle in (h,mapping,search,INVALID_HANDLE):
            self.assertEqual(self.call("GetFileType",handle),0)
            self.assertEqual(self.errors[-1],6)
            self.assertEqual(self.call(LEGACY,handle,OUT),0)
            self.assertEqual(self.mem.read(OUT,1024),before)

    def test_directory_quota_includes_root_and_reopens_without_handle_reuse(self):
        ids=[self.open(".") for _ in range(32)]
        self.assertEqual(len(set(ids)),32)
        self.assertNotIn(INVALID_HANDLE,ids)
        self.assertEqual(self.open("a"),INVALID_HANDLE)
        self.assertEqual(self.errors[-1],4)
        self.assertNotEqual(self.table.open("a/x"),INVALID_HANDLE)
        self.assertEqual(self.call("CloseHandle",ids[0]),1)
        new=self.open("a")
        self.assertGreater(new,ids[-1])
        self.assertEqual(self.table.information(new),(dir_legacy(6),0))


class DirectoryGuestTests(unittest.TestCase):
    def test_existing_guest_metadata_fixture_with_directory_flag_all_engines(self):
        # The existing 7-argument Win64 fixture uses zero desired access.
        # Change only its explicit flags and synthetic path.
        data=guest()
        needle=bytes.fromhex("48 c7 44 24 28 00 00 00 00")
        self.assertEqual(data.count(needle),1)
        at=data.index(needle)
        data[at+5:at+9]=struct.pack("<I",BACKUP)
        at=0x400+PATH_RVA-0x2000
        data[at:at+12]="dir".encode("utf-16-le")+bytes(6)
        image=parse_pe(data)
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None:continue
            if backend=="block" and not codegen.available():continue
            cpu=create_pe_cpu(image,return_from_entry=True,backend=backend,
                              files={"dir/asset":b"x"},file_tree=True)
            try:
                cpu.memory.write(IMAGE_BASE+0x3000,b"!"*0x180)
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3000,64),dir_legacy(3)+b"!"*12)
                for cls,rva,capacity in ((0,0x3040,48),(1,0x3070,32),(18,0x3090,32)):
                    record=dir_extended(cls,3)
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+rva,capacity),
                                     record+b"!"*(capacity-len(record)))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x30b0,0x70),b"!"*0x70)
                self.assertEqual(struct.unpack("<7I",cpu.memory.read(IMAGE_BASE+0x3180,28)),
                                 (1,1,1,1,0,1,0))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()


if __name__=="__main__":unittest.main()
