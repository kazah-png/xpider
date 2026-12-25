"""Checked variable-length names and extended directory identity records."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_sse41_extrema import backends
from tests.test_vfs import IMAGE_BASE
from tests.test_vfs_directory_batches import (FILES, ROOT_ENTRIES, B_ENTRIES, PATH, OUT,
                                              FULL, RESTART, LIST, ATTR, BACKUP, expected, guest)
from tests.test_vfs_time import STAMP
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.vfs import INVALID_HANDLE, VirtualFiles, file_services

EXTD=19
EXTD_RESTART=20
# Canonical IDs from the independently sorted immutable namespace.
ROOT_IDS=(1,8,6)
B_IDS=(2,9,4,5)


def extended(entries,ids):
    result=bytearray()
    for i,((name,size,attr),index) in enumerate(zip(entries,ids)):
        raw=name.encode("utf-16-le"); length=88+len(raw)
        stride=(length+7)//8*8 if i+1<len(entries) else length
        result+=struct.pack("<II",stride if i+1<len(entries) else 0,0)
        result+=STAMP*4+struct.pack("<QQIIII",size,size,attr,len(raw),0,0)
        result+=index.to_bytes(16,"little")+raw+bytes(stride-length)
    return bytes(result)


def name_record(path):
    raw=path.encode("utf-16-le")
    return struct.pack("<I",len(raw))+raw


class IdentityBatchTests(unittest.TestCase):
    def setUp(self):
        self.table=VirtualFiles(FILES,tree=True)
        self.mem=Memory();self.mem.map(PATH,8192,"rw");self.mem.map(0x4000,8192,"rw",b"!"*8192)
        self.out=0x4000;self.mem.map(0x8000,1024,"r")
        self.errors=[123]
        self.api=file_services(self.table,self.mem,set_last_error=self.errors.append)

    def call(self,name,*args):
        return self.api["kernel32.dll",name](*args)

    def open(self,path,access=LIST,flags=BACKUP):
        self.mem.write(PATH,path.encode("utf-16-le")+bytes(2))
        h=self.call("CreateFileW",PATH,access,7,0,3,flags,0)
        self.assertNotEqual(h,INVALID_HANDLE,path)
        return h

    def query(self,h,cls,capacity=8192,ptr=None):
        return self.call("GetFileInformationByHandleEx",h,cls,self.out if ptr is None else ptr,capacity)

    def batch(self,h,cls,record,capacity=None):
        self.mem.write(self.out,b"!"*8192)
        self.assertEqual(self.query(h,cls,len(record) if capacity is None else capacity,self.out+1),1)
        self.assertEqual(self.mem.read(self.out,8192),b"!"+record+b"!"*(8191-len(record)))

    def test_exact_extended_records_and_shared_cursor_restart(self):
        root=self.open(".");second=self.open("C:/Xpider")
        self.batch(root,FULL,expected(ROOT_ENTRIES[:1]))
        self.batch(root,EXTD,extended(ROOT_ENTRIES[1:],ROOT_IDS[1:]))
        self.assertEqual(self.query(root,FULL),0);self.assertEqual(self.errors[-1],18)
        self.batch(second,EXTD,extended(ROOT_ENTRIES,ROOT_IDS),0xffffffff)
        self.batch(root,EXTD_RESTART,extended(ROOT_ENTRIES[:1],ROOT_IDS[:1]))
        self.batch(root,FULL,expected(ROOT_ENTRIES[1:]))
        self.batch(second,RESTART,expected(ROOT_ENTRIES[:1]))
        self.batch(second,EXTD,extended(ROOT_ENTRIES[1:],ROOT_IDS[1:]))
        self.assertEqual(self.call("CloseHandle",root),1)
        self.assertEqual(self.query(root,EXTD),0);self.assertEqual(self.errors[-1],6)

    def test_every_capacity_and_record_boundary(self):
        h=self.open("b",LIST|ATTR)
        for capacity in range(len(extended(B_ENTRIES,B_IDS))+8):
            n=max(i for i in range(len(B_ENTRIES)+1)
                  if len(extended(B_ENTRIES[:i],B_IDS[:i]))<=capacity)
            self.mem.write(self.out,b"!"*8192)
            if not n:
                self.assertEqual(self.query(h,EXTD_RESTART,capacity),0)
                self.assertEqual(self.errors[-1],122)
                self.assertEqual(self.mem.read(self.out,8192),b"!"*8192)
            else:
                self.batch(h,EXTD_RESTART,extended(B_ENTRIES[:n],B_IDS[:n]),capacity)
                if n<len(B_ENTRIES):
                    self.batch(h,EXTD,extended(B_ENTRIES[n:],B_IDS[n:]))

    def test_bad_output_restart_access_and_exact_u64_boundary(self):
        h=self.open("b")
        first=extended(B_ENTRIES[:1],B_IDS[:1]);end=2**64-len(first)
        self.mem.map(end,len(first),"rw")
        self.assertEqual(self.query(h,EXTD_RESTART,len(first)|(1<<40),end),1)
        self.assertEqual(self.mem.read(end,len(first)),first)
        for cls,capacity,ptr,error in ((EXTD,1,self.out,122),(EXTD_RESTART,1,self.out,122),
                (EXTD_RESTART,len(first),end+1,87),(EXTD_RESTART,8192,0x8000,87),
                (EXTD,8192,0,87)):
            before=self.mem.read(self.out,8192)
            self.assertEqual(self.query(h,cls,capacity,ptr),0)
            self.assertEqual(self.errors[-1],error);self.assertEqual(self.mem.read(self.out,8192),before)
        self.batch(h,EXTD,extended(B_ENTRIES[1:],B_IDS[1:]))
        for handle,error in ((self.open("b",ATTR),5),(self.open("a",0,0),87),(0,6)):
            self.assertEqual(self.query(handle,EXTD_RESTART),0);self.assertEqual(self.errors[-1],error)
        self.mem.map(0x9000,len(extended(B_ENTRIES,B_IDS)),"w")
        self.assertEqual(self.query(h,EXTD_RESTART,0xffffffff,0x9000),1)

    def test_id_coherence_shuffled_trees_long_names_and_aliases(self):
        rng=random.Random(191919)
        names=[f"d/f{i:02}" for i in range(28)]+["d/"+"x"*259,"d/😀","d/A/sub","d/b/sub"]
        filekeys=sorted(n.casefold().replace("/","\\") for n in names)
        dirkeys=["","d","d\\a","d\\b"]
        entries=tuple(sorted((n.split("/")[1].casefold(),1 if n.count("/")==1 else 0,
                              1 if n.count("/")==1 else 16) for n in names))
        ids=tuple((dirkeys.index("d\\"+n)+len(filekeys)+1 if attr==16 else
                   filekeys.index("d\\"+n)+1) for n,_,attr in entries)
        for _ in range(16):
            order=names[:];rng.shuffle(order)
            self.table=VirtualFiles(dict.fromkeys(order,b"x"),tree=True)
            self.api=file_services(self.table,self.mem,set_last_error=self.errors.append)
            h=self.open("D")
            cursor=0
            while cursor<len(entries):
                batch=entries[cursor:cursor+rng.randrange(1,5)]
                self.batch(h,EXTD,extended(batch,ids[cursor:cursor+len(batch)]))
                cursor+=len(batch)
            for (name,_,attr),idx in zip(entries,ids):
                child=self.open("C:/Xpider/D/"+name,0,BACKUP if attr==16 else 0)
                self.assertEqual(self.query(child,18,24),1)
                self.assertEqual(self.mem.read(self.out,24),struct.pack("<Q",1)+idx.to_bytes(16,"little"))
                self.assertEqual(self.query(child,9,8),1)
                self.assertEqual(self.mem.read(self.out,8),struct.pack("<II",attr,0))
                self.assertEqual(self.call("CloseHandle",child),1)

    def test_name_info_short_header_long_path_and_fixed_attribute_tag(self):
        for path,canonical,directory in ((".",r"\Xpider",True),("B",r"\Xpider\b",True),
                                         ("C:/Xpider/B/😀",r"\Xpider\b\😀",False)):
            h=self.open(path,0,BACKUP if directory else 0)
            record=name_record(canonical)
            for capacity in range(len(record)+1):
                self.mem.write(self.out,b"!"*8192)
                result=self.query(h,2,capacity,self.out+1)
                if capacity<4:
                    self.assertEqual((result,self.errors[-1]),(0,87));want=b""
                elif capacity<len(record):
                    self.assertEqual((result,self.errors[-1]),(0,234));want=record[:4]
                else:
                    self.assertEqual(result,1);want=record
                self.assertEqual(self.mem.read(self.out,8192),b"!"+want+b"!"*(8191-len(want)))
            self.batch(h,9,struct.pack("<II",16 if directory else 1,0),0xffffffff)
            self.assertEqual(self.query(h,9,7),0);self.assertEqual(self.errors[-1],87)
        # Long canonical name beyond MAX_PATH: explicit tree only, no NUL.
        long=chr(92).join(["A"*259]*8)
        self.table=VirtualFiles({long:b"x"},tree=True)
        self.api=file_services(self.table,self.mem,set_last_error=self.errors.append)
        h=self.open(long,0,0)
        self.batch(h,2,name_record("\\Xpider\\"+long.casefold()),0xffffffff)
        self.table=VirtualFiles({"x":b""})
        self.api=file_services(self.table,self.mem,set_last_error=self.errors.append)
        h=self.table.open("other/x")
        self.assertEqual(self.query(h,2),0);self.assertEqual(self.errors[-1],87)
        self.batch(h,9,struct.pack("<II",1,0))

    def test_name_and_tag_exact_spans_no_cursor_or_lifetime_effect(self):
        h=self.open("b",LIST)
        self.batch(h,EXTD,extended(B_ENTRIES[:1],B_IDS[:1]))
        record=name_record(r"\Xpider\b")
        end=2**64-len(record);self.mem.map(end,len(record),"rw")
        self.assertEqual(self.query(h,2,len(record),end),1)
        self.assertEqual(self.mem.read(end,len(record)),record)
        self.assertEqual(self.query(h,2,len(record),end+1),0)
        self.assertEqual(self.errors[-1],87)
        self.assertEqual(self.query(h,2,4,0x8000),0);self.assertEqual(self.errors[-1],87)
        self.assertEqual(self.query(h,2,4,0),0);self.assertEqual(self.errors[-1],87)
        self.mem.map(0xa000,4,"rw",b"!!!!")
        self.assertEqual(self.query(h,2,5,0xa000),0);self.assertEqual(self.errors[-1],234)
        self.assertEqual(self.mem.read(0xa000,4),record[:4])
        self.assertEqual(self.table.change_directory("b/nested"),0)
        self.batch(h,2,record)
        self.batch(h,9,struct.pack("<II",16,0))
        self.batch(h,EXTD,extended(B_ENTRIES[1:],B_IDS[1:]))
        self.assertEqual(self.call("CloseHandle",h),1)
        for cls in (2,9,EXTD,EXTD_RESTART):
            self.assertEqual(self.query(h,cls),0);self.assertEqual(self.errors[-1],6)


class IdentityGuestTests(unittest.TestCase):
    def test_win64_mixed_directory_layouts_and_restart_all_engines(self):
        image=parse_pe(guest(identity=True))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,backend=backend,files=FILES,file_tree=True)
            try:
                cpu.memory.write(IMAGE_BASE+0x3000,b"!"*0x180)
                cpu.run(1000)
                for addr,raw,capacity in ((0x3000,expected(ROOT_ENTRIES[:1]),80),
                    (0x3050,extended(ROOT_ENTRIES[1:],ROOT_IDS[1:]),200),
                    (0x3120,extended(ROOT_ENTRIES[:1],ROOT_IDS[:1]),96)):
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+addr,capacity),
                                     raw+b"!"*(capacity-len(raw)))
                self.assertEqual(struct.unpack("<5I",cpu.memory.read(IMAGE_BASE+0x3180,20)),(1,1,0,1,1))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
