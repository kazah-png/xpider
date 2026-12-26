"""Checked same-process aliases of immutable virtual file and mapping objects."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image
from tests.test_vfs import IMAGE_BASE, PATH_RVA, BUFFER_RVA, READ_PTR_RVA
from tests.test_vfs_directory_batches import expected
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.threads import CURRENT_PROCESS
from xpider_emu.vfs import (
    INVALID_HANDLE, MAX_DIRECTORY_HANDLES, MAX_FILE_HANDLES,
    MAX_MAPPINGS, VirtualFiles, file_services, file_service_placeholders,
)

OUT=0x1000
HIGH=0xBADABEEF00000000


class DuplicateFileTests(unittest.TestCase):
    def setUp(self):
        self.mem=Memory()
        self.mem.map(OUT,64,"rw",b"!"*64)
        self.mem.map(0x2000,8,"r",b"?"*8)
        self.mem.map(0x3000,8,"w")
        self.mem.map((1<<64)-8,8,"rw")
        self.table=VirtualFiles({"d/a":b"abcdef","d/b":b"1234","d/c":b"5678"},tree=True)
        self.errors=[123]
        self.api=file_services(self.table,self.mem,set_last_error=self.errors.append)

    def call(self,name,*args):
        return self.api["kernel32.dll",name](*args)

    def duplicate(self,source,output=OUT):
        self.assertEqual(self.call("DuplicateHandle",CURRENT_PROCESS,source,CURRENT_PROCESS,
                                   output,HIGH|0xffffffff,HIGH,HIGH|2),1)
        return struct.unpack("<Q",self.mem.read(output,8))[0]

    def test_seeded_alias_open_read_seek_close_ledger(self):
        rng=random.Random(0xD091)
        data=b"abcdef"
        for tree in (False,True):
            table=VirtualFiles({"a":data},tree=tree)
            api=file_services(table,self.mem,set_last_error=self.errors.append)
            # Own a separate open identity in the ledger for every open;
            # alias operations retain the same identity and cursor.
            ids={};positions={};issued=set();serial=0
            for i in range(1024):
                if not ids or rng.randrange(5)==0:
                    h=table.open("a")
                    self.assertNotIn(h,issued)
                    issued.add(h);ids[h]=serial;positions[serial]=0;serial+=1
                    continue
                h=rng.choice(tuple(ids));obj=ids[h];op=rng.randrange(4)
                if op==0:
                    self.assertEqual(api["kernel32.dll","DuplicateHandle"](
                        CURRENT_PROCESS,h,CURRENT_PROCESS,OUT,0,0,2),1)
                    alias=struct.unpack("<Q",self.mem.read(OUT,8))[0]
                    self.assertNotIn(alias,issued)
                    issued.add(alias);ids[alias]=obj
                elif op==1:
                    n=rng.randrange(10);pos=positions[obj]
                    want=data[pos:pos+n]
                    self.assertEqual(table.read(h,n),want)
                    positions[obj]+=len(want)
                elif op==2:
                    pos=rng.randrange(12)
                    self.assertEqual(table.seek(h,pos,allow_past_end=True),pos)
                    positions[obj]=pos
                else:
                    self.assertEqual(table.close(h),1)
                    self.assertEqual(table.close(h),0)
                    self.assertEqual(table.duplicate(h),(0,6))
                    del ids[h]
                for handle in ids:
                    self.assertEqual(table.seek(handle,0,1,allow_past_end=True),positions[ids[handle]])
            self.assertTrue(all(table.close(h)==1 for h in ids))
            self.assertEqual(self.errors,[123])

    def test_directory_shared_continuation_and_metadata_only_permissions(self):
        h,error=self.table.open_directory("d",read_attributes=True,list_directory=True)
        self.assertEqual(error,0)
        alias=self.duplicate(h)
        independent,error=self.table.open_directory("d",list_directory=True)
        self.assertEqual(error,0)
        records=(("a",6,1),("b",4,1),("c",4,1))
        self.mem.map(0x4000,70,"rw")
        for handle,entry,kind in ((h,records[0],14),(alias,records[1],14),
                                  (independent,records[0],14),(alias,records[0],15),
                                  (h,records[1],14)):
            want=expected((entry,))
            self.assertEqual(self.call("GetFileInformationByHandleEx",handle,kind,0x4000,70),1)
            self.assertEqual(self.mem.read(0x4000,70),want)
        self.assertEqual(self.call("CloseHandle",h),1)
        self.assertEqual(self.call("GetFileInformationByHandleEx",alias,14,0x4000,70),1)
        self.assertEqual(self.mem.read(0x4000,70),expected((records[2],)))
        self.assertEqual(self.call("GetFileInformationByHandleEx",alias,14,0x4000,70),0)
        self.assertEqual(self.errors[-1],18)
        meta=self.table.open("d/a",readable=False)
        copy=self.duplicate(meta)
        self.assertEqual(self.table.size(copy),6)
        self.assertIsNone(self.table.read(copy,1))
        self.assertEqual(self.table.create_mapping(copy,0),(0,5))
        self.assertIsNone(self.table.seek(copy,1))

    def test_mapping_alias_and_views_survive_independent_closures(self):
        h=self.table.open("d/a")
        mapping,error=self.table.create_mapping(h,4)
        self.assertEqual(error,0)
        alias=self.duplicate(mapping)
        self.assertEqual(self.table.close(h),1)
        self.assertEqual(self.table.close(mapping),1)
        view,error=self.table.map_view(self.mem,alias,0,0)
        self.assertEqual(error,0)
        self.assertEqual(self.mem.read(view,4),b"abcd")
        self.assertEqual(self.table.close(alias),1)
        self.assertEqual(self.table.map_view(self.mem,alias,0,0),(0,6))
        self.assertEqual(self.table.duplicate(view),(0,6))
        self.assertEqual(self.mem.read(view,4),b"abcd")
        self.assertTrue(self.table.unmap_view(self.mem,view))

    def test_failures_preserve_slot_and_existing_reference_counts(self):
        h=self.table.open("d/a")
        closed=self.table.open("d/a");self.table.close(closed)
        search,_,error=self.table.find_first_checked("d/*")
        self.assertEqual(error,0)
        valid=[CURRENT_PROCESS,h,CURRENT_PROCESS,OUT,0,0,2]
        before=self.mem.read(OUT,64)
        next_handle=self.table._next_handle
        cases=((0,0,6),(0,0xffffffff,6),(2,0,6),(2,True,6),
               (1,closed,6),(1,search,6),(1,INVALID_HANDLE,6),(1,h+1.0,6),
               (3,0,87),(3,OUT+57,87),(3,0x2000,87),(3,(1<<64)-7,87),
               (3,True,87),(4,-1,87),(4,True,87),(5,1,87),(5,True,87),
               (6,0,87),(6,3,87),(6,4,87),(6,2.0,87))
        for index,value,error in cases:
            args=valid[:];args[index]=value
            self.assertEqual(self.call("DuplicateHandle",*args),0,(index,value))
            self.assertEqual(self.errors[-1],error,(index,value))
            self.assertEqual(self.mem.read(OUT,64),before)
            self.assertEqual(self.table._next_handle,next_handle)
            self.assertEqual(self.table.seek(h,0,1),0)
        alias=self.duplicate(h,(1<<64)-8)
        self.assertEqual(alias,next_handle)
        self.assertEqual(self.errors[-1],87)
        self.assertEqual(self.call("DuplicateHandle",CURRENT_PROCESS,h,CURRENT_PROCESS,
                                   0x3000,0,0,2),1)
        self.assertEqual(self.table.read(alias,2),b"ab")

    def test_quotas_and_release_without_handle_recycling(self):
        h=self.table.open("d/a")
        aliases=[self.duplicate(h) for _ in range(MAX_FILE_HANDLES-1)]
        self.assertEqual(len(set(aliases)),MAX_FILE_HANDLES-1)
        saved=self.mem.read(OUT,8);next_handle=self.table._next_handle
        self.assertEqual(self.call("DuplicateHandle",CURRENT_PROCESS,h,CURRENT_PROCESS,OUT,0,0,2),0)
        self.assertEqual(self.errors[-1],4)
        self.assertEqual(self.mem.read(OUT,8),saved)
        self.assertEqual(self.table._next_handle,next_handle)
        self.assertEqual(self.table.open("d/a"),INVALID_HANDLE)
        self.assertEqual(self.table.close(h),1)
        latest=self.duplicate(aliases[0]);self.assertEqual(latest,next_handle)
        for a in aliases+[latest]:self.assertEqual(self.table.close(a),1)
        d,_=self.table.open_directory("d",list_directory=True)
        ds=[self.duplicate(d) for _ in range(MAX_DIRECTORY_HANDLES-1)]
        self.assertEqual(self.table.duplicate(d),(0,4))
        self.assertEqual(self.table.open_directory("d",list_directory=True),(INVALID_HANDLE,4))
        self.table.close(ds[0]);self.assertGreater(self.duplicate(d),ds[-1])
        h=self.table.open("d/a")
        m,_=self.table.create_mapping(h,0)
        maps=[self.duplicate(m) for _ in range(MAX_MAPPINGS-1)]
        self.assertEqual(self.table.duplicate(m),(0,8))
        self.table.close(maps[0]);self.assertGreater(self.duplicate(m),maps[-1])


def make_duplicate_pe():
    names=("CreateFileW","DuplicateHandle","ReadFile","CloseHandle")
    iat={name:0x20b0+i*8 for i,name in enumerate(names)}
    dup_rva=0x3040
    code=bytearray()

    def emit(s):code.extend(bytes.fromhex(s))
    def imm(prefix,value):emit(prefix);code.extend(struct.pack("<Q",value))
    def call(name):
        emit("ff 15");code.extend(struct.pack("<i",iat[name]-(0x1000+len(code)+4)))
    def read(handle_reg,offset):
        emit(handle_reg);imm("48 ba",IMAGE_BASE+BUFFER_RVA+offset)
        emit("41 b8 02 00 00 00");imm("49 b9",IMAGE_BASE+READ_PTR_RVA)
        emit("48 c7 44 24 20 00 00 00 00");call("ReadFile")

    emit("48 83 ec 38");imm("48 b9",IMAGE_BASE+PATH_RVA)
    emit("ba 00 00 00 80 45 31 c0 45 31 c9")
    emit("48 c7 44 24 20 03 00 00 00 48 c7 44 24 28 00 00 00 00 48 c7 44 24 30 00 00 00 00")
    call("CreateFileW");emit("48 89 c3")
    read("48 89 d9",0)
    imm("48 b9",CURRENT_PROCESS);emit("48 89 da");imm("49 b8",CURRENT_PROCESS)
    imm("49 b9",IMAGE_BASE+dup_rva)
    # First fail with inheritance enabled, then retry with same
    # access and noninheritable; the fifth argument is ignored.
    emit("48 c7 44 24 20 ff ff ff ff 48 c7 44 24 28 01 00 00 00 48 c7 44 24 30 02 00 00 00")
    call("DuplicateHandle");emit("89 c6")
    imm("48 b9",CURRENT_PROCESS);emit("48 89 da");imm("49 b8",CURRENT_PROCESS)
    imm("49 b9",IMAGE_BASE+dup_rva)
    emit("48 c7 44 24 28 00 00 00 00")
    call("DuplicateHandle");emit("89 c7")
    imm("49 b8",IMAGE_BASE+dup_rva);emit("4d 8b 20") # r12=duplicate
    read("4c 89 e1",2)
    emit("48 89 d9");call("CloseHandle")
    read("4c 89 e1",4)
    emit("4c 89 e1");call("CloseHandle");emit("f4")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x20e0,0x20b0)
    for i,name in enumerate(names):
        rva=0x2100+i*0x20
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4b0+i*8,rva)
        off=0x400+rva-0x2000+2
        encoded=name.encode("ascii")+b"\0";data[off:off+len(encoded)]=encoded
    data[0x4e0:0x4ed]=b"kernel32.dll\0"
    path="data.txt".encode("utf-16-le")+bytes(2)
    data[0x600:0x600+len(path)]=path
    return data


class DuplicateGuestTests(unittest.TestCase):
    def test_seven_argument_guest_shares_cursor_all_backends_and_opt_in(self):
        self.assertIn(("kernel32.dll","DuplicateHandle"),file_service_placeholders())
        image=parse_pe(make_duplicate_pe())
        with self.assertRaises(PEExecutionError):create_pe_cpu(image,return_from_entry=True)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,backend=backend,files={"data.txt":b"abcdef"})
            try:
                cpu.run(200)
                self.assertEqual((cpu.regs["rsi"],cpu.regs["rdi"],cpu.regs["rax"]),(0,1,1))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+BUFFER_RVA,6),b"abcdef")
                self.assertEqual(cpu.memory.read(IMAGE_BASE+READ_PTR_RVA,4),b"\x02\0\0\0")
                self.assertEqual(cpu.regs["r12"],cpu.regs["rbx"]+1)
                self.assertIsNone(cpu.files.read(cpu.regs["rbx"],1))
                self.assertIsNone(cpu.files.read(cpu.regs["r12"],1))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()


if __name__=="__main__":
    unittest.main()
