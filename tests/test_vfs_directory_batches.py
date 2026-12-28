"""Variable-length full directory records and per-handle enumeration cursors."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image
from tests.test_vfs import IMAGE_BASE
from tests.test_vfs_time import STAMP
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.vfs import INVALID_HANDLE, VirtualFiles, file_services

PATH=0x1000
OUT=0x2000
FULL=14
RESTART=15
BACKUP=0x02000000
GENERIC_READ=0x80000000
LIST=1
ATTR=0x80
FILES={"A":b"aa","B/sub":b"x","b/longer-name":b"zzz","b/😀":b"",
       "b/nested/z":b"yes","root":b""}
ROOT_ENTRIES=(("a",2,1),("b",0,16),("root",0,1))
B_ENTRIES=(("longer-name",3,1),("nested",0,16),("sub",1,1),("😀",0,1))


def expected(entries):
    data=bytearray()
    for i,(name,size,attr) in enumerate(entries):
        name_bytes=name.encode("utf-16-le")
        length=68+len(name_bytes)
        stride=(length+7)//8*8 if i+1<len(entries) else length
        # Independent exact ABI layout: NextEntryOffset, FileIndex, four
        # timestamps, length/allocation, attributes, name length, EA size.
        data+=struct.pack("<II",stride if i+1<len(entries) else 0,0)
        data+=STAMP*4+struct.pack("<QQIII",size,size,attr,len(name_bytes),0)
        data+=name_bytes+bytes(stride-length)
    return bytes(data)


class DirectoryBatchTests(unittest.TestCase):
    def setUp(self):
        self.table=VirtualFiles(FILES,tree=True)
        self.mem=Memory();self.mem.map(PATH,1024,"rw");self.mem.map(OUT,4096,"rw",b"!"*4096)
        self.mem.map(0x4000,1024,"r")
        self.errors=[123]
        self.api=file_services(self.table,self.mem,set_last_error=self.errors.append)

    def call(self,name,*args):
        return self.api["kernel32.dll",name](*args)

    def open(self,name,access=LIST,flags=BACKUP):
        self.mem.write(PATH,name.encode("utf-16-le")+bytes(2))
        return self.call("CreateFileW",PATH,access,7,0,3,flags,0)

    def query(self,h,cls=FULL,ptr=OUT,capacity=4096):
        return self.call("GetFileInformationByHandleEx",h,cls,ptr,capacity)

    def check_batch(self,h,entries,cls=FULL,capacity=None,ptr=OUT+1):
        want=expected(entries)
        self.mem.write(OUT,b"!"*4096)
        self.assertEqual(self.query(h,cls,ptr,len(want) if capacity is None else capacity),1)
        self.assertEqual(self.mem.read(ptr,len(want)),want)
        self.assertEqual(self.mem.read(ptr+len(want),1),b"!")
        if ptr>OUT:self.assertEqual(self.mem.read(ptr-1,1),b"!")

    def test_exact_records_restart_and_independent_cursors(self):
        root=self.open(".");second=self.open("C:/Xpider",GENERIC_READ)
        self.assertNotEqual(root,INVALID_HANDLE)
        self.check_batch(root,ROOT_ENTRIES[:2])
        self.check_batch(second,ROOT_ENTRIES,capacity=0xffffffff)
        self.check_batch(root,ROOT_ENTRIES[2:])
        for h in (root,second):
            before=self.mem.read(OUT,4096)
            self.assertEqual(self.query(h),0)
            self.assertEqual(self.errors[-1],18)
            self.assertEqual(self.mem.read(OUT,4096),before)
        self.check_batch(root,ROOT_ENTRIES[:1],RESTART|(0xabc<<32),capacity=(1<<40)+70)
        self.check_batch(root,ROOT_ENTRIES[1:])
        self.check_batch(second,ROOT_ENTRIES,RESTART)
        self.assertEqual(self.call("CloseHandle",root),1)
        reopened=self.open(".")
        self.assertGreater(reopened,second)
        self.check_batch(reopened,ROOT_ENTRIES)

    def test_all_capacities_and_late_record_boundaries(self):
        h=self.open("b",LIST|ATTR)
        for capacity in range(0,len(expected(B_ENTRIES))+8):
            want=()
            for n in range(1,len(B_ENTRIES)+1):
                if len(expected(B_ENTRIES[:n]))<=capacity:want=B_ENTRIES[:n]
            self.mem.write(OUT,b"!"*4096)
            if not want:
                self.assertEqual(self.query(h,RESTART,OUT,capacity),0)
                self.assertEqual(self.errors[-1],122)
                self.assertEqual(self.mem.read(OUT,4096),b"!"*4096)
            else:
                self.check_batch(h,want,RESTART,capacity)
                if len(want)<len(B_ENTRIES):
                    self.check_batch(h,B_ENTRIES[len(want):])

    def test_short_and_invalid_restart_do_not_rewind_or_consume(self):
        h=self.open("b")
        self.check_batch(h,B_ENTRIES[:1])
        for cls,ptr,capacity,error in ((FULL,OUT,1,122),(RESTART,OUT,1,122),
                (FULL,0,4096,87),(RESTART,0x4000,4096,87),
                (FULL,OUT+4095,4096,87),(RESTART,2**64-1,4096,87)):
            before=self.mem.read(OUT,4096)
            self.assertEqual(self.query(h,cls,ptr,capacity),0)
            self.assertEqual(self.errors[-1],error)
            self.assertEqual(self.mem.read(OUT,4096),before)
        self.check_batch(h,B_ENTRIES[1:])
        self.assertEqual(self.query(h),0)
        self.assertEqual(self.errors[-1],18)
        self.check_batch(h,B_ENTRIES,RESTART)

    def test_access_type_isolation_and_empty_root(self):
        for access in (0,ATTR):
            h=self.open("b",access)
            self.assertNotEqual(h,INVALID_HANDLE)
            self.assertEqual(self.query(h),0)
            self.assertEqual(self.errors[-1],5)
        listing=self.open("b",LIST)
        self.assertNotEqual(listing,INVALID_HANDLE)
        self.assertEqual(self.call("GetFileTime",listing,OUT,0,0),0)
        self.assertEqual(self.errors[-1],5)
        self.assertEqual(self.open("b",LIST,0),INVALID_HANDLE)
        # The specific read bit is now valid for files. A directory
        # still requires its explicit BACKUP_SEMANTICS opt-in.
        self.assertEqual(self.errors[-1],5)
        file=self.table.open("a")
        mapping,error=self.table.create_mapping(file,0);self.assertEqual(error,0)
        search,_=self.table.find_first("b/*")
        closed=self.open("b");self.table.close(closed)
        for h,error in ((file,87),(mapping,6),(search,6),(closed,6),(INVALID_HANDLE,6)):
            self.assertEqual(self.query(h),0)
            self.assertEqual(self.errors[-1],error)
        self.assertEqual(self.open("a"),INVALID_HANDLE)
        self.assertEqual(self.errors[-1],87)
        self.assertEqual(self.mem.read(OUT,4096),b"!"*4096)
        self.table=VirtualFiles({},tree=True)
        self.api=file_services(self.table,self.mem,set_last_error=self.errors.append)
        root=self.open(".")
        for cls in (FULL,RESTART):
            self.assertEqual(self.query(root,cls),0)
            self.assertEqual(self.errors[-1],18)

    def test_cwd_aliases_shuffled_trees_unicode_and_independent_find(self):
        rng=random.Random(441)
        names=[f"d/f{i:02}" for i in range(28)]+["d/"+"x"*259,"d/😀","d/A/sub","d/b/sub"]
        entries=tuple(sorted((n.split("/")[1].casefold(),1 if n.count("/")==1 else 0,
                              1 if n.count("/")==1 else 16) for n in names))
        for _ in range(16):
            order=names[:];rng.shuffle(order)
            self.table=VirtualFiles(dict.fromkeys(order,b"x"),tree=True)
            self.api=file_services(self.table,self.mem,set_last_error=self.errors.append)
            h=self.open("D")
            search,first=self.table.find_first("d/*")
            self.assertIsNotNone(first)
            self.assertEqual(self.table.change_directory("d/a"),0)
            cursor=0
            while cursor<len(entries):
                batch=entries[cursor:cursor+rng.randrange(1,5)]
                self.check_batch(h,batch)
                cursor+=len(batch)
            self.assertEqual(self.query(h),0)
            self.assertEqual(self.errors[-1],18)
            self.assertIsNotNone(self.table.find_next(search))
            self.check_batch(h,entries[:1],RESTART)
            self.assertEqual(self.query(h,0,OUT,40),1)   # fixed metadata no cursor effect
            self.check_batch(h,entries[1:3])

    def test_exact_end_and_write_only_records(self):
        h=self.open(".")
        raw=expected(ROOT_ENTRIES[:1])
        end=2**64-len(raw)
        self.mem.map(end,len(raw),"rw")
        self.assertEqual(self.query(h,FULL,end,len(raw)),1)
        self.assertEqual(self.mem.read(end,len(raw)),raw)
        self.assertEqual(self.query(h,RESTART,end+1,len(raw)),0)
        self.assertEqual(self.errors[-1],87)
        self.check_batch(h,ROOT_ENTRIES[1:])
        self.mem.map(0x6000,len(expected(ROOT_ENTRIES)),"w")
        self.assertEqual(self.query(h,RESTART,0x6000,0xffffffff),1)


def guest(identity=False):
    names=("CreateFileW","GetFileInformationByHandleEx","CloseHandle")
    iat={name:0x20d0+i*8 for i,name in enumerate(names)}
    code=bytearray.fromhex("48 83 ec 38")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    rel("48 8d 0d",0x2280)
    emit("ba 01 00 00 00 45 31 c0 45 31 c9")
    emit("48 c7 44 24 20 03 00 00 00 48 c7 44 24 28 00 00 00 02 48 c7 44 24 30 00 00 00 00")
    rel("ff 15",iat[names[0]])
    emit("48 89 c3")
    for cls,addr,size,status in ((FULL,0x3000,70,0x3180),(19 if identity else FULL,0x3050,200,0x3184),
                                 (FULL,0x3120,70,0x3188),(20 if identity else RESTART,0x3120,90 if identity else 70,0x318c)):
        emit("48 89 d9 48 ba");code.extend(struct.pack("<Q",0xdeadbeef00000000|cls))
        rel("4c 8d 05",addr)
        emit("49 b9");code.extend(struct.pack("<Q",0xabad1dea00000000|size))
        rel("ff 15",iat[names[1]])
        rel("89 05",status)
    emit("48 89 d9");rel("ff 15",iat[names[2]]);rel("89 05",0x3190)
    emit("48 83 c4 38 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2120,0x20d0)
    data[0x520:0x52d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x2140+0x40*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4d0+i*8,rva)
        offset=0x400+rva-0x2000;raw=b"\0\0"+name.encode("ascii")+b"\0"
        data[offset:offset+len(raw)]=raw
    data[0x680:0x684]=b".\0\0\0"
    return data


class DirectoryBatchGuestTests(unittest.TestCase):
    def test_win64_continue_restart_and_close_all_engines(self):
        image=parse_pe(guest())
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,backend=backend,
                              files=FILES,file_tree=True)
            try:
                cpu.memory.write(IMAGE_BASE+0x3000,b"!"*0x180)
                cpu.run(1000)
                for addr,entries,capacity in ((0x3000,ROOT_ENTRIES[:1],80),
                                               (0x3050,ROOT_ENTRIES[1:],200),
                                               (0x3120,ROOT_ENTRIES[:1],80)):
                    raw=expected(entries)
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+addr,capacity),
                                     raw+b"!"*(capacity-len(raw)))
                self.assertEqual(struct.unpack("<5I",cpu.memory.read(IMAGE_BASE+0x3180,20)),
                                 (1,1,0,1,1))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
