"""One descriptive, read-only virtual volume; no host drive discovery."""
import itertools
import struct
import unittest

from pe_loader import parse_pe
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image
from tests.test_vfs import IMAGE_BASE
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import INVALID_HANDLE, VirtualFiles, file_services, file_service_placeholders

NAMES=("GetLogicalDrives","GetLogicalDriveStringsW","GetDriveTypeW",
       "GetVolumeInformationW","GetVolumeInformationByHandleW")
PATH=0x1000
OUT=0x4000
FILES={"root":b"abc","d/a":b"x","d/b":b""}


def wide(text):
    return text.encode("utf-16-le")+b"\0\0"


LABEL=wide("Xpider")
FS=wide("XpiderVFS")
DRIVES=wide("C:\\\0")
FIELDS=(LABEL,struct.pack("<I",1),struct.pack("<I",259),struct.pack("<I",0x80004),FS)


class VolumeTests(unittest.TestCase):
    def setUp(self):
        self.table=VirtualFiles(FILES,tree=True)
        self.mem=Memory()
        self.mem.map(PATH,4096,"rw")
        self.mem.map(OUT,4096,"rw",b"!"*4096)
        self.mem.map(0x6000,64,"r")
        self.errors=[123]
        self.api=file_services(self.table,self.mem,set_last_error=self.errors.append)

    def call(self,name,*args):
        return self.api["kernel32.dll",name](*args)

    def name(self,text):
        self.mem.write(PATH,wide(text))
        return PATH

    def volume(self,root=0,pointers=None,lc=7,fc=10,by_handle=False):
        if pointers is None:
            pointers=tuple(OUT+64*i+1 for i in range(5))
        label,serial,component,flags,fs=pointers
        return self.call(NAMES[4 if by_handle else 3],
                         root,label,lc,serial,component,flags,fs,fc)

    def assert_fields(self,pointers):
        expected=bytearray(b"!"*4096)
        for pointer,raw in zip(pointers,FIELDS):
            if pointer:
                expected[pointer-OUT:pointer-OUT+len(raw)]=raw
        self.assertEqual(self.mem.read(OUT,4096),expected)

    def test_only_tree_binds_and_enumerates_one_root(self):
        flat=VirtualFiles({"x":b""})
        for name in NAMES:
            key=("kernel32.dll",name)
            self.assertNotIn(key,file_services(flat,self.mem))
            self.assertNotIn(key,file_service_placeholders())
            self.assertIn(key,file_service_placeholders(tree=True))
            self.assertIn(key,self.api)
        self.assertEqual(self.call(NAMES[0]),4)
        for capacity in range(5):
            self.assertEqual(self.call(NAMES[1],(1<<32)|capacity,0x6000),5)
        self.assertEqual(self.call(NAMES[1],0,0),5)
        self.assertEqual(self.call(NAMES[1],5,OUT+1),4)
        self.assertEqual(self.mem.read(OUT,4096),b"!"+DRIVES+b"!"*(4095-len(DRIVES)))
        self.assertEqual(self.errors,[123])
        self.assertEqual(self.call(NAMES[2],0),3)
        for root in ("C:\\","c:/","\\\\?\\c:\\"):
            self.assertEqual(self.call(NAMES[2],self.name(root)),3)
        for root in ("D:\\","C:","C:\\Xpider","C:\\Windows","\\\\host\\share\\",""):
            self.assertEqual(self.call(NAMES[2],self.name(root)),1)
            self.assertEqual(self.errors,[123])
            self.assertEqual(self.volume(PATH),0)
            self.assertEqual(self.errors[-1],3)
            self.errors[:]=[123]
        self.assertEqual(self.call(NAMES[2],0x7000),0)
        self.assertEqual(self.errors[-1],87)
        self.assertEqual(self.volume(0x7000),0)
        self.assertEqual(self.errors[-1],87)

    def test_all_optional_fields_and_actual_spans(self):
        for bits in itertools.product((0,1),repeat=5):
            pointers=tuple(OUT+64*i+1 if bit else 0 for i,bit in enumerate(bits))
            self.mem.write(OUT,b"!"*4096)
            self.assertEqual(self.volume(pointers=pointers,
                                         lc=(1<<40)|7 if bits[0] else 0,
                                         fc=(1<<48)|10 if bits[4] else 0),1)
            self.assert_fields(pointers)
        self.assertEqual(self.errors,[123])
        for lc in range(7):
            self.mem.write(OUT,b"!"*4096)
            self.assertEqual(self.volume(lc=lc),0)
            self.assertEqual(self.errors[-1],122)
            self.assertEqual(self.mem.read(OUT,4096),b"!"*4096)
        for fc in range(10):
            self.assertEqual(self.volume(fc=fc),0)
            self.assertEqual(self.errors[-1],122)
            self.assertEqual(self.mem.read(OUT,4096),b"!"*4096)
        # Capacity does not imply the complete declared span is touched.
        pointers=(OUT+4000,OUT+4040,OUT+4044,OUT+4048,OUT+4076)
        self.assertEqual(self.volume(pointers=pointers,lc=0xffffffff,fc=0xffffffff),1)
        self.assert_fields(pointers)

    def test_overlapping_outputs_bad_pointer_and_input_alias(self):
        pointers=[OUT+64*i+1 for i in range(5)]
        for i,j in itertools.combinations(range(5),2):
            overlap=pointers[:];overlap[j]=overlap[i]+len(FIELDS[i])-1
            self.assertEqual(self.volume(pointers=overlap),0)
            self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.mem.read(OUT,4096),b"!"*4096)
        for i in range(5):
            for bad in (0x6000,0x7000,2**64-len(FIELDS[i])+1):
                badptr=pointers[:];badptr[i]=bad
                self.assertEqual(self.volume(pointers=badptr),0)
                self.assertEqual(self.errors[-1],87)
                self.assertEqual(self.mem.read(OUT,4096),b"!"*4096)
        self.name("C:\\")
        alias=pointers[:];alias[0]=PATH
        self.assertEqual(self.volume(PATH,pointers=alias),1)
        self.assertEqual(self.mem.read(PATH,len(LABEL)),LABEL)
        alias[0]=0;self.assert_fields(alias)

    def test_handle_queries_share_serial_and_leave_positions_unchanged(self):
        root,error=self.table.open_directory(".",read_attributes=False,list_directory=True)
        self.assertEqual(error,0)
        h=self.table.open("root")
        metadata=self.table.open("d/a",readable=False)
        self.assertEqual(self.table.seek(h,2),2)
        self.assertEqual(self.table.change_directory("d"),0)
        pointers=tuple(OUT+64*i+1 for i in range(5))
        for handle in (root,h,metadata):
            self.mem.write(OUT,b"!"*4096)
            self.assertEqual(self.volume(handle,by_handle=True),1)
            self.assert_fields(pointers)
            record,error=self.table.information(handle,18)
            self.assertEqual(error,0)
            self.assertEqual(record[:8],struct.pack("<Q",1))
        self.assertEqual(self.table.seek(h,0,1),2)
        self.assertEqual(self.table.read(h,9),b"c")
        self.assertEqual(self.table._handles[root].directory_cursor,0)
        self.table.close(metadata)
        mapping,error=self.table.create_mapping(h,0)
        self.assertEqual(error,0)
        search,_=self.table.find_first("*")
        self.mem.write(OUT,b"!"*4096)
        for invalid in (0,metadata,mapping,search,INVALID_HANDLE,h+(1<<32)):
            self.assertEqual(self.volume(invalid,by_handle=True),0)
            self.assertEqual(self.errors[-1],6)
            self.assertEqual(self.mem.read(OUT,4096),b"!"*4096)

    def test_exact_address_space_end_write_only_and_unmapped_root(self):
        high=2**64-len(FS)
        self.mem.map(high,len(FS),"rw")
        self.assertEqual(self.volume(pointers=(0,0,0,0,high)),1)
        self.assertEqual(self.mem.read(high,len(FS)),FS)
        self.assertEqual(self.volume(pointers=(0,0,0,0,high+1)),0)
        self.assertEqual(self.errors[-1],87)
        self.mem.map(0x8000,len(LABEL),"w")
        self.assertEqual(self.volume(pointers=(0x8000,0,0,0,0)),1)
        self.mem.map(0x9000,len(DRIVES),"rw")
        self.assertEqual(self.call(NAMES[1],0xffffffff,0x9000),4)
        self.assertEqual(self.mem.read(0x9000,len(DRIVES)),DRIVES)
        for pointer in (0,0x6000,0x9001):
            self.assertEqual(self.call(NAMES[1],5,pointer),0)
            self.assertEqual(self.errors[-1],87)
        self.mem.map(0xa000,6,"r",b"C\0:\0\\\0")
        self.assertEqual(self.call(NAMES[2],0xa000),0)
        self.assertEqual(self.volume(0xa000),0)
        self.assertEqual(self.errors[-1],87)


def guest():
    names=("CreateFileW",*NAMES)
    iat={name:0x20d0+i*8 for i,name in enumerate(names)}
    code=bytearray()
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def imm(s,value):
        emit(s);code.extend(struct.pack("<Q",value))
    def call(name):rel("ff 15",iat[name])
    def stack_pointer(slot,target):
        rel("48 8d 05",target)
        emit("48 89 44 24");code.append(slot)
    emit("48 83 ec 48")
    call(NAMES[0]);rel("89 05",0x3000)
    imm("48 b9",(1<<40)|5);rel("48 8d 15",0x3010)
    call(NAMES[1]);rel("89 05",0x3004)
    rel("48 8d 0d",0x3010);call(NAMES[2]);rel("89 05",0x3008)
    rel("48 8d 0d",0x2310);emit("31 d2 45 31 c0 45 31 c9")
    emit("48 c7 44 24 20 03 00 00 00 48 c7 44 24 28 00 00 00 00 48 c7 44 24 30 00 00 00 00")
    call(names[0]);emit("48 89 c3")
    for addr,name in ((0x3040,NAMES[3]),(0x3080,NAMES[4])):
        if name==NAMES[3]:rel("48 8d 0d",0x3010)
        else:emit("48 89 d9")
        rel("48 8d 15",addr)
        imm("49 b8",(1<<40)|7)
        rel("4c 8d 0d",addr+16)
        stack_pointer(0x20,addr+20)
        stack_pointer(0x28,addr+24)
        stack_pointer(0x30,addr+28)
        imm("48 b8",(1<<48)|10);emit("48 89 44 24 38")
        call(name);rel("89 05",addr+48)
    emit("48 83 c4 48 31 c0 c3")
    assert len(code)<=0x200
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2120,0x20d0)
    data[0x520:0x52d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x2140+0x40*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4d0+i*8,rva)
        raw=b"\0\0"+name.encode("ascii")+b"\0";at=0x400+rva-0x2000
        data[at:at+len(raw)]=raw
    data[0x710:0x710+len(wide("root"))]=wide("root")
    return parse_pe(data)


class VolumeGuestTests(unittest.TestCase):
    def test_tree_opt_in_and_eight_argument_queries_all_engines(self):
        image=guest()
        with self.assertRaisesRegex(PEExecutionError,"unresolved import"):
            create_pe_cpu(image,files=FILES)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,backend=backend,
                              files=FILES,file_tree=True)
            try:
                cpu.memory.write(IMAGE_BASE+0x3000,b"!"*0x100)
                cpu.run(1000)
                self.assertEqual(struct.unpack("<III",cpu.memory.read(IMAGE_BASE+0x3000,12)),
                                 (4,4,3))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3010,len(DRIVES)),DRIVES)
                expected=LABEL+b"!!"+b"".join(FIELDS[1:])+struct.pack("<I",1)
                for addr in (0x3040,0x3080):
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+addr,len(expected)),expected)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
