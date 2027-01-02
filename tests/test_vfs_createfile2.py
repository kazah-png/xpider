"""Read-only CreateFile2 over the existing manifest and open-object ledger."""
import random
import struct
import unittest

from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import VirtualFiles, file_services, file_service_placeholders

NAME="CreateFile2"
OUT,PATH,PARAM=0x1000,0x2000,0x3000
INVALID=(1<<64)-1
HIGH=0xfacebeef00000000
READ,ATTR,DATA,BACKUP=0x80000000,0x80,1,0x02000000


def record(size=32,attributes=0,flags=0,qos=0,security=0,template=0):
    return struct.pack("<4I2Q",size,attributes,flags,qos,security,template)


class CreateFile2Tests(unittest.TestCase):
    def make(self, tree=False, files=None):
        self.table=VirtualFiles(files or {"d/asset":b"1234","d/empty":b""},tree=tree)
        self.mem=Memory();self.mem.map(PATH,1024,"rw");self.mem.map(PARAM,64,"rw")
        self.mem.map(OUT,128,"rw",b"!"*128)
        self.errors=[42]
        self.api=file_services(self.table,self.mem,set_last_error=self.errors.append)

    def call(self,name,*args):
        return self.api["kernel32.dll",name](*args)

    def name(self,name):
        self.mem.write(PATH,(name+"\0").encode("utf-16-le"));return PATH

    def open(self,name,access=READ,share=7,params=0):
        return self.call(NAME,self.name(name),HIGH|access,HIGH|share,HIGH|3,params)

    def test_exact_record_optional_and_existing_open_semantics(self):
        for tree in (False,True):
            self.make(tree)
            for name,size in (("d/asset",4),("d/empty",0)):
                for access in (0,READ,ATTR,DATA,ATTR|DATA):
                    for raw in (None,record(),record(attributes=1),record(attributes=0x80)):
                        if raw:self.mem.write(PARAM,raw)
                        h=self.open(name,access,7,PARAM if raw else 0)
                        self.assertNotEqual(h,INVALID)
                        legacy=self.call("CreateFileW",PATH,access,7,0,3,0,0)
                        self.assertNotEqual(legacy,INVALID)
                        for handle in (h,legacy):
                            self.assertEqual(self.call("GetFileSizeEx",handle,OUT),1)
                            self.assertEqual(self.mem.read(OUT,8),struct.pack("<Q",size))
                        self.assertEqual(self.call("GetFileInformationByHandleEx",h,18,OUT,24),1)
                        want=self.mem.read(OUT,24)
                        self.assertEqual(self.call("GetFileInformationByHandleEx",legacy,18,OUT,24),1)
                        self.assertEqual(self.mem.read(OUT,24),want)
                        self.assertEqual(self.call("CloseHandle",h),1)
                        self.assertEqual(self.call("CloseHandle",legacy),1)
            self.assertEqual(self.errors,[42])

    def test_directory_marker_shared_cursor_and_independent_opens(self):
        self.make(True)
        self.mem.write(PARAM,record(flags=BACKUP))
        d=self.open("d",ATTR|DATA,7,PARAM);self.assertNotEqual(d,INVALID)
        self.assertEqual(self.call("GetFileInformationByHandleEx",d,1,OUT,24),1)
        self.assertEqual(self.mem.read(OUT,24),struct.pack("<QQIBB2x",0,0,1,0,1))
        self.assertEqual(self.open("d",ATTR,7,0),INVALID);self.assertEqual(self.errors[-1],5)
        self.assertEqual(self.open("d/asset",READ,7,PARAM),INVALID)
        self.assertEqual(self.errors[-1],87)
        self.mem.write(PARAM,record())
        h=self.open("d/asset",READ,7,PARAM);legacy=self.call("CreateFileW",PATH,READ,7,0,3,0,0)
        self.assertEqual(self.table.seek(h,2),2)
        self.assertEqual(self.table.seek(legacy,0,1),0)
        alias,error=self.table.duplicate(h);self.assertEqual(error,0)
        self.assertEqual(self.table.seek(alias,0,1),2)
        self.assertEqual(self.call("ReadFile",alias,OUT,2,OUT+16,0),1)
        self.assertEqual(self.mem.read(OUT,2),b"34")
        self.assertEqual(self.table.seek(h,0,1),4)
        self.assertEqual(self.table.seek(legacy,0,1),0)

    def test_invalid_args_and_entire_parameter_record_before_open(self):
        self.make(True)
        p=self.name("d/asset");start=self.table._next_handle
        for raw in (record(size=31),record(size=33),record(attributes=3),
                    record(attributes=BACKUP),record(flags=1),record(flags=0x40000000),
                    record(qos=1),record(security=1),record(template=1)):
            self.mem.write(PARAM,raw)
            self.assertEqual(self.call(NAME,p,READ,7,3,PARAM),INVALID)
            self.assertEqual(self.errors[-1],87)
        self.mem.map(0x4000,31,"r",record()[:-1]);self.mem.map(0x401f,1,"r")
        self.mem.map(0x5000,32,"w",record());self.mem.map((1<<64)-32,32,"r",record())
        for address in (True,-1,1<<64,0x4000,0x5000,(1<<64)-31):
            self.assertEqual(self.call(NAME,p,READ,7,3,address),INVALID)
            self.assertEqual(self.errors[-1],87)
        for access,share,disposition in ((0x40000000,7,3),(READ,8,3),(READ,7,1),(READ,7,5),
                                           (True,7,3),(READ,-1,3),(READ,7,1<<64)):
            self.assertEqual(self.call(NAME,p,access,share,disposition,0),INVALID)
            self.assertEqual(self.errors[-1],87)
        for name,error in (("d/absent",2),("absent/x",3),("../asset",87)):
            self.assertEqual(self.open(name),INVALID);self.assertEqual(self.errors[-1],error)
        self.assertEqual(self.table._next_handle,start)
        self.assertEqual(self.mem.read(OUT,128),b"!"*128)
        self.assertNotEqual(self.call(NAME,self.name("d/asset"),READ,7,3,(1<<64)-32),INVALID)

    def test_seeded_share_rights_match_legacy_and_no_leaked_handles(self):
        rng=random.Random(0x43524632)
        for tree in (False,True):
            self.make(tree)
            other=VirtualFiles({"d/asset":b"1234","d/empty":b""},tree=tree)
            err=[42];ref=file_services(other,self.mem,set_last_error=err.append)
            live=[]
            for _ in range(1024):
                if live and rng.randrange(3)==0:
                    i=rng.randrange(len(live));a,b=live.pop(i)
                    self.assertEqual(self.call("CloseHandle",a),ref["kernel32.dll","CloseHandle"](b))
                else:
                    name=rng.choice(("d/asset","d/empty","missing"))
                    access=rng.choice((0,READ,DATA,ATTR,ATTR|DATA));share=rng.randrange(8)
                    self.mem.write(PARAM,record(attributes=rng.choice((0,1,0x80))))
                    a=self.open(name,access,share,PARAM)
                    b=ref["kernel32.dll","CreateFileW"](PATH,access,share,0,3,0,0)
                    self.assertEqual(a==INVALID,b==INVALID)
                    self.assertEqual(self.errors[-1],err[-1])
                    if a!=INVALID:live.append((a,b))
                self.assertEqual(self.table.handle_count(),other.handle_count())

    def test_guest_repeated_fifth_argument_all_engines(self):
        code=bytearray.fromhex("48 83 ec 28")
        def emit(s):code.extend(bytes.fromhex(s))
        def rel(op,target):
            emit(op);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        def imm(op,value):
            emit(op);code.extend(struct.pack("<I",value))
        for group in range(2):
            for i,params in enumerate((0,0x3480,0x34a0)):
                rel("48 8d 0d",0x3400);imm("ba",READ);imm("41 b8",7);imm("41 b9",3)
                if params:
                    rel("48 8d 05",params);emit("48 89 44 24 20")
                else:emit("48 c7 44 24 20 00 00 00 00")
                rel("ff 15",0x2200+group*0x40);rel("48 89 05",0x3100+group*24+i*8)
        emit("48 83 c4 28 31 c0 c3")
        image,_=fixture("kernel32.dll",(NAME,),bytes(code))
        self.assertIn(("kernel32.dll",NAME),file_service_placeholders())
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,files={"asset":b"1234"},backend=backend)
            try:
                cpu.memory.map(IMAGE_BASE+0x3400,12,"r","asset\0".encode("utf-16-le"))
                cpu.memory.map(IMAGE_BASE+0x3480,64,"r",record(attributes=0x80)+record(qos=1))
                cpu.run(1000)
                handles=struct.unpack("<6Q",cpu.memory.read(IMAGE_BASE+0x3100,48))
                self.assertEqual((handles[2],handles[5]),(INVALID,INVALID))
                valid=[handles[i] for i in (0,1,3,4)]
                self.assertEqual(len(set(valid)),4)
                self.assertTrue(all(cpu.files.size(h)==4 for h in valid))
                self.assertEqual(cpu.files.handle_count(),4)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
