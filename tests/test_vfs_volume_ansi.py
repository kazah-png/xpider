"""Narrow aliases for the single descriptive, immutable tree volume."""
import itertools
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image, IMAGE_BASE
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import VirtualFiles, file_services, file_service_placeholders

NAMES=("GetLogicalDriveStringsA","GetDriveTypeA","GetVolumeInformationA")
PATH, OUT = 0x10000, 0x20000
FILES={"root":b"abc","d/a":b"x","é/b":b""}
HIGH=0xfacebeef00000000
DRIVES=b"C:\\\0\0"
FIELDS=(b"Xpider\0",struct.pack("<I",1),struct.pack("<I",259),
        struct.pack("<I",0x80004),b"XpiderVFS\0")


class AnsiVolumeTests(unittest.TestCase):
    def setUp(self):
        self.table=VirtualFiles(FILES,tree=True)
        self.mem=Memory()
        self.mem.map(PATH,1024,"rw",b"!"*1024)
        self.mem.map(OUT,512,"rw",b"!"*512)
        self.errors=[123]
        self.api=file_services(self.table,self.mem,set_last_error=self.errors.append)

    def call(self,name,*args):
        return self.api["kernel32.dll",name](*args)

    def path(self,name,wide=False):
        self.mem.write(PATH,name.encode("utf-16-le" if wide else "ascii")+
                       (b"\0\0" if wide else b"\0"))
        return PATH

    def volume(self,root=0,pointers=None,lc=7,fc=10,wide=False):
        if pointers is None:pointers=tuple(OUT+32*i+1 for i in range(5))
        label,serial,component,flags,fs=pointers
        return self.call("GetVolumeInformationW" if wide else NAMES[2],
                         root,label,lc,serial,component,flags,fs,fc)

    def check_fields(self,pointers,wide=False):
        expected=bytearray(b"!"*512)
        for i,(pointer,raw) in enumerate(zip(pointers,FIELDS)):
            if not pointer:continue
            if wide and i in (0,4):raw=raw.decode("ascii").encode("utf-16-le")
            expected[pointer-OUT:pointer-OUT+len(raw)]=raw
        self.assertEqual(self.mem.read(OUT,512),expected)

    def test_tree_only_binding_and_exact_multistring(self):
        for name in NAMES:
            key=("kernel32.dll",name)
            self.assertNotIn(key,file_service_placeholders())
            self.assertNotIn(key,file_services(VirtualFiles(FILES),self.mem))
            self.assertIn(key,file_service_placeholders(tree=True))
            self.assertIn(key,self.api)
        self.assertEqual(self.call("GetLogicalDrives"),4)
        for n in range(5):
            self.assertEqual(self.call(NAMES[0],HIGH|n,0xdeadbeef),5)
        self.assertEqual(self.mem.read(OUT,512),b"!"*512)
        self.assertEqual(self.call(NAMES[0],5,OUT+1),4)
        self.assertEqual(self.mem.read(OUT,512),b"!"+DRIVES+b"!"*506)
        self.assertEqual(self.call(NAMES[0],0xffffffff,OUT+507),4)
        self.assertEqual(self.mem.read(OUT+507,5),DRIVES)
        for pointer in (0,0xdeadbeef,OUT+508):
            self.assertEqual(self.call(NAMES[0],5,pointer),0)
            self.assertEqual(self.errors[-1],87)

    def test_root_aliases_seeded_parity_and_no_host_identity(self):
        h=self.table.open("root")
        self.assertEqual(self.table.read(h,2),b"ab")
        self.assertEqual(self.table.change_directory("d"),0)
        rng=random.Random(8261)
        self.assertEqual(self.call(NAMES[1],0),3)
        for i in range(2048):
            drive=rng.choice(("C","c","D","d","X","x"))
            sep=rng.choice(("\\","/"))
            prefix=rng.choice(("","\\\\?\\","//?/"))
            suffix=rng.choice(("",sep,sep+"Xpider",sep+"Windows"))
            name=prefix+drive+":"+suffix
            expected=3 if drive.lower()=="c" and suffix==sep else 1
            self.assertEqual(self.call(NAMES[1],self.path(name)),expected,name)
            self.assertEqual(self.call("GetDriveTypeW",self.path(name,True)),expected,name)
            before=len(self.errors)
            self.assertEqual(self.volume(self.path(name),(0,)*5),int(expected==3))
            self.assertEqual(self.errors[before:],[] if expected==3 else [3])
        self.assertEqual(self.table.read(h,4),b"c")
        self.assertEqual(self.table.current_directory,"C:\\Xpider\\d")
        self.assertEqual(self.table._next_handle,h+1)

    def test_all_optional_fields_and_low_dword_sizes(self):
        for wide in (False,True):
            for bits in itertools.product((0,1),repeat=5):
                pointers=tuple(OUT+32*i+1 if bit else 0 for i,bit in enumerate(bits))
                self.mem.write(OUT,b"!"*512)
                self.assertEqual(self.volume(pointers=pointers,lc=HIGH|7 if bits[0] else 0,
                                             fc=HIGH|10 if bits[4] else 0,wide=wide),1)
                self.check_fields(pointers,wide)
        self.assertEqual(self.errors,[123])
        self.mem.write(OUT,b"!"*512)
        for lc,fc in [(n,10) for n in range(7)]+[(7,n) for n in range(10)]:
            self.assertEqual(self.volume(lc=HIGH|lc,fc=HIGH|fc),0)
            self.assertEqual(self.errors[-1],122)
            self.assertEqual(self.mem.read(OUT,512),b"!"*512)

    def test_all_high_input_bytes_and_bounded_terminator(self):
        for byte in range(128,256):
            self.mem.write(PATH,b"C:\\"+bytes([byte])+b"\0")
            self.assertEqual(self.call(NAMES[1],PATH),0)
            self.assertEqual(self.volume(PATH),0)
            self.assertEqual(self.errors[-2:],[87,87])
        self.assertEqual(self.mem.read(OUT,512),b"!"*512)
        for n in (259,260):
            self.mem.write(PATH,b"x"*n+b"\0")
            self.assertEqual(self.call(NAMES[1],PATH),1 if n==259 else 0)
            self.assertEqual(self.volume(PATH),0)
            self.assertEqual(self.errors[-1],3 if n==259 else 87)
        self.mem.map(0x30000,3,"r",b"C:\\")
        self.assertEqual(self.call(NAMES[1],0x30000),0)
        self.assertEqual(self.errors[-1],87)
        self.mem.map((1<<64)-4,4,"r",b"C:\\\0")
        self.assertEqual(self.call(NAMES[1],(1<<64)-4),3)
        self.assertEqual(self.call(NAMES[1],(1<<64)-3),1)

    def test_overlap_late_failure_exact_spans_and_root_alias(self):
        self.mem.map(0x30000,6,"rw",b"!"*6)
        self.mem.map(0x31000,10,"r",b"!"*10)
        self.mem.map((1<<64)-10,10,"rw",b"!"*10)
        good=tuple(OUT+32*i+1 for i in range(5))
        for i,j in itertools.combinations(range(5),2):
            bad=list(good);bad[j]=bad[i]+len(FIELDS[i])-1
            self.assertEqual(self.volume(pointers=bad),0)
            self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.mem.read(OUT,512),b"!"*512)
        # Entire field inventory is checked before any publication.
        for i in range(5):
            bad=list(good);bad[i]=0x31000
            self.assertEqual(self.volume(pointers=bad),0)
            self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.mem.read(OUT,512),b"!"*512)
        self.assertEqual(self.volume(pointers=(0x30000,0,0,0,0)),0)
        self.assertEqual(self.mem.read(0x30000,6),b"!"*6)
        self.assertEqual(self.volume(pointers=(0,0,0,0,(1<<64)-9)),0)
        self.assertEqual(self.volume(pointers=(0,0,0,0,(1<<64)-10)),1)
        self.assertEqual(self.mem.read((1<<64)-10,10),FIELDS[4])
        self.assertEqual(self.volume(self.path("C:\\"),(PATH,0,0,0,0)),1)
        self.assertEqual(self.mem.read(PATH,7),FIELDS[0])
        self.mem.map(0x32000,7,"w")
        self.assertEqual(self.volume(pointers=(0x32000,0,0,0,0),lc=0xffffffff),1)


def guest():
    names=(*NAMES,NAMES[2],"GetLastError","SetLastError")
    code=bytearray.fromhex("48 83 ec 48")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def imm(s,value):
        emit(s);code.extend(struct.pack("<Q",value))
    def call(i):rel("ff 15",0x2200+8*i)
    def save(i):rel("89 05",0x3180+4*i)
    def stack_pointer(slot,target):
        rel("48 8d 05",target);emit("48 89 44 24");code.append(slot)
    emit("b9 7b 00 00 00");call(5)
    imm("48 b9",HIGH|5);rel("48 8d 15",0x3100);call(0);save(0)
    rel("48 8d 0d",0x3100);call(1);save(1)
    for i,addr in enumerate((0x3120,0x3150)):
        rel("48 8d 0d",0x3100)
        rel("48 8d 15",addr)
        imm("49 b8",HIGH|7);rel("4c 8d 0d",addr+8)
        stack_pointer(0x20,addr+12)
        stack_pointer(0x28,addr+16)
        stack_pointer(0x30,addr+20)
        imm("48 b8",HIGH|(10 if i==0 else 9));emit("48 89 44 24 38")
        call(2+i);save(2+i)
        call(4);save(4+i)
    emit("48 83 c4 48 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    assert len(code)<=0x200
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
    return parse_pe(data)


class AnsiVolumeGuestTests(unittest.TestCase):
    def test_authored_guest_all_engines_eight_args_repeated_imports_and_errors(self):
        image=guest()
        for kwargs in ({},{"files":FILES}):
            with self.assertRaises(PEExecutionError):create_pe_cpu(image,win32_threads=True,**kwargs)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,win32_threads=True,
                              files=FILES,file_tree=True,backend=backend)
            try:
                cpu.memory.write(IMAGE_BASE+0x3100,b"!"*0x100)
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100,5),DRIVES)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3120,30),
                                 FIELDS[0]+b"!"+b"".join(FIELDS[1:]))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3150,30),b"!"*30)
                self.assertEqual(struct.unpack("<6I",cpu.memory.read(IMAGE_BASE+0x3180,24)),
                                 (4,3,1,0,123,122))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
