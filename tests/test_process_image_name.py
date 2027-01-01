"""Complete fixed process image path queries in the synthetic module model."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from tests.test_sse41_extrema import backends
from xpider_emu.memory import Memory
from xpider_emu.module_info import module_services, module_service_placeholders
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.threads import CURRENT_PROCESS, CURRENT_THREAD

BASE,SIZE=0x150000000,0x4000
OUT,COUNT=0x1000,0x2000
HIGH=0xfacebeef00000000
PATH="C:\\Xpider\\fixture.exe"
NAMES=("QueryFullProcessImageNameA","QueryFullProcessImageNameW")


def encoded(wide):
    return (PATH+"\0").encode("utf-16-le" if wide else "ascii")


class ProcessImageNameTests(unittest.TestCase):
    def setUp(self):
        self.mem=Memory()
        self.mem.map(OUT,128,"rw",b"!"*128)
        self.mem.map(COUNT,16,"rw",b"!"*16)
        self.errors=[42]
        self.api=module_services(self.mem,BASE,SIZE,set_last_error=self.errors.append)

    def call(self,name,*args):
        return self.api["kernel32.dll",name](*args)

    def reset(self,capacity=100):
        self.mem.write(OUT,b"!"*128)
        self.mem.write(COUNT,struct.pack("<I",capacity)+b"!"*12)
        self.errors[:]=[42]

    def test_exact_capacity_all_or_none_and_retained_last_error(self):
        for wide,name in enumerate(NAMES):
            raw=encoded(wide)
            for capacity in (*range(len(PATH)+6),0xffffffff):
                self.reset(capacity)
                good=capacity>len(PATH)
                self.assertEqual(self.call(name,CURRENT_PROCESS,HIGH,OUT+1,COUNT),int(good))
                self.assertEqual(self.mem.read(OUT,128),
                    b"!"+raw+b"!"*(127-len(raw)) if good else b"!"*128)
                self.assertEqual(self.mem.read(COUNT,16),
                    struct.pack("<I",len(PATH) if good else capacity)+b"!"*12)
                self.assertEqual(self.errors,[42] if good else [42,122])
            self.reset(len(PATH))
            self.assertEqual(self.call(name,CURRENT_PROCESS,0,0x800000,COUNT),0)
            self.assertEqual(self.errors,[42,122])

    def test_bad_process_flags_and_pointer_types_preserve_both_outputs(self):
        for name in NAMES:
            for process in (0,CURRENT_THREAD,BASE,-1,True,1<<64,[],4.5):
                self.reset()
                self.assertEqual(self.call(name,process,0,OUT,COUNT),0)
                self.assertEqual(self.errors,[42,6])
                self.assertEqual(self.mem.read(OUT,128),b"!"*128)
                self.assertEqual(self.mem.read(COUNT,4),struct.pack("<I",100))
            for flags in (1,2,0xffffffff,-1,True,1<<64,[],1.0,HIGH|1):
                self.reset()
                self.assertEqual(self.call(name,CURRENT_PROCESS,flags,OUT,COUNT),0)
                self.assertEqual(self.errors,[42,87])
            for bad in (0,-1,True,1<<64,[],1.0):
                for output,count in ((bad,COUNT),(OUT,bad)):
                    self.reset()
                    self.assertEqual(self.call(name,CURRENT_PROCESS,0,output,count),0)
                    self.assertEqual(self.errors,[42,87])
                    self.assertEqual(self.mem.read(OUT,128),b"!"*128)
                    self.assertEqual(self.mem.read(COUNT,4),struct.pack("<I",100))

    def test_complete_disjoint_records_and_exact_boundary(self):
        self.mem.map(0x3000,4,"r",struct.pack("<I",100))
        self.mem.map(0x4000,4,"w",struct.pack("<I",100))
        self.mem.map(0x5000,2,"rw",b"AA")
        self.mem.map(0x5002,2,"rw",b"BB")
        self.mem.map(0x6000,128,"r",b"!"*128)
        top=2**64-64
        self.mem.map(top,64,"rw",b"!"*64)
        for wide,name in enumerate(NAMES):
            raw=encoded(wide)
            n=len(raw)
            for ptr in (0x3000,0x4000,0x5000,0x8000,COUNT+13):
                self.reset()
                self.assertEqual(self.call(name,CURRENT_PROCESS,0,OUT,ptr),0)
                self.assertEqual(self.errors,[42,87])
                self.assertEqual(self.mem.read(OUT,128),b"!"*128)
            for ptr in (0x6000,OUT+129-n,0x5000,top+65-n,0x8000):
                self.reset()
                self.assertEqual(self.call(name,CURRENT_PROCESS,0,ptr,COUNT),0)
                self.assertEqual(self.errors,[42,87])
                self.assertEqual(self.mem.read(COUNT,4),struct.pack("<I",100))
            for offset in range(-3,n):
                self.reset()
                c=OUT+16+offset
                self.mem.write(c,struct.pack("<I",100))
                before=self.mem.read(OUT,128)
                self.assertEqual(self.call(name,CURRENT_PROCESS,0,OUT+16,c),0)
                self.assertEqual(self.errors,[42,87])
                self.assertEqual(self.mem.read(OUT,128),before)
            self.reset()
            self.assertEqual(self.call(name,CURRENT_PROCESS,0,top+64-n,COUNT),1)
            self.assertEqual(self.mem.read(top+64-n,n),raw)
            self.reset()
            self.mem.write(OUT+n,struct.pack("<I",100))
            self.assertEqual(self.call(name,CURRENT_PROCESS,0,OUT,OUT+n),1)
            self.assertEqual(self.mem.read(OUT,n+4),raw+struct.pack("<I",len(PATH)))
        self.assertEqual(self.mem.read(0x5000,2),b"AA")
        self.assertEqual(self.mem.read(0x5002,2),b"BB")

    def test_alias_round_trip_and_fixed_identity_for_seeded_relocations(self):
        rng=random.Random(65201)
        for _ in range(1024):
            self.reset()
            size=rng.randrange(1,1<<32)
            base=rng.randrange(1,(1<<64)-size+1)
            api=module_services(self.mem,base,size)
            wide=rng.randrange(2)
            suffix="W" if wide else "A"
            self.assertEqual(api["kernel32.dll",NAMES[wide]](CURRENT_PROCESS,0,OUT,COUNT),1)
            raw=encoded(wide)
            self.assertEqual(self.mem.read(OUT,len(raw)),raw)
            letters="".join(c.upper() if rng.getrandbits(1) else c.lower() for c in PATH)+"\0"
            self.mem.write(OUT,letters.encode("utf-16-le" if wide else "ascii"))
            self.assertEqual(api["kernel32.dll","GetModuleHandle"+suffix](OUT),base)
            self.assertEqual(api["kernel32.dll","GetModuleHandleEx"+suffix](2,OUT,COUNT),1)
            self.assertEqual(self.mem.read(COUNT,8),struct.pack("<Q",base))
        for wide in (False,True):
            suffix="W" if wide else "A"
            for bad in ("D:\\Xpider\\fixture.exe","C:/Xpider/fixture.exe",
                        "C:\\Other\\fixture.exe","C:\\Xpider\\.\\fixture.exe"):
                self.mem.write(OUT,(bad+"\0").encode("utf-16-le" if wide else "ascii"))
                self.assertEqual(self.call("GetModuleHandle"+suffix,OUT),0)
                self.assertEqual(self.errors[-1],126)


def guest():
    names=(*NAMES,"GetModuleHandleW","SetLastError","GetLastError")
    iat={name:0x2100+i*8 for i,name in enumerate(names)}
    code=bytearray.fromhex("48 83 ec 28")
    def rel(op,target):
        code.extend(bytes.fromhex(op));code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def imm(op,value):
        code.extend(bytes.fromhex(op));code.extend(struct.pack("<I",value))
    def call(name):rel("ff 15",iat[name])
    def save(i):rel("89 05",0x3100+4*i)
    def query(name,flags,out,count):
        code.extend(bytes.fromhex("48 c7 c1 ff ff ff ff"))
        imm("ba",flags);rel("4c 8d 05",out);rel("4c 8d 0d",count);call(name)
    imm("b9",42);call("SetLastError")
    query(NAMES[0],0,0x3000,0x30c0);save(0)
    query(NAMES[1],0,0x3040,0x30c4);save(1)
    call("GetLastError");save(2)
    query(NAMES[1],0,0x3080,0x30c8);save(3)
    call("GetLastError");save(4)
    rel("48 8d 0d",0x3040);call("GetModuleHandleW");rel("48 89 05",0x3120)
    query(NAMES[0],1,0x3080,0x30c0);save(5)
    call("GetLastError");save(6)
    code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2180,0x2100)
    data[0x580:0x58d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x21c0+0x40*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x500+i*8,rva)
        start=0x400+rva-0x2000
        raw=bytes(2)+name.encode("ascii")+bytes(1)
        data[start:start+len(raw)]=raw
    # Authored, unused DIR64 relocation makes the identical RIP-relative
    # guest loadable at either base; it does not change the path data.
    struct.pack_into("<II",data,0x98+112+5*8,0x2500,12)
    struct.pack_into("<IIHH",data,0x900,0x3000,12,0xa1f0,0)
    struct.pack_into("<Q",data,0xbf0,0x140001000)
    return parse_pe(data)


class ProcessImageGuestTests(unittest.TestCase):
    def test_named_imports_relocated_and_preferred_all_engines(self):
        for name in NAMES:
            self.assertIn(("kernel32.dll",name),module_service_placeholders())
        image=guest()
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,win32_threads=True)
        for backend in backends():
            for base in (image.image_base,BASE):
                cpu=create_pe_cpu(image,load_base=base,return_from_entry=True,
                                  win32_module=True,win32_threads=True,
                                  command_line="different --arguments",backend=backend)
                try:
                    cpu.memory.write(base+0x3000,b"!"*0xc0)
                    cpu.memory.write(base+0x30c0,struct.pack("<3I",64,32,len(PATH)))
                    cpu.run(1000)
                    self.assertEqual(struct.unpack("<7I",cpu.memory.read(base+0x3100,28)),
                                     (1,1,42,0,122,0,87))
                    self.assertEqual(cpu.memory.read(base+0x3120,8),struct.pack("<Q",base))
                    for wide,rva in enumerate((0x3000,0x3040)):
                        raw=encoded(wide)
                        self.assertEqual(cpu.memory.read(base+rva,64),raw+b"!"*(64-len(raw)))
                    self.assertEqual(cpu.memory.read(base+0x3080,64),b"!"*64)
                    self.assertEqual(struct.unpack("<3I",cpu.memory.read(base+0x30c0,12)),
                                     (len(PATH),len(PATH),len(PATH)))
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
