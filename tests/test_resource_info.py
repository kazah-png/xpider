"""Checked module-local resource queries in authored PE guest images."""
import struct
import unittest

from pe_loader import parse_pe
from tests.test_pe_resources import authored, EXPECTED
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_sse41_extrema import backends
from xpider_emu.memory import Memory
from xpider_emu.module_info import module_services, module_service_placeholders
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

BASE=0x150000000
PATH=0x400000
FIRST=BASE+0x20b0
SECOND=BASE+0x20c0
EMPTY=BASE+0x20d0


class ResourceServiceTests(unittest.TestCase):
    def setUp(self):
        self.mem=Memory()
        image=parse_pe(authored())
        self.mem.map(BASE+0x2000,0x200,"rw",image.section_data(image.sections[1]))
        self.mem.map(PATH,4096,"rw")
        self.errors=[123]
        self.api=module_services(self.mem,BASE,image.size_of_image,resources=image.resources(),
                                 set_last_error=self.errors.append)

    def call(self,name,*args,api=None):
        return (api or self.api)["kernel32.dll",name](*args)

    def name(self,text,wide,offset=0):
        self.mem.write(PATH+offset,(text+"\0").encode("utf-16-le" if wide else "ascii"))
        return PATH+offset

    def test_find_orders_aliases_word_ids_and_language_selection(self):
        for wide in (False,True):
            suffix="W" if wide else "A"
            find="FindResource"+suffix
            ex="FindResourceEx"+suffix
            for module in (0,BASE):
                t=self.name("GFX",wide)
                n=self.name("#7",wide,128)
                self.assertEqual(self.call(find,module,7,t),FIRST)
                self.assertEqual(self.call(find,module,n,t),FIRST)
                self.assertEqual(self.call(ex,module,t,7,1033),FIRST)
                self.assertEqual(self.call(ex,module,t,n,0xdeadbeef00000411),SECOND)
            self.assertEqual(self.call(ex,0,t,7,0),0)
            self.assertEqual(self.errors[-1],1815)
        self.errors[:]=[123]
        name=self.name("test\u03a9",True)
        self.assertEqual(self.call("FindResourceW",0,name,10),EMPTY)
        self.assertEqual(self.call("FindResourceExW",BASE,10,name,0),EMPTY)
        self.assertEqual(self.call("FindResourceW",0,name,self.name("#10",True,128)),EMPTY)
        self.assertEqual(self.errors,[123])

    def test_frozen_descriptor_lifecycle_sizes_and_mapped_data(self):
        self.mem.write(BASE+0x20b0,bytes(16))
        self.assertEqual(self.call("SizeofResource",BASE,FIRST),4)
        self.assertEqual(self.call("SizeofResource",0,SECOND),5)
        self.assertEqual(self.call("SizeofResource",BASE,EMPTY),0)
        self.assertEqual(self.call("LockResource",BASE+0x2180),0)
        self.assertEqual(self.errors[-1],1812)
        self.errors[:]=[123]
        for handle,address,contents in ((FIRST,BASE+0x2180,b"ABCD"),
                                        (SECOND,BASE+0x2184,b"12345"),
                                        (EMPTY,BASE+0x2190,b"")):
            for module in (0,BASE):
                self.assertEqual(self.call("LoadResource",module,handle),address)
                self.assertEqual(self.call("LockResource",address),address)
                self.assertEqual(self.mem.read(address,len(contents)),contents)
            self.assertEqual(self.call("LockResource",handle),0)
            self.assertEqual(self.errors.pop(),1812)
        self.assertEqual(self.errors,[123])
        self.assertEqual(self.call("LoadResource",BASE+1,FIRST),0)
        self.assertEqual(self.errors[-1],126)
        self.assertEqual(self.call("SizeofResource",BASE,FIRST+1),0)
        self.assertEqual(self.errors[-1],1812)

    def test_bad_selectors_names_and_lookup_levels(self):
        for wide in (False,True):
            suffix="W" if wide else "A"
            find="FindResource"+suffix
            ex="FindResourceEx"+suffix
            t=self.name("GFX",wide)
            self.assertEqual(self.call(find,BASE+1,7,t),0)
            self.assertEqual(self.errors[-1],126)
            for ptr in (True,-1,1<<64,0x500000,PATH+4095):
                if ptr==PATH+4095:self.mem.write(ptr,b"!")
                self.assertEqual(self.call(find,0,ptr,t),0)
                self.assertEqual(self.errors[-1],87)
            for text in ("","#","#-1","#65536","#3a"):
                self.assertEqual(self.call(find,0,self.name(text,wide,128),t),0)
                self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.call(find,0,7,999),0)
            self.assertEqual(self.errors[-1],1813)
            self.assertEqual(self.call(find,0,8,t),0)
            self.assertEqual(self.errors[-1],1814)
            self.assertEqual(self.call(ex,0,t,7,127),0)
            self.assertEqual(self.errors[-1],1815)
            self.assertEqual(self.call(ex,0,t,7,1<<64),0)
            self.assertEqual(self.errors[-1],87)
        self.mem.write(PATH+128,b"\xe9\0")
        self.assertEqual(self.call("FindResourceA",0,PATH+128,10),0)
        self.assertEqual(self.errors[-1],87)
        self.mem.write(PATH+128,b"\0\xd8\0\0")
        self.assertEqual(self.call("FindResourceW",0,PATH+128,10),0)
        self.assertEqual(self.errors[-1],87)
        self.mem.write(PATH,("x"*1025).encode("utf-16-le"))
        self.assertEqual(self.call("FindResourceW",0,7,PATH),0)
        self.assertEqual(self.errors[-1],87)

    def test_no_payload_mapping_no_load_and_no_host_module_fallback(self):
        mem=Memory();mem.map(BASE+0x2180,2,"r",b"AB")
        api=module_services(mem,BASE,0x3000,resources=EXPECTED)
        self.assertEqual(self.call("SizeofResource",0,FIRST,api=api),4)
        self.assertEqual(self.call("LoadResource",0,FIRST,api=api),0)
        self.assertEqual(self.call("LockResource",BASE+0x2180,api=api),0)
        empty=module_services(self.mem,BASE,0x3000)
        self.assertEqual(self.call("FindResourceW",0,7,self.name("GFX",True),api=empty),0)
        self.assertEqual(self.call("LoadResource",0,FIRST,api=empty),0)
        for key in ("FindResourceW","FindResourceA","FindResourceExW",
                    "FindResourceExA","LoadResource","LockResource","SizeofResource"):
            self.assertIn(("kernel32.dll",key),module_service_placeholders())


def guest():
    names=("FindResourceExA","FindResourceW","SizeofResource","LoadResource",
           "LockResource","GetLastError","SetLastError")
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(i):rel("ff 15",0x2200+8*i)
    def save(at):rel("48 89 05",at)
    emit("b9 7b 00 00 00");call(6)
    emit("31 c9");rel("48 8d 15",0x23c0);emit("41 b8 07 00 00 00 41 b9 11 04 00 00")
    call(0);save(0x3100)
    emit("31 c9 ba 07 00 00 00");rel("4c 8d 05",0x23d0)
    call(1);save(0x3108)
    emit("31 c9");rel("48 8b 15",0x3100);call(2);save(0x3110)
    emit("31 c9");rel("48 8b 15",0x3100);call(3);save(0x3118)
    emit("48 89 c1");call(4);save(0x3120)
    emit("8b 00");save(0x3128)
    call(5);save(0x3130)
    emit("31 c9");rel("48 8d 15",0x23c0);emit("41 b8 07 00 00 00 45 31 c9")
    call(0);save(0x3138);call(5);save(0x3140)
    emit("48 83 c4 28 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2100,0,0,0x22e0,0x2200)
    struct.pack_into("<IIIII",data,0x454,0,0,0,0,0)
    data[0x6e0:0x6ed]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x2300+i*0x18
        struct.pack_into("<Q",data,0x500+i*8,rva)
        struct.pack_into("<Q",data,0x600+i*8,rva)
        raw=b"\0\0"+name.encode()+b"\0";at=0x400+rva-0x2000
        data[at:at+len(raw)]=raw
    data[0x7c0:0x7c4]=b"GFX\0"
    data[0x7d0:0x7d8]="GFX\0".encode("utf-16-le")
    data[0x800:0xa00]=authored()[0x400:0x600]
    struct.pack_into("<II",data,0x98+112+16,0x2400,0x100)
    for at,rva in ((0x8b0,0x2580),(0x8c0,0x2584),(0x8d0,0x2590)):
        struct.pack_into("<I",data,at,rva)
    struct.pack_into("<II",data,0x98+112+5*8,0x23e0,12)
    struct.pack_into("<IIHH",data,0x7e0,0x3000,12,0xa1f0,0)
    struct.pack_into("<Q",data,0xbf0,IMAGE_BASE+0x1000)
    return data


class ResourceGuestTests(unittest.TestCase):
    def test_opt_in_and_relocated_authored_resource_calls(self):
        image=parse_pe(guest())
        with self.assertRaisesRegex(PEExecutionError,"unresolved import"):
            create_pe_cpu(image,win32_threads=True)
        for backend in backends():
            for base in (IMAGE_BASE,BASE):
                cpu=create_pe_cpu(image,return_from_entry=True,win32_module=True,
                                  win32_threads=True,load_base=base,backend=backend)
                try:
                    cpu.run(1000)
                    values=struct.unpack("<9Q",cpu.memory.read(base+0x3100,72))
                    self.assertEqual(values,(base+0x24c0,base+0x24b0,5,
                                             base+0x2584,base+0x2584,
                                             int.from_bytes(b"1234","little"),123,0,1815))
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
