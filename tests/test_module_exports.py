"""Non-owning lookup of exports from explicitly authored main PE images."""
import random
import struct
import unittest

from pe_loader import ExportSymbol, MAX_EXPORT_NAME, parse_pe
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.memory import Memory
from xpider_emu.module_info import module_services, module_service_placeholders
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.preflight import preflight

BASE=0x150000000
OUT=0x100000
MAX=(1<<64)-1
KEY=("kernel32.dll","GetProcAddress")


class ModuleExportsTests(unittest.TestCase):
    def setUp(self):
        self.mem=Memory()
        self.mem.map(OUT,4096,"rw",b"!"*4096)
        self.mem.map(BASE+0x1000,256,"x")
        self.mem.map(BASE+0x3000,256,"rw")
        self.errors=[42]
        self.exports=[
            ExportSymbol("Alpha",5,0x1000),
            ExportSymbol("Data",8,0x3002),
            ExportSymbol(None,65535,0x1002),
            ExportSymbol("Long"+"x"*(MAX_EXPORT_NAME-4),65536,0x3000),
            ExportSymbol("Forward",10,0x2000,"other.Target"),
            ExportSymbol("Hole",11,0x1800),
            ExportSymbol("Zero",12,0),
            ExportSymbol("Outside",13,0x4000),
        ]
        self.lookup=module_services(self.mem,BASE,0x4000,exports=self.exports,
                                    set_last_error=self.errors.append)[KEY]

    def byname(self,name):
        self.mem.write(OUT,name+b"\0")
        return self.lookup(BASE,OUT)

    def test_explicit_names_ordinals_data_and_case(self):
        self.assertIn(KEY,module_service_placeholders())
        for name,offset in ((b"Alpha",0x1000),(b"Data",0x3002),
                            (b"Long"+b"x"*(MAX_EXPORT_NAME-4),0x3000)):
            self.assertEqual(self.byname(name),BASE+offset)
        self.assertEqual(self.lookup(BASE,5),BASE+0x1000)
        self.assertEqual(self.lookup(BASE,8),BASE+0x3002)
        self.assertEqual(self.lookup(BASE,65535),BASE+0x1002)
        self.assertEqual(self.errors,[42])
        for name in (b"alpha",b"DATA",b"Forward",b"Hole",b"Zero",b"Outside",b"\x80",b""):
            self.assertEqual(self.byname(name),0)
            self.assertEqual(self.errors[-1],127)
        for ordinal in (0,1,6,9,10,11,12,13,65534):
            self.assertEqual(self.lookup(BASE,ordinal),0)
            self.assertEqual(self.errors[-1],127)
        for handle in (0,BASE+1,True,-1,MAX):
            self.assertEqual(self.lookup(handle,5),0)
            self.assertEqual(self.errors[-1],126)

    def test_bounded_guest_name_and_live_mapping(self):
        self.mem.write(OUT+4090,b"Alpha\0")
        self.assertEqual(self.lookup(BASE,OUT+4090),BASE+0x1000)
        self.mem.write(OUT+4090,b"Alpha!")
        self.assertEqual(self.lookup(BASE,OUT+4090),0)
        self.assertEqual(self.errors[-1],87)
        self.mem.write(OUT,b"x"*(MAX_EXPORT_NAME+1)+b"\0")
        self.assertEqual(self.lookup(BASE,OUT),0)
        self.assertEqual(self.errors[-1],87)
        for bad in (True,[],None,-1,MAX,65536,1<<64):
            self.assertEqual(self.lookup(BASE,bad),0)
            self.assertEqual(self.errors[-1],87)
        # Bind-time metadata is a snapshot, not an externally mutable list.
        self.exports.clear()
        self.assertEqual(self.byname(b"Data"),BASE+0x3002)
        self.mem.unmap(BASE+0x3000,256)
        self.assertEqual(self.byname(b"Data"),0)
        self.assertEqual(self.errors[-1],127)

    def test_seeded_case_sensitive_map(self):
        rng=random.Random(92063)
        names=[f"x{i:04d}-{rng.randrange(10000)}" for i in range(256)]
        symbols=[ExportSymbol(name,i*2+1,0x3000+i) for i,name in enumerate(names)]
        lookup=module_services(self.mem,BASE,0x4000,exports=symbols)[KEY]
        for i in rng.sample(range(256),256):
            for name in (names[i],names[i].upper()):
                self.mem.write(OUT,name.encode()+b"\0")
                self.assertEqual(lookup(BASE,OUT),BASE+0x3000+i if name==names[i] else 0)
            self.assertEqual(lookup(BASE,i*2+1),BASE+0x3000+i)
            self.assertEqual(lookup(BASE,i*2+2),0)


def authored_image():
    code=bytearray.fromhex("48 83 ec 28")
    def rel(op,target):
        code.extend(bytes.fromhex(op))
        code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    for index,name in enumerate((0x31c0,0x31c8,6,7,8,9,10)):
        rel("48 8d 0d",0)
        if name>=0x1000:
            rel("48 8d 15",name)
        else:
            code.extend(b"\xba"+struct.pack("<I",name))
        rel("ff 15",0x2200+0x40*(index%2))
        rel("48 89 05",0x3100+index*8)
        if index==0:
            code.extend(bytes.fromhex("ff d0"))
            rel("89 05",0x3140)
        if index==2:
            code.extend(bytes.fromhex("8b 00"))
            rel("89 05",0x3144)
    code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
    assert len(code)<0x100
    image,_=fixture("kernel32.dll",("GetProcAddress",),bytes(code))
    data=bytearray(image._source)
    data[0x300:0x306]=bytes.fromhex("b8 2a 00 00 00 c3")
    struct.pack_into("<II",data,0x98+112,0x2440,0x100)
    def off(rva):return 0x400+rva-0x2000
    struct.pack_into("<IIHHIIIIIII",data,off(0x2440),0,0,0,0,0x24b0,
                     5,6,2,0x2470,0x2490,0x24a0)
    # Named code, ordinal-only data, forwarder, absent entry, unmapped gap,
    # and a header address that is not part of any mapped image section.
    struct.pack_into("<6I",data,off(0x2470),0x1100,0x3150,0x24e0,0,0x1800,0x100)
    struct.pack_into("<2I",data,off(0x2490),0x24c8,0x24c0)
    struct.pack_into("<2H",data,off(0x24a0),0,2)
    for rva,raw in ((0x24b0,b"fixture.exe\0"),(0x24c8,b"Alpha\0"),
                    (0x24c0,b"Forward\0"),(0x24e0,b"other.Target\0")):
        data[off(rva):off(rva)+len(raw)]=raw
    struct.pack_into("<II",data,0x98+112+5*8,0x2550,12)
    struct.pack_into("<IIHH",data,off(0x2550),0x3000,12,0xa1f0,0)
    struct.pack_into("<Q",data,0xbf0,IMAGE_BASE+0x1000)
    return parse_pe(data)


class ModuleExportGuestTests(unittest.TestCase):
    def test_relocated_authored_main_only_lookup_and_call(self):
        image=authored_image()
        self.assertEqual([x.name for x in image.exports().symbols][:3],["Alpha",None,"Forward"])
        self.assertFalse(any(x.code=="export_directory" for x in preflight(image).issues))
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        for backend in backends():
            for base in (IMAGE_BASE,BASE):
                cpu=create_pe_cpu(image,win32_module=True,load_base=base,
                                  return_from_entry=True,backend=backend)
                try:
                    cpu.memory.write(base+0x31c0,b"Alpha\0!!Forward\0")
                    cpu.memory.write(base+0x3150,struct.pack("<I",0x10203040))
                    cpu.run(1000)
                    self.assertEqual(struct.unpack("<7Q",cpu.memory.read(base+0x3100,56)),
                                     (base+0x1100,0,base+0x3150,0,0,0,0))
                    self.assertEqual(struct.unpack("<2I",cpu.memory.read(base+0x3140,8)),
                                     (42,0x10203040))
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()

    def test_invalid_export_directory_rejected_at_admission(self):
        image=authored_image()
        data=bytearray(image._source)
        # Duplicate lexical name pointers, after valid sections and imports.
        struct.pack_into("<I",data,0x400+0x2494-0x2000,0x24c8)
        invalid=parse_pe(data)
        self.assertTrue(any(x.code=="export_directory" for x in preflight(invalid).issues))
        with self.assertRaisesRegex(PEExecutionError,"invalid export directory"):
            create_pe_cpu(invalid,win32_module=True)
