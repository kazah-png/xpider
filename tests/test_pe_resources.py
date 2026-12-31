"""Bounded resource tree descriptors for authored PE files; never extract payloads."""
import struct
import tempfile
import unittest
from pathlib import Path

from pe_loader import PEFormatError, ResourceEntry, parse_pe
from tests.test_cli import run_cli
from tests.test_pe_loader import make_pe
from tests.test_sse41_extrema import backends
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu
from xpider_emu.preflight import preflight

BASE, RVA, DIR = 0x400, 0x2000, 0x98+112+2*8


def authored():
    data=make_pe()
    data.extend(bytes(0x200))
    data[0x200:0x204]=bytes.fromhex("31 c0 c3 90")
    struct.pack_into("<H",data,0x86,2)
    struct.pack_into("<I",data,0x98+56,0x3000)
    section=0x188+40
    data[section:section+8]=b".rsrc\0\0\0"
    struct.pack_into("<IIII",data,section+8,0x300,RVA,0x200,BASE)
    struct.pack_into("<I",data,section+36,0x40000040)
    struct.pack_into("<II",data,DIR,RVA,0x100)
    def table(at,named,ids):
        struct.pack_into("<IIHHHH",data,BASE+at,0,0,0,0,named,ids)
    def row(at,key,target):
        struct.pack_into("<II",data,BASE+at,key,target)
    def name(at,value):
        raw=value.encode("utf-16-le")
        struct.pack_into("<H",data,BASE+at,len(raw)//2)
        data[BASE+at+2:BASE+at+2+len(raw)]=raw
    def leaf(at,address,length,codepage):
        struct.pack_into("<IIII",data,BASE+at,address,length,codepage,0)
    table(0,1,1);row(16,0x80000088,0x80000020);row(24,10,0x80000058)
    table(0x20,0,1);row(0x30,7,0x80000038)
    table(0x38,0,2);row(0x48,1033,0xb0);row(0x50,1041,0xc0)
    table(0x58,1,0);row(0x68,0x80000098,0x80000070)
    table(0x70,0,1);row(0x80,0,0xd0)
    name(0x88,"GFX")
    name(0x98,"test\u03a9")
    leaf(0xb0,RVA+0x180,4,0)
    leaf(0xc0,RVA+0x184,5,1200)
    leaf(0xd0,RVA+0x190,0,0)
    data[BASE+0x180:BASE+0x189]=b"ABCD12345"
    return data


EXPECTED=(ResourceEntry("GFX",7,1033,RVA+0x180,4,0,RVA+0xb0),
          ResourceEntry("GFX",7,1041,RVA+0x184,5,1200,RVA+0xc0),
          ResourceEntry(10,"test\u03a9",0,RVA+0x190,0,0,RVA+0xd0))


class ResourceTests(unittest.TestCase):
    def test_exact_three_level_metadata_and_no_resources(self):
        self.assertEqual(parse_pe(make_pe()).resources(),())
        data=authored()
        before=bytes(data)
        image=parse_pe(data)
        self.assertEqual(image.resources(),EXPECTED)
        self.assertEqual(image.resources(),EXPECTED)
        self.assertEqual(bytes(data),before)
        self.assertEqual(preflight(image,return_from_entry=True).issues,())
        empty=authored()
        struct.pack_into("<HH",empty,BASE+12,0,0)
        self.assertEqual(parse_pe(empty).resources(),())
        self.assertEqual(preflight(parse_pe(empty),return_from_entry=True).issues,())

    def test_malformed_headers_offsets_depth_and_names(self):
        cases=[
            (DIR+4,"<I",15),(DIR+4,"<I",0x201),(DIR,"<I",0),
            (BASE,"<I",1),(BASE+12,"<H",4097),
            (BASE+16,"<I",7),(BASE+24,"<I",0x80000088),
            (BASE+20,"<I",0x80000000),(BASE+20,"<I",0x80000021),
            (BASE+20,"<I",0xb0),(BASE+0x4c,"<I",0x80000020),
            (BASE+0x4c,"<I",0x101),(BASE+0x50,"<I",1033),
            (BASE+0x50,"<I",1000),(BASE+0x50,"<I",0x10000),
            (BASE+0x88,"<H",1025),(BASE+0x88,"<H",0),
            (BASE+0x8a,"<H",0xd800),(BASE+0x8a,"<H",0),
            (BASE+0x68,"<I",0x80000099),
            (BASE+0x54,"<I",0xb0),(BASE+0x54,"<I",0xb4),
            (BASE+0xb0,"<I",RVA+0x20),(BASE+0xb0,"<I",RVA+0x200),
            (BASE+0xb4,"<I",0xffffffff),(BASE+0xbc,"<I",1),
            (BASE+0xb0,"<I",0),(BASE+0x7c,"<H",1),
        ]
        for offset,fmt,value in cases:
            with self.subTest(offset=hex(offset),value=value):
                data=authored()
                struct.pack_into(fmt,data,offset,value)
                image=parse_pe(data)
                with self.assertRaises(PEFormatError):image.resources()
                self.assertIn("resource_directory",[i.code for i in preflight(image).issues])
                with self.assertRaisesRegex(PEExecutionError,"resource"):
                    create_pe_cpu(image,return_from_entry=True)

    def test_named_strings_sorted_by_utf16_units_and_shared_name(self):
        # Reuse a name offset at a separate tree level; exact sharing of
        # the name string is valid, unlike a shared table or leaf record.
        data=authored()
        struct.pack_into("<I",data,BASE+0x68,0x80000088)
        self.assertEqual(parse_pe(data).resources()[-1].name,"GFX")
        # Compare on-disk unsigned UTF-16 code units rather than Python's
        # Unicode scalar order, which differs for supplementary characters.
        data=authored()
        struct.pack_into("<HH",data,BASE+12,2,0)
        struct.pack_into("<I",data,BASE+24,0x80000098)
        for offset,value in ((0x88,"\U00010000"),(0x98,"\ue000")):
            raw=value.encode("utf-16-le")
            struct.pack_into("<H",data,BASE+offset,len(raw)//2)
            data[BASE+offset+2:BASE+offset+2+len(raw)]=raw
        parsed=parse_pe(data).resources()
        self.assertEqual((parsed[0].type,parsed[-1].type),("\U00010000","\ue000"))
        struct.pack_into("<I",data,BASE+16,0x80000098)
        struct.pack_into("<I",data,BASE+24,0x80000088)
        with self.assertRaisesRegex(PEFormatError,"unsorted"):parse_pe(data).resources()
        # Numeric IDs must be strictly increasing and name/ID class exact.
        data=authored()
        struct.pack_into("<I",data,BASE+0x50,1032)
        with self.assertRaisesRegex(PEFormatError,"unsorted"):parse_pe(data).resources()

    def test_validated_resource_bearing_image_runs_only_authored_code(self):
        image=parse_pe(authored())
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,backend=backend)
            try:
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],0)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()

    def test_cli_metadata_only_and_invalid_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/"resource.exe"
            p.write_bytes(authored())
            result=run_cli("inspect-pe",str(p),"--resources")
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn("Resources: 3",result.stdout)
            self.assertIn("language 1033: RVA 0x2180, 4 bytes, codepage 0",result.stdout)
            self.assertNotIn("ABCD12345",result.stdout)
            data=authored()
            struct.pack_into("<I",data,BASE+0xbc,1)
            p.write_bytes(data)
            result=run_cli("inspect-pe",str(p),"--resources")
            self.assertNotEqual(result.returncode,0)
            self.assertNotIn("PE32+ AMD64 valid",result.stdout)
